"""Bounded, per-layer packed expert cache and pinned read-ahead buffers."""

from .policy import Residency
from .budget import allocate, DRAFT, MAIN
from concurrent.futures import ThreadPoolExecutor
import ctypes
import threading
import time
import json
import math
import mmap
from pathlib import Path
import psutil
import torch
from .memory import headroom

import doit_dt
from doit_dt.format import (
    record_bytes,
    FLASH,
    STRIDE,
    LAYERS,
    PER_LAYER,
    MAIN_SLOTS,
    expert_offset,
    slot_of,
)
from doit_dt.reader import Part
from collections import OrderedDict

GIB = 1024**3
MAIN_STRIDE = record_bytes(doit_dt._quant_bits)


def staging(buf,draft,main_stride=None):
    # Native-sized ring storage can be reused without padding the DMA transfers.
    width=STRIDE if draft else (main_stride or MAIN_STRIDE)
    return buf.view(-1)[: len(buf)*width].view(len(buf),width)


class ExpertCache:
    main_stride=MAIN_STRIDE

    def stride(self,draft):
        return STRIDE if draft else self.main_stride

    def stage(self,buf,draft):
        return staging(buf,draft,self.main_stride)

    def __init__(self, folder, stats, capacity=128):
        if not 10 <= capacity <= 512:
            raise ValueError("expert slots per layer must be in [10,512]")
        self.part = Part(folder, "experts", doit_dt._quant_bits)
        self.main_stride=record_bytes(doit_dt._quant_bits, self.part.version, self.part.layout or None)
        self.stats, self.capacity = stats, capacity
        self.pool = ThreadPoolExecutor(4, thread_name_prefix="dt-read")
        self.policy = "adaptive"
        self.local = threading.local()
        self.handles = []
        self.banks, self.tables = {}, {}
        self.bank_sizes = {}
        self.direct = set()
        self.ram = OrderedDict()
        self.ram_limit = 0
        self.auto = False
        self.primed = None
        self.last_pressure = 0
        self.ring = [
            torch.empty(
                (24 if FLASH else max(64, min(capacity, 120)), STRIDE),
                dtype=torch.uint8,
                pin_memory=True,
            )
            for _ in range(2)
        ]
        self.events = [None] * len(self.ring)
        self.turn = 0

    def close(self):
        self.pool.shutdown(wait=True)
        for fp in self.handles:
            fp.close()
        self.part.close()
        self.direct.clear()
        if hasattr(self, "transfer_ring"):
            del self.transfer_ring
        if hasattr(self, "packed_transfer"):
            del self.packed_transfer
        self.banks.clear()
        self.tables.clear()
        self.ram.clear()

    def reset(self):
        torch.cuda.synchronize()
        self.direct.clear()
        self.bank_sizes.clear()
        if hasattr(self, "transfer_ring"):
            del self.transfer_ring
        if hasattr(self, "packed_transfer"):
            del self.packed_transfer
        self.banks.clear()
        self.tables.clear()
        self.ram.clear()
        self.ram_limit = 0
        self.primed = None
        torch.cuda.empty_cache()

    def warm(self, mtp, vision, slots=None):
        """Bulk load the most frequent experts first. Keep a separate host victim cache."""
        self.auto = slots is None
        if FLASH:
            return self._warm_flash(mtp, vision, slots)
        keys = ([DRAFT] if mtp else []) + list(MAIN)
        hist = json.loads(Path(__file__).with_name("warm.json").read_text())
        torch.cuda.empty_cache()
        free, total = headroom(self.stats)
        avail = psutil.virtual_memory().available
        reserve = (4.7 if vision else 4.2) * GIB
        budget = min(free - reserve, avail - 6 * GIB)
        unit = sum(self.stride(k[1]) for k in keys)
        if mtp and self.auto and self.policy == "adaptive":
            # Reserve the incremental cost of the larger Q4 draft bank exactly once.
            unit = self.main_stride * len(keys)
            budget -= PER_LAYER * (STRIDE - self.main_stride)
        cap = min(512, int(budget // unit))
        if cap < 24:
            raise MemoryError("Insufficient free GPU or system memory for a safe expert cache")
        self.capacity = min(slots or 512, cap)
        # Probe allocations once, before any expert I/O. HIP on Windows can
        # revise its budget as the process starts using shared system pages.
        while True:
            self.bank_sizes = allocate(
                hist, self.capacity, mtp, self.auto and self.policy == "adaptive"
            )
            try:
                for key in keys:
                    size = self.bank_sizes[key]
                    if (
                        headroom(self.stats)[0] < size * self.stride(key[1]) + 2.6 * GIB
                        or psutil.virtual_memory().available < 5.8 * GIB
                    ):
                        break
                    self.banks[key] = torch.empty(
                        (size, self.stride(key[1])), device="cuda", dtype=torch.uint8
                    )
            except torch.cuda.OutOfMemoryError:
                pass
            if len(self.banks) == len(keys):
                break
            feasible = sum(self.bank_sizes[k] for k in self.banks) // len(keys)
            self.banks.clear()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.capacity = min(self.capacity - 8, feasible - 5)
            if self.capacity < 24:
                raise MemoryError("Insufficient graphics memory during preload")
        allocated = sum(bank.numel() for bank in self.banks.values())
        self.stats.update(
            phase="warming",
            cache_slots=self.capacity,
            preloaded=0,
            ram_slots=0,
            cache_capacity=allocated,
            load_pct=0,
        )
        print(
            f"Preload: {self.capacity * len(keys)} slots, MTP {self.bank_sizes.get(DRAFT, 0)} first, "
            f"{allocated / GIB:.2f} GiB GPU expert budget",
            flush=True,
        )
        tail = []
        self.preload_bytes = 0
        loaded = 0
        for k, key in enumerate(keys):
            layer, draft = key
            freq = hist[str(-1 if draft else layer)]
            ranking = sorted(range(512), key=lambda i: (-freq[i], i))
            size = self.bank_sizes[key]
            active = sorted(ranking[:size])
            tail.extend(
                (rank if not draft else rank - 512, slot_of(layer, i, draft))
                for rank, i in enumerate(ranking[size:])
            )
            bank = self.banks[key]
            table = self.tables[key] = Residency(size)
            for row, i in enumerate(active):
                table.order[i] = row
                table.score[i] = min(6.0, math.log2(1 + freq[i]))
            self._bulk([slot_of(layer, i, draft) for i in active], bank)
            if size == PER_LAYER:
                self.direct.add(key)
            loaded += size
            self.stats.update(
                preloaded=loaded,
                cached_bytes=self.preload_bytes,
                load_pct=int((k + 1) * 85 / len(keys)),
            )
            if (k + 1) % 5 == 0:
                print(f"GPU groups ready {k + 1}/{len(keys)}", flush=True)
        torch.cuda.synchronize()
        if self.auto:
            # Measured remaining OS memory already reflects GPU-shared allocations.
            self.ram_limit = min(
                len(tail), max(0, int((psutil.virtual_memory().available - 6 * GIB) // self.main_stride))
            )
            host_ids = sorted(i for _, i in sorted(tail)[: self.ram_limit])
            for start in range(0, len(host_ids), 64):
                if psutil.virtual_memory().available < 5.75 * GIB:
                    break
                jobs = []
                for slot in host_ids[start : start + 64]:
                    b = self._host_record(self.stride(slot >= MAIN_SLOTS))
                    jobs.append((slot, b, self.pool.submit(self._read, slot, b.numpy())))
                for slot, b, job in jobs:
                    job.result()
                    self.ram[slot] = b
                self.stats["load_pct"] = 85 + int(15 * len(self.ram) / len(host_ids))
            self.ram_limit = len(self.ram)
        self.primed = (mtp, vision)
        self.refresh_stats()
        self.stats.update(
            load_pct=100,
            ram_slots=len(self.ram),
            preload_bytes=self.preload_bytes + sum(t.numel() for t in self.ram.values()),
            preloaded=len(self.ram) + self.capacity * len(keys),
            phase="idle",
        )
        print(
            f"Resident: {self.stats['preloaded']} records including {len(self.ram)} in host RAM, "
            f"GPU free {headroom(self.stats)[0] / GIB:.2f} GiB, "
            f"system available {psutil.virtual_memory().available / GIB:.2f} GiB",
            flush=True,
        )

    def _warm_flash(self, mtp, vision, slots):
        """Stream large main experts. Never use the Nano calibration on a Flash file."""
        from doit_dt.format import BASE
        from .flash_profile import boot_order, initial_score, load_profile, placement

        hist = load_profile(Path(__file__).with_name("flash_warm.json"), BASE["revision"], LAYERS)
        if self.policy != "adaptive":
            hist = None
        self.stats.update(phase="warming", load_pct=0)
        torch.cuda.empty_cache()
        free, _ = headroom(self.stats)
        usable = max(
            0,
            min(free - (3.4 if vision else 2.95) * GIB, psutil.virtual_memory().available - 5.5 * GIB),
        )
        drafts = min(PER_LAYER, int(usable // STRIDE)) if mtp else 0
        if slots:
            drafts = min(drafts, slots)
        main_budget = max(0, usable - drafts * STRIDE)
        main_records = min(int(main_budget // self.main_stride), PER_LAYER * len(MAIN))
        if slots:
            main_records = min(main_records, slots * len(MAIN))
        self.preload_bytes = 0
        keys = ([DRAFT] if mtp else []) + list(MAIN)
        while True:
            assigned = placement(hist, LAYERS, main_records)
            self.bank_sizes = {k: len(assigned[k[0]]) for k in MAIN}
            if mtp:
                self.bank_sizes[DRAFT] = drafts
            try:
                for key in keys:
                    self.ensure(key)
                break
            except torch.cuda.OutOfMemoryError:
                if main_records == 0 and drafts == 0:
                    raise
                self.reset()
                if main_records:
                    main_records = max(0, main_records - 64)
                else:
                    drafts = max(0, drafts - 64)
        if drafts:
            self._bulk(list(range(MAIN_SLOTS, MAIN_SLOTS + drafts)), self.banks[DRAFT])
            self.tables[DRAFT].order.update((i, i) for i in range(drafts))
            if drafts == PER_LAYER:
                self.direct.add(DRAFT)
        if hist:
            # Use measured aggregate frequency from unrelated synthetic text.
            for n, key in enumerate(MAIN):
                layer = key[0]
                active = sorted(assigned[layer])
                table = self.tables[key]
                table.score = [initial_score(x) for x in hist[layer]]
                if active:
                    self._bulk([slot_of(layer, i) for i in active], self.banks[key])
                    table.order.update((i, row) for row, i in enumerate(active))
                if len(active) == PER_LAYER:
                    self.direct.add(key)
                self.stats["load_pct"] = 50 + int(25 * (n + 1) / len(MAIN))
            torch.cuda.synchronize()
        self.capacity = max(1, main_records // len(MAIN))
        self.ram_limit = min(
            MAIN_SLOTS,
            max(0, int((psutil.virtual_memory().available - 5 * GIB) // self.main_stride)),
        )
        if hist and self.auto:
            selected = boot_order(hist, LAYERS, assigned)[: self.ram_limit]
            for j in range(0, len(selected), 32):
                if psutil.virtual_memory().available < 5 * GIB:
                    break
                jobs = []
                for layer, i in selected[j : j + 32]:
                    slot = slot_of(layer, i)
                    block = self._host_record(self.main_stride)
                    jobs.append((slot, block, self.pool.submit(self._read, slot, block.numpy())))
                for slot, block, job in jobs:
                    job.result()
                    self.ram[slot] = block
                self.stats["load_pct"] = 75 + int(19 * len(self.ram) / len(selected))
            # Preload order is hottest first. Reclaim the cold end first if
            # the driver reduces the available UMA budget during prefill.
            self.ram = OrderedDict(reversed(self.ram.items()))
            self.preload_bytes += self.main_stride * len(self.ram)
        self.primed = (mtp, vision)
        self.refresh_stats()
        self.stats.update(
            preloaded=self.stats["resident_records"],
            flash_calibrated=bool(hist),
            preload_bytes=self.preload_bytes,
            load_pct=100,
            cache_slots=self.capacity,
            cache_capacity=sum(b.numel() for b in self.banks.values()),
            phase="idle",
        )
        print(
            f"Flash: {drafts} draft experts resident, {main_records} main GPU slots, "
            f"{len(self.ram)}/{self.ram_limit} host slots preloaded",
            flush=True,
        )

    def flash_admission(self, layer, mtp, pairs, cold, ram):
        """Compare current demand with aged use across earlier turns.

        Plan every promotion before the first transfer completes. Never evict a
        pending host source; ordering of async completions cannot change winners.
        """
        key = (layer, mtp)
        table = self.tables[key]
        order = table.order
        table.observe_flash(pairs)
        base = slot_of(layer, 0, mtp)
        existing = {slot - base for slot in self.ram if base <= slot < base + PER_LAYER}
        pool = set(order) | set(pairs)

        def rank(i):
            return (table.priority(i), len(pairs.get(i, ())), int(i in order), -i)

        winners = set(sorted(pool, key=rank, reverse=True)[: table.capacity])
        promoted = winners.difference(order)
        # Do not replace GPU residents until the incoming row has arrived.
        vacant = list(range(len(order), table.capacity))
        victims = sorted(set(order) - winners, key=rank)
        targets = {}
        for i in sorted(promoted, key=rank, reverse=True):
            if vacant:
                targets[i] = (vacant.pop(0), None)
            else:
                victim = victims.pop(0)
                targets[i] = (order[victim], victim)
        # Distribute the RAM budget across the separate layer working sets.
        # Limit the incoming population on long scans. Higher-frequency old
        # residents can outlive a one-off selection even if they missed this pass.
        count = max(1, self.ram_limit // len(MAIN)) if self.ram_limit else 0
        retained = set(sorted((existing | set(cold)) - winners, key=rank, reverse=True)[:count])
        admits = retained.intersection(cold)
        protected = {base + i for i in ram}
        for slot in protected:
            self.ram.move_to_end(slot)
        obsolete = [base + i for i in sorted(existing - retained - set(ram), key=rank)]

        def retain(group, stage, bank):
            for j, i in enumerate(group):
                slot = base + i
                if i in targets:
                    row, victim = targets[i]
                    if victim is not None:
                        order.pop(victim)
                    self.banks[key][row].copy_(bank[j], non_blocking=True)
                    order[i] = row
                    self.ram.pop(slot, None)
                elif i in admits:
                    if obsolete:
                        buf = self.ram.pop(obsolete.pop(0))
                    elif len(self.ram) < self.ram_limit:
                        try:
                            buf = self._host_record(self.stride(mtp))
                        except (MemoryError, OSError):
                            self.ram_limit = len(self.ram)
                            continue
                    else:
                        if not self.ram or next(iter(self.ram)) in protected:
                            continue
                        _, buf = self.pop_victim()
                    buf.copy_(stage[j])
                    self.ram[slot] = buf

        return retain

    @staticmethod
    def _host_record(size=STRIDE):
        # Separate VM regions can be returned immediately when vision or KV pages grow.
        return torch.frombuffer(mmap.mmap(-1, size), dtype=torch.uint8)

    @staticmethod
    def _copy_host(dst, src):
        ctypes.memmove(dst.data_ptr(), src.data_ptr(), src.numel())

    def restore_capacity(self, mtp, vision):
        hist = json.loads(Path(__file__).with_name("warm.json").read_text())
        keys = [(layer, False) for layer in LAYERS] + ([(0, True)] if mtp else [])
        candidates = []
        for key in keys:
            layer, draft = key
            freq = hist[str(-1 if draft else layer)]
            ranked = sorted(range(512), key=lambda i: (-freq[i], i))
            if key not in self.banks:
                self.ensure(key)
                selected = sorted(ranked[: self.bank_sizes[key]])
                self._bulk([slot_of(layer, i, draft) for i in selected], self.banks[key])
                for pos, i in enumerate(selected):
                    self.tables[key].order[i] = pos
                    self.tables[key].score[i] = min(6.0, math.log2(1 + freq[i]))
                    self.ram.pop(slot_of(layer, i, draft), None)
                if len(selected) == PER_LAYER:
                    self.direct.add(key)
            if self.auto:
                for rank, i in enumerate(ranked):
                    slot = slot_of(layer, i, draft)
                    if i not in self.tables[key].order and slot not in self.ram:
                        candidates.append((rank, slot))
        space = max(0, int((psutil.virtual_memory().available - 6 * GIB) // STRIDE))
        chosen = sorted(slot for _, slot in sorted(candidates)[:space])
        for start in range(0, len(chosen), 48):
            if psutil.virtual_memory().available < 5.9 * GIB:
                break
            jobs = []
            for slot in chosen[start : start + 48]:
                b = self._host_record(self.stride(slot >= MAIN_SLOTS))
                jobs.append((slot, b, self.pool.submit(self._read, slot, b.numpy())))
            for slot, b, job in jobs:
                job.result()
                self.ram[slot] = b
        self.ram_limit = len(self.ram)
        self.primed = (mtp, vision)
        self.refresh_stats()

    def _bulk(self, slots, bank):
        for start in range(0, len(slots), len(self.ring[0])):
            subset = slots[start : start + len(self.ring[0])]
            stage = self.stage(self.ring[0], subset[0] >= MAIN_SLOTS)[: len(subset)]
            jobs = []
            i = 0
            while i < len(subset):
                j = i + 1
                while j < len(subset) and j - i < 4 and subset[j] == subset[j - 1] + 1:
                    j += 1
                jobs.append(self.pool.submit(self._read, subset[i], stage[i:j].numpy()))
                i = j
            for job in jobs:
                job.result()
            bank[start : start + len(subset)].copy_(stage)
            self.preload_bytes += stage.numel()

    def refresh_stats(self):
        count = sum(len(t) for t in self.tables.values())
        self.stats.update(
            cached_bytes=sum(len(t) * self.stride(k[1]) for k, t in self.tables.items()),
            ram_bytes=sum(t.numel() for t in self.ram.values()),
            ram_slots=len(self.ram),
            resident_records=count + len(self.ram),
            mtp_resident=len(self.tables.get(DRAFT, ())),
            mtp_pinned=DRAFT in self.direct,
            layer_slots={str(i): self.bank_sizes.get((i, False), 0) for i in LAYERS},
        )

    def pop_victim(self):
        if self.policy == "adaptive" and self.ram:
            # Protect draft records even on small systems where only part of
            # MTP fits in the GPU cache.
            oldest = next(iter(self.ram))
            if oldest >= MAIN_SLOTS:
                for slot in self.ram:
                    if slot < MAIN_SLOTS:
                        return slot, self.ram.pop(slot)
        return self.ram.popitem(last=False)

    def reserve_host(self, gib):
        available = psutil.virtual_memory().available
        for _ in range(min(len(self.ram), max(0, int((gib * GIB - available) // self.main_stride)))):
            self.pop_victim()
        self.ram_limit = len(self.ram)

    def pressure(self):
        now = time.monotonic()
        if now - self.last_pressure < 1:
            return
        self.last_pressure = now
        available = psutil.virtual_memory().available
        if available < 4 * GIB:
            for _ in range(min(len(self.ram), int((5 * GIB - available) // self.main_stride))):
                self.pop_victim()
            self.ram_limit = len(self.ram)
        elif self.auto:
            # Recover after a transient memory spike without a second SSD warmup.
            # Only allocate on actual eviction, at most 128 new slots per interval.
            extra = max(0, int((available - (5 if FLASH else 6) * GIB) // self.main_stride))
            if not FLASH:
                extra = min(128, extra)
            capacity = sum(
                PER_LAYER - size for key, size in self.bank_sizes.items() if key in self.banks
            )
            self.ram_limit = min(capacity, len(self.ram) + extra)
        self.refresh_stats()
        self.stats["gpu_allocated"] = torch.cuda.memory_allocated()

    def release_mtp(self):
        self.direct.discard(DRAFT)
        self.banks.pop((0, True), None)
        self.tables.pop((0, True), None)
        for slot in list(self.ram):
            if slot >= len(LAYERS) * 512:
                del self.ram[slot]
        self.ram_limit = len(self.ram)

    def record_routes(self, mtp, routes, hits, host, reads):
        s = self.stats
        s["routes"] += routes
        s["cache_hits"] += hits
        s["ram_hits"] += host
        s["reads"] += reads
        s["read_bytes"] += reads * self.stride(mtp)
        if mtp:
            s["mtp_routes"] += routes
            s["mtp_hits"] += hits
            s["mtp_reads"] += reads

    def _read(self, slot, dst):
        if not hasattr(self.local, "fp"):
            self.local.fp = self.part.path.open("rb", buffering=0)
            self.handles.append(self.local.fp)
        fp = self.local.fp
        fp.seek(expert_offset(slot, doit_dt._quant_bits, self.part.version, self.part.layout or None))
        if fp.readinto(dst) != dst.nbytes:
            raise IOError(f"Incomplete expert record {slot}")

    def ensure(self, key):
        if key not in self.banks:
            size = self.bank_sizes.setdefault(key, self.capacity)
            self.banks[key] = torch.empty((size, self.stride(key[1])), dtype=torch.uint8, device="cuda")
            self.tables[key] = Residency(size)

    def schedule(self, layer, ids, mtp):
        self.pressure()
        key = (layer, mtp)
        self.ensure(key)
        bank, lru = self.banks[key], self.tables[key]
        if key in self.direct:
            # A numerically ordered complete bank needs neither a CPU lookup nor eviction.
            self.record_routes(mtp, ids.numel(), ids.numel(), 0, 0)
            indices = ids.flatten().to(torch.int32)
            return lambda: (bank, indices, None, None, None, 0)
        ids = ids.flatten().tolist()
        if len(ids) > self.ring[0].shape[0]:
            raise ValueError("Prefill chunk exceeds transfer buffer")
        previous = (
            {row: expert for expert, row in lru.order.items()}
            if self.ram_limit and any(i not in lru.order for i in ids)
            else {}
        )
        rows, missing, hits = lru.reserve(ids, self.policy)
        if missing:
            self.stats["cached_bytes"] = sum(len(t) * self.stride(k[1]) for k, t in self.tables.items())
        indices = torch.tensor(rows, dtype=torch.int32, pin_memory=True).to(
            "cuda", non_blocking=True
        )
        grouped_rows = {}
        for pos, row in enumerate(rows):
            grouped_rows.setdefault(row, []).append(pos)
        peak = max((len(p) for p in grouped_rows.values()), default=0)
        pack_size = 4 if peak <= 4 else 8 if peak <= 8 else 16
        positions = []
        sources = []
        spans = []
        for row, poslist in grouped_rows.items():
            start = len(positions)
            positions.extend(poslist)
            sources.extend(p // 10 for p in poslist)
            for j in range(start, len(positions), pack_size):
                spans.append((row, j, min(pack_size, len(positions) - j)))
        span_tensor = torch.tensor(spans, dtype=torch.int32, pin_memory=True).to(
            "cuda", non_blocking=True
        ).view(-1, 3)
        dst = torch.tensor(positions, dtype=torch.int64, pin_memory=True).to(
            "cuda", non_blocking=True
        )
        src = torch.tensor(sources, dtype=torch.int64, pin_memory=True).to(
            "cuda", non_blocking=True
        )
        if not missing:
            self.record_routes(mtp, len(ids), hits, 0, 0)
            return lambda: (bank, indices, span_tensor, dst, src, pack_size)
        ring_id = self.turn % len(self.ring)
        self.turn += 1
        stage = self.stage(self.ring[ring_id], mtp)
        event = self.events[ring_id]
        if missing and event is not None:
            event.synchronize()
        jobs = []
        warm = {}
        if self.ram_limit:
            for i, (expert, row) in enumerate(missing):
                block = self.ram.pop(slot_of(layer, expert, mtp), None)
                if block is not None:
                    warm[i] = block
        self.record_routes(mtp, len(ids), hits, len(warm), len(missing) - len(warm))
        start = 0
        while start < len(missing):
            if start in warm:
                start += 1
                continue
            stop = start + 1
            while (
                stop < len(missing)
                and stop not in warm
                and stop - start < 4
                and missing[stop][0] == missing[stop - 1][0] + 1
            ):
                stop += 1
            slot = slot_of(layer, missing[start][0], mtp)
            jobs.append((start, stop, self.pool.submit(self._read, slot, stage[start:stop].numpy())))
            start = stop
        self.stats["io_calls"] = self.stats.get("io_calls", 0) + len(jobs)
        # While the SSD workers read the new experts, stage evictions on the
        # compute stream before attention. Only one fence is needed per batch.
        spill_ready = None
        if previous and 2 * len(missing) <= len(stage):
            spill = stage[len(missing) : 2 * len(missing)]
            for i, (_, row) in enumerate(missing):
                if row in previous:
                    spill[i].copy_(bank[row], non_blocking=True)
            spill_ready = torch.cuda.current_stream().record_event()

        def ready():
            wait = time.perf_counter()
            try:
                # Swap evicted GPU rows into distinct host slots. Never cache a duplicate.
                if self.ram_limit and missing:
                    for i, block in warm.items():
                        stage[i].copy_(block)
                    free = list(warm.values())
                    if spill_ready is not None:
                        spill_ready.synchronize()
                    for i, (_, row) in enumerate(missing):
                        if row in previous:
                            if free:
                                block = free.pop()
                            elif len(self.ram) < self.ram_limit:
                                try:
                                    block = self._host_record(self.stride(mtp))
                                except (OSError, MemoryError):
                                    self.ram_limit = len(self.ram)
                                    break
                            elif self.ram:
                                _, block = self.pop_victim()
                            else:
                                break
                            if block.numel() != self.stride(mtp):
                                del block
                                block = self._host_record(self.stride(mtp))
                            block.copy_(spill[i] if spill_ready is not None else bank[row])
                            self.ram[slot_of(layer, previous[row], mtp)] = block
                    for i in warm:
                        bank[missing[i][1]].copy_(stage[i], non_blocking=True)
                for start, stop, future in jobs:
                    future.result()
                    for i in range(start, stop):
                        bank[missing[i][1]].copy_(stage[i], non_blocking=True)
            except BaseException:
                for _, _, job in jobs:
                    job.cancel()
                for _, _, job in jobs:
                    if not job.cancelled():
                        job.exception()
                lru.clear()
                raise
            finally:
                if missing:
                    self.events[ring_id] = torch.cuda.current_stream().record_event()
            self.stats["host_wait_s"] += time.perf_counter() - wait
            return bank, indices, span_tensor, dst, src, pack_size

        return ready
