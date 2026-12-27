"""Bounded, per-layer MXFP4 cache and pinned read-ahead buffers."""

from .policy import Residency
from .budget import allocate, DRAFT, MAIN
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import json
import math
import mmap
from pathlib import Path
import psutil
import torch
from .memory import headroom

from doit_dt.format import FLASH, STRIDE, LAYERS, PER_LAYER, MAIN_SLOTS, expert_offset, slot_of
from doit_dt.reader import Part
from collections import OrderedDict

GIB = 1024**3


class ExpertCache:
    def __init__(self, folder, stats, capacity=128):
        if not 10 <= capacity <= 512:
            raise ValueError("expert slots per layer must be in [10,512]")
        self.part = Part(folder, "experts")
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
        self.banks.clear()
        self.tables.clear()
        self.ram.clear()

    def reset(self):
        torch.cuda.synchronize()
        self.direct.clear()
        self.bank_sizes.clear()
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
        reserve = (4.7 if vision else 6.3) * GIB
        budget = min(free - reserve, avail - 6 * GIB)
        unit = STRIDE * len(keys)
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
                        headroom(self.stats)[0] < size * STRIDE + 2.6 * GIB
                        or psutil.virtual_memory().available < 5.8 * GIB
                    ):
                        break
                    self.banks[key] = torch.empty((size, STRIDE), device="cuda", dtype=torch.uint8)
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
        self.stats.update(
            phase="warming",
            cache_slots=self.capacity,
            preloaded=0,
            ram_slots=0,
            cache_capacity=unit * self.capacity,
            load_pct=0,
        )
        print(
            f"Preload: {self.capacity * len(keys)} slots, MTP {self.bank_sizes.get(DRAFT, 0)} first, "
            f"{unit * self.capacity / GIB:.2f} GiB GPU expert budget",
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
                cached_bytes=loaded * STRIDE,
                load_pct=int((k + 1) * 85 / len(keys)),
            )
            if (k + 1) % 5 == 0:
                print(f"GPU groups ready {k + 1}/{len(keys)}", flush=True)
        torch.cuda.synchronize()
        if self.auto:
            # Measured remaining OS memory already reflects GPU-shared allocations.
            self.ram_limit = min(
                len(tail), max(0, int((psutil.virtual_memory().available - 6 * GIB) // STRIDE))
            )
            host_ids = sorted(i for _, i in sorted(tail)[: self.ram_limit])
            for start in range(0, len(host_ids), 64):
                if psutil.virtual_memory().available < 5.75 * GIB:
                    break
                jobs = []
                for slot in host_ids[start : start + 64]:
                    b = self._host_record()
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
            preload_bytes=self.preload_bytes + len(self.ram) * STRIDE,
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
        self.stats.update(phase="warming", load_pct=0)
        torch.cuda.empty_cache()
        free, _ = headroom(self.stats)
        usable = max(0, min(free - 3.4 * GIB, psutil.virtual_memory().available - 6 * GIB))
        records = min(int(usable // STRIDE), PER_LAYER * (len(MAIN) + int(mtp)))
        if slots:
            records = min(records, slots * (len(MAIN) + int(mtp)))
        self.preload_bytes = 0
        keys = ([DRAFT] if mtp else []) + list(MAIN)
        while True:
            drafts = min(PER_LAYER, records) if mtp else 0
            remaining = records - drafts
            self.bank_sizes = {
                k: remaining // len(MAIN) + int(i < remaining % len(MAIN)) for i, k in enumerate(MAIN)
            }
            if mtp:
                self.bank_sizes[DRAFT] = drafts
            try:
                for key in keys:
                    self.ensure(key)
                break
            except torch.cuda.OutOfMemoryError:
                if records == 0:
                    raise
                self.reset()
                records = max(0, records - 64)
        if drafts:
            self._bulk(list(range(MAIN_SLOTS, MAIN_SLOTS + drafts)), self.banks[DRAFT])
            self.tables[DRAFT].order.update((i, i) for i in range(drafts))
            if drafts == PER_LAYER:
                self.direct.add(DRAFT)
        # Empty main slots fill on first use. Spending the budget on arbitrary
        # experts with no Flash calibration would add latency without evidence of reuse.
        self.capacity = remaining // len(MAIN)
        self.ram_limit = min(
            MAIN_SLOTS, max(0, int((psutil.virtual_memory().available - 6 * GIB) // STRIDE))
        )
        self.primed = (mtp, vision)
        self.refresh_stats()
        self.stats.update(
            preloaded=drafts,
            preload_bytes=self.preload_bytes,
            load_pct=100,
            cache_slots=self.capacity,
            cache_capacity=records * STRIDE,
            phase="idle",
        )
        print(
            f"Flash: {drafts} draft experts resident, {remaining} main GPU slots, "
            f"{self.ram_limit} host slots available on demand",
            flush=True,
        )

    def flash_admission(self, layer, mtp, pairs, cold, ram):
        key = (layer, mtp)
        table = self.tables[key]
        # Prefill uses counted popularity, decode emphasizes recent reuse.
        candidates = sorted(cold, key=lambda i: (-len(pairs[i]), i))
        count = max(10, self.ram_limit // len(MAIN))
        admits = set(candidates[:count])
        protected = {slot_of(layer, i, mtp) for i in ram}
        for slot in protected:
            self.ram.move_to_end(slot)
        keep = set(sorted(pairs, key=lambda i: (-len(pairs[i]), i))[: table.capacity])

        def retain(group, stage):
            for j, i in enumerate(group):
                slot = slot_of(layer, i, mtp)
                if i in keep and i not in table.order:
                    if len(table.order) < table.capacity:
                        row = len(table.order)
                    else:
                        victim = next((k for k in table.order if k not in keep), None)
                        if victim is None:
                            continue
                        row = table.order.pop(victim)
                    self.banks[key][row].copy_(self.scratch[j], non_blocking=True)
                    table.order[i] = row
                    self.ram.pop(slot, None)
                elif i in admits and self.ram_limit and slot not in self.ram:
                    if len(self.ram) < self.ram_limit:
                        try:
                            buf = self._host_record()
                        except (MemoryError, OSError):
                            self.ram_limit = len(self.ram)
                            continue
                    else:
                        if not self.ram or next(iter(self.ram)) in protected:
                            continue
                        _, buf = self.ram.popitem(last=False)
                    buf.copy_(stage[j])
                    self.ram[slot] = buf

        return retain

    @staticmethod
    def _host_record():
        # Separate VM regions can be returned immediately when vision or KV pages grow.
        return torch.frombuffer(mmap.mmap(-1, STRIDE), dtype=torch.uint8)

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
                b = self._host_record()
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
            stage = self.ring[0][: len(subset)]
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
            self.preload_bytes += len(subset) * STRIDE

    def refresh_stats(self):
        count = sum(len(t) for t in self.tables.values())
        self.stats.update(
            cached_bytes=count * STRIDE,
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
        for _ in range(min(len(self.ram), max(0, int((gib * GIB - available) // STRIDE)))):
            self.pop_victim()
        self.ram_limit = len(self.ram)

    def pressure(self):
        now = time.monotonic()
        if now - self.last_pressure < 1:
            return
        self.last_pressure = now
        available = psutil.virtual_memory().available
        if available < 4 * GIB:
            for _ in range(min(len(self.ram), int((5 * GIB - available) // STRIDE))):
                self.pop_victim()
            self.ram_limit = len(self.ram)
        elif self.auto:
            # Recover after a transient memory spike without a second SSD warmup.
            # Only allocate on actual eviction, at most 128 new slots per interval.
            extra = min(128, max(0, int((available - 6 * GIB) // STRIDE)))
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
        s["read_bytes"] += reads * STRIDE
        if mtp:
            s["mtp_routes"] += routes
            s["mtp_hits"] += hits
            s["mtp_reads"] += reads

    def _read(self, slot, dst):
        if not hasattr(self.local, "fp"):
            self.local.fp = self.part.path.open("rb", buffering=0)
            self.handles.append(self.local.fp)
        fp = self.local.fp
        fp.seek(expert_offset(slot))
        if fp.readinto(dst) != dst.nbytes:
            raise IOError(f"Incomplete expert record {slot}")

    def ensure(self, key):
        if key not in self.banks:
            size = self.bank_sizes.setdefault(key, self.capacity)
            self.banks[key] = torch.empty((size, STRIDE), dtype=torch.uint8, device="cuda")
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
            return lambda: (bank, indices)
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
            self.stats["cached_bytes"] = sum(len(table) for table in self.tables.values()) * STRIDE
        indices = torch.tensor(rows, dtype=torch.int32, device="cuda")
        if not missing:
            self.record_routes(mtp, len(ids), hits, 0, 0)
            return lambda: (bank, indices)
        ring_id = self.turn % len(self.ring)
        self.turn += 1
        stage = self.ring[ring_id]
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
                                    block = self._host_record()
                                except (OSError, MemoryError):
                                    self.ram_limit = len(self.ram)
                                    break
                            elif self.ram:
                                _, block = self.pop_victim()
                            else:
                                break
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
            return bank, indices

        return ready
