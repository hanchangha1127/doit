"""Bounded, per-layer packed expert cache and pinned read-ahead buffers."""

from .policy import Residency
from .budget import allocate, DRAFT, MAIN
from concurrent.futures import ThreadPoolExecutor, as_completed
import array
import ctypes
import sys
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

if sys.platform == "win32":
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.SetFilePointerEx.argtypes = [
        wintypes.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD,
    ]
    _kernel32.SetFilePointerEx.restype = wintypes.BOOL
    _kernel32.ReadFile.argtypes = [
        wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    ]
    _kernel32.ReadFile.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _WIN_INVALID_HANDLE = ctypes.c_void_p(-1).value
    _WIN_GENERIC_READ = 0x80000000
    _WIN_FILE_SHARE_READ = 0x00000001
    _WIN_OPEN_EXISTING = 3
    _WIN_RANDOM_ACCESS = 0x10000000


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
        self.pool = ThreadPoolExecutor(6, thread_name_prefix="dt-read")
        self.copy_pool = ThreadPoolExecutor(2, thread_name_prefix="dt-copy")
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
        ring_stride = self.main_stride if FLASH else STRIDE
        self.ring = [
            torch.empty(
                (24 if FLASH else max(64, min(capacity, 120)), ring_stride),
                dtype=torch.uint8,
                pin_memory=True,
            )
            for _ in range(2)
        ]
        self.events = [None] * len(self.ring)
        self.ring_evicts = [None] * len(self.ring)
        self.ram_pending = {}
        self.turn = 0
        self.transfer_stream = torch.cuda.Stream()
        self._id_host = torch.empty(128, dtype=torch.int64, pin_memory=True)
        self._meta_host = [torch.empty(640, dtype=torch.int32, pin_memory=True) for _ in range(8)]
        self._meta_np = [t.numpy() for t in self._meta_host]
        self._meta_dev = [torch.empty(640, dtype=torch.int32, device="cuda") for _ in range(8)]
        self._meta_events = [None] * 8
        self._meta_use_events = [None] * 8
        self._meta_turn = 0
        self._last_meta_slot = -1
        self.layer_done = {}
        self._win_handles = []
        self._flash_ghost = OrderedDict()

    def drain_evicts(self):
        evicts = getattr(self, "ring_evicts", None)
        if evicts is not None:
            for i, fut in enumerate(evicts):
                if fut is not None:
                    fut.result()
                    evicts[i] = None
        ring = getattr(self, "transfer_ring", None)
        if ring is not None and hasattr(ring, "drain_retain"):
            ring.drain_retain()
        pending = getattr(self, "ram_pending", None)
        if pending is not None:
            pending.clear()

    def _wait_ram_slot(self, slot):
        pending = getattr(self, "ram_pending", None)
        if pending is not None:
            fut = pending.pop(slot, None)
            if fut is not None:
                fut.result()

    def mark_layer_done(self, layer, mtp=False):
        ev = torch.cuda.current_stream().record_event()
        self.layer_done[(layer, mtp)] = ev
        if self._last_meta_slot >= 0:
            self._meta_use_events[self._last_meta_slot] = ev
            self._last_meta_slot = -1

    def _finish_evicts(self, spill_event, pairs):
        spill_event.synchronize()
        for dst_block, src_stage in pairs:
            self._copy_host(dst_block, src_stage)

    def close(self):
        self.drain_evicts()
        self.pool.shutdown(wait=True)
        copy_pool = getattr(self, "copy_pool", None)
        if copy_pool is not None:
            copy_pool.shutdown(wait=True)
        for fp in self.handles:
            fp.close()
        if sys.platform == "win32":
            for h in getattr(self, "_win_handles", ()):
                _kernel32.CloseHandle(h)
            self._win_handles.clear()
        self.part.close()
        self.direct.clear()
        self.layer_done.clear()
        if hasattr(self, "transfer_ring"):
            del self.transfer_ring
        if hasattr(self, "packed_transfer"):
            del self.packed_transfer
        self.banks.clear()
        self.tables.clear()
        self.ram.clear()

    def reset(self):
        self.drain_evicts()
        torch.cuda.synchronize()
        self.direct.clear()
        self.layer_done.clear()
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
        free, _ = headroom(self.stats)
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
        torch.cuda.current_stream().synchronize()
        self.capacity = max(1, main_records // len(MAIN))
        # On Flash, avoid double-buffering expert pages in private mmap RAM and
        # the OS file cache. Leave free host memory for the OS page/standby cache
        # and warm the hottest non-GPU records directly through the staging ring.
        self.ram_limit = 0
        warmed = 0
        if hist and self.auto:
            warm_limit = min(
                MAIN_SLOTS - main_records,
                max(0, int((psutil.virtual_memory().available - 3.5 * GIB) // self.main_stride)),
            )
            selected = boot_order(hist, LAYERS, assigned)[:warm_limit]
            warm_slots = sorted(slot_of(layer, i) for layer, i in selected)
            buf = self.ring[0]
            stride_buf = self.stage(buf, False)
            step = len(stride_buf)
            for j in range(0, len(warm_slots), step):
                if psutil.virtual_memory().available < 3.0 * GIB:
                    break
                subset = warm_slots[j : j + step]
                jobs = []
                k = 0
                while k < len(subset):
                    m = k + 1
                    while m < len(subset) and m - k < 4 and subset[m] == subset[m - 1] + 1:
                        m += 1
                    jobs.append(self.pool.submit(self._read, subset[k], stride_buf[k:m].numpy()))
                    k = m
                for job in jobs:
                    job.result()
                warmed += len(subset)
                self.stats["load_pct"] = 75 + int(19 * warmed / max(1, len(warm_slots)))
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
            f"{warmed} records warmed in OS file cache "
            f"(GPU free {headroom(self.stats)[0] / GIB:.2f} GiB, sys avail {psutil.virtual_memory().available / GIB:.2f} GiB)",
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

        if self.ram_limit <= 0 or mtp:
            if not targets:
                return None

            def retain_gpu(group, stage, bank, async_pool=None):
                for j, i in enumerate(group):
                    if i in targets:
                        row, victim = targets[i]
                        if victim is not None:
                            order.pop(victim)
                        self.banks[key][row].copy_(bank[j], non_blocking=True)
                        order[i] = row
                return None

            return retain_gpu

        # When explicit host RAM caching is active (tests or custom limit),
        # use a 2-hit + ghost admission filter over the global LRU self.ram.
        ghost = getattr(self, "_flash_ghost", None)
        if ghost is None:
            ghost = self._flash_ghost = OrderedDict()
        protected = {base + i for i in ram}
        for slot in protected:
            if slot in self.ram:
                self.ram.move_to_end(slot)
        gcap = max(512, self.ram_limit)
        admits = set()
        for i in cold:
            if i in winners:
                continue
            slot = base + i
            if slot in self.ram:
                continue
            if slot in ghost or len(pairs[i]) >= 2 or len(self.ram) < self.ram_limit:
                ghost.pop(slot, None)
                admits.add(i)
            else:
                ghost[slot] = None
                ghost.move_to_end(slot)
                if len(ghost) > gcap:
                    ghost.popitem(last=False)

        def _alloc_host_buf():
            if len(self.ram) < self.ram_limit:
                try:
                    return self._host_record(self.stride(mtp))
                except TypeError:
                    return self._host_record()
                except (MemoryError, OSError):
                    self.ram_limit = len(self.ram)
                    return None
            for slot in self.ram:
                if slot not in protected:
                    self._wait_ram_slot(slot)
                    buf = self.ram.pop(slot)
                    ghost[slot] = None
                    ghost.move_to_end(slot)
                    if len(ghost) > gcap:
                        ghost.popitem(last=False)
                    return buf
            return None

        def retain(group, stage, bank, async_pool=None):
            copy_pairs = []
            copy_slots = []
            for j, i in enumerate(group):
                slot = base + i
                if i in targets:
                    row, victim = targets[i]
                    if victim is not None:
                        order.pop(victim)
                    self.banks[key][row].copy_(bank[j], non_blocking=True)
                    order[i] = row
                    self._wait_ram_slot(slot)
                    self.ram.pop(slot, None)
                    ghost.pop(slot, None)
                elif i in admits:
                    buf = _alloc_host_buf()
                    if buf is None:
                        continue
                    self.ram[slot] = buf
                    if async_pool is not None:
                        copy_pairs.append((buf, stage[j]))
                        copy_slots.append(slot)
                    else:
                        buf.copy_(stage[j])
            if copy_pairs and async_pool is not None:
                def _do_copies(pairs=copy_pairs):
                    for dst_b, src_s in pairs:
                        self._copy_host(dst_b, src_s)
                fut = async_pool.submit(_do_copies)
                for sl in copy_slots:
                    self.ram_pending[sl] = fut
                return fut
            return None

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
        torch.cuda.current_stream().synchronize()
        self.ram_limit = len(self.ram)
        self.primed = (mtp, vision)
        self.refresh_stats()

    def _bulk(self, slots, bank):
        """Read the next batch while the previous pinned buffer is in flight."""
        if not slots:
            return
        # An eviction can still be reading a pinned row after its GPU fence
        # has completed, particularly when restoring a disabled MTP bank.
        self.drain_evicts()
        stride = self.stride(slots[0] >= MAIN_SLOTS)
        # A native MTP record can be wider than a quantized target. Use the
        # same pinned bytes at a different row count, without an extra ring.
        width = min(len(self.ring[0]), self.ring[0].numel() // stride)
        if width == 0 or bank.shape[1] != stride or len(bank) < len(slots):
            raise ValueError("Incompatible expert preload buffer")
        stream = torch.cuda.current_stream()
        for start in range(0, len(slots), width):
            ring_id = self.turn % len(self.ring)
            self.turn += 1
            prior = self.events[ring_id]
            if prior is not None and not prior.query():
                prior.synchronize()
            subset = slots[start : start + width]
            stage = self.ring[ring_id].view(-1)[:len(subset) * stride].view(-1, stride)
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
            bank[start : start + len(subset)].copy_(stage, non_blocking=True)
            self.events[ring_id] = stream.record_event()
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
                        self._wait_ram_slot(slot)
                        return slot, self.ram.pop(slot)
        slot, block = self.ram.popitem(last=False)
        self._wait_ram_slot(slot)
        return slot, block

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
        low_mark = (3.2 if FLASH else 4.0) * GIB
        target_mark = (3.8 if FLASH else 5.0) * GIB
        grow_mark = (4.5 if FLASH else 6.0) * GIB
        if available < low_mark:
            for _ in range(min(len(self.ram), int((target_mark - available) // self.main_stride))):
                self.pop_victim()
            self.ram_limit = len(self.ram)
        elif self.auto and not FLASH:
            # Recover after a transient memory spike without a second SSD warmup.
            # Only allocate on actual eviction, at most 128 new slots per interval.
            extra = min(128, max(0, int((available - grow_mark) // self.main_stride)))
            capacity = sum(
                PER_LAYER - size for key, size in self.bank_sizes.items() if key in self.banks
            )
            self.ram_limit = min(capacity, len(self.ram) + extra)
        self.refresh_stats()
        self.stats["gpu_allocated"] = torch.cuda.memory_allocated()

    def release_mtp(self):
        self.drain_evicts()
        self.direct.discard(DRAFT)
        self.layer_done.pop(DRAFT, None)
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
        off = expert_offset(slot, doit_dt._quant_bits, self.part.version, self.part.layout or None)
        if sys.platform == "win32":
            h = getattr(self.local, "win_h", None)
            if h is None:
                h = _kernel32.CreateFileW(
                    str(self.part.path),
                    _WIN_GENERIC_READ,
                    _WIN_FILE_SHARE_READ,
                    None,
                    _WIN_OPEN_EXISTING,
                    _WIN_RANDOM_ACCESS,
                    None,
                )
                if h != _WIN_INVALID_HANDLE:
                    self.local.win_h = h
                    self._win_handles.append(h)
                else:
                    self.local.win_h = 0
                    h = 0
            if h:
                if not _kernel32.SetFilePointerEx(h, off, None, 0):
                    raise IOError(f"Seek failed for expert record {slot}")
                nbytes = dst.nbytes
                ptr = dst.ctypes.data
                done = 0
                read_n = wintypes.DWORD(0)
                while done < nbytes:
                    if not _kernel32.ReadFile(
                        h, ctypes.c_void_p(ptr + done), nbytes - done, ctypes.byref(read_n), None
                    ) or read_n.value == 0:
                        raise IOError(f"Incomplete expert record {slot}")
                    done += read_n.value
                return
        if not hasattr(self.local, "fp"):
            self.local.fp = self.part.path.open("rb", buffering=0)
            self.handles.append(self.local.fp)
        fp = self.local.fp
        fp.seek(off)
        if fp.readinto(dst) != dst.nbytes:
            raise IOError(f"Incomplete expert record {slot}")

    def ensure(self, key):
        if key not in self.banks:
            size = self.bank_sizes.setdefault(key, self.capacity)
            self.banks[key] = torch.empty((size, self.stride(key[1])), dtype=torch.uint8, device="cuda")
            self.tables[key] = Residency(size)

    def fetch_ids_async(self, ids):
        n = ids.numel()
        if n > len(self._id_host):
            raise ValueError("Route batch exceeds async id buffer")
        ev_ids = torch.cuda.current_stream().record_event()
        with torch.cuda.stream(self.transfer_stream):
            self.transfer_stream.wait_event(ev_ids)
            self._id_host[:n].copy_(ids.reshape(-1), non_blocking=True)
            ev_host = self.transfer_stream.record_event()
        return ev_host, n

    def schedule_decode(self, layer, fetched, mtp=False):
        self.pressure()
        key = (layer, mtp)
        self.ensure(key)
        bank, lru = self.banks[key], self.tables[key]
        ev_host, n = fetched
        ev_host.synchronize()
        ids = self._id_host[:n].tolist()
        if n > self.ring[0].shape[0]:
            raise ValueError("Prefill chunk exceeds transfer buffer")
        before_len = len(lru)
        rows, missing, hits = lru.reserve(ids, self.policy)
        if len(lru) > before_len:
            self.stats["cached_bytes"] = self.stats.get("cached_bytes", 0) + (
                len(lru) - before_len
            ) * self.stride(mtp)
        jobs = {}
        try:
            return self._stage_decode(key, bank, lru, rows, missing, hits, jobs)
        except BaseException:
            # Failure can occur after reads are submitted but before ready()
            # is returned, including on a metadata fence or allocation.
            self._abort_decode(lru, jobs)
            raise

    def _abort_decode(self, lru, jobs):
        for future in jobs:
            future.cancel()
        for future in jobs:
            if not future.cancelled():
                # Drain writers but preserve the original scheduling exception.
                future.exception()
        self._last_meta_slot = -1
        lru.clear()
        self.transfer_stream.synchronize()

    def _stage_decode(self, key, bank, lru, rows, missing, hits, jobs):
        layer, mtp = key
        n = len(rows)
        # Let the I/O workers run while Python packs the route metadata and
        # the transfer stream uploads it. No bank row is overwritten yet.
        if missing:
            ring_id = self.turn % len(self.ring)
            self.turn += 1
            evict_prev = self.ring_evicts[ring_id]
            if evict_prev is not None:
                evict_prev.result()
                self.ring_evicts[ring_id] = None
            event = self.events[ring_id]
            if event is not None and not event.query():
                event.synchronize()
            stage = self.stage(self.ring[ring_id], mtp)
            previous = lru.last_evicted if self.ram_limit else {}
            warm_blocks = []
            warm_indices = set()
            if self.ram_limit:
                for i, (expert, _) in enumerate(missing):
                    slot = slot_of(layer, expert, mtp)
                    block = self.ram.pop(slot, None)
                    if block is not None:
                        self._wait_ram_slot(slot)
                        warm_indices.add(i)
                        warm_blocks.append(block)
                        jobs[self.copy_pool.submit(self._copy_host, stage[i], block)] = (i, i + 1)
            self.record_routes(mtp, n, hits, len(warm_indices), len(missing) - len(warm_indices))
            io_calls = 0
            start = 0
            while start < len(missing):
                if start in warm_indices:
                    start += 1
                    continue
                stop = start + 1
                while (
                    stop < len(missing)
                    and stop not in warm_indices
                    and stop - start < 4
                    and missing[stop][0] == missing[stop - 1][0] + 1
                ):
                    stop += 1
                slot = slot_of(layer, missing[start][0], mtp)
                jobs[self.pool.submit(self._read, slot, stage[start:stop].numpy())] = (start, stop)
                io_calls += 1
                start = stop
            if io_calls:
                self.stats["io_calls"] = self.stats.get("io_calls", 0) + io_calls

        grouped_rows = {}
        for pos, row in enumerate(rows):
            lst = grouped_rows.get(row)
            if lst is None:
                grouped_rows[row] = [pos]
            else:
                lst.append(pos)
        peak = max((len(p) for p in grouped_rows.values()), default=0)
        pack_size = 4 if peak <= 4 else 8 if peak <= 8 else 16
        positions = []
        sources = []
        spans_flat = []
        for row, poslist in grouped_rows.items():
            start = len(positions)
            positions.extend(poslist)
            sources.extend(p // 10 for p in poslist)
            end = len(positions)
            for j in range(start, end, pack_size):
                spans_flat.append(row)
                spans_flat.append(j)
                rem = end - j
                spans_flat.append(pack_size if rem > pack_size else rem)
        n_spans = len(spans_flat) // 3
        total = len(spans_flat) + 2 * n
        mslot = self._meta_turn & 7
        self._meta_turn += 1
        mev = self._meta_events[mslot]
        if mev is not None and not mev.query():
            mev.synchronize()
        mhost = self._meta_host[mslot]
        mdev = self._meta_dev[mslot]
        packed = array.array("i", spans_flat)
        packed.extend(positions)
        packed.extend(sources)
        self._meta_np[mslot][:total] = packed
        with torch.cuda.stream(self.transfer_stream):
            use_ev = self._meta_use_events[mslot]
            if use_ev is not None:
                self.transfer_stream.wait_event(use_ev)
            mdev[:total].copy_(mhost[:total], non_blocking=True)
            meta_ev = self.transfer_stream.record_event()
        self._meta_events[mslot] = meta_ev
        self._last_meta_slot = mslot
        span_tensor = mdev[: 3 * n_spans].view(n_spans, 3)
        dst_tensor = mdev[3 * n_spans : 3 * n_spans + n]
        src_tensor = mdev[3 * n_spans + n : total]
        if not missing:
            self.record_routes(mtp, n, hits, 0, 0)

            def ready_hit():
                torch.cuda.current_stream().wait_event(meta_ev)
                return bank, span_tensor, dst_tensor, src_tensor, pack_size

            return ready_hit

        spill_ev = None
        spill = None
        layer_waited = False
        if previous and 2 * len(missing) <= len(stage):
            spill = stage[len(missing) : 2 * len(missing)]
            with torch.cuda.stream(self.transfer_stream):
                prev_done = self.layer_done.get(key)
                if prev_done is not None:
                    self.transfer_stream.wait_event(prev_done)
                layer_waited = True
                for i, (_, row) in enumerate(missing):
                    if row in previous:
                        spill[i].copy_(bank[row], non_blocking=True)
                spill_ev = self.transfer_stream.record_event()

        def ready():
            wait = time.perf_counter()
            try:
                if previous and spill_ev is None:
                    prev_done = self.layer_done.get(key)
                    if prev_done is not None:
                        prev_done.synchronize()
                    # A warm block is still being copied into the staging ring by
                    # a pool job. Finish those copies before reusing its host memory
                    # for an evicted GPU row. Disk jobs for cold rows may continue.
                    if warm_blocks:
                        for fut, (a, _) in jobs.items():
                            if a in warm_indices:
                                fut.result()
                    free = list(warm_blocks)
                    for _, row in missing:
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
                            block.copy_(bank[row])
                            self.ram[slot_of(layer, previous[row], mtp)] = block

                with torch.cuda.stream(self.transfer_stream):
                    if not layer_waited:
                        prev_done = self.layer_done.get(key)
                        if prev_done is not None:
                            self.transfer_stream.wait_event(prev_done)
                    if len(jobs) == 1:
                        fut, (a, b) = next(iter(jobs.items()))
                        fut.result()
                        for i in range(a, b):
                            bank[missing[i][1]].copy_(stage[i], non_blocking=True)
                    else:
                        for fut in as_completed(jobs):
                            fut.result()
                            a, b = jobs[fut]
                            for i in range(a, b):
                                bank[missing[i][1]].copy_(stage[i], non_blocking=True)
                    dma_ev = self.transfer_stream.record_event()
                self.events[ring_id] = dma_ev
                torch.cuda.current_stream().wait_event(dma_ev)

                if spill_ev is not None:
                    free = list(warm_blocks)
                    evict_pairs = []
                    evict_slots = []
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
                            slot = slot_of(layer, previous[row], mtp)
                            self.ram[slot] = block
                            evict_pairs.append((block, spill[i]))
                            evict_slots.append(slot)
                    if evict_pairs:
                        evict_fut = self.copy_pool.submit(self._finish_evicts, spill_ev, evict_pairs)
                        self.ring_evicts[ring_id] = evict_fut
                        for slot in evict_slots:
                            self.ram_pending[slot] = evict_fut
            except BaseException:
                self._abort_decode(lru, jobs)
                raise
            self.stats["host_wait_s"] += time.perf_counter() - wait
            return bank, span_tensor, dst_tensor, src_tensor, pack_size

        return ready

    def schedule(self, layer, ids, mtp):
        if self.ram_pending:
            self.drain_evicts()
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
