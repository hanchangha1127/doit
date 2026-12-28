"""Flash-only exact expert streaming. Deduplicate routes but never drop a selected expert."""

from collections import defaultdict
from concurrent.futures import wait, FIRST_COMPLETED
from time import perf_counter

import torch

from doit_dt.format import STRIDE, slot_of

BATCH = 8


def contiguous_runs(ids, maximum=4):
    """Merge consecutive records without reading any gap."""
    i = 0
    while i < len(ids):
        j = i + 1
        while j < len(ids) and j - i < maximum and ids[j] == ids[j - 1] + 1:
            j += 1
        yield i, j
        i = j


def layout(group, pairs, resident=None):
    positions = []
    rows = []
    packed = sum(len(pairs[i]) for i in group) >= 3 * len(group)
    for s, i in enumerate(group):
        start = len(positions)
        positions.extend(pairs[i])
        row = s if resident is None else resident[i]
        if packed:
            rows.extend((row, j, min(4, len(positions) - j)) for j in range(start, len(positions), 4))
        else:
            rows.extend([row] * len(pairs[i]))
    return positions, rows, packed


class TransferRing:
    """Host readers can fill six slices while the GPU consumes two device slices."""

    def __init__(self, cache):
        self.cache = cache
        self.host = [
            buf[i : i + BATCH]
            for buf in cache.ring
            for i in range(0, len(buf) - BATCH + 1, BATCH)
        ]
        self.transfer = torch.cuda.Stream()
        self.scratch = torch.empty((2, BATCH, STRIDE), device="cuda", dtype=torch.uint8)
        self.transfer.wait_stream(torch.cuda.current_stream())
        self.release = [None] * len(self.host)
        self.consumed = [None, None]
        self.cursor = 0

    def acquire(self, i):
        if self.release[i] is not None:
            self.release[i].synchronize()
            self.release[i] = None
        return self.host[i]

    def copy(self, index, count, mtp):
        device_index = self.cursor % 2
        self.cursor += 1
        bank = self.cache.stage(self.scratch[device_index], mtp)
        host = self.cache.stage(self.host[index], mtp)
        with torch.cuda.stream(self.transfer):
            if self.consumed[device_index] is not None:
                self.transfer.wait_event(self.consumed[device_index])
            bank[:count].copy_(host[:count], non_blocking=True)
            event = self.transfer.record_event()
            self.release[index] = event
        return device_index, bank, event


def stream(cache, layer, ids, mtp, latent, kernel):
    cache.pressure()
    key = (layer, mtp)
    cache.ensure(key)
    table = cache.tables[key]
    pairs = defaultdict(list)
    for pos, i in enumerate(ids.flatten().tolist()):
        pairs[i].append(pos)
    local, ram, cold = [], [], []
    for i in sorted(pairs):
        if i in table.order:
            local.append(i)
        elif slot_of(layer, i, mtp) in cache.ram:
            ram.append(i)
        else:
            cold.append(i)
    stats = cache.stats
    cache.record_routes(mtp, ids.numel(), sum(len(pairs[i]) for i in local), len(ram), len(cold))
    stats["group_savings"] += ids.numel() - len(pairs)
    if not hasattr(cache, "transfer_ring"):
        cache.transfer_ring = TransferRing(cache)
    ring = cache.transfer_ring
    retain = cache.flash_admission(layer, mtp, pairs, cold, ram)
    values = latent.float().contiguous()
    result = values.new_empty((ids.numel(), values.shape[-1]))
    # Front-load two SSD batches, then run cached CPU rows while the disk is busy.
    cold_chunks = [cold[i : i + BATCH] for i in range(0, len(cold), BATCH)]
    warm_chunks = [ram[i : i + BATCH] for i in range(0, len(ram), BATCH)]
    groups = cold_chunks[:2] + warm_chunks + cold_chunks[2:]
    stats["scratch_groups"] += len(groups)
    waiting = {}
    free = list(range(len(ring.host) - 1, -1, -1))
    next_group = 0

    def feed():
        nonlocal next_group
        while free and next_group < len(groups):
            i = free.pop()
            buf = ring.acquire(i)
            stage = cache.stage(buf, mtp)
            group = groups[next_group]
            next_group += 1
            pending = []
            if group[0] in ram:
                for row, e in enumerate(group):
                    old = cache.ram[slot_of(layer, e, mtp)]
                    pending.append(
                        cache.pool.submit(cache._copy_host, stage[row], old)
                    )
            else:
                for start, end in contiguous_runs(group):
                    pending.append(
                        cache.pool.submit(
                            cache._read, slot_of(layer, group[start], mtp), stage[start:end].numpy()
                        )
                    )
                stats["io_calls"] += len(pending)
            waiting[i] = (group, pending)

    def execute(bank, group, resident=None):
        if not group:
            return
        pos, rows, packed = layout(group, pairs, resident)
        # Copy indices via pinned memory; constructing CUDA tensors directly from
        # Python lists introduces an implicit stream fence on every small batch.
        dst = torch.tensor(pos, dtype=torch.int64, pin_memory=True).to("cuda", non_blocking=True)
        idx = torch.tensor(rows, dtype=torch.int32, pin_memory=True).to("cuda", non_blocking=True)
        y = kernel(bank, idx, values.index_select(0, dst // 10), grouped=True, packed_spans=packed)
        result.index_copy_(0, dst, y)

    feed()

    def run():
        try:
            execute(cache.banks[key], local, table.order)
            while waiting:
                start = perf_counter()
                while True:
                    i = next(
                        (k for k, (_, jobs) in waiting.items() if all(f.done() for f in jobs)), None
                    )
                    if i is not None:
                        break
                    incomplete = [f for _, jobs in waiting.values() for f in jobs if not f.done()]
                    if incomplete:
                        wait(incomplete, return_when=FIRST_COMPLETED)
                group, jobs = waiting.pop(i)
                for job in jobs:
                    job.result()
                stats["host_wait_s"] += perf_counter() - start
                dev, bank, event = ring.copy(i, len(group), mtp)
                compute = torch.cuda.current_stream()
                compute.wait_event(event)
                execute(bank, group)
                retain(group, cache.stage(ring.host[i], mtp), bank)
                ring.consumed[dev] = compute.record_event()
                free.append(i)
                # Reuse other available buffers before waiting for this DMA.
                if next_group < len(groups):
                    feed()
        except BaseException:
            work = [f for _, jobs in waiting.values() for f in jobs]
            if work:
                wait(work)
            torch.cuda.synchronize()
            raise
        return result.view(-1, 10, values.shape[-1])

    return run
