"""Route an entire prompt tile, group by expert, and stream misses without polluting decode LRU."""

from collections import defaultdict
import torch
from doit_dt.format import STRIDE, slot_of, FLASH


class PackedTransferRing:
    """Host staging rings and two device banks overlap I/O, DMA and compute."""

    def __init__(self, cache, width):
        self.cache = cache
        self.width = width
        self.host = cache.ring
        self.transfer = torch.cuda.Stream()
        self.scratch = [
            torch.empty((width, STRIDE), device="cuda", dtype=torch.uint8) for _ in range(2)
        ]
        self.release = [None] * len(self.host)
        self.consumed = [None, None]
        self.cursor = 0

    def acquire(self, i):
        for event in (self.release[i], self.cache.events[i]):
            if event is not None:
                event.synchronize()
        self.release[i] = None
        self.cache.events[i] = None

    def copy(self, i, count, mtp):
        dev = self.cursor % 2
        self.cursor += 1
        bank = self.cache.stage(self.scratch[dev], mtp)
        host = self.cache.stage(self.host[i], mtp)
        with torch.cuda.stream(self.transfer):
            if self.consumed[dev] is not None:
                self.transfer.wait_event(self.consumed[dev])
            bank[:count].copy_(host[:count], non_blocking=True)
            event = self.transfer.record_event()
            self.release[i] = event
        return dev, bank, event


def group_plan(cache, layer, ids, mtp, latent, kernel):
    if hasattr(cache, "drain_evicts"):
        cache.drain_evicts()
    if FLASH and (layer, mtp) not in cache.direct:
        from .flash_stream import stream

        return stream(cache, layer, ids, mtp, latent, kernel)
    cache.pressure()
    key = (layer, mtp)
    cache.ensure(key)
    rows = cache.tables[key].order
    n = ids.numel()
    pairs = defaultdict(list)
    for p, i in enumerate(ids.flatten().tolist()):
        pairs[i].append(p)
    if cache.policy == "adaptive" and key not in cache.direct:
        cache.tables[key].observe_prompt(pairs)
    local, ram, cold = [], [], []
    for i in sorted(pairs):
        if i in rows:
            local.append(i)
        elif slot_of(layer, i, mtp) in cache.ram:
            ram.append(i)
        else:
            cold.append(i)
    stats = cache.stats
    cache.record_routes(mtp, n, sum(len(pairs[i]) for i in local), len(ram), len(cold))
    stats["group_savings"] += n - len(pairs)
    values = latent.float().contiguous()
    result = values.new_empty((n, values.shape[-1]))
    width = min(96, len(cache.ring[0]))
    # Begin SSD traffic first, with the hot rows already available for GPU execution.
    groups = [cold[i : i + width] for i in range(0, len(cold), width)] + [
        ram[i : i + width] for i in range(0, len(ram), width)
    ]
    if groups and not hasattr(cache, "packed_transfer"):
        cache.packed_transfer = PackedTransferRing(cache, width)
    transfer = getattr(cache, "packed_transfer", None)

    def submit(batch, ring):
        transfer.acquire(ring)
        stage = cache.stage(cache.ring[ring], mtp)[: len(batch)]
        jobs = []
        i = 0
        while i < len(batch):
            slot = slot_of(layer, batch[i], mtp)
            j = i + 1
            if slot in cache.ram:
                jobs.append(cache.pool.submit(cache._copy_host, stage[i], cache.ram[slot]))
            else:
                while j < len(batch) and batch[j] == batch[j - 1] + 1 and j - i < 4:
                    j += 1
                jobs.append(cache.pool.submit(cache._read, slot, stage[i:j].numpy()))
                stats["io_calls"] += 1
            i = j
        return ring, stage, jobs

    def apply(bank, group, hot):
        if not group:
            return
        positions = []
        sources = []
        slots = []
        routes = sum(len(pairs[i]) for i in group)
        preferred = getattr(cache, "pack_size", 4 if FLASH else 16)
        if preferred >= 16 and routes >= 12 * len(group):
            pack_size = 16
        elif preferred >= 8 and routes >= 5 * len(group):
            pack_size = 8
        elif routes >= 3 * len(group):
            pack_size = 4
        else:
            pack_size = 0
        pack = bool(pack_size)
        for s, i in enumerate(group):
            start = len(positions)
            positions.extend(pairs[i])
            sources.extend(p // 10 for p in pairs[i])
            row = rows[i] if hot else s
            if pack:
                slots.extend(
                    (row, j, min(pack_size, len(positions) - j))
                    for j in range(start, len(positions), pack_size)
                )
            else:
                slots.extend([row] * len(pairs[i]))
        dst = torch.tensor(positions, dtype=torch.int64, pin_memory=True).to(
            "cuda", non_blocking=True
        )
        idx = torch.tensor(slots, dtype=torch.int32, pin_memory=True).to(
            "cuda", non_blocking=True
        )
        src = torch.tensor(sources, dtype=torch.int64, pin_memory=True).to(
            "cuda", non_blocking=True
        )
        out = kernel(
            bank,
            idx,
            values.index_select(0, src),
            grouped=True,
            packed_spans=pack,
            pack_size=pack_size or 4,
        )
        result.index_copy_(0, dst, out)

    # Start all available staging buffers as soon as routing is known. Staging
    # and the main attention path are independent until routed outputs are needed.
    prefetch = min(len(cache.ring), getattr(cache, "prefetch", 2))
    pending = {
        j: submit(groups[j], j % len(cache.ring))
        for j in range(min(prefetch, len(groups)))
    }
    stats["scratch_groups"] += len(groups)

    def run():
        apply(cache.banks[key], local, True)
        compute = torch.cuda.current_stream()
        for j, batch in enumerate(groups):
            ring, stage, jobs = pending.pop(j)
            for future in jobs:
                future.result()
            dev, scratch, event = transfer.copy(ring, len(batch), mtp)
            compute.wait_event(event)
            apply(scratch, batch, False)
            transfer.consumed[dev] = compute.record_event()
            if j + prefetch < len(groups):
                nxt = j + prefetch
                pending[nxt] = submit(groups[nxt], nxt % len(cache.ring))
        return result.view(-1, 10, values.shape[-1])

    return run
