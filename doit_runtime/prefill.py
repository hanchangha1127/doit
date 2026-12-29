"""Route an entire prompt tile, group by expert, and stream misses without polluting decode LRU."""

from collections import defaultdict
from concurrent.futures import wait
from time import perf_counter
import torch
from doit_dt.format import STRIDE, slot_of, FLASH


def route_layout(group, pairs, resident, pack_size):
    """Pack local or staged rows, retaining the original top-10 route positions."""
    positions, rows = [], []
    for index, expert in enumerate(group):
        start = len(positions)
        positions.extend(pairs[expert])
        row = index if resident is None else resident[expert]
        if pack_size:
            end = len(positions)
            rows.extend((row, j, min(pack_size, end - j)) for j in range(start, end, pack_size))
        else:
            rows.extend([row] * len(pairs[expert]))
    return positions, rows


def apply_group(kernel, bank, group, pairs, resident, latent, result, preferred=None):
    if not group:
        return
    total = sum(len(pairs[i]) for i in group)
    fused = (
        preferred is None
        and total >= 3 * len(group)
        and bank.shape[1] in getattr(kernel, "prefill_fns", {})
        and latent.dtype == torch.bfloat16
        and latent.is_contiguous()
        and latent.data_ptr() % 16 == 0
    )
    if fused:
        pos, spans = route_layout(group, pairs, resident, 8)
        # Ship both arrays in a single small async transfer.
        meta = torch.empty(total + 3 * len(spans), dtype=torch.int32, pin_memory=True)
        cpu = meta.numpy()
        cpu[:total] = pos
        cpu[total:].reshape(-1, 3)[:] = spans
        meta = meta.to(latent.device, non_blocking=True)
        kernel.prefill_part(bank, meta[total:].view(-1, 3), meta[:total], latent, result)
        return

    preferred = preferred or (4 if FLASH else 16)
    if preferred >= 16 and total >= 12 * len(group):
        pack_size = 16
    elif preferred >= 8 and total >= 5 * len(group):
        pack_size = 8
    else:
        pack_size = 4 if total >= 3 * len(group) else 0
    pos, rows = route_layout(group, pairs, resident, pack_size)
    dst = torch.tensor(pos, dtype=torch.int64, pin_memory=True).to(latent.device, non_blocking=True)
    idx = torch.tensor(rows, dtype=torch.int32, pin_memory=True).to(latent.device, non_blocking=True)
    out = kernel(
        bank, idx, latent.index_select(0, dst // 10), grouped=True,
        packed_spans=bool(pack_size), pack_size=pack_size or 4,
    )
    result.index_copy_(0, dst, out)


class PackedTransferRing:
    """Host staging rings and two device banks overlap I/O, DMA and compute."""

    def __init__(self, cache, width):
        self.cache = cache
        self.width = width
        self.host = cache.ring
        self.transfer = torch.cuda.Stream()
        # Draft rows keep native precision. When no draft needs staging,
        # allocate both temporary banks at the smaller target record width.
        draft = (0, True)
        stride = STRIDE if draft in cache.banks and draft not in cache.direct else cache.main_stride
        self.scratch = [
            torch.empty((width, stride), device="cuda", dtype=torch.uint8) for _ in range(2)
        ]
        self.transfer.wait_stream(torch.cuda.current_stream())
        self.consumed = [None, None]
        self.cursor = 0

    def acquire(self, i):
        # Decode and prefill share the same pinned buffers, including short
        # final tiles that switch dispatch modes before the request ends.
        event = self.cache.events[i]
        if event is not None and not event.query():
            event.synchronize()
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
            self.cache.events[i] = event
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
    result = latent.new_empty((n, latent.shape[-1]), dtype=torch.float32)
    width = min(96, len(cache.ring[0]))
    # Begin SSD traffic first, with the hot rows already available for GPU execution.
    groups = [cold[i : i + width] for i in range(0, len(cold), width)] + [
        ram[i : i + width] for i in range(0, len(ram), width)
    ]
    transfer = getattr(cache, "packed_transfer", None)
    if groups and mtp and transfer is not None and transfer.scratch[0].shape[1] < STRIDE:
        # MTP may have been re-enabled after a cancelled quantized prompt.
        # Retire both banks before allocating wider native scratch.
        for event in transfer.consumed:
            if event is not None:
                event.synchronize()
        del cache.packed_transfer
        transfer = None
    if groups and transfer is None:
        transfer = cache.packed_transfer = PackedTransferRing(cache, width)

    def submit(batch, ring):
        transfer.acquire(ring)
        stage = cache.stage(cache.ring[ring], mtp)[: len(batch)]
        jobs = []
        i = 0
        while i < len(batch):
            slot = slot_of(layer, batch[i], mtp)
            j = i + 1
            if slot in cache.ram:
                jobs.append(cache.copy_pool.submit(cache._copy_host, stage[i], cache.ram[slot]))
            else:
                while j < len(batch) and batch[j] == batch[j - 1] + 1 and j - i < 4:
                    j += 1
                jobs.append(cache.pool.submit(cache._read, slot, stage[i:j].numpy()))
                stats["io_calls"] += 1
            i = j
        return ring, stage, jobs

    def apply(bank, group, hot):
        apply_group(
            kernel, bank, group, pairs, rows if hot else None,
            latent, result, getattr(cache, "pack_size", None),
        )

    # Start all available staging buffers as soon as routing is known. Staging
    # and the main attention path are independent until routed outputs are needed.
    prefetch = min(len(cache.ring), getattr(cache, "prefetch", 2))
    pending = {
        j: submit(groups[j], j % len(cache.ring))
        for j in range(min(prefetch, len(groups)))
    }
    stats["scratch_groups"] += len(groups)

    def run():
        try:
            apply(cache.banks[key], local, True)
            compute = torch.cuda.current_stream()
            for j, batch in enumerate(groups):
                ring, _stage, jobs = pending[j]
                start = perf_counter()
                for future in jobs:
                    future.result()
                stats["host_wait_s"] += perf_counter() - start
                del pending[j]
                dev, scratch, event = transfer.copy(ring, len(batch), mtp)
                compute.wait_event(event)
                apply(scratch, batch, False)
                transfer.consumed[dev] = compute.record_event()
                if j + prefetch < len(groups):
                    nxt = j + prefetch
                    pending[nxt] = submit(groups[nxt], nxt % len(cache.ring))
        except BaseException:
            # Do not let a failed prefill leave writers running into the next request.
            wait([future for _, _, jobs in pending.values() for future in jobs])
            torch.cuda.synchronize()
            raise
        return result.view(-1, 10, latent.shape[-1])

    return run
