"""Route an entire prompt tile, group by expert, and stream misses without polluting decode LRU."""

from collections import defaultdict
import torch
from doit_dt.format import STRIDE, slot_of, FLASH
from .cache import staging


def group_plan(cache, layer, ids, mtp, latent, kernel):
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
    if (cold or ram) and not hasattr(cache, "scratch"):
        cache.scratch = torch.empty((width, STRIDE), device="cuda", dtype=torch.uint8)
    # Begin SSD traffic first, with the hot rows already available for GPU execution.
    groups = [cold[i : i + width] for i in range(0, len(cold), width)] + [
        ram[i : i + width] for i in range(0, len(ram), width)
    ]

    def submit(batch):
        ring = cache.turn % 2
        cache.turn += 1
        stage = staging(cache.ring[ring], mtp)[: len(batch)]
        if cache.events[ring] is not None:
            cache.events[ring].synchronize()
        jobs = []
        i = 0
        while i < len(batch):
            slot = slot_of(layer, batch[i], mtp)
            j = i + 1
            if slot in cache.ram:
                jobs.append(
                    cache.pool.submit(
                        stage[i].numpy().__setitem__, slice(None), cache.ram[slot].numpy()
                    )
                )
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
        slots = []
        pack = sum(len(pairs[i]) for i in group) >= 3 * len(group)
        for s, i in enumerate(group):
            start = len(positions)
            positions.extend(pairs[i])
            row = rows[i] if hot else s
            if pack:
                slots.extend(
                    (row, j, min(4, len(positions) - j)) for j in range(start, len(positions), 4)
                )
            else:
                slots.extend([row] * len(pairs[i]))
        dst = torch.tensor(positions, dtype=torch.int64, device="cuda")
        idx = torch.tensor(slots, dtype=torch.int32, device="cuda")
        out = kernel(bank, idx, values.index_select(0, dst // 10), grouped=True, packed_spans=pack)
        result.index_copy_(0, dst, out)

    # Start both pinned buffers as soon as routing is known. Staging and the
    # main attention path are independent until the routed outputs are required.
    pending = [submit(group) for group in groups[:2]]

    def run():
        apply(cache.banks[key], local, True)
        for j, batch in enumerate(groups):
            ring, stage, jobs = pending[j]
            for future in jobs:
                future.result()
            scratch = staging(cache.scratch, mtp)
            scratch[: len(batch)].copy_(stage, non_blocking=True)
            cache.events[ring] = torch.cuda.current_stream().record_event()
            apply(scratch, batch, False)
            if j + 2 < len(groups):
                pending.append(submit(groups[j + 2]))
        return result.view(-1, 10, values.shape[-1])

    return run
