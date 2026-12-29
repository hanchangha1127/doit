"""Flash-only exact expert streaming. Deduplicate routes but never drop a selected expert."""

import array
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
        self.flat_bufs = cache.ring
        self.flat_len = len(cache.ring[0])
        total_flat = len(cache.ring) * self.flat_len
        self.flat_release = [None] * total_flat
        self.flat_retain = [None] * total_flat
        self.flat_buf_idx = 0
        self.flat_pos = 0
        self.mode = None
        self.host_draft = None
        self.transfer = torch.cuda.Stream()
        scratch_stride = cache.main_stride if (0, True) in cache.direct else STRIDE
        self.scratch = torch.empty((2, BATCH, scratch_stride), device="cuda", dtype=torch.uint8)
        self.transfer.wait_stream(torch.cuda.current_stream())
        self.release = [None] * len(self.host)
        self.retain_futs = [None] * len(self.host)
        self.consumed = [None, None]
        self.cursor = 0

    def drain_retain(self):
        for i, fut in enumerate(self.retain_futs):
            if fut is not None:
                fut.result()
                self.retain_futs[i] = None
        for i, fut in enumerate(self.flat_retain):
            if fut is not None:
                fut.result()
                self.flat_retain[i] = None

    def drain_all(self):
        self.drain_retain()
        for arr in (self.release, self.flat_release):
            for i, ev in enumerate(arr):
                if ev is not None:
                    if not ev.query():
                        ev.synchronize()
                    arr[i] = None

    def set_mode(self, mode):
        if self.mode is not None and self.mode != mode:
            self.drain_all()
        self.mode = mode

    def host_for(self, mtp):
        # Quantized Flash shrinks cache.ring to main_stride. Draft records still
        # use the fixed native STRIDE when MTP is not fully GPU-resident.
        if not mtp or self.cache.ring[0].shape[1] >= STRIDE:
            return self.host
        if self.host_draft is None:
            self.host_draft = [
                torch.empty((BATCH, STRIDE), dtype=torch.uint8, pin_memory=True)
                for _ in self.host
            ]
        return self.host_draft

    def acquire(self, i, mtp=False):
        rfut = self.retain_futs[i]
        if rfut is not None:
            rfut.result()
            self.retain_futs[i] = None
        ev = self.release[i]
        if ev is not None:
            if not ev.query():
                ev.synchronize()
            self.release[i] = None
        return self.host_for(mtp)[i]

    def alloc_flat(self, count, mtp):
        if self.flat_pos + count > self.flat_len:
            self.flat_buf_idx = (self.flat_buf_idx + 1) % len(self.flat_bufs)
            self.flat_pos = 0
        b = self.flat_buf_idx
        p = self.flat_pos
        self.flat_pos += count
        base = b * self.flat_len
        fidxs = list(range(base + p, base + p + count))
        for fi in fidxs:
            rfut = self.flat_retain[fi]
            if rfut is not None:
                rfut.result()
                self.flat_retain[fi] = None
            ev = self.flat_release[fi]
            if ev is not None:
                if not ev.query():
                    ev.synchronize()
                self.flat_release[fi] = None
        stage = self.cache.stage(self.flat_bufs[b], mtp)[p : p + count]
        return fidxs, stage

    def copy(self, index, count, mtp):
        device_index = self.cursor % 2
        self.cursor += 1
        bank = self.cache.stage(self.scratch[device_index], mtp)
        host = self.cache.stage(self.host_for(mtp)[index], mtp)
        with torch.cuda.stream(self.transfer):
            if self.consumed[device_index] is not None:
                self.transfer.wait_event(self.consumed[device_index])
            bank[:count].copy_(host[:count], non_blocking=True)
            event = self.transfer.record_event()
            self.release[index] = event
        return device_index, bank, event


def stream_decode(cache, layer, fetched, mtp, latent, probs, norm_weight, kernel):
    """Low-latency Flash decode path: overlap ids D2H, submit all cold/ram reads at once,
    drain completed reads greedily into double-buffered GPU scratch, and run expert_g32."""
    cache.pressure()
    key = (layer, mtp)
    cache.ensure(key)
    table = cache.tables[key]
    ev_host, n = fetched
    ev_host.synchronize()
    ids_list = cache._id_host[:n].tolist()
    pairs = {}
    for pos, i in enumerate(ids_list):
        lst = pairs.get(i)
        if lst is None:
            pairs[i] = [pos]
        else:
            lst.append(pos)
    local, ram, cold = [], [], []
    order = table.order
    ram_map = cache.ram
    for i in sorted(pairs):
        if i in order:
            local.append(i)
        elif slot_of(layer, i, mtp) in ram_map:
            ram.append(i)
        else:
            cold.append(i)
    stats = cache.stats
    cache.record_routes(mtp, n, sum(len(pairs[i]) for i in local), len(ram), len(cold))
    stats["group_savings"] += n - len(pairs)
    if not hasattr(cache, "transfer_ring"):
        cache.transfer_ring = TransferRing(cache)
    ring = cache.transfer_ring
    ring.set_mode("flat")
    retain = cache.flash_admission(layer, mtp, pairs, cold, ram)

    # Submit all cold SSD reads to the I/O pool first, and RAM memmoves to the dedicated copy pool
    # so fast 0.3ms host copies are never queued behind 7-10ms USB SSD reads!
    cold_jobs = {}  # future -> (experts_list, fidxs_list, host_views_list)
    ram_jobs = {}
    io_calls = 0
    for start, end in contiguous_runs(cold):
        cnt = end - start
        fidxs, stage = ring.alloc_flat(cnt, mtp)
        fut = cache.pool.submit(cache._read, slot_of(layer, cold[start], mtp), stage.numpy())
        cold_jobs[fut] = (cold[start:end], fidxs, [stage[j] for j in range(cnt)])
        io_calls += 1
    if io_calls:
        stats["io_calls"] = stats.get("io_calls", 0) + io_calls
    copy_pool = getattr(cache, "copy_pool", cache.pool)
    for e in ram:
        slot = slot_of(layer, e, mtp)
        cache._wait_ram_slot(slot)
        fidxs, stage = ring.alloc_flat(1, mtp)
        fut = copy_pool.submit(cache._copy_host, stage[0], ram_map[slot])
        ram_jobs[fut] = ([e], fidxs, [stage[0]])
    stats["scratch_groups"] += len(cold_jobs) + len(ram_jobs)

    def _pack_meta(group, resident=None):
        positions = []
        sources = []
        spans_flat = []
        for s, i in enumerate(group):
            poslist = pairs[i]
            start = len(positions)
            positions.extend(poslist)
            sources.extend(p // 10 for p in poslist)
            row = s if resident is None else resident[i]
            end = len(positions)
            for j in range(start, end, 4):
                spans_flat.append(row)
                spans_flat.append(j)
                rem = end - j
                spans_flat.append(4 if rem > 4 else rem)
        n_part = len(positions)
        n_spans = len(spans_flat) // 3
        total = len(spans_flat) + 2 * n_part
        mslot = cache._meta_turn & 7
        cache._meta_turn += 1
        mev = cache._meta_events[mslot]
        if mev is not None and not mev.query():
            mev.synchronize()
        packed = array.array("i", spans_flat)
        packed.extend(positions)
        packed.extend(sources)
        cache._meta_np[mslot][:total] = packed
        return mslot, n_spans, n_part, total

    def execute_local():
        if not local:
            return
        mslot, n_spans, n_part, total = _pack_meta(local, table.order)
        mhost = cache._meta_host[mslot]
        mdev = cache._meta_dev[mslot]
        with torch.cuda.stream(ring.transfer):
            use_ev = cache._meta_use_events[mslot]
            if use_ev is not None:
                ring.transfer.wait_event(use_ev)
            mdev[:total].copy_(mhost[:total], non_blocking=True)
            meta_ev = ring.transfer.record_event()
        cache._meta_events[mslot] = meta_ev
        compute = torch.cuda.current_stream()
        compute.wait_event(meta_ev)
        span_t = mdev[: 3 * n_spans].view(n_spans, 3)
        dst_t = mdev[3 * n_spans : 3 * n_spans + n_part]
        src_t = mdev[3 * n_spans + n_part : total]
        kernel.moe_decode_part(cache.banks[key], span_t, src_t, dst_t, n_part, latent)
        cache._meta_use_events[mslot] = compute.record_event()

    def run():
        pending_ram = dict(ram_jobs)
        pending_cold = dict(cold_jobs)
        compute = torch.cuda.current_stream()

        def dispatch_batch(batch_experts, batch_fidxs, batch_views):
            dev = ring.cursor % 2
            ring.cursor += 1
            bank = cache.stage(ring.scratch[dev], mtp)
            cnt = len(batch_views)
            mslot, n_spans, n_part, total = _pack_meta(batch_experts)
            mhost = cache._meta_host[mslot]
            mdev = cache._meta_dev[mslot]
            with torch.cuda.stream(ring.transfer):
                if ring.consumed[dev] is not None:
                    ring.transfer.wait_event(ring.consumed[dev])
                use_ev = cache._meta_use_events[mslot]
                if use_ev is not None:
                    ring.transfer.wait_event(use_ev)
                # Coalesce DMA into one transfer only when every batch row is strictly contiguous in one ring buffer.
                f0 = batch_fidxs[0]
                b0, p0 = divmod(f0, ring.flat_len)
                if (
                    cnt > 1
                    and p0 + cnt <= ring.flat_len
                    and all(batch_fidxs[k] == f0 + k for k in range(1, cnt))
                ):
                    src_slice = cache.stage(ring.flat_bufs[b0], mtp)[p0 : p0 + cnt]
                    bank[:cnt].copy_(src_slice, non_blocking=True)
                else:
                    for j, hview in enumerate(batch_views):
                        bank[j].copy_(hview, non_blocking=True)
                mdev[:total].copy_(mhost[:total], non_blocking=True)
                dma_ev = ring.transfer.record_event()
            cache._meta_events[mslot] = dma_ev
            for fi in batch_fidxs:
                ring.flat_release[fi] = dma_ev
            compute.wait_event(dma_ev)
            span_t = mdev[: 3 * n_spans].view(n_spans, 3)
            dst_t = mdev[3 * n_spans : 3 * n_spans + n_part]
            src_t = mdev[3 * n_spans + n_part : total]
            kernel.moe_decode_part(bank, span_t, src_t, dst_t, n_part, latent)
            if retain is not None:
                rfut = retain(batch_experts, batch_views, bank, async_pool=copy_pool)
                if rfut is not None:
                    for fi in batch_fidxs:
                        ring.flat_retain[fi] = rfut
            done_ev = compute.record_event()
            cache._meta_use_events[mslot] = done_ev
            ring.consumed[dev] = done_ev

        try:
            execute_local()
            # Drain fast RAM hits first in full BATCH-sized chunks while SSD reads keep running.
            while pending_ram:
                batch_experts, batch_fidxs, batch_views = [], [], []
                for f in list(pending_ram):
                    exps, fidxs, views = pending_ram[f]
                    if batch_experts and len(batch_experts) + len(exps) > BATCH:
                        break
                    del pending_ram[f]
                    f.result()
                    batch_experts.extend(exps)
                    batch_fidxs.extend(fidxs)
                    batch_views.extend(views)
                dispatch_batch(batch_experts, batch_fidxs, batch_views)

            # Drain cold reads in coalesced batches of 4 while plenty of work remains,
            # then switch to tail-drain (target=1) for the final <=4 experts so GPU
            # work overlaps with the last in-flight SSD reads and minimizes the
            # post-layer sync bubble before layer L+1's routing D2H.
            rem_experts = sum(len(v[0]) for v in pending_cold.values())
            while pending_cold:
                wait_t0 = perf_counter()
                target = 4 if rem_experts > 4 else 1
                done = [f for f in pending_cold if f.done()]
                ready_n = sum(len(pending_cold[f][0]) for f in done)
                while ready_n < target:
                    not_done = [f for f in pending_cold if not f.done()]
                    if not not_done:
                        break
                    newly_done, _ = wait(not_done, return_when=FIRST_COMPLETED)
                    done.extend(newly_done)
                    ready_n = sum(len(pending_cold[f][0]) for f in done)
                if len(done) > 1:
                    done.sort(key=lambda f: pending_cold[f][1][0])
                batch_experts, batch_fidxs, batch_views = [], [], []
                for f in done:
                    exps, fidxs, views = pending_cold[f]
                    if batch_experts and len(batch_experts) + len(exps) > BATCH:
                        continue
                    del pending_cold[f]
                    f.result()
                    batch_experts.extend(exps)
                    batch_fidxs.extend(fidxs)
                    batch_views.extend(views)
                rem_experts -= len(batch_experts)
                stats["host_wait_s"] += perf_counter() - wait_t0
                dispatch_batch(batch_experts, batch_fidxs, batch_views)
        except BaseException:
            leftover = list(pending_ram) + list(pending_cold)
            if leftover:
                wait(leftover)
            torch.cuda.synchronize()
            raise
        return kernel.moe_reduce_norm(len(latent), probs, norm_weight)

    return run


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
    ring.set_mode("chunk")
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
    host_bufs = ring.host_for(mtp)

    def feed():
        nonlocal next_group
        while free and next_group < len(groups):
            i = free.pop()
            buf = ring.acquire(i, mtp)
            stage = cache.stage(buf, mtp)
            group = groups[next_group]
            next_group += 1
            pending = []
            if group[0] in ram:
                cpool = getattr(cache, "copy_pool", cache.pool)
                for row, e in enumerate(group):
                    slot = slot_of(layer, e, mtp)
                    cache._wait_ram_slot(slot)
                    old = cache.ram[slot]
                    pending.append(
                        cpool.submit(cache._copy_host, stage[row], old)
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
                if retain is not None:
                    cpool = getattr(cache, "copy_pool", cache.pool)
                    rfut = retain(group, cache.stage(host_bufs[i], mtp), bank, async_pool=cpool)
                    if rfut is not None:
                        ring.retain_futs[i] = rfut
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
