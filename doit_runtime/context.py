"""Causal Nano DSA. Full attention below top-k, then paged exact top-k on learned scores."""

import math
import torch
from torch.nn import functional as F
from .kv import pack, unpack, width

from .settings import CONTEXTS  # noqa: F401

TOP = 2048
PAGE = 16384


def _winners(scores):
    """Keep earlier positions first on exact ties, including across page merges."""
    # A masked suffix added by MTP must never change which tied keys survive.
    # Both the page input and equal-score runs in the merge are in position order.
    values, indices = scores.sort(dim=-1, descending=True, stable=True)
    return values[:, :TOP], indices[:, :TOP]


def _query_chunk(n, heads, indexed, elem_bytes=4):
    # Bound the temporary indexer matrix. Gathered attention also needs a
    # 2048-row KV buffer per query, so retain the smaller window on that path.
    if not indexed:
        return 24
    return max(1, min(256, (16 << 20) // (elem_bytes * heads * min(n, PAGE))))


class History:
    """Immutable cursor. Appends share full pages; a rejected draft is overwritten on the next append."""

    def __init__(self, n=0, pages=None, bits=16):
        self.n = n
        self.pages = [] if pages is None else pages
        self.bits = bits

    def extend(self, k, v, index):
        if k.shape != v.shape or k.shape[-1] != width(self.bits) or len(k) != len(index):
            raise ValueError("Incompatible KV page")
        pages = self.pages.copy()
        n = self.n
        pos = 0
        while pos < len(k):
            page, off = divmod(n, PAGE)
            count = min(PAGE - off, len(k) - pos)
            stop = off + count
            if page == len(pages) or stop > len(pages[page][0]):
                # PAGE still determines positions, placement and top-k groups.
                # Grow just the tail, leaving room for the first append past TOP.
                rows = min(PAGE, max(2 * TOP, 1 << (stop - 1).bit_length()))
                kv = torch.empty(
                    (rows, width(self.bits) * 2),
                    dtype=k.dtype,
                    device=k.device if page == 0 else "cpu",
                )
                idx = torch.empty((rows, 128), dtype=index.dtype, device=index.device)
                if page == len(pages):
                    pages.append((kv, idx))
                else:
                    # Copy committed rows only, including any packed KV scales.
                    old_kv, old_idx = pages[page]
                    kv[:off].copy_(old_kv[:off])
                    idx[:off].copy_(old_idx[:off])
                    pages[page] = (kv, idx)
            kv, idx = pages[page]
            sl = slice(pos, pos + count)
            idx[off:stop].copy_(index[sl])
            kv[off:stop].copy_(torch.cat((k[sl], v[sl]), 1))
            n += count
            pos += count
        return History(n, pages, self.bits)

    def previous(self, steps=1):
        if not 0 <= steps <= self.n:
            raise ValueError("Invalid attention rollback")
        length = self.n - steps
        return History(length, self.pages[: (length + PAGE - 1) // PAGE], self.bits)

    def snapshot(self):
        """Detach only committed rows of a single page from speculative writes."""
        if not 0 < self.n <= PAGE:
            raise ValueError("Only first-page prefix snapshots are supported")
        kv, index = self.pages[0]
        k, v = kv[:self.n].clone().chunk(2, dim=1)
        return k, v, index[:self.n].clone()

    def select(self, query, weight, reducer=None):
        # Never construct an attention matrix proportional to context squared.
        # Keep only page winners, then merge into a global top-k for each query.
        best, indices = None, None
        first_end = self.n - len(query) + 1
        use_fused = reducer is not None and query.is_cuda and query.dtype == torch.bfloat16
        ends = torch.arange(first_end, self.n + 1, device=query.device)
        for page, (_, idx) in enumerate(self.pages):
            base = page * PAGE
            length = min(self.n - base, PAGE)
            if length <= 0:
                break
            raw = (query.flatten(0, 1) @ idx[:length].T).view(len(query), query.shape[1], length)
            if use_fused and raw.dtype == torch.bfloat16:
                score = reducer(raw, weight, base, first_end)
            else:
                score = raw.float().relu_().mul_(weight[:, :, None]).sum(1)
                # Earlier pages are fully visible. Only the final query suffix needs masking.
                skip = max(0, first_end - base)
                if skip < length:
                    cols = torch.arange(base + skip, base + length, device=query.device)
                    score[:, skip:].masked_fill_(cols[None, :] >= ends[:, None], -torch.inf)
            vals, ids = _winners(score)
            ids += base
            if best is None:
                best, indices = vals, ids
            else:
                best, ix = _winners(torch.cat((best, vals), 1))
                indices = torch.cat((indices, ids), 1).gather(1, ix)
        return indices, best.isfinite()

    def gather(self, ids):
        """Keep resident KV rows on the device, staging just the host selection."""
        size = width(self.bits)
        first = self.pages[0][0]
        flat = ids.flatten()
        shape = (*ids.shape, 2 * size)
        if self.n <= PAGE and first.device == ids.device:
            return first.index_select(0, flat).view(shape).split(size, -1)

        # Only the integer route list has to come back to the CPU. In a mixed
        # batch, fill GPU rows directly and overwrite the placeholders below.
        loc = flat.cpu()
        result = None
        resident = first.device == ids.device
        if resident:
            remote = (loc >= PAGE).nonzero().flatten()
            if not len(remote):
                return first.index_select(0, flat).view(shape).split(size, -1)
            if len(remote) < len(flat):
                result = first.index_select(0, flat.clamp_max(PAGE - 1))
                loc = loc.index_select(0, remote)

        # With one host page a single gather is cheaper than sorting. For
        # multiple pages group identical indices so each host row crosses the
        # bus once, even when many adjacent queries select the same keys.
        start_page = int(resident)
        inverse = None
        if self.n <= (start_page + 1) * PAGE:
            rows = loc
            runs = [(start_page, len(rows))]
        else:
            rows, inverse = loc.unique(sorted=True, return_inverse=True)
            groups, counts = (rows // PAGE).unique_consecutive(return_counts=True)
            runs = zip(groups.tolist(), counts.tolist(), strict=True)
        host = torch.empty((len(rows), 2 * size), dtype=first.dtype, device="cpu",
                           pin_memory=ids.is_cuda)
        start = 0
        for page, count in runs:
            stop = start + count
            offsets = rows[start:stop] - page * PAGE
            source = self.pages[page][0]
            if source.device.type == "cpu":
                torch.index_select(source, 0, offsets, out=host[start:stop])
            else:
                # A CPU caller can still request rows from the device page.
                host[start:stop].copy_(source.index_select(0, offsets.to(source.device)))
            start = stop
        stage = host.to(ids.device, non_blocking=True)
        if inverse is not None:
            stage = stage.index_select(0, inverse.to(ids.device))
        if result is not None:
            result.index_copy_(0, remote.to(ids.device), stage)
        else:
            result = stage
        return result.view(shape).split(size, -1)


def trim_attention(record, steps):
    if not steps:
        return record
    if isinstance(record, History):
        return record.previous(steps)
    return tuple(z[:-steps] for z in record)


def attend(x, q, k, v, w, prev):
    """Append every input. A draft replay can request just the last query or no output."""
    # Only the first 2048 positions have a completely dense causal key set.
    dense = TOP if prev is None else (TOP - len(prev[0]) if isinstance(prev, tuple) else 0)
    if 0 < dense < len(x) and q is not None and len(q) == len(x):
        first, state = attend(x[:dense], q[:dense], k[:dense], v[:dense], w, prev)
        rest, state = attend(x[dense:], q[dense:], k[dense:], v[dense:], w, state)
        return torch.cat((first, rest)), state

    def ln(t, name):
        w_key = "_idx_k_w" if name == "k_norm" else "_idx_q_w"
        b_key = "_idx_k_b" if name == "k_norm" else "_idx_q_b"
        if w_key in w:
            wt, bs = w[w_key], w[b_key]
        else:
            key = "attention.indexer." + name
            wt, bs = w[key + ".weight"].float(), w[key + ".bias"].float()
        return F.layer_norm(t.float(), (t.shape[-1],), wt, bs, eps=1e-6).to(x.dtype)

    def proj(t, name):
        return F.linear(t, w["attention.indexer." + name + ".weight"])

    bits = w.get("_kv_bits", 16)
    flash = w.get("_flash")
    if bits != 16 and w.get("_kv_pack") is not None:
        k, v = w["_kv_pack"](k, v, bits)
    else:
        k, v = pack(k, bits), pack(v, bits)
    index = ln(proj(x, "wk"), "k_norm")
    if (prev is None and len(x) <= TOP) or (
        isinstance(prev, tuple) and len(prev[0]) + len(x) <= TOP
    ):
        if prev:
            k, v, index = (torch.cat((old, new)) for old, new in zip(prev, (k, v, index)))
        elif bits == 16:
            k, v = k.contiguous(), v.contiguous()
        if q is None:
            return None, (k, v, index)
        if flash is not None:
            return flash(q, k, v, bits), (k, v, index)
        scores = (q @ unpack(k, bits).float().T) / 16.0
        if len(q) > 1:
            mask = torch.ones((len(q), len(k)), dtype=torch.bool, device=x.device).triu(
                1 + len(k) - len(q)
            )
            scores.masked_fill_(mask[:, None, :], -torch.inf)
        return (scores.softmax(-1) @ unpack(v, bits).float()).flatten(1), (k, v, index)
    if prev is None:
        prev = History(bits=bits)
    elif isinstance(prev, tuple):
        prev = History(bits=bits).extend(*prev)
    if prev.bits != bits:
        raise ValueError("Cannot share a prefix across KV formats")
    history = prev.extend(k, v, index)
    if q is None:
        return None, history
    if len(q) < len(x):
        x = x[-len(q):]
    query = proj(ln(x, "q_input_norm"), "wq_b").view(len(x), -1, 128)
    weights = proj(x, "weights_proj").float() / math.sqrt(128 * query.shape[1])
    reducer = w.get("_indexer_reduce")
    answers = []
    chunk = _query_chunk(
        history.n, query.shape[1], flash is not None and history.n <= PAGE,
        elem_bytes=2 if reducer is not None and query.dtype == torch.bfloat16 else 4,
    )
    for start in range(0, len(x), chunk):
        sl = slice(start, start + chunk)
        partial = History(history.n - len(x) + min(len(x), start + chunk), history.pages, bits)
        ids, valid = partial.select(query[sl], weights[sl], reducer=reducer)
        if flash is not None and partial.n <= PAGE:
            keys, values = partial.pages[0][0].split(width(bits), -1)
            answers.append(flash(q[sl], keys, values, bits, ids.masked_fill(~valid, -1)))
            continue
        keys, values = partial.gather(ids)
        if flash is not None:
            answers.append(
                flash(
                    q[sl],
                    keys.flatten(0, 1),
                    values.flatten(0, 1),
                    bits,
                    ids.masked_fill(~valid, -1),
                    gathered=True,
                )
            )
            continue
        score = (q[sl] @ unpack(keys, bits).float().transpose(1, 2)) / 16.0
        score.masked_fill_(~valid[:, None, :], -torch.inf)
        answers.append((score.softmax(-1) @ unpack(values, bits).float()).flatten(1))
    return torch.cat(answers).flatten(1), history
