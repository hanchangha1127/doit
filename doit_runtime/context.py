"""Causal Nano DSA. Full attention below top-k, then paged exact top-k on learned scores."""

import math
import torch
from torch.nn import functional as F
from .kv import pack, unpack, width

from .settings import CONTEXTS  # noqa: F401

TOP = 2048
PAGE = 16384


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
            if len(pages) == page:
                # Quantized rows retain their scales on either side of the page boundary.
                pages.append(
                    (
                        torch.empty(
                            (PAGE, width(self.bits) * 2),
                            dtype=k.dtype,
                            device=k.device if page == 0 else "cpu",
                        ),
                        torch.empty((PAGE, 128), dtype=index.dtype, device=index.device),
                    )
                )
            kv, idx = pages[page]
            sl = slice(pos, pos + count)
            idx[off : off + count].copy_(index[sl])
            kv[off : off + count].copy_(torch.cat((k[sl], v[sl]), 1))
            n += count
            pos += count
        return History(n, pages, self.bits)

    def previous(self, steps=1):
        if not 0 <= steps <= self.n:
            raise ValueError("Invalid attention rollback")
        length = self.n - steps
        return History(length, self.pages[: (length + PAGE - 1) // PAGE], self.bits)

    def select(self, query, weight):
        # Never construct an attention matrix proportional to context squared.
        # Keep only page winners, then merge into a global top-k for each query.
        best, indices = None, None
        ends = torch.arange(self.n - len(query) + 1, self.n + 1, device=query.device)
        for page, (_, idx) in enumerate(self.pages):
            base = page * PAGE
            length = min(self.n - base, PAGE)
            if length <= 0:
                break
            raw = (
                (query.flatten(0, 1) @ idx[:length].T).float().view(len(query), query.shape[1], length)
            )
            score = (raw.relu() * weight[:, :, None]).sum(1)
            mask = torch.arange(base, base + length, device=query.device)[None, :] >= ends[:, None]
            score.masked_fill_(mask, -torch.inf)
            vals, ids = score.topk(min(TOP, length), dim=-1)
            ids += base
            if best is None:
                best, indices = vals, ids
            else:
                best, ix = torch.cat((best, vals), 1).topk(TOP, dim=-1)
                indices = torch.cat((indices, ids), 1).gather(1, ix)
        return indices, best.isfinite()

    def gather(self, ids):
        size = width(self.bits)
        if self.n <= PAGE and self.pages[0][0].device == ids.device:
            return (
                self.pages[0][0]
                .index_select(0, ids.flatten())
                .view(*ids.shape, 2 * size)
                .split(size, -1)
            )
        loc = ids.flatten().cpu()
        result = torch.empty((len(loc), 2 * size), dtype=self.pages[0][0].dtype)
        blocks = loc // PAGE
        for group in blocks.unique().tolist():
            where = (blocks == group).nonzero().flatten()
            data = self.pages[group][0]
            result.index_copy_(
                0, where, data.index_select(0, (loc[where] % PAGE).to(data.device)).cpu()
            )
        return result.to(ids.device).view(*ids.shape, 2 * size).split(size, -1)


def trim_attention(record, steps):
    if not steps:
        return record
    if isinstance(record, History):
        return record.previous(steps)
    return tuple(z[:-steps] for z in record)


def attend(x, q, k, v, w, prev):
    # Only the first 2048 positions have a completely dense causal key set.
    if prev is None and len(x) > TOP:
        first, state = attend(x[:TOP], q[:TOP], k[:TOP], v[:TOP], w, None)
        rest, state = attend(x[TOP:], q[TOP:], k[TOP:], v[TOP:], w, state)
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
    if prev is None or isinstance(prev, tuple) and len(prev[0]) + len(x) <= TOP:
        if prev:
            k, v, index = (torch.cat((old, new)) for old, new in zip(prev, (k, v, index)))
        elif bits == 16:
            k, v = k.contiguous(), v.contiguous()
        if flash is not None:
            return flash(q, k, v, bits), (k, v, index)
        scores = (q @ unpack(k, bits).float().T) / 16.0
        if len(q) > 1:
            mask = torch.ones((len(q), len(k)), dtype=torch.bool, device=x.device).triu(
                1 + len(k) - len(q)
            )
            scores.masked_fill_(mask[:, None, :], -torch.inf)
        return (scores.softmax(-1) @ unpack(v, bits).float()).flatten(1), (k, v, index)
    if isinstance(prev, tuple):
        prev = History(bits=bits).extend(*prev)
    if prev.bits != bits:
        raise ValueError("Cannot share a prefix across KV formats")
    history = prev.extend(k, v, index)
    query = proj(ln(x, "q_input_norm"), "wq_b").view(len(x), -1, 128)
    weights = proj(x, "weights_proj").float() / math.sqrt(128 * query.shape[1])
    answers = []
    for start in range(0, len(x), 24):
        sl = slice(start, start + 24)
        partial = History(history.n - len(x) + min(len(x), start + 24), history.pages, bits)
        ids, valid = partial.select(query[sl], weights[sl])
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
