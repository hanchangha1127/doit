"""Validate PQ bit packing, scales and HIP expert kernels against a NumPy reconstruction."""
import argparse
import numpy as np
import torch
from compact_nano import expand_scales, N, SCALES
from doit_dt.format import half_bytes, SCALE_BYTES, pq_books, require
from doit_dt.reader import Part
from doit_runtime.kernels import Wave32


def unpack(raw, meta, escapes):
    layout = meta["projection_bits"]
    books = pq_books()
    out = []
    cursor = None
    off = 0
    for proj, b in enumerate(layout):
        hb = half_bytes(b)
        rec = np.frombuffer(raw[off:off + hb], np.uint8)
        off += hb
        units = N // 8
        signs = rec[:units]
        ids = np.zeros((units, 2), dtype=np.int64)
        if b:
            ib = rec[units:units + b * units // 4]
            bits = np.unpackbits(ib, bitorder="little").reshape(-1, 2 * b)
            powers = (1 << np.arange(b)).astype(np.int64)
            ids[:, 0] = bits[:, :b] @ powers
            ids[:, 1] = bits[:, b:] @ powers
        book = np.asarray(books[str(proj)][str(b)], dtype=np.float32)
        vec = book[ids].reshape(-1, 8)
        sign_bits = ((signs[:, None] >> np.arange(8)[None, :]) & 1).astype(bool)
        vec = np.where(sign_bits, -vec, vec).reshape(-1)
        if cursor is None:
            cursor = int.from_bytes(rec[-SCALE_BYTES + SCALES // 4 : -SCALE_BYTES + SCALES // 4 + 4], "little")
        scales, cursor = expand_scales(rec[-SCALE_BYTES:], escapes, cursor)
        scale = np.exp2(scales.astype(np.float32) - 127).repeat(32)
        require(len(vec) == len(scale), "Wrong vector/scale length")
        rows, cols = (4096, 768) if proj == 0 else (768, 4096)
        out.append((vec * scale).reshape(rows, cols))
    return out


def validate(folder, bits, expert=0):
    layout = tuple(pq_books() and ())
    with Part(folder, "experts", bits, 2) as p:
        layout = p.layout
        escapes = p.scale_escapes()
        raw = p.expert(5, expert)
        meta = p.meta
    w1, w2 = unpack(raw, meta, escapes)
    dev = Wave32(bits, 2, escapes, layout)
    torch.manual_seed(23)
    x = torch.randn((4, 768))
    z = x @ torch.from_numpy(w1).T
    a = 16 * torch.tanh(z.relu() / 16)
    expected = (a * a) @ torch.from_numpy(w2).T
    record = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(1, len(raw)).cuda()
    ids = torch.zeros(4, dtype=torch.int32, device="cuda")
    spans = torch.tensor([[0, 0, 4]], dtype=torch.int32, device="cuda")
    errs = []
    for idx, span in ((ids, False), (spans, True)):
        y = dev(record, idx, x.cuda(), grouped=True, packed_spans=span).cpu()
        err = float((expected - y).norm() / expected.norm())
        require(err < 2e-5, f"GPU projection mismatch {err}")
        errs.append(err)
    actual = dev(record, torch.zeros(10, dtype=torch.int32, device="cuda"), x[:1].cuda())[0, 0].cpu()
    require(float((expected[0] - actual).norm() / expected[0].norm()) < 2e-5, "Decode mismatch")
    print(f"layout {layout}: dense/grouped relative L2 errors {errs}; record {len(raw)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--bits", type=int, required=True)
    args = ap.parse_args()
    validate(args.folder, args.bits)
