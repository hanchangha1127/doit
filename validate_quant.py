"""Check the packed Nano encoder and both HIP expert paths against a NumPy decoder."""

import numpy as np
import torch
from doit_runtime.kernels import Wave32
from doit_dt.format import palettes, STRIDE, require
from quantize_nano import Encoder, NATIVE, Part, MX

N = 4096 * 768


def unpack(native, compressed, bits, check_optimal=True):
    book = np.asarray(palettes(bits), dtype=np.float32)
    g = 2 << bits
    for h, shape in enumerate(((4096, 768), (768, 4096))):
        raw = np.frombuffer(native, np.uint8).reshape(2, -1)[h]
        row = np.frombuffer(compressed, np.uint8).reshape(2, -1)[h]
        c = N * bits // 8
        p = row[c : c + N // (2 * g)]
        ids = np.stack((p & 15, p >> 4), axis=1).ravel()
        idx = np.unpackbits(row[:c], bitorder="little").reshape(-1, bits) @ (1 << np.arange(bits))
        if bits == 1:
            ids += np.unpackbits(row[N // 4 : N // 4 + N // 32], bitorder="little") * 16
            ids += np.repeat(np.unpackbits(row[N // 4 + N // 32 : -N // 32], bitorder="little"), 2) * 32
            v = book[ids] * np.where(idx.reshape(-1, g), np.float32(-1), np.float32(1))
        else:
            v = book[ids[:, None], idx.reshape(-1, g)]
        require(np.array_equal(raw[-N // 32 :], row[-N // 32 :]), "E8M0 scales changed")
        if check_optimal:
            for start in range(0, len(ids), len(ids) // 16):
                a = raw[start * g // 2 : (start + 256) * g // 2]
                x = MX[np.stack((a & 15, a >> 4), axis=1)].reshape(-1, g)
                if bits == 1:
                    best = (
                        ((np.abs(x[:, None, :]) - book) ** 2)
                        .sum(-1)
                        .reshape(-1, 2, 2, 32)
                        .min(3)
                        .sum(1)
                        .min(1)
                    )
                else:
                    best = ((x[:, None, :, None] - book[None, :, None, :]) ** 2).min(-1).sum(-1).min(-1)
                actual = ((x - v[start : start + 256]) ** 2).sum(-1)
                if bits == 1:
                    actual = actual.reshape(-1, 2).sum(1)
                np.testing.assert_allclose(actual, best, atol=0.00002, rtol=1e-5)
        scales = np.exp2(row[-N // 32 :].astype(np.float32) - 127)
        yield torch.from_numpy((v.reshape(-1, 32) * scales[:, None]).reshape(shape))


def validate(bits):
    with Part(NATIVE, "experts") as p:
        orig = p.expert(5, 0)
    raw = torch.frombuffer(orig, dtype=torch.uint8).view(1, STRIDE).cuda()
    packed = Encoder(bits)(raw)
    w1, w2 = unpack(orig, packed.cpu().numpy(), bits)
    dev = Wave32(bits)
    torch.manual_seed(23)
    x = torch.randn((4, 768))
    a = 16 * torch.tanh((x @ w1.T).relu() / 16)
    expected = a.square() @ w2.T
    ids = torch.zeros(4, dtype=torch.int32, device="cuda")
    spans = torch.tensor([[0, 0, 4]], dtype=torch.int32, device="cuda")
    errs = []
    for idx, span in ((ids, False), (spans, True)):
        y = dev(packed, idx, x.cuda(), grouped=True, packed_spans=span).cpu()
        err = float((expected - y).norm() / expected.norm())
        require(err < 1e-5, "GPU projection mismatch")
        errs.append(err)
    actual = dev(packed, torch.zeros(10, device="cuda", dtype=torch.int32), x[:1].cuda())[0, 0].cpu()
    require(float((expected[0] - actual).norm() / expected[0].norm()) < 1e-5, "Decode mismatch")
    # A Q worker must still dispatch the original Q4 path for native-sized MTP records.
    torch.testing.assert_close(
        dev(raw, ids, x.cuda(), grouped=True),
        Wave32(0)(raw, ids, x.cuda(), grouped=True),
        rtol=0,
        atol=0,
    )
    print(f"Q{bits}: packed and grouped relative L2 errors {errs}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for b in (3, 2, 1):
        validate(b)
