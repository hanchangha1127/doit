"""Check native Flash expert, MQA, mixed KV and GDP in an isolated Flash process."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model-dir",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "NemoChonk-Flash-422B-A24B-Preview-DT-Native",
)
args = parser.parse_args()
import doit_dt

doit_dt._variant = "flash"
import torch
from doit_dt.reader import Part
from doit_runtime.kernels import Wave32
from doit_runtime.kv import unpack

k = Wave32()
torch.manual_seed(4)
with Part(args.model_dir, "experts") as p:
    w = torch.frombuffer(p.expert(23, 491), dtype=torch.uint8).to("cuda").view(1, -1)
    x = torch.randn((1, 1536), device="cuda") * 4
    out = k(w, torch.zeros(10, dtype=torch.int32, device="cuda"), x)

    def linear(v, offset, dim):
        b = w[0, offset : offset + 5505024].int()
        s = w[0, offset + 5505024 : offset + 5849088].float() - 127
        code = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
        )
        q = code[torch.stack((b & 15, b >> 4), dim=-1)].view(-1, 32) * torch.exp2(s)[:, None]
        return v @ q.view(-1, dim).T

    a = linear(x, 0, 1536)
    y = linear((16 * torch.tanh(a / 16).relu()).square(), 5849088, 7168)
    print("Flash expert 23.491 error", float((out[0] - y).abs().max()))
    torch.testing.assert_close(out[0], y.expand(10, -1), atol=0.0002, rtol=0.0005)
    spans = torch.tensor([[0, 0, 4], [0, 4, 2], [0, 6, 4]], dtype=torch.int32, device="cuda")
    batched = k(w, spans, x.repeat(10, 1), grouped=True, packed_spans=True)
    torch.testing.assert_close(batched, out[0], atol=0.0001, rtol=0.0005)
for bits in (16, 8, 4):
    q = torch.randn((6, 32, 256), device="cuda")
    a, b = [torch.randn(107, 256, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    ka, v = k.pack_kv(a, b, bits)
    y = k.flash(q, ka, v, bits)
    ref = (
        (q @ unpack(ka, bits).float().T / 16)
        .masked_fill(
            torch.ones(6, 107, device="cuda", dtype=torch.bool).triu(102)[:, None, :], -torch.inf
        )
        .softmax(-1)
        @ unpack(v, bits).float()
    ).flatten(1)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
    print("Flash MQA", bits, (ref - y).abs().max().item())
n = 4
q = torch.nn.functional.normalize(torch.randn(n, 40, 128, device="cuda"), dim=-1)
key = torch.nn.functional.normalize(torch.randn(n, 40, 3, 128, device="cuda"), dim=-1)
v = torch.randn(n, 40, 3, 64, device="cuda")
beta = torch.rand(n, 40, 3, device="cuda")
decay = torch.rand(n, 40, device="cuda")
s = torch.zeros(40, 128, 64, device="cuda")
y, steps = k.gdp(q, key, v, beta, decay, s, capture=True)
for i in range(n):
    s = s * decay[i, :, None, None]
    for j in range(3):
        kk = key[i, :, j]
        err = v[i, :, j] - (s * kk[:, :, None]).sum(1)
        s = s + kk[:, :, None] * (err * beta[i, :, j, None])[:, None, :]
    torch.testing.assert_close(steps[i], s, rtol=1e-5, atol=1e-5)
print("Flash 40-head GDP rollback OK")
for length in (1, 128, 512, 2048):
    joined = torch.randn(length + 3, 28160, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(28160, 4, device="cuda")
    ref = torch.nn.functional.silu((joined.float().unfold(0, 4, 1) * weights).sum(-1))
    out = k.convolution(joined, weights)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    print("Flash fused convolution", length, "max error", float((out - ref).abs().max()))
