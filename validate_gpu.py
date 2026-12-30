"""Offline GPU checks: do not run alongside a busy model server."""

import argparse
from doit_dt.__main__ import DEFAULT_DT

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", default=DEFAULT_DT)
folder = parser.parse_args().model_dir
import torch, time
from doit_runtime.kernels import Wave32
from doit_runtime.context import History
from pathlib import Path
from doit_dt.reader import Part

torch.set_num_threads(4)
torch.manual_seed(100)
device = "cuda"
kernel = Wave32()
with Part(Path(folder), "experts") as part:
    w = torch.frombuffer(part.expert(5, 0), dtype=torch.uint8).to(device).view(1, -1)
x = torch.randn((2, 768), device=device)
rows = torch.zeros(20, dtype=torch.int32, device=device)
normal = kernel(w, rows, x)
grouped = kernel(w, rows, x.repeat_interleave(10, dim=0), grouped=True)
torch.testing.assert_close(normal, grouped.view(2, 10, 768))
print("MXFP4 grouped OK")
packed_x = torch.randn((10, 768), device=device)
spans = torch.tensor([[0, 0, 4], [0, 4, 1], [0, 5, 2], [0, 7, 3]], dtype=torch.int32, device=device)
packed = kernel(w, spans, packed_x, grouped=True, packed_spans=True)
single = kernel(w, rows[:10], packed_x, grouped=True)
torch.testing.assert_close(packed, single, atol=1e-5, rtol=1e-5)
print("MXFP4 grouped 1/2/3/4 reuse OK")
for pack in (8, 16):
    wide_x = torch.randn((16, 768), device=device)
    wide_spans = torch.tensor([[0, 0, pack], [0, pack, 16 - pack]], dtype=torch.int32, device=device)
    wide = kernel(w, wide_spans, wide_x, grouped=True, packed_spans=True, pack_size=pack)
    reference = kernel(w, rows[:16], wide_x, grouped=True)
    torch.testing.assert_close(wide, reference, atol=1e-5, rtol=1e-5)
print("MXFP4 grouped 8/16 route reuse OK")
q = torch.nn.functional.normalize(torch.randn(96, 24, 128, device=device), dim=-1)
k = torch.nn.functional.normalize(torch.randn(96, 24, 3, 128, device=device), dim=-1)
v = torch.randn(96, 24, 3, 64, device=device)
beta = torch.rand(96, 24, 3, device=device)
decay = torch.rand(96, 24, device=device)
s = torch.zeros(24, 128, 64, device=device)
for n in range(2, 5):
    batch, snapshots = kernel.gdp(q[:n], k[:n], v[:n], beta[:n], decay[:n], s, capture=True)
    for prefix in range(1, n + 1):
        expected, standard = kernel.gdp(
            q[:prefix], k[:prefix], v[:prefix], beta[:prefix], decay[:prefix], s
        )
        torch.testing.assert_close(standard, snapshots[prefix - 1], atol=0, rtol=0)
        torch.testing.assert_close(expected, batch[:prefix], atol=0, rtol=0)
print("All MTP GDP cursors match non-speculative path exactly")
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(20):
    y, out = kernel.gdp(q, k, v, beta, decay, s)
torch.cuda.synchronize()
print("Fused 96 tokens ms", (time.perf_counter() - t) * 50)
t = time.perf_counter()
ys = []
for i in range(96):
    s = s * decay[i, :, None, None]
    for j in range(3):
        key = k[i, :, j]
        err = v[i, :, j] - (s * key[:, :, None]).sum(1)
        s = s + key[:, :, None] * (err * beta[i, :, j, None])[:, None, :]
    ys.append((s * q[i, :, :, None]).sum(1))
torch.cuda.synchronize()
print("Eager ms", (time.perf_counter() - t) * 1000)
torch.testing.assert_close(s, out, atol=1e-5, rtol=1e-5)
print("Max error", (y - torch.stack(ys)).abs().max().item(), (s - out).abs().max().item())
torch.testing.assert_close(y, torch.stack(ys), atol=1e-5, rtol=1e-5)
query = torch.randn((2, 4, 128), device=device, dtype=torch.bfloat16)
weight = torch.randn(2, 4, device=device)
history = History()
for i in range(64):
    z = torch.randn(16384, 256, dtype=torch.bfloat16)
    k2 = torch.randn(16384, 128, dtype=torch.bfloat16, device=device)
    history = history.extend(z, z, k2)
    if i + 1 in [1, 2, 4, 8, 16, 32, 64]:
        ids, valid = history.select(query, weight)
        a, b = history.gather(ids)
        assert torch.equal(a, b) and valid.all() and ids[0].max() < history.n - 1
        print(history.n, ids.shape, valid.sum().item())

# The fused BF16 indexer reduction must preserve top-k order and causal masking.
torch.manual_seed(101)
for length in (16384 + 17, 2 * 16384 + 17):
    query = torch.randn((3, 4, 128), device=device, dtype=torch.bfloat16)
    weight = torch.randn(3, 4, device=device)
    index = torch.randn(length, 128, device=device, dtype=torch.bfloat16)
    kv = torch.zeros(length, 256, device=device, dtype=torch.bfloat16)
    state = History().extend(kv, kv, index)
    ref_ids, ref_valid = state.select(query, weight)
    ids, valid = state.select(query, weight, reducer=kernel.indexer_reduce)
    assert torch.equal(ids, ref_ids) and torch.equal(valid, ref_valid)
print("Fused BF16 indexer reduction matches paged reference order and masking")
