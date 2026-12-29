"""Offline GPU parity checks for the fused decode kernels and expert paths.

Run this only while the model server is idle or stopped. The checks use a few
expert records and small synthetic activations; they do not load a full model.
"""

import argparse
from pathlib import Path

import torch

import doit_dt
from doit_dt.format import record_bytes
from doit_dt.reader import Part
from doit_runtime import model as model_runtime
from doit_runtime.kernels import Wave32


BF = torch.bfloat16
ROOT = Path(__file__).resolve().parent


def reference_norm(x, weight, eps=1e-5):
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight
    ).to(BF)


def check_fused(kernel):
    torch.manual_seed(20261229)
    device = "cuda"

    m, d = 3, 1024
    base = torch.randn((m, d), device=device, dtype=torch.float32)
    expanded = base[:, None, :].expand(-1, 3, -1)
    coeff = torch.randn(3, device=device, dtype=torch.float32)
    weight = torch.randn(d, device=device, dtype=BF)
    got = kernel.read_streams_norm(expanded, coeff, weight)
    ref = reference_norm((expanded * coeff[None, :, None]).sum(1), weight)
    torch.testing.assert_close(got, ref, atol=0.02, rtol=0.02)
    contiguous = expanded.contiguous()
    got = kernel.read_streams_norm(contiguous, coeff, weight)
    torch.testing.assert_close(got, ref, atol=0.02, rtol=0.02)
    print("read_streams_norm OK")

    xb = torch.randn((5, d), device=device, dtype=BF)
    torch.testing.assert_close(kernel.rms_norm(xb, weight), reference_norm(xb, weight), atol=0.02, rtol=0.02)
    xf = torch.randn((5, d), device=device, dtype=torch.float32)
    torch.testing.assert_close(kernel.rms_norm(xf, weight), reference_norm(xf, weight), atol=0.02, rtol=0.02)
    noncontiguous = torch.randn((5, 2 * d), device=device, dtype=BF)[:, ::2]
    torch.testing.assert_close(
        kernel.rms_norm(noncontiguous, weight),
        reference_norm(noncontiguous, weight),
        atol=0.02,
        rtol=0.02,
    )
    print("rms_norm OK")

    retain = torch.rand(3, device=device, dtype=torch.float32)
    alpha = torch.rand(3, device=device, dtype=torch.float32)
    y1 = torch.randn((m, d), device=device, dtype=BF)
    y2 = torch.randn((m, d), device=device, dtype=BF)
    for add in (None, y2):
        ref = expanded * retain[None, :, None] + (
            y1.float() + (add.float() if add is not None else 0)
        )[:, None, :] * alpha[None, :, None]
        got = kernel.write_streams(expanded, retain, alpha, y1, add)
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
        live = expanded.contiguous()
        expected = ref.clone()
        got = kernel.write_streams(live, retain, alpha, y1, add)
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    print("write_streams_bf16 OK")

    a = torch.randn((4, 512), device=device, dtype=BF)
    ref = (16 * torch.tanh(a.float() / 16).relu()).square().to(BF)
    torch.testing.assert_close(kernel.dense_act(a), ref, atol=0.02, rtol=0.02)
    print("dense_act OK")

    heads = 24
    hidden = 128
    w = {
        "_qkv": torch.randn((heads * 772, hidden), device=device, dtype=BF) * 0.05,
        "_conv": torch.randn((heads * 704, 4), device=device, dtype=torch.float32) * 0.2,
        "_expA": torch.rand(heads, device=device, dtype=torch.float32) * 0.2 + 0.01,
        "_dt_bias": torch.randn(heads, device=device, dtype=torch.float32) * 0.1,
        "_qkv_fused_bd": True,
        "attention.o_norm.weight": torch.randn(heads * 64, device=device, dtype=BF),
        "attention.wo.weight": torch.randn((hidden, heads * 64), device=device, dtype=BF) * 0.05,
    }

    def compare_gdp(x, prev_fast, prev_ref, checkpoint=False, cut=None):
        fast = model_runtime.gdp(x, w, prev_fast, checkpoint, kernel, cut)
        ref = model_runtime.gdp(x, w, prev_ref, checkpoint, None, cut)
        torch.testing.assert_close(fast[0], ref[0], atol=0.03, rtol=0.03)
        assert torch.equal(fast[1][0], ref[1][0])
        torch.testing.assert_close(fast[1][1], ref[1][1], atol=1e-5, rtol=1e-5)
        assert len(fast[2]) == len(ref[2])
        for (fp, fs), (rp, rs) in zip(fast[2], ref[2]):
            assert torch.equal(fp, rp)
            torch.testing.assert_close(fs, rs, atol=1e-5, rtol=1e-5)
        return fast[1], ref[1]

    prev_fast = prev_ref = None
    for n, checkpoint in ((1, True), (4, True)):
        x = torch.randn((n, hidden), device=device, dtype=BF)
        prev_fast, prev_ref = compare_gdp(x, prev_fast, prev_ref, checkpoint=checkpoint)
    for n, cut in ((8, None), (8, 3)):
        x = torch.randn((n, hidden), device=device, dtype=BF)
        compare_gdp(x, None, None, cut=cut)
    print("gdp_prep/gdp/gdp_gate_norm OK")

    w_out = torch.randn((2048, 3072), device=device, dtype=BF) * 0.05
    head = kernel.quantize_draft_head(w_out)
    for thinking, row in ((False, 1234), (True, 35), (False, 2)):
        x = w_out[row : row + 1].clone()
        got = kernel.draft_argmax(head, w_out, x, thinking)
        logits = torch.nn.functional.linear(x, w_out).float()[0]
        scores = logits.clone()
        scores[:2] = -torch.inf
        scores[3:1000] = -torch.inf
        if thinking:
            scores[35] = logits[35]
        ref = int(scores.argmax().item())
        if got != ref:
            raise AssertionError(f"draft argmax {got} != {ref} (thinking={thinking})")
    print("draft INT4 scan and BF16 rerank OK")


def check_experts(folder, name, bits, kernel):
    torch.manual_seed(20261229 + bits)
    with Part(folder, "experts", bits) as part:
        stride = record_bytes(bits, part.version, part.layout or None)
        rows = []
        for expert in range(4):
            rows.append(torch.frombuffer(part.expert(5, expert), dtype=torch.uint8).clone())
        bank = torch.stack(rows).to("cuda")
    latent_width = kernel._latent
    weight = torch.randn(latent_width, device="cuda", dtype=BF)
    ids = torch.tensor(
        [
            [0, 1, 2, 3, 0, 1, 2, 3, 0, 1],
            [1, 0, 3, 2, 1, 0, 3, 2, 1, 0],
            [2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            [3, 2, 1, 0, 3, 2, 1, 0, 3, 2],
        ],
        device="cuda",
        dtype=torch.int64,
    )
    for m in (1, 4):
        route_ids = ids[:m]
        latent = torch.randn((m, latent_width), device="cuda", dtype=BF)
        probs = torch.softmax(torch.randn((m, 10), device="cuda", dtype=torch.float32), -1)
        reference_pairs = kernel(
            bank,
            route_ids.flatten().to(torch.int32),
            latent.float().repeat_interleave(10, dim=0),
            grouped=True,
        ).view(m, 10, latent_width)
        reference = reference_norm((reference_pairs * probs[:, :, None]).sum(1), weight)
        spans, src, dst = kernel.pack_routes(route_ids)
        got = kernel.moe_decode(bank, spans, src, dst, route_ids.numel(), latent, probs, weight)
        torch.testing.assert_close(got, reference, atol=0.03, rtol=0.03)
    print(f"experts {name} ({stride} B, M=1/4) OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT.parent)
    ap.add_argument("--skip-experts", action="store_true")
    args = ap.parse_args()
    doit_dt._variant = "nano"
    doit_dt._quant_bits = 0
    native = Wave32()
    check_fused(native)
    if args.skip_experts:
        return
    for bits, suffix in ((0, "Native"), (3, "Q3"), (2, "Q2"), (1, "Q1")):
        folder = args.root / f"NemoChonk-Nano-95B-A7B-Preview-DT-{suffix}"
        if not folder.is_dir():
            print(f"skip missing {folder}")
            continue
        with Part(folder, "experts", bits) as part:
            kernel = Wave32(bits, part.version, part.scale_escapes(), part.layout or None)
        check_experts(folder, suffix, bits, kernel)


if __name__ == "__main__":
    main()
