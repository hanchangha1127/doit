"""Compare fused prompt routing with the original packed path on actual DT records."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

import doit_dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("nano", "flash"), default="nano")
    parser.add_argument("--bits", nargs="+", type=int, choices=(0, 1, 2, 3), default=[0, 3, 2, 1])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    doit_dt._variant = args.variant

    from doit_dt.reader import Part
    from doit_runtime.kernels import Wave32
    from doit_runtime.prefill import apply_group

    name = "Nano-95B-A7B" if args.variant == "nano" else "Flash-422B-A24B"
    torch.manual_seed(317)
    for bits in args.bits:
        suffix = f"Q{bits}" if bits else "Native"
        folder = args.root / f"NemoChonk-{name}-Preview-DT-{suffix}"
        with Part(folder, "experts", bits) as part:
            kernel = Wave32(bits, part.version, part.scale_escapes(), part.layout or None)
            records = [
                torch.frombuffer(part.expert(5, i), dtype=torch.uint8).clone()
                for i in (2, 5, 9, 7, 31, 15, 120, 111, 22, 30, 48, 92)
            ]
        bank = torch.stack(records).to("cuda")
        assert bank.shape[1] in kernel.prefill_fns
        width = kernel._latent
        group = list(range(len(bank)))
        slots = {i: (5 * i + 1) % len(group) for i in group}
        staged = bank[list(slots.values())]
        for tokens in (5, 11, 23, 64, 129):
            # Duplicate across tokens, never within a top-10. Include partial packs.
            ids = torch.rand(tokens, len(group)).topk(10).indices
            pairs = defaultdict(list)
            for position, expert in enumerate(ids.flatten().tolist()):
                pairs[expert].append(position)
            active = sorted(pairs)
            latent = torch.randn(tokens, width, dtype=torch.bfloat16, device="cuda")
            ref = torch.full((ids.numel(), width), torch.nan, dtype=torch.float32, device="cuda")
            actual = torch.full_like(ref, torch.nan)
            apply_group(kernel, bank, active, pairs, slots, latent, ref, preferred=16)
            apply_group(kernel, bank, active, pairs, slots, latent, actual)
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
            # Two independent transfers, with their own zero-based row maps.
            actual.fill_(torch.nan)
            for batch in (active[::2], active[1::2]):
                apply_group(kernel, staged[batch], batch, pairs, None, latent, actual)
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
        print(name, suffix, "prefill gather, scatter and staged tails match exactly", flush=True)
        del kernel, bank, staged


if __name__ == "__main__":
    with torch.inference_mode():
        main()
