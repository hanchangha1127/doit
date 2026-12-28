"""Offline rate-distortion experiments for Nano expert weight codebooks."""
import argparse
from pathlib import Path
import numpy as np
import torch

from doit_dt.format import LAYERS, PER_LAYER, STRIDE, expert_offset
from doit_dt.reader import Part
from train_codebooks import MX

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT.parent / "NemoChonk-Nano-95B-A7B-Preview-DT-Native"


def read_blocks(part, seed, experts_per_layer, blocks_per_expert, proj):
    rng = np.random.default_rng(seed)
    out_codes, out_scales = [], []
    for layer in range(len(LAYERS)):
        for ei in rng.choice(PER_LAYER, experts_per_layer, replace=False):
            base = expert_offset(layer * PER_LAYER + int(ei)) + proj * (STRIDE // 2)
            # 8192 bytes per projection block, 512 scale bytes.
            for bi in rng.choice(188, blocks_per_expert, replace=False):
                off = int(bi) * 8192
                part.fp.seek(base + off)
                raw = np.frombuffer(part.fp.read(8192), np.uint8)
                part.fp.seek(base + STRIDE // 2 - 98304 + off // 16)
                sc = np.frombuffer(part.fp.read(512), np.uint8)
                out_codes.append(np.stack((raw & 15, raw >> 4), axis=1).reshape(-1))
                out_scales.append(np.repeat(sc, 32))
    codes = np.concatenate(out_codes)
    scales = np.concatenate(out_scales).astype(np.float32)
    return codes, scales


def make_vectors(codes, scales, dim):
    mag = MX[:8][codes & 7].astype(np.float32)
    w = np.exp2(2 * (scales - 120)).astype(np.float32)
    # Each group of dim shares one scale because dim divides 32.
    return mag.reshape(-1, dim), np.repeat(w.reshape(-1, 32)[:, 0], 32 // dim)


def kmeans(X, W, K, seed, iters=25):
    x = torch.from_numpy(X).cuda()
    w = torch.from_numpy(W).cuda()
    rng = np.random.default_rng(seed)
    # Weighted k-means++ initialization on a representative subsample.
    take = min(len(X), 120000)
    idx = rng.choice(len(X), take, replace=False)
    xs = x[idx]
    ws = W[idx].astype(np.float64)
    first = rng.choice(take, p=ws / ws.sum())
    c = [xs[first].clone()]
    mind = ((xs - c[0]) ** 2).sum(1).cpu().numpy().astype(np.float64)
    for k in range(1, K):
        prob = ws * np.maximum(mind, 0)
        if not prob.sum():
            pick = rng.integers(take)
        else:
            pick = rng.choice(take, p=prob / prob.sum())
        v = xs[pick].clone()
        c.append(v)
        d = ((xs - v) ** 2).sum(1).cpu().numpy().astype(np.float64)
        mind = np.minimum(mind, d)
    c = torch.stack(c)
    for it in range(iters):
        dist = torch.cat([(t.square().sum(1)[:, None] - 2 * t @ c.T + c.square().sum(1)[None, :]).argmin(1) for t in x.split(8192)])
        pop = torch.zeros(K, device="cuda")
        sums = torch.zeros((K, X.shape[1]), device="cuda")
        pop.scatter_add_(0, dist, w)
        sums.scatter_add_(0, dist.unsqueeze(1).expand(-1, X.shape[1]), x * w[:, None])
        ok = pop > 0
        c[ok] = sums[ok] / pop[ok, None]
        if (~ok).any():
            # Replace empty cells with weighted samples farthest from their nearest center.
            err = ((x - c[dist]) ** 2).sum(1) * w
            far = torch.topk(err, int((~ok).sum())).indices
            c[~ok] = x[far]
    return c.cpu().numpy()


def evaluate(X, W, c):
    x = torch.from_numpy(X).cuda()
    w = torch.from_numpy(W).cuda()
    c = torch.from_numpy(c).cuda()
    loss = 0.0
    for i in range(0, len(x), 8192):
        t=x[i:i + 8192]; ww=w[i:i + 8192]
        ids=(t.square().sum(1)[:, None] - 2 * t @ c.T + c.square().sum(1)[None, :]).argmin(1)
        loss += float((((t - c[ids]) ** 2).sum(-1) * ww).sum())
    norm = float((((x) ** 2).sum(-1) * w).sum())
    return loss / norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 9, 10])
    ap.add_argument("--classes", type=int, default=1)
    args = ap.parse_args()
    with Part(NATIVE, "experts") as p:
        for proj in (0, 1):
            codes, sc = read_blocks(p, 100 + proj, 10, 1, proj)
            X, W = make_vectors(codes, sc, args.dim)
            # split by layer/expert blocks: first half train, second half test
            n = len(X) // 2
            print(f"projection {proj}: {len(X)} groups, scale classes {np.unique(sc)[:10]}", flush=True)
            for bits in args.bits:
                c = kmeans(X[:n], W[:n], 1 << bits, 500 + bits + 20 * proj, iters=25)
                e = evaluate(X[n:], W[n:], c)
                print(f"dim{args.dim} bits{bits} proj{proj} weighted rel mse {e:.6f}", flush=True)


if __name__ == "__main__":
    main()
