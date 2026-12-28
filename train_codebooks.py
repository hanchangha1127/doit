"""Reproduce the fixed Nano expert palettes from deterministic native weight samples."""

import argparse
from pathlib import Path
import numpy as np

from doit_dt.format import COMPONENTS, LAYERS, expert_offset, PER_LAYER
from doit_dt.reader import Part

MX = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def samples(folder):
    rng = np.random.default_rng(20261228)
    blocks = []
    with Part(folder, "experts") as part:
        for layer in range(len(LAYERS)):
            for i in rng.choice(PER_LAYER, 4, replace=False):
                for _, _, offset in COMPONENTS[::2]:
                    start = (
                        expert_offset(layer * PER_LAYER + int(i))
                        + offset
                        + 4096 * rng.integers(0, 380).item()
                    )
                    part.fp.seek(start)
                    blocks.append(part.fp.read(4096))
    buf = np.frombuffer(b"".join(blocks), dtype=np.uint8)
    return np.stack([buf & 15, buf >> 4], axis=1).flatten()


def magnitude_book(codes):
    # One sign per value, one shared 5-bit magnitude-vector index per four.
    rows = (codes.reshape(-1, 4) & 7).astype(np.int32)
    key = rows @ np.array([1, 8, 64, 512])
    count = np.bincount(key, minlength=4096)
    data = MX[(np.arange(4096)[:, None] >> np.array([0, 3, 6, 9])) & 7].astype(float)
    best = np.inf
    rng = np.random.default_rng(1701)
    for _ in range(8):
        loss = np.ones(len(data))
        centers = []
        for j in range(32):
            p = loss * count
            c = data[rng.choice(len(data), p=p / p.sum())]
            centers.append(c)
            err = ((data - c) ** 2).sum(1)
            loss = np.minimum(loss, err) if j else err
        centers = np.array(centers)
        for _ in range(45):
            dist = (centers**2).sum(1) - 2 * data @ centers.T
            ids = dist.argmin(1)
            pop = np.bincount(ids, count, minlength=32)
            centers = np.array(
                [np.bincount(ids, col * count, minlength=32) for col in data.T]
            ).T / np.maximum(pop[:, None], 1)
        ratio = (count @ ((data - centers[ids]) ** 2).sum(1)) / (count @ (data**2).sum(1))
        if ratio < best:
            best = ratio
            book = centers / np.sqrt(1 - ratio)
    print(f"Q1 vector magnitude relative squared error {best:.5f}", flush=True)
    # A shared bit selects one of two magnitude tables per eight values.
    # Alternate between assigning pairs to the cheaper table and refitting it.
    pairs = key.reshape(-1, 2)
    base = book * np.sqrt(1 - best)
    best_pair = np.inf
    for _ in range(5):
        centers = np.stack([base, base[rng.permutation(32)][:, rng.permutation(4)]])
        for _ in range(34):
            dist = ((data[:, None, None, :] - centers[None]) ** 2).sum(-1)
            ids = dist.argmin(2)
            loss = dist.min(2)[pairs].sum(1)
            labels = loss.argmin(1)
            ratio = loss.min(1).sum() / (count @ (data**2).sum(1))
            if ratio < best_pair:
                best_pair = ratio
                pair_book = centers.copy()
            for label in range(2):
                weight = np.bincount(pairs[labels == label].flatten(), minlength=len(data))
                idx = ids[:, label]
                pop = np.bincount(idx, weight, minlength=32)
                means = np.array([np.bincount(idx, col * weight, minlength=32) for col in data.T]).T
                active = pop > 0
                centers[label, active] = means[active] / pop[active, None]
    print(f"Q1 paired magnitude relative squared error {best_pair:.5f}", flush=True)
    return np.round(pair_book.reshape(-1, 4) / np.sqrt(1 - best_pair), 6).tolist()


def train(codes, bits):
    if bits == 1:
        return magnitude_book(codes)
    # Minimize the squared reconstruction loss of each block, tying mirror palettes.
    width = 2 << bits
    groups = codes.reshape(-1, width)
    hist = np.zeros((len(groups), 16), np.float32)
    for col in groups.T:
        hist[np.arange(len(groups)), col] += 1
    # Seed each additional pair with an underrepresented block.
    rng = np.random.default_rng(379 + bits)
    book = []
    k = 1 << bits
    mirror = np.roll(np.arange(16), 8)
    remaining = np.ones(len(hist))
    for _ in range(8):
        h = hist[rng.choice(len(hist), p=remaining / remaining.sum())]
        levels = [np.average(MX, weights=h)]
        while len(levels) < k:
            d = ((MX[:, None] - levels) ** 2).min(1)
            levels.append(MX[(h * d).argmax()])
        book.append(sorted(levels))
        loss = ((MX[:, None] - levels) ** 2).min(1)
        remaining = np.minimum(
            remaining if len(book) > 1 else np.inf, np.minimum(hist @ loss, hist @ loss[mirror])
        )
    book = np.array(book, dtype="f")
    for step in range(65):
        full = np.vstack([book, -book[:, ::-1]])
        d = (full[:, :, None] - MX) ** 2
        best = d.argmin(1)
        costs = hist @ d.min(1).T
        idx = costs.argmin(1)
        counts = np.array([np.bincount(idx, col, minlength=16) for col in hist.T]).T
        counts = counts[:8] + np.roll(counts[8:], 8, axis=1)
        for r in range(8):
            for j in range(book.shape[1]):
                w = counts[r] * (best[r] == j)
                if w.sum():
                    book[r, j] = np.average(MX, weights=w)
                else:
                    book[r, j] = MX[(counts[r] * d[r].min(0)).argmax()]
            book[r].sort()
    mse = costs.min(1).sum() / (hist @ (MX**2)).sum()
    print(f"Q{bits} relative squared error {mse:.5f}", flush=True)
    # Match RMS for these nonlinear FFNs; plain least squares attenuates both projections.
    return np.round((full / np.sqrt(1 - mse)).astype(float), 6).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("native", type=Path)
    codes = samples(ap.parse_args().native)
    import json

    books = {str(bits): train(codes, bits) for bits in (3, 2, 1)}
    with Path("nano_books.json").open("x") as fp:
        json.dump(books, fp)
