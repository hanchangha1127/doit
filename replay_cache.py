"""Replay actual, grouped expert routes without loading the model."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from doit_runtime.policy import Residency
from doit_dt.format import STRIDE


def simulate(trace, capacity, policy):
    tables = defaultdict(lambda: Residency(capacity))
    reads = Counter()
    hits = total = 0
    for tag, phase, layer, ids in trace:
        rows, missing, h = tables[layer].reserve(ids, policy)
        total += len(ids)
        hits += h
        reads[tag] += len(missing)
    n = sum(reads.values())
    return {
        "slots": capacity,
        "policy": policy,
        "requests": total,
        "hits": hits,
        "hit_pct": round(100 * hits / total, 2),
        "reads": n,
        "bytes": n * STRIDE,
        "by_prompt": dict(reads),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    trace = [json.loads(s) for s in args.trace.read_text().splitlines()]
    rows = []
    for slots in (128, 160, 192):
        for policy in ("fifo", "lru", "freq", "fast", "recent", "balanced", "slow"):
            row = simulate(trace, slots, policy)
            rows.append(row)
            print(slots, policy, row["reads"], row["hit_pct"], row["by_prompt"])
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))
