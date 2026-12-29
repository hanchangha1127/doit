"""Measure mixed GPU and host KV gathers with synthetic, reproducible key selections."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from doit_runtime.context import PAGE, TOP, History
from doit_runtime.kv import width


def host_roundtrip(history, ids):
    """Reference path from c92d2b7, including the original GPU to host copy."""
    size = width(history.bits)
    loc = ids.flatten().cpu()
    result = torch.empty((len(loc), 2 * size), dtype=history.pages[0][0].dtype)
    blocks = loc // PAGE
    for page in blocks.unique().tolist():
        where = (blocks == page).nonzero().flatten()
        data = history.pages[page][0]
        offset = (loc[where] % PAGE).to(data.device)
        result.index_copy_(0, where, data.index_select(0, offset).cpu())
    return result.to(ids.device).view(*ids.shape, 2 * size).split(size, -1)


def selection(n, queries, shared):
    # Keys are unique within a query. Individual queries may overlap beyond
    # the shared subset, especially when many keys fit on the first page.
    count = int(TOP * shared)
    order = torch.randperm(n)
    pool = order[count:]
    rows = [
        torch.cat((order[:count], pool[torch.randperm(len(pool))[: TOP - count]]))
        for _ in range(queries)
    ]
    return torch.stack(rows).to("cuda")


def compare(history, ids, rounds):
    paths = (host_roundtrip, History.gather)
    expected = paths[0](history, ids)
    actual = paths[1](history, ids)
    for x, y in zip(expected, actual, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    del expected, actual
    torch.cuda.synchronize()
    times = [[], []]
    for i in range(rounds):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            result = paths[j](history, ids)
            torch.cuda.synchronize()
            times[j].append((perf_counter() - start) * 1000)
            del result
    return [median(t) for t in times]


@torch.inference_mode()
def benchmark(bits, rounds):
    torch.manual_seed(1234)
    dtype = torch.bfloat16 if bits == 16 else torch.uint8
    for n in (PAGE + 1024, 2 * PAGE, 8 * PAGE):
        # Exercise the actual packed row sizes. The contents are synthetic
        # because this benchmark compares movement and ordering of raw rows.
        x = torch.randint(0, 125, (n, width(bits)), device="cuda", dtype=dtype)
        index = torch.zeros((n, 128), device="cuda", dtype=torch.bfloat16)
        history = History(bits=bits).extend(x, x + 1, index)
        del x, index
        for queries in (1, 4, 24):
            for shared in (0.0,) if queries == 1 else (0.0, 0.8):
                ids = selection(n, queries, shared)
                old, new = compare(history, ids, rounds)
                host = ids[ids >= PAGE]
                yield {
                    "kv_bits": bits,
                    "positions": n,
                    "queries": queries,
                    "shared_fraction": shared,
                    "requested_rows": ids.numel(),
                    "host_rows": host.numel(),
                    "distinct_host_rows": host.unique().numel(),
                    "reference_ms": round(old, 5),
                    "gather_ms": round(new, 5),
                    "speedup": round(old / new, 3),
                    "exact": True,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 1 or args.threads < 1 or args.output.exists():
        parser.error("Use positive rounds and threads and a new output file")
    torch.set_num_threads(args.threads)
    report = {
        "test": "Synthetic mixed KV gather only, median wall time with device synchronization",
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "threads": args.threads,
        "rounds": args.rounds,
        "seed": 1234,
        "keys_per_query": TOP,
        "page_rows": PAGE,
        "rows": [],
    }
    for bits in (16, 8, 4):
        rows = list(benchmark(bits, args.rounds))
        report["rows"].extend(rows)
        ratios = [row["speedup"] for row in rows]
        print(f"{bits} bits, {len(rows)} exact comparisons, median speedup {median(ratios):.2f}x")
    with args.output.open("x", encoding="utf8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
