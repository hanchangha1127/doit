"""Replay the fixed synthetic Nano trace on CPU. Run with python -B -S bench_cache_policy.py."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path

from doit_dt.format import PER_LAYER, STRIDE
from doit_runtime.budget import DRAFT, MAIN, allocate
from doit_runtime.policy import Residency

REPORTS = Path(__file__).resolve().parent / "reports"
TRACE_SHA256 = "05f4c5996eb78dd9bcb3b7771ccdcbd7a733a92231058c52ef0b1341a7111cfa"
CALIBRATION = ("math", "korean")
EVALUATION = ("code", "image")
STAGE_ROUTES = 120  # Default pinned transfer stage, 12 tokens at top-10 routing.
MODES = ("recorded", "historical_dispatch", "per_bank_distinct", "one_tile")
AVERAGES = (128, 192, 261)
CHECK_AVERAGES = (20, 24, 40, 41, 56, 57, *AVERAGES, 512)


def split_trace():
    # Only accept this synthetic fixture. In particular, never load the all-prompt warm.json.
    data = (REPORTS / "lru.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != TRACE_SHA256:
        raise ValueError("Expected the recorded synthetic reports/lru.jsonl")
    return split_prompts(map(json.loads, data.splitlines()))


def split_prompts(rows):
    prompts = {}
    for tag, phase, layer, ids in rows:
        prompts.setdefault(tag, []).append((phase, layer, ids))
    if tuple(prompts) != (*CALIBRATION, "code", "repeat", "image"):
        raise ValueError("Unexpected prompt order")
    if prompts["repeat"] != prompts["korean"]:
        raise ValueError("Expected repeat to duplicate the Korean routes")
    return tuple({tag: prompts[tag] for tag in tags} for tags in (CALIBRATION, EVALUATION))


def histogram(prompts):
    hist = defaultdict(lambda: [0] * PER_LAYER)
    for batches in prompts.values():
        for _, layer, ids in batches:
            counts = hist[str(layer)]
            for expert in ids:
                counts[expert] += 1
    return dict(hist)


def checked_layout(hist, avg, mtp, adaptive):
    caps = allocate(hist, avg, mtp, adaptive)
    keys = set(MAIN)
    if mtp:
        keys.add(DRAFT)
    if caps.keys() != keys or sum(caps.values()) != avg * len(keys):
        raise AssertionError(f"Wrong bank set or total budget at {avg=}, {mtp=}")
    floor = min(avg, max(40, int(0.62 * avg))) if adaptive else avg
    if any(type(n) is not int or not floor <= n <= PER_LAYER for n in caps.values()):
        raise AssertionError(f"Invalid bank capacity at {avg=}, {mtp=}")
    if mtp and caps[DRAFT] != min(PER_LAYER, avg * len(keys) - floor * len(MAIN)):
        raise AssertionError(f"Wrong draft allocation at {avg=}")
    return caps


def warm(hist, caps):
    """Mirror ExpertCache.warm's GPU assignment and scores using only integer row maps."""
    tables = {}
    for key in (DRAFT, *MAIN):
        if key not in caps:
            continue
        freq = hist[str(-1 if key == DRAFT else key[0])]
        ranking = sorted(range(PER_LAYER), key=lambda i: (-freq[i], i))
        table = tables[key] = Residency(caps[key])
        for row, expert in enumerate(sorted(ranking[: table.capacity])):
            table.order[expert] = row
            table.score[expert] = min(6.0, math.log2(1 + freq[expert]))
    return tables


def dispatch_path(ids, capacity, mode, historical_limit=None):
    """Decide on flattened routes. Only the historical rule uses a global limit."""
    if mode in ("per_bank_distinct", "one_tile"):
        if len(ids) > STAGE_ROUTES or len(set(ids)) > capacity:
            return "grouped"
        return "reserve"
    if mode == "historical_dispatch":
        if len(ids) > historical_limit:
            return "grouped"
    elif mode != "recorded":
        raise ValueError(f"Unknown dispatch mode {mode!r}")
    return "direct" if capacity == PER_LAYER else "reserve"


def dispatch(table, ids, policy, path):
    """Return route hits and distinct absent records, each counted before dispatch."""
    if path == "direct":
        return len(ids), 0  # complete, numerically ordered bank
    if path == "grouped":
        # prefill.group_plan streams absent records through scratch without inserting them.
        pairs = defaultdict(list)
        for pos, expert in enumerate(ids):
            pairs[expert].append(pos)
        if policy == "adaptive" and table.capacity != PER_LAYER:
            table.observe_prompt(pairs)
        missing = pairs.keys() - table.order.keys()
        return len(ids) - sum(len(pairs[i]) for i in missing), len(missing)

    rows, missing, hits = table.reserve(ids, policy)
    if len(set(table.order.values())) != len(table) or any(
        not 0 <= row < table.capacity for row in table.order.values()
    ):
        raise AssertionError("Aliased or out-of-bounds cache rows")
    if rows != [table.order[i] for i in ids]:
        raise AssertionError("Dispatched rows disagree with the resident experts")
    return hits, len(missing)


def one_tile(batches):
    """Approximate a primed server with a tile covering this entire short prompt."""
    # Main prefill is followed by the initial MTP pass over the shifted prompt.
    # Its trace phase is decode. Later MTP calls must stay interleaved with verification.
    groups = groupby(batches, lambda b: (b[0], b[1] == -1))
    for expected in (("prefill", False), ("decode", True)):
        kind, block = next(groups)
        if kind != expected:
            raise ValueError("Expected main prefill followed by the initial draft pass")
        merged = defaultdict(list)
        for phase, layer, ids in block:
            merged[phase, layer].extend(ids)
        for (phase, layer), ids in merged.items():
            yield phase, layer, ids
    for _, block in groups:
        yield from block


def replay(prompts, hist, caps, policy, mode):
    tables = warm(hist, caps)
    historical_limit = None
    if mode == "historical_dispatch":
        historical_limit = 10 * min(12, min(caps.values()) // 10)
    counts = Counter()
    by_prompt = Counter()
    for tag, batches in prompts.items():
        if mode == "one_tile":
            batches = one_tile(batches)
        for phase, layer, ids in batches:
            draft = layer == -1
            table = tables[DRAFT if draft else (layer, False)]
            path = dispatch_path(ids, table.capacity, mode, historical_limit)
            hits, misses = dispatch(table, ids, policy, path)
            counts["batches"] += 1
            counts["grouped_batches"] += path == "grouped"
            counts["routes"] += len(ids)
            counts["gpu_hits"] += hits
            counts["gpu_misses"] += misses
            by_prompt[tag] += misses
            if draft:
                counts["mtp_routes"] += len(ids)
                counts["mtp_hits"] += hits
                counts["mtp_gpu_misses"] += misses
            else:
                counts[f"main_{phase}_gpu_misses"] += misses
    return {
        **counts,
        "gpu_missed_routes": counts["routes"] - counts["gpu_hits"],
        "gpu_hit_pct": round(100 * counts["gpu_hits"] / counts["routes"], 2),
        "mtp_hit_pct": round(100 * counts["mtp_hits"] / counts["mtp_routes"], 2),
        "gpu_misses_by_prompt": dict(by_prompt),
    }


def comparison(prompts, hist, avg):
    uniform = checked_layout(hist, avg, True, False)
    pinned = checked_layout(hist, avg, True, True)
    result = {
        "avg_slots": avg,
        "total_slots": sum(uniform.values()),
        "expert_bytes": sum(uniform.values()) * STRIDE,
        "slow_mtp_slots": uniform[DRAFT],
        "adaptive_mtp_slots": pinned[DRAFT],
        "adaptive_main_min": min(pinned[key] for key in MAIN),
        "adaptive_main_max": max(pinned[key] for key in MAIN),
    }
    for mode in MODES:
        slow = replay(prompts, hist, uniform, "slow", mode)
        adaptive = replay(prompts, hist, pinned, "adaptive", mode)
        control = replay(prompts, hist, pinned, "slow", mode)
        saved = slow["gpu_misses"] - adaptive["gpu_misses"]
        result[mode] = {
            "slow": slow,
            "adaptive": adaptive,
            "slow_on_adaptive_banks": control,
            "gpu_misses_saved": saved,
            "gpu_miss_reduction_pct": round(100 * saved / slow["gpu_misses"], 2),
            "saved_by_allocation": slow["gpu_misses"] - control["gpu_misses"],
            "saved_by_replacement": control["gpu_misses"] - adaptive["gpu_misses"],
        }
    return result


def summarize(row):
    old = row["historical_dispatch"]["adaptive"]
    planned = row["per_bank_distinct"]
    new = planned["adaptive"]
    return {
        "avg_slots": row["avg_slots"],
        "historical_adaptive_grouped": old["grouped_batches"],
        "per_bank_adaptive_grouped": new["grouped_batches"],
        "historical_adaptive_misses": old["gpu_misses"],
        "per_bank_adaptive_misses": new["gpu_misses"],
        "saved_vs_historical": old["gpu_misses"] - new["gpu_misses"],
        "per_bank_slow_misses": planned["slow"]["gpu_misses"],
        "reduction_vs_slow_pct": planned["gpu_miss_reduction_pct"],
        "per_bank_slow_mtp_hit_pct": planned["slow"]["mtp_hit_pct"],
        "per_bank_adaptive_mtp_hit_pct": new["mtp_hit_pct"],
    }


def build_report():
    calibration, evaluation = split_trace()
    hist = histogram(calibration)
    for avg in CHECK_AVERAGES:
        for mtp in (False, True):
            for adaptive in (False, True):
                checked_layout(hist, avg, mtp, adaptive)
    comparisons = [comparison(evaluation, hist, avg) for avg in AVERAGES]
    return {
        "summary": [summarize(row) for row in comparisons],
        "trace": "reports/lru.jsonl",
        "sha256_lf": TRACE_SHA256,
        "calibration_prompts": list(calibration),
        "calibration_routes": sum(map(sum, hist.values())),
        "evaluation_prompts": list(evaluation),
        "evaluation_routes": sum(len(ids) for p in evaluation.values() for _, _, ids in p),
        "excluded": {"repeat": "Identical ordered route batches to korean."},
        "simulation": {
            "scope": "CPU replay of recorded synthetic routes. No model, GPU, host cache, "
            "pressure, prefix reuse, SSD traffic, timings or MTP acceptance measured.",
            "start": "Fresh frequency-ranked preload from calibration only per run. "
            "Carry cache state from code to image. Exclude preload from miss counts.",
            "budget": "Fixed GPU expert bytes at the automatic allocator's average capacity. "
            "Explicit --slots in the server disables adaptive allocation.",
            "main_banks": len(MAIN),
            "mtp_banks": 1,
            "bytes_per_slot": STRIDE,
            "slow": "Uniform banks with slow replacement.",
            "adaptive": "Adaptive banks with MTP first and adaptive replacement.",
            "slow_on_adaptive_banks": "Control using identical MTP pinning and main sizes "
            "to adaptive, with slow replacement.",
            "recorded": "Original schedule calls, including prefill. Reserve each batch "
            "as recorded. Full banks are direct hits.",
            "historical_dispatch": "Historical current_dispatch rule. Stream batches above "
            "min(12, smallest bank // 10) tokens on the original batch boundaries.",
            "pinned_stage_routes": STAGE_ROUTES,
            "per_bank_distinct": "Planned rule on original batches. Reserve when flat routes "
            "fit the pinned stage and distinct experts fit this bank. Otherwise stream "
            "without insertion. Adaptive observes streamed batches on partial banks.",
            "one_tile": "Sensitivity check with per_bank_distinct after combining each "
            "prompt's main prefill and initial MTP chunks separately per bank. "
            "Keep later decode calls intact.",
            "gpu_misses": "Sum of distinct nonresident records per batch, including MTP. "
            "Multiple routes for the same missing expert need one record.",
            "savings": "Positive means fewer record misses. Allocation includes pinning "
            "and changes to the dispatch threshold. Replacement keeps bank sizes fixed.",
            "hit_pct": "Fraction of routes resident at batch entry, pooled over all batches. "
            "MTP uses only layer -1. Percentages are on a 0 to 100 scale.",
        },
        "layout_checks": {
            "averages": list(CHECK_AVERAGES),
            "mtp": [False, True],
            "allocation": ["uniform", "adaptive"],
            "checks": "Bank membership, exact total, integer bounds, main floor and MTP priority.",
            "passed": True,
        },
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    report = build_report()
    output = REPORTS / "cache-adaptive.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(output)
    print("Slots  Historical  Per-bank  Saved  Slow  vs slow  MTP hit % (slow / adaptive)")
    for row in report["summary"]:
        print(
            f"{row['avg_slots']:5}  {row['historical_adaptive_misses']:10}  "
            f"{row['per_bank_adaptive_misses']:8}  {row['saved_vs_historical']:5}  "
            f"{row['per_bank_slow_misses']:4}  {row['reduction_vs_slow_pct']:6.2f}%  "
            f"{row['per_bank_slow_mtp_hit_pct']:6.2f} / "
            f"{row['per_bank_adaptive_mtp_hit_pct']:.2f}"
        )
