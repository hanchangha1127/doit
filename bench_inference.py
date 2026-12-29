"""Run a fresh local worker's synthetic prompt, repeat, branch and decode cases."""

import argparse
import hashlib
import json
import platform
import threading
import time
from pathlib import Path

import doit_dt
from doit_runtime.catalog import PROFILES

COLORS = [
    "teal",
    "green",
    "black",
    "blue",
    "red",
    "orange",
    "yellow",
    "pink",
    "brown",
    "gold",
    "gray",
    "violet",
]
CASES = ("document", "decode", "repeat-decode", "repeat-document", "branch", "repeat-branch")


def prompts(items, tokens):
    text = "\n".join(f"Item {i}: {COLORS[i % len(COLORS)]}" for i in range(items))
    for name in CASES:
        if name.endswith("decode"):
            yield name, "Explain how a bicycle works in clear detail.", tokens, None
        else:
            item = min(152 if name.endswith("branch") else 326, items - 5)
            message = f"{text}\nWhat color is item {item}? Reply with one word."
            yield name, message, 6, COLORS[item % len(COLORS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PROFILES, default="doit-nano")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--expert-dir", type=Path)
    parser.add_argument(
        "--slots", type=int, default=0, help="0 for automatic placement, or 20..512"
    )
    parser.add_argument("--items", type=int, default=660)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--tile", type=int, default=4096)
    parser.add_argument("--kv-bits", type=int, choices=(16, 8, 4), default=16)
    parser.add_argument("--mtp-kv-bits", type=int, choices=(16, 8, 4), default=16)
    parser.add_argument(
        "--no-prefix", action="store_true", help="Disable live conversation snapshots"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.slots != 0 and not 20 <= args.slots <= 512:
        parser.error("--slots must be 0 or 20..512")
    if args.items < 158 or args.tokens < 2 or not 64 <= args.tile <= 4096:
        parser.error(
            "Use at least 158 items, at least 2 decode tokens and a tile between 64 and 4096"
        )
    if args.output.exists():
        parser.error("Choose a new output path")

    # Select the profile before importing the runtime, just like the HTTP worker.
    profile, _, _, arch = PROFILES[args.model]
    variant, _, bits = profile.partition("-q")
    doit_dt._variant = variant
    doit_dt._quant_bits = int(bits or 0)
    suffix = "Q" + bits if bits else "Native"
    folder = (
        args.model_dir or Path(__file__).resolve().parent.parent / f"{arch}-Preview-DT-{suffix}"
    )

    import torch

    from doit_runtime.engine import Engine
    from doit_runtime.generate import generate, prepare
    from doit_runtime.metrics import Monitor
    from doit_runtime.settings import DEFAULTS, STATS

    cfg = dict(
        DEFAULTS,
        thinking="off",
        temperature=0.0,
        kv_bits=args.kv_bits,
        mtp_kv_bits=args.mtp_kv_bits,
    )
    stats = dict.fromkeys(STATS, 0)
    monitor = Monitor(stats)
    engine = Engine(
        stats, folder, args.expert_dir or folder, args.slots, "adaptive", args.tile, cfg
    )
    report = {
        "model": args.model,
        "settings": cfg,
        "slots": args.slots,
        "items": args.items,
        "decode_tokens": args.tokens,
        "tile_cap": args.tile,
        "prefix": not args.no_prefix,
        "os": platform.system(),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "rows": [],
    }
    fields = [
        "prompt_tokens",
        "prefix_tokens",
        "prefix_bytes",
        "prefix_budget_bytes",
        "tile",
        "generated",
        "prefill_seconds",
        "prefill_tps",
        "ttft",
        "tps",
        "prefill_bytes",
        "prefill_wait_s",
        "host_wait_s",
        "prefill_records",
        "reads",
        "read_bytes",
        "io_calls",
        "cache_slots",
        "resident_records",
        "ram_slots",
        "mtp_resident",
        "mtp_routes",
        "mtp_reads",
        "drafted",
        "accepted",
        "verify_passes",
        "prefill_gpu_average",
        "prefill_gpu_samples",
        "decode_gpu_average",
        "decode_gpu_samples",
    ]
    try:
        engine.load()
        model = engine.engine
        if args.no_prefix:
            model.prefix.capacity = 0
        report["load_seconds"] = stats["service_load_s"]
        monitor.thread.start()
        for case, prompt, limit, expected in prompts(args.items, args.tokens):
            messages = [{"role": "user", "content": prompt}]
            prepared = prepare(model, {"messages": messages, "max_tokens": limit}, cfg)
            torch.cuda.reset_peak_memory_stats()
            answer = []
            started = time.perf_counter()
            finish = generate(model, prepared, cfg, answer.append, threading.Event())
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            reply = "".join(answer)
            row = {key: stats.get(key) for key in fields}
            passed = (
                reply.strip().casefold() == expected
                if expected
                else bool(reply.strip()) and stats["generated"] == limit
            )
            row.update(
                case=case,
                finish=finish,
                seconds=elapsed,
                passed=passed,
                answer_sha256=hashlib.sha256(reply.encode()).hexdigest(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
            report["rows"].append(row)
            print(
                f"{case}  reuse {row['prefix_tokens']}/{row['prompt_tokens']}  "
                f"TTFT {row['ttft']:.3f}s  PP {row['prefill_tps']:.2f}  TG {row['tps']:.2f}  "
                f"{'OK' if passed else 'CHECK'}",
                flush=True,
            )
    finally:
        monitor.stop.set()
        if monitor.thread.is_alive():
            monitor.thread.join(timeout=3)
        engine.release()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    if not all(row["passed"] for row in report["rows"]):
        raise SystemExit("At least one retrieval or generation check failed")


if __name__ == "__main__":
    main()
