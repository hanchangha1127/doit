"""Run short real-generation checks against a Flash Q3/Q2/Q1 v2 set."""

import argparse
import json
from pathlib import Path
import threading

import doit_dt
doit_dt._variant = "flash"

from doit_runtime.engine import Engine
from doit_runtime.generate import generate, prepare
from doit_runtime.settings import DEFAULTS, STATS

ROOT = Path(__file__).resolve().parent

CASES = [
    ("What is 2 + 2? Answer with the number only.", "4", 6),
    ("Name the capital of France. Answer in English with just the city name.", "paris", 8),
]


def run(bits, folder):
    doit_dt._quant_bits = bits
    stats = dict.fromkeys(STATS, 0)
    cfg = dict(DEFAULTS, thinking="off", temperature=0.0)
    owner = Engine(stats, folder, folder, 0, "adaptive", 4096, cfg)
    owner.load()
    model = owner.engine
    results = []
    try:
        for prompt, expected, limit in CASES:
            out = []
            body = {"messages": [{"role": "user", "content": prompt}], "max_completion_tokens": limit}
            finish = generate(model, prepare(model, body, cfg), cfg, out.append, threading.Event())
            answer = "".join(out).strip()
            results.append(
                {
                    "prompt": prompt,
                    "answer": answer,
                    "finish": finish,
                    "passed": expected in answer.lower() and finish in ("stop", "length"),
                    "ttft_s": round(stats["ttft"], 3),
                    "pp": round(stats["prefill_tps"], 2),
                    "tg": round(stats["tps"], 2),
                }
            )
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        return {"bits": bits, "cases": results, "passed": all(r["passed"] for r in results)}
    finally:
        owner.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, choices=(3, 2, 1), required=True)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    folder = args.model_dir or ROOT.parent / (
        f"NemoChonk-Flash-422B-A24B-Preview-DT-Q{args.bits}"
    )
    report = run(args.bits, folder)
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    if not report["passed"]:
        raise SystemExit(1)
