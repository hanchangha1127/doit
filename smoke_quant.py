"""Smoke-test a Nano set with real text generation and inspect returned draft states."""

import argparse
import json
from pathlib import Path
import threading
import doit_dt

CASES = [
    (16, "대한민국의 수도는 어디인가요? 도시 이름만 한국어로 답하세요.", "서울"),
    (8, "What is 17 + 25? Answer with the number only.", "42"),
    (4, "Name the capital of France. Answer in English with just the name of the city.", "paris"),
    (
        16,
        "Write a Python function called square(x) that returns x multiplied by itself. Code only.",
        "def square",
    ),
]


def run(bits, folder, slots, compare_dir=None):
    doit_dt._quant_bits = bits
    from doit_runtime.engine import Engine
    from doit_runtime.generate import generate, prepare
    from doit_runtime.settings import DEFAULTS, STATS
    from doit_runtime.kv import width
    from doit_dt.format import require
    import torch

    stats = dict.fromkeys(STATS, 0)
    config = dict(DEFAULTS, thinking="off", temperature=0.0)
    owner = Engine(stats, folder, folder, slots, "adaptive", 4096, config)
    owner.load()
    model = owner.engine
    draft = model.draft
    checked = set()

    def checked_draft(*args, **kwargs):
        output, state = draft(*args, **kwargs)
        if kwargs.get("last_only"):
            require(len(output) == 1, "Draft replay projected unused rows")
        b = owner.settings["mtp_kv_bits"]
        k, v, _ = state
        for t in (k, v):
            require(
                t.shape[-1] == width(b) and t.dtype == (torch.bfloat16 if b == 16 else torch.uint8),
                "Incorrect draft KV layout",
            )
        require(torch.isfinite(output).all(), "Nonfinite draft output")
        checked.add(b)
        return output, state

    model.draft = checked_draft
    results = []
    try:
        for draft_bits, question, expected in CASES:
            cfg = dict(config, mtp_kv_bits=draft_bits)
            owner.change(cfg)
            owner.settings = cfg
            require(
                stats["mtp_kv_bits"] == draft_bits and stats["kv_bits"] == 16, "Unexpected precision"
            )
            body = {"messages": [{"role": "user", "content": question}], "max_completion_tokens": 48}
            out = []
            finish = generate(model, prepare(model, body, cfg), cfg, out.append, threading.Event())
            answer = "".join(out).strip()
            result = dict(
                mtp_kv_bits=draft_bits,
                prompt=question,
                answer=answer,
                finish=finish,
                expected_substring=expected,
                passed=expected in answer.lower() and "�" not in answer and finish == "stop",
                drafted=stats["drafted"],
                accepted=stats["accepted"],
                ttft_s=round(stats["ttft"], 3),
                pp=round(stats["prefill_tps"], 2),
                tg=round(stats["tps"], 2),
            )
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        require(checked == {16, 8, 4}, "Not all draft layouts exercised")
        if compare_dir:
            from bench_quant import compare

            compare(model, bits, compare_dir)
        return {
            "bits": bits,
            "draft_kv_checked": sorted(checked),
            "cases": results,
            "passed": all(r["passed"] for r in results),
        }
    finally:
        owner.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, choices=(0, 1, 2, 3), required=True)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--slots", type=int, default=0)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--compare-dir", type=Path)
    args = ap.parse_args()
    base = Path(__file__).resolve().parent.parent
    folder = args.model_dir or base / (
        "NemoChonk-Nano-95B-A7B-Preview-DT-" + (f"Q{args.bits}" if args.bits else "Native")
    )
    report = run(args.bits, folder, args.slots, args.compare_dir)
    if args.report:
        with args.report.open("x", encoding="utf8") as fp:
            json.dump(report, fp, ensure_ascii=False, indent=2)
            fp.write("\n")
    if not report["passed"]:
        raise SystemExit("Review failed answers before publishing")
