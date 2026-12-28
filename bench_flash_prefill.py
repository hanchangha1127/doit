"""Measure Flash TTFT without modifying persistent settings or recording conversations."""

import argparse
import json
from pathlib import Path
import time

from bench_mtp import request


def run(prompt, limit=1, history=()):
    s = request("api/status")
    if s["busy"] or not s["ready"] or s["model"] != "doit-flash":
        raise RuntimeError("Select Flash and wait for an idle engine first")
    body = dict(
        model="doit-flash",
        temperature=0,
        reasoning_effort="off",
        max_tokens=limit,
        messages=[*history, dict(role="user", content=prompt)],
    )
    t = time.perf_counter()
    reply = request("v1/chat/completions", body)
    elapsed = time.perf_counter() - t
    stats = request("api/status")
    if stats["generated"] != reply["usage"]["completion_tokens"] or stats["busy"]:
        raise RuntimeError("Benchmark interrupted by another request")
    fields = (
        "prefix_tokens prompt_tokens prefill_seconds prefill_tps ttft reads read_bytes prefill_records "
        "prefill_bytes prefill_wait_s prefill_gpu_average prefill_gpu_samples prefill_gpu_above80 "
        "mtp_hits mtp_reads mtp_resident kv_format mtp_kv_format template_source template_seconds "
        "template_bytes service_load_s tile preloaded cache_slots ram_slots expert_drive"
    )
    result = {k: stats.get(k) for k in fields.split()}
    result.update(answer=reply["choices"][0]["message"]["content"], seconds=elapsed)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--document", action="store_true", help="Also measure two questions on a 729-token document"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Use a new output path")
    rows = {}

    def probe(tag, prompt, expected, **kwargs):
        row = run(prompt, **kwargs)
        row["correct"] = row["answer"].strip().lower() == expected
        rows[tag] = row
        print(tag, json.dumps(row), flush=True)

    query = "2+2=? Answer with a digit."
    probe("math", query, "4", limit=5)
    probe("repeat", query, "4")
    probe(
        "turn",
        "And 3+3?",
        "6",
        history=[dict(role="user", content=query), dict(role="assistant", content="4")],
    )
    if args.document:
        colors = "teal green black blue red orange yellow pink brown gold gray violet".split()
        text = "\n".join(f"Item {i}: {colors[i % 12]}" for i in range(115))
        for i in (98, 52):
            probe(
                "item-" + str(i),
                text + f"\nWhat color is item {i}? Reply with one word.",
                colors[i % 12],
            )
    if args.output:
        with args.output.open("x", encoding="utf-8") as fp:
            json.dump(rows, fp, indent=2)
    if not all(row["correct"] for row in rows.values()):
        raise SystemExit("One or more answers did not match the expected short output")


if __name__ == "__main__":
    main()
