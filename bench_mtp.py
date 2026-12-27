"""Paired local MTP benchmark. Only synthetic requests, no chat text in reports."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen, Request

CASES = {
    "count": "List the integers from 1 through 120, separated by a comma and a space. No other words.",
    "code": "Write a Python function that implements breadth-first search using collections.deque. Include type hints and comments. Show only a code block.",
    "prose": "Explain in four detailed paragraphs how plants convert sunlight into chemical energy and why this matters for ecosystems.",
}
METRICS = (
    "generated",
    "tps",
    "ttft",
    "prefill_tps",
    "prefix_tokens",
    "drafted",
    "accepted",
    "verified_candidates",
    "verify_passes",
    "depth_histogram",
    "accepted_by_position",
    "verified_by_position",
    "target_tokens",
    "decode_gpu_samples",
    "decode_gpu_average",
    "decode_gpu_above80",
    "prefill_gpu_average",
    "cache_hits",
    "routes",
    "reads",
    "read_bytes",
    "ram_hits",
    "host_wait_s",
    "cache_slots",
    "ram_slots",
    "mtp_resident",
    "mtp_pinned",
    "mtp_hits",
    "mtp_routes",
    "mtp_reads",
    "mtp_depth",
    "mtp_active_depth",
)


def request(path, data=None):
    r = Request(
        "http://127.0.0.1:8080/" + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(r, timeout=360) as res:
        return json.load(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=CASES, default="count")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--depth", type=int, choices=range(4))
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    results = []
    payload = dict(
        model="doit-nano",
        reasoning_effort="off",
        temperature=0,
        messages=[dict(role="user", content=CASES[args.case])],
        max_tokens=args.tokens,
    )
    if args.depth is not None:
        payload["mtp_depth"] = args.depth
    for _ in range(args.repeat):
        before = request("api/status")
        if before["busy"] or not before["ready"]:
            raise RuntimeError("Server is not idle")
        start = time.perf_counter()
        completion = request("v1/chat/completions", payload)
        elapsed = time.perf_counter() - start
        s = request("api/status")
        if s["generated"] != completion["usage"]["completion_tokens"]:
            raise RuntimeError("Another request changed the counters")
        digest = hashlib.sha256(completion["choices"][0]["message"]["content"].encode()).hexdigest()
        row = {
            "case": args.case,
            "request_tokens": args.tokens,
            "seconds": elapsed,
            "sha256": digest,
            "prompt_tokens": s["prompt_tokens"],
            "expert_drive": s["expert_drive"],
            **{k: s[k] for k in METRICS if k in s},
        }
        print(json.dumps(row), flush=True)
        results.append(row)
        if args.output:
            args.output.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
