"""Build a public, reproducible Flash routing prior from synthetic text only.
Run in a fresh interpreter with the service unloaded. No user requests or traces are read.
"""

import argparse
from pathlib import Path
import json
import time
import doit_dt

CORPUS = (
    "Explain why oceans look blue. What does a local cache do? "
    "짧은 글을 읽고 한국어로 요약해 줘. 서울에서 부산까지 가는 방법을 추천해 주세요. "
    "Write and explain a function in Python. def greet(name): return 'Hello ' + name\n"
    "Compare the two designs and list their advantages."
)


def main():
    doit_dt._variant = "flash"
    import torch
    from doit_dt.format import LAYERS, MANIFEST
    from doit_runtime.engine import Engine
    from doit_runtime.settings import STATS, DEFAULTS
    from doit_runtime.generate import prepare

    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--folder", type=Path, default=root.parent / (MANIFEST["id"].split("/")[-1] + "-DT-Native")
    )
    parser.add_argument("--output", type=Path, default=root / "doit_runtime" / "flash_warm.json")
    args = parser.parse_args()
    config = {**DEFAULTS, "kv_bits": 8, "thinking": "off"}
    owner = Engine(dict.fromkeys(STATS, 0), args.folder, args.folder, 0, "adaptive", 2048, config)
    counts = {str(k): [0] * 512 for k in LAYERS}
    with torch.inference_mode():
        try:
            owner.load()
            model = owner.engine
            original = model.cache.flash_admission

            def measure(layer, mtp, pairs, cold, ram):
                if not mtp:
                    for i, pos in pairs.items():
                        counts[str(layer)][i] += len(pos)
                return original(layer, mtp, pairs, cold, ram)

            model.cache.flash_admission = measure
            ids = prepare(model, dict(messages=[dict(role="user", content=CORPUS)]), config)[0]
            offset, state, _ = model.prefix.lookup(ids)
            print("Profiling", len(ids) - offset, "synthetic tokens", flush=True)
            start = time.perf_counter()
            model.forward(model.embed(ids[offset:]), state)
            torch.cuda.synchronize()
            if not all(sum(row) == 10 * (len(ids) - offset) for row in counts.values()):
                raise ValueError("Missing routes")
            data = dict(revision=MANIFEST["sha"], tokens=len(ids) - offset, counts=counts)
            with args.output.open("x", encoding="utf-8") as f:
                json.dump(data, f, separators=(",", ":"))
                f.write("\n")
            print(f"Saved {args.output.name} after {time.perf_counter() - start:.1f}s")
        finally:
            owner.release()


if __name__ == "__main__":
    main()
