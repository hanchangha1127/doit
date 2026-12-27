"""Aggregate synthetic routes into a frequency histogram. Never run on private chat logs."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

if __name__ == "__main__":
    counts = defaultdict(Counter)
    for p in sys.argv[1:]:
        for line in Path(p).read_text().splitlines():
            tag, stage, layer, ids = json.loads(line)
            counts[layer].update(ids)
    target = Path(__file__).parent / "doit_runtime" / "warm.json"
    target.write_text(
        json.dumps(
            {str(i): [n[k] for k in range(512)] for i, n in counts.items()}, separators=(",", ":")
        )
    )
