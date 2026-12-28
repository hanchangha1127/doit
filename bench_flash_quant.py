"""Compare Flash Q3/Q2/Q1 next-token distributions with Flash Native."""

import argparse
import json
from pathlib import Path
import tempfile
from subprocess import run
import sys

import doit_dt
doit_dt._variant = "flash"

from bench_quant import TEXT, HELDOUT, compare
from doit_runtime.engine import Engine
from doit_runtime.settings import DEFAULTS, STATS

ROOT = Path(__file__).resolve().parent


def measure(bits, temp, folder=None, text=TEXT):
    doit_dt._quant_bits = bits
    name = f"Q{bits}" if bits else "Native"
    folder = folder or ROOT.parent / (
        "NemoChonk-Flash-422B-A24B-Preview-DT-" + name
    )
    engine = Engine(
        dict.fromkeys(STATS, 0),
        folder,
        folder,
        0,
        "adaptive",
        2048,
        dict(DEFAULTS, mtp=False, thinking="off", temperature=0.0),
    )
    engine.load()
    try:
        compare(engine.engine, bits, temp, text)
    finally:
        engine.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, choices=(0, 1, 2, 3))
    parser.add_argument("--temp", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--text", choices=["mixed", "heldout"], default="mixed")
    args = parser.parse_args()
    if args.bits is not None:
        measure(args.bits, args.temp, args.model_dir, HELDOUT if args.text == "heldout" else TEXT)
    else:
        with tempfile.TemporaryDirectory() as scratch:
            reports = []
            for b in (0, 3, 2, 1):
                run([sys.executable, "-u", __file__, "--bits", str(b), "--temp", scratch], check=True)
                reports.append(json.loads((Path(scratch) / f"{b}.json").read_bytes()))
            if args.report:
                with args.report.open("x") as f:
                    json.dump(reports, f, indent=2)
                    f.write("\n")
