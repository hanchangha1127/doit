"""Run python -m doit_dt --help from the repository root."""

from pathlib import Path
import argparse
import json
import shutil

from .download import download
from .format import FILES, PARTS, MANIFEST, FLASH, require
from .pack import pack
from .reader import Part
from .verify import verify

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT.parent / MANIFEST["id"].split("/")[1]
DEFAULT_DT = DEFAULT_RAW.with_name(DEFAULT_RAW.name + "-DT-Native")


def main():
    parser = argparse.ArgumentParser(description=MANIFEST["id"] + " DT-native tools")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for op in ("download", "prepare", "pack", "inspect", "verify", "restore"):
        cmd = sub.add_parser(op)
        if op in ("download", "prepare", "pack"):
            cmd.add_argument("--source", type=Path, default=DEFAULT_RAW)
        if op != "download":
            cmd.add_argument("--model-dir", type=Path, default=DEFAULT_DT)
        if op == "restore":
            cmd.add_argument("--output", type=Path, required=True)
        if op in ("prepare", "pack", "verify", "restore"):
            cmd.add_argument("--report", type=Path)
    args = parser.parse_args()
    if getattr(args, "report", None):
        require(not args.report.exists(), "Report path already exists")
    if args.cmd == "prepare" and args.model_dir.exists():
        result = verify(args.model_dir)
    else:
        if args.cmd in ("download", "prepare"):
            args.source.mkdir(parents=True, exist_ok=True)
            need = sum(v["size"] for k, v in FILES.items() if not (args.source / k).exists())
            if (
                args.cmd == "prepare"
                and args.source.resolve().anchor == args.model_dir.resolve().anchor
            ):
                need += 259_000_000_000 if FLASH else 63_334_318_080
            require(
                shutil.disk_usage(args.source).free >= need, f"Insufficient space: {need} bytes needed"
            )
            download(args.source)
            if args.cmd == "download":
                return
        if args.cmd in ("prepare", "pack"):
            args.model_dir.parent.mkdir(parents=True, exist_ok=True)
            result = pack(args.source, args.model_dir)
        elif args.cmd == "inspect":
            for part in PARTS:
                with Part(args.model_dir, part) as p:
                    print(
                        p.path,
                        p.size,
                        p.meta["layout"],
                        p.meta.get("regions", p.meta.get("main_slots")),
                    )
            return
        elif args.cmd == "restore":
            result = verify(args.model_dir, args.output)
        else:
            result = verify(args.model_dir)
    data = json.dumps(result, indent=2)
    print(data)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            f.write(data + "\n")


if __name__ == "__main__":
    main()
