"""Build an allow-listed, source-only archive. Never includes weights, traces or local logs."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
INCLUDE = (
    ".gitignore",
    ".gitattributes",
    "LICENSE",
    "README.md",
    "agent.md",
    "requirements.txt",
    "doit.cmd",
    "run.ps1",
    "run.sh",
    "*.py",
    "tests/*.py",
    "doit_dt/*.py",
    "doit_dt/nano_source.json",
    "doit_dt/nano_books.json",
    "doit_dt/nano_pq_books.json",
    "reports/nano-q*.json",
    "doit_dt/flash_source.json",
    "doit_dt/flash_pq_books.json",
    "reports/flash-native.json",
    "reports/flash-prefill.json",
    "reports/flash-native-decode-opt-smoke.json",
    "reports/flash-q[123]-v2.json",
    "reports/flash-q[123]-v2-smoke.json",
    "reports/flash-q3-v2-decode-opt-smoke.json",
    "reports/flash-q3-v2-stream-opt-smoke.json",
    "reports/flash-quant-quality-v2.json",
    "reports/native-baseline-*.json",
    "reports/native-optimized-*.json",
    "reports/native-decode-opt.json",
    "reports/native-decode-opt-long.json",
    "doit_runtime/*.py",
    "doit_runtime/warm.json",
    "doit_runtime/flash_warm.json",
    "doit_runtime/*.hip",
    "docs/*.md",
    "docs/assets/*.png",
    "web/*.html",
    "web/*.css",
    "web/*.js",
    "reports/nano-native.json",
    "reports/cache-replay.json",
    "reports/cache-adaptive.json",
    "reports/mtp3.json",
    "reports/pp-*.json",
)


def source_bytes(path):
    data = path.read_bytes()
    if path.suffix == ".cmd":
        return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if path.parent == ROOT / "reports" and path.suffix == ".json":
        # Historical benchmark files recorded the operator's local paths.
        # Omit those fields only in the exported copy.
        report = json.loads(data)
        if isinstance(report, dict) and ("folder" in report or "expert_dir" in report):
            report.pop("folder", None)
            report.pop("expert_dir", None)
            data = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return data


def archive(dest):
    files = sorted({p for pattern in INCLUDE for p in ROOT.glob(pattern) if p.is_file()})
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as bundle:
        for p in files:
            if p.is_symlink() or p.stat().st_size > 10_000_000:
                raise ValueError(f"Unexpected source file: {p.name}")
            entry = ZipInfo("doit/" + p.relative_to(ROOT).as_posix())
            entry.create_system = 3
            entry.external_attr = (0o100755 if p.name == "run.sh" else 0o100644) << 16
            entry.compress_type = ZIP_DEFLATED
            bundle.writestr(entry, source_bytes(p))
    with ZipFile(dest) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Archive failed CRC validation")
        print(f"Verified {len(files)} files in {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    archive(ap.parse_args().dest)
