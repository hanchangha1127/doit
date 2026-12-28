"""Build an allow-listed, source-only archive. Never includes weights, traces or local logs."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import argparse

ROOT = Path(__file__).resolve().parent
INCLUDE = (
    ".gitignore",
    ".gitattributes",
    "LICENSE",
    "README.md",
    "agent.md",
    "requirements.txt",
    "run.ps1",
    "run.sh",
    "*.py",
    "tests/*.py",
    "doit_dt/*.py",
    "doit_dt/nano_source.json",
    "doit_dt/nano_books.json",
    "doit_dt/nano_vectors.json",
    "doit_dt/nano_pq_books.json",
    "reports/nano-q*.json",
    "doit_dt/flash_source.json",
    "reports/flash-native.json",
    "reports/flash-prefill.json",
    "reports/flash-prefill.json",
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
            bundle.writestr(entry, p.read_bytes())
    with ZipFile(dest) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Archive failed CRC validation")
        print(f"Verified {len(files)} files in {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    archive(ap.parse_args().dest)
