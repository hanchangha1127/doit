"""Discover local DT sets by their verified v1 headers, never by a substring of a path."""

from dataclasses import dataclass
import hashlib, json, struct
from pathlib import Path

PROFILES = {
    "doit-nano": ("nano", "NemoChonk Nano", "95B", "NemoChonk-Nano-95B-A7B"),
    "doit-flash": ("flash", "NemoChonk Flash", "422B", "NemoChonk-Flash-422B-A24B"),
}


@dataclass(frozen=True)
class Installation:
    id: str
    label: str
    size: str
    folder: Path
    experts: Path

    def public(self):
        return {"id": self.id, "label": self.label, "size": self.size}


def inspect_set(folder, model, expert_dir=None):
    prefix, label, size, arch = PROFILES[model]
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "doit_dt" / (prefix + "_source.json")).read_bytes()
    )
    expected = hashlib.sha256((manifest["id"] + "@" + manifest["sha"]).encode()).digest()[:16]
    profile = prefix + "-native-v1"
    expected += hashlib.sha256(expected + profile.encode()).digest()[:16]
    for i, role in enumerate(("core", "experts", "vision"), 1):
        path = (expert_dir if role == "experts" and expert_dir else folder) / (
            prefix + "-" + role + ".dt"
        )
        with path.open("rb") as fp:
            b = fp.read(4096)
            if (
                len(b) != 4096
                or b[:8] != b"DOITDT\0\0"
                or hashlib.sha256(b[:-32]).digest() != b[-32:]
                or b[16:48] != expected
                or struct.unpack_from("<HHH", b, 8) != (1, 0, i)
            ):
                raise ValueError(f"Wrong profile or header in {path.name}")
            length, n, offset = struct.unpack_from("<QQQ", b, 48)
            if length != path.stat().st_size or not 0 < n <= offset - 4096 or offset > 2097152:
                raise ValueError("Invalid DT size")
            directory = fp.read(offset - 4096)
            if hashlib.sha256(directory).digest() != b[96:128]:
                raise ValueError("Corrupt DT directory")
            m = json.loads(directory[:n])
            if m["architecture"] != arch or m["part"] != role or m["profile"] != profile:
                raise ValueError("Mismatched architecture")
    return Installation(model, label, size, folder, expert_dir or folder)


def discover(folder, expert_dir=None, flash_dir=None):
    paths = {}
    # A custom directory can hold a renamed installation. Also discover its sibling.
    for model, (prefix, _, _, arch) in PROFILES.items():
        default = folder.parent / (arch + "-Preview-DT-Native")
        preferred = flash_dir if prefix == "flash" and flash_dir else folder
        p = preferred if (preferred / (prefix + "-core.dt")).is_file() else default
        if not (p / (prefix + "-core.dt")).is_file():
            continue
        try:
            paths[model] = inspect_set(p, model, expert_dir if p == folder else None)
        except (ValueError, KeyError, OSError) as exc:
            print(f"Skipping {prefix}: {exc}", flush=True)
    if not paths:
        raise ValueError("No complete, valid local DT installation found")
    return paths
