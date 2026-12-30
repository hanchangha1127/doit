"""Discover local DT sets by their verified v1 headers, never by a substring of a path."""

from dataclasses import dataclass
import hashlib, json, struct
from pathlib import Path

PROFILES = {
    "doit-nano": ("nano", "NemoChonk Nano", "95B", "NemoChonk-Nano-95B-A7B"),
    **{
        f"doit-nano-q{bits}": (f"nano-q{bits}", f"Nano Q{bits}", "95B", "NemoChonk-Nano-95B-A7B")
        for bits in (3, 2, 1)
    },
    "doit-flash": ("flash", "NemoChonk Flash", "422B", "NemoChonk-Flash-422B-A24B"),
    **{
        f"doit-flash-q{bits}": (f"flash-q{bits}", f"Flash Q{bits}", "422B", "NemoChonk-Flash-422B-A24B")
        for bits in (3, 2, 1)
    },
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
    prefix, _, q = prefix.partition("-q")
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "doit_dt" / (prefix + "_source.json")).read_bytes()
    )
    model_key = hashlib.sha256((manifest["id"] + "@" + manifest["sha"]).encode()).digest()[:16]
    for i, role in enumerate(("core", "experts", "vision"), 1):
        path = (expert_dir if role == "experts" and expert_dir else folder) / (
            prefix + "-" + role + ".dt"
        )
        with path.open("rb") as fp:
            b = fp.read(4096)
            version=2 if q and int.from_bytes(b[14:16],"little")==20+int(q) else 1
            profile=f"{prefix}-q{q}-v{version}" if q and role=="experts" else prefix+"-native-v1"
            expected=model_key+hashlib.sha256(model_key+profile.encode()).digest()[:16]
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


def discover(folder, expert_dir=None, flash_dir=None, *, allow_empty=False):
    paths = {}
    # A custom directory can hold a renamed installation. Also discover its sibling.
    for model, (prefix, _, _, arch) in PROFILES.items():
        prefix, _, q = prefix.partition("-q")
        default = folder.parent / (arch + "-Preview-DT-" + ("Q" + q if q else "Native"))
        preferred = flash_dir if prefix == "flash" and flash_dir else folder
        for p in dict.fromkeys([preferred, default]):
            if not (p / (prefix + "-core.dt")).is_file():
                continue
            try:
                paths[model] = inspect_set(p, model, expert_dir if p == folder else None)
                break
            except (ValueError, KeyError, OSError) as exc:
                if p == default:
                    print(f"Skipping {model}: {exc}", flush=True)
    if not paths and not allow_empty:
        raise ValueError("No complete, valid local DT installation found")
    return paths
