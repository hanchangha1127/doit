"""Verify by reconstructing four official safetensors byte streams in source order."""

import hashlib
import time
from contextlib import ExitStack
from pathlib import Path

from .format import AUX, DATA, FILES, PARTS, SHARDS, SLOTS, BASE, STRIDE, expert_offset, require
from .nano import expert_spans, parse_resources, plain_plan
from .reader import Part

CHUNK = 8 * 1024 * 1024


def verify(folder, restore=None):
    report = dict(BASE, files={}, source_sha256={})
    previous = time.monotonic()
    with ExitStack() as stack:
        parts = {p: stack.enter_context(Part(folder, p)) for p in PARTS}
        c, e = parts["core"], parts["experts"]
        assets = {k: c.get(k, "assets") for k in c.meta["assets"]}
        weights = parse_resources(assets)
        spans = expert_spans(weights)
        # Match the physical directory to the independent source headers.
        mapped = {}
        for role in ("core", "vision"):
            part = parts[role]
            planned, size = plain_plan(role, weights, assets)
            for group in ("tensors", "assets"):
                for k, d in planned[group].items():
                    d["sha256"] = part.meta[group][k]["sha256"]
                    if group == "tensors":
                        mapped[k] = (part, d)
            require(planned == part.meta and size == part.size, f"Invalid {role} layout")
        slot_at = {
            (name, off): (i, n, rel) for i, runs in enumerate(spans) for name, off, n, rel in runs
        }
        require(len(slot_at) == sum(map(len, spans)), "Duplicate source span")
        for i, runs in enumerate(spans):
            if len(runs) > 1:
                e.fp.seek(expert_offset(i))
                require(
                    hashlib.sha256(e.fp.read(STRIDE)).digest() == e.digest(i),
                    f"Split expert {i} mismatch",
                )
        if restore is not None:
            restore = Path(restore)
            restore.mkdir(exist_ok=False)
            for name in AUX:
                (restore / name).write_bytes(assets[name])
        # Validate full on-disk bytes including alignment gaps.
        for p in parts.values():
            all_bytes = hashlib.sha256(p.prefix)
            payload = hashlib.sha256()
            p.fp.seek(DATA)
            while block := p.fp.read(CHUNK):
                all_bytes.update(block)
                payload.update(block)
                if time.monotonic() - previous > 20:
                    print(f"Checking {p.role}: {p.fp.tell() / p.size:.1%}", flush=True)
                    previous = time.monotonic()
            require(payload.digest() == p.payload_hash, f"Payload checksum mismatch: {p.role}")
            report["files"][p.path.name] = dict(
                size=p.size,
                sha256=all_bytes.hexdigest(),
                tensors=p.meta.get("main_slots", 0) * 4
                + p.meta.get("mtp_slots", 0) * 4
                + len(p.meta.get("tensors", {})),
            )
            print(f"OK {p.path.name} {all_bytes.hexdigest()}", flush=True)
        seen = set()
        for name in SHARDS:
            h = hashlib.sha256()
            prefix = assets[name + ".header"]
            h.update(prefix)
            dest = stack.enter_context((restore / name).open("xb")) if restore else None
            if dest:
                dest.write(prefix)
            pos = len(prefix)
            for key, (file, off, n, _, _) in weights.items():
                if file != name or off < pos:
                    continue
                require(pos == off, f"Wrong reconstructed offset: {key}")
                if key in mapped:
                    p, d = mapped[key]
                    location, expected = d["offset"], bytes.fromhex(d["sha256"])
                    seen.add(key)
                else:
                    slot, n, rel = slot_at[(name, off)]
                    location, expected, p = (
                        expert_offset(slot) + rel,
                        e.digest(slot) if n == STRIDE else None,
                        e,
                    )
                    seen.add(slot)
                p.fp.seek(location)
                check = hashlib.sha256()
                remaining = n
                while remaining:
                    block = p.fp.read(min(remaining, CHUNK))
                    require(block, f"Unexpected EOF: {key}")
                    check.update(block)
                    h.update(block)
                    if dest:
                        dest.write(block)
                    remaining -= len(block)
                require(
                    expected is None or check.digest() == expected, f"Tensor or expert mismatch: {key}"
                )
                pos += n
            require(
                pos == FILES[name]["size"] and h.hexdigest() == FILES[name]["lfs"]["sha256"],
                f"Reconstruction differs from Hugging Face: {name}",
            )
            report["source_sha256"][name] = h.hexdigest()
            print(f"Bit-exact {name}: {h.hexdigest()}", flush=True)
        require(len(seen) == len(mapped) + SLOTS, "Unverified slots or tensors")
        report.update(
            tensors=len(weights), expert_records=SLOTS, verified=True, preserved_source_files=len(FILES)
        )
    return report
