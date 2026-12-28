"""Build one Nano PQ v2 set with a sensitivity-selected per-layer W1/W2 bit split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import numpy as np

from compact_nano import PQEncoder, compact_scales, SCALES, SCALE_ESCAPES, ROOT, STEM, BATCH, STRIDE, DATA, MAIN_SLOTS, SLOTS
from doit_dt.format import LAYERS, expert_meta, make_prefix, descriptor, record_bytes, pq_layout, require
from doit_dt.reader import Part


def build(bits, layouts, dest, core_source=None):
    layouts = pq_layout(bits, layouts)
    require(len(layouts) == len(LAYERS), "Expected one layout per routed layer")
    native = ROOT.parent / (STEM + "Native")
    expected = json.loads((ROOT / "reports/nano-native.json").read_bytes())["files"]
    folder = Path(dest)
    temp = folder.with_name(folder.name + ".partial")
    require(not folder.exists() and not temp.exists(), f"Refusing to overwrite {folder}")
    temp.mkdir(parents=True)
    size = record_bytes(bits, 2, layouts)
    encoders = {pair: PQEncoder(pair) for pair in sorted(set(layouts))}
    table = bytearray()
    payload = sha256()
    escapes = bytearray()
    start = time.monotonic()
    with Part(native, "experts", 0, 1) as inp, (temp / "nano-experts.dt").open("xb") as out:
        out.seek(DATA)
        src = sha256(inp.prefix)
        for k, pair in enumerate(layouts):
            enc = encoders[pair]
            for first in range(0, 512, BATCH):
                count = min(BATCH, 512 - first)
                slot = k * 512 + first
                buf = bytearray(count * STRIDE)
                require(inp.fp.readinto(buf) == len(buf), "Truncated source")
                src.update(buf)
                pairs = np.frombuffer(buf, dtype=np.uint8).reshape(count, 2, -1)
                scales, exc = compact_scales(pairs[..., -SCALES:], len(escapes))
                escapes.extend(exc)
                weights = enc(pairs)
                records = np.concatenate((weights[:, :enc.d1], scales[:, 0], weights[:, enc.d1:], scales[:, 1]), axis=-1)
                data = memoryview(records).cast("B")
                require(len(data) == count * size, "Invalid stride")
                for j in range(count):
                    dig = sha256(data[j * size:(j + 1) * size]).digest()
                    table.extend(descriptor(slot + j, dig, bits, 2, layouts))
                payload.update(data)
                require(out.write(data) == len(data), "Short write")
            print(f"layer {LAYERS[k]} {pair} ({k + 1}/28) in {time.monotonic() - start:.1f}s", flush=True)
        for slot in range(MAIN_SLOTS, SLOTS, BATCH):
            count = min(BATCH, SLOTS - slot)
            buf = bytearray(count * STRIDE)
            require(inp.fp.readinto(buf) == len(buf), "Truncated source")
            src.update(buf)
            data = memoryview(buf)
            for j in range(count):
                dig = sha256(data[j * STRIDE:(j + 1) * STRIDE]).digest()
                table.extend(descriptor(slot + j, dig, bits, 2, layouts))
            payload.update(data)
            require(out.write(data) == len(data), "Short write")
        require(src.hexdigest() == expected["nano-experts.dt"]["sha256"], "Wrong source digest")
        require(len(escapes) == SCALE_ESCAPES, "Unexpected escape count")
        payload.update(escapes)
        require(out.write(escapes) == len(escapes), "Short escape stream")
        meta = expert_meta(bits, 2, sha256(escapes).hexdigest(), layouts)
        prefix = make_prefix("experts", meta, out.tell(), SLOTS, payload.digest(), table, bits, 2, layouts)
        out.seek(0)
        out.write(prefix)
    with Part(temp, "experts", bits, 2) as p:
        p.scale_escapes()
        require(p.layout == layouts, "Wrong per-layer layout")
    for part in ("nano-core.dt", "nano-vision.dt"):
        if core_source:
            import os
            os.link(Path(core_source) / part, temp / part)
        else:
            shutil.copyfile(native / part, temp / part)
    temp.rename(folder)
    print("Complete", folder, "layout", layouts, "record", size, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, required=True, choices=[3, 2, 1])
    ap.add_argument("--layouts", required=True, help="JSON file with 28 [b1,b2] pairs")
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--core-source", type=Path)
    args = ap.parse_args()
    build(args.bits, json.loads(Path(args.layouts).read_text()), args.dest, args.core_source)
