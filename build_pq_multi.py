"""Build several PQ v2 Nano sets from one sequential read of the Native expert file."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import numpy as np

from compact_nano import PQEncoder, compact_scales, SCALES, SCALE_ESCAPES, ROOT, STEM, BATCH, STRIDE, DATA, MAIN_SLOTS, SLOTS
from doit_dt.format import expert_meta, make_prefix, descriptor, record_bytes, pq_layout, require
from doit_dt.reader import Part


def build(configs, source, link_core=None):
    native = ROOT.parent / (STEM + "Native")
    expected = json.loads((ROOT / "reports/nano-native.json").read_bytes())["files"]
    states = []
    for bits, layout, dest in configs:
        layout = pq_layout(bits, layout)
        folder = Path(dest)
        temp = folder.with_name(folder.name + ".partial")
        require(not folder.exists() and not temp.exists(), f"Refusing to overwrite {folder}")
        temp.mkdir(parents=True)
        state = dict(bits=bits, layout=layout, folder=folder, temp=temp, encoder=PQEncoder(layout),
                     fp=(temp / "nano-experts.dt").open("xb"), table=bytearray(), payload=sha256(),
                     size=record_bytes(bits, 2, layout))
        state["fp"].seek(DATA)
        states.append(state)
    start = time.monotonic()
    with Part(native, "experts", 0, 1) as inp:
        require(inp.size == expected["nano-experts.dt"]["size"], "Wrong source size")
        src = sha256(inp.prefix)
        escapes = bytearray()
        for first, last in ((0, MAIN_SLOTS), (MAIN_SLOTS, SLOTS)):
            for start_slot in range(first, last, BATCH):
                count = min(last - start_slot, BATCH)
                buf = bytearray(count * STRIDE)
                require(inp.fp.readinto(buf) == len(buf), "Truncated source")
                src.update(buf)
                if not first:
                    pairs = np.frombuffer(buf, dtype=np.uint8).reshape(count, 2, -1)
                    scales, exc = compact_scales(pairs[..., -SCALES:], len(escapes))
                    escapes.extend(exc)
                for st in states:
                    if not first:
                        weights = st["encoder"](pairs)
                        enc = st["encoder"]
                        records = np.concatenate((weights[:, :enc.d1], scales[:, 0], weights[:, enc.d1:], scales[:, 1]), axis=-1)
                        data = memoryview(records).cast("B")
                    else:
                        data = memoryview(buf)
                    width = STRIDE if first else st["size"]
                    require(len(data) == count * width, "Invalid stride")
                    for j in range(count):
                        dig = sha256(data[j * width:(j + 1) * width]).digest()
                        st["table"].extend(descriptor(start_slot + j, dig, st["bits"], 2, st["layout"]))
                    st["payload"].update(data)
                    require(st["fp"].write(data) == len(data), "Short write")
                if (start_slot + count) % 512 == 0 or start_slot + count == last:
                    print(f"{start_slot + count}/{SLOTS} in {time.monotonic() - start:.1f}s", flush=True)
        require(src.hexdigest() == expected["nano-experts.dt"]["sha256"], "Wrong source digest")
        require(len(escapes) == SCALE_ESCAPES, "Unexpected escape count")
        for st in states:
            st["payload"].update(escapes)
            require(st["fp"].write(escapes) == len(escapes), "Short escape stream")
            meta = expert_meta(st["bits"], 2, sha256(escapes).hexdigest(), st["layout"])
            prefix = make_prefix("experts", meta, st["fp"].tell(), SLOTS, st["payload"].digest(), st["table"], st["bits"], 2, st["layout"])
            st["fp"].seek(0)
            st["fp"].write(prefix)
            st["fp"].close()
    for st in states:
        with Part(st["temp"], "experts", st["bits"], 2) as p:
            p.scale_escapes()
            require(p.layout == st["layout"], "Wrong layout")
        for part in ("nano-core.dt", "nano-vision.dt"):
            if link_core is not None:
                import os
                os.link(Path(link_core) / part, st["temp"] / part)
            else:
                shutil.copyfile(native / part, st["temp"] / part)
        st["temp"].rename(st["folder"])
        print("Complete", st["folder"], "layout", st["layout"], "record", st["size"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", nargs=3, action="append", metavar=("BITS", "B1,B2", "DEST"), required=True)
    ap.add_argument("--core-source", type=Path)
    args = ap.parse_args()
    configs = []
    for bits, layout, dest in args.build:
        configs.append((int(bits), tuple(int(x) for x in layout.split(",")), Path(dest)))
    build(configs, None, args.core_source)
