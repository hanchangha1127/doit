"""Build Flash Q3/Q2/Q1 v2 sets from one sequential read of the Native experts."""

import argparse
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time

import doit_dt
doit_dt._variant = "flash"

import numpy as np
import torch

from doit_dt.format import (
    DATA,
    MAIN_SLOTS,
    PER_LAYER,
    SLOTS,
    STRIDE,
    SCALE_BYTES,
    descriptor,
    expert_meta,
    make_prefix,
    pq_books,
    pq_layout,
    record_bytes,
    require,
)
from doit_dt.reader import Part
from doit_runtime.kernels import P, check, compile_hip
from train_codebooks import MX

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT.parent / "NemoChonk-Flash-422B-A24B-Preview-DT-Native"
SOURCE = json.loads((ROOT / "reports/flash-native.json").read_bytes())["files"]
N = 11_010_048
SCALES = N // 32
BATCH = 8


def compact_scales(src, base=0):
    x = np.ascontiguousarray(src)
    require(x.dtype == np.uint8 and x.shape[-1] == SCALES, "Unexpected Flash scale layout")
    codes = np.minimum(x - np.uint8(119), 3)
    rare = codes == 3
    exceptions = x[rare].tobytes()
    packed = (
        codes[..., ::4]
        | (codes[..., 1::4] << 2)
        | (codes[..., 2::4] << 4)
        | (codes[..., 3::4] << 6)
    )
    counts = rare.reshape(-1, 32).sum(1, dtype=np.uint32)
    cursors = counts.cumsum(dtype=np.uint32) - counts + np.uint32(base)
    return (
        np.concatenate(
            (packed, cursors.astype("<u4").view(np.uint8).reshape(*x.shape[:-1], -1)), axis=-1
        ),
        exceptions,
    )


class PQEncoder:
    def __init__(self, layout):
        self.layout = tuple(layout)
        self.b1, self.b2 = self.layout
        torch.set_num_threads(4)
        self.hip, self.module = compile_hip(
            (ROOT / "doit_runtime/pq.hip").read_bytes(),
            [
                f"-DDT_N={N}".encode(),
                f"-DDT_B1={self.b1}".encode(),
                f"-DDT_B2={self.b2}".encode(),
                f"-DDT_SCALE={SCALE_BYTES}".encode(),
                b"-std=c++17",
            ],
        )
        self.fn = P()
        check(self.hip.hipModuleGetFunction(c.byref(self.fn), self.module, b"pq_encode"), "pq_encode")
        keys = torch.arange(4096, dtype=torch.int64)
        mags = torch.from_numpy(MX[:8])
        patterns = torch.stack([mags[(keys >> (3 * t)) & 7] for t in range(4)], dim=1).float()
        books = pq_books()
        tables = []
        for proj, b in enumerate(self.layout):
            book = torch.tensor(books[str(proj)][str(b)], dtype=torch.float32)
            tables.append((patterns @ book.T - 0.5 * book.square().sum(1)).argmax(1).to(torch.int16))
        self.lookup = torch.stack(tables).contiguous().cuda()
        torch.cuda.synchronize()
        self.d1 = N // 8 + self.b1 * N // 32
        self.d2 = N // 8 + self.b2 * N // 32

    def __call__(self, x):
        x = np.ascontiguousarray(x)
        require(
            x.flags.c_contiguous
            and x.dtype == np.uint8
            and x.shape[1:] == (2, STRIDE // 2)
            and 0 < len(x) <= BATCH,
            "Invalid Flash PQ batch",
        )
        source = torch.from_numpy(x).cuda()
        out = torch.empty((len(x), self.d1 + self.d2), dtype=torch.uint8, device="cuda")
        params = [P(t.data_ptr()) for t in (source, self.lookup, out)]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.fn,
                (N // 8 // 4) // 256,
                len(x) * 2,
                1,
                256,
                1,
                1,
                0,
                P(torch.cuda.current_stream().cuda_stream),
                ptrs,
                None,
            ),
            "pq_encode_flash",
        )
        return out.cpu().numpy()


def link_or_copy(source, dest):
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def build(source, dest, bits, core_source=None):
    require(len(bits) == len(set(bits)) > 0, "Duplicate or missing profile")
    folders = {b: dest / f"{NATIVE.name[:-6]}Q{b}" for b in bits}
    temp = {b: p.with_suffix(".partial") for b, p in folders.items()}
    for p in [*folders.values(), *temp.values()]:
        require(not p.exists(), f"Refusing to overwrite {p}")
    expected = sum(
        DATA + MAIN_SLOTS * record_bytes(b, 2, pq_layout(b)) + PER_LAYER * STRIDE
        for b in bits
    )
    require(shutil.disk_usage(dest).free > expected + 8_000_000_000, "Insufficient free space")
    start = time.monotonic()
    states = []
    for b in bits:
        layout = pq_layout(b)
        p = temp[b]
        p.mkdir(parents=True)
        state = dict(
            bits=b,
            layout=layout,
            folder=folders[b],
            temp=p,
            encoder=PQEncoder(layout),
            fp=(p / "flash-experts.dt").open("xb"),
            table=bytearray(),
            payload=sha256(),
            size=record_bytes(b, 2, layout),
        )
        state["fp"].seek(DATA)
        states.append(state)
    escapes = bytearray()
    try:
        with Part(source, "experts", 0, 1) as inp:
            require(inp.size == SOURCE["flash-experts.dt"]["size"], "Wrong source size")
            src = sha256(inp.prefix)
            for first, last in ((0, MAIN_SLOTS), (MAIN_SLOTS, SLOTS)):
                for start_slot in range(first, last, BATCH):
                    count = min(last - start_slot, BATCH)
                    buf = bytearray(count * STRIDE)
                    require(inp.fp.readinto(buf) == len(buf), "Truncated Flash source")
                    src.update(buf)
                    if not first:
                        pairs = np.frombuffer(buf, dtype=np.uint8).reshape(count, 2, -1)
                        scales, exc = compact_scales(pairs[..., -SCALES :], len(escapes))
                        escapes.extend(exc)
                    for st in states:
                        if not first:
                            weights = st["encoder"](pairs)
                            records = np.concatenate(
                                (
                                    weights[:, : st["encoder"].d1],
                                    scales[:, 0],
                                    weights[:, st["encoder"].d1 :],
                                    scales[:, 1],
                                ),
                                axis=-1,
                            )
                            data = memoryview(records).cast("B")
                        else:
                            data = memoryview(buf)
                        width = STRIDE if first else st["size"]
                        require(len(data) == count * width, "Invalid Flash stride")
                        for j in range(count):
                            dig = sha256(data[j * width : (j + 1) * width]).digest()
                            st["table"].extend(
                                descriptor(start_slot + j, dig, st["bits"], 2, st["layout"])
                            )
                        st["payload"].update(data)
                        require(st["fp"].write(data) == len(data), "Short Flash write")
                    if (start_slot + count) % 512 == 0 or start_slot + count == last:
                        print(
                            f"Flash: {start_slot + count}/{SLOTS} in {time.monotonic() - start:.1f}s "
                            f"escapes={len(escapes)}",
                            flush=True,
                        )
            require(
                src.hexdigest() == SOURCE["flash-experts.dt"]["sha256"],
                "Wrong Flash source digest",
            )
        require(len(escapes) > 0, "Missing Flash scale escapes")
        escape_sha = sha256(escapes).hexdigest()
        for st in states:
            st["payload"].update(escapes)
            require(st["fp"].write(escapes) == len(escapes), "Short Flash escape stream")
            meta = expert_meta(
                st["bits"], 2, escape_sha, st["layout"], escape_count=len(escapes)
            )
            prefix = make_prefix(
                "experts",
                meta,
                st["fp"].tell(),
                SLOTS,
                st["payload"].digest(),
                st["table"],
                st["bits"],
                2,
                st["layout"],
            )
            st["fp"].seek(0)
            st["fp"].write(prefix)
            st["fp"].close()
        for st in states:
            with Part(st["temp"], "experts", st["bits"], 2) as result:
                result.scale_escapes()
                require(result.layout == st["layout"], "Wrong encoded Flash layout")
            for name in ("flash-core.dt", "flash-vision.dt"):
                link_or_copy(Path(core_source or source) / name, st["temp"] / name)
            st["temp"].rename(st["folder"])
            print(
                f"Complete {st['folder']} layout={st['layout']} record={st['size']} "
                f"escapes={len(escapes)} in {time.monotonic() - start:.1f}s",
                flush=True,
            )
    finally:
        for st in states:
            if not st["fp"].closed:
                st["fp"].close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=NATIVE)
    ap.add_argument("--dest", type=Path, default=NATIVE.parent)
    ap.add_argument("--bits", nargs="+", type=int, choices=(1, 2, 3), default=[3, 2, 1])
    ap.add_argument("--core-source", type=Path)
    args = ap.parse_args()
    build(args.source, args.dest, args.bits, args.core_source)
