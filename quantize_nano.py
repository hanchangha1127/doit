"""Create independent Nano Q sets. The native source and its metadata are read-only."""

import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import shutil
import time

import torch
from doit_dt.format import (
    DATA,
    MAIN_SLOTS,
    PER_LAYER,
    SLOTS,
    STRIDE,
    descriptor,
    expert_meta,
    make_prefix,
    palettes,
    record_bytes,
    require,
)
from doit_dt.reader import Part
from doit_runtime.kernels import P, check, compile_hip
from train_codebooks import MX

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT.parent / "NemoChonk-Nano-95B-A7B-Preview-DT-Native"
SOURCE = json.loads((ROOT / "reports/nano-native.json").read_bytes())["files"]
BATCH = 16


class Encoder:
    def __init__(self, bits):
        self.bits = bits
        self.hip, self.module = compile_hip(
            (ROOT / "doit_runtime/quantize.hip").read_bytes(),
            [f"-DDT_BITS={bits}".encode(), b"-std=c++17"],
        )
        self.fn = P()
        check(self.hip.hipModuleGetFunction(c.byref(self.fn), self.module, b"quantize"), "quantize")
        if bits == 1:
            # Look up the nearest vector in each half for all four-weight input patterns.
            raw = torch.arange(65536)[:, None]
            data = torch.from_numpy(MX)[(raw >> (4 * torch.arange(4))) & 7]
            book = torch.tensor(palettes(bits))
            costs = ((data[:, None, :] - book) ** 2).sum(-1).view(-1, 2, 32)
            loss, nearest = costs.min(2)
            self.nearest = nearest.byte().contiguous().cuda()
            self.loss = loss.contiguous().cuda()
            return
        costs = (torch.tensor(palettes(bits))[:, :, None] - torch.from_numpy(MX)) ** 2
        self.loss, self.nearest = costs.min(1)
        self.loss = self.loss.contiguous().cuda()
        self.nearest = self.nearest.byte().contiguous().cuda()

    def __call__(self, native):
        require(
            native.ndim == 2
            and native.shape[1] == STRIDE
            and native.is_cuda
            and native.is_contiguous()
            and native.dtype == torch.uint8
            and 0 < len(native) <= BATCH,
            "Invalid native batch",
        )
        packed = torch.empty((len(native), record_bytes(self.bits)), device="cuda", dtype=torch.uint8)
        params = [P(t.data_ptr()) for t in (native, packed, self.loss, self.nearest)]
        ptrs = (P * 4)(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.fn,
                4096 * 768 // (64 if self.bits == 1 else 4 << self.bits) // 256,
                len(native) * 2,
                1,
                256,
                1,
                1,
                0,
                P(torch.cuda.current_stream().cuda_stream),
                ptrs,
                None,
            ),
            "encode",
        )
        return packed


class Output:
    def __init__(self, folder, bits):
        self.bits = bits
        self.encoder = Encoder(bits)
        self.folder = folder
        self.folder.mkdir()
        self.fp = (folder / "nano-experts.dt").open("xb")
        self.fp.seek(DATA)
        self.payload = hashlib.sha256()
        self.table = bytearray()

    def write(self, start, raw, gpu):
        block = memoryview(self.encoder(gpu).cpu().numpy()).cast("B") if gpu is not None else raw
        size = record_bytes(self.bits) if gpu is not None else STRIDE
        for i in range(0, len(block), size):
            digest = hashlib.sha256(block[i : i + size]).digest()
            self.table.extend(descriptor(start + i // size, digest, self.bits))
        self.payload.update(block)
        require(self.fp.write(block) == len(block), "Short write")

    def finish(self):
        prefix = make_prefix(
            "experts",
            expert_meta(self.bits),
            self.fp.tell(),
            SLOTS,
            self.payload.digest(),
            self.table,
            self.bits,
        )
        self.fp.seek(0)
        self.fp.write(prefix)
        self.fp.close()


def convert(source, dest, bits):
    require(len(bits) == len(set(bits)) > 0, "Duplicate or missing profile")
    folders = {b: dest / f"{NATIVE.name[:-6]}Q{b}" for b in bits}
    temp = {b: p.with_suffix(".partial") for b, p in folders.items()}
    for p in [*folders.values(), *temp.values()]:
        require(not p.exists(), f"Refusing to overwrite {p}")
    total = sum(
        DATA
        + MAIN_SLOTS * record_bytes(b)
        + PER_LAYER * STRIDE
        + sum(SOURCE[f"nano-{part}.dt"]["size"] for part in ("core", "vision"))
        for b in bits
    )
    require(shutil.disk_usage(dest).free > total, "Insufficient free space")
    start = time.monotonic()
    with Part(source, "experts") as part:
        src = hashlib.sha256(part.prefix)
        outs = []
        try:
            for b in bits:
                outs.append(Output(temp[b], b))
            for slot in range(0, SLOTS, BATCH):
                raw = memoryview(part.fp.read(BATCH * STRIDE))
                require(len(raw) == BATCH * STRIDE, "Truncated source")
                src.update(raw)
                gpu = (
                    torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, STRIDE).cuda()
                    if slot < MAIN_SLOTS
                    else None
                )
                for out in outs:
                    out.write(slot, raw, gpu)
                if (slot + BATCH) % 256 == 0:
                    print(f"{slot + BATCH}/{SLOTS} after {time.monotonic() - start:.1f}s", flush=True)
            require(
                src.hexdigest() == SOURCE["nano-experts.dt"]["sha256"], "Not the verified Nano source"
            )
            for out in outs:
                out.finish()
                with Part(out.folder, "experts", out.bits) as result:
                    require(
                        all(part.digest(i) == result.digest(i) for i in range(MAIN_SLOTS, SLOTS)),
                        "Changed MTP",
                    )
        finally:
            for out in outs:
                out.fp.close()
    for name in ("nano-core.dt", "nano-vision.dt"):
        for b, folder in temp.items():
            shutil.copyfile(source / name, folder / name)
            print("Copied", name, b, flush=True)
    for b, folder in temp.items():
        folder.rename(folders[b])
        print("Wrote", folders[b], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=NATIVE, type=Path)
    ap.add_argument("--dest", default=NATIVE.parent, type=Path)
    ap.add_argument("--bits", nargs="+", choices=(1, 2, 3), type=int, default=[3, 2, 1])
    args = ap.parse_args()
    convert(args.source, args.dest, args.bits)
