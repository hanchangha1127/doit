"""Encode Nano routed experts into the v2 product-quantized DT layout."""
import argparse
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import numpy as np

from doit_dt.format import (
    MAIN_SLOTS, SLOTS, DATA, STRIDE, SCALE_ESCAPES, SCALE_BYTES, expert_meta, make_prefix, descriptor, record_bytes, pq_books, pq_layout, require,
)
from doit_dt.reader import Part

ROOT = Path(__file__).resolve().parent
STEM = "NemoChonk-Nano-95B-A7B-Preview-DT-"
BATCH = 24
SCALES = 98304
N = 4096 * 768


def compact_scales(src, base=0):
    x = np.ascontiguousarray(src)
    require(x.dtype == np.uint8 and x.shape[-1] == SCALES, "Unexpected scale layout")
    codes = np.minimum(x - np.uint8(119), 3)
    rare = codes == 3
    exceptions = x[rare].tobytes()
    packed = codes[..., ::4] | (codes[..., 1::4] << 2) | (codes[..., 2::4] << 4) | (codes[..., 3::4] << 6)
    counts = rare.reshape(-1, 32).sum(1, dtype=np.uint32)
    cursors = counts.cumsum(dtype=np.uint32) - counts + np.uint32(base)
    return np.concatenate((packed, cursors.astype("<u4").view(np.uint8).reshape(*x.shape[:-1], -1)), axis=-1), exceptions


def expand_scales(block, exceptions, base=0):
    raw = np.ascontiguousarray(block)
    x = raw[..., : SCALES // 4]
    codes = ((x[..., None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(*x.shape[:-1], SCALES)
    rare = codes == 3
    offsets = raw[..., SCALES // 4 :].copy().view("<u4").ravel()
    counts = rare.reshape(-1, 32).sum(1, dtype=np.uint32)
    end = base + int(counts.sum())
    require(end <= len(exceptions) and np.array_equal(offsets + counts, counts.cumsum() + base), "Bad scale cursor")
    codes += 119
    codes[rare] = np.frombuffer(exceptions, dtype=np.uint8, offset=base, count=end - base)
    return codes, end


class PQEncoder:
    def __init__(self, layout):
        import torch
        from train_codebooks import MX
        from doit_runtime.kernels import compile_hip, check, P
        self.layout = layout
        self.b1, self.b2 = layout
        torch.set_num_threads(4)
        self.hip, self.module = compile_hip(
            (ROOT / "doit_runtime/pq.hip").read_bytes(),
            [f"-DDT_B1={self.b1}".encode(), f"-DDT_B2={self.b2}".encode(), f"-DDT_SCALE={SCALE_BYTES}".encode(), b"-std=c++17"],
        )
        self.fn = P()
        check(self.hip.hipModuleGetFunction(c.byref(self.fn), self.module, b"pq_encode"), "pq_encode")
        # Every four-weight magnitude pattern is a 12-bit key.
        keys = torch.arange(4096, dtype=torch.int64)
        mags = torch.from_numpy(MX[:8])
        patterns = torch.stack([mags[(keys >> (3 * t)) & 7] for t in range(4)], dim=1).float()
        books = pq_books()
        tables = []
        for proj, b in enumerate(layout):
            book = torch.tensor(books[str(proj)][str(b)], dtype=torch.float32)
            if b == 0:
                tables.append(torch.zeros(4096, dtype=torch.int16))
            else:
                tables.append((patterns @ book.T - 0.5 * book.square().sum(1)).argmax(1).to(torch.int16))
        self.lookup = torch.stack(tables).contiguous().cuda()
        torch.cuda.synchronize()
        self.h1 = N // 8 + self.b1 * N // 32 + SCALE_BYTES
        self.h2 = N // 8 + self.b2 * N // 32 + SCALE_BYTES
        self.d1, self.d2 = self.h1 - SCALE_BYTES, self.h2 - SCALE_BYTES

    def __call__(self, x):
        import torch
        from doit_runtime.kernels import check, P
        x = np.ascontiguousarray(x)
        if not (x.flags.c_contiguous and x.dtype == np.uint8 and x.shape[1:] == (2, STRIDE // 2) and 0 < len(x) <= BATCH):
            print("BAD", x.shape, x.dtype, x.flags, len(x), BATCH, STRIDE//2, flush=True)
        require(x.flags.c_contiguous and x.dtype == np.uint8 and x.shape[1:] == (2, STRIDE // 2) and 0 < len(x) <= BATCH, "Invalid batch")
        source = torch.from_numpy(x).cuda()
        out = torch.empty((len(x), self.d1 + self.d2), dtype=torch.uint8, device="cuda")
        params = [P(t.data_ptr()) for t in (source, self.lookup, out)]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.fn, (N // 8 // 4) // 256, len(x) * 2, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "pq_encode",
        )
        return out.cpu().numpy()


def pack(source, folder, bits, layout=None):
    layout = pq_layout(bits, layout)
    original = 0
    manifest = "nano-native"
    expected = json.loads((ROOT / "reports" / (manifest + ".json")).read_bytes())["files"]
    size = record_bytes(bits, 2, layout)
    temp = folder.with_name(folder.name + ".partial")
    require(not folder.exists() and not temp.exists(), "Refusing to replace an existing set")
    require(shutil.disk_usage(folder.parent).free >= sum(v["size"] for v in expected.values()), "Insufficient space")
    start = time.monotonic()
    with Part(source, "experts", original, 1) as inp:
        require(inp.size == expected["nano-experts.dt"]["size"], "Wrong source size")
        encode = PQEncoder(layout) if bits else None
        temp.mkdir()
        src = sha256(inp.prefix)
        table = bytearray()
        escapes = bytearray()
        payload = sha256()
        with (temp / "nano-experts.dt").open("xb") as out:
            out.seek(DATA)
            for first, last in ((0, MAIN_SLOTS), (MAIN_SLOTS, SLOTS)):
                for start_slot in range(first, last, BATCH):
                    count = min(last - start_slot, BATCH)
                    length = STRIDE if first else record_bytes(original)
                    buf = bytearray(count * length)
                    require(inp.fp.readinto(buf) == len(buf), "Truncated source")
                    src.update(buf)
                    if not first:
                        pairs = np.frombuffer(buf, dtype=np.uint8).reshape(count, 2, -1)
                        scales, exc = compact_scales(pairs[..., -SCALES:], len(escapes))
                        escapes.extend(exc)
                        weights = encode(pairs) if encode else pairs[..., :-SCALES]
                        if encode:
                            records = np.concatenate(
                                (weights[:, : encode.d1], scales[:, 0], weights[:, encode.d1 :], scales[:, 1]), axis=-1
                            )
                        else:
                            records = np.concatenate((weights, scales), axis=-1)
                        data = memoryview(records).cast("B")
                    else:
                        data = memoryview(buf)
                    width = STRIDE if first else size
                    require(len(data) == count * width, "Invalid stride")
                    for j in range(count):
                        dig = sha256(data[j * width : (j + 1) * width]).digest()
                        table.extend(descriptor(start_slot + j, dig, bits, 2, layout))
                    payload.update(data)
                    require(out.write(data) == len(data), "Short write")
                    if (start_slot + count) % 512 == 0 or start_slot + count == last:
                        print(f"Q{bits}{layout}: {start_slot + count}/{SLOTS} in {time.monotonic() - start:.1f}s", flush=True)
            require(src.hexdigest() == expected["nano-experts.dt"]["sha256"], "Wrong source digest")
            require(len(escapes) == SCALE_ESCAPES, "Unexpected scale count")
            payload.update(escapes)
            require(out.write(escapes) == len(escapes), "Short escape stream")
            meta = expert_meta(bits, 2, sha256(escapes).hexdigest(), layout)
            prefix = make_prefix("experts", meta, out.tell(), SLOTS, payload.digest(), table, bits, 2, layout)
            out.seek(0)
            out.write(prefix)
    with Part(temp, "experts", bits, 2) as result:
        result.scale_escapes()
        require(result.layout == layout, "Wrong encoded layout")
    for part in ("nano-core.dt", "nano-vision.dt"):
        shutil.copyfile(source / part, temp / part)
    temp.rename(folder)
    print("Complete", folder, "layout", layout, "record bytes", size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, required=True, choices=[3, 2, 1])
    parser.add_argument("--layout", type=int, nargs=2, metavar=("W1_BITS", "W2_BITS"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    source = args.source or ROOT.parent / (STEM + "Native")
    pack(source, args.dest, args.bits, args.layout)
