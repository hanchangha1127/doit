"""Reusable Flash prologue for the public, empty chat template only.

Never pass request text, user tokens or a live conversation state to this module.
The on-disk format is raw tensors with fixed expected shapes, not executable pickle.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch
from mistral_common.protocol.instruct.request import ChatCompletionRequest

from .kv import width
from .settings import STATS

ROOT = Path(__file__).resolve().parents[1] / ".runtime" / "flash-template"
SCHEMA = "flash-template-1"


def prologue(tokenizer, effort):
    req = ChatCompletionRequest(
        messages=[{"role": "user", "content": ""}],
        reasoning_effort="low" if effort == "off" else effort,
    )
    tokens = list(tokenizer.encode_chat_completion(req).tokens)
    if tokens[-2:] != [3, 4] or len(tokens) > 128:
        return []
    return tokens[:-1]


def schema(pattern, n, bits):
    for i, kind in enumerate(pattern):
        if kind == "M":
            yield i, ((torch.bfloat16, (3, 40 * 704)), (torch.float32, (40, 128, 64)))
        if kind == "*":
            dtype = torch.bfloat16 if bits == 16 else torch.uint8
            kv = (dtype, (n, width(bits)))
            yield i, (kv, kv, (torch.bfloat16, (n, 128)))
    yield -1, ((torch.bfloat16, (n, 5632)),)


def identity(model, ids, bits, flash):
    attributes = [
        SCHEMA,
        model.core_digest,
        model.cache.part.payload_hash.hex(),
        ids,
        bits,
        flash,
        model.pattern,
        torch.__version__,
        torch.version.hip,
        model.stats["gpu"],
    ]
    return hashlib.sha256(json.dumps(attributes, separators=(",", ":")).encode()).digest()


def read_snapshot(path, key, layout, device):
    size = sum(math.prod(shape) * dtype.itemsize for _, spec in layout for dtype, shape in spec)
    if path.stat().st_size != size + 64:
        raise ValueError("Template length changed")
    with path.open("rb") as stream:
        if stream.read(32) != key:
            raise ValueError("Wrong template key")
        expected = stream.read(32)
        data = bytearray(size)
        if stream.readinto(data) != size or hashlib.sha256(data).digest() != expected:
            raise ValueError("Invalid template checksum")
    state = {}
    offset = 0
    for i, spec in layout:
        row = []
        for dtype, shape in spec:
            n = math.prod(shape)
            x = torch.frombuffer(data, dtype=dtype, count=n, offset=offset).reshape(shape)
            offset += n * dtype.itemsize
            row.append(x.to(device, copy=True))
        state[i] = tuple(row)
    hidden = state.pop(-1)[0]
    return state, hidden


def write_snapshot(path, key, layout, state, h):
    path.parent.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(key + bytes(32))
        for i, spec in layout:
            row = (h,) if i == -1 else state[i]
            for t, (dtype, shape) in zip(row, spec, strict=True):
                if tuple(t.shape) != shape or t.dtype != dtype:
                    raise ValueError("Incompatible template layout")
                b = t.contiguous().view(torch.uint8).cpu().numpy()
                digest.update(b)
                stream.write(b)
        stream.seek(32)
        stream.write(digest.digest())
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


@torch.inference_mode()
def prime(model, settings, build=True):
    """Materialize the fixed header before accepting requests, or load a verified local snapshot."""
    st = model.stats
    ids = prologue(model.tokenizer, settings["thinking"])
    if not ids:
        return
    bits = settings["kv_bits"]
    key = identity(model, ids, bits, settings["flash_attention"])
    if model.prefix.fixed and model.prefix.fixed[0] == tuple(ids):
        return
    path = ROOT / (key.hex() + ".bin")
    layout = list(schema(model.pattern, len(ids), bits))
    start = time.perf_counter()
    before = st["read_bytes"]
    st.update(
        phase="warming",
        template_seconds=0,
        template_bytes=0,
        template_tokens=0,
        template_source="pending",
        load_pct=95,
    )
    try:
        state, h = read_snapshot(path, key, layout, "cuda")
        source = "disk"
    except (OSError, ValueError):
        if not build:
            st.update(template_source="not built", load_pct=100)
            return
        state = {}
        h, _ = model.forward(model.embed(ids), state)
        source = "built"
        try:
            write_snapshot(path, key, layout, state, h)
        except (OSError, ValueError) as exc:
            print(f"Template saved only in memory: {exc}", flush=True)
            source = "memory"
    model.prefix.pin(ids, state, h)
    torch.cuda.current_stream().synchronize()
    st.update(
        template_tokens=len(ids),
        template_source=source,
        template_seconds=time.perf_counter() - start,
        template_bytes=st["read_bytes"] - before,
        load_pct=100,
    )
    for key in STATS:
        if key != "cached_bytes":
            st[key] = 0
    print(f"Template {source}: {len(ids)} tokens in {st['template_seconds']:.2f} s", flush=True)
