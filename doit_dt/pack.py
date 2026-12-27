"""Bounded-memory conversion. Write a private staging directory, then verify before publishing."""

import hashlib
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

from .format import (
    DATA,
    GRANULARITY,
    SHARDS,
    SLOTS,
    STRIDE,
    descriptor,
    expert_meta,
    filename,
    make_prefix,
    require,
)
from .nano import expert_spans, plain_plan, source

CHUNK = 8 * 1024 * 1024


class Writer:
    def __init__(self, fp, part, length):
        self.fp, self.part, self.length = fp, part, length
        self.hash = hashlib.sha256()
        self.started = self.last = time.monotonic()
        self.pos = DATA
        fp.write(bytes(DATA))
        print(f"Writing {part}: {length:,} bytes", flush=True)

    def write(self, data):
        require(self.fp.write(data) == len(data), "Short write")
        self.hash.update(data)
        self.pos += len(data)
        now = time.monotonic()
        if now - self.last >= 15:
            print(
                f"{self.part}: {self.pos / self.length:.1%}, "
                f"{(self.pos - DATA) / (now - self.started) / 1e6:.1f} MB/s",
                flush=True,
            )
            self.last = now

    def pad(self, offset):
        require(0 <= offset - self.pos < GRANULARITY * 2, "Invalid padding")
        if self.pos != offset:
            self.write(bytes(offset - self.pos))

    def copy(self, fp, start, size, digest=None):
        fp.seek(start)
        if digest is None:
            digest = hashlib.sha256()
        while size:
            block = fp.read(min(CHUNK, size))
            require(block, f"Short read in {fp.name}")
            digest.update(block)
            self.write(block)
            size -= len(block)
        return digest.digest()

    def finish(self, meta, count, table=b""):
        self.pad(self.length)
        prefix = make_prefix(self.part, meta, self.length, count, self.hash.digest(), table)
        self.fp.seek(0)
        self.fp.write(prefix)
        self.fp.flush()
        os.fsync(self.fp.fileno())
        print(f"{self.part}: written and flushed, payload SHA256 {self.hash.hexdigest()}", flush=True)


def write_part(part, stage, files, weights, resources, plan, spans):
    meta, length = plan
    with (stage / filename(part)).open("xb") as output:
        writer = Writer(output, part, length)
        if part == "experts":
            table = bytearray()
            for slot, runs in enumerate(spans):
                digest = hashlib.sha256()
                for shard, start, size, _ in runs:
                    writer.copy(files[shard], start, size, digest)
                table.extend(descriptor(slot, digest.digest()))
            writer.finish(meta, SLOTS, table)
        else:
            for key, desc in meta["tensors"].items():
                writer.pad(desc["offset"])
                shard, start, size = weights[key][:3]
                desc["sha256"] = writer.copy(files[shard], start, size).hex()
            for name, desc in meta["assets"].items():
                writer.pad(desc["offset"])
                data = resources[name]
                desc["sha256"] = hashlib.sha256(data).hexdigest()
                writer.write(data)
            writer.finish(meta, len(meta["tensors"]))


def stage_files(src: Path, stage: Path):
    """Low-level writer. Use pack() to verify and publish the result."""
    resources, weights = source(src)
    spans = expert_spans(weights)
    plans = {part: plain_plan(part, weights, resources) for part in ("core", "vision")}
    plans["experts"] = (expert_meta(), DATA + SLOTS * STRIDE)
    needed = sum(size for _, size in plans.values())
    require(shutil.disk_usage(stage.parent).free >= needed, f"Need {needed:,} free bytes")
    stage.mkdir(exist_ok=False)
    with ExitStack() as stack:
        files = {n: stack.enter_context((src / n).open("rb", buffering=0)) for n in SHARDS}
        for part in ("core", "vision", "experts"):
            write_part(part, stage, files, weights, resources, plans[part], spans)


def pack(src: Path, dest: Path):
    from .verify import verify

    require(not dest.exists(), f"Destination already exists: {dest}")
    stage = dest.with_name(dest.name + ".partial")
    stage_files(src, stage)
    result = verify(stage)
    require(not dest.exists(), f"Destination appeared during conversion: {dest}")
    stage.rename(dest)
    return result
