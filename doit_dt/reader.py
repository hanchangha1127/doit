"""DT readers. Use one Part per concurrent disk worker or read with independent handles."""

import hashlib
import os
from pathlib import Path

from .format import (
    DATA,
    RECORD,
    STRIDE,
    record_bytes,
    decode_prefix,
    expert_offset,
    filename,
    require,
    slot_of,
)


class Part:
    def __init__(self, directory, part, bits=0):
        self.bits = bits
        self.role = part
        self.path = Path(directory) / filename(part)
        self.fp = self.path.open("rb", buffering=0)
        try:
            self.size = os.fstat(self.fp.fileno()).st_size
            self.prefix = self.fp.read(DATA)
            self.meta, self.table, self.payload_hash = decode_prefix(self.prefix, part, self.size, bits)
            for group in ("tensors", "assets"):
                for key, desc in self.meta.get(group, {}).items():
                    off, nb = desc["offset"], desc["nbytes"]
                    require(
                        DATA <= off and 0 < nb <= self.size - off and off % 4096 == 0,
                        f"Invalid range: {key}",
                    )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.fp.close()

    def get(self, name, group="tensors"):
        desc = self.meta[group][name]
        self.fp.seek(desc["offset"])
        block = self.fp.read(desc["nbytes"])
        require(
            len(block) == desc["nbytes"] and hashlib.sha256(block).hexdigest() == desc["sha256"],
            f"Corrupt asset/tensor: {name}",
        )
        return block

    def expert_ranges(self, layer, ids, mtp=False, max_group=4):
        """Sorted, deduplicated, gap-free read plan. Each span has consecutive expert IDs."""
        require(
            self.role == "experts" and max_group > 0, "Expected expert part and positive group size"
        )
        groups = []
        for slot in sorted({slot_of(layer, i, mtp) for i in ids}):
            if groups and groups[-1][-1] + 1 == slot and len(groups[-1]) < max_group:
                groups[-1].append(slot)
            else:
                groups.append([slot])
        return [
            (
                expert_offset(g[0], self.bits),
                len(g) * (STRIDE if mtp else record_bytes(self.bits)),
                tuple(g),
            )
            for g in groups
        ]

    def read_into(self, offset, buffer):
        view = memoryview(buffer).cast("B")
        require(DATA <= offset and offset + len(view) <= self.size, "Read outside payload")
        self.fp.seek(offset)
        while view:
            n = self.fp.readinto(view)
            if not n:
                raise EOFError(self.path)
            view = view[n:]

    def digest(self, slot):
        return RECORD.unpack_from(self.table, slot * RECORD.size)[-1]

    def expert(self, layer, expert, mtp=False):
        require(self.role == "experts", "Not an expert container")
        slot = slot_of(layer, expert, mtp)
        block = bytearray(STRIDE if mtp else record_bytes(self.bits))
        self.read_into(expert_offset(slot, self.bits), block)
        require(hashlib.sha256(block).digest() == self.digest(slot), f"Bad expert: {slot}")
        return block
