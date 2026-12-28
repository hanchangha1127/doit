import unittest
from unittest.mock import patch
import torch

from doit_dt.format import (
    DATA,
    MAIN_SLOTS,
    SLOTS,
    STRIDE,
    RECORD,
    MXFP4_NATIVE,
    descriptor,
    expert_meta,
    expert_offset,
    record_bytes,
    make_prefix,
    decode_prefix,
)
from doit_runtime.cache import staging
from doit_runtime.catalog import discover, inspect_set
from server import DEFAULT_FOLDER


class QuantizedExperts(unittest.TestCase):
    def test_offsets_and_mixed_header(self):
        for bits, size in ((1, 2064384), (2, 2162688), (3, 2752512)):
            self.assertEqual(record_bytes(bits), size)
            self.assertEqual(size % (32768 if bits == 1 else 65536), 0)
            self.assertEqual(expert_offset(MAIN_SLOTS, bits), DATA + MAIN_SLOTS * size)
            self.assertEqual(expert_offset(MAIN_SLOTS + 1, bits), DATA + MAIN_SLOTS * size + STRIDE)
            meta = expert_meta(bits)
            self.assertEqual(sum(c["nbytes"] for c in meta["components"]), size)
            self.assertEqual(meta["mtp_components"], expert_meta()["components"])
            self.assertEqual(len(meta["palettes"]), 64 if bits == 1 else 16)
            self.assertTrue(
                all(len(row) == (4 if bits == 1 else 1 << bits) for row in meta["palettes"])
            )
            table = b"".join(descriptor(i, bytes(32), bits) for i in range(SLOTS))
            self.assertEqual(RECORD.unpack_from(table, MAIN_SLOTS * 64)[5], MXFP4_NATIVE)
            self.assertEqual(RECORD.unpack_from(table, (MAIN_SLOTS - 1) * 64)[5], 10 + bits)
            length = expert_offset(SLOTS - 1, bits) + STRIDE
            prefix = make_prefix("experts", meta, length, SLOTS, bytes(32), table, bits)
            self.assertEqual(decode_prefix(prefix, "experts", length, bits)[0], meta)
            for wrong in (0, 1 + bits % 3):
                with self.assertRaises(ValueError):
                    decode_prefix(prefix, "experts", length, wrong)
            meta["palettes"][0][0] += 1
            prefix = make_prefix("experts", meta, length, SLOTS, bytes(32), table, bits)
            with self.assertRaises(ValueError):
                decode_prefix(prefix, "experts", length, bits)

    def test_pinned_layout(self):
        buf = torch.empty((4, STRIDE), dtype=torch.uint8)
        for bits in (3, 2, 1):
            with patch("doit_runtime.cache.MAIN_STRIDE", record_bytes(bits)):
                for draft in (False, True):
                    t = staging(buf, draft)
                    self.assertEqual(t.shape, (4, STRIDE if draft else record_bytes(bits)))
                    self.assertTrue(t.is_contiguous())
                    self.assertEqual(t.data_ptr(), buf.data_ptr())

    def test_installed_profiles(self):
        found = discover(DEFAULT_FOLDER) if DEFAULT_FOLDER.exists() else {}
        for b in (3, 2, 1):
            p = DEFAULT_FOLDER.with_name(DEFAULT_FOLDER.name[:-6] + f"Q{b}")
            if not p.is_dir():
                continue
            self.assertEqual(found[f"doit-nano-q{b}"].folder, p)
            with self.assertRaises(ValueError):
                inspect_set(p, "doit-nano")
            if DEFAULT_FOLDER.is_dir():
                self.assertEqual(discover(p)["doit-nano"].folder, DEFAULT_FOLDER)
