"""Exercise Flash DT without opening a model directory or changing the Nano profile."""

import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager, redirect_stdout
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import doit_dt
from doit_dt import flash, format as nano


ROOT = Path(__file__).resolve().parents[1]
FLASH_ID = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
NANO_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


@contextmanager
def flash_package(**fixture):
    # The format is selected at import time. Give its consumers a private module
    # namespace so discovery order cannot change other tests' imported constants.
    package = ModuleType("_test_flash_dt")
    package.__path__ = doit_dt.__path__
    package._variant = "flash"
    with patch.dict(sys.modules, {package.__name__: package}):
        fmt = import_module(".format", package.__name__)
        vars(fmt).update(fixture)
        import_module(".__main__", package.__name__)
        yield package


class FlashProfile(unittest.TestCase):
    def test_cli_profiles(self):
        for module, expected, excluded in (
            ("doit_dt.flash", FLASH_ID, NANO_ID),
            ("doit_dt", NANO_ID, FLASH_ID),
        ):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-B", "-m", module, "--help"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected, result.stdout)
                self.assertNotIn(excluded, result.stdout)

    def test_cannot_switch_loaded_nano(self):
        with patch.object(sys, "argv", ["doit_dt.flash", "--help"]):
            with self.assertRaisesRegex(RuntimeError, "fresh interpreter"):
                flash.main()
        self.assertEqual(doit_dt._variant, "nano")
        self.assertEqual(nano.PROFILE, "nano-native-v1")
        self.assertEqual(nano.filename("experts"), "nano-experts.dt")
        self.assertEqual((nano.DATA, nano.STRIDE, nano.SLOTS), (1_048_576, 3_342_336, 14_848))

    def test_pinned_profile(self):
        with flash_package() as dt:
            f = dt.format
            self.assertEqual(f.PROFILE, "flash-native-v1")
            self.assertEqual(f.BASE["repo"], FLASH_ID)
            self.assertEqual(f.BASE["revision"], "5941d164b2d55751022d52304750b9878eafac29")
            self.assertEqual((len(f.SHARDS), len(f.AUX), f.TENSOR_COUNT), (13, 6, 77_432))
            self.assertNotEqual(f.MODEL, nano.MODEL)
            self.assertNotEqual(f.BUILD, nano.BUILD)
            raw = ROOT.parent / FLASH_ID.split("/")[1]
            self.assertEqual(dt.__main__.DEFAULT_RAW, raw)
            self.assertEqual(dt.__main__.DEFAULT_DT, raw.with_name(raw.name + "-DT-Native"))
            for part in ("core", "experts", "vision"):
                self.assertEqual(f.filename(part), f"flash-{part}.dt")

    def test_reject_nano_header_in_flash(self):
        with flash_package() as dt:
            f = dt.format
            meta = dict(nano.BASE, part="core", tensors={})
            prefix = nano.make_prefix("core", meta, f.DATA, 0, bytes(32))
            # Supply the full Flash prefix length so the model check is exercised.
            prefix.extend(bytes(f.DATA - nano.DATA))
            with self.assertRaisesRegex(ValueError, "model, profile"):
                f.decode_prefix(prefix, "core", f.DATA)

    def test_numeric_slots_and_alignment(self):
        with flash_package() as dt:
            f = dt.format
            self.assertEqual((f.DATA, f.TABLE, f.RECORD.size), (2_097_152, 65_536, 64))
            self.assertEqual((f.MAIN_SLOTS, f.SLOTS, f.STRIDE), (18_432, 18_944, 11_698_176))
            self.assertEqual(f.expert_meta()["mtp_offset"], 215_622_877_184)
            self.assertEqual(f.expert_offset(18_943) + f.STRIDE, 221_612_343_296)
            layers = (
                5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40, 42, 44,
                47, 49, 51, 53, 56, 58, 60, 63, 65, 67, 70, 72, 74, 77, 79, 81, 84, 86,
            )
            for ordinal, layer in enumerate((*layers, 0)):
                for expert in (0, 1, 511):
                    slot = ordinal * 512 + expert
                    args = (layer, expert, layer == 0)
                    self.assertEqual(f.slot_info(slot), args)
                    self.assertEqual(f.slot_of(*args), slot)
                    offset = f.expert_offset(slot)
                    self.assertEqual(offset, 2_097_152 + slot * 11_698_176)
                    # Odd records start halfway through a 64 KiB block.
                    self.assertEqual(offset % 65_536, (slot % 2) * 32_768)
                    record = struct.unpack("<QIHHHHIQ32s", f.descriptor(slot, bytes(32)))
                    self.assertEqual(record[:-1], (offset, 11_698_176, *args, 2, slot, 0))
            for args in ((18, 0), (0, 0), (86, 512), (5, -1), (5, 0, True)):
                with self.assertRaises(IndexError):
                    f.slot_of(*args)
            for slot in (-1, 18_944):
                with self.assertRaises(IndexError):
                    f.expert_offset(slot)

    def test_split_source_offsets(self):
        # Physical starts from layers.23.experts.491 in the pinned shard headers.
        # Rebase this one record to slot zero to avoid constructing 75,776 tensors.
        with flash_package(SLOTS=1) as dt:
            f = dt.format
            components = (
                ("w1.weight", [7168, 768], 0),
                ("w1.weight_scale", [7168, 48], 5_505_024),
                ("w2.weight", [1536, 3584], 5_849_088),
                ("w2.weight_scale", [1536, 224], 11_354_112),
            )
            self.assertEqual(f.COMPONENTS, components)
            a, b = f.SHARDS[1:3]
            starts = (19_993_314_298, 19_998_819_322, 2_447_976_146, 2_453_481_170)
            weights = {
                "layers.5.experts.0." + name: (shard, start, math.prod(shape), "U8", shape)
                for (name, shape, _), shard, start in zip(components, (a, a, b, b), starts)
            }
            self.assertEqual(
                dt.nano.expert_spans(weights),
                [[[a, starts[0], 5_849_088, 0], [b, starts[2], 5_849_088, 5_849_088]]],
            )

    def test_corrupt_directory(self):
        with flash_package() as dt:
            f = dt.format
            table = bytearray().join(f.descriptor(i, bytes(32)) for i in range(f.SLOTS))
            size = 221_612_343_296

            def prefix():
                return f.make_prefix("experts", f.expert_meta(), size, f.SLOTS, bytes(32), table)

            valid = prefix()
            self.assertEqual(f.decode_prefix(valid, "experts", size)[1], table)
            for pos in (16, 4096, 65_536 + 18_943 * 64, f.DATA - 1):
                with self.subTest(pos=pos):
                    damaged = valid.copy()
                    damaged[pos] ^= 1
                    with self.assertRaisesRegex(ValueError, "checksum"):
                        f.decode_prefix(damaged, "experts", size)
            # Even a correctly checksummed directory must reject a misaligned slot.
            table[64] ^= 1
            with self.assertRaisesRegex(ValueError, "descriptor for expert slot 1"):
                f.decode_prefix(prefix(), "experts", size)


# Keep two complete MXFP4 records with distinct values and group-of-32 scales.
# Only the main record crosses the boundary. Shard B has unrelated data before W2.
SMALL_COMPONENTS = (
    ("w1.weight", [64, 16], 0),
    ("w1.weight_scale", [64, 1], 1024),
    ("w2.weight", [32, 32], 1088),
    ("w2.weight_scale", [32, 2], 2112),
)


def small_checkpoint(folder):
    def expert(prefix, first):
        return [
            (prefix + name, shape, bytes([i]) * math.prod(shape))
            for i, (name, shape, _) in enumerate(SMALL_COMPONENTS, first)
        ]

    main = expert("layers.23.experts.0.", 1)
    mtp = expert("mtp_layers.0.experts.0.", 5)
    shards = {
        "a.safetensors": [
            ("norm.weight", [3], b"abc"),
            ("layers.23.router_biases", [4], b"defg"),
            *main[:2],
        ],
        "b.safetensors": [
            ("vision_encoder.norm.weight", [5], b"12345"),
            *main[2:],
            ("mtp_layers.0.norm.weight", [2], b"hi"),
            *mtp,
        ],
    }
    index = {"weight_map": {}, "metadata": {"total_size": 0}}
    files = {}
    for name, entries in shards.items():
        header = {}
        data = bytearray()
        for key, shape, block in entries:
            start = len(data)
            data.extend(block)
            header[key] = dict(dtype="U8", shape=shape, data_offsets=[start, len(data)])
            index["weight_map"][key] = name
        index["metadata"]["total_size"] += len(data)
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        files[name] = struct.pack("<Q", len(raw)) + raw + data
    params = {
        "moe": {"num_experts": 512, "num_experts_per_tok": 10},
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    files["params.json"] = json.dumps(params).encode()
    files[nano.INDEX] = json.dumps(index).encode()
    for name, data in files.items():
        (folder / name).write_bytes(data)
    manifest = {
        name: {"size": len(data), "lfs": {"sha256": hashlib.sha256(data).hexdigest()}}
        for name, data in files.items()
    }
    return flash_package(
        FILES=manifest,
        SHARDS=list(shards),
        AUX=["params.json", nano.INDEX],
        TENSOR_COUNT=12,
        LAYERS=(23,),
        ORDINAL={23: 0},
        PER_LAYER=1,
        MAIN_SLOTS=1,
        SLOTS=2,
        COMPONENTS=SMALL_COMPONENTS,
        STRIDE=2176,
    )


class FlashQuantFormat(unittest.TestCase):
    def test_pq_v2_metadata_and_roundtrip(self):
        with flash_package() as dt:
            f = dt.format
            self.assertEqual(f.quant_profile(3, 2), "flash-q3-v2")
            self.assertEqual(f.SCALE_BYTES, 129_024)
            expected = {3: 7_139_328, 2: 6_451_200, 1: 5_763_072}
            for bits, layout in ((3, (8, 4)), (2, (7, 3)), (1, (6, 2))):
                self.assertEqual(f.record_bytes(bits, 2, layout), expected[bits])
                meta = f.expert_meta(bits, 2, "0" * 64, layout, escape_count=123)
                self.assertEqual(meta["profile"], f"flash-q{bits}-v2")
                self.assertEqual(meta["layout"], "flash-pq-dim4")
                self.assertEqual(meta["escape_count"], 123)
                table = b"".join(f.descriptor(i, bytes(32), bits, 2, layout) for i in range(f.SLOTS))
                length = f.expert_offset(f.SLOTS - 1, bits, 2, layout) + f.STRIDE + 123
                prefix = f.make_prefix(
                    "experts", meta, length, f.SLOTS, bytes(32), table, bits, 2, layout
                )
                decoded, _, _ = f.decode_prefix(prefix, "experts", length, bits, 2)
                self.assertEqual(decoded, meta)


class FlashConversion(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.source = root / "source"
        self.source.mkdir()
        self.dest = root / "converted"
        self.dt = stack.enter_context(small_checkpoint(self.source))
        with redirect_stdout(io.StringIO()):
            self.report = self.dt.pack.pack(self.source, self.dest)

    def test_pack_verify_restore_split_and_contiguous(self):
        self.assertTrue(self.report["verified"])
        self.assertEqual(self.report["expert_records"], 2)
        self.assertEqual(self.report["tensors"], 12)
        self.assertEqual(self.report["profile"], "flash-native-v1")
        with self.dt.reader.Part(self.dest, "experts") as part:
            for slot, args in enumerate(((23, 0, False), (0, 0, True))):
                expected = b"".join(
                    bytes([i]) * n for i, n in enumerate((1024, 64, 1024, 64), 1 + 4 * slot)
                )
                self.assertEqual(part.expert(*args), expected)
                self.assertEqual(part.digest(slot), hashlib.sha256(expected).digest())
        with self.dt.reader.Part(self.dest, "core") as part:
            tensors = part.meta["tensors"]
            self.assertEqual(tensors["layers.23.router_biases"]["offset"], 2_097_152)
            self.assertEqual(tensors["norm.weight"]["offset"], 2_097_152 + 4096)
            self.assertEqual(tensors["mtp_layers.0.norm.weight"]["offset"], 2_097_152 + 65_536)
            self.assertEqual(part.meta["regions"]["assets"]["offset"], 2_097_152 + 131_072)
        restored = self.source.parent / "restored"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.dt.verify.verify(self.dest, restored), self.report)
        self.assertEqual(
            {file.name: file.read_bytes() for file in restored.iterdir()},
            {file.name: file.read_bytes() for file in self.source.iterdir()},
        )

    def test_detect_corrupt_second_shard_component(self):
        with (self.dest / "flash-experts.dt").open("r+b") as fp:
            fp.seek(2_097_152 + 1088)
            fp.write(b"\xff")
        with self.dt.reader.Part(self.dest, "experts") as part:
            with self.assertRaisesRegex(ValueError, "Bad expert: 0"):
                part.expert(23, 0)
        with self.assertRaisesRegex(ValueError, "Split expert 0 mismatch"):
            self.dt.verify.verify(self.dest)

        # Recompute both DT checksums. The independent source digest must still
        # catch the changed W2 bytes when reconstructing the second shard.
        f = self.dt.format
        path = self.dest / "flash-experts.dt"
        with path.open("r+b") as fp:
            fp.seek(f.DATA)
            payload = fp.read()
            table = b"".join(
                f.descriptor(i, hashlib.sha256(payload[start : start + f.STRIDE]).digest())
                for i, start in enumerate(range(0, len(payload), f.STRIDE))
            )
            prefix = f.make_prefix(
                "experts", f.expert_meta(), fp.tell(), f.SLOTS, hashlib.sha256(payload).digest(), table
            )
            fp.seek(0)
            fp.write(prefix)
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, r"Reconstruction differs .*b\.safetensors"):
                self.dt.verify.verify(self.dest)
