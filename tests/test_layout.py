import unittest
from doit_dt.format import (
    DATA,
    MAIN_SLOTS,
    RECORD,
    SLOTS,
    STRIDE,
    descriptor,
    slot_of,
    expert_meta,
    make_prefix,
    decode_prefix,
)
from doit_dt.reader import Part
from doit_dt.__main__ import DEFAULT_DT
from doit_runtime.policy import Residency


class Format(unittest.TestCase):
    def test_expert_boundary(self):
        self.assertEqual(STRIDE, 3342336)
        self.assertEqual(STRIDE % 65536, 0)
        self.assertEqual(slot_of(5, 0), 0)
        self.assertEqual(slot_of(66, 511), MAIN_SLOTS - 1)
        self.assertEqual(slot_of(0, 0, True), MAIN_SLOTS)
        self.assertEqual(slot_of(0, 511, True), SLOTS - 1)
        for invalid in [(0, 0), (5, -1), (5, 512), (True, 0), (5, 0, True)]:
            with self.assertRaises(IndexError):
                slot_of(*invalid)

    def test_index_integrity(self):
        table = b"".join(descriptor(i, bytes(32)) for i in range(SLOTS))
        size = DATA + SLOTS * STRIDE
        prefix = make_prefix("experts", expert_meta(), size, SLOTS, bytes(32), table)
        self.assertEqual(len(prefix), DATA)
        self.assertEqual(RECORD.size, 64)
        self.assertEqual(decode_prefix(bytes(prefix), "experts", size)[1], table)
        for idx in (5, 1024, 4097, 65536):
            prefix[idx] ^= 1
            with self.assertRaises(ValueError):
                decode_prefix(prefix, "experts", size)
            prefix[idx] ^= 1
        for other in ("vision", "core"):
            with self.assertRaises(ValueError):
                decode_prefix(prefix, other, size)
        with self.assertRaises(ValueError):
            decode_prefix(prefix, "experts", size - 1)

    @unittest.skipUnless(DEFAULT_DT.is_dir(), "requires the Nano DT set")
    def test_real_files(self):
        count = 0
        for part in ("core", "vision", "experts"):
            with Part(DEFAULT_DT, part) as p:
                if part == "experts":
                    self.assertEqual(
                        p.expert_ranges(5, [7, 1, 2, 2, 0]),
                        [(DATA, STRIDE * 3, (0, 1, 2)), (DATA + 7 * STRIDE, STRIDE, (7,))],
                    )
                    for ly, expert, mtp in (
                        (5, 0, False),
                        (30, 355, False),
                        (66, 511, False),
                        (0, 511, True),
                    ):
                        self.assertEqual(len(p.expert(ly, expert, mtp)), STRIDE)
                    count += SLOTS * 4
                else:
                    count += len(p.meta["tensors"])
                    if part == "core":
                        self.assertIn(b'"moe"', p.get("params.json", "assets"))
                        self.assertIn("layers.5.shared_experts.w1.weight", p.meta["tensors"])
        self.assertEqual(count, 60861)


class Replacement(unittest.TestCase):
    def test_no_batch_aliasing(self):
        import random

        for policy in ("fifo", "lru", "freq", "slow", "balanced", "recent", "fast"):
            rng = random.Random(9)
            c = Residency(24)
            bank = {}
            for _ in range(150):
                ids = rng.choices(range(73), k=20)
                rows, new, hits = c.reserve(ids, policy)
                for expert, row in new:
                    bank[row] = expert
                self.assertEqual(ids, [bank[r] for r in rows])
                self.assertLessEqual(len(c), 24)
                self.assertEqual(len(set(c.order.values())), len(c))
                self.assertTrue(all(0 <= r < 24 for r in rows))
