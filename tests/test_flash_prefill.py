"""Deterministic CPU checks for Flash streaming, fixed prompt state and admission."""

import tempfile
import unittest
from collections import OrderedDict, defaultdict
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import torch
from doit_runtime.flash_stream import BATCH, TransferRing, layout, contiguous_runs
from doit_runtime.prefix import PrefixCache, checkpoint_boundary
from doit_runtime.flash_profile import placement, boot_order
from doit_runtime.template import read_snapshot, write_snapshot, prologue, shared_prologue
from doit_runtime.policy import Residency
from doit_runtime.cache import ExpertCache


class FlashPrefill(unittest.TestCase):
    def test_shared_document(self):
        tok = SimpleNamespace(id_to_byte_piece=lambda i: b"\n" if i == 1234 else b"a")
        first = [1, 3] + [1000] * 130 + [1234, 1400, 4, 34, 35]
        cut = checkpoint_boundary(first, tok, 2)
        self.assertEqual(cut, 133)
        self.assertEqual(checkpoint_boundary(first, tok, cut), 0)
        self.assertEqual(checkpoint_boundary([1, 3, 1201, 4, 34, 35], tok, 2), 4)
        self.assertEqual(checkpoint_boundary([1, 17, 1200, 18, 3, 1201, 4], tok, 0), 5)

    def test_placement(self):
        layers = (5, 7, 9)
        hist = {k: [0] * 512 for k in layers}
        hist[5][7] = 45
        hist[5][2] = 99
        hist[9][10] = 22
        for count in (0, 1, 3, 5, 1025, 1536):
            allocation = placement(hist, layers, count)
            gpu = {(layer, e) for layer, items in allocation.items() for e in items}
            self.assertEqual(len(gpu), count)
            self.assertFalse(gpu.intersection(boot_order(hist, layers, allocation)))
        self.assertEqual(placement(hist, layers, 1)[5], [2])

    def test_exact_template_lookup(self):
        p = PrefixCache(capacity=1)
        p.pin([1, 36, 3], {0: ("fixed",)}, "template")
        forecast = p.lookup([1, 36, 3, 100])
        self.assertEqual(forecast[0], 3)
        forecast[1][0] = None
        self.assertEqual(p.lookup([1, 36, 3, 200])[1][0], ("fixed",))
        self.assertEqual(p.lookup([1, 36, 4, 200])[0], 0)
        p.remember([1, 36, 3, 100], {0: (torch.zeros(1),)}, torch.ones(1))
        self.assertEqual(p.lookup([1, 36, 3, 100, 4])[0], 4)
        self.assertEqual(p.lookup([1, 36, 3])[0], 3)
        self.assertEqual(p.lookup([1, 17, 4])[0], 0)

    def test_template_excludes_user_turn(self):
        class Encoder:
            def encode_chat_completion(self, req):
                assert len(req.messages) == 1 and req.messages[0].content == ""
                return SimpleNamespace(tokens=[1, 36, 5, 37, 3, 4])

        self.assertEqual(prologue(Encoder(), "off"), [1, 36, 5, 37, 3])

    def test_cross_mode_fork_is_exact_and_contains_no_request(self):
        class Encoder:
            def encode_chat_completion(self, req):
                assert len(req.messages) == 1 and req.messages[0].content == ""
                mode = {"low": 1001, "high": 1002, "max": 1003}[req.reasoning_effort]
                return SimpleNamespace(tokens=[1, 36, 9071, mode, 37, 3, 4])

        tok = Encoder()
        common = shared_prologue(tok)
        self.assertEqual(common, [1, 36, 9071])
        p = PrefixCache()
        p.pin(prologue(tok, "high"), {}, "fixed")
        p.remember(common, {}, torch.ones(1))
        direct = prologue(tok, "off") + [1111, 4, 34, 35]
        self.assertEqual(p.lookup(direct)[0], 3)
        self.assertEqual(p.lookup(prologue(tok, "high"))[0], 6)
        self.assertEqual(p.lookup([1, 36, 0])[0], 0)
        self.assertEqual(checkpoint_boundary(direct, tok, len(common)), len(direct) - 2)

    def test_snapshot_integrity_and_keys(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "snapshot.bin"
            spec = [
                (0, ((torch.float32, (4,)), (torch.uint8, (16,)))),
                (-1, ((torch.bfloat16, (3, 2)),)),
            ]
            state = {0: (torch.randn(4), torch.arange(16, dtype=torch.uint8))}
            h = torch.randn(3, 2, dtype=torch.bfloat16)
            key = bytes(32)
            write_snapshot(p, key, spec, state, h)
            out, hidden = read_snapshot(p, key, spec, "cpu")
            torch.testing.assert_close(out, state, rtol=0, atol=0)
            torch.testing.assert_close(hidden, h, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                read_snapshot(p, bytes([1]) * 32, spec, "cpu")
            blob = bytearray(p.read_bytes())
            blob[71] ^= 32
            p.write_bytes(blob)
            with self.assertRaises(ValueError):
                read_snapshot(p, key, spec, "cpu")
            p.write_bytes(blob[:80])
            with self.assertRaises(ValueError):
                read_snapshot(p, key, spec, "cpu")

    def test_runs_do_not_bridge_gaps(self):
        self.assertEqual(
            list(contiguous_runs([0, 1, 3, 4, 5, 6, 7, 19])), [(0, 2), (2, 6), (6, 7), (7, 8)]
        )
        self.assertEqual(list(contiguous_runs([])), [])

    def test_layout_preserves_each_route(self):
        for ids in ([4, 2, 7, 1, 2], [1, 2, 1, 2, 1, 2, 2, 2, 1, 2, 1]):
            pairs = defaultdict(list)
            for pos, expert in enumerate(ids):
                pairs[expert].append(pos)
            group = sorted(pairs, reverse=True)
            pos, rows, packed = layout(group, pairs)
            flat = [row for row, _, count in rows for _ in range(count)] if packed else rows
            self.assertEqual(sorted(pos), list(range(len(ids))))
            self.assertEqual([group[r] for r in flat], [ids[i] for i in pos])
            self.assertEqual(len(flat), len(ids))

    def test_admission_across_nonsequential_groups(self):
        cache = ExpertCache.__new__(ExpertCache)
        cache.policy = "adaptive"
        cache.tables = {(5, False): Residency(2)}
        table = cache.tables[5, False]
        table.order.update({1: 0, 2: 1})
        cache.banks = {(5, False): torch.tensor([[1], [2]])}
        cache.ram = OrderedDict([(3, torch.tensor([3])), (4, torch.tensor([4]))])
        cache.ram_limit = 2
        cache._host_record = lambda: torch.empty(1, dtype=torch.int64)
        pairs = {1: [1, 4], 3: [3] * 10, 5: [5], 6: [6] * 6}
        with (
            patch("doit_runtime.cache.slot_of", side_effect=lambda l, i, m: i),
            patch("doit_runtime.cache.MAIN", [5]),
        ):
            put = cache.flash_admission(5, False, pairs, [5, 6], [3])
            for batch in [[6], [5], [3]]:
                data = torch.tensor(batch).view(-1, 1)
                put(batch, data, data)
        self.assertEqual(set(table.order), {3, 6})
        self.assertEqual(len(set(table.order.values())), 2)
        for e, row in table.order.items():
            self.assertEqual(int(cache.banks[5, False][row]), e)
        self.assertFalse(set(cache.ram) & set(table.order))
        self.assertLessEqual(len(cache.ram), 2)

    def test_admission_os_cache_mode(self):
        cache = ExpertCache.__new__(ExpertCache)
        cache.policy = "adaptive"
        cache.tables = {(5, False): Residency(2)}
        table = cache.tables[5, False]
        table.order.update({1: 0, 2: 1})
        table.score[1] = 8.0
        table.score[2] = 8.0
        cache.banks = {(5, False): torch.tensor([[1], [2]])}
        cache.ram = OrderedDict()
        cache.ram_limit = 0
        with (
            patch("doit_runtime.cache.slot_of", side_effect=lambda l, i, m: i),
            patch("doit_runtime.cache.MAIN", [5]),
        ):
            # Already-hot GPU residents stay put -> fast-path returns None
            put = cache.flash_admission(5, False, {1: [0, 1], 2: [2, 3], 7: [4]}, [7], [])
            self.assertIsNone(put)
            self.assertEqual(len(cache.ram), 0)
            # Dominant cold expert promotes to GPU without allocating host RAM
            table.score[2] = 0.0
            put = cache.flash_admission(5, False, {1: [0], 9: [1, 2, 3, 4]}, [9], [])
            self.assertIsNotNone(put)
            put([9], torch.tensor([[9]]), torch.tensor([[9]]))
        self.assertEqual(set(table.order), {1, 9})
        self.assertEqual(int(cache.banks[5, False][table.order[9]]), 9)
        self.assertEqual(len(cache.ram), 0)

    def test_draft_pick_with_prob(self):
        from doit_runtime.generate import _draft_pick_with_prob, sample

        logits = torch.full((1200,), -10.0)
        logits[35] = 20.0
        logits[1005] = 5.0
        logits[1006] = 5.0
        tok, prob = _draft_pick_with_prob(logits, thinking=False)
        self.assertEqual(tok, sample(logits, 0, 1.0, 0.0, thinking=False))
        self.assertEqual(tok, 1005)
        self.assertAlmostEqual(prob, 0.5, places=2)
        tok_t, prob_t = _draft_pick_with_prob(logits, thinking=True)
        self.assertEqual(tok_t, 35)
        self.assertGreater(prob_t, 0.99)

    def test_transfer_ring_draft_host_width(self):
        from doit_dt.format import STRIDE

        ring = TransferRing.__new__(TransferRing)
        ring.cache = SimpleNamespace(
            ring=[torch.zeros((24, 8), dtype=torch.uint8) for _ in range(2)]
        )
        ring.host = [
            buf[i : i + BATCH]
            for buf in ring.cache.ring
            for i in range(0, len(buf) - BATCH + 1, BATCH)
        ]
        ring.host_draft = None
        self.assertIs(ring.host_for(False), ring.host)
        with patch(
            "doit_runtime.flash_stream.torch.empty",
            side_effect=lambda shape, **kw: torch.zeros(shape, dtype=kw.get("dtype", torch.float32)),
        ):
            draft = ring.host_for(True)
        self.assertEqual(len(draft), len(ring.host))
        self.assertEqual(tuple(draft[0].shape), (BATCH, STRIDE))
        self.assertIs(ring.host_for(True), draft)
