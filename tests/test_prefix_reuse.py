"""Small CPU tensors and simulated storage for the process-local prefix cache."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from doit_runtime.context import History
from doit_runtime.kv import row_bytes
from doit_runtime.prefix import LIVE_LIMIT, PrefixCache, checkpoint_boundary


def piece(token):
    if token < 1000:
        raise AssertionError("Decoded a control token")
    return b"line\n" if token == 1234 else b"x"


class BoundaryTests(TestCase):
    def test_rounded_cut_inside_a_changed_question_would_miss(self):
        tok = SimpleNamespace(id_to_byte_piece=piece)
        header = [1, 36, 3]
        history = header + [1012, 4] + [1013] * 493 + [2, 3]
        first = history + [1010] * 26 + [4, 34, 35]
        sibling = history + [1011] * 26 + [4, 34, 35]
        cache = PrefixCache()
        cache.pin(header, {}, "header")
        cut = checkpoint_boundary(first, tok, len(header))
        for n in (cut, len(first)):
            cache.remember(first[:n], {}, torch.zeros(n, 1))
        self.assertEqual(cache.lookup(first)[0], 529)
        self.assertEqual(cache.lookup(sibling)[0], 500)
        sibling[100] += 1  # An edit in the prior answer invalidates the shared history.
        self.assertEqual(cache.lookup(sibling)[0], len(header))

    def test_sibling_turns_share_the_last_instruction_marker(self):
        tok = SimpleNamespace(id_to_byte_piece=piece)
        for length in (1, 30, 100, 130, 510, 1520):
            history = [1, 36, 3] + [1000] * length + [4, 1234, 1002, 2, 3]
            for suffix in ([], [34, 35]):
                ids = history + [1010, 4] + suffix
                with self.subTest(length=length, suffix=suffix):
                    self.assertEqual(checkpoint_boundary(ids, tok, 0), len(history))
                    self.assertEqual(checkpoint_boundary(ids, tok, 3), len(history))
                    cut = checkpoint_boundary(ids, tok, len(history))
                    self.assertEqual(cut, len(history) + 2 if suffix else 0)
                    self.assertEqual(checkpoint_boundary(ids, tok, len(ids)), 0)

    def test_document_break_in_current_turn_and_bounded_lookback(self):
        tok = SimpleNamespace(id_to_byte_piece=piece)
        history = [1, 3, 1000, 4, 1234, 2, 3]
        doc = history + [1001] * 120 + [1234]
        ids = doc + [1010, 4, 34, 35]
        self.assertEqual(checkpoint_boundary(ids, tok, 2), len(doc))
        self.assertEqual(checkpoint_boundary(ids, tok, len(doc)), 0)
        ids = doc + [1010] * 160 + [4]
        with patch.object(tok, "id_to_byte_piece", wraps=piece) as decode:
            cut = checkpoint_boundary(ids, tok, 2)
        self.assertLessEqual(decode.call_count, 128)
        self.assertEqual(cut, ((len(ids) - 8) // 32) * 32)


class PrefixStorageTests(TestCase):
    def test_runtime_budget_tracks_both_pools_without_double_counting(self):
        cache = PrefixCache(max_bytes=LIVE_LIMIT)
        cache.fit(8 << 30, 4 << 30)
        self.assertEqual(cache.max_bytes, LIVE_LIMIT)
        cache.fit(8 << 30, 512 << 20)
        self.assertEqual(cache.max_bytes, 64 << 20)
        cache.remember([1], {}, SimpleNamespace(nbytes=48 << 20))
        cache.fit(464 << 20, 8 << 30)
        self.assertEqual(cache.max_bytes, 64 << 20)
        cache.fit(64 << 20, 8 << 30)
        self.assertEqual(cache.total, 0)
        self.assertFalse(cache._refs)
        cache.fit(2 << 30, 8 << 30)
        self.assertEqual(cache.max_bytes, 256 << 20)
        self.assertEqual(cache.total, 0)

    def test_mixed_short_and_long_prompts_under_pressure(self):
        # Model the recurrent state and shared KV sizes without allocating GPU memory.
        doc = [10] * 1231 + [11] * 15
        short = [15] * 26

        def add(cache, ids, cut):
            # Each checkpoint has its own recurrence, while KV and hidden
            # views charge their backing storage only once per pair.
            kv = SimpleNamespace(nbytes=20864 * len(ids))

            def state():
                return {0: (SimpleNamespace(nbytes=59187200), kv)}

            cache.remember_prompt(ids, state(), torch.zeros(len(ids)), cut, state())

        for budget, reused in ((192 << 20, 1231), (LIVE_LIMIT, 1246)):
            with self.subTest(budget=budget):
                cache = PrefixCache(max_bytes=budget)
                add(cache, doc, 1231)
                add(cache, short, 24)
                self.assertLessEqual(cache.total, budget)
                self.assertEqual(cache.lookup(short)[0], len(short))
                self.assertEqual(cache.lookup(doc)[0], reused)
                self.assertEqual(cache.lookup(doc[:1231] + [99])[0], 1231)
                cache.fit(0, 0)
                self.assertFalse(cache.entries)
                self.assertFalse(cache._last_use)
                self.assertFalse(cache._parents)
                self.assertEqual(cache.total, 0)

    def test_template_restores_only_exact_public_prefix_after_eviction(self):
        cache = PrefixCache(capacity=1)
        cache.pin([1, 2, 4], {}, "high")
        loaded = []

        def restore(label):
            loaded.append(label)
            return {}, torch.ones(3)

        cache.register_template([1, 2], lambda: restore("shared"))
        cache.register_template([1, 2, 3], lambda: restore("low"))
        self.assertEqual(cache.lookup([1, 2, 4, 5])[0], 3)
        self.assertEqual(cache.lookup([1, 7, 3, 4])[0], 0)
        self.assertEqual(loaded, [])
        self.assertEqual(cache.lookup([1, 2, 5])[0], 2)
        self.assertEqual(cache.lookup([1, 2, 3, 5])[0], 3)
        self.assertEqual(cache.lookup([1, 2, 3])[0], 3)
        cache.remember([8], {}, torch.ones(2))
        self.assertEqual(cache.lookup([1, 2, 6])[0], 2)
        self.assertEqual(loaded, ["shared", "low", "shared"])

    def test_unavailable_template_falls_back_without_losing_live_prefix(self):
        cache = PrefixCache()
        cache.remember([1], {}, torch.ones(1))
        for problem in (ValueError, FileNotFoundError):

            def invalid(problem=problem):
                raise problem()

            cache.register_template([1, 2], invalid)
            self.assertEqual(cache.lookup([1, 2, 3])[0], 1)
            self.assertFalse(cache._templates)

    def test_exact_longest_hit_and_lru_by_distinct_length(self):
        cache = PrefixCache(capacity=3)
        cache.pin([1, 3], {}, "header")
        for token in (1001, 1002, 1003):
            cache.remember([1, 3, token], {0: (torch.tensor(token),)}, torch.ones(1))
        with patch.object(cache, "key", wraps=cache.key) as key:
            self.assertEqual(cache.lookup([1, 3, 1004, 4]), (2, {}, "header"))
            self.assertEqual(key.call_count, 1)
        _, state, _ = cache.lookup([1, 3, 1001])
        state.clear()
        cache.remember([1, 3, 1001, 4], {}, torch.ones(1))
        self.assertEqual(cache.lookup([1, 3, 1001, 4, 34])[0], 4)
        self.assertEqual(cache.lookup([1, 3, 1001])[1][0][0].item(), 1001)
        self.assertEqual(cache.lookup([1, 3, 1002])[0], 2)
        self.assertEqual(cache.lookup([1, 4, 1001, 4])[0], 0)

    def test_views_charged_once_until_last_eviction(self):
        cache = PrefixCache(capacity=2, max_bytes=72)
        packed = torch.zeros((8, 2, 4), dtype=torch.uint8)
        for n in (4, 8):
            cache.remember(
                [1] * n, {0: (packed[:n, 0], packed[:n, 1])}, torch.zeros(4, dtype=torch.uint8)
            )
        self.assertEqual(cache.total, 72)
        self.assertEqual(cache.lookup([1] * 5)[0], 4)
        cache.remember([2], {}, torch.ones(1))
        self.assertEqual(cache.total, 72)
        self.assertEqual(cache.lookup([1] * 8)[0], 4)
        self.assertEqual(cache.lookup([2])[0], 1)  # Evict the final packed view next.
        cache.remember([3], {}, torch.ones(2))
        self.assertEqual(cache.total, 12)
        self.assertEqual(cache.lookup([1] * 8)[0], 0)

    def test_rejected_views_and_mutable_pages_do_not_displace_a_hit(self):
        cache = PrefixCache(capacity=1, max_bytes=32)
        cache.remember([1], {}, torch.ones(8))
        view = torch.zeros(100)[:1]
        cache.remember([2], {}, view)
        cache.remember([3], {0: (view,)}, torch.ones(1))
        cache.remember([4], {0: History()}, torch.ones(1))
        self.assertEqual(cache.lookup([1])[0], 1)
        self.assertEqual(cache.total, 32)

    def test_flash_sized_entries_obey_budget_without_large_allocations(self):
        # Flash dense schema: 40 GDP layers, 12 MQA layers, BF16 hidden history.
        def tensor(size):
            return SimpleNamespace(nbytes=size)

        for bits in (16, 8, 4):
            cache = PrefixCache()
            for n in (14, 512, 1024, 1536, 2048):
                state = {
                    i: (tensor(3 * 40 * 704 * 2), tensor(40 * 128 * 64 * 4)) for i in range(40)
                }
                for i in range(40, 52):
                    state[i] = (
                        tensor(n * row_bytes(bits) // 2),
                        tensor(n * row_bytes(bits) // 2),
                        tensor(n * 128 * 2),
                    )
                cache.remember([1000] * n, state, tensor(n * 5632 * 2))
                self.assertLessEqual(cache.total, 192 << 20)
                self.assertEqual(cache.lookup([1000] * n)[0], n)
            self.assertEqual(cache.lookup([1000] * 1536)[0], 0 if bits == 16 else 1536)
