import unittest

from doit_runtime.policy import Residency


def winners(table, pairs):
    """Membership step of ExpertCache.flash_admission, without buffers or I/O."""
    table.observe_flash(pairs)
    order = table.order

    def rank(i):
        return (table.priority(i), len(pairs.get(i, ())), int(i in order), -i)

    return set(sorted(order.keys() | pairs.keys(), key=rank, reverse=True)[: table.capacity])


class ExpertPolicyTests(unittest.TestCase):
    def test_streamed_scan_does_not_displace_decode_history(self):
        table = Residency(3)
        table.reserve([0] * 7 + [1, 2], "adaptive")
        before = dict(table.order)
        for _ in range(4):
            table.observe_prompt({i: range(64) for i in range(1, 511)})
        self.assertEqual(table.order, before)
        rows, missing, hits = table.reserve([511, 511], "adaptive")
        self.assertEqual((hits, missing), (0, [(511, rows[0])]))
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(table.order[0], before[0])
        evicted = {r: i for i, r in before.items() if i not in table.order}
        self.assertEqual(table.last_evicted, evicted)

    def test_compulsory_scan_preserves_hot_rows_without_pinning_them(self):
        table = Residency(40)
        for _ in range(2):
            for start in range(0, 30, 10):
                table.reserve(range(start, start + 10), "adaptive")
        for start in range(30, 500, 10):
            ids = range(start, start + 10)
            rows, missing, hits = table.reserve(ids, "adaptive")
            self.assertEqual((hits, len(missing)), (0, 10))
            self.assertEqual([table.order[i] for i in ids], rows)
            self.assertEqual(set(table.order.values()), set(range(40)))
        self.assertTrue(set(range(30)) <= table.order.keys())

        # The new working set was seen during the sweep. It should be
        # fully resident by its next pass despite the old hot rows.
        hits = [
            sum(table.reserve(range(i, i + 10), "adaptive")[2] for i in range(50, 90, 10))
            for _ in range(3)
        ]
        self.assertEqual(hits, [0, 40, 40])

    def test_one_batch_grace_then_recycle_the_singleton(self):
        table = Residency(3)
        table.reserve([0, 1, 1, 2, 2], "adaptive")
        for _ in range(8):
            table.reserve([0], "adaptive")
        table.reserve([3], "adaptive")
        table.reserve([4], "adaptive")
        self.assertIn(3, table.order)
        table.reserve([5], "adaptive")
        self.assertEqual(set(table.order), {0, 4, 5})

    def test_prompt_singletons_ignored_and_repeats_still_help(self):
        table = Residency(8)
        table.observe_prompt({0: [1], 1: range(2), 2: range(40)})
        self.assertFalse(table.order)
        self.assertEqual((table.score[0], table.clock[0]), (0.0, 0))
        self.assertGreater(table.score[1], 0)
        self.assertGreater(table.score[2], table.score[1])
        self.assertLessEqual(table.score[2], 2.0)

    def test_flash_scan_preserves_reuse_and_distinguishes_heavy_users(self):
        table = Residency(4)
        table.order.update({0: 0, 1: 1, 2: 2, 3: 3})
        for _ in range(4):
            table.observe_flash({0: [0]})
        pairs = {i: range(8) for i in range(1, 512)}
        pairs[511] = range(1024)
        chosen = winners(table, pairs)
        self.assertTrue({0, 511} <= chosen)
        self.assertGreater(table.score[511], table.score[10])
        self.assertLess(table.priority(10), table.priority(0))
        self.assertEqual(set(table.order), {0, 1, 2, 3})

    def test_flash_repeat_can_displace_an_idle_resident(self):
        table = Residency(1)
        table.order[0] = 0
        for _ in range(2):
            table.observe_flash({0: [0]})
        self.assertEqual(winners(table, {9: [0]}), {0})
        self.assertEqual(winners(table, {9: [0]}), {9})

    def test_dense_flash_tiles_do_not_flatten_uneven_demand(self):
        table = Residency(192)
        pairs = {i: range(96 if i < 32 else 48) for i in range(512)}
        for _ in range(64):
            table.observe_flash(pairs)
        self.assertGreater(table.priority(0), table.priority(32))
        self.assertLessEqual(max(table.score), 12.0)

    def test_untouched_flash_score_ages_like_an_updated_score(self):
        table = Residency(2)
        table.score[0] = table.score[1] = 0.25
        for _ in range(50):
            table.observe_flash({})
        # A zero-length observation applies decay only. Neither entry
        # qualifies for a recency bonus.
        table.observe_flash({1: []})
        self.assertAlmostEqual(table.priority(0), table.priority(1))

    def test_tile_weight_tracks_bank_size_and_relative_demand(self):
        for observe in (Residency.observe_flash, Residency.observe_prompt):
            small, big, longer = Residency(8), Residency(64), Residency(8)
            pair = {i: range(8) for i in range(256)}
            observe(small, pair)
            observe(big, pair)
            observe(longer, {i: range(80) for i in pair})
            self.assertLess(small.score[0], big.score[0])
            self.assertAlmostEqual(small.score[0], longer.score[0])

    def test_zero_slot_flash_and_full_draft(self):
        empty = Residency(0)
        self.assertFalse(winners(empty, {}))
        self.assertFalse(winners(empty, {5: [0]}))
        draft = Residency(512)
        draft.order.update((i, i) for i in range(512))
        ids = [511, 0, 19, 19]
        self.assertEqual(draft.reserve(ids, "adaptive"), (ids, [], len(ids)))
        self.assertFalse(draft.last_evicted)


if __name__ == "__main__":
    unittest.main()
