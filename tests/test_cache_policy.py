"""CPU-only cache checks. No engine, hardware probes, model files or expert buffers."""

from collections import defaultdict
import math
import unittest

import bench_cache_policy as bench
from doit_dt.format import PER_LAYER, STRIDE, slot_of
from doit_runtime.budget import MAIN, DRAFT, allocate
from doit_runtime.policy import Residency


def synthetic_trace():
    """Small deterministic batches for public clones without the recorded trace."""
    for tag, start in (("math", 0), ("korean", 8), ("code", 300), ("repeat", 8), ("image", 400)):
        for length in (120, 10):
            for i, (layer, _) in enumerate(MAIN):
                # Vary calibration diversity while keeping every working set <= 74.
                ids = [start + j % (20 + 2 * i) for j in range(length)]
                yield tag, "prefill", layer, ids
        for length in (120, 10):
            yield tag, "decode", -1, [start + j % 60 for j in range(length)]
        for layer, _ in MAIN:
            yield tag, "decode", layer, list(range(start, start + 10))
        yield tag, "decode", -1, list(range(start, start + 10))


class CachePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.evaluation = bench.split_prompts(synthetic_trace())
        cls.hist = bench.histogram(cls.train)

    def test_calibration_is_earlier_and_disjoint(self):
        self.assertEqual(tuple(self.train), ("math", "korean"))
        self.assertEqual(tuple(self.evaluation), ("code", "image"))
        for batches in self.evaluation.values():
            self.assertNotIn(batches, self.train.values())
        self.assertEqual(sum(map(sum, self.hist.values())), 2 * 29 * 140)
        self.assertEqual(len(self.hist), len(MAIN) + 1)
        self.assertEqual(sum(self.hist["-1"]), 280)
        self.assertTrue(all(not any(freq[300:]) for freq in self.hist.values()))

    def test_allocation_and_record_boundaries(self):
        for avg in bench.CHECK_AVERAGES:
            for mtp in (False, True):
                for adaptive in (False, True):
                    with self.subTest(avg=avg, mtp=mtp, adaptive=adaptive):
                        caps = bench.checked_layout(self.hist, avg, mtp, adaptive)
                        self.assertEqual(DRAFT in caps, mtp)
                        self.assertEqual(sum(caps.values()), (len(MAIN) + mtp) * avg)
                        if not adaptive or avg <= 40:
                            self.assertEqual(set(caps.values()), {avg})
                        if mtp and adaptive and avg >= 57:
                            self.assertEqual(caps[DRAFT], PER_LAYER)

        # DT expert IDs span the entire bank even when only a subset is resident.
        records = {
            slot_of(layer, expert, draft)
            for layer, draft in (*MAIN, DRAFT)
            for expert in range(PER_LAYER)
        }
        self.assertEqual(records, set(range((len(MAIN) + 1) * PER_LAYER)))

    def test_partial_pinning_and_skew(self):
        hist = {str(layer): [0] * PER_LAYER for layer, _ in MAIN}
        hist[str(MAIN[0][0])] = [1] * PER_LAYER
        for avg, draft in ((41, 69), (56, 504), (57, 512)):
            self.assertEqual(bench.checked_layout(hist, avg, True, True)[DRAFT], draft)
        for mtp in (False, True):
            caps = bench.checked_layout(hist, 261, mtp, True)
            self.assertEqual(caps[MAIN[0]], PER_LAYER)
            self.assertGreater(caps[MAIN[0]], caps[MAIN[1]])
        for bad in (0, PER_LAYER + 1):
            with self.assertRaises(ValueError):
                allocate(hist, bad, True)

    def check_reservations(self, capacity, policy):
        table = Residency(capacity)
        # Model only the expert ID in each row, independent of the replacement metadata.
        bank = {}

        def reserve(ids):
            before = dict(table.order)
            rows, missing, hits = table.reserve(ids, policy)
            self.assertEqual(hits, sum(i in before for i in ids))
            absent = set(ids) - before.keys()
            self.assertEqual(len(missing), len(absent))
            self.assertEqual({i for i, _ in missing}, absent)
            for expert, row in missing:
                bank[row] = expert
            self.assertEqual([bank[row] for row in rows], ids)
            self.assertEqual(len(table), len(set(table.order.values())))
            self.assertLessEqual(len(table), capacity)
            self.assertTrue(all(0 <= r < capacity for r in table.order.values()))
            self.assertEqual(dict(table.order), {i: r for r, i in bank.items()})

        # Leave five unused rows. The next batch mixes hits, recycling and growth.
        width = min(40, capacity)
        for start in range(0, capacity - 5, width):
            reserve(list(range(start, min(start + width, capacity - 5))))
        for offset in (capacity - 10, 0, 261, 501, 7, 261):
            ids = [(offset + i) % PER_LAYER for i in range(width)]
            reserve(ids)
            reserve(ids[::2] * 2)
        self.assertEqual(len(table), capacity)
        if capacity < PER_LAYER:
            with self.assertRaises(ValueError):
                table.reserve(range(capacity + 1), policy)
        table.clear()
        bank.clear()
        reserve([511, 0, 511, 2])

    def test_no_aliasing_at_every_allocated_capacity(self):
        # A Residency instance depends only on its capacity and replacement policy.
        sizes = set(bench.CHECK_AVERAGES)  # uniform banks
        for mtp in (False, True):
            for avg in bench.CHECK_AVERAGES:
                sizes.update(allocate(self.hist, avg, mtp, adaptive=True).values())
        for size in sorted(sizes):
            for policy in ("slow", "adaptive"):
                with self.subTest(policy=policy, capacity=size):
                    self.check_reservations(size, policy)

    def test_warm_ranking_and_direct_mtp(self):
        freq = [0] * PER_LAYER
        freq[9], freq[2], freq[8] = 200, 3, 3
        tables = bench.warm({"-1": freq, "5": freq}, {MAIN[0]: 2, DRAFT: PER_LAYER})
        self.assertEqual(next(iter(tables)), DRAFT)
        self.assertEqual(dict(tables[MAIN[0]].order), {2: 0, 9: 1})
        self.assertEqual(tables[MAIN[0]].score[9], 6)
        self.assertEqual(tables[MAIN[0]].score[2], math.log2(4))
        draft = tables[DRAFT]
        self.assertEqual(draft.order, {i: i for i in range(PER_LAYER)})
        ids = [0, 511, 511]
        path = bench.dispatch_path(ids, draft.capacity, "recorded")
        self.assertEqual(bench.dispatch(draft, ids, "adaptive", path), (3, 0))
        self.assertEqual(draft.tick, 0)
        path = bench.dispatch_path(ids, draft.capacity, "per_bank_distinct")
        self.assertEqual(path, "reserve")
        self.assertEqual(bench.dispatch(draft, ids, "adaptive", path), (3, 0))
        self.assertEqual(draft.tick, 1)
        self.assertEqual(draft.order, {i: i for i in range(PER_LAYER)})

    def test_grouped_routes_do_not_replace_residents(self):
        for policy in ("adaptive", "slow"):
            table = Residency(2)
            table.reserve([0, 1], policy)
            before = dict(table.order)
            ids = [0, 0, 2, 2, 3]
            self.assertEqual(bench.dispatch(table, ids, policy, "grouped"), (2, 2))
            self.assertEqual(table.order, before)
            self.assertEqual(table.score[2] > 0, policy == "adaptive")
            self.assertEqual(bench.dispatch(table, [0, 2, 2], policy, "reserve"), (1, 1))
            self.assertEqual(bench.dispatch(table, [0, 2, 2], policy, "reserve"), (3, 0))

    def test_last_evicted_maps_old_rows(self):
        for policy in ("adaptive", "slow", "lru"):
            table = Residency(3)
            table.reserve([10, 20, 30], policy)
            self.assertEqual(table.last_evicted, {})
            before = dict(table.order)
            rows, missing, hits = table.reserve([31, 32], policy)
            self.assertEqual(hits, 0)
            self.assertEqual(len(missing), 2)
            expected = {
                row: expert for expert, row in before.items() if expert not in table.order
            }
            self.assertEqual(table.last_evicted, expected)
            self.assertEqual(len(expected), 2)
            # A pure hit must not carry stale eviction information.
            table.reserve([31, 32, 31], policy)
            self.assertEqual(table.last_evicted, {})
            # Invalid working sets are rejected before the table changes.
            saved = dict(table.order)
            with self.assertRaises(ValueError):
                table.reserve(range(4), policy)
            self.assertEqual(table.order, saved)
            self.assertEqual(table.last_evicted, {})

    def test_per_bank_distinct_boundaries(self):
        for policy in ("slow", "adaptive"):
            for length, distinct, expected in (
                (119, 23, "reserve"),
                (120, 24, "reserve"),  # both limits inclusive
                (120, 25, "grouped"),
                (30, 25, "grouped"),  # fits stage, exceeds bank by one
                (121, 10, "grouped"),  # fits bank, exceeds stage by one
            ):
                with self.subTest(policy=policy, length=length, distinct=distinct):
                    table = Residency(24)
                    table.reserve(range(24), policy)
                    before = dict(table.order)
                    ids = [100 + j % distinct for j in range(length)]
                    path = bench.dispatch_path(ids, table.capacity, "per_bank_distinct")
                    self.assertEqual(path, expected)
                    self.assertEqual(bench.dispatch(table, ids, policy, path), (0, distinct))
                    if expected == "reserve":
                        self.assertEqual(bench.dispatch(table, ids, policy, path), (length, 0))
                        self.assertEqual(len(set(table.order.values())), table.capacity)
                    else:
                        self.assertEqual(table.order, before)
                        self.assertEqual(bench.dispatch(table, ids, policy, path), (0, distinct))

    def test_distinct_counts_resident_experts_too(self):
        table = Residency(20)
        table.reserve(range(20), "adaptive")
        ids = list(range(21)) + [0] * 9  # one miss, but all 21 must stay live
        path = bench.dispatch_path(ids, table.capacity, "per_bank_distinct")
        self.assertEqual(path, "grouped")
        self.assertEqual(bench.dispatch(table, ids, "adaptive", path), (29, 1))
        self.assertNotIn(20, table.order)

    def test_per_bank_replay_ignores_smaller_layer(self):
        caps = {MAIN[0]: 20, MAIN[1]: 98, DRAFT: PER_LAYER}
        ids = [200 + j % 98 for j in range(120)]
        prompts = {"example": [
            ("prefill", MAIN[1][0], ids),
            ("prefill", MAIN[1][0], ids),
            ("decode", -1, list(range(10))),
        ]}
        for policy in ("slow", "adaptive"):
            old = bench.replay(prompts, self.hist, caps, policy, "historical_dispatch")
            new = bench.replay(prompts, self.hist, caps, policy, "per_bank_distinct")
            self.assertEqual((old["grouped_batches"], old["gpu_misses"]), (2, 196))
            self.assertEqual((new["grouped_batches"], new["gpu_misses"]), (0, 98))
            self.assertEqual(new["gpu_hits"], 130)

    def test_one_tile_preserves_each_bank_and_later_decode(self):
        def streams(batches):
            result = defaultdict(list)
            for phase, layer, ids in batches:
                result[phase, layer].extend(ids)
            return result

        for batches in self.evaluation.values():
            merged = list(bench.one_tile(batches))
            self.assertEqual(streams(merged), streams(batches))
            first_main = next(
                i for i, (p, layer, _) in enumerate(batches) if p == "decode" and layer != -1
            )
            self.assertEqual(merged[len(MAIN) + 1 :], batches[first_main:])

    def test_equal_budget_and_miss_accounting(self):
        for avg in (128, 192, 261):
            row = bench.comparison(self.evaluation, self.hist, avg)
            self.assertEqual(row["expert_bytes"], row["avg_slots"] * 29 * STRIDE)
            self.assertEqual(row["slow_mtp_slots"], row["avg_slots"])
            self.assertEqual(row["adaptive_mtp_slots"], PER_LAYER)
            for mode in bench.MODES:
                self.assertEqual(
                    row[mode]["gpu_misses_saved"],
                    row[mode]["saved_by_allocation"] + row[mode]["saved_by_replacement"],
                )
                for key in ("slow", "adaptive", "slow_on_adaptive_banks"):
                    stats = row[mode][key]
                    self.assertEqual(stats["routes"], 2 * 29 * 140)
                    self.assertEqual(stats["mtp_routes"], 280)
                    self.assertEqual(
                        stats["gpu_misses"], sum(stats["gpu_misses_by_prompt"].values())
                    )
                    self.assertEqual(
                        stats["gpu_misses"],
                        stats["main_prefill_gpu_misses"]
                        + stats["main_decode_gpu_misses"]
                        + stats["mtp_gpu_misses"],
                    )
                    self.assertLessEqual(stats["gpu_misses"], stats["routes"] - stats["gpu_hits"])
                    if key != "slow":
                        self.assertEqual(stats["mtp_hits"], 280)
                        self.assertEqual(stats["mtp_gpu_misses"], 0)
                        self.assertEqual(stats["mtp_hit_pct"], 100.0)
                    else:
                        self.assertLess(stats["mtp_hit_pct"], 100.0)
            self.assertEqual(row["recorded"]["adaptive"]["grouped_batches"], 0)
            self.assertEqual(row["one_tile"]["adaptive"]["grouped_batches"], 58)
            self.assertEqual(row["recorded"], row["per_bank_distinct"])
            summary = bench.summarize(row)
            self.assertEqual(summary["per_bank_adaptive_grouped"], 0)
            if row["adaptive_main_min"] >= 120:
                self.assertEqual(row["recorded"], row["historical_dispatch"])
                self.assertEqual(summary["saved_vs_historical"], 0)
            else:
                self.assertEqual(summary["historical_adaptive_grouped"], 58)
                self.assertGreater(summary["saved_vs_historical"], 0)


if __name__ == "__main__":
    unittest.main()
