"""Portable staging, routing and speculative attention regression tests."""

import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import Mock, patch

import torch

from doit_runtime import context
from doit_runtime.cache import ExpertCache
from doit_runtime.flash_stream import ready_reads
from doit_runtime.prefill import _flat_route_meta, route_layout


class TestPrefillPipeline(unittest.TestCase):
    @patch("torch.cuda.current_stream")
    def test_preload_reuses_narrow_buffers_after_dma(self, current_stream):
        cache = ExpertCache.__new__(ExpertCache)
        cache.ring = [torch.empty((5, 3), dtype=torch.uint8) for _ in range(2)]
        cache.events = [None, None]
        cache.turn = cache.preload_bytes = 0
        cache.stride = lambda draft: 7 if draft else 3
        records = []

        def read(slot, dst):
            records.append((slot, len(dst)))
            for i in range(len(dst)):
                dst[i, :] = slot + i

        cache._read = read
        fences = [Mock() for _ in range(5)]
        for event in fences:
            event.query.return_value = False
        current_stream.return_value.record_event.side_effect = fences
        with ThreadPoolExecutor(2) as cache.pool, patch("doit_runtime.cache.MAIN_SLOTS", 30):
            for slots, stride in (([30, 31, 33, 34, 38], 7), ([2, 3, 5, 8, 9, 12], 3)):
                bank = torch.empty((len(slots), stride), dtype=torch.uint8)
                cache._bulk(slots, bank)
                self.assertEqual(bank.tolist(), [[i] * stride for i in slots])
        self.assertCountEqual(records, [(30, 2), (33, 2), (38, 1), (2, 2), (5, 1), (8, 2), (12, 1)])
        self.assertEqual(cache.preload_bytes, 5 * 7 + 6 * 3)
        for event in fences[:3]:
            event.synchronize.assert_called_once()
        for event in fences[3:]:
            event.synchronize.assert_not_called()

    def test_packed_tail_maps_each_route_once(self):
        groups = [19, 5, 13]
        pairs = {19: [1, 2, 3], 5: [0, 4, 5, 6, 8, 9, 10, 11, 12], 13: [7]}
        for resident in (None, {19: 1, 5: 44, 13: 17}):
            for size in (0, 4, 8, 16):
                pos, rows = route_layout(groups, pairs, resident, size)
                expected = {
                    p: (resident[e] if resident else j)
                    for j, e in enumerate(groups)
                    for p in pairs[e]
                }
                self.assertEqual(sorted(pos), list(range(13)))
                if size:
                    restored = []
                    for slot, start, count in rows:
                        self.assertEqual(start, len(restored))
                        self.assertTrue(0 < count <= size)
                        restored.extend([slot] * count)
                else:
                    restored = rows
                self.assertEqual(dict(zip(pos, restored, strict=True)), expected)

    def test_flat_route_meta_matches_packed_layout(self):
        groups = [19, 5, 13]
        pairs = {19: [1, 2, 3], 5: [0, 4, 5, 6, 8, 9, 10, 11, 12], 13: [7]}
        for resident in (None, {19: 1, 5: 44, 13: 17}):
            for size in (8, 48):
                packed, total = _flat_route_meta(groups, pairs, resident, size)
                positions, spans = route_layout(groups, pairs, resident, size)
                triples = list(zip(*[iter(packed[total:])] * 3, strict=True))
                self.assertEqual(list(packed[:total]), positions)
                self.assertEqual(triples, [tuple(span) for span in spans])

    def test_racing_completion_cannot_leave_empty_batch(self):
        class Finishing(Future):
            def done(self):
                if not super().done():
                    self.set_result(None)
                    return False
                return True

        slow, early = Finishing(), Future()
        early.set_result(None)
        self.assertEqual(ready_reads({slow: ([3], [9], [])}, 1), [slow])
        jobs = {slow: ([3], [9], []), early: ([2, 1], [5, 6], [])}
        self.assertEqual(ready_reads(jobs, 3), [early, slow])

    @patch.object(context, "TOP", 4)
    @patch.object(context, "PAGE", 8)
    def test_ties_ignore_speculative_suffix_inside_and_across_pages(self):
        # A saturated first page and a tied later page must favor earlier keys.
        keys = torch.zeros(20, 256)
        index = torch.zeros(20, 128)
        index[:, 0] = 1.0
        index[2, 0] = 2.0
        for start in (4, 7, 8, 9, 15, 16):
            for steps in (1, 2, 3, 4):
                n = start + steps
                idx = index.clone()
                idx[start + 1 :, 0] = 16.0
                state = context.History().extend(keys[:n], keys[:n], idx[:n])
                ids, valid = state.select(torch.ones(steps, 1, 128), torch.ones(steps, 1))
                self.assertEqual(ids[0].tolist(), [2, 0, 1, 3])
                self.assertTrue(valid.all())
                self.assertLessEqual(int((ids - torch.arange(steps)[:, None]).max()), start)

    def test_query_scratch_budget(self):
        for length in (2050, 4096, 8192, 16384):
            for heads in (4, 8, 16):
                rows = context._query_chunk(length, heads, True)
                self.assertLessEqual(rows * heads * length * 4, 16 << 20)
                self.assertGreater(rows, 0)
                rows_bf16 = context._query_chunk(length, heads, True, elem_bytes=2)
                self.assertLessEqual(rows_bf16 * heads * length * 2, 16 << 20)
                self.assertGreaterEqual(rows_bf16, rows)
                self.assertEqual(context._query_chunk(length, heads, False), 24)
