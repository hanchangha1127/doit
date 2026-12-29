"""CPU-only regression tests for shared expert staging and prefill dispatch."""

import unittest
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from unittest.mock import MagicMock, Mock, patch

import torch

from doit_dt.format import LAYERS, MAIN_SLOTS, slot_of
from doit_runtime import cache, prefill
from doit_runtime.kernels import Wave32
from doit_runtime.policy import Residency

NATIVE_STRIDE = 8


def running_write(fn, *args):
    """Model a non-cancellable worker that finishes only when joined."""
    future = Mock(spec=Future)
    future.cancel.return_value = future.cancelled.return_value = False
    future.done.return_value = False

    def finish():
        if not future.done():
            fn(*args)
            future.done.return_value = True

    future.result.side_effect = future.exception.side_effect = finish
    return future


def make_cache():
    c = cache.ExpertCache.__new__(cache.ExpertCache)
    c.main_stride = 3
    c.ring = [torch.zeros((4, NATIVE_STRIDE), dtype=torch.uint8) for _ in range(2)]
    c.events = [None, None]
    c.ring_evicts = [None, None]
    c.turn = c.preload_bytes = c.ram_limit = 0
    c.ram, c.ram_pending = {}, {}
    c.banks, c.tables, c.direct = {}, {}, set()
    c.policy = "lru"
    c.stats = Counter()
    c.pressure = Mock()
    return c


class StagingSafetyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(cache, "STRIDE", NATIVE_STRIDE))
        self.enterContext(patch.object(prefill, "STRIDE", NATIVE_STRIDE))
        self.enterContext(
            patch.multiple(
                torch.cuda,
                Stream=Mock(),
                stream=lambda _: nullcontext(),
                current_stream=Mock(return_value=Mock(cuda_stream=0)),
                synchronize=Mock(),
            )
        )

    def test_bulk_waits_for_spill_reader_after_dma_completes(self):
        c = make_cache()
        spill = c.ring[1][1].fill_(73)
        saved = torch.zeros_like(spill)
        c.events[1] = Mock()
        c.events[1].query.return_value = True
        eviction = c.ring_evicts[1] = running_write(saved.copy_, spill)
        c._read = lambda slot, dst: dst.fill(5)
        bank = torch.empty((8, NATIVE_STRIDE), dtype=torch.uint8)
        with ThreadPoolExecutor(1) as c.pool:
            c._bulk(list(range(MAIN_SLOTS, MAIN_SLOTS + 8)), bank)
        eviction.result()  # A late reader would now see the preload bytes.
        self.assertEqual(saved.tolist(), [73] * NATIVE_STRIDE)
        self.assertTrue(bank.eq(5).all().item())

    def test_metadata_upload_failure_drains_writers_and_clears_residency(self):
        c = make_cache()
        layer = LAYERS[0]
        key = (layer, False)
        c.banks[key] = torch.zeros((10, c.main_stride), dtype=torch.uint8)
        c.tables[key] = table = Residency(10)
        table.order[2] = 0
        c.ram_limit = 1
        c.ram[slot_of(layer, 0)] = torch.full((c.main_stride,), 17, dtype=torch.uint8)
        c._read = lambda slot, dst: dst.fill(29)
        c._copy_host = lambda dst, src: dst.copy_(src)
        writers = []

        def submit(fn, *args):
            job = running_write(fn, *args)
            writers.append(job)
            return job

        c.pool, c.copy_pool = Mock(), Mock()
        c.pool.submit.side_effect = c.copy_pool.submit.side_effect = submit
        c._id_host = torch.tensor([0, 1, 2])
        c.transfer_stream = Mock()
        c._meta_turn = 0
        c._meta_events, c._meta_use_events = [None], [None]
        c._meta_host = [torch.empty(640, dtype=torch.int32)]
        c._meta_np = [c._meta_host[0].numpy()]
        c._meta_dev = [MagicMock()]
        upload = c._meta_dev[0].__getitem__.return_value.copy_
        upload.side_effect = RuntimeError("metadata upload failed")

        with self.assertRaisesRegex(RuntimeError, "metadata upload failed"):
            c.schedule_decode(layer, (Mock(), len(c._id_host)))
        self.assertEqual(len(writers), 2)
        # Reuse the buffer immediately and let any outstanding writers finish.
        c.ring[0].fill_(61)
        for writer in writers:
            writer.result()
        self.assertTrue(c.ring[0].eq(61).all().item(), "late write into the next request")
        self.assertFalse(table.order)

    @patch.object(prefill, "FLASH", False)
    def test_group_plan_widens_scratch_for_restored_partial_draft(self):
        c = make_cache()
        empty = torch.empty

        def cpu_empty(*args, **kwargs):
            kwargs["device"] = "cpu"
            return empty(*args, **kwargs)

        self.enterContext(patch.object(torch, "empty", cpu_empty))
        # A cancelled quantized prompt left its scratch banks in the cache.
        c.packed_transfer = prefill.PackedTransferRing(c, len(c.ring[0]))
        self.assertEqual(c.packed_transfer.scratch[0].shape[1], c.main_stride)
        key = (0, True)
        c.banks[key] = torch.full((1, NATIVE_STRIDE), 9, dtype=torch.uint8)
        c.tables[key] = Residency(1)
        c.tables[key].order[9] = 0

        def read(slot, dst):
            for i, row in enumerate(dst):
                row.fill(slot - MAIN_SLOTS + i)

        def apply(kernel, bank, group, pairs, resident, latent, result, preferred):
            for i, expert in enumerate(group):
                row = i if resident is None else resident[expert]
                result[pairs[expert]] = bank[row, NATIVE_STRIDE - 1].float()

        c._read = read
        ids = torch.arange(10).view(1, 10)
        latent = torch.zeros((1, 1), dtype=torch.bfloat16)
        with ThreadPoolExecutor(2) as c.pool, patch.object(prefill, "apply_group", apply):
            result = prefill.group_plan(c, 0, ids, True, latent, None)()
        self.assertEqual(result.flatten().tolist(), list(range(10)))

    @patch.object(torch.Tensor, "is_cuda", True)
    def test_prefill_rejects_contiguous_unaligned_bfloat16_before_launch(self):
        kernel = Wave32.__new__(Wave32)
        kernel._latent = kernel._hidden = 256
        kernel.prefill_fns = {32: (1, 2)}
        kernel.escapes = None
        kernel.hip = Mock()
        launch = kernel.hip.hipModuleLaunchKernel
        launch.return_value = 0
        bank = torch.empty((1, 32), dtype=torch.uint8)
        spans = torch.tensor([[0, 0, 3]], dtype=torch.int32)
        positions = torch.tensor([0, 10, 20], dtype=torch.int32)
        result = torch.empty((30, 256), dtype=torch.float32)
        storage = torch.empty(3 * 256 + 1, dtype=torch.bfloat16)
        aligned = storage[:-1].view(3, 256)
        unaligned = storage[1:].view(3, 256)
        self.assertTrue(unaligned.is_contiguous())
        self.assertEqual(unaligned.data_ptr() % 16, 2)

        kernel.prefill_part(bank, spans, positions, aligned, result)
        self.assertEqual(launch.call_count, 2)
        launch.reset_mock()
        with self.assertRaises(ValueError):
            kernel.prefill_part(bank, spans, positions, unaligned, result)
        launch.assert_not_called()
