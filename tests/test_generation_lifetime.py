"""CPU regressions for prefill resource lifetimes and cancellation during generation."""

from unittest import TestCase
from unittest.mock import Mock, patch
from weakref import ref

import torch

from doit_runtime.context import History
from doit_runtime.generate import DEFAULTS, generate
from doit_runtime.prefix import PrefixCache
from tests.test_decode_sampling import ScriptedDecoder, decode


class PagedDecoder(ScriptedDecoder):
    """Use real paged KV and prefix storage, with a fixed non-EOS prediction."""

    tile = 8

    def __init__(self):
        super().__init__([1000])
        self.prefix = PrefixCache()
        self.pages = []
        self.stream = Mock()

    def prefix_token_limit(self):
        return self.tile

    def forward(self, x, state, checkpoint=False, *, cut=None):
        rows = torch.zeros(len(x), 256, dtype=torch.bfloat16)
        state[0] = state.get(0, History()).extend(rows, rows, rows[:, :128])
        kv, index = state[0].pages[0]
        self.pages.append((len(kv), ref(kv), ref(index)))
        saved = [{0: state[0].previous(len(x) - cut)}] if cut else []
        return torch.zeros_like(x), saved


def generate_paged(model, ids, emit, depth=0):
    # Scale the 4096 -> 8192 page growth down to 8 -> 16 rows.
    with (
        patch("doit_runtime.context.TOP", 4),
        patch("doit_runtime.generate.TOP", 4),
        patch("doit_runtime.generate.FLASH", True),
        patch("doit_runtime.generate.headroom", return_value=(8 << 30, 0)),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.memory_allocated", return_value=0),
        patch("torch.cuda.current_stream", return_value=model.stream),
        patch("torch.cuda.synchronize", model.stream.synchronize),
    ):
        args = (ids, [], 3, 0.0, 1.0, 0.0, "low", depth)
        return generate(model, args, DEFAULTS, emit, model.cancelled)


class GenerationLifetimeTests(TestCase):
    def test_decode_releases_replaced_pages_with_and_without_checkpoint(self):
        ids = [1, 36, 1000, 1001, 37, 3, 1002, 4]
        for cut in (0, 6):
            with self.subTest(cut=cut):
                model = PagedDecoder()
                released = []

                def observe(piece, model=model, released=released):
                    # After generate returns, even a leaked local reference is gone.
                    if len(model.pages) == 2:
                        _, kv, index = model.pages[0]
                        released.append((kv() is None, index() is None))

                with patch("doit_runtime.generate.checkpoint_boundary", return_value=cut):
                    reason = generate_paged(model, ids, observe)
                self.assertEqual(reason, "length")
                self.assertEqual([p[0] for p in model.pages[:2]], [8, 16])
                self.assertEqual(model.prefix.lookup(ids)[0], len(ids))
                if cut:
                    self.assertEqual(model.prefix.lookup(ids[:cut])[0], cut)
                self.assertEqual(released, [(True, True)])

    def test_cancel_during_first_tile_skips_snapshot_and_draft_and_releases_staging(self):
        model = PagedDecoder()
        ids = [1, 3] + [1000] * 13 + [4]
        forward = model.forward
        staging = object()
        synchronized = []

        def record_sync():
            synchronized.append(getattr(model.cache, "packed_transfer", None))

        def cancel_on_return(*args, **kwargs):
            result = forward(*args, **kwargs)
            model.cache.packed_transfer = staging
            model.cancelled.set()
            return result

        model.stream.synchronize.side_effect = record_sync
        model.draft_kv = Mock(return_value=None)
        output = []
        with patch.object(model, "forward", cancel_on_return):
            reason = generate_paged(model, ids, output.append, depth=3)
        self.assertEqual((reason, output, len(model.pages)), ("cancelled", [], 1))
        self.assertIn(staging, synchronized)
        self.assertIsNone(getattr(model.cache, "packed_transfer", None))
        self.assertEqual(model.prefix.total, 0)
        model.draft_kv.assert_not_called()
        self.assertEqual(model.replays, [])

    def test_cancel_during_initial_logits_skips_draw_and_emission(self):
        for limit in (1, 2):
            with self.subTest(limit=limit):
                model = ScriptedDecoder([1000] * limit)
                logits = model.logits

                def cancel_on_logits(h, logits=logits, model=model):
                    scores = logits(h)
                    model.cancelled.set()
                    return scores

                with patch.object(model, "logits", cancel_on_logits):
                    output, reason, draws, _ = decode(model, depth=0, temperature=1.0)
                self.assertEqual(
                    (reason, output, draws, model.stats["generated"]), ("cancelled", [], 0, 0)
                )
