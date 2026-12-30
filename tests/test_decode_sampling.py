"""CPU-only sampling and verification checks with scripted logits and draft IDs."""

from functools import partial
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from doit_runtime.generate import DEFAULTS, generate, sample
from doit_runtime.prefix import PrefixCache


class SamplingTests(TestCase):
    def weights(self, values, temperature=1.0, top_p=1.0, min_p=0.005):
        logits = torch.full((1000 + len(values),), -torch.inf)
        logits[1000:] = torch.tensor(values)
        original = logits.clone()
        with patch("torch.multinomial", return_value=torch.tensor([0])) as draw:
            sample(logits, temperature, top_p, min_p)
        draw.assert_called_once()
        self.assertTrue(torch.equal(logits, original))
        return draw.call_args.args[0]

    def test_nucleus_keeps_exactly_the_crossing_token(self):
        for min_p in (0, 0.005):
            for p, count in ((0.9, 9), (0.6, 6), (1e-50, 1)):
                w = self.weights([0.0] * 10, top_p=p, min_p=min_p)
                self.assertEqual(w.count_nonzero().item(), count)
        w = self.weights([0.5, 0.0], top_p=0.62245933)
        self.assertEqual(w.count_nonzero().item(), 1)
        # The nucleus is relative to the mass left after min-p filtering.
        w = self.weights([0.0, 0.0, -1.0], top_p=0.5, min_p=0.5)
        self.assertEqual(w.count_nonzero().item(), 1)

    def test_tiny_positive_temperature_keeps_ties_and_one_draw(self):
        for temp in (1e-40, 1e-50, 5e-324):
            w = self.weights([2.0, 2.0, 1.0], temperature=temp)
            self.assertEqual(w[-3:].tolist(), [0.5, 0.5, 0.0])
            self.assertEqual(self.weights([-2.0, -1.0], temperature=temp)[-1], 1)


class ScriptedDecoder:
    draft_head = True

    def __init__(self, targets, guesses=()):
        self.stats = {}
        self.cache = SimpleNamespace(primed=True)
        self.prefix = PrefixCache(capacity=0)
        tok = SimpleNamespace(id_to_byte_piece=lambda t: str(t).encode())
        self.tokenizer = SimpleNamespace(instruct_tokenizer=SimpleNamespace(tokenizer=tok))
        self.scores = torch.full((len(targets), 1100), -torch.inf)
        self.scores[torch.arange(len(targets)), targets] = 0
        self.guesses = iter(guesses)
        self.embedded = []
        self.batches = []
        self.replays = []
        self.cancelled = Event()

    def embed(self, ids):
        self.embedded.extend(ids)
        return torch.tensor(ids)

    def forward(self, x, state, checkpoint=False):
        self.batches.append(x.tolist())
        start = state.get("pos", -1)  # Two prompt rows, the second predicts target zero.
        state["pos"] = start + len(x)
        saved = [{"pos": start + j} for j in range(1, len(x))] if checkpoint else []
        return torch.arange(start, start + len(x)), saved

    def logits(self, h):
        return self.scores[h[0] : h[-1] + 1]  # A view detects accidental in-place masks.

    def draft(self, x, h, prev):
        self.replays.append(x.tolist())
        return h, prev

    def draft_argmax(self, h, thinking):
        return next(self.guesses)


def decode(model, depth=3, temperature=0.0, cancel_at=None, effort="off"):
    output = []

    def emit(piece):
        output.append(int(piece))
        if len(output) == cancel_at:
            model.cancelled.set()

    args = ([7, 8], [], len(model.scores), temperature, 1.0, 0.005, effort, depth)
    rng = torch.Generator().manual_seed(11)
    with (
        patch("doit_runtime.generate.FLASH", False),
        patch("doit_runtime.generate.headroom", return_value=(8 << 30, 0)),
        patch("torch.cuda.current_stream", return_value=Mock()),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.memory_allocated", return_value=0),
        patch("torch.multinomial", wraps=partial(torch.multinomial, generator=rng)) as draw,
    ):
        reason = generate(model, args, DEFAULTS, emit, model.cancelled)
    return output, reason, draw.call_count, rng.get_state()


class VerificationTests(TestCase):
    def test_tg_is_the_average_across_uneven_token_intervals(self):
        for depth in (0, 3):
            model = ScriptedDecoder([1000] * 5, [1000] * 3)
            # Start, prefill, prefill complete, five token timestamps.
            with patch("doit_runtime.generate.time") as clock:
                clock.perf_counter.side_effect = [0, 4, 5, 6, 9, 9, 9, 10]
                self.assertEqual(decode(model, depth)[1], "length")
            self.assertEqual(model.stats["ttft"], 6)
            self.assertEqual(model.stats["tps"], 1.0)

    def test_one_token_has_no_generation_interval(self):
        model = ScriptedDecoder([1000])
        decode(model)
        self.assertEqual(model.stats["tps"], 0)

    def test_sample_order_and_rng_match_serial_decode(self):
        for depth in range(4):
            model = ScriptedDecoder([1000] * 24, [1000] * 72)
            model.scores[:, 1001] = -0.25
            result = decode(model, depth, temperature=1.0)
            self.assertEqual(result[2], 24)
            if depth == 0:
                serial = result
            else:
                self.assertEqual(result[:3], serial[:3])
                self.assertTrue(torch.equal(result[3], serial[3]))
                self.assertGreater(model.stats["accepted"], 0)
                self.assertGreater(model.stats["verified_candidates"], model.stats["accepted"])

    def test_reuse_embeddings_and_skip_unused_replay(self):
        for depth, length in ((0, 5), (3, 2), (3, 6), (3, 9)):
            targets = list(range(1000, 1000 + length))
            model = ScriptedDecoder(targets, [1001, 1002, 1003, 1005, 1006, 1007])
            self.assertEqual(decode(model, depth)[:3], (targets, "length", 0))
            self.assertEqual(model.embedded, [7, 8, *targets[:-1]])
            if not depth or length == 2:
                self.assertEqual(model.replays, [])
            if length == 9:
                self.assertEqual(model.replays[3], targets[1:5])

    def test_eos_accepted_or_rejected_at_each_position(self):
        for k in (1, 2, 3):
            for accept in (True, False):
                targets = list(range(1000, 1000 + k + 2))
                if accept:
                    targets[k] = 2
                model = ScriptedDecoder(targets, [*targets[1:k], 2])
                result = decode(model, temperature=1.0)
                expected = (targets[:k], "stop", k + 1) if accept else (targets, "length", k + 2)
                self.assertEqual(result[:3], expected)
                self.assertEqual(model.batches[1], targets[:k])
                self.assertNotIn(2, model.embedded)

    def test_rejection_before_eos_replays_only_committed_rows(self):
        targets = list(range(1000, 1007))
        model = ScriptedDecoder(targets, [1001, 1090, 2, 1003, 1004, 1005])
        self.assertEqual(decode(model, temperature=1.0)[:3], (targets, "length", 7))
        self.assertEqual(model.batches[1], [1000, 1001, 1090])
        self.assertEqual(model.replays[3], [1001, 1002])
        self.assertEqual(model.stats["verified_by_position"], [2, 2, 1])

    def test_greedy_thinking_end_preserves_verified_logits(self):
        model = ScriptedDecoder([34, 35, 1000, 1001, 1002], [35, 1000, 1001])
        model.scores[2:, 35] = 5
        original = model.scores.clone()
        self.assertEqual(decode(model, effort="high")[:3], ([1000, 1001, 1002], "length", 0))
        self.assertTrue(torch.equal(original, model.scores))

    def test_cancel_before_replay_or_bonus(self):
        for depth, stop in ((3, 1), (1, 2), (3, 4)):
            targets = list(range(1000, 1005))
            model = ScriptedDecoder(targets, targets[1:])
            result = decode(model, depth, temperature=1.0, cancel_at=stop)
            self.assertEqual(result[:3], (targets[:stop], "cancelled", stop))
            self.assertEqual(model.embedded, [7, 8] if stop == 1 else [7, 8, *targets[:stop]])

    def test_cancel_during_forward_skips_next_draw(self):
        for batch in (1, 2):
            model = ScriptedDecoder([1000, 1001])
            forward = model.forward

            def cancel_on_return(*args, forward=forward, model=model, batch=batch, **kwargs):
                result = forward(*args, **kwargs)
                if len(model.batches) == batch:
                    model.cancelled.set()
                return result

            with patch.object(model, "forward", cancel_on_return):
                result = decode(model, temperature=1.0)
            self.assertEqual(result[:3], ([1000][: batch - 1], "cancelled", batch - 1))
