"""Verify exact acceptance, recurrence rollback and draft cursor behavior without a GPU."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch, Mock
import threading
import torch

from doit_runtime.context import History, trim_attention
from doit_runtime.generate import generate, DEFAULTS
from doit_runtime.prefix import PrefixCache


class ToyNano:
    """Token i is 1000+i. Both KV histories assert position and token continuity."""

    def __init__(self, reject=None, eos=None):
        self.stats = {}
        self.cache = SimpleNamespace(primed=True)
        self.prefix = PrefixCache()
        self.bad_position = reject
        self.end = eos
        self.forward_sizes = []
        self.draft_positions = []
        self.tokenizer = SimpleNamespace(
            instruct_tokenizer=SimpleNamespace(
                tokenizer=SimpleNamespace(id_to_byte_piece=lambda t: bytes([65 + t - 1000]))
            )
        )

    def embed(self, tokens):
        return torch.tensor(tokens).view(-1, 1)

    def forward(self, x, state, checkpoint=False):
        # A cumulative state value must agree at the next verification even
        # after a rejection at position two or three.
        start = 0 if not state else state[1][0].item()
        if x[0].item() != 1000 + start:
            raise AssertionError(f"Wrong rollback: start={start} input={x[0]}")

        def cursor(n):
            return {1: (torch.tensor([n]),)}

        state.update(cursor(start + len(x)))
        self.forward_sizes.append(len(x))
        positions = torch.arange(start, start + len(x)).view(-1, 1)
        self.wrong = False
        return positions, [cursor(start + j) for j in range(1, len(x))] if checkpoint else []

    def draft(self, embed, hidden, prev):
        start = prev or 0
        if hidden[0].item() != start:
            raise AssertionError(f"Speculative KV leaked into next draft: {start} vs {hidden}")
        self.draft_positions.append((start, len(embed)))
        end = start + len(embed)
        guess = torch.arange(start + 1, end + 1).view(-1, 1)
        self.wrong = self.bad_position is not None and end == 3 + self.bad_position
        return guess, end

    def logits(self, h):
        l = torch.full((len(h), 1100), -torch.inf)
        for i, pos in enumerate(h.flatten().tolist()):
            l[i, 2 if self.end == pos + 1 else 1001 + pos] = 0
        if self.wrong:
            l[-1, 1090] = 1
        return l


def decode(depth=3, reject=None, limit=13, eos=None, cancel_at=None):
    model = ToyNano(reject, eos)
    event = threading.Event()
    text = []

    def push(piece):
        text.append(piece)
        if cancel_at == len(text):
            event.set()

    with (
        patch("doit_runtime.generate.headroom", return_value=(12 * 1024**3, 40 * 1024**3)),
        patch("torch.cuda.current_stream", return_value=Mock()),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.memory_allocated", return_value=0),
    ):
        status = generate(
            model, ([1000, 1001, 1002], [], limit, 0.0, 1.0, 0.005, "off", depth), DEFAULTS, push, event
        )
    return model, "".join(text), status


class MTPTests(TestCase):
    def test_3_positions_are_really_verified_together(self):
        model, text, finish = decode()
        self.assertEqual(text, "DEFGHIJKLMNOP")
        self.assertEqual(model.forward_sizes, [3, 4, 4, 4])
        self.assertEqual(finish, "length")
        self.assertEqual(model.stats["accepted_by_position"], [3, 3, 3])
        self.assertEqual(model.stats["target_tokens"], 12)
        self.assertEqual(model.stats["verify_passes"], 3)

    def test_rejection_at_each_depth(self):
        for index in range(3):
            with self.subTest(index=index):
                m, text, status = decode(reject=index)
                self.assertEqual(text, decode(0)[1])
                self.assertEqual(status, "length")
                self.assertEqual(m.stats["verified_candidates"] - m.stats["accepted"], 1)
                self.assertEqual(m.draft_positions[3], (3, index + 1))

    def test_ends_and_disabled_modes(self):
        for n in range(1, 10):
            for depth in (0, 1, 2, 3):
                m, out, end = decode(depth=depth, limit=n)
                self.assertEqual(len(out), n)
                self.assertEqual(m.stats["generated"], n)
                self.assertLessEqual(max(m.forward_sizes[1:], default=0), depth + 1)
        for pos in range(3, 11):
            m, out, end = decode(eos=pos)
            self.assertEqual((out, end), ("DEFGHIJKLMNOP"[: pos - 3], "stop"))
            self.assertEqual(m.stats["generated"], pos - 2)
        self.assertEqual(decode(cancel_at=2)[1:], ("DE", "cancelled"))

    def test_paged_and_dense_rollback(self):
        from doit_runtime.context import PAGE

        state = History(PAGE + 2, [(None, None), (None, None)])
        for rejected in (1, 2, 3):
            restored = trim_attention(state, rejected)
            self.assertEqual(restored.n, PAGE + 2 - rejected)
            self.assertEqual(len(restored.pages), 2 if rejected == 1 else 1)
            dense = trim_attention((torch.arange(6),) * 3, rejected)
            self.assertEqual(len(dense[0]), 6 - rejected)
        self.assertEqual(state.n, PAGE + 2)
