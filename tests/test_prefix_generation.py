"""CPU-only equivalence through the actual prefill, MTP and decoding loops."""

from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from doit_runtime.generate import DEFAULTS, generate
from doit_runtime.model import Decoder
from doit_runtime.prefix import PrefixCache


def piece(token):
    return b"\n" if token == 1001 else str(token).encode()


class TinyDecoder(Decoder):
    """Exercise the real CPU GDP, MQA, prefill cut and decode paths with one head."""

    def __init__(self, bits=16):
        rng = torch.Generator(device="cpu").manual_seed(17)

        def weight(*shape):
            return torch.randint(-4, 5, shape, generator=rng).to(torch.bfloat16) / 8

        common = {
            "attention_connection.reader.coeff": torch.tensor([0.25, 0.25, 0.5]),
            "attention_norm.weight": torch.ones(8),
            "attention_connection.writer.alpha": torch.ones(3),
            "attention_connection.writer.retain": torch.ones(3),
        }
        gdp = {
            **common,
            "_qkv": weight(772, 8),
            "_qkv_fused_bd": True,
            "_conv": weight(704, 4),
            "_expA": torch.ones(1),
            "_dt_bias": torch.zeros(1),
            "attention.o_norm.weight": torch.ones(64),
            "attention.wo.weight": weight(8, 64),
        }
        mqa = {
            **common,
            "_kv_bits": bits,
            "_qkv": weight(768, 8),
            "attention.indexer.wk.weight": weight(128, 8),
            "attention.indexer.k_norm.weight": torch.ones(128),
            "attention.indexer.k_norm.bias": torch.zeros(128),
            "attention.indexer.q_input_norm.weight": torch.ones(8),
            "attention.indexer.q_input_norm.bias": torch.zeros(8),
            "attention.indexer.wq_b.weight": weight(256, 8),
            "attention.indexer.weights_proj.weight": weight(2, 8),
            "attention.wo.weight": weight(8, 256),
        }
        self.blocks = [(0, "M", "", gdp), (1, "*", "", mqa)]
        self.w = {
            "wide_residual_readout.coeff": common["attention_connection.reader.coeff"],
            "norm.weight": torch.ones(8),
            "output.weight": weight(1032, 8),
        }
        self.mtp = {
            **mqa,
            "mtp_norm_e.weight": torch.ones(8),
            "mtp_norm_h.weight": torch.ones(8),
            "mtp_linear.weight": weight(8, 16),
            "ffn_norm.weight": torch.ones(8),
            "shared_experts.w1.weight": weight(16, 8),
            "shared_experts.w2.weight": weight(8, 16),
            "mtp_norm.weight": torch.ones(8),
        }
        self.table = weight(1032, 8)
        self.kernel = None
        self.calibration = True  # Skip the device-only fast decode dispatch.
        self.cache = SimpleNamespace(primed=True)
        self.prefix = PrefixCache()
        self.stats = {}
        tok = SimpleNamespace(id_to_byte_piece=piece)
        self.tokenizer = SimpleNamespace(instruct_tokenizer=SimpleNamespace(tokenizer=tok))

    def plan_moe(self, x, *args):
        return lambda: torch.zeros_like(x)  # No expert files.

    def embed(self, ids):
        return self.table[ids]

    def logits(self, h):
        logits = super().logits(h)
        self.scores.append(logits.clone())
        return logits


def decode(model, ids):
    model.scores = []
    out = []
    with (
        patch("doit_runtime.generate.FLASH", True),
        patch("doit_runtime.model.FLASH", True),
        # Always exercise verification, even with low-confidence synthetic weights.
        patch("doit_runtime.generate.FLASH_DRAFT_MIN_P", 0.0),
        patch("doit_runtime.generate.FLASH_DRAFT_MIN_CUM_P", 0.0),
        patch("doit_runtime.model.GDP_HEADS", 1),
        patch("doit_runtime.model.MQA_HEADS", 1),
        patch("doit_runtime.generate.headroom", return_value=(4 << 30, 0)),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.memory_allocated", return_value=0),
        patch("torch.cuda.current_stream", return_value=Mock()),
    ):
        reason = generate(
            model, (ids, [], 4, 0.0, 1.0, 0.0, "off", 2), DEFAULTS, out.append, Event()
        )
    return (out, reason), model.prefix.lookup(ids), model.scores


class PrefixGenerationTests(TestCase):
    @patch("doit_runtime.generate.TOP", 16)
    @patch("doit_runtime.context.TOP", 16)
    def test_paged_prompt_preserves_mtp_cursor_across_repeat_and_fork(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        document = [1, 36, 3] + [1003, 1006, 1011] * 33 + [1001]
        first = document + [1009, 4, 34, 35]
        sibling = document + [1013, 4, 34, 35]
        for bits in (16, 8, 4):
            model = TinyDecoder(bits)
            model.tile = 32
            for ids, prefix in (
                (first, 0),
                (first, len(first)),
                (sibling, len(document)),
                (first, len(first)),
                (sibling, len(sibling)),
            ):
                with self.subTest(bits=bits, prefix=prefix):
                    output, saved, scores = decode(model, ids)
                    self.assertEqual(model.stats["prefix_tokens"], prefix)
                    self.assertEqual(saved[0], len(ids))
                    self.assertLessEqual(model.prefix.total, model.prefix.max_bytes)
                    clean = TinyDecoder(bits)
                    clean.tile = model.tile
                    fresh, reference, logits = decode(clean, ids)
                    self.assertEqual(output, fresh)
                    torch.testing.assert_close(saved, reference, rtol=0, atol=0)
                    torch.testing.assert_close(scores, logits, rtol=0, atol=0)

    def test_branch_repeat_and_follow_up_equal_fresh_prefill(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        history = [1, 36, 3, 1002, 4] + [1006, 1007, 1009] * 34 + [1001, 1010, 2, 3]
        first = history + [1012, 4, 34, 35]
        sibling = history + [1013, 4, 34, 35]
        follow_up = sibling[:-2] + [1005, 1019, 2, 3, 1010, 4, 34, 35]
        for bits in (16, 8, 4):
            model = TinyDecoder(bits)
            for ids, expected in (
                (first, 0),
                (sibling, len(history)),
                (sibling, len(sibling)),
                (follow_up, len(sibling) - 2),
            ):
                with self.subTest(bits=bits, expected=expected):
                    output, saved, scores = decode(model, ids)
                    self.assertEqual(model.stats["prefix_tokens"], expected)
                    self.assertGreater(model.stats["drafted"], 0)
                    self.assertEqual(saved[0], len(ids))
                    with patch("doit_runtime.generate.checkpoint_boundary", return_value=0):
                        fresh, reference, logits = decode(TinyDecoder(bits), ids)
                    self.assertEqual(output, fresh)
                    # Includes recurrence, convolution, K/V, index and all MTP hidden inputs.
                    torch.testing.assert_close(saved, reference, rtol=0, atol=0)
                    torch.testing.assert_close(scores, logits, rtol=0, atol=0)
