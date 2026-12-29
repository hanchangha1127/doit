"""The MTP prefix can skip all query outputs except the last one."""

from unittest import TestCase
from unittest.mock import patch

import torch

from doit_runtime.context import History
from tests.test_prefix_generation import TinyDecoder


def materialize(state):
    if not isinstance(state, History):
        return state
    kv, index = state.pages[0]
    return *kv[: state.n].chunk(2, dim=1), index[: state.n]


class DraftReplayTests(TestCase):
    @patch("doit_runtime.model.MQA_HEADS", 1)
    @patch("doit_runtime.context.TOP", 8)
    def test_priming_and_replay(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        torch.manual_seed(317)
        for bits in (16, 8, 4):
            model = TinyDecoder(bits)
            weight = model.mtp
            weight.update(
                {
                    "attention.indexer.q_input_norm.weight": torch.ones(8),
                    "attention.indexer.q_input_norm.bias": torch.zeros(8),
                    "attention.indexer.wq_b.weight": torch.randn(256, 8).bfloat16(),
                    "attention.indexer.weights_proj.weight": torch.randn(2, 8).bfloat16(),
                    "shortcut_moe_pre_norm.weight": torch.ones(8),
                }
            )
            for flash in (False, True):
                with patch("doit_runtime.model.FLASH", flash):
                    for past, n in ((0, 1), (0, 4), (0, 12), (6, 2), (7, 4), (10, 3)):
                        with self.subTest(bits=bits, flash=flash, past=past, n=n):

                            def start(model=model, past=past):
                                if not past:
                                    return None
                                return model.draft_kv(
                                    model.table[:past], model.table[1 : past + 1], None
                                )

                            x = model.table[50 : 50 + n]
                            hidden = model.table[60 : 60 + n]
                            ref, full = model.draft(x, hidden, start())
                            with patch.object(model, "plan_moe", wraps=model.plan_moe) as moe:
                                prime = model.draft_kv(x, hidden, start())
                                moe.assert_not_called()
                                out, cache = model.draft(x, hidden, start(), last_only=True)
                                self.assertEqual(len(moe.call_args.args[0]), 1)
                            torch.testing.assert_close(out, ref[-1:], rtol=0, atol=0)
                            for actual in (prime, cache):
                                self.assertEqual(type(actual), type(full))
                                torch.testing.assert_close(
                                    materialize(actual), materialize(full), rtol=0, atol=0
                                )
