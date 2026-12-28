"""Run with the ROCm venv. Unit tests require torch, not the 63 GB checkpoint."""

import unittest
import torch
from doit_runtime.context import CONTEXTS, History
from doit_runtime.generate import DEFAULTS, validate_messages, sample
from server import options


class RuntimeTests(unittest.TestCase):
    def test_api_defaults(self):
        self.assertEqual(
            DEFAULTS,
            dict(
                context=131072,
                vision=False,
                mtp=True,
                mtp_depth=3,
                kv_bits=16,
                mtp_kv_bits=16,
                flash_attention=True,
                thinking="high",
                temperature=1.0,
                top_p=1.0,
                min_p=0.005,
            ),
        )
        self.assertEqual(CONTEXTS, tuple(2**n for n in range(14, 21)))
        for size in CONTEXTS:
            self.assertEqual(options({"context": size}, DEFAULTS)["context"], size)
        for bad in (
            {"mtp_depth": True},
            {"mtp_depth": 0},
            {"kv_bits": 2},
            {"flash_attention": 1},
            {"mtp_depth": 4},
            {"max_tokens": 1},
            {"thinking": "medium"},
            {"context": 8192},
            {"vision": 1},
            {"min_p": 2},
            {"top_p": 0},
        ):
            with self.assertRaises(ValueError):
                options(bad, DEFAULTS)

    def test_image_guard(self):
        for url in ("http://127.0.0.1/", "file:///tmp/a", "data:image/png;base64,not-image"):
            req = [dict(role="user", content=[dict(type="image_url", image_url=dict(url=url))])]
            with self.assertRaises(ValueError):
                validate_messages(req, True)

    def test_sampling(self):
        scores = torch.full((1200,), -100.0)
        scores[1001] = 5
        scores[34] = 99
        self.assertEqual(sample(scores, 0, 1.0), 1001)
        self.assertEqual(sample(scores, 1.0, 1.0, 0.005), 1001)
        self.assertEqual(sample(scores, 0, 1.0, can_think=True), 34)

    def test_dsa_pages(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)
        n = 16400
        q = torch.randn(3, 4, 128)
        wt = torch.randn(3, 4)
        idx = torch.randn(n, 128)
        keys = torch.randn(n, 256)
        page = History().extend(keys[:3200], keys[:3200], idx[:3200])
        page = page.extend(keys[3200:], keys[3200:], idx[3200:])
        ids, valid = page.select(q, wt)
        score = ((q @ idx.T).relu() * wt[:, :, None]).sum(1)
        score.masked_fill_(torch.ones_like(score, dtype=torch.bool).triu(n - 2), -torch.inf)
        ref = score.topk(2048).values
        self.assertTrue(valid.all())
        torch.testing.assert_close(score.gather(1, ids), ref, atol=0.0001, rtol=0.0001)
        k, v = page.gather(ids)
        torch.testing.assert_close(k, keys[ids])
        self.assertEqual(page.previous().n, n - 1)


if __name__ == "__main__":
    unittest.main()
