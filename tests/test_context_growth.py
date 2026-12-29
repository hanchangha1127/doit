"""Check physical KV growth independently of logical DSA pages, on CPU."""

from unittest import TestCase
from unittest.mock import patch

import torch

from doit_runtime import context
from doit_runtime.kv import pack, row_bytes


class PageGrowthTests(TestCase):
    @patch.object(context, "PAGE", 32)
    @patch.object(context, "TOP", 4)
    def test_growth_selection_and_rollback_keep_raw_rows(self):
        x = torch.arange(1, 49, dtype=torch.bfloat16)[:, None].expand(-1, 256)
        index = x[:, :128]
        query = torch.ones(2, 1, 128, dtype=x.dtype)
        for bits in (16, 8, 4):
            k, v = pack(x, bits), pack(-x, bits)
            history = context.History(bits=bits)
            for n, capacities in (
                (5, [8]),
                (8, [8]),
                (9, [16]),
                (17, [32]),
                (33, [32, 8]),
                (41, [32, 16]),
            ):
                with self.subTest(bits=bits, n=n):
                    sl = slice(history.n, n)
                    history = history.extend(k[sl], v[sl], index[sl])
                    self.assertEqual([len(kv) for kv, _ in history.pages], capacities)
                    size = sum(t.nbytes for page in history.pages for t in page)
                    self.assertEqual(size, sum(capacities) * (row_bytes(bits) + 256))
                    ids, valid = history.select(query, torch.ones(2, 1))
                    self.assertTrue(valid.all())
                    expected = torch.arange(n - 2, n)[:, None] - torch.arange(4)
                    self.assertTrue(torch.equal(ids, expected))
                    rows = torch.arange(n).view(1, -1)
                    keys, values = history.gather(rows)
                    self.assertTrue(torch.equal(keys, k[rows]))
                    self.assertTrue(torch.equal(values, v[rows]))

            # Drop the second page and overwrite the first page's last two rows.
            rolled = context.trim_attention(history, 11)
            changed = rolled.extend(v[:5], k[:5], -index[:5])
            ids = torch.arange(35)
            keys, values = changed.gather(ids)
            self.assertTrue(torch.equal(keys, torch.cat((k[:30], v[:5]))))
            self.assertTrue(torch.equal(values, torch.cat((v[:30], k[:5]))))
            self.assertEqual(changed.n, 35)
            self.assertEqual(rolled.n, 30)
