"""Native FlashAttention, grouped KV storage and cache cursor checks."""

import unittest
import torch

from doit_runtime.kv import pack, unpack, row_bytes, fp_encode, fp_decode
from doit_runtime.model import Nano
from types import SimpleNamespace
from doit_runtime.context import History, PAGE, trim_attention
from doit_runtime.generate import DEFAULTS
from server import options


class KVTests(unittest.TestCase):
    def test_config_and_sizes(self):
        self.assertEqual(DEFAULTS["kv_bits"], 16)
        self.assertTrue(DEFAULTS["flash_attention"])
        for bits, size in [(16, 1024), (8, 544), (4, 288)]:
            self.assertEqual(options({"kv_bits": bits}, DEFAULTS)["kv_bits"], bits)
            self.assertEqual(row_bytes(bits), size)
        for k in (False, 0, 2, 3, 4.0, 8.0, 32, "8"):
            with self.assertRaises(ValueError):
                options({"kv_bits": k}, DEFAULTS)
            with self.assertRaises(ValueError):
                options({"mtp_kv_bits": k}, DEFAULTS)

    def test_pack_shape_and_error(self):
        torch.manual_seed(8)
        a = torch.randn(120, 256, dtype=torch.bfloat16)
        a[0] = 0.0
        for bits, bound in ((16, 0), (8, 0.033), (4, 0.125)):
            b = pack(a, bits)
            self.assertEqual(b.element_size() * b.nelement() * 2, len(a) * row_bytes(bits))
            c = unpack(b, bits)
            self.assertEqual(float(c[0].abs().sum()), 0)
            self.assertLessEqual(float((a - c).float().square().mean().sqrt()), bound)
            self.assertTrue(torch.isfinite(c).all())

    def test_mtp_independent_kv(self):
        model = SimpleNamespace(
            blocks=[(i, "*", "E", {}) for i in range(8)],
            mtp={},
            stats={},
            attention_config=None,
            kernel=SimpleNamespace(flash=None, pack_kv=None),
        )
        for bits in (8, 4, 16):
            Nano.configure_attention(model, bits, True)
            self.assertTrue(all(w["_kv_bits"] == bits for _, _, _, w in model.blocks))
            self.assertEqual(model.mtp["_kv_bits"], 16)
            self.assertEqual(model.stats["kv_bytes_per_token"], 8 * row_bytes(bits) + 1024)
            for draft in (8, 4, 16):
                prev = model.prefix
                cfg = options({"kv_bits": bits, "mtp_kv_bits": draft}, DEFAULTS)
                Nano.configure_attention(model, cfg["kv_bits"], True, cfg["mtp_kv_bits"])
                self.assertIsNot(prev, model.prefix)
                self.assertEqual(model.mtp["_kv_bits"], draft)
                self.assertEqual(
                    model.stats["kv_bytes_per_token"], 8 * row_bytes(bits) + row_bytes(draft)
                )
                self.assertTrue(all(w["_kv_bits"] == bits for _, _, _, w in model.blocks))
        model.mtp = None
        Nano.configure_attention(model, 16, False, 4)
        self.assertEqual(model.stats["mtp_kv_format"], "Off")
        self.assertEqual(model.stats["kv_bytes_per_token"], 8 * 1024)

    def test_float_formats(self):
        vals = torch.arange(256, dtype=torch.uint8)
        torch.testing.assert_close(
            fp_decode(vals, 8), vals.view(torch.float8_e4m3fn).float(), equal_nan=True
        )
        x = torch.linspace(-448, 448, 20001)
        self.assertTrue(torch.equal(fp_encode(x, 8), x.to(torch.float8_e4m3fn).view(torch.uint8)))
        grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        levels = torch.cat((grid, -grid))
        self.assertTrue(torch.equal(fp_encode(levels, 4), vals[:16]))
        torch.testing.assert_close(fp_decode(vals[:16], 4), levels)
        self.assertEqual(
            fp_encode(torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]), 4).tolist(),
            [0, 2, 2, 4, 4, 6, 6],
        )

    def test_rollback_after_page_boundary(self):
        torch.set_num_threads(2)
        for bits in (4, 8, 16):
            a = torch.arange(256, dtype=torch.bfloat16)[None, :].expand(PAGE + 1, -1)
            idx = torch.zeros(PAGE + 1, 128, dtype=a.dtype)
            p = pack(a, bits)
            history = History(bits=bits).extend(p, p, idx)
            prefix = trim_attention(history, 3)
            extra = pack(-a[:4], bits)
            extended = prefix.extend(extra, extra, idx[:4])
            keys, vals = extended.gather(torch.tensor([[0, PAGE - 3, PAGE - 2, PAGE + 1]]))
            self.assertEqual(extended.n, PAGE + 2)
            self.assertEqual(extended.bits, bits)
            self.assertTrue(torch.equal(keys, vals))
            self.assertTrue(torch.equal(keys[0], torch.cat((p[:2], extra[:2]))))


def validate_device(kernel):
    torch.manual_seed(81)
    results = {}
    for bits in (16, 8, 4):
        peak = 0.0
        # Cross the GPU/host boundary. Exercise both a single host page and
        # several pages with duplicate, non-monotone and all-resident indices.
        data = torch.randn((2 * PAGE + 8, 256), device="cuda", dtype=torch.bfloat16)
        index = torch.zeros_like(data[:, :128])
        k, v = kernel.pack_kv(data, -data, bits)
        for length in (PAGE + 8, 2 * PAGE + 8):
            hist = History(bits=bits).extend(k[:length], v[:length], index[:length])
            for batch in ([[1, 1, 0]], [[PAGE + 3, PAGE, length - 1]],
                          [[length - 1, 2, PAGE], [PAGE, 1, length - 1]]):
                chosen = torch.tensor(batch, device="cuda")
                for device in ("cuda", "cpu"):
                    a, b = hist.gather(chosen.to(device))
                    assert torch.equal(a, k[chosen].to(device))
                    assert torch.equal(b, v[chosen].to(device))
        for n, m in ((1, 1), (1, 129), (4, 31), (4, 32), (4, 33), (4, 2048), (32, 129), (9, 2048)):
            q = torch.randn((n, 16, 256), device="cuda")
            x = torch.randn(m, 768, dtype=torch.bfloat16, device="cuda")
            k0, v0 = x[:, 256:512], x[:, 512:]
            k, v = kernel.pack_kv(k0, v0, bits)
            for raw, enc in ((k0, k), (v0, v)):
                torch.testing.assert_close(enc.cpu(), pack(raw.cpu(), bits), atol=0, rtol=0)
            keys, values = unpack(k, bits).float(), unpack(v, bits).float()
            out = kernel.flash(q, k, v, bits)
            causal = torch.ones(n, m, device="cuda", dtype=torch.bool).triu(m - n + 1)
            scores = (q @ keys.T / 16).masked_fill(causal[:, None], -torch.inf)
            ref = (scores.softmax(-1) @ values).flatten(1)
            torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
            peak = max(peak, (out - ref).abs().max().item())
            ids = torch.randint(m, (n, 65), device="cuda")
            valid = torch.ones_like(ids, dtype=torch.bool)
            valid[:, :32] = False
            idx = ids.masked_fill(~valid, -1)
            scores = (q @ keys[ids].transpose(1, 2) / 16).masked_fill(~valid[:, None], -torch.inf)
            ref = (scores.softmax(-1) @ values[ids]).flatten(1)
            joined = torch.cat((k, v), 1)
            for gathered in (False, True):
                source = joined[ids].flatten(0, 1) if gathered else joined
                a, b = source.chunk(2, dim=1)
                out = kernel.flash(q, a, b, bits, idx, gathered=gathered)
                torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
                peak = max(peak, (out - ref).abs().max().item())
            # Long indexed/gathered batches exercise the split-K WMMA path in both modes.
            if n <= 16 and m >= 128:
                columns = m if m >= 2048 else 129
                long_ids = torch.randint(m, (n, columns), device="cuda")
                long_valid = torch.ones_like(long_ids, dtype=torch.bool)
                long_valid[:, :17] = False
                long_idx = long_ids.masked_fill(~long_valid, -1)
                scores = (q @ keys[long_ids].transpose(1, 2) / 16).masked_fill(
                    ~long_valid[:, None], -torch.inf
                )
                ref = (scores.softmax(-1) @ values[long_ids]).flatten(1)
                joined = torch.cat((k, v), 1)
                for gathered in (False, True):
                    source = joined[long_ids].flatten(0, 1) if gathered else joined
                    a, b = source.chunk(2, dim=1)
                    out = kernel.flash(q, a, b, bits, long_idx, gathered=gathered)
                    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
                    peak = max(peak, (out - ref).abs().max().item())
        results[bits] = peak
    return results


if __name__ == "__main__":
    from doit_runtime.kernels import Wave32

    print("Dense, indexed and gathered FLASH max errors:", validate_device(Wave32()))
