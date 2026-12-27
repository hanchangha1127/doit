"""Pixtral projector for Nano, with CHW pixel input from the embedded Tekken processor."""

import torch
from torch.nn import functional as F
from .model import BF, norm, project, subset


def encode(pixels, weights):
    image = torch.as_tensor(pixels, device="cuda", dtype=BF)
    if image.ndim != 3 or image.shape[0] != 3 or any(d % 28 for d in image.shape[1:]):
        raise ValueError("Expected aligned RGB patches")
    # Equivalent to a stride-14 patch convolution without a device-specific convolution plan.
    tiles = image.unfold(1, 14, 14).unfold(2, 14, 14).permute(1, 2, 0, 3, 4)
    h, w = tiles.shape[:2]
    x = F.linear(tiles.reshape(h * w, -1), weights["vision_encoder.patch_conv.weight"].flatten(1))
    x = norm(x, weights["vision_encoder.ln_pre.weight"]).float()
    idx = torch.arange(h * w, device=x.device)
    freq = 10000 ** (-torch.arange(64, device=x.device).float() / 64)
    angle = torch.cat(((idx // w)[:, None] * freq[::2], (idx % w)[:, None] * freq[1::2]), -1)
    sin, cos = angle.sin()[:, None], angle.cos()[:, None]

    def rope(t):
        a, b = t.float().view(h * w, 16, 64, 2).unbind(-1)
        return (
            torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).transpose(0, 1).to(BF)
        )

    for i in range(30):
        layer = subset(weights, f"vision_encoder.transformer.layers.{i}.")
        z = norm(x, layer["attention_norm.weight"])
        q, k = (rope(project(z, layer, "attention.w" + s)) for s in "qk")
        v = project(z, layer, "attention.wv").view(h * w, 16, 128).transpose(0, 1)
        # A bounded query tile prevents allocating an entire image attention matrix.
        ys = []
        for query in q.split(256, dim=1):
            prob = ((query @ k.transpose(1, 2)).float() / 128**0.5).softmax(-1).to(BF)
            ys.append(prob @ v)
        x = x + project(torch.cat(ys, 1).transpose(0, 1).reshape(h * w, -1), layer, "attention.wo")
        z = norm(x, layer["ffn_norm.weight"])
        gate = F.silu(project(z, layer, "feed_forward.w1"))
        x = x + project(gate * project(z, layer, "feed_forward.w3"), layer, "feed_forward.w2")
    x = norm(x, weights["pre_mm_projector_norm.weight"])
    x = x.view(h // 2, 2, w // 2, 2, 2048).permute(0, 2, 4, 1, 3).reshape(-1, 8192)
    x = project(x, weights, "patch_merger.merging_layer")
    x = F.gelu(project(x, weights, "vision_language_adapter.w_in"), approximate="tanh")
    return project(x, weights, "vision_language_adapter.w_out")
