"""Per-token symmetric K/V quantization. No weight or indexer quantization."""

import torch

from .settings import KV_BITS

GROUP = 32
DIM = 256


def width(bits):
    """Units in one K or V row. BF16 elements for 16, raw bytes otherwise."""
    if bits not in KV_BITS:
        raise ValueError("kv_bits must be 16, 8 or 4")
    return DIM if bits == 16 else DIM * bits // 8 + 2 * DIM // GROUP


def row_bytes(bits):
    return 2 * width(bits) * (2 if bits == 16 else 1)


def pack(x, bits):
    if bits == 16:
        return x
    width(bits)
    if x.shape[-1] != DIM:
        raise ValueError("Expected a Nano key or value with 256 components")
    limit = (1 << (bits - 1)) - 1
    grouped = x.float().reshape(*x.shape[:-1], DIM // GROUP, GROUP)
    scale = (grouped.abs().amax(-1) / limit).clamp_min(1e-30).to(torch.bfloat16).contiguous()
    code = (grouped / scale.float().unsqueeze(-1)).round().clamp_(-limit, limit).add_(limit + 1)
    code = code.flatten(-2).to(torch.uint8)
    if bits == 4:
        code = code[..., ::2] | (code[..., 1::2] << 4)
    return torch.cat((code, scale.view(torch.uint8)), dim=-1)


def unpack(data, bits):
    if bits == 16:
        return data
    if data.shape[-1] != width(bits) or data.dtype != torch.uint8:
        raise ValueError("Bad KV record")
    payload = DIM * bits // 8
    scale = data[..., payload:].contiguous().view(torch.bfloat16)
    code = data[..., :payload]
    if bits == 4:
        code = torch.stack((code & 15, code >> 4), dim=-1).flatten(-2)
    centered = (code.float() - (1 << (bits - 1))).unflatten(-1, (DIM // GROUP, GROUP))
    return (centered * scale.float().unsqueeze(-1)).flatten(-2)
