"""Per-token scaled FP8 E4M3FN / FP4 E2M1 K/V storage. No weight or indexer quantization."""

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


FORMATS = {16: "BF16", 8: "FP8 E4M3FN", 4: "FP4 E2M1"}


def fp_encode(x, bits):
    """Encode finite floats with saturation and round-to-nearest, ties-to-even."""
    a = x.abs()
    if bits == 4:
        # Nearest values in [0, .5, 1, 1.5, 2, 3, 4, 6].
        code = (a > 0.25).to(torch.uint8)
        for mask in (a >= 0.75, a > 1.25, a >= 1.75, a > 2.5, a >= 3.5, a > 5.0):
            code.add_(mask)
        return code | (x.signbit().to(torch.uint8) << 3)
    if bits != 8:
        raise ValueError("Expected FP8 or FP4")
    raw = a.clamp(max=448.0).contiguous().view(torch.int32)
    normal = ((raw + 0x7FFFF + ((raw >> 20) & 1)) >> 20) - 960
    code = torch.where(a < 2**-6, (a * 512).round().int(), normal)
    return code.to(torch.uint8) | (x.signbit().to(torch.uint8) << 7)


def fp_decode(code, bits):
    sign = code >> (bits - 1)
    mag = (code & ((1 << (bits - 1)) - 1)).int()
    if bits == 8:
        value = torch.where(
            mag < 8, mag.float() / 512, ((mag + 960) << 20).contiguous().view(torch.float32)
        )
        value.masked_fill_(mag == 127, torch.nan)
    elif bits == 4:
        value = torch.where(
            mag < 2,
            mag.float() * 0.5,
            (1.0 + (mag & 1).float() * 0.5) * torch.exp2(((mag >> 1) - 1).float()),
        )
    else:
        raise ValueError("Expected FP8 or FP4")
    return torch.where(sign.bool(), -value, value)


def pack(x, bits):
    if bits == 16:
        return x
    width(bits)
    if x.shape[-1] != DIM:
        raise ValueError("Expected a Nano key or value with 256 components")
    grouped = x.float().reshape(*x.shape[:-1], DIM // GROUP, GROUP)
    scale = (
        (grouped.abs().amax(-1) / (448.0 if bits == 8 else 6.0))
        .clamp_min(1e-30)
        .to(torch.bfloat16)
        .contiguous()
    )
    code = fp_encode((grouped / scale.float().unsqueeze(-1)).flatten(-2), bits)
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
    return (
        fp_decode(code, bits).unflatten(-1, (DIM // GROUP, GROUP)) * scale.float().unsqueeze(-1)
    ).flatten(-2)
