"""Single-session Nano decoder. BF16 projections, FP32 state, native packed MXFP4."""

import json
import math
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from doit_dt.reader import Part
from .cache import ExpertCache
from .prefix import PrefixCache
from .prefill import group_plan
from .context import CONTEXTS, attend, trim_attention
from .kernels import Wave32
from .kv import KV_BITS, row_bytes, FORMATS

BF = torch.bfloat16
MAX_SEQ = max(CONTEXTS)


def norm(x, weight, eps=1e-5):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight).to(BF)


def project(x, w, key):
    return F.linear(x.to(BF), w[key + ".weight"])


def dense(x, w, key):
    a = project(x, w, key + ".w1").float()
    return project((16 * torch.tanh(a / 16).relu()).square(), w, key + ".w2").float()


def read_streams(r, w, key, normkey):
    coeff = w[key + ".coeff"]
    return norm((r * coeff[None, :, None]).sum(1), w[normkey + ".weight"])


def write_streams(r, w, key, x):
    alpha = w[key + ".writer.alpha"]
    retain = w[key + ".writer.retain"]
    return r * retain[None, :, None] + x[:, None, :] * alpha[None, :, None]


def mqa(x, w, prev):
    q, k, v = F.linear(x, w["_qkv"]).split((4096, 256, 256), -1)
    q = q.reshape(-1, 16, 256).float()
    out, record = attend(x, q, k, v, w, prev)
    return project(out, w, "attention.wo").float(), record


def gdp(x, w, prev, checkpoint, kernel=None):
    length = len(x)
    projections, gate = F.linear(x, w["_qkv"]).split((16896, 1536), -1)
    prior = prev[0] if prev else projections.new_zeros((3, projections.shape[1]))
    joined = torch.cat((prior, projections))
    conv = joined.float().unfold(0, 4, 1)
    q, k, v = F.silu((conv * w["_conv"]).sum(-1)).split([3072, 9216, 4608], -1)
    q = F.normalize(q.view(length, 24, 128), dim=-1, eps=1e-6) / math.sqrt(128)
    k = F.normalize(k.view(length, 24, 3, 128), dim=-1, eps=1e-6)
    v = v.view(length, 24, 3, 64)
    beta, delta = F.linear(x, w["_beta_decay"]).float().split((72, 24), -1)
    beta = beta.reshape(length, 24, 3).sigmoid()
    decay = torch.exp(-w["_expA"] * F.softplus(delta + w["attention.decay.dt_bias"].float()))
    s = prev[1] if prev else q.new_zeros((24, 128, 64))
    ys = []
    saved = []
    fused = kernel is not None
    if fused:
        batch, s = kernel.gdp(q, k, v, beta, decay, s, capture=checkpoint)
        if checkpoint:
            saved = [(joined[j + 1 : j + 4], s[j]) for j in range(length - 1)]
            s = s[-1]
    for t in range(0 if fused else length):
        s = s * decay[t, :, None, None]
        for j in range(3):
            key = k[t, :, j]
            err = v[t, :, j] - (s * key[:, :, None]).sum(1)
            s = s + key[:, :, None] * (err * beta[t, :, j, None])[:, None, :]
        ys.append((s * q[t, :, :, None]).sum(1))
        if checkpoint and t < length - 1:
            saved.append((joined[t + 1 : t + 4], s))
    y = (batch if fused else torch.stack(ys)) * F.silu(gate.float()).view(length, 24, 64)
    out = norm(y, w["attention.o_norm.weight"].view(24, 64)).flatten(1)
    return (
        project(out, w, "attention.wo").float(),
        (joined[-3:].clone() if length > 4 else joined[-3:], s),
        saved,
    )


def load_tensors(part, region, callback=None):
    weights = {}
    items = sorted(part.meta["tensors"].items(), key=lambda item: item[1]["offset"])
    for name, spec in items:
        if spec["region"] != region:
            continue
        if callback:
            callback(spec["offset"] / part.size)
        if name.endswith("qscale_weight"):
            continue
        dtype = {"BF16": BF, "F32": torch.float32}[spec["dtype"]]
        # Limit host memory even for the two 1.5-GiB embedding matrices.
        dest = torch.empty(spec["shape"], dtype=dtype, device="cuda")
        raw = dest.reshape(-1).view(torch.uint8)
        import hashlib

        digest = hashlib.sha256()
        for start in range(0, raw.numel(), 32 << 20):
            dst = raw[start : start + (32 << 20)]
            block = bytearray(dst.numel())
            part.read_into(spec["offset"] + start, block)
            digest.update(block)
            dst.copy_(torch.frombuffer(block, dtype=torch.uint8))
        if digest.hexdigest() != spec["sha256"]:
            raise IOError("Invalid tensor checksum " + name)
        weights[name] = dest
    return weights


def subset(w, prefix):
    return {k[len(prefix) :]: v for k, v in w.items() if k.startswith(prefix)}


def pack_block(w, kind):
    """Pack compatible projections once, without changing DT files or precision."""
    names = ["wq", "wk", "wv"]
    if kind == "M":
        names.append("wo_gate")
        w["_beta_decay"] = torch.cat([w.pop("attention.w_" + n + ".weight") for n in ("beta", "decay")])
    w["_qkv"] = torch.cat([w.pop("attention." + n + ".weight") for n in names])
    if "gate.weight" in w:
        w["gate.weight"] = w["gate.weight"].float()
    for key in list(w):
        if key.endswith(".read_logit"):
            w[key.removesuffix(".read_logit") + ".coeff"] = w[key].float().sigmoid()
        elif key.endswith(".writer.write_logit"):
            prefix = key.removesuffix("write_logit")
            w[prefix + "alpha"] = 2 * w[key].float().sigmoid()
            w[prefix + "retain"] = 1 - 0.1 * torch.sigmoid(
                -w[prefix + "discount.retention_logit"].float()
            )


class Nano:
    def __init__(self, folder, stats, capacity=128, expert_dir=None):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.stats = stats
        self.folder = Path(folder)
        self.vision = None
        self.prefix = PrefixCache()
        self.mtp = None
        self.attention_config = None
        self.chunk = min(capacity // 10, 12)
        if self.chunk < 2:
            raise ValueError("Need at least 20 slots per layer")
        if not (torch.cuda.is_available() and torch.version.hip):
            raise RuntimeError("An AMD ROCm-enabled PyTorch build is required")
        self.stats["gpu"] = torch.cuda.get_device_name(0)
        self.kernel = Wave32()
        with Part(folder, "core") as part:
            with tempfile.TemporaryDirectory(prefix="doit-") as temp:
                path = Path(temp) / "tekken.json"
                path.write_bytes(part.get("tekken.json", "assets"))
                self.tokenizer = MistralTokenizer.from_file(path)
            cfg = json.loads(part.get("params.json", "assets"))
            self.pattern = cfg["hybrid_layer_pattern"]
            self.w = load_tensors(part, "text", lambda pct: stats.update(load_pct=int(100 * pct)))
        self.blocks = []
        self.w["wide_residual_readout.coeff"] = (
            self.w["wide_residual_readout.read_logit"].float().sigmoid()
        )
        for i, kind in enumerate(self.pattern):
            if kind not in "M*":
                continue
            w = subset(self.w, f"layers.{i}.")
            if kind == "M":
                w["_conv"] = torch.cat([w["attention." + k + "_conv1d.weight"] for k in "qkv"]).float()
                w["_expA"] = w["attention.decay.A_log"].float().exp()
            mode = self.pattern[i + 1 : i + 2]
            if mode == "-":
                w.update(subset(self.w, f"layers.{i + 1}."))
            pack_block(w, kind)
            # Do not retain an extra copy of packed projections in the source dictionary.
            for layer in [i, i + 1] if mode == "-" else [i]:
                for key in list(self.w):
                    if key.startswith(f"layers.{layer}."):
                        del self.w[key]
            self.blocks.append((i, kind, mode, w))
        self.cache = ExpertCache(expert_dir or folder, stats, capacity)
        if expert_dir and Path(expert_dir).resolve() != self.folder.resolve():
            with Part(self.folder, "experts") as original:
                if self.cache.part.prefix != original.prefix:
                    self.cache.close()
                    raise ValueError("Expert file has a different index or payload hash")
        self.stats.update(load_pct=100, cache_slots=capacity, gpu_total=torch.cuda.mem_get_info()[1])

    def options(self, mtp=True, vision=False, kv_bits=16, flash_attention=True):
        if not vision:
            self.vision = None
        if not mtp:
            self.mtp = None
            self.cache.release_mtp()
        if mtp and self.mtp is None:
            with Part(self.folder, "core") as part:
                weights = load_tensors(part, "mtp")
                weights = {k.removeprefix("mtp_layers.0."): v for k, v in weights.items()}
                pack_block(weights, "*")
                self.mtp = weights
        if vision and self.vision is None:
            with Part(self.folder, "vision") as part:
                self.vision = load_tensors(part, "vision")
        self.stats.update(mtp_loaded=self.mtp is not None, vision_loaded=self.vision is not None)
        self.configure_attention(kv_bits, flash_attention)

    def configure_attention(self, bits, flash):
        if bits not in KV_BITS or type(flash) is not bool:
            raise ValueError("Invalid attention format")
        config = (bits, flash, self.mtp is not None)
        if self.attention_config == config:
            return
        # Both changed quantization and changed reduction order can alter cached hidden states.
        self.prefix = PrefixCache()
        contexts = [w for _, kind, _, w in self.blocks if kind == "*"]
        if self.mtp is not None:
            contexts.append(self.mtp)
        for w in contexts:
            w["_kv_bits"] = 16 if w is self.mtp else bits
            w["_kv_pack"] = self.kernel.pack_kv if flash else None
            w["_flash"] = self.kernel.flash if flash else None
        self.attention_config = config
        self.stats.update(
            attention_backend="HIP FlashAttention" if flash else "PyTorch reference",
            kv_bits=bits,
            kv_format=FORMATS[bits],
            mtp_kv_format="BF16" if self.mtp is not None else "Off",
            mtp_kv_bits=16 if self.mtp is not None else None,
            kv_row_bytes=row_bytes(bits),
            kv_layers=len(contexts),
            kv_bytes_per_token=sum(row_bytes(w["_kv_bits"]) for w in contexts),
            prefix_bytes=0,
        )

    def plan_moe(self, x, w, layer, mtp=False):
        scores = F.linear(x.float(), w["gate.weight"]).sigmoid()
        ids = (scores + w["router_biases"]).topk(10, -1).indices
        probs = scores.gather(1, ids)
        probs = (3.16 * probs / probs.sum(-1, keepdim=True)).unsqueeze(-1)
        latent = project(x, w, "routed_expert_down_proj")
        key = (layer, mtp)
        capacity = self.cache.bank_sizes.get(key, self.cache.capacity)
        grouped = ids.numel() > min(120, len(self.cache.ring[0]))
        if not grouped and ids.numel() > capacity:
            grouped = len(set(ids.flatten().tolist())) > capacity
        if grouped:
            ready = group_plan(self.cache, layer, ids, mtp, latent, self.kernel)
        else:
            ready = self.cache.schedule(layer, ids, mtp)

        def run():
            if grouped:
                pairs = ready()
            else:
                bank, slots = ready()
                pairs = self.kernel(bank, slots, latent)
            out = (pairs * probs).sum(1)
            out = norm(out, w["routed_expert_norm.weight"])
            return project(out, w, "routed_expert_up_proj").float()

        return run

    def forward(self, embeddings, state, checkpoint=False):
        r = embeddings.float()[:, None, :].expand(-1, 3, -1)
        rollback = [{} for _ in range(len(embeddings) - 1)] if checkpoint else []
        for block, (i, kind, mode, w) in enumerate(self.blocks):
            if self.stats.get("phase") == "prefill":
                self.stats["block"] = block + 1
                self.stats["blocks"] = len(self.blocks)
            if mode == "E":
                shortcut = read_streams(r, w, "shortcut_moe_reader", "shortcut_moe_pre_norm")
                run = self.plan_moe(shortcut, w, i)
            x = read_streams(r, w, "attention_connection.reader", "attention_norm")
            if kind == "M":
                y, state[i], backup = gdp(x, w, state.get(i), checkpoint, self.kernel)
                if checkpoint:
                    for point, pair in zip(rollback, backup, strict=True):
                        point[i] = pair
            else:
                y, state[i] = mqa(x, w, state.get(i))
                if checkpoint:
                    for j, point in enumerate(rollback):
                        point[i] = trim_attention(state[i], len(rollback) - j)
            r = write_streams(r, w, "attention_connection", y)
            if mode in ("E", "-"):
                x = read_streams(r, w, "ffn_connection.reader", "ffn_norm")
                if mode == "E":
                    y = dense(x, w, "shared_experts") + run()
                else:
                    y = dense(x, w, "ffn.ffn")
                r = write_streams(r, w, "ffn_connection", y)
        return read_streams(r, self.w, "wide_residual_readout", "norm"), rollback

    def draft(self, embedding, hidden, prev):
        w = self.mtp
        e = norm(embedding, w["mtp_norm_e.weight"])
        h = norm(hidden, w["mtp_norm_h.weight"])
        x = project(torch.cat([e, h], 1), w, "mtp_linear")
        work = self.plan_moe(norm(x, w["shortcut_moe_pre_norm.weight"]), w, 0, True)
        a, kv = mqa(norm(x, w["attention_norm.weight"]), w, prev)
        r = x.float() + a
        return norm(
            r + dense(norm(r, w["ffn_norm.weight"]), w, "shared_experts") + work(), w["mtp_norm.weight"]
        ), kv

    def embed(self, ids):
        return F.embedding(
            torch.as_tensor(ids, dtype=torch.long, device="cuda"), self.w["tok_embeddings.weight"]
        )

    def logits(self, h):
        return project(h, self.w, "output").float()
