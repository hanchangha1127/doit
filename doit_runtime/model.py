"""Single-session Mistral 5 decoder. BF16 projections, FP32 state, packed experts."""

import json
import math
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from doit_dt.reader import Part
from doit_dt.format import FLASH, BASE
import numpy as np
from .cache import ExpertCache
from .prefix import PrefixCache
from .loading import Ahead
from .prefill import group_plan
from .context import CONTEXTS, attend, trim_attention
from .kernels import Wave32
from .kv import KV_BITS, row_bytes, FORMATS

BF = torch.bfloat16
MAX_SEQ = max(CONTEXTS)
GDP_HEADS = 40 if FLASH else 24
MQA_HEADS = 32 if FLASH else 16


def norm(x, weight, eps=1e-5):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight).to(BF)


def project(x, w, key):
    return F.linear(x.to(BF), w[key + ".weight"])


def dense(x, w, key, kernel=None):
    a = project(x, w, key + ".w1")
    if kernel is not None and len(x) > 4:
        b = kernel.dense_act(a)
    else:
        af = a.float()
        b = (16 * torch.tanh(af / 16).relu()).square().to(BF)
    return project(b, w, key + ".w2").float()


def read_streams(r, w, key, normkey):
    coeff = w[key + ".coeff"]
    return norm((r * coeff[None, :, None]).sum(1), w[normkey + ".weight"])


def write_streams(r, w, key, x):
    alpha = w[key + ".writer.alpha"]
    retain = w[key + ".writer.retain"]
    return r * retain[None, :, None] + x[:, None, :] * alpha[None, :, None]


def mqa(x, w, prev):
    q, k, v = F.linear(x, w["_qkv"]).split((MQA_HEADS * 256, 256, 256), -1)
    q = q.reshape(-1, MQA_HEADS, 256).float()
    out, record = attend(x, q, k, v, w, prev)
    return project(out, w, "attention.wo").float(), record


def gdp(x, w, prev, checkpoint, kernel=None, cut=None):
    length = len(x)
    heads = GDP_HEADS
    projections, gate = F.linear(x, w["_qkv"]).split((heads * 704, heads * 64), -1)
    prior = prev[0] if prev else projections.new_zeros((3, projections.shape[1]))
    joined = torch.cat((prior, projections))
    if kernel is not None and length >= 128:
        mixed = kernel.convolution(joined, w["_conv"])
    else:
        conv = joined.float().unfold(0, 4, 1)
        mixed = F.silu((conv * w["_conv"]).sum(-1))
    q, k, v = mixed.split([heads * 128, heads * 384, heads * 192], -1)
    q = F.normalize(q.view(length, heads, 128), dim=-1, eps=1e-6) / math.sqrt(128)
    k = F.normalize(k.view(length, heads, 3, 128), dim=-1, eps=1e-6)
    v = v.view(length, heads, 3, 64)
    beta, delta = F.linear(x, w["_beta_decay"]).float().split((heads * 3, heads), -1)
    beta = beta.reshape(length, heads, 3).sigmoid()
    decay = torch.exp(-w["_expA"] * F.softplus(delta + w["attention.decay.dt_bias"].float()))
    if FLASH:
        decay = decay.clamp_min(math.exp(-20.0))
    s = prev[1] if prev else q.new_zeros((heads, 128, 64))
    ys = []
    saved = []
    fused = kernel is not None
    if fused and cut is not None:
        # One exact turn-boundary snapshot without a second MoE pass or
        # materializing the recurrent state for every prompt position.
        a, first = kernel.gdp(q[:cut], k[:cut], v[:cut], beta[:cut], decay[:cut], s)
        b, s = kernel.gdp(q[cut:], k[cut:], v[cut:], beta[cut:], decay[cut:], first)
        batch = torch.cat((a, b))
        saved = [(joined[cut : cut + 3].clone(), first)]
    elif fused:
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
        if (checkpoint and t < length - 1) or t + 1 == cut:
            saved.append((joined[t + 1 : t + 4], s))
    y = (batch if fused else torch.stack(ys)) * F.silu(gate.float()).view(length, heads, 64)
    out = norm(y, w["attention.o_norm.weight"].view(heads, 64)).flatten(1)
    return (
        project(out, w, "attention.wo").float(),
        (joined[-3:].clone() if length > 4 else joined[-3:], s),
        saved,
    )


def load_tensors(part, region, callback=None):
    if FLASH and region == "text":
        with Ahead(part) as reader:
            return _read_tensors(part, region, callback, reader)
    return _read_tensors(part, region, callback, None)


def _read_tensors(part, region, callback, reader):
    weights = {}
    # The 2.75 GiB Flash input table is read by token ID. Keep the output projection on GPU.
    # Build the packed QKV destination directly to avoid a second copy at load time.
    fused = {}
    if FLASH:
        descs = part.meta["tensors"]
        for key, spec in descs.items():
            if spec["region"] != region or not key.endswith(".attention.wq.weight"):
                continue
            prefix = key.removesuffix("wq.weight")
            members = [
                prefix + n + ".weight"
                for n in ("wq", "wk", "wv", "wo_gate")
                if prefix + n + ".weight" in descs
            ]
            sizes = [descs[n]["shape"][0] for n in members]
            fused.update(
                {name: (prefix + "_packed", sizes, index) for index, name in enumerate(members)}
            )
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
        if FLASH and name == "tok_embeddings.weight":
            weights[name] = np.memmap(
                part.path, dtype=np.uint16, mode="r", offset=spec["offset"], shape=tuple(spec["shape"])
            )
            continue
        if name in fused:
            key, sizes, j = fused[name]
            if key not in weights:
                weights[key] = torch.empty((sum(sizes), spec["shape"][1]), dtype=dtype, device="cuda")
            dest = weights[key].narrow(0, sum(sizes[:j]), sizes[j])
        else:
            dest = torch.empty(spec["shape"], dtype=dtype, device="cuda")
        raw = dest.reshape(-1).view(torch.uint8)
        import hashlib

        if reader is not None and raw.numel() >= 1048576:
            checksum = reader.load(raw, spec["offset"])
        else:
            digest = hashlib.sha256()
            for start in range(0, raw.numel(), 32 << 20):
                dst = raw[start : start + (32 << 20)]
                block = bytearray(dst.numel())
                part.read_into(spec["offset"] + start, block)
                digest.update(block)
                dst.copy_(torch.frombuffer(block, dtype=torch.uint8))
            checksum = digest.hexdigest()
        if checksum != spec["sha256"]:
            raise IOError("Invalid tensor checksum " + name)
        if name not in fused:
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
    w["_qkv"] = (
        w.pop("attention._packed")
        if FLASH
        else torch.cat([w.pop("attention." + n + ".weight") for n in names])
    )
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


class Decoder:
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
        with Part(folder, "core") as part:
            self.core_digest = part.payload_hash.hex()
            with tempfile.TemporaryDirectory(prefix="doit-") as temp:
                path = Path(temp) / "tekken.json"
                path.write_bytes(part.get("tekken.json", "assets"))
                self.tokenizer = MistralTokenizer.from_file(path)
            cfg = json.loads(part.get("params.json", "assets"))
            self.pattern = cfg["hybrid_layer_pattern"]
            self.stats.update(model_arch=part.meta["architecture"], dt_profile=part.meta["profile"])
            if (
                part.meta["architecture"] != BASE["architecture"]
                or cfg["gdp"]["n_qk_heads"] != GDP_HEADS
            ):
                raise ValueError("Wrong model profile")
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
        try:
            part=self.cache.part
            self.kernel=Wave32(part.bits, part.version, part.scale_escapes(), getattr(part, "layout", ()) or None)
        except BaseException:
            self.cache.close()
            raise
        if expert_dir and Path(expert_dir).resolve() != self.folder.resolve():
            with Part(self.folder, "experts", self.cache.part.bits) as original:
                if self.cache.part.prefix != original.prefix:
                    self.cache.close()
                    raise ValueError("Expert file has a different index or payload hash")
        self.stats.update(
            load_pct=100,
            cache_slots=capacity,
            gpu_total=torch.cuda.mem_get_info()[1],
            dt_profile=self.cache.part.meta["profile"],
        )

    def options(self, mtp=True, vision=False, kv_bits=16, flash_attention=True, mtp_kv_bits=16):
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
        self.configure_attention(kv_bits, flash_attention, mtp_kv_bits)

    def configure_attention(self, bits, flash, mtp_bits=16):
        if (
            any(type(b) is not int or b not in KV_BITS for b in (bits, mtp_bits))
            or type(flash) is not bool
        ):
            raise ValueError("Invalid attention format")
        config = (bits, flash, mtp_bits if self.mtp is not None else None)
        if self.attention_config == config:
            return
        # Both changed quantization and changed reduction order can alter cached hidden states.
        self.prefix = PrefixCache()
        contexts = [w for _, kind, _, w in self.blocks if kind == "*"]
        if self.mtp is not None:
            contexts.append(self.mtp)
        for w in contexts:
            w["_kv_bits"] = mtp_bits if w is self.mtp else bits
            w["_kv_pack"] = self.kernel.pack_kv if flash else None
            w["_flash"] = self.kernel.flash if flash else None
        self.attention_config = config
        self.stats.update(
            attention_backend="HIP FlashAttention" if flash else "PyTorch reference",
            kv_bits=bits,
            kv_format=FORMATS[bits],
            mtp_kv_format=FORMATS[mtp_bits] if self.mtp is not None else "Off",
            mtp_kv_bits=mtp_bits if self.mtp is not None else None,
            kv_row_bytes=row_bytes(bits),
            mtp_kv_row_bytes=row_bytes(mtp_bits) if self.mtp is not None else 0,
            kv_layers=len(contexts),
            kv_bytes_per_token=sum(row_bytes(w["_kv_bits"]) for w in contexts),
            prefix_bytes=0,
        )

    def plan_moe(self, x, w, layer, mtp=False):
        logits = F.linear(x.float(), w["gate.weight"])
        scores = logits.sigmoid()
        ids = ((logits if FLASH else scores) + w["router_biases"]).topk(10, -1).indices
        probs = scores.gather(1, ids)
        probs = (3.16 * probs / probs.sum(-1, keepdim=True)).unsqueeze(-1)
        latent = project(x, w, "routed_expert_down_proj")
        if not mtp:
            self.kernel.set_layer(layer)
        key = (layer, mtp)
        capacity = self.cache.bank_sizes.get(key, self.cache.capacity)
        grouped = (FLASH and key not in self.cache.direct) or ids.numel() > min(
            120, len(self.cache.ring[0])
        )
        if FLASH and key in self.cache.direct and ids.numel() <= 512:
            grouped = False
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
                bank, slots, spans, dst, src, pack_size = ready()
                if spans is not None and getattr(self, "calibration", None) is None:
                    y = self.kernel(
                        bank,
                        spans,
                        latent.index_select(0, src),
                        grouped=True,
                        packed_spans=True,
                        pack_size=pack_size,
                    )
                    pairs = torch.empty(
                        (dst.numel(), latent.shape[-1]), dtype=torch.float32, device=latent.device
                    )
                    pairs.index_copy_(0, dst, y)
                    pairs = pairs.view(-1, 10, latent.shape[-1])
                else:
                    pairs = self.kernel(bank, slots, latent)
                if getattr(self, "calibration", None) is not None and not mtp:
                    self.calibration(layer, latent, ids, probs, self.kernel.last_hidden)
            out = (pairs * probs).sum(1)
            out = norm(out, w["routed_expert_norm.weight"])
            return project(out, w, "routed_expert_up_proj").float()

        return run

    def forward(self, embeddings, state, checkpoint=False, *, cut=None):
        if cut is not None and (checkpoint or not 0 < cut < len(embeddings)):
            raise ValueError("Invalid prefix snapshot position")
        r = embeddings.float()[:, None, :].expand(-1, 3, -1)
        rollback = [{} for _ in range(len(embeddings) - 1)] if checkpoint else ([{}] if cut else [])
        for block, (i, kind, mode, w) in enumerate(self.blocks):
            if self.stats.get("phase") == "prefill":
                self.stats["block"] = block + 1
                self.stats["blocks"] = len(self.blocks)
            if mode == "E":
                shortcut = read_streams(r, w, "shortcut_moe_reader", "shortcut_moe_pre_norm")
                run = self.plan_moe(shortcut, w, i)
            x = read_streams(r, w, "attention_connection.reader", "attention_norm")
            if kind == "M":
                y, state[i], backup = gdp(x, w, state.get(i), checkpoint, self.kernel, cut)
                if rollback:
                    for point, pair in zip(rollback, backup, strict=True):
                        point[i] = pair
            else:
                y, state[i] = mqa(x, w, state.get(i))
                if checkpoint:
                    for j, point in enumerate(rollback):
                        point[i] = trim_attention(state[i], len(rollback) - j)
                elif cut:
                    record = trim_attention(state[i], len(embeddings) - cut)
                    rollback[0][i] = tuple(t.clone() for t in record)
            r = write_streams(r, w, "attention_connection", y)
            if mode in ("E", "-"):
                x = read_streams(r, w, "ffn_connection.reader", "ffn_norm")
                if mode == "E":
                    y = dense(x, w, "shared_experts", self.kernel) + run()
                else:
                    y = dense(x, w, "ffn.ffn", self.kernel)
                r = write_streams(r, w, "ffn_connection", y)
        return read_streams(r, self.w, "wide_residual_readout", "norm"), rollback

    def draft(self, embedding, hidden, prev):
        w = self.mtp
        e = norm(embedding, w["mtp_norm_e.weight"])
        h = norm(hidden, w["mtp_norm_h.weight"])
        x = project(torch.cat([e, h], 1), w, "mtp_linear")
        work = None if FLASH else self.plan_moe(norm(x, w["shortcut_moe_pre_norm.weight"]), w, 0, True)
        a, kv = mqa(norm(x, w["attention_norm.weight"]), w, prev)
        r = x.float() + a
        ff = norm(r, w["ffn_norm.weight"])
        if work is None:
            work = self.plan_moe(ff, w, 0, True)
        return norm(r + dense(ff, w, "shared_experts", self.kernel) + work(), w["mtp_norm.weight"]), kv

    def embed(self, ids):
        if FLASH:
            rows = self.w["tok_embeddings.weight"][np.asarray(ids, dtype=np.int64)]
            return torch.from_numpy(rows).view(BF).to("cuda")
        return F.embedding(
            torch.as_tensor(ids, dtype=torch.long, device="cuda"), self.w["tok_embeddings.weight"]
        )

    def logits(self, h):
        return project(h, self.w, "output").float()


# Original name kept for the standalone Nano benchmark.
Nano = Decoder
