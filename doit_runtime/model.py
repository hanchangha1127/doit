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
from .prefix import LIVE_LIMIT, PrefixCache
from .loading import Ahead
from .prefill import group_plan
from .context import CONTEXTS, PAGE, attend, trim_attention
from .kernels import Wave32
from .kv import KV_BITS, row_bytes, FORMATS

BF = torch.bfloat16
MAX_SEQ = max(CONTEXTS)
GDP_HEADS = 40 if FLASH else 24
MQA_HEADS = 32 if FLASH else 16


def norm(x, weight, eps=1e-5, kernel=None):
    if kernel is not None and eps == 1e-5 and x.ndim == 2 and x.is_cuda and x.shape[1] >= 256:
        return kernel.rms_norm(x, weight)
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight).to(BF)


def project(x, w, key):
    return F.linear(x.to(BF), w[key + ".weight"])


def dense(x, w, key, kernel=None, as_bf16=False):
    a = project(x, w, key + ".w1")
    if kernel is not None:
        b = kernel.dense_act(a)
    else:
        af = a.float()
        b = (16 * torch.tanh(af / 16).relu()).square().to(BF)
    out = project(b, w, key + ".w2")
    return out if as_bf16 else out.float()


def read_streams(r, w, key, normkey, kernel=None):
    coeff = w[key + ".coeff"]
    if kernel is not None and r.is_cuda:
        return kernel.read_streams_norm(r, coeff, w[normkey + ".weight"])
    return norm((r * coeff[None, :, None]).sum(1), w[normkey + ".weight"])


def write_streams(r, w, key, x, kernel=None, add=None):
    alpha = w[key + ".writer.alpha"]
    retain = w[key + ".writer.retain"]
    if kernel is not None and r.is_cuda and x.dtype == BF and (add is None or add.dtype == BF):
        return kernel.write_streams(r, retain, alpha, x, add)
    if add is not None:
        x = x.float() + add.float()
    elif x.dtype != torch.float32:
        x = x.float()
    return r * retain[None, :, None] + x[:, None, :] * alpha[None, :, None]


def mqa(x, w, prev, qkv=None, as_bf16=False, *, last_only=False):
    if qkv is None:
        qkv = F.linear(x, w["_qkv"])
    q, k, v = qkv.split((MQA_HEADS * 256, 256, 256), -1)
    if last_only:
        q = q[-1:]
    q = q.reshape(-1, MQA_HEADS, 256).float()
    out, record = attend(x, q, k, v, w, prev)
    res = project(out, w, "attention.wo")
    return (res if as_bf16 else res.float()), record


def gdp(x, w, prev, checkpoint, kernel=None, cut=None, qkv=None, as_bf16=False):
    length = len(x)
    heads = GDP_HEADS
    if qkv is None:
        qkv = F.linear(x, w["_qkv"])
    if kernel is not None:
        if w.get("_qkv_fused_bd"):
            bd_raw = qkv[:, heads * 768 :]
        else:
            bd_raw = F.linear(x, w["_beta_decay"])
        prior = prev[0] if prev else None
        if prior is not None and not prior.is_contiguous():
            prior = prior.contiguous()
        keep_joined = bool(checkpoint or cut is not None)
        q, k, v, beta, decay, state_buf = kernel.gdp_prep(
            prior, qkv, bd_raw, w["_conv"], w["_expA"], w["_dt_bias"],
            clamp_decay=FLASH, keep_joined=keep_joined,
        )
        s = prev[1] if prev else q.new_zeros((heads, 128, 64))
        saved = []
        if cut is not None:
            a, first = kernel.gdp(q[:cut], k[:cut], v[:cut], beta[:cut], decay[:cut], s)
            b, s = kernel.gdp(q[cut:], k[cut:], v[cut:], beta[cut:], decay[cut:], first)
            batch = torch.cat((a, b))
            saved = [(state_buf[cut : cut + 3].clone(), first)]
        else:
            out_buf = kernel._gdp_batch[:length] if length <= 4 else None
            batch, s = kernel.gdp(q, k, v, beta, decay, s, capture=checkpoint, out_buf=out_buf)
            if checkpoint:
                saved = [(state_buf[j + 1 : j + 4], s[j]) for j in range(length - 1)]
                s = s[-1]
        out = kernel.gdp_gate_norm(batch, qkv, heads * 704, w["attention.o_norm.weight"])
        next_prior = (state_buf[-3:].clone() if length > 4 else state_buf[-3:]) if keep_joined else state_buf
        res = project(out, w, "attention.wo")
        return (res if as_bf16 else res.float()), (next_prior, s), saved
    projections, gate = qkv[:, : heads * 768].split((heads * 704, heads * 64), -1)
    prior = prev[0] if prev else projections.new_zeros((3, projections.shape[1]))
    joined = torch.cat((prior, projections))
    conv = joined.float().unfold(0, 4, 1)
    mixed = F.silu((conv * w["_conv"]).sum(-1))
    q, k, v = mixed.split([heads * 128, heads * 384, heads * 192], -1)
    q = F.normalize(q.view(length, heads, 128), dim=-1, eps=1e-6) / math.sqrt(128)
    k = F.normalize(k.view(length, heads, 3, 128), dim=-1, eps=1e-6)
    v = v.view(length, heads, 3, 64)
    beta_raw = qkv[:, heads * 768 :] if w.get("_qkv_fused_bd") else F.linear(x, w["_beta_decay"])
    beta, delta = beta_raw.float().split((heads * 3, heads), -1)
    beta = beta.reshape(length, heads, 3).sigmoid()
    decay = torch.exp(-w["_expA"] * F.softplus(delta + w["_dt_bias"]))
    if FLASH:
        decay = decay.clamp_min(math.exp(-20.0))
    s = prev[1] if prev else q.new_zeros((heads, 128, 64))
    ys = []
    saved = []
    for t in range(length):
        s = s * decay[t, :, None, None]
        for j in range(3):
            key = k[t, :, j]
            err = v[t, :, j] - (s * key[:, :, None]).sum(1)
            s = s + key[:, :, None] * (err * beta[t, :, j, None])[:, None, :]
        ys.append((s * q[t, :, :, None]).sum(1))
        if (checkpoint and t < length - 1) or t + 1 == cut:
            saved.append((joined[t + 1 : t + 4], s))
    y = torch.stack(ys) * F.silu(gate.float()).view(length, heads, 64)
    out = norm(y, w["attention.o_norm.weight"].view(heads, 64)).flatten(1)
    res = project(out, w, "attention.wo")
    return (
        res if as_bf16 else res.float(),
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
        w["_dt_bias"] = w["attention.decay.dt_bias"].float().contiguous()
        if FLASH:
            names.append("wo_gate")
            w["_beta_decay"] = torch.cat([w.pop("attention.w_" + n + ".weight") for n in ("beta", "decay")])
        else:
            names.extend(["wo_gate", "w_beta", "w_decay"])
            w["_qkv_fused_bd"] = True
    elif kind == "*":
        if "attention.indexer.k_norm.weight" in w:
            w["_idx_k_w"] = w["attention.indexer.k_norm.weight"].float().contiguous()
            w["_idx_k_b"] = w["attention.indexer.k_norm.bias"].float().contiguous()
        if "attention.indexer.q_input_norm.weight" in w:
            w["_idx_q_w"] = w["attention.indexer.q_input_norm.weight"].float().contiguous()
            w["_idx_q_b"] = w["attention.indexer.q_input_norm.bias"].float().contiguous()
    w["_qkv"] = (
        w.pop("attention._packed")
        if FLASH
        else torch.cat([w.pop("attention." + n + ".weight") for n in names])
    )
    if "gate.weight" in w:
        w["gate.weight"] = w["gate.weight"].float()
    for key in list(w):
        if key.endswith(".read_logit"):
            w[key.removesuffix(".read_logit") + ".coeff"] = w[key].float().sigmoid().contiguous()
        elif key.endswith(".writer.write_logit"):
            prefix = key.removesuffix("write_logit")
            w[prefix + "alpha"] = (2 * w[key].float().sigmoid()).contiguous()
            w[prefix + "retain"] = (1 - 0.1 * torch.sigmoid(
                -w[prefix + "discount.retention_logit"].float()
            )).contiguous()


class Decoder:
    def __init__(self, folder, stats, capacity=128, expert_dir=None):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.stats = stats
        self.folder = Path(folder)
        self.vision = None
        self.prefix = PrefixCache(max_bytes=LIVE_LIMIT)
        self.mtp = None
        self.draft_head = None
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
        else:
            self.draft_head = None
        if not mtp:
            self.mtp = None
            self.draft_head = None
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
        self.prefix = PrefixCache(max_bytes=LIVE_LIMIT)
        contexts = [w for _, kind, _, w in self.blocks if kind == "*"]
        if self.mtp is not None:
            contexts.append(self.mtp)
        for w in contexts:
            w["_kv_bits"] = mtp_bits if w is self.mtp else bits
            w["_kv_pack"] = self.kernel.pack_kv if flash else None
            w["_flash"] = self.kernel.flash if flash else None
            w["_indexer_reduce"] = getattr(self.kernel, "indexer_reduce", None) if flash else None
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
            prefix_budget_bytes=self.prefix.max_bytes,
        )

    def prefix_token_limit(self):
        """Size a reusable snapshot from this model's actual layers and active KV format."""
        recurrent = sum(kind == "M" for _, kind, _, _ in self.blocks)
        static = recurrent * GDP_HEADS * (3 * 704 * 2 + 128 * 64 * 4)
        per_token = 2 * self.w["norm.weight"].numel() + sum(
            row_bytes(w.get("_kv_bits", 16)) + 128 * 2
            for _, kind, _, w in self.blocks if kind == "*"
        )
        return min(PAGE, max(0, (self.prefix.max_bytes - static) // per_token))

    def plan_moe(self, x, w, layer, mtp=False, as_bf16=False):
        logits = F.linear(x.float(), w["gate.weight"])
        scores = logits.sigmoid()
        ids = ((logits if FLASH else scores) + w["router_biases"]).topk(10, -1).indices
        probs = scores.gather(1, ids)
        probs = (3.16 * probs / probs.sum(-1, keepdim=True))
        latent = project(x, w, "routed_expert_down_proj")
        if not mtp:
            self.kernel.set_layer(layer)
        key = (layer, mtp)
        stride = self.cache.stride(mtp)
        if (
            key in self.cache.direct
            and len(x) <= 4
            and stride in self.kernel.decode_fns
            and getattr(self, "calibration", None) is None
        ):
            self.cache.record_routes(mtp, ids.numel(), ids.numel(), 0, 0)
            spans, src, dst = self.kernel.pack_routes(ids)
            bank = self.cache.banks[key]
            probs_c = probs.contiguous()

            def run_direct():
                out = self.kernel.moe_decode(
                    bank, spans, src, dst, ids.numel(), latent, probs_c, w["routed_expert_norm.weight"]
                )
                res = project(out, w, "routed_expert_up_proj")
                return res if as_bf16 else res.float()

            return run_direct

        probs = probs.unsqueeze(-1)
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
            if (
                self.kernel is not None
                and pairs.is_cuda
                and pairs.is_contiguous()
                and pairs.dtype == torch.float32
            ):
                out = self.kernel.moe_reduce_norm(
                    len(latent), probs.squeeze(-1), w["routed_expert_norm.weight"], pairs=pairs
                )
            else:
                out = (pairs * probs).sum(1)
                out = norm(out, w["routed_expert_norm.weight"], kernel=self.kernel)
            res = project(out, w, "routed_expert_up_proj")
            return res if as_bf16 else res.float()

        return run

    def forward(self, embeddings, state, checkpoint=False, *, cut=None):
        if cut is not None and (checkpoint or not 0 < cut < len(embeddings)):
            raise ValueError("Invalid prefix snapshot position")
        r = embeddings.float()[:, None, :].expand(-1, 3, -1)
        rollback = [{} for _ in range(len(embeddings) - 1)] if checkpoint else ([{}] if cut else [])
        calibrating = getattr(self, "calibration", None) is not None
        fast_decode = len(embeddings) <= 4 and not calibrating and self.cache.main_stride in self.kernel.decode_fns
        for block, (i, kind, mode, w) in enumerate(self.blocks):
            if self.stats.get("phase") == "prefill":
                self.stats["block"] = block + 1
                self.stats["blocks"] = len(self.blocks)
            qkv = None
            if mode == "E":
                shortcut = read_streams(r, w, "shortcut_moe_reader", "shortcut_moe_pre_norm", self.kernel)
                key = (i, False)
                if (
                    fast_decode
                    and key not in self.cache.direct
                    and not FLASH
                    and self.cache.bank_sizes.get(key, self.cache.capacity) >= len(embeddings) * 10
                ):
                    # Overlap async route D2H + CPU cache schedule with probs/latent/attention QKV.
                    logits = F.linear(shortcut.float(), w["gate.weight"])
                    scores = logits.sigmoid()
                    ids = (scores + w["router_biases"]).topk(10, -1).indices
                    fetched = self.cache.fetch_ids_async(ids)
                    probs = scores.gather(1, ids)
                    probs = (3.16 * probs / probs.sum(-1, keepdim=True)).contiguous()
                    latent = project(shortcut, w, "routed_expert_down_proj")
                    x = read_streams(r, w, "attention_connection.reader", "attention_norm", self.kernel)
                    qkv = F.linear(x, w["_qkv"])
                    ready = self.cache.schedule_decode(i, fetched, False)
                    n_routes = ids.numel()

                    def run(ready=ready, latent=latent, probs=probs, w=w, i=i, n_routes=n_routes):
                        bank, spans, dst, src, _ = ready()
                        out = self.kernel.moe_decode(
                            bank, spans, src, dst, n_routes, latent, probs, w["routed_expert_norm.weight"]
                        )
                        res = project(out, w, "routed_expert_up_proj")
                        self.cache.mark_layer_done(i, False)
                        return res
                elif fast_decode and FLASH and key not in self.cache.direct:
                    # Overlap Flash async route D2H + SSD read submission with probs/latent/attention QKV.
                    from .flash_stream import stream_decode

                    logits = F.linear(shortcut.float(), w["gate.weight"])
                    scores = logits.sigmoid()
                    ids = (logits + w["router_biases"]).topk(10, -1).indices
                    fetched = self.cache.fetch_ids_async(ids)
                    probs = scores.gather(1, ids)
                    probs = (3.16 * probs / probs.sum(-1, keepdim=True)).contiguous()
                    latent = project(shortcut, w, "routed_expert_down_proj")
                    x = read_streams(r, w, "attention_connection.reader", "attention_norm", self.kernel)
                    qkv = F.linear(x, w["_qkv"])
                    stream_run = stream_decode(
                        self.cache, i, fetched, False, latent, probs, w["routed_expert_norm.weight"], self.kernel
                    )

                    def run(stream_run=stream_run, w=w):
                        out = stream_run()
                        return project(out, w, "routed_expert_up_proj")
                else:
                    run = self.plan_moe(shortcut, w, i, as_bf16=True)
                    x = read_streams(r, w, "attention_connection.reader", "attention_norm", self.kernel)
            else:
                x = read_streams(r, w, "attention_connection.reader", "attention_norm", self.kernel)
            if kind == "M":
                y, state[i], backup = gdp(x, w, state.get(i), checkpoint, self.kernel, cut, qkv=qkv, as_bf16=True)
                if rollback:
                    for point, pair in zip(rollback, backup, strict=True):
                        point[i] = pair
            else:
                y, state[i] = mqa(x, w, state.get(i), qkv=qkv, as_bf16=True)
                if checkpoint:
                    for j, point in enumerate(rollback):
                        point[i] = trim_attention(state[i], len(rollback) - j)
                elif cut:
                    # Dense rows are immutable. Paged rows are detached once, at
                    # snapshot admission, then both prefix lengths share storage.
                    rollback[0][i] = trim_attention(state[i], len(embeddings) - cut)
            r = write_streams(r, w, "attention_connection", y, self.kernel)
            if mode in ("E", "-"):
                x = read_streams(r, w, "ffn_connection.reader", "ffn_norm", self.kernel)
                if mode == "E":
                    y_shared = dense(x, w, "shared_experts", self.kernel, as_bf16=True)
                    y_moe = run()
                    r = write_streams(r, w, "ffn_connection", y_shared, self.kernel, add=y_moe)
                else:
                    y = dense(x, w, "ffn.ffn", self.kernel, as_bf16=True)
                    r = write_streams(r, w, "ffn_connection", y, self.kernel)
        return read_streams(r, self.w, "wide_residual_readout", "norm", self.kernel), rollback

    def _draft_input(self, embedding, hidden):
        w = self.mtp
        e = norm(embedding, w["mtp_norm_e.weight"], kernel=self.kernel)
        h = norm(hidden, w["mtp_norm_h.weight"], kernel=self.kernel)
        return project(torch.cat([e, h], 1), w, "mtp_linear")

    def draft_kv(self, embedding, hidden, prev):
        """Prime a single-block MTP head without projecting queries or running its FFNs."""
        w = self.mtp
        x = self._draft_input(embedding, hidden)
        x = norm(x, w["attention_norm.weight"], kernel=self.kernel)
        k, v = F.linear(x, w["_qkv"][-512:]).chunk(2, -1)
        return attend(x, None, k, v, w, prev)[1]

    def draft(self, embedding, hidden, prev, *, last_only=False):
        w = self.mtp
        x = self._draft_input(embedding, hidden)
        tail = x[-1:] if last_only else x
        work = None if FLASH else self.plan_moe(
            norm(tail, w["shortcut_moe_pre_norm.weight"], kernel=self.kernel), w, 0, True
        )
        a, kv = mqa(
            norm(x, w["attention_norm.weight"], kernel=self.kernel), w, prev, last_only=last_only
        )
        r = tail.float() + a
        ff = norm(r, w["ffn_norm.weight"], kernel=self.kernel)
        if work is None:
            work = self.plan_moe(ff, w, 0, True)
        return norm(
            r + dense(ff, w, "shared_experts", self.kernel) + work(),
            w["mtp_norm.weight"],
            kernel=self.kernel,
        ), kv

    def embed(self, ids):
        if FLASH:
            rows = self.w["tok_embeddings.weight"][np.asarray(ids, dtype=np.int64)]
            return torch.from_numpy(rows).view(BF).to("cuda")
        return F.embedding(
            torch.as_tensor(ids, dtype=torch.long, device="cuda"), self.w["tok_embeddings.weight"]
        )

    def logits(self, h):
        return project(h, self.w, "output").float()

    def build_draft_head(self):
        """Build compact INT4-g64 draft LM head (reranked with exact BF16) after expert preload."""
        if FLASH or self.mtp is None or self.vision is not None or self.draft_head is not None:
            return
        w_out = self.w.get("output.weight")
        if w_out is None or w_out.shape[1] % 64:
            return
        from .memory import headroom
        import psutil

        free, _ = headroom(self.stats)
        avail = psutil.virtual_memory().available
        if free < 2.2 * 1024**3 or avail < 4.2 * 1024**3:
            return
        try:
            self.draft_head = self.kernel.quantize_draft_head(w_out)
        except torch.cuda.OutOfMemoryError:
            self.draft_head = None
            torch.cuda.empty_cache()

    def draft_argmax(self, h, thinking=False):
        if self.draft_head is not None:
            return self.kernel.draft_argmax(self.draft_head, self.w["output.weight"], h, thinking)
        from .generate import sample

        return sample(self.logits(h)[0], 0, 1.0, 0.0, thinking)


# Original name kept for the standalone Nano benchmark.
Nano = Decoder
