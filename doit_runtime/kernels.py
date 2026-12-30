"""Load the bundled HIP source via the same ROCm runtime as PyTorch."""

import ctypes as c
import ctypes.util
import os
from pathlib import Path
import sys
import torch

P, I, S = c.c_void_p, c.c_int, c.c_size_t


def check(rc, what):
    if rc:
        raise RuntimeError(f"{what} failed ({rc})")


def runtime_libraries():
    candidates = [Path(p) / "_rocm_sdk_core" for p in sys.path]
    candidates += [Path(torch.__file__).parent, Path(os.getenv("ROCM_PATH", "/opt/rocm"))]
    paths = [root / folder for root in candidates for folder in ("bin", "lib", "lib64")]

    def load(name, pattern):
        for folder in paths:
            for path in sorted(folder.glob(pattern)):
                if path.is_file():
                    return c.CDLL(str(path))
        if sys.platform.startswith("linux"):
            result = c.util.find_library(name)
            if result:
                return c.CDLL(result)
        raise RuntimeError(f"Could not find {name}. Install HIP RTC matching torch.version.hip.")

    if sys.platform == "win32":
        return load("amdhip64", "amdhip64_*.dll"), load("hiprtc", "hiprtc0*.dll")
    return load("amdhip64", "libamdhip64.so*"), load("hiprtc", "libhiprtc.so*")


def compile_hip(src, defines=()):
    props = torch.cuda.get_device_properties(0)
    arch = props.gcnArchName.split(":")[0]
    if not arch.startswith(("gfx11", "gfx12")):
        raise RuntimeError(f"Expected an RDNA wave32 device, found {arch}")
    hip, rtc = runtime_libraries()

    prog = P()
    check(
        rtc.hiprtcCreateProgram(c.byref(prog), src, b"mxfp4.hip", 0, None, None),
        "hiprtcCreateProgram",
    )
    gfx_gen = 11 if arch.startswith("gfx11") else 12
    try:
        args = [
            b"--gpu-architecture=" + arch.encode(),
            b"-O3",
            f"-DDT_GFX={gfx_gen}".encode(),
            *defines,
        ]
        status = rtc.hiprtcCompileProgram(prog, len(args), (c.c_char_p * len(args))(*args))
        n = S()
        if status:
            rtc.hiprtcGetProgramLogSize(prog, c.byref(n))
            msg = c.create_string_buffer(n.value + 1)
            rtc.hiprtcGetProgramLog(prog, msg)
            raise RuntimeError(msg.value.decode(errors="replace")[:1800])
        check(rtc.hiprtcGetCodeSize(prog, c.byref(n)), "hiprtcGetCodeSize")
        code = c.create_string_buffer(n.value)
        check(rtc.hiprtcGetCode(prog, code), "hiprtcGetCode")
    finally:
        rtc.hiprtcDestroyProgram(c.byref(prog))
    module = P()
    check(hip.hipModuleLoadData(c.byref(module), code), "hipModuleLoadData")
    hip.hipModuleLaunchKernel.argtypes = [P] + [c.c_uint] * 7 + [P, P, P]
    return hip, module


class Wave32:
    def __init__(self, bits=None, version=1, escapes=b"", layout=None):
        # The worker selects its DT profile before constructing the kernels.
        # W1 and W2 row counts are the two output widths in the packed record.
        from doit_dt.format import COMPONENTS, FLASH, STRIDE, record_bytes, palettes, pq_books, pq_layout
        from doit_dt import _quant_bits

        bits = _quant_bits if bits is None else bits
        self.layout = pq_layout(bits, layout) if bits and version == 2 else ()
        self._main_stride = record_bytes(bits, version, self.layout or None)
        self.escapes = None
        if version == 2:
            if not bits or not len(escapes):
                raise ValueError("Missing compact scale stream")
            self.escapes = torch.frombuffer(escapes, dtype=torch.uint8).cuda()

        self._hidden = COMPONENTS[0][1][0]
        self._latent = COMPONENTS[2][1][0]
        self._stride = STRIDE
        self._gdp_heads = 40 if FLASH else 24
        self.last_hidden = None
        self._mqa_heads = 32 if FLASH else 16
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        self._gfx_gen = 11 if arch.startswith("gfx11") else 12
        self._prefill_meta_ring = None

        expert_src = b"\n".join(
            Path(__file__).with_name(name).read_bytes() for name in ("mxfp4.hip", "prefill.hip")
        )
        src = expert_src + b"\n" + Path(__file__).with_name("flash.hip").read_bytes()
        defines = [
            f"-DDT_HIDDEN={self._hidden}".encode(),
            f"-DDT_LATENT={self._latent}".encode(),
            f"-DDT_STRIDE={self._stride}".encode(),
            f"-DDT_PACKED_W={COMPONENTS[1][2]}".encode(),
            f"-DDT_HALF={COMPONENTS[2][2]}".encode(),
            f"-DDT_GDP_HEADS={self._gdp_heads}".encode(),
            f"-DDT_MQA_HEADS={self._mqa_heads}".encode(),
        ]
        hip, self.module = compile_hip(src, defines)
        self.hip = hip
        self.fn = P()
        check(
            hip.hipModuleGetFunction(c.byref(self.fn), self.module, b"expert_linear"),
            "hipModuleGetFunction",
        )
        self.gdp_fn = P()
        self.conv_fn = P()
        self.dense_act_fn = P()
        self.read_streams_fn = P()
        self.rms_norm_f32_fn = P()
        self.rms_norm_bf16_fn = P()
        self.write_streams_fn = P()
        self.gdp_prep_fn = P()
        self.gdp_gate_norm_fn = P()
        self.indexer_reduce_fn = P()
        self.pack_routes_fn = P()
        self.moe_reduce_norm_fn = P()
        self.quant_draft_head_fn = P()
        self.draft_head_s1_fn = P()
        self.draft_head_s2_fn = P()
        for fn, name in (
            (self.dense_act_fn, b"dense_act"),
            (self.conv_fn, b"causal_four_silu"),
            (self.read_streams_fn, b"read_streams_norm"),
            (self.rms_norm_f32_fn, b"rms_norm_f32"),
            (self.rms_norm_bf16_fn, b"rms_norm_bf16"),
            (self.write_streams_fn, b"write_streams_bf16"),
            (self.gdp_prep_fn, b"gdp_prep"),
            (self.gdp_gate_norm_fn, b"gdp_gate_norm"),
            (self.indexer_reduce_fn, b"indexer_reduce"),
            (self.pack_routes_fn, b"pack_routes_gpu"),
            (self.moe_reduce_norm_fn, b"moe_reduce_norm"),
            (self.quant_draft_head_fn, b"quantize_int4_g64"),
            (self.draft_head_s1_fn, b"draft_int4_u4_stage1"),
            (self.draft_head_s2_fn, b"draft_rerank_bf16"),
        ):
            check(hip.hipModuleGetFunction(c.byref(fn), self.module, name), name.decode())
        g32_w1, g32_w2 = P(), P()
        check(hip.hipModuleGetFunction(c.byref(g32_w1), self.module, b"expert_g32_w1"), "expert_g32_w1")
        check(hip.hipModuleGetFunction(c.byref(g32_w2), self.module, b"expert_g32_w2"), "expert_g32_w2")
        self._w1_lanes = 32 if (self._latent // 32) % 32 == 0 else (16 if (self._latent // 32) % 16 == 0 else 8)
        self._w1_rows_per_block = 256 // self._w1_lanes
        self.decode_fns = {STRIDE: (g32_w1, g32_w2)}
        self.prefill_fns = {STRIDE: self._prefill_functions(self.module)}
        self.prefill_wmma_fns = {}
        if self._gfx_gen == 11 and self._hidden % 128 == 0 and self._latent % 128 == 0:
            self.prefill_wmma_fns[STRIDE] = self._prefill_wmma_functions(self.module)
        # Reusable decode scratch tensors (M <= 4, N <= 64) to avoid per-layer allocations.
        self._dec_hid = torch.empty((64, self._hidden), device="cuda", dtype=torch.float32)
        self._dec_pairs = torch.empty((64, self._latent), device="cuda", dtype=torch.float32)
        self._dec_spans = torch.empty((64, 3), device="cuda", dtype=torch.int32)
        self._dec_src = torch.empty(64, device="cuda", dtype=torch.int32)
        self._dec_dst = torch.empty(64, device="cuda", dtype=torch.int32)
        self._gdp_q = torch.empty((4, self._gdp_heads, 128), device="cuda", dtype=torch.float32)
        self._gdp_k = torch.empty((4, self._gdp_heads, 3, 128), device="cuda", dtype=torch.float32)
        self._gdp_v = torch.empty((4, self._gdp_heads, 3, 64), device="cuda", dtype=torch.float32)
        self._gdp_beta = torch.empty((4, self._gdp_heads, 3), device="cuda", dtype=torch.float32)
        self._gdp_decay = torch.empty((4, self._gdp_heads), device="cuda", dtype=torch.float32)
        self._gdp_batch = torch.empty((4, self._gdp_heads, 64), device="cuda", dtype=torch.float32)
        self.pack_fn = P()
        check(hip.hipModuleGetFunction(c.byref(self.pack_fn), self.module, b"pack_fp_kv"), "pack_fp_kv")
        self.flash_fns = {}
        self.flash_wmma_fns = {}
        self.flash_splitk_fns = {}
        self.flash_splitk_merge_fn = None
        for kv_bits in (16, 8, 4):
            fn = P()
            check(
                hip.hipModuleGetFunction(c.byref(fn), self.module, f"flash_{kv_bits}".encode()), "flash"
            )
            self.flash_fns[kv_bits] = fn
        if self._gfx_gen == 11 and self._mqa_heads % 16 == 0:
            for kv_bits in (16, 8, 4):
                wfn, sfn = P(), P()
                check(
                    hip.hipModuleGetFunction(c.byref(wfn), self.module, f"flash_wmma_{kv_bits}".encode()),
                    "flash_wmma",
                )
                check(
                    hip.hipModuleGetFunction(c.byref(sfn), self.module, f"flash_splitk_{kv_bits}".encode()),
                    "flash_splitk",
                )
                self.flash_wmma_fns[kv_bits] = wfn
                self.flash_splitk_fns[kv_bits] = sfn
            self.flash_splitk_merge_fn = P()
            check(
                hip.hipModuleGetFunction(c.byref(self.flash_splitk_merge_fn), self.module, b"flash_splitk_merge"),
                "flash_splitk_merge",
            )
            self._flash_pa = torch.empty(32 * 16 * 256, device="cuda", dtype=torch.float32)
            self._flash_pm = torch.empty(32 * 16 * 2, device="cuda", dtype=torch.float32)
        self.packed_fns = {}
        for name, pack in (
            (b"expert_four", 4), (b"expert_eight", 8), (b"expert_sixteen", 16),
        ):
            fn = P()
            check(hip.hipModuleGetFunction(c.byref(fn), self.module, name), name.decode())
            self.packed_fns[pack] = fn
        self.four_fn = self.packed_fns[4]
        check(hip.hipModuleGetFunction(c.byref(self.gdp_fn), self.module, b"gdp_batch"), "gdp_batch")
        self.expert_fns = {STRIDE: (self.fn, dict(self.packed_fns))}
        self.dynamic_layouts = False
        self.current_layout = None
        self.layouts_by_layer = {}
        if bits:
            extra = [f"-DDT_BITS={bits}".encode(), f"-DDT_ESCAPES={len(escapes)}".encode()]
            if version == 2:
                books = pq_books()
                per_layer = isinstance(self.layout[0], (list, tuple))
                self.dynamic_layouts = per_layer
                if per_layer:
                    from doit_dt.format import LAYERS
                    b1s = sorted({p[0] for p in self.layout})
                    b2s = sorted({p[1] for p in self.layout})
                    offsets = {}
                    cursor = 0
                    values_list = []
                    for proj, bs in enumerate((b1s, b2s)):
                        for b in bs:
                            offsets[(proj, b)] = cursor
                            rows = books[str(proj)][str(b)]
                            values_list += [f"{v:.10e}f" for row in rows for v in row]
                            cursor += len(rows) * 4
                    values = ",".join(values_list)
                    for l, p in zip(LAYERS, self.layout):
                        self.layouts_by_layer[l] = (p[0], p[1], offsets[(0, p[0])], offsets[(1, p[1])])
                    self.current_layout = self.layouts_by_layer[LAYERS[0]]
                    extra += [b"-DDT_PQ=1", b"-DDT_DYNAMIC=1", b"-DDT_B1=0", b"-DDT_B2=0", b"-DDT_BOOK2=0"]
                else:
                    b1, b2 = self.layout
                    values = ",".join(
                        f"{v:.10e}f"
                        for proj, b in enumerate(self.layout)
                        for row in books[str(proj)][str(b)]
                        for v in row
                    )
                    extra += [b"-DDT_PQ=1", f"-DDT_B1={b1}".encode(), f"-DDT_B2={b2}".encode(), f"-DDT_BOOK2={(1 << b1) * 4}".encode()]
            else:
                values = ",".join(f"{v:.6f}f" for row in palettes(bits) for v in row)
            book = ("__device__ __constant__ __align__(16) float dt_book[] = {" + values + "};\n").encode()
            _, self.quant_module = compile_hip(
                book + expert_src, [*defines, *extra]
            )
            linear_fn = P()
            check(
                hip.hipModuleGetFunction(c.byref(linear_fn), self.quant_module, b"expert_linear"),
                "quantized expert",
            )
            packed = {}
            for name, pack in (
                (b"expert_four", 4), (b"expert_eight", 8), (b"expert_sixteen", 16),
            ):
                fn = P()
                check(
                    hip.hipModuleGetFunction(c.byref(fn), self.quant_module, name),
                    "quantized expert",
                )
                packed[pack] = fn
            self.expert_fns[self._main_stride] = (linear_fn, packed)
            if version == 2 and not self.dynamic_layouts and self.layout[0] <= 8 and self.layout[1] <= 8:
                qw1, qw2 = P(), P()
                check(hip.hipModuleGetFunction(c.byref(qw1), self.quant_module, b"expert_g32_w1"), "q g32 w1")
                check(hip.hipModuleGetFunction(c.byref(qw2), self.quant_module, b"expert_g32_w2"), "q g32 w2")
                self.decode_fns[self._main_stride] = (qw1, qw2)
                self.prefill_fns[self._main_stride] = self._prefill_functions(self.quant_module)
                if self._gfx_gen == 11 and self._hidden % 128 == 0 and self._latent % 128 == 0:
                    self.prefill_wmma_fns[self._main_stride] = self._prefill_wmma_functions(self.quant_module)

    def _prefill_functions(self, module):
        first, second = P(), P()
        for fn, name in ((first, b"prefill_w1"), (second, b"prefill_w2")):
            check(self.hip.hipModuleGetFunction(c.byref(fn), module, name), name.decode())
        return first, second

    def _prefill_wmma_functions(self, module):
        first, second = P(), P()
        for fn, name in ((first, b"prefill_wmma_w1"), (second, b"prefill_wmma_w2")):
            check(self.hip.hipModuleGetFunction(c.byref(fn), module, name), name.decode())
        return first, second

    def prefill_part(self, bank, spans, positions, latent, result, *, wmma=False):
        """Compute a disjoint subset of the prompt routes directly into result."""
        n = positions.numel()
        if (
            not 0 < len(spans) <= n <= len(result) < 65536
            or spans.shape != (len(spans), 3)
            or spans.dtype != torch.int32 or positions.dtype != torch.int32
            or result.shape != (10 * len(latent), self._latent)
            or latent.shape != (len(latent), self._latent)
            or latent.dtype != torch.bfloat16 or result.dtype != torch.float32
            or bank.dtype != torch.uint8 or bank.ndim != 2
            or latent.data_ptr() % 16 or bank.data_ptr() % 16
            or not all(t.is_cuda and t.is_contiguous() and t.device == latent.device
                       for t in (bank, spans, positions, latent, result))
        ):
            raise ValueError("Invalid grouped prefill inputs")
        if wmma:
            first, second = self.prefill_wmma_fns[bank.shape[1]]
            hidden = torch.empty((n, self._hidden), device=latent.device, dtype=torch.bfloat16)
            row_div = 128
        else:
            first, second = self.prefill_fns[bank.shape[1]]
            hidden = torch.empty((n, self._hidden), device=latent.device, dtype=torch.float32)
            row_div = 32
        stream = P(torch.cuda.current_stream().cuda_stream)
        escapes = P(self.escapes.data_ptr() if self.escapes is not None else 0)
        for fn, src, dst in ((first, latent, hidden), (second, hidden, result)):
            params = [P(t.data_ptr()) for t in (bank, spans, src, dst)] + [escapes, P(positions.data_ptr())]
            ptrs = (P * len(params))(*(c.addressof(p) for p in params))
            check(
                self.hip.hipModuleLaunchKernel(
                    fn, dst.shape[1] // row_div, len(spans), 1, 256, 1, 1, 0, stream, ptrs, None,
                ),
                "prefill_part",
            )

    def pack_kv(self, k, v, bits):
        from .kv import width

        if bits == 16:
            return k, v
        if (
            k.ndim != 2
            or not len(k)
            or k.shape[1] != 256
            or k.shape != v.shape
            or k.stride() != v.stride()
            or k.stride(1) != 1
            or not k.is_cuda
            or k.device != v.device
            or k.dtype != torch.bfloat16
            or v.dtype != k.dtype
        ):
            raise ValueError("Unsupported KV packing layout")
        buf = torch.empty((len(k), 2, width(bits)), device=k.device, dtype=torch.uint8)
        params = [P(t.data_ptr()) for t in (k, v, buf)] + [I(k.stride(0)), I(bits)]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.pack_fn,
                len(k),
                2,
                1,
                256,
                1,
                1,
                0,
                P(torch.cuda.current_stream().cuda_stream),
                ptrs,
                None,
            ),
            "pack_fp_kv",
        )
        return buf[:, 0], buf[:, 1]

    def flash(self, q, k, v, bits, ids=None, gathered=False):
        from .kv import width

        q = q.float().contiguous()
        n = len(q)
        if (
            not n
            or q.shape != (n, self._mqa_heads, 256)
            or k.shape != v.shape
            or k.ndim != 2
            or k.shape[-1] != width(bits)
            or k.stride() != v.stride()
            or k.stride(-1) != 1
            or k.dtype != v.dtype
            or k.dtype != (torch.bfloat16 if bits == 16 else torch.uint8)
            or not q.is_cuda
            or q.device != k.device
            or q.device != v.device
        ):
            raise ValueError("Unexpected FlashAttention buffer layout")
        mode = 0
        columns = len(k)
        if ids is not None:
            if ids.ndim != 2 or ids.shape[0] != n or ids.device != q.device:
                raise ValueError("Invalid DSA indices")
            ids = ids.int().contiguous()
            columns = ids.shape[1]
            mode = 2 if gathered else 1
            if gathered and len(k) != n * columns:
                raise ValueError("Bad gathered KV size")
        elif columns < n:
            raise ValueError("Not enough causal keys")
        out = torch.empty_like(q)
        step_bytes = k.stride(0) * k.element_size()
        ids_ptr = P(ids.data_ptr() if ids is not None else 0)
        stream = P(torch.cuda.current_stream().cuda_stream)
        if bits in self.flash_wmma_fns and columns >= 64:
            bpq = self._mqa_heads // 16
            if n * bpq <= 16:
                if columns >= 128:
                    nsplits = min(16, 32 // (n * bpq), columns // 64)
                    if nsplits >= 2:
                        p1 = [
                            P(q.data_ptr()), P(k.data_ptr()), P(v.data_ptr()), ids_ptr,
                            P(self._flash_pa.data_ptr()), P(self._flash_pm.data_ptr()),
                            I(n), I(columns), I(step_bytes), I(mode), I(nsplits),
                        ]
                        pt1 = (P * len(p1))(*(c.addressof(p) for p in p1))
                        check(
                            self.hip.hipModuleLaunchKernel(
                                self.flash_splitk_fns[bits],
                                n * bpq, nsplits, 1, 256, 1, 1, 0, stream, pt1, None,
                            ),
                            "flash_splitk",
                        )
                        p2 = [
                            P(self._flash_pa.data_ptr()), P(self._flash_pm.data_ptr()),
                            P(out.data_ptr()), I(nsplits),
                        ]
                        pt2 = (P * len(p2))(*(c.addressof(p) for p in p2))
                        check(
                            self.hip.hipModuleLaunchKernel(
                                self.flash_splitk_merge_fn,
                                n * self._mqa_heads, 1, 1, 256, 1, 1, 0, stream, pt2, None,
                            ),
                            "flash_splitk_merge",
                        )
                        return out.flatten(1)
            else:
                params = [
                    P(q.data_ptr()), P(k.data_ptr()), P(v.data_ptr()), ids_ptr,
                    P(out.data_ptr()), I(n), I(columns), I(step_bytes), I(mode),
                ]
                ptrs = (P * len(params))(*(c.addressof(p) for p in params))
                check(
                    self.hip.hipModuleLaunchKernel(
                        self.flash_wmma_fns[bits],
                        n * bpq, 1, 1, 256, 1, 1, 0, stream, ptrs, None,
                    ),
                    "flash_wmma",
                )
                return out.flatten(1)
        params = [
            P(q.data_ptr()), P(k.data_ptr()), P(v.data_ptr()), ids_ptr,
            P(out.data_ptr()), I(n), I(columns), I(step_bytes), I(mode),
        ]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.flash_fns[bits],
                self._mqa_heads * n,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                ptrs,
                None,
            ),
            "flash_attention",
        )
        return out.flatten(1)

    def indexer_reduce(self, raw_bf16, weight, base_pos, first_end):
        if not raw_bf16.is_contiguous():
            raw_bf16 = raw_bf16.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        nq, h_idx, length = raw_bf16.shape
        out = torch.empty((nq, length), device=raw_bf16.device, dtype=torch.float32)
        params = [
            P(raw_bf16.data_ptr()), P(weight.data_ptr()), P(out.data_ptr()),
            I(nq), I(h_idx), I(length), I(base_pos), I(first_end),
        ]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.indexer_reduce_fn,
                (length + 255) // 256, nq, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "indexer_reduce",
        )
        return out

    def convolution(self, joined, coeff):
        length = len(joined) - 3
        dim = self._gdp_heads * 704
        if (
            not 1 <= length <= 65535
            or joined.shape != (length + 3, dim)
            or coeff.shape != (dim, 4)
            or joined.dtype != torch.bfloat16
            or coeff.dtype != torch.float32
            or not joined.is_cuda
            or joined.device != coeff.device
            or not joined.is_contiguous()
            or not coeff.is_contiguous()
            or dim % 256
        ):
            raise ValueError("Invalid four-tap GDP input")
        out = torch.empty((length, dim), device=joined.device, dtype=torch.float32)
        ptrs = [P(t.data_ptr()) for t in (joined, coeff, out)]
        params = (P * 3)(*(c.addressof(ptr) for ptr in ptrs))
        check(
            self.hip.hipModuleLaunchKernel(
                self.conv_fn,
                dim // 256,
                length,
                1,
                256,
                1,
                1,
                0,
                P(torch.cuda.current_stream().cuda_stream),
                params,
                None,
            ),
            "causal_four_silu",
        )
        return out

    def gdp(self, q, k, v, beta, decay, state, *, capture=False, out_buf=None):
        n = len(q)
        if not n or (capture and n > 4):
            raise ValueError("Invalid GDP step count")
        heads = self._gdp_heads
        if (
            q.shape != (n, heads, 128)
            or k.shape != (n, heads, 3, 128)
            or v.shape != (n, heads, 3, 64)
            or beta.shape != (n, heads, 3)
            or decay.shape != (n, heads)
            or state.shape != (heads, 128, 64)
            or not q.is_cuda
            or any(t.device != q.device for t in (k, v, beta, decay, state))
        ):
            raise ValueError("Unexpected GDP buffer layout")
        out = state.new_empty((n, *state.shape) if capture else state.shape, dtype=torch.float32)
        y = out_buf if out_buf is not None else q.new_empty((n, heads, 64), dtype=torch.float32)
        xs = [
            t if (t.dtype == torch.float32 and t.is_contiguous()) else t.float().contiguous()
            for t in (q, k, v, beta, decay, state)
        ] + [out, y]
        params = [P(t.data_ptr()) for t in xs] + [I(n), I(int(capture))]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.gdp_fn,
                heads * 2,  # Two blocks per head, 4 value channels per wave32.
                1,
                1,
                256,
                1,
                1,
                0,
                P(torch.cuda.current_stream().cuda_stream),
                ptrs,
                None,
            ),
            "gdp_batch",
        )
        return y, out

    def read_streams_norm(self, r, coeff, weight):
        m, _, d = r.shape
        out = torch.empty((m, d), device=r.device, dtype=torch.bfloat16)
        params = [
            P(r.data_ptr()), P(coeff.data_ptr()), P(weight.data_ptr()), P(out.data_ptr()),
            I(d), I(r.stride(0)), I(r.stride(1)),
        ]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.read_streams_fn, m, 1, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "read_streams_norm",
        )
        return out

    def rms_norm(self, x, weight):
        m, d = x.shape
        fn = self.rms_norm_bf16_fn if x.dtype == torch.bfloat16 else self.rms_norm_f32_fn
        if x.dtype not in (torch.bfloat16, torch.float32) or not x.is_contiguous():
            x = x.float().contiguous()
            fn = self.rms_norm_f32_fn
        out = torch.empty((m, d), device=x.device, dtype=torch.bfloat16)
        params = [P(x.data_ptr()), P(weight.data_ptr()), P(out.data_ptr()), I(d)]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                fn, m, 1, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "rms_norm",
        )
        return out

    def write_streams(self, r, retain, alpha, y1, y2=None):
        m, _, d = r.shape
        r_out = r if (r.stride(1) == d and r.is_contiguous()) else torch.empty(
            (m, 3, d), device=r.device, dtype=torch.float32
        )
        params = [
            P(r.data_ptr()), P(r_out.data_ptr()), P(retain.data_ptr()), P(alpha.data_ptr()),
            P(y1.data_ptr()), P(y2.data_ptr() if y2 is not None else 0),
            I(m), I(d), I(r.stride(0)), I(r.stride(1)),
        ]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.write_streams_fn, ((m * d + 3) // 4 + 255) // 256, 1, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "write_streams_bf16",
        )
        return r_out

    def gdp_prep(self, prior, qkv_all, bd_raw, conv_w, exp_a, dt_bias, clamp_decay=False, keep_joined=False):
        length = qkv_all.shape[0]
        heads = self._gdp_heads
        dim = heads * 704
        if length <= 4:
            q = self._gdp_q[:length]
            k = self._gdp_k[:length]
            v = self._gdp_v[:length]
            beta = self._gdp_beta[:length]
            decay = self._gdp_decay[:length]
        else:
            dev = qkv_all.device
            q = torch.empty((length, heads, 128), device=dev, dtype=torch.float32)
            k = torch.empty((length, heads, 3, 128), device=dev, dtype=torch.float32)
            v = torch.empty((length, heads, 3, 64), device=dev, dtype=torch.float32)
            beta = torch.empty((length, heads, 3), device=dev, dtype=torch.float32)
            decay = torch.empty((length, heads), device=dev, dtype=torch.float32)
        state_buf = torch.empty(
            (length + 3 if keep_joined else 3, dim), device=qkv_all.device, dtype=torch.bfloat16
        )
        t_tile = 8 if length > 4 else 1
        params = [
            P(prior.data_ptr() if prior is not None else 0),
            P(qkv_all.data_ptr()),
            P(bd_raw.data_ptr()),
            P(conv_w.data_ptr()),
            P(exp_a.data_ptr()),
            P(dt_bias.data_ptr()),
            P(q.data_ptr()), P(k.data_ptr()), P(v.data_ptr()),
            P(beta.data_ptr()), P(decay.data_ptr()),
            P(state_buf.data_ptr()),
            I(length), I(qkv_all.stride(0)), I(bd_raw.stride(0)),
            I(int(clamp_decay)), I(int(keep_joined)), I(t_tile),
        ]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.gdp_prep_fn, heads, (length + t_tile - 1) // t_tile, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "gdp_prep",
        )
        return q, k, v, beta, decay, state_buf

    def gdp_gate_norm(self, batch, qkv_all, gate_offset, o_norm_w):
        length = batch.shape[0]
        heads = self._gdp_heads
        out = torch.empty((length, heads * 64), device=batch.device, dtype=torch.bfloat16)
        params = [
            P(batch.data_ptr()), P(qkv_all.data_ptr()), P(o_norm_w.data_ptr()), P(out.data_ptr()),
            I(qkv_all.stride(0)), I(gate_offset),
        ]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.gdp_gate_norm_fn, heads, length, 1, 32, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "gdp_gate_norm",
        )
        return out

    def pack_routes(self, ids):
        n = ids.numel()
        if n > 64 or ids.dtype != torch.int64:
            raise ValueError("Unsupported direct route count")
        ids_flat = ids.reshape(-1)
        if not ids_flat.is_contiguous():
            ids_flat = ids_flat.contiguous()
        spans = self._dec_spans[:n]
        src = self._dec_src[:n]
        dst = self._dec_dst[:n]
        params = [P(ids_flat.data_ptr()), P(spans.data_ptr()), P(src.data_ptr()), P(dst.data_ptr()), I(n)]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.pack_routes_fn, 1, 1, 1, 64, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "pack_routes_gpu",
        )
        return spans, src, dst

    def moe_decode_part(self, bank, spans, src, dst, n_part, latent_bf16):
        fn1, fn2 = self.decode_fns[bank.shape[1]]
        hid = self._dec_hid[:n_part]
        pairs = self._dec_pairs
        stream = P(torch.cuda.current_stream().cuda_stream)
        esc_ptr = P(self.escapes.data_ptr() if self.escapes is not None else 0)
        n_spans = spans.shape[0]
        p1 = [
            P(bank.data_ptr()), P(spans.data_ptr()), P(src.data_ptr()), P(dst.data_ptr()),
            P(latent_bf16.data_ptr()), P(hid.data_ptr()), esc_ptr,
        ]
        pt1 = (P * 7)(*(c.addressof(p) for p in p1))
        check(
            self.hip.hipModuleLaunchKernel(
                fn1, self._hidden // self._w1_rows_per_block, n_spans, 1, 256, 1, 1, 0,
                stream, pt1, None,
            ),
            "expert_g32_w1",
        )
        p2 = [
            P(bank.data_ptr()), P(spans.data_ptr()), P(src.data_ptr()), P(dst.data_ptr()),
            P(hid.data_ptr()), P(pairs.data_ptr()), esc_ptr,
        ]
        pt2 = (P * 7)(*(c.addressof(p) for p in p2))
        check(
            self.hip.hipModuleLaunchKernel(
                fn2, self._latent // 8, n_spans, 1, 256, 1, 1, 0,
                stream, pt2, None,
            ),
            "expert_g32_w2",
        )

    def moe_reduce_norm(self, m, probs, norm_weight, pairs=None):
        src = self._dec_pairs if pairs is None else pairs
        if not probs.is_contiguous():
            probs = probs.contiguous()
        out = torch.empty((m, self._latent), device=probs.device, dtype=torch.bfloat16)
        p3 = [
            P(src.data_ptr()), P(probs.data_ptr()), P(norm_weight.data_ptr()),
            P(out.data_ptr()), I(self._latent),
        ]
        pt3 = (P * 5)(*(c.addressof(p) for p in p3))
        check(
            self.hip.hipModuleLaunchKernel(
                self.moe_reduce_norm_fn, m, 1, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), pt3, None,
            ),
            "moe_reduce_norm",
        )
        return out

    def moe_decode(self, bank, spans, src, dst, n_routes, latent_bf16, probs, norm_weight):
        self.moe_decode_part(bank, spans, src, dst, n_routes, latent_bf16)
        return self.moe_reduce_norm(latent_bf16.shape[0], probs, norm_weight)

    def set_layer(self, layer):
        if self.dynamic_layouts and layer in self.layouts_by_layer:
            self.current_layout = self.layouts_by_layer[layer]

    def dense_act(self, a):
        if (
            a.ndim != 2
            or a.dtype != torch.bfloat16
            or not a.is_cuda
            or not a.is_contiguous()
        ):
            raise ValueError("Invalid dense activation input")
        out = torch.empty_like(a)
        total = a.numel()
        params = [P(a.data_ptr()), P(out.data_ptr()), c.c_longlong(total)]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.dense_act_fn, ((total + 7) // 8 + 255) // 256, 1, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "dense_act",
        )
        return out

    def quantize_draft_head(self, w_bf16):
        vocab, k = w_bf16.shape
        if w_bf16.dtype != torch.bfloat16 or not w_bf16.is_cuda or not w_bf16.is_contiguous() or k % 64:
            raise ValueError("Incompatible output weight for INT4 draft head")
        q = torch.empty((vocab, k // 8), dtype=torch.uint32, device=w_bf16.device)
        sc = torch.empty((vocab, k // 64), dtype=torch.bfloat16, device=w_bf16.device)
        stream = P(torch.cuda.current_stream().cuda_stream)
        params = [P(w_bf16.data_ptr()), P(q.data_ptr()), P(sc.data_ptr()), I(vocab), I(k)]
        ptrs = (P * 5)(*(c.addressof(p) for p in params))
        total_groups = vocab * (k // 64)
        check(
            self.hip.hipModuleLaunchKernel(
                self.quant_draft_head_fn, (total_groups + 7) // 8, 1, 1, 256, 1, 1, 0,
                stream, ptrs, None,
            ),
            "quantize_int4_g64",
        )
        nblocks = (vocab + 31) // 32
        bvals = torch.empty(nblocks * 2, dtype=torch.float32, device=w_bf16.device)
        bids = torch.empty(nblocks * 2, dtype=torch.int32, device=w_bf16.device)
        out_id = torch.empty(1, dtype=torch.int32, device=w_bf16.device)
        return q, sc, bvals, bids, out_id, nblocks

    def draft_argmax(self, head, w_bf16, x_bf16, thinking=False):
        q, sc, bvals, bids, out_id, nblocks = head
        vocab, k = w_bf16.shape
        x = x_bf16.reshape(-1)
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            x = x.to(torch.bfloat16).contiguous()
        stream = P(torch.cuda.current_stream().cuda_stream)
        p1 = [
            P(q.data_ptr()), P(sc.data_ptr()), P(x.data_ptr()),
            P(bvals.data_ptr()), P(bids.data_ptr()),
            I(vocab), I(k), I(int(thinking)),
        ]
        pt1 = (P * 8)(*(c.addressof(p) for p in p1))
        check(
            self.hip.hipModuleLaunchKernel(
                self.draft_head_s1_fn, nblocks, 1, 1, 256, 1, 1, 0, stream, pt1, None,
            ),
            "draft_int4_u4_stage1",
        )
        p2 = [
            P(bvals.data_ptr()), P(bids.data_ptr()), I(nblocks * 2),
            P(w_bf16.data_ptr()), P(x.data_ptr()), I(k), I(int(thinking)), P(out_id.data_ptr()),
        ]
        pt2 = (P * 8)(*(c.addressof(p) for p in p2))
        check(
            self.hip.hipModuleLaunchKernel(
                self.draft_head_s2_fn, 1, 1, 1, 512, 1, 1, 0, stream, pt2, None,
            ),
            "draft_rerank_bf16",
        )
        return int(out_id.item())

    def __call__(self, bank, slots, x, grouped=False, packed_spans=False, pack_size=4):
        x = x.float().contiguous()
        count = len(x) if packed_spans else slots.numel()
        if packed_spans and (
            not grouped or slots.ndim != 2 or slots.shape[1] != 3 or not 0 < len(slots) <= count
        ):
            raise ValueError("Invalid prompt spans")
        if packed_spans and pack_size not in (4, 8, 16):
            raise ValueError("Unsupported route pack")
        if (
            x.shape != (count if grouped else count // 10, self._latent)
            or (not grouped and count % 10)
            or not 0 < count < 65536
            or bank.dtype != torch.uint8
            or bank.ndim != 2
            or bank.shape[1] not in self.expert_fns
            or slots.dtype != torch.int32
            or not all(t.is_cuda and t.is_contiguous() for t in (x, bank, slots))
        ):
            raise ValueError("Invalid expert kernel inputs")
        stream = P(torch.cuda.current_stream().cuda_stream)
        linear_fn, packed_fns = self.expert_fns[bank.shape[1]]
        for second, width in enumerate((self._hidden, self._latent)):
            y = torch.empty((count, width), device="cuda", dtype=torch.float32)
            mode = second if packed_spans else second + 2 * int(grouped)
            params = [P(t.data_ptr()) for t in (bank, slots, x, y)] + [
                I(mode), P(self.escapes.data_ptr() if self.escapes is not None else 0)
            ]
            if self.dynamic_layouts and bank.shape[1] == self._main_stride:
                b1, b2, off1, off2 = self.current_layout
                params += [I(b1), I(b2), I(off1), I(off2)]
            ptrs = (P * len(params))(*(c.addressof(p) for p in params))
            check(
                self.hip.hipModuleLaunchKernel(
                    packed_fns[pack_size] if packed_spans else linear_fn,
                    width // 8,
                    len(slots) if packed_spans else count,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    ptrs,
                    None,
                ),
                "expert_linear",
            )
            if second == 0:
                self.last_hidden = y
            x = y
        return y if grouped else y.view(-1, 10, self._latent)
