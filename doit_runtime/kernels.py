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
    try:
        args = [
            b"--gpu-architecture=" + arch.encode(),
            b"-O3",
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
        from doit_dt.format import COMPONENTS, FLASH, STRIDE, record_bytes, palettes, pq_books, pq_layout, SCALE_ESCAPES
        from doit_dt import _quant_bits

        bits = _quant_bits if bits is None else bits
        self.layout = pq_layout(bits, layout) if bits and version == 2 else ()
        self._main_stride = record_bytes(bits, version, self.layout or None)
        self.escapes = None
        if version == 2:
            if not bits or len(escapes) != SCALE_ESCAPES:
                raise ValueError("Missing compact scale stream")
            self.escapes = torch.frombuffer(escapes, dtype=torch.uint8).cuda()

        self._hidden = COMPONENTS[0][1][0]
        self._latent = COMPONENTS[2][1][0]
        self._stride = STRIDE
        self._gdp_heads = 40 if FLASH else 24
        self.last_hidden = None
        self._mqa_heads = 32 if FLASH else 16

        src = b"\n".join(
            Path(__file__).with_name(name).read_bytes() for name in ("mxfp4.hip", "flash.hip")
        )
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
        check(
            hip.hipModuleGetFunction(c.byref(self.dense_act_fn), self.module, b"dense_act"),
            "dense_act",
        )
        check(
            hip.hipModuleGetFunction(c.byref(self.conv_fn), self.module, b"causal_four_silu"),
            "causal_four_silu",
        )
        self.pack_fn = P()
        check(hip.hipModuleGetFunction(c.byref(self.pack_fn), self.module, b"pack_fp_kv"), "pack_fp_kv")
        self.flash_fns = {}
        for kv_bits in (16, 8, 4):
            fn = P()
            check(
                hip.hipModuleGetFunction(c.byref(fn), self.module, f"flash_{kv_bits}".encode()), "flash"
            )
            self.flash_fns[kv_bits] = fn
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
            extra = [f"-DDT_BITS={bits}".encode(), f"-DDT_ESCAPES={SCALE_ESCAPES}".encode()]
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
            book = ("__device__ __constant__ float dt_book[] = {" + values + "};\n").encode()
            _, self.quant_module = compile_hip(
                book + Path(__file__).with_name("mxfp4.hip").read_bytes(), [*defines, *extra]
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
        params = [P(t.data_ptr()) for t in (q, k, v)] + [
            P(ids.data_ptr() if ids is not None else 0),
            P(out.data_ptr()),
            I(n),
            I(columns),
            I(k.stride(0) * k.element_size()),
            I(mode),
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
                P(torch.cuda.current_stream().cuda_stream),
                ptrs,
                None,
            ),
            "flash_attention",
        )
        return out.flatten(1)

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

    def gdp(self, q, k, v, beta, decay, state, *, capture=False):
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
        y = q.new_empty((n, heads, 64), dtype=torch.float32)
        xs = [t.float().contiguous() for t in (q, k, v, beta, decay, state)] + [out, y]
        params = [P(t.data_ptr()) for t in xs] + [I(n), I(int(capture))]
        ptrs = (P * len(params))(*(c.addressof(p) for p in params))
        check(
            self.hip.hipModuleLaunchKernel(
                self.gdp_fn,
                heads * 64 // 8,  # Eight wave32 value channels per block.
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
                self.dense_act_fn, (total + 255) // 256, 1, 1, 256, 1, 1, 0,
                P(torch.cuda.current_stream().cuda_stream), ptrs, None,
            ),
            "dense_act",
        )
        return out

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
