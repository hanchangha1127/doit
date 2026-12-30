// One RDNA wave32 reduces one output row. Packed E2M1 low nibble comes first.
// Expert slots are copied directly from the DT file; no expanded weight buffer.
// Both projections use the same number of packed bytes and one scale per 32 values.
static_assert(DT_PACKED_W == DT_HIDDEN * DT_LATENT / 2 &&
              DT_HALF == DT_PACKED_W + DT_HIDDEN * DT_LATENT / 32 &&
              DT_STRIDE == 2 * DT_HALF, "Inconsistent DT expert layout");

__device__ __constant__ float decode4[16] = {
  0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f
};
// Each lane decodes eight weights into registers. Q indices and palette
// selectors are independent streams. Row widths are multiples of 32.
#ifndef DT_B1
#define DT_B1 0
#define DT_B2 0
#define DT_BOOK2 0
#endif
#if DT_DYNAMIC
#define DT_DYN_ARGS , int b1, int b2, int off1, int off2
#define DT_DYN_PASS , b1, b2, off1, off2
#else
#define DT_DYN_ARGS
#define DT_DYN_PASS , 0, 0, 0, 0
#endif

#if DT_BITS
constexpr int N = DT_HIDDEN * DT_LATENT;
constexpr int C = N * DT_BITS / 8, G = 2 << DT_BITS;
#if DT_PQ
constexpr int HALF1 = N/8 + DT_B1*N/32 + N*3/256;
constexpr int HALF2 = N/8 + DT_B2*N/32 + N*3/256;
constexpr int Q_HALF = HALF1;
#else
constexpr int Q_HALF = C + N / (2*G) + N / 32 + (DT_BITS==1 ? 3*N/64 : 0);
#endif
#else
constexpr int Q_HALF = DT_HALF;
#endif

__device__ __forceinline__ int read_scale(const unsigned char *rec, int idx, const unsigned char *escapes, int half) {
#if DT_PQ
    const unsigned char *sc = rec+half-N*3/256;
#elif DT_COMPACT
    const unsigned char *sc = rec+Q_HALF-N*3/256;
#else
    return rec[Q_HALF-DT_HIDDEN*DT_LATENT/32+idx];
#endif
#if DT_PQ || DT_COMPACT
    unsigned long long word=((const unsigned long long*)sc)[idx/32];
    unsigned shift=(idx%32)*2, code=(word>>shift)&3;
    if(code!=3) return 119+code;
    unsigned long long mask=word & (word>>1) & 0x5555555555555555ull;
    unsigned rank=__popcll(mask & ((1ull<<shift)-1));
    unsigned base=((const unsigned*)(sc+N/128))[idx/32];
    return base<DT_ESCAPES && rank<DT_ESCAPES-base ? escapes[base+rank] : 0;
#endif
}

__device__ __forceinline__ void load8(const unsigned char *rec, int unit, int e, int second, float *w, int b1, int b2, int off1, int off2) {
#if DT_PQ
#if DT_DYNAMIC
  const int b = second ? b2 : b1;
  const float *book = dt_book + (second ? off2 : off1);
#else
  const int b = second ? DT_B2 : DT_B1;
  const float *book = dt_book + (second ? DT_BOOK2 : 0);
#endif
  unsigned id0=0, id1=0;
  if (b) {
      const unsigned char *idx = rec + N/8;
      const unsigned bit = unit * (2*b);
      const unsigned word = *(const unsigned*)(idx + (bit >> 3));
      const unsigned val = word >> (bit & 7);
      const unsigned mask = (1u << b) - 1;
      id0 = val & mask;
      id1 = (val >> b) & mask;
  }
  const unsigned signs = rec[unit];
  #pragma unroll
  for (int t=0; t<4; ++t) {
      float m = book[4*id0+t];
      w[t] = (signs >> t) & 1 ? -m : m;
  }
  #pragma unroll
  for (int t=0; t<4; ++t) {
      float m = book[4*id1+t];
      w[t+4] = (signs >> (t+4)) & 1 ? -m : m;
  }
#elif DT_COMPACT && DT_BITS==1
  const unsigned signs=rec[unit];
  unsigned id=rec[N/8+unit];
  #if DT_VECTOR_BITS==9
  id |= ((rec[N/4+unit/8]>>(unit%8))&1)<<8;
  #elif DT_VECTOR_BITS==10
  id |= ((rec[N/4+unit/4]>>((unit%4)*2))&3)<<8;
  #endif
  unsigned cls=e<120 ? 0 : (e==120 ? 1 : 2);
  unsigned start=((cls<<DT_VECTOR_BITS)+id)*8;
  #pragma unroll
  for(int t=0;t<8;t++){
      float m=dt_book[start+t];
      w[t]=(signs>>t)&1 ? -m : m;
  }
#elif DT_BITS
  const unsigned char *p = rec + unit*DT_BITS;
  unsigned codes = 0;
  #pragma unroll
  for (int i=0; i<DT_BITS; ++i) codes |= unsigned(p[i]) << (i*8);
  #pragma unroll
  for (int t=0; t<8; ++t) {
    int group = (unit*8+t)/G;
    int id = (rec[C+group/2] >> (4*(group%2))) & 15;
#if DT_BITS == 1
    id |= ((rec[C+N/8+group/8] >> (group%8)) & 1) << 4;
    id |= ((rec[C+N/8+N/32+unit/8] >> (unit%8)) & 1) << 5;
    float mag = dt_book[4*id+(t%4)];
    w[t] = codes & 1 ? -mag : mag;
#else
    w[t] = dt_book[(id<<DT_BITS) + (codes & ((1<<DT_BITS)-1))];
#endif
    codes >>= DT_BITS;
  }
#else
  unsigned b = ((const unsigned*)rec)[unit];
  #pragma unroll
  for(int t=0;t<8;++t) {
    w[t] = decode4[b & 15u];
    b >>= 4;
  }
#endif
}

__device__ __forceinline__ unsigned short float_to_bf16(float value) {
  unsigned bits = __float_as_uint(value);
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return (unsigned short)(bits >> 16);
}

__device__ __forceinline__ float bf16_to_float(unsigned short value) {
  return __uint_as_float((unsigned)value << 16);
}

#if DT_GFX == 11
typedef __attribute__((ext_vector_type(16))) short bf16x16;
typedef __attribute__((ext_vector_type(8)))  float fp32x8;
#endif

#if !DT_BITS
extern "C" __global__ void dense_act(const unsigned short* __restrict__ a, unsigned short* __restrict__ b, long long n) {
  long long idx = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (idx + 8 <= n && ((((unsigned long long)a | (unsigned long long)b) & 15ull) == 0)) {
    uint4 u = *(const uint4*)(a + idx);
    auto act2 = [](unsigned pair) -> unsigned {
      float x0 = bf16_to_float(pair & 0xffffu);
      float x1 = bf16_to_float(pair >> 16);
      float s0 = __fmul_rn(tanhf(fmaxf(x0, 0.f) * 0.0625f), 16.f);
      float s1 = __fmul_rn(tanhf(fmaxf(x1, 0.f) * 0.0625f), 16.f);
      return ((unsigned)float_to_bf16(__fmul_rn(s0, s0))) | (((unsigned)float_to_bf16(__fmul_rn(s1, s1))) << 16);
    };
    uint4 out;
    out.x = act2(u.x); out.y = act2(u.y); out.z = act2(u.z); out.w = act2(u.w);
    *(uint4*)(b + idx) = out;
  } else {
    for (long long i = idx; i < n && i < idx + 8; ++i) {
      float x = bf16_to_float(a[i]);
      float y = tanhf(fmaxf(x, 0.f) * 0.0625f);
      float s = __fmul_rn(y, 16.f);
      float v = __fmul_rn(s, s);
      b[i] = float_to_bf16(v);
    }
  }
}

// Fused 3-stream weighted sum + RMSNorm -> BF16 [M, D].
// Handles both expanded block-0 residual (r_s1 == 0) and contiguous residual (r_s1 == D).
extern "C" __global__ void read_streams_norm(
    const float* __restrict__ r,
    const float* __restrict__ coeff,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int D, int r_s0, int r_s1) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const float c0 = coeff[0], c1 = coeff[1], c2 = coeff[2];
  const float* r0 = r + (long long)m * r_s0;
  const float* r1 = r0 + r_s1;
  const float* r2 = r1 + r_s1;
  const bool vec4 = ((D & 3) == 0) && ((r_s0 & 3) == 0) && ((r_s1 & 3) == 0)
                    && ((((unsigned long long)r | (unsigned long long)weight | (unsigned long long)out) & 15ull) == 0);
  __shared__ float sm[8];
  if (vec4) {
    const int D4 = D >> 2;
    const float4* p0 = (const float4*)r0;
    const float4* p1 = (const float4*)r1;
    const float4* p2 = (const float4*)r2;
    float4 vals[8];
    const bool cached = (D <= 8 * 4 * 256);
    float ss = 0.f;
    int slot = 0;
    for (int i = tid; i < D4; i += 256) {
      float4 a = p0[i], b = p1[i], c = p2[i];
      float4 v;
      v.x = a.x * c0 + b.x * c1 + c.x * c2;
      v.y = a.y * c0 + b.y * c1 + c.y * c2;
      v.z = a.z * c0 + b.z * c1 + c.z * c2;
      v.w = a.w * c0 + b.w * c1 + c.w * c2;
      if (cached) vals[slot++] = v;
      ss = __builtin_fmaf(v.x, v.x, ss);
      ss = __builtin_fmaf(v.y, v.y, ss);
      ss = __builtin_fmaf(v.z, v.z, ss);
      ss = __builtin_fmaf(v.w, v.w, ss);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_down(ss, d, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
      float total = lane < 8 ? sm[lane] : 0.f;
      #pragma unroll
      for (int d = 4; d > 0; d >>= 1) total += __shfl_xor(total, d, 8);
      if (lane == 0) sm[0] = rsqrtf(total / (float)D + 1e-5f);
    }
    __syncthreads();
    const float inv = sm[0];
    uint2* dst2 = (uint2*)(out + (long long)m * D);
    const uint2* w2 = (const uint2*)weight;
    slot = 0;
    for (int i = tid; i < D4; i += 256) {
      float4 v;
      if (cached) {
        v = vals[slot++];
      } else {
        float4 a = p0[i], b = p1[i], c = p2[i];
        v.x = a.x * c0 + b.x * c1 + c.x * c2;
        v.y = a.y * c0 + b.y * c1 + c.y * c2;
        v.z = a.z * c0 + b.z * c1 + c.z * c2;
        v.w = a.w * c0 + b.w * c1 + c.w * c2;
      }
      uint2 wu = w2[i];
      unsigned o0 = float_to_bf16(v.x * inv * bf16_to_float(wu.x & 0xffffu));
      unsigned o1 = float_to_bf16(v.y * inv * bf16_to_float(wu.x >> 16));
      unsigned o2 = float_to_bf16(v.z * inv * bf16_to_float(wu.y & 0xffffu));
      unsigned o3 = float_to_bf16(v.w * inv * bf16_to_float(wu.y >> 16));
      dst2[i] = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
    }
    return;
  }
  float vals[24];
  float ss = 0.f;
  const bool cached = (D <= 24 * 256);
  int slot = 0;
  for (int i = tid; i < D; i += 256) {
    float v = r0[i] * c0 + r1[i] * c1 + r2[i] * c2;
    if (cached) vals[slot++] = v;
    ss = __builtin_fmaf(v, v, ss);
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_down(ss, d, 32);
  if (lane == 0) sm[wave] = ss;
  __syncthreads();
  if (wave == 0) {
    float total = lane < 8 ? sm[lane] : 0.f;
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) total += __shfl_xor(total, d, 8);
    if (lane == 0) sm[0] = rsqrtf(total / (float)D + 1e-5f);
  }
  __syncthreads();
  const float inv = sm[0];
  unsigned short* dst = out + (long long)m * D;
  slot = 0;
  for (int i = tid; i < D; i += 256) {
    float v = cached ? vals[slot++] : (r0[i] * c0 + r1[i] * c1 + r2[i] * c2);
    dst[i] = float_to_bf16(v * inv * bf16_to_float(weight[i]));
  }
}

template<bool IN_BF16>
__device__ __forceinline__ void rms_norm_body(
    const void* __restrict__ x_ptr,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int D) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const bool vec4 = ((D & 3) == 0)
                    && ((((unsigned long long)x_ptr | (unsigned long long)weight | (unsigned long long)out) & 15ull) == 0);
  __shared__ float sm[8];
  if (vec4) {
    const int D4 = D >> 2;
    float4 vals[8];
    const bool cached = (D <= 8 * 4 * 256);
    float ss = 0.f;
    int slot = 0;
    for (int i = tid; i < D4; i += 256) {
      float4 v;
      if constexpr (IN_BF16) {
        uint2 u = ((const uint2*)((const unsigned short*)x_ptr + (long long)m * D))[i];
        v.x = bf16_to_float(u.x & 0xffffu); v.y = bf16_to_float(u.x >> 16);
        v.z = bf16_to_float(u.y & 0xffffu); v.w = bf16_to_float(u.y >> 16);
      } else {
        v = ((const float4*)((const float*)x_ptr + (long long)m * D))[i];
      }
      if (cached) vals[slot++] = v;
      ss = __builtin_fmaf(v.x, v.x, ss);
      ss = __builtin_fmaf(v.y, v.y, ss);
      ss = __builtin_fmaf(v.z, v.z, ss);
      ss = __builtin_fmaf(v.w, v.w, ss);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_down(ss, d, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
      float total = lane < 8 ? sm[lane] : 0.f;
      #pragma unroll
      for (int d = 4; d > 0; d >>= 1) total += __shfl_xor(total, d, 8);
      if (lane == 0) sm[0] = rsqrtf(total / (float)D + 1e-5f);
    }
    __syncthreads();
    const float inv = sm[0];
    uint2* dst2 = (uint2*)(out + (long long)m * D);
    const uint2* w2 = (const uint2*)weight;
    slot = 0;
    for (int i = tid; i < D4; i += 256) {
      float4 v;
      if (cached) {
        v = vals[slot++];
      } else if constexpr (IN_BF16) {
        uint2 u = ((const uint2*)((const unsigned short*)x_ptr + (long long)m * D))[i];
        v.x = bf16_to_float(u.x & 0xffffu); v.y = bf16_to_float(u.x >> 16);
        v.z = bf16_to_float(u.y & 0xffffu); v.w = bf16_to_float(u.y >> 16);
      } else {
        v = ((const float4*)((const float*)x_ptr + (long long)m * D))[i];
      }
      uint2 wu = w2[i];
      unsigned o0 = float_to_bf16(v.x * inv * bf16_to_float(wu.x & 0xffffu));
      unsigned o1 = float_to_bf16(v.y * inv * bf16_to_float(wu.x >> 16));
      unsigned o2 = float_to_bf16(v.z * inv * bf16_to_float(wu.y & 0xffffu));
      unsigned o3 = float_to_bf16(v.w * inv * bf16_to_float(wu.y >> 16));
      dst2[i] = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
    }
    return;
  }
  float vals[24];
  float ss = 0.f;
  const bool cached = (D <= 24 * 256);
  int slot = 0;
  for (int i = tid; i < D; i += 256) {
    float v = IN_BF16 ? bf16_to_float(((const unsigned short*)x_ptr)[(long long)m * D + i])
                      : ((const float*)x_ptr)[(long long)m * D + i];
    if (cached) vals[slot++] = v;
    ss = __builtin_fmaf(v, v, ss);
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_down(ss, d, 32);
  if (lane == 0) sm[wave] = ss;
  __syncthreads();
  if (wave == 0) {
    float total = lane < 8 ? sm[lane] : 0.f;
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) total += __shfl_xor(total, d, 8);
    if (lane == 0) sm[0] = rsqrtf(total / (float)D + 1e-5f);
  }
  __syncthreads();
  const float inv = sm[0];
  unsigned short* dst = out + (long long)m * D;
  slot = 0;
  for (int i = tid; i < D; i += 256) {
    float v = cached ? vals[slot++]
                     : (IN_BF16 ? bf16_to_float(((const unsigned short*)x_ptr)[(long long)m * D + i])
                                : ((const float*)x_ptr)[(long long)m * D + i]);
    dst[i] = float_to_bf16(v * inv * bf16_to_float(weight[i]));
  }
}

extern "C" __global__ void rms_norm_f32(
    const float* x, const unsigned short* weight, unsigned short* out, int D) {
  rms_norm_body<false>(x, weight, out, D);
}

extern "C" __global__ void rms_norm_bf16(
    const unsigned short* x, const unsigned short* weight, unsigned short* out, int D) {
  rms_norm_body<true>(x, weight, out, D);
}

// Fused residual stream update: r_out[m, s, c] = r_in[m, s, c] * retain[s] + (y1 + y2) * alpha[s].
// Supports in-place update (r_out == r_in when r_s1 == D) and optional second BF16 summand y2.
extern "C" __global__ void write_streams_bf16(
    const float* r_in,
    float* r_out,
    const float* __restrict__ retain,
    const float* __restrict__ alpha,
    const unsigned short* __restrict__ y1,
    const unsigned short* __restrict__ y2,
    int M, int D, int r_s0, int r_s1) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const bool vec4 = ((D & 3) == 0) && ((r_s0 & 3) == 0) && ((r_s1 & 3) == 0)
                    && ((((unsigned long long)r_in | (unsigned long long)r_out | (unsigned long long)y1 | (unsigned long long)y2) & 15ull) == 0);
  if (vec4) {
    const int D4 = D >> 2;
    if (tid >= M * D4) return;
    const int m = tid / D4;
    const int c4 = tid - m * D4;
    uint2 u1 = ((const uint2*)y1)[tid];
    float4 x;
    x.x = bf16_to_float(u1.x & 0xffffu); x.y = bf16_to_float(u1.x >> 16);
    x.z = bf16_to_float(u1.y & 0xffffu); x.w = bf16_to_float(u1.y >> 16);
    if (y2 != nullptr) {
      uint2 u2 = ((const uint2*)y2)[tid];
      x.x += bf16_to_float(u2.x & 0xffffu); x.y += bf16_to_float(u2.x >> 16);
      x.z += bf16_to_float(u2.y & 0xffffu); x.w += bf16_to_float(u2.y >> 16);
    }
    const float ret0 = retain[0], ret1 = retain[1], ret2 = retain[2];
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];
    const float4* s0 = (const float4*)(r_in + (long long)m * r_s0) + c4;
    const float4* s1 = (const float4*)(r_in + (long long)m * r_s0 + r_s1) + c4;
    const float4* s2 = (const float4*)(r_in + (long long)m * r_s0 + 2 * r_s1) + c4;
    float4 v0 = *s0, v1 = *s1, v2 = *s2;
    float4* d0 = (float4*)(r_out + (long long)m * (3 * D)) + c4;
    float4* d1 = (float4*)(r_out + (long long)m * (3 * D) + D) + c4;
    float4* d2 = (float4*)(r_out + (long long)m * (3 * D) + 2 * D) + c4;
    *d0 = make_float4(__builtin_fmaf(v0.x, ret0, x.x * a0), __builtin_fmaf(v0.y, ret0, x.y * a0),
                      __builtin_fmaf(v0.z, ret0, x.z * a0), __builtin_fmaf(v0.w, ret0, x.w * a0));
    *d1 = make_float4(__builtin_fmaf(v1.x, ret1, x.x * a1), __builtin_fmaf(v1.y, ret1, x.y * a1),
                      __builtin_fmaf(v1.z, ret1, x.z * a1), __builtin_fmaf(v1.w, ret1, x.w * a1));
    *d2 = make_float4(__builtin_fmaf(v2.x, ret2, x.x * a2), __builtin_fmaf(v2.y, ret2, x.y * a2),
                      __builtin_fmaf(v2.z, ret2, x.z * a2), __builtin_fmaf(v2.w, ret2, x.w * a2));
    return;
  }
  const int total = M * D;
  for (int idx = tid * 4; idx < total && idx < tid * 4 + 4; ++idx) {
    const int m = idx / D;
    const int c = idx - m * D;
    float x = bf16_to_float(y1[idx]);
    if (y2 != nullptr) x += bf16_to_float(y2[idx]);
    const float* src = r_in + (long long)m * r_s0 + c;
    float* dst = r_out + (long long)m * (3 * D) + c;
    const float v0 = src[0];
    const float v1 = src[r_s1];
    const float v2 = src[2 * r_s1];
    dst[0]     = __builtin_fmaf(v0, retain[0], x * alpha[0]);
    dst[D]     = __builtin_fmaf(v1, retain[1], x * alpha[1]);
    dst[2 * D] = __builtin_fmaf(v2, retain[2], x * alpha[2]);
  }
}

// Fused GDP pre-processing: sliding-window 4-tap causal conv + SiLU + L2-normalize q & k + v +
// sigmoid(beta) + exp(-expA * softplus(delta + dt_bias)) + joined/next_prior copy.
// Grid: (DT_GDP_HEADS, ceil(length / t_tile), 1), Block: (256, 1, 1) -> 8 waves per (head, token-tile).
// t_tile = 1 for decode (length <= 4), t_tile = 8 for prefill (4x fewer qkv_all global reads).
extern "C" __global__ void gdp_prep(
    const unsigned short* __restrict__ prior,
    const unsigned short* __restrict__ qkv_all,
    const unsigned short* __restrict__ bd_raw,
    const float* __restrict__ conv_w,
    const float* __restrict__ expA,
    const float* __restrict__ dt_bias,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ beta_out,
    float* __restrict__ decay_out,
    unsigned short* __restrict__ state_buf,
    int length, int stride_qkv, int bd_stride, int clamp_decay, int keep_joined, int t_tile) {
  constexpr int H = DT_GDP_HEADS;
  constexpr int DIM = H * 704;
  const int h = blockIdx.x;
  const int t0 = blockIdx.y * t_tile;
  const int t_end = min(length, t0 + t_tile);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  auto sample_col = [&](int row, int col) -> unsigned short {
    if (row < 3) return prior ? prior[(long long)row * DIM + col] : (unsigned short)0;
    return qkv_all[(long long)(row - 3) * stride_qkv + col];
  };

  auto save_col_t = [&](int t, int col, unsigned short cur_s) {
    if (keep_joined) {
      if (t == 0) {
        state_buf[col]           = sample_col(0, col);
        state_buf[DIM + col]     = sample_col(1, col);
        state_buf[2 * DIM + col] = sample_col(2, col);
      }
      state_buf[(long long)(t + 3) * DIM + col] = cur_s;
    } else if (t == length - 1) {
      state_buf[col]           = sample_col(length, col);
      state_buf[DIM + col]     = sample_col(length + 1, col);
      state_buf[2 * DIM + col] = sample_col(length + 2, col);
    }
  };

  if (wave <= 3) {
    const bool is_q = (wave == 0);
    const int base_col = is_q ? (h * 128) : (H * 128 + (h * 3 + (wave - 1)) * 128);
    float cw0[4], cw1[4], cw2[4], cw3[4];
    float x0[4], x1[4], x2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      int col = base_col + lane + i * 32;
      const float* cp = conv_w + col * 4;
      cw0[i] = cp[0]; cw1[i] = cp[1]; cw2[i] = cp[2]; cw3[i] = cp[3];
      x0[i] = bf16_to_float(sample_col(t0 + 0, col));
      x1[i] = bf16_to_float(sample_col(t0 + 1, col));
      x2[i] = bf16_to_float(sample_col(t0 + 2, col));
    }
    for (int t = t0; t < t_end; ++t) {
      float vals[4];
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        int col = base_col + lane + i * 32;
        unsigned short cur_s = qkv_all[(long long)t * stride_qkv + col];
        save_col_t(t, col, cur_s);
        float x3 = bf16_to_float(cur_s);
        float s = 0.f;
        s = __builtin_fmaf(x0[i], cw0[i], s);
        s = __builtin_fmaf(x1[i], cw1[i], s);
        s = __builtin_fmaf(x2[i], cw2[i], s);
        s = __builtin_fmaf(x3,    cw3[i], s);
        x0[i] = x1[i]; x1[i] = x2[i]; x2[i] = x3;
        float v = s / (1.f + expf(-s));
        vals[i] = v;
        ss = __builtin_fmaf(v, v, ss);
      }
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor(ss, d, 32);
      float inv = (1.f / fmaxf(sqrtf(ss), 1e-6f)) * (is_q ? 0.08838834764831845f : 1.f);
      float* dst = is_q ? (q_out + ((long long)t * H + h) * 128)
                        : (k_out + (((long long)t * H + h) * 3 + (wave - 1)) * 128);
      #pragma unroll
      for (int i = 0; i < 4; ++i) dst[lane + i * 32] = vals[i] * inv;
    }
  } else if (wave <= 6) {
    const int sub = wave - 4;
    const int base_col = H * 512 + (h * 3 + sub) * 64;
    float cw0[2], cw1[2], cw2[2], cw3[2];
    float x0[2], x1[2], x2[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      int col = base_col + lane + i * 32;
      const float* cp = conv_w + col * 4;
      cw0[i] = cp[0]; cw1[i] = cp[1]; cw2[i] = cp[2]; cw3[i] = cp[3];
      x0[i] = bf16_to_float(sample_col(t0 + 0, col));
      x1[i] = bf16_to_float(sample_col(t0 + 1, col));
      x2[i] = bf16_to_float(sample_col(t0 + 2, col));
    }
    for (int t = t0; t < t_end; ++t) {
      float* dst = v_out + (((long long)t * H + h) * 3 + sub) * 64;
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        int col = base_col + lane + i * 32;
        unsigned short cur_s = qkv_all[(long long)t * stride_qkv + col];
        save_col_t(t, col, cur_s);
        float x3 = bf16_to_float(cur_s);
        float s = 0.f;
        s = __builtin_fmaf(x0[i], cw0[i], s);
        s = __builtin_fmaf(x1[i], cw1[i], s);
        s = __builtin_fmaf(x2[i], cw2[i], s);
        s = __builtin_fmaf(x3,    cw3[i], s);
        x0[i] = x1[i]; x1[i] = x2[i]; x2[i] = x3;
        dst[lane + i * 32] = s / (1.f + expf(-s));
      }
    }
  } else {
    // wave 7: up to 8 tokens in parallel (4 lanes per token)
    int dt = lane >> 2;
    int sub = lane & 3;
    int t = t0 + dt;
    if (t < t_end) {
      if (sub < 3) {
        float raw = bf16_to_float(bd_raw[(long long)t * bd_stride + h * 3 + sub]);
        beta_out[((long long)t * H + h) * 3 + sub] = 1.f / (1.f + expf(-raw));
      } else {
        float raw = bf16_to_float(bd_raw[(long long)t * bd_stride + H * 3 + h]);
        float z = raw + dt_bias[h];
        float sp = z > 20.f ? z : log1pf(expf(z));
        float dec = expf(-expA[h] * sp);
        if (clamp_decay && dec < 2.061153622438558e-9f) dec = 2.061153622438558e-9f;
        decay_out[(long long)t * H + h] = dec;
      }
    }
  }
}

// Fused BF16 indexer score reduce + causal mask:
// raw_bf16 [nq, H_idx, length] -> out [nq, length] FP32
extern "C" __global__ void indexer_reduce(
    const unsigned short* __restrict__ raw_bf16,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int nq, int H_idx, int length, int base_pos, int first_end) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int q = blockIdx.y;
  if (col >= length || q >= nq) return;
  if (base_pos + col >= first_end + q) {
    out[(long long)q * length + col] = -__builtin_inff();
    return;
  }
  const float* wq = weight + (long long)q * H_idx;
  const unsigned short* rq = raw_bf16 + (long long)q * H_idx * length + col;
  float acc = 0.f;
  for (int h = 0; h < H_idx; ++h) {
    float v = bf16_to_float(rq[(long long)h * length]);
    if (v > 0.f) acc = __builtin_fmaf(v, wq[h], acc);
  }
  out[(long long)q * length + col] = acc;
}

// Fused GDP gate * silu + per-head 64-element RMSNorm -> BF16 [length, H * 64].
// Grid: (DT_GDP_HEADS, length, 1), Block: (32, 1, 1) -> 1 wave32 per (head, token), zero LDS.
extern "C" __global__ void gdp_gate_norm(
    const float* __restrict__ batch,
    const unsigned short* __restrict__ qkv_all,
    const unsigned short* __restrict__ o_norm_w,
    unsigned short* __restrict__ out,
    int stride_qkv, int gate_offset) {
  constexpr int H = DT_GDP_HEADS;
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;
  const float* bptr = batch + ((long long)t * H + h) * 64;
  const unsigned short* gptr = qkv_all + (long long)t * stride_qkv + gate_offset + h * 64;
  const unsigned short* wptr = o_norm_w + h * 64;
  float g0 = bf16_to_float(gptr[lane]);
  float g1 = bf16_to_float(gptr[lane + 32]);
  float v0 = bptr[lane] * (g0 / (1.f + expf(-g0)));
  float v1 = bptr[lane + 32] * (g1 / (1.f + expf(-g1)));
  float ss = v0 * v0 + v1 * v1;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor(ss, d, 32);
  float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  unsigned short* dst = out + ((long long)t * H + h) * 64;
  dst[lane]      = float_to_bf16(v0 * inv * bf16_to_float(wptr[lane]));
  dst[lane + 32] = float_to_bf16(v1 * inv * bf16_to_float(wptr[lane + 32]));
}

// Single-workgroup GPU route packer for direct banks (n_routes <= 64, zero CPU sync).
extern "C" __global__ void pack_routes_gpu(
    const long long* __restrict__ ids,
    int* __restrict__ spans,
    int* __restrict__ src_out,
    int* __restrict__ dst_out,
    int n_routes) {
  __shared__ int sh_id[64];
  if (threadIdx.x < n_routes) {
    sh_id[threadIdx.x] = (int)ids[threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long used = 0;
    int pos = 0;
    int s = 0;
    for (int i = 0; i < n_routes; ++i) {
      if ((used >> i) & 1ull) continue;
      int eid = sh_id[i];
      int start = pos;
      int cnt = 0;
      for (int j = i; j < n_routes; ++j) {
        if (!((used >> j) & 1ull) && sh_id[j] == eid) {
          used |= (1ull << j);
          src_out[pos] = j / 10;
          dst_out[pos] = j;
          ++pos;
          ++cnt;
        }
      }
      // Split spans larger than 4 (only possible if M > 4)
      int off = start;
      while (cnt > 0) {
        int take = cnt > 4 ? 4 : cnt;
        spans[s * 3 + 0] = eid;
        spans[s * 3 + 1] = off;
        spans[s * 3 + 2] = take;
        ++s;
        off += take;
        cnt -= take;
      }
    }
    for (; s < n_routes; ++s) {
      spans[s * 3 + 0] = 0;
      spans[s * 3 + 1] = 0;
      spans[s * 3 + 2] = 0;
    }
  }
}

// Fused deterministic MoE reduction (sum over 10 experts weighted by probs) + RMSNorm -> BF16 [M, D].
// Grid: (M, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void moe_reduce_norm(
    const float* __restrict__ pairs,
    const float* __restrict__ probs,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int D) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  float p[10];
  const float* mp = probs + (long long)m * 10;
  #pragma unroll
  for (int k = 0; k < 10; ++k) p[k] = mp[k];
  const float* base = pairs + (long long)m * 10 * D;
  const bool vec4 = ((D & 3) == 0)
                    && ((((unsigned long long)pairs | (unsigned long long)weight | (unsigned long long)out) & 15ull) == 0);
  __shared__ float sm[8];
  if (vec4 && D <= 4 * 4 * 256) {
    const int D4 = D >> 2;
    float4 vals[4];
    float ss = 0.f;
    int slot = 0;
    for (int c4 = tid; c4 < D4; c4 += 256) {
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int k = 0; k < 10; ++k) {
        float4 pv = ((const float4*)(base + (long long)k * D))[c4];
        float pk = p[k];
        acc.x = __builtin_fmaf(pv.x, pk, acc.x);
        acc.y = __builtin_fmaf(pv.y, pk, acc.y);
        acc.z = __builtin_fmaf(pv.z, pk, acc.z);
        acc.w = __builtin_fmaf(pv.w, pk, acc.w);
      }
      vals[slot++] = acc;
      ss = __builtin_fmaf(acc.x, acc.x, ss);
      ss = __builtin_fmaf(acc.y, acc.y, ss);
      ss = __builtin_fmaf(acc.z, acc.z, ss);
      ss = __builtin_fmaf(acc.w, acc.w, ss);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_down(ss, d, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    if (wave == 0) {
      float total = lane < 8 ? sm[lane] : 0.f;
      #pragma unroll
      for (int d = 4; d > 0; d >>= 1) total += __shfl_xor(total, d, 8);
      if (lane == 0) sm[0] = rsqrtf(total / (float)D + 1e-5f);
    }
    __syncthreads();
    const float inv = sm[0];
    uint2* dst2 = (uint2*)(out + (long long)m * D);
    const uint2* w2 = (const uint2*)weight;
    slot = 0;
    for (int c4 = tid; c4 < D4; c4 += 256) {
      float4 acc = vals[slot++];
      uint2 wu = w2[c4];
      unsigned o0 = float_to_bf16(acc.x * inv * bf16_to_float(wu.x & 0xffffu));
      unsigned o1 = float_to_bf16(acc.y * inv * bf16_to_float(wu.x >> 16));
      unsigned o2 = float_to_bf16(acc.z * inv * bf16_to_float(wu.y & 0xffffu));
      unsigned o3 = float_to_bf16(acc.w * inv * bf16_to_float(wu.y >> 16));
      dst2[c4] = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
    }
    return;
  }
  float vals[8];
  float ss = 0.f;
  int slot = 0;
  for (int c = tid; c < D; c += 256) {
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
      acc = __builtin_fmaf(base[(long long)k * D + c], p[k], acc);
    }
    vals[slot++] = acc;
    ss = __builtin_fmaf(acc, acc, ss);
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_down(ss, d, 32);
  if (lane == 0) sm[wave] = ss;
  __syncthreads();
  if (wave == 0) {
    float total = lane < 8 ? sm[lane] : 0.f;
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) total += __shfl_xor(total, d, 8);
    if (lane == 0) sm[0] = rsqrtf(total / (float)D + 1e-5f);
  }
  __syncthreads();
  const float inv = sm[0];
  unsigned short* dst = out + (long long)m * D;
  slot = 0;
  for (int c = tid; c < D; c += 256) {
    dst[c] = float_to_bf16(vals[slot++] * inv * bf16_to_float(weight[c]));
  }
}

// Symmetric INT4 [-7..7] group-64 quantizer for the MTP draft LM head.
// Produces [V, K/8] uint32 packed weights and [V, K/64] BF16 scales (~428 MB for Nano).
extern "C" __global__ void quantize_int4_g64(
    const unsigned short* __restrict__ w,
    unsigned int* __restrict__ q,
    unsigned short* __restrict__ scales,
    int vocab, int K) {
  const int groups_per_row = K >> 6;
  const int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (gid >= vocab * groups_per_row) return;
  const unsigned short* src = w + (long long)gid * 64;
  float a = bf16_to_float(src[lane * 2]);
  float b = bf16_to_float(src[lane * 2 + 1]);
  float mx = fmaxf(fabsf(a), fabsf(b));
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 32));
  float sc = fmaxf(mx * (1.f / 7.f), 1e-30f);
  unsigned short sc_bf = float_to_bf16(sc);
  float inv = 1.f / bf16_to_float(sc_bf);
  int qa = max(-7, min(7, __float2int_rn(a * inv)));
  int qb = max(-7, min(7, __float2int_rn(b * inv)));
  unsigned byte_val = ((unsigned)(qa & 15)) | (((unsigned)(qb & 15)) << 4);
  unsigned b0 = byte_val;
  unsigned b1 = __shfl_xor(byte_val, 1, 32);
  unsigned b2 = __shfl_xor(byte_val, 2, 32);
  unsigned b3 = __shfl_xor(byte_val, 3, 32);
  if ((lane & 3) == 0) {
    q[(long long)gid * 8 + (lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  if (lane == 0) scales[gid] = sc_bf;
}

// 128-bit uint4 INT4-g64 draft LM-head scan: each block of 8 waves scans 32 vocab rows
// and emits its top-2 candidates for exact BF16 reranking.
extern "C" __global__ void draft_int4_u4_stage1(
    const uint4* __restrict__ q4,
    const unsigned short* __restrict__ scales,
    const uint4* __restrict__ x_bf16_u4,
    float* __restrict__ block_vals,
    int* __restrict__ block_ids,
    int vocab, int K, int thinking) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int WPB = 8;
  constexpr int RPW = 4;
  const int base_row = blockIdx.x * (WPB * RPW);
  const int u4_per_row = K >> 5;
  const int g_per_row = K >> 6;

  float best1_v = -__builtin_inff(), best2_v = -__builtin_inff();
  int best1_i = 2, best2_i = 2;

  for (int r = 0; r < RPW; ++r) {
    int row = base_row + r * WPB + wave;
    if (row >= vocab) continue;
    if (row < 2 || (row >= 3 && row < 1000 && !(thinking && row == 35))) continue;

    const uint4* qrow = q4 + (long long)row * u4_per_row;
    const unsigned short* srow = scales + (long long)row * g_per_row;
    float acc = 0.f;
    for (int u = lane; u < u4_per_row; u += 32) {
      uint4 w = qrow[u];
      float sc = bf16_to_float(srow[u >> 1]);
      const unsigned int words[4] = {w.x, w.y, w.z, w.w};
      const uint4* xp = x_bf16_u4 + u * 4;
      float sub = 0.f;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        unsigned int pw = words[c];
        uint4 xr = xp[c];
        int s0 = ((int)(pw << 28)) >> 28;
        int s1 = ((int)(pw << 24)) >> 28;
        int s2 = ((int)(pw << 20)) >> 28;
        int s3 = ((int)(pw << 16)) >> 28;
        int s4 = ((int)(pw << 12)) >> 28;
        int s5 = ((int)(pw <<  8)) >> 28;
        int s6 = ((int)(pw <<  4)) >> 28;
        int s7 = ((int)(pw      )) >> 28;
        sub = __builtin_fmaf(bf16_to_float(xr.x & 0xffffu), (float)s0, sub);
        sub = __builtin_fmaf(bf16_to_float(xr.x >> 16),     (float)s1, sub);
        sub = __builtin_fmaf(bf16_to_float(xr.y & 0xffffu), (float)s2, sub);
        sub = __builtin_fmaf(bf16_to_float(xr.y >> 16),     (float)s3, sub);
        sub = __builtin_fmaf(bf16_to_float(xr.z & 0xffffu), (float)s4, sub);
        sub = __builtin_fmaf(bf16_to_float(xr.z >> 16),     (float)s5, sub);
        sub = __builtin_fmaf(bf16_to_float(xr.w & 0xffffu), (float)s6, sub);
        sub = __builtin_fmaf(bf16_to_float(xr.w >> 16),     (float)s7, sub);
      }
      acc = __builtin_fmaf(sub, sc, acc);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down(acc, d, 32);
    if (lane == 0) {
      if (acc > best1_v) {
        best2_v = best1_v; best2_i = best1_i;
        best1_v = acc; best1_i = row;
      } else if (acc > best2_v) {
        best2_v = acc; best2_i = row;
      }
    }
  }

  __shared__ float sv[16];
  __shared__ int si[16];
  if (lane == 0) {
    sv[wave] = best1_v; si[wave] = best1_i;
    sv[wave + 8] = best2_v; si[wave + 8] = best2_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float b1 = -__builtin_inff(), b2 = -__builtin_inff();
    int i1 = 2, i2 = 2;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float v = sv[k]; int id = si[k];
      if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = id; }
      else if (v > b2) { b2 = v; i2 = id; }
    }
    block_vals[blockIdx.x * 2 + 0] = b1; block_ids[blockIdx.x * 2 + 0] = i1;
    block_vals[blockIdx.x * 2 + 1] = b2; block_ids[blockIdx.x * 2 + 1] = i2;
  }
}

// Exact BF16 rerank of the top-32 INT4 candidates into the winning draft token ID.
extern "C" __global__ void draft_rerank_bf16(
    const float* __restrict__ bvals,
    const int* __restrict__ bids,
    int n_entries,
    const unsigned short* __restrict__ w_bf16,
    const unsigned short* __restrict__ x_bf16,
    int K, int thinking,
    int* __restrict__ out_id) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float v1 = -__builtin_inff(), v2 = -__builtin_inff();
  int i1 = 2, i2 = 2;
  for (int j = tid; j < n_entries; j += 512) {
    float v = bvals[j];
    int id = bids[j];
    if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = id; }
    else if (v > v2) { v2 = v; i2 = id; }
  }
  float w1_v = v1; int w1_i = i1;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    float ov = __shfl_xor(w1_v, d, 32);
    int oi = __shfl_xor(w1_i, d, 32);
    if (ov > w1_v) { w1_v = ov; w1_i = oi; }
  }
  float w2_v = (i1 == w1_i) ? v2 : v1;
  int w2_i = (i1 == w1_i) ? i2 : i1;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    float ov = __shfl_xor(w2_v, d, 32);
    int oi = __shfl_xor(w2_i, d, 32);
    if (ov > w2_v) { w2_v = ov; w2_i = oi; }
  }

  __shared__ int cand[32];
  if (lane == 0) {
    cand[wave * 2 + 0] = w1_i;
    cand[wave * 2 + 1] = w2_i;
  }
  __syncthreads();

  float best_exact = -__builtin_inff();
  int best_id = 2;
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    int row = cand[wave * 2 + c];
    if (row < 2 || (row >= 3 && row < 1000 && !(thinking && row == 35))) continue;
    const uint4* wrow = (const uint4*)(w_bf16 + (long long)row * K);
    const uint4* xu4 = (const uint4*)x_bf16;
    float acc = 0.f;
    for (int j = lane; j < K / 8; j += 32) {
      uint4 wr = wrow[j];
      uint4 xr = xu4[j];
      acc = __builtin_fmaf(bf16_to_float(wr.x & 0xffffu), bf16_to_float(xr.x & 0xffffu), acc);
      acc = __builtin_fmaf(bf16_to_float(wr.x >> 16),     bf16_to_float(xr.x >> 16),     acc);
      acc = __builtin_fmaf(bf16_to_float(wr.y & 0xffffu), bf16_to_float(xr.y & 0xffffu), acc);
      acc = __builtin_fmaf(bf16_to_float(wr.y >> 16),     bf16_to_float(xr.y >> 16),     acc);
      acc = __builtin_fmaf(bf16_to_float(wr.z & 0xffffu), bf16_to_float(xr.z & 0xffffu), acc);
      acc = __builtin_fmaf(bf16_to_float(wr.z >> 16),     bf16_to_float(xr.z >> 16),     acc);
      acc = __builtin_fmaf(bf16_to_float(wr.w & 0xffffu), bf16_to_float(xr.w & 0xffffu), acc);
      acc = __builtin_fmaf(bf16_to_float(wr.w >> 16),     bf16_to_float(xr.w >> 16),     acc);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down(acc, d, 32);
    if (lane == 0 && acc > best_exact) {
      best_exact = acc;
      best_id = row;
    }
  }

  __shared__ float final_v[16];
  __shared__ int final_i[16];
  if (lane == 0) {
    final_v[wave] = best_exact;
    final_i[wave] = best_id;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = final_v[0];
    int bi = final_i[0];
    #pragma unroll
    for (int w = 1; w < 16; ++w) {
      if (final_v[w] > bv) { bv = final_v[w]; bi = final_i[w]; }
    }
    out_id[0] = bi;
  }
}
#endif

// 32-weight-per-lane (1 scale group per lane) fast decode kernels for Native MXFP4 and v2 PQ.
// W1 uses BF16 uint4 direct input gather; W2 scatters directly to pairs[dst[r]].
#if !DT_BITS || (DT_PQ && !DT_DYNAMIC && DT_B1 <= 8 && DT_B2 <= 8)
__device__ __forceinline__ int read_scale_g32(
    const unsigned char* __restrict__ rec, int gidx, const unsigned char* __restrict__ escapes, int half) {
#if DT_PQ
  const unsigned char *sc = rec + half - N * 3 / 256;
  unsigned long long word = ((const unsigned long long*)sc)[gidx >> 5];
  unsigned shift = (gidx & 31) << 1, code = (word >> shift) & 3;
  if (code != 3) return 119 + code;
  unsigned long long mask = word & (word >> 1) & 0x5555555555555555ull;
  unsigned rank = __popcll(mask & ((1ull << shift) - 1));
  unsigned base = ((const unsigned*)(sc + N / 128))[gidx >> 5];
  return (base < DT_ESCAPES && rank < DT_ESCAPES - base) ? escapes[base + rank] : 0;
#else
  return rec[Q_HALF - DT_HIDDEN * DT_LATENT / 32 + gidx];
#endif
}

template<int PACK, int SECOND, int LANES_PER_ROW>
__device__ __forceinline__ void expert_g32_core(
    const unsigned char* __restrict__ rec,
    const unsigned char* __restrict__ escapes,
    const void* __restrict__ x_ptr,
    const int* __restrict__ src_idx,
    const int* __restrict__ dst_idx,
    float* __restrict__ y,
    int row, int sub_lane, int start,
    float lut_val, const float4* __restrict__ s_book) {
  constexpr int k = SECOND ? DT_HIDDEN : DT_LATENT;
  constexpr int width = SECOND ? DT_LATENT : DT_HIDDEN;
  constexpr int G = k / 32;
#if DT_PQ
  constexpr int half = SECOND ? HALF2 : HALF1;
  constexpr int b = SECOND ? DT_B2 : DT_B1;
  constexpr unsigned mask = (1u << b) - 1;
#else
  constexpr int half = Q_HALF;
#endif
  int x_row[PACK];
  #pragma unroll
  for (int r = 0; r < PACK; ++r) {
    x_row[r] = SECOND ? (start + r) : src_idx[start + r];
  }
  float sums[PACK];
  #pragma unroll
  for (int r = 0; r < PACK; ++r) sums[r] = 0.f;

  for (int g = sub_lane; g < G; g += LANES_PER_ROW) {
    const int gidx = row * G + g;
    const int e = read_scale_g32(rec, gidx, escapes, half);
    const float scale = e ? __uint_as_float((unsigned)e << 23) : 0x1.0p-127f;
#if DT_PQ
    const unsigned signs32 = ((const unsigned*)rec)[gidx];
    const unsigned char* idx_p = rec + N / 8 + (long long)gidx * b;
    unsigned long long lo = 0;
    if constexpr (b == 8) {
      lo = *(const unsigned long long*)idx_p;
    } else if constexpr (b == 4) {
      lo = *(const unsigned int*)idx_p;
    } else if constexpr (b == 2) {
      lo = *(const unsigned short*)idx_p;
    } else if constexpr (b == 6) {
      unsigned w0 = *(const unsigned int*)idx_p;
      unsigned short w1 = *(const unsigned short*)(idx_p + 4);
      lo = (unsigned long long)w0 | ((unsigned long long)w1 << 32);
    } else if constexpr (b == 7) {
      unsigned w0 = *(const unsigned int*)idx_p;
      unsigned short w1 = *(const unsigned short*)(idx_p + 4);
      unsigned w2 = idx_p[6];
      lo = (unsigned long long)w0 | ((unsigned long long)w1 << 32) | ((unsigned long long)w2 << 48);
    } else if constexpr (b == 3) {
      unsigned w0 = *(const unsigned short*)idx_p;
      unsigned w1 = idx_p[2];
      lo = w0 | (w1 << 16);
    } else if constexpr (b > 0) {
      #pragma unroll
      for (int kk = 0; kk < b; ++kk) lo |= ((unsigned long long)idx_p[kk]) << (8 * kk);
    }
    float sub[PACK];
    #pragma unroll
    for (int r = 0; r < PACK; ++r) sub[r] = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      unsigned id = 0;
      if constexpr (b > 0) id = (unsigned)(lo >> (q * b)) & mask;
      float4 mv = s_book[id];
      unsigned sg = (signs32 >> (q * 4)) & 15u;
      float w0 = __uint_as_float(__float_as_uint(mv.x) ^ (((sg >> 0) & 1u) << 31));
      float w1 = __uint_as_float(__float_as_uint(mv.y) ^ (((sg >> 1) & 1u) << 31));
      float w2 = __uint_as_float(__float_as_uint(mv.z) ^ (((sg >> 2) & 1u) << 31));
      float w3 = __uint_as_float(__float_as_uint(mv.w) ^ (((sg >> 3) & 1u) << 31));
      #pragma unroll
      for (int r = 0; r < PACK; ++r) {
        if constexpr (SECOND == 0) {
          uint2 raw = ((const uint2*)((const unsigned short*)x_ptr + (long long)x_row[r] * k + g * 32))[q];
          sub[r] = __builtin_fmaf(bf16_to_float(raw.x & 0xffffu), w0, sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.x >> 16),     w1, sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.y & 0xffffu), w2, sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.y >> 16),     w3, sub[r]);
        } else {
          float4 xv = ((const float4*)((const float*)x_ptr + (long long)x_row[r] * k + g * 32))[q];
          sub[r] = __builtin_fmaf(xv.x, w0, sub[r]);
          sub[r] = __builtin_fmaf(xv.y, w1, sub[r]);
          sub[r] = __builtin_fmaf(xv.z, w2, sub[r]);
          sub[r] = __builtin_fmaf(xv.w, w3, sub[r]);
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < PACK; ++r) sums[r] = __builtin_fmaf(sub[r], scale, sums[r]);
#else
    const uint4 w4 = ((const uint4*)rec)[gidx];
    const unsigned words[4] = {w4.x, w4.y, w4.z, w4.w};
    float sub[PACK];
    #pragma unroll
    for (int r = 0; r < PACK; ++r) sub[r] = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      unsigned packed = words[q];
      float w[8];
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        w[t] = __shfl(lut_val, (int)((packed >> (4 * t)) & 15u), 16);
      }
      #pragma unroll
      for (int r = 0; r < PACK; ++r) {
        if constexpr (SECOND == 0) {
          uint4 raw = ((const uint4*)((const unsigned short*)x_ptr + (long long)x_row[r] * k + g * 32))[q];
          sub[r] = __builtin_fmaf(bf16_to_float(raw.x & 0xffffu), w[0], sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.x >> 16),     w[1], sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.y & 0xffffu), w[2], sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.y >> 16),     w[3], sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.z & 0xffffu), w[4], sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.z >> 16),     w[5], sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.w & 0xffffu), w[6], sub[r]);
          sub[r] = __builtin_fmaf(bf16_to_float(raw.w >> 16),     w[7], sub[r]);
        } else {
          const float4* p = (const float4*)((const float*)x_ptr + (long long)x_row[r] * k + g * 32 + q * 8);
          float4 a = p[0], b4 = p[1];
          sub[r] = __builtin_fmaf(a.x,  w[0], sub[r]);
          sub[r] = __builtin_fmaf(a.y,  w[1], sub[r]);
          sub[r] = __builtin_fmaf(a.z,  w[2], sub[r]);
          sub[r] = __builtin_fmaf(a.w,  w[3], sub[r]);
          sub[r] = __builtin_fmaf(b4.x, w[4], sub[r]);
          sub[r] = __builtin_fmaf(b4.y, w[5], sub[r]);
          sub[r] = __builtin_fmaf(b4.z, w[6], sub[r]);
          sub[r] = __builtin_fmaf(b4.w, w[7], sub[r]);
        }
      }
    }
    #pragma unroll
    for (int r = 0; r < PACK; ++r) sums[r] = __builtin_fmaf(sub[r], scale, sums[r]);
#endif
  }

  #pragma unroll
  for (int r = 0; r < PACK; ++r) {
    #pragma unroll
    for (int d = LANES_PER_ROW / 2; d > 0; d >>= 1) {
      sums[r] += __shfl_down(sums[r], d, LANES_PER_ROW);
    }
    if (sub_lane == 0) {
      float a = sums[r];
      if constexpr (SECOND == 0) {
        a = 16.f * tanhf(fmaxf(a, 0.f) * 0.0625f);
        a *= a;
        y[(long long)(start + r) * width + row] = a;
      } else {
        y[(long long)dst_idx[start + r] * width + row] = a;
      }
    }
  }
}

template<int SECOND, int LANES_PER_ROW>
__device__ __forceinline__ void expert_g32_entry(
    const unsigned char* __restrict__ bank,
    const int* __restrict__ spans,
    const int* __restrict__ src_idx,
    const int* __restrict__ dst_idx,
    const void* __restrict__ x_ptr,
    float* __restrict__ y,
    const unsigned char* __restrict__ escapes) {
  const int* span = spans + blockIdx.y * 3;
  const int count = span[2];
  if (count <= 0) return;

  const float4* s_book_ptr = nullptr;
#if DT_PQ
  constexpr int b = SECOND ? DT_B2 : DT_B1;
  constexpr int book_n = 1 << b;
  __shared__ float4 s_book[book_n > 0 ? book_n : 1];
  const float4* g_book = (const float4*)(dt_book + (SECOND ? DT_BOOK2 : 0));
  for (int i = threadIdx.x; i < book_n; i += blockDim.x) s_book[i] = g_book[i];
  __syncthreads();
  s_book_ptr = s_book;
#endif

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = tid / LANES_PER_ROW;
  constexpr int width = SECOND ? DT_LATENT : DT_HIDDEN;
  if (row >= width) return;
  const int sub_lane = tid % LANES_PER_ROW;
  const int lane = threadIdx.x & 31;
  const int start = span[1];
#if DT_PQ
  const unsigned char* rec = bank + (long long)span[0] * (HALF1 + HALF2) + (SECOND ? HALF1 : 0);
#else
  const unsigned char* rec = bank + (long long)span[0] * (2 * Q_HALF) + (SECOND ? Q_HALF : 0);
#endif
  float lut_val = 0.f;
#if !DT_BITS
  const int l = lane & 15;
  const int mag = l & 7;
  float mv = (mag == 0) ? 0.f : (mag == 1) ? 0.5f : (mag == 2) ? 1.f : (mag == 3) ? 1.5f
           : (mag == 4) ? 2.f : (mag == 5) ? 3.f  : (mag == 6) ? 4.f : 6.f;
  lut_val = (l & 8) ? -mv : mv;
#endif
  if (count == 1) {
    expert_g32_core<1, SECOND, LANES_PER_ROW>(rec, escapes, x_ptr, src_idx, dst_idx, y, row, sub_lane, start, lut_val, s_book_ptr);
  } else if (count == 2) {
    expert_g32_core<2, SECOND, LANES_PER_ROW>(rec, escapes, x_ptr, src_idx, dst_idx, y, row, sub_lane, start, lut_val, s_book_ptr);
  } else if (count == 3) {
    expert_g32_core<3, SECOND, LANES_PER_ROW>(rec, escapes, x_ptr, src_idx, dst_idx, y, row, sub_lane, start, lut_val, s_book_ptr);
  } else {
    expert_g32_core<4, SECOND, LANES_PER_ROW>(rec, escapes, x_ptr, src_idx, dst_idx, y, row, sub_lane, start, lut_val, s_book_ptr);
  }
}

constexpr int DT_W1_LANES = ((DT_LATENT / 32) % 32 == 0) ? 32 : (((DT_LATENT / 32) % 16 == 0) ? 16 : 8);

extern "C" __global__ void expert_g32_w1(
    const unsigned char* bank, const int* spans, const int* src_idx, const int* dst_idx,
    const void* x_ptr, float* y, const unsigned char* escapes) {
  expert_g32_entry<0, DT_W1_LANES>(bank, spans, src_idx, dst_idx, x_ptr, y, escapes);
}

extern "C" __global__ void expert_g32_w2(
    const unsigned char* bank, const int* spans, const int* src_idx, const int* dst_idx,
    const void* x_ptr, float* y, const unsigned char* escapes) {
  expert_g32_entry<1, 32>(bank, spans, src_idx, dst_idx, x_ptr, y, escapes);
}
#endif

extern "C" __global__ void expert_linear(
  const unsigned char* bank, const int* slots, const float* x, float* y, int mode, const unsigned char* escapes DT_DYN_ARGS) {
  const int second = mode & 1;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  const int pair = blockIdx.y;
  const int k = second ? DT_HIDDEN : DT_LATENT;
  const int width = second ? DT_LATENT : DT_HIDDEN;
#if DT_PQ && DT_DYNAMIC
  const int h1 = N/8 + b1*N/32 + N*3/256, h2 = N/8 + b2*N/32 + N*3/256;
  const int half = second ? h2 : h1;
  const unsigned char* rec = bank + (long long)slots[pair]*(h1+h2) + (second ? h1 : 0);
#elif DT_PQ
  const int half = second ? HALF2 : HALF1;
  const unsigned char* rec = bank + (long long)slots[pair]*(HALF1+HALF2) + (second ? HALF1 : 0);
#else
  const unsigned char* rec = bank + (long long)slots[pair]*(2*Q_HALF) + (second ? Q_HALF : 0);
  const int half = Q_HALF;
#endif
  const float* v = x + (mode ? pair : pair/10)*k;
  float sum = 0;
  for (int j=lane; j<k/8; j+=32) {
    float w[8];
    int e=read_scale(rec,row*(k/32)+j/4,escapes,half);
    load8(rec, row*(k/8)+j, e, second, w DT_DYN_PASS);
    float local = 0;
    #pragma unroll
    for(int t=0;t<8;t++) {
      local = __builtin_fmaf(v[j*8+t], w[t], local);
    }
    float scale = e ? __uint_as_float((unsigned)e << 23) : 0x1.0p-127f;
    sum = __builtin_fmaf(local, scale, sum);
  }
  #pragma unroll
  for(int step=16;step;step>>=1) sum += __shfl_down(sum,step,32);
  if (!lane) {
    if (!second) {
      float a = 16.f * tanhf(fmaxf(sum,0.f) * 0.0625f);
      sum = a*a;
    }
    y[pair*width+row] = sum;
  }
}

// Grouped prompt path. One wave reads one packed weight row and reuses
// each decoded group for adjacent routes to the same expert. Compile-time
// route packs let larger prompts amortize weight decode and memory traffic.
template<int PACK>
__device__ __forceinline__ void expert_pack_body(
  const unsigned char* bank, const int* spans, const float* x, float* y, int second,
  const unsigned char* escapes, int b1, int b2, int off1, int off2) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int lane = threadIdx.x % 32;
  const int* span = spans + blockIdx.y*3;
  int start=span[1], count=span[2];
  const int k = second ? DT_HIDDEN : DT_LATENT;
  const int width = second ? DT_LATENT : DT_HIDDEN;
#if DT_PQ && DT_DYNAMIC
  const int h1 = N/8 + b1*N/32 + N*3/256, h2 = N/8 + b2*N/32 + N*3/256;
  const int half = second ? h2 : h1;
  const unsigned char* rec = bank + (long long)span[0]*(h1+h2) + (second ? h1 : 0);
#elif DT_PQ
  const int half = second ? HALF2 : HALF1;
  const unsigned char* rec = bank + (long long)span[0]*(HALF1+HALF2) + (second ? HALF1 : 0);
#else
  const unsigned char* rec = bank + (long long)span[0]*(2*Q_HALF) + (second ? Q_HALF : 0);
  const int half = Q_HALF;
#endif
  float sums[PACK];
  #pragma unroll
  for(int r=0;r<PACK;r++) sums[r]=0.f;
  for(int j=lane; j<k/8; j+=32){
    float w[8];
    int e=read_scale(rec,row*(k/32)+j/4,escapes,half);
    load8(rec, row*(k/8)+j, e, second, w DT_DYN_PASS);
    float sub[PACK];
    #pragma unroll
    for(int r=0;r<PACK;r++) sub[r]=0.f;
    #pragma unroll
    for(int r=0;r<PACK;r++){
      if(r<count){
        const float4* p = (const float4*)(x + (start+r)*k + j*8);
        float4 a = p[0], b = p[1];
        float v = sub[r];
        v = __builtin_fmaf(a.x, w[0], v);
        v = __builtin_fmaf(a.y, w[1], v);
        v = __builtin_fmaf(a.z, w[2], v);
        v = __builtin_fmaf(a.w, w[3], v);
        v = __builtin_fmaf(b.x, w[4], v);
        v = __builtin_fmaf(b.y, w[5], v);
        v = __builtin_fmaf(b.z, w[6], v);
        v = __builtin_fmaf(b.w, w[7], v);
        sub[r] = v;
      }
    }
    float scale=e?__uint_as_float((unsigned)e<<23):0x1.0p-127f;
    #pragma unroll
    for(int r=0;r<PACK;r++) sums[r]=__builtin_fmaf(sub[r],scale,sums[r]);
  }
  #pragma unroll
  for(int r=0;r<PACK;r++){
    if(r<count){
      #pragma unroll
      for(int d=16;d;d>>=1) sums[r]+=__shfl_down(sums[r],d,32);
      if(!lane){
        float a=sums[r];
        if(!second){
          a=16.f*tanhf(fmaxf(a,0.f)*0.0625f);
          a*=a;
        }
        y[(start+r)*width+row]=a;
      }
    }
  }
}

extern "C" __global__ void expert_four(
  const unsigned char* bank, const int* spans, const float* x, float* y, int second, const unsigned char* escapes DT_DYN_ARGS) {
  expert_pack_body<4>(bank, spans, x, y, second, escapes DT_DYN_PASS);
}

extern "C" __global__ void expert_eight(
  const unsigned char* bank, const int* spans, const float* x, float* y, int second, const unsigned char* escapes DT_DYN_ARGS) {
  expert_pack_body<8>(bank, spans, x, y, second, escapes DT_DYN_PASS);
}

extern "C" __global__ void expert_sixteen(
  const unsigned char* bank, const int* spans, const float* x, float* y, int second, const unsigned char* escapes DT_DYN_ARGS) {
  expert_pack_body<16>(bank, spans, x, y, second, escapes DT_DYN_PASS);
}


// Tiled Flash prompt convolution. Read four BF16 samples directly, without a
// [tokens, channels, 4] FP32 product tensor or an expanded FP32 input copy.
extern "C" __global__ void causal_four_silu(
    const unsigned short *x,const float *coeff,float *result){
  constexpr int dim=DT_GDP_HEADS*704;
  int col=blockIdx.x*blockDim.x+threadIdx.x;
  int at=blockIdx.y*dim+col;
  float sum=0.f;
  #pragma unroll
  for(int j=0;j<4;j++){
    float a=__uint_as_float(((unsigned)x[at+j*dim])<<16);
    sum+=a*coeff[4*col+j];
  }
  result[at]=sum/(1.f+expf(-sum));
}

// Multi-channel GDP batch: each wave owns 4 value channels (2 blocks/head -> 4x fewer global q/k reads)
// with coalesced float4 LDS state staging (eliminating 256-byte strided state traffic).
// Grid: (DT_GDP_HEADS * 2, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void gdp_batch(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ decay,
    const float* __restrict__ previous, float* __restrict__ next, float* __restrict__ y,
    int n, int capture) {
  const int head = blockIdx.x >> 1;
  const int half = blockIdx.x & 1;
  const int ch_base = half * 32;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  __shared__ float s_st[128][33];
  const float* prev_h = previous + (long long)head * 8192 + ch_base;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx4 = tid + it * 256;
    int row = idx4 >> 3;
    int col = (idx4 & 7) << 2;
    float4 fv = *(const float4*)(prev_h + row * 64 + col);
    s_st[row][col + 0] = fv.x;
    s_st[row][col + 1] = fv.y;
    s_st[row][col + 2] = fv.z;
    s_st[row][col + 3] = fv.w;
  }
  __syncthreads();

  float s[4][4];
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    int col = wave * 4 + c;
    #pragma unroll
    for (int a = 0; a < 4; ++a) s[c][a] = s_st[lane + a * 32][col];
  }
  __syncthreads();

  const int ch0 = ch_base + wave * 4;
  for (int t = 0; t < n; ++t) {
    const int h = t * DT_GDP_HEADS + head;
    const float dec = decay[h];
    #pragma unroll
    for (int c = 0; c < 4; ++c)
      #pragma unroll
      for (int a = 0; a < 4; ++a) s[c][a] *= dec;

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int r = h * 3 + j;
      const float bval = beta[r];
      float key[4];
      #pragma unroll
      for (int a = 0; a < 4; ++a) key[a] = k[(long long)r * 128 + lane + a * 32];
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        float dot = 0.f;
        #pragma unroll
        for (int a = 0; a < 4; ++a) dot = __builtin_fmaf(key[a], s[c][a], dot);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor(dot, d, 32);
        float corr = (v[(long long)r * 64 + ch0 + c] - dot) * bval;
        #pragma unroll
        for (int a = 0; a < 4; ++a) s[c][a] = __builtin_fmaf(key[a], corr, s[c][a]);
      }
    }

    float qv[4];
    #pragma unroll
    for (int a = 0; a < 4; ++a) qv[a] = q[(long long)h * 128 + lane + a * 32];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      float res = 0.f;
      #pragma unroll
      for (int a = 0; a < 4; ++a) res = __builtin_fmaf(qv[a], s[c][a], res);
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) res += __shfl_down(res, d, 32);
      if (!lane) y[(long long)h * 64 + ch0 + c] = res;
    }

    if (capture || t == n - 1) {
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int col = wave * 4 + c;
        #pragma unroll
        for (int a = 0; a < 4; ++a) s_st[lane + a * 32][col] = s[c][a];
      }
      __syncthreads();
      float* dst_h = next + (long long)(capture ? t * DT_GDP_HEADS * 8192 : 0) + (long long)head * 8192 + ch_base;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx4 = tid + it * 256;
        int row = idx4 >> 3;
        int col = (idx4 & 7) << 2;
        float4 fv;
        fv.x = s_st[row][col + 0]; fv.y = s_st[row][col + 1];
        fv.z = s_st[row][col + 2]; fv.w = s_st[row][col + 3];
        *(float4*)(dst_h + row * 64 + col) = fv;
      }
      if (capture && t < n - 1) __syncthreads();
    }
  }
}
