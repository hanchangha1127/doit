// Prompt tiles.
// 1. Scalar exact path (`prefill_w1`/`prefill_w2`): preserves exact FP32 dot-product
//    and reduction order as expert_pack_body while caching PQ codebooks in LDS and
//    scalarizing group-32 scale reads across 4 lanes. Used for small spans, exact
//    validation, and gfx12 fallback.
// 2. RDNA3 WMMA path (`prefill_wmma_w1`/`prefill_wmma_w2`, gfx11): processes up to
//    48 routes per span using 16x16x16 BF16->FP32 matrix cores with split-half-wave
//    weight decoding and BF16 intermediate hidden states (matching dense FFN precision).
#if !DT_BITS || (DT_PQ && !DT_DYNAMIC)
template<bool SECOND>
__device__ __forceinline__ void prefill_rows(
    const unsigned char* __restrict__ bank, const int* __restrict__ spans,
    const void* __restrict__ x, float* __restrict__ y,
    const unsigned char* __restrict__ escapes, const int* __restrict__ pos) {
  constexpr int ROWS = 4, PACK = 8;
  constexpr int k = SECOND ? DT_HIDDEN : DT_LATENT;
  constexpr int width = SECOND ? DT_LATENT : DT_HIDDEN;
  static_assert(width % (ROWS * 8) == 0 && k % 256 == 0, "Unsupported expert tile");
  const int first = ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * ROWS;
  const int lane = threadIdx.x & 31;
  const int* span = spans + blockIdx.y * 3;
  const int start = span[1], count = span[2];
  if (count <= 0) return;
#if DT_PQ
  constexpr int half = SECOND ? HALF2 : HALF1;
  const unsigned char* rec = bank + (long long)span[0] * (HALF1 + HALF2) + (SECOND ? HALF1 : 0);
#if DT_B1 <= 8 && DT_B2 <= 8
  constexpr int b = SECOND ? DT_B2 : DT_B1;
  constexpr int book_n = 1 << b;
  constexpr unsigned mask = (1u << b) - 1;
  __shared__ float4 s_book[book_n > 0 ? book_n : 1];
  const float4* g_book = (const float4*)(dt_book + (SECOND ? DT_BOOK2 : 0));
  for (int i = threadIdx.x; i < book_n; i += 256) s_book[i] = g_book[i];
  __syncthreads();
  const unsigned char* idx_base = rec + N / 8;
#endif
#else
  constexpr int half = Q_HALF;
  const unsigned char* rec = bank + (long long)span[0] * (2 * Q_HALF) + (SECOND ? Q_HALF : 0);
  const float lut = decode4[lane & 15];
#endif
  float sums[ROWS][PACK] = {};
  int ids[PACK];
  #pragma unroll
  for (int r = 0; r < PACK; ++r) ids[r] = pos[start + min(r, count - 1)];
  #pragma unroll 1
  for (int j = lane; j < k / 8; j += 32) {
    float w[ROWS][8], scale[ROWS];
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) {
      const int unit = (first + i) * (k / 8) + j;
      int e = 0;
      if ((lane & 3) == 0) e = read_scale(rec, unit >> 2, escapes, half);
      e = __shfl(e, lane & ~3, 32);
      scale[i] = e ? __uint_as_float((unsigned)e << 23) : 0x1.0p-127f;
#if DT_PQ && DT_B1 <= 8 && DT_B2 <= 8
      unsigned id0 = 0, id1 = 0;
      if constexpr (b > 0) {
        const unsigned bit = (unsigned)unit * (2 * b);
        const unsigned word = *(const unsigned*)(idx_base + (bit >> 3));
        const unsigned val = word >> (bit & 7);
        id0 = val & mask;
        id1 = (val >> b) & mask;
      }
      const unsigned signs = rec[unit];
      float4 m0 = s_book[id0];
      float4 m1 = s_book[id1];
      w[i][0] = (signs & 1u)   ? -m0.x : m0.x;
      w[i][1] = (signs & 2u)   ? -m0.y : m0.y;
      w[i][2] = (signs & 4u)   ? -m0.z : m0.z;
      w[i][3] = (signs & 8u)   ? -m0.w : m0.w;
      w[i][4] = (signs & 16u)  ? -m1.x : m1.x;
      w[i][5] = (signs & 32u)  ? -m1.y : m1.y;
      w[i][6] = (signs & 64u)  ? -m1.z : m1.z;
      w[i][7] = (signs & 128u) ? -m1.w : m1.w;
#elif DT_PQ
      load8(rec, unit, e, SECOND, w[i], 0, 0, 0, 0);
#else
      const unsigned bw = ((const unsigned*)rec)[unit];
      #pragma unroll
      for (int t = 0; t < 8; ++t) w[i][t] = __shfl(lut, (bw >> (t * 4)) & 15, 32);
#endif
    }
    #pragma unroll
    for (int r = 0; r < PACK; ++r) {
      if (r >= count) break;
      float v[8];
      if constexpr (SECOND) {
        const float4* p = (const float4*)((const float*)x + (long long)(start + r) * k + j * 8);
        const float4 a = p[0], b4 = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b4.x; v[5] = b4.y; v[6] = b4.z; v[7] = b4.w;
      } else {
        const uint4 a = *(const uint4*)((const unsigned short*)x + (long long)(ids[r] / 10) * k + j * 8);
        v[0] = bf16_to_float(a.x & 0xffffu); v[1] = bf16_to_float(a.x >> 16);
        v[2] = bf16_to_float(a.y & 0xffffu); v[3] = bf16_to_float(a.y >> 16);
        v[4] = bf16_to_float(a.z & 0xffffu); v[5] = bf16_to_float(a.z >> 16);
        v[6] = bf16_to_float(a.w & 0xffffu); v[7] = bf16_to_float(a.w >> 16);
      }
      #pragma unroll
      for (int i = 0; i < ROWS; ++i) {
        float s = 0.f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) s = __builtin_fmaf(v[t], w[i][t], s);
        sums[i][r] = __builtin_fmaf(s, scale[i], sums[i][r]);
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < ROWS; ++i) {
    #pragma unroll
    for (int r = 0; r < PACK; ++r) {
      if (r >= count) break;
      float val = sums[i][r];
      #pragma unroll
      for (int d = 16; d; d >>= 1) val += __shfl_down(val, d, 32);
      if (!lane) {
        if constexpr (!SECOND) {
          val = 16.f * tanhf(fmaxf(val, 0.f) * 0.0625f);
          val *= val;
        }
        y[(long long)(SECOND ? ids[r] : start + r) * width + first + i] = val;
      }
    }
  }
}

extern "C" __global__ void prefill_w1(
    const unsigned char* bank, const int* spans, const void* x, float* y,
    const unsigned char* escapes, const int* pos) {
  prefill_rows<false>(bank, spans, x, y, escapes, pos);
}

extern "C" __global__ void prefill_w2(
    const unsigned char* bank, const int* spans, const void* x, float* y,
    const unsigned char* escapes, const int* pos) {
  prefill_rows<true>(bank, spans, x, y, escapes, pos);
}
#endif

#if DT_GFX == 11 && (!DT_BITS || (DT_PQ && !DT_DYNAMIC && DT_B1 <= 8 && DT_B2 <= 8))
template<bool SECOND>
__device__ __forceinline__ void prefill_wmma_p48(
    const unsigned char* __restrict__ bank, const int* __restrict__ spans,
    const void* __restrict__ x, void* __restrict__ y,
    const unsigned char* __restrict__ escapes, const int* __restrict__ pos) {
  constexpr int NTILES = 3;
  constexpr int PACK = NTILES * 16;
  constexpr int k = SECOND ? DT_HIDDEN : DT_LATENT;
  constexpr int width = SECOND ? DT_LATENT : DT_HIDDEN;
  static_assert(width % 128 == 0 && k % 32 == 0, "Unsupported WMMA expert tile");
  constexpr int G = k / 32;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rc = lane & 15;
  const int half_w = lane >> 4;
  const int row = (blockIdx.x * 8 + wave) * 16 + rc;

  const int* span = spans + blockIdx.y * 3;
  const int start = span[1], count = span[2];
  if (count <= 0) return;
  const int nt_lim = (count + 15) >> 4;

#if DT_PQ
  constexpr int half = SECOND ? HALF2 : HALF1;
  constexpr int b = SECOND ? DT_B2 : DT_B1;
  constexpr int book_n = 1 << b;
  constexpr unsigned mask = (1u << b) - 1;
  __shared__ ushort4 s_book[book_n > 0 ? book_n : 1];
  const float4* g_book = (const float4*)(dt_book + (SECOND ? DT_BOOK2 : 0));
  for (int i = tid; i < book_n; i += 256) {
    float4 fv = g_book[i];
    ushort4 bv;
    bv.x = float_to_bf16(fv.x);
    bv.y = float_to_bf16(fv.y);
    bv.z = float_to_bf16(fv.z);
    bv.w = float_to_bf16(fv.w);
    s_book[i] = bv;
  }
  const unsigned char* rec = bank + (long long)span[0] * (HALF1 + HALF2) + (SECOND ? HALF1 : 0);
  const unsigned char* idx_base = rec + N / 8;
#else
  constexpr int half = Q_HALF;
  const unsigned char* rec = bank + (long long)span[0] * (2 * Q_HALF) + (SECOND ? Q_HALF : 0);
  const int mag = lane & 7;
  unsigned short mv = (mag == 0) ? 0x0000u : (mag == 1) ? 0x3f00u : (mag == 2) ? 0x3f80u
                    : (mag == 3) ? 0x3fc0u : (mag == 4) ? 0x4000u : (mag == 5) ? 0x4040u
                    : (mag == 6) ? 0x4080u : 0x40c0u;
  const int lut_bf16 = (int)((lane & 8) ? (mv | 0x8000u) : mv);
#endif

  __shared__ uint4 s_ah[PACK][4];
  __shared__ int s_ids[PACK];
  if (tid < count) s_ids[tid] = pos[start + tid];
  __syncthreads();

  fp32x8 acc[NTILES];
  #pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) acc[nt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

  auto unpack_u4_2 = [](uint4 u0, uint4 u1) -> bf16x16 {
    bf16x16 a;
    a[0]=(short)(u0.x&0xffffu); a[1]=(short)(u0.x>>16); a[2]=(short)(u0.y&0xffffu); a[3]=(short)(u0.y>>16);
    a[4]=(short)(u0.z&0xffffu); a[5]=(short)(u0.z>>16); a[6]=(short)(u0.w&0xffffu); a[7]=(short)(u0.w>>16);
    a[8]=(short)(u1.x&0xffffu); a[9]=(short)(u1.x>>16); a[10]=(short)(u1.y&0xffffu); a[11]=(short)(u1.y>>16);
    a[12]=(short)(u1.z&0xffffu); a[13]=(short)(u1.z>>16); a[14]=(short)(u1.w&0xffffu); a[15]=(short)(u1.w>>16);
    return a;
  };

  const int load_lim = nt_lim * 64;
  for (int g = 0; g < G; ++g) {
    if (tid < load_lim) {
      int r = tid >> 2;
      int u = tid & 3;
      if (r < count) {
        const long long src_row = SECOND ? (long long)(start + r) : (long long)(s_ids[r] / 10);
        const uint4* xp = (const uint4*)((const unsigned short*)x + src_row * k + g * 32);
        s_ah[r][u] = xp[u];
      } else {
        s_ah[r][u] = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    const int gidx = row * G + g;
    int e = 0;
    if (!half_w) e = read_scale_g32(rec, gidx, escapes, half);
    e = __shfl(e, rc, 32);
    const float scale = e ? __uint_as_float((unsigned)e << 23) : 0x1.0p-127f;

    bf16x16 b_mine;
#if DT_PQ
    const unsigned short signs16 = ((const unsigned short*)rec)[gidx * 2 + half_w];
    const unsigned char* p = idx_base + (long long)gidx * b;
    unsigned long long lo = 0;
    if constexpr (b == 8) lo = *(const unsigned long long*)p;
    else if constexpr (b == 4) lo = *(const unsigned int*)p;
    else if constexpr (b == 2) lo = *(const unsigned short*)p;
    else if constexpr (b == 6) lo = (unsigned long long)(*(const unsigned int*)p) | ((unsigned long long)(*(const unsigned short*)(p + 4)) << 32);
    else if constexpr (b == 7) lo = (unsigned long long)(*(const unsigned int*)p) | ((unsigned long long)(*(const unsigned short*)(p + 4)) << 32) | ((unsigned long long)p[6] << 48);
    else if constexpr (b == 3) lo = *(const unsigned short*)p | ((unsigned)p[2] << 16);
    else if constexpr (b > 0) {
      #pragma unroll
      for (int kk = 0; kk < b; ++kk) lo |= ((unsigned long long)p[kk]) << (8 * kk);
    }
    const int q_off = half_w * 4;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      unsigned id = (b > 0) ? ((unsigned)(lo >> ((q_off + q) * b)) & mask) : 0u;
      ushort4 mv = s_book[id];
      unsigned sg = (signs16 >> (q * 4)) & 15u;
      b_mine[q * 4 + 0] = (short)(mv.x ^ ((sg & 1u) ? 0x8000u : 0u));
      b_mine[q * 4 + 1] = (short)(mv.y ^ ((sg & 2u) ? 0x8000u : 0u));
      b_mine[q * 4 + 2] = (short)(mv.z ^ ((sg & 4u) ? 0x8000u : 0u));
      b_mine[q * 4 + 3] = (short)(mv.w ^ ((sg & 8u) ? 0x8000u : 0u));
    }
#else
    const uint2 w2 = ((const uint2*)rec)[gidx * 2 + half_w];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      b_mine[t]     = (short)__shfl(lut_bf16, (int)((w2.x >> (4 * t)) & 15u), 16);
      b_mine[t + 8] = (short)__shfl(lut_bf16, (int)((w2.y >> (4 * t)) & 15u), 16);
    }
#endif
    bf16x16 b0, b1;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      unsigned pair = ((unsigned)(unsigned short)b_mine[t * 2]) | (((unsigned)(unsigned short)b_mine[t * 2 + 1]) << 16);
      unsigned other = __shfl_xor(pair, 16, 32);
      unsigned p0 = half_w ? other : pair;
      unsigned p1 = half_w ? pair : other;
      b0[t * 2] = (short)(p0 & 0xffffu); b0[t * 2 + 1] = (short)(p0 >> 16);
      b1[t * 2] = (short)(p1 & 0xffffu); b1[t * 2 + 1] = (short)(p1 >> 16);
    }

    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      if (nt * 16 < count) {
        int r_a = nt * 16 + rc;
        bf16x16 a0 = unpack_u4_2(s_ah[r_a][0], s_ah[r_a][1]);
        bf16x16 a1 = unpack_u4_2(s_ah[r_a][2], s_ah[r_a][3]);
        fp32x8 g_acc = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, g_acc);
        g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, g_acc);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[nt][i] = __builtin_fmaf(g_acc[i], scale, acc[nt][i]);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    if (nt * 16 < count) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int r = nt * 16 + i * 2 + half_w;
        if (r < count) {
          float val = acc[nt][i];
          if constexpr (!SECOND) {
            val = 16.f * tanhf(fmaxf(val, 0.f) * 0.0625f);
            val *= val;
            ((unsigned short*)y)[(long long)(start + r) * width + row] = float_to_bf16(val);
          } else {
            ((float*)y)[(long long)s_ids[r] * width + row] = val;
          }
        }
      }
    }
  }
}

extern "C" __global__ void prefill_wmma_w1(
    const unsigned char* bank, const int* spans, const void* x, void* y,
    const unsigned char* escapes, const int* pos) {
  prefill_wmma_p48<false>(bank, spans, x, y, escapes, pos);
}

extern "C" __global__ void prefill_wmma_w2(
    const unsigned char* bank, const int* spans, const void* x, void* y,
    const unsigned char* escapes, const int* pos) {
  prefill_wmma_p48<true>(bank, spans, x, y, escapes, pos);
}
#endif
