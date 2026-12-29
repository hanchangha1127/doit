// Prompt tiles. One wave reuses each activation load for four output rows,
// and reuses each weight decode for up to eight routes to the same expert.
// Keep the same FP32 dot-product and reduction order as expert_pack_body.
// W1 reads the original BF16 token, W2 writes the original route position.
// Only the intermediate activation is indexed in expert order.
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
  const int lane = threadIdx.x % 32;
  const int* span = spans + blockIdx.y * 3;
  const int start = span[1], count = span[2];
#if DT_PQ
  constexpr int half = SECOND ? HALF2 : HALF1;
  const unsigned char* rec = bank + (long long)span[0] * (HALF1 + HALF2) + (SECOND ? HALF1 : 0);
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
  for (int j = lane; j < k/8; j += 32) {
    float w[ROWS][8], scale[ROWS];
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) {
      const int unit = (first + i) * (k/8) + j;
      const int e = read_scale(rec, unit/4, escapes, half);
#if DT_PQ
      load8(rec, unit, e, SECOND, w[i], 0, 0, 0, 0);
#else
      const unsigned b = ((const unsigned*)rec)[unit];
      #pragma unroll
      for (int t = 0; t < 8; ++t) w[i][t] = __shfl(lut, (b >> (t*4)) & 15, 32);
#endif
      scale[i] = e ? __uint_as_float((unsigned)e << 23) : 0x1.0p-127f;
    }
    #pragma unroll
    for (int r = 0; r < PACK; ++r) {
      if (r >= count) continue;
      float v[8];
      if (SECOND) {
        const float4* p = (const float4*)((const float*)x + (start+r)*k + j*8);
        const float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
      } else {
        const uint4 a = *(const uint4*)((const unsigned short*)x + (ids[r]/10)*k + j*8);
        v[0] = bf16_to_float(a.x); v[1] = bf16_to_float(a.x >> 16);
        v[2] = bf16_to_float(a.y); v[3] = bf16_to_float(a.y >> 16);
        v[4] = bf16_to_float(a.z); v[5] = bf16_to_float(a.z >> 16);
        v[6] = bf16_to_float(a.w); v[7] = bf16_to_float(a.w >> 16);
      }
      #pragma unroll
      for (int i = 0; i < ROWS; ++i) {
        float s = 0;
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
      #pragma unroll
      for (int d = 16; d; d >>= 1) sums[i][r] += __shfl_down(sums[i][r], d, 32);
      if (!lane && r < count) {
        float a = sums[i][r];
        if (!SECOND) {
          a = 16.f * tanhf(fmaxf(a, 0.f) * 0.0625f);
          a *= a;
        }
        y[(SECOND ? ids[r] : start + r)*width + first + i] = a;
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
