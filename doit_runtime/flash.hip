// Native, tiled FlashAttention for NoPE MQA. All query heads share the K/V
// rows. On RDNA3 (DT_GFX == 11), 16 query heads share every K/V tile via
// 2-term BF16-split WMMA (<1e-5 error) with Split-K FlashDecoding for low-query
// batches. Other targets fall back to the scalar FP32 32-key tiled path.
__device__ __forceinline__ float as_bf(const unsigned char *p,int i){
    return __uint_as_float((unsigned)((const unsigned short*)p)[i] << 16);
}

template<int B>
__device__ __forceinline__ float kv_value(const unsigned char *row,int channel){
    if constexpr(B==16) return as_bf(row,channel);
    unsigned u;
    if constexpr(B==8) u=row[channel];
    else u=(row[channel>>1] >> ((channel&1)*4)) & 15u;
    float scale=as_bf(row+256*B/8,channel>>5);
    if constexpr(B==4) return decode4[u]*scale;
    unsigned mag=u&127u;
    float value=mag<8u ? float(mag)*(1.f/512.f) : __uint_as_float((mag+960u)<<20);
    return (u&128u ? -value : value)*scale;
}

template<int B> __device__ __forceinline__ unsigned encode_fp(float val){
    unsigned sign=__float_as_uint(val)>>31;
    float a=fabsf(val);
    if constexpr(B==4){
        unsigned u=(a>.25f)+(a>=.75f)+(a>1.25f)+(a>=1.75f)+(a>2.5f)+(a>=3.5f)+(a>5.f);
        return (sign<<3)|u;
    }
    unsigned raw=__float_as_uint(fminf(a,448.f));
    unsigned u=a<.015625f ? (unsigned)__float2int_rn(a*512.f)
                           : ((raw+0x7ffffu+((raw>>20)&1u))>>20)-960u;
    return (sign<<7)|u;
}

// One wave per 32-value group. Scale bytes follow the packed row payload.
extern "C" __global__ void pack_fp_kv(
    const unsigned short* k, const unsigned short* v, unsigned char* out,
    int stride, int bits){
    int row=blockIdx.x, which=blockIdx.y, lane=threadIdx.x%32, g=threadIdx.x/32;
    const unsigned short* input=(which?v:k)+row*stride;
    float value=__uint_as_float(unsigned(input[threadIdx.x])<<16);
    float mx=fabsf(value);
    #pragma unroll
    for(int step=16;step;step>>=1) mx=fmaxf(mx,__shfl_xor(mx,step,32));
    unsigned raw=__float_as_uint(fmaxf(mx/(bits==8 ? 448.f:6.f),1e-30f));
    unsigned bf=(raw+0x7fffu+((raw>>16)&1u))>>16;
    float a=value/__uint_as_float(bf<<16);
    int payload=bits*32;
    unsigned char* dst=out+(row*2+which)*(payload+16);
    if(!lane) ((unsigned short*)(dst+payload))[g]=bf;
    if(bits==8) dst[threadIdx.x]=encode_fp<8>(a);
    else{
        unsigned u=encode_fp<4>(a);
        unsigned hi=__shfl_xor(u,1,32);
        if(!(lane&1)) dst[threadIdx.x/2]=u|(hi<<4);
    }
}

template<int B>
__device__ __forceinline__ void attention_body(
    const float* query, const unsigned char* keys, const unsigned char* values,
    const int* ids, float* output, int queries, int columns, int step, int mode){
    // mode 0 = dense, bottom-right causal alignment. 1 = indexed page.
    // mode 2 = gathered pages packed in query order, ids mark invalid entries.
    const int t=blockIdx.x/DT_MQA_HEADS;
    const int chan=threadIdx.x, lane=chan%32, wave=chan/32;
    const int length=mode ? columns : columns-queries+t+1;
    const float* q=query+blockIdx.x*256;
    float qr[8];
    #pragma unroll
    for(int d=0;d<8;d++) qr[d]=q[lane+32*d];
    __shared__ float scores[32];
    __shared__ int rows[32];
    float acc=0.f, denom=0.f, peak=-__builtin_inff();
    for(int base=0;base<length;base+=32){
        #pragma unroll
        for(int b=0;b<4;b++){
            int j=b*8+wave;
            int col=base+j;
            int row=col<length ? (mode ? ids[t*columns+col] : col) : -1;
            if(mode==2 && row>=0) row=t*columns+col;
            float dot=0.f;
            if(row>=0){
                const unsigned char *k=keys+((long long)row)*step;
                #pragma unroll
                for(int d=0;d<8;d++) dot=__builtin_fmaf(qr[d],kv_value<B>(k,lane+d*32),dot);
            }
            #pragma unroll
            for(int shift=16;shift>0;shift>>=1) dot+=__shfl_down(dot,shift,32);
            if(!lane){
                scores[j]=row>=0 ? dot*(1.f/16.f) : -__builtin_inff();
                rows[j]=row;
            }
        }
        __syncthreads();
        float logit=scores[lane];
        float new_peak=fmaxf(logit,peak);
        #pragma unroll
        for(int shift=16;shift>0;shift>>=1)
            new_peak=fmaxf(new_peak,__shfl_xor(new_peak,shift,32));
        if(new_peak!=-__builtin_inff()){
            float old=expf(peak-new_peak);
            float p=expf(logit-new_peak);
            float sum=p;
            #pragma unroll
            for(int shift=16;shift>0;shift>>=1) sum+=__shfl_xor(sum,shift,32);
            denom=denom*old+sum;
            peak=new_peak;
            acc*=old;
            #pragma unroll 4
            for(int j=0;j<32;j++){
                int row=rows[j];
                float weight=__shfl(p,j,32);
                if(row>=0) acc=__builtin_fmaf(weight,kv_value<B>(values+(long long)row*step,chan),acc);
            }
        }
        __syncthreads();
    }
    output[blockIdx.x*256+chan]=denom>0.f ? acc/denom : 0.f;
}

#if DT_GFX == 11 && (DT_MQA_HEADS % 16 == 0)
// 2-term BF16-split WMMA FlashAttention (16 heads/block, 8 waves/block = 256 threads).
// When SPLIT_K == false: Grid (nq * BPQ, 1, 1), writes normalized output directly.
// When SPLIT_K == true : Grid (nq * BPQ, nsplits, 1), writes partial acc + (peak, denom) for merge.
template<int B, bool SPLIT_K>
__device__ __forceinline__ void flash_wmma_body(
    const float* __restrict__ query, const unsigned char* __restrict__ keys,
    const unsigned char* __restrict__ values, const int* __restrict__ ids,
    float* __restrict__ output, float* __restrict__ part_meta,
    int queries, int columns, int step, int mode, int nsplits) {
  constexpr int WAVES = 8;
  constexpr int D_TILES = 2;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rc = lane & 15;
  const int half_w = lane >> 4;
  constexpr int BPQ = DT_MQA_HEADS / 16;
  const int t = blockIdx.x / BPQ;
  const int h_base = (blockIdx.x % BPQ) * 16;
  const int length = mode ? columns : columns - queries + t + 1;
  const int sp = SPLIT_K ? blockIdx.y : 0;
  int start = 0;
  int end = length;
  if constexpr (SPLIT_K) {
    const int chunk = ((length + nsplits - 1) / nsplits + 15) & ~15;
    start = sp * chunk;
    end = min(length, start + chunk);
    if (start >= end) {
      if (tid < 16) {
        long long m_off = (((long long)t * DT_MQA_HEADS + h_base + tid) * nsplits + sp) * 2;
        part_meta[m_off + 0] = -__builtin_inff();
        part_meta[m_off + 1] = 0.f;
      }
      return;
    }
  }
  const int d_start = wave * D_TILES * 16;

  __shared__ short s_qh[16][256];
  __shared__ short s_ql[16][256];
  __shared__ int s_has_qlo;
  if (tid == 0) s_has_qlo = 0;
  __syncthreads();
  int my_qlo = 0;
  for (int i = tid; i < 16 * 256; i += WAVES * 32) {
    int h = i >> 8;
    int d = i & 255;
    float qv = query[((long long)t * DT_MQA_HEADS + h_base + h) * 256 + d];
    unsigned short qh = float_to_bf16(qv);
    unsigned short ql = float_to_bf16(qv - bf16_to_float(qh));
    s_qh[h][d] = (short)qh;
    s_ql[h][d] = (short)ql;
    if (ql != 0) my_qlo = 1;
  }
  if (__any(my_qlo) && lane == 0) atomicOr(&s_has_qlo, 1);

  __shared__ short s_kv[16][256];
  __shared__ short s_kv_lo[B == 16 ? 1 : 16][B == 16 ? 1 : 256];
  __shared__ int s_rows[16];
  __shared__ float s_part[WAVES][16][16];
  __shared__ short s_ph[16][16];
  __shared__ short s_pl[16][16];
  __shared__ float s_old[16];
  __shared__ float s_denom[16];
  __shared__ float s_peak[16];

  if (tid < 16) {
    s_denom[tid] = 0.f;
    s_peak[tid] = -__builtin_inff();
  }
  fp32x8 acc[D_TILES];
  #pragma unroll
  for (int dt = 0; dt < D_TILES; ++dt) acc[dt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
  __syncthreads();
  const bool has_qlo = (s_has_qlo != 0);

  auto load_u4_16 = [](const short* ptr) -> bf16x16 {
    const uint4* p = (const uint4*)ptr;
    uint4 u0 = p[0], u1 = p[1];
    bf16x16 r;
    r[0]=(short)(u0.x&0xffffu); r[1]=(short)(u0.x>>16); r[2]=(short)(u0.y&0xffffu); r[3]=(short)(u0.y>>16);
    r[4]=(short)(u0.z&0xffffu); r[5]=(short)(u0.z>>16); r[6]=(short)(u0.w&0xffffu); r[7]=(short)(u0.w>>16);
    r[8]=(short)(u1.x&0xffffu); r[9]=(short)(u1.x>>16); r[10]=(short)(u1.y&0xffffu); r[11]=(short)(u1.y>>16);
    r[12]=(short)(u1.z&0xffffu); r[13]=(short)(u1.z>>16); r[14]=(short)(u1.w&0xffffu); r[15]=(short)(u1.w>>16);
    return r;
  };

  for (int base = start; base < end; base += 16) {
    if (tid < 16) {
      int col = base + tid;
      int row = col < end ? (mode ? ids[(long long)t * columns + col] : col) : -1;
      if (mode == 2 && row >= 0) row = t * columns + col;
      s_rows[tid] = row;
    }
    __syncthreads();

    if constexpr (B == 16) {
      for (int idx = tid; idx < 16 * 32; idx += WAVES * 32) {
        int j = idx >> 5;
        int u = idx & 31;
        int row = s_rows[j];
        ((uint4*)s_kv[j])[u] = (row >= 0) ? ((const uint4*)(keys + (long long)row * step))[u] : make_uint4(0,0,0,0);
      }
    } else {
      for (int idx = tid; idx < 16 * 256; idx += WAVES * 32) {
        int j = idx >> 8;
        int d = idx & 255;
        int row = s_rows[j];
        if (row >= 0) {
          float kv = kv_value<B>(keys + (long long)row * step, d);
          unsigned short kh = float_to_bf16(kv);
          s_kv[j][d] = (short)kh;
          s_kv_lo[j][d] = (short)float_to_bf16(kv - bf16_to_float(kh));
        } else {
          s_kv[j][d] = 0;
          s_kv_lo[j][d] = 0;
        }
      }
    }
    __syncthreads();

    fp32x8 sc = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
      int d0 = d_start + dt * 16;
      bf16x16 aqh = load_u4_16(&s_qh[rc][d0]);
      bf16x16 bkh = load_u4_16(&s_kv[rc][d0]);
      sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aqh, bkh, sc);
      bf16x16 aql;
      if (has_qlo) {
        aql = load_u4_16(&s_ql[rc][d0]);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aql, bkh, sc);
      }
      if constexpr (B != 16) {
        bf16x16 bkl = load_u4_16(&s_kv_lo[rc][d0]);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aqh, bkl, sc);
        if (has_qlo) sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aql, bkl, sc);
      }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_part[wave][i * 2 + half_w][rc] = sc[i];
    __syncthreads();

    int h = wave * 2 + half_w;
    int key_j = rc;
    float logit = -__builtin_inff();
    if (s_rows[key_j] >= 0) {
      float sum_s = 0.f;
      #pragma unroll
      for (int w = 0; w < WAVES; ++w) sum_s += s_part[w][h][key_j];
      logit = sum_s * (1.f / 16.f);
    }
    float prev_peak = s_peak[h];
    float new_peak = fmaxf(logit, prev_peak);
    #pragma unroll
    for (int sh = 8; sh > 0; sh >>= 1) new_peak = fmaxf(new_peak, __shfl_xor(new_peak, sh, 16));
    if (new_peak != -__builtin_inff()) {
      float old = expf(prev_peak - new_peak);
      float p = (s_rows[key_j] >= 0) ? expf(logit - new_peak) : 0.f;
      float sum_p = p;
      #pragma unroll
      for (int sh = 8; sh > 0; sh >>= 1) sum_p += __shfl_xor(sum_p, sh, 16);
      unsigned short ph = float_to_bf16(p);
      s_ph[h][key_j] = (short)ph;
      s_pl[h][key_j] = (short)float_to_bf16(p - bf16_to_float(ph));
      if (rc == 0) {
        s_old[h] = old;
        s_denom[h] = s_denom[h] * old + sum_p;
        s_peak[h] = new_peak;
      }
    } else {
      s_ph[h][key_j] = 0;
      s_pl[h][key_j] = 0;
      if (rc == 0) s_old[h] = 1.f;
    }
    __syncthreads();

    if constexpr (B == 16) {
      for (int idx = tid; idx < 16 * 32; idx += WAVES * 32) {
        int j = idx >> 5;
        int u = idx & 31;
        int row = s_rows[j];
        ((uint4*)s_kv[j])[u] = (row >= 0) ? ((const uint4*)(values + (long long)row * step))[u] : make_uint4(0,0,0,0);
      }
    } else {
      for (int idx = tid; idx < 16 * 256; idx += WAVES * 32) {
        int j = idx >> 8;
        int d = idx & 255;
        int row = s_rows[j];
        if (row >= 0) {
          float vv = kv_value<B>(values + (long long)row * step, d);
          unsigned short vh = float_to_bf16(vv);
          s_kv[j][d] = (short)vh;
          s_kv_lo[j][d] = (short)float_to_bf16(vv - bf16_to_float(vh));
        } else {
          s_kv[j][d] = 0;
          s_kv_lo[j][d] = 0;
        }
      }
    }
    __syncthreads();

    bf16x16 aph = load_u4_16(&s_ph[rc][0]);
    bf16x16 apl = load_u4_16(&s_pl[rc][0]);
    float old_h[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) old_h[i] = s_old[i * 2 + half_w];

    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
      int col = d_start + dt * 16 + rc;
      bf16x16 bvh;
      #pragma unroll
      for (int j = 0; j < 16; ++j) bvh[j] = s_kv[j][col];
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[dt][i] *= old_h[i];
      acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aph, bvh, acc[dt]);
      acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(apl, bvh, acc[dt]);
      if constexpr (B != 16) {
        bf16x16 bvl;
        #pragma unroll
        for (int j = 0; j < 16; ++j) bvl[j] = s_kv_lo[j][col];
        acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aph, bvl, acc[dt]);
        acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(apl, bvl, acc[dt]);
      }
    }
    __syncthreads();
  }

  if constexpr (SPLIT_K) {
    if (tid < 16) {
      long long m_off = (((long long)t * DT_MQA_HEADS + h_base + tid) * nsplits + sp) * 2;
      part_meta[m_off + 0] = s_peak[tid];
      part_meta[m_off + 1] = s_denom[tid];
    }
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
      int col = d_start + dt * 16 + rc;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int h = h_base + i * 2 + half_w;
        long long a_off = (((long long)t * DT_MQA_HEADS + h) * nsplits + sp) * 256 + col;
        output[a_off] = acc[dt][i];
      }
    }
  } else {
    float inv_d[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float d = s_denom[i * 2 + half_w];
      inv_d[i] = d > 0.f ? (1.f / d) : 0.f;
    }
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
      int col = d_start + dt * 16 + rc;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int h = h_base + i * 2 + half_w;
        output[((long long)t * DT_MQA_HEADS + h) * 256 + col] = acc[dt][i] * inv_d[i];
      }
    }
  }
}

extern "C" __global__ void flash_splitk_merge(
    const float* __restrict__ part_acc, const float* __restrict__ part_meta,
    float* __restrict__ output, int nsplits) {
  const int qh = blockIdx.x;
  const int d = threadIdx.x;
  float global_peak = -__builtin_inff();
  const float* mp = part_meta + (long long)qh * nsplits * 2;
  for (int s = 0; s < nsplits; ++s) {
    global_peak = fmaxf(global_peak, mp[s * 2 + 0]);
  }
  if (global_peak == -__builtin_inff()) {
    output[(long long)qh * 256 + d] = 0.f;
    return;
  }
  float acc = 0.f;
  float denom = 0.f;
  const float* ap = part_acc + (long long)qh * nsplits * 256;
  for (int s = 0; s < nsplits; ++s) {
    float p = mp[s * 2 + 0];
    float dn = mp[s * 2 + 1];
    if (dn > 0.f) {
      float w = expf(p - global_peak);
      denom += dn * w;
      acc = __builtin_fmaf(ap[(long long)s * 256 + d], w, acc);
    }
  }
  output[(long long)qh * 256 + d] = denom > 0.f ? acc / denom : 0.f;
}

#define MAKE_ATTN(B) \
extern "C" __global__ void flash_##B(const float* q,const unsigned char* k,const unsigned char* v, \
 const int* ids,float* y,int nq,int nk,int step,int mode){ \
 attention_body<B>(q,k,v,ids,y,nq,nk,step,mode); \
} \
extern "C" __global__ void flash_wmma_##B(const float* q,const unsigned char* k,const unsigned char* v, \
 const int* ids,float* y,int nq,int nk,int step,int mode){ \
 flash_wmma_body<B, false>(q,k,v,ids,y,nullptr,nq,nk,step,mode,1); \
} \
extern "C" __global__ void flash_splitk_##B(const float* q,const unsigned char* k,const unsigned char* v, \
 const int* ids,float* pa,float* pm,int nq,int nk,int step,int mode,int nsplits){ \
 flash_wmma_body<B, true>(q,k,v,ids,pa,pm,nq,nk,step,mode,nsplits); \
}
#else
#define MAKE_ATTN(B) \
extern "C" __global__ void flash_##B(const float* q,const unsigned char* k,const unsigned char* v, \
 const int* ids,float* y,int nq,int nk,int step,int mode){ \
 attention_body<B>(q,k,v,ids,y,nq,nk,step,mode); \
}
#endif
MAKE_ATTN(16)
MAKE_ATTN(8)
MAKE_ATTN(4)
