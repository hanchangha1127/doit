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

extern "C" __global__ void dense_act(const unsigned short* a, unsigned short* b, long long n) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float x = __uint_as_float((unsigned)a[idx] << 16);
  float y = tanhf(fmaxf(x, 0.f) * 0.0625f);
  float s = __fmul_rn(y, 16.f);
  float v = __fmul_rn(s, s);
  b[idx] = float_to_bf16(v);
}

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

// Each wave owns a value channel and retains its recurrent row for the entire chunk.
extern "C" __global__ void gdp_batch(
    const float* q, const float* k, const float* v, const float* beta,
    const float* decay, const float* previous, float* next, float* y, int n, int capture) {
  int id = (blockDim.x*blockIdx.x + threadIdx.x)/32;
  int channel = id%64, head = id/64, lane = threadIdx.x%32;
  int state = head*8192 + lane*64 + channel;
  float s[4];
  #pragma unroll
  for(int a=0;a<4;a++) s[a] = previous[state+a*2048];
  for(int t=0;t<n;t++){
    int h = t*DT_GDP_HEADS+head;
    #pragma unroll
    for(int a=0;a<4;a++) s[a]*=decay[h];
    #pragma unroll
    for(int j=0;j<3;j++){
      int r=h*3+j;
      float key[4], dot=0.f;
      #pragma unroll
      for(int a=0;a<4;a++){
        key[a]=k[r*128 + lane + a*32];
        dot=__builtin_fmaf(key[a],s[a],dot);
      }
      #pragma unroll
      for(int d=16;d>0;d>>=1) dot+=__shfl_xor(dot,d,32);
      float correction=(v[r*64+channel]-dot)*beta[r];
      #pragma unroll
      for(int a=0;a<4;a++) s[a]=__builtin_fmaf(key[a],correction,s[a]);
    }
    float result=0;
    #pragma unroll
    for(int a=0;a<4;a++) result=__builtin_fmaf(q[h*128+lane+a*32],s[a],result);
    #pragma unroll
    for(int d=16;d>0;d>>=1) result+=__shfl_down(result,d,32);
    if(!lane)y[h*64+channel]=result;
    // Short verification batches retain a state per accepted input. For a long
    // prompt the only state stored is the last one, independent of prompt length.
    if (capture || t == n-1) {
      const int dst = (capture ? t*DT_GDP_HEADS*8192 : 0) + state;
      #pragma unroll
      for(int a=0;a<4;a++) next[dst+a*2048]=s[a];
    }
  }
}
