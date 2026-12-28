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
#if DT_BITS
constexpr int N = DT_HIDDEN * DT_LATENT;
constexpr int C = N * DT_BITS / 8, G = 2 << DT_BITS;
constexpr int Q_HALF = C + N / (2*G) + N / 32 + (DT_BITS==1 ? 3*N/64 : 0);
#else
constexpr int Q_HALF = DT_HALF;
#endif

__device__ __forceinline__ void load8(const unsigned char *rec, int unit, float *w) {
#if DT_BITS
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

extern "C" __global__ void expert_linear(
  const unsigned char* bank, const int* slots, const float* x, float* y, int mode) {
  const int second = mode & 1;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  const int pair = blockIdx.y;
  const int k = second ? DT_HIDDEN : DT_LATENT;
  const int width = second ? DT_LATENT : DT_HIDDEN;
  const unsigned char* rec = bank + (long long)slots[pair]*(2*Q_HALF) + (second ? Q_HALF : 0);
  const unsigned char* sc = rec + Q_HALF - DT_HIDDEN*DT_LATENT/32 + row*(k/32);
  const float* v = x + (mode ? pair : pair/10)*k;
  float sum = 0;
  for (int j=lane; j<k/8; j+=32) {
    float w[8];
    load8(rec, row*(k/8)+j, w);
    float local = 0;
    #pragma unroll
    for(int t=0;t<8;t++) {
      local = __builtin_fmaf(v[j*8+t], w[t], local);
    }
    int e = sc[j/4];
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
// each decoded group for up to four adjacent routes to the same expert.
extern "C" __global__ void expert_four(
  const unsigned char* bank, const int* spans, const float* x, float* y, int second) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int lane = threadIdx.x % 32;
  const int* span = spans + blockIdx.y*3;
  int start=span[1], count=span[2];
  const int k = second ? DT_HIDDEN : DT_LATENT;
  const int width = second ? DT_LATENT : DT_HIDDEN;
  const unsigned char* rec = bank + (long long)span[0]*(2*Q_HALF) + (second ? Q_HALF : 0);
  const unsigned char* sc = rec + Q_HALF - DT_HIDDEN*DT_LATENT/32 + row*(k/32);
  float sums[4]={0,0,0,0};
  for(int j=lane; j<k/8; j+=32){
    float w[8];
    load8(rec, row*(k/8)+j, w);
    float sub[4]={0,0,0,0};
    #pragma unroll
    for(int t=0;t<8;t++){
      float a=w[t];
      #pragma unroll
      for(int r=0;r<4;r++){
        if(r<count) sub[r]=__builtin_fmaf(x[(start+r)*k+j*8+t],a,sub[r]);
      }
    }
    int e=sc[j/4];
    float scale=e?__uint_as_float((unsigned)e<<23):0x1.0p-127f;
    #pragma unroll
    for(int r=0;r<4;r++) sums[r]=__builtin_fmaf(sub[r],scale,sums[r]);
  }
  #pragma unroll
  for(int r=0;r<4;r++){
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
