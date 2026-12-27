// Native, tiled FlashAttention for NoPE MQA. All query heads share the K/V
// rows. Each workgroup reduces a sequence of 32-key tiles with online softmax.
// No attention matrix or expanded KV cache is written to global memory.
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

#define MAKE_ATTN(B) \
extern "C" __global__ void flash_##B(const float* q,const unsigned char* k,const unsigned char* v, \
 const int* ids,float* y,int nq,int nk,int step,int mode){ \
 attention_body<B>(q,k,v,ids,y,nq,nk,step,mode); \
}
MAKE_ATTN(16)
MAKE_ATTN(8)
MAKE_ATTN(4)
