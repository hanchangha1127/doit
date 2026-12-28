// Two subgroups share one byte containing their palette numbers.
// One of every 32 / (2 * G) threads also copies an unmodified E8M0 scale.
extern "C" __global__ void quantize(const unsigned char *raw, unsigned char *dst,
                                     const float *cost, const unsigned char *nearest) {
    constexpr int B = DT_BITS, G = 2 << B, N = 4096 * 768;
    constexpr int C = N * B / 8, P = N / (G * 2), S = N / 32;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    raw += (long long)h * (N / 2 + S);
    dst += (long long)h * (C + P + S + (B==1 ? S + S/2 : 0));
#if DT_BITS == 1
    // Eight pairs, each using the better half of the magnitude codebook.
    const unsigned short *src = (const unsigned short*)raw;
    unsigned table=0;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        unsigned a=src[16*i+2*j], b=src[16*i+2*j+1];
        int alt = (cost[2*a+1]+cost[2*b+1]) < (cost[2*a]+cost[2*b]);
        table |= alt<<j;
        unsigned u=nearest[2*a+alt], v=nearest[2*b+alt];
        dst[C+8*i+j]=(u&15) | ((v&15)<<4);
        unsigned pair=(u>>4) | ((v>>4)<<1);
        unsigned word=a | (b<<16);
        unsigned signs=0;
        #pragma unroll
        for (int t=0;t<8;t++) signs |= ((word>>(4*t+3))&1) << t;
        dst[8*i+j]=signs;
        table |= pair << (8+2*j);
    }
    dst[C+P+2*i]=table>>8;
    dst[C+P+2*i+1]=table>>16;
    dst[C+P+S+i]=table;
    dst[C+P+S+S/2+2*i]=raw[N/2+2*i];
    dst[C+P+S+S/2+2*i+1]=raw[N/2+2*i+1];
#else
    if (i < S) dst[C+P+i] = raw[N/2+i];
    unsigned selectors = 0;
    unsigned int output[3] = {};
    #pragma unroll
    for (int side = 0; side < 2; ++side) {
        const unsigned char *p = raw + i * G + side * (G / 2);
        int x[G];
        #pragma unroll
        for(int j = 0; j < G; ++j) x[j] = p[j/2] >> (4 * (j%2)) & 15;
        float least = 1.0e20f;
        int id = 0;
        #pragma unroll 4
        for(int a=0; a<16; ++a) {
            float loss = 0;
            #pragma unroll
            for(int j=0; j<G; ++j) loss += cost[16*a+x[j]];
            if(loss < least) { least = loss; id = a; }
        }
        selectors |= id << (side*4);
        #pragma unroll
        for(int j=0; j<G; ++j) {
            const int bit=(side*G+j)*B;
            const unsigned v=nearest[16*id+x[j]];
            output[bit/32] |= v << (bit%32);
            if (bit%32+B>32) output[bit/32+1] |= v >> (32-bit%32);
        }
    }
    dst[C+i] = selectors;
    {
        #pragma unroll
        for(int j=0;j<G*2*B/32;++j)
            ((unsigned*)dst)[i*(G*2*B/32)+j]=output[j];
    }
#endif
}
