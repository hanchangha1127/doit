// Two subgroups share one byte containing their palette numbers.
// One of every 32 / (2 * G) threads also copies an unmodified E8M0 scale.
extern "C" __global__ void quantize(const unsigned char *raw, unsigned char *dst,
                                     const float *cost, const unsigned char *nearest) {
    constexpr int B = DT_BITS, G = 2 << B, N = 4096 * 768;
    constexpr int C = N * B / 8, P = N / (G * 2), S = N / 32;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    raw += (long long)h * (N / 2 + S);
    dst += (long long)h * (C + P + S + (B==1 ? S : 0));
#if DT_BITS == 1
    // Preserve individual signs. Fit a shared 5-bit magnitude vector per four
    // values, with the extra selector bit packed into a separate bit plane.
    const unsigned short *src = (const unsigned short*)raw;
    unsigned lo=0, high=0;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        unsigned x=src[i*8+j];
        unsigned id=nearest[x];
        lo |= (id&15) << (j*4);
        high |= (id>>4) << j;
    }
    unsigned signs=0;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        unsigned word=((const unsigned*)raw)[4*i+j];
        #pragma unroll
        for (int t=0;t<8;t++) signs |= ((word>>(4*t+3))&1) << (8*j+t);
    }
    ((unsigned*)dst)[i]=signs;
    ((unsigned*)(dst+C))[i]=lo;
    dst[C+P+i]=high;
    dst[C+P+S+i]=raw[N/2+i];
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
