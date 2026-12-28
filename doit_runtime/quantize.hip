// Two subgroups share one byte containing their palette numbers.
// One of every 32 / (2 * G) threads also copies an unmodified E8M0 scale.
extern "C" __global__ void quantize(const unsigned char *raw, unsigned char *dst,
                                     const float *cost, const unsigned char *nearest) {
    constexpr int B = DT_BITS, G = 2 << B, N = 4096 * 768;
    constexpr int C = N * B / 8, P = N / (G * 2), S = N / 32;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    raw += (long long)h * (N / 2 + S);
    dst += (long long)h * (C + P + S);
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
    if constexpr (B==1) dst[i] = output[0];
    else {
        #pragma unroll
        for(int j=0;j<G*2*B/32;++j)
            ((unsigned*)dst)[i*(G*2*B/32)+j]=output[j];
    }
}
