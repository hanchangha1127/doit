// Pack native sign-magnitude groups into two dim4 vector-quantized indices.
// Each thread owns four 8-weight units, so its b-bit index stream is byte aligned.
extern "C" __global__ void pq_encode(const unsigned char *raw, const unsigned short *lookup,
                                     unsigned char *out) {
#ifndef DT_N
#define DT_N (4096 * 768)
#endif
    constexpr int N = DT_N, units = N / 8;
    constexpr int H1 = units + DT_B1 * units / 4 + DT_SCALE;
    constexpr int H2 = units + DT_B2 * units / 4 + DT_SCALE;
    constexpr int D1 = H1 - DT_SCALE, D2 = H2 - DT_SCALE, OUT = D1 + D2;
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    const int expert = h >> 1, second = h & 1;
    const int b = second ? DT_B2 : DT_B1;
    const unsigned char *src = raw + (long long)h * (N / 2 + N / 32) + (long long)group * 16;
    unsigned char *dst = out + (long long)expert * OUT + (second ? D1 : 0);
    const unsigned short *lut = lookup + second * 4096;
    unsigned long long lo = 0;
    unsigned int hi = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned word = ((const unsigned*)src)[j];
        unsigned key0 = 0, key1 = 0, signs = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            unsigned x = (word >> (4 * t)) & 15;
            key0 |= (x & 7) << (3 * t);
            signs |= ((x >> 3) & 1) << t;
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            unsigned x = (word >> (4 * (t + 4))) & 15;
            key1 |= (x & 7) << (3 * t);
            signs |= ((x >> 3) & 1) << (t + 4);
        }
        const unsigned id0 = lut[key0], id1 = lut[key1];
        const int unit = group * 4 + j;
        dst[unit] = (unsigned char)signs;
        if (b) {
            const unsigned long long val = id0 | (id1 << b);
            const int bit = j * 2 * b;
            if (bit < 64) {
                lo |= val << bit;
                if (bit > 42) hi |= (unsigned)(val >> (64 - bit));
            } else hi |= (unsigned)(val << (bit - 64));
        }
    }
    if (b) {
        unsigned char *index = dst + units + group * b;
        #pragma unroll 12
        for (int k = 0; k < 12; ++k)
            if (k < b) index[k] = k < 8 ? (unsigned char)(lo >> (8 * k)) : (unsigned char)(hi >> (8 * (k - 8)));
    }
}
