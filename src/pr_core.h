// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Shared host/device ProRes primitives.
 *
 * Everything bit-exactness depends on lives here and is compiled for both the
 * CPU reference and the CUDA kernels: the 10-bit integer forward DCT
 * (jfdctint), the 10/12-bit simple IDCT used by FFmpeg's ProRes decoder, the
 * adaptive Rice/Exp-Golomb coder, the alpha run coder and the rate control
 * estimators. All arithmetic is integer; where FFmpeg relies on unsigned
 * wrap-around or int16 truncation this code does the same explicitly.
 *
 * Ported from FFmpeg (LGPL-2.1-or-later):
 *   libavcodec/jfdctint_template.c   (IJG, Thomas G. Lane)
 *   libavcodec/simple_idct_template.c (Michael Niedermayer et al.)
 *   libavcodec/proresenc_kostya.c    (Konstantin Shishkov, Anatoliy Wasserman)
 *   libavcodec/proresdec.c           (Maxim Poliakovski et al.)
 */
#pragma once

#include <stdint.h>

#if defined(__CUDACC__) || defined(__CUDA__)
#define PR_HD __host__ __device__ __forceinline__
#else
#define PR_HD inline
#endif

namespace nvpr {

enum {
    MAX_MBS_PER_SLICE = 8,
    TRELLIS_WIDTH = 16,
    MAX_PLANES = 4,
    FIRST_DC_CB = 0xB8,
    SCORE_LIMIT = 0x7fffffff / 2,
    MAX_SLICE_BLOCKS = MAX_MBS_PER_SLICE * 4,
};

// ---------------------------------------------------------------- helpers

PR_HD int pr_clz(uint32_t v)
{
#if defined(__CUDA_ARCH__)
    return __clz((int)v);
#else
    return v ? __builtin_clz(v) : 32;
#endif
}

// av_log2: floor(log2(v)), 0 for v == 0
PR_HD int pr_log2(uint32_t v) { return 31 - pr_clz(v | 1); }

PR_HD int pr_min(int a, int b) { return a < b ? a : b; }
PR_HD int pr_max(int a, int b) { return a > b ? a : b; }
PR_HD int pr_abs(int a) { return a < 0 ? -a : a; }
PR_HD int pr_clip(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Load through the read-only data cache on the GPU (data the running kernel
// never writes: tables, coefficients from an earlier kernel, the packet).
template <class T>
PR_HD T pr_ldg(const T* p)
{
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

PR_HD uint32_t pr_umulhi(uint32_t a, uint32_t b)
{
#if defined(__CUDA_ARCH__)
    return __umulhi(a, b);
#else
    return (uint32_t)(((uint64_t)a * b) >> 32);
#endif
}

// Exact division by a quantiser for numerators with |x| < 2^16, by a
// multiply instead of a hardware/software divide. With m = ceil(2^32 / d)
// and e = m * d - 2^32 < d, floor(x * m / 2^32) = floor(x / d) whenever
// x * e < 2^32, which holds for x < 2^16 and d <= 2^16. d == 1 uses m = 0.
// Results follow C semantics: the quotient truncates towards zero.
// Coefficients are int16 and DC values minus 0x4000 lie in
// [-49152, 16383], so every numerator the coder divides is in range.
struct QDiv {
    uint32_t m, d;
    int neg;
    PR_HD void init(int div)
    {
        neg = div < 0;
        d = (uint32_t)(neg ? -div : div);
        m = d > 1 ? 0xffffffffu / d + 1 : 0;
    }
    // |x| / |d| for 0 <= ax < 2^16
    PR_HD uint32_t uquot(uint32_t ax) const { return m ? pr_umulhi(ax, m) : ax; }
    // x / d
    PR_HD int quot(int x) const
    {
        uint32_t q = uquot((uint32_t)pr_abs(x));
        return ((x < 0) != (neg != 0)) ? -(int)q : (int)q;
    }
    // |x| % d (prores_ks takes the remainder of the absolute value)
    PR_HD int abs_rem(int x) const
    {
        uint32_t ax = (uint32_t)pr_abs(x);
        return (int)(ax - uquot(ax) * d);
    }
};

// Codebook tables (proresdata.c) as switches so they need no memory on device.
PR_HD uint32_t dc_codebook(int i)
{
    switch (i) {
    case 0: return 0x04;
    case 1: case 2: return 0x28;
    case 3: case 4: return 0x4D;
    default: return 0x70;
    }
}

PR_HD uint32_t run_to_cb(int i)
{
    switch (i) {
    case 0: case 1: return 0x06;
    case 2: case 3: return 0x05;
    case 4: return 0x04;
    case 5: case 6: case 7: case 8: return 0x29;
    case 15: return 0x4C;
    default: return 0x28;
    }
}

PR_HD uint32_t lev_to_cb(int i)
{
    switch (i) {
    case 0: return 0x04;
    case 1: return 0x0A;
    case 2: return 0x05;
    case 3: return 0x06;
    case 4: return 0x04;
    case 9: return 0x4C;
    default: return 0x28;
    }
}

// ---------------------------------------------------------------- bit I/O

// MSB-first writer. Output bytes are stored one at a time, so a stream may
// start at any byte offset (the GPU writes straight into the final packet).
struct BitWriter {
    uint8_t* buf;
    uint32_t cap;
    uint32_t pos;
    uint64_t acc;
    int nbits;
    int over;

    PR_HD void init(uint8_t* b, uint32_t c)
    {
        buf = b; cap = c; pos = 0; acc = 0; nbits = 0; over = 0;
    }
    PR_HD void emit(uint32_t byte)
    {
        if (pos < cap) buf[pos] = (uint8_t)byte;
        else over = 1;
        pos++;
    }
    // n in [0, 32]; only the low n bits of v are written (put_bits/put_sbits)
    PR_HD void put(int n, uint32_t v)
    {
        if (n <= 0) return;
        if (n < 32) v &= (1u << n) - 1;
        acc = (acc << n) | v;
        nbits += n;
        while (nbits >= 8) {
            nbits -= 8;
            emit((uint32_t)(acc >> nbits) & 0xff);
        }
    }
    PR_HD void flush()
    {
        if (nbits > 0) emit((uint32_t)(acc << (8 - nbits)) & 0xff);
        nbits = 0;
    }
    PR_HD uint32_t bits() const { return pos * 8 + nbits; }
};

// Counts bits only; same interface as BitWriter.
struct BitCounter {
    uint32_t n = 0;
    PR_HD void put(int len, uint32_t) { if (len > 0) n += (uint32_t)len; }
    PR_HD void flush() { n = (n + 7) & ~7u; }
    PR_HD uint32_t bits() const { return n; }
};

// MSB-first reader; bits past the end read as zero.
struct BitReader {
    const uint8_t* buf;
    uint32_t size;      // bytes
    uint32_t next;      // next byte to load
    uint32_t pos;       // bits consumed
    uint64_t cache;     // left aligned
    int cbits;

    PR_HD void init(const uint8_t* b, uint32_t bytes)
    {
        buf = b; size = bytes; next = 0; pos = 0; cache = 0; cbits = 0;
        refill();
    }
    PR_HD void refill()
    {
        while (cbits <= 56) {
            uint64_t byte = next < size ? pr_ldg(buf + next) : 0;
            next++;
            cache |= byte << (56 - cbits);
            cbits += 8;
        }
    }
    PR_HD uint32_t show32() const { return (uint32_t)(cache >> 32); }
    PR_HD void skip(int n)
    {
        cache <<= n;
        cbits -= n;
        pos += (uint32_t)n;
        refill();
    }
    // n in [1, 25]
    PR_HD uint32_t get(int n)
    {
        uint32_t v = (uint32_t)(cache >> (64 - n));
        skip(n);
        return v;
    }
    PR_HD uint32_t get1() { return get(1); }
    PR_HD int left() const { return (int)(size * 8) - (int)pos; }
};

// ---------------------------------------------------------------- FDCT

// ff_jpeg_fdct_islow_10 (BITS_IN_JSAMPLE 10, CONST_BITS 13, PASS1_BITS 1,
// OUT_SHIFT 2). One 8-sample row, in place.
#define PR_FIX_0_298631336 2446u
#define PR_FIX_0_390180644 3196u
#define PR_FIX_0_541196100 4433u
#define PR_FIX_0_765366865 6270u
#define PR_FIX_0_899976223 7373u
#define PR_FIX_1_175875602 9633u
#define PR_FIX_1_501321110 12299u
#define PR_FIX_1_847759065 15137u
#define PR_FIX_1_961570560 16069u
#define PR_FIX_2_053119869 16819u
#define PR_FIX_2_562915447 20995u
#define PR_FIX_3_072711026 25172u

PR_HD int pr_descale(uint32_t x, int n) { return ((int)x + (1 << (n - 1))) >> n; }

// Generic 1-D pass on elements d[0], d[s], ..., d[7s]. `row` selects pass 1
// (scaled by 2^PASS1_BITS) or pass 2 (descaled by OUT_SHIFT).
PR_HD void fdct_1d(int16_t* d, int s, bool row)
{
    const int CONST_BITS = 13, PASS1_BITS = 1, OUT_SHIFT = 2;
    int tmp0 = d[0 * s] + d[7 * s];
    int tmp7 = d[0 * s] - d[7 * s];
    int tmp1 = d[1 * s] + d[6 * s];
    int tmp6 = d[1 * s] - d[6 * s];
    int tmp2 = d[2 * s] + d[5 * s];
    int tmp5 = d[2 * s] - d[5 * s];
    int tmp3 = d[3 * s] + d[4 * s];
    int tmp4 = d[3 * s] - d[4 * s];

    int tmp10 = tmp0 + tmp3;
    int tmp13 = tmp0 - tmp3;
    int tmp11 = tmp1 + tmp2;
    int tmp12 = tmp1 - tmp2;

    const int sh = row ? CONST_BITS - PASS1_BITS : CONST_BITS + OUT_SHIFT;
    if (row) {
        d[0 * s] = (int16_t)((tmp10 + tmp11) * (1 << PASS1_BITS));
        d[4 * s] = (int16_t)((tmp10 - tmp11) * (1 << PASS1_BITS));
    } else {
        d[0 * s] = (int16_t)pr_descale((uint32_t)(tmp10 + tmp11), OUT_SHIFT);
        d[4 * s] = (int16_t)pr_descale((uint32_t)(tmp10 - tmp11), OUT_SHIFT);
    }

    uint32_t z1 = (uint32_t)(tmp12 + tmp13) * PR_FIX_0_541196100;
    d[2 * s] = (int16_t)pr_descale(z1 + (uint32_t)tmp13 * PR_FIX_0_765366865, sh);
    d[6 * s] = (int16_t)pr_descale(z1 + (uint32_t)tmp12 * (0u - PR_FIX_1_847759065), sh);

    z1 = (uint32_t)(tmp4 + tmp7);
    uint32_t z2 = (uint32_t)(tmp5 + tmp6);
    uint32_t z3 = (uint32_t)(tmp4 + tmp6);
    uint32_t z4 = (uint32_t)(tmp5 + tmp7);
    uint32_t z5 = (z3 + z4) * PR_FIX_1_175875602;

    uint32_t t4 = (uint32_t)tmp4 * PR_FIX_0_298631336;
    uint32_t t5 = (uint32_t)tmp5 * PR_FIX_2_053119869;
    uint32_t t6 = (uint32_t)tmp6 * PR_FIX_3_072711026;
    uint32_t t7 = (uint32_t)tmp7 * PR_FIX_1_501321110;
    z1 = z1 * (0u - PR_FIX_0_899976223);
    z2 = z2 * (0u - PR_FIX_2_562915447);
    z3 = z3 * (0u - PR_FIX_1_961570560);
    z4 = z4 * (0u - PR_FIX_0_390180644);

    z3 += z5;
    z4 += z5;

    d[7 * s] = (int16_t)pr_descale(t4 + z1 + z3, sh);
    d[5 * s] = (int16_t)pr_descale(t5 + z2 + z4, sh);
    d[3 * s] = (int16_t)pr_descale(t6 + z2 + z3, sh);
    d[1 * s] = (int16_t)pr_descale(t7 + z1 + z4, sh);
}

PR_HD void fdct_row(int16_t* row) { fdct_1d(row, 1, true); }
PR_HD void fdct_col(int16_t* col) { fdct_1d(col, 8, false); }

PR_HD void fdct_block(int16_t* b)
{
    for (int i = 0; i < 8; i++) fdct_row(b + i * 8);
    for (int i = 0; i < 8; i++) fdct_col(b + i);
}

// ---------------------------------------------------------------- IDCT

// simple_idct_template.c parameter sets used by proresdsp.c
struct Idct10 { // BIT_DEPTH 10 with EXTRA_SHIFT, row extra_shift = 2
    static constexpr uint32_t W1 = 22725, W2 = 21407, W3 = 19265, W4 = 16384,
                              W5 = 12873, W6 = 8867, W7 = 4520;
    static constexpr int ROW_SHIFT = 13, COL_SHIFT = 18, DC_SHIFT = 1, EXTRA = 2;
    static constexpr int MAXV = (1 << 10) - 4 - 1;
};
struct Idct12 { // BIT_DEPTH 12, extra_shift = 0
    static constexpr uint32_t W1 = 45451, W2 = 42813, W3 = 38531, W4 = 32767,
                              W5 = 25746, W6 = 17734, W7 = 9041;
    static constexpr int ROW_SHIFT = 16, COL_SHIFT = 17, DC_SHIFT = -1, EXTRA = 0;
    static constexpr int MAXV = (1 << 12) - 4 - 1;
};

template <class P>
PR_HD void idct_row(int16_t* row)
{
    if (!(row[1] | row[2] | row[3] | row[4] | row[5] | row[6] | row[7])) {
        uint32_t temp;
        if (P::DC_SHIFT - P::EXTRA >= 0)
            temp = (uint32_t)(row[0] * (1 << (P::DC_SHIFT - P::EXTRA >= 0 ? P::DC_SHIFT - P::EXTRA : 0))) & 0xffff;
        else
            temp = (uint32_t)((row[0] + (1 << (P::EXTRA - P::DC_SHIFT - 1))) >> (P::EXTRA - P::DC_SHIFT)) & 0xffff;
        int16_t v = (int16_t)temp;
        for (int i = 0; i < 8; i++) row[i] = v;
        return;
    }
    const int sh = P::ROW_SHIFT + P::EXTRA;
    uint32_t r0 = (uint32_t)(int)row[0], r1 = (uint32_t)(int)row[1], r2 = (uint32_t)(int)row[2],
             r3 = (uint32_t)(int)row[3], r4 = (uint32_t)(int)row[4], r5 = (uint32_t)(int)row[5],
             r6 = (uint32_t)(int)row[6], r7 = (uint32_t)(int)row[7];
    uint32_t a0 = P::W4 * r0 + (1u << (sh - 1));
    uint32_t a1 = a0, a2 = a0, a3 = a0;
    a0 += P::W2 * r2;
    a1 += P::W6 * r2;
    a2 -= P::W6 * r2;
    a3 -= P::W2 * r2;

    uint32_t b0 = P::W1 * r1 + P::W3 * r3;
    uint32_t b1 = P::W3 * r1 - P::W7 * r3;
    uint32_t b2 = P::W5 * r1 - P::W1 * r3;
    uint32_t b3 = P::W7 * r1 - P::W5 * r3;

    a0 += P::W4 * r4 + P::W6 * r6;
    a1 += (0u - P::W4) * r4 - P::W2 * r6;
    a2 += (0u - P::W4) * r4 + P::W2 * r6;
    a3 += P::W4 * r4 - P::W6 * r6;

    b0 += P::W5 * r5 + P::W7 * r7;
    b1 += (0u - P::W1) * r5 - P::W5 * r7;
    b2 += P::W7 * r5 + P::W3 * r7;
    b3 += P::W3 * r5 - P::W1 * r7;

    row[0] = (int16_t)((int)(a0 + b0) >> sh);
    row[7] = (int16_t)((int)(a0 - b0) >> sh);
    row[1] = (int16_t)((int)(a1 + b1) >> sh);
    row[6] = (int16_t)((int)(a1 - b1) >> sh);
    row[2] = (int16_t)((int)(a2 + b2) >> sh);
    row[5] = (int16_t)((int)(a2 - b2) >> sh);
    row[3] = (int16_t)((int)(a3 + b3) >> sh);
    row[4] = (int16_t)((int)(a3 - b3) >> sh);
}

// Column pass on col[0], col[8], ... col[56].
template <class P>
PR_HD void idct_col(int16_t* col)
{
    const int sh = P::COL_SHIFT;
    uint32_t c1 = (uint32_t)(int)col[8], c2 = (uint32_t)(int)col[16], c3 = (uint32_t)(int)col[24],
             c4 = (uint32_t)(int)col[32], c5 = (uint32_t)(int)col[40], c6 = (uint32_t)(int)col[48],
             c7 = (uint32_t)(int)col[56];
    uint32_t a0 = P::W4 * (uint32_t)(col[0] + (int)((1u << (sh - 1)) / P::W4));
    uint32_t a1 = a0, a2 = a0, a3 = a0;
    a0 += P::W2 * c2;
    a1 += P::W6 * c2;
    a2 += (0u - P::W6) * c2;
    a3 += (0u - P::W2) * c2;

    uint32_t b0 = P::W1 * c1, b1 = P::W3 * c1, b2 = P::W5 * c1, b3 = P::W7 * c1;
    b0 += P::W3 * c3;
    b1 += (0u - P::W7) * c3;
    b2 += (0u - P::W1) * c3;
    b3 += (0u - P::W5) * c3;

    a0 += P::W4 * c4;
    a1 += (0u - P::W4) * c4;
    a2 += (0u - P::W4) * c4;
    a3 += P::W4 * c4;

    b0 += P::W5 * c5;
    b1 += (0u - P::W1) * c5;
    b2 += P::W7 * c5;
    b3 += P::W3 * c5;

    a0 += P::W6 * c6;
    a1 += (0u - P::W2) * c6;
    a2 += P::W2 * c6;
    a3 += (0u - P::W6) * c6;

    b0 += P::W7 * c7;
    b1 += (0u - P::W5) * c7;
    b2 += P::W3 * c7;
    b3 += (0u - P::W1) * c7;

    col[0] = (int16_t)((int)(a0 + b0) >> sh);
    col[8] = (int16_t)((int)(a1 + b1) >> sh);
    col[16] = (int16_t)((int)(a2 + b2) >> sh);
    col[24] = (int16_t)((int)(a3 + b3) >> sh);
    col[32] = (int16_t)((int)(a3 - b3) >> sh);
    col[40] = (int16_t)((int)(a2 - b2) >> sh);
    col[48] = (int16_t)((int)(a1 - b1) >> sh);
    col[56] = (int16_t)((int)(a0 - b0) >> sh);
}

// Dequantise one coefficient as prores_idct_{10,12} does (int16 product).
PR_HD int16_t dequant(int16_t level, int16_t qm) { return (int16_t)((int)level * (int)qm); }

// Scaled quantiser entry: the decoder keeps qmat * qscale in int16.
PR_HD int16_t scaled_qmat(uint8_t base, int qscale) { return (int16_t)((int)base * qscale); }

// prores slice header qscale mapping
PR_HD int map_qscale(int q)
{
    q = pr_clip(q, 1, 224);
    return q > 128 ? (q - 96) << 2 : q;
}

// Full block: dequantise, IDCT, bias, clip. `b` holds levels on input and
// clipped samples on output. bits is 10 or 12.
PR_HD void idct_put_block(int16_t* b, const uint8_t* qbase, int qscale, int bits)
{
    for (int i = 0; i < 64; i++) b[i] = dequant(b[i], scaled_qmat(pr_ldg(qbase + i), qscale));
    if (bits == 10) {
        for (int i = 0; i < 8; i++) idct_row<Idct10>(b + i * 8);
        for (int i = 0; i < 8; i++) {
            b[i] = (int16_t)(b[i] + 8192);
            idct_col<Idct10>(b + i);
        }
        for (int i = 0; i < 64; i++) b[i] = (int16_t)pr_clip(b[i], 4, Idct10::MAXV);
    } else {
        for (int i = 0; i < 8; i++) idct_row<Idct12>(b + i * 8);
        for (int i = 0; i < 8; i++) {
            b[i] = (int16_t)(b[i] + 8192);
            idct_col<Idct12>(b + i);
        }
        for (int i = 0; i < 64; i++) b[i] = (int16_t)pr_clip(b[i], 4, Idct12::MAXV);
    }
}

// ---------------------------------------------------------------- VLC

template <class W>
PR_HD void encode_vlc(W& pb, uint32_t codebook, int val)
{
    uint32_t switch_bits = (codebook & 3) + 1;
    uint32_t rice_order = codebook >> 5;
    uint32_t exp_order = (codebook >> 2) & 7;
    int switch_val = (int)(switch_bits << rice_order);

    if (val >= switch_val) {
        val -= switch_val - (1 << exp_order);
        int exponent = pr_log2((uint32_t)val);
        pb.put(exponent - (int)exp_order + (int)switch_bits, 0);
        pb.put(exponent + 1, (uint32_t)val);
    } else {
        int exponent = val >> rice_order;
        if (exponent) pb.put(exponent, 0);
        pb.put(1, 1);
        if (rice_order) pb.put((int)rice_order, (uint32_t)val);
    }
}

PR_HD int estimate_vlc(uint32_t codebook, int val)
{
    uint32_t switch_bits = (codebook & 3) + 1;
    uint32_t rice_order = codebook >> 5;
    uint32_t exp_order = (codebook >> 2) & 7;
    int switch_val = (int)(switch_bits << rice_order);

    if (val >= switch_val) {
        val -= switch_val - (1 << exp_order);
        int exponent = pr_log2((uint32_t)val);
        return exponent * 2 - (int)exp_order + (int)switch_bits + 1;
    }
    return (val >> rice_order) + (int)rice_order + 1;
}

PR_HD int get_sign(int x) { return x >> 31; }
PR_HD int make_code(int x) { return (int)((uint32_t)x * 2u) ^ get_sign(x); }

// Quantiser entry of position k at scale q, as prores_ks builds it.
PR_HD int qm_at(const uint8_t* mat, int k, int q) { return (int16_t)(pr_ldg(mat + k) * q); }

template <class W>
PR_HD void encode_dcs(W& pb, const int16_t* blocks, int blocks_per_slice, int scale)
{
    QDiv qd;
    qd.init(scale);
    int codebook = 5;
    int prev_dc = qd.quot(pr_ldg(blocks) - 0x4000);
    encode_vlc(pb, FIRST_DC_CB, make_code(prev_dc));
    int sign = 0;
    blocks += 64;
    for (int i = 1; i < blocks_per_slice; i++, blocks += 64) {
        int dc = qd.quot(pr_ldg(blocks) - 0x4000);
        int delta = dc - prev_dc;
        int new_sign = get_sign(delta);
        delta = (delta ^ sign) - sign;
        int code = make_code(delta);
        encode_vlc(pb, dc_codebook(codebook), code);
        codebook = pr_min(code, 6);
        sign = new_sign;
        prev_dc = dc;
    }
}

template <class W>
PR_HD void encode_acs(W& pb, const int16_t* blocks, int blocks_per_slice, const uint8_t* scan,
                      const uint8_t* mat, int q)
{
    int prev_run = 4, prev_level = 2, run = 0;
    int max_coeffs = blocks_per_slice << 6;
    for (int i = 1; i < 64; i++) {
        int k = pr_ldg(scan + i);
        QDiv qd;
        qd.init(qm_at(mat, k, q));
        for (int idx = k; idx < max_coeffs; idx += 64) {
            int level = qd.quot(pr_ldg(blocks + idx));
            if (level) {
                int abs_level = pr_abs(level);
                encode_vlc(pb, run_to_cb(prev_run), run);
                encode_vlc(pb, lev_to_cb(prev_level), abs_level - 1);
                pb.put(1, (uint32_t)get_sign(level));
                prev_run = pr_min(run, 15);
                prev_level = pr_min(abs_level, 9);
                run = 0;
            } else {
                run++;
            }
        }
    }
}

// One DCT plane of a slice: DC then AC, byte aligned at the end.
template <class W>
PR_HD void encode_plane(W& pb, const int16_t* blocks, int blocks_per_slice, const uint8_t* scan,
                        const uint8_t* mat, int q)
{
    encode_dcs(pb, blocks, blocks_per_slice, qm_at(mat, 0, q));
    encode_acs(pb, blocks, blocks_per_slice, scan, mat, q);
    pb.flush();
}

// estimate_dcs, including prores_ks's double count of block 1's error.
PR_HD int estimate_dcs(int* error, const int16_t* blocks, int blocks_per_slice, int scale)
{
    QDiv qd;
    qd.init(scale);
    int codebook = 5;
    int prev_dc = qd.quot(pr_ldg(blocks) - 0x4000);
    int bits = estimate_vlc(FIRST_DC_CB, make_code(prev_dc));
    int sign = 0;
    blocks += 64;
    *error += qd.abs_rem(pr_ldg(blocks) - 0x4000);
    for (int i = 1; i < blocks_per_slice; i++, blocks += 64) {
        const int v = pr_ldg(blocks) - 0x4000;
        int dc = qd.quot(v);
        *error += qd.abs_rem(v);
        int delta = dc - prev_dc;
        int new_sign = get_sign(delta);
        delta = (delta ^ sign) - sign;
        int code = make_code(delta);
        bits += estimate_vlc(dc_codebook(codebook), code);
        codebook = pr_min(code, 6);
        sign = new_sign;
        prev_dc = dc;
    }
    return bits;
}

PR_HD int estimate_acs(int* error, const int16_t* blocks, int blocks_per_slice, const uint8_t* scan,
                       const uint8_t* mat, int q)
{
    int prev_run = 4, prev_level = 2, run = 0, bits = 0;
    int max_coeffs = blocks_per_slice << 6;
    for (int i = 1; i < 64; i++) {
        int k = pr_ldg(scan + i);
        QDiv qd;
        qd.init(qm_at(mat, k, q));
        for (int idx = k; idx < max_coeffs; idx += 64) {
            const int v = pr_ldg(blocks + idx);
            int level = qd.quot(v);
            *error += qd.abs_rem(v);
            if (level) {
                int abs_level = pr_abs(level);
                bits += estimate_vlc(run_to_cb(prev_run), run);
                bits += estimate_vlc(lev_to_cb(prev_level), abs_level - 1) + 1;
                prev_run = pr_min(run, 15);
                prev_level = pr_min(abs_level, 9);
                run = 0;
            } else {
                run++;
            }
        }
    }
    return bits;
}

// Bits of one plane at quantiser q, aligned to bytes (also its exact size).
PR_HD int estimate_plane(int* error, const int16_t* blocks, int blocks_per_slice,
                         const uint8_t* scan, const uint8_t* mat, int q)
{
    int bits = estimate_dcs(error, blocks, blocks_per_slice, qm_at(mat, 0, q));
    bits += estimate_acs(error, blocks, blocks_per_slice, scan, mat, q);
    return (bits + 7) & ~7;
}

// ---------------------------------------------------------------- alpha

PR_HD int alpha_wrap_diff(int cur, int prev, int abits, int dsize)
{
    int diff = (int)((uint32_t)(cur - prev) & ((1u << abits) - 1));
    if (diff >= (1 << abits) - dsize) diff -= 1 << abits;
    return diff;
}

template <class W>
PR_HD void put_alpha_diff(W& pb, int cur, int prev, int abits)
{
    const int dbits = (abits == 8) ? 4 : 7;
    const int dsize = 1 << (dbits - 1);
    int diff = alpha_wrap_diff(cur, prev, abits, dsize);
    if (diff < -dsize || diff > dsize || !diff) {
        pb.put(1, 1);
        pb.put(abits, (uint32_t)diff);
    } else {
        pb.put(1, 0);
        pb.put(dbits - 1, (uint32_t)(pr_abs(diff) - 1));
        pb.put(1, diff < 0);
    }
}

template <class W>
PR_HD void put_alpha_run(W& pb, int run)
{
    if (run) {
        pb.put(1, 0);
        if (run < 0x10) pb.put(4, (uint32_t)run);
        else pb.put(15, (uint32_t)run);
    } else {
        pb.put(1, 1);
    }
}

// fetch(i) returns the i-th alpha value of the slice (16 rows of
// 16*mbs samples, row major), already scaled to abits.
template <class W, class F>
PR_HD void encode_alpha(W& pb, int num_coeffs, int abits, const F& fetch)
{
    const int mask = (1 << abits) - 1;
    int prev = mask, idx = 0, run = 0;
    int cur = fetch(idx++);
    put_alpha_diff(pb, cur, prev, abits);
    prev = cur;
    do {
        cur = fetch(idx++);
        if (cur != prev) {
            put_alpha_run(pb, run);
            put_alpha_diff(pb, cur, prev, abits);
            prev = cur;
            run = 0;
        } else {
            run++;
        }
    } while (idx < num_coeffs);
    put_alpha_run(pb, run);
    pb.flush();
}

PR_HD int est_alpha_diff(int cur, int prev, int abits)
{
    const int dbits = (abits == 8) ? 4 : 7;
    const int dsize = 1 << (dbits - 1);
    int diff = alpha_wrap_diff(cur, prev, abits, dsize);
    if (diff < -dsize || diff > dsize || !diff) return abits + 1;
    return dbits + 1;
}

// prores_ks's estimate (omits the final run code when the run is zero).
template <class F>
PR_HD int estimate_alpha(int num_coeffs, int abits, const F& fetch)
{
    const int mask = (1 << abits) - 1;
    int prev = mask, idx = 0, run = 0;
    int cur = fetch(idx++);
    int bits = est_alpha_diff(cur, prev, abits);
    prev = cur;
    do {
        cur = fetch(idx++);
        if (cur != prev) {
            if (!run) bits++;
            else if (run < 0x10) bits += 4;
            else bits += 15;
            bits += est_alpha_diff(cur, prev, abits);
            prev = cur;
            run = 0;
        } else {
            run++;
        }
    } while (idx < num_coeffs);
    if (run) bits += run < 0x10 ? 4 : 15;
    return bits;
}

// Source alpha (10-bit) to the coded precision, as get_alpha_data does.
PR_HD int alpha_from10(int v, int abits) { return abits == 8 ? (v >> 2) : (((v << 6) | (v >> 4)) & 0xffff); }

// ---------------------------------------------------------------- decoding

PR_HD bool decode_codeword(BitReader& br, uint32_t codebook, uint32_t* out)
{
    uint32_t buf = br.show32();
    uint32_t switch_bits = codebook & 3;
    uint32_t rice_order = codebook >> 5;
    uint32_t exp_order = (codebook >> 2) & 7;
    uint32_t q = 31 - (uint32_t)pr_log2(buf);

    if (q > switch_bits) {
        uint32_t bits = exp_order - switch_bits + (q << 1);
        if (bits > 31) return false;
        *out = (buf >> (32 - bits)) - (1u << exp_order) + ((switch_bits + 1) << rice_order);
        br.skip((int)bits);
    } else if (rice_order) {
        uint32_t bits = q + 1 + rice_order;
        *out = (q << rice_order) + ((buf >> (32 - bits)) & ((1u << rice_order) - 1));
        br.skip((int)bits);
    } else {
        *out = q;
        br.skip((int)q + 1);
    }
    return true;
}

// Block stride is 64; out must be cleared.
PR_HD bool decode_dcs(BitReader& br, int16_t* out, int blocks_per_slice)
{
    uint32_t code;
    if (!decode_codeword(br, FIRST_DC_CB, &code)) return false;
    int16_t prev_dc = (int16_t)((int)(code >> 1) ^ -(int)(code & 1));
    out[0] = prev_dc;
    out += 64;
    code = 5;
    int sign = 0;
    for (int i = 1; i < blocks_per_slice; i++, out += 64) {
        if (!decode_codeword(br, dc_codebook((int)(code < 6u ? code : 6u)), &code)) return false;
        if (code) sign ^= -(int)(code & 1);
        else sign = 0;
        prev_dc = (int16_t)((uint32_t)(int)prev_dc + ((((code + 1) >> 1) ^ (uint32_t)sign) - (uint32_t)sign));
        out[0] = prev_dc;
    }
    return true;
}

PR_HD bool decode_acs(BitReader& br, int16_t* out, int blocks_per_slice, const uint8_t* scan)
{
    int log2_block_count = pr_log2((uint32_t)blocks_per_slice);
    uint32_t run = 4, level = 2;
    uint32_t max_coeffs = 64u << log2_block_count;
    uint32_t block_mask = (uint32_t)blocks_per_slice - 1;

    for (uint32_t pos = block_mask;;) {
        int left_bits = br.left();
        if (left_bits <= 0 || (left_bits < 32 && !(br.show32() >> (32 - left_bits)))) break;

        if (!decode_codeword(br, run_to_cb((int)(run < 15u ? run : 15u)), &run)) return false;
        pos += run + 1;
        if (pos >= max_coeffs) return false;

        if (!decode_codeword(br, lev_to_cb((int)(level < 9u ? level : 9u)), &level)) return false;
        level += 1;

        uint32_t i = pos >> log2_block_count;
        int sign = -(int)br.get1();
        out[((pos & block_mask) << 6) + pr_ldg(scan + i)] = (int16_t)(int)((level ^ (uint32_t)sign) - (uint32_t)sign);
    }
    return true;
}

PR_HD int alpha_to_precision(int v, int num_bits, int precision)
{
    if (num_bits == 16) return precision == 10 ? (v >> 6) : (v >> 4);
    return precision == 10 ? ((v << 2) | (v >> 6)) : ((v << 4) | (v >> 4));
}

// unpack_alpha; store(i, value) receives values at the output precision.
template <class S>
PR_HD void decode_alpha(BitReader& br, int num_coeffs, int num_bits, int precision, const S& store)
{
    const int mask = (1 << num_bits) - 1;
    int idx = 0, alpha_val = mask;
    do {
        do {
            int val;
            if (br.get1()) {
                val = (int)br.get(num_bits);
            } else {
                val = (int)br.get(num_bits == 16 ? 7 : 4);
                int sign = val & 1;
                val = (val + 2) >> 1;
                if (sign) val = -val;
            }
            alpha_val = (alpha_val + val) & mask;
            store(idx++, alpha_to_precision(alpha_val, num_bits, precision));
            if (idx >= num_coeffs) break;
        } while (br.left() > 0 && br.get1());
        int val = (int)br.get(4);
        if (!val) val = (int)br.get(11);
        if (idx + val > num_coeffs) val = num_coeffs - idx;
        int out = alpha_to_precision(alpha_val, num_bits, precision);
        for (int i = 0; i < val; i++) store(idx++, out);
    } while (idx < num_coeffs);
}

// ---------------------------------------------------------------- geometry

// Position of block b inside a macroblock (prores_ks / proresdec order).
PR_HD void block_offset(int bpm, bool is_chroma, int b, int* dx, int* dy)
{
    if (!is_chroma) { *dx = (b & 1) * 8; *dy = (b >> 1) * 8; }
    else if (bpm == 2) { *dx = 0; *dy = b * 8; }
    else { *dx = (b >> 1) * 8; *dy = (b & 1) * 8; }
}

// Field line offset and field height for one macroblock row, as
// prores_ks's encode_slice/find_slice_quant compute them.
PR_HD void field_params(int height, int ppf, int tff, int picture, int mb_y, int* line_add,
                        int* picture_height)
{
    int la = 0;
    if (ppf == 2) la = picture ^ !tff;
    if ((mb_y << 4) * ppf + la >= height) la = 0;
    *line_add = la;
    *picture_height = (height - la + ppf - 1) / ppf;
}

} // namespace nvpr
