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

// Full unrolling of short fixed loops (keeps small arrays in registers).
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__clang__)
#define PR_UNROLL _Pragma("unroll")
#elif defined(__GNUC__)
#define PR_UNROLL _Pragma("GCC unroll 8")
#else
#define PR_UNROLL
#endif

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

// Codebook tables (proresdata.c), one byte per entry packed four to a
// word, so they need no memory and no branches on the device (a switch
// becomes a table in global memory there: a dependent load per lookup).
PR_HD uint32_t pick_cb(int i, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
{
    const uint32_t w = i < 8 ? (i < 4 ? w0 : w1) : (i < 12 ? w2 : w3);
    return (w >> ((i & 3) * 8)) & 0xff;
}

// 0: 0x04, 1-2: 0x28, 3-4: 0x4D, 5 and up: 0x70
PR_HD uint32_t dc_codebook(int i)
{
    return pick_cb(i < 7 ? i : 7, 0x4D282804u, 0x7070704Du, 0, 0);
}

// 0-1: 0x06, 2-3: 0x05, 4: 0x04, 5-8: 0x29, 15: 0x4C, else 0x28
PR_HD uint32_t run_to_cb(int i)
{
    return i > 15 ? 0x28u : pick_cb(i, 0x05050606u, 0x29292904u, 0x28282829u, 0x4C282828u);
}

// 0: 0x04, 1: 0x0A, 2: 0x05, 3: 0x06, 4: 0x04, 9: 0x4C, else 0x28
PR_HD uint32_t lev_to_cb(int i)
{
    return i > 11 ? 0x28u : pick_cb(i, 0x06050A04u, 0x28282804u, 0x28284C28u, 0);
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
#ifdef __CUDA_ARCH__
        prefetch();
#endif
        refill();
    }
    // Device: the aligned word at buf + next, loaded as soon as the one
    // before it is taken, so that its latency is spent decoding the cached
    // bits.
    uint32_t nw;
    bool have;
#ifdef __CUDA_ARCH__
    PR_HD void prefetch()
    {
        have = next + 4 <= size && (((uintptr_t)buf + next) & 3) == 0;
        if (have) nw = __ldg(reinterpret_cast<const uint32_t*>(buf + next));
    }
#endif
    PR_HD void refill()
    {
#ifdef __CUDA_ARCH__
        // Device: keep at least 33 bits (all show32 and get need), taking
        // whole aligned 32-bit words where possible. A byte at a time made
        // the entropy decoder's serial chain, one thread per slice plane,
        // several loads per codeword long.
        while (cbits <= 32) {
            if (have) {
                cache |= (uint64_t)__byte_perm(nw, 0, 0x0123) << (32 - cbits);
                next += 4;
                cbits += 32;
            } else {
                uint64_t byte = next < size ? pr_ldg(buf + next) : 0;
                next++;
                cache |= byte << (56 - cbits);
                cbits += 8;
            }
            prefetch();
        }
#else
        while (cbits <= 56) {
            uint64_t byte = next < size ? pr_ldg(buf + next) : 0;
            next++;
            cache |= byte << (56 - cbits);
            cbits += 8;
        }
#endif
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

// The codeword encode_vlc writes, as one (length, value) pair: *len bits in
// all, of which only the low bits of the return value can be set (the
// Exp-Golomb prefix is zeros). The value has at most 18 significant bits
// for val < 2^17, even when *len is over 32. The GPU's warp coder places
// codewords this way; prores_tests checks it against encode_vlc.
PR_HD uint32_t vlc_codeword(uint32_t codebook, int val, int* len)
{
    uint32_t switch_bits = (codebook & 3) + 1;
    uint32_t rice_order = codebook >> 5;
    uint32_t exp_order = (codebook >> 2) & 7;
    int switch_val = (int)(switch_bits << rice_order);

    if (val >= switch_val) {
        val -= switch_val - (1 << exp_order);
        int exponent = pr_log2((uint32_t)val);
        *len = exponent * 2 - (int)exp_order + (int)switch_bits + 1;
        return (uint32_t)val;
    }
    *len = (val >> rice_order) + (int)rice_order + 1;
    return (1u << rice_order) | ((uint32_t)val & ((1u << rice_order) - 1));
}

PR_HD int get_sign(int x) { return x >> 31; }
PR_HD int make_code(int x) { return (int)((uint32_t)x * 2u) ^ get_sign(x); }

// Quantiser entry of position k at scale q, as prores_ks builds it.
PR_HD int qm_at(const uint8_t* mat, int k, int q) { return (int16_t)(pr_ldg(mat + k) * q); }

// Coefficient layouts of one plane of a slice. at(b, k) is coefficient k
// (raster order within the 8x8 block) of block b.
// BlockMajor: 64 coefficients per block, block after block (FFmpeg's order,
// the CPU backend).
// load8(b0, k, m, v) fills v[t] = at(b0 + t, k) for t < m (m >= 1); the
// coder reads 8 blocks at a time so the loads are issued together.
struct BlockMajor {
    const int16_t* p;
    PR_HD int at(int b, int k) const { return pr_ldg(p + b * 64 + k); }
    PR_HD void load8(int b0, int k, int m, int* v) const
    {
        PR_UNROLL
        for (int t = 0; t < 8; t++) v[t] = t < m ? at(b0 + t, k) : 0;
    }
};
// ScanMajor: coefficient k of every block of the slot together, n blocks
// per slot (the CUDA backend). The coder walks coefficient k across all
// blocks, so this layout reads memory in order.
struct ScanMajor {
    const int16_t* p;
    int n;
    PR_HD int at(int b, int k) const { return pr_ldg(p + k * n + b); }
    PR_HD void load8(int b0, int k, int m, int* v) const
    {
        const int16_t* r = p + k * n + b0;
#if defined(__CUDA_ARCH__)
        if (m >= 8 && ((uintptr_t)r & 15) == 0) {
            const uint4 w = __ldg((const uint4*)r);
            const uint32_t ws[4] = { w.x, w.y, w.z, w.w };
            PR_UNROLL
            for (int t = 0; t < 4; t++) {
                v[2 * t] = (int16_t)(ws[t] & 0xffff);
                v[2 * t + 1] = (int16_t)(ws[t] >> 16);
            }
            return;
        }
#endif
        PR_UNROLL
        for (int t = 0; t < 8; t++) v[t] = t < m ? pr_ldg(r + t) : 0;
    }
};

template <class W, class C>
PR_HD void encode_dcs(W& pb, const C& c, int blocks_per_slice, int scale)
{
    QDiv qd;
    qd.init(scale);
    int codebook = 5;
    int prev_dc = qd.quot(c.at(0, 0) - 0x4000);
    encode_vlc(pb, FIRST_DC_CB, make_code(prev_dc));
    int sign = 0;
    for (int i = 1; i < blocks_per_slice; i++) {
        int dc = qd.quot(c.at(i, 0) - 0x4000);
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

template <class W, class C>
PR_HD void encode_acs(W& pb, const C& c, int blocks_per_slice, const uint8_t* scan,
                      const uint8_t* mat, int q)
{
    int prev_run = 4, prev_level = 2, run = 0;
    for (int i = 1; i < 64; i++) {
        int k = pr_ldg(scan + i);
        QDiv qd;
        qd.init(qm_at(mat, k, q));
        for (int b = 0; b < blocks_per_slice; b++) {
            int level = qd.quot(c.at(b, k));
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
template <class W, class C>
PR_HD void encode_plane(W& pb, const C& c, int blocks_per_slice, const uint8_t* scan,
                        const uint8_t* mat, int q)
{
    encode_dcs(pb, c, blocks_per_slice, qm_at(mat, 0, q));
    encode_acs(pb, c, blocks_per_slice, scan, mat, q);
    pb.flush();
}

template <class W>
PR_HD void encode_plane(W& pb, const int16_t* blocks, int blocks_per_slice, const uint8_t* scan,
                        const uint8_t* mat, int q)
{
    encode_plane(pb, BlockMajor{ blocks }, blocks_per_slice, scan, mat, q);
}

// estimate_dcs, including prores_ks's double count of block 1's error.
template <class C>
PR_HD int estimate_dcs(int* error, const C& c, int blocks_per_slice, int scale)
{
    QDiv qd;
    qd.init(scale);
    int codebook = 5;
    int prev_dc = qd.quot(c.at(0, 0) - 0x4000);
    int bits = estimate_vlc(FIRST_DC_CB, make_code(prev_dc));
    int sign = 0;
    *error += qd.abs_rem(c.at(1, 0) - 0x4000);
    for (int i = 1; i < blocks_per_slice; i++) {
        const int v = c.at(i, 0) - 0x4000;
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

template <class C>
PR_HD int estimate_acs(int* error, const C& c, int blocks_per_slice, const uint8_t* scan,
                       const uint8_t* mat, int q)
{
    int prev_run = 4, prev_level = 2, run = 0, bits = 0;
    for (int i = 1; i < 64; i++) {
        int k = pr_ldg(scan + i);
        QDiv qd;
        qd.init(qm_at(mat, k, q));
        for (int b0 = 0; b0 < blocks_per_slice; b0 += 8) {
            int v[8];
            const int m = blocks_per_slice - b0;
            c.load8(b0, k, m, v);
            PR_UNROLL
            for (int t = 0; t < 8; t++) {
                if (t >= m) break;
                // level = v / d truncated, |v| % d the error (prores_ks
                // takes the remainder of the absolute value)
                const uint32_t ax = (uint32_t)pr_abs(v[t]);
                const uint32_t uq = qd.uquot(ax);
                *error += (int)(ax - uq * qd.d);
                if (uq) {
                    bits += estimate_vlc(run_to_cb(prev_run), run);
                    bits += estimate_vlc(lev_to_cb(prev_level), (int)uq - 1) + 1;
                    prev_run = pr_min(run, 15);
                    prev_level = pr_min((int)uq, 9);
                    run = 0;
                } else {
                    run++;
                }
            }
        }
    }
    return bits;
}

// Bits of one plane at quantiser q, aligned to bytes (also its exact size).
template <class C>
PR_HD int estimate_plane(int* error, const C& c, int blocks_per_slice, const uint8_t* scan,
                         const uint8_t* mat, int q)
{
    int bits = estimate_dcs(error, c, blocks_per_slice, qm_at(mat, 0, q));
    bits += estimate_acs(error, c, blocks_per_slice, scan, mat, q);
    return (bits + 7) & ~7;
}

PR_HD int estimate_plane(int* error, const int16_t* blocks, int blocks_per_slice,
                         const uint8_t* scan, const uint8_t* mat, int q)
{
    return estimate_plane(error, BlockMajor{ blocks }, blocks_per_slice, scan, mat, q);
}

// A lower bound on estimate_plane(.., q), much cheaper to compute: the
// exact DC bits plus, per nonzero AC coefficient, one bit of run code, a
// sign bit and the shortest codeword of its level over every level
// codebook (level_bits_min). When the bound exceeds a budget, the estimate
// does too.
//
// bound_plane_upto(.., q) bounds estimate_plane(.., q') for every q' <= q at
// once: a level at q is at most the level at every smaller q, and every DC
// codeword takes at least one bit.

// The shortest level codeword (estimate_vlc(lev_to_cb(i), level - 1) over
// every i) for level >= 1: one bit more at each level of 1, 2, 3 and
// 2^k - 3, 2^k - 1 for k >= 3 (prores_tests checks it).
PR_HD int level_bits_min(int level)
{
    if (level <= 3) return level;
    const int k = pr_log2((uint32_t)level + 3);   // 2^k - 3 <= level < 2^(k+1) - 3
    return 2 * k - 2 + (level >= (1 << k) - 1);
}

// The levels at which level_bits_min grows, after 1: 2, 3, 5, 7, 13, 15, ...
PR_HD int level_bits_next(int t) { return t == 2 ? 3 : ((t + 3) & (t + 2)) == 0 ? t + 2 : 2 * t - 1; }

// The AC part of bound_plane: at least 2 + level_bits_min(level) bits per
// nonzero level (3 at a zero matrix entry, which count_nonzero_ac counts as
// nonzero).
template <class C>
PR_HD int ac_bound_bits(const C& c, int blocks_per_slice, const uint8_t* scan, const uint8_t* mat,
                        int q)
{
    int bits = 0;
    for (int i = 1; i < 64; i++) {
        const int k = pr_ldg(scan + i);
        const int d = qm_at(mat, k, q);
        for (int b = 0; b < blocks_per_slice; b++) {
            const int ax = pr_abs(c.at(b, k));
            if (ax >= d) bits += d ? 2 + level_bits_min(ax / d) : 3;
        }
    }
    return bits;
}
template <class C>
PR_HD int count_nonzero_ac(const C& c, int blocks_per_slice, const uint8_t* scan,
                           const uint8_t* mat, int q)
{
    int nonzero = 0;
    for (int i = 1; i < 64; i++) {
        const int k = pr_ldg(scan + i);
        const int d = qm_at(mat, k, q);
        for (int b0 = 0; b0 < blocks_per_slice; b0 += 8) {
            int v[8];
            const int m = blocks_per_slice - b0;
            c.load8(b0, k, m, v);
            PR_UNROLL
            for (int t = 0; t < 8; t++) nonzero += t < m && pr_abs(v[t]) >= d;
        }
    }
    return nonzero;
}

// The highest quantiser at which coefficient v, at a position whose matrix
// entry is m, is a nonzero level: |v| >= m * q exactly when q <= |v| / m
// (m * q stays below 2^15 for q <= 128, so qm_at does not wrap). Capped at
// NZ_ALWAYS, which also stands for m = 0 (a zero divisor counts as
// nonzero in count_nonzero_ac). count_nonzero_ac(.., q) is the number of AC
// coefficients with nonzero_upto >= q, so one pass over a plane gives the
// count for every quantiser (the GPU's overquant bounds).
enum { NZ_ALWAYS = 129 };

PR_HD int nonzero_upto(int v, int m) { return m ? pr_min(pr_abs(v) / m, (int)NZ_ALWAYS) : NZ_ALWAYS; }

// ac_bound_bits from the nonzero_upto counts, for every q >= 1 at once:
// above(b) = AC coefficients with nonzero_upto >= b for b <= NZ_ALWAYS, z of
// them at zero matrix entries. A coefficient's level at q is
// nonzero_upto / q (for m != 0), so level >= t exactly when nonzero_upto >=
// t * q; the counts above NZ_ALWAYS are not known and left out, so this is
// at most ac_bound_bits.
template <class A>
PR_HD int ac_bound_counts(const A& above, int z, int q)
{
    int bits = 3 * above(q);
    for (int t = 2; t * q <= NZ_ALWAYS; t = level_bits_next(t)) bits += above(t * q) - z;
    return bits;
}

template <class C>
PR_HD int bound_plane_upto(const C& c, int blocks_per_slice, const uint8_t* scan,
                           const uint8_t* mat, int q)
{
    return (blocks_per_slice + ac_bound_bits(c, blocks_per_slice, scan, mat, q) + 7) & ~7;
}

template <class C>
PR_HD int bound_plane(const C& c, int blocks_per_slice, const uint8_t* scan, const uint8_t* mat,
                      int q)
{
    int dummy = 0;
    const int bits = estimate_dcs(&dummy, c, blocks_per_slice, qm_at(mat, 0, q));
    return (bits + ac_bound_bits(c, blocks_per_slice, scan, mat, q) + 7) & ~7;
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

// put_alpha_diff and put_alpha_run as one right-aligned codeword of *len
// bits (the GPU's warp coder places them; prores_tests checks them
// against the two above). The diff code's length is also est_alpha_diff.
PR_HD uint32_t alpha_diff_code(int cur, int prev, int abits, int* len)
{
    const int dbits = (abits == 8) ? 4 : 7;
    const int dsize = 1 << (dbits - 1);
    const int diff = alpha_wrap_diff(cur, prev, abits, dsize);
    if (diff < -dsize || diff > dsize || !diff) {
        *len = abits + 1;
        return (1u << abits) | ((uint32_t)diff & ((1u << abits) - 1));
    }
    *len = dbits + 1;
    return ((uint32_t)(pr_abs(diff) - 1) << 1) | (uint32_t)(diff < 0);
}

PR_HD uint32_t alpha_run_code(int run, int* len)
{
    if (!run) {
        *len = 1;
        return 1;
    }
    *len = run < 0x10 ? 5 : 16;
    return (uint32_t)run;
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

// With SIGN, the bit after the codeword (a coefficient's sign) is taken as
// well, into *sign as 0 or -1: one refill for both, and the cache holds
// more than the 32 bits the codeword uses.
template <bool SIGN>
PR_HD bool decode_codeword_t(BitReader& br, uint32_t codebook, uint32_t* out, int* sign)
{
    uint32_t buf = br.show32();
    uint32_t switch_bits = codebook & 3;
    uint32_t rice_order = codebook >> 5;
    uint32_t exp_order = (codebook >> 2) & 7;
    uint32_t q = 31 - (uint32_t)pr_log2(buf);
    uint32_t bits;

#ifdef __CUDA_ARCH__
    // Device: both forms are computed and one selected. The threads of a
    // warp decode unrelated codewords, so a branch here made the warp run
    // each form in turn, every codeword. The unary form is the Rice one
    // with order 0.
    const bool ext = q > switch_bits;
    const uint32_t bits_e = exp_order - switch_bits + (q << 1);
    const uint32_t bits_r = q + 1 + rice_order;
    const uint32_t val_e = (buf >> ((32 - bits_e) & 31)) - (1u << exp_order) + ((switch_bits + 1) << rice_order);
    const uint32_t val_r = (q << rice_order) + ((buf >> ((32 - bits_r) & 31)) & ((1u << rice_order) - 1));
    if (ext && bits_e > 31) return false;
    *out = ext ? val_e : val_r;
    bits = ext ? bits_e : bits_r;
#else
    if (q > switch_bits) {
        bits = exp_order - switch_bits + (q << 1);
        if (bits > 31) return false;
        *out = (buf >> (32 - bits)) - (1u << exp_order) + ((switch_bits + 1) << rice_order);
    } else if (rice_order) {
        bits = q + 1 + rice_order;
        *out = (q << rice_order) + ((buf >> (32 - bits)) & ((1u << rice_order) - 1));
    } else {
        bits = q + 1;
        *out = q;
    }
#endif
    if (SIGN) {
        *sign = -(int)(uint32_t)((br.cache << bits) >> 63);
        bits++;
    }
    br.skip((int)bits);
    return true;
}

PR_HD bool decode_codeword(BitReader& br, uint32_t codebook, uint32_t* out)
{
    return decode_codeword_t<false>(br, codebook, out, nullptr);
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

        int sign;
        if (!decode_codeword_t<true>(br, lev_to_cb((int)(level < 9u ? level : 9u)), &level, &sign)) return false;
        level += 1;

        uint32_t i = pos >> log2_block_count;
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
