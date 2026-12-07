// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Warp-cooperative estimation and entropy coding of one DCT plane of a
 * slice (device only, included by pr_kernels.cu).
 *
 * The per-thread coder in pr_core.h walks a slice plane's coefficients in
 * coding order (scan position i = 1..63, then block b) and carries a small
 * context: the zeros since the last nonzero level (the run to code), and the
 * run and level of that last nonzero level (which pick the codebooks). That
 * context depends only on where the nonzero levels are, so 32 lanes can
 * take 32 consecutive coefficients at once and work it out with a ballot
 * and shuffles. Every codeword, sum and error term is the one the serial
 * coder produces, from the same pr_core.h routines (QDiv, estimate_vlc,
 * vlc_codeword, the codebook tables); only the order of integer additions
 * differs. prores_gpu_tests checks the result against the CPU backend.
 *
 * Coefficients are ScanMajor (coefficient k of block b at p[k * n + b]),
 * so the lanes of one step read consecutive int16 values.
 *
 * Each warp needs 1 KB of shared memory: a quantiser table (WarpQTable)
 * and, for coding, a ring of output words (WarpRing).
 */
#pragma once

#include "pr_cuda.h"

namespace nvpr {
namespace gpu {

constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ int lane_id() { return (int)(threadIdx.x & 31); }

__device__ __forceinline__ int warp_sum(int v)
{
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(kFullMask, v, o);
    return v;
}

// QDiv of the quantiser at each scan position, built once per (plane, q)
// so the coefficient loop has no division. dk packs the divisor (bits
// 0-15), the raster index k = scan[i] (16-21) and QDiv's sign (24).
struct WarpQTable {
    uint32_t m[64];
    uint32_t dk[64];
};

__device__ __forceinline__ void warp_qtable(WarpQTable& t, const uint8_t* scan, const uint8_t* mat,
                                            int q)
{
    for (int i = lane_id(); i < 64; i += 32) {
        const int k = pr_ldg(scan + i);
        QDiv qd;
        qd.init(qm_at(mat, k, q));
        t.m[i] = qd.m;
        t.dk[i] = qd.d | ((uint32_t)k << 16) | ((uint32_t)qd.neg << 24);
    }
    __syncwarp();
}

// One AC coefficient of the current step, as the serial coder sees it.
struct AcLane {
    uint32_t uq;    // |level|
    int neg;        // the level is negative
    int run;        // zeros before it (valid when uq != 0)
    int ctx_run;    // min(previous run, 15)
    int ctx_level;  // min(previous |level|, 9)
};

// Walks the AC coefficients of a slice plane of nb blocks (a power of two,
// at most 32) and calls emit(lane) for every step that has a nonzero level,
// on all lanes. Returns this lane's share of the quantisation error
// (|v| % d, as prores_ks takes it).
template <class Emit>
__device__ __forceinline__ int warp_acs(const ScanMajor& c, int nb, const WarpQTable& t, Emit& emit)
{
    const int l = lane_id();
    const unsigned below_mask = (1u << l) - 1;
    const int lognb = pr_log2((uint32_t)nb);
    const int total = 63 * nb;
    int zeros = 0, prev_run = 4, prev_level = 2, error = 0;
    for (int base = 0; base < total; base += 32) {
        const int pos = base + l;
        AcLane a;
        a.uq = 0;
        a.neg = 0;
        if (pos < total) {
            const int i = 1 + (pos >> lognb), b = pos & (nb - 1);
            const uint32_t dk = t.dk[i];
            const uint32_t d = dk & 0xffff;
            const int v = pr_ldg(c.p + (int)((dk >> 16) & 63) * c.n + b);
            const uint32_t ax = (uint32_t)pr_abs(v);
            const uint32_t m = t.m[i];
            a.uq = m ? __umulhi(ax, m) : ax;
            error += (int)(ax - a.uq * d);
            a.neg = (v < 0) != (int)(dk >> 24);
        }
        const unsigned mask = __ballot_sync(kFullMask, a.uq != 0);
        if (!mask) {
            zeros += 32;
            continue;
        }
        // The nonzero level before this lane's: in this step, or carried.
        const unsigned below = mask & below_mask;
        const int pl = 31 - __clz((int)below);   // -1 when none
        a.run = below ? l - pl - 1 : zeros + l;
        const int pr = __shfl_sync(kFullMask, a.run, pl & 31);
        const int plv = (int)__shfl_sync(kFullMask, a.uq, pl & 31);
        a.ctx_run = below ? pr_min(pr, 15) : prev_run;
        a.ctx_level = below ? pr_min(plv, 9) : prev_level;
        emit(a);
        // Carry the last nonzero level of the step.
        const int last = 31 - __clz((int)mask);
        prev_run = pr_min(__shfl_sync(kFullMask, a.run, last), 15);
        prev_level = pr_min((int)__shfl_sync(kFullMask, a.uq, last), 9);
        zeros = 31 - last;
    }
    return error;
}

// One DC coefficient per lane (lane = block, nb <= 32), as encode_dcs /
// estimate_dcs see it: the codebook and the code to write. Lanes >= nb
// get len 0.
struct DcLane {
    uint32_t codebook;
    int code;
    int rem;   // |v| % scale, for the error
};

__device__ __forceinline__ DcLane warp_dc(const ScanMajor& c, int nb, int scale)
{
    const int l = lane_id();
    QDiv qd;
    qd.init(scale);
    const int v = l < nb ? c.at(l, 0) - 0x4000 : 0;
    const int dc = qd.quot(v);
    const int dc_prev = __shfl_up_sync(kFullMask, dc, 1);
    const int delta = dc - dc_prev;
    // sign of the previous lane's raw delta (none before block 1)
    int sign = __shfl_up_sync(kFullMask, get_sign(delta), 1);
    if (l <= 1) sign = 0;
    const int code = make_code((delta ^ sign) - sign);
    const int code_prev = __shfl_up_sync(kFullMask, code, 1);
    DcLane d;
    d.rem = qd.abs_rem(v);
    if (l == 0) {
        d.codebook = FIRST_DC_CB;
        d.code = make_code(dc);
    } else {
        d.codebook = dc_codebook(l == 1 ? 5 : pr_min(code_prev, 6));
        d.code = code;
    }
    return d;
}

// estimate_plane for one slice plane, by a whole warp: bits rounded up to
// bytes (the plane's exact coded size) on every lane; *error gets the
// plane's error added on every lane. t must hold the table for (mat, q).
struct EstimateEmit {
    int bits = 0;
    __device__ __forceinline__ void operator()(const AcLane& a)
    {
        if (a.uq)
            bits += estimate_vlc(run_to_cb(a.ctx_run), a.run) +
                    estimate_vlc(lev_to_cb(a.ctx_level), (int)a.uq - 1) + 1;
    }
};

__device__ __forceinline__ int warp_estimate_plane(int* error, const ScanMajor& c, int nb,
                                                   const WarpQTable& t, const uint8_t* mat, int q)
{
    const int l = lane_id();
    const DcLane d = warp_dc(c, nb, qm_at(mat, 0, q));
    EstimateEmit e;
    if (l < nb) e.bits = estimate_vlc(d.codebook, d.code);
    // prores_ks counts block 1's DC error twice and block 0's not at all
    int err = (l >= 1 && l < nb) ? d.rem * (l == 1 ? 2 : 1) : 0;
    err += warp_acs(c, nb, t, e);
    *error += warp_sum(err);
    return (warp_sum(e.bits) + 7) & ~7;
}

// --------------------------------------------------------------- coding

// Output bits of one warp, MSB first: a ring of 32-bit big-endian words in
// shared memory. Lanes OR their codewords in (disjoint bit ranges, but they
// may share a word); after each step the complete words go to the packet.
// One step adds at most 32 lanes x (run code <= 32 + level code <= 40 + 1)
// bits, about 75 words, so 128 words never wrap onto unflushed data.
enum { WARP_RING_WORDS = 128 };

struct WarpRing {
    uint32_t w[WARP_RING_WORDS];
};

struct WarpWriter {
    WarpRing* ring;
    uint8_t* out;
    uint32_t cap;      // bytes the plane may take
    uint32_t bits;     // bits placed so far (warp-uniform)
    uint32_t flushed;  // words written out

    __device__ __forceinline__ void init(WarpRing* r, uint8_t* o, uint32_t c)
    {
        ring = r;
        out = o;
        cap = c;
        bits = 0;
        flushed = 0;
        for (int i = lane_id(); i < WARP_RING_WORDS; i += 32) ring->w[i] = 0;
        __syncwarp();
    }

    // value right-aligned so that its last bit is bit end - 1 of the stream
    __device__ __forceinline__ void place(uint32_t end, uint32_t value)
    {
        if (!value) return;
        const uint32_t last = end - 1;
        const uint32_t word = last >> 5;
        const int sh = 31 - (int)(last & 31);
        atomicOr(&ring->w[word & (WARP_RING_WORDS - 1)], value << sh);
        if (sh && (value >> (32 - sh)))
            atomicOr(&ring->w[(word - 1) & (WARP_RING_WORDS - 1)], value >> (32 - sh));
    }

    // Byte j of the plane, from ring word w (which holds bytes 4w..4w+3).
    __device__ __forceinline__ void store_word(uint32_t w, uint32_t nbytes)
    {
        const uint32_t v = ring->w[w & (WARP_RING_WORDS - 1)];
        ring->w[w & (WARP_RING_WORDS - 1)] = 0;
        for (int j = 0; j < 4; j++) {
            const uint32_t byte = 4 * w + (uint32_t)j;
            if (byte < nbytes && byte < cap) out[byte] = (uint8_t)(v >> (24 - 8 * j));
        }
    }

    // Every lane adds n bits (a codeword pair: value a ending a_len bits
    // into the lane's range, value b ending at its end). Lanes with n = 0
    // add nothing. Then complete words are written out.
    __device__ __forceinline__ void add(int n, int a_len, uint32_t a, uint32_t b)
    {
        const int l = lane_id();
        int incl = n;
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(kFullMask, incl, o);
            if (l >= o) incl += t;
        }
        const uint32_t start = bits + (uint32_t)(incl - n);
        if (n) {
            place(start + (uint32_t)a_len, a);
            place(start + (uint32_t)n, b);
        }
        bits += (uint32_t)__shfl_sync(kFullMask, incl, 31);
        __syncwarp();
        const uint32_t full = bits >> 5;
        for (uint32_t w = flushed + (uint32_t)l; w < full; w += 32) store_word(w, 0xffffffffu);
        flushed = full;
        __syncwarp();
    }

    // The last partial word, zero padded to a byte (BitWriter::flush).
    // Returns the plane's size in bytes.
    __device__ __forceinline__ uint32_t finish()
    {
        const uint32_t nbytes = (bits + 7) >> 3;
        if (lane_id() == 0 && 4 * flushed < nbytes) store_word(flushed, nbytes);
        __syncwarp();
        return nbytes;
    }
};

struct EncodeEmit {
    WarpWriter* w;
    __device__ __forceinline__ void operator()(const AcLane& a)
    {
        int n = 0, rl = 0, ll = 0;
        uint32_t rv = 0, lv = 0;
        if (a.uq) {
            rv = vlc_codeword(run_to_cb(a.ctx_run), a.run, &rl);
            lv = vlc_codeword(lev_to_cb(a.ctx_level), (int)a.uq - 1, &ll);
            lv = (lv << 1) | (uint32_t)a.neg;   // the sign bit follows the level code
            n = rl + ll + 1;
        }
        w->add(n, rl, rv, lv);
    }
};

// encode_plane for one slice plane, by a whole warp, into out (cap bytes).
// Returns the bytes the plane takes; bytes at or past cap are not written.
__device__ __forceinline__ uint32_t warp_encode_plane(WarpRing* ring, uint8_t* out, uint32_t cap,
                                                      const ScanMajor& c, int nb,
                                                      const WarpQTable& t, const uint8_t* mat,
                                                      int q)
{
    WarpWriter w;
    w.init(ring, out, cap);
    const DcLane d = warp_dc(c, nb, qm_at(mat, 0, q));
    int len = 0;
    uint32_t v = 0;
    if (lane_id() < nb) v = vlc_codeword(d.codebook, d.code, &len);
    w.add(len, 0, 0, v);
    EncodeEmit e{ &w };
    warp_acs(c, nb, t, e);
    return w.finish();
}

// ---------------------------------------------------------------- alpha

// Alpha run coding of one slice (encode_alpha / estimate_alpha) by a whole
// warp. The coder walks the samples in row order and, at every sample that
// differs from the one before it, codes the run of repeats before it and
// the difference; the first sample always codes a difference (from the
// all-ones value), and the slice ends with the last run. Lane l takes
// sample base + l: its predecessor comes from __shfl_up (lane 0: carried),
// and the run from the position of the previous change, found with a
// ballot. Calls emit(change, idx, run, cur, prev) on all lanes for every
// step with a change; returns the final run.
template <class Emit>
__device__ __forceinline__ int warp_alpha(int num, int abits, const AlphaFetch& af, Emit& emit)
{
    const int l = lane_id();
    const unsigned below_mask = (1u << l) - 1;
    int last = (1 << abits) - 1, last_change = 0;
    for (int base = 0; base < num; base += 32) {
        const int idx = base + l;
        const bool valid = idx < num;
        const int cur = valid ? af(idx) : 0;
        int prev = __shfl_up_sync(kFullMask, cur, 1);
        if (l == 0) prev = last;
        const bool change = valid && (idx == 0 || cur != prev);
        const unsigned mask = __ballot_sync(kFullMask, change);
        last = __shfl_sync(kFullMask, cur, pr_min(31, num - 1 - base));
        if (!mask) continue;
        const unsigned below = mask & below_mask;
        const int run = idx - (below ? base + 31 - __clz((int)below) : last_change) - 1;
        emit(change, idx, run, cur, prev);
        last_change = base + 31 - __clz((int)mask);
    }
    return num - 1 - last_change;
}

// estimate_alpha (prores_ks's estimate) and alpha_exact_bytes in one pass.
struct AlphaEstEmit {
    int abits;
    int est = 0, exact = 0;
    __device__ __forceinline__ void operator()(bool change, int idx, int run, int cur, int prev)
    {
        if (!change) return;
        int dl = 0, rl = 0;
        alpha_diff_code(cur, prev, abits, &dl);
        est += dl;
        exact += dl;
        if (idx) {
            alpha_run_code(run, &rl);
            exact += rl;
            est += run ? rl - 1 : 1;
        }
    }
};

__device__ __forceinline__ void warp_estimate_alpha(const AlphaFetch& af, int num, int* est,
                                                    int* exact_bytes)
{
    AlphaEstEmit e{ af.abits };
    const int run = warp_alpha(num, af.abits, af, e);
    int rl = 0;
    alpha_run_code(run, &rl);
    const int est_sum = warp_sum(e.est) + (run ? rl - 1 : 0);
    const int exact = warp_sum(e.exact) + rl;
    *est = est_sum;
    *exact_bytes = ((exact + 7) & ~7) >> 3;
}

struct AlphaEncodeEmit {
    WarpWriter* w;
    int abits;
    __device__ __forceinline__ void operator()(bool change, int idx, int run, int cur, int prev)
    {
        int n = 0, rl = 0, dl = 0;
        uint32_t rv = 0, dv = 0;
        if (change) {
            dv = alpha_diff_code(cur, prev, abits, &dl);
            if (idx) rv = alpha_run_code(run, &rl);
            n = rl + dl;
        }
        w->add(n, rl, rv, dv);
    }
};

// encode_alpha by a whole warp into out (cap bytes); returns the bytes the
// alpha plane takes.
__device__ __forceinline__ uint32_t warp_encode_alpha(WarpRing* ring, uint8_t* out, uint32_t cap,
                                                      const AlphaFetch& af, int num)
{
    WarpWriter w;
    w.init(ring, out, cap);
    AlphaEncodeEmit e{ &w, af.abits };
    const int run = warp_alpha(num, af.abits, af, e);
    int rl = 0;
    const uint32_t rv = alpha_run_code(run, &rl);
    w.add(lane_id() == 0 ? rl : 0, 0, 0, rv);
    return w.finish();
}

} // namespace gpu
} // namespace nvpr
