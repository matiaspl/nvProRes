// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CUDA kernels. Each kernel calls the same pr_core.h / pr_slice.h /
 * pr_formats.h routines as the CPU reference, so the GPU output is the CPU
 * output: the per-coefficient arithmetic is identical and only the
 * iteration order differs. Rate estimation and entropy coding of a slice
 * plane may run on a whole warp (pr_warp.cuh), which works out the coder's
 * context with ballots and shuffles; everything else is one thread per
 * output.
 *
 * Encoder pipeline (one frame):
 *   k_unpack        caller image -> 10-bit planes           thread / sample unit
 *   k_fdct          10-bit integer FDCT, all planes         thread / 8x8 block
 *                   (coefficients stored scan-major, see ScanMajor)
 *   k_alpha_est     alpha rate estimate + exact size        warp / slice
 *   k_est_planes_*  plane bits and error, min..max quant    warp or thread /
 *                                                           (slice, plane, q)
 *   k_est_q         sums per quantiser, overquant start     thread / slice
 *   k_oq_hist       per plane, how many AC coefficients    warp / (slice, plane)
 *                   are nonzero at each q (for the bounds)
 *   overquant search, two passes over q = max_quant+1 .. 128:
 *     k_oq_bound_all  one lower bound for the whole pass    thread / slice
 *     k_oq_bound      lower bound per q; the q that may     thread / (slice, q)
 *                     fit go to a work list
 *     k_est_work      estimates of the work list            warp or thread /
 *                                                           (item, plane), grid-stride
 *     k_overquant     first q that fits, as prores_ks       thread / slice
 *   k_force_sizes   (fixed qscale instead of the estimation  warp / (slice, plane)
 *                   above)
 *   k_trellis_start / k_trellis_step / k_trellis_finish
 *                   per-row quantiser trellis, one launch   thread / (MB row, q)
 *                   per slice column
 *   k_slice_sizes   slice sizes                             thread / slice
 *   k_row_sizes     sum of slice sizes per MB row           thread / MB row
 *   k_layout        row offsets, frame/picture headers      1 thread
 *   k_encode        slice offset, slice table entry,
 *                   entropy coding into the final packet    warp / (slice, plane)
 *   k_copy_out      frame -> caller buffer or mapped host   thread / 16 bytes
 *
 * Decoder pipeline:
 *   k_dec_entropy   slice header + VLC decode into          thread / (slice, plane)
 *                   coded-order coefficients + group mask
 *   k_dec_idct      dequant + IDCT + clip + store           thread / 8x8 block
 *   k_dec_alpha     alpha run decode                        thread / slice
 *   k_pack          planes -> caller format                 thread / sample unit
 */
#include "pr_cuda.h"
#include "pr_warp.cuh"

#include <cstdlib>


namespace nvpr {
namespace gpu {

#define PR_LAUNCH(kernel, grid, stream, ...)                                                  \
    kernel<<<grid, kThreads, 0, stream>>>(__VA_ARGS__)

namespace {

constexpr int kThreads = 128;
// The overquant estimates run a thread per estimate only from this many
// times P.serial_threads estimates (the device's resident threads): below
// that, skipping makes the warp form faster.
constexpr long long kThreadListFactor = 2;
// Quantisers per overquant pass (<= QEST_SLOTS).
constexpr int kOverquantPass = OVERQUANT_PASS;
constexpr int kOverquantWindow = 8;

// Grids are at most (2^31 - 1) x 65535 blocks; every count here is far
// below that, so indices are 32-bit (64-bit division is a long software
// routine on the GPU). Where a kernel covers several planes or rows, the
// grid's y dimension carries that index instead of a division.
inline dim3 pr_grid(long long n, unsigned y = 1)
{
    return dim3((unsigned)((n + kThreads - 1) / kThreads), y);
}

__device__ __forceinline__ unsigned thread_index()
{
    return blockIdx.x * blockDim.x + threadIdx.x;
}

// Warp kernels: kWarps warps per block, one task per warp.
constexpr int kWarps = kThreads / 32;

inline dim3 warp_grid(long long warps, unsigned y = 1)
{
    return dim3((unsigned)((warps + kWarps - 1) / kWarps), y);
}

__device__ __forceinline__ unsigned warp_index() { return thread_index() >> 5; }
__device__ __forceinline__ int warp_in_block() { return (int)(threadIdx.x >> 5); }

// 16-byte accesses: 8 samples or coefficients at once.
__device__ __forceinline__ bool aligned16(const void* p) { return ((uintptr_t)p & 15) == 0; }

__device__ __forceinline__ uint4 load16(const void* p)
{
    return __ldg((const uint4*)p);
}

__device__ __forceinline__ void store16(void* p, uint4 v)
{
    *(uint4*)p = v;
}

__device__ __forceinline__ void unpack8(uint4 v, int16_t* d)
{
    const unsigned w[4] = { v.x, v.y, v.z, v.w };
    for (int i = 0; i < 4; i++) {
        d[2 * i] = (int16_t)(w[i] & 0xffff);
        d[2 * i + 1] = (int16_t)(w[i] >> 16);
    }
}

__device__ __forceinline__ uint4 pack8(const int16_t* s)
{
    unsigned w[4];
    for (int i = 0; i < 4; i++)
        w[i] = (unsigned)(uint16_t)s[2 * i] | ((unsigned)(uint16_t)s[2 * i + 1] << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// ------------------------------------------------------------- encoder

// grid.y = row
__global__ void k_unpack(ImageDesc img, Planes16 pl, int units)
{
    int u = (int)thread_index();
    if (u >= units) return;
    unpack_unit(img, pl, u, (int)blockIdx.y);
}

// grid.y = plane. max_blocks is mbs_per_slice * bpm, a power of two.
__global__ void k_fdct(EncParams P)
{
    const EncGeom& g = P.g;
    const int p = (int)blockIdx.y;
    const unsigned i = thread_index();
    const int mb = g.max_blocks[p];
    const int shift = pr_log2((uint32_t)mb);
    const int si = (int)(i >> shift), b = (int)(i & (unsigned)(mb - 1));
    if (si >= g.total_slices) return;
    const SliceGeom s = P.slices[si];
    if (b >= s.mbs * g.bpm[p]) return;
    PlaneView pv = { P.planes.p[p], P.planes.stride[p] };
    int16_t blk[64];
    for (int r = 0; r < 8; r++) {
        int16_t* row = blk + 8 * r;
        int x = 0, w = 0;
        const uint16_t* src = block_row_src(g, pv, p, s, b, r, &x, &w);
        if (!src) {
            for (int c = 0; c < 8; c++) row[c] = 0;
        } else if (x + 8 <= w && aligned16(src + x)) {
            unpack8(load16(src + x), row);
        } else {
            for (int c = 0; c < 8; c++) row[c] = (int16_t)pr_ldg(src + pr_min(x + c, w - 1));
        }
    }
    fdct_block(blk);
    // Scan-major slot (see ScanMajor): coefficient k of block b at k * mb + b.
    // Adjacent threads hold adjacent blocks, so each store is coalesced.
    int16_t* out = P.coeff[p] + (size_t)si * mb * 64 + b;
    for (int k = 0; k < 64; k++) out[k * mb] = blk[k];
}

// The coefficients of plane p of slice si, in a slot of max_blocks blocks.
__device__ __forceinline__ ScanMajor slice_coeff(const EncParams& P, int p, int si)
{
    const int n = P.g.max_blocks[p];
    return ScanMajor{ P.coeff[p] + (size_t)si * n * 64, n };
}

__device__ __forceinline__ const uint8_t* plane_mat(const EncParams& P, int p)
{
    return P.tables + (p ? TAB_CHROMA : TAB_LUMA);
}

__device__ __forceinline__ PlaneView alpha_view(const EncParams& P)
{
    PlaneView v = { P.planes.p[3], P.planes.stride[3] };
    return v;
}

// Warp per slice: prores_ks's alpha estimate and the exact alpha size.
__global__ void k_alpha_est(EncParams P)
{
    const EncGeom& g = P.g;
    const int si = (int)warp_index();
    if (si >= g.total_slices) return;
    AlphaFetch af;
    af.init(g, alpha_view(P), P.slices[si]);
    int est = 0, bytes = 0;
    warp_estimate_alpha(af, P.slices[si].mbs * 256, &est, &bytes);
    if (lane_id() == 0) {
        P.alpha_est[si] = est;
        P.est[si].alpha_bytes = bytes;
    }
}

// Rate estimation. Each estimate of one plane of one slice at one
// quantiser is a serial walk over the slice's coefficients, so the GPU gets
// its parallelism from (slice, plane, quantiser). Plane estimates go to
// P.qest and per-slice kernels add up the three planes. Sums are integer
// adds, so the result is the CPU's whatever the order.
//
// Scratch layout: P.qest[((si * 3 + p) * QEST_SLOTS + j) * 2 + {0: bits, 1: error}]
// for quantiser q0 + j of the current range.
enum { QEST_TOO_MANY = 1 << 28 };

__device__ __forceinline__ int* qest_slot(const EncParams& P, int si, int p, int j)
{
    return P.qest + (((size_t)si * 3 + p) * QEST_SLOTS + j) * 2;
}

// Plane p of slice si at quantiser q0 + j into its qest slot, by one
// thread (the serial walk of pr_core.h) or by a whole warp (pr_warp.cuh;
// t is the warp's table space). A warp finishes one estimate many times
// sooner, but issues ~1.5-2x the instructions of a thread, so the
// per-thread form wins once there are enough estimates to fill the GPU
// (P.serial_threads; measured on an RTX 4000 Ada).
__device__ __forceinline__ int est_plane_thread(const EncParams& P, int si, int p, int q0, int j)
{
    const SliceGeom s = P.slices[si];
    int error = 0;
    const int bits = estimate_plane(&error, slice_coeff(P, p, si), s.mbs * P.g.bpm[p],
                                    P.tables + TAB_SCAN, plane_mat(P, p), q0 + j);
    int* out = qest_slot(P, si, p, j);
    out[0] = bits;
    out[1] = error;
    return bits;
}

__device__ __forceinline__ int est_plane_warp(const EncParams& P, WarpQTable& t, int si, int p,
                                              int q0, int j)
{
    const SliceGeom s = P.slices[si];
    const uint8_t* mat = plane_mat(P, p);
    warp_qtable(t, P.tables + TAB_SCAN, mat, q0 + j);
    int error = 0;
    const int bits = warp_estimate_plane(&error, slice_coeff(P, p, si), s.mbs * P.g.bpm[p], t, mat,
                                         q0 + j);
    if (lane_id() == 0) {
        int* out = qest_slot(P, si, p, j);
        out[0] = bits;
        out[1] = error;
    }
    __syncwarp();   // t is reused
    return bits;
}

// Every (slice, plane) at quantisers q0 .. q0 + n - 1. Thread per estimate;
// lanes of one (slice, plane) stay adjacent so they share coefficient loads.
// grid.y = plane.
__global__ void k_est_planes_thread(EncParams P, int q0, int n)
{
    const unsigned i = thread_index();
    const int si = (int)(i / (unsigned)n), j = (int)(i - (unsigned)si * (unsigned)n);
    if (si >= P.g.total_slices) return;
    (void)est_plane_thread(P, si, (int)blockIdx.y, q0, j);
}

// The same, warp per estimate.
__global__ void k_est_planes_warp(EncParams P, int q0, int n)
{
    __shared__ WarpQTable tab[kWarps];
    const unsigned w = warp_index();
    const int si = (int)(w / (unsigned)n), j = (int)(w - (unsigned)si * (unsigned)n);
    if (si >= P.g.total_slices) return;
    est_plane_warp(P, tab[warp_in_block()], si, (int)blockIdx.y, q0, j);
}

// Before the overquant search, warp per (slice, plane) of the slices still
// searching, grid.y = plane: the AC part of bound_plane for every quantiser
// at once. Each AC coefficient goes to bin nonzero_upto (the highest q at
// which its level is nonzero); the number in bins b and above counts the
// levels >= b / q at every q, and P.nzc[q] is ac_bound_counts of those
// counts, so the bounds below cost one load per (plane, q) instead of a
// pass over the plane. Bins are shared-memory counters; the suffix sum is a
// warp scan, each lane taking 5 adjacent bins.
constexpr int kHistBins = 5 * 32;
static_assert(NZC_Q <= kHistBins, "k_oq_hist bins");

// ac_bound_counts of plane p of slice si at q (k_oq_hist).
__device__ __forceinline__ int ac_bound(const EncParams& P, int si, int p, int q)
{
    return P.nzc[((size_t)si * 3 + p) * NZC_Q + q];
}

struct SharedAbove {
    const int* h;
    __device__ int operator()(int b) const { return h[b]; }
};

__global__ void k_oq_hist(EncParams P)
{
    __shared__ int hist[kWarps][kHistBins];
    __shared__ uint32_t qm[kWarps][64];   // QDiv multiplier at scan position i
    __shared__ uint32_t qk[kWarps][64];   // its divisor | raster index << 16
    const int si = (int)warp_index(), w = warp_in_block(), l = lane_id();
    if (si >= P.g.total_slices) return;   // warp-uniform
    if (P.est[si].overquant >= 0) return;
    const int p = (int)blockIdx.y;
    const ScanMajor c = slice_coeff(P, p, si);
    const int nb = P.slices[si].mbs * P.g.bpm[p];
    const uint8_t* scan = P.tables + TAB_SCAN;
    const uint8_t* mat = plane_mat(P, p);
    int* h = hist[w];
    for (int b = l; b < kHistBins; b += 32) h[b] = 0;
    int zero_entries = 0;   // AC positions with a zero matrix entry
    for (int i = l; i < 64; i += 32) {
        const int k = pr_ldg(scan + i);
        QDiv qd;
        qd.init(qm_at(mat, k, 1));   // the matrix entry itself
        qm[w][i] = qd.m;
        qk[w][i] = qd.d | ((uint32_t)k << 16);
        zero_entries += i && !qd.d;
    }
    for (int o = 16; o; o >>= 1) zero_entries += __shfl_xor_sync(kFullMask, zero_entries, o);
    __syncwarp();
    const int lognb = pr_log2((uint32_t)nb), total = 63 * nb;
    for (int pos = l; pos < total; pos += 32) {
        const int i = 1 + (pos >> lognb), b = pos & (nb - 1);
        const uint32_t dk = qk[w][i], d = dk & 0xffff, m = qm[w][i];
        const uint32_t ax = (uint32_t)pr_abs((int)pr_ldg(c.p + (int)(dk >> 16) * c.n + b));
        // nonzero_upto(v, d): QDiv's quotient is |v| / d for d >= 1
        const int bin = d ? pr_min((int)(m ? __umulhi(ax, m) : ax), (int)NZ_ALWAYS)
                          : (int)NZ_ALWAYS;
        atomicAdd(&h[bin], 1);
    }
    __syncwarp();
    // Suffix sums: lane l holds bins 5l .. 5l + 4.
    int v[5], sum = 0;
    for (int t = 4; t >= 0; t--) {
        sum += h[5 * l + t];
        v[t] = sum;
    }
    int above = sum;   // inclusive suffix scan of the lane totals
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_down_sync(kFullMask, above, o);
        if (l + o < 32) above += x;
    }
    above -= sum;   // bins of the lanes above this one
    __syncwarp();
    for (int t = 0; t < 5; t++) h[5 * l + t] = v[t] + above;   // h[b]: nonzero_upto >= b
    __syncwarp();
    uint16_t* out = P.nzc + ((size_t)si * 3 + p) * NZC_Q;
    const SharedAbove ab{ h };
    for (int t = 0; t < 5; t++) {
        const int q = 5 * l + t;
        if (q < NZC_Q) out[q] = (uint16_t)(q ? ac_bound_counts(ab, zero_entries * nb, q) : 3 * h[0]);
    }
}

// Overquant pass over quantisers q0 .. q0 + n - 1, step 1: thread per
// (slice, q) of the slices still searching. A q below 127 whose lower bound
// (bound_plane) is over the slice budget cannot be the first to fit, so its
// bits are recorded as "too many" without an estimate. The other quantisers
// go to work list `list` for k_est_work; q = 127 and 128 always do, since a
// slice where nothing fits takes their values. Dense work lists keep every
// lane of a warp busy with a real estimate. A warp takes 32 consecutive
// quantisers of one slice (slots jb * 32 .. jb * 32 + 31), warps go
// slice-major within a block of 32 slots and block after block: the list
// keeps a slice's neighbouring quantisers together (they share
// coefficient loads in k_est_work) and comes roughly in order of q, so
// k_est_work reaches each slice's first fit early and skips the
// quantisers above it.
//
// With window > 0 (a pass of at most OQ_COARSE_MAX quantisers, so one warp
// holds a slice's) and a list long enough for the per-thread form, which
// cannot skip: a slice's first `window` listed quantisers go to list `list`
// and the others to list `list + 1`, which k_est_work estimates afterwards,
// per warp, only below the slice's first fit. Noisy 2160p HQ re-encoded
// lists all 16 quantisers of the first pass for most slices and fits at
// the 2nd to 7th, so that list was mostly estimates nobody reads (its
// k_est_work 2.04 -> 1.72 ms with a window of 8; 4 and 6 were slower than
// none, their first list going per warp).
__global__ void k_oq_bound(EncParams P, int q0, int n, int list, int window)
{
    const EncGeom& g = P.g;
    const unsigned i = thread_index();
    const unsigned ns = (unsigned)g.total_slices, rest = i >> 5;
    const int jb = (int)(rest / ns), si = (int)(rest - (unsigned)jb * ns);
    const int j = jb * 32 + (int)(i & 31);
    if (jb * 32 >= n) return;   // past the last block (warp-uniform)
    if (P.est[si].overquant >= 0) return;   // warp-uniform: a warp is one slice
    const int q = q0 + j;
    bool listed = j < n;
    if (listed && q < 127) {
        const SliceGeom s = P.slices[si];
        const int budget = g.bits_per_mb * s.mbs;
        int bound = P.qall[si] ? budget + 1 : (g.alpha_bits ? P.alpha_est[si] : 0);
        for (int p = 0; p < 3 && bound <= budget; p++) {
            const int nb = s.mbs * g.bpm[p];
            int dummy = 0;
            const int dc = estimate_dcs(&dummy, slice_coeff(P, p, si), nb,
                                        qm_at(plane_mat(P, p), 0, q));
            bound += (dc + ac_bound(P, si, p, q) + 7) & ~7;   // bound_plane
        }
        if (bound > budget) {
            for (int p = 0; p < 3; p++) {
                int* out = qest_slot(P, si, p, j);
                out[0] = QEST_TOO_MANY;
                out[1] = 0;
            }
            listed = false;
        }
    }
    const bool coarse = n > 2 * OVERQUANT_PASS ||
                        (long long)g.total_slices * n * 3 < kThreadListFactor * P.serial_threads;
    if (window > 0 && !coarse) {
        const unsigned m = __ballot_sync(kFullMask, listed);
        if (!listed) return;
        P.oq_acc[si * QEST_SLOTS + j] = 0;
        const int item = si * QEST_SLOTS + j;
        if (__popc(m & ((1u << (i & 31)) - 1)) >= window)
            P.work[atomicAdd(&P.work_count[4 * (list + 1) + 1], 1)] = item;   // OqList rest
        else
            P.work[g.total_slices * OQ_COARSE_MAX + atomicAdd(&P.work_count[4 * list + 1], 1)] = item;
        return;
    }
    if (!listed) return;
    P.oq_acc[si * QEST_SLOTS + j] = 0;
    // Every OQ_COARSE-th quantiser goes first: its fits cap the others.
    // Not in a short pass (the first one, OVERQUANT_PASS quantisers) whose
    // list may be long enough for the per-thread form: that form does not
    // skip, and coarse items break up the slices' runs of neighbouring
    // quantisers that its threads share loads on (2160p synthetic list 1.31
    // -> 1.37 ms).
    if (coarse && j % OQ_COARSE == OQ_COARSE - 1) {
        P.work[atomicAdd(&P.work_count[4 * list], 1)] = si * QEST_SLOTS + j;
    } else {
        const int k = atomicAdd(&P.work_count[4 * list + 1], 1);
        P.work[g.total_slices * OQ_COARSE_MAX + k] = si * QEST_SLOTS + j;
    }
}

// Step 0, thread per slice: when even the bound for all quantisers of the
// pass below 127 at once (bound_plane_upto at the highest of them) is over
// the budget, none of them can fit. Marks the slice for k_oq_bound in
// P.qall[si].
__global__ void k_oq_bound_all(EncParams P, int q0, int n)
{
    const EncGeom& g = P.g;
    const int si = (int)thread_index();
    if (si >= g.total_slices) return;
    if (P.est[si].overquant >= 0) return;
    const int qtop = pr_min(q0 + n - 1, 126);
    int all_over = 0;
    if (qtop >= q0) {
        const SliceGeom s = P.slices[si];
        const int budget = g.bits_per_mb * s.mbs;
        int bound = g.alpha_bits ? P.alpha_est[si] : 0;
        for (int p = 0; p < 3 && bound <= budget; p++)   // bound_plane_upto
            bound += (s.mbs * g.bpm[p] + ac_bound(P, si, p, qtop) + 7) & ~7;
        all_over = bound > budget;
    }
    P.qall[si] = all_over;
    P.oq_fit[si] = QEST_SLOTS;   // no fit known yet
}

// Step 2: the plane estimates of the work list. Per warp unless the list
// is longer than the device runs at once. Warps take tasks in list order from a counter
// (P.work_count[4 * list + 2]): chunks of 32 items, plane 0 of the chunk's
// items, then plane 1, then plane 2, so neighbouring warps estimate the
// same plane of neighbouring items (mostly one slice), the low quantisers
// come first, and uneven tasks (luma takes twice as long as 4:2:2 chroma)
// balance out. The last of an item's three planes to finish checks
// whether the slice fits at that quantiser and lowers P.oq_fit; an item
// above a known fit is skipped, since k_overquant stops at the first fit
// and never reads it. Whatever the timing, only estimates that cannot
// matter are skipped, so the result is the same. The coarse items (every
// OQ_COARSE-th quantiser) come first so that most fits are known early.
__device__ __forceinline__ int ld_relaxed_gpu(const int* p)
{
    // Other warps lower this word with atomicMin while the kernel runs, so a
    // plain or cache-hinted load (__ldcg) would be a data race. A relaxed
    // load at device scope is not (CUDA memory model, PTX ld.relaxed.gpu,
    // sm_70 and up; the build targets 75 and up). It orders nothing: a stale
    // value is only larger than the fit, which costs an estimate nobody reads.
    unsigned v;
    asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return (int)v;
}

__device__ __forceinline__ bool oq_skip(const EncParams& P, int si, int j)
{
    return j > ld_relaxed_gpu(P.oq_fit + si);
}

// After plane estimate (si, j) of `bits`: add it to the item's sum. The
// sum and the count of planes share one word (count from bit
// OQ_ACC_COUNT), so the last of the three gets the whole sum from its
// atomic, with no fence and no load, and compares it with the budget.
enum { OQ_ACC_COUNT = 26 };

__device__ __forceinline__ void oq_plane_done(const EncParams& P, int si, int j, int q, int bits)
{
    const unsigned add = (1u << OQ_ACC_COUNT) + (unsigned)pr_min(bits, (1 << 24) - 1);
    const unsigned acc = atomicAdd(&P.oq_acc[si * QEST_SLOTS + j], add) + add;
    if ((acc >> OQ_ACC_COUNT) != 3) return;
    const EncGeom& g = P.g;
    const int total = (int)(acc & ((1u << OQ_ACC_COUNT) - 1)) + (g.alpha_bits ? P.alpha_est[si] : 0);
    if (q == 128 || total <= g.bits_per_mb * P.slices[si].mbs) atomicMin(&P.oq_fit[si], j);
}

// Task t of the list: chunks of 32 items (plane 0 of each, then plane 1,
// then plane 2), the coarse items' chunks first (tc tasks).
__device__ __forceinline__ bool oq_task(const int* coarse, int cc, const int* fine, int cf, int tc,
                                        int t, int* w, int* p)
{
    const int* list = coarse;
    int n = cc;
    if (t >= tc) {
        t -= tc;
        list = fine;
        n = cf;
    }
    const int grp = t >> 5, k = (grp / 3) * 32 + (t & 31);
    *p = grp % 3;
    if (k >= n) return false;
    *w = list[k];
    return true;
}

struct OqList {
    const int* coarse;
    const int* fine;
    int cc, cf, tc, tasks;
    int* next;
    bool threads;   // the per-thread form

    // rest: the second list of a windowed pass (k_oq_bound), all of it
    // "fine" and stored from the start of P.work (such a pass has no coarse
    // items, and at most OQ_COARSE_MAX quantisers per slice).
    __device__ __forceinline__ void init(const EncParams& P, int list, bool rest)
    {
        cc = rest ? 0 : *(volatile int*)&P.work_count[4 * list];
        cf = *(volatile int*)&P.work_count[4 * list + 1];
        coarse = P.work;
        fine = rest ? P.work : P.work + P.g.total_slices * OQ_COARSE_MAX;
        next = &P.work_count[4 * list + 2];
        tc = ((cc + 31) & ~31) * 3;
        tasks = tc + ((cf + 31) & ~31) * 3;
        threads = (long long)(cc + cf) * 3 >= kThreadListFactor * P.serial_threads;
    }
};

// grid (work_blocks, 3). Per thread, for lists longer than the device runs
// at once: grid.y = plane, grid-stride over the list (coarse items, then
// the rest). It tracks fits, but only a windowed pass's second list (rest)
// skips, by the fits its first list found. Variants with
// skipping, one task order for all planes, or the counter were 20-45%
// slower on a 2160p list of 47,500 items (1.31 ms). Per warp: the
// grid.y = 0 blocks only, each warp taking a task from the counter when it
// is free (fetching the next one ahead claimed tasks before their fits
// were known: 1080p clean 0.32 -> 0.36 ms).
__global__ void k_est_work(EncParams P, int q0, int list, int rest)
{
    __shared__ WarpQTable tab[kWarps];
    OqList L;
    L.init(P, list, rest != 0);
    if (rest) L.threads = false;   // a windowed pass's second list: see launch_estimate
    if (L.threads) {
        const int n = L.cc + L.cf, p = (int)blockIdx.y;
        for (int t = (int)thread_index(); t < n; t += (int)(gridDim.x * blockDim.x)) {
            const int w = t < L.cc ? L.coarse[t] : L.fine[t - L.cc];
            oq_plane_done(P, w / QEST_SLOTS, w % QEST_SLOTS, q0 + w % QEST_SLOTS,
                          est_plane_thread(P, w / QEST_SLOTS, p, q0, w % QEST_SLOTS));
        }
        return;
    }
    if (blockIdx.y) return;
    const int l = lane_id();
    for (;;) {
        const int t = __shfl_sync(kFullMask, l == 0 ? atomicAdd(L.next, 1) : 0, 0);
        if (t >= L.tasks) return;
        int w, p;
        if (!oq_task(L.coarse, L.cc, L.fine, L.cf, L.tc, t, &w, &p)) continue;
        const int si = w / QEST_SLOTS, j = w % QEST_SLOTS;
        // one read for the warp, so the decision is uniform
        if (__shfl_sync(kFullMask, l == 0 ? (int)oq_skip(P, si, j) : 0, 0)) continue;
        const int bits = est_plane_warp(P, tab[warp_in_block()], si, p, q0, j);
        if (l == 0) oq_plane_done(P, si, j, q0 + j, bits);
    }
}

// Sum of the three planes at slot j, plus the alpha estimate.
__device__ __forceinline__ int qest_sum(const EncParams& P, int si, int j, int alpha, int* error,
                                        int* pb)
{
    const int* q = P.qest + (size_t)si * 3 * QEST_SLOTS * 2 + j * 2;
    int bits = alpha;
    *error = 0;
    for (int p = 0; p < 3; p++, q += QEST_SLOTS * 2) {
        pb[p] = q[0];
        bits += q[0];
        *error += q[1];
    }
    return bits;
}

// After k_est_planes over min_quant .. max_quant: the trellis inputs for
// those quantisers, and the start of prores_ks's overquant search. Also
// clears the overquant work-list counters.
// overquant = -1 marks a slice still searching; bits/score[mq + 1] then
// hold the last quantiser tried (none yet: 0).
__global__ void k_est_q(EncParams P)
{
    const EncGeom& g = P.g;
    const int si = (int)thread_index();
    if (si >= g.total_slices) return;
    if (si == 0)
        for (int k = 0; k < 4 * OQ_LISTS; k++) P.work_count[k] = 0;
    const SliceGeom s = P.slices[si];
    SliceEst& e = P.est[si];
    const int alpha = g.alpha_bits ? P.alpha_est[si] : 0;
    const int mq = g.max_quant;
    if (!g.alpha_bits) e.alpha_bytes = 0;
    for (int q = g.min_quant; q <= mq; q++) {
        int error, pb[3];
        int bits = qest_sum(P, si, q - g.min_quant, alpha, &error, pb);
        for (int p = 0; p < 3; p++) e.bytes[q][p] = (uint16_t)(pb[p] >> 3);
        if (bits > 65000 * 8) error = SCORE_LIMIT;
        e.bits[q] = bits;
        e.score[q] = error;
    }
    if (e.bits[mq] <= g.bits_per_mb * s.mbs) {
        e.bits[mq + 1] = e.bits[mq];
        e.score[mq + 1] = e.score[mq] + 1;
        for (int p = 0; p < 3; p++) e.bytes[mq + 1][p] = e.bytes[mq][p];
        e.overquant = mq;
        return;
    }
    e.bits[mq + 1] = 0;
    e.score[mq + 1] = 0;
    e.overquant = -1;
}

// Step 3 of an overquant pass over quantisers q0 .. q0 + n - 1, once each
// is estimated or ruled out. prores_ks walks q = max_quant + 1 .. 127 and
// stops at the first q whose estimate fits; if none does it ends with q =
// 128, the bits and error of q = 127 and the plane sizes of q = 128. The
// passes reproduce that walk in order, and later passes skip the slices
// already settled.
__global__ void k_overquant(EncParams P, int q0, int n)
{
    const EncGeom& g = P.g;
    const int si = (int)thread_index();
    if (si >= g.total_slices) return;
    SliceEst& e = P.est[si];
    if (e.overquant >= 0) return;
    const int mq = g.max_quant;
    const int budget = g.bits_per_mb * P.slices[si].mbs;
    const int alpha = g.alpha_bits ? P.alpha_est[si] : 0;
    int prev_bits = e.bits[mq + 1], prev_error = e.score[mq + 1];
    for (int j = 0; j < n; j++) {
        const int q = q0 + j;
        int error, pb[3];
        const int bits = qest_sum(P, si, j, alpha, &error, pb);
        if (q == 128 || bits <= budget) {
            e.bits[mq + 1] = q == 128 ? prev_bits : bits;
            e.score[mq + 1] = q == 128 ? prev_error : error;
            for (int p = 0; p < 3; p++) e.bytes[mq + 1][p] = (uint16_t)(pb[p] >> 3);
            e.overquant = q;
            return;
        }
        prev_bits = bits;
        prev_error = error;
    }
    e.bits[mq + 1] = prev_bits;
    e.score[mq + 1] = prev_error;
}

// Fixed quantiser: warp per (slice, plane). grid.y = plane.
__global__ void k_force_sizes(EncParams P)
{
    __shared__ WarpQTable tab[kWarps];
    const EncGeom& g = P.g;
    const int si = (int)warp_index();
    const int p = (int)blockIdx.y;
    if (si >= g.total_slices) return;
    const SliceGeom s = P.slices[si];
    SliceEst& e = P.est[si];
    WarpQTable& t = tab[warp_in_block()];
    const uint8_t* mat = plane_mat(P, p);
    warp_qtable(t, P.tables + TAB_SCAN, mat, g.force_quant);
    int err = 0;
    const int bits = warp_estimate_plane(&err, slice_coeff(P, p, si), s.mbs * g.bpm[p], t, mat,
                                         g.force_quant);
    int alpha_bytes = 0;
    if (p == 0 && g.alpha_bits) {
        AlphaFetch af;
        af.init(g, alpha_view(P), s);
        int est = 0;
        warp_estimate_alpha(af, s.mbs * 256, &est, &alpha_bytes);
    }
    if (lane_id() != 0) return;
    e.bytes[0][p] = (uint16_t)(bits >> 3);
    if (p) return;
    e.alpha_bytes = alpha_bytes;
    P.slot[si] = 0;
    P.quant[si] = g.force_quant;
}

// The trellis, one column of slices at a time: k_trellis_start (thread per
// row), k_trellis_step for every slice column (thread per row and
// quantiser node), k_trellis_finish (thread per row).
__device__ __forceinline__ TrellisNode* row_nodes(const EncParams& P, int r)
{
    return P.nodes + (size_t)r * (P.g.slices_width + 1) * TRELLIS_WIDTH;
}

__global__ void k_trellis_start(EncParams P)
{
    const int r = (int)thread_index();
    if (r >= layout_rows(P.g)) return;
    trellis_start(P.g, row_nodes(P, r));
}

__global__ void k_trellis_step(EncParams P, int mb)
{
    const EncGeom& g = P.g;
    const unsigned nq = (unsigned)(g.max_quant + 2 - g.min_quant);
    const unsigned i = thread_index();
    const int r = (int)(i / nq), q = g.min_quant + (int)(i - (unsigned)r * nq);
    if (r >= layout_rows(g)) return;
    const int si = r * g.slices_width + mb;
    const SliceGeom s = P.slices[si];
    trellis_node(g, P.est[si], row_nodes(P, r), mb, s.mb_x + s.mbs, q);
}

__global__ void k_trellis_finish(EncParams P)
{
    const EncGeom& g = P.g;
    const int r = (int)thread_index();
    if (r >= layout_rows(g)) return;
    const size_t first = (size_t)r * g.slices_width;
    trellis_finish(g, row_nodes(P, r), P.slot + first, P.quant + first);
}

__device__ __forceinline__ int slice_plane_bytes(const EncParams& P, int si, int p)
{
    const SliceEst& e = P.est[si];
    return p < 3 ? e.bytes[P.slot[si]][p] : e.alpha_bytes;
}

// Layout, in three passes instead of one thread walking every slice:
// slice sizes in parallel, their sums per macroblock row in parallel, then
// one thread walks the rows (a few hundred at most) for the row offsets and
// writes the frame and picture headers. Each slice's own offset is the row
// offset plus the sizes before it in the row; k_encode adds that up.
// Slices are numbered picture-major, then by row, so row r holds slices
// [r * slices_width, (r + 1) * slices_width).
// result[] is cleared by the host before k_slice_sizes.
__global__ void k_slice_sizes(EncParams P)
{
    const EncGeom& g = P.g;
    const int si = (int)thread_index();
    if (si >= g.total_slices) return;
    uint32_t sz = (uint32_t)slice_header_size(g);
    for (int p = 0; p < g.num_planes; p++) sz += (uint32_t)slice_plane_bytes(P, si, p);
    if (sz > 65535) atomicOr(&P.result[1], (uint32_t)NVPRORES_ERR_SLICE_TOO_LARGE);
    P.size[si] = sz;
}

__global__ void k_row_sizes(EncParams P)
{
    const EncGeom& g = P.g;
    const int r = (int)thread_index();
    if (r >= layout_rows(g)) return;
    const uint32_t* sz = P.size + (size_t)r * g.slices_width;
    uint32_t sum = 0;
    for (int k = 0; k < g.slices_width; k++) sum += sz[k];
    P.row_size[r] = sum;
}

__device__ __forceinline__ uint32_t picture_header_bytes(const EncGeom& g)
{
    return 8 + 2 * (uint32_t)g.slices_per_picture;
}

__global__ void k_layout(EncParams P)
{
    if (thread_index() != 0) return;
    const EncGeom& g = P.g;
    uint32_t pos = (uint32_t)P.frame_header_len;
    uint32_t pic_start[2] = { 0, 0 };
    for (int pic = 0, r = 0; pic < g.ppf; pic++) {
        pic_start[pic] = pos;
        pos += picture_header_bytes(g);
        for (int y = 0; y < g.mb_height; y++, r++) {
            P.row_start[r] = pos;
            pos += P.row_size[r];
        }
    }
    P.result[0] = pos;
    if (P.result[1] || pos > P.capacity) return;
    uint8_t* dst = P.dst;
    for (int i = 0; i < P.frame_header_len; i++) dst[i] = P.frame_header[i];
    put_be32(dst, pos);
    for (int pic = 0; pic < g.ppf; pic++) {
        uint32_t end = pic + 1 < g.ppf ? pic_start[pic + 1] : pos;
        write_picture_header(g, dst + pic_start[pic], end - pic_start[pic]);
    }
}

// Packet offset of slice si: its row's offset plus the slices before it.
__device__ __forceinline__ uint32_t slice_offset(const EncParams& P, int si)
{
    const int r = si / P.g.slices_width, first = r * P.g.slices_width;
    uint32_t offset = P.row_start[r];
    for (int k = first; k < si; k++) offset += P.size[k];
    return offset;
}

__device__ __forceinline__ bool encode_skipped(const EncParams& P)
{
    return P.result[1] != 0 || P.result[0] > P.capacity;
}

// grid.y = plane, a warp per slice. The plane-0 warp also writes the
// slice header and the slice's size table entry.
__global__ void k_encode(EncParams P)
{
    __shared__ WarpQTable tab[kWarps];
    __shared__ WarpRing ring[kWarps];
    const EncGeom& g = P.g;
    const int p = (int)blockIdx.y;
    if (encode_skipped(P)) return;
    const int si = (int)warp_index();
    if (si >= g.total_slices) return;
    const SliceGeom s = P.slices[si];
    int pb[4] = { 0, 0, 0, 0 };
    for (int k = 0; k < g.num_planes; k++) pb[k] = slice_plane_bytes(P, si, k);
    uint8_t* out = P.dst + slice_offset(P, si);
    if (p == 3) {
        AlphaFetch af;
        af.init(g, alpha_view(P), s);
        const uint32_t bytes = warp_encode_alpha(&ring[warp_in_block()],
                                                 out + slice_header_size(g) + pb[0] + pb[1] + pb[2],
                                                 (uint32_t)pb[3], af, s.mbs * 256);
        if (lane_id() == 0 && bytes != (uint32_t)pb[3]) atomicOr(&P.result[2], 1u);
        return;
    }
    if (p == 0 && lane_id() == 0) {
        const int pic_first_row = s.picture * g.mb_height;
        const uint32_t table = P.row_start[pic_first_row] - picture_header_bytes(g) + 8;
        put_be16(P.dst + table + 2 * (si - s.picture * g.slices_per_picture), P.size[si]);
        write_slice_header(g, out, P.quant[si], pb);
    }
    out += slice_header_size(g);
    for (int k = 0; k < p; k++) out += pb[k];
    WarpQTable& t = tab[warp_in_block()];
    const uint8_t* mat = plane_mat(P, p);
    warp_qtable(t, P.tables + TAB_SCAN, mat, P.quant[si]);
    const uint32_t bytes = warp_encode_plane(&ring[warp_in_block()], out, (uint32_t)pb[p],
                                             slice_coeff(P, p, si), s.mbs * g.bpm[p], t, mat,
                                             P.quant[si]);
    if (lane_id() == 0 && bytes != (uint32_t)pb[p]) atomicOr(&P.result[2], 1u);
}

// Copies the coded frame (result[0] bytes) to dst, unless coding failed or
// the frame does not fit src_cap (it was not coded) or dst_cap. The size is
// only known on the device; reading it here saves a host round trip before
// a sized copy. dst may be device memory or mapped page-locked host memory.
__global__ void k_copy_out(const uint8_t* src, uint64_t src_cap, uint8_t* dst, uint64_t dst_cap,
                           const uint32_t* result)
{
    const uint64_t n = result[0];
    if (result[1] || n > src_cap || n > dst_cap) return;
    const uint64_t i = (uint64_t)thread_index() * 16;
    if (i >= n) return;
    if (i + 16 <= n && aligned16(dst) && aligned16(src)) {
        store16(dst + i, load16(src + i));
    } else {
        const uint64_t end = i + 16 < n ? i + 16 : n;
        for (uint64_t k = i; k < end; k++) dst[k] = pr_ldg(src + k);
    }
}

// ------------------------------------------------------------- decoder

__device__ __forceinline__ int dec_bpm(const DecParams& P, int p)
{
    return (p == 0 || P.chroma_444) ? 4 : 2;
}

// li: the slice's index within the chunk.
__device__ __forceinline__ int16_t* dec_coeff(const DecParams& P, int p, int li)
{
    return P.coeff[p] + ((size_t)li << P.coeff_shift[p]) * 64;
}

// Which 16-byte groups of a plane's coefficients were written: a 64-bit
// word per octet of blocks. With 8 or more blocks, scan position i of
// block b is in group i * (blocks / 8) + b / 8, so word b / 8 has bit i
// for it; with fewer (one word), bit = group.
struct GroupMask {
    int octet_shift;   // log2(blocks / 8), or -1 for fewer than 8 blocks
    __device__ __forceinline__ explicit GroupMask(int blocks)
        : octet_shift(blocks >= 8 ? __ffs(blocks >> 3) - 1 : -1) {}
    __device__ __forceinline__ int words(int blocks) const { return blocks >= 8 ? blocks >> 3 : 1; }
    __device__ __forceinline__ void locate(uint32_t g, int* word, int* bit) const
    {
        if (octet_shift >= 0) {
            *word = (int)(g & ((1u << octet_shift) - 1));
            *bit = (int)(g >> octet_shift);
        } else {
            *word = 0;
            *bit = (int)g;
        }
    }
};

// Writes a plane's coefficients in rising positions, 8 at a time: the
// group of 8 being filled is kept in registers and stored with one 16-byte
// store when a later position is written. Groups with no coefficient are
// not written at all (that cost clean content up to 14% in zero stores);
// the mask (GroupMask) tells the IDCT which groups hold data, and it reads
// zeros for the others. out is 16-byte aligned.
struct CoeffWriter {
    int16_t* out;
    GroupMask gm;
    uint32_t group = 0;           // position / 8 of the group in lo, hi
    unsigned long long lo = 0, hi = 0;
    unsigned long long m[4] = { 0, 0, 0, 0 };   // GroupMask words

    __device__ __forceinline__ CoeffWriter(int16_t* o, int blocks) : out(o), gm(blocks) {}
    __device__ __forceinline__ void flush()
    {
        store16(out + group * 8, make_uint4((uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi,
                                            (uint32_t)(hi >> 32)));
        int word, bit;
        gm.locate(group, &word, &bit);
        const unsigned long long b = 1ull << bit;
        m[0] |= word == 0 ? b : 0;
        m[1] |= word == 1 ? b : 0;
        m[2] |= word == 2 ? b : 0;
        m[3] |= word == 3 ? b : 0;
        lo = hi = 0;
    }
    __device__ __forceinline__ void put(uint32_t pos, int v)
    {
        const uint32_t g = pos >> 3;
        if (g != group) {
            flush();
            group = g;
        }
        const unsigned long long bits = (unsigned long long)(uint16_t)v << (16 * (pos & 3));
        if (pos & 4) hi |= bits;
        else lo |= bits;
    }
};

// Stores a plane's GroupMask words (4 per slice and plane).
__device__ __forceinline__ void store_mask(unsigned long long* dst, const unsigned long long* m, int words)
{
    for (int k = 0; k < words; k++) dst[k] = m[k];
}

// decode_slice_plane for the GPU, into coded order: coefficient i of the
// scan in block b goes to out[i * blocks + b], the decoder's running
// position. Each thread then writes its plane from front to back, zeros
// included, in whole 16-byte groups (CoeffWriter), so no clearing is
// needed and DRAM sees whole sectors. The block-major layout of the CPU
// decoder (out[b * 64 + scan[i]], cleared first) scattered 2-byte stores
// 128 bytes apart; once several frames' coefficients outgrew the L2 cache
// they went to DRAM as partial sectors.
// mask receives the plane's GroupMask words (CoeffWriter).
__device__ bool dec_plane_coded(const uint8_t* buf, int size, int16_t* out, int blocks, bool chroma,
                                unsigned long long* mask)
{
    const uint32_t total = 64u * (uint32_t)blocks;
    CoeffWriter w(out, blocks);
    const int words = w.gm.words(blocks);
    if (chroma && size <= 0) {   // empty chroma scans simulate greyscale
        store_mask(mask, w.m, words);
        return true;
    }
    BitReader br;
    br.init(buf, (uint32_t)size);

    uint32_t code;
    if (!decode_codeword(br, FIRST_DC_CB, &code)) return false;
    int16_t prev_dc = (int16_t)((int)(code >> 1) ^ -(int)(code & 1));
    w.put(0, prev_dc);
    code = 5;
    int sign = 0;
    for (int i = 1; i < blocks; i++) {
        if (!decode_codeword(br, dc_codebook((int)(code < 6u ? code : 6u)), &code)) return false;
        if (code) sign ^= -(int)(code & 1);
        else sign = 0;
        prev_dc = (int16_t)((uint32_t)(int)prev_dc + ((((code + 1) >> 1) ^ (uint32_t)sign) - (uint32_t)sign));
        w.put((uint32_t)i, prev_dc);
    }

    uint32_t run = 4, level = 2;
    for (uint32_t pos = (uint32_t)blocks - 1;;) {
        int left_bits = br.left();
        if (left_bits <= 0 || (left_bits < 32 && !(br.show32() >> (32 - left_bits)))) break;
        if (!decode_codeword(br, run_to_cb((int)(run < 15u ? run : 15u)), &run)) return false;
        pos += run + 1;
        if (pos >= total) return false;
        int s;
        if (!decode_codeword_t<true>(br, lev_to_cb((int)(level < 9u ? level : 9u)), &level, &s)) return false;
        level += 1;
        w.put(pos, (int)((level ^ (uint32_t)s) - (uint32_t)s));
    }
    w.flush();
    store_mask(mask, w.m, words);
    return true;
}

// grid.y = plane. Writes each decoded plane's nonzero groups of
// coefficients in coded order and their mask (dec_plane_coded), so the
// buffer needs no clearing.
__global__ void k_dec_entropy(DecParams P)
{
    const int li = (int)thread_index();
    const int p = (int)blockIdx.y;
    if (li >= P.slice_count) return;
    const int si = P.first_slice + li;
    const DecSlice s = P.slices[si];
    const uint8_t* buf = P.packet + s.offset;
    DecSliceHeader sh;
    uint8_t* st = P.status + (size_t)si * 3 + p;
    if (!parse_slice_header(buf, (int)s.size, &sh)) {
        *st = 0;
        atomicOr(P.errors, 1);
        return;
    }
    if (p == 0) P.qscale[si] = sh.qscale;
    const uint8_t* data = buf + sh.hdr_size;
    for (int k = 0; k < p; k++) data += sh.size[k];
    const int nb = s.mbs * dec_bpm(P, p);
    bool ok = dec_plane_coded(data, sh.size[p], dec_coeff(P, p, li), nb, p > 0,
                              P.coeff_mask + ((size_t)si * 3 + p) * 4);
    *st = ok ? 1 : 0;
    if (!ok) atomicOr(P.errors, 1);
}

// The CPU decoder stops at the first plane that fails; planes before it are
// still reconstructed.
__device__ __forceinline__ bool planes_ok(const DecParams& P, int si, int upto)
{
    for (int k = 0; k <= upto; k++)
        if (!P.status[(size_t)si * 3 + k]) return false;
    return true;
}

// grid.y = plane
__global__ void k_dec_idct(DecParams P)
{
    const unsigned i = thread_index();
    const int p = (int)blockIdx.y;
    const int shift = P.coeff_shift[p];
    const int li = (int)(i >> shift), b = (int)(i & ((1u << shift) - 1));
    if (li >= P.slice_count) return;
    const int si = P.first_slice + li;
    const DecSlice s = P.slices[si];
    const int bpm = dec_bpm(P, p);
    if (b >= s.mbs * bpm || !planes_ok(P, si, p)) return;
    const bool chroma = p > 0;
    // Coded order (dec_plane_coded): coefficient k of block b is at scan
    // position iscan[k], so the lanes of a warp (consecutive blocks) read
    // consecutive coefficients.
    // Groups the entropy decoder did not write (GroupMask) are zero.
    const int nb = s.mbs * bpm;
    const int16_t* src = dec_coeff(P, p, li);
    const GroupMask gm(nb);
    const bool wide = gm.octet_shift >= 0;
    const unsigned long long m = __ldg(P.coeff_mask + ((size_t)si * 3 + p) * 4 + (wide ? b >> 3 : 0));
    const uint8_t* iscan = P.tables + TAB_ISCAN;
    int16_t blk[64];
    PR_UNROLL
    for (int k = 0; k < 64; k++) {
        const int i = (int)pr_ldg(iscan + k), pos = i * nb + b;
        const int bit = wide ? i : pos >> 3;
        blk[k] = (m >> bit) & 1 ? __ldg(src + pos) : (int16_t)0;
    }
    idct_put_block(blk, P.tables + (chroma ? TAB_CHROMA : TAB_LUMA), P.qscale[si], P.precision);
    int dx, dy;
    block_offset(bpm, chroma, b % bpm, &dx, &dy);
    const int mbw = (!chroma || P.chroma_444) ? 16 : 8;
    const int pw = chroma ? P.planes.cw : P.width;
    const int x0 = (s.mb_x + b / bpm) * mbw + dx;
    const int ppf = P.interlaced ? 2 : 1;
    const int off = P.interlaced ? (((s.picture == 0) ? 1 : 0) ^ P.tff) : 0;
    uint16_t* dstp = P.planes.p[p];
    const int stride = P.planes.stride[p];
    for (int r = 0; r < 8; r++) {
        int y = ((s.mb_y << 4) + dy + r) * ppf + off;
        if (y >= P.height) break;
        uint16_t* row = dstp + (size_t)y * stride + x0;
        if (x0 + 8 <= pw && aligned16(row)) {
            store16(row, pack8(blk + r * 8));
        } else {
            for (int c = 0; c < 8; c++)
                if (x0 + c < pw) row[c] = (uint16_t)blk[r * 8 + c];
        }
    }
}

struct AlphaStore {
    uint16_t* plane;
    int stride, sw, x0, y0, ppf, off, w, h;
    PR_HD void operator()(int i, int v) const
    {
        int r = i / sw, c = i - r * sw;
        int y = (y0 + r) * ppf + off, x = x0 + c;
        if (y < h && x < w) plane[(size_t)y * stride + x] = (uint16_t)v;
    }
};

__global__ void k_dec_alpha(DecParams P)
{
    const int si = (int)thread_index();
    if (si >= P.num_slices || !planes_ok(P, si, 2)) return;
    const DecSlice s = P.slices[si];
    const uint8_t* buf = P.packet + s.offset;
    DecSliceHeader sh;
    parse_slice_header(buf, (int)s.size, &sh);
    if (sh.size[3] <= 0) return;
    BitReader br;
    br.init(buf + sh.hdr_size + sh.size[0] + sh.size[1] + sh.size[2], (uint32_t)sh.size[3]);
    AlphaStore st;
    st.plane = P.planes.p[3];
    st.stride = P.planes.stride[3];
    st.sw = 16 * s.mbs;
    st.x0 = s.mb_x << 4;
    st.y0 = s.mb_y << 4;
    st.ppf = P.interlaced ? 2 : 1;
    st.off = P.interlaced ? (((s.picture == 0) ? 1 : 0) ^ P.tff) : 0;
    st.w = P.width;
    st.h = P.height;
    decode_alpha(br, s.mbs * 256, P.alpha_info == 2 ? 16 : 8, P.precision, st);
}

// grid.y = row
__global__ void k_pack(Planes16 pl, int prec, int has_alpha, ImageDesc out, int units)
{
    int u = (int)thread_index();
    if (u >= units) return;
    pack_unit(pl, prec, has_alpha, out, u, (int)blockIdx.y);
}

} // namespace

// ------------------------------------------------------------- launchers

void launch_unpack(const ImageDesc& img, const Planes16& pl, int height, cudaStream_t stream)
{
    int units = units_per_row(img.format, img.width);
    PR_LAUNCH(k_unpack, pr_grid(units, (unsigned)height), stream, img, pl, units);
}

void launch_fdct(const EncParams& p, cudaStream_t stream)
{
    int mb = 0;
    for (int k = 0; k < 3; k++) mb = mb > p.g.max_blocks[k] ? mb : p.g.max_blocks[k];
    PR_LAUNCH(k_fdct, pr_grid((long long)p.g.total_slices * mb, 3), stream, p);
}

void launch_force_sizes(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_force_sizes, warp_grid(p.g.total_slices, 3), stream, p);
}

int est_work_blocks_per_sm()
{
    int n = 0;
    const cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_est_work, kThreads, 0);
    return e == cudaSuccess && n > 0 ? n : 1;
}

// Quantisers of a slice that a short overquant pass estimates before the
// others (k_oq_bound's window); NVPRORES_CUDA_OQ_WINDOW sets it, 0 turns it
// off.
static int oq_window()
{
    const char* e = std::getenv("NVPRORES_CUDA_OQ_WINDOW");
    return e && *e ? std::atoi(e) : kOverquantWindow;
}

void launch_estimate(const EncParams& p, cudaStream_t stream)
{
    const EncGeom& g = p.g;
    if (g.alpha_bits) PR_LAUNCH(k_alpha_est, warp_grid(g.total_slices), stream, p);
    const int nq = g.max_quant - g.min_quant + 1;
    const long long ests = (long long)g.total_slices * nq;
    if (ests * 3 >= p.serial_threads)
        PR_LAUNCH(k_est_planes_thread, pr_grid(ests, 3), stream, p, g.min_quant, nq);
    else
        PR_LAUNCH(k_est_planes_warp, warp_grid(ests, 3), stream, p, g.min_quant, nq);
    PR_LAUNCH(k_est_q, pr_grid(g.total_slices), stream, p);
    // Overquant search up to q = 128 in two passes: the first quantisers
    // above max_quant, where ordinary content settles, then all the rest at
    // once. Each pass costs about one serial slice estimate of latency, so
    // few passes are better; the first one keeps work small for slices that
    // fit early.
    const int first = g.max_quant + 1;
    const int n1 = pr_min(kOverquantPass, 129 - first);
    const int passes[2][2] = { { first, n1 }, { first + n1, 129 - first - n1 } };
    static const int window = oq_window();
    if (n1 > 0) PR_LAUNCH(k_oq_hist, warp_grid(g.total_slices, 3), stream, p);
    for (int k = 0; k < 2; k++) {
        const int q0 = passes[k][0], n = passes[k][1];
        if (n <= 0) continue;
        const long long items = (long long)g.total_slices * n;
        // pass k: list 2k, and 2k + 1 for the second list of a windowed pass
        const int w = n <= OQ_COARSE_MAX && window < n ? window : 0;
        const dim3 grid((unsigned)pr_min((long long)p.work_blocks, (items * 3 + kWarps - 1) / kWarps), 3);
        PR_LAUNCH(k_oq_bound_all, pr_grid(g.total_slices), stream, p, q0, n);
        PR_LAUNCH(k_oq_bound, pr_grid((long long)g.total_slices * ((n + 31) & ~31)), stream, p,
                  q0, n, 2 * k, w);
        // The blocks the device runs at once; their warps take tasks from
        // the list's counter until it runs out.
        // A windowed pass: its second list always per warp, which skips
        // above the fits of the first. The per-thread form starts every
        // item at once, so it would skip none, and the items left are the
        // slices' hardest planes, where one thread's walk takes hundreds of
        // microseconds.
        PR_LAUNCH(k_est_work, grid, stream, p, q0, 2 * k, 0);
        if (w) PR_LAUNCH(k_est_work, grid, stream, p, q0, 2 * k + 1, 1);
        PR_LAUNCH(k_overquant, pr_grid(g.total_slices), stream, p, q0, n);
    }
}

void launch_trellis(const EncParams& p, cudaStream_t stream)
{
    const int rows = layout_rows(p.g), nq = p.g.max_quant + 2 - p.g.min_quant;
    PR_LAUNCH(k_trellis_start, pr_grid(rows), stream, p);
    for (int mb = 0; mb < p.g.slices_width; mb++)
        PR_LAUNCH(k_trellis_step, pr_grid((long long)rows * nq), stream, p, mb);
    PR_LAUNCH(k_trellis_finish, pr_grid(rows), stream, p);
}

void launch_slice_sizes(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_slice_sizes, pr_grid(p.g.total_slices), stream, p);
    PR_LAUNCH(k_row_sizes, pr_grid(layout_rows(p.g)), stream, p);
}

void launch_layout(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_layout, pr_grid(1), stream, p);
}

void launch_encode(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_encode, warp_grid(p.g.total_slices, (unsigned)p.g.num_planes), stream, p);
}

void launch_copy_out(const uint8_t* src, uint64_t src_cap, uint8_t* dst, uint64_t dst_cap,
                     const uint32_t* result, cudaStream_t stream)
{
    PR_LAUNCH(k_copy_out, pr_grid((long long)((src_cap + 15) / 16)), stream, src, src_cap, dst,
              dst_cap, result);
}

void launch_decode_entropy(const DecParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_dec_entropy, pr_grid(p.slice_count, 3), stream, p);
}

void launch_decode_idct(const DecParams& p, cudaStream_t stream)
{
    int shift = 0;
    for (int k = 0; k < 3; k++) shift = shift > p.coeff_shift[k] ? shift : p.coeff_shift[k];
    PR_LAUNCH(k_dec_idct, pr_grid((long long)p.slice_count << shift, 3), stream, p);
}

void launch_decode_alpha(const DecParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_dec_alpha, pr_grid(p.num_slices), stream, p);
}

void launch_pack(const Planes16& pl, int precision, int has_alpha, const ImageDesc& out,
                 cudaStream_t stream)
{
    int units = units_per_row(out.format, out.width);
    PR_LAUNCH(k_pack, pr_grid(units, (unsigned)out.height), stream, pl, precision, has_alpha, out,
              units);
}

} // namespace gpu
} // namespace nvpr
