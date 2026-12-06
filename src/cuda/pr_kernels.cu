// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CUDA kernels. Each kernel calls the same pr_core.h / pr_slice.h /
 * pr_formats.h routines as the CPU reference, so the GPU output is the CPU
 * output: the per-thread arithmetic is identical and only the iteration
 * order across threads differs.
 *
 * Encoder pipeline (one frame):
 *   k_unpack        caller image -> 10-bit planes           thread / sample unit
 *   k_fdct          10-bit integer FDCT, all planes         thread / 8x8 block
 *                   (coefficients stored scan-major, see ScanMajor)
 *   k_alpha_est     alpha rate estimate + exact size        thread / slice
 *   k_est_planes    plane bits and error, min..max quant    thread / (slice, plane, q)
 *   k_est_q         sums per quantiser, overquant start     thread / slice
 *   overquant search, two passes over q = max_quant+1 .. 128:
 *     k_oq_bound_all  one lower bound for the whole pass    thread / slice
 *     k_oq_bound      lower bound per q; the q that may     thread / (slice, q)
 *                     fit go to a work list
 *     k_est_work      estimates of the work list            thread / (item, plane), grid-stride
 *     k_overquant     first q that fits, as prores_ks       thread / slice
 *   k_force_sizes   (fixed qscale instead of the estimation above)
 *   k_trellis_start / k_trellis_step / k_trellis_finish
 *                   per-row quantiser trellis, one launch   thread / (MB row, q)
 *                   per slice column
 *   k_slice_sizes   slice sizes                             thread / slice
 *   k_row_sizes     sum of slice sizes per MB row           thread / MB row
 *   k_layout        row offsets, frame/picture headers      1 thread
 *   k_encode        slice offset, slice table entry,
 *                   entropy coding into the final packet    thread / (slice, plane)
 *   k_copy_out      frame -> caller buffer or mapped host   thread / 16 bytes
 *
 * Decoder pipeline:
 *   k_dec_entropy   slice header + VLC decode into          thread / (slice, plane)
 *                   coefficients the host cleared
 *   k_dec_idct      dequant + IDCT + clip + store           thread / 8x8 block
 *   k_dec_alpha     alpha run decode                        thread / slice
 *   k_pack          planes -> caller format                 thread / sample unit
 */
#include "pr_cuda.h"

#include <cstring>

namespace nvpr {
namespace gpu {

#if defined(NVPRORES_CUDA_EMU)
#define PR_LAUNCH(kernel, grid, stream, ...)                                                  \
    cuda_emu::launch(grid, dim3(kThreads), stream, [=] { kernel(__VA_ARGS__); })
#else
#define PR_LAUNCH(kernel, grid, stream, ...)                                                  \
    kernel<<<grid, kThreads, 0, stream>>>(__VA_ARGS__)
#endif

namespace {

constexpr int kThreads = 128;
// Quantisers per overquant pass (<= QEST_SLOTS).
constexpr int kOverquantPass = OVERQUANT_PASS;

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

// 16-byte accesses: 8 samples or coefficients at once.
__device__ __forceinline__ bool aligned16(const void* p) { return ((uintptr_t)p & 15) == 0; }

__device__ __forceinline__ uint4 load16(const void* p)
{
#if defined(NVPRORES_CUDA_EMU)
    uint4 v;
    std::memcpy(&v, p, 16);
    return v;
#else
    return __ldg((const uint4*)p);
#endif
}

__device__ __forceinline__ void store16(void* p, uint4 v)
{
#if defined(NVPRORES_CUDA_EMU)
    std::memcpy(p, &v, 16);
#else
    *(uint4*)p = v;
#endif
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

__global__ void k_alpha_est(EncParams P)
{
    const EncGeom& g = P.g;
    const int si = (int)thread_index();
    if (si >= g.total_slices) return;
    const SliceGeom s = P.slices[si];
    AlphaFetch af;
    af.init(g, alpha_view(P), s);
    P.alpha_est[si] = estimate_alpha(s.mbs * 256, g.alpha_bits, af);
    P.est[si].alpha_bytes = alpha_exact_bytes(af, s.mbs * 256);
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

__device__ __forceinline__ void est_plane_into(const EncParams& P, int si, int p, int q0, int j)
{
    const SliceGeom s = P.slices[si];
    int error = 0;
    const int bits = estimate_plane(&error, slice_coeff(P, p, si), s.mbs * P.g.bpm[p],
                                    P.tables + TAB_SCAN, plane_mat(P, p), q0 + j);
    int* out = qest_slot(P, si, p, j);
    out[0] = bits;
    out[1] = error;
}

// Every (slice, plane) at quantisers q0 .. q0 + n - 1. Lanes of one
// (slice, plane) stay adjacent so they share coefficient loads.
// grid.y = plane.
__global__ void k_est_planes(EncParams P, int q0, int n)
{
    const unsigned i = thread_index();
    const int si = (int)(i / (unsigned)n), j = (int)(i - (unsigned)si * (unsigned)n);
    if (si >= P.g.total_slices) return;
    est_plane_into(P, si, (int)blockIdx.y, q0, j);
}

// Overquant pass over quantisers q0 .. q0 + n - 1, step 1: thread per
// (slice, q) of the slices still searching. A q below 127 whose lower bound
// (bound_plane) is over the slice budget cannot be the first to fit, so its
// bits are recorded as "too many" without an estimate. The other quantisers
// go to work list `list` for k_est_work; q = 127 and 128 always do, since a
// slice where nothing fits takes their values. Dense work lists keep every
// lane of a warp busy with a real estimate.
__global__ void k_oq_bound(EncParams P, int q0, int n, int list)
{
    const EncGeom& g = P.g;
    const unsigned i = thread_index();
    const int si = (int)(i / (unsigned)n), j = (int)(i - (unsigned)si * (unsigned)n);
    if (si >= g.total_slices) return;
    if (P.est[si].overquant >= 0) return;
    const int q = q0 + j;
    if (q < 127) {
        const SliceGeom s = P.slices[si];
        const int budget = g.bits_per_mb * s.mbs;
        int bound = P.qall[si] ? budget + 1 : (g.alpha_bits ? P.alpha_est[si] : 0);
        for (int p = 0; p < 3 && bound <= budget; p++)
            bound += bound_plane(slice_coeff(P, p, si), s.mbs * g.bpm[p], P.tables + TAB_SCAN,
                                 plane_mat(P, p), q);
        if (bound > budget) {
            for (int p = 0; p < 3; p++) {
                int* out = qest_slot(P, si, p, j);
                out[0] = QEST_TOO_MANY;
                out[1] = 0;
            }
            return;
        }
    }
    const int k = atomicAdd(&P.work_count[list], 1);
    P.work[k] = si * QEST_SLOTS + j;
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
        for (int p = 0; p < 3 && bound <= budget; p++)
            bound += bound_plane_upto(slice_coeff(P, p, si), s.mbs * g.bpm[p], P.tables + TAB_SCAN,
                                      plane_mat(P, p), qtop);
        all_over = bound > budget;
    }
    P.qall[si] = all_over;
}

// Step 2: the plane estimates of the work list, grid-stride. grid.y = plane.
__global__ void k_est_work(EncParams P, int q0, int list)
{
    const int count = *(volatile int*)&P.work_count[list];
    const int p = (int)blockIdx.y;
    for (int t = (int)thread_index(); t < count; t += (int)(gridDim.x * blockDim.x)) {
        const int w = P.work[t];
        est_plane_into(P, w / QEST_SLOTS, p, q0, w % QEST_SLOTS);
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
    if (si == 0) P.work_count[0] = P.work_count[1] = 0;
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

__global__ void k_force_sizes(EncParams P)
{
    const EncGeom& g = P.g;
    const int si = (int)thread_index();
    if (si >= g.total_slices) return;
    const SliceGeom s = P.slices[si];
    SliceEst& e = P.est[si];
    const uint8_t* scan = P.tables + TAB_SCAN;
    for (int p = 0; p < 3; p++) {
        int err = 0;
        e.bytes[0][p] = (uint16_t)(estimate_plane(&err, slice_coeff(P, p, si),
                                                  s.mbs * g.bpm[p], scan, plane_mat(P, p),
                                                  g.force_quant) >> 3);
    }
    e.alpha_bytes = 0;
    if (g.alpha_bits) {
        AlphaFetch af;
        af.init(g, alpha_view(P), s);
        e.alpha_bytes = alpha_exact_bytes(af, s.mbs * 256);
    }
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

// grid.y = plane
__global__ void k_encode(EncParams P)
{
    const EncGeom& g = P.g;
    const int si = (int)thread_index();
    const int p = (int)blockIdx.y;
    if (si >= g.total_slices) return;
    if (P.result[1] != 0 || P.result[0] > P.capacity) return;
    const SliceGeom s = P.slices[si];
    const int hs = slice_header_size(g);
    const int r = si / g.slices_width, first = r * g.slices_width;
    uint32_t offset = P.row_start[r];
    for (int k = first; k < si; k++) offset += P.size[k];
    int pb[4] = { 0, 0, 0, 0 };
    for (int k = 0; k < g.num_planes; k++) pb[k] = slice_plane_bytes(P, si, k);
    uint8_t* out = P.dst + offset;
    if (p == 0) {
        // this slice's entry in its picture's slice size table
        const int pic_first_row = s.picture * g.mb_height;
        const uint32_t table = P.row_start[pic_first_row] - picture_header_bytes(g) + 8;
        put_be16(P.dst + table + 2 * (si - s.picture * g.slices_per_picture), P.size[si]);
        write_slice_header(g, out, P.quant[si], pb);
    }
    out += hs;
    for (int k = 0; k < p; k++) out += pb[k];
    BitWriter bw;
    bw.init(out, (uint32_t)pb[p]);
    if (p < 3) {
        encode_plane(bw, slice_coeff(P, p, si), s.mbs * g.bpm[p], P.tables + TAB_SCAN,
                     plane_mat(P, p), P.quant[si]);
    } else {
        AlphaFetch af;
        af.init(g, alpha_view(P), s);
        encode_alpha(bw, s.mbs * 256, g.alpha_bits, af);
    }
    if (bw.over || bw.pos != (uint32_t)pb[p]) atomicOr(&P.result[2], 1u);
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

__device__ __forceinline__ int16_t* dec_coeff(const DecParams& P, int p, int si)
{
    return P.coeff[p] + ((size_t)si << P.coeff_shift[p]) * 64;
}

// grid.y = plane. Coefficients arrive zeroed (cudaMemsetAsync on the host).
__global__ void k_dec_entropy(DecParams P)
{
    const int si = (int)thread_index();
    const int p = (int)blockIdx.y;
    if (si >= P.num_slices) return;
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
    bool ok = decode_slice_plane(data, sh.size[p], dec_coeff(P, p, si), nb, P.tables + TAB_SCAN,
                                 p > 0);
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
    const int si = (int)(i >> shift), b = (int)(i & ((1u << shift) - 1));
    if (si >= P.num_slices) return;
    const DecSlice s = P.slices[si];
    const int bpm = dec_bpm(P, p);
    if (b >= s.mbs * bpm || !planes_ok(P, si, p)) return;
    const bool chroma = p > 0;
    const int16_t* src = dec_coeff(P, p, si) + (size_t)b * 64;
    int16_t blk[64];
    for (int r = 0; r < 8; r++) unpack8(load16(src + 8 * r), blk + 8 * r);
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
    PR_LAUNCH(k_force_sizes, pr_grid(p.g.total_slices), stream, p);
}

void launch_estimate(const EncParams& p, cudaStream_t stream)
{
    const EncGeom& g = p.g;
    if (g.alpha_bits) PR_LAUNCH(k_alpha_est, pr_grid(g.total_slices), stream, p);
    const int nq = g.max_quant - g.min_quant + 1;
    PR_LAUNCH(k_est_planes, pr_grid((long long)g.total_slices * nq, 3), stream, p, g.min_quant, nq);
    PR_LAUNCH(k_est_q, pr_grid(g.total_slices), stream, p);
    // Overquant search up to q = 128 in two passes: the first quantisers
    // above max_quant, where ordinary content settles, then all the rest at
    // once. Each pass costs about one serial slice estimate of latency, so
    // few passes are better; the first one keeps work small for slices that
    // fit early.
    const int first = g.max_quant + 1;
    const int n1 = pr_min(kOverquantPass, 129 - first);
    const int passes[2][2] = { { first, n1 }, { first + n1, 129 - first - n1 } };
    for (int k = 0; k < 2; k++) {
        const int q0 = passes[k][0], n = passes[k][1];
        if (n <= 0) continue;
        const long long items = (long long)g.total_slices * n;
        PR_LAUNCH(k_oq_bound_all, pr_grid(g.total_slices), stream, p, q0, n);
        PR_LAUNCH(k_oq_bound, pr_grid(items), stream, p, q0, n, k);
        // Enough blocks to fill the device; each thread loops over the list.
        const long long blocks = pr_min(p.work_blocks, (int)((items + kThreads - 1) / kThreads));
        PR_LAUNCH(k_est_work, dim3((unsigned)blocks, 3), stream, p, q0, k);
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
    PR_LAUNCH(k_encode, pr_grid(p.g.total_slices, (unsigned)p.g.num_planes), stream, p);
}

void launch_copy_out(const uint8_t* src, uint64_t src_cap, uint8_t* dst, uint64_t dst_cap,
                     const uint32_t* result, cudaStream_t stream)
{
    PR_LAUNCH(k_copy_out, pr_grid((long long)((src_cap + 15) / 16)), stream, src, src_cap, dst,
              dst_cap, result);
}

void launch_decode_entropy(const DecParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_dec_entropy, pr_grid(p.num_slices, 3), stream, p);
}

void launch_decode_idct(const DecParams& p, cudaStream_t stream)
{
    int shift = 0;
    for (int k = 0; k < 3; k++) shift = shift > p.coeff_shift[k] ? shift : p.coeff_shift[k];
    PR_LAUNCH(k_dec_idct, pr_grid((long long)p.num_slices << shift, 3), stream, p);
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
