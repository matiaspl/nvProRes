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
 *   k_alpha_est     alpha rate estimate + exact size        thread / slice
 *   k_est_q         plane sizes and error per quantiser     thread / (slice, q)
 *   k_overquant     prores_ks overquant search              thread / slice
 *   k_force_sizes   (fixed qscale instead of the three above)
 *   k_trellis       per-row quantiser trellis               thread / MB row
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
    int16_t* out = P.coeff[p] + ((size_t)si * mb + b) * 64;
    for (int r = 0; r < 8; r++) store16(out + 8 * r, pack8(blk + 8 * r));
}

__device__ __forceinline__ const int16_t* slice_coeff(const EncParams& P, int p, int si)
{
    return P.coeff[p] + (size_t)si * P.g.max_blocks[p] * 64;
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

__global__ void k_est_q(EncParams P)
{
    const EncGeom& g = P.g;
    const unsigned nq = (unsigned)(g.max_quant - g.min_quant + 1);
    const unsigned i = thread_index();
    // Threads of one slice stay adjacent so they share coefficient loads.
    const int si = (int)(i / nq), q = g.min_quant + (int)(i - (unsigned)si * nq);
    if (si >= g.total_slices) return;
    const SliceGeom s = P.slices[si];
    SliceEst& e = P.est[si];
    const uint8_t* scan = P.tables + TAB_SCAN;
    int bits = g.alpha_bits ? P.alpha_est[si] : 0, error = 0;
    for (int p = 0; p < 3; p++) {
        int b = estimate_plane(&error, slice_coeff(P, p, si), s.mbs * g.bpm[p], scan,
                               plane_mat(P, p), q);
        e.bytes[q][p] = (uint16_t)(b >> 3);
        bits += b;
    }
    if (bits > 65000 * 8) error = SCORE_LIMIT;
    e.bits[q] = bits;
    e.score[q] = error;
}

__global__ void k_overquant(EncParams P)
{
    const EncGeom& g = P.g;
    const int si = (int)thread_index();
    if (si >= g.total_slices) return;
    const SliceGeom s = P.slices[si];
    SliceEst& e = P.est[si];
    const uint8_t* scan = P.tables + TAB_SCAN;
    const int mq = g.max_quant;
    const int alpha_est = g.alpha_bits ? P.alpha_est[si] : 0;
    if (!g.alpha_bits) e.alpha_bytes = 0;
    if (e.bits[mq] <= g.bits_per_mb * s.mbs) {
        e.bits[mq + 1] = e.bits[mq];
        e.score[mq + 1] = e.score[mq] + 1;
        for (int p = 0; p < 3; p++) e.bytes[mq + 1][p] = e.bytes[mq][p];
        e.overquant = mq;
        return;
    }
    int q, bits = 0, error = 0;
    int pb[3] = { 0, 0, 0 };
    for (q = mq + 1; q < 128; q++) {
        bits = alpha_est;
        error = 0;
        for (int p = 0; p < 3; p++) {
            pb[p] = estimate_plane(&error, slice_coeff(P, p, si), s.mbs * g.bpm[p], scan,
                                   plane_mat(P, p), q);
            bits += pb[p];
        }
        if (bits <= g.bits_per_mb * s.mbs) break;
    }
    e.bits[mq + 1] = bits;
    e.score[mq + 1] = error;
    e.overquant = q;
    if (q == 128) {
        int dummy = 0;
        for (int p = 0; p < 3; p++)
            pb[p] = estimate_plane(&dummy, slice_coeff(P, p, si), s.mbs * g.bpm[p], scan,
                                   plane_mat(P, p), 128);
    }
    for (int p = 0; p < 3; p++) e.bytes[mq + 1][p] = (uint16_t)(pb[p] >> 3);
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

__global__ void k_trellis(EncParams P)
{
    const EncGeom& g = P.g;
    const int r = (int)thread_index();
    if (r >= layout_rows(g)) return;
    size_t first = (size_t)r * g.slices_width;
    trellis_row(g, P.est + first, P.nodes + (size_t)r * (g.slices_width + 1) * TRELLIS_WIDTH,
                P.slot + first, P.quant + first);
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
    if (p.g.alpha_bits) PR_LAUNCH(k_alpha_est, pr_grid(p.g.total_slices), stream, p);
    long long nq = p.g.max_quant - p.g.min_quant + 1;
    PR_LAUNCH(k_est_q, pr_grid((long long)p.g.total_slices * nq), stream, p);
    PR_LAUNCH(k_overquant, pr_grid(p.g.total_slices), stream, p);
}

void launch_trellis(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_trellis, pr_grid(layout_rows(p.g)), stream, p);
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
