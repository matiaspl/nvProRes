// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CUDA kernels. Each kernel calls the same pr_core.h / pr_slice.h /
 * pr_formats.h routines as the CPU reference, so the GPU output is the CPU
 * output: the per-thread arithmetic is identical and only the iteration
 * order across threads differs.
 *
 * Encoder pipeline (one frame):
 *   k_unpack        caller image -> 10-bit planes           thread / sample unit
 *   k_fdct          10-bit integer FDCT                     thread / 8x8 block
 *   k_alpha_est     alpha rate estimate + exact size        thread / slice
 *   k_est_q         plane sizes and error per quantiser     thread / (slice, q)
 *   k_overquant     prores_ks overquant search              thread / slice
 *   k_force_sizes   (fixed qscale instead of the three above)
 *   k_trellis       per-row quantiser trellis               thread / MB row
 *   k_layout        slice offsets, frame/picture headers    1 thread
 *   k_encode        entropy coding into the final packet    thread / (slice, plane)
 *
 * Decoder pipeline:
 *   k_dec_entropy   slice header + VLC decode               thread / (slice, plane)
 *   k_dec_idct      dequant + IDCT + clip + store           thread / 8x8 block
 *   k_dec_alpha     alpha run decode                        thread / slice
 *   k_pack          planes -> caller format                 thread / sample unit
 */
#include "pr_cuda.h"

namespace nvpr {
namespace gpu {

#if defined(NVPRORES_CUDA_EMU)
#define PR_LAUNCH(kernel, n, stream, ...)                                                     \
    cuda_emu::launch(pr_blocks(n), dim3(kThreads), [&] { kernel(__VA_ARGS__); })
#else
#define PR_LAUNCH(kernel, n, stream, ...)                                                     \
    kernel<<<pr_blocks(n), kThreads, 0, stream>>>(__VA_ARGS__)
#endif

namespace {

constexpr int kThreads = 128;

inline unsigned pr_blocks(long long n) { return (unsigned)((n + kThreads - 1) / kThreads); }

__device__ __forceinline__ long long thread_index()
{
    return (long long)blockIdx.x * blockDim.x + threadIdx.x;
}

// ------------------------------------------------------------- encoder

__global__ void k_unpack(ImageDesc img, Planes16 pl, int units, int height)
{
    long long i = thread_index();
    if (i >= (long long)units * height) return;
    int y = (int)(i / units), u = (int)(i - (long long)y * units);
    unpack_unit(img, pl, u, y);
}

__global__ void k_fdct(EncParams P, int p)
{
    const EncGeom& g = P.g;
    long long i = thread_index();
    const int mb = g.max_blocks[p];
    if (i >= (long long)g.total_slices * mb) return;
    int si = (int)(i / mb), b = (int)(i - (long long)si * mb);
    const SliceGeom s = P.slices[si];
    if (b >= s.mbs * g.bpm[p]) return;
    PlaneView pv = { P.planes.p[p], P.planes.stride[p] };
    int16_t blk[64];
    for (int r = 0; r < 8; r++) gather_block_row(g, pv, p, s, b, r, blk + 8 * r);
    fdct_block(blk);
    int16_t* out = P.coeff[p] + ((size_t)si * mb + b) * 64;
    for (int k = 0; k < 64; k++) out[k] = blk[k];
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
    long long si = thread_index();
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
    const int nq = g.max_quant - g.min_quant + 1;
    long long i = thread_index();
    if (i >= (long long)g.total_slices * nq) return;
    int si = (int)(i / nq), q = g.min_quant + (int)(i - (long long)si * nq);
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
    long long si = thread_index();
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
            pb[p] = estimate_plane(&error, slice_coeff(P, p, (int)si), s.mbs * g.bpm[p], scan,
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
            pb[p] = estimate_plane(&dummy, slice_coeff(P, p, (int)si), s.mbs * g.bpm[p], scan,
                                   plane_mat(P, p), 128);
    }
    for (int p = 0; p < 3; p++) e.bytes[mq + 1][p] = (uint16_t)(pb[p] >> 3);
}

__global__ void k_force_sizes(EncParams P)
{
    const EncGeom& g = P.g;
    long long si = thread_index();
    if (si >= g.total_slices) return;
    const SliceGeom s = P.slices[si];
    SliceEst& e = P.est[si];
    const uint8_t* scan = P.tables + TAB_SCAN;
    for (int p = 0; p < 3; p++) {
        int err = 0;
        e.bytes[0][p] = (uint16_t)(estimate_plane(&err, slice_coeff(P, p, (int)si),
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
    long long r = thread_index();
    if (r >= (long long)g.ppf * g.mb_height) return;
    size_t first = (size_t)r * g.slices_width;
    trellis_row(g, P.est + first, P.nodes + (size_t)r * (g.slices_width + 1) * TRELLIS_WIDTH,
                P.slot + first, P.quant + first);
}

__device__ __forceinline__ int slice_plane_bytes(const EncParams& P, int si, int p)
{
    const SliceEst& e = P.est[si];
    return p < 3 ? e.bytes[P.slot[si]][p] : e.alpha_bytes;
}

// Sizes, offsets and every header outside the slices. A single thread: the
// work is a prefix sum over a few thousand slices plus ~200 header bytes.
__global__ void k_layout(EncParams P)
{
    if (thread_index() != 0) return;
    const EncGeom& g = P.g;
    const int hs = slice_header_size(g);
    uint32_t pos = (uint32_t)P.frame_header_len;
    uint32_t pic_start[2] = { 0, 0 };
    int err = 0;
    for (int pic = 0, si = 0; pic < g.ppf; pic++) {
        pic_start[pic] = pos;
        pos += 8 + 2 * (uint32_t)g.slices_per_picture;
        for (int k = 0; k < g.slices_per_picture; k++, si++) {
            uint32_t sz = (uint32_t)hs;
            for (int p = 0; p < g.num_planes; p++) sz += (uint32_t)slice_plane_bytes(P, si, p);
            if (sz > 65535) err = NVPRORES_ERR_SLICE_TOO_LARGE;
            P.size[si] = sz;
            P.offset[si] = pos;
            pos += sz;
        }
    }
    P.result[0] = pos;
    P.result[1] = (uint32_t)err;
    P.result[2] = 0;
    if (err || pos > P.capacity) return;
    uint8_t* dst = P.dst;
    for (int i = 0; i < P.frame_header_len; i++) dst[i] = P.frame_header[i];
    put_be32(dst, pos);
    for (int pic = 0; pic < g.ppf; pic++) {
        uint32_t end = pic + 1 < g.ppf ? pic_start[pic + 1] : pos;
        write_picture_header(g, dst + pic_start[pic], end - pic_start[pic]);
        for (int k = 0; k < g.slices_per_picture; k++)
            put_be16(dst + pic_start[pic] + 8 + 2 * k, P.size[pic * g.slices_per_picture + k]);
    }
}

__global__ void k_encode(EncParams P)
{
    const EncGeom& g = P.g;
    long long i = thread_index();
    if (i >= (long long)g.total_slices * g.num_planes) return;
    if (P.result[1] != 0 || P.result[0] > P.capacity) return;
    int si = (int)(i / g.num_planes), p = (int)(i - (long long)si * g.num_planes);
    const SliceGeom s = P.slices[si];
    const int hs = slice_header_size(g);
    int pb[4] = { 0, 0, 0, 0 };
    for (int k = 0; k < g.num_planes; k++) pb[k] = slice_plane_bytes(P, si, k);
    uint8_t* out = P.dst + P.offset[si];
    if (p == 0) write_slice_header(g, out, P.quant[si], pb);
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

// ------------------------------------------------------------- decoder

__device__ __forceinline__ int dec_bpm(const DecParams& P, int p)
{
    return (p == 0 || P.chroma_444) ? 4 : 2;
}

__global__ void k_dec_entropy(DecParams P)
{
    long long i = thread_index();
    if (i >= (long long)P.num_slices * 3) return;
    int si = (int)(i / 3), p = (int)(i - (long long)si * 3);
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
    int16_t* coeffs = P.coeff[p] + (size_t)si * MAX_SLICE_BLOCKS * 64;
    for (int k = 0; k < nb * 64; k++) coeffs[k] = 0;
    bool ok = decode_slice_plane(data, sh.size[p], coeffs, nb, P.tables + TAB_SCAN, p > 0);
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

__global__ void k_dec_idct(DecParams P)
{
    long long i = thread_index();
    if (i >= (long long)P.num_slices * 3 * MAX_SLICE_BLOCKS) return;
    int b = (int)(i % MAX_SLICE_BLOCKS);
    int p = (int)((i / MAX_SLICE_BLOCKS) % 3);
    int si = (int)(i / (3 * MAX_SLICE_BLOCKS));
    const DecSlice s = P.slices[si];
    const int bpm = dec_bpm(P, p);
    if (b >= s.mbs * bpm || !planes_ok(P, si, p)) return;
    const bool chroma = p > 0;
    const int16_t* src = P.coeff[p] + ((size_t)si * MAX_SLICE_BLOCKS + b) * 64;
    int16_t blk[64];
    for (int k = 0; k < 64; k++) blk[k] = src[k];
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
        uint16_t* row = dstp + (size_t)y * stride;
        for (int c = 0; c < 8; c++)
            if (x0 + c < pw) row[x0 + c] = (uint16_t)blk[r * 8 + c];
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
    long long si = thread_index();
    if (si >= P.num_slices || !planes_ok(P, (int)si, 2)) return;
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

__global__ void k_pack(Planes16 pl, int prec, int has_alpha, ImageDesc out, int units, int height)
{
    long long i = thread_index();
    if (i >= (long long)units * height) return;
    int y = (int)(i / units), u = (int)(i - (long long)y * units);
    pack_unit(pl, prec, has_alpha, out, u, y);
}

} // namespace

// ------------------------------------------------------------- launchers

void launch_unpack(const ImageDesc& img, const Planes16& pl, int height, cudaStream_t stream)
{
    int units = units_per_row(img.format, img.width);
    PR_LAUNCH(k_unpack, (long long)units * height, stream, img, pl, units, height);
}

void launch_fdct(const EncParams& p, int plane, cudaStream_t stream)
{
    PR_LAUNCH(k_fdct, (long long)p.g.total_slices * p.g.max_blocks[plane], stream, p, plane);
}

void launch_force_sizes(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_force_sizes, p.g.total_slices, stream, p);
}

void launch_estimate(const EncParams& p, cudaStream_t stream)
{
    if (p.g.alpha_bits) PR_LAUNCH(k_alpha_est, p.g.total_slices, stream, p);
    long long nq = p.g.max_quant - p.g.min_quant + 1;
    PR_LAUNCH(k_est_q, (long long)p.g.total_slices * nq, stream, p);
    PR_LAUNCH(k_overquant, p.g.total_slices, stream, p);
}

void launch_trellis(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_trellis, (long long)p.g.ppf * p.g.mb_height, stream, p);
}

void launch_layout(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_layout, 1, stream, p);
}

void launch_encode(const EncParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_encode, (long long)p.g.total_slices * p.g.num_planes, stream, p);
}

void launch_decode_entropy(const DecParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_dec_entropy, (long long)p.num_slices * 3, stream, p);
}

void launch_decode_idct(const DecParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_dec_idct, (long long)p.num_slices * 3 * MAX_SLICE_BLOCKS, stream, p);
}

void launch_decode_alpha(const DecParams& p, cudaStream_t stream)
{
    PR_LAUNCH(k_dec_alpha, p.num_slices, stream, p);
}

void launch_pack(const Planes16& pl, int precision, int has_alpha, const ImageDesc& out,
                 cudaStream_t stream)
{
    int units = units_per_row(out.format, out.width);
    PR_LAUNCH(k_pack, (long long)units * out.height, stream, pl, precision, has_alpha, out, units,
              out.height);
}

} // namespace gpu
} // namespace nvpr
