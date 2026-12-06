// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CPU reference backend. Runs the same staged pipeline as the CUDA backend
 * (unpack, FDCT, estimate, trellis, layout, entropy code) on a thread pool,
 * using the shared primitives in pr_core.h / pr_slice.h.
 */
#include "pr_backend.h"
#include "pr_slice.h"
#include "pr_threads.h"

#include <cstring>
#include <vector>

namespace nvpr {

namespace {

// Per-slice rate control (find_slice_quant minus the trellis).
void estimate_slice(const EncoderConfig& cfg, const SliceGeom& s, const int16_t* const coeff[3],
                    PlaneView alpha, SliceEst* out)
{
    const EncGeom& g = cfg.g;
    SliceEst& e = *out;
    const uint8_t* mats[3] = { cfg.luma_mat, cfg.chroma_mat, cfg.chroma_mat };
    int bps[3];
    for (int p = 0; p < 3; p++) bps[p] = s.mbs * g.bpm[p];

    int alpha_est = 0;
    e.alpha_bytes = 0;
    if (g.alpha_bits) {
        AlphaFetch af;
        af.init(g, alpha, s);
        alpha_est = estimate_alpha(s.mbs * 256, g.alpha_bits, af);
        e.alpha_bytes = alpha_exact_bytes(af, s.mbs * 256);
    }

    for (int q = g.min_quant; q <= g.max_quant; q++) {
        int bits = alpha_est, error = 0;
        for (int p = 0; p < 3; p++) {
            int b = estimate_plane(&error, coeff[p], bps[p], cfg.scan, mats[p], q);
            e.bytes[q][p] = (uint16_t)(b >> 3);
            bits += b;
        }
        if (bits > 65000 * 8) error = SCORE_LIMIT;
        e.bits[q] = bits;
        e.score[q] = error;
    }
    const int mq = g.max_quant;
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
            pb[p] = estimate_plane(&error, coeff[p], bps[p], cfg.scan, mats[p], q);
            bits += pb[p];
        }
        if (bits <= g.bits_per_mb * s.mbs) break;
    }
    e.bits[mq + 1] = bits;
    e.score[mq + 1] = error;
    e.overquant = q;
    if (q == 128) {   // nothing fitted: the slice is coded at 128
        int dummy = 0;
        for (int p = 0; p < 3; p++)
            pb[p] = estimate_plane(&dummy, coeff[p], bps[p], cfg.scan, mats[p], 128);
    }
    for (int p = 0; p < 3; p++) e.bytes[mq + 1][p] = (uint16_t)(pb[p] >> 3);
}

class CpuEncoder final : public EncoderBackend {
public:
    CpuEncoder(const EncoderConfig& cfg, int threads) : cfg_(cfg), pool_(threads)
    {
        const EncGeom& g = cfg_.g;
        slices_ = build_slices(g);
        int cw = g.chroma_factor == 3 ? g.width : (g.width + 1) / 2;
        int widths[4] = { g.width, cw, cw, g.width };
        for (int p = 0; p < 4; p++) {
            if (p == 3 && !g.alpha_bits) break;
            stride_[p] = widths[p];
            planes_[p].assign((size_t)widths[p] * g.height, 0);
        }
        cw_ = cw;
        for (int p = 0; p < 3; p++)
            coeff_[p].assign((size_t)g.total_slices * g.max_blocks[p] * 64, 0);
        est_.resize((size_t)g.total_slices);
        nodes_.resize((size_t)g.ppf * g.mb_height * (g.slices_width + 1) * TRELLIS_WIDTH);
        slot_.resize((size_t)g.total_slices);
        quant_.resize((size_t)g.total_slices);
        size_.resize((size_t)g.total_slices);
        offset_.resize((size_t)g.total_slices);
    }

    int encode(const ImageDesc& img, bool img_device, uint8_t* dst, size_t capacity,
               bool dst_device, size_t* bytes) override
    {
        if (img_device || dst_device) return NVPRORES_ERR_NOT_IMPLEMENTED;
        const EncGeom& g = cfg_.g;

        // 1. unpack
        Planes16 pl;
        for (int p = 0; p < 4; p++) {
            pl.p[p] = planes_[p].empty() ? nullptr : planes_[p].data();
            pl.stride[p] = stride_[p];
        }
        pl.cw = cw_;
        int units = units_per_row(img.format, g.width);
        pool_.parallel_for(g.height, [&](int y) {
            for (int u = 0; u < units; u++) unpack_unit(img, pl, u, y);
        });

        // 2. forward DCT
        pool_.parallel_for(g.total_slices, [&](int si) {
            const SliceGeom& s = slices_[(size_t)si];
            for (int p = 0; p < 3; p++) {
                PlaneView pv = { planes_[p].data(), stride_[p] };
                int16_t* out = coeff_[p].data() + (size_t)si * g.max_blocks[p] * 64;
                int nb = s.mbs * g.bpm[p];
                for (int b = 0; b < nb; b++) {
                    int16_t blk[64];
                    for (int r = 0; r < 8; r++) gather_block_row(g, pv, p, s, b, r, blk + 8 * r);
                    fdct_block(blk);
                    std::memcpy(out + (size_t)b * 64, blk, sizeof(blk));
                }
            }
        });

        PlaneView apv = { g.alpha_bits ? planes_[3].data() : nullptr, stride_[3] };
        const uint8_t* mats[3] = { cfg_.luma_mat, cfg_.chroma_mat, cfg_.chroma_mat };

        // 3. quantiser selection
        if (g.force_quant) {
            pool_.parallel_for(g.total_slices, [&](int si) {
                const SliceGeom& s = slices_[(size_t)si];
                SliceEst& e = est_[(size_t)si];
                for (int p = 0; p < 3; p++) {
                    int err = 0;
                    const int16_t* c = coeff_[p].data() + (size_t)si * g.max_blocks[p] * 64;
                    e.bytes[0][p] = (uint16_t)(estimate_plane(&err, c, s.mbs * g.bpm[p], cfg_.scan,
                                                              mats[p], g.force_quant) >> 3);
                }
                e.alpha_bytes = 0;
                if (g.alpha_bits) {
                    AlphaFetch af;
                    af.init(g, apv, s);
                    e.alpha_bytes = alpha_exact_bytes(af, s.mbs * 256);
                }
                slot_[(size_t)si] = 0;
                quant_[(size_t)si] = g.force_quant;
            });
        } else {
            pool_.parallel_for(g.total_slices, [&](int si) {
                const int16_t* c[3];
                for (int p = 0; p < 3; p++)
                    c[p] = coeff_[p].data() + (size_t)si * g.max_blocks[p] * 64;
                estimate_slice(cfg_, slices_[(size_t)si], c, apv, &est_[(size_t)si]);
            });
            int rows = g.ppf * g.mb_height;
            pool_.parallel_for(rows, [&](int r) {
                size_t first = (size_t)r * g.slices_width;
                trellis_row(g, &est_[first], &nodes_[(size_t)r * (g.slices_width + 1) * TRELLIS_WIDTH],
                            &slot_[first], &quant_[first]);
            });
        }

        // 4. layout
        const int hs = slice_header_size(g);
        for (int si = 0; si < g.total_slices; si++) {
            const SliceEst& e = est_[(size_t)si];
            int sz = hs + e.bytes[slot_[(size_t)si]][0] + e.bytes[slot_[(size_t)si]][1] +
                     e.bytes[slot_[(size_t)si]][2] + e.alpha_bytes;
            if (sz > 65535) return NVPRORES_ERR_SLICE_TOO_LARGE;
            size_[(size_t)si] = sz;
        }
        const size_t pic_overhead = 8 + 2 * (size_t)g.slices_per_picture;
        size_t pos = (size_t)cfg_.frame_header_len;
        size_t pic_start[2] = { 0, 0 };
        for (int pic = 0, si = 0; pic < g.ppf; pic++) {
            pic_start[pic] = pos;
            pos += pic_overhead;
            for (int k = 0; k < g.slices_per_picture; k++, si++) {
                offset_[(size_t)si] = pos;
                pos += (size_t)size_[(size_t)si];
            }
        }
        size_t total = pos;
        *bytes = total;
        if (total > capacity) return NVPRORES_ERR_BUFFER_TOO_SMALL;

        std::memcpy(dst, cfg_.frame_header, (size_t)cfg_.frame_header_len);
        put_be32(dst, (uint32_t)total);
        for (int pic = 0; pic < g.ppf; pic++) {
            size_t end = pic + 1 < g.ppf ? pic_start[pic + 1] : total;
            write_picture_header(g, dst + pic_start[pic], (uint32_t)(end - pic_start[pic]));
            for (int k = 0; k < g.slices_per_picture; k++)
                put_be16(dst + pic_start[pic] + 8 + 2 * k,
                         (uint32_t)size_[(size_t)(pic * g.slices_per_picture + k)]);
        }

        // 5. entropy coding
        std::atomic<int> failed{0};
        pool_.parallel_for(g.total_slices, [&](int si) {
            const SliceGeom& s = slices_[(size_t)si];
            const SliceEst& e = est_[(size_t)si];
            int slot = slot_[(size_t)si];
            int q = quant_[(size_t)si];
            int pb[4] = { e.bytes[slot][0], e.bytes[slot][1], e.bytes[slot][2], e.alpha_bytes };
            uint8_t* out = dst + offset_[(size_t)si];
            write_slice_header(g, out, q, pb);
            out += hs;
            for (int p = 0; p < 3; p++) {
                BitWriter bw;
                bw.init(out, (uint32_t)pb[p]);
                const int16_t* c = coeff_[p].data() + (size_t)si * g.max_blocks[p] * 64;
                encode_plane(bw, c, s.mbs * g.bpm[p], cfg_.scan, mats[p], q);
                if (bw.over || bw.pos != (uint32_t)pb[p]) failed = 1;
                out += pb[p];
            }
            if (g.alpha_bits) {
                AlphaFetch af;
                af.init(g, apv, s);
                BitWriter bw;
                bw.init(out, (uint32_t)pb[3]);
                encode_alpha(bw, s.mbs * 256, g.alpha_bits, af);
                if (bw.over || bw.pos != (uint32_t)pb[3]) failed = 1;
            }
        });
        return failed ? NVPRORES_ERR_INVALID_DATA : NVPRORES_OK;
    }

private:
    EncoderConfig cfg_;
    ThreadPool pool_;
    std::vector<SliceGeom> slices_;
    std::vector<uint16_t> planes_[4];
    int stride_[4] = { 0, 0, 0, 0 };
    int cw_ = 0;
    std::vector<int16_t> coeff_[3];
    std::vector<SliceEst> est_;
    std::vector<TrellisNode> nodes_;
    std::vector<int> slot_, quant_, size_;
    std::vector<size_t> offset_;
};

// ------------------------------------------------------------- decoder

class CpuDecoder final : public DecoderBackend {
public:
    explicit CpuDecoder(int threads) : pool_(threads) {}

    int decode(const uint8_t* pkt, size_t size, const DecLayout& lay, int prec,
               const ImageDesc& out, bool out_device) override
    {
        if (out_device) return NVPRORES_ERR_NOT_IMPLEMENTED;
        const int w = lay.width, h = lay.height;
        const int cw = lay.chroma_444 ? w : (w + 1) / 2;
        const bool alpha = lay.alpha_info != 0;
        int widths[4] = { w, cw, cw, w };
        for (int p = 0; p < 4; p++) {
            size_t n = (p == 3 && !alpha) ? 0 : (size_t)widths[p] * h;
            if (planes_[p].size() != n) planes_[p].assign(n, 0);
        }
        std::atomic<int> errors{0};
        const int interlaced = lay.frame_type != 0;
        const int tff = lay.frame_type == 1;

        pool_.parallel_for((int)lay.slices.size(), [&](int si) {
            const DecSlice& s = lay.slices[(size_t)si];
            const uint8_t* buf = pkt + s.offset;
            DecSliceHeader sh;
            if (!parse_slice_header(buf, (int)s.size, &sh)) { errors++; return; }
            const uint8_t* data = buf + sh.hdr_size;
            const int off = interlaced ? (((s.picture == 0) ? 1 : 0) ^ tff) : 0;
            const int ppf = interlaced ? 2 : 1;
            for (int p = 0; p < 3; p++) {
                bool chroma = p > 0;
                int bpm = (!chroma || lay.chroma_444) ? 4 : 2;
                int nb = s.mbs * bpm;
                int16_t coeffs[MAX_SLICE_BLOCKS * 64];
                std::memset(coeffs, 0, sizeof(int16_t) * 64 * (size_t)nb);
                if (!decode_slice_plane(data, sh.size[p], coeffs, nb, lay.scan, chroma)) {
                    errors++;
                    return;
                }
                data += sh.size[p];
                const uint8_t* qm = chroma ? lay.qmat_chroma : lay.qmat_luma;
                int mbw = (!chroma || lay.chroma_444) ? 16 : 8;
                uint16_t* dstp = planes_[p].data();
                int pw = widths[p];
                for (int b = 0; b < nb; b++) {
                    int16_t* blk = coeffs + b * 64;
                    idct_put_block(blk, qm, sh.qscale, prec);
                    int dx, dy;
                    block_offset(bpm, chroma, b % bpm, &dx, &dy);
                    int x0 = (s.mb_x + b / bpm) * mbw + dx;
                    for (int r = 0; r < 8; r++) {
                        int y = ((s.mb_y << 4) + dy + r) * ppf + off;
                        if (y >= h) break;
                        uint16_t* row = dstp + (size_t)y * pw;
                        for (int c = 0; c < 8; c++)
                            if (x0 + c < pw) row[x0 + c] = (uint16_t)blk[r * 8 + c];
                    }
                }
            }
            if (alpha && sh.size[3] > 0) {
                BitReader br;
                br.init(data, (uint32_t)sh.size[3]);
                const int sw = 16 * s.mbs;
                uint16_t* ap = planes_[3].data();
                const int x0 = s.mb_x << 4;
                const int y0 = s.mb_y << 4;
                decode_alpha(br, s.mbs * 256, lay.alpha_info == 2 ? 16 : 8, prec, [&](int i, int v) {
                    int r = i / sw, c = i - r * sw;
                    int y = (y0 + r) * ppf + off, x = x0 + c;
                    if (y < h && x < w) ap[(size_t)y * w + x] = (uint16_t)v;
                });
            }
        });

        Planes16 pl;
        for (int p = 0; p < 4; p++) {
            pl.p[p] = planes_[p].empty() ? nullptr : planes_[p].data();
            pl.stride[p] = widths[p];
        }
        pl.cw = cw;
        int units = units_per_row(out.format, w);
        pool_.parallel_for(h, [&](int y) {
            for (int u = 0; u < units; u++) pack_unit(pl, prec, alpha, out, u, y);
        });
        return errors ? NVPRORES_ERR_SLICE_ERRORS : NVPRORES_OK;
    }

private:
    ThreadPool pool_;
    std::vector<uint16_t> planes_[4];
};

} // namespace

std::unique_ptr<EncoderBackend> create_cpu_encoder(const EncoderConfig& cfg, int threads)
{
    return std::unique_ptr<EncoderBackend>(new CpuEncoder(cfg, threads));
}

std::unique_ptr<DecoderBackend> create_cpu_decoder(int threads)
{
    return std::unique_ptr<DecoderBackend>(new CpuDecoder(threads));
}

} // namespace nvpr
