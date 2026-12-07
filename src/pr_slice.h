// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Per-slice encoder/decoder steps shared by the CPU reference and the CUDA
 * kernels: source gathering with prores_ks's edge emulation, the per-row
 * quantiser trellis, slice plane coding and slice header layout.
 */
#pragma once

#include "pr_core.h"
#include "pr_layout.h"

namespace nvpr {

// Rate control results for one slice. Index q addresses quantiser q for
// q in [min_quant, max_quant]; index max_quant + 1 is the "overquant" slot.
struct SliceEst {
    int bits[TRELLIS_WIDTH];
    int score[TRELLIS_WIDTH];
    uint16_t bytes[TRELLIS_WIDTH][3];  // exact DCT plane sizes
    int overquant;
    int alpha_bytes;                    // exact alpha plane size
};

struct TrellisNode {
    int prev_node;
    int quant;
    int bits;
    int score;
};

PR_HD void slice_field(const EncGeom& g, const SliceGeom& s, int* line_add, int* pic_h)
{
    field_params(g.height, g.ppf, g.tff, s.picture, s.mb_y, line_add, pic_h);
}

// Source of row r of block b of slice s in DCT plane p (prores_ks
// get_slice_data): the plane row, the first sample column x and the plane
// width w used to clamp columns. Returns null when the macroblock starts
// beyond the plane (zero block).
PR_HD const uint16_t* block_row_src(const EncGeom& g, PlaneView pv, int p, const SliceGeom& s,
                                    int b, int r, int* x, int* w)
{
    int bpm = g.bpm[p];
    int mb = b / bpm, sub = b % bpm;
    int dx, dy;
    block_offset(bpm, p > 0, sub, &dx, &dy);
    *w = g.plane_width[p];
    int x_mb = (s.mb_x + mb) * g.mbw[p];
    if (x_mb >= *w) return nullptr;
    int line_add, pic_h;
    slice_field(g, s, &line_add, &pic_h);
    int fy = pr_min((s.mb_y << 4) + dy + r, pic_h - 1);
    *x = x_mb + dx;
    return pv.data + (size_t)(fy * g.ppf + line_add) * pv.stride;
}

// Row r of block b of slice s in DCT plane p, with edge clamping.
// Returns false when the macroblock starts beyond the plane (zero block).
PR_HD bool gather_block_row(const EncGeom& g, PlaneView pv, int p, const SliceGeom& s, int b, int r,
                            int16_t* out8)
{
    int x = 0, w = 0;
    const uint16_t* src = block_row_src(g, pv, p, s, b, r, &x, &w);
    if (!src) {
        for (int c = 0; c < 8; c++) out8[c] = 0;
        return false;
    }
    for (int c = 0; c < 8; c++) out8[c] = (int16_t)pr_ldg(src + pr_min(x + c, w - 1));
    return true;
}

// Alpha samples of a slice in row-major order (get_alpha_data).
struct AlphaFetch {
    const uint16_t* plane;
    int stride, width, ppf, line_add, pic_h, x0, y0, sw, abits;

    PR_HD void init(const EncGeom& g, PlaneView pv, const SliceGeom& s)
    {
        plane = pv.data;
        stride = pv.stride;
        width = g.width;
        ppf = g.ppf;
        slice_field(g, s, &line_add, &pic_h);
        x0 = s.mb_x << 4;
        y0 = s.mb_y << 4;
        sw = 16 * s.mbs;
        abits = g.alpha_bits;
    }
    PR_HD int operator()(int i) const
    {
        int r = i / sw, c = i - r * sw;
        int fy = pr_min(y0 + r, pic_h - 1);
        int fx = pr_min(x0 + c, width - 1);
        return alpha_from10(pr_ldg(plane + (size_t)(fy * ppf + line_add) * stride + fx), abits);
    }
};

PR_HD int alpha_exact_bytes(const AlphaFetch& af, int num)
{
    BitCounter bc;
    encode_alpha(bc, num, af.abits, af);
    return (int)(bc.bits() >> 3);
}

// Fills the overquant slot when max_quant already fits (prores_ks).
PR_HD bool max_quant_fits(const EncGeom& g, const SliceEst& e, int mbs)
{
    return e.bits[g.max_quant] <= g.bits_per_mb * mbs;
}

// The per-row trellis (find_quant_thread / find_slice_quant tail). nodes
// holds (slices_width + 1) * TRELLIS_WIDTH entries for one row: column 0 is
// the start, column mb + 1 the nodes after slice mb. Column mb + 1 depends
// only on column mb, so its nodes can be computed in parallel
// (trellis_node), column after column.
PR_HD void trellis_start(const EncGeom& g, TrellisNode* nodes)
{
    for (int q = g.min_quant; q < g.max_quant + 2; q++) {
        nodes[q].prev_node = -1;
        nodes[q].bits = 0;
        nodes[q].score = 0;
        nodes[q].quant = q;
    }
}

// Node q of column mb + 1. e is slice mb's estimate, mb_end the macroblock
// column where the slice ends (the row's bit budget so far).
PR_HD void trellis_node(const EncGeom& g, const SliceEst& e, TrellisNode* nodes, int mb, int mb_end,
                        int q)
{
    const int tn = (mb + 1) * TRELLIS_WIDTH;
    const int bits_limit = mb_end * g.bits_per_mb;
    TrellisNode n;
    n.prev_node = -1;
    n.bits = 0;
    n.score = 0;
    n.quant = q == g.max_quant + 1 ? e.overquant : q;
    for (int pq = g.min_quant; pq < g.max_quant + 2; pq++) {
        const int prev = tn - TRELLIS_WIDTH + pq;
        const TrellisNode pn = nodes[prev];
        int bits = pn.bits + e.bits[q];
        int error = e.score[q];
        if (bits > bits_limit) error = SCORE_LIMIT;
        int new_score;
        if (pn.score < SCORE_LIMIT && error < SCORE_LIMIT)
            new_score = pn.score + error;
        else
            new_score = SCORE_LIMIT;
        if (n.prev_node == -1 || n.score >= new_score) {
            n.bits = bits;
            n.score = new_score;
            n.prev_node = prev;
        }
    }
    nodes[tn + q] = n;
}

// The best node of the last column, then the path back to the start.
// Writes the chosen slot (quantiser index into SliceEst) and the quantiser
// of every slice of the row.
PR_HD void trellis_finish(const EncGeom& g, const TrellisNode* nodes, int* out_slot, int* out_quant)
{
    const int tn = g.slices_width * TRELLIS_WIDTH;
    int error = nodes[tn + g.min_quant].score;
    int best = tn + g.min_quant;
    for (int q = g.min_quant + 1; q < g.max_quant + 2; q++) {
        if (nodes[tn + q].score <= error) {
            error = nodes[tn + q].score;
            best = tn + q;
        }
    }
    int q = best;
    for (int x = g.slices_width - 1; x >= 0; x--) {
        out_slot[x] = q & (TRELLIS_WIDTH - 1);
        out_quant[x] = nodes[q].quant;
        q = nodes[q].prev_node;
    }
}

// The whole trellis of one row, serially. est points at the row's first
// slice.
PR_HD void trellis_row(const EncGeom& g, const SliceEst* est, TrellisNode* nodes, int* out_slot,
                       int* out_quant)
{
    trellis_start(g, nodes);
    int mps = g.mbs_per_slice;
    int mb = 0;
    for (int x = 0; x < g.mb_width; x += mps, mb++) {
        while (g.mb_width - x < mps) mps >>= 1;
        for (int q = g.min_quant; q < g.max_quant + 2; q++)
            trellis_node(g, est[mb], nodes, mb, x + mps, q);
    }
    trellis_finish(g, nodes, out_slot, out_quant);
}

// Slice header size in bytes and the size of the whole slice.
PR_HD int slice_header_size(const EncGeom& g) { return 2 * g.num_planes; }

PR_HD void write_slice_header(const EncGeom& g, uint8_t* dst, int quant, const int* plane_bytes)
{
    int hs = slice_header_size(g);
    dst[0] = (uint8_t)(hs << 3);
    dst[1] = (uint8_t)quant;
    for (int i = 0; i < g.num_planes - 1; i++) {
        dst[2 + 2 * i] = (uint8_t)(plane_bytes[i] >> 8);
        dst[3 + 2 * i] = (uint8_t)plane_bytes[i];
    }
}

PR_HD void put_be16(uint8_t* p, uint32_t v) { p[0] = (uint8_t)(v >> 8); p[1] = (uint8_t)v; }
PR_HD void put_be32(uint8_t* p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v;
}

// Picture header (8 bytes) for a picture of `size` bytes.
PR_HD void write_picture_header(const EncGeom& g, uint8_t* dst, uint32_t size)
{
    dst[0] = 0x40;
    put_be32(dst + 1, size);
    put_be16(dst + 5, (uint32_t)g.slices_per_picture);
    dst[7] = (uint8_t)(pr_log2((uint32_t)g.mbs_per_slice) << 4);
}

// --------------------------------------------------------- decoder slices

struct DecSliceHeader {
    int qscale;
    int hdr_size;
    int size[4];   // y, u, v, a
};

PR_HD bool parse_slice_header(const uint8_t* buf, int data_size, DecSliceHeader* h)
{
    int hdr_size = buf[0] >> 3;
    int y = (buf[2] << 8) | buf[3];
    int u = (buf[4] << 8) | buf[5];
    int v = data_size - y - u - hdr_size;
    if (hdr_size > 7) v = (buf[6] << 8) | buf[7];
    int a = data_size - y - u - v - hdr_size;
    h->qscale = map_qscale(buf[1]);
    h->hdr_size = hdr_size;
    h->size[0] = y; h->size[1] = u; h->size[2] = v; h->size[3] = a;
    if (y < 0 || u < 0 || v < 0 || hdr_size + y + u + v > data_size) return false;
    return true;
}

// Entropy decode one DCT plane of a slice into cleared coefficients.
PR_HD bool decode_slice_plane(const uint8_t* buf, int size, int16_t* coeffs, int blocks,
                              const uint8_t* scan, bool chroma)
{
    if (chroma && size <= 0) return true;   // empty chroma scans simulate greyscale
    BitReader br;
    br.init(buf, (uint32_t)size);
    if (!decode_dcs(br, coeffs, blocks)) return false;
    return decode_acs(br, coeffs, blocks, scan);
}

} // namespace nvpr
