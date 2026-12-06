// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Pixel format conversion between caller images and the codec's internal
 * 16-bit planes. Shared by the CPU loops and the CUDA kernels so both
 * backends convert identically.
 *
 * Work is split in "units": one sample column for planar formats, one
 * chroma pair for P210/P216/UYVY, one 6-pixel group for V210.
 */
#pragma once

#include "nvprores.h"
#include "pr_core.h"

namespace nvpr {

struct ImageDesc {
    int format;
    int width, height;
    uint8_t* data[4];
    int linesize[4];
};

struct Planes16 {
    uint16_t* p[4];   // Y, Cb, Cr, A (A may be null)
    int stride[4];    // elements
    int cw;           // chroma width
};

PR_HD bool fmt_planar(int f) { return f >= NVPRORES_FMT_YUV422P10 && f <= NVPRORES_FMT_YUVA444P12; }
PR_HD bool fmt_444(int f)
{
    return f == NVPRORES_FMT_YUV444P10 || f == NVPRORES_FMT_YUVA444P10 ||
           f == NVPRORES_FMT_YUV444P12 || f == NVPRORES_FMT_YUVA444P12;
}
PR_HD bool fmt_alpha(int f)
{
    return f == NVPRORES_FMT_YUVA422P10 || f == NVPRORES_FMT_YUVA444P10 ||
           f == NVPRORES_FMT_YUVA422P12 || f == NVPRORES_FMT_YUVA444P12;
}
PR_HD int fmt_planar_bits(int f) { return f >= NVPRORES_FMT_YUV422P12 ? 12 : 10; }

PR_HD int units_per_row(int f, int width)
{
    if (fmt_planar(f)) return width;
    if (f == NVPRORES_FMT_V210) return (width + 5) / 6;
    return (width + 1) / 2;
}

// Convert between bit depths: replicate high bits upwards, round downwards.
PR_HD int convert_bits(int v, int from, int to)
{
    if (to == from) return v;
    if (to > from) {
        int up = to - from;
        int down = from - up;
        return (v << up) | (down >= 0 ? (v >> down) : 0);
    }
    int sh = from - to;
    int r = (v + (1 << (sh - 1))) >> sh;
    int mx = (1 << to) - 1;
    return r > mx ? mx : r;
}

PR_HD uint16_t* row16(uint8_t* base, int linesize, int y) { return (uint16_t*)(base + (size_t)y * linesize); }
PR_HD uint32_t* row32(uint8_t* base, int linesize, int y) { return (uint32_t*)(base + (size_t)y * linesize); }

// ---------------------------------------------------------------- encode

// Caller image -> 10-bit internal planes (alpha as 10-bit when present).
PR_HD void unpack_unit(const ImageDesc& img, const Planes16& d, int u, int y)
{
    const int f = img.format;
    const int w = img.width;
    uint16_t* dy = d.p[0] + (size_t)y * d.stride[0];
    uint16_t* du = d.p[1] + (size_t)y * d.stride[1];
    uint16_t* dv = d.p[2] + (size_t)y * d.stride[2];
    if (fmt_planar(f)) {
        int sh = fmt_planar_bits(f) - 10;
        int x = u;
        dy[x] = (uint16_t)(row16(img.data[0], img.linesize[0], y)[x] >> sh);
        if (x < d.cw) {
            du[x] = (uint16_t)(row16(img.data[1], img.linesize[1], y)[x] >> sh);
            dv[x] = (uint16_t)(row16(img.data[2], img.linesize[2], y)[x] >> sh);
        }
        if (fmt_alpha(f) && d.p[3])
            d.p[3][(size_t)y * d.stride[3] + x] = (uint16_t)(row16(img.data[3], img.linesize[3], y)[x] >> sh);
        return;
    }
    if (f == NVPRORES_FMT_P210 || f == NVPRORES_FMT_P216) {
        int x = u * 2;
        const uint16_t* sy = row16(img.data[0], img.linesize[0], y);
        const uint16_t* suv = row16(img.data[1], img.linesize[1], y);
        dy[x] = (uint16_t)(sy[x] >> 6);
        if (x + 1 < w) dy[x + 1] = (uint16_t)(sy[x + 1] >> 6);
        du[u] = (uint16_t)(suv[2 * u] >> 6);
        dv[u] = (uint16_t)(suv[2 * u + 1] >> 6);
        return;
    }
    if (f == NVPRORES_FMT_UYVY) {
        int x = u * 2;
        const uint8_t* s = img.data[0] + (size_t)y * img.linesize[0] + (size_t)u * 4;
        du[u] = (uint16_t)(s[0] << 2);
        dy[x] = (uint16_t)(s[1] << 2);
        dv[u] = (uint16_t)(s[2] << 2);
        if (x + 1 < w) dy[x + 1] = (uint16_t)(s[3] << 2);
        return;
    }
    if (f == NVPRORES_FMT_V210) {
        const uint32_t* s = row32(img.data[0], img.linesize[0], y) + (size_t)u * 4;
        uint32_t w0 = s[0], w1 = s[1], w2 = s[2], w3 = s[3];
        int ys[6] = { (int)((w0 >> 10) & 0x3ff), (int)(w1 & 0x3ff), (int)((w1 >> 20) & 0x3ff),
                      (int)((w2 >> 10) & 0x3ff), (int)(w3 & 0x3ff), (int)((w3 >> 20) & 0x3ff) };
        int cb[3] = { (int)(w0 & 0x3ff), (int)((w1 >> 10) & 0x3ff), (int)((w2 >> 20) & 0x3ff) };
        int cr[3] = { (int)((w0 >> 20) & 0x3ff), (int)(w2 & 0x3ff), (int)((w3 >> 10) & 0x3ff) };
        int x0 = u * 6;
        for (int i = 0; i < 6; i++)
            if (x0 + i < w) dy[x0 + i] = (uint16_t)ys[i];
        for (int i = 0; i < 3; i++)
            if (u * 3 + i < d.cw) { du[u * 3 + i] = (uint16_t)cb[i]; dv[u * 3 + i] = (uint16_t)cr[i]; }
    }
}

// ---------------------------------------------------------------- decode

// Internal planes at `prec` bits (10 or 12) -> caller image. has_alpha says
// whether d.p[3] holds decoded alpha; otherwise alpha outputs are opaque.
PR_HD void pack_unit(const Planes16& s, int prec, int has_alpha, const ImageDesc& img, int u, int y)
{
    const int f = img.format;
    const int w = img.width;
    const uint16_t* sy = s.p[0] + (size_t)y * s.stride[0];
    const uint16_t* su = s.p[1] + (size_t)y * s.stride[1];
    const uint16_t* sv = s.p[2] + (size_t)y * s.stride[2];
    if (fmt_planar(f)) {
        int bits = fmt_planar_bits(f);
        int x = u;
        row16(img.data[0], img.linesize[0], y)[x] = (uint16_t)convert_bits(sy[x], prec, bits);
        if (x < s.cw) {
            row16(img.data[1], img.linesize[1], y)[x] = (uint16_t)convert_bits(su[x], prec, bits);
            row16(img.data[2], img.linesize[2], y)[x] = (uint16_t)convert_bits(sv[x], prec, bits);
        }
        if (fmt_alpha(f)) {
            int a = has_alpha ? convert_bits(s.p[3][(size_t)y * s.stride[3] + x], prec, bits)
                              : (1 << bits) - 1;
            row16(img.data[3], img.linesize[3], y)[x] = (uint16_t)a;
        }
        return;
    }
    if (f == NVPRORES_FMT_P210 || f == NVPRORES_FMT_P216) {
        int bits = f == NVPRORES_FMT_P210 ? 10 : 16;
        int sh = 16 - bits;
        int x = u * 2;
        uint16_t* dy = row16(img.data[0], img.linesize[0], y);
        uint16_t* duv = row16(img.data[1], img.linesize[1], y);
        dy[x] = (uint16_t)(convert_bits(sy[x], prec, bits) << sh);
        if (x + 1 < w) dy[x + 1] = (uint16_t)(convert_bits(sy[x + 1], prec, bits) << sh);
        duv[2 * u] = (uint16_t)(convert_bits(su[u], prec, bits) << sh);
        duv[2 * u + 1] = (uint16_t)(convert_bits(sv[u], prec, bits) << sh);
        return;
    }
    if (f == NVPRORES_FMT_UYVY) {
        int x = u * 2;
        uint8_t* d = img.data[0] + (size_t)y * img.linesize[0] + (size_t)u * 4;
        d[0] = (uint8_t)convert_bits(su[u], prec, 8);
        d[1] = (uint8_t)convert_bits(sy[x], prec, 8);
        d[2] = (uint8_t)convert_bits(sv[u], prec, 8);
        d[3] = (uint8_t)convert_bits(sy[x + 1 < w ? x + 1 : x], prec, 8);
        return;
    }
    if (f == NVPRORES_FMT_V210) {
        int x0 = u * 6;
        int ys[6], cb[3], cr[3];
        for (int i = 0; i < 6; i++) ys[i] = convert_bits(sy[pr_min(x0 + i, w - 1)], prec, 10);
        for (int i = 0; i < 3; i++) {
            int c = pr_min(u * 3 + i, s.cw - 1);
            cb[i] = convert_bits(su[c], prec, 10);
            cr[i] = convert_bits(sv[c], prec, 10);
        }
        uint32_t* d = row32(img.data[0], img.linesize[0], y) + (size_t)u * 4;
        d[0] = (uint32_t)cb[0] | ((uint32_t)ys[0] << 10) | ((uint32_t)cr[0] << 20);
        d[1] = (uint32_t)ys[1] | ((uint32_t)cb[1] << 10) | ((uint32_t)ys[2] << 20);
        d[2] = (uint32_t)cr[1] | ((uint32_t)ys[3] << 10) | ((uint32_t)cb[2] << 20);
        d[3] = (uint32_t)ys[4] | ((uint32_t)cr[2] << 10) | ((uint32_t)ys[5] << 20);
    }
}

} // namespace nvpr
