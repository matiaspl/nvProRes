// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Profile tables, encoder configuration (ff_prores_kostya_encode_init),
 * header serialisation and frame/picture header parsing (proresdec.c).
 */
#include "pr_layout.h"

#include <cstring>

namespace nvpr {

const uint8_t kProgressiveScan[64] = {
     0,  1,  8,  9,  2,  3, 10, 11,
    16, 17, 24, 25, 18, 19, 26, 27,
     4,  5, 12, 20, 13,  6,  7, 14,
    21, 28, 29, 22, 15, 23, 30, 31,
    32, 33, 40, 48, 41, 34, 35, 42,
    49, 56, 57, 50, 43, 36, 37, 44,
    51, 58, 59, 52, 45, 38, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

const uint8_t kInterlacedScan[64] = {
     0,  8,  1,  9, 16, 24, 17, 25,
     2, 10,  3, 11, 18, 26, 19, 27,
    32, 40, 33, 34, 41, 48, 56, 49,
    42, 35, 43, 50, 57, 58, 51, 59,
     4, 12,  5,  6, 13, 20, 28, 21,
    14,  7, 15, 22, 29, 36, 44, 37,
    30, 23, 31, 38, 45, 52, 60, 53,
    46, 39, 47, 54, 61, 62, 55, 63
};

const uint8_t kQuantMatrices[7][64] = {
    { // proxy
         4,  7,  9, 11, 13, 14, 15, 63,
         7,  7, 11, 12, 14, 15, 63, 63,
         9, 11, 13, 14, 15, 63, 63, 63,
        11, 11, 13, 14, 63, 63, 63, 63,
        11, 13, 14, 63, 63, 63, 63, 63,
        13, 14, 63, 63, 63, 63, 63, 63,
        13, 63, 63, 63, 63, 63, 63, 63,
        63, 63, 63, 63, 63, 63, 63, 63,
    },
    { // proxy chroma
         4,  7,  9, 11, 13, 14, 63, 63,
         7,  7, 11, 12, 14, 63, 63, 63,
         9, 11, 13, 14, 63, 63, 63, 63,
        11, 11, 13, 14, 63, 63, 63, 63,
        11, 13, 14, 63, 63, 63, 63, 63,
        13, 14, 63, 63, 63, 63, 63, 63,
        13, 63, 63, 63, 63, 63, 63, 63,
        63, 63, 63, 63, 63, 63, 63, 63
    },
    { // LT
         4,  5,  6,  7,  9, 11, 13, 15,
         5,  5,  7,  8, 11, 13, 15, 17,
         6,  7,  9, 11, 13, 15, 15, 17,
         7,  7,  9, 11, 13, 15, 17, 19,
         7,  9, 11, 13, 14, 16, 19, 23,
         9, 11, 13, 14, 16, 19, 23, 29,
         9, 11, 13, 15, 17, 21, 28, 35,
        11, 13, 16, 17, 21, 28, 35, 41,
    },
    { // standard
         4,  4,  5,  5,  6,  7,  7,  9,
         4,  4,  5,  6,  7,  7,  9,  9,
         5,  5,  6,  7,  7,  9,  9, 10,
         5,  5,  6,  7,  7,  9,  9, 10,
         5,  6,  7,  7,  8,  9, 10, 12,
         6,  7,  7,  8,  9, 10, 12, 15,
         6,  7,  7,  9, 10, 11, 14, 17,
         7,  7,  9, 10, 11, 14, 17, 21,
    },
    { // high quality
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  5,
         4,  4,  4,  4,  4,  4,  5,  5,
         4,  4,  4,  4,  4,  5,  5,  6,
         4,  4,  4,  4,  5,  5,  6,  7,
         4,  4,  4,  4,  5,  6,  7,  7,
    },
    { // XQ luma
         2,  2,  2,  2,  2,  2,  2,  2,
         2,  2,  2,  2,  2,  2,  2,  2,
         2,  2,  2,  2,  2,  2,  2,  2,
         2,  2,  2,  2,  2,  2,  2,  3,
         2,  2,  2,  2,  2,  2,  3,  3,
         2,  2,  2,  2,  2,  3,  3,  3,
         2,  2,  2,  2,  3,  3,  3,  4,
         2,  2,  2,  2,  3,  3,  4,  4,
    },
    { // codec default
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
         4,  4,  4,  4,  4,  4,  4,  4,
    },
};

#define PR_MKTAG(a, b, c, d) ((uint32_t)(a) | ((uint32_t)(b) << 8) | ((uint32_t)(c) << 16) | ((uint32_t)(d) << 24))

static const int kMbLimits[4] = { 1620, 2700, 6075, 9216 };

static const ProfileInfo kProfiles[6] = {
    { "proxy", PR_MKTAG('a', 'p', 'c', 'o'), 4, 8, { 300, 242, 220, 194 }, 0, 1 },
    { "lt", PR_MKTAG('a', 'p', 'c', 's'), 1, 9, { 720, 560, 490, 440 }, 2, 2 },
    { "standard", PR_MKTAG('a', 'p', 'c', 'n'), 1, 6, { 1050, 808, 710, 632 }, 3, 3 },
    { "hq", PR_MKTAG('a', 'p', 'c', 'h'), 1, 6, { 1566, 1216, 1070, 950 }, 4, 4 },
    { "4444", PR_MKTAG('a', 'p', '4', 'h'), 1, 6, { 2350, 1828, 1600, 1425 }, 4, 4 },
    // prores_ks uses the HQ matrix for XQ as well ("Fix me : use QUANT_MAT_XQ_LUMA")
    { "4444xq", PR_MKTAG('a', 'p', '4', 'x'), 1, 6, { 3525, 2742, 2400, 2137 }, 4, 4 },
};

const ProfileInfo& profile_info(int profile) { return kProfiles[profile]; }

FormatInfo format_info(int f)
{
    switch (f) {
    case NVPRORES_FMT_YUV422P10: return { 0, 0, 10, 3 };
    case NVPRORES_FMT_YUV444P10: return { 1, 0, 10, 3 };
    case NVPRORES_FMT_YUVA422P10: return { 0, 1, 10, 4 };
    case NVPRORES_FMT_YUVA444P10: return { 1, 1, 10, 4 };
    case NVPRORES_FMT_YUV422P12: return { 0, 0, 12, 3 };
    case NVPRORES_FMT_YUV444P12: return { 1, 0, 12, 3 };
    case NVPRORES_FMT_YUVA422P12: return { 0, 1, 12, 4 };
    case NVPRORES_FMT_YUVA444P12: return { 1, 1, 12, 4 };
    case NVPRORES_FMT_P210: return { 0, 0, 10, 2 };
    case NVPRORES_FMT_P216: return { 0, 0, 16, 2 };
    case NVPRORES_FMT_V210: return { 0, 0, 10, 1 };
    case NVPRORES_FMT_UYVY: return { 0, 0, 8, 1 };
    default: return { -1, 0, 0, 0 };
    }
}

bool format_valid(int f) { return f > NVPRORES_FMT_NONE && f < NVPRORES_FMT_COUNT; }

static int popcount(unsigned v) { return __builtin_popcount(v); }

static void put_be16(uint8_t*& p, int v) { *p++ = (uint8_t)(v >> 8); *p++ = (uint8_t)v; }

static int map_primaries(int v)
{
    switch (v) {
    case 0: case 1: case 2: case 5: case 6: case 9: case 11: case 12: return v;
    default: return 2;
    }
}
static int map_trc(int v)
{
    switch (v) {
    case 0: case 1: case 2: case 16: case 18: return v;
    case 6: case 14: case 15: return 1;
    default: return 2;
    }
}
static int map_matrix(int v)
{
    switch (v) {
    case 0: case 1: case 2: case 6: case 9: return v;
    case 5: return 6;
    default: return 2;
    }
}

int build_encoder_config(const NvProResEncodeParams& p, int input_format, EncoderConfig* cfg)
{
    if (!format_valid(input_format)) return NVPRORES_ERR_UNSUPPORTED_FORMAT;
    if (p.width < 1 || p.height < 1 || p.width > 65535 || p.height > 65535)
        return NVPRORES_ERR_INVALID_PARAMETER;
    int mps = p.mbs_per_slice ? p.mbs_per_slice : 8;
    if (mps < 1 || mps > MAX_MBS_PER_SLICE || (mps & (mps - 1))) return NVPRORES_ERR_INVALID_PARAMETER;
    if (p.profile < NVPRORES_PROFILE_AUTO || p.profile > NVPRORES_PROFILE_4444XQ)
        return NVPRORES_ERR_INVALID_PARAMETER;
    if (p.quant_matrix < NVPRORES_QMAT_AUTO || p.quant_matrix > NVPRORES_QMAT_DEFAULT)
        return NVPRORES_ERR_INVALID_PARAMETER;
    if (p.qscale < 0 || p.qscale > 64) return NVPRORES_ERR_INVALID_PARAMETER;
    if (p.interlace < 0 || p.interlace > 2) return NVPRORES_ERR_INVALID_PARAMETER;

    FormatInfo fi = format_info(input_format);
    int is444 = fi.chroma_444 == 1;
    if (p.chroma_444 == 0 && is444) return NVPRORES_ERR_UNSUPPORTED_FORMAT;
    if (p.chroma_444 == 1 && !is444) return NVPRORES_ERR_UNSUPPORTED_FORMAT;

    std::memset(cfg, 0, sizeof(*cfg));
    EncGeom& g = cfg->g;
    int interlaced = p.interlace != NVPRORES_PROGRESSIVE;
    cfg->interlace = p.interlace;
    cfg->scan = interlaced ? kInterlacedScan : kProgressiveScan;

    int profile = p.profile;
    if (profile == NVPRORES_PROFILE_AUTO)
        profile = (fi.alpha || is444) ? NVPRORES_PROFILE_4444 : NVPRORES_PROFILE_HQ;
    cfg->profile = profile;

    int alpha_bits = p.alpha_bits;
    if (fi.alpha) {
        if (profile != NVPRORES_PROFILE_4444 && profile != NVPRORES_PROFILE_4444XQ) alpha_bits = 0;
        if (alpha_bits & 7) return NVPRORES_ERR_INVALID_PARAMETER;
        if (alpha_bits != 0 && alpha_bits != 8 && alpha_bits != 16) return NVPRORES_ERR_INVALID_PARAMETER;
    } else {
        alpha_bits = 0;
    }

    const ProfileInfo& pi = kProfiles[profile];
    g.width = p.width;
    g.height = p.height;
    g.chroma_factor = is444 ? 3 : 2;
    g.alpha_bits = alpha_bits;
    g.num_planes = 3 + (alpha_bits ? 1 : 0);
    g.ppf = 1 + interlaced;
    g.tff = p.interlace == NVPRORES_INTERLACED_TFF;
    g.mbs_per_slice = mps;
    g.mb_width = (p.width + 15) >> 4;
    g.mb_height = interlaced ? (p.height + 31) >> 5 : (p.height + 15) >> 4;
    g.slices_width = g.mb_width / mps;
    g.slices_width += popcount((unsigned)(g.mb_width - g.slices_width * mps));
    g.slices_per_picture = g.mb_height * g.slices_width;
    g.total_slices = g.slices_per_picture * g.ppf;
    g.min_quant = pi.min_quant;
    g.max_quant = pi.max_quant;

    for (int i = 0; i < 3; i++) {
        bool chroma = i > 0;
        if (!chroma || is444) {
            g.bpm[i] = 4; g.plane_width[i] = p.width; g.mbw[i] = 16;
        } else {
            g.bpm[i] = 2; g.plane_width[i] = p.width >> 1; g.mbw[i] = 8;
        }
        g.max_blocks[i] = mps * g.bpm[i];
    }

    int qsel = p.quant_matrix;
    cfg->quant_sel = qsel;
    if (qsel == NVPRORES_QMAT_AUTO) {
        cfg->luma_mat = kQuantMatrices[pi.quant];
        cfg->chroma_mat = kQuantMatrices[pi.quant_chroma];
    } else {
        cfg->luma_mat = kQuantMatrices[qsel];
        cfg->chroma_mat = kQuantMatrices[qsel];
    }

    g.force_quant = p.qscale;
    if (!g.force_quant) {
        if (!p.bits_per_mb) {
            int i;
            for (i = 0; i < 3; i++)
                if (kMbLimits[i] >= g.mb_width * g.mb_height * g.ppf) break;
            g.bits_per_mb = pi.br_tab[i];
            if (alpha_bits) g.bits_per_mb *= 20;
        } else if (p.bits_per_mb < 128 || p.bits_per_mb > 8192) {
            return NVPRORES_ERR_INVALID_PARAMETER;
        } else {
            g.bits_per_mb = p.bits_per_mb;
        }
    }

    // frame header (ff_prores_kostya_write_frame_header)
    uint8_t* h = cfg->frame_header;
    uint8_t* b = h + 8;          // after frame size + 'icpf'
    h[4] = 'i'; h[5] = 'c'; h[6] = 'p'; h[7] = 'f';
    uint8_t* sizepos = b;
    b += 2;
    put_be16(b, (g.chroma_factor != 2 || alpha_bits) ? 1 : 0);
    char vendor[4] = { 'L', 'a', 'v', 'c' };
    if (p.vendor[0]) std::memcpy(vendor, p.vendor, 4);
    std::memcpy(b, vendor, 4);
    b += 4;
    put_be16(b, p.width);
    put_be16(b, p.height);
    uint8_t flags = (uint8_t)(g.chroma_factor << 6);
    if (interlaced) flags |= g.tff ? 0x04 : 0x08;
    *b++ = flags;
    *b++ = 0;
    *b++ = (uint8_t)map_primaries(p.color_primaries);
    *b++ = (uint8_t)map_trc(p.color_trc);
    *b++ = (uint8_t)map_matrix(p.color_matrix);
    *b++ = (uint8_t)(alpha_bits >> 3);
    *b++ = 0;
    if (qsel != NVPRORES_QMAT_DEFAULT) {
        *b++ = 0x03;
        std::memcpy(b, cfg->luma_mat, 64); b += 64;
        std::memcpy(b, cfg->chroma_mat, 64); b += 64;
    } else {
        *b++ = 0x00;
    }
    int hdr = (int)(b - (h + 8));
    sizepos[0] = (uint8_t)(hdr >> 8);
    sizepos[1] = (uint8_t)hdr;
    cfg->frame_header_len = (int)(b - h);
    return NVPRORES_OK;
}

std::vector<SliceGeom> build_slices(const EncGeom& g)
{
    std::vector<SliceGeom> out;
    out.reserve((size_t)g.total_slices);
    for (int pic = 0; pic < g.ppf; pic++)
        for (int y = 0; y < g.mb_height; y++) {
            int mps = g.mbs_per_slice;
            for (int x = 0; x < g.mb_width; x += mps) {
                while (g.mb_width - x < mps) mps >>= 1;
                out.push_back({ (int16_t)x, (int16_t)y, (int16_t)mps, (int16_t)pic });
            }
        }
    return out;
}

size_t max_frame_size(const EncGeom& g)
{
    // Raw size of a full slice, times four, capped by the 16-bit slice size.
    size_t samples = (size_t)g.mbs_per_slice * 256 * (g.chroma_factor == 3 ? 3 : 2);
    size_t raw = samples * 10 / 8 + (g.alpha_bits ? (size_t)g.mbs_per_slice * 256 * 3 : 0);
    size_t slice = raw * 4 + 64;
    if (slice > 65535) slice = 65535;
    return 148 + (size_t)g.ppf * (8 + 2 * (size_t)g.slices_per_picture) + (size_t)g.total_slices * slice;
}

// ------------------------------------------------------------- decoding

static int rb16(const uint8_t* p) { return (p[0] << 8) | p[1]; }
static uint32_t rb32(const uint8_t* p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

static int parse_header_common(const uint8_t* buf, size_t size, DecLayout* lay, int* hdr_out)
{
    // buf points after the 8-byte frame atom
    if (size < 20) return NVPRORES_ERR_INVALID_DATA;
    int hdr_size = rb16(buf);
    if ((size_t)hdr_size > size) return NVPRORES_ERR_INVALID_DATA;
    int version = rb16(buf + 2);
    if (version > 1) return NVPRORES_ERR_INVALID_DATA;
    std::memcpy(lay->vendor, buf + 4, 4);
    lay->width = rb16(buf + 8);
    lay->height = rb16(buf + 10);
    lay->frame_type = (buf[12] >> 2) & 3;
    lay->alpha_info = buf[17] & 0xf;
    if (lay->alpha_info > 2) return NVPRORES_ERR_INVALID_DATA;
    lay->chroma_444 = (buf[12] & 0xC0) == 0xC0;
    lay->color_primaries = buf[14];
    lay->color_trc = buf[15];
    lay->color_matrix = buf[16];
    lay->scan = lay->frame_type ? kInterlacedScan : kProgressiveScan;

    const uint8_t* ptr = buf + 20;
    int flags = buf[19];
    if (flags & 2) {
        if ((size_t)(ptr - buf) + 64 > size) return NVPRORES_ERR_INVALID_DATA;
        std::memcpy(lay->qmat_luma, ptr, 64);
        ptr += 64;
    } else {
        std::memset(lay->qmat_luma, 4, 64);
    }
    if (flags & 1) {
        if ((size_t)(ptr - buf) + 64 > size) return NVPRORES_ERR_INVALID_DATA;
        std::memcpy(lay->qmat_chroma, ptr, 64);
    } else {
        std::memcpy(lay->qmat_chroma, lay->qmat_luma, 64);
    }
    *hdr_out = hdr_size;
    return NVPRORES_OK;
}

int parse_frame_header(const uint8_t* data, size_t size, NvProResFrameInfo* info)
{
    if (!data || size < 28 || std::memcmp(data + 4, "icpf", 4)) return NVPRORES_ERR_INVALID_DATA;
    DecLayout lay;
    int hdr;
    int e = parse_header_common(data + 8, size - 8, &lay, &hdr);
    if (e) return e;
    if (info) {
        info->width = lay.width;
        info->height = lay.height;
        info->chroma_444 = lay.chroma_444;
        info->interlace = lay.frame_type == 0 ? NVPRORES_PROGRESSIVE
                          : lay.frame_type == 1 ? NVPRORES_INTERLACED_TFF : NVPRORES_INTERLACED_BFF;
        info->alpha_bits = lay.alpha_info == 1 ? 8 : lay.alpha_info == 2 ? 16 : 0;
        info->color_primaries = lay.color_primaries;
        info->color_trc = lay.color_trc;
        info->color_matrix = lay.color_matrix;
        std::memcpy(info->vendor, lay.vendor, 4);
        info->frame_size = (int)rb32(data);
    }
    return NVPRORES_OK;
}

// decode_picture_header; appends this picture's slices.
static int parse_picture(const uint8_t* base, const uint8_t* buf, size_t buf_size, int picture,
                         DecLayout* lay, size_t* pic_size)
{
    if (buf_size < 1) return NVPRORES_ERR_INVALID_DATA;
    int hdr_size = buf[0] >> 3;
    if (hdr_size < 8 || (size_t)hdr_size > buf_size) return NVPRORES_ERR_INVALID_DATA;
    uint32_t pic_data_size = rb32(buf + 1);
    if (pic_data_size > buf_size) return NVPRORES_ERR_INVALID_DATA;
    int log2w = buf[7] >> 4, log2h = buf[7] & 0xF;
    if (log2w > 3 || log2h) return NVPRORES_ERR_INVALID_DATA;
    int slice_mb_width = 1 << log2w;
    lay->slice_mb_width = slice_mb_width;
    lay->mb_width = (lay->width + 15) >> 4;
    lay->mb_height = lay->frame_type ? (lay->height + 31) >> 5 : (lay->height + 15) >> 4;
    int slice_count = lay->mb_height * ((lay->mb_width >> log2w) +
                                        popcount((unsigned)(lay->mb_width & (slice_mb_width - 1))));
    if (!slice_count) return NVPRORES_ERR_INVALID_DATA;
    if ((size_t)hdr_size + (size_t)slice_count * 2 > buf_size) return NVPRORES_ERR_INVALID_DATA;

    const uint8_t* index = buf + hdr_size;
    const uint8_t* data = index + slice_count * 2;
    int mb_count = slice_mb_width, mb_x = 0, mb_y = 0;
    for (int i = 0; i < slice_count; i++) {
        DecSlice s;
        s.offset = (uint32_t)(data - base);
        data += rb16(index + i * 2);
        while (lay->mb_width - mb_x < mb_count) mb_count >>= 1;
        s.mb_x = (int16_t)mb_x;
        s.mb_y = (int16_t)mb_y;
        s.mbs = (int16_t)mb_count;
        s.picture = (int16_t)picture;
        s.size = (uint32_t)(data - base) - s.offset;
        if (s.size < 6) return NVPRORES_ERR_INVALID_DATA;
        mb_x += mb_count;
        if (mb_x == lay->mb_width) {
            mb_count = slice_mb_width;
            mb_x = 0;
            mb_y++;
        }
        if (data > buf + buf_size) return NVPRORES_ERR_INVALID_DATA;
        lay->slices.push_back(s);
    }
    if (mb_x || mb_y != lay->mb_height) return NVPRORES_ERR_INVALID_DATA;
    *pic_size = pic_data_size;
    return NVPRORES_OK;
}

int parse_frame(const uint8_t* data, size_t size, DecLayout* lay)
{
    if (!data || size < 28 || std::memcmp(data + 4, "icpf", 4)) return NVPRORES_ERR_INVALID_DATA;
    lay->slices.clear();
    const uint8_t* buf = data + 8;
    size_t left = size - 8;
    int hdr;
    int e = parse_header_common(buf, left, lay, &hdr);
    if (e) return e;
    if (lay->width < 1 || lay->height < 1) return NVPRORES_ERR_INVALID_DATA;
    buf += hdr;
    left -= (size_t)hdr;
    lay->pictures = 0;
    for (int pic = 0; pic < 2; pic++) {
        size_t pic_size = 0;
        e = parse_picture(data, buf, left, pic, lay, &pic_size);
        if (e) return e;
        lay->pictures++;
        buf += pic_size;
        left -= pic_size;
        if (!(lay->frame_type && left > 0)) break;
    }
    return NVPRORES_OK;
}

} // namespace nvpr
