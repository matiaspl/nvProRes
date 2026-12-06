// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Frame layout shared by the CPU and CUDA backends: profile tables, slice
 * geometry, header serialisation (encoder) and header parsing (decoder).
 */
#pragma once

#include "nvprores.h"
#include "pr_core.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nvpr {

extern const uint8_t kProgressiveScan[64];
extern const uint8_t kInterlacedScan[64];
extern const uint8_t kQuantMatrices[7][64];

struct ProfileInfo {
    const char* name;
    uint32_t tag;    // MKTAG little endian
    int min_quant, max_quant;
    int br_tab[4];
    int quant, quant_chroma;
};
const ProfileInfo& profile_info(int profile);

// One slice of the frame: slices are numbered picture-major, then by
// macroblock row, then left to right.
struct SliceGeom {
    int16_t mb_x, mb_y, mbs, picture;
};

// Planes as the codec sees them (Y, Cb, Cr, A), 16-bit samples.
struct PlaneView {
    const uint16_t* data;
    int stride;     // elements
};

// Everything the encoder pipeline needs; plain data so it can be passed to
// CUDA kernels by value.
struct EncGeom {
    int width, height;
    int chroma_factor;       // 2 (4:2:2) or 3 (4:4:4)
    int num_planes;          // 3, or 4 with alpha
    int alpha_bits;          // 0, 8, 16
    int ppf;                 // pictures per frame
    int tff;
    int mbs_per_slice;
    int mb_width, mb_height; // per picture
    int slices_width, slices_per_picture, total_slices;
    int min_quant, max_quant;
    int bits_per_mb;
    int force_quant;
    int bpm[3];              // blocks per MB per DCT plane
    int plane_width[3];      // logical plane width used for clamping
    int mbw[3];              // samples per MB horizontally per plane
    int max_blocks[3];       // mbs_per_slice * bpm
};

struct EncoderConfig {
    EncGeom g;
    int profile;
    int quant_sel;           // resolved matrix selection, -1 = from profile
    const uint8_t* luma_mat;
    const uint8_t* chroma_mat;
    const uint8_t* scan;
    uint8_t frame_header[160];
    int frame_header_len;    // bytes from the frame size field to the first picture
    int interlace;
};

int build_encoder_config(const NvProResEncodeParams& p, int input_format, EncoderConfig* cfg);
std::vector<SliceGeom> build_slices(const EncGeom& g);
// Bound used to size host/device packet buffers.
size_t max_frame_size(const EncGeom& g);

// ------------------------------------------------------------- decoding

struct DecSlice {
    uint32_t offset;   // within the packet
    uint32_t size;
    int16_t mb_x, mb_y, mbs, picture;
};

struct DecLayout {
    int width, height;
    int chroma_444;
    int frame_type;    // 0 progressive, 1 tff, 2 bff
    int alpha_info;    // 0, 1 (8 bit), 2 (16 bit)
    int pictures;
    int mb_width, mb_height;
    int slice_mb_width;
    uint8_t qmat_luma[64];
    uint8_t qmat_chroma[64];
    const uint8_t* scan;
    int color_primaries, color_trc, color_matrix;
    char vendor[4];
    std::vector<DecSlice> slices;
};

int parse_frame(const uint8_t* data, size_t size, DecLayout* lay);
int parse_frame_header(const uint8_t* data, size_t size, NvProResFrameInfo* info);

// Format helpers
struct FormatInfo {
    int chroma_444;   // -1 = n/a (packed formats are 4:2:2)
    int alpha;
    int bits;         // significant bits per sample
    int planes;       // memory planes
};
FormatInfo format_info(int format);
bool format_valid(int format);

} // namespace nvpr
