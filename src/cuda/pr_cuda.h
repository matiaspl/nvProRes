// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Interface between the CUDA host backend (pr_backend_cuda.cpp, compiled by
 * the host compiler) and the kernels (pr_kernels.cu).
 *
 * Work is cut so each thread owns one output (a sample unit, an 8x8 block,
 * a slice/plane/quantiser estimate, a trellis node), except where a warp
 * owns one: rate estimates (when there are too few to fill the GPU) and
 * the entropy coding of a slice plane (pr_warp.cuh). Those use warp
 * shuffles, ballots and per-warp shared memory; no kernel synchronises
 * across warps. Global atomics only collect error flags and append to the
 * overquant work list, whose order does not affect any result. The
 * per-coefficient arithmetic is the CPU reference's.
 */
#pragma once

#include <cuda_runtime.h>

#include "pr_formats.h"
#include "pr_layout.h"
#include "pr_slice.h"

namespace nvpr {
namespace gpu {

// Device tables: scan, luma matrix, chroma matrix, and (decoder) the
// inverse scan: the scan position of each coefficient (64 bytes each).
enum { TAB_SCAN = 0, TAB_LUMA = 64, TAB_CHROMA = 128, TAB_ISCAN = 192, TAB_BYTES = 256 };

// Rate-estimation scratch: bits and error of every (slice, plane) at up to
// QEST_SLOTS quantisers at once (the profile's range, or one overquant pass,
// at most q = max_quant + 1 .. 128).
#ifndef OVERQUANT_PASS
#define OVERQUANT_PASS 16
#endif
enum { QEST_SLOTS = 128 };
// Work list of an overquant pass: the coarse items (every OQ_COARSE-th
// slot) first, at most OQ_COARSE_MAX per slice, then the rest.
enum { OQ_COARSE = 8, OQ_COARSE_MAX = QEST_SLOTS / OQ_COARSE };
// Entries per (slice, plane) of EncParams::nzc: q = 0 .. NZ_ALWAYS.
enum { NZC_Q = NZ_ALWAYS + 1 };
// Work lists of the overquant search (each has its counters): two per
// pass (k_oq_bound's window), two passes.
enum { OQ_LISTS = 4 };
static_assert(TRELLIS_WIDTH - 1 <= QEST_SLOTS && OVERQUANT_PASS <= QEST_SLOTS, "QEST_SLOTS");

struct EncParams {
    EncGeom g;
    const uint8_t* tables;
    const SliceGeom* slices;
    Planes16 planes;
    int16_t* coeff[3];
    SliceEst* est;
    int* qest;               // QEST_SLOTS x 2 ints per (slice, plane)
    int* work;               // overquant work list: si * QEST_SLOTS + j per item;
                             // coarse items first, the rest from ns * OQ_COARSE_MAX
    int* work_count;         // per list L < OQ_LISTS: [4L] coarse items, [4L + 1] the rest,
                             // [4L + 2] the next k_est_work task
    int work_blocks;         // k_est_work blocks per plane: as many as the device
                             // runs at once
    long long serial_threads;  // estimates (x 3 planes) from which a thread
                               // per estimate beats a warp per estimate
    int* qall;               // per slice: no quantiser of the current pass can fit
    unsigned* oq_acc;        // per (slice, slot): planes estimated and their bits
    int* oq_fit;             // per slice: lowest slot of the pass known to fit
    uint16_t* nzc;           // per (slice, plane): NZC_Q entries, [q] = lower bound on
                             // the AC bits at q (ac_bound_counts, k_oq_hist)
    int* alpha_est;
    TrellisNode* nodes;
    int* slot;
    int* quant;
    uint32_t* size;          // per slice: bytes including the slice header
    uint32_t* row_size;      // per macroblock row (all pictures): sum of its slice sizes
    uint32_t* row_start;     // per macroblock row: packet offset of its first slice
    const uint8_t* frame_header;
    int frame_header_len;
    // result[0] total bytes, result[1] error code (0 = ok), result[2] set
    // when a slice plane did not come out at its computed size
    uint32_t* result;
    uint8_t* dst;
    uint64_t capacity;
};

struct DecParams {
    const uint8_t* packet;
    const DecSlice* slices;
    int num_slices;
    const uint8_t* tables;   // scan, luma, chroma
    int width, height;
    int chroma_444;
    int interlaced, tff;
    int alpha_info;
    int precision;
    Planes16 planes;
    // The entropy decoder and the IDCT work on slices [first_slice,
    // first_slice + slice_count), a chunk of the frame at a time, so that
    // the coefficients of a chunk, written and read within a short time,
    // stay in the GPU's L2 cache and one buffer serves every chunk.
    int first_slice, slice_count;
    // Per chunk slice (64 << coeff_shift[p]) coefficients in coded order
    // (position i * blocks + b for scan position i of block b), in groups
    // of 8; only the groups set in coeff_mask were written, the rest are
    // zero (GroupMask in pr_kernels.cu).
    int16_t* coeff[3];
    int coeff_shift[3];      // log2(blocks per slice slot) of each plane
    unsigned long long* coeff_mask;   // 4 words per slice and plane
    int* qscale;             // per slice
    uint8_t* status;         // per slice: bit p set when plane p decoded, bit 3 header ok
    int* errors;
};

// Launchers. All are asynchronous on `stream`.
// Device buffer sizes the layout pass needs.
PR_HD int layout_rows(const EncGeom& g) { return g.ppf * g.mb_height; }

// Padded plane stride (elements) so every row starts 128-byte aligned and
// 8-sample block rows can be moved as single 16-byte accesses.
inline int plane_stride(int width) { return (width + 63) & ~63; }

void launch_unpack(const ImageDesc& img, const Planes16& pl, int height, cudaStream_t stream);
void launch_fdct(const EncParams& p, cudaStream_t stream);   // all three planes
void launch_force_sizes(const EncParams& p, cudaStream_t stream);
void launch_estimate(const EncParams& p, cudaStream_t stream);
int est_work_blocks_per_sm();   // k_est_work blocks resident per SM (1 if unknown)
void launch_trellis(const EncParams& p, cudaStream_t stream);
// Slice and row sizes (once per frame), then offsets and headers (again if
// the destination changes). result[] must be cleared before slice sizes.
void launch_slice_sizes(const EncParams& p, cudaStream_t stream);
void launch_layout(const EncParams& p, cudaStream_t stream);
void launch_encode(const EncParams& p, cudaStream_t stream);
// Copies result[0] bytes from src to dst when result[1] == 0 and the frame
// fits both capacities.
void launch_copy_out(const uint8_t* src, uint64_t src_cap, uint8_t* dst, uint64_t dst_cap,
                     const uint32_t* result, cudaStream_t stream);

void launch_decode_entropy(const DecParams& p, cudaStream_t stream);
void launch_decode_idct(const DecParams& p, cudaStream_t stream);
void launch_decode_alpha(const DecParams& p, cudaStream_t stream);
void launch_pack(const Planes16& pl, int precision, int has_alpha, const ImageDesc& out,
                 cudaStream_t stream);

} // namespace gpu
} // namespace nvpr
