// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Interface between the CUDA host backend (pr_backend_cuda.cpp, compiled by
 * the host compiler) and the kernels (pr_kernels.cu).
 *
 * Every kernel is written thread-independent: no shared memory, no barriers,
 * no warp intrinsics. Work is cut so each thread owns one output (a sample
 * unit, an 8x8 block, a slice/quantiser estimate, a slice plane, a trellis
 * row). That keeps every thread's arithmetic identical to the CPU reference
 * and lets tests/cuda_emu run the very same kernels on the CPU.
 */
#pragma once

#if defined(NVPRORES_CUDA_EMU)
#include "cuda_emu.h"
#else
#include <cuda_runtime.h>
#endif

#include "pr_formats.h"
#include "pr_layout.h"
#include "pr_slice.h"

namespace nvpr {
namespace gpu {

// Device tables: scan, luma matrix, chroma matrix (64 bytes each).
enum { TAB_SCAN = 0, TAB_LUMA = 64, TAB_CHROMA = 128, TAB_BYTES = 192 };

struct EncParams {
    EncGeom g;
    const uint8_t* tables;
    const SliceGeom* slices;
    Planes16 planes;
    int16_t* coeff[3];
    SliceEst* est;
    int* alpha_est;
    TrellisNode* nodes;
    int* slot;
    int* quant;
    uint32_t* size;
    uint32_t* offset;
    const uint8_t* frame_header;
    int frame_header_len;
    // result[0] total bytes, result[1] error code (0 = ok)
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
    int16_t* coeff[3];       // per slice MAX_SLICE_BLOCKS * 64
    int* qscale;             // per slice
    uint8_t* status;         // per slice: bit p set when plane p decoded, bit 3 header ok
    int* errors;
};

// Launchers. All are asynchronous on `stream` (synchronous under emulation).
void launch_unpack(const ImageDesc& img, const Planes16& pl, int height, cudaStream_t stream);
void launch_fdct(const EncParams& p, int plane, cudaStream_t stream);
void launch_force_sizes(const EncParams& p, cudaStream_t stream);
void launch_estimate(const EncParams& p, cudaStream_t stream);
void launch_trellis(const EncParams& p, cudaStream_t stream);
void launch_layout(const EncParams& p, cudaStream_t stream);
void launch_encode(const EncParams& p, cudaStream_t stream);

void launch_decode_entropy(const DecParams& p, cudaStream_t stream);
void launch_decode_idct(const DecParams& p, cudaStream_t stream);
void launch_decode_alpha(const DecParams& p, cudaStream_t stream);
void launch_pack(const Planes16& pl, int precision, int has_alpha, const ImageDesc& out,
                 cudaStream_t stream);

} // namespace gpu
} // namespace nvpr
