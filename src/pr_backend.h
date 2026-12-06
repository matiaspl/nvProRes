// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Backend interfaces. The CPU backend is the reference; the CUDA backend
 * must produce identical bytes (encoder) and samples (decoder).
 */
#pragma once

#include "pr_formats.h"
#include "pr_layout.h"

#include <memory>

namespace nvpr {

class EncoderBackend {
public:
    virtual ~EncoderBackend() = default;
    // img may live in host or device memory (img_device). dst likewise.
    virtual int encode(const ImageDesc& img, bool img_device, uint8_t* dst, size_t capacity,
                       bool dst_device, size_t* bytes) = 0;
};

class DecoderBackend {
public:
    virtual ~DecoderBackend() = default;
    virtual int decode(const uint8_t* packet, size_t size, const DecLayout& lay, int precision,
                       const ImageDesc& out, bool out_device) = 0;
};

std::unique_ptr<EncoderBackend> create_cpu_encoder(const EncoderConfig& cfg, int threads);
std::unique_ptr<DecoderBackend> create_cpu_decoder(int threads);

// Return nullptr (and set *err) when CUDA is unavailable.
std::unique_ptr<EncoderBackend> create_cuda_encoder(const EncoderConfig& cfg, int device, int* err);
std::unique_ptr<DecoderBackend> create_cuda_decoder(int device, int* err);
int cuda_device_count();

// Device memory helpers behind the public nvprores_device_* functions.
int cuda_alloc(int device, size_t bytes, void** ptr);
void cuda_free(void* ptr);
int cuda_host_alloc(int device, size_t bytes, void** ptr);
void cuda_host_free(void* ptr);
int cuda_copy(void* dst, const void* src, size_t bytes, int to_device);

} // namespace nvpr
