// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Backend interfaces. The CPU backend is the reference; the CUDA backend
 * must produce identical bytes (encoder) and samples (decoder).
 */
#pragma once

#include "pr_formats.h"
#include "pr_layout.h"

#include <memory>

// Behind the public NvProResPacketBuffer: a packet's memory handed to the
// caller (nvprores_encode_retrieve_buffer), freed by delete from any thread.
struct NvProResPacketBuffer {
    virtual ~NvProResPacketBuffer() = default;
};

namespace nvpr {

constexpr int kMaxQueueDepth = 8;

class EncoderBackend {
public:
    virtual ~EncoderBackend() = default;
    // img may live in host or device memory (img_device). dst likewise.
    virtual int encode(const ImageDesc& img, bool img_device, uint8_t* dst, size_t capacity,
                       bool dst_device, size_t* bytes) = 0;

    // Frames in flight (nvprores_encode_submit/retrieve). Backends that
    // return false here get a synchronous emulation in the API layer.
    // The API layer enforces the queue depth and calls encode() only when
    // nothing is queued.
    virtual bool supports_async() const { return false; }
    // Queues a frame. On error nothing was queued.
    virtual int submit(const ImageDesc& img, bool img_device) { return NVPRORES_ERR_NOT_IMPLEMENTED; }
    // Takes the oldest queued frame. With wait false, returns
    // NVPRORES_ERR_AGAIN (frame still queued) while it is not finished; any
    // other return consumes it. *data stays valid until the next call.
    virtual int retrieve(bool wait, const uint8_t** data, size_t* bytes)
    {
        return NVPRORES_ERR_NOT_IMPLEMENTED;
    }
    // As retrieve, but on success the packet's memory passes to the caller
    // in *buf, with NVPRORES_PACKET_PADDING zero bytes after it. Only called
    // when supports_packet_buffers(); the API layer copies otherwise.
    virtual bool supports_packet_buffers() const { return false; }
    virtual int retrieve_buffer(bool wait, uint8_t** data, size_t* bytes,
                                NvProResPacketBuffer** buf)
    {
        return NVPRORES_ERR_NOT_IMPLEMENTED;
    }
    // Device images come from work on this CUDA stream (null: none).
    virtual int set_input_stream(void* stream) { return NVPRORES_ERR_NOT_IMPLEMENTED; }
};

class DecoderBackend {
public:
    virtual ~DecoderBackend() = default;
    virtual int decode(const uint8_t* packet, size_t size, const DecLayout& lay, int precision,
                       const ImageDesc& out, bool out_device) = 0;

    // Frames in flight (nvprores_decode_submit/retrieve), as for the
    // encoder: backends returning false get a synchronous emulation in the
    // API layer, which enforces the queue depth.
    virtual bool supports_async() const { return false; }
    virtual int submit(const uint8_t* packet, size_t size, const DecLayout& lay, int precision,
                       const ImageDesc& out, bool out_device, int depth)
    {
        return NVPRORES_ERR_NOT_IMPLEMENTED;
    }
    // The oldest queued frame's result; NVPRORES_ERR_AGAIN (still queued)
    // with wait false while it is not finished.
    virtual int retrieve(bool wait) { return NVPRORES_ERR_NOT_IMPLEMENTED; }
};

std::unique_ptr<EncoderBackend> create_cpu_encoder(const EncoderConfig& cfg, int threads);
std::unique_ptr<DecoderBackend> create_cpu_decoder(int threads);

// Return nullptr (and set *err) when CUDA is unavailable.
// queue_depth: frames in flight for submit/retrieve (1..kMaxQueueDepth).
std::unique_ptr<EncoderBackend> create_cuda_encoder(const EncoderConfig& cfg, int device,
                                                    int queue_depth, int* err);
std::unique_ptr<DecoderBackend> create_cuda_decoder(int device, int* err);
int cuda_device_count();

// Device memory helpers behind the public nvprores_device_* functions.
int cuda_alloc(int device, size_t bytes, void** ptr);
void cuda_free(void* ptr);
int cuda_host_alloc(int device, size_t bytes, void** ptr);
void cuda_host_free(void* ptr);
int cuda_host_register(int device, void* ptr, size_t bytes);
int cuda_host_unregister(void* ptr);
int cuda_copy(void* dst, const void* src, size_t bytes, int to_device);
int cuda_pointer_device(const void* ptr, int* device);

} // namespace nvpr
