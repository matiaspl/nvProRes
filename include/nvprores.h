// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * nvProRes -- CUDA accelerated Apple ProRes encoder and decoder.
 *
 * The encoder reproduces FFmpeg's prores_ks bitstream byte for byte (same
 * forward DCT, quantisers, trellis rate control and entropy coder); the
 * decoder reproduces FFmpeg's prores decoder sample for sample. Both run on
 * the CPU (reference) or fully on a CUDA device, and every backend produces
 * identical output.
 *
 * Copyright (c) 2026 nvProRes contributors.
 * Algorithms derived from FFmpeg (proresenc_kostya.c, proresdec.c,
 * jfdctint_template.c, simple_idct_template.c); see NOTICE.
 *
 * This library is free software; you can redistribute it and/or modify it
 * under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation; either version 2.1 of the License, or (at
 * your option) any later version.
 */
#ifndef NVPRORES_H
#define NVPRORES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define NVPRORES_API
#else
#define NVPRORES_API __attribute__((visibility("default")))
#endif

#define NVPRORES_VERSION_MAJOR 0
#define NVPRORES_VERSION_MINOR 1
#define NVPRORES_VERSION_PATCH 0

/* ------------------------------------------------------------------ enums */

/* Error codes. Every function returning int returns one of these. */
enum {
    NVPRORES_OK = 0,
    NVPRORES_ERR_INVALID_PARAMETER = -1,
    NVPRORES_ERR_UNSUPPORTED_FORMAT = -2,
    NVPRORES_ERR_BUFFER_TOO_SMALL = -3,
    NVPRORES_ERR_INVALID_DATA = -4,    /* malformed bitstream (header level) */
    NVPRORES_ERR_SLICE_ERRORS = -5,    /* frame decoded, some slices damaged */
    NVPRORES_ERR_SLICE_TOO_LARGE = -6, /* a slice exceeded 65535 bytes */
    NVPRORES_ERR_NO_DEVICE = -7,
    NVPRORES_ERR_CUDA = -8,
    NVPRORES_ERR_OUT_OF_MEMORY = -9,
    NVPRORES_ERR_NOT_IMPLEMENTED = -10,
    NVPRORES_ERR_AGAIN = -11           /* queue full, or frame not finished yet */
};

/* Profiles, numbered like FFmpeg's prores_ks -profile option. */
enum {
    NVPRORES_PROFILE_AUTO = -1, /* 4444 for 4:4:4 / alpha input, HQ otherwise */
    NVPRORES_PROFILE_PROXY = 0, /* apco */
    NVPRORES_PROFILE_LT = 1,    /* apcs */
    NVPRORES_PROFILE_STANDARD = 2, /* apcn */
    NVPRORES_PROFILE_HQ = 3,    /* apch */
    NVPRORES_PROFILE_4444 = 4,  /* ap4h */
    NVPRORES_PROFILE_4444XQ = 5 /* ap4x */
};

/* Quantisation matrix selection (prores_ks -quant_mat). */
enum {
    NVPRORES_QMAT_AUTO = -1,
    NVPRORES_QMAT_PROXY = 0,
    NVPRORES_QMAT_PROXY_CHROMA = 1,
    NVPRORES_QMAT_LT = 2,
    NVPRORES_QMAT_STANDARD = 3,
    NVPRORES_QMAT_HQ = 4,
    NVPRORES_QMAT_XQ_LUMA = 5,
    NVPRORES_QMAT_DEFAULT = 6   /* flat 4, matrices not stored in the header */
};

enum {
    NVPRORES_BACKEND_AUTO = 0,  /* CUDA when a device is available */
    NVPRORES_BACKEND_CPU = 1,
    NVPRORES_BACKEND_CUDA = 2
};

enum {
    NVPRORES_PROGRESSIVE = 0,
    NVPRORES_INTERLACED_TFF = 1,
    NVPRORES_INTERLACED_BFF = 2
};

/* Pixel formats. Planar and semi-planar formats hold little-endian 16-bit
 * samples. "P10"/"P12" planar formats hold 10/12-bit values in the low bits;
 * P210/P216 hold values in the high bits of each 16-bit word. */
enum {
    NVPRORES_FMT_NONE = 0,
    NVPRORES_FMT_YUV422P10,   /* 3 planes: Y, Cb, Cr (chroma width ceil(w/2)) */
    NVPRORES_FMT_YUV444P10,
    NVPRORES_FMT_YUVA422P10,  /* 4 planes: Y, Cb, Cr, A */
    NVPRORES_FMT_YUVA444P10,
    NVPRORES_FMT_YUV422P12,
    NVPRORES_FMT_YUV444P12,
    NVPRORES_FMT_YUVA422P12,
    NVPRORES_FMT_YUVA444P12,
    NVPRORES_FMT_P210,        /* 2 planes: Y, interleaved CbCr; 10 bits MSB aligned */
    NVPRORES_FMT_P216,        /* as P210 with 16 significant bits */
    NVPRORES_FMT_V210,        /* packed 10-bit 4:2:2, 6 pixels in 16 bytes */
    NVPRORES_FMT_UYVY,        /* packed 8-bit 4:2:2 */
    NVPRORES_FMT_COUNT
};

enum {
    NVPRORES_MEMORY_HOST = 0,
    NVPRORES_MEMORY_DEVICE = 1  /* CUDA device memory of the codec's device */
};

/* ---------------------------------------------------------------- structs */

/* Describes a picture in caller memory. linesize is in bytes. Packed
 * formats use data[0] only; P210/P216 use data[0] (Y) and data[1] (CbCr). */
typedef struct NvProResImage {
    int format;      /* NVPRORES_FMT_* */
    int memory;      /* NVPRORES_MEMORY_* */
    int width;
    int height;
    void* data[4];
    int linesize[4];
} NvProResImage;

typedef struct NvProResEncodeParams {
    int width;
    int height;
    int profile;         /* NVPRORES_PROFILE_*, default AUTO */
    int chroma_444;      /* -1 auto (from profile/format), 0 = 4:2:2, 1 = 4:4:4 */
    int alpha_bits;      /* 0, 8 or 16; only 4444/4444XQ carry alpha. Default 16 */
    int mbs_per_slice;   /* 1, 2, 4 or 8. Default 8 */
    int bits_per_mb;     /* 0 = profile default */
    int quant_matrix;    /* NVPRORES_QMAT_*, default AUTO */
    int qscale;          /* 0 = rate control (default), 1..64 = constant quantiser */
    int interlace;       /* NVPRORES_PROGRESSIVE / _INTERLACED_TFF / _BFF */
    int color_primaries; /* ISO/IEC 23091-4 codes, 0..255, written to the frame header
                          * unchanged; 2 = unspecified (default) */
    int color_trc;
    int color_matrix;
    char vendor[4];      /* default "Lavc" (as FFmpeg) */
    int backend;         /* NVPRORES_BACKEND_* */
    int device;          /* CUDA device ordinal */
    int threads;         /* CPU backend worker threads, 0 = all cores. The CUDA
                          * backend does not use them. */
    int queue_depth;     /* frames in flight with nvprores_encode_submit, 1..8
                          * (default 1). The CUDA backend holds one set of
                          * frame buffers per frame in flight. */
} NvProResEncodeParams;

/* A finished frame from nvprores_encode_retrieve(_buffer). */
typedef struct NvProResPacket {
    const uint8_t* data; /* library memory: valid until the next call on the encoder,
                          * or from _retrieve_buffer until the buffer is released */
    size_t size;
    void* opaque;        /* as passed to nvprores_encode_submit */
} NvProResPacket;

/* Information from a frame header. */
typedef struct NvProResFrameInfo {
    int width;
    int height;
    int chroma_444;      /* 1 for 4:4:4, 0 for 4:2:2 */
    int interlace;       /* NVPRORES_PROGRESSIVE / TFF / BFF */
    int alpha_bits;      /* 0, 8 or 16 */
    int color_primaries;
    int color_trc;
    int color_matrix;
    char vendor[4];
    int frame_size;      /* bytes declared by the frame atom */
} NvProResFrameInfo;

typedef struct NvProResEncoder NvProResEncoder;
typedef struct NvProResDecoder NvProResDecoder;

/* ---------------------------------------------------------------- general */

NVPRORES_API const char* nvprores_version(void);
NVPRORES_API const char* nvprores_error_string(int err);
NVPRORES_API int nvprores_cuda_device_count(void);
NVPRORES_API const char* nvprores_backend_name(int backend);
/* FourCC (as a little-endian MKTAG) for a profile, e.g. 'apch'. */
NVPRORES_API uint32_t nvprores_profile_fourcc(int profile);

/* Bytes needed for an image of the given format (tightly packed). */
NVPRORES_API size_t nvprores_image_size(int format, int width, int height);
/* Fill linesizes/plane pointers for a tightly packed buffer. */
NVPRORES_API int nvprores_image_fill(NvProResImage* img, int format, int width, int height,
                                     void* buffer, int memory);

/* Device memory helpers, so callers (and the tests) can stage device images
 * and packets without linking the CUDA runtime themselves. They return
 * NVPRORES_ERR_NO_DEVICE in builds without CUDA. */
NVPRORES_API int nvprores_device_alloc(int device, size_t bytes, void** ptr);
NVPRORES_API void nvprores_device_free(void* ptr);
/* to_device = 1: host -> device, 0: device -> host. */
NVPRORES_API int nvprores_device_copy(void* dst, const void* src, size_t bytes, int to_device);

/* Page-locked host memory. Host images and packets in page-locked memory
 * (from here, cudaHostAlloc or cudaHostRegister) are transferred by DMA
 * directly; other host memory goes through internal page-locked staging,
 * which costs a CPU copy. Pass such buffers with NVPRORES_MEMORY_HOST. Returns
 * NVPRORES_ERR_NO_DEVICE in builds without CUDA or without a device; callers
 * then fall back to ordinary memory. Free with nvprores_host_free. */
NVPRORES_API int nvprores_host_alloc(int device, size_t bytes, void** ptr);
NVPRORES_API void nvprores_host_free(void* ptr);

/* Page-lock host memory the caller already owns (cudaHostRegister), so that
 * images and packets in it are transferred by DMA like nvprores_host_alloc
 * memory. For buffers reused for many frames, such as a frame pool:
 * registering costs about as much as copying the memory once.
 *
 * - Register a whole image or packet buffer; the library checks only where
 *   each plane starts. Ranges are rounded out to whole pages, and a range
 *   that shares a page with a registered one fails with
 *   NVPRORES_ERR_INVALID_PARAMETER.
 * - Unregister before the memory is freed or unmapped, and only once no
 *   queued frame uses it. CUDA keeps the old pages locked otherwise: if the
 *   address is later reused for new memory, transfers from it read the old
 *   pages, and nothing reports an error.
 * - unregister takes the pointer passed to register, and returns
 *   NVPRORES_ERR_INVALID_PARAMETER for one that is not registered.
 * Returns NVPRORES_ERR_NO_DEVICE in builds without CUDA or without a device. */
NVPRORES_API int nvprores_host_register(int device, void* ptr, size_t bytes);
NVPRORES_API int nvprores_host_unregister(void* ptr);

/* The CUDA device ordinal that owns device memory `ptr`.
 * NVPRORES_ERR_INVALID_PARAMETER if ptr is not CUDA device memory. */
NVPRORES_API int nvprores_device_of_pointer(const void* ptr, int* device);

/* ---------------------------------------------------------------- encoder */

NVPRORES_API void nvprores_encode_params_default(NvProResEncodeParams* p);

/* The input format decides 4:2:2 vs 4:4:4 and alpha when chroma_444 = -1;
 * pass the format you will encode from. */
NVPRORES_API NvProResEncoder* nvprores_encoder_create(const NvProResEncodeParams* p,
                                                       int input_format, int* err);
NVPRORES_API void nvprores_encoder_destroy(NvProResEncoder* enc);
NVPRORES_API int nvprores_encoder_backend(const NvProResEncoder* enc);
NVPRORES_API int nvprores_encoder_profile(const NvProResEncoder* enc);
/* An upper bound for one compressed frame. */
NVPRORES_API size_t nvprores_encoder_max_frame_size(const NvProResEncoder* enc);

/* Encode one frame into host memory. *bytes receives the frame size. The
 * frame flags field order for interlaced streams comes from the params. */
NVPRORES_API int nvprores_encode(NvProResEncoder* enc, const NvProResImage* img,
                                 uint8_t* dst, size_t capacity, size_t* bytes);

/* Encode into caller-owned CUDA memory (CUDA backend only). The packet is
 * complete when the call returns. */
NVPRORES_API int nvprores_encode_to_device(NvProResEncoder* enc, const NvProResImage* img,
                                           uint8_t* device_dst, size_t capacity,
                                           size_t* bytes);

/* Device images produced on another CUDA stream (a cudaStream_t or CUstream
 * of the encoder's device, in the device's primary context): every later
 * frame waits on the GPU for the work queued on `stream` up to its encode or
 * submit call, without blocking the host. NULL (the default) waits for the
 * legacy default stream. Work on other streams must be finished by the
 * caller. CUDA backend only. */
NVPRORES_API int nvprores_encoder_set_input_stream(NvProResEncoder* enc, void* stream);

/* Frames in flight. submit queues a frame and returns without waiting for
 * the GPU; retrieve returns finished frames in submission order. The CUDA
 * backend overlaps up to queue_depth frames (host copies, transfers and
 * kernels); the CPU backend encodes during submit.
 *
 * - submit returns NVPRORES_ERR_AGAIN when queue_depth frames are queued;
 *   retrieve one first. On any other error nothing was queued.
 * - The image (host or device memory) must stay valid and unchanged until
 *   its frame has been retrieved.
 * - retrieve with wait = 0 returns NVPRORES_ERR_AGAIN while the oldest frame
 *   is not finished; with wait != 0 it blocks. Any other return consumes the
 *   frame: NVPRORES_OK fills *out, an error code is that frame's error (and
 *   out->opaque is still set). With nothing queued it returns
 *   NVPRORES_ERR_INVALID_PARAMETER.
 * - out->data points into the encoder and stays valid until the next call
 *   on this encoder (including submit).
 * - nvprores_encode and nvprores_encode_to_device return
 *   NVPRORES_ERR_INVALID_PARAMETER while frames are queued.
 * - Destroying the encoder discards queued frames. */
NVPRORES_API int nvprores_encode_submit(NvProResEncoder* enc, const NvProResImage* img,
                                        void* opaque);
NVPRORES_API int nvprores_encode_retrieve(NvProResEncoder* enc, int wait, NvProResPacket* out);
/* Frames submitted and not yet retrieved. */
NVPRORES_API int nvprores_encode_pending(const NvProResEncoder* enc);

/* Writable, zeroed bytes after a packet from nvprores_encode_retrieve_buffer
 * (FFmpeg's AV_INPUT_BUFFER_PADDING_SIZE). */
#define NVPRORES_PACKET_PADDING 64

/* A packet's memory owned by the caller. */
typedef struct NvProResPacketBuffer NvProResPacketBuffer;

/* As nvprores_encode_retrieve, but the packet's memory passes to the caller,
 * so it need not be copied out: on NVPRORES_OK, out->data stays valid (and
 * may be written) until nvprores_packet_buffer_release(*buffer), and is
 * followed by NVPRORES_PACKET_PADDING zero bytes. Otherwise *buffer is NULL.
 *
 * The CUDA backend hands over the page-locked buffer the GPU wrote the frame
 * to, and reuses released buffers for later frames; each buffer is about the
 * size of the largest packet so far. Other backends copy into a new
 * allocation. Release every buffer; release may be called from any thread,
 * also after the encoder is destroyed. */
NVPRORES_API int nvprores_encode_retrieve_buffer(NvProResEncoder* enc, int wait,
                                                 NvProResPacket* out,
                                                 NvProResPacketBuffer** buffer);
NVPRORES_API void nvprores_packet_buffer_release(NvProResPacketBuffer* buffer);

/* ---------------------------------------------------------------- decoder */

/* Parse the frame header only. */
NVPRORES_API int nvprores_probe(const uint8_t* data, size_t size, NvProResFrameInfo* info);

NVPRORES_API NvProResDecoder* nvprores_decoder_create(int backend, int device, int threads,
                                                       int* err);
NVPRORES_API void nvprores_decoder_destroy(NvProResDecoder* dec);
NVPRORES_API int nvprores_decoder_backend(const NvProResDecoder* dec);

/* Internal reconstruction precision: 10, 12 or 0 = auto (12 for 4:4:4
 * streams, 10 for 4:2:2, matching FFmpeg's ap4h/ap4x vs apc* choice). */
NVPRORES_API int nvprores_decoder_set_precision(NvProResDecoder* dec, int bits);

/* Decode one frame (packet in host memory) into `out`. out->width/height must
 * match the stream. Returns NVPRORES_ERR_SLICE_ERRORS when the picture was
 * produced but some slices were damaged. */
NVPRORES_API int nvprores_decode(NvProResDecoder* dec, const uint8_t* data, size_t size,
                                 const NvProResImage* out);

/* Frames in flight, as for the encoder: submit parses the packet and queues
 * the frame without waiting for the GPU; retrieve finishes frames in
 * submission order. The CUDA backend overlaps up to the queue depth frames;
 * the CPU backend decodes during submit.
 *
 * - set_queue_depth: 1..8 (default 1), only with nothing queued. The CUDA
 *   backend holds one set of frame buffers per frame in flight.
 * - submit returns NVPRORES_ERR_AGAIN when the queue is full; on any other
 *   error (a damaged frame header, a wrong output image) nothing was queued.
 * - The packet and the output image must stay valid, and the output unread,
 *   until the frame has been retrieved.
 * - retrieve with wait = 0 returns NVPRORES_ERR_AGAIN while the oldest frame
 *   is not finished. Any other return consumes it and is that frame's
 *   result, as nvprores_decode returns it (NVPRORES_ERR_SLICE_ERRORS for
 *   damaged slices); *opaque is the value given to submit. With nothing
 *   queued it returns NVPRORES_ERR_INVALID_PARAMETER.
 * - Damaged slices keep what an earlier frame decoded there: with frames in
 *   flight not necessarily the previous frame.
 * - nvprores_decode returns NVPRORES_ERR_INVALID_PARAMETER while frames are
 *   queued. Destroying the decoder discards queued frames. */
NVPRORES_API int nvprores_decoder_set_queue_depth(NvProResDecoder* dec, int depth);
NVPRORES_API int nvprores_decode_submit(NvProResDecoder* dec, const uint8_t* data, size_t size,
                                        const NvProResImage* out, void* opaque);
NVPRORES_API int nvprores_decode_retrieve(NvProResDecoder* dec, int wait, void** opaque);
NVPRORES_API int nvprores_decode_pending(const NvProResDecoder* dec);

#ifdef __cplusplus
}
#endif

#endif /* NVPRORES_H */
