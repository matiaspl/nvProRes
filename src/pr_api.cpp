// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Public C API.
 */
#include "nvprores.h"
#include "pr_backend.h"
#include "pr_layout.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <memory>
#include <new>
#include <vector>

using namespace nvpr;

struct NvProResEncoder {
    EncoderConfig cfg;
    int input_format = 0;
    int backend = NVPRORES_BACKEND_CPU;
    int queue_depth = 1;
    std::unique_ptr<EncoderBackend> impl;
    // Frames submitted and not yet retrieved, oldest first.
    std::deque<void*> opaque;
    // Backends without submit/retrieve: frames encoded during submit.
    struct Done {
        int err;
        std::vector<uint8_t> packet;
    };
    std::deque<Done> done;
    std::vector<uint8_t> retrieved;   // the packet last handed out
};

struct NvProResDecoder {
    int backend = NVPRORES_BACKEND_CPU;
    int precision = 0;
    int queue_depth = 1;
    std::unique_ptr<DecoderBackend> impl;
    std::deque<void*> opaque;   // frames submitted and not yet retrieved
    std::deque<int> done;       // backends without submit/retrieve: results
    DecLayout layout;
};

namespace {

ImageDesc to_desc(const NvProResImage* img)
{
    ImageDesc d;
    d.format = img->format;
    d.width = img->width;
    d.height = img->height;
    for (int i = 0; i < 4; i++) {
        d.data[i] = (uint8_t*)img->data[i];
        d.linesize[i] = img->linesize[i];
    }
    return d;
}

bool image_ok(const NvProResImage* img)
{
    if (!img || !format_valid(img->format) || img->width < 1 || img->height < 1) return false;
    FormatInfo fi = format_info(img->format);
    for (int i = 0; i < fi.planes; i++)
        if (!img->data[i] || img->linesize[i] <= 0 || (img->linesize[i] & 1)) return false;
    if (img->format == NVPRORES_FMT_V210 && (img->linesize[0] & 3)) return false;
    return true;
}

void set_err(int* err, int v) { if (err) *err = v; }

} // namespace

extern "C" {

const char* nvprores_version(void) { return "0.1.0"; }

const char* nvprores_error_string(int err)
{
    switch (err) {
    case NVPRORES_OK: return "success";
    case NVPRORES_ERR_INVALID_PARAMETER: return "invalid parameter";
    case NVPRORES_ERR_UNSUPPORTED_FORMAT: return "unsupported pixel format";
    case NVPRORES_ERR_BUFFER_TOO_SMALL: return "output buffer too small";
    case NVPRORES_ERR_INVALID_DATA: return "invalid bitstream";
    case NVPRORES_ERR_SLICE_ERRORS: return "some slices could not be decoded";
    case NVPRORES_ERR_SLICE_TOO_LARGE: return "slice exceeds 65535 bytes";
    case NVPRORES_ERR_NO_DEVICE: return "no CUDA device";
    case NVPRORES_ERR_CUDA: return "CUDA error";
    case NVPRORES_ERR_OUT_OF_MEMORY: return "out of memory";
    case NVPRORES_ERR_NOT_IMPLEMENTED: return "not implemented for this backend";
    case NVPRORES_ERR_AGAIN: return "try again";
    default: return "unknown error";
    }
}

int nvprores_cuda_device_count(void) { return cuda_device_count(); }

const char* nvprores_backend_name(int backend)
{
    switch (backend) {
    case NVPRORES_BACKEND_AUTO: return "auto";
    case NVPRORES_BACKEND_CPU: return "cpu";
    case NVPRORES_BACKEND_CUDA: return "cuda";
    default: return "unknown";
    }
}

uint32_t nvprores_profile_fourcc(int profile)
{
    if (profile < NVPRORES_PROFILE_PROXY || profile > NVPRORES_PROFILE_4444XQ) return 0;
    return profile_info(profile).tag;
}

size_t nvprores_image_size(int format, int width, int height)
{
    NvProResImage img;
    if (nvprores_image_fill(&img, format, width, height, nullptr, NVPRORES_MEMORY_HOST)) return 0;
    size_t total = 0;
    FormatInfo fi = format_info(format);
    for (int i = 0; i < fi.planes; i++) total += (size_t)img.linesize[i] * height;
    return total;
}

int nvprores_image_fill(NvProResImage* img, int format, int width, int height, void* buffer,
                        int memory)
{
    if (!img || !format_valid(format) || width < 1 || height < 1) return NVPRORES_ERR_INVALID_PARAMETER;
    std::memset(img, 0, sizeof(*img));
    img->format = format;
    img->memory = memory;
    img->width = width;
    img->height = height;
    FormatInfo fi = format_info(format);
    int cw = fi.chroma_444 == 1 ? width : (width + 1) / 2;
    switch (format) {
    case NVPRORES_FMT_P210:
    case NVPRORES_FMT_P216:
        img->linesize[0] = width * 2;
        img->linesize[1] = cw * 4;
        break;
    case NVPRORES_FMT_V210:
        img->linesize[0] = (width + 47) / 48 * 128;
        break;
    case NVPRORES_FMT_UYVY:
        img->linesize[0] = cw * 4;
        break;
    default:
        img->linesize[0] = width * 2;
        img->linesize[1] = img->linesize[2] = cw * 2;
        if (fi.alpha) img->linesize[3] = width * 2;
    }
    uint8_t* p = (uint8_t*)buffer;
    for (int i = 0; i < fi.planes; i++) {
        img->data[i] = p;
        if (p) p += (size_t)img->linesize[i] * height;
    }
    return NVPRORES_OK;
}

int nvprores_device_alloc(int device, size_t bytes, void** ptr)
{
    if (!ptr) return NVPRORES_ERR_INVALID_PARAMETER;
    return cuda_alloc(device, bytes, ptr);
}

void nvprores_device_free(void* ptr) { cuda_free(ptr); }

int nvprores_host_alloc(int device, size_t bytes, void** ptr)
{
    if (!ptr) return NVPRORES_ERR_INVALID_PARAMETER;
    return cuda_host_alloc(device, bytes, ptr);
}

void nvprores_host_free(void* ptr) { cuda_host_free(ptr); }

int nvprores_host_register(int device, void* ptr, size_t bytes)
{
    if (!ptr || !bytes) return NVPRORES_ERR_INVALID_PARAMETER;
    return cuda_host_register(device, ptr, bytes);
}

int nvprores_host_unregister(void* ptr)
{
    if (!ptr) return NVPRORES_ERR_INVALID_PARAMETER;
    return cuda_host_unregister(ptr);
}

int nvprores_device_of_pointer(const void* ptr, int* device)
{
    if (!ptr || !device) return NVPRORES_ERR_INVALID_PARAMETER;
    return cuda_pointer_device(ptr, device);
}

int nvprores_device_copy(void* dst, const void* src, size_t bytes, int to_device)
{
    if ((!dst || !src) && bytes) return NVPRORES_ERR_INVALID_PARAMETER;
    return cuda_copy(dst, src, bytes, to_device);
}

// ------------------------------------------------------------- encoder

void nvprores_encode_params_default(NvProResEncodeParams* p)
{
    if (!p) return;
    std::memset(p, 0, sizeof(*p));
    p->profile = NVPRORES_PROFILE_AUTO;
    p->chroma_444 = -1;
    p->alpha_bits = 16;
    p->mbs_per_slice = 8;
    p->quant_matrix = NVPRORES_QMAT_AUTO;
    p->color_primaries = 2;
    p->color_trc = 2;
    p->color_matrix = 2;
    std::memcpy(p->vendor, "Lavc", 4);
    p->backend = NVPRORES_BACKEND_AUTO;
    p->queue_depth = 1;
}

NvProResEncoder* nvprores_encoder_create(const NvProResEncodeParams* p, int input_format, int* err)
{
    if (!p) { set_err(err, NVPRORES_ERR_INVALID_PARAMETER); return nullptr; }
    std::unique_ptr<NvProResEncoder> enc(new (std::nothrow) NvProResEncoder);
    if (!enc) { set_err(err, NVPRORES_ERR_OUT_OF_MEMORY); return nullptr; }
    int e = build_encoder_config(*p, input_format, &enc->cfg);
    if (e) { set_err(err, e); return nullptr; }
    enc->input_format = input_format;
    enc->queue_depth = std::min(std::max(p->queue_depth, 1), kMaxQueueDepth);

    int backend = p->backend;
    if (backend == NVPRORES_BACKEND_AUTO || backend == NVPRORES_BACKEND_CUDA) {
        int ce = 0;
        enc->impl = create_cuda_encoder(enc->cfg, p->device, enc->queue_depth, &ce);
        if (enc->impl) {
            enc->backend = NVPRORES_BACKEND_CUDA;
        } else if (backend == NVPRORES_BACKEND_CUDA) {
            set_err(err, ce ? ce : NVPRORES_ERR_NO_DEVICE);
            return nullptr;
        }
    } else if (backend != NVPRORES_BACKEND_CPU) {
        set_err(err, NVPRORES_ERR_INVALID_PARAMETER);
        return nullptr;
    }
    if (!enc->impl) {
        try {
            enc->impl = create_cpu_encoder(enc->cfg, p->threads);
        } catch (const std::bad_alloc&) {
            set_err(err, NVPRORES_ERR_OUT_OF_MEMORY);
            return nullptr;
        }
        enc->backend = NVPRORES_BACKEND_CPU;
    }
    set_err(err, NVPRORES_OK);
    return enc.release();
}

void nvprores_encoder_destroy(NvProResEncoder* enc) { delete enc; }

int nvprores_encoder_backend(const NvProResEncoder* enc) { return enc ? enc->backend : 0; }
int nvprores_encoder_profile(const NvProResEncoder* enc) { return enc ? enc->cfg.profile : -1; }

size_t nvprores_encoder_max_frame_size(const NvProResEncoder* enc)
{
    return enc ? max_frame_size(enc->cfg.g) : 0;
}

static int check_encode_input(NvProResEncoder* enc, const NvProResImage* img)
{
    if (!enc || !image_ok(img)) return NVPRORES_ERR_INVALID_PARAMETER;
    if (img->width != enc->cfg.g.width || img->height != enc->cfg.g.height)
        return NVPRORES_ERR_INVALID_PARAMETER;
    FormatInfo fi = format_info(img->format);
    if ((fi.chroma_444 == 1) != (enc->cfg.g.chroma_factor == 3)) return NVPRORES_ERR_UNSUPPORTED_FORMAT;
    if (enc->cfg.g.alpha_bits && !fi.alpha) return NVPRORES_ERR_UNSUPPORTED_FORMAT;
    return NVPRORES_OK;
}

int nvprores_encode(NvProResEncoder* enc, const NvProResImage* img, uint8_t* dst, size_t capacity,
                    size_t* bytes)
{
    if (bytes) *bytes = 0;
    int e = check_encode_input(enc, img);
    if (e) return e;
    if (!dst || !bytes || !enc->opaque.empty()) return NVPRORES_ERR_INVALID_PARAMETER;
    bool dev = img->memory == NVPRORES_MEMORY_DEVICE;
    if (dev && enc->backend != NVPRORES_BACKEND_CUDA) return NVPRORES_ERR_NOT_IMPLEMENTED;
    return enc->impl->encode(to_desc(img), dev, dst, capacity, false, bytes);
}

int nvprores_encode_to_device(NvProResEncoder* enc, const NvProResImage* img, uint8_t* device_dst,
                              size_t capacity, size_t* bytes)
{
    if (bytes) *bytes = 0;
    int e = check_encode_input(enc, img);
    if (e) return e;
    if (!device_dst || !bytes || !enc->opaque.empty()) return NVPRORES_ERR_INVALID_PARAMETER;
    if (enc->backend != NVPRORES_BACKEND_CUDA) return NVPRORES_ERR_NOT_IMPLEMENTED;
    return enc->impl->encode(to_desc(img), img->memory == NVPRORES_MEMORY_DEVICE, device_dst,
                             capacity, true, bytes);
}

int nvprores_encoder_set_input_stream(NvProResEncoder* enc, void* stream)
{
    if (!enc) return NVPRORES_ERR_INVALID_PARAMETER;
    if (enc->backend != NVPRORES_BACKEND_CUDA) return NVPRORES_ERR_NOT_IMPLEMENTED;
    return enc->impl->set_input_stream(stream);
}

int nvprores_encode_submit(NvProResEncoder* enc, const NvProResImage* img, void* opaque)
{
    int e = check_encode_input(enc, img);
    if (e) return e;
    bool dev = img->memory == NVPRORES_MEMORY_DEVICE;
    if (dev && enc->backend != NVPRORES_BACKEND_CUDA) return NVPRORES_ERR_NOT_IMPLEMENTED;
    if ((int)enc->opaque.size() >= enc->queue_depth) return NVPRORES_ERR_AGAIN;
    try {
        enc->opaque.push_back(opaque);   // reserve first: no throw after submit
        if (enc->impl->supports_async()) {
            e = enc->impl->submit(to_desc(img), dev);
        } else {
            NvProResEncoder::Done d;
            d.packet.resize(max_frame_size(enc->cfg.g));
            size_t bytes = 0;
            d.err = enc->impl->encode(to_desc(img), dev, d.packet.data(), d.packet.size(), false,
                                      &bytes);
            d.packet.resize(d.err ? 0 : bytes);
            enc->done.push_back(std::move(d));
            e = NVPRORES_OK;
        }
    } catch (const std::bad_alloc&) {
        e = NVPRORES_ERR_OUT_OF_MEMORY;
    }
    if (e) enc->opaque.pop_back();
    return e;
}

int nvprores_encode_retrieve(NvProResEncoder* enc, int wait, NvProResPacket* out)
{
    if (!enc || !out) return NVPRORES_ERR_INVALID_PARAMETER;
    out->data = nullptr;
    out->size = 0;
    out->opaque = nullptr;
    if (enc->opaque.empty()) return NVPRORES_ERR_INVALID_PARAMETER;
    int e;
    if (enc->impl->supports_async()) {
        const uint8_t* data = nullptr;
        size_t bytes = 0;
        e = enc->impl->retrieve(wait != 0, &data, &bytes);
        if (e == NVPRORES_ERR_AGAIN) return e;
        if (!e) {
            out->data = data;
            out->size = bytes;
        }
    } else {
        NvProResEncoder::Done& d = enc->done.front();
        e = d.err;
        enc->retrieved.swap(d.packet);
        enc->done.pop_front();
        if (!e) {
            out->data = enc->retrieved.data();
            out->size = enc->retrieved.size();
        }
    }
    out->opaque = enc->opaque.front();
    enc->opaque.pop_front();
    return e;
}

namespace {
// A copied packet, for backends that do not hand over their own buffers.
struct HeapPacket final : NvProResPacketBuffer {
    std::vector<uint8_t> bytes;
};
} // namespace

int nvprores_encode_retrieve_buffer(NvProResEncoder* enc, int wait, NvProResPacket* out,
                                    NvProResPacketBuffer** buffer)
{
    if (!buffer) return NVPRORES_ERR_INVALID_PARAMETER;
    *buffer = nullptr;
    if (!enc || !out) return NVPRORES_ERR_INVALID_PARAMETER;
    if (!enc->impl->supports_async() || !enc->impl->supports_packet_buffers()) {
        int e = nvprores_encode_retrieve(enc, wait, out);
        if (e) return e;
        HeapPacket* p = new (std::nothrow) HeapPacket;
        try {
            if (p) p->bytes.assign(out->size + NVPRORES_PACKET_PADDING, 0);
        } catch (const std::bad_alloc&) {
            delete p;
            p = nullptr;
        }
        if (!p) {
            out->data = nullptr;
            out->size = 0;
            return NVPRORES_ERR_OUT_OF_MEMORY;   // the frame is consumed
        }
        std::memcpy(p->bytes.data(), out->data, out->size);
        out->data = p->bytes.data();
        *buffer = p;
        return NVPRORES_OK;
    }
    out->data = nullptr;
    out->size = 0;
    out->opaque = nullptr;
    if (enc->opaque.empty()) return NVPRORES_ERR_INVALID_PARAMETER;
    uint8_t* data = nullptr;
    size_t bytes = 0;
    int e = enc->impl->retrieve_buffer(wait != 0, &data, &bytes, buffer);
    if (e == NVPRORES_ERR_AGAIN) return e;
    if (!e) {
        out->data = data;
        out->size = bytes;
    }
    out->opaque = enc->opaque.front();
    enc->opaque.pop_front();
    return e;
}

void nvprores_packet_buffer_release(NvProResPacketBuffer* buffer)
{
    delete buffer;
}

int nvprores_encode_pending(const NvProResEncoder* enc)
{
    return enc ? (int)enc->opaque.size() : 0;
}

// ------------------------------------------------------------- decoder

int nvprores_probe(const uint8_t* data, size_t size, NvProResFrameInfo* info)
{
    return parse_frame_header(data, size, info);
}

NvProResDecoder* nvprores_decoder_create(int backend, int device, int threads, int* err)
{
    std::unique_ptr<NvProResDecoder> dec(new (std::nothrow) NvProResDecoder);
    if (!dec) { set_err(err, NVPRORES_ERR_OUT_OF_MEMORY); return nullptr; }
    if (backend == NVPRORES_BACKEND_AUTO || backend == NVPRORES_BACKEND_CUDA) {
        int ce = 0;
        dec->impl = create_cuda_decoder(device, &ce);
        if (dec->impl) {
            dec->backend = NVPRORES_BACKEND_CUDA;
        } else if (backend == NVPRORES_BACKEND_CUDA) {
            set_err(err, ce ? ce : NVPRORES_ERR_NO_DEVICE);
            return nullptr;
        }
    } else if (backend != NVPRORES_BACKEND_CPU) {
        set_err(err, NVPRORES_ERR_INVALID_PARAMETER);
        return nullptr;
    }
    if (!dec->impl) {
        dec->impl = create_cpu_decoder(threads);
        dec->backend = NVPRORES_BACKEND_CPU;
    }
    set_err(err, NVPRORES_OK);
    return dec.release();
}

void nvprores_decoder_destroy(NvProResDecoder* dec) { delete dec; }
int nvprores_decoder_backend(const NvProResDecoder* dec) { return dec ? dec->backend : 0; }

int nvprores_decoder_set_precision(NvProResDecoder* dec, int bits)
{
    if (!dec || (bits != 0 && bits != 10 && bits != 12)) return NVPRORES_ERR_INVALID_PARAMETER;
    dec->precision = bits;
    return NVPRORES_OK;
}

// Parses the packet into dec->layout and checks the output against it.
static int decode_prepare(NvProResDecoder* dec, const uint8_t* data, size_t size,
                          const NvProResImage* out, int* prec)
{
    if (!dec || !data || !image_ok(out)) return NVPRORES_ERR_INVALID_PARAMETER;
    int e = parse_frame(data, size, &dec->layout);
    if (e) return e;
    const DecLayout& lay = dec->layout;
    if (out->width != lay.width || out->height != lay.height) return NVPRORES_ERR_INVALID_PARAMETER;
    FormatInfo fi = format_info(out->format);
    if ((fi.chroma_444 == 1) != (lay.chroma_444 != 0)) return NVPRORES_ERR_UNSUPPORTED_FORMAT;
    *prec = dec->precision ? dec->precision : (lay.chroma_444 ? 12 : 10);
    if (out->memory == NVPRORES_MEMORY_DEVICE && dec->backend != NVPRORES_BACKEND_CUDA)
        return NVPRORES_ERR_NOT_IMPLEMENTED;
    return NVPRORES_OK;
}

int nvprores_decode(NvProResDecoder* dec, const uint8_t* data, size_t size, const NvProResImage* out)
{
    if (dec && !dec->opaque.empty()) return NVPRORES_ERR_INVALID_PARAMETER;
    int prec = 0;
    int e = decode_prepare(dec, data, size, out, &prec);
    if (e) return e;
    return dec->impl->decode(data, size, dec->layout, prec, to_desc(out),
                             out->memory == NVPRORES_MEMORY_DEVICE);
}

int nvprores_decoder_set_queue_depth(NvProResDecoder* dec, int depth)
{
    if (!dec || depth < 1 || depth > kMaxQueueDepth || !dec->opaque.empty())
        return NVPRORES_ERR_INVALID_PARAMETER;
    dec->queue_depth = depth;
    return NVPRORES_OK;
}

int nvprores_decode_submit(NvProResDecoder* dec, const uint8_t* data, size_t size,
                           const NvProResImage* out, void* opaque)
{
    if (dec && (int)dec->opaque.size() >= dec->queue_depth) return NVPRORES_ERR_AGAIN;
    int prec = 0;
    int e = decode_prepare(dec, data, size, out, &prec);
    if (e) return e;
    const bool dev = out->memory == NVPRORES_MEMORY_DEVICE;
    try {
        dec->opaque.push_back(opaque);   // reserve first: no throw after submit
        if (dec->impl->supports_async()) {
            e = dec->impl->submit(data, size, dec->layout, prec, to_desc(out), dev, dec->queue_depth);
        } else {
            dec->done.push_back(0);
            dec->done.back() = dec->impl->decode(data, size, dec->layout, prec, to_desc(out), dev);
            e = NVPRORES_OK;
        }
    } catch (const std::bad_alloc&) {
        e = NVPRORES_ERR_OUT_OF_MEMORY;
    }
    if (e) dec->opaque.pop_back();
    return e;
}

int nvprores_decode_retrieve(NvProResDecoder* dec, int wait, void** opaque)
{
    if (opaque) *opaque = nullptr;
    if (!dec || dec->opaque.empty()) return NVPRORES_ERR_INVALID_PARAMETER;
    int e;
    if (dec->impl->supports_async()) {
        e = dec->impl->retrieve(wait != 0);
        if (e == NVPRORES_ERR_AGAIN) return e;
    } else {
        e = dec->done.front();
        dec->done.pop_front();
    }
    if (opaque) *opaque = dec->opaque.front();
    dec->opaque.pop_front();
    return e;
}

int nvprores_decode_pending(const NvProResDecoder* dec)
{
    return dec ? (int)dec->opaque.size() : 0;
}

} // extern "C"
