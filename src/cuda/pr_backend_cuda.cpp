// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CUDA backend: device buffers, host<->device staging and kernel sequencing.
 * Compiled by the host compiler; kernels live in pr_kernels.cu.
 */
#include "pr_backend.h"
#include "pr_cuda.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace nvpr {

namespace {

#define CK(x)                                                                                 \
    do {                                                                                      \
        if ((x) != cudaSuccess) {                                                             \
            cudaGetLastError();                                                               \
            return NVPRORES_ERR_CUDA;                                                         \
        }                                                                                     \
    } while (0)

// Grow-only device allocation.
class DevBuf {
public:
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { release(); }
    bool ensure(size_t bytes, bool zero = false)
    {
        if (bytes <= size_ && ptr_) return true;
        release();
        if (bytes == 0) bytes = 1;
        if (cudaMalloc(&ptr_, bytes) != cudaSuccess) {
            cudaGetLastError();
            ptr_ = nullptr;
            return false;
        }
        size_ = bytes;
        if (zero && cudaMemset(ptr_, 0, bytes) != cudaSuccess) return false;
        return true;
    }
    void release()
    {
        if (ptr_) cudaFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }
    template <class T> T* as() const { return static_cast<T*>(ptr_); }
    size_t size() const { return size_; }

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
};

// Bytes each memory plane of `format` occupies per row (no padding).
int plane_row_bytes(int format, int width, int plane)
{
    FormatInfo fi = format_info(format);
    int cw = fi.chroma_444 == 1 ? width : (width + 1) / 2;
    switch (format) {
    case NVPRORES_FMT_P210:
    case NVPRORES_FMT_P216: return plane == 0 ? width * 2 : cw * 4;
    case NVPRORES_FMT_UYVY: return cw * 4;
    case NVPRORES_FMT_V210: return (width + 5) / 6 * 16;
    default: return (plane == 1 || plane == 2) ? cw * 2 : width * 2;
    }
}

// A device copy of a caller image, used when the caller's image is in host
// memory.
class StagingImage {
public:
    bool ensure(int format, int width, int height)
    {
        FormatInfo fi = format_info(format);
        size_t total = 0;
        for (int i = 0; i < fi.planes; i++) {
            pitch_[i] = (plane_row_bytes(format, width, i) + 255) & ~255;
            total += (size_t)pitch_[i] * height;
        }
        if (!buf_.ensure(total)) return false;
        desc_.format = format;
        desc_.width = width;
        desc_.height = height;
        uint8_t* p = buf_.as<uint8_t>();
        for (int i = 0; i < 4; i++) {
            desc_.data[i] = i < fi.planes ? p : nullptr;
            desc_.linesize[i] = i < fi.planes ? pitch_[i] : 0;
            if (i < fi.planes) p += (size_t)pitch_[i] * height;
        }
        planes_ = fi.planes;
        return true;
    }
    int upload(const ImageDesc& src, cudaStream_t s) const
    {
        for (int i = 0; i < planes_; i++)
            CK(cudaMemcpy2DAsync(desc_.data[i], (size_t)desc_.linesize[i], src.data[i],
                                 (size_t)src.linesize[i],
                                 (size_t)plane_row_bytes(src.format, src.width, i),
                                 (size_t)src.height, cudaMemcpyHostToDevice, s));
        return NVPRORES_OK;
    }
    int download(const ImageDesc& dst, cudaStream_t s) const
    {
        for (int i = 0; i < planes_; i++)
            CK(cudaMemcpy2DAsync(dst.data[i], (size_t)dst.linesize[i], desc_.data[i],
                                 (size_t)desc_.linesize[i],
                                 (size_t)plane_row_bytes(dst.format, dst.width, i),
                                 (size_t)dst.height, cudaMemcpyDeviceToHost, s));
        return NVPRORES_OK;
    }
    const ImageDesc& desc() const { return desc_; }

private:
    DevBuf buf_;
    ImageDesc desc_ {};
    int pitch_[4] = { 0, 0, 0, 0 };
    int planes_ = 0;
};

class Stream {
public:
    int create()
    {
        CK(cudaStreamCreate(&s_));
        return NVPRORES_OK;
    }
    ~Stream()
    {
        if (s_) cudaStreamDestroy(s_);
    }
    cudaStream_t get() const { return s_; }

private:
    cudaStream_t s_ = nullptr;
};

// ------------------------------------------------------------- encoder

class CudaEncoder final : public EncoderBackend {
public:
    CudaEncoder(const EncoderConfig& cfg, int device) : cfg_(cfg), device_(device) {}

    int init()
    {
        CK(cudaSetDevice(device_));
        int e = stream_.create();
        if (e) return e;
        const EncGeom& g = cfg_.g;
        const size_t ns = (size_t)g.total_slices;
        const int cw = g.chroma_factor == 3 ? g.width : (g.width + 1) / 2;
        const int widths[4] = { g.width, cw, cw, g.width };
        const size_t rows = (size_t)gpu::layout_rows(g);

        std::vector<SliceGeom> slices = build_slices(g);
        uint8_t tables[gpu::TAB_BYTES];
        std::memcpy(tables + gpu::TAB_SCAN, cfg_.scan, 64);
        std::memcpy(tables + gpu::TAB_LUMA, cfg_.luma_mat, 64);
        std::memcpy(tables + gpu::TAB_CHROMA, cfg_.chroma_mat, 64);

        bool ok = tables_.ensure(sizeof(tables)) && slices_.ensure(ns * sizeof(SliceGeom)) &&
                  est_.ensure(ns * sizeof(SliceEst), true) && alpha_est_.ensure(ns * sizeof(int)) &&
                  nodes_.ensure((size_t)g.ppf * g.mb_height * (g.slices_width + 1) * TRELLIS_WIDTH *
                                sizeof(TrellisNode)) &&
                  slot_.ensure(ns * sizeof(int)) && quant_.ensure(ns * sizeof(int)) &&
                  size_.ensure(ns * sizeof(uint32_t)) &&
                  row_size_.ensure(rows * sizeof(uint32_t)) &&
                  row_start_.ensure(rows * sizeof(uint32_t)) &&
                  header_.ensure(sizeof(cfg_.frame_header)) && result_.ensure(4 * sizeof(uint32_t)) &&
                  // grown on demand: the layout pass knows the exact size
                  packet_.ensure(std::min(max_frame_size(g), (size_t)4 << 20));
        for (int p = 0; ok && p < 3; p++)
            ok = coeff_[p].ensure(ns * g.max_blocks[p] * 64 * sizeof(int16_t), true);
        for (int p = 0; ok && p < 4; p++) {
            if (p == 3 && !g.alpha_bits) break;
            ok = planes_[p].ensure((size_t)gpu::plane_stride(widths[p]) * g.height *
                                   sizeof(uint16_t), true);
        }
        if (!ok) return NVPRORES_ERR_OUT_OF_MEMORY;
        CK(cudaMemcpy(tables_.as<void>(), tables, sizeof(tables), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(slices_.as<void>(), slices.data(), ns * sizeof(SliceGeom),
                      cudaMemcpyHostToDevice));
        CK(cudaMemcpy(header_.as<void>(), cfg_.frame_header, sizeof(cfg_.frame_header),
                      cudaMemcpyHostToDevice));

        gpu::EncParams& P = params_;
        std::memset(&P, 0, sizeof(P));
        P.g = g;
        P.tables = tables_.as<uint8_t>();
        P.slices = slices_.as<SliceGeom>();
        for (int p = 0; p < 4; p++) {
            P.planes.p[p] = planes_[p].as<uint16_t>();
            P.planes.stride[p] = gpu::plane_stride(widths[p]);
        }
        P.planes.cw = cw;
        for (int p = 0; p < 3; p++) P.coeff[p] = coeff_[p].as<int16_t>();
        P.est = est_.as<SliceEst>();
        P.alpha_est = alpha_est_.as<int>();
        P.nodes = nodes_.as<TrellisNode>();
        P.slot = slot_.as<int>();
        P.quant = quant_.as<int>();
        P.size = size_.as<uint32_t>();
        P.row_size = row_size_.as<uint32_t>();
        P.row_start = row_start_.as<uint32_t>();
        P.frame_header = header_.as<uint8_t>();
        P.frame_header_len = cfg_.frame_header_len;
        P.result = result_.as<uint32_t>();
        return NVPRORES_OK;
    }

    int encode(const ImageDesc& img, bool img_device, uint8_t* dst, size_t capacity,
               bool dst_device, size_t* bytes) override
    {
        CK(cudaSetDevice(device_));
        cudaStream_t s = stream_.get();
        const EncGeom& g = cfg_.g;
        gpu::EncParams P = params_;

        ImageDesc src = img;
        if (!img_device) {
            if (!staging_.ensure(img.format, img.width, img.height)) return NVPRORES_ERR_OUT_OF_MEMORY;
            int e = staging_.upload(img, s);
            if (e) return e;
            src = staging_.desc();
        }
        gpu::launch_unpack(src, P.planes, g.height, s);
        gpu::launch_fdct(P, s);
        if (g.force_quant) {
            gpu::launch_force_sizes(P, s);
        } else {
            gpu::launch_estimate(P, s);
            gpu::launch_trellis(P, s);
        }

        if (dst_device) {
            P.dst = dst;
            P.capacity = capacity;
        } else {
            P.dst = packet_.as<uint8_t>();
            P.capacity = packet_.size();
        }
        CK(cudaMemsetAsync(P.result, 0, 4 * sizeof(uint32_t), s));
        gpu::launch_slice_sizes(P, s);
        uint32_t res[3];
        for (int attempt = 0; attempt < 2; attempt++) {
            gpu::launch_layout(P, s);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(res, P.result, sizeof(res), cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            if (res[1]) return (int)res[1];
            if (res[0] > capacity) {
                *bytes = res[0];
                return NVPRORES_ERR_BUFFER_TOO_SMALL;
            }
            if (res[0] <= P.capacity) break;
            // Larger than the staging bound but the caller has room.
            if (!packet_.ensure(res[0])) return NVPRORES_ERR_OUT_OF_MEMORY;
            P.dst = packet_.as<uint8_t>();
            P.capacity = packet_.size();
        }
        gpu::launch_encode(P, s);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(res, P.result, sizeof(res), cudaMemcpyDeviceToHost, s));
        if (!dst_device) CK(cudaMemcpyAsync(dst, P.dst, res[0], cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        *bytes = res[0];
        return res[2] ? NVPRORES_ERR_INVALID_DATA : NVPRORES_OK;
    }

private:
    EncoderConfig cfg_;
    int device_;
    Stream stream_;
    gpu::EncParams params_;
    DevBuf tables_, slices_, est_, alpha_est_, nodes_, slot_, quant_, size_, row_size_, row_start_,
        header_, result_, packet_;
    DevBuf coeff_[3], planes_[4];
    StagingImage staging_;
};

// ------------------------------------------------------------- decoder

class CudaDecoder final : public DecoderBackend {
public:
    explicit CudaDecoder(int device) : device_(device) {}

    int init()
    {
        CK(cudaSetDevice(device_));
        int e = stream_.create();
        if (e) return e;
        if (!tables_.ensure(gpu::TAB_BYTES) || !errors_.ensure(sizeof(int)))
            return NVPRORES_ERR_OUT_OF_MEMORY;
        return NVPRORES_OK;
    }

    int decode(const uint8_t* pkt, size_t size, const DecLayout& lay, int prec,
               const ImageDesc& out, bool out_device) override
    {
        CK(cudaSetDevice(device_));
        cudaStream_t s = stream_.get();
        const int w = lay.width, h = lay.height;
        const int cw = lay.chroma_444 ? w : (w + 1) / 2;
        const bool alpha = lay.alpha_info != 0;
        const int widths[4] = { w, cw, cw, w };
        const size_t ns = lay.slices.size();
        // Coefficient slots per slice hold the largest slice of the frame
        // (macroblocks per slice are powers of two up to 8).
        int max_mbs = 1;
        for (const DecSlice& sl : lay.slices) max_mbs = std::max<int>(max_mbs, sl.mbs);
        int coeff_shift[3];
        for (int p = 0; p < 3; p++)
            coeff_shift[p] = pr_log2((uint32_t)(max_mbs * ((p == 0 || lay.chroma_444) ? 4 : 2)));

        // Planes keep their contents between frames of the same geometry, as
        // the CPU decoder's do (visible only for damaged slices).
        for (int p = 0; p < 4; p++) {
            size_t n = (p == 3 && !alpha) ? 0
                                          : (size_t)gpu::plane_stride(widths[p]) * h * sizeof(uint16_t);
            if (n != plane_bytes_[p]) {
                planes_[p].release();
                if (n && !planes_[p].ensure(n, true)) return NVPRORES_ERR_OUT_OF_MEMORY;
                plane_bytes_[p] = n;
            }
        }
        bool ok = packet_.ensure(size) && slices_.ensure(ns * sizeof(DecSlice)) &&
                  qscale_.ensure(ns * sizeof(int)) && status_.ensure(ns * 3);
        for (int p = 0; ok && p < 3; p++)
            ok = coeff_[p].ensure(ns * MAX_SLICE_BLOCKS * 64 * sizeof(int16_t));
        if (!ok) return NVPRORES_ERR_OUT_OF_MEMORY;

        uint8_t tables[gpu::TAB_BYTES];
        std::memcpy(tables + gpu::TAB_SCAN, lay.scan, 64);
        std::memcpy(tables + gpu::TAB_LUMA, lay.qmat_luma, 64);
        std::memcpy(tables + gpu::TAB_CHROMA, lay.qmat_chroma, 64);
        CK(cudaMemcpyAsync(packet_.as<void>(), pkt, size, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(slices_.as<void>(), lay.slices.data(), ns * sizeof(DecSlice),
                           cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(tables_.as<void>(), tables, sizeof(tables), cudaMemcpyHostToDevice, s));
        CK(cudaMemsetAsync(errors_.as<void>(), 0, sizeof(int), s));
        // The entropy decoder only writes non-zero coefficients.
        for (int p = 0; p < 3; p++)
            CK(cudaMemsetAsync(coeff_[p].as<void>(), 0,
                               (ns << coeff_shift[p]) * 64 * sizeof(int16_t), s));

        gpu::DecParams P;
        std::memset(&P, 0, sizeof(P));
        P.packet = packet_.as<uint8_t>();
        P.slices = slices_.as<DecSlice>();
        P.num_slices = (int)ns;
        P.tables = tables_.as<uint8_t>();
        P.width = w;
        P.height = h;
        P.chroma_444 = lay.chroma_444;
        P.interlaced = lay.frame_type != 0;
        P.tff = lay.frame_type == 1;
        P.alpha_info = lay.alpha_info;
        P.precision = prec;
        for (int p = 0; p < 4; p++) {
            P.planes.p[p] = planes_[p].as<uint16_t>();
            P.planes.stride[p] = gpu::plane_stride(widths[p]);
        }
        P.planes.cw = cw;
        for (int p = 0; p < 3; p++) {
            P.coeff[p] = coeff_[p].as<int16_t>();
            P.coeff_shift[p] = coeff_shift[p];
        }
        P.qscale = qscale_.as<int>();
        P.status = status_.as<uint8_t>();
        P.errors = errors_.as<int>();

        if (ns) {
            gpu::launch_decode_entropy(P, s);
            gpu::launch_decode_idct(P, s);
            if (alpha) gpu::launch_decode_alpha(P, s);
        }
        if (out_device) {
            gpu::launch_pack(P.planes, prec, alpha, out, s);
        } else {
            if (!staging_.ensure(out.format, out.width, out.height)) return NVPRORES_ERR_OUT_OF_MEMORY;
            gpu::launch_pack(P.planes, prec, alpha, staging_.desc(), s);
            int e = staging_.download(out, s);
            if (e) return e;
        }
        CK(cudaGetLastError());
        int errors = 0;
        CK(cudaMemcpyAsync(&errors, P.errors, sizeof(int), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        return errors ? NVPRORES_ERR_SLICE_ERRORS : NVPRORES_OK;
    }

private:
    int device_;
    Stream stream_;
    DevBuf tables_, errors_, packet_, slices_, qscale_, status_;
    DevBuf coeff_[3], planes_[4];
    size_t plane_bytes_[4] = { 0, 0, 0, 0 };
    StagingImage staging_;
};

bool select_device(int device, int* err)
{
    int n = cuda_device_count();
    if (n <= 0 || device < 0 || device >= n) {
        if (err) *err = NVPRORES_ERR_NO_DEVICE;
        return false;
    }
    return true;
}

} // namespace

std::unique_ptr<EncoderBackend> create_cuda_encoder(const EncoderConfig& cfg, int device, int* err)
{
    if (!select_device(device, err)) return nullptr;
    std::unique_ptr<CudaEncoder> enc(new CudaEncoder(cfg, device));
    int e = enc->init();
    if (err) *err = e;
    if (e) return nullptr;
    return std::unique_ptr<EncoderBackend>(enc.release());
}

std::unique_ptr<DecoderBackend> create_cuda_decoder(int device, int* err)
{
    if (!select_device(device, err)) return nullptr;
    std::unique_ptr<CudaDecoder> dec(new CudaDecoder(device));
    int e = dec->init();
    if (err) *err = e;
    if (e) return nullptr;
    return std::unique_ptr<DecoderBackend>(dec.release());
}

int cuda_device_count()
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}

int cuda_alloc(int device, size_t bytes, void** ptr)
{
    *ptr = nullptr;
    int err = 0;
    if (!select_device(device, &err)) return err;
    if (cudaSetDevice(device) != cudaSuccess || cudaMalloc(ptr, bytes) != cudaSuccess) {
        cudaGetLastError();
        *ptr = nullptr;
        return NVPRORES_ERR_CUDA;
    }
    return NVPRORES_OK;
}

void cuda_free(void* ptr)
{
    if (ptr) cudaFree(ptr);
}

int cuda_copy(void* dst, const void* src, size_t bytes, int to_device)
{
    CK(cudaMemcpy(dst, src, bytes, to_device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost));
    return NVPRORES_OK;
}

} // namespace nvpr
