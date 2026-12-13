// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CUDA backend: device buffers, host<->device staging and kernel sequencing.
 * Compiled by the host compiler; kernels live in pr_kernels.cu.
 *
 * Per frame, the host waits for the GPU once (plus once more in the rare
 * case where the device packet buffer has to grow):
 *
 *   encode  [upload] unpack, or a plane copy for 10-bit planar images
 *           | graph: fdct .. rate control .. layout .. encode
 *           | copy-out of the frame (its size is read on the device) | sync
 *
 * The encoder keeps up to queue_depth frames in flight (submit/retrieve):
 * each frame slot has its own stream, graph and buffers, so the host copy
 * of one frame overlaps the GPU work of the others. The synchronous
 * encode() uses slot 0.
 *   decode  packet upload | graph: tables, clear, entropy, idct (per chunk;
 *           a large frame's chunks on two lanes), alpha [, pack] | [pack]
 *           | download (of the planes, for planar images at the decode
 *           precision) | sync
 *
 * The library's streams are non-blocking. Device images are waited for on
 * the GPU: work queued on the legacy default stream, or on the stream given
 * with nvprores_encoder_set_input_stream, before the encode call.
 *
 * Host images to encode and decoded host images are copied by the driver,
 * which stages pageable memory itself (faster than our own staging was).
 * Packets to decode that are not page-locked go through a page-locked
 * staging buffer, copied in chunks so the CPU copy of one chunk overlaps
 * the DMA of the previous one. Page-locked caller buffers
 * (nvprores_host_alloc, cudaHostAlloc, cudaHostRegister) are transferred
 * directly.
 *
 * The fixed part of each frame is recorded once as a CUDA graph and
 * replayed; any change of parameters or buffers records it again. Set
 * NVPRORES_CUDA_GRAPHS=0 to launch the kernels directly instead.
 */
#include "pr_backend.h"
#include "pr_cuda.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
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

#define TRY(x)                                                                                \
    do {                                                                                      \
        int e_ = (x);                                                                         \
        if (e_) return e_;                                                                    \
    } while (0)

// Grow-only device allocation.
class DevBuf {
public:
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { release(); }
    bool ensure(size_t bytes)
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
        return true;
    }
    // As ensure(); a new allocation is cleared on stream s, ahead of the
    // work queued there next. (A plain cudaMemset goes to the legacy default
    // stream, which the library's non-blocking streams do not wait for: it
    // could clear the buffer after a frame had already written it.)
    bool ensure_zeroed(size_t bytes, cudaStream_t s)
    {
        if (bytes <= size_ && ptr_) return true;
        if (!ensure(bytes)) return false;
        if (cudaMemsetAsync(ptr_, 0, size_, s) != cudaSuccess) {
            cudaGetLastError();
            release();
            return false;
        }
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

// Grow-only page-locked host allocation, mapped into the device address
// space (dev()).
class PinnedBuf {
public:
    PinnedBuf() = default;
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    ~PinnedBuf() { release(); }
    bool ensure(size_t bytes)
    {
        if (bytes <= size_ && ptr_) return true;
        release();
        if (bytes == 0) bytes = 1;
        if (cudaHostAlloc(&ptr_, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            cudaGetLastError();
            ptr_ = nullptr;
            return false;
        }
        if (cudaHostGetDevicePointer(&dev_, ptr_, 0) != cudaSuccess) {
            cudaGetLastError();
            release();
            return false;
        }
        size_ = bytes;
        return true;
    }
    void release()
    {
        if (ptr_) cudaFreeHost(ptr_);
        ptr_ = dev_ = nullptr;
        size_ = 0;
    }
    template <class T> T* as() const { return static_cast<T*>(ptr_); }
    template <class T> T* dev() const { return static_cast<T*>(dev_); }
    size_t size() const { return size_; }

private:
    void* ptr_ = nullptr;
    void* dev_ = nullptr;
    size_t size_ = 0;
};

// Page-locked packet buffers that may outlive the encoder. A slot codes
// into one; nvprores_encode_retrieve_buffer hands it to the caller, whose
// release returns it here for a later frame. Shared by the encoder and the
// buffers it handed out; release may come from any thread.
class PacketPool {
public:
    explicit PacketPool(size_t keep) : keep_(keep) { free_.reserve(keep); }
    // A buffer to ensure() to size; null when out of memory.
    std::unique_ptr<PinnedBuf> take()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!free_.empty()) {
                std::unique_ptr<PinnedBuf> b = std::move(free_.back());
                free_.pop_back();
                return b;
            }
        }
        return std::unique_ptr<PinnedBuf>(new (std::nothrow) PinnedBuf);
    }
    void put(std::unique_ptr<PinnedBuf> b)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (free_.size() < keep_) {
                free_.push_back(std::move(b));   // no allocation: reserved
                return;
            }
        }
        // more than are kept: b is freed here, outside the lock
    }

private:
    std::mutex m_;
    std::vector<std::unique_ptr<PinnedBuf>> free_;
    const size_t keep_;
};

struct PooledPacket final : NvProResPacketBuffer {
    std::shared_ptr<PacketPool> pool;
    std::unique_ptr<PinnedBuf> buf;
    ~PooledPacket() override
    {
        if (buf) pool->put(std::move(buf));
    }
};

// Device address of page-locked host memory, or null for pageable memory.
void* pinned_device_ptr(const void* p)
{
    if (!p) return nullptr;
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();   // older runtimes report pageable memory as an error
        return nullptr;
    }
    if (a.type != cudaMemoryTypeHost) return nullptr;
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, const_cast<void*>(p), 0) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return d;
}

bool graphs_enabled()
{
    const char* e = std::getenv("NVPRORES_CUDA_GRAPHS");
    return !(e && e[0] == '0');
}

// Bytes of trivially copyable values, as a graph key.
class Key {
public:
    template <class T> Key& add(const T& v)
    {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        bytes_.insert(bytes_.end(), p, p + sizeof(T));
        return *this;
    }
    bool operator!=(const Key& o) const { return bytes_ != o.bytes_; }
    void clear() { bytes_.clear(); }

private:
    std::vector<uint8_t> bytes_;
};

// One recorded CUDA graph, re-recorded when its key changes.
class GraphCache {
public:
    GraphCache() : enabled_(graphs_enabled()) {}
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;
    ~GraphCache() { reset(); }
    void reset()
    {
        if (exec_) cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
        key_.clear();
    }
    // record() issues the work on s and returns an NVPRORES error code.
    template <class F> int run(cudaStream_t s, const Key& key, F&& record)
    {
        if (!enabled_) {
            TRY(record());
            CK(cudaGetLastError());
            return NVPRORES_OK;
        }
        if (!exec_ || key != key_) {
            reset();
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            int e = record();
            cudaGraph_t g = nullptr;
            cudaError_t ce = cudaStreamEndCapture(s, &g);
            if (e || ce != cudaSuccess || !g) {
                if (g) cudaGraphDestroy(g);
                cudaGetLastError();
                return e ? e : NVPRORES_ERR_CUDA;
            }
            cudaError_t ie = cudaGraphInstantiateWithFlags(&exec_, g, 0);
            cudaGraphDestroy(g);
            if (ie != cudaSuccess) {
                cudaGetLastError();
                exec_ = nullptr;
                return NVPRORES_ERR_CUDA;
            }
            key_ = key;
        }
        CK(cudaGraphLaunch(exec_, s));
        return NVPRORES_OK;
    }

private:
    bool enabled_;
    cudaGraphExec_t exec_ = nullptr;
    Key key_;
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

// Whether every plane of a host image is page-locked.
bool image_pinned(const ImageDesc& img)
{
    const int planes = format_info(img.format).planes;
    for (int i = 0; i < planes; i++)
        if (!pinned_device_ptr(img.data[i])) return false;
    return true;
}

// 10-bit planar images (and 12-bit ones decoded at 12 bits) hold exactly
// the samples of the codec's internal planes: unpack_unit and pack_unit
// only copy them. Such images go between the caller and the planes by
// cudaMemcpy2DAsync, without a staging image or a conversion kernel (at
// 2160p 4:2:2 that is 33 MB less to stage and 66 MB less device traffic
// per frame). NVPRORES_CUDA_DIRECT=0 converts them like other formats.
bool direct_enabled()
{
    const char* e = std::getenv("NVPRORES_CUDA_DIRECT");
    return !(e && e[0] == '0');
}

// Copies the first n planes between img and pl (to_planes: img -> pl).
int copy_planes(const Planes16& pl, const ImageDesc& img, int n, bool to_planes,
                cudaMemcpyKind kind, cudaStream_t s)
{
    for (int i = 0; i < n; i++) {
        const size_t row = (size_t)plane_row_bytes(img.format, img.width, i);
        const size_t pitch = (size_t)pl.stride[i] * sizeof(uint16_t);
        if (to_planes)
            CK(cudaMemcpy2DAsync(pl.p[i], pitch, img.data[i], (size_t)img.linesize[i], row,
                                 (size_t)img.height, kind, s));
        else
            CK(cudaMemcpy2DAsync(img.data[i], (size_t)img.linesize[i], pl.p[i], pitch, row,
                                 (size_t)img.height, kind, s));
    }
    return NVPRORES_OK;
}

// Packets are copied in this many chunks so the CPU copy into page-locked
// memory overlaps the DMA of the previous chunk.
constexpr int kBands = 4;

// Host -> device through page-locked staging, in chunks.
int upload_bytes(void* dev, const void* host, size_t n, PinnedBuf& stage, cudaStream_t s)
{
    if (!n) return NVPRORES_OK;
    if (pinned_device_ptr(host)) {
        CK(cudaMemcpyAsync(dev, host, n, cudaMemcpyHostToDevice, s));
        return NVPRORES_OK;
    }
    if (!stage.ensure(n)) {   // no page-locked memory: a pageable copy still works
        CK(cudaMemcpyAsync(dev, host, n, cudaMemcpyHostToDevice, s));
        return NVPRORES_OK;
    }
    const size_t chunk = (n + kBands - 1) / kBands;
    for (size_t off = 0; off < n; off += chunk) {
        size_t len = std::min(chunk, n - off);
        std::memcpy(stage.as<uint8_t>() + off, (const uint8_t*)host + off, len);
        CK(cudaMemcpyAsync((uint8_t*)dev + off, stage.as<uint8_t>() + off, len,
                           cudaMemcpyHostToDevice, s));
    }
    return NVPRORES_OK;
}

class Stream {
public:
    int create()
    {
        // Non-blocking: the legacy default stream does not wait for it. With
        // a blocking stream, another thread's work on the legacy stream
        // (FFmpeg's CUDA uploads) fails while a graph is being recorded here
        // (CUDA_ERROR_STREAM_CAPTURE_IMPLICIT). Device input waits for the
        // legacy stream explicitly instead (CudaEncoder::start).
        CK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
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

// A device copy of a caller image, used when the caller's image is in host
// memory, with a page-locked host mirror of the same layout for pageable
// caller images.
class StagingImage {
public:
    bool ensure(int format, int width, int height)
    {
        FormatInfo fi = format_info(format);
        size_t total = 0;
        for (int i = 0; i < fi.planes; i++) {
            pitch_[i] = (plane_row_bytes(format, width, i) + 255) & ~255;
            offset_[i] = total;
            total += (size_t)pitch_[i] * height;
        }
        if (!buf_.ensure(total)) return false;
        total_ = total;
        desc_.format = format;
        desc_.width = width;
        desc_.height = height;
        uint8_t* p = buf_.as<uint8_t>();
        for (int i = 0; i < 4; i++) {
            desc_.data[i] = i < fi.planes ? p + offset_[i] : nullptr;
            desc_.linesize[i] = i < fi.planes ? pitch_[i] : 0;
        }
        planes_ = fi.planes;
        return true;
    }

    // Pageable images go to the driver as they are: its own staged copy
    // beat ours (page-locked staging, copied in bands by a thread pool) by
    // 25-45% through FFmpeg and 5-30% in the library (RTX 4000 Ada,
    // 4 vCPUs), with less memory traffic competing with the caller.
    int upload(const ImageDesc& src, cudaStream_t s)
    {
        for (int i = 0; i < planes_; i++)
            CK(cudaMemcpy2DAsync(desc_.data[i], (size_t)desc_.linesize[i], src.data[i],
                                 (size_t)src.linesize[i],
                                 (size_t)plane_row_bytes(src.format, src.width, i),
                                 (size_t)src.height, cudaMemcpyHostToDevice, s));
        return NVPRORES_OK;
    }

    // Queues the download. When it returns, dst is complete if dst is
    // pageable; for page-locked dst the caller synchronises the stream.
    // Copies the staging image to dst on s. A pageable dst is staged by
    // the driver, and the call returns when the copy is done: that beat the
    // library's own page-locked staging (DMA in bands, then a CPU copy) by
    // 10-170% (RTX 4000 Ada, 4 vCPUs).
    int download(const ImageDesc& dst, cudaStream_t s)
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
    size_t offset_[4] = { 0, 0, 0, 0 };
    size_t total_ = 0;
    int planes_ = 0;
};

// ------------------------------------------------------------- encoder

// Starting size of the device packet buffer. NVPRORES_CUDA_PACKET_BYTES
// overrides it (the tests use a tiny value to exercise regrowth).
size_t initial_packet_bytes(const EncGeom& g)
{
    if (const char* e = std::getenv("NVPRORES_CUDA_PACKET_BYTES")) {
        unsigned long long v = std::strtoull(e, nullptr, 10);
        if (v) return (size_t)v;
    }
    return std::min(max_frame_size(g), (size_t)4 << 20);
}

class CudaEncoder final : public EncoderBackend {
public:
    CudaEncoder(const EncoderConfig& cfg, int device, int depth)
        : cfg_(cfg), device_(device), depth_(depth)
    {
        slots_.resize(depth);
    }

    ~CudaEncoder() override
    {
        // queued frames may still be running: let them finish before the
        // buffers go
        cudaSetDevice(device_);
        for (auto& S : slots_)
            if (S) cudaStreamSynchronize(S->stream.get());
        cudaGetLastError();
    }

    int init()
    {
        CK(cudaSetDevice(device_));
        try {
            // enough for every slot and as many packets again held by the
            // caller; more are allocated and freed as needed
            packets_ = std::make_shared<PacketPool>(2 * (size_t)depth_ + 2);
        } catch (const std::bad_alloc&) {
            return NVPRORES_ERR_OUT_OF_MEMORY;
        }
        const EncGeom& g = cfg_.g;
        const size_t ns = (size_t)g.total_slices;
        std::vector<SliceGeom> slices = build_slices(g);
        uint8_t tables[gpu::TAB_BYTES];
        std::memcpy(tables + gpu::TAB_SCAN, cfg_.scan, 64);
        std::memcpy(tables + gpu::TAB_LUMA, cfg_.luma_mat, 64);
        std::memcpy(tables + gpu::TAB_CHROMA, cfg_.chroma_mat, 64);
        if (!tables_.ensure(sizeof(tables)) || !slices_.ensure(ns * sizeof(SliceGeom)) ||
            !header_.ensure(sizeof(cfg_.frame_header)))
            return NVPRORES_ERR_OUT_OF_MEMORY;
        CK(cudaMemcpy(tables_.as<void>(), tables, sizeof(tables), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(slices_.as<void>(), slices.data(), ns * sizeof(SliceGeom),
                      cudaMemcpyHostToDevice));
        CK(cudaMemcpy(header_.as<void>(), cfg_.frame_header, sizeof(cfg_.frame_header),
                      cudaMemcpyHostToDevice));
        CK(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, device_));
        CK(cudaDeviceGetAttribute(&sm_threads_, cudaDevAttrMaxThreadsPerMultiProcessor, device_));
        est_work_blocks_ = gpu::est_work_blocks_per_sm();
        // Slot 0 now, so running out of memory shows at create time; the
        // others when a frame first needs them.
        return slot(0) ? NVPRORES_OK : last_slot_error_;
    }

    int encode(const ImageDesc& img, bool img_device, uint8_t* dst, size_t capacity,
               bool dst_device, size_t* bytes) override
    {
        CK(cudaSetDevice(device_));
        Slot* S = slot(0);   // the API layer calls this only with nothing queued
        if (!S) return last_slot_error_;
        cudaStream_t s = S->stream.get();
        TRY(start(*S, img, img_device));
        if (!S->packet.ensure(packet_hint_)) return NVPRORES_ERR_OUT_OF_MEMORY;

        // Where the finished frame goes: the caller's device buffer, the
        // caller's page-locked host buffer, or our page-locked buffer.
        uint8_t* target = dst;
        bool via_stage = false;
        if (!dst_device) {
            target = static_cast<uint8_t*>(pinned_device_ptr(dst));
            via_stage = target == nullptr;
        }

        for (int attempt = 0;; attempt++) {
            uint64_t target_cap = capacity;
            if (via_stage) {
                if (!ensure_host_packet(*S)) return NVPRORES_ERR_OUT_OF_MEMORY;
                target = S->host_packet->dev<uint8_t>();
                target_cap = std::min<uint64_t>(capacity, host_cap(*S));
            }
            TRY(code(*S, target, target_cap));
            CK(cudaStreamSynchronize(s));
            const uint32_t* res = S->res_host.as<uint32_t>();
            if (res[1]) return (int)res[1];
            if (res[0] > capacity) {
                *bytes = res[0];
                return NVPRORES_ERR_BUFFER_TOO_SMALL;
            }
            if (res[0] > S->packet.size()) {
                // Larger than the device packet buffer: grow it and code the
                // frame again from the same transformed planes.
                if (attempt) return NVPRORES_ERR_CUDA;
                if (!S->packet.ensure(grow_hint(res[0]))) return NVPRORES_ERR_OUT_OF_MEMORY;
                continue;
            }
            if (via_stage) std::memcpy(dst, S->host_packet->as<uint8_t>(), res[0]);
            *bytes = res[0];
            return res[2] ? NVPRORES_ERR_INVALID_DATA : NVPRORES_OK;
        }
    }

    bool supports_async() const override { return true; }

    int set_input_stream(void* stream) override
    {
        input_stream_ = static_cast<cudaStream_t>(stream);
        return NVPRORES_OK;
    }

    int submit(const ImageDesc& img, bool img_device) override
    {
        if ((int)queue_.size() >= depth_) return NVPRORES_ERR_AGAIN;
        CK(cudaSetDevice(device_));
        const int i = next_;
        Slot* S = slot(i);
        if (!S) return last_slot_error_;
        TRY(start(*S, img, img_device));
        // A slot that has not yet seen a frame as large as another slot did
        // grows now, rather than coding the frame twice in retrieve.
        if (!S->packet.ensure(packet_hint_) || !ensure_host_packet(*S))
            return NVPRORES_ERR_OUT_OF_MEMORY;
        TRY(code(*S, S->host_packet->dev<uint8_t>(), host_cap(*S)));
        CK(cudaEventRecord(S->done, S->stream.get()));
        queue_.push_back(i);
        next_ = (i + 1) % depth_;
        return NVPRORES_OK;
    }

    int retrieve(bool wait, const uint8_t** data, size_t* bytes) override
    {
        int i = -1;
        int e = finish(wait, &i, bytes);
        if (i >= 0 && (!e || e == NVPRORES_ERR_INVALID_DATA))
            *data = slots_[i]->host_packet->as<uint8_t>();
        return e;
    }

    bool supports_packet_buffers() const override { return true; }

    int retrieve_buffer(bool wait, uint8_t** data, size_t* bytes,
                        NvProResPacketBuffer** buf) override
    {
        int i = -1;
        int e = finish(wait, &i, bytes);
        if (e) return e;
        Slot& S = *slots_[i];
        PooledPacket* p = new (std::nothrow) PooledPacket;
        if (!p) return NVPRORES_ERR_OUT_OF_MEMORY;   // the frame is consumed
        p->pool = packets_;
        p->buf = std::move(S.host_packet);   // the slot takes another at submit
        *data = p->buf->as<uint8_t>();
        *buf = p;
        return NVPRORES_OK;
    }

private:
    // Takes the oldest queued frame (retrieve's rules). *slot is its slot
    // once the frame is consumed; on NVPRORES_OK and NVPRORES_ERR_INVALID_DATA
    // its host packet holds *bytes bytes followed by zeroed padding.
    int finish(bool wait, int* slot, size_t* bytes)
    {
        if (queue_.empty()) return NVPRORES_ERR_INVALID_PARAMETER;
        CK(cudaSetDevice(device_));
        Slot& S = *slots_[queue_.front()];
        if (!wait) {
            cudaError_t q = cudaEventQuery(S.done);
            if (q == cudaErrorNotReady) {
                cudaGetLastError();
                return NVPRORES_ERR_AGAIN;
            }
        }
        *slot = queue_.front();
        queue_.pop_front();   // from here on the frame is consumed
        CK(cudaEventSynchronize(S.done));
        for (int attempt = 0;; attempt++) {
            const uint32_t* res = S.res_host.as<uint32_t>();
            if (res[1]) return (int)res[1];
            if (res[0] > S.packet.size() || res[0] > host_cap(S)) {
                // As in encode(): grow and code again from the planes, which
                // are still in this slot.
                if (attempt) return NVPRORES_ERR_CUDA;
                if (!S.packet.ensure(grow_hint(res[0])) || !ensure_host_packet(S))
                    return NVPRORES_ERR_OUT_OF_MEMORY;
                TRY(code(S, S.host_packet->dev<uint8_t>(), host_cap(S)));
                CK(cudaStreamSynchronize(S.stream.get()));
                continue;
            }
            std::memset(S.host_packet->as<uint8_t>() + res[0], 0, NVPRORES_PACKET_PADDING);
            *bytes = res[0];
            return res[2] ? NVPRORES_ERR_INVALID_DATA : NVPRORES_OK;
        }
    }

    // Everything one frame in flight needs.
    struct Slot {
        Stream stream;
        cudaEvent_t done = nullptr;   // recorded after the frame's last work
        cudaEvent_t input = nullptr;  // the input stream's work, waited on
        GraphCache core;
        gpu::EncParams params;
        DevBuf est, qest, work, work_count, qall, oq_acc, oq_fit, nzc, alpha_est, nodes, slot, quant, size, row_size,
            row_start, result, packet;
        DevBuf coeff[3], planes[4];
        PinnedBuf res_host;
        // From packets_; as large as packet plus NVPRORES_PACKET_PADDING.
        // Null after retrieve_buffer handed it over.
        std::unique_ptr<PinnedBuf> host_packet;
        StagingImage staging;
        ~Slot()
        {
            if (done) cudaEventDestroy(done);
            if (input) cudaEventDestroy(input);
        }
    };

    // Slot i, created on first use; null on failure (last_slot_error_).
    Slot* slot(int i)
    {
        if (slots_[i]) return slots_[i].get();
        std::unique_ptr<Slot> S(new (std::nothrow) Slot);
        last_slot_error_ = S ? init_slot(*S) : NVPRORES_ERR_OUT_OF_MEMORY;
        if (last_slot_error_) return nullptr;
        slots_[i] = std::move(S);
        return slots_[i].get();
    }

    int init_slot(Slot& S)
    {
        TRY(S.stream.create());
        CK(cudaEventCreateWithFlags(&S.done, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&S.input, cudaEventDisableTiming));
        const EncGeom& g = cfg_.g;
        const size_t ns = (size_t)g.total_slices;
        const int cw = g.chroma_factor == 3 ? g.width : (g.width + 1) / 2;
        const int widths[4] = { g.width, cw, cw, g.width };
        const size_t rows = (size_t)gpu::layout_rows(g);

        cudaStream_t s = S.stream.get();
        bool ok = S.est.ensure_zeroed(ns * sizeof(SliceEst), s) &&
                  S.qest.ensure(ns * 3 * gpu::QEST_SLOTS * 2 * sizeof(int)) &&
                  S.work.ensure(ns * (gpu::QEST_SLOTS + gpu::OQ_COARSE_MAX) * sizeof(int)) &&
                  S.work_count.ensure(4 * gpu::OQ_LISTS * sizeof(int)) && S.qall.ensure(ns * sizeof(int)) &&
                  S.alpha_est.ensure(ns * sizeof(int)) &&
                  S.oq_acc.ensure(ns * gpu::QEST_SLOTS * sizeof(unsigned)) &&
                  S.oq_fit.ensure(ns * sizeof(int)) &&
                  S.nzc.ensure(ns * 3 * gpu::NZC_Q * sizeof(uint16_t)) &&
                  S.nodes.ensure((size_t)g.ppf * g.mb_height * (g.slices_width + 1) *
                                 TRELLIS_WIDTH * sizeof(TrellisNode)) &&
                  S.slot.ensure(ns * sizeof(int)) && S.quant.ensure(ns * sizeof(int)) &&
                  S.size.ensure(ns * sizeof(uint32_t)) &&
                  S.row_size.ensure(rows * sizeof(uint32_t)) &&
                  S.row_start.ensure(rows * sizeof(uint32_t)) &&
                  S.result.ensure(4 * sizeof(uint32_t)) && S.res_host.ensure(4 * sizeof(uint32_t)) &&
                  // grown on demand: the layout pass knows the exact size
                  S.packet.ensure(initial_packet_bytes(g));
        for (int p = 0; ok && p < 3; p++)
            ok = S.coeff[p].ensure_zeroed(ns * g.max_blocks[p] * 64 * sizeof(int16_t), s);
        for (int p = 0; ok && p < 4; p++) {
            if (p == 3 && !g.alpha_bits) break;
            ok = S.planes[p].ensure_zeroed((size_t)gpu::plane_stride(widths[p]) * g.height *
                                               sizeof(uint16_t), s);
        }
        if (!ok) return NVPRORES_ERR_OUT_OF_MEMORY;

        gpu::EncParams& P = S.params;
        std::memset(&P, 0, sizeof(P));
        P.g = g;
        P.tables = tables_.as<uint8_t>();
        P.slices = slices_.as<SliceGeom>();
        for (int p = 0; p < 4; p++) {
            P.planes.p[p] = S.planes[p].as<uint16_t>();
            P.planes.stride[p] = gpu::plane_stride(widths[p]);
        }
        P.planes.cw = cw;
        for (int p = 0; p < 3; p++) P.coeff[p] = S.coeff[p].as<int16_t>();
        P.est = S.est.as<SliceEst>();
        P.qest = S.qest.as<int>();
        P.work = S.work.as<int>();
        P.work_count = S.work_count.as<int>();
        P.qall = S.qall.as<int>();
        P.oq_acc = S.oq_acc.as<unsigned>();
        P.oq_fit = S.oq_fit.as<int>();
        P.nzc = S.nzc.as<uint16_t>();
        // k_est_work: the blocks the device runs at once, so its tasks go
        // in list order.
        P.work_blocks = est_work_blocks_ * (sms_ > 0 ? sms_ : 1);
        P.serial_threads = serial_threads();
        P.alpha_est = S.alpha_est.as<int>();
        P.nodes = S.nodes.as<TrellisNode>();
        P.slot = S.slot.as<int>();
        P.quant = S.quant.as<int>();
        P.size = S.size.as<uint32_t>();
        P.row_size = S.row_size.as<uint32_t>();
        P.row_start = S.row_start.as<uint32_t>();
        P.frame_header = header_.as<uint8_t>();
        P.frame_header_len = cfg_.frame_header_len;
        P.result = S.result.as<uint32_t>();
        return NVPRORES_OK;
    }

    // Upload (host images) and unpack into the slot's planes.
    int start(Slot& S, const ImageDesc& img, bool img_device)
    {
        cudaStream_t s = S.stream.get();
        if (img_device) {
            // the image's producer: the caller's stream, else the legacy
            // default stream (which our non-blocking streams do not follow)
            CK(cudaEventRecord(S.input, input_stream_ ? input_stream_ : cudaStreamLegacy));
            CK(cudaStreamWaitEvent(s, S.input, 0));
        }
        if (direct_ && fmt_planar(img.format) && fmt_planar_bits(img.format) == 10) {
            // Alpha only when coded (an unused alpha plane is ignored, as
            // unpack_unit does). The planes stay the slot's own: a regrown
            // packet buffer codes the frame again from them in retrieve.
            const int n = cfg_.g.alpha_bits ? 4 : 3;
            TRY(copy_planes(S.params.planes, img, n, true,
                            img_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, s));
            return NVPRORES_OK;
        }
        ImageDesc src = img;
        if (!img_device) {
            if (!S.staging.ensure(img.format, img.width, img.height)) return NVPRORES_ERR_OUT_OF_MEMORY;
            TRY(S.staging.upload(img, s));
            src = S.staging.desc();
        }
        gpu::launch_unpack(src, S.params.planes, cfg_.g.height, s);
        CK(cudaGetLastError());
        return NVPRORES_OK;
    }

    // Code the slot's planes into its packet buffer, copy the frame to
    // target when it fits target_cap, and read the result words back.
    int code(Slot& S, uint8_t* target, uint64_t target_cap)
    {
        cudaStream_t s = S.stream.get();
        gpu::EncParams P = S.params;
        P.dst = S.packet.as<uint8_t>();
        P.capacity = S.packet.size();
        TRY(S.core.run(s, Key().add(P), [&] { return record_core(P, s); }));
        gpu::launch_copy_out(P.dst, P.capacity, target, target_cap, P.result, s);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(S.res_host.as<void>(), P.result, 3 * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, s));
        return NVPRORES_OK;
    }

    // Everything from the unpacked planes to the coded packet.
    int record_core(const gpu::EncParams& P, cudaStream_t s)
    {
        gpu::launch_fdct(P, s);
        if (P.g.force_quant) {
            gpu::launch_force_sizes(P, s);
        } else {
            gpu::launch_estimate(P, s);
            gpu::launch_trellis(P, s);
        }
        CK(cudaMemsetAsync(P.result, 0, 4 * sizeof(uint32_t), s));
        gpu::launch_slice_sizes(P, s);
        gpu::launch_layout(P, s);
        gpu::launch_encode(P, s);
        return NVPRORES_OK;
    }

    EncoderConfig cfg_;
    int device_;
    int depth_;
    int sms_ = 0;
    int est_work_blocks_ = 1;   // gpu::est_work_blocks_per_sm()
    int sm_threads_ = 0;
    const bool direct_ = direct_enabled();
    // From this many threads of per-thread estimates on, the GPU is full
    // enough that they beat a warp per estimate (gpu::EncParams).
    long long serial_threads() const
    {
        if (const char* e = std::getenv("NVPRORES_CUDA_SERIAL_THREADS")) return std::atoll(e);
        return (long long)(sms_ > 0 ? sms_ : 1) * (sm_threads_ > 0 ? sm_threads_ : 1024) / 2;
    }
    DevBuf tables_, slices_, header_;   // shared by all slots, read-only
    std::vector<std::unique_ptr<Slot>> slots_;
    int last_slot_error_ = NVPRORES_OK;
    std::deque<int> queue_;             // queued slots, oldest first
    int next_ = 0;                      // slot for the next submit
    cudaStream_t input_stream_ = nullptr;
    // Packet buffer size every slot grows to before coding: the largest a
    // slot had to grow to, so a run of large packets regrows (and codes
    // twice) once per encoder, not once per slot.
    size_t packet_hint_ = 0;
    std::shared_ptr<PacketPool> packets_;
    bool ensure_host_packet(Slot& S)
    {
        if (!S.host_packet) S.host_packet = packets_->take();
        return S.host_packet && S.host_packet->ensure(S.packet.size() + NVPRORES_PACKET_PADDING);
    }
    static size_t host_cap(const Slot& S)
    {
        return S.host_packet ? S.host_packet->size() - NVPRORES_PACKET_PADDING : 0;
    }
    size_t grow_hint(uint32_t need)
    {
        packet_hint_ = std::max(packet_hint_, (size_t)need + need / 4);
        return packet_hint_;
    }
};

// ------------------------------------------------------------- decoder

class CudaDecoder final : public DecoderBackend {
public:
    explicit CudaDecoder(int device) : device_(device) {}

    ~CudaDecoder() override
    {
        cudaSetDevice(device_);
        for (auto& S : slots_)
            if (S) cudaStreamSynchronize(S->stream.get());
        cudaGetLastError();
    }

    int init()
    {
        CK(cudaSetDevice(device_));
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device_) != cudaSuccess) l2 = 0;
        cudaGetLastError();
        l2_bytes_ = l2 > 0 ? (size_t)l2 : 0;
        slots_.resize(kMaxQueueDepth);
        return slot(0) ? NVPRORES_OK : last_slot_error_;
    }

    int decode(const uint8_t* pkt, size_t size, const DecLayout& lay, int prec,
               const ImageDesc& out, bool out_device) override
    {
        CK(cudaSetDevice(device_));
        Slot* S = slot(0);   // the API layer calls this only with nothing queued
        if (!S) return last_slot_error_;
        TRY(prepare(*S, pkt, size, lay, prec, out, out_device, 1));
        return complete(*S);
    }

    bool supports_async() const override { return true; }

    int submit(const uint8_t* pkt, size_t size, const DecLayout& lay, int prec,
               const ImageDesc& out, bool out_device, int depth) override
    {
        if ((int)queue_.size() >= depth) return NVPRORES_ERR_AGAIN;
        CK(cudaSetDevice(device_));
        const int i = next_ % depth;
        Slot* S = slot(i);
        if (!S) return last_slot_error_;
        TRY(prepare(*S, pkt, size, lay, prec, out, out_device, depth));
        queue_.push_back(i);
        next_ = (i + 1) % depth;
        return NVPRORES_OK;
    }

    int retrieve(bool wait) override
    {
        if (queue_.empty()) return NVPRORES_ERR_INVALID_PARAMETER;
        CK(cudaSetDevice(device_));
        Slot& S = *slots_[queue_.front()];
        if (!wait) {
            cudaError_t q = cudaEventQuery(S.done);
            if (q == cudaErrorNotReady) {
                cudaGetLastError();
                return NVPRORES_ERR_AGAIN;
            }
        }
        queue_.pop_front();   // from here on the frame is consumed
        return complete(S);
    }

private:
    // Everything one frame in flight needs. Planes keep their contents
    // between frames of the same geometry, as the CPU decoder's do (visible
    // only for damaged slices); with frames in flight that is the slot's
    // previous frame.
    struct Slot {
        Stream stream;
        Stream lane;   // the second chunk lane (overlapped chunks)
        cudaEvent_t done = nullptr;
        cudaEvent_t fork = nullptr, join = nullptr;
        DevBuf tables, errors, packet, slices, qscale, status;
        DevBuf coeff[3], planes[4];
        PinnedBuf tables_host, errors_host, slices_host, packet_host;
        size_t plane_bytes[4] = { 0, 0, 0, 0 };
        StagingImage staging;
        GraphCache graph;
        ImageDesc out;      // the queued frame's output
        bool staged = false;   // out is pageable: complete() copies it
        bool direct = false;   // out is copied from the planes (direct_enabled)
        Planes16 planes16 {};
        ~Slot()
        {
            if (done) cudaEventDestroy(done);
            if (fork) cudaEventDestroy(fork);
            if (join) cudaEventDestroy(join);
        }
    };

    Slot* slot(int i)
    {
        if (slots_[i]) return slots_[i].get();
        std::unique_ptr<Slot> S(new (std::nothrow) Slot);
        last_slot_error_ = S ? init_slot(*S) : NVPRORES_ERR_OUT_OF_MEMORY;
        if (last_slot_error_) return nullptr;
        slots_[i] = std::move(S);
        return slots_[i].get();
    }

    int init_slot(Slot& S)
    {
        TRY(S.stream.create());
        TRY(S.lane.create());
        CK(cudaEventCreateWithFlags(&S.done, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&S.fork, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&S.join, cudaEventDisableTiming));
        if (!S.tables.ensure(gpu::TAB_BYTES) || !S.errors.ensure(sizeof(int)) ||
            !S.tables_host.ensure(gpu::TAB_BYTES) || !S.errors_host.ensure(sizeof(int)))
            return NVPRORES_ERR_OUT_OF_MEMORY;
        return NVPRORES_OK;
    }

    // Queues the whole frame on the slot's stream, up to its completion
    // event. The slot's previous frame has completed.
    int prepare(Slot& S, const uint8_t* pkt, size_t size, const DecLayout& lay, int prec,
                const ImageDesc& out, bool out_device, int depth)
    {
        cudaStream_t s = S.stream.get();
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

        for (int p = 0; p < 4; p++) {
            size_t n = (p == 3 && !alpha) ? 0
                                          : (size_t)gpu::plane_stride(widths[p]) * h * sizeof(uint16_t);
            if (n != S.plane_bytes[p]) {
                // Nothing is allocated from here until the new plane is: if
                // that fails, a retry at the old geometry must allocate again.
                S.planes[p].release();
                S.plane_bytes[p] = 0;
                if (n && !S.planes[p].ensure_zeroed(n, s)) return NVPRORES_ERR_OUT_OF_MEMORY;
                S.plane_bytes[p] = n;
            }
        }
        bool ok = S.packet.ensure(size) && S.slices.ensure(ns * sizeof(DecSlice)) &&
                  S.slices_host.ensure(ns * sizeof(DecSlice)) && S.qscale.ensure(ns * sizeof(int)) &&
                  S.status.ensure(ns * 3);
        size_t slice_bytes = 0;
        for (int p = 0; p < 3; p++) slice_bytes += (((size_t)1 << coeff_shift[p]) * 64) * sizeof(int16_t);
        const size_t chunk = ns ? chunk_slices(ns, slice_bytes, depth) : 0;
        // A frame in several chunks runs them on two lanes, each with its
        // own buffer: one lane's entropy decoder (latency-bound, most of
        // the GPU idle) overlaps the other's memset, entropy decoder and
        // IDCT. A whole frame keeps one lane. (Clearing the coefficients in
        // the IDCT, after reading them, instead of the memsets was tried:
        // 2160p HQ with 3 frames in flight 568 -> 324 fps.)
        const int lanes = chunk < ns ? lanes_ : 1;
        for (int p = 0; ok && p < 3; p++)
            ok = S.coeff[p].ensure((size_t)lanes * chunk * MAX_SLICE_BLOCKS * 64 * sizeof(int16_t));
        if (!ok) return NVPRORES_ERR_OUT_OF_MEMORY;
        const bool direct = direct_ && fmt_planar(out.format) && fmt_planar_bits(out.format) == prec &&
                            (alpha || !fmt_alpha(out.format));
        if (!out_device && !direct && !S.staging.ensure(out.format, out.width, out.height))
            return NVPRORES_ERR_OUT_OF_MEMORY;

        // The slot's previous frame has completed, so its page-locked tables
        // can be rewritten; the graph copies them to the device.
        uint8_t* tables = S.tables_host.as<uint8_t>();
        std::memcpy(tables + gpu::TAB_SCAN, lay.scan, 64);
        std::memcpy(tables + gpu::TAB_LUMA, lay.qmat_luma, 64);
        std::memcpy(tables + gpu::TAB_CHROMA, lay.qmat_chroma, 64);
        if (ns) std::memcpy(S.slices_host.as<void>(), lay.slices.data(), ns * sizeof(DecSlice));
        TRY(upload_bytes(S.packet.as<void>(), pkt, size, S.packet_host, s));

        gpu::DecParams P;
        std::memset(&P, 0, sizeof(P));
        P.packet = S.packet.as<uint8_t>();
        P.slices = S.slices.as<DecSlice>();
        P.num_slices = (int)ns;
        P.first_slice = 0;
        P.slice_count = (int)ns;
        P.tables = S.tables.as<uint8_t>();
        P.width = w;
        P.height = h;
        P.chroma_444 = lay.chroma_444;
        P.interlaced = lay.frame_type != 0;
        P.tff = lay.frame_type == 1;
        P.alpha_info = lay.alpha_info;
        P.precision = prec;
        for (int p = 0; p < 4; p++) {
            P.planes.p[p] = S.planes[p].as<uint16_t>();
            P.planes.stride[p] = gpu::plane_stride(widths[p]);
        }
        P.planes.cw = cw;
        for (int p = 0; p < 3; p++) {
            P.coeff[p] = S.coeff[p].as<int16_t>();
            P.coeff_shift[p] = coeff_shift[p];
        }
        P.qscale = S.qscale.as<int>();
        P.status = S.status.as<uint8_t>();
        P.errors = S.errors.as<int>();

        // Host output is packed into the staging image inside the graph; a
        // device output pointer changes from call to call, so it is packed
        // outside.
        Key key;
        key.add(P).add(chunk).add(lanes).add(out_device).add(direct);
        key.add(S.slices_host.as<void>()).add(S.tables_host.as<void>());
        if (!out_device && !direct) key.add(S.staging.desc());
        TRY(S.graph.run(s, key, [&] {
            CK(cudaMemsetAsync(P.errors, 0, sizeof(int), s));
            if (ns)
                CK(cudaMemcpyAsync(S.slices.as<void>(), S.slices_host.as<void>(),
                                   ns * sizeof(DecSlice), cudaMemcpyHostToDevice, s));
            CK(cudaMemcpyAsync(S.tables.as<void>(), S.tables_host.as<void>(), gpu::TAB_BYTES,
                               cudaMemcpyHostToDevice, s));
            cudaStream_t ls[2] = { s, S.lane.get() };
            if (lanes > 1) {   // the second lane joins the capture here
                CK(cudaEventRecord(S.fork, s));
                CK(cudaStreamWaitEvent(ls[1], S.fork, 0));
            }
            size_t k = 0;
            for (size_t first = 0; first < ns; first += chunk, k++) {
                const int l = (int)(k % (size_t)lanes);
                cudaStream_t ln = ls[l];
                gpu::DecParams C = P;
                C.first_slice = (int)first;
                C.slice_count = (int)std::min(chunk, ns - first);
                for (int p = 0; p < 3; p++)
                    C.coeff[p] += ((size_t)l * chunk << coeff_shift[p]) * 64;
                // The entropy decoder only writes non-zero coefficients.
                for (int p = 0; p < 3; p++)
                    CK(cudaMemsetAsync(C.coeff[p], 0,
                                       ((size_t)C.slice_count << coeff_shift[p]) * 64 * sizeof(int16_t), ln));
                gpu::launch_decode_entropy(C, ln);
                gpu::launch_decode_idct(C, ln);
            }
            if (lanes > 1) {
                CK(cudaEventRecord(S.join, ls[1]));
                CK(cudaStreamWaitEvent(s, S.join, 0));
            }
            if (ns && alpha) gpu::launch_decode_alpha(P, s);
            if (!out_device && !direct) gpu::launch_pack(P.planes, prec, alpha, S.staging.desc(), s);
            return NVPRORES_OK;
        }));
        if (out_device) {
            if (direct)
                TRY(copy_planes(P.planes, out, format_info(out.format).planes, false,
                                cudaMemcpyDeviceToDevice, s));
            else
                gpu::launch_pack(P.planes, prec, alpha, out, s);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(S.errors_host.as<void>(), P.errors, sizeof(int), cudaMemcpyDeviceToHost, s));
        // A page-locked output is copied as part of the frame; a pageable
        // one by complete(), since the driver's copy to pageable memory
        // blocks the calling thread until the frame is done.
        S.out = out;
        S.direct = direct;
        S.planes16 = P.planes;
        S.staged = !out_device && !image_pinned(out);
        if (!out_device && !S.staged) TRY(download(S, s));
        CK(cudaEventRecord(S.done, s));
        return NVPRORES_OK;
    }

    // The decoded frame to the slot's host output: from the planes or
    // from the packed staging image.
    int download(Slot& S, cudaStream_t s)
    {
        if (S.direct)
            return copy_planes(S.planes16, S.out, format_info(S.out.format).planes, false,
                               cudaMemcpyDeviceToHost, s);
        return S.staging.download(S.out, s);
    }

    // Waits for the slot's frame and copies it to a pageable output.
    int complete(Slot& S)
    {
        CK(cudaEventSynchronize(S.done));
        if (S.staged) {
            S.staged = false;
            TRY(download(S, S.stream.get()));
            CK(cudaStreamSynchronize(S.stream.get()));
        }
        return *S.errors_host.as<int>() ? NVPRORES_ERR_SLICE_ERRORS : NVPRORES_OK;
    }

    // Slices per chunk of the entropy decoder and IDCT. Coefficients are
    // zeroed, scattered into by 2-byte stores, and read once; with several
    // frames in flight their whole-frame buffers (33 MB at 2160p, 4:2:2)
    // do not fit the L2 cache together, and the stores then go to DRAM as
    // partial sectors: an entropy decode that took 0.8 ms alone took 6 ms.
    // A frame is split into the fewest equal chunks whose buffers, one per
    // frame in flight, fit the cache (a little over, as the frames are
    // not all in this phase at once), and one buffer of the chunk's size
    // serves all its chunks. More chunks cost a serial entropy decode
    // each: 2160p took 3% more time in four than in two.
    // A frame in chunks runs on two lanes (lanes_), each with a buffer of
    // half the size, so the cache holds the same amount.
    // NVPRORES_CUDA_DECODE_CHUNK_SLICES sets the chunk size (0: whole frame),
    // the size of each lane's buffer.
    size_t chunk_slices(size_t ns, size_t bytes_per_slice, int depth) const
    {
        if (const char* e = std::getenv("NVPRORES_CUDA_DECODE_CHUNK_SLICES")) {
            const long long n = std::atoll(e);
            return n > 0 ? std::min<size_t>((size_t)n, ns) : ns;
        }
        if (!l2_bytes_) return ns;
        const size_t budget = l2_bytes_ / 10 * 11 / (size_t)std::max(depth, 1);
        const size_t chunks = (ns * bytes_per_slice + budget - 1) / budget;
        if (chunks <= 1) return ns;
        size_t n = (ns + chunks - 1) / chunks;
        n = (n + (size_t)lanes_ - 1) / (size_t)lanes_;
        n = std::max<size_t>((n + 127) & ~(size_t)127, 256);   // whole thread blocks
        return std::min(n, ns);
    }

    // Chunk lanes: NVPRORES_CUDA_DECODE_LANES=1 runs the chunks one after
    // the other, as before the lanes.
    static int decode_lanes()
    {
        const char* e = std::getenv("NVPRORES_CUDA_DECODE_LANES");
        return e && std::atoi(e) == 1 ? 1 : 2;
    }

    int device_;
    size_t l2_bytes_ = 0;
    const int lanes_ = decode_lanes();
    const bool direct_ = direct_enabled();
    std::vector<std::unique_ptr<Slot>> slots_;
    int last_slot_error_ = NVPRORES_OK;
    std::deque<int> queue_;   // queued slots, oldest first
    int next_ = 0;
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

std::unique_ptr<EncoderBackend> create_cuda_encoder(const EncoderConfig& cfg, int device,
                                                    int queue_depth, int* err)
{
    if (!select_device(device, err)) return nullptr;
    queue_depth = std::min(std::max(queue_depth, 1), kMaxQueueDepth);
    std::unique_ptr<CudaEncoder> enc(new CudaEncoder(cfg, device, queue_depth));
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

int cuda_host_alloc(int device, size_t bytes, void** ptr)
{
    *ptr = nullptr;
    int err = 0;
    if (!select_device(device, &err)) return err;
    if (cudaSetDevice(device) != cudaSuccess ||
        cudaHostAlloc(ptr, bytes ? bytes : 1, cudaHostAllocPortable | cudaHostAllocMapped) !=
            cudaSuccess) {
        cudaGetLastError();
        *ptr = nullptr;
        return NVPRORES_ERR_OUT_OF_MEMORY;
    }
    return NVPRORES_OK;
}

void cuda_host_free(void* ptr)
{
    if (ptr) cudaFreeHost(ptr);
}

int cuda_host_register(int device, void* ptr, size_t bytes)
{
    int err = 0;
    if (!select_device(device, &err)) return err;
    if (cudaSetDevice(device) != cudaSuccess) {
        cudaGetLastError();
        return NVPRORES_ERR_CUDA;
    }
    // Portable and mapped, as nvprores_host_alloc's memory: pinned_device_ptr
    // finds it the same way.
    cudaError_t e =
        cudaHostRegister(ptr, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (e == cudaSuccess) return NVPRORES_OK;
    cudaGetLastError();
    if (e == cudaErrorHostMemoryAlreadyRegistered || e == cudaErrorInvalidValue)
        return NVPRORES_ERR_INVALID_PARAMETER;
    if (e == cudaErrorMemoryAllocation) return NVPRORES_ERR_OUT_OF_MEMORY;
    return NVPRORES_ERR_CUDA;
}

int cuda_host_unregister(void* ptr)
{
    cudaError_t e = cudaHostUnregister(ptr);
    if (e == cudaSuccess) return NVPRORES_OK;
    cudaGetLastError();
    if (e == cudaErrorHostMemoryNotRegistered || e == cudaErrorInvalidValue)
        return NVPRORES_ERR_INVALID_PARAMETER;
    return NVPRORES_ERR_CUDA;
}

int cuda_pointer_device(const void* ptr, int* device)
{
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, ptr) != cudaSuccess) {
        cudaGetLastError();
        return NVPRORES_ERR_INVALID_PARAMETER;
    }
    if (a.type != cudaMemoryTypeDevice) return NVPRORES_ERR_INVALID_PARAMETER;
    *device = a.device;
    return NVPRORES_OK;
}

int cuda_copy(void* dst, const void* src, size_t bytes, int to_device)
{
    CK(cudaMemcpy(dst, src, bytes, to_device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost));
    return NVPRORES_OK;
}

} // namespace nvpr
