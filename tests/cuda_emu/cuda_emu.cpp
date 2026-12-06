// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CPU emulation of the CUDA runtime subset in cuda_emu.h.
 */
#include "cuda_emu.h"

#include "pr_threads.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <set>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

thread_local dim3 threadIdx;
thread_local dim3 blockIdx;
thread_local dim3 blockDim;
thread_local dim3 gridDim;

namespace {

std::mutex g_mutex;
std::map<uintptr_t, size_t>& allocations()
{
    static std::map<uintptr_t, size_t> m;
    return m;
}
// Pinned host ranges; the flag says the emulator owns (allocated) them.
std::map<uintptr_t, std::pair<size_t, bool>>& pinned()
{
    static std::map<uintptr_t, std::pair<size_t, bool>> m;
    return m;
}
size_t g_allocated = 0;
std::atomic<long long> g_launches{0};
std::atomic<long long> g_kernels_run{0};
std::atomic<long long> g_graph_launches{0};

template <class M>
bool in_ranges(const M& m, const void* p, size_t n, size_t (*len)(const typename M::mapped_type&))
{
    uintptr_t a = (uintptr_t)p;
    auto it = m.upper_bound(a);
    if (it == m.begin()) return false;
    --it;
    return a >= it->first && a + n <= it->first + len(it->second);
}
size_t len_dev(const size_t& v) { return v; }
size_t len_pin(const std::pair<size_t, bool>& v) { return v.first; }

// True when [p, p + n) lies inside one emulated device allocation.
bool is_device(const void* p, size_t n)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    return in_ranges(allocations(), p, n, len_dev);
}

bool is_pinned(const void* p, size_t n)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    return in_ranges(pinned(), p, n ? n : 1, len_pin);
}

bool check_kind(void* dst, const void* src, size_t dn, size_t sn, cudaMemcpyKind kind)
{
    if (!dn && !sn) return true;
    bool dd = is_device(dst, dn), sd = is_device(src, sn);
    switch (kind) {
    case cudaMemcpyHostToDevice: return dd && !sd;
    case cudaMemcpyDeviceToHost: return !dd && sd;
    case cudaMemcpyDeviceToDevice: return dd && sd;
    case cudaMemcpyHostToHost: return !dd && !sd;
    default: return true;
    }
}

nvpr::ThreadPool& pool()
{
    static nvpr::ThreadPool p([] {
        const char* e = std::getenv("NVPRORES_EMU_THREADS");
        return e ? std::atoi(e) : 0;
    }());
    return p;
}

using Op = std::function<void()>;

} // namespace

struct cuda_emu_graph {
    std::vector<Op> ops;
};

struct cuda_emu_stream {
    std::mutex m;
    std::deque<std::pair<uint64_t, Op>> queue;
    uint64_t next = 1;       // sequence number of the next queued op
    cuda_emu_graph* capture = nullptr;
    bool capture_failed = false;
};

struct cuda_emu_event {
    cuda_emu_stream* stream = nullptr;
    uint64_t seq = 0;        // completes when every op before it has run
};

namespace {

std::set<cuda_emu_stream*>& streams()
{
    static std::set<cuda_emu_stream*> s;
    return s;
}

// Runs the stream's queued ops with sequence number < upto.
void run_until(cuda_emu_stream* s, uint64_t upto)
{
    for (;;) {
        Op op;
        {
            std::lock_guard<std::mutex> lk(s->m);
            if (s->queue.empty() || s->queue.front().first >= upto) return;
            op = std::move(s->queue.front().second);
            s->queue.pop_front();
        }
        op();
    }
}

void drain(cuda_emu_stream* s) { run_until(s, UINT64_MAX); }

void drain_all()
{
    std::vector<cuda_emu_stream*> all;
    {
        std::lock_guard<std::mutex> lk(g_mutex);
        all.assign(streams().begin(), streams().end());
    }
    for (cuda_emu_stream* s : all) drain(s);
}

bool capturing(cuda_emu_stream* s)
{
    if (!s) return false;
    std::lock_guard<std::mutex> lk(s->m);
    return s->capture != nullptr;
}

// Queues op on s (or records it while capturing). The legacy default stream
// (nullptr) synchronises with every stream, so it runs op at once.
cudaError_t enqueue(cuda_emu_stream* s, Op op)
{
    if (!s) {
        drain_all();
        op();
        return cudaSuccess;
    }
    std::lock_guard<std::mutex> lk(s->m);
    if (s->capture) {
        s->capture->ops.push_back(std::move(op));
    } else {
        s->queue.emplace_back(s->next++, std::move(op));
    }
    return cudaSuccess;
}

// A host side of a copy that is not pinned is pageable: CUDA waits for the
// stream and finishes such a copy before returning.
cudaError_t copy_async(cuda_emu_stream* s, bool pageable, Op op)
{
    if (!pageable) return enqueue(s, std::move(op));
    if (capturing(s)) {
        std::lock_guard<std::mutex> lk(s->m);
        s->capture_failed = true;
        return cudaErrorStreamCaptureUnsupported;
    }
    if (s) drain(s);
    else drain_all();
    op();
    return cudaSuccess;
}

uint8_t* fresh(size_t bytes)
{
    uint8_t* m = (uint8_t*)std::malloc(bytes ? bytes : 1);
    if (m) std::memset(m, 0xCD, bytes);   // neither device nor pinned memory is zeroed
    return m;
}

} // namespace

cudaError_t cudaGetDeviceCount(int* n)
{
    *n = 1;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) { return device == 0 ? cudaSuccess : cudaErrorInvalidDevice; }
cudaError_t cudaGetLastError() { return cudaSuccess; }

const char* cudaGetErrorString(cudaError_t e)
{
    switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorInvalidResourceHandle: return "invalid resource handle";
    case cudaErrorStreamCaptureUnsupported: return "operation not permitted when stream is capturing";
    case cudaErrorStreamCaptureInvalidated: return "operation failed due to a previous error during capture";
    default: return "unknown error";
    }
}

cudaError_t cudaMalloc(void** p, size_t bytes)
{
    uint8_t* m = fresh(bytes);
    if (!m) return cudaErrorMemoryAllocation;
    std::lock_guard<std::mutex> lk(g_mutex);
    allocations()[(uintptr_t)m] = bytes;
    g_allocated += bytes;
    *p = m;
    return cudaSuccess;
}

cudaError_t cudaFree(void* p)
{
    if (!p) return cudaSuccess;
    drain_all();   // cudaFree synchronises the device
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = allocations().find((uintptr_t)p);
    if (it == allocations().end()) return cudaErrorInvalidValue;
    g_allocated -= it->second;
    allocations().erase(it);
    std::free(p);
    return cudaSuccess;
}

cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned)
{
    uint8_t* m = fresh(bytes);
    if (!m) return cudaErrorMemoryAllocation;
    std::lock_guard<std::mutex> lk(g_mutex);
    pinned()[(uintptr_t)m] = { bytes ? bytes : 1, true };
    *p = m;
    return cudaSuccess;
}

cudaError_t cudaMallocHost(void** p, size_t bytes) { return cudaHostAlloc(p, bytes, 0); }

cudaError_t cudaFreeHost(void* p)
{
    if (!p) return cudaSuccess;
    drain_all();
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = pinned().find((uintptr_t)p);
    if (it == pinned().end() || !it->second.second) return cudaErrorInvalidValue;
    pinned().erase(it);
    std::free(p);
    return cudaSuccess;
}

cudaError_t cudaHostRegister(void* p, size_t bytes, unsigned)
{
    if (!p || !bytes) return cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lk(g_mutex);
    if (in_ranges(pinned(), p, 1, len_pin) || in_ranges(allocations(), p, 1, len_dev))
        return cudaErrorInvalidValue;
    pinned()[(uintptr_t)p] = { bytes, false };
    return cudaSuccess;
}

cudaError_t cudaHostUnregister(void* p)
{
    drain_all();
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = pinned().find((uintptr_t)p);
    if (it == pinned().end() || it->second.second) return cudaErrorInvalidValue;
    pinned().erase(it);
    return cudaSuccess;
}

cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned)
{
    if (!is_pinned(h, 1)) return cudaErrorInvalidValue;
    *d = h;
    return cudaSuccess;
}

cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* a, const void* p)
{
    a->device = 0;
    a->devicePointer = nullptr;
    a->hostPointer = nullptr;
    if (is_device(p, 1)) {
        a->type = cudaMemoryTypeDevice;
        a->devicePointer = (void*)p;
    } else if (is_pinned(p, 1)) {
        a->type = cudaMemoryTypeHost;
        a->devicePointer = (void*)p;
        a->hostPointer = (void*)p;
    } else {
        a->type = cudaMemoryTypeUnregistered;
        a->hostPointer = (void*)p;
    }
    return cudaSuccess;
}

cudaError_t cudaMemset(void* p, int v, size_t bytes)
{
    if (!is_device(p, bytes)) return cudaErrorInvalidValue;
    drain_all();
    std::memset(p, v, bytes);
    return cudaSuccess;
}

cudaError_t cudaMemsetAsync(void* p, int v, size_t bytes, cudaStream_t s)
{
    if (!is_device(p, bytes)) return cudaErrorInvalidValue;
    return enqueue(s, [=] { std::memset(p, v, bytes); });
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind)
{
    if (!check_kind(dst, src, bytes, bytes, kind)) return cudaErrorInvalidValue;
    drain_all();
    std::memmove(dst, src, bytes);
    return cudaSuccess;
}

static bool host_side_pageable(void* dst, const void* src, size_t dn, size_t sn, cudaMemcpyKind kind)
{
    switch (kind) {
    case cudaMemcpyHostToDevice: return !is_pinned(src, sn);
    case cudaMemcpyDeviceToHost: return !is_pinned(dst, dn);
    case cudaMemcpyHostToHost: return !is_pinned(src, sn) || !is_pinned(dst, dn);
    default: return false;
    }
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s)
{
    if (!check_kind(dst, src, bytes, bytes, kind)) return cudaErrorInvalidValue;
    if (!bytes) return cudaSuccess;
    return copy_async(s, host_side_pageable(dst, src, bytes, bytes, kind),
                      [=] { std::memmove(dst, src, bytes); });
}

cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                              size_t height, cudaMemcpyKind kind, cudaStream_t s)
{
    if (width > dpitch || width > spitch) return cudaErrorInvalidValue;
    if (!height || !width) return cudaSuccess;
    size_t dn = dpitch * (height - 1) + width, sn = spitch * (height - 1) + width;
    if (!check_kind(dst, src, dn, sn, kind)) return cudaErrorInvalidValue;
    return copy_async(s, host_side_pageable(dst, src, dn, sn, kind), [=] {
        for (size_t y = 0; y < height; y++)
            std::memmove((uint8_t*)dst + y * dpitch, (const uint8_t*)src + y * spitch, width);
    });
}

cudaError_t cudaStreamCreate(cudaStream_t* s)
{
    *s = new cuda_emu_stream();
    std::lock_guard<std::mutex> lk(g_mutex);
    streams().insert(*s);
    return cudaSuccess;
}

cudaError_t cudaStreamDestroy(cudaStream_t s)
{
    if (!s) return cudaErrorInvalidResourceHandle;
    drain(s);
    {
        std::lock_guard<std::mutex> lk(g_mutex);
        streams().erase(s);
    }
    delete s->capture;
    delete s;
    return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t s)
{
    if (capturing(s)) return cudaErrorStreamCaptureUnsupported;
    if (s) drain(s);
    else drain_all();
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize()
{
    drain_all();
    return cudaSuccess;
}

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr, int)
{
    *value = 2;   // a small device, so grid-stride loops take several turns
    return cudaSuccess;
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned)
{
    *e = new cuda_emu_event();
    return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t e)
{
    delete e;
    return cudaSuccess;
}

cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s)
{
    if (!e) return cudaErrorInvalidResourceHandle;
    if (!s) {
        drain_all();
        e->stream = nullptr;
        e->seq = 0;
        return cudaSuccess;
    }
    std::lock_guard<std::mutex> lk(s->m);
    if (s->capture) return cudaErrorStreamCaptureUnsupported;   // not used by nvProRes
    e->stream = s;
    e->seq = s->next;   // everything queued so far
    return cudaSuccess;
}

cudaError_t cudaEventSynchronize(cudaEvent_t e)
{
    if (!e) return cudaErrorInvalidResourceHandle;
    if (e->stream) run_until(e->stream, e->seq);
    return cudaSuccess;
}

cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode)
{
    if (!s) return cudaErrorStreamCaptureUnsupported;
    drain(s);
    std::lock_guard<std::mutex> lk(s->m);
    if (s->capture) return cudaErrorInvalidValue;
    s->capture = new cuda_emu_graph();
    s->capture_failed = false;
    return cudaSuccess;
}

cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g)
{
    if (!s) return cudaErrorInvalidResourceHandle;
    std::lock_guard<std::mutex> lk(s->m);
    if (!s->capture) return cudaErrorInvalidValue;
    cuda_emu_graph* graph = s->capture;
    s->capture = nullptr;
    if (s->capture_failed) {
        delete graph;
        *g = nullptr;
        return cudaErrorStreamCaptureInvalidated;
    }
    *g = graph;
    return cudaSuccess;
}

cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long)
{
    if (!g) return cudaErrorInvalidResourceHandle;
    *e = new cuda_emu_graph(*g);
    return cudaSuccess;
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t s)
{
    if (!e) return cudaErrorInvalidResourceHandle;
    if (capturing(s)) return cudaErrorStreamCaptureUnsupported;
    g_graph_launches++;
    for (const Op& op : e->ops) enqueue(s, op);
    return cudaSuccess;
}

cudaError_t cudaGraphDestroy(cudaGraph_t g)
{
    delete g;
    return cudaSuccess;
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e)
{
    delete e;
    return cudaSuccess;
}

namespace cuda_emu {

static void run_grid(dim3 grid, dim3 block, const std::function<void()>& body)
{
    g_kernels_run++;
    const long long nblocks = (long long)grid.x * grid.y * grid.z;
    const long long nthreads = (long long)block.x * block.y * block.z;
    if (nblocks <= 0 || nthreads <= 0) return;
    // Chunks of blocks per pool task keep the dispatch overhead small.
    const long long chunk = 16;
    const int tasks = (int)((nblocks + chunk - 1) / chunk);
    pool().parallel_for(tasks, [&](int t) {
        gridDim = grid;
        blockDim = block;
        long long end = std::min(nblocks, (t + 1) * chunk);
        for (long long b = t * chunk; b < end; b++) {
            blockIdx = dim3((unsigned)(b % grid.x), (unsigned)(b / grid.x % grid.y),
                            (unsigned)(b / ((long long)grid.x * grid.y)));
            for (long long k = 0; k < nthreads; k++) {
                long long i = (b & 1) ? nthreads - 1 - k : k;
                threadIdx = dim3((unsigned)(i % block.x), (unsigned)(i / block.x % block.y),
                                 (unsigned)(i / ((long long)block.x * block.y)));
                body();
            }
        }
    });
}

cudaError_t launch(dim3 grid, dim3 block, cudaStream_t stream, std::function<void()> body)
{
    g_launches++;
    return enqueue(stream, [grid, block, body = std::move(body)] { run_grid(grid, block, body); });
}

long long launches() { return g_launches.load(); }
long long kernels_run() { return g_kernels_run.load(); }
long long graph_launches() { return g_graph_launches.load(); }

size_t allocated_bytes()
{
    std::lock_guard<std::mutex> lk(g_mutex);
    return g_allocated;
}

} // namespace cuda_emu
