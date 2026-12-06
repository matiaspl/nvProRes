// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * CPU emulation of the CUDA runtime subset in cuda_emu.h.
 */
#include "cuda_emu.h"

#include "pr_threads.h"

#include <atomic>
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
size_t g_allocated = 0;
std::atomic<long long> g_launches{0};

// True when [p, p + n) lies inside one emulated device allocation.
bool is_device(const void* p, size_t n)
{
    std::lock_guard<std::mutex> lk(g_mutex);
    uintptr_t a = (uintptr_t)p;
    auto& m = allocations();
    auto it = m.upper_bound(a);
    if (it == m.begin()) return false;
    --it;
    return a >= it->first && a + n <= it->first + it->second;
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
    default: return "unknown error";
    }
}

cudaError_t cudaMalloc(void** p, size_t bytes)
{
    void* m = std::malloc(bytes ? bytes : 1);
    if (!m) return cudaErrorMemoryAllocation;
    std::memset(m, 0xCD, bytes);   // device memory is not zeroed
    std::lock_guard<std::mutex> lk(g_mutex);
    allocations()[(uintptr_t)m] = bytes;
    g_allocated += bytes;
    *p = m;
    return cudaSuccess;
}

cudaError_t cudaFree(void* p)
{
    if (!p) return cudaSuccess;
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = allocations().find((uintptr_t)p);
    if (it == allocations().end()) return cudaErrorInvalidValue;
    g_allocated -= it->second;
    allocations().erase(it);
    std::free(p);
    return cudaSuccess;
}

cudaError_t cudaMemset(void* p, int v, size_t bytes)
{
    if (!is_device(p, bytes)) return cudaErrorInvalidValue;
    std::memset(p, v, bytes);
    return cudaSuccess;
}

cudaError_t cudaMemsetAsync(void* p, int v, size_t bytes, cudaStream_t) { return cudaMemset(p, v, bytes); }

cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind)
{
    if (!check_kind(dst, src, bytes, bytes, kind)) return cudaErrorInvalidValue;
    std::memmove(dst, src, bytes);
    return cudaSuccess;
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t)
{
    return cudaMemcpy(dst, src, bytes, kind);
}

cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                              size_t height, cudaMemcpyKind kind, cudaStream_t)
{
    if (width > dpitch || width > spitch) return cudaErrorInvalidValue;
    if (!height || !width) return cudaSuccess;
    if (!check_kind(dst, src, dpitch * (height - 1) + width, spitch * (height - 1) + width, kind))
        return cudaErrorInvalidValue;
    for (size_t y = 0; y < height; y++)
        std::memmove((uint8_t*)dst + y * dpitch, (const uint8_t*)src + y * spitch, width);
    return cudaSuccess;
}

struct cuda_emu_stream {
    int dummy;
};

cudaError_t cudaStreamCreate(cudaStream_t* s)
{
    *s = new cuda_emu_stream();
    return cudaSuccess;
}

cudaError_t cudaStreamDestroy(cudaStream_t s)
{
    delete s;
    return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

namespace cuda_emu {

void launch(dim3 grid, dim3 block, const std::function<void()>& body)
{
    g_launches++;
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

long long launches() { return g_launches.load(); }

size_t allocated_bytes()
{
    std::lock_guard<std::mutex> lk(g_mutex);
    return g_allocated;
}

} // namespace cuda_emu
