// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * A CPU emulation of the small part of the CUDA runtime nvProRes uses, so
 * the CUDA backend and its kernels can be compiled as plain C++ and checked
 * byte for byte against the CPU reference on machines without a GPU.
 *
 * Kernels run block by block on a thread pool; the threads of a block run
 * one after another (in a different order for alternate blocks), which is
 * valid because nvProRes kernels never communicate inside a block. There is
 * deliberately no __syncthreads, __shared__ or warp intrinsic here: code
 * that needs one fails to compile under emulation.
 *
 * "Device" memory is host memory that the emulator tracks. cudaMalloc fills
 * new allocations with garbage, and copies check that their direction matches
 * the pointers (a host pointer passed where a device pointer is expected is
 * reported as cudaErrorInvalidValue).
 *
 * Streams are asynchronous, as on a GPU: kernels, memsets and copies that
 * involve only device or pinned host memory are queued and run when the
 * host synchronises (stream or event synchronize, a synchronous call, or
 * cudaFree). Code that reads a pinned buffer or a kernel result before
 * waiting for it sees stale data, as it would on hardware. Copies to or from
 * pageable host memory behave as CUDA documents: they wait for the stream
 * and complete before returning. Pinned memory (cudaHostAlloc,
 * cudaMallocHost, cudaHostRegister) is mapped (its device pointer is the
 * host pointer, as under UVA). Stream capture records the queued work into a
 * graph that cudaGraphLaunch replays; capturing a pageable copy fails with
 * cudaErrorStreamCaptureUnsupported, as it does on hardware.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline

struct alignas(16) uint4 {
    unsigned x, y, z, w;
};
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return uint4{ x, y, z, w }; }

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

extern thread_local dim3 threadIdx;
extern thread_local dim3 blockIdx;
extern thread_local dim3 blockDim;
extern thread_local dim3 gridDim;

typedef int cudaError_t;
enum {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidDevice = 101,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorStreamCaptureInvalidated = 901,
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

typedef struct cuda_emu_stream* cudaStream_t;
typedef struct cuda_emu_event* cudaEvent_t;
typedef struct cuda_emu_graph* cudaGraph_t;
typedef struct cuda_emu_graph* cudaGraphExec_t;

enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
    cudaMemoryTypeManaged = 3,
};
struct cudaPointerAttributes {
    cudaMemoryType type;
    int device;
    void* devicePointer;
    void* hostPointer;
};
enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
};
enum {
    cudaHostAllocDefault = 0,
    cudaHostAllocPortable = 1,
    cudaHostAllocMapped = 2,
    cudaHostAllocWriteCombined = 4,
    cudaHostRegisterDefault = 0,
    cudaEventDefault = 0,
    cudaEventDisableTiming = 2,
};

cudaError_t cudaGetDeviceCount(int* n);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t e);
cudaError_t cudaMalloc(void** p, size_t bytes);
cudaError_t cudaFree(void* p);
cudaError_t cudaMemset(void* p, int v, size_t bytes);
cudaError_t cudaMemsetAsync(void* p, int v, size_t bytes, cudaStream_t s = nullptr);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                            cudaStream_t s = nullptr);
cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                              size_t width, size_t height, cudaMemcpyKind kind,
                              cudaStream_t s = nullptr);
cudaError_t cudaHostAlloc(void** p, size_t bytes, unsigned flags);
cudaError_t cudaMallocHost(void** p, size_t bytes);
cudaError_t cudaFreeHost(void* p);
cudaError_t cudaHostRegister(void* p, size_t bytes, unsigned flags);
cudaError_t cudaHostUnregister(void* p);
cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned flags);
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* a, const void* p);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned flags);
cudaError_t cudaEventDestroy(cudaEvent_t e);
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g);
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long flags);
cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t s);
cudaError_t cudaGraphDestroy(cudaGraph_t g);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e);
cudaError_t cudaStreamCreate(cudaStream_t* s);
cudaError_t cudaStreamDestroy(cudaStream_t s);
cudaError_t cudaStreamSynchronize(cudaStream_t s);
cudaError_t cudaDeviceSynchronize();
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device);

inline int atomicOr(int* a, int v) { return __atomic_fetch_or(a, v, __ATOMIC_RELAXED); }
inline unsigned atomicOr(unsigned* a, unsigned v) { return __atomic_fetch_or(a, v, __ATOMIC_RELAXED); }
inline int atomicAdd(int* a, int v) { return __atomic_fetch_add(a, v, __ATOMIC_RELAXED); }

namespace cuda_emu {
// Queues a grid on `stream`: body runs once per (block, thread) with the
// index variables set. body must hold its kernel arguments by value.
cudaError_t launch(dim3 grid, dim3 block, cudaStream_t stream, std::function<void()> body);
// Kernels launched so far that have run.
long long kernels_run();
// Graph launches so far.
long long graph_launches();
// Number of kernel launches so far (tests use it to see the GPU path ran).
long long launches();
// Bytes of emulated device memory currently allocated.
size_t allocated_bytes();
}
