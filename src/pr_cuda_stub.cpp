// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Built when the library is compiled without CUDA.
 */
#include "pr_backend.h"

namespace nvpr {

std::unique_ptr<EncoderBackend> create_cuda_encoder(const EncoderConfig&, int, int, int* err)
{
    if (err) *err = NVPRORES_ERR_NO_DEVICE;
    return nullptr;
}

std::unique_ptr<DecoderBackend> create_cuda_decoder(int, int* err)
{
    if (err) *err = NVPRORES_ERR_NO_DEVICE;
    return nullptr;
}

int cuda_device_count() { return 0; }

int cuda_alloc(int, size_t, void** ptr)
{
    *ptr = nullptr;
    return NVPRORES_ERR_NO_DEVICE;
}

void cuda_free(void*) {}

int cuda_host_alloc(int, size_t, void** ptr)
{
    *ptr = nullptr;
    return NVPRORES_ERR_NO_DEVICE;
}

void cuda_host_free(void*) {}

int cuda_host_register(int, void*, size_t) { return NVPRORES_ERR_NO_DEVICE; }

int cuda_host_unregister(void*) { return NVPRORES_ERR_NO_DEVICE; }

int cuda_copy(void*, const void*, size_t, int) { return NVPRORES_ERR_NO_DEVICE; }

int cuda_pointer_device(const void*, int*) { return NVPRORES_ERR_NO_DEVICE; }

} // namespace nvpr
