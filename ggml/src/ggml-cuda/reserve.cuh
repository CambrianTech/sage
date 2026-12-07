#pragma once

// Continuum fork (ggml-backend-reserve.h): a CUDA buffer's address range reserved whole, its physical memory committed
// granule by granule with the driver's virtual memory API, so a mind's whole window costs only the rows she has written.
// Kept in its own file so upstream's CUDA backend merges without touching it; ggml-cuda.cu holds the one buffer context
// member, the free and clear branches, and the constructor that needs its buffer interface.

#include "common.cuh"

#include <memory>
#include <vector>

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
#define GGML_CUDA_RESERVE
#endif

struct ggml_cuda_reserve {
#if defined(GGML_CUDA_RESERVE)
    int         device          = 0;
    int         physical_device = 0;
    CUdeviceptr base            = 0;
    size_t      size            = 0; // the reserved range, whole granules
    size_t      granularity     = 0;
    size_t      held            = 0; // bytes committed now
    std::vector<CUmemGenericAllocationHandle> granules; // per granule: its physical memory, 0 while uncommitted
#endif

    // The address space for `size` bytes on `device` (its physical device as ggml-cuda.cu maps it), nothing committed
    // (nullptr: refused).
    static std::unique_ptr<ggml_cuda_reserve> make(int device, int physical_device, size_t size);

    void * ptr() const;
    bool   commit(size_t offset, size_t size);
    size_t decommit(size_t offset, size_t size);
    size_t committed() const;
    // every committed byte set to `value` (a cleared buffer clears only what it holds)
    void   clear(uint8_t value);

    ggml_cuda_reserve() = default;
    ggml_cuda_reserve(const ggml_cuda_reserve &) = delete;
    ggml_cuda_reserve & operator=(const ggml_cuda_reserve &) = delete;
    ~ggml_cuda_reserve();
};

// The backend's ggml-backend-reserve.h interface (nullptr where the driver has no virtual memory API), and the reserved
// state of a CUDA buffer (nullptr: allocated whole); both defined in ggml-cuda.cu beside the buffer interface.
const struct ggml_backend_reserve_i * ggml_cuda_reserve_interface();
ggml_cuda_reserve * ggml_cuda_buffer_reserve_of(ggml_backend_buffer_t buffer);
