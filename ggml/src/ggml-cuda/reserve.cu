// Continuum fork: see reserve.cuh. The driver's virtual memory API: the range is reserved once (cuMemAddressReserve),
// each granule's physical memory is created and mapped where a range is committed (cuMemCreate, cuMemMap,
// cuMemSetAccess) and unmapped where it is released (cuMemUnmap, cuMemRelease). Granules are mapped one by one so any
// one of them can be released alone (a mapping is unmapped whole). Measured on the 5090 (2026-12-07, one 2 MiB granule):
// map 7.5 us, access 16.8 us, unmap 204.8 us, so a release is the rare path and a parked mind keeps her granules.
#include "reserve.cuh"

#include <algorithm>

#if defined(GGML_CUDA_RESERVE)

std::unique_ptr<ggml_cuda_reserve> ggml_cuda_reserve::make(int device, int physical_device, size_t size) {
    const size_t g = ggml_cuda_info().devices[device].vmm_granularity;
    if (g == 0 || size == 0) {
        return nullptr;
    }
    auto r = std::make_unique<ggml_cuda_reserve>();
    r->device          = device;
    r->physical_device = physical_device;
    r->granularity     = g;
    r->size            = GGML_PAD(size, g);
    ggml_cuda_set_device(device);
    if (cuMemAddressReserve(&r->base, r->size, 0, 0, 0) != CUDA_SUCCESS) {
        r->base = 0;
        return nullptr; // no address space for it: the caller allocates whole
    }
    r->granules.assign(r->size / g, 0);
    return r;
}

void * ggml_cuda_reserve::ptr() const {
    return (void *) base;
}

size_t ggml_cuda_reserve::committed() const {
    return held;
}

namespace {

// unmap and release one committed granule
void release_granule(CUdeviceptr at, size_t g, CUmemGenericAllocationHandle & handle) {
    CU_CHECK(cuMemUnmap(at, g));
    CU_CHECK(cuMemRelease(handle));
    handle = 0;
}

} // namespace

bool ggml_cuda_reserve::commit(size_t offset, size_t n) {
    if (n == 0) {
        return true;
    }
    GGML_ASSERT(offset + n <= size);
    const size_t g     = granularity;
    const size_t first = offset / g;
    const size_t last  = (offset + n - 1) / g;

    ggml_cuda_set_device(device);
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = physical_device;
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = physical_device;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    std::vector<size_t> made; // granules this call committed: released again if the device runs out part way
    for (size_t i = first; i <= last; ++i) {
        if (granules[i] != 0) {
            continue;
        }
        CUmemGenericAllocationHandle handle = 0;
        const CUresult created = cuMemCreate(&handle, g, &prop, 0);
        if (created == CUDA_ERROR_OUT_OF_MEMORY) {
            for (const size_t j : made) {
                release_granule(base + j * g, g, granules[j]);
                held -= g;
            }
            return false;
        }
        CU_CHECK(created);
        const CUdeviceptr at = base + i * g;
        CU_CHECK(cuMemMap(at, g, 0, handle, 0));
        CU_CHECK(cuMemSetAccess(at, g, &access, 1));
        granules[i] = handle;
        held += g;
        made.push_back(i);
    }
    // new physical memory holds whatever it last held: zero it, as a cleared buffer reads (padding a kernel reads past
    // the rows written must never be NaN), one memset per run of adjacent new granules
    for (size_t k = 0; k < made.size();) {
        size_t end = k + 1;
        while (end < made.size() && made[end] == made[end - 1] + 1) {
            ++end;
        }
        CUDA_CHECK(cudaMemsetAsync((void *) (base + made[k] * g), 0, (end - k) * g, cudaStreamPerThread));
        k = end;
    }
    if (!made.empty()) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    return true;
}

size_t ggml_cuda_reserve::decommit(size_t offset, size_t n) {
    const size_t g     = granularity;
    const size_t first = (offset + g - 1) / g;                     // the first granule wholly inside
    const size_t end   = std::min(offset + n, size) / g;           // one past the last granule wholly inside
    size_t released = 0;
    ggml_cuda_set_device(device);
    for (size_t i = first; i < end; ++i) {
        if (granules[i] == 0) {
            continue;
        }
        release_granule(base + i * g, g, granules[i]);
        held     -= g;
        released += g;
    }
    return released;
}

void ggml_cuda_reserve::clear(uint8_t value) {
    const size_t g = granularity;
    ggml_cuda_set_device(device);
    for (size_t i = 0; i < granules.size();) {
        if (granules[i] == 0) {
            ++i;
            continue;
        }
        size_t end = i + 1;
        while (end < granules.size() && granules[end] != 0) {
            ++end;
        }
        CUDA_CHECK(cudaMemsetAsync((void *) (base + i * g), value, (end - i) * g, cudaStreamPerThread));
        i = end;
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

ggml_cuda_reserve::~ggml_cuda_reserve() {
    if (base == 0) {
        return;
    }
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize()); // no queued work still reads what is unmapped
    for (size_t i = 0; i < granules.size(); ++i) {
        if (granules[i] != 0) {
            release_granule(base + i * granularity, granularity, granules[i]);
        }
    }
    CU_CHECK(cuMemAddressFree(base, size));
}

#else // no driver virtual memory: nothing is ever reserved, so none of these is reached

std::unique_ptr<ggml_cuda_reserve> ggml_cuda_reserve::make(int, int, size_t) { return nullptr; }
void * ggml_cuda_reserve::ptr() const { return nullptr; }
bool   ggml_cuda_reserve::commit(size_t, size_t) { return false; }
size_t ggml_cuda_reserve::decommit(size_t, size_t) { return 0; }
size_t ggml_cuda_reserve::committed() const { return 0; }
void   ggml_cuda_reserve::clear(uint8_t) {}
ggml_cuda_reserve::~ggml_cuda_reserve() = default;

#endif // GGML_CUDA_RESERVE
