#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Read-only, normalized, clamp-to-edge, linear-filtered UNORM8 textures.
// 420 assumes centered chroma. yuv rows map [Y,U,V,1] to normalized RGB.
// Texture handles and readiness events are local to the device and covered
// by the caller's frame lease. No target survives this call.
enum ggml_cuda_frame_layout {
    GGML_CUDA_FRAME_RGBA,
    GGML_CUDA_FRAME_BGRA,
    GGML_CUDA_FRAME_NV12,
    GGML_CUDA_FRAME_I420,
};

struct ggml_cuda_frame_view {
    enum ggml_cuda_frame_layout layout;
    int device;
    uint64_t planes[3];
    uint32_t width, height; // source extent, in luma pixels
    float yuv[3][4];
    void * ready_event;
    uint32_t quarter_turns; // clockwise from stored to upright
    uint32_t chroma_siting; // 0 centered, 1 left, 2 top-left
};

// One axis of a separable filter. All arrays are borrowed on the frame's
// device until graph completion. Each output has a (first, count) span
// relative to the crop and reach signed Q22 weights. The caller supplies
// validated coefficients and bounds, as for all native device pointers.
struct ggml_cuda_frame_axis {
    uint32_t origin, samples, outputs, reach;
    const int32_t * spans;   // 2 * outputs words
    const int32_t * weights; // reach * outputs words
};

// Reuse the caller's exclusive working region, disjoint from inputs and
// output. ready_event covers the tables and working region as well.
struct ggml_cuda_frame_fit {
    struct ggml_cuda_frame_axis across, down;
    void * working;
    size_t working_bytes;
};

GGML_BACKEND_API bool ggml_backend_cuda_resample_frame(ggml_backend_t backend, struct ggml_tensor * target,
        const struct ggml_cuda_frame_view * view, const struct ggml_cuda_frame_fit * fit,
        const float mean[3], const float stddev[3]);
#endif

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
