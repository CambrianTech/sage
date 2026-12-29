#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// One live projector input. The stream and device pointer are borrowed only
// while the writer runs. Pixels are contiguous [3][height][width] floats.
// device is the CUDA runtime ordinal, not GGML's logical device index.
struct ggml_cuda_frame_target {
    float * data;
    void * stream;
    uint32_t width, height;
    int device;
};

// Enqueue every write on the given stream before returning true. Keep the
// source and scratch leases alive through graph completion. A refusal must
// leave no outstanding device access. Never retain the target or its fields.
typedef bool (*ggml_cuda_frame_writer)(const struct ggml_cuda_frame_target * target, void * user);

GGML_BACKEND_API bool ggml_backend_cuda_write_frame(ggml_backend_t backend, struct ggml_tensor * input,
        ggml_cuda_frame_writer writer, void * user);

#ifdef __cplusplus
}
#endif
