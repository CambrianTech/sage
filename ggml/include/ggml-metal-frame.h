#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Continuum fork: one live projector input on Metal. Its CUDA twin is ggml-cuda-frame.h.
//
// The buffer and the queue are borrowed only while the writer runs. Pixels are
// contiguous [3][height][width] floats starting `offset` bytes into `buffer`.
// `buffer` is an id<MTLBuffer>. `queue` is the id<MTLCommandQueue> this backend
// orders all of its own work on.
struct ggml_metal_frame_target {
    void * buffer;
    size_t offset;
    void * queue;
    uint32_t width, height;
};

// Encode every write into ONE command buffer made on `queue`, commit it and
// return it (an id<MTLCommandBuffer>). The backend takes its own reference and
// orders its next work behind it, so the graph that reads the input never runs
// ahead of the write, and ggml_backend_synchronize waits for it. Return NULL to
// refuse: a refusal leaves nothing committed. One buffer, so there is no
// partly queued frame. Never retain the target or its fields. Keep the returned
// buffer alive until this call returns: the backend takes its reference before
// then. Keep the source and scratch memory alive until the graph that reads the
// input has completed.
//
// What a failure costs, so the caller can settle it:
//  - a returned buffer that is not committed, or is on another queue, is
//    refused: the call returns false after waiting out whatever was committed.
//  - a frame buffer that fails on the device marks the backend failed at its
//    next synchronize. No graph runs until ggml_backend_recover, so a frame
//    reported as not landed leaves the context to be recovered, not reused.
typedef void * (*ggml_metal_frame_writer)(const struct ggml_metal_frame_target * target, void * user);

GGML_BACKEND_API bool ggml_backend_metal_write_frame(ggml_backend_t backend, struct ggml_tensor * input,
        ggml_metal_frame_writer writer, void * user);

#ifdef __cplusplus
}
#endif
