// Note: this description is outdated
//
// An interface allowing to compute ggml_cgraph with Metal
//
// This is a fully functional interface that extends ggml with GPU support for Apple devices.
// A similar interface can be created for other GPU backends (e.g. Vulkan, CUDA, etc.)
//
// How it works?
//
// As long as your program can create and evaluate a ggml_cgraph on the CPU, you can use this
// interface to evaluate the same graph on the GPU. Instead of using ggml_graph_compute(), you
// use ggml_metal_graph_compute() (or ggml_vulkan_graph_compute(), etc.)
//
// You only need to make sure that all memory buffers that you used during the graph creation
// are mapped to the device memory with the ggml_metal_add_buffer() function. This mapping is
// used during the graph evaluation to determine the arguments of the compute kernels.
//
// Synchronization between device and host memory (for example for input and output tensors)
// is done with the ggml_metal_set_tensor() and ggml_metal_get_tensor() functions.
//

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdbool.h>

struct ggml_tensor;
struct ggml_cgraph;

#ifdef __cplusplus
extern "C" {
#endif

//
// backend API
// user-code should use only these functions
//

// TODO: remove in the future
GGML_BACKEND_API ggml_backend_t ggml_backend_metal_init(void);

GGML_BACKEND_API bool ggml_backend_is_metal(ggml_backend_t backend);

GGML_BACKEND_API void ggml_backend_metal_set_abort_callback(ggml_backend_t backend, ggml_abort_callback abort_callback, void * user_data);

// helper to check if the device supports a specific family
// ideally, the user code should be doing these checks
// ref: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
GGML_BACKEND_API bool ggml_backend_metal_supports_family(ggml_backend_t backend, int family);

// capture all command buffers committed the next time `ggml_backend_graph_compute` is called
GGML_BACKEND_API void ggml_backend_metal_capture_next_compute(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_metal_reg(void);

// Continuum fork: how each command buffer of a reused graph was encoded, process-wide since start
// (ggml-metal-replay.h). A replay skips the op layer; every other outcome names why it encoded op by op.
struct ggml_metal_replay_counts {
    uint64_t replayed;      // encoded by replaying the stream its graph recorded
    uint64_t unrecorded;    // no finished stream yet: the graph's first compute, or the last encode stopped early
    uint64_t other_graph;   // the command buffer's stream was another graph's, or another node range of it
    uint64_t buffers_freed; // a Metal buffer was freed after the stream was recorded
    uint64_t frees;         // Metal buffers freed
};
GGML_BACKEND_API struct ggml_metal_replay_counts ggml_backend_metal_replay_counts(void);

// Continuum fork: what residency costs, process-wide since start (ggml-metal-residency.h). A request is one
// requestResidency made for the memory owner (ggml_metal_buffer_set_resident): it is synchronous on the caller and
// nothing bounds it, so `in_flight` and `in_flight_ns` are what a watcher reads to see a caller stuck inside one (the M5,
// 2026-12-24: one request held the persona scheduler for 27,690 s and no counter said so).
struct ggml_metal_residency_counts {
    uint64_t requests;       // residency requests made for the memory owner that returned
    uint64_t request_bytes;  // bytes of the buffers those requests named
    uint64_t request_ns;     // time inside those requests, summed
    uint64_t request_ns_max; // the longest of them
    uint64_t in_flight;      // requests inside the kernel now
    uint64_t in_flight_ns;   // how long the oldest of them has been there; 0 when none is
    uint64_t ends;           // residencies ended by the memory owner
    uint64_t registered;     // entries in the keep-alive thread's list now: what one pass renews
    uint64_t renew_passes;   // keep-alive passes that renewed (one each time_per_loop while active)
    uint64_t renewals;       // requestResidency calls those passes made, under the residency lock
};
GGML_BACKEND_API struct ggml_metal_residency_counts ggml_backend_metal_residency_counts(void);

#ifdef __cplusplus
}
#endif
