// Continuum fork (UNIFIED-PAGING.md, "Paged K/V below every model"): the device's residency sets are part of its queue's
// execution, not only requested resident.
#pragma once

#import <Metal/Metal.h>

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// `rset`'s allocations join (`hold`) or leave the one set `queue` holds, so they are resident for every command buffer it
// runs (a queue holds at most 32 sets; the engine has one per buffer). Only for a buffer read by address through a table
// (ggml_metal_buffer_addressed), kept in step with the memory owner's residency (ggml_metal_buffer_set_resident), under
// the device's residency lock.
void ggml_metal_queue_hold(id<MTLCommandQueue> queue, void * rset, bool hold);

// What ggml_backend_metal_residency_counts reads (ggml-metal.h). Counting only: no call here changes what is resident.
// A request for the memory owner is bracketed, so one that never returns is visible while it is inside the kernel.
uint64_t ggml_metal_residency_request_began(void);                         // its start, to hand back when it returns
void     ggml_metal_residency_request_returned(uint64_t began, size_t bytes);
void     ggml_metal_residency_ended(void);
void     ggml_metal_residency_registered(bool added);                      // a set joined or left the keep-alive's list
void     ggml_metal_residency_renewed(size_t sets);                        // one keep-alive pass requested this many

#ifdef __cplusplus
}
#endif
