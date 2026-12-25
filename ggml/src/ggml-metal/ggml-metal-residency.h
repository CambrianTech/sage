// Continuum fork (UNIFIED-PAGING.md, "Paged K/V below every model"): the device's residency sets are part of its queue's
// execution, not only requested resident.
#pragma once

#import <Metal/Metal.h>

#include "ggml-metal-residency-counts.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// `rset`'s allocations join (`hold`) or leave the one set `queue` holds, so they are resident for every command buffer it
// runs (a queue holds at most 32 sets; the engine has one per buffer). Only for a buffer read by address through a table
// (ggml_metal_buffer_addressed), kept in step with the memory owner's residency (ggml_metal_buffer_set_resident), under
// the device's residency lock.
void ggml_metal_queue_hold(id<MTLCommandQueue> queue, void * rset, bool hold);

// A request for the memory owner, bracketed at this device's clock: `request` is the caller's own, on its stack, and the
// counts are ggml-metal-residency-counts.h's.
void ggml_metal_residency_request_began(struct ggml_metal_residency_request * request);
void ggml_metal_residency_request_returned(struct ggml_metal_residency_request * request, size_t bytes);

#ifdef __cplusplus
}
#endif
