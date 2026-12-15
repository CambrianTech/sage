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

#ifdef __cplusplus
}
#endif
