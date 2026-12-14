// Continuum fork (UNIFIED-PAGING.md, "Paged K/V below every model"): the device's residency sets are part of its queue's
// execution, not only requested resident.
#pragma once

#import <Metal/Metal.h>

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// `rset` joins (`held`) or leaves the execution of every command buffer `queue` runs. Call where the device's collection
// of residency sets gains or loses one, under its lock.
void ggml_metal_queue_hold(id<MTLCommandQueue> queue, void * rset, bool held);

#ifdef __cplusplus
}
#endif
