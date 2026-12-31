// Continuum fork: see ggml-metal-residency.h.
//
// A paged op binds only its page table and reads a mind's pages through it (ggml-metal-ops.cpp, paged tensors), so no
// command buffer names her page buffers. Requesting a set's residency only pages it in: Metal makes a set resident for a
// command buffer's execution only where its queue or the buffer holds it (MTLCommandQueue.h, addResidencySet). Held by
// neither, her pages were brought in by the device when the step first read them: the first step after her bind ran
// 65 ms on the device at 128k-400k tokens and 117-123 ms past 400k, against 25-30 ms for the step after it, reused graph
// or not (the M5, 2026-12-14, 944 persona.engine.step_split samples on 9e9255e9f5).
//
// A queue holds at most 32 residency sets (IOGPUMetalCommandQueue asserts past it; the M5 core aborted on every boot
// when each buffer's own set was added, 2026-12-14), and the engine has one set per buffer: a page buffer per layer per
// mind. So the queue holds ONE set, this device's, and a buffer's allocations join it and leave it with the buffer's own
// set: as many minds and pages as memory allows, one set on the queue.
#import "ggml-metal-residency.h"

#import "ggml-impl.h"
#import "ggml-metal.h"

#import <objc/runtime.h>
#import <time.h>

#if defined(__MAC_15_0) || defined(__IPHONE_18_0) || defined(__TVOS_18_0) || defined(__VISIONOS_2_0)
static char held_key; // the queue's held set, by association: the queue owns it and releases it with itself

// The one set `queue` holds, made and added on first use.
static id<MTLResidencySet> held_by(id<MTLCommandQueue> queue) API_AVAILABLE(macos(15.0), ios(18.0), tvos(18.0), visionos(2.0)) {
    id<MTLResidencySet> held = objc_getAssociatedObject(queue, &held_key);
    if (held != nil) {
        return held;
    }
    MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
    desc.label = @"continuum: held by the queue";
    NSError * error = nil;
    held = [queue.device newResidencySetWithDescriptor:desc error:&error];
    [desc release];
    if (held == nil) {
        GGML_LOG_ERROR("%s: the queue's residency set was refused: %s\n", __func__, [[error description] UTF8String]);
        return nil;
    }
    objc_setAssociatedObject(queue, &held_key, held, OBJC_ASSOCIATION_RETAIN);
    [held release];
    [queue addResidencySet:held];
    return held;
}
#endif

void ggml_metal_queue_hold(id<MTLCommandQueue> queue, void * rset, bool hold) {
#if defined(__MAC_15_0) || defined(__IPHONE_18_0) || defined(__TVOS_18_0) || defined(__VISIONOS_2_0)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (queue == nil || rset == NULL) {
            return;
        }
        // In a pool of its own: `allAllocations` is an autoreleased array that retains every buffer in it, and the
        // engine's thread has no pool, so outside one the array is never released and neither is any page buffer it
        // names (the M5, 2026-12-17: each mind that bound and left kept 1.68 GB on the device, 13.5 GB after eight).
        @autoreleasepool {
            id<MTLResidencySet> held = held_by(queue);
            if (held == nil) {
                return;
            }
            for (id<MTLAllocation> allocation in ((id<MTLResidencySet>) rset).allAllocations) {
                if (hold) {
                    [held addAllocation:allocation];
                } else {
                    [held removeAllocation:allocation];
                }
            }
            [held commit];
            if (hold) {
                [held requestResidency];
            }
        }
    }
#else
    (void) queue;
    (void) rset;
    (void) hold;
#endif
}

// the one clock the counts are read at: a request's start, its return and a reader's "now"
static uint64_t residency_now(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

void ggml_metal_residency_request_began(struct ggml_metal_residency_request * request) {
    ggml_metal_residency_counts_began(request, residency_now());
}

void ggml_metal_residency_request_returned(struct ggml_metal_residency_request * request, size_t bytes) {
    ggml_metal_residency_counts_returned(request, residency_now(), bytes);
}

struct ggml_metal_residency_counts ggml_backend_metal_residency_counts(void) {
    return ggml_metal_residency_counts_read(residency_now());
}
