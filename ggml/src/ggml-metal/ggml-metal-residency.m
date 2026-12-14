// Continuum fork: see ggml-metal-residency.h.
//
// A paged op binds only its page table and reads a mind's pages through it (ggml-metal-ops.cpp, paged tensors), so no
// command buffer names her page buffers. Requesting a set's residency only pages it in: Metal makes a set resident for a
// command buffer's execution only where its queue or the buffer holds it (MTLCommandQueue.h, addResidencySet). Held by
// neither, her pages were brought in by the device when the step first read them: the first step after her bind ran
// 65 ms on the device at 128k-400k tokens and 117-123 ms past 400k, against 25-30 ms for the step after it, reused graph
// or not (the M5, 2026-12-14, 944 persona.engine.step_split samples on 9e9255e9f5).
#import "ggml-metal-residency.h"

void ggml_metal_queue_hold(id<MTLCommandQueue> queue, void * rset, bool held) {
#if defined(__MAC_15_0) || defined(__IPHONE_18_0) || defined(__TVOS_18_0) || defined(__VISIONOS_2_0)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (queue == nil || rset == NULL) {
            return;
        }
        id<MTLResidencySet> set = (id<MTLResidencySet>) rset;
        if (held) {
            [queue addResidencySet:set];
        } else {
            [queue removeResidencySet:set];
        }
    }
#else
    (void) queue;
    (void) rset;
    (void) held;
#endif
}
