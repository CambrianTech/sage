// Continuum fork: what ggml_backend_metal_residency_counts reads (ggml-metal.h), and nothing else. Counting only: no call
// here changes what is resident, names Metal or reads a clock (the caller hands the time in), so the same counts run under
// a test on any machine (tests/test-metal-residency-counts.cpp).
#pragma once

#include "ggml-metal.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One request for the memory owner while it is inside the kernel: it lives on its caller's stack between `began` and
// `returned`, and its address is its identity, so two requests that began at the same instant are still two.
struct ggml_metal_residency_request {
    uint64_t                              began;
    struct ggml_metal_residency_request * older;
    struct ggml_metal_residency_request * newer;
};

// A request is bracketed, so one that never returns is counted, with its age, for as long as it is inside. Every request
// has its own mark: one that returns takes only its own away, whichever began first.
void ggml_metal_residency_counts_began(struct ggml_metal_residency_request * request, uint64_t now);
void ggml_metal_residency_counts_returned(struct ggml_metal_residency_request * request, uint64_t now, size_t bytes);
void ggml_metal_residency_counts_ended(void);
// The keep-alive's list went from `before` sets to `after`: the list's own count, so a removal that takes several
// entries, or none, is counted as what it took.
void ggml_metal_residency_counts_registered(size_t before, size_t after);
void ggml_metal_residency_counts_renewed(size_t sets); // one keep-alive pass requested this many
struct ggml_metal_residency_counts ggml_metal_residency_counts_read(uint64_t now);

#ifdef __cplusplus
}
#endif
