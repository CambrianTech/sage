// Continuum: the micro-batch a serving decode splits at, bounded by a backend that sizes its kernels.
//
// A discrete GPU that drives a display runs no other client's work until a kernel already queued finishes, and no
// chunking splits one kernel (ggml-metal-pace.h). A matrix multiply's kernel grows with its tile columns, the ubatch's
// tokens, so such a backend says how many tokens one tile column takes (ggml_backend_paced_columns), and a serving
// decode splits at no more. On IntelMac's Radeon Pro 560X (2026-12-07, qwen3.5-4b Q4_K_M, prompt of 1024): at 32 tokens
// 64 tok/s with the desktop's wait p90 14.6 ms, max 20 ms; at 128 tokens 69 tok/s, p90 45 ms, max 182 ms. Any other
// backend says 0 and nothing changes. A decode that trains (labelled rows, a learn run, a walk) or must read in one
// pass (non-causal attention, spans read whole) keeps n_ubatch: its ubatch boundaries are part of what it computes.
#include "llama-context.h"

#include <algorithm>

uint32_t llama_context::n_ubatch_paced(bool output_all) {
    if (!paced_resolved) {
        paced_resolved = true;
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto * fn = reg ? (ggml_backend_paced_columns_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_paced_columns") : nullptr;
            const int64_t columns = fn ? fn(backend.get()) : 0;
            if (columns > 0) {
                paced_columns = paced_columns == 0 ? (uint32_t) columns : std::min(paced_columns, (uint32_t) columns);
            }
        }
    }
    const bool trains = cparams.training || balloc->get_n_labels() > 0 || opt_reply || opt_walk_active;
    const bool whole  = !cparams.causal_attn || (output_all && balloc->has_spans());
    if (trains || whole || paced_columns == 0) {
        return cparams.n_ubatch;
    }
    return std::min(paced_columns, cparams.n_ubatch);
}
