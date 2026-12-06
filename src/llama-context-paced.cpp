// Continuum: the micro-batch a serving decode splits at, bounded by a backend that sizes its kernels.
//
// A discrete GPU that drives a display runs no other client's work until a kernel already queued finishes, and no
// chunking splits one kernel (ggml-metal-pace.h). A matrix multiply's kernel grows with its columns, the ubatch's
// tokens: on IntelMac's Radeon Pro 560X a 16-column matmul over 2560 x 8192 Q4_K weights was one 30 ms kernel, and the
// desktop waited 63 ms at p90; at 4 columns 19 ms (2026-12-06). So such a backend says, from what its last graphs
// measured, how many columns the next may take (ggml_backend_paced_columns), and a serving decode splits at no more.
// Any other backend says 0 and nothing changes. A decode that trains (labelled rows, a learn run, a walk) or must read
// in one pass (non-causal attention, spans read whole) keeps n_ubatch: its ubatch boundaries are part of what it
// computes.
#include "llama-context.h"

#include <algorithm>

uint32_t llama_context::n_ubatch_paced(bool output_all) {
    if (!paced_resolved) {
        paced_resolved = true;
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto * fn = reg ? (ggml_backend_paced_columns_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_paced_columns") : nullptr;
            if (fn) {
                paced_backends.push_back({ backend.get(), fn });
            }
        }
    }
    const bool trains = cparams.training || balloc->get_n_labels() > 0 || opt_reply || opt_walk_active;
    const bool whole  = !cparams.causal_attn || (output_all && balloc->has_spans());
    if (trains || whole || paced_backends.empty()) {
        return cparams.n_ubatch;
    }
    // every ask starts the backend's next measurement; only graphs that ran at the full width say what that width costs
    const bool measured = paced_prev_tokens >= paced_columns;
    int64_t next = 0;
    for (const auto & paced : paced_backends) {
        const int64_t columns = paced.columns(paced.backend, paced_columns);
        if (columns > 0) {
            next = next == 0 ? columns : std::min(next, columns);
        }
    }
    if (next == 0) {
        return cparams.n_ubatch;
    }
    if (measured) {
        paced_columns = (uint32_t) std::clamp<int64_t>(next, 1, cparams.n_ubatch);
    }
    paced_prev_tokens = balloc->get_n_tokens();
    return paced_columns;
}
