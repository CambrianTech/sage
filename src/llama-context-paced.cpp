// Continuum: the micro-batch a serving decode splits at, bounded by a backend that sizes its kernels.
//
// A discrete GPU that drives a display runs no other client's work until a kernel already queued finishes, and no
// chunking splits one kernel (ggml-metal-pace.h). A matrix multiply's kernel grows with its columns, the ubatch's
// tokens: on IntelMac's Radeon Pro 560X a 16-column matmul over 2560 x 8192 Q4_K weights was one 30 ms kernel, and the
// desktop waited 63 ms at p90; at 4 columns 19 ms (2026-12-06). So such a backend says how many columns fit its share
// (ggml_backend_paced_columns, from its measured rate), and a serving decode splits at no more. Any other backend says
// 0 and nothing changes. A decode that trains (labelled rows, a learn run, a walk) or must read in one pass (non-causal
// attention, spans read whole) keeps n_ubatch: its ubatch boundaries are part of what it computes.
#include "llama-context.h"
#include "llama-model.h"

#include <algorithm>
#include <cstring>

size_t llama_context::paced_weight_bytes_of(const llama_model & model) {
    // the largest matrix one ubatch's columns multiply: a layer's 2-D weight, or one expert of a stacked expert
    // tensor (a MUL_MAT_ID reads one expert per token). The output head is excluded: in serving it multiplies only
    // the rows that are output, not the ubatch.
    size_t largest = 0;
    for (const auto & [name, t] : model.tensors_by_name) {
        if (std::strncmp(name.c_str(), "blk.", 4) != 0 || ggml_n_dims(t) < 2) {
            continue;
        }
        largest = std::max(largest, ggml_nbytes(t) / (size_t) (t->ne[2] * t->ne[3]));
    }
    return largest;
}

uint32_t llama_context::n_ubatch_paced(bool output_all) {
    if (!paced_resolved) {
        paced_resolved = true;
        paced_weight_bytes = paced_weight_bytes_of(model);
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
    if (trains || whole || paced_backends.empty() || paced_weight_bytes == 0) {
        return cparams.n_ubatch;
    }
    uint32_t n_ubatch = cparams.n_ubatch;
    for (const auto & paced : paced_backends) {
        const int64_t columns = paced.columns(paced.backend, paced_weight_bytes);
        if (columns > 0) {
            n_ubatch = std::min<uint32_t>(n_ubatch, (uint32_t) std::min<int64_t>(columns, cparams.n_ubatch));
        }
    }
    return n_ubatch;
}
