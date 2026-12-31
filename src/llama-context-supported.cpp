// Continuum fork: a context builds only graphs its backends can compute. graph_reserve asks the scheduler before it
// splits (ggml-backend-supported.cpp); a fused op no backend computes is disabled by its probe, any other such graph is
// refused, so neither reaches the scheduler's placement assert.

#include "llama-context.h"
#include "llama-impl.h"

bool llama_context::graph_supported(ggml_cgraph * gf) {
    reserve_unsupported = ggml_backend_sched_unsupported_node(sched.get(), gf);
    if (reserve_unsupported != nullptr) {
        LLAMA_LOG_WARN("%s: no backend computes %s %s: the graph is refused\n", __func__,
                ggml_op_desc(reserve_unsupported), reserve_unsupported->name);
    }
    return reserve_unsupported == nullptr;
}

bool llama_context::fused_unsupported(llm_fused_op op) const {
    if (reserve_unsupported == nullptr) {
        return false;
    }
    for (const auto & node : gf_res_reserve->get_fused_nodes()) {
        if (node.op == op && node.tensor == reserve_unsupported) {
            return true;
        }
    }
    return false;
}
