// Continuum fork: whether a scheduler can place every node of a graph, asked before the graph is split or measured.
// ggml_backend_sched_split_graph asserts that each node lands on a backend; a caller that builds a graph no backend can
// compute (a fused op over a source its device cannot read) asks here first and refuses, or disables the fused op.

#include "ggml-backend.h"
#include "ggml.h"

// a view carries its source's placement and computes nothing
static bool ggml_sched_node_computes(const struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return false;
        default:
            return true;
    }
}

struct ggml_tensor * ggml_backend_sched_unsupported_node(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    const int n_backends = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        struct ggml_tensor * node = ggml_graph_node(graph, i);
        if (!ggml_sched_node_computes(node)) {
            continue;
        }
        bool placed = false;
        for (int b = 0; b < n_backends && !placed; ++b) {
            placed = ggml_backend_supports_op(ggml_backend_sched_get_backend(sched, b), node);
        }
        if (!placed) {
            return node;
        }
    }
    return NULL;
}
