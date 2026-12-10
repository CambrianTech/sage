#pragma once

// Continuum fork. What the CPU's cross-entropy kernels read, as the backend's supports_op answers it
// (ggml_compute_forward_cross_entropy_loss_f32 and its _back, ops.cpp): F32 logits; labels as one-hot rows (F32) or
// one index per row (I32); and, only with index labels, F32 per-row weights. The same rule as the Metal backend's
// (ggml-metal-device.m) and the CUDA backend's.
//
// Upstream groups both ops under "the kernels read every input as F32" (#33190). With that rule the learn graph's
// loss, which labels by index, has no backend on a node whose learn graph runs on the CPU, and the scheduler aborts
// at GGML_ASSERT(*cur_backend_id != -1) (IntelMac, 2026-12-09 19:23Z to 2026-12-10 05:41Z, about 175 starts an hour).

#include "ggml.h"

static inline bool ggml_cpu_cross_entropy_supported(const struct ggml_tensor * op) {
    // forward: src[0] logits, src[1] labels, src[2] weights; back: src[0] the loss's gradient, then the same three
    const int at = op->op == GGML_OP_CROSS_ENTROPY_LOSS_BACK ? 1 : 0;
    const struct ggml_tensor * logits  = op->src[at];
    const struct ggml_tensor * labels  = op->src[at + 1];
    const struct ggml_tensor * weights = op->src[at + 2];
    if (at == 1 && op->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    return logits->type == GGML_TYPE_F32 &&
           (labels->type == GGML_TYPE_F32 || labels->type == GGML_TYPE_I32) &&
           (weights == NULL || (weights->type == GGML_TYPE_F32 && labels->type == GGML_TYPE_I32));
}
