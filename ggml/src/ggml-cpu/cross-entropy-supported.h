#pragma once

// Continuum fork. What the CPU's cross-entropy kernels read, as the backend's supports_op answers it
// (ggml_compute_forward_cross_entropy_loss_f32 and its _back, ops.cpp): F32 logits; labels as one-hot rows (F32) or
// one index per row (I32); and, only with index labels, F32 per-row weights; in the layouts the kernels assert
// (dense rows forward, contiguous tensors backward). The type rule is the Metal backend's (ggml-metal-device.m) and
// the CUDA backend's.
//
// Upstream groups both ops under "the kernels read every input as F32" (#33190). With that rule the learn graph's
// loss, which labels by index, has no backend on a node whose learn graph runs on the CPU, and the scheduler aborts
// at GGML_ASSERT(*cur_backend_id != -1) (IntelMac, 2026-12-09 19:23Z to 2026-12-10 05:41Z, about 175 starts an hour).

#include "ggml.h"

static inline bool ggml_cpu_cross_entropy_supported(const struct ggml_tensor * op) {
    // forward: src[0] logits, src[1] labels, src[2] weights; back: src[0] the loss's gradient, then the same three
    const bool back = op->op == GGML_OP_CROSS_ENTROPY_LOSS_BACK;
    const int  at   = back ? 1 : 0;
    const struct ggml_tensor * logits  = op->src[at];
    const struct ggml_tensor * labels  = op->src[at + 1];
    const struct ggml_tensor * weights = op->src[at + 2];
    const bool types = op->type == GGML_TYPE_F32 && logits->type == GGML_TYPE_F32 &&
                       (labels->type == GGML_TYPE_F32 || labels->type == GGML_TYPE_I32) &&
                       (weights == NULL || (weights->type == GGML_TYPE_F32 && labels->type == GGML_TYPE_I32));
    if (!types || !ggml_cross_entropy_labels_ok(logits, labels)) {
        return false;
    }
    // the layouts each kernel asserts: a refusal here is the scheduler's to place, an assert there aborts the process
    if (back) {
        return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
               ggml_is_contiguous(logits) && ggml_is_contiguous(labels) && ggml_are_same_shape(logits, op);
    }
    return ggml_is_scalar(op) && logits->nb[0] == ggml_type_size(logits->type) && labels->nb[0] == ggml_type_size(labels->type);
}
