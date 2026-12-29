// Continuum fork: a sparse attention's selection, decided once for every backend.
//
// A query row of a sparse attention (FLASH_ATTN_EXT with ggml_flash_attn_ext_set_n_kv_max) attends a short list of
// key positions. Two facts about that list hold on any device, so they are answered here and each backend's kernels
// hold only how they use the answer:
//
//   1. The list can arrive made. An I32 mask source IS the selection: per query row the key positions it attends,
//      ascending, -1 padded to its first dimension. No mask is written and none is scanned back into lists.
//   2. The query heads that share a K/V head share the row's list too, so one unit of work (a Metal threadgroup, a
//      CUDA block) can serve several of them and read each listed K and V row once.
#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// true when `op`'s selection arrives as lists (an I32 mask source)
static inline bool ggml_attn_select_listed(const struct ggml_tensor * op) {
    const struct ggml_tensor * sel = op->src[3];
    return sel != NULL && sel->type == GGML_TYPE_I32;
}

// the length of each row's list, padding included; only for ggml_attn_select_listed
static inline int64_t ggml_attn_select_len(const struct ggml_tensor * op) {
    return op->src[3]->ne[0];
}

// How many query heads of one row a unit of work serves: the largest power of two up to `widest` (what the backend's
// kernel can hold) that divides the query heads per K/V head, or 1. `per_head_terms`: the kernel adds a term that
// differs by head inside its loop (a bias slope), so heads cannot share it.
static inline int ggml_attn_select_heads(int64_t n_q_heads, int64_t n_kv_heads, bool per_head_terms, int widest) {
    if (per_head_terms || n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0) {
        return 1;
    }
    const int64_t per_kv = n_q_heads / n_kv_heads;
    int heads = 1;
    while (2*heads <= widest && per_kv % (2*heads) == 0) {
        heads *= 2;
    }
    return heads;
}

#ifdef __cplusplus
}
#endif
