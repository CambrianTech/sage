// Continuum fork: a sparse attention's selection, decided once for every backend.
//
// The query heads of a sparse attention (FLASH_ATTN_EXT with ggml_flash_attn_ext_set_n_kv_max) that share a K/V head
// share their row's selection too, so one unit of work (a Metal threadgroup, a CUDA block) can serve several of them
// and read each selected K and V row once. That holds on any device, so it is answered here and each backend's kernels
// hold only how they use the answer.
#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// How many query heads of one row a unit of work serves: the largest power of two up to `widest` (what the backend's
// kernel can hold) that divides the query heads per K/V head, or 1. `per_head_terms`: the kernel adds a term that
// differs by head inside its loop (a bias slope) or the heads have a mask each (its third dimension above 1), so
// they do not share one selection.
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
