// Continuum fork: a sparse attention's selection, decided once for every backend.
//
// A query row of a sparse attention (FLASH_ATTN_EXT with ggml_flash_attn_ext_set_n_kv_max) attends a short list of
// key positions. What that list is holds on any device, so it is answered here and each backend's kernels hold only how
// they read it. The list can arrive made: An I32 mask source IS the selection: per query row the key positions it attends,
// ascending, -1 padded to its first dimension. No mask is written and none is scanned back into lists.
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

#ifdef __cplusplus
}
#endif
