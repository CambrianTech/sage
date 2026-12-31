#pragma once
// Continuum fork: the persona engine's rules for when a serving graph may be reused, kept out of upstream's graph
// files so each sync merges clean. Upstream's functions call these by name.

#include "llama-arch.h"
#include "llama-cparams.h"

// Whether the family writes its recurrent states by index (s_write rows), so its serving graph never depends on the
// cache head and is reused when the head moves. Qwen3.5 dense and MoE build their recurrent state through one
// build_conv_state/build_rs path (qwen35.cpp, qwen35moe.cpp); other families keep upstream's view at the head.
inline bool llama_persona_rs_writes_by_row(llm_arch arch) {
    return arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP;
}

// Whether a graph may be reused whatever sequences its ubatch holds. A unified cache has one stream, and a step's
// sequences reach its graph only through per-step inputs (the kv_rows lists and masks, each checked by its own
// can_reuse), so minds taking turns in one pool share the graph (card f3f7b030). With a stream per sequence the
// attention views another stream, and upstream's sequence check stands.
inline bool llama_persona_reuse_ignores_seqs(const llama_cparams & cparams) {
    return cparams.kv_unified;
}
