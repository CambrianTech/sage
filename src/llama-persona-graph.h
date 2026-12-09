#pragma once
// Continuum fork: the persona engine's rules for when a serving graph may be reused, kept out of upstream's graph
// files so each sync merges clean. Upstream's functions call these by name.

#include "llama-arch.h"

// Whether the family writes its recurrent states by index (s_write rows), so its serving graph never depends on the
// cache head and is reused when the head moves. Qwen3.5 dense and MoE build their recurrent state through one
// build_conv_state/build_rs path (qwen35.cpp, qwen35moe.cpp); other families keep upstream's view at the head.
inline bool llama_persona_rs_writes_by_row(llm_arch arch) {
    return arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE;
}
