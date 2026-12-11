// Continuum (MIND-PARTS.md §8c, "Learning in place"): a lesson riding an ordinary decode writes its K/V into her cache and
// attends through that write, so without sinks its backward carries a gradient over her whole cache view: f32 dK/dV the
// size of her window in every attention layer, though her cached rows are constants to the step and only the lesson's
// own rows can carry one (the 5090, Qwen3.8-27B, Kimi 57,873-60,732 and Sahar 227,064: 4.34-5.89 GB a lesson of one
// row, against 3.28 GB serving holds, so none ever learned). Her lesson's rows are placed above every cell her stream
// holds (llama-kv-cache-lesson.cpp), so they are the last of her cells the view reads, only empty masked cells after
// them to its pad, and the attention's K/V gradient goes to the lesson's own K/V alone (ggml_flash_attn_ext_set_grad_sinks,
// the pad as its tail, ggml_flash_attn_ext_set_grad_tail), as the walk's does.
// What the step computes is unchanged: the mask still chooses what her rows attend to.
#include "llama-graph.h"

#include "llama-batch.h"
#include "llama-kv-cache.h"

#include "ggml.h"

// whether a ubatch carries a lesson: a labelled row (the same rows llama_kv_cache::lesson_on_top places on top)
static bool carries_a_lesson(const llama_ubatch & ubatch) {
    if (ubatch.label == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.label[i] >= 0) {
            return true;
        }
    }
    return false;
}

void llm_graph_context::train_lesson_sinks(const llama_kv_cache_context * mctx_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
        bool flash, const ggml_tensor * k, const llm_attn_mask & attn, const llm_attn_mask & back) const {
    // the sinks are flash attention's (the explicit path's backward reads K/V whole), and a lesson's view is one stream:
    // a ubatch of two streams (a neighbour beside her, a cache per mind) trains no lesson (the backward is one stream)
    if (!flash || !carries_a_lesson(ubatch) || k->ne[3] != 1) {
        return;
    }
    const int64_t n_tokens = k_cur->ne[2];
    if (attn.rows != nullptr && back.raw == nullptr) {
        // THROUGH HER LIST (cparams.fa_back_rows): the backward reads the keys serving's forward reads, her cells in the
        // list's order, by the forward's own mask. Her lesson's rows are the list's last entries before its pad, so the
        // sinks and the tail are the list's, and the step's cost follows her rows: in a pool the dense mask spanned
        // every mind's cells (the M5, 2026-12-11: one labelled row, 10 steps, 15.3 s).
        const int64_t listed = mctx_cur->get_lesson_list_end(ubatch, (uint32_t) attn.rows->ne[0]);
        GGML_ASSERT(listed >= n_tokens && listed <= attn.rows->ne[0] && "a lesson's rows end her list");
        walk_grad_tail  = (int32_t) (attn.rows->ne[0] - listed);
        walk_grad_sinks = { nullptr, k_cur, nullptr, v_cur };
        return;
    }
    const int64_t end      = mctx_cur->get_lesson_view_end();
    GGML_ASSERT(end >= n_tokens && end <= k->ne[2] && "a lesson's rows end her stream's cells");
    // the forward is serving's: a backend picks its attention kernels by the keys it reads (CUDA by n_kv % 256, fattn.cu),
    // so the lesson reads the view padded as serving pads it, and her gathered cells (kv_rows) where serving gathers
    // them. The 5090 read a lesson's forward 0.244 apart from serving's through a view trimmed to her end (e0054d5cd),
    // and 0.224 through the whole view where serving read her gathered cells (e248d6f57; 0 in every layout with
    // LLAMA_KV_ROWS_DISABLE=1, Codex). The backward reads the padded view whole by its dense mask, the cells after her
    // rows empty and masked: it computes them with hers and drops them.
    walk_grad_tail = (int32_t) (k->ne[2] - end);
    walk_back_mask = back.raw;
    walk_grad_sinks = { nullptr, k_cur, nullptr, v_cur };
}
