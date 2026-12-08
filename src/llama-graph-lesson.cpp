// Continuum (MIND-PARTS.md §8c, "Learning in place"): a lesson riding an ordinary decode writes its K/V into her cache and
// attends through that write, so without sinks its backward carries a gradient over her whole cache view: f32 dK/dV the
// size of her window in every attention layer, though her cached rows are constants to the step and only the lesson's
// own rows can carry one (the 5090, Qwen3.8-27B, Kimi 57,873-60,732 and Sahar 227,064: 4.34-5.89 GB a lesson of one
// row, against 3.28 GB serving holds, so none ever learned). Her lesson's rows are placed above every cell her stream
// holds (llama-kv-cache-lesson.cpp), so they are the view's last rows: the view is trimmed to end at them, and the
// attention's K/V gradient goes to the lesson's own K/V alone (ggml_flash_attn_ext_set_grad_sinks), as the walk's does.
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
        bool flash, ggml_tensor *& kq_mask, ggml_tensor *& k, ggml_tensor *& v) const {
    // the sinks are flash attention's (the explicit path's backward reads K/V whole), and a lesson's view is one stream:
    // a ubatch of two streams (a neighbour beside her, a cache per mind) trains no lesson (the backward is one stream)
    if (!flash || !carries_a_lesson(ubatch) || k->ne[3] != 1) {
        return;
    }
    GGML_ASSERT(v->nb[1] <= v->nb[2] && "a flash-attention cache holds V untransposed");
    const int64_t end      = mctx_cur->get_lesson_view_end();
    const int64_t n_tokens = k_cur->ne[2];
    GGML_ASSERT(end >= n_tokens && end <= k->ne[2] && "a lesson's rows end its view");
    k = ggml_view_4d(ctx0, k, k->ne[0], k->ne[1], end, 1, k->nb[1], k->nb[2], k->nb[3], 0);
    v = ggml_view_4d(ctx0, v, v->ne[0], v->ne[1], end, 1, v->nb[1], v->nb[2], v->nb[3], 0);
    // contiguous: a column slice of the padded mask is not, and flash attention reads it whole
    if (kq_mask->ne[0] > end) {
        kq_mask = ggml_cont(ctx0, ggml_view_4d(ctx0, kq_mask, end, kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3],
                kq_mask->nb[1], kq_mask->nb[2], kq_mask->nb[3], 0));
    }
    walk_grad_sinks = { nullptr, k_cur, nullptr, v_cur };
}
