// Continuum (MIND-PARTS.md §8c, "Learning in place"): a lesson's rows are placed above every cell her stream holds,
// contiguous, so they are the last rows its attention's view reads. The backward's gradient sinks then need only them
// (ggml_flash_attn_ext_set_grad_sinks, llama-graph-train.cpp): no K/V gradient the size of her window exists. Kept
// beside llama-kv-cache.cpp so upstream's cache merges without touching it; one hook in find_slot.
//
// Placement only: the cells a lesson's rows attend to are chosen by the mask (her sequence, by position), exactly as
// before, so what a lesson computes is unchanged; only where its rows land is.
#include "llama-kv-cache.h"

#include "llama-batch.h"
#include "llama-impl.h"

// true when sequence `s` of `ubatch` (its `n_tokens` rows, from s * n_tokens) carries a lesson's labelled rows: `idxs`
// then holds the cells [top, top + n_tokens) above every used cell of her stream, or stays short when the cells above
// her top cannot hold them (no slot: the decode refuses, as a full cache does). false: not a lesson, the search
// places the rows as it always has.
bool llama_kv_cache::lesson_on_top(const llama_ubatch & ubatch, uint32_t s, uint32_t n_tokens, const llama_kv_cells & cells, std::vector<uint32_t> & idxs) const {
    if (ubatch.label == nullptr) {
        return false;
    }
    bool lesson = false;
    for (uint32_t i = s*n_tokens; i < (s + 1)*n_tokens; ++i) {
        lesson |= ubatch.label[i] >= 0;
    }
    if (!lesson) {
        return false;
    }
    const uint32_t top = cells.used_max_p1();
    if (top + n_tokens > cells.size()) {
        LLAMA_LOG_WARN("%s: a lesson of %u rows does not fit above her top cell %u of %u\n", __func__, n_tokens, top, cells.size());
        return true;
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        idxs.push_back(top + i); // above used_max_p1 every cell is empty
    }
    return true;
}

// The end of the view a lesson's attention reads: her stream's top cell, the last of the lesson's rows once its ubatch
// is applied (one stream: a lesson's view is one mind's). Unpadded, so the lesson's K/V are the view's last rows.
uint32_t llama_kv_cache::lesson_view_end(const slot_info & sinfo) const {
    GGML_ASSERT(sinfo.n_stream() == 1 && "a lesson's view is one stream");
    const uint32_t end = v_cells[sinfo.strm[0]].used_max_p1();
    // the gradient sinks take the view's last rows as the lesson's (llama-graph-lesson.cpp): rows placed anywhere else
    // would train on another mind's cells, so a placement that is not contiguous on top is refused here, loudly
    const auto & idxs = sinfo.idxs[0];
    for (size_t i = 0; i < idxs.size(); ++i) {
        GGML_ASSERT(idxs[i] == end - idxs.size() + i && "a lesson's rows are the top cells of her stream");
    }
    return end;
}

uint32_t llama_kv_cache_context::get_lesson_view_end() const {
    // a measure prices a lesson ending at its own rows: its slot info is a dummy, and the cache's top is serving's
    if (reserve_rows > 0) {
        return std::min<uint32_t>(reserve_rows, n_kv);
    }
    return kv->lesson_view_end(sinfos[i_cur]);
}
