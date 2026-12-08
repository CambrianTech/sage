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
// then holds the last n_tokens cells of the padded view above every used cell of her stream, or stays short when the cells above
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
    // they end where the view is padded to (n_kv_pad, as get_n_kv pads a live step): a device's attention reads a
    // padded length (CUDA's flash attention: an unpadded view broke forward parity and priced 262,143 at 1.25 GB against
    // 169 MB at 262,144, Codex 2026-12-08), and the rows between her top and the lesson's first are empty, so masked
    const uint32_t top = cells.used_max_p1();
    const uint32_t end = std::min<uint32_t>(GGML_PAD(top + n_tokens, n_kv_pad), cells.size());
    if (end < top + n_tokens) {
        LLAMA_LOG_WARN("%s: a lesson of %u rows does not fit above her top cell %u of %u\n", __func__, n_tokens, top, cells.size());
        return true;
    }
    for (uint32_t i = end - n_tokens; i < end; ++i) {
        idxs.push_back(i); // above used_max_p1 every cell is empty
    }
    return true;
}

// The end of the view a lesson's attention reads: her stream's top cell, the last of the lesson's rows once its ubatch
// is applied (one stream: a lesson's view is one mind's). Padded by placement (lesson_on_top), so the lesson's K/V are
// the view's last rows at the length the device's attention reads.
uint32_t llama_kv_cache::lesson_view_end(const slot_info & sinfo) const {
    GGML_ASSERT(sinfo.n_stream() == 1 && "a lesson's view is one stream");
    return v_cells[sinfo.strm[0]].used_max_p1();
}

uint32_t llama_kv_cache_context::get_lesson_view_end() const {
    // a measure prices a lesson ending at its own rows: its slot info is a dummy, and the cache's top is serving's
    if (reserve_rows > 0) {
        return std::min<uint32_t>(GGML_PAD(reserve_rows, llama_kv_cache::n_kv_pad), n_kv);
    }
    return kv->lesson_view_end(sinfos[i_cur]);
}
