// Continuum: what each memory needs to carry a training batch, and what it refuses, kept beside the memories so
// upstream's files merge without touching them.
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"

#include "llama-batch.h"
#include "llama-memory-hybrid.h"

bool llama_memory_hybrid::seq_rm_attention(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}


const char * llama_kv_cache::training_error(const llama_batch & batch, bool flash_attn) const {
    if (!supports_row_gradients()) {
        return "cache row indices exceed the backward gather's index range";
    }
    // the flash-attention backward reads one stream: a training batch may touch only one (a serving
    // context with a stream per slot learns on one slot's stream at a time)
    if (flash_attn && get_n_stream() != 1) {
        int64_t stream = -1;
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            for (int32_t k = 0; k < (batch.n_seq_id ? batch.n_seq_id[i] : 1); ++k) {
                const llama_seq_id sq = batch.seq_id ? batch.seq_id[i][k] : 0;
                const int64_t st = seq_to_stream[sq];
                if (stream >= 0 && st != stream) {
                    return "a training batch with flash attention may touch one cache stream: this one spans several";
                }
                stream = st;
            }
        }
    }
    return nullptr;
}

// the indexer is a side buffer over the attention cells, so it is cut where they are, and its pools regroup from the
// cut (a reply that cut only the attention left the indexer's layout naming cells the attention had given away:
// GGML_ASSERT(r >= 0) in the kpool state on the reply's first row, the M5, 2026-12-11)
bool llama_memory_hybrid_idx::seq_rm_attention(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        if (!mem_idx->seq_rm(seq_id, p0, p1)) {
            return false;
        }
        mem_idx_stale_set(seq_id, stale);
    }
    return llama_memory_hybrid::seq_rm_attention(seq_id, p0, p1);
}

const char * llama_memory_hybrid_idx::training_error(const llama_batch & batch, bool flash_attn) const {
    // the indexer's keys only rank (an I32 top-k builds the attention's mask), so no gradient reaches its cache:
    // a lesson on it is a lesson on the attention and recurrent memories under it (ggml_backward_mark)
    return llama_memory_hybrid::training_error(batch, flash_attn);
}
