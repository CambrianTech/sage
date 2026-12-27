// Continuum fork (CONTINUUM-ENGINE section 6, "The pool is the page table"): a prefix two minds hold in common is held
// once. `her` empty sequence takes the donor's attention cells up to a checkpoint by reference (upstream's seq_cp inside
// the pool's one stream: her sequence joins the cells, no byte moves) and the checkpoint's recurrent rows in a free cell
// of her own, so she stands at the checkpoint's position however far the donor has decoded past it. The checkpoint must
// be one the donor's cells still hold, uncut at or below it (the same test a rewind makes), so her rows are never set
// beside cells they were not computed from. Everything is checked before anything is written. Kept in its own file so
// upstream's memories merge without touching it.
#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-persona.h"

llama_persona_move llama_kv_cache::persona_check_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) const {
    if (her < 0 || (size_t) her >= seq_to_stream.size() || her == donor) {
        return llama_persona_move::invalid_seq;
    }
    // the donor still holds the cells the checkpoint was taken from, uncut at or below it
    // (`lent`: a sibling already reads pages below this head; the cells are still the checkpoint's)
    const llama_persona_move held = persona_check_rewind(donor, head);
    if (held != llama_persona_move::done && held != llama_persona_move::lent) {
        return held;
    }
    if (v_cells[seq_to_stream[her]].seq_pos_max(her) >= 0) {
        return llama_persona_move::seq_holds_state;
    }
    // a stream per sequence: her stream takes the donor's rows by copy (llama-kv-cache-share-streams.cpp)
    return persona_pool() ? llama_persona_move::done : persona_check_share_streams(donor, her, head.pos, slot.share, true);
}

void llama_kv_cache::persona_commit_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) {
    if (persona_pool()) {
        seq_cp(donor, her, 0, head.pos + 1); // one stream: her sequence joins the donor's cells, no byte moves
        return;
    }
    if (slot.refused || !persona_copy_share_streams(donor, her, slot.share, *slot.pending)) {
        slot.refused = true; // nothing of hers is published
        return;
    }
    persona_publish_share_streams(her, slot.share);
}

llama_persona_move llama_memory_recurrent::persona_check_share_rows(llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) const {
    if (her < 0 || (uint32_t) her >= size || (uint32_t) her >= n_seq_max) {
        return llama_persona_move::invalid_seq;
    }
    if (!head.taken) {
        return llama_persona_move::no_checkpoint;
    }
    if (cells[her].tail >= 0) {
        return llama_persona_move::seq_holds_state;
    }
    if (head.rs_layout != persona_layout()) {
        return llama_persona_move::layout_mismatch;
    }
    const auto & rs = head.rs;
    slot.cell = -1;
    if (!rs.has_state) {
        return llama_persona_move::done;
    }
    if (rs.rs_idx > n_rs_seq || rs.rs_max > n_rs_seq || rs.rs_pend > n_rs_seq + 1 || (!rs_replay && rs.rs_pend > 0)) {
        return llama_persona_move::invalid_rollback;
    }
    if (!persona_rows_whole(rs.rows)) {
        return llama_persona_move::layout_mismatch;
    }
    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].is_empty() && cells[i].pos < 0) {
            slot.cell = (int32_t) i;
            // her cell's sequence-set node is reserved here, so the commit inserts it without allocating
            try {
                std::set<llama_seq_id> node_source { her };
                slot.node = node_source.extract(node_source.begin());
            } catch (const std::bad_alloc &) {
                return llama_persona_move::out_of_memory;
            }
            return llama_persona_move::done;
        }
    }
    return llama_persona_move::no_free_cell;
}

void llama_memory_recurrent::persona_commit_share_rows(llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) {
    const auto & rs = head.rs;
    if (!rs.has_state) {
        return;
    }
    const int32_t cell_id = slot.cell;
    const uint32_t n_groups = persona_groups();
    const std::vector<ggml_tensor *> & own = persona_tensors();
    for (size_t i = 0; i < own.size(); ++i) {
        ggml_tensor * dst = own[i];
        if (dst == nullptr || rs.rows[i].empty()) {
            continue;
        }
        const size_t row = ggml_row_size(dst->type, dst->ne[0]);
        for (uint32_t g = 0; g < n_groups; ++g) {
            ggml_backend_tensor_set(dst, rs.rows[i].data() + g * row, (size_t) (g * size + cell_id) * dst->nb[1], row);
        }
    }
    auto & cell = cells[cell_id];
    cell.pos     = rs.pos;
    cell.src     = cell_id;
    cell.src0    = cell_id;
    cell.rs_pend = rs.rs_pend;
    cell.rs_max  = rs.rs_max;
    cell.rs_rep  = 0;
    cell.seq_id.insert(std::move(slot.node));
    cells[her].tail = cell_id;
    rs_idx[her] = rs.rs_idx;
    used += 1;
}

llama_persona_move llama_memory_hybrid::persona_check_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) const {
    const llama_persona_move attn = mem_attn->persona_check_share(donor, her, head, slot);
    return attn != llama_persona_move::done ? attn : mem_recr->persona_check_share_rows(her, head, slot);
}

void llama_memory_hybrid::persona_commit_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) {
    mem_attn->persona_commit_share(donor, her, head, slot);
    if (slot.refused) {
        return; // a row copy was refused: her attention holds nothing, so her recurrent rows are not set beside it
    }
    mem_recr->persona_commit_share_rows(her, head, slot);
}

// A sparse-attention memory keeps one indexer key a position beside the attention's cells (same size, streams and
// slots, so cell j is one token in both): her sequence joins the donor's indexer cells below the head as it joins
// the attention's, by reference, and her pools are regrouped over them (persona_layout_share).
llama_persona_move llama_memory_hybrid_idx::persona_check_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) const {
    const llama_persona_move hybrid = llama_memory_hybrid::persona_check_share(donor, her, head, slot);
    if (hybrid != llama_persona_move::done || mem_idx == nullptr) {
        return hybrid;
    }
    if (donor < 0 || donor >= LLAMA_MAX_SEQ || her >= LLAMA_MAX_SEQ) {
        return llama_persona_move::invalid_seq;
    }
    if (mem_idx->seq_pos_max(her) >= 0) {
        return llama_persona_move::seq_holds_state;
    }
    // the donor's indexer keys run through the head from where her attention starts
    if (mem_idx->seq_pos_max(donor) < head.pos || mem_idx->seq_pos_min(donor) != get_mem_attn()->seq_pos_min(donor)) {
        return llama_persona_move::checkpoint_stale;
    }
    // a stream per sequence: her indexer stream takes the donor's keys by copy, as her attention does
    return mem_idx->persona_pool() ? llama_persona_move::done : mem_idx->persona_check_share_streams(donor, her, head.pos, slot.share_idx, false); // keys are copied: her regroup writes them
}

void llama_memory_hybrid_idx::persona_commit_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) {
    if (mem_idx != nullptr && !mem_idx->persona_pool()) {
        // her keys are copied first and published last: a copy refused anywhere, the indexer's or the attention's,
        // leaves no cache of hers holding the head, so the share can be asked again (Codex on bc2f58ec8d)
        slot.refused = !mem_idx->persona_copy_share_streams(donor, her, slot.share_idx, *slot.pending);
        if (slot.refused) {
            return;
        }
    }
    llama_memory_hybrid::persona_commit_share(donor, her, head, slot);
    if (mem_idx != nullptr && !slot.refused) {
        if (mem_idx->persona_pool()) {
            mem_idx->seq_cp(donor, her, 0, head.pos + 1);
        } else {
            mem_idx->persona_publish_share_streams(her, slot.share_idx);
        }
        persona_layout_share(donor, her, head.pos + 1);
    }
}

llama_persona_move llama_context::persona_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head) {
    if (!memory) {
        return llama_persona_move::unsupported;
    }
    persona_copies_ready(); // between streams her rows move by copy: the copier exists before the first move
    fences.before_cpu(donor, llama_device_access::reads); // the donor's queued work lands before her cells are read as another's
    fences.before_cpu(her, llama_device_access::writes);
    llama_persona_slot slot;
    slot.pending = &persona_share_pending;
    const llama_persona_move checked = memory->persona_check_share(donor, her, head, slot);
    if (checked != llama_persona_move::done) {
        return checked; // refused before anything is written
    }
    memory->persona_commit_share(donor, her, head, slot);
    // the row copies of a head shared between streams: sealed once, and landed before either stream is touched again.
    // On a device that queues them this is a wait, here and not yet at the completion owner (Codex's, with CUDA).
    persona_share_pending.seal();
    persona_share_pending.settle();
    persona_moved();
    return slot.refused ? llama_persona_move::copy_refused : llama_persona_move::done;
}

int32_t llama_persona_share(llama_context * ctx, llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint * head) {
    return (int32_t) ctx->persona_share(donor, her, head->blocks);
}
