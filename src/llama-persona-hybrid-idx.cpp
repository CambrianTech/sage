// Continuum fork (CONTINUUM-ENGINE 4.14): a persona move on a memory with an indexer (llama_memory_hybrid_idx, qwen4exp,
// glm5-next) carries her attention and recurrent state as the hybrid does, and her indexer keys through the same KV
// mover (that cache fills her blocks' `idx`, llama_kv_cache::persona_moves). Her pooled layout is keyed by sequence and
// built from the indexer's cells, so after a move it is staled from her first position and her next ubatch regroups her
// pools from the cells she brought. Without this her keys stayed behind and that ubatch found none of her positions
// (GGML_ASSERT(r >= 0) in kpool_build_state). Kept in its own file so upstream's memory merges without touching it.
#include "llama-memory-hybrid-idx.h"
#include "llama-device-fences.h"
#include "llama-kv-cache.h"
#include "llama-persona-view.h"

llama_persona_move llama_memory_hybrid_idx::persona_prepare(llama_persona_blocks & blocks) const {
    const llama_persona_move both = llama_memory_hybrid::persona_prepare(blocks);
    return both != llama_persona_move::done || mem_idx == nullptr ? both : mem_idx->persona_prepare(blocks);
}

llama_persona_move llama_memory_hybrid_idx::persona_check_save(llama_seq_id seq_id, llama_persona_blocks & out) const {
    const llama_persona_move both = llama_memory_hybrid::persona_check_save(seq_id, out);
    return both != llama_persona_move::done || mem_idx == nullptr ? both : mem_idx->persona_check_save(seq_id, out);
}

llama_persona_move llama_memory_hybrid_idx::persona_check_load(llama_seq_id seq_id, uint32_t stream,
                                                              const llama_persona_blocks & in, llama_persona_slot & slot) const {
    const llama_persona_move both = llama_memory_hybrid::persona_check_load(seq_id, stream, in, slot);
    return both != llama_persona_move::done || mem_idx == nullptr ? both : mem_idx->persona_check_load(seq_id, stream, in, slot);
}

llama_device_access llama_memory_hybrid_idx::persona_save_access(llama_seq_id seq_id, const llama_persona_blocks & out) const {
    const llama_device_access both = llama_memory_hybrid::persona_save_access(seq_id, out);
    return mem_idx == nullptr ? both : llama_device_access_max(both, mem_idx->persona_save_access(seq_id, out));
}

llama_device_access llama_memory_hybrid_idx::persona_load_access(const llama_persona_blocks & in) const {
    const llama_device_access both = llama_memory_hybrid::persona_load_access(in);
    return mem_idx == nullptr ? both : llama_device_access_max(both, mem_idx->persona_load_access(in));
}

void llama_memory_hybrid_idx::persona_copy_with(const llama_persona_copier * copier) {
    llama_memory_hybrid::persona_copy_with(copier);
    if (mem_idx != nullptr) {
        mem_idx->persona_copy_with(copier);
    }
}

// The step view (llama-kv-cache-step-view.cpp): the indexer's cache is stepped at the attention's own slot infos
// (init_batch), so a step viewed by one is viewed by both, slot for slot, or by neither: where their views differ
// (one of them does not page) neither is given the fences, and the split keeps its steps on neighbouring streams.
void llama_memory_hybrid_idx::persona_fences_with(llama_device_fences * fences) {
    persona_fences = fences;
    get_mem_recr()->persona_fences_with(fences);
    if (mem_idx != nullptr && mem_idx->persona_step_view_slots() != get_mem_attn()->persona_step_view_slots()) {
        return;
    }
    get_mem_attn()->persona_fences_with(fences);
    if (mem_idx != nullptr) {
        mem_idx->persona_fences_with(fences);
    }
}

// A sequence edited since its pools were last pooled is re-pooled by the next ubatch, whoever's it is: that graph
// reads her keys and writes her pooled keys, so it is her work too, and her park waits for it.
void llama_memory_hybrid_idx::persona_fence_repooled(llama_seq_id seq_id) const {
    if (persona_fences != nullptr) {
        persona_fences->touching_also(seq_id);
    }
}

void llama_memory_hybrid_idx::persona_commit_save(llama_seq_id seq_id, llama_persona_blocks & out) {
    llama_memory_hybrid::persona_commit_save(seq_id, out);
    if (mem_idx != nullptr) {
        mem_idx->persona_commit_save(seq_id, out);
        persona_layout_take(seq_id, out.idx_layout); // her layout and its pending stale position leave with her
        mem_idx_stale_set(seq_id, -1); // the sequence id she leaves holds no cells: its layout is regrouped from none
    }
}

void llama_memory_hybrid_idx::persona_commit_load(llama_seq_id seq_id, llama_persona_slot & slot, llama_persona_blocks & in) {
    llama_memory_hybrid::persona_commit_load(seq_id, slot, in);
    if (mem_idx != nullptr) {
        mem_idx->persona_commit_load(seq_id, slot, in);
        // her own layout where her cells are where it names them (a viewed swap renumbers none); otherwise her pools
        // regroup from the cells she brought, never another mind's layout
        if (!persona_layout_give(seq_id, in.idx_layout)) {
            mem_idx_stale_set(seq_id, -1);
        }
    }
}

// her indexer keys past the checkpoint are cut as her attention is, and her pools regrouped from that position on
void llama_memory_hybrid_idx::persona_commit_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in) {
    llama_memory_hybrid::persona_commit_rewind(seq_id, in);
    if (mem_idx != nullptr) {
        mem_idx_stale_set(seq_id, mem_idx_stale_pos(seq_id, in.pos + 1));
        mem_idx->seq_rm(seq_id, in.pos + 1, -1);
    }
}

// Her storage: the hybrid's run (attention, then recurrent), then her indexer keys at a page boundary. The indexer
// caches one cell a position as the attention does, so a mind's rows are the same number in both. On a stream of her
// own the indexer cache pages as the attention does (llama-kv-cache-pages.cpp), so her keys are viewed in place too.
namespace {
// The indexer pools keys within rows, but its cache has the same cell capacity
// as attention. Each cache computes its own byte strides from that row count.
struct indexed_storage {
    size_t offset = 0;
    size_t total  = 0;

    indexed_storage(size_t hybrid, const llama_kv_cache * keys, std::optional<llama_persona_view::plane_pitch> pitch) {
        // No single-device mapping (for example, keys split across devices):
        // move the index rows inline, as persona_check_save and read_record do.
        // A refused *pitch* on otherwise mappable keys must still refuse the quote.
        const size_t bytes = keys ? keys->persona_storage_bytes(pitch) : 0;
        if (!keys || (!bytes && (!pitch || !keys->persona_storage_bytes()))) {
            total = hybrid;
            return;
        }
        offset = llama_persona_view::after(hybrid);
        if (hybrid && bytes && offset >= hybrid && bytes <= SIZE_MAX - offset) {
            total = offset + bytes;
        }
    }
};
} // namespace

size_t llama_memory_hybrid_idx::persona_storage_bytes(std::optional<llama_persona_view::plane_pitch> pitch) const {
    return persona_extents(pitch).mapped;
}

llama_memory_i::storage_extents llama_memory_hybrid_idx::persona_extents(std::optional<llama_persona_view::plane_pitch> pitch) const {
    const size_t hybrid = llama_memory_hybrid::persona_storage_bytes(pitch);
    return {hybrid, indexed_storage(hybrid, mem_idx.get(), pitch).total};
}

// Viewed where both of her K/V caches are: her attention (the hybrid's answer) and her indexer keys.
bool llama_memory_hybrid_idx::persona_storage_viewable() const {
    return llama_memory_hybrid::persona_storage_viewable() && (mem_idx == nullptr || mem_idx->persona_storage_viewable());
}

// her indexer keys page as her attention does, so each part answers for its own reserve (both asked, never one)
bool llama_memory_hybrid_idx::persona_reserve_outgrown() {
    const bool attn = llama_memory_hybrid::persona_reserve_outgrown();
    const bool idx  = mem_idx != nullptr && mem_idx->persona_reserve_outgrown();
    return attn || idx;
}

bool llama_memory_hybrid_idx::persona_pool_set_rows(uint32_t rows) {
    const uint32_t before = persona_pool_rows();
    if (!llama_memory_hybrid::persona_pool_set_rows(rows)) {
        return false;
    }
    if (mem_idx != nullptr && !mem_idx->persona_pool_set_rows(rows)) {
        if (before > 0) {
            llama_memory_hybrid::persona_pool_set_rows(before); // both or neither: her two parts hold the same rows
        }
        return false;
    }
    return true;
}

llama_persona_move llama_memory_hybrid_idx::persona_attach_storage(llama_persona_blocks & blocks, void * base, size_t bytes) const {
    const auto pitch = blocks.kv.storage.pitch;
    const indexed_storage layout(llama_memory_hybrid::persona_storage_bytes(pitch), mem_idx.get(), pitch);
    const size_t at = layout.offset;
    if (base == nullptr || !layout.total || bytes < layout.total) {
        return base == nullptr ? llama_persona_move::unsupported : llama_persona_move::layout_mismatch;
    }
    if (!at) {
        return llama_memory_hybrid::persona_attach_storage(blocks, base, bytes);
    }
    blocks.idx_layout.drop(); // new storage under her: whatever layout she kept named the old rows
    const llama_persona_move attached = llama_memory_hybrid::persona_attach_storage(blocks, base, at);
    if (attached != llama_persona_move::done) {
        return attached;
    }
    blocks.idx.storage.pitch = pitch;
    const llama_persona_move keys = mem_idx->persona_attach_storage(blocks, static_cast<char *>(base) + at, layout.total - at);
    if (keys != llama_persona_move::done) {
        blocks.kv.storage = llama_kv_storage {};
        blocks.rs.storage = {};
        blocks.idx.storage.pitch.reset();
    }
    return keys;
}

// Her oldest rows by range (llama-kv-cache-pool.cpp, tiles): her attention rows and her indexer keys are cut at the
// same position, rounded down to a whole pool of the indexer so no pool of hers is half in, and her pooled layout is
// regrouped from the cells she has in the pool after either move.
static llama_pos whole_pools(llama_pos pos, uint32_t kpool) {
    return kpool > 1 ? pos - pos % (llama_pos) kpool : pos;
}

llama_persona_move llama_memory_hybrid_idx::persona_pool_save_below(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & out) {
    pos = whole_pools(pos, hparams_idx.indexer_kpool);
    const llama_persona_move rows = llama_memory_hybrid::persona_pool_save_below(seq_id, pos, out);
    if (rows != llama_persona_move::done || mem_idx == nullptr) {
        return rows;
    }
    const llama_persona_move keys = mem_idx->persona_pool_save_below(seq_id, pos, out);
    out.idx_layout.drop(); // her rows below pos left: a kept layout no longer names them
    mem_idx_stale_set(seq_id, -1);
    return keys;
}

llama_persona_move llama_memory_hybrid_idx::persona_pool_load_from(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & in) {
    pos = whole_pools(pos, hparams_idx.indexer_kpool);
    const llama_persona_move rows = llama_memory_hybrid::persona_pool_load_from(seq_id, pos, in);
    if (rows != llama_persona_move::done || mem_idx == nullptr) {
        return rows;
    }
    const llama_persona_move keys = mem_idx->persona_pool_load_from(seq_id, pos, in);
    in.idx_layout.drop(); // her rows were replaced from pos: a kept layout no longer holds
    mem_idx_stale_set(seq_id, -1);
    return keys;
}

// The most pools the indexer cache can hold at once, over every sequence: what the selection's score list is reserved
// for. A stream per sequence holds kv_size cells each, so n_seq_max streams of kv_size/kpool pools. One stream every
// sequence shares (a unified cache, the persona pool) holds kv_size cells in all: kv_size/kpool whole pools, and each
// sequence at most one partial pool beside them. Counted per sequence there, Qwen4 at a 1,048,576-cell pool of 20
// minds reserved the list twenty times over: 89,662 MiB of Metal against 21,642 at one (pool_quote, the M5, 2026-12-11
// 22:2xZ), and creation was refused asking 78,424,251,968 bytes of compute (22:11Z).
// A paged cache holds kv_size as address space: its pools are counted over the rows its minds have reached (the
// attention's reserve, llama-kv-cache-pages.cpp), or a 1M window's 262,144 pools were scored by each of a ubatch's
// 2,048 tokens, 2 GiB of f32 a stream (the M5, 2026-12-16 05:1xZ: Metal compute 3,867 MiB at one stream, 7,466 at two).
uint32_t llama_memory_hybrid_idx::kpool_count_max() const {
    const auto *   idx   = get_mem_idx();
    const uint64_t whole = idx->persona_reserve_n_kv(idx->get_size()) / get_kpool();
    const uint64_t max   = idx->get_n_stream() == 1
        ? whole + idx->get_n_seq_max()
        : whole * idx->get_n_seq_max();
    GGML_ASSERT(max <= UINT32_MAX - 64);
    return (uint32_t) max;
}

// The pools a planned graph scores and writes. A step's are its own sequence's: the whole pools up to its last row, and
// of those only the ones its rows touch are written, as a decoded step counts them (kpool_build_sizes). Counted over the
// cache, a lesson was priced for 256 pools before its context was read and stepped with 2,240 (the M5, 2026-12-25, an
// eight-layer Qwen4: 102.4 MiB asked of 87.5 quoted). No one step: every pool the cache holds or may hold, all written.
llama_memory_hybrid_idx::kpool_plan llama_memory_hybrid_idx::kpool_planned(const llama_planned_step & step, uint32_t held) const {
    if (step.held == 0) {
        const uint32_t pools = std::max(held, kpool_count_max());
        return { pools, pools };
    }
    const uint32_t pools = step.end / get_kpool();
    return { pools, std::min(pools, step.rows / get_kpool() + 1) };
}
