// Continuum fork (UNIFIED-PAGING.md, "The step view"): one compute serves a step's minds wherever their streams are.
//
// A step's graph views K and V at streams s0..s1 of each layer's root, one stream per member in member order, so the
// members' streams had to be one ascending run of neighbours. Minds on streams 0, 2 and 4 were split into three
// computes, each reading the model's weights again (the M5, qwen35 0.8B hybrid, 3 minds at depth 2000, 2026-12-25
// 06:45Z: 180.6 tok/s side by side, 46.9 two streams apart, 94 graphs against 282).
//
// A paged root is address space read through a page table (llama-kv-cache-pages.cpp), so the same pages can be read
// at a second address for the price of a table entry. Each paged root holds `n_stream` more streams that are never
// memory: the view. Slot j of it is pointed at the pages member j's stream reads, the step's graph views slots
// 0..k-1, and every member is read in place. Nothing of a mind moves or is renamed: her sequence, her stream, her
// cells and her storage are what they were, and her rows are still written at her stream's own cells
// (set_input_k_idxs), which her slot reads because both name the same pages.
//
// A slot is pointed in apply(), after the step's own rows reached their pages, and only when it does not already read
// that stream at the stream's current entries: the same minds stepping again point nothing. The device reads a table
// when the work runs, so a slot changes only once the last work that read the view has landed. The view is therefore
// a resource of the one owner of waiting on the device (llama_device_fences), and a cache that owner was never given
// to has no view: its steps split as before.
//
// Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"

#include "llama-batch.h"
#include "llama-device-fences.h"

namespace {
// whether a step's streams are one ascending run of neighbours, which a view of the root's own streams reads in order
template <typename Stream>
bool in_stream_order(const std::vector<Stream> & strm) {
    for (size_t j = 1; j < strm.size(); ++j) {
        if (uint64_t(strm[j]) != uint64_t(strm[0]) + j) {
            return false;
        }
    }
    return true;
}
} // namespace

// How many slots a cache's view has, decided before its roots are placed: one per stream (a step holds at most every
// stream once) where the cache pages and its cells are its own (a cache sharing another's cells places no ubatch of
// its own). An indexer's cache is one more: it is stepped at its attention's slots (llama-memory-hybrid-idx.cpp), so
// its view is the attention's, slot for slot. Its pooled keys are read by cell of the whole storage, which the
// widened root only extends: no cell of a stream has an address in the view.
uint32_t llama_kv_cache::persona_step_view_slots() const {
    return persona_pages.planned && n_stream > 1 && other == nullptr ? n_stream : 0;
}

// The view's streams of every root of `ctx`: address space after the root's own streams, like them never memory.
void llama_kv_cache::persona_step_view_widen(ggml_context * ctx) const {
    const uint32_t slots = persona_step_view_slots();
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); slots > 0 && t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src == nullptr) {
            t->ne[2] += slots;
            t->nb[3]  = t->nb[2] * size_t(t->ne[2]);
        }
    }
}

// Until a step points it, a slot reads zeros like any page no mind has reached (stream 0's scratch, untouched here).
void llama_kv_cache::persona_step_view_init() {
    persona_pages.view_slots = persona_step_view_slots();
    persona_pages.entries.assign(n_stream, 0);
    persona_pages.view.assign(persona_pages.view_slots, {});
    for (uint32_t j = 0; j < persona_pages.view_slots; ++j) {
        persona_point_pages(n_stream + j, persona_pages.scratch[0]);
    }
}

void llama_kv_cache::persona_fences_with(llama_device_fences * fences) {
    persona_fences = fences;
}

bool llama_kv_cache::persona_step_view() const {
    return persona_pages.view_slots > 0 && persona_fences != nullptr;
}

// Which sequences one ubatch may hold (init_batch's split): in ascending order, the batch's own, and without a view
// only on neighbouring streams in that order, which is all a view of the root's own streams reads. A mind is bound to
// whichever stream was empty (persona_commit_load), so sequence ids that follow each other say nothing of their
// streams: sequences 0 and 1 on streams 2 and 0 are one compute through the view and two without it.
llama_seq_follows llama_kv_cache::persona_seq_follows() const {
    return [this](llama_seq_id last, llama_seq_id next) {
        return next > last && (persona_step_view() || seq_to_stream[next] == seq_to_stream[last] + 1);
    };
}

// find_slot's last word: a step whose streams the root's own order cannot read is viewed at the view's first slots.
// The split never hands a cache without a view such a step (persona_seq_follows).
void llama_kv_cache::persona_step_view_plan(slot_info & sinfo) const {
    if (in_stream_order(sinfo.strm)) {
        return;
    }
    GGML_ASSERT(persona_step_view() && "a ubatch whose streams are out of order needs the step view");
    sinfo.s0 = n_stream;
    sinfo.s1 = n_stream + uint32_t(sinfo.n_stream()) - 1;
}

// Slot j reads the pages member j's stream reads now. A slot already reading that stream at its current entries is
// left alone; any other waits for the last work that read the view, then takes the stream's entries.
void llama_kv_cache::persona_step_view_point(const slot_info & sinfo) {
    if (sinfo.s0 < n_stream) {
        return; // read in place
    }
    GGML_ASSERT(persona_step_view() && sinfo.n_stream() <= persona_pages.view_slots);
    auto & stats  = persona_pages.view_stats;
    bool   landed = false; // the view's last reader, once this step has waited for it
    for (uint32_t j = 0; j < sinfo.n_stream(); ++j) {
        const uint32_t strm = uint32_t(sinfo.strm[j]);
        auto &         slot = persona_pages.view[j];
        if (slot.stream == strm && slot.entries == persona_pages.entries[strm]) {
            continue;
        }
        if (!landed) {
            const uint64_t waits = persona_fences->waits();
            persona_fences->before_cpu_view();
            stats.waited += persona_fences->waits() - waits;
            landed = true;
        }
        persona_point_pages(n_stream + j, *persona_viewed[strm]);
        slot = { strm, persona_pages.entries[strm] };
        ++stats.pointed;
    }
    persona_fences->touching_view(); // this step's graph reads it
    ++stats.steps;
}

// The streams a graph of `ubatch` views: its sequences' own, or the view's slots (the same for every step of as many
// minds, so the graph's reuse never depends on which streams they sit on).
void llama_kv_cache::graph_streams(const llama_ubatch & ubatch, std::vector<uint32_t> & out) const {
    out.clear();
    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        out.push_back(seq_to_stream[ubatch.seq_id_unq[s]]);
    }
    if (persona_step_view() && !in_stream_order(out)) {
        for (uint32_t j = 0; j < out.size(); ++j) {
            out[j] = n_stream + j;
        }
    }
}

llama_step_view_stats llama_kv_cache::persona_step_view_stats() const {
    return persona_pages.view_stats;
}

llama_step_view_stats llama_get_step_view_stats(const llama_context * ctx) {
    const llama_memory_t memory = llama_get_memory(ctx);
    return memory != nullptr ? memory->persona_step_view_stats() : llama_step_view_stats {};
}
