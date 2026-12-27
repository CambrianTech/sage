// Continuum: a mind's KV moves (CONTINUUM-ENGINE 4.14): her stream's rows saved, loaded, checkpointed and
// rewound as one unit, kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>
#include <stdexcept>

static bool cells_prepared(const llama_kv_cells & cells, uint32_t size) {
    return cells.size() == size && cells.get_used() == 0 && !cells.get_has_shift();
}

// A rows identity for a stream to remember whose rows it was loaded from (never 0, never reused in a process).
static uint64_t next_rows_id() {
    static std::atomic<uint64_t> next { 1 };
    return next.fetch_add(1, std::memory_order_relaxed);
}

void llama_kv_cache::persona_copy_with(const llama_persona_copier * copier) {
    persona_copier = copier;
}

void llama_kv_cache::persona_written(const slot_info & sinfo) {
    persona_reach_written(sinfo); // the pages these rows land in are her storage's before the graph writes them
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const uint32_t strm = sinfo.strm[s];
        if (strm >= persona_kept.size() || sinfo.idxs[s].empty()) {
            continue; // no stream was loaded from stored rows: nothing to cut
        }
        persona_kept[strm].written(sinfo.idxs[s]);
    }
}

void llama_kv_cache::persona_rewritten(uint32_t strm) {
    for (uint32_t s = 0; s < persona_kept.size(); ++s) {
        if (strm >= n_stream || s == strm) {
            persona_kept[s].clear();
        }
    }
}

// The stream's own row copies of one layer tensor, skipping the rows `kept` says it already holds: [0, lo) and
// [hi, n_rows), each `move(offset, size)` in bytes.
template <typename Move>
static void outside_kept(const llama_persona_kept::range & kept, uint32_t n_rows, size_t row, Move && move) {
    const uint32_t lo = std::min(kept.lo, n_rows);
    const uint32_t hi = std::max(lo, std::min(kept.hi, n_rows));
    if (lo > 0) {
        move(size_t(0), size_t(lo) * row);
    }
    if (n_rows > hi) {
        move(size_t(hi) * row, size_t(n_rows - hi) * row);
    }
}

// Every layer's copy runs on its device's queue: the CPU touches no byte of the stream when she moves.
static bool all_queued(const llama_persona_copier * copier, const std::vector<ggml_tensor *> & tensors) {
    if (copier == nullptr) {
        return false;
    }
    for (const ggml_tensor * t : tensors) {
        if (t != nullptr && !copier->queues(t)) {
            return false;
        }
    }
    return true;
}

// this memory's attention layout: what her rows' sizes and meaning depend on
static uint64_t kv_layout_mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3ull; }

uint64_t llama_kv_cache::compute_persona_layout(bool with_size) const {
    uint64_t h = kv_layout_mix(0xcbf29ce484222325ull, layers.size());
    // the stream size is part of a live move's layout; a file restores into any stream her rows fit
    h = with_size ? kv_layout_mix(h, get_size()) : h;
    for (const auto & layer : layers) {
        h = kv_layout_mix(h, layer.il);
        h = kv_layout_mix(h, layer.k ? (uint64_t) layer.k->type : 0xffu);
        h = kv_layout_mix(h, layer.k ? (uint64_t) layer.k->ne[0] : 0);
        h = kv_layout_mix(h, layer.v ? (uint64_t) layer.v->type : 0xffu);
        h = kv_layout_mix(h, layer.v ? (uint64_t) layer.v->ne[0] : 0);
    }
    return h;
}

// Continuum fork: a persona move copies one sequence's own stream, so it needs every stream to belong to
// exactly one sequence. That holds with a stream per sequence, and with one stream and one sequence (the
// Core's context: the mind swapped in holds the whole of it). It does not hold for one stream shared by
// several sequences (unified KV), where her rows are interleaved with others'.
bool llama_kv_cache::persona_streams_are_own() const {
    return n_stream > 1 || n_seq_max == 1;
}

llama_persona_move llama_kv_cache::persona_prepare(llama_persona_blocks & blocks) const {
    auto & kv = llama_kv_part_of(blocks, persona_part);
    kv.layout      = persona_layout();
    kv.rows_layout = persona_rows_id;
    if (persona_pool()) {
        kv.pool_most = get_size(); // her page-out gathers her cells; a file read is bounded by the pool
    } else {
        kv.cells.resize(get_size()); // once per persona, at her creation
    }
    kv.k.resize(layers.size());
    kv.v.resize(layers.size());
    // the row sizes a save copies (persona_check_save), recorded for a file read to check before it allocates
    kv.k_row.resize(layers.size());
    kv.v_row.resize(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        kv.k_row[i] = ggml_row_size(layer.k->type, layer.k->ne[0]);
        kv.v_row[i] = layer.v ? ggml_row_size(layer.v->type, layer.v->ne[0]) : 0;
    }
    return llama_persona_move::done;
}

llama_persona_move llama_kv_cache::persona_check_save(llama_seq_id seq_id, llama_persona_blocks & out) const {
    if (persona_pool()) {
        return persona_pool_check_save(seq_id, out); // Continuum: llama-kv-cache-pool.cpp
    }
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return llama_persona_move::invalid_seq;
    }
    if (v_trans) {
        return llama_persona_move::transposed_v;
    }
    auto & kv = llama_kv_part_of(out, persona_part);
    if (kv.storage.borrow.revoked) {
        return llama_persona_move::lent; // llama-kv-cache-fork.cpp: a revoked storage is only freed, never saved into
    }
    if (kv.layout != persona_layout()) {
        return llama_persona_move::layout_mismatch;
    }
    if (!cells_prepared(kv.cells, get_size()) || kv.k.size() != layers.size() || kv.v.size() != layers.size()) {
        return llama_persona_move::cells_not_prepared;
    }
    const uint32_t n_rows = v_cells[seq_to_stream[seq_id]].used_max_p1();
    if (persona_save_leaves_borrow(seq_to_stream[seq_id], kv.storage)) {
        return llama_persona_move::lent; // llama-kv-cache-fork.cpp: pages lent or borrowed go out only with the storage in the borrow
    }
    if (kv.storage.held()) {
        // she holds her own storage, stream-sized, so nothing is reserved: viewed, her rows are already there and the
        // commit points the stream away (or, decoded before she was attached, carries them in on the device once);
        // copied, the commit copies her rows into it
        kv.n_rows = n_rows;
        return llama_persona_move::done;
    }
    // reserve: every byte the commit copies, so the commit never allocates; her rows already saved stay where they are,
    // in the device's pinned host memory where it has one (the caller settled her queued copies before this)
    ggml_backend_buffer_type_t rows_type = persona_copier ? persona_copier->rows_type() : nullptr;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        kv.k[i].resize(ggml_row_size(layer.k->type, layer.k->ne[0]) * n_rows, rows_type);
        kv.v[i].resize(layer.v ? ggml_row_size(layer.v->type, layer.v->ne[0]) * n_rows : 0, rows_type);
    }
    kv.n_rows = n_rows;
    return llama_persona_move::done;
}

void llama_kv_cache::persona_commit_save(llama_seq_id seq_id, llama_persona_blocks & out) {
    if (persona_pool()) {
        return persona_pool_commit_save(seq_id, out); // Continuum: llama-kv-cache-pool.cpp
    }
    auto & kv = llama_kv_part_of(out, persona_part);
    const uint32_t s = seq_to_stream[seq_id];
    auto & cells = v_cells[s];
    if (kv.storage.viewed()) {
        if (kv.storage.viewer == this) {
            persona_view(kv.storage.viewer_stream, nullptr); // her rows stay in her storage; the stream views its own memory again
        } else {
            // decoded before she was attached: the rows she holds carried to her storage once (never her whole window)
            const uint32_t rows = cells.used_max_p1();
            for (size_t i = 0; i < layers.size(); ++i) {
                for (auto [from, to] : { std::pair { persona_stream_k(i, s), kv.storage.k[i] }, std::pair { persona_stream_v(i, s), kv.storage.v[i] } }) {
                    if (from != nullptr && rows > 0) {
                        ggml_backend_tensor_get(from, to->data, 0, size_t(rows) * from->nb[1]);
                    }
                }
            }
        }
        out.seq = seq_id;
        kv.cells.swap(cells);
        v_heads[s] = 0;
        return;
    }
    // the rows the stream still holds unchanged since it was loaded from these same rows are already in them: only
    // the rows past those are copied (a context only appends, so a switch moves what she wrote while bound). Her rows'
    // home is her storage where she holds it (her mapped file, on the host), else her own row buffers
    const uint32_t n_rows = kv.n_rows;
    const bool home = kv.storage.copied();
    if (persona_kept.size() != n_stream) {
        persona_kept.assign(n_stream, {});
    }
    const llama_persona_kept::range kept = persona_kept[s].of(kv.rows_id);
    static const llama_persona_copier synchronous; // no copier yet: every copy synchronous, as before one was set
    const llama_persona_copier & copier = persona_copier ? *persona_copier : synchronous;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        uint8_t * k_to = home ? static_cast<uint8_t *>(kv.storage.k[i]->data) : (kv.k[i].empty() ? nullptr : kv.k[i].data());
        uint8_t * v_to = home ? (kv.storage.v[i] ? static_cast<uint8_t *>(kv.storage.v[i]->data) : nullptr)
                              : (kv.v[i].empty() ? nullptr : kv.v[i].data());
        if (k_to != nullptr) {
            outside_kept(kept, n_rows, ggml_row_size(layer.k->type, layer.k->ne[0]), [&](size_t at, size_t size) {
                copier.get(persona_stream_k(i, s), k_to + at, at, size, out.pending);
                out.moved.kv += size;
            });
        }
        if (v_to != nullptr) {
            outside_kept(kept, n_rows, ggml_row_size(layer.v->type, layer.v->ne[0]), [&](size_t at, size_t size) {
                copier.get(persona_stream_v(i, s), v_to + at, at, size, out.pending);
                out.moved.kv += size;
            });
        }
    }
    // rows, not bytes: her attention and indexer streams keep the same rows, so the receipt is the most either kept
    out.moved.kept_rows = std::max<uint64_t>(out.moved.kept_rows,
        std::max(std::min(kept.hi, n_rows), std::min(kept.lo, n_rows)) - std::min(kept.lo, n_rows));
    if (kv.rows_id == 0) {
        kv.rows_id = next_rows_id();
    }
    // her stored rows changed: no other stream may still claim to equal them (a mind is loaded once, but say so, not
    // assume it); this stream holds all of them, and keeps them until another mind's rows overwrite them
    for (size_t t = 0; t < persona_kept.size(); ++t) {
        persona_kept[t].forget(kv.rows_id);
    }
    persona_kept[s].hold(kv.rows_id, n_rows);
    out.seq = seq_id;
    kv.cells.swap(cells); // hers out; the stream takes the prepared empty object
    v_heads[s] = 0;
}

// Attention KV is never copied by a checkpoint: it stays in place, and only her position is recorded, so a rewind can
// cut what she holds past it.
llama_persona_move llama_kv_cache::persona_check_checkpoint(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return llama_persona_move::invalid_seq;
    }
    out.pos = v_cells[seq_to_stream[seq_id]].seq_pos_max(seq_id);
    auto & cells = v_cells[seq_to_stream[seq_id]];
    out.lineage = cells.lineage(seq_id);
    try {
        out.mark = std::make_shared<const llama_pos>(out.pos);
        cells.prepare_checkpoint();
    } catch (const std::bad_alloc &) {
        return llama_persona_move::out_of_memory;
    }
    return llama_persona_move::done;
}

void llama_kv_cache::persona_commit_checkpoint(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out) {
    out.seq = seq_id;
    v_cells[seq_to_stream[seq_id]].mark_checkpoint(seq_id, out.mark);
}

llama_persona_move llama_kv_cache::persona_check_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return llama_persona_move::invalid_seq;
    }
    if (!in.taken) {
        return llama_persona_move::no_checkpoint;
    }
    if (in.pos + 1 < persona_pool_out_below(seq_id)) {
        return llama_persona_move::rows_out; // Continuum (tiles): the checkpoint lies inside rows of hers out of the pool
    }
    if (in.pos > v_cells[seq_to_stream[seq_id]].seq_pos_max(seq_id)) {
        return llama_persona_move::checkpoint_ahead;
    }
    // the cells must be the ones it was taken from, uncut at or below its position since (Codex on #153: a slot
    // reused by another mind must never receive these rows)
    const auto & cells = v_cells[seq_to_stream[seq_id]];
    if (cells.lineage(seq_id) != in.lineage || !cells.holds_checkpoint(seq_id, in.mark)) {
        return llama_persona_move::checkpoint_stale;
    }
    // last, so `lent` says the checkpoint is otherwise good: the cut it asks reaches rows another stream reads
    return persona_cut_reaches_lent(seq_id, in.pos + 1) ? llama_persona_move::lent : llama_persona_move::done;
}

void llama_kv_cache::persona_commit_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in) {
    // what she holds past the checkpoint is cut; what she held up to it is untouched in place
    seq_rm(seq_id, in.pos + 1, -1);
}

// The empty stream that leaves the fewest of her rows to copy: each stream still holds, unchanged since she left it,
// the rows persona_kept names (none where another mind's rows overwrote hers), and her load copies only the rest. The
// first empty stream alone sent a returning mind wherever another had been: the M5, 2026-12-09 22:28Z, 445 binds back
// to her own sequence, 267 kept nothing, a median of 362 MB copied each.
llama_persona_move llama_kv_cache::persona_empty_stream(const llama_persona_blocks & in, uint32_t & stream) const {
    if (persona_pool()) {
        stream = 0; // the pool's one stream: she pages into its free cells (llama-kv-cache-pool.cpp)
        return llama_persona_move::done;
    }
    const auto & kv = llama_kv_part_of(in, persona_part);
    bool found = false;
    uint32_t fewest = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (persona_occupied(s)) {
            continue;
        }
        const llama_persona_kept::range kept = s < persona_kept.size() ? persona_kept[s].of(kv.rows_id) : llama_persona_kept::range{};
        const uint32_t held = std::min(kept.hi, kv.n_rows) - std::min(kept.lo, std::min(kept.hi, kv.n_rows));
        const uint32_t copied = kv.n_rows - held;
        if (!found || copied < fewest) {
            found = true;
            fewest = copied;
            stream = s;
        }
    }
    return found ? llama_persona_move::done : llama_persona_move::no_empty_stream;
}

llama_persona_move llama_kv_cache::persona_check_load(llama_seq_id seq_id, uint32_t stream,
                                                     const llama_persona_blocks & in, llama_persona_slot & slot) const {
    if (persona_pool()) {
        return persona_pool_check_load(seq_id, stream, in, slot); // Continuum: llama-kv-cache-pool.cpp
    }
    if (stream >= n_stream) {
        return llama_persona_move::no_such_stream;
    }
    if (in.kv.storage.borrow.revoked) {
        return llama_persona_move::lent; // llama-kv-cache-fork.cpp: the rows she read of another's were cleared while she was parked
    }
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return llama_persona_move::invalid_seq;
    }
    if (v_trans) {
        return llama_persona_move::transposed_v;
    }
    if (persona_occupied(stream)) {
        return llama_persona_move::stream_not_empty;
    }
    if (v_cells[seq_to_stream[seq_id]].seq_pos_max(seq_id) >= 0) {
        return llama_persona_move::seq_holds_state;
    }
    const auto & kv = llama_kv_part_of(in, persona_part);
    if (kv.layout != persona_layout()) {
        return llama_persona_move::layout_mismatch;
    }
    if (kv.cells.size() != get_size() || kv.n_rows > get_size() || kv.cells.used_max_p1() > kv.n_rows ||
        kv.k.size() != layers.size() || kv.v.size() != layers.size()) {
        return llama_persona_move::layout_mismatch;
    }
    // her KV in her own storage, stream-sized by construction: viewed, bound by pointing the stream at it; copied, her
    // rows are written from it into the stream's own memory. Without one, her row buffers must be whole
    if (kv.storage.held()) {
        slot.stream = stream;
        return llama_persona_move::done;
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        const size_t k_bytes = ggml_row_size(layer.k->type, layer.k->ne[0]) * kv.n_rows;
        const size_t v_bytes = layer.v ? ggml_row_size(layer.v->type, layer.v->ne[0]) * kv.n_rows : 0;
        if (kv.k[i].size() != k_bytes || kv.v[i].size() != v_bytes) {
            return llama_persona_move::layout_mismatch;
        }
    }
    slot.stream = stream;
    return llama_persona_move::done;
}

void llama_kv_cache::persona_commit_load(llama_seq_id seq_id, llama_persona_slot & slot, llama_persona_blocks & in) {
    if (persona_pool()) {
        return persona_pool_commit_load(seq_id, slot, in); // Continuum: llama-kv-cache-pool.cpp
    }
    auto & kv = llama_kv_part_of(in, persona_part);
    const uint32_t s = slot.stream;
    const bool viewed = kv.storage.viewed();
    const bool home   = kv.storage.copied();
    if (viewed) {
        if (persona_paged()) { // the pages her rows already lie in, wrapped before the stream reads them
            persona_reach(kv.storage, 0, (kv.cells.used_max_p1() + persona_pages.rows - 1) / persona_pages.rows);
        }
        persona_view(s, &kv.storage); // the stream views her storage; nothing is copied
    }
    // rows she brought as bytes (her file, or a device that cannot wrap host memory), written into the stream's own
    // memory, queued behind the device's compute where it copies from pinned memory
    static const llama_persona_copier synchronous;
    const llama_persona_copier & copier = persona_copier ? *persona_copier : synchronous;
    if (persona_kept.size() != n_stream) {
        persona_kept.assign(n_stream, {});
    }
    // the rows of hers this stream still holds, unchanged since she left it, are not copied again
    const llama_persona_kept::range kept = viewed ? llama_persona_kept::range{} : persona_kept[s].of(kv.rows_id);
    for (size_t i = 0; i < layers.size() && !viewed; ++i) {
        const auto & layer = layers[i];
        const size_t k_bytes = home ? ggml_row_size(layer.k->type, layer.k->ne[0]) * kv.n_rows : kv.k[i].size();
        const size_t v_bytes = home ? (layer.v ? ggml_row_size(layer.v->type, layer.v->ne[0]) * kv.n_rows : 0) : kv.v[i].size();
        const uint8_t * k_from = home ? static_cast<const uint8_t *>(kv.storage.k[i]->data) : kv.k[i].data();
        const uint8_t * v_from = home ? (kv.storage.v[i] ? static_cast<const uint8_t *>(kv.storage.v[i]->data) : nullptr) : kv.v[i].data();
        const size_t k_row = ggml_row_size(layer.k->type, layer.k->ne[0]);
        if (k_bytes > 0) {
            outside_kept(kept, uint32_t(k_bytes / k_row), k_row, [&](size_t at, size_t size) {
                copier.set(persona_stream_k(i, s), k_from + at, at, size, in.pending);
                in.moved.kv += size;
            });
        }
        if (v_bytes > 0 && v_from != nullptr) {
            const size_t v_row = ggml_row_size(layer.v->type, layer.v->ne[0]);
            outside_kept(kept, uint32_t(v_bytes / v_row), v_row, [&](size_t at, size_t size) {
                copier.set(persona_stream_v(i, s), v_from + at, at, size, in.pending);
                in.moved.kv += size;
            });
        }
    }
    if (!viewed && persona_paged()) { // copied into the stream's scratch: the pages they landed in, wrapped before it reads them
        persona_reach(*persona_viewed[s], 0, (kv.cells.used_max_p1() + persona_pages.rows - 1) / persona_pages.rows);
    }
    // the stream now holds her rows exactly: until a write cuts them, her next save copies only outside them, and
    // they stay hers in it after she leaves until another mind's rows overwrite them
    if (!viewed && kv.rows_id == 0) {
        kv.rows_id = next_rows_id();
    }
    if (viewed) {
        persona_kept[s].clear();
    } else {
        in.moved.kept_rows = std::max<uint64_t>(in.moved.kept_rows, // rows: the most either stream kept
            std::max(std::min(kept.hi, kv.n_rows), std::min(kept.lo, kv.n_rows)) - std::min(kept.lo, kv.n_rows));
        persona_kept[s].hold(kv.rows_id, kv.n_rows);
    }
    kv.cells.swap(v_cells[s]); // hers in; her blocks keep the stream's empty object for her next save
    if (in.seq >= 0) {
        v_cells[s].seq_rename(in.seq, seq_id); // her cells answer to the sequence she is bound as now
    } // blocks never saved (a fresh bind) hold no cells of hers: nothing to rename, and -1 indexes no sequence
    v_heads[s] = 0;
    // bind her own sequence id to stream s; the sequence that held s takes her old stream (both empty of others)
    const uint32_t old = seq_to_stream[seq_id];
    for (auto & st : seq_to_stream) {
        if (st == s) {
            st = old;
            break;
        }
    }
    seq_to_stream[seq_id] = s;
}


llama_memory_context_ptr llama_kv_cache::init_full_single_stream(const llama_planned_step & step) {
    return std::make_unique<llama_kv_cache_context>(this, true, step.held);
}


// One holder per stream: a sequence draws only from its own stream's cells, so streams are never
// summed (a sum would report cells a request cannot use). A unified cache is one stream, one holder.
std::vector<llama_memory_cells> llama_kv_cache::cell_usage() const {
    std::vector<llama_memory_cells> out;
    for (size_t s = 0; s < v_cells.size(); ++s) {
        const auto & cells = v_cells[s];
        out.push_back({ v_cells.size() == 1 ? std::string() : "s" + std::to_string(s), cells.get_used(), cells.size() });
    }
    return out;
}

// A move by pointer only flips what the stream views (no byte touched); carrying rows decoded before she was attached
// reads them, and a move by bytes reads (save) or writes (load) the stream's memory.
llama_device_access llama_kv_cache::persona_save_access(llama_seq_id seq_id, const llama_persona_blocks & out) const {
    const auto & kv = llama_kv_part_of(out, persona_part);
    (void) seq_id;
    if (kv.storage.viewed() && kv.storage.viewer == this) {
        // a page table entry is a byte the device reads (llama-kv-cache-pages.cpp): it changes after the work on her
        // stream lands; a tensor pointer (one stream) is read by graphs only as they are built
        return persona_paged() ? llama_device_access::writes : llama_device_access::none;
    }
    // copies queued on the device run behind her queued work: the CPU never waits for it
    return all_queued(persona_copier, persona_tensors()) ? llama_device_access::none : llama_device_access::reads;
}

llama_device_access llama_kv_cache::persona_load_access(const llama_persona_blocks & in) const {
    const auto & kv = llama_kv_part_of(in, persona_part);
    if (kv.storage.viewed()) {
        return persona_paged() ? llama_device_access::writes : llama_device_access::none; // as persona_save_access
    }
    return all_queued(persona_copier, persona_tensors()) ? llama_device_access::none : llama_device_access::writes;
}
