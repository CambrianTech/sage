// Continuum fork (card f3f7b030): a mind's attention KV in and out of a unified pool. Every resident mind is a
// sequence of one stream and attends to her own cells through per-sequence row lists, so taking turns moves nothing.
// A page moves her only when the pool needs her cells (pressure), or she parks or stops: out, her cells are gathered
// in position order into her rows [0, n) with her cell metadata, receipts and lineage; in, her rows are scattered into
// free cells under the same lineage. A page is a transfer, never a reset (THE-LANE-ON-SAGE, "a swap is a transfer"),
// so her checkpoints hold across it. Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"


// One stream holds every sequence: the persona moves of a stream per sequence do not apply, these do.
bool llama_kv_cache::persona_pool() const {
    return !persona_streams_are_own();
}

// What the block layer reads before it pages a mind in, so a page-in the pool has no room for is never issued.
uint32_t llama_kv_cache::persona_pool_free_cells() const {
    return persona_pool() ? v_cells[0].size() - v_cells[0].get_used() : 0;
}

bool llama_kv_cache::persona_pool_span(llama_seq_id seq_id, llama_pos * p0, llama_pos * p1) const {
    if (!persona_pool() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return false;
    }
    const auto & cells = v_cells[0];
    const llama_pos lo = cells.seq_pos_min(seq_id);
    if (lo < 0) {
        return false;
    }
    *p0 = lo;
    *p1 = cells.seq_pos_max(seq_id);
    return true;
}

// The rows one mind's storage holds in the pool: a stream's width says nothing of a mind here (the stream is every
// mind), so the owner of the node's memory says it, and says it again whenever what the node can give changes. A
// storage already attached keeps the rows it was built with: her own storage is the record of what she was given.
bool llama_kv_cache::persona_pool_set_rows(uint32_t rows) {
    if (!persona_pool() || rows == 0 || rows > v_cells[0].size()) {
        return false;
    }
    persona_rows = rows;
    return true;
}

// The widest row list the worst-case graph is reserved for. A slice attends one mind's rows, so in a pool that is a
// mind's rows (padded as get_n_kv_rows pads), not every mind's cells together: reserved at the pool's width the
// compute buffers grew with the roster (Fable, the M5, 2026-12-10: Metal +9,441 MiB at 4 x 262,144 on the 0.8B). A
// batch that needs more than was reserved is re-reserved by the scheduler when it meets it, as for any graph. Before
// its owner has said a mind's rows the pool holds no mind, and the reserve is the smallest list (one pad): the
// owner's first word retakes it, so a context is never built at the pool's width to be cut down after.
uint32_t llama_kv_cache::persona_pool_reserve_rows(uint32_t full) const {
    if (!persona_pool() || full == 0) {
        return full;
    }
    return std::min(full, (uint32_t) GGML_PAD(std::max(persona_rows, n_kv_pad), n_kv_pad));
}

namespace {
// her cells in the pool in the order she attends to them: (position, cell), her sorted index. Positions repeat (an
// image's cells share one position under M-RoPE), so an order by position alone would let a page reorder them and
// attention sum her keys in another order; gathered in this order and scattered into ascending free cells, she
// attends to them in the same order after a page as before it.
std::vector<uint32_t> cells_of(const llama_kv_cells & cells, llama_seq_id seq_id) {
    std::vector<uint32_t> out;
    out.reserve(cells.seq_n_cells(seq_id));
    for (const auto & [pos, cell] : cells.seq_pos_get(seq_id)) {
        out.push_back(cell);
    }
    return out;
}

// each run of consecutive pool cells in `cells` (row j is cells[j]) as one copy: `each(first_row, first_cell, n)`
template <typename F>
void runs(const std::vector<uint32_t> & cells, F && each) {
    size_t start = 0;
    for (size_t j = 1; j <= cells.size(); ++j) {
        if (j == cells.size() || cells[j] != cells[j - 1] + 1) {
            each(start, cells[start], j - start);
            start = j;
        }
    }
}

// where her rows live while she is out: her storage where she holds one (her mapped file), else her own row buffers
uint8_t * home_of(llama_kv_stream_blocks & kv, size_t layer, bool is_k) {
    if (kv.storage.copied()) {
        ggml_tensor * t = is_k ? kv.storage.k[layer] : kv.storage.v[layer];
        return t ? static_cast<uint8_t *>(t->data) : nullptr;
    }
    auto & rows = is_k ? kv.k[layer] : kv.v[layer];
    return rows.empty() ? nullptr : rows.data();
}

// her storage holds `n` rows of every layer
bool storage_holds(const llama_kv_stream_blocks & kv, uint32_t n) {
    for (size_t i = 0; i < kv.storage.k.size(); ++i) {
        if (kv.storage.k[i] && uint64_t(kv.storage.k[i]->ne[1]) < n) {
            return false;
        }
        if (kv.storage.v[i] && uint64_t(kv.storage.v[i]->ne[1]) < n) {
            return false;
        }
    }
    return true;
}
} // namespace

llama_persona_move llama_kv_cache::persona_pool_check_save(llama_seq_id seq_id, llama_persona_blocks & out) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return llama_persona_move::invalid_seq;
    }
    if (persona_pool_out_below(seq_id) > 0) {
        return llama_persona_move::rows_out; // rows of hers are already out by range: they come back first
    }
    if (v_trans) {
        return llama_persona_move::transposed_v;
    }
    auto & kv = llama_kv_part_of(out, persona_part);
    if (kv.layout != persona_layout() || kv.k.size() != layers.size() || kv.v.size() != layers.size()) {
        return llama_persona_move::layout_mismatch;
    }
    if (kv.storage.viewed()) {
        return llama_persona_move::unsupported; // a pool never binds by pointer: a stream holds every mind
    }
    const auto & cells = v_cells[0];
    // every allocation is here, so the commit never allocates: her cell list, her compact cells, her row buffers
    kv.pool_cells = cells_of(cells, seq_id);
    const uint32_t n = (uint32_t) kv.pool_cells.size();
    kv.cells = cells.gather(kv.pool_cells, seq_id);
    if (kv.storage.held()) {
        if (!storage_holds(kv, n)) {
            return llama_persona_move::layout_mismatch;
        }
    } else {
        ggml_backend_buffer_type_t rows_type = persona_copier ? persona_copier->rows_type() : nullptr;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto & layer = layers[i];
            kv.k[i].resize(ggml_row_size(layer.k->type, layer.k->ne[0]) * n, rows_type);
            kv.v[i].resize(layer.v ? ggml_row_size(layer.v->type, layer.v->ne[0]) * n : 0, rows_type);
        }
    }
    kv.n_rows = n;
    return llama_persona_move::done;
}

void llama_kv_cache::persona_pool_commit_save(llama_seq_id seq_id, llama_persona_blocks & out) {
    auto & kv = llama_kv_part_of(out, persona_part);
    static const llama_persona_copier synchronous;
    const llama_persona_copier & copier = persona_copier ? *persona_copier : synchronous;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        for (const bool is_k : { true, false }) {
            ggml_tensor * t  = is_k ? layer.k_stream[0] : (layer.v_stream.empty() ? nullptr : layer.v_stream[0]);
            uint8_t *     to = home_of(kv, i, is_k);
            if (t == nullptr || to == nullptr) {
                continue;
            }
            const size_t row = ggml_row_size(t->type, t->ne[0]);
            runs(kv.pool_cells, [&](size_t first_row, uint32_t first_cell, size_t n) {
                copier.get(t, to + first_row * row, first_cell * row, n * row, out.pending);
                out.moved.kv += n * row;
            });
        }
    }
    // her receipts and lineage go with her rows; then her cells leave the pool (a cell another sequence shares stays
    // for it). Nothing of hers is left to cut, so the removal revokes nothing.
    v_cells[0].move_checkpoints(seq_id, kv.cells, seq_id);
    seq_rm(seq_id, -1, -1);
    kv.pool_cells.clear(); // keeps its capacity: no free on the hot path
    out.seq = seq_id;
}

llama_persona_move llama_kv_cache::persona_pool_check_load(llama_seq_id seq_id, uint32_t stream,
                                                          const llama_persona_blocks & in, llama_persona_slot & slot) const {
    if (stream != 0) {
        return llama_persona_move::no_such_stream;
    }
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return llama_persona_move::invalid_seq;
    }
    if (v_trans) {
        return llama_persona_move::transposed_v;
    }
    const auto & cells = v_cells[0];
    if (cells.seq_pos_max(seq_id) >= 0) {
        return llama_persona_move::seq_holds_state;
    }
    const auto & kv = llama_kv_part_of(in, persona_part);
    if (kv.layout != persona_layout() || kv.k.size() != layers.size() || kv.v.size() != layers.size()) {
        return llama_persona_move::layout_mismatch;
    }
    const uint32_t n = in.seq >= 0 ? kv.n_rows : 0; // blocks never saved (a first bind) bring no rows
    if (n > 0 && kv.cells.size() != n) {
        return llama_persona_move::layout_mismatch;
    }
    if (kv.storage.held() ? !storage_holds(kv, n) : false) {
        return llama_persona_move::layout_mismatch;
    }
    if (!kv.storage.held()) {
        for (size_t i = 0; i < layers.size() && n > 0; ++i) {
            const auto & layer = layers[i];
            if (kv.k[i].size() != ggml_row_size(layer.k->type, layer.k->ne[0]) * n ||
                kv.v[i].size() != (layer.v ? ggml_row_size(layer.v->type, layer.v->ne[0]) * n : 0)) {
                return llama_persona_move::layout_mismatch;
            }
        }
    }
    // free cells for her rows, runs preferred by walking in order; too few is a pool under pressure, which a page-out
    // of another mind relieves (the lane's decision, the block layer's act)
    slot.pool_cells.clear();
    slot.pool_cells.reserve(n);
    for (uint32_t i = 0; i < cells.size() && slot.pool_cells.size() < n; ++i) {
        if (cells.is_empty(i)) {
            slot.pool_cells.push_back(i);
        }
    }
    if (slot.pool_cells.size() < n) {
        return llama_persona_move::no_free_cell;
    }
    slot.stream = 0;
    return llama_persona_move::done;
}

void llama_kv_cache::persona_pool_commit_load(llama_seq_id seq_id, llama_persona_slot & slot, llama_persona_blocks & in) {
    auto & kv = llama_kv_part_of(in, persona_part);
    if (in.seq >= 0 && !slot.pool_cells.empty()) {
        static const llama_persona_copier synchronous;
        const llama_persona_copier & copier = persona_copier ? *persona_copier : synchronous;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto & layer = layers[i];
            for (const bool is_k : { true, false }) {
                ggml_tensor *   t    = is_k ? layer.k_stream[0] : (layer.v_stream.empty() ? nullptr : layer.v_stream[0]);
                const uint8_t * from = home_of(kv, i, is_k);
                if (t == nullptr || from == nullptr) {
                    continue;
                }
                const size_t row = ggml_row_size(t->type, t->ne[0]);
                runs(slot.pool_cells, [&](size_t first_row, uint32_t first_cell, size_t n) {
                    copier.set(t, from + first_row * row, first_cell * row, n * row, in.pending);
                    in.moved.kv += n * row;
                });
            }
        }
        v_cells[0].scatter(slot.pool_cells, kv.cells, seq_id);
        kv.cells.move_checkpoints(in.seq, v_cells[0], seq_id); // her receipts and lineage, as they were
    }
    v_cells[0].settle_all();
}

// ---- tiles: a mind's oldest rows out of the pool and back while her newer rows stay ----
//
// The pager puts out a mind's oldest rows before anyone's newest. Her rows out are always her oldest: those below one
// position, `persona_out[seq]`, kept here so a step that needs them is a fault that names the range and never a
// silent read of fewer rows. They lie in her storage in (position, cell) order, rows [0, n_rows), and the next rows
// out follow them. A cell another sequence also holds (a shared head) frees nothing and stays hers in the pool, so it
// is never a second copy when she returns. Her checkpoints and lineage stay in the pool while any cell of hers does.
llama_pos llama_kv_cache::persona_pool_out_below(llama_seq_id seq_id) const {
    return seq_id >= 0 && (size_t) seq_id < persona_out.size() ? persona_out[seq_id] : 0;
}

llama_persona_move llama_kv_cache::persona_pool_save_below(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & out) {
    if (!persona_pool()) {
        return llama_persona_move::unsupported;
    }
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return llama_persona_move::invalid_seq;
    }
    if (v_trans) {
        return llama_persona_move::transposed_v;
    }
    auto & kv = llama_kv_part_of(out, persona_part);
    if (kv.layout != persona_layout() || !kv.storage.copied()) {
        return llama_persona_move::unsupported; // her rows by range live in storage her owner holds
    }
    auto & cells = v_cells[0];
    const uint32_t held = persona_pool_out_below(seq_id) > 0 ? kv.n_rows : 0;
    // hers below `pos` that she alone holds, in the order she attends to them
    kv.pool_cells.clear();
    for (const auto & [p, cell] : cells.seq_pos_get(seq_id)) {
        if (p >= pos) {
            break;
        }
        if (cells.seq_get_all(cell).count() == 1) {
            kv.pool_cells.push_back(cell);
        }
    }
    if (kv.pool_cells.empty()) {
        return llama_persona_move::done; // nothing of hers below it frees a cell
    }
    const uint32_t n = (uint32_t) kv.pool_cells.size();
    if (!storage_holds(kv, held + n)) {
        return llama_persona_move::layout_mismatch;
    }
    llama_kv_cells gathered = cells.gather_after(kv.cells, held, kv.pool_cells, seq_id);
    static const llama_persona_copier synchronous;
    const llama_persona_copier & copier = persona_copier ? *persona_copier : synchronous;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        for (const bool is_k : { true, false }) {
            ggml_tensor * t  = is_k ? layer.k_stream[0] : (layer.v_stream.empty() ? nullptr : layer.v_stream[0]);
            uint8_t *     to = home_of(kv, i, is_k);
            if (t == nullptr || to == nullptr) {
                continue;
            }
            const size_t row = ggml_row_size(t->type, t->ne[0]);
            runs(kv.pool_cells, [&](size_t first_row, uint32_t first_cell, size_t count) {
                copier.get(t, to + (held + first_row) * row, first_cell * row, count * row, out.pending);
                out.moved.kv += count * row;
            });
        }
    }
    for (const uint32_t cell : kv.pool_cells) {
        cells.seq_rm(cell, seq_id);
    }
    cells.settle_all();
    kv.cells  = std::move(gathered);
    kv.n_rows = held + n;
    kv.pool_cells.clear();
    if (persona_out.size() <= (size_t) seq_id) {
        persona_out.resize(seq_to_stream.size(), 0);
    }
    persona_out[seq_id] = std::max(persona_out[seq_id], pos);
    return llama_persona_move::done;
}

llama_persona_move llama_kv_cache::persona_pool_load_from(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & in) {
    if (!persona_pool()) {
        return llama_persona_move::unsupported;
    }
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return llama_persona_move::invalid_seq;
    }
    if (persona_pool_out_below(seq_id) <= 0) {
        return llama_persona_move::done; // all of her is in
    }
    auto & kv = llama_kv_part_of(in, persona_part);
    if (kv.layout != persona_layout() || !kv.storage.copied() || kv.cells.size() < kv.n_rows) {
        return llama_persona_move::layout_mismatch;
    }
    // her rows out at or past `pos`: the newest of those out, a suffix of her rows there
    uint32_t first = kv.n_rows;
    while (first > 0 && kv.cells.pos_get(first - 1) >= pos) {
        --first;
    }
    const uint32_t n = kv.n_rows - first;
    auto & cells = v_cells[0];
    std::vector<uint32_t> into;
    into.reserve(n);
    for (uint32_t i = 0; i < cells.size() && into.size() < n; ++i) {
        if (cells.is_empty(i)) {
            into.push_back(i);
        }
    }
    if (into.size() < n) {
        return llama_persona_move::no_free_cell;
    }
    static const llama_persona_copier synchronous;
    const llama_persona_copier & copier = persona_copier ? *persona_copier : synchronous;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        for (const bool is_k : { true, false }) {
            ggml_tensor *   t    = is_k ? layer.k_stream[0] : (layer.v_stream.empty() ? nullptr : layer.v_stream[0]);
            const uint8_t * from = home_of(kv, i, is_k);
            if (t == nullptr || from == nullptr) {
                continue;
            }
            const size_t row = ggml_row_size(t->type, t->ne[0]);
            runs(into, [&](size_t first_row, uint32_t first_cell, size_t count) {
                copier.set(t, from + (first + first_row) * row, first_cell * row, count * row, in.pending);
                in.moved.kv += count * row;
            });
        }
    }
    cells.scatter_rows(into, kv.cells, first, seq_id);
    cells.settle_all();
    kv.n_rows = first;
    persona_out[seq_id] = first == 0 ? 0 : std::min(persona_out[seq_id], pos);
    return llama_persona_move::done;
}
