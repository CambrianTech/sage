// Continuum fork (UNIFIED-PAGING.md, slice 2): a mind's attention KV in storage of her own, for life, built over memory
// the block layer owns (her mapped file) or reserved in the cache's own device memory. On the Core (one stream),
// binding her points the stream's layer tensors at her storage and parking her points them back: the stream is a view,
// and no byte of KV is copied at any depth. The layout, reservation, attach and repointing are llama-persona-view's,
// shared with the recurrent memory (slice 2c).
// Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"
#include "llama-persona-view.h"
#include "llama-reserve.h"

#include <algorithm>

#include <utility>

// The stream can view a mind's storage on the Core's shape: one stream, so the stream is the whole layer tensor.
bool llama_kv_cache::persona_by_pointer() const {
    return n_stream == 1;
}

// The cache's own tensors as one list, each layer's K then V (nullptr for a layer without V): the order her storage
// is laid out and viewed in.
std::vector<ggml_tensor *> llama_kv_cache::persona_tensors() const {
    std::vector<ggml_tensor *> own;
    own.reserve(2 * layers.size());
    for (const auto & layer : layers) {
        own.push_back(layer.k);
        own.push_back(layer.v);
    }
    return own;
}

namespace {
// her storage's K and V as the cache's one list
std::vector<ggml_tensor *> listed(const llama_kv_storage & storage) {
    std::vector<ggml_tensor *> out;
    out.reserve(2 * storage.k.size());
    for (size_t i = 0; i < storage.k.size(); ++i) {
        out.push_back(storage.k[i]);
        out.push_back(storage.v[i]);
    }
    return out;
}

// a storage built by llama-persona-view, split back into her K and V
llama_kv_storage split(llama_persona_tensors && built) {
    llama_kv_storage out;
    out.ctxs = std::move(built.ctxs);
    out.bufs = std::move(built.bufs);
    for (size_t i = 0; i + 1 < built.t.size(); i += 2) {
        out.k.push_back(built.t[i]);
        out.v.push_back(built.t[i + 1]);
    }
    return out;
}
} // namespace

// The stream views her storage (`nullptr`: its own memory again), and the stream views over each layer follow. Nothing
// changes hands: her storage is hers for life.
void llama_kv_cache::persona_view(llama_kv_storage * storage) {
    const std::vector<ggml_tensor *> own = persona_tensors();
    if (storage != nullptr) {
        const std::vector<ggml_tensor *> hers = listed(*storage);
        llama_persona_view::point(own, &hers, persona_own);
    } else {
        llama_persona_view::point(own, nullptr, persona_own);
    }
    for (auto & layer : layers) {
        for (auto [base, view] : { std::pair { layer.k, layer.k_stream.empty() ? nullptr : layer.k_stream[0] },
                                   std::pair { layer.v, layer.v_stream.empty() ? nullptr : layer.v_stream[0] } }) {
            if (base != nullptr && view != nullptr) {
                view->data   = static_cast<char *>(base->data) + view->view_offs;
                view->buffer = base->buffer;
            }
        }
    }
    if (persona_viewed != nullptr) {
        persona_viewed->viewer = nullptr;
    }
    if (storage != nullptr) {
        storage->viewer = this;
    }
    persona_viewed = storage;
}

// A clear of the data zeroes what the stream views. While that is a mind's storage, the stream's own memory is not
// what it reads, so the upstream clear of its own buffers would miss her and is skipped.
bool llama_kv_cache::persona_clear_view() {
    if (persona_viewed == nullptr) {
        return false;
    }
    for (ggml_tensor * t : persona_tensors()) {
        if (t == nullptr) {
            continue;
        }
        // storage committed on touch: only its committed rows exist, and only they are cleared
        const size_t n = persona_viewed->reserved ? std::min(ggml_nbytes(t), size_t(persona_viewed->committed_rows) * t->nb[1]) : ggml_nbytes(t);
        if (n > 0) {
            ggml_backend_tensor_memset(t, 0, 0, n);
        }
    }
    return true;
}

namespace {
// attention reads rows up to the cell count padded as get_n_kv pads it, and a kernel may read past those by the
// backend's row padding (CUDA's MATRIX_ROW_PADDING): both are committed with the rows a step writes
constexpr uint32_t N_KV_PAD  = 256;
constexpr uint32_t READ_PAST = 512;
} // namespace

bool llama_kv_cache::persona_commit_rows(const std::vector<ggml_tensor *> & tensors, uint32_t rows, uint32_t & committed) const {
    rows = std::min<uint32_t>(get_size(), GGML_PAD(rows, N_KV_PAD) + READ_PAST);
    if (rows <= committed) {
        return true;
    }
    for (const ggml_tensor * t : tensors) {
        if (!llama_reserve::commit_rows(t, rows)) {
            return false;
        }
    }
    committed = rows;
    return true;
}

bool llama_kv_cache::persona_commit_view(uint32_t rows) const {
    if (!persona_by_pointer()) {
        return true; // several streams: never reserved (llama_memory_bufs::reserve is set only on the Core's shape)
    }
    // the stream's tensors point at what it views (her storage or its own memory), so they commit exactly that
    return persona_commit_rows(persona_tensors(), rows, persona_viewed ? persona_viewed->committed_rows : persona_own_committed);
}

bool llama_kv_cache::persona_commit_storage(const llama_kv_storage & storage, uint32_t rows) const {
    return !storage.reserved || persona_commit_rows(listed(storage), rows, storage.committed_rows);
}

bool llama_kv_cache::persona_commit_for(const slot_info & sinfo) const {
    if (!persona_by_pointer() || sinfo.n_stream() == 0) {
        return true;
    }
    uint32_t rows = v_cells[0].used_max_p1();
    for (const uint32_t idx : sinfo.idxs[0]) {
        rows = std::max(rows, idx + 1);
    }
    return persona_commit_view(rows);
}

// A parked mind's storage gives device memory back from row `keep` on (her newest rows; whole granules are released, so
// up to one granule past `keep` may stay committed): those of her rows (as of her last save) are read into her host rows,
// in the device's pinned memory where it has one, and her next bind commits and uploads exactly them
// (persona_check_load, persona_commit_load). Only what a running mind needs is given back, never her whole storage by
// default (the 5090's pair overflowed the card by 0.3-0.47 GB, Codex 2026-12-07). The caller has synchronized the
// context: no queued work still writes or reads her storage.
llama_persona_move llama_kv_cache::persona_demote_storage(llama_persona_blocks & blocks, uint32_t keep) const {
    llama_kv_storage & st = blocks.kv.storage;
    if (!st.held() || !st.reserved) {
        return llama_persona_move::unsupported;
    }
    if (st.viewer != nullptr) {
        return llama_persona_move::stream_not_empty; // bound: she is on the Core
    }
    const uint32_t n    = blocks.kv.n_rows;
    const uint32_t from = std::min(keep, st.away ? st.away_from : n); // rows already away stay in her host rows
    if (from >= (st.away ? st.away_from : n)) {
        return llama_persona_move::done; // nothing past `keep` is on the device
    }
    // her host rows hold rows [from, n): the rows newly away first, then those already away
    ggml_backend_buffer_type_t rows_type = persona_copier ? persona_copier->rows_type() : nullptr;
    const uint32_t on_device_to = st.away ? st.away_from : n;
    blocks.kv.k.resize(st.k.size());
    blocks.kv.v.resize(st.v.size());
    for (size_t i = 0; i < st.k.size(); ++i) {
        for (auto [t, rows] : { std::pair { st.k[i], &blocks.kv.k[i] }, std::pair { st.v[i], &blocks.kv.v[i] } }) {
            if (t == nullptr) {
                continue;
            }
            const size_t row  = ggml_row_size(t->type, t->ne[0]);
            const size_t had  = rows->size();                 // rows [on_device_to, n) already away
            const size_t more = row * (on_device_to - from);  // rows [from, on_device_to) going away now
            llama_persona_rows out;
            out.resize(more + had, rows_type);
            ggml_backend_tensor_get(t, out.data(), row * from, more);
            if (had > 0) {
                std::copy(rows->data(), rows->data() + had, out.data() + more);
            }
            *rows = std::move(out);
        }
    }
    for (size_t i = 0; i < st.k.size(); ++i) {
        llama_reserve::release_rows(st.k[i], from);
        llama_reserve::release_rows(st.v[i], from);
    }
    st.committed_rows = std::min(st.committed_rows, from);
    st.away = true;
    st.away_from = from;
    return llama_persona_move::done;
}

// The bytes one mind's storage takes on the Core (0: not the Core's shape, or KV on more than one device).
size_t llama_kv_cache::persona_storage_bytes() const {
    return persona_by_pointer() ? llama_persona_view::bytes(persona_tensors()) : 0;
}

// Whether her storage can be memory the caller owns (a mapped file): the KV device wraps host memory. Where it cannot
// (CUDA), the fork reserves her storage in its own device memory instead, viewed the same way.
bool llama_kv_cache::persona_storage_viewable() const {
    return persona_storage_bytes() > 0 && llama_persona_view::viewable(persona_tensors());
}

// Her storage reserved in the cache's own buffer types (VRAM on a discrete GPU), hers for life and viewed exactly as an
// attached one. out_of_memory leaves her without storage: she moves by row copy until room is made.
llama_persona_move llama_kv_cache::persona_reserve_storage(llama_persona_blocks & blocks) const {
    if (persona_storage_bytes() == 0) {
        return llama_persona_move::unsupported;
    }
    if (blocks.kv.storage.held()) {
        return llama_persona_move::stream_not_empty;
    }
    // her window is her address space: reserved whole, committed only where she writes (llama-reserve.h)
    llama_persona_tensors built;
    const llama_persona_move reserved = llama_persona_view::reserve_on_touch(persona_tensors(), built);
    if (reserved == llama_persona_move::done) {
        blocks.kv.storage = split(std::move(built));
        blocks.kv.storage.reserved = true;
    }
    return reserved;
}

// Her storage built over `base..base+bytes`, memory the caller owns (a mapped file, UNIFIED-PAGING.md slice 2).
// Refused as unsupported where a KV device cannot wrap host memory (CUDA reserves instead).
llama_persona_move llama_kv_cache::persona_attach_storage(llama_persona_blocks & blocks, void * base, size_t bytes) const {
    if (!persona_by_pointer()) {
        return llama_persona_move::unsupported;
    }
    if (blocks.kv.storage.held()) {
        return llama_persona_move::stream_not_empty; // she already holds storage: attach once, before her first move
    }
    llama_persona_tensors built;
    const llama_persona_move attached = llama_persona_view::attach(persona_tensors(), base, bytes, built);
    if (attached == llama_persona_move::done) {
        blocks.kv.storage = split(std::move(built));
        blocks.kv.storage.attached_bytes = llama_persona_view::bytes(persona_tensors());
    }
    return attached;
}


// A storage dropped while a stream views it points that stream back at its own memory first, and a cache destroyed
// while viewing a storage lets go of it: neither side can hold a pointer the other has freed. A storage moves only
// while no stream views it (her blocks are built once, before any bind).
llama_kv_storage::llama_kv_storage(llama_kv_storage && other) noexcept
    : ctxs(std::move(other.ctxs)), bufs(std::move(other.bufs)), k(std::move(other.k)), v(std::move(other.v)),
      attached_bytes(other.attached_bytes), reserved(other.reserved), committed_rows(other.committed_rows), away(other.away),
      away_from(other.away_from) {
    GGML_ASSERT(other.viewer == nullptr && "a viewed storage never moves");
}

llama_kv_storage & llama_kv_storage::operator=(llama_kv_storage && other) noexcept {
    GGML_ASSERT(viewer == nullptr && other.viewer == nullptr && "a viewed storage never moves");
    ctxs = std::move(other.ctxs);
    bufs = std::move(other.bufs);
    k    = std::move(other.k);
    v    = std::move(other.v);
    attached_bytes = other.attached_bytes;
    reserved       = other.reserved;
    committed_rows = other.committed_rows;
    away           = other.away;
    away_from      = other.away_from;
    return *this;
}

llama_kv_storage::~llama_kv_storage() {
    if (viewer != nullptr) {
        viewer->persona_view(nullptr);
    }
}

llama_kv_cache::~llama_kv_cache() {
    if (persona_viewed != nullptr) {
        persona_view(nullptr);
    }
}
