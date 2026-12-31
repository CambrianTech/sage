// Continuum fork (UNIFIED-PAGING.md, slice 2): a mind's attention KV in storage of her own, for life, built over memory
// the block layer owns (her mapped file) or reserved in the cache's own device memory. On the Core (one stream),
// binding her points the stream's layer tensors at her storage and parking her points them back: the stream is a view,
// and no byte of KV is copied at any depth. The layout, reservation, attach and repointing are llama-persona-view's,
// shared with the recurrent memory (slice 2c).
// Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"
#include "llama-persona-view.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

// A stream views a mind's storage at any stream count: at one, the layer tensors are pointed at her storage; at more,
// that stream's page of each layer's K and V is (llama-kv-cache-pages.cpp). A pool (every mind's cells in one stream) never is, and is
// deleted by the cut's slice 4 (UNIFIED-PAGING.md, "The fork's cut").
bool llama_kv_cache::persona_by_pointer() const {
    return !persona_pool() && (n_stream == 1 || persona_paged());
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

// One stream's slot of each layer's K then V: a mind's storage is one slot whatever the stream count, so at more than
// one stream her rows still have a home (her mapped file) and binding her copies only the rows that changed.
std::vector<ggml_tensor *> llama_kv_cache::persona_slot_tensors() const {
    std::vector<ggml_tensor *> slot;
    slot.reserve(2 * layers.size());
    for (const auto & layer : layers) {
        slot.push_back(layer.k_stream.empty() ? nullptr : layer.k_stream[0]);
        slot.push_back(layer.v_stream.empty() ? nullptr : layer.v_stream[0]);
    }
    return slot;
}

namespace {
// The shape one mind's storage takes: a stream's slot where each mind has her own stream; in a pool, that slot cut to
// the rows a mind holds (the stream there is every mind's cells together). Descriptions only: no memory is behind them.
struct storage_shape {
    std::vector<ggml_tensor>   held;
    std::vector<ggml_tensor *> t;

    storage_shape(const std::vector<ggml_tensor *> & slot, bool pool, uint32_t rows) {
        held.reserve(slot.size());
        for (const ggml_tensor * s : slot) {
            if (s == nullptr || (pool && rows == 0)) {
                t.push_back(nullptr); // a pool whose owner has not said a mind's rows has no storage to describe
                continue;
            }
            held.push_back(*s);
            if (pool) {
                held.back().ne[1] = rows;
            }
            t.push_back(&held.back());
        }
    }
};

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
    out.device_views = built.device_views;
    out.by_page = built.by_page;
    out.dev = built.dev;
    for (size_t i = 0; i + 1 < built.t.size(); i += 2) {
        out.k.push_back(built.t[i]);
        out.v.push_back(built.t[i + 1]);
    }
    return out;
}
} // namespace

// Stream `s` views her storage (`nullptr`: its own memory again; paged: its scratch). Nothing changes hands: her storage
// is hers for life.
void llama_kv_cache::persona_view(uint32_t s, llama_kv_storage * storage) {
    if (persona_paged() && storage == nullptr) {
        storage = &persona_pages.scratch[s]; // a paged stream's own cells are not memory: it views its scratch
    }
    if (storage != nullptr) {
        storage->request_all(); // a step reads her from here; the KV pager brings her in ahead, so this is its miss
    }
    if (persona_paged()) {
        // a swap rewrites table entries and nothing else: her pages stay resident when she parks, so binding her again
        // moves no memory (ending and requesting residency at every swap re-wired 2-3.5 GB per bind, 23-29 ms p50 on
        // the M5's large minds, 2026-12-12 15:32Z); whose memory leaves is the memory owner's decision, never the swap's
        persona_point_pages(s, *storage);
    } else {
        GGML_ASSERT(s == 0);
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
    }
    if (persona_viewed[s] != nullptr) {
        persona_viewed[s]->viewer = nullptr;
    }
    if (storage != nullptr) {
        storage->viewer        = this;
        storage->viewer_stream = s;
    }
    persona_viewed[s] = storage;
}

// Whether stream `s` is taken: it holds rows, or it views a mind's storage. A mind bound before her first row holds
// none, and a load into her stream would leave her storage unviewed: her sequence is moved to the loader's old stream
// (persona_commit_load keeps the map one to one), her rows are decoded into that stream's scratch, and her save copies
// every one of them into her storage.
bool llama_kv_cache::persona_occupied(uint32_t s) const {
    if (v_cells[s].get_used() != 0) {
        return true;
    }
    const llama_kv_storage * viewed = s < persona_viewed.size() ? persona_viewed[s] : nullptr;
    return viewed != nullptr && !(persona_paged() && viewed == &persona_pages.scratch[s]);
}

// A clear of the data zeroes what the stream views. While that is a mind's storage, the stream's own memory is not
// what it reads, so the upstream clear of its own buffers would miss her and is skipped.
bool llama_kv_cache::persona_clear_view() {
    if (persona_paged()) { // every stream reads through its pages: of the mind bound to it, or of its scratch
        for (uint32_t s = 0; s < n_stream; ++s) {
            persona_clear_reached(*persona_viewed[s]);
        }
        return true;
    }
    if (persona_viewed[0] == nullptr) {
        return false;
    }
    for (ggml_tensor * t : persona_tensors()) {
        if (t != nullptr) {
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
    }
    return true;
}

// The bytes one mind's storage takes: one stream slot (0: KV on more than one device).
size_t llama_kv_cache::persona_storage_bytes(std::optional<llama_persona_view::plane_pitch> pitch) const {
    if (pitch && (persona_pool() || v_trans)) {
        return 0;
    }
    return llama_persona_view::bytes(storage_shape(persona_slot_tensors(), persona_pool(), persona_rows).t, pitch);
}

// Whether her storage can be memory the caller owns (a mapped file): the KV device wraps host memory. Where it cannot
// (CUDA), the fork reserves her storage in its own device memory instead, viewed the same way.
bool llama_kv_cache::persona_storage_viewable() const {
    return persona_by_pointer() && persona_storage_bytes() > 0 && llama_persona_view::viewable(persona_tensors());
}

// Her storage built over `base..base+bytes`, memory the caller owns (her mapped file, UNIFIED-PAGING.md "One kind of
// block"), on every device: viewed where the device wraps host memory, her rows' home that moves copy through elsewhere.
llama_persona_move llama_kv_cache::persona_attach_storage(llama_persona_blocks & blocks, void * base, size_t bytes) const {
    auto & part = llama_kv_part_of(blocks, persona_part); // her attention rows, or her indexer keys (this cache's part)
    if (part.storage.held()) {
        return llama_persona_move::stream_not_empty; // she already holds storage: attach once, before her first move
    }
    llama_persona_tensors built;
    const storage_shape shape(persona_slot_tensors(), persona_pool(), persona_rows);
    using llama_persona_view::viewing;
    const auto pitch = part.storage.pitch;
    const viewing how = pitch && pitch->role == llama_persona_view::plane_pitch::use::source_only ? viewing::archive :
                        persona_paged() ? viewing::by_page : persona_by_pointer() ? viewing::whole : viewing::copied;
    const llama_persona_move attached = llama_persona_view::attach(shape.t, base, bytes, how, built, pitch);
    if (attached == llama_persona_move::done) {
        part.storage = split(std::move(built));
        part.storage.pitch = pitch;
        part.storage.attached_bytes = llama_persona_view::bytes(shape.t, pitch);
    }
    return attached;
}


// A stream's scratch (paged): storage like a mind's over `base..base+bytes` (anonymous memory the cache owns), viewed a
// page at a time as its rows reach each page.
llama_kv_storage llama_kv_cache::persona_scratch_storage(void * base, size_t bytes) const {
    llama_persona_tensors built;
    const storage_shape shape(persona_slot_tensors(), false, 0);
    if (llama_persona_view::attach(shape.t, base, bytes, llama_persona_view::viewing::by_page, built) != llama_persona_move::done) {
        throw std::runtime_error("failed to build a K/V stream's scratch");
    }
    return split(std::move(built));
}

// A storage dropped while a stream views it points that stream back at its own memory first, and a cache destroyed
// while viewing a storage lets go of it: neither side can hold a pointer the other has freed. A storage moves only
// while no stream views it (her blocks are built once, before any bind).
llama_kv_storage::llama_kv_storage(llama_kv_storage && other) noexcept
    : ctxs(std::move(other.ctxs)), bufs(std::move(other.bufs)), k(std::move(other.k)), v(std::move(other.v)),
      pages(std::move(other.pages)), dev(other.dev), attached_bytes(other.attached_bytes), pitch(other.pitch), device_views(other.device_views), by_page(other.by_page),
      n_pages(other.n_pages), let_go(std::move(other.let_go)) {
    GGML_ASSERT(other.viewer == nullptr && "a viewed storage never moves");
    GGML_ASSERT(other.never_lent() && "a storage in a borrow, or revoked from one, never moves");
}

llama_kv_storage & llama_kv_storage::operator=(llama_kv_storage && other) noexcept {
    GGML_ASSERT(viewer == nullptr && other.viewer == nullptr && "a viewed storage never moves");
    GGML_ASSERT(never_lent() && other.never_lent() && "a storage in a borrow, or revoked from one, never moves");
    ctxs = std::move(other.ctxs);
    bufs = std::move(other.bufs);
    k    = std::move(other.k);
    v    = std::move(other.v);
    pages = std::move(other.pages);
    dev   = other.dev;
    attached_bytes = other.attached_bytes;
    pitch = other.pitch;
    device_views   = other.device_views;
    by_page        = other.by_page;
    n_pages        = other.n_pages;
    let_go         = std::move(other.let_go);
    return *this;
}

size_t llama_kv_storage::reached_bytes() const {
    size_t bytes = 0;
    each_device_buffer([&](ggml_backend_buffer_t buf) { bytes += ggml_backend_buffer_get_size(buf); });
    return bytes;
}

uint32_t llama_kv_storage::page_count() const {
    if (dev == nullptr || unwrapped()) {
        return 0;
    }
    return pages.empty() ? uint32_t(!bufs.empty()) : n_pages;
}

size_t llama_kv_storage::page_bytes(uint32_t p) const {
    size_t bytes = 0;
    each_page_buffer(p, [&](ggml_backend_buffer_t buf) { bytes += ggml_backend_buffer_get_size(buf); });
    return bytes;
}

bool llama_kv_storage::page_resident(uint32_t p) const {
    return p >= let_go.size() || let_go[p] == 0;
}

// Each page's buffers made resident or let go together; a page her rows have not reached has none, so it changes
// nothing. A page wrapped later is resident as it is wrapped, and only a bound mind's rows reach new pages.
uint32_t llama_kv_storage::set_pages_resident(uint32_t first, uint32_t count, bool want) {
    const uint32_t n = page_count();
    const uint32_t end = first >= n ? first : first + std::min(count, n - first);
    if (!want && let_go.size() < n) {
        let_go.resize(n, 0);
    }
    uint32_t changed = 0;
    for (uint32_t p = first; p < end; ++p) {
        if (page_resident(p) == want || page_bytes(p) == 0) {
            continue;
        }
        each_page_buffer(p, [&](ggml_backend_buffer_t buf) { ggml_backend_buffer_set_resident(buf, want); });
        let_go[p] = want ? 0 : 1;
        ++changed;
    }
    return changed;
}

bool llama_kv_storage::request_all() {
    return set_pages_resident(0, page_count(), true) > 0;
}

llama_kv_storage::~llama_kv_storage() {
    release_borrow(); // llama-kv-cache-fork.cpp
    GGML_ASSERT(borrowers.empty() && "a storage other streams read pages of was destroyed before them");
    if (viewer != nullptr) {
        viewer->persona_view(viewer_stream, nullptr);
    }
}

llama_kv_cache::~llama_kv_cache() {
    persona_release_borrows(); // llama-kv-cache-fork.cpp: before any viewed storage goes, in whatever order
    for (uint32_t s = 0; s < persona_viewed.size(); ++s) {
        if (persona_viewed[s] == nullptr) {
            continue;
        }
        if (persona_paged()) { // nothing steps again: let go of what each stream views, its scratch included
            persona_viewed[s]->viewer = nullptr;
            persona_viewed[s] = nullptr;
            continue;
        }
        persona_view(s, nullptr);
    }
}
