// Continuum fork (UNIFIED-PAGING.md, "Paged K/V below every model"; ggml_set_pages): each layer's K and V are paged
// tensors whose pages are runs of `page_rows` cells of one stream. Binding a mind to a stream rewrites that stream's
// entries in each table to her storage; every op that reads or writes the cache (set_rows, get_rows, flash attention,
// every model's own views) then reads her storage in place. A switch between minds moves no byte, the step still decodes
// every bound mind in one dispatch, and no model's graph changes.
//
// Her storage is her mapped file, her whole window (her address space). The device wraps a page of it only when her
// rows first reach that page (a write, or a bind that brings rows she already holds), because a device buffer over host
// memory is made resident whole: wrapping her whole window at a bind faulted in and wrote all of it (the M5, 12-12:
// 7.1 GB per bind at a 1,048,576-token window). A page she has not reached reads one zero page, which only masked rows
// ever read. A swap only rewrites table entries: a parked mind's pages stay resident until the memory owner ends their
// residency a page at a time (llama_persona_set_pages_resident, UNIFIED-PAGING.md "The pager"), and a bind (persona_view)
// requests every page again that it had let go.
//
// The paged roots (each layer's K and V) hold no memory: ops read them through their tables alone (paged_at), so they
// are address space (ggml_backend_buft_alloc_reserved), never allocated, cleared or resident. A stream no mind is bound
// to views its scratch: storage like hers over anonymous memory, reached a page at a time, so a request no mind owns
// takes only the pages it writes (the stream's own full-window cells took 7.6 GB of the M5's working set, 2026-12-13).
//
// Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-persona-view.h"

#include <algorithm>
#include <map>
#include <numeric> // std::gcd
#include <stdexcept>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

// Paged wherever every layer's backend addresses a page table (a capability measured at construction: Metal today;
// CUDA's half is Codex's, until which its streams move by copy or repoint as before), V is not transposed (a page holds
// whole cells: flash attention), and the streams are not one pool (a pool is every mind's cells in one stream; the
// paging cut deletes it).
bool llama_kv_cache::persona_paged() const {
    return !persona_pages.k.empty();
}

// What an owner prices a bind by before it happens: her rows reach whole pages of this many rows.
uint32_t llama_kv_cache::persona_page_rows() const {
    return persona_paged() ? persona_pages.rows : 0;
}

// The worst-case graph of a paged cache is reserved at the rows its minds have reached, whole pages, never at its
// address space: reserved at a 1,048,576-token window a stream took 5.7 GB of Metal compute, 10.1 GB for one, though a
// step's mask spans only the cells used (get_n_kv); minds near 300k paid for 1M (the M5, 2026-12-16 04:34Z,
// pool_footprint). A step that needs more than was reserved says so (persona_reserve_meets), and the context retakes
// the reserve before it builds that step (llama_context::persona_reserve_grow), a page at a time so it is retaken at
// most once per page a mind's rows cross. Unpaged caches reserve as upstream does.
uint32_t llama_kv_cache::persona_reserve_n_kv(uint32_t full) const {
    if (!persona_paged()) {
        return full;
    }
    return std::min(full, std::max(persona_pages.rows, persona_pages.reserved));
}

void llama_kv_cache::persona_reserve_meets(uint32_t n_kv) {
    if (persona_paged()) {
        persona_pages.reached = std::max(persona_pages.reached, n_kv);
    }
}

bool llama_kv_cache::persona_reserve_outgrown() {
    if (!persona_paged() || persona_pages.reached <= persona_reserve_n_kv(get_size())) {
        return false;
    }
    persona_pages.reserved = std::min(get_size(), (uint32_t) GGML_PAD(persona_pages.reached, persona_pages.rows));
    return true;
}

namespace {
size_t offset_in(ggml_backend_buffer_t buf, const void * at) {
    return static_cast<const char *>(at) - static_cast<const char *>(ggml_backend_buffer_get_base(buf));
}

// the entry of `table` that places the page memory at `at` (inside `buf`): its delta from the table, the pages' anchor
int64_t page_entry(const ggml_tensor * table, ggml_backend_buffer_t buf, const void * at) {
    int64_t entry = 0;
    if (!ggml_backend_page_offset(table, buf, offset_in(buf, at), &entry)) {
        throw std::runtime_error("the K/V cache's backend cannot address this memory through a page table");
    }
    return entry;
}

// The rows of a page: the largest power of two that divides the stream's cells and is at most 65,536 rows, so a page
// holds whole tiles of the attention kernels (at most 64 rows) wherever the stream does. 65,536 rows bound the residency
// a bound mind over-reaches by (at most one partly used page per layer's K and V: 19 MB of Q4_0 K at 512 values a row)
// and the device buffers a long mind needs (16 per tensor at a 1,048,576-token window).
uint32_t page_rows_cap = 65536u; // a test's smaller pages (llama_kv_cache::persona_page_rows_at_most)
uint32_t page_rows_of(uint32_t kv_size) {
    return std::gcd(kv_size, page_rows_cap);
}
} // namespace

bool llama_kv_cache::persona_page_addressable(const ggml_tensor * table, ggml_backend_buffer_t buf, const void * at) const {
    int64_t entry = 0;
    return ggml_backend_page_offset(table, buf, offset_in(buf, at), &entry);
}

void llama_kv_cache::persona_page_rows_at_most(uint32_t rows) {
    page_rows_cap = rows == 0 ? 65536u : rows;
}

// Paged where every layer's buffer type reserves address space (its backend reads page tables), V is not transposed,
// the streams are not one pool, and a stream divides into pages of whole attention tiles. A measuring cache (no_alloc)
// keeps upstream's buffers, so its measure is an upper bound.
bool llama_kv_cache::persona_pages_plan(const std::vector<ggml_backend_buffer_type_t> & bufts) {
    if (persona_pool() || v_trans || ctxs_bufs.no_alloc || bufts.empty()) {
        return false;
    }
    if (page_rows_of(get_size()) % 64 != 0) {
        LLAMA_LOG_INFO("%s: %u cells per stream divide into no pages of whole attention tiles: streams move by copy\n", __func__, get_size());
        return false;
    }
    for (ggml_backend_buffer_type_t buft : bufts) {
        if (!ggml_backend_buft_reserves(buft)) {
            LLAMA_LOG_INFO("%s: %s reads no page tables: streams move by copy\n", __func__, ggml_backend_buft_name(buft));
            return false;
        }
        if (!llama_persona_view::wraps_host_memory(buft)) { // her pages are host memory, which this device cannot read in place
            LLAMA_LOG_INFO("%s: %s has its own memory: streams move by copy\n", __func__, ggml_backend_buft_name(buft));
            return false;
        }
    }
    return true;
}

// The layers' K and V on `buft`: address space only where the cache pages (no byte is allocated, cleared or resident),
// upstream's cleared buffer elsewhere.
ggml_backend_buffer_t llama_kv_cache::persona_alloc(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft) {
    if (!persona_pages.planned) {
        return ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");
    }
    persona_step_view_widen(ctx.get()); // the step view's streams: address space like the rest (llama-kv-cache-step-view.cpp)
    const size_t size = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_reserved(buft, size);
    if (buf == nullptr) {
        throw std::runtime_error("failed to reserve address space for the paged K/V");
    }
    persona_pages.roots.emplace_back(buf);
    LLAMA_LOG_INFO("%s: %10s K/V: %.2f MiB of address space, no memory (paged: read through page tables)\n", __func__,
                   ggml_backend_buft_name(buft), size / 1024.0 / 1024.0);
    ggml_tallocr talloc = ggml_tallocr_new(buf);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (t->view_src == nullptr && ggml_tallocr_alloc(&talloc, t) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("failed to place the paged K/V in its address space");
        }
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (t->view_src != nullptr && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("failed to view the paged K/V");
        }
    }
    persona_pages.ctxs.emplace_back(std::move(ctx));
    return buf;
}

void llama_kv_cache::persona_scratch_free::operator()(void * memory) const {
#if defined(_WIN32)
    VirtualFree(memory, 0, MEM_RELEASE);
#else
    munmap(memory, bytes);
#endif
}

void llama_kv_cache::persona_pages_init() {
    persona_viewed.assign(n_stream, nullptr);
    if (!persona_pages.planned) {
        return;
    }
    const uint32_t rows = page_rows_of(get_size());
    persona_pages.rows     = rows;
    persona_pages.n_stream = get_size() / rows;
    persona_pages.placing.assign(persona_pages.n_stream, 0);
    const uint32_t n_pages = (n_stream + persona_step_view_slots()) * persona_pages.n_stream; // the streams, then the step view's slots
    // the tables live on each layer's own backend buffer type, one context per type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_of;
    auto ctx_for = [&](const ggml_tensor * root) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(root->buffer);
        auto it = ctx_of.find(buft);
        if (it != ctx_of.end()) {
            return it->second;
        }
        const size_t n = 2 * layers.size();
        ggml_init_params params = { /*.mem_size =*/ n * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(params);
        persona_pages.ctxs.emplace_back(ctx);
        ctx_of.emplace(buft, ctx);
        return ctx;
    };
    persona_pages.k.assign(layers.size(), nullptr);
    persona_pages.v.assign(layers.size(), nullptr);
    size_t largest = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table] : { std::pair { layers[i].k, &persona_pages.k[i] }, std::pair { layers[i].v, &persona_pages.v[i] } }) {
            if (root == nullptr) {
                continue;
            }
            *table = ggml_new_tensor_1d(ctx_for(root), GGML_TYPE_I64, n_pages);
            largest = std::max<size_t>(largest, rows * root->nb[1]);
        }
    }
    for (auto [buft, ctx] : ctx_of) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (buf == nullptr) {
            throw std::runtime_error("failed to allocate the K/V page tables");
        }
        persona_pages.bufs.emplace_back(buf);
    }
    // the zero page: what a bound mind's pages she has not reached read (only ever masked rows)
    const ggml_tensor * first = layers.front().k ? layers.front().k : layers.front().v;
    persona_pages.zero.reset(ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(first->buffer), largest));
    if (persona_pages.zero == nullptr) {
        throw std::runtime_error("failed to allocate the K/V zero page");
    }
    ggml_backend_buffer_clear(persona_pages.zero.get(), 0);
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table] : { std::pair { layers[i].k, persona_pages.k[i] }, std::pair { layers[i].v, persona_pages.v[i] } }) {
            if (root != nullptr) {
                ggml_set_pages(root, table, rows * root->nb[1]);
            }
        }
    }
    // each stream's scratch, then every stream viewing it until a mind is bound
    const size_t bytes = persona_storage_bytes();
    persona_pages.scratch.reserve(n_stream); // a viewed storage never moves
    for (uint32_t s = 0; s < n_stream; ++s) {
        persona_pages.scratch_memory.emplace_back(persona_scratch_memory(bytes), persona_scratch_free { bytes });
        persona_pages.scratch.push_back(persona_scratch_storage(persona_pages.scratch_memory.back().get(), bytes));
    }
    persona_step_view_init(); // llama-kv-cache-step-view.cpp
    for (uint32_t s = 0; s < n_stream; ++s) {
        persona_view(s, nullptr);
    }
}

// What a paged cache holds on the device itself: its page tables and the zero page. Its roots are address space, and
// a mind's pages are her storage's, counted by the owner of her residency.
void llama_kv_cache::persona_pages_breakdown(std::map<ggml_backend_buffer_type_t, size_t> & ret) const {
    for (const auto & buf : persona_pages.bufs) {
        ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
    }
    if (persona_pages.zero != nullptr) {
        ret[ggml_backend_buffer_get_type(persona_pages.zero.get())] += ggml_backend_buffer_get_size(persona_pages.zero.get());
    }
}

// Anonymous memory for a scratch, mapped from the OS and never taken from the allocator, because the stream needs two
// things of it. It reads zero wherever no row was written: a step reads the rows beside its own under the attention
// mask, and an allocator hands back a freed block with its bytes (macOS at every size from 14 to 117 MB, 2026-12-25), so
// a NaN left there was a NaN in every output of the step (the M5, 2026-12-23..25: each gene signature of one bucket and
// two of a mind's memories embedded as 1024 NaN). Upstream clears its cache "to avoid NaNs in the padding"; a paged
// cache is never cleared whole, so its memory is zero from the start. And the OS backs a page only when it is first
// touched, so the stream's window costs only the pages its rows reach. A mapping starts on a page and ends on one, which
// is what the device wraps in place.
void * llama_kv_cache::persona_scratch_memory(size_t bytes) {
#if defined(_WIN32)
    void * memory = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void * memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (memory == MAP_FAILED) {
        memory = nullptr;
    }
#endif
    if (memory == nullptr) {
        throw std::runtime_error("failed to map a K/V stream's scratch");
    }
    return memory;
}

// Her pages `[from, to)` (runs of `rows` cells of every layer's K and V) wrapped for the device where not yet, and, when
// stream `s` views her now, its entries pointed at them: before a write lands in them or a bind reads her rows there.
void llama_kv_cache::persona_reach(llama_kv_storage & storage, uint32_t from, uint32_t to) {
    const uint32_t n = persona_pages.n_stream;
    to = std::min(to, n);
    if (storage.pages.empty()) {
        storage.pages.resize(size_t(n) * 2 * layers.size());
        storage.n_pages = n;
    }
    const bool viewed = storage.viewer == this;
    bool changed = false; // an entry of the stream viewing her was written
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table, hers, at] : { std::tuple { layers[i].k, persona_pages.k[i], storage.k[i], size_t(2 * i) },
                                              std::tuple { layers[i].v, persona_pages.v[i], storage.v[i], size_t(2 * i + 1) } }) {
            if (root == nullptr) {
                continue;
            }
            const size_t bytes = size_t(persona_pages.rows) * hers->nb[1];
            for (uint32_t p = from; p < to; ++p) {
                auto & page = storage.pages[at * n + p];
                if (page != nullptr || storage.borrows(p)) { // Continuum (llama-kv-cache-fork.cpp): a borrowed page is read where its lender holds it
                    continue;
                }
                char * memory = static_cast<char *>(hers->data) + p * bytes;
                page.reset(ggml_backend_dev_buffer_from_host_ptr(storage.dev, memory, bytes, bytes));
                if (page == nullptr) {
                    throw std::runtime_error("the device could not wrap a page of her K/V storage");
                }
                if (viewed) {
                    const int64_t entry = page_entry(table, page.get(), memory);
                    ggml_backend_tensor_set(table, &entry, (size_t(storage.viewer_stream) * n + p) * sizeof(int64_t), sizeof(int64_t));
                    changed = true;
                }
            }
        }
    }
    if (changed) {
        ++persona_pages.entries[storage.viewer_stream]; // a step view slot reading this stream is behind it now
    }
}

// The pages a stream's write is about to land in, reached first (llama_kv_cache::apply_ubatch, before its graph runs).
void llama_kv_cache::persona_reach_written(const slot_info & sinfo) {
    if (!persona_paged()) {
        return;
    }
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        llama_kv_storage * storage = persona_viewed[sinfo.strm[s]];
        if (storage == nullptr || sinfo.idxs[s].empty()) {
            continue;
        }
        const auto [lo, hi] = std::minmax_element(sinfo.idxs[s].begin(), sinfo.idxs[s].end());
        persona_reach(*storage, *lo / persona_pages.rows, *hi / persona_pages.rows + 1);
    }
}

// Stream `s`'s entries in every layer's K and V placed at the pages of `storage` (a mind's, or the stream's scratch); a
// page it has not reached reads the zero page. `s` past the cache's own streams is a slot of the step view
// (llama-kv-cache-step-view.cpp), pointed at the storage one of them views.
void llama_kv_cache::persona_point_pages(uint32_t s, llama_kv_storage & storage) {
    if (s < n_stream) {
        ++persona_pages.entries[s]; // a step view slot reading this stream is behind it now
    }
    const uint32_t n = persona_pages.n_stream;
    std::vector<int64_t> & entries = persona_pages.placing; // sized with the tables (persona_pages_init)
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table, hers, at] : {
                 std::tuple { layers[i].k, persona_pages.k[i], storage.k[i], size_t(2 * i) },
                 std::tuple { layers[i].v, persona_pages.v[i], storage.v[i], size_t(2 * i + 1) } }) {
            if (root == nullptr) {
                continue;
            }
            const size_t bytes = size_t(persona_pages.rows) * root->nb[1];
            for (uint32_t p = 0; p < n; ++p) {
                GGML_ASSERT(ggml_nbytes(hers) == root->nb[2] && "her storage is one stream's cells");
                const auto [page, memory] = storage.page_at(at, n, p, hers, bytes); // hers, or a lender's (llama-kv-cache-fork.cpp)
                entries[p] = page != nullptr ? page_entry(table, page, memory)
                                             : page_entry(table, persona_pages.zero.get(), ggml_backend_buffer_get_base(persona_pages.zero.get()));
            }
            ggml_backend_tensor_set(table, entries.data(), size_t(s) * n * sizeof(int64_t), n * sizeof(int64_t));
        }
    }
}

// Zero what a stream reads of her storage: only the pages she has reached, exactly their bytes (a page's device buffer
// covers whole OS pages, which can reach into a neighbouring tensor's rows; and zeroing her unreached window would
// write all of it).
void llama_kv_cache::persona_clear_reached(llama_kv_storage & storage) {
    const uint32_t n = persona_pages.n_stream;
    for (size_t t = 0; t < storage.pages.size(); ++t) {
        if (storage.pages[t] == nullptr) {
            continue;
        }
        ggml_tensor * hers = t / n % 2 == 0 ? storage.k[t / n / 2] : storage.v[t / n / 2];
        const size_t bytes = size_t(persona_pages.rows) * hers->nb[1];
        ggml_backend_tensor_memset(hers, 0, (t % n) * bytes, bytes);
    }
}

ggml_tensor * llama_kv_cache::persona_stream_k(size_t i, uint32_t s) const {
    if (!persona_paged()) {
        return layers[i].k_stream[s];
    }
    return persona_viewed[s]->k[i]; // paged: a mind's storage or the stream's scratch, never nothing
}

ggml_tensor * llama_kv_cache::persona_stream_v(size_t i, uint32_t s) const {
    if (layers[i].v == nullptr) {
        return nullptr;
    }
    if (!persona_paged()) {
        return layers[i].v_stream[s];
    }
    return persona_viewed[s]->v[i];
}
