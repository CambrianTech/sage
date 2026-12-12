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
// ever read. A parked mind's pages end their residency, so the OS may page them out to her file.
//
// Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"

#include "llama-impl.h"

#include <algorithm>
#include <map>
#include <numeric> // std::gcd
#include <stdexcept>

// Paged wherever every layer's backend addresses a page table (a capability measured at construction: Metal today;
// CUDA's half is Codex's, until which its streams move by copy or repoint as before), V is not transposed (a page holds
// whole cells: flash attention), and the streams are not one pool (a pool is every mind's cells in one stream; the
// paging cut deletes it).
bool llama_kv_cache::persona_paged() const {
    return !persona_pages.k.empty();
}

namespace {
// an unpaged tensor over `root`'s stream `s`: the stream's own memory, for the ops that do not read a page table
ggml_tensor * own_page(ggml_context * ctx, const ggml_tensor * root, uint32_t s) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, root->type, root->ne[0], root->ne[1]);
    t->data   = static_cast<char *>(root->data) + s * root->nb[2];
    t->buffer = root->buffer;
    return t;
}

size_t offset_in(ggml_backend_buffer_t buf, const void * at) {
    return static_cast<const char *>(at) - static_cast<const char *>(ggml_backend_buffer_get_base(buf));
}

// the table entry that places the page memory at `at` (inside `buf`) under `root`
int64_t page_entry(const ggml_tensor * root, ggml_backend_buffer_t buf, const void * at) {
    int64_t entry = 0;
    if (!ggml_backend_page_offset(root, buf, offset_in(buf, at), &entry)) {
        throw std::runtime_error("the K/V cache's backend cannot address this memory through a page table");
    }
    return entry;
}

// The rows of a page: the largest power of two that divides the stream's cells and is at most 65,536 rows, so a page
// holds whole tiles of the attention kernels (at most 64 rows) wherever the stream does. 65,536 rows bound the residency
// a bound mind over-reaches by (at most one partly used page per layer's K and V: 19 MB of Q4_0 K at 512 values a row)
// and the device buffers a long mind needs (16 per tensor at a 1,048,576-token window).
uint32_t page_rows_of(uint32_t kv_size) {
    return std::gcd(kv_size, 65536u);
}
} // namespace

void llama_kv_cache::persona_pages_init() {
    persona_viewed.assign(n_stream, nullptr);
    if (persona_pool() || v_trans) {
        return;
    }
    const uint32_t rows = page_rows_of(get_size());
    if (rows % 64 != 0) {
        LLAMA_LOG_INFO("%s: %u cells per stream divide into no pages of whole attention tiles: streams move by copy\n", __func__, get_size());
        return;
    }
    for (const auto & layer : layers) {
        for (const ggml_tensor * root : { layer.k, layer.v }) {
            int64_t entry = 0;
            if (root != nullptr && !ggml_backend_page_offset(root, root->buffer, offset_in(root->buffer, root->data), &entry)) {
                LLAMA_LOG_INFO("%s: %s addresses no page table: streams move by copy\n", __func__, ggml_backend_buffer_name(root->buffer));
                return;
            }
        }
    }
    persona_pages.rows     = rows;
    persona_pages.n_stream = get_size() / rows;
    const uint32_t n_pages = n_stream * persona_pages.n_stream;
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
    // the streams' own memory as unpaged aliases of memory the cache already holds: a context of their own, never allocated
    ggml_init_params alias_params = { /*.mem_size =*/ 2 * layers.size() * n_stream * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * aliases = ggml_init(alias_params);
    persona_pages.ctxs.emplace_back(aliases);
    persona_pages.k.assign(layers.size(), nullptr);
    persona_pages.v.assign(layers.size(), nullptr);
    persona_pages.own_k.assign(layers.size() * n_stream, nullptr);
    persona_pages.own_v.assign(layers.size() * n_stream, nullptr);
    size_t largest = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table, own] : { std::tuple { layers[i].k, &persona_pages.k[i], &persona_pages.own_k },
                                         std::tuple { layers[i].v, &persona_pages.v[i], &persona_pages.own_v } }) {
            if (root == nullptr) {
                continue;
            }
            *table = ggml_new_tensor_1d(ctx_for(root), GGML_TYPE_I64, n_pages);
            for (uint32_t s = 0; s < n_stream; ++s) {
                (*own)[i * n_stream + s] = own_page(aliases, root, s);
            }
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
    for (uint32_t s = 0; s < n_stream; ++s) {
        persona_point_pages(s, nullptr);
    }
}

// Her pages `[from, to)` (runs of `rows` cells of every layer's K and V) wrapped for the device where not yet, and, when
// stream `s` views her now, its entries pointed at them: before a write lands in them or a bind reads her rows there.
void llama_kv_cache::persona_reach(llama_kv_storage & storage, uint32_t from, uint32_t to) {
    const uint32_t n = persona_pages.n_stream;
    to = std::min(to, n);
    if (storage.pages.empty()) {
        storage.pages.resize(size_t(n) * 2 * layers.size());
    }
    const bool viewed = storage.viewer == this;
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table, hers, at] : { std::tuple { layers[i].k, persona_pages.k[i], storage.k[i], size_t(2 * i) },
                                              std::tuple { layers[i].v, persona_pages.v[i], storage.v[i], size_t(2 * i + 1) } }) {
            if (root == nullptr) {
                continue;
            }
            const size_t bytes = size_t(persona_pages.rows) * hers->nb[1];
            for (uint32_t p = from; p < to; ++p) {
                auto & page = storage.pages[at * n + p];
                if (page != nullptr) {
                    continue;
                }
                char * memory = static_cast<char *>(hers->data) + p * bytes;
                page.reset(ggml_backend_dev_buffer_from_host_ptr(storage.dev, memory, bytes, bytes));
                if (page == nullptr) {
                    throw std::runtime_error("the device could not wrap a page of her K/V storage");
                }
                if (viewed) {
                    const int64_t entry = page_entry(root, page.get(), memory);
                    ggml_backend_tensor_set(table, &entry, (size_t(storage.viewer_stream) * n + p) * sizeof(int64_t), sizeof(int64_t));
                }
            }
        }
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

// Stream `s`'s entries in every layer's K and V placed at her storage's pages (a page she has not reached: the zero
// page), or (`nullptr`) back at the stream's own memory. Her pages are resident while she is bound and only then.
void llama_kv_cache::persona_point_pages(uint32_t s, llama_kv_storage * storage) {
    const uint32_t n = persona_pages.n_stream;
    std::vector<int64_t> entries(n);
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table, own, hers, at] : {
                 std::tuple { layers[i].k, persona_pages.k[i], persona_pages.own_k[i * n_stream + s], storage ? storage->k[i] : nullptr, size_t(2 * i) },
                 std::tuple { layers[i].v, persona_pages.v[i], persona_pages.own_v[i * n_stream + s], storage ? storage->v[i] : nullptr, size_t(2 * i + 1) } }) {
            if (root == nullptr) {
                continue;
            }
            const size_t bytes = size_t(persona_pages.rows) * root->nb[1];
            for (uint32_t p = 0; p < n; ++p) {
                if (storage == nullptr) {
                    entries[p] = page_entry(root, root->buffer, static_cast<const char *>(own->data) + p * bytes);
                    continue;
                }
                GGML_ASSERT(ggml_nbytes(hers) == root->nb[2] && "her storage is one stream's cells");
                const ggml_backend_buffer_t page = storage->pages.empty() ? nullptr : storage->pages[at * n + p].get();
                entries[p] = page != nullptr ? page_entry(root, page, static_cast<const char *>(hers->data) + p * bytes)
                                             : page_entry(root, persona_pages.zero.get(), ggml_backend_buffer_get_base(persona_pages.zero.get()));
            }
            ggml_backend_tensor_set(table, entries.data(), size_t(s) * n * sizeof(int64_t), n * sizeof(int64_t));
        }
    }
}

// Her wrapped pages made resident (bound) or let go (parked), so a parked mind's memory is the OS's to page out.
void llama_kv_cache::persona_resident(llama_kv_storage & storage, bool resident) {
    for (auto & page : storage.pages) {
        if (page != nullptr) {
            ggml_backend_buffer_set_resident(page.get(), resident);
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
    return persona_viewed[s] != nullptr ? persona_viewed[s]->k[i] : persona_pages.own_k[i * n_stream + s];
}

ggml_tensor * llama_kv_cache::persona_stream_v(size_t i, uint32_t s) const {
    if (layers[i].v == nullptr) {
        return nullptr;
    }
    if (!persona_paged()) {
        return layers[i].v_stream[s];
    }
    return persona_viewed[s] != nullptr ? persona_viewed[s]->v[i] : persona_pages.own_v[i * n_stream + s];
}
