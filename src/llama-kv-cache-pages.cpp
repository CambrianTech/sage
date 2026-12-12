// Continuum fork (UNIFIED-PAGING.md, "Paged K/V below every model"; ggml_set_pages): at more than one stream each
// layer's K and V are paged tensors with one page per stream. Binding a mind to a stream rewrites that stream's entry
// in each table to her storage; every op that reads or writes the cache (set_rows, get_rows, flash attention, every
// model's own views) then reads her storage in place. A switch between minds moves no byte, the step still decodes
// every bound mind in one dispatch (the M5, 12-10: 62 tok/s at 1 stream, 140 at 4), and no model's graph changes.
//
// Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"

#include "llama-impl.h"

#include <map>
#include <stdexcept>

// Paged wherever there is more than one stream, they are not one pool (a pool is every mind's cells in one stream; the
// paging cut deletes it), and every layer's backend addresses a page table (a capability measured at construction:
// Metal today; CUDA's half is Codex's, until which its streams move by copy as before).
bool llama_kv_cache::persona_paged() const {
    return !persona_pages.k.empty();
}

namespace {
// an unpaged tensor over `root`'s page `s`: the stream's own memory, for the ops that do not read a page table
ggml_tensor * own_page(ggml_context * ctx, const ggml_tensor * root, uint32_t s) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, root->type, root->ne[0], root->ne[1]);
    t->data   = static_cast<char *>(root->data) + s * root->nb[2];
    t->buffer = root->buffer;
    return t;
}

// the table entry that places page memory `at` (a tensor in some buffer) under `root`
int64_t page_entry(const ggml_tensor * root, const ggml_tensor * at) {
    const size_t off = static_cast<const char *>(at->data) - static_cast<const char *>(ggml_backend_buffer_get_base(at->buffer));
    int64_t entry = 0;
    if (!ggml_backend_page_offset(root, at->buffer, off, &entry)) {
        throw std::runtime_error("the K/V cache's backend cannot address this memory through a page table");
    }
    return entry;
}
} // namespace

void llama_kv_cache::persona_pages_init() {
    persona_viewed.assign(n_stream, nullptr);
    if (n_stream == 1 || persona_pool()) {
        return;
    }
    for (const auto & layer : layers) {
        for (const ggml_tensor * root : { layer.k, layer.v }) {
            int64_t entry = 0;
            const size_t off = root ? static_cast<const char *>(root->data) - static_cast<const char *>(ggml_backend_buffer_get_base(root->buffer)) : 0;
            if (root != nullptr && !ggml_backend_page_offset(root, root->buffer, off, &entry)) {
                LLAMA_LOG_INFO("%s: %s addresses no page table: streams move by copy\n", __func__, ggml_backend_buffer_name(root->buffer));
                return;
            }
        }
    }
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
    // the streams' own pages are aliases of memory the cache already holds: a context of their own, never allocated
    ggml_init_params alias_params = { /*.mem_size =*/ 2 * layers.size() * n_stream * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * aliases = ggml_init(alias_params);
    persona_pages.ctxs.emplace_back(aliases);
    persona_pages.k.assign(layers.size(), nullptr);
    persona_pages.v.assign(layers.size(), nullptr);
    persona_pages.own_k.assign(layers.size() * n_stream, nullptr);
    persona_pages.own_v.assign(layers.size() * n_stream, nullptr);
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table, own] : { std::tuple { layers[i].k, &persona_pages.k[i], &persona_pages.own_k },
                                         std::tuple { layers[i].v, &persona_pages.v[i], &persona_pages.own_v } }) {
            if (root == nullptr) {
                continue;
            }
            *table = ggml_new_tensor_1d(ctx_for(root), GGML_TYPE_I64, n_stream);
            for (uint32_t s = 0; s < n_stream; ++s) {
                (*own)[i * n_stream + s] = own_page(aliases, root, s);
            }
        }
    }
    for (auto [buft, ctx] : ctx_of) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (buf == nullptr) {
            throw std::runtime_error("failed to allocate the K/V page tables");
        }
        persona_pages.bufs.emplace_back(buf);
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table] : { std::pair { layers[i].k, persona_pages.k[i] }, std::pair { layers[i].v, persona_pages.v[i] } }) {
            if (root != nullptr) {
                ggml_set_pages(root, table, root->nb[2]);
            }
        }
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        persona_point_pages(s, nullptr);
    }
}

// Stream `s`'s page in every layer's K and V placed at her storage, or (`nullptr`) back at the stream's own page.
void llama_kv_cache::persona_point_pages(uint32_t s, const llama_kv_storage * storage) {
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, table, own, hers] : {
                 std::tuple { layers[i].k, persona_pages.k[i], persona_pages.own_k[i * n_stream + s], storage ? storage->k[i] : nullptr },
                 std::tuple { layers[i].v, persona_pages.v[i], persona_pages.own_v[i * n_stream + s], storage ? storage->v[i] : nullptr } }) {
            if (root == nullptr) {
                continue;
            }
            if (hers != nullptr) {
                GGML_ASSERT(ggml_nbytes(hers) == root->page_bytes && "her storage is one stream's page");
            }
            const int64_t entry = page_entry(root, hers != nullptr ? hers : own);
            ggml_backend_tensor_set(table, &entry, s * sizeof(int64_t), sizeof(int64_t));
        }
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
