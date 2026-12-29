// Pooled embeddings of independent windows, with and without persistent KV (llama_context_params::independent_embeddings).
//
// The cacheless path must give the vectors the cached one gives, and must be the path that ran: a comparison of the
// cached path with itself always agrees (it did, 2026-12-29), so this exits unless one context has memory and the other
// has none. Byte-identical on the CPU, where K and V are rounded to F16 either way before flash attention; another
// device is held to a cosine of 0.99999 and its worst component is printed.
//
// usage: test-embed-independent -m model.gguf [-ngl N]

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr uint32_t WINDOW = 512;

static void require(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

static llama_context_params independent() {
    auto params                   = llama_context_default_params();
    params.n_ctx                  = WINDOW;
    params.n_batch                = WINDOW;
    params.n_ubatch               = WINDOW;
    params.n_seq_max              = 1;
    params.embeddings             = true;
    params.embeddings_only        = true;
    params.independent_embeddings = true;
    params.pooling_type           = LLAMA_POOLING_TYPE_LAST;
    params.type_k                 = GGML_TYPE_F16;
    params.type_v                 = GGML_TYPE_F16;
    params.flash_attn_type        = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    return params;
}

static std::vector<float> embed(llama_context * ctx, int n_vocab, int salt, int n) {
    if (auto * memory = llama_get_memory(ctx)) {
        llama_memory_clear(memory, true);
    }
    common_batch batch(ctx);
    for (int i = 0; i < n; ++i) {
        batch.add(1 + (i * 7 + salt * 13) % (n_vocab - 1), i, 0, i + 1 == n);
    }
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode");
    const float * v = llama_get_embeddings_seq(ctx, 0);
    require(v != nullptr, "a pooled vector");
    return std::vector<float>(v, v + llama_model_n_embd(llama_get_model(ctx)));
}

int main(int argc, char ** argv) {
    require((argc == 3 || argc == 5) && std::strcmp(argv[1], "-m") == 0, "usage: test-embed-independent -m model.gguf [-ngl N]");
    ggml_backend_load_all();
    llama_backend_init();
    auto load         = llama_model_default_params();
    load.n_gpu_layers = argc == 5 ? std::atoi(argv[4]) : 0;
    llama_model * model = llama_model_load_from_file(argv[2], load);
    require(model != nullptr, "the model");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // what this catches: a context that drops the memory a later batch, another sequence or a sampler would read
    auto keeps_memory = [&](const char * what, llama_context_params params, bool kept) {
        llama_context * ctx = llama_init_from_model(model, params);
        // Metal has no flash attention over a quantized cache and refuses the context: nothing to ask of it there
        if (ctx == nullptr && load.n_gpu_layers != 0 && params.type_k == GGML_TYPE_Q8_0) {
            fprintf(stderr, "not asked: %s (this device refuses such a context)\n", what);
            return;
        }
        require(ctx != nullptr, what);
        require((llama_get_memory(ctx) != nullptr) == kept, what);
        llama_free(ctx);
    };
    keeps_memory("independent windows need none", independent(), false);
    auto p = independent(); p.independent_embeddings = false; keeps_memory("not asked for: kept", p, true);
    p = independent(); p.embeddings_only = false;             keeps_memory("logits read too: kept", p, true);
    p = independent(); p.n_seq_max = 2;                       keeps_memory("two sequences: kept", p, true);
    p = independent(); p.n_ubatch = WINDOW / 2;               keeps_memory("a window read in two parts: kept", p, true);
    p = independent(); p.type_k = GGML_TYPE_Q8_0;             keeps_memory("a quantized cache: kept", p, true);
    p = independent(); p.kv_unified = true;                   keeps_memory("a unified cache: kept", p, true);

    p = independent();
    p.independent_embeddings = false;
    llama_context * cached = llama_init_from_model(model, p);
    llama_context * direct = llama_init_from_model(model, independent());
    require(cached != nullptr && direct != nullptr, "both contexts");
    require(llama_get_memory(cached) != nullptr && llama_get_memory(direct) == nullptr, "two paths to compare");

    const bool on_cpu = load.n_gpu_layers == 0;
    float      worst  = 0.0f;
    for (int salt : { 1, 2 }) {
        for (int n : { 1, 2, 7, 33, 128, 511, 512 }) { // salted and never in order of length: nothing of one text may reach the next
            const auto want = embed(cached, n_vocab, salt, n), got = embed(direct, n_vocab, salt, n);
            double dot = 0, a = 0, b = 0;
            for (size_t i = 0; i < want.size(); ++i) {
                dot += (double) want[i] * got[i];
                a   += (double) want[i] * want[i];
                b   += (double) got[i] * got[i];
                worst = std::max(worst, std::fabs(want[i] - got[i]));
            }
            require(a > 0 && std::isfinite(a) && std::isfinite(b), "a vector that says something");
            require(dot / std::sqrt(a * b) >= 0.99999, "the same direction");
            require(!on_cpu || std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0, "byte-identical on the CPU");
        }
        require(embed(direct, n_vocab, salt, 33) != embed(direct, n_vocab, salt + 5, 33), "another text is another vector");
    }
    llama_free(cached);
    llama_free(direct);
    llama_model_free(model);
    fprintf(stderr, "independent embeddings: the cached path's vectors, worst component off by %g\n", worst);
    return 0;
}
