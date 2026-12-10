// Continuum fork (card f3f7b030): what one mind's step costs in a unified KV pool against her own stream, with her
// context `-c` tokens deep (default 4096). -m a model; -ctk/-ctv the type her K and V are stored as (a quantized
// cache takes other kernels). A timing validator: it prints, and gates nothing but a decode that fails.
//
// what this catches: a pool whose attention walks every row a mind holds where her stream's walks only the cells the
// model selects (Qwen4's sparse attention on Metal: an op with K/V row lists fell to the dense kernels, so a pool
// mind's step grew with her depth and a stream mind's did not), and any backend where the two layouts' steps part
// as her context deepens. `POOL_DEPTH_ONLY=pool|streams` runs one layout (to compare two builds).
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr int STEPS = 32;
static constexpr int OTHER = 64; // the second mind's tokens: the pool holds more than one mind's cells

static void require(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "test-persona-pool-depth: FAILED: %s\n", message);
        exit(1);
    }
}

struct reading {
    double              prefill_tps = 0;
    double              step_ms     = 0;
    std::vector<llama_token> picked;
    std::vector<float>  last; // the last step's logits
};

static llama_token greedy(const float * logits, int n_vocab) {
    int best = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

static reading read(llama_model * model, bool pool, int depth, int n_batch, ggml_type type_k, ggml_type type_v) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx           = (uint32_t) (depth + STEPS + OTHER + 256) * 2;
    p.n_batch         = n_batch;
    p.n_ubatch        = n_batch;
    p.n_seq_max       = 2;
    p.kv_unified      = pool;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.type_k          = type_k;
    p.type_v          = type_v;
    llama_context * ctx = llama_init_from_model(model, p);
    require(ctx != nullptr, pool ? "pool context" : "stream context");
    if (pool && !getenv("POOL_DEPTH_ROWS_UNSAID")) {
        // her rows, said as a pool's owner says them: unsaid, the worst-case graph is one pad and every ubatch that
        // deepens her past it retakes the reserve, which a serving context never does
        require(llama_persona_pool_set_rows(ctx, p.n_ctx / 2), "a mind's rows");
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_pos pos[2] = { 0, 0 };
    auto add = [&](int mind, llama_token t, bool logits) {
        const int32_t at = llama_batch_ext_add_token(batch, mind, t);
        require(at >= 0, "batch add");
        require(llama_batch_ext_set_pos(batch, at, &pos[mind]), "batch pos");
        ++pos[mind];
        require(llama_batch_ext_set_output_logits(batch, at, logits), "batch output");
        return at;
    };
    auto prefill = [&](int mind, int n) {
        std::mt19937 rng(1000 + mind);
        std::uniform_int_distribution<int> pick(10, n_vocab - 1);
        int32_t last = -1;
        for (int done = 0; done < n;) {
            llama_batch_ext_clear(batch);
            const int take = std::min(n_batch, n - done);
            for (int i = 0; i < take; ++i) {
                last = add(mind, pick(rng), done + i + 1 == n);
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "prefill");
            done += take;
        }
        return greedy(llama_get_logits_ith(ctx, last), n_vocab);
    };

    reading out;
    prefill(1, OTHER);
    const int64_t t0 = ggml_time_us();
    llama_token next = prefill(0, depth);
    llama_synchronize(ctx);
    out.prefill_tps = depth / ((ggml_time_us() - t0) / 1e6);

    const int64_t t1 = ggml_time_us();
    for (int s = 0; s < STEPS; ++s) {
        llama_batch_ext_clear(batch);
        const int32_t at = add(0, next, true);
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "step");
        const float * logits = llama_get_logits_ith(ctx, at);
        next = greedy(logits, n_vocab);
        out.picked.push_back(next);
        if (s + 1 == STEPS) {
            out.last.assign(logits, logits + n_vocab);
        }
    }
    out.step_ms = (ggml_time_us() - t1) / 1000.0 / STEPS;

    llama_batch_ext_free(batch);
    llama_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = params.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mp);
    require(model != nullptr, "model");

    const int depth   = params.n_ctx > 0 ? (int) params.n_ctx : 4096;
    const int n_batch = params.n_batch > 0 ? std::min((int) params.n_batch, 2048) : 2048;
    const char * only = getenv("POOL_DEPTH_ONLY");
    const bool run_streams = only == nullptr || strcmp(only, "streams") == 0;
    const bool run_pool    = only == nullptr || strcmp(only, "pool") == 0;
    require(run_streams || run_pool, "POOL_DEPTH_ONLY is pool or streams");

    reading streams, pool;
    if (run_streams) {
        streams = read(model, false, depth, n_batch, params.cache_type_k, params.cache_type_v);
        fprintf(stderr, "test-persona-pool-depth: streams: depth %d, prefill %.1f tok/s, step %.3f ms\n", depth, streams.prefill_tps, streams.step_ms);
    }
    if (run_pool) {
        pool = read(model, true, depth, n_batch, params.cache_type_k, params.cache_type_v);
        fprintf(stderr, "test-persona-pool-depth: pool:    depth %d, prefill %.1f tok/s, step %.3f ms\n", depth, pool.prefill_tps, pool.step_ms);
    }
    if (run_streams && run_pool) {
        size_t same = 0;
        for (size_t i = 0; i < pool.picked.size(); ++i) {
            same += pool.picked[i] == streams.picked[i];
        }
        const bool bytes = memcmp(pool.last.data(), streams.last.data(), pool.last.size() * sizeof(float)) == 0;
        fprintf(stderr, "test-persona-pool-depth: %d steps: same token %zu, last step's logits byte-identical=%d; pool/streams step %.2fx\n",
                STEPS, same, bytes ? 1 : 0, pool.step_ms / streams.step_ms);
    }

    llama_model_free(model);
    return 0;
}
