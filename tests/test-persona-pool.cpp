// Continuum fork (card f3f7b030): minds as sequences of ONE unified KV pool, each attending to her own cells through
// per-sequence row lists (ggml_flash_attn_ext_rows), against one stream per mind. Nothing moves when another mind
// steps: there is no bind. -m a model.
//
// what this catches: a pool whose rows path reads another mind's cells (cells interleave here: three minds of
// different prompt lengths take turns appending), a backend where the kv_rows probe fails (the pool is refused by
// name, never the dense mask over every mind's cells), and a graph rebuilt on every step (n_reused must rise).
#include "arg.h"
#include "common.h"
#include "llama.h"

#include "../src/llama-context.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "test-persona-pool: FAILED: %s\n", message);
        exit(1);
    }
}

static constexpr int MINDS = 3;
static constexpr int STEPS = 200;
static constexpr int PROMPT[MINDS] = { 40, 56, 72 }; // different lengths, so her cells interleave in the pool

// one mind's prompt: tokens drawn from the vocabulary by her own seed
static std::vector<llama_token> prompt_of(int mind, int n_vocab) {
    std::mt19937 rng(1000 + mind);
    std::uniform_int_distribution<int> pick(10, n_vocab - 1);
    std::vector<llama_token> out(PROMPT[mind]);
    for (auto & t : out) {
        t = pick(rng);
    }
    return out;
}

static llama_token greedy(const float * logits, int n_vocab) {
    return (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
}

// what one context produced: every step's logits, in order, and its counters
struct outcome {
    std::vector<std::vector<float>> logits;
    int  reused  = 0;
    bool kv_rows = false;
    double step_ms = 0.0;
};

static outcome run(llama_model * model, bool pool, int window) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx           = window * MINDS; // the pool is the minds' windows together; streams split it per mind
    p.n_batch         = window;
    p.n_ubatch        = window;
    p.n_seq_max       = MINDS;
    p.kv_unified      = pool;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, p);
    require(ctx != nullptr, pool ? "pool context" : "stream context");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    outcome out;
    out.kv_rows = ctx->get_cparams().fused_kv_rows;
    if (pool) {
        require(out.kv_rows, "the kv_rows probe failed on this backend: the pool would attend every mind's cells");
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::vector<llama_pos> pos(MINDS, 0);
    std::vector<llama_token> next(MINDS, 0);
    int32_t last = -1; // the batch index of the entry added last
    auto add = [&](int mind, llama_token t, bool logits) {
        last = llama_batch_ext_add_token(batch, mind, t);
        require(last >= 0, "batch add");
        require(llama_batch_ext_set_pos(batch, last, &pos[mind]), "batch pos");
        ++pos[mind];
        require(llama_batch_ext_set_output_logits(batch, last, logits), "batch output");
    };
    auto decode = [&](const char * what) {
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, what);
    };
    auto keep = [&](int i, int mind) {
        const float * l = llama_get_logits_ith(ctx, i);
        out.logits.emplace_back(l, l + n_vocab);
        next[mind] = greedy(l, n_vocab);
    };

    for (int m = 0; m < MINDS; ++m) { // each mind's prefill, one at a time
        llama_batch_ext_clear(batch);
        const auto tokens = prompt_of(m, n_vocab);
        for (size_t i = 0; i < tokens.size(); ++i) {
            add(m, tokens[i], i + 1 == tokens.size());
        }
        decode("prefill");
        keep(last, m);
    }

    const int64_t t0 = ggml_time_us();
    for (int s = 0; s < STEPS; ++s) { // minds take turns, one token each: nothing moves between them
        const int m = s % MINDS;
        llama_batch_ext_clear(batch);
        add(m, next[m], true);
        decode("rotating step");
        keep(0, m);
    }
    out.step_ms = (ggml_time_us() - t0) / 1000.0 / STEPS;

    llama_batch_ext_clear(batch); // every mind in one step (the lane's batched decode)
    for (int m = 0; m < MINDS; ++m) {
        add(m, next[m], true);
    }
    decode("batched step");
    for (int m = 0; m < MINDS; ++m) {
        keep(m, m);
    }

    out.reused = llama_perf_context(ctx).n_reused;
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

    const int window = 512;
    const outcome streams = run(model, false, window);
    const outcome pool    = run(model, true, window);
    require(streams.logits.size() == pool.logits.size(), "the same steps on both");

    size_t identical = 0;
    size_t same_token = 0;
    float  max_diff = 0.0f;
    for (size_t i = 0; i < pool.logits.size(); ++i) {
        const auto & a = streams.logits[i];
        const auto & b = pool.logits[i];
        identical  += std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        same_token += greedy(a.data(), (int) a.size()) == greedy(b.data(), (int) b.size());
        for (size_t j = 0; j < a.size(); ++j) {
            max_diff = std::max(max_diff, std::fabs(a[j] - b[j]));
        }
    }
    const size_t n = pool.logits.size();
    fprintf(stderr, "test-persona-pool: kv_rows probe: pool=%s streams=%s\n", pool.kv_rows ? "enabled" : "not supported",
            streams.kv_rows ? "enabled" : "off");
    fprintf(stderr, "test-persona-pool: %zu steps (%d prefills, %d rotating, %d in one batch): byte-identical=%zu same-token=%zu max|diff|=%g\n",
            n, MINDS, STEPS, MINDS, identical, same_token, max_diff);
    fprintf(stderr, "test-persona-pool: graphs reused: pool=%d streams=%d; rotating step: pool %.3f ms, streams %.3f ms; bytes moved between minds: 0 (no bind)\n",
            pool.reused, streams.reused, pool.step_ms, streams.step_ms);
    require(same_token == n, "every step picks the same token in the pool as on her own stream");
    require(identical == n, "every step's logits byte-identical in the pool and on her own stream");
    require(pool.reused > 0, "the pool reuses its graph across minds' steps");

    llama_model_free(model);
    fprintf(stderr, "test-persona-pool: ok\n");
    return 0;
}
