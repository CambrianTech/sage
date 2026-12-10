// Continuum fork (card f3f7b030): what a unified KV pool reserves for compute at each type its K/V can be stored
// as, against the same pool at F16 and against streams. -m a model; -c a mind's window (default 8192), kept small:
// the context is created at this size, so the reserve it reports is taken.
//
// what this catches: a compute reserve that depends on how K/V is QUANTIZED. Quantizing the cache shrinks the
// cache; it never adds workspace, because the dense kernels attend over F16 either way. On Metal a Q4_0 pool
// dequantized the whole pool to F16 and then gathered each mind's rows out of that, and sized a gather it never ran
// by the quantized block per element: 38,927 MiB against 5,291 at F16 (the M5, 262,144 x 4 cells, 8 minds,
// 2026-12-10), found only because the gate before it was read at F16 and the node serves Q4_0.
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static constexpr uint32_t WINDOWS = 4; // windows of cells in the pool, and streams beside it
static constexpr uint32_t MINDS   = 6; // sequences of the pool: more minds than windows, as a roster is

static void require(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "test-persona-pool-reserve: FAILED: %s\n", message);
        exit(1);
    }
}

// every byte of compute workspace the context holds, over all its devices
static uint64_t compute(llama_model * model, bool pool, uint32_t window, uint32_t n_batch, ggml_type type) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx           = window * WINDOWS;
    p.n_batch         = n_batch;
    p.n_ubatch        = n_batch;
    p.n_seq_max       = pool ? MINDS : WINDOWS;
    p.kv_unified      = pool;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.type_k          = type;
    p.type_v          = type;
    llama_context * ctx = llama_init_from_model(model, p);
    require(ctx != nullptr, "context");
    if (pool) {
        require(llama_persona_pool_set_rows(ctx, window), "a mind's rows");
    }
    std::vector<llama_context_memory_row> rows(16);
    const int32_t n = llama_context_memory_rows(ctx, rows.data(), (int32_t) rows.size());
    require(n >= 0 && n <= (int32_t) rows.size(), "the context accounts for its buffers");
    uint64_t held = 0;
    for (int32_t i = 0; i < n; ++i) {
        held += rows[i].compute;
    }
    llama_free(ctx);
    return held;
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

    const uint32_t window  = params.n_ctx > 0 ? (uint32_t) params.n_ctx : 8192;
    const uint32_t n_batch = params.n_batch > 0 ? std::min((uint32_t) params.n_batch, 2048u) : 2048u;
    const double   mib     = 1024.0 * 1024.0;

    const uint64_t pool_f16 = compute(model, true, window, n_batch, GGML_TYPE_F16);
    fprintf(stderr, "test-persona-pool-reserve: %u x %u cells, %u minds, ubatch %u: F16 pool %.1f MiB, streams %.1f MiB\n",
            window, WINDOWS, MINDS, n_batch, pool_f16 / mib, compute(model, false, window, n_batch, GGML_TYPE_F16) / mib);

    // the types a node stores K/V as (continuum's KvCacheType); each one's pool against the F16 pool
    bool ok = true;
    for (const ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        const uint64_t pool    = compute(model, true,  window, n_batch, type);
        const uint64_t streams = compute(model, false, window, n_batch, type);
        // the two differ by the attention op's small fixed parts; measured 0.3% apart at 262,144 x 4 on Metal
        // (5,306.8 against 5,290.8 MiB, fork de6f27ed7), and 7.4x apart before it
        const bool within = pool <= pool_f16 + pool_f16 / 50;
        fprintf(stderr, "test-persona-pool-reserve: %s pool %.1f MiB (%.3fx its F16), streams %.1f MiB%s\n",
                ggml_type_name(type), pool / mib, (double) pool / (double) pool_f16, streams / mib, within ? "" : "  <-- quantizing the cache added workspace");
        ok = ok && within;
    }
    require(ok, "a quantized pool reserves no more compute than the same pool at F16");

    llama_model_free(model);
    fprintf(stderr, "test-persona-pool-reserve: ok\n");
    return 0;
}
