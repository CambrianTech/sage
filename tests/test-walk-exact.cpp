// what this catches: the exact walk (llama_opt_params::walk_exact) training on anything other
// than the gradient of the window's whole loss. The plain walk stops the gradient at every
// chunk boundary; the exact walk carries each chunk's gradient back through the cached K/V of
// every chunk before it, so how the window is CHUNKED must not change the step it takes.
//
// One SGD step from the same fresh adapter, read off the adapter itself: SGD moves every A and B
// by exactly -lr * gradient, so the steps compare gradients directly (Fable: compare gradients,
// not losses; a loss-change proxy was measured to be nonlinear at practical step sizes):
//   1. every position labelled: a chunk of the whole window is ONE graph, the true gradient; the
//      exact walk in 4 chunks must match it, and the plain walk in 4 chunks must not
//   2. context, then a reply (a masked window, the walk's real case): the exact walk in 4 chunks
//      must take the step it takes with one chunk per run, and the plain walk must not
//   7. per-layer recompute under the exact walk: the same masked window takes the same step with
//      the layer outputs as checkpoints as without them, in a smaller chunk graph
//
// Run on a pure-attention model and on a hybrid (attention + gated delta-net):
//   test-walk-exact -m Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf
//   test-walk-exact -m Qwen3.5-0.8B-Q8_0.gguf

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../src/llama-adapter.h"
#include "../src/llama-context.h"
#include "../src/llama-graph.h"
#include "../src/llama-io.h"
#include "../src/llama-context-learn-tiles.h"
#include "../src/llama-model.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-persona.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <chrono>
#include <vector>
#include <memory>
#include <functional>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <new>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// Whole anonymous pages a test attaches a mind's storage to, given back when it goes: at least `want` bytes, none for 0.
struct test_pages {
    void * base = nullptr;
    size_t bytes = 0;

    explicit test_pages(size_t want) {
        if (want == 0) {
            return;
        }
#if defined(_WIN32)
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        const size_t page = (size_t) info.dwPageSize;
        bytes = (want + page - 1) / page * page;
        base = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        const size_t page = (size_t) getpagesize();
        bytes = (want + page - 1) / page * page;
        void * mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        base = mapped == MAP_FAILED ? nullptr : mapped;
#endif
    }
    ~test_pages() {
        if (base == nullptr) {
            return;
        }
#if defined(_WIN32)
        VirtualFree(base, 0, MEM_RELEASE);
#else
        munmap(base, bytes);
#endif
    }
    test_pages(const test_pages &) = delete;
    test_pages & operator=(const test_pages &) = delete;
};

// WALK_LIVE_NO_HOST_MEMORY: this process refuses one allocation of exactly this many bytes, after letting some through
// A vector may ask operator new for more than its payload (alignment).
// Measure that request on this thread with the same empty vector and resize.
static thread_local size_t * observed_request = nullptr;
static thread_local size_t refuse_bytes = 0;
static thread_local int refuse_after = 0;
void * operator new(size_t bytes) {
    if (observed_request) { *observed_request = bytes; }
    if (refuse_bytes != 0 && bytes == refuse_bytes && refuse_after-- == 0) { refuse_bytes = 0; throw std::bad_alloc(); }
    if (void * at = malloc(bytes ? bytes : 1)) { return at; }
    throw std::bad_alloc();
}
void operator delete(void * at) noexcept { free(at); }
void operator delete(void * at, size_t) noexcept { free(at); }

// The test drives the labelled public llama_batch (llama_opt_batch_init, decoded by walk_decode below); upstream removed
// common_batch_clear/common_batch_add with the move to llama_batch_ext, so the test keeps its own two.
static void walk_batch_clear(llama_batch & batch) {
    batch.n_tokens = 0;
}

static void walk_batch_add(llama_batch & batch, llama_token id, llama_pos pos,
                           const std::vector<llama_seq_id> & seq_ids, bool logits) {
    GGML_ASSERT(batch.seq_id[batch.n_tokens] && "llama_batch size exceeded");
    batch.token   [batch.n_tokens] = id;
    batch.pos     [batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = (int32_t) seq_ids.size();
    for (size_t i = 0; i < seq_ids.size(); ++i) {
        batch.seq_id[batch.n_tokens][i] = seq_ids[i];
    }
    batch.logits  [batch.n_tokens] = logits;
    batch.n_tokens++;
}

// one decode of the labelled batch: the context's own decode, as the deprecated llama_decode wrapper calls it
static int32_t walk_decode(llama_context * ctx, const llama_batch & batch) {
    return ctx->decode(batch);
}

static const float    LR     = 1e-3f; // an SGD step is linear in the gradient at any lr
// what a step is read off as is the weights' own difference: weights that are not zero to start with round a small step
// away, and with it every error in it (2026-12-27: 1e-3 read a walk as 0 apart), so those take a step of their own size
static float          g_lr   = LR;
static const uint32_t WINDOW = 512;
// the window a step trains: WINDOW for every case but the device refusal (6), whose horizon must
// change the chunk graph's size, which a window this short does not
static const uint32_t REFUSAL_WINDOW = 2048;
static uint32_t g_window = WINDOW;

static ggml_opt_optimizer_params sgd_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.sgd.alpha = g_lr;
    p.sgd.wd    = 0.0f;
    return p;
}

// the cache the walk reads its prefix from: F32 for the exactness checks; the served types (f16,
// q8_0, in a flash-attention context that stores V untransposed) measure the straight-through
// approximation the walk makes there (Fable on #47: the gradient is taken at the cache's values)
static ggml_type g_cache_type = GGML_TYPE_F32;
// recurrent rollback slots in the context (serving keeps some for speculative decoding)
static uint32_t g_n_rs_seq = 0;
// the gradient horizon a step asks for (0 = the whole window) and the device budget its graphs
// may add (0 = the device's own free figure), and what the last step measured: its largest
// graph and the horizon it ended at
static uint32_t g_walk_horizon     = 0;
static size_t   g_device_budget    = 0;
static size_t   g_last_graph_bytes = 0;
static uint32_t g_last_horizon     = 0;
// per-layer recompute (llama_opt_params::recompute): the layer outputs are the backward pass's
// checkpoints, so a chunk holds one layer's activations instead of every layer's
static bool     g_recompute        = false;

// counts the recurrent memory's "non-consecutive token position" warnings: a state restore that
// leaves the cell's position at the window's end makes every next chunk read as non-consecutive
// (the 5090 log, 2026-10-07: "position 65640 after 66345"), passing everything else through
static int g_nonconsecutive = 0;
// and, for the device refusal (6): the horizon retries, the ubatches that failed to prepare, and
// the chunk graphs the device budget refused
static int g_retries         = 0;
static int g_ubatch_failures = 0;
static int g_refusals        = 0;
static void count_log(ggml_log_level level, const char * text, void * ud) {
    if (text && strstr(text, "non-consecutive token position")) {
        ++g_nonconsecutive;
    }
    if (text && strstr(text, "did not fit with a gradient horizon")) {
        ++g_retries;
    }
    if (text && strstr(text, "failed to prepare attention ubatches")) {
        ++g_ubatch_failures;
    }
    if (text && strstr(text, "it may add: not allocating it")) {
        ++g_refusals;
    }
    GGML_UNUSED(level);
    GGML_UNUSED(ud);
    fputs(text, stderr);
}

static llama_context * make_ctx(const common_params & params, llama_model * model, uint32_t chunk) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_ctx           = g_window;
    cparams.n_batch         = chunk;
    cparams.n_ubatch        = chunk;
    cparams.kv_unified      = true; // the window keeps every cell
    // a quantized V cache needs flash attention (it stores V untransposed); training graphs take
    // the explicit path either way
    cparams.flash_attn_type = g_cache_type == GGML_TYPE_F32 ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k          = g_cache_type;
    cparams.type_v          = g_cache_type;
    cparams.n_rs_seq        = g_n_rs_seq;
    return llama_init_from_model(model, cparams);
}

// every A and B tensor of the adapter, in name order: SGD moves them by exactly -lr * gradient
static std::vector<float> adapter_params(const llama_adapter_lora * adapter) {
    std::map<std::string, const llama_adapter_lora_weight *> sorted;
    for (const auto & [name, w] : adapter->ab_map) {
        sorted[name] = &w;
    }
    std::vector<float> out;
    for (const auto & [name, w] : sorted) {
        for (ggml_tensor * t : { w->a, w->b }) {
            GGML_ASSERT(t->type == GGML_TYPE_F32);
            const size_t n = out.size();
            out.resize(n + ggml_nelements(t));
            ggml_backend_tensor_get(t, out.data() + n, 0, ggml_nbytes(t));
        }
    }
    return out;
}

// the name and length of each tensor adapter_params lays out, in the same order
static std::vector<std::pair<std::string, size_t>> adapter_layout(const llama_adapter_lora * adapter) {
    std::map<std::string, const llama_adapter_lora_weight *> sorted;
    for (const auto & [name, w] : adapter->ab_map) {
        sorted[name] = &w;
    }
    std::vector<std::pair<std::string, size_t>> out;
    for (const auto & [name, w] : sorted) {
        out.emplace_back(name + ".a", (size_t) ggml_nelements(w->a));
        out.emplace_back(name + ".b", (size_t) ggml_nelements(w->b));
    }
    return out;
}
static std::vector<std::pair<std::string, size_t>> g_layout;


// A lesson's routing as it was lived: every layer's chosen experts for each position of the window,
// read from the graph's own ffn_moe_topk tensors during one served forward of the window.
struct lived_routing {
    int32_t n_layer = 0;
    int32_t n_used  = 0;
    int32_t n_pos   = 0;
    std::vector<int32_t> ids; // [layer][position][n_used]
    int32_t row0 = 0;         // the row the next decode's first row records at (several decodes, one record)
};
static const lived_routing * g_pinned = nullptr;

static bool routing_eval(ggml_tensor * t, bool ask, void * user_data) {
    const char * name = ggml_get_name(t);
    const bool topk = std::strncmp(name, "ffn_moe_topk-", 13) == 0;
    if (ask) {
        return topk;
    }
    if (!topk) {
        return true;
    }
    auto * r = (lived_routing *) user_data;
    const int32_t il = std::atoi(name + 13);
    const int64_t n_used = t->ne[0], n_tokens = t->ne[1];
    if (r->n_used == 0) {
        r->n_used = (int32_t) n_used;
        r->ids.assign((size_t) r->n_layer * r->n_pos * n_used, 0);
    }
    GGML_ASSERT(n_used == r->n_used && r->row0 + n_tokens <= r->n_pos && il < r->n_layer);
    for (int64_t i = 0; i < n_tokens; ++i) { // a view of the argsort: read row by row
        ggml_backend_tensor_get(t, &r->ids[((size_t) il * r->n_pos + r->row0 + i) * n_used], i * t->nb[1], n_used * sizeof(int32_t));
    }
    return true;
}

static lived_routing record_routing(common_params params, llama_model * model, const std::string & init,
                                    const std::vector<llama_token> & tokens) {
    lived_routing r;
    r.n_layer = llama_model_n_layer(model);
    r.n_pos   = (int32_t) g_window;
    params.cb_eval           = routing_eval;
    params.cb_eval_user_data = &r;
    llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
    GGML_ASSERT(adapter != nullptr);
    llama_context * ctx = make_ctx(params, model, g_window);
    float scale = 1.0f;
    GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
    llama_batch batch = llama_batch_init((int32_t) g_window, 0, 1);
    for (uint32_t i = 0; i < g_window; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = true; // every row an output, so the last layer routes them all too
    }
    batch.n_tokens = (int32_t) g_window;
    GGML_ASSERT(llama_decode(ctx, batch) == 0);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_adapter_lora_free(adapter);
    GGML_ASSERT(r.n_used > 0 && "the model has no MoE layer to pin");
    return r;
}

// Two residents in one ubatch at the same positions, the lesson's range covering only part of hers:
// routing per row, every row an output, rows in batch order (seq 0's, then seq 1's).
static lived_routing route_two(const common_params & params_in, llama_model * model, const std::vector<llama_token> & tokens,
                               uint32_t n, const lived_routing * pin, llama_pos pin0, int32_t pin_n) {
    common_params params = params_in;
    lived_routing r;
    r.n_layer = llama_model_n_layer(model);
    r.n_pos   = (int32_t) (2 * n);
    params.cb_eval           = routing_eval;
    params.cb_eval_user_data = &r;
    auto cparams = common_context_params_to_llama(params);
    cparams.n_ctx      = 4 * n;
    cparams.n_batch    = 2 * n;
    cparams.n_ubatch   = 2 * n;
    cparams.n_seq_max  = 2;
    cparams.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    GGML_ASSERT(ctx != nullptr);
    if (pin) {
        // the lesson's lived ids for positions [pin0, pin0 + pin_n) of seq 0, from its rows of `pin`
        std::vector<int32_t> ids((size_t) pin->n_layer * pin_n * pin->n_used);
        for (int32_t il = 0; il < pin->n_layer; ++il) {
            for (int32_t p = 0; p < pin_n; ++p) {
                std::memcpy(&ids[((size_t) il * pin_n + p) * pin->n_used],
                            &pin->ids[((size_t) il * pin->n_pos + pin0 + p) * pin->n_used], sizeof(int32_t) * pin->n_used);
            }
        }
        GGML_ASSERT(llama_set_pinned_experts(ctx, 0, pin->n_layer, pin->n_used, pin0, pin_n, ids.data()));
    }
    llama_batch batch = llama_batch_init((int32_t) (2 * n), 0, 2);
    for (uint32_t s = 0; s < 2; ++s) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t k = s * n + i;
            batch.token[k]     = tokens[s * n + i]; // a neighbour with its own text at the same positions
            batch.pos[k]       = (llama_pos) i;
            batch.n_seq_id[k]  = 1;
            batch.seq_id[k][0] = (llama_seq_id) s;
            batch.logits[k]    = true;
        }
    }
    batch.n_tokens = (int32_t) (2 * n);
    GGML_ASSERT(llama_decode(ctx, batch) == 0);
    llama_batch_free(batch);
    llama_free(ctx);
    GGML_ASSERT(r.n_used > 0 && "the model has no MoE layer to pin");
    return r;
}

// the model's expert count, from its own metadata (<arch>.expert_count)
static int32_t model_n_expert(const llama_model * model) {
    char arch[64], val[32];
    GGML_ASSERT(llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0);
    GGML_ASSERT(llama_model_meta_val_str(model, (std::string(arch) + ".expert_count").c_str(), val, sizeof(val)) > 0);
    return (int32_t) std::atoi(val);
}
// the model's experts per token, from its own metadata (<arch>.expert_used_count)
static int32_t model_n_expert_used(const llama_model * model) {
    char arch[64], val[32];
    GGML_ASSERT(llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0);
    GGML_ASSERT(llama_model_meta_val_str(model, (std::string(arch) + ".expert_used_count").c_str(), val, sizeof(val)) > 0);
    return (int32_t) std::atoi(val);
}
// what this catches (Codex on fork #167): a context-wide pin that hands a neighbour the lesson's experts
// at the same positions, or drops the whole ubatch to the router when one row is uncovered.
static int pinned_rows_are_per_sequence(const common_params & params, llama_model * model, const std::vector<llama_token> & tokens) {
    const uint32_t n = 64;
    const llama_pos pin0 = 32;
    const int32_t   pin_n = 32;
    const lived_routing served = route_two(params, model, tokens, n, nullptr, 0, 0);
    const int32_t n_expert = model_n_expert(model);
    lived_routing fake = served; // deliberately not what routing picks, so a replay is unmistakable
    for (auto & e : fake.ids) {
        e = (e + 1) % n_expert;
    }
    const lived_routing pinned = route_two(params, model, tokens, n, &fake, pin0, pin_n);
    int wrong = 0;
    for (int32_t il = 0; il < served.n_layer; ++il) {
        for (uint32_t row = 0; row < 2 * n; ++row) {
            const size_t o = ((size_t) il * served.n_pos + row) * served.n_used;
            const bool covered = row < n && (llama_pos) row >= pin0 && (llama_pos) row < pin0 + pin_n;
            const auto & want = covered ? fake.ids : served.ids;
            if (std::memcmp(&pinned.ids[o], &want[o], sizeof(int32_t) * served.n_used) != 0) {
                ++wrong;
            }
        }
    }
    printf("  pinned per sequence: %d of %u rows x %d layers differ from (seq 0 [%d,%d) replayed, the rest routed)\n",
           wrong, 2 * n, served.n_layer, pin0, pin0 + pin_n);
    return wrong == 0 ? 0 : 1;
}

// One sequence decoded as two same-shape ubatches, [0, n) then [n, 2n), on one context (the second may
// reuse the first's graph). `when` says when the pin (of positions [n, 2n), from `pin`) is set: never,
// before the first decode, or between the two.
enum class pin_when { never, before, between };
static lived_routing route_halves(const common_params & params_in, llama_model * model, const std::vector<llama_token> & tokens,
                                  uint32_t n, const lived_routing * pin, pin_when when) {
    common_params params = params_in;
    lived_routing r;
    r.n_layer = llama_model_n_layer(model);
    r.n_pos   = (int32_t) (2 * n);
    params.cb_eval           = routing_eval;
    params.cb_eval_user_data = &r;
    auto cparams = common_context_params_to_llama(params);
    cparams.n_ctx      = 4 * n;
    cparams.n_batch    = n;
    cparams.n_ubatch   = n;
    cparams.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    GGML_ASSERT(ctx != nullptr);
    auto set_pin = [&]() {
        std::vector<int32_t> ids((size_t) pin->n_layer * n * pin->n_used);
        for (int32_t il = 0; il < pin->n_layer; ++il) {
            std::memcpy(&ids[(size_t) il * n * pin->n_used], &pin->ids[((size_t) il * pin->n_pos + n) * pin->n_used],
                        sizeof(int32_t) * n * pin->n_used);
        }
        GGML_ASSERT(llama_set_pinned_experts(ctx, 0, pin->n_layer, pin->n_used, (llama_pos) n, (int32_t) n, ids.data()));
    };
    if (when == pin_when::before) {
        set_pin();
    }
    llama_batch batch = llama_batch_init((int32_t) n, 0, 1);
    for (uint32_t half = 0; half < 2; ++half) {
        if (half == 1 && when == pin_when::between) {
            set_pin();
        }
        for (uint32_t i = 0; i < n; ++i) {
            batch.token[i]     = tokens[half * n + i];
            batch.pos[i]       = (llama_pos) (half * n + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = true;
        }
        batch.n_tokens = (int32_t) n;
        r.row0 = (int32_t) (half * n);
        GGML_ASSERT(llama_decode(ctx, batch) == 0);
    }
    llama_batch_free(batch);
    llama_free(ctx);
    return r;
}

// what this catches (Codex on fork #167 at 83d4edd52): a graph built with no covered row, reused for a
// covered ubatch of the same shape, skipping the pin; and one built before the pin was set, reused after.
static int pinned_rows_survive_graph_reuse(const common_params & params, llama_model * model, const std::vector<llama_token> & tokens) {
    const uint32_t n = 32;
    const lived_routing served = route_halves(params, model, tokens, n, nullptr, pin_when::never);
    const int32_t n_expert = model_n_expert(model);
    lived_routing fake = served;
    for (auto & e : fake.ids) {
        e = (e + 1) % n_expert;
    }
    int failed = 0;
    for (const pin_when when : { pin_when::before, pin_when::between }) {
        const lived_routing got = route_halves(params, model, tokens, n, &fake, when);
        int wrong = 0;
        for (int32_t il = 0; il < served.n_layer; ++il) {
            for (uint32_t row = 0; row < 2 * n; ++row) {
                const size_t o = ((size_t) il * served.n_pos + row) * served.n_used;
                const auto & want = row >= n ? fake.ids : served.ids;
                wrong += std::memcmp(&got.ids[o], &want[o], sizeof(int32_t) * served.n_used) != 0;
            }
        }
        printf("  pinned across graph reuse (pin set %s): %d of %u rows x %d layers differ from ([0,%u) routed, [%u,%u) replayed)\n",
               when == pin_when::before ? "before the first decode" : "between the decodes", wrong, 2 * n, served.n_layer, n, n, 2 * n);
        failed += wrong != 0;
    }
    return failed;
}

// what this catches: serving's capture recording something other than what the graph selected, or a
// last-layer row serving never routed (the cut keeps only outputs) recorded as lived. One serving
// decode of n rows, only the last an output (a prompt's prefill), with capture on and the graph's own
// ffn_moe_topk recorded beside it: every layer but the last matches row by row, and the last holds
// only the output row.
static int capture_records_what_serving_routed(const common_params & params_in, llama_model * model, const std::vector<llama_token> & tokens) {
    const uint32_t n = 32;
    common_params params = params_in;
    lived_routing r;
    r.n_layer = llama_model_n_layer(model);
    r.n_pos   = (int32_t) n;
    params.cb_eval           = routing_eval;
    params.cb_eval_user_data = &r;
    auto cparams = common_context_params_to_llama(params);
    cparams.n_ctx      = 2 * n;
    cparams.n_batch    = n;
    cparams.n_ubatch   = n;
    cparams.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    GGML_ASSERT(ctx != nullptr);
    GGML_ASSERT(llama_set_routing_capture(ctx, true) == LLAMA_ROUTING_CAPTURE_RECORDING);
    llama_batch batch = llama_batch_init((int32_t) n, 0, 1);
    for (uint32_t i = 0; i < n; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = i + 1 == n;
    }
    batch.n_tokens = (int32_t) n;
    GGML_ASSERT(llama_decode(ctx, batch) == 0);
    llama_batch_free(batch);
    std::vector<int32_t> table((size_t) r.n_layer * n * r.n_used);
    GGML_ASSERT(llama_get_lived_routing(ctx, 0, 0, (int32_t) n, table.data()));
    const size_t bytes = llama_lived_routing_bytes(ctx);
    llama_free(ctx);
    int wrong = 0;
    const int32_t last = r.n_layer - 1;
    for (int32_t il = 0; il < r.n_layer; ++il) {
        for (uint32_t p = 0; p < n; ++p) {
            const int32_t * got = &table[((size_t) il * n + p) * r.n_used];
            if (il == last && p + 1 < n) {
                wrong += got[0] != -1; // never routed by serving
                continue;
            }
            // the recorder keeps the last layer's single output row at its row 0
            const size_t row = il == last ? 0 : p;
            wrong += std::memcmp(got, &r.ids[((size_t) il * r.n_pos + row) * r.n_used], sizeof(int32_t) * r.n_used) != 0;
        }
    }
    printf("  capture: %d of %u rows x %d layers differ from what the graph selected (the last layer: its output only); table %zu bytes\n",
           wrong, n, r.n_layer, bytes);
    return wrong == 0 ? 0 : 1;
}

// WALK_ROUTING_BENCH: what capture costs serving. One context, a prefill, then single-token decodes
// (the generation shape) with capture off and on, alternated so the node's other load falls on both
// arms alike; each arm reports tokens per second over its decodes.
static void routing_capture_bench(const common_params & params, llama_model * model, const std::vector<llama_token> & tokens) {
    const uint32_t n_prompt = 64, n_gen = 64, rounds = 8;
    auto cparams = common_context_params_to_llama(params);
    cparams.n_ctx      = n_prompt + rounds * 2 * n_gen + 8;
    cparams.n_batch    = n_prompt;
    cparams.n_ubatch   = n_prompt;
    cparams.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    GGML_ASSERT(ctx != nullptr);
    llama_batch batch = llama_batch_init((int32_t) n_prompt, 0, 1);
    auto put = [&](uint32_t k, llama_token t, llama_pos p, bool out) {
        batch.token[k] = t; batch.pos[k] = p; batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 0; batch.logits[k] = out;
    };
    for (uint32_t i = 0; i < n_prompt; ++i) {
        put(i, tokens[i], (llama_pos) i, i + 1 == n_prompt);
    }
    batch.n_tokens = (int32_t) n_prompt;
    GGML_ASSERT(llama_decode(ctx, batch) == 0);
    llama_synchronize(ctx);
    llama_pos pos = (llama_pos) n_prompt;
    double tps[2][8] = {};
    for (uint32_t r = 0; r < rounds; ++r) {
        for (int on = 0; on < 2; ++on) {
            GGML_ASSERT(llama_set_routing_capture(ctx, on != 0) == (on ? LLAMA_ROUTING_CAPTURE_RECORDING : LLAMA_ROUTING_CAPTURE_OFF));
            const int64_t t0 = ggml_time_us();
            for (uint32_t g = 0; g < n_gen; ++g) {
                put(0, tokens[(size_t) pos % tokens.size()], pos, true);
                batch.n_tokens = 1;
                GGML_ASSERT(llama_decode(ctx, batch) == 0);
                (void) llama_get_logits_ith(ctx, -1); // the sampler's read: the step's synchronize
                ++pos;
            }
            tps[on][r] = n_gen * 1e6 / (double) (ggml_time_us() - t0);
        }
    }
    llama_batch_free(batch);
    auto median = [&](int on) {
        std::vector<double> v(tps[on], tps[on] + rounds);
        std::sort(v.begin(), v.end());
        return (v[rounds / 2 - 1] + v[rounds / 2]) / 2.0;
    };
    printf("  capture bench (%u rounds of %u decodes, alternated): median off %.2f tok/s, on %.2f tok/s (on/off %.3f); table %zu bytes; capture host time %.1f us per captured decode\n",
           rounds, n_gen, median(0), median(1), median(1) / median(0), llama_lived_routing_bytes(ctx), (double) llama_lived_routing_host_us(ctx) / (rounds * n_gen));
    for (uint32_t r = 0; r < rounds; ++r) {
        printf("    round %u: off %.2f  on %.2f\n", r, tps[0][r], tps[1][r]);
    }
    llama_free(ctx);
}
// WALK_ADAPTER_SWITCH_BENCH: what changing the adapter set costs a decode. Residents switch every few
// tokens and each carries her own genes, so the set changes at most switches. One context at the
// serving shape (n_ubatch 2048, flash attention, Q4_0 K/V), a prefill, then single-token decodes: the
// set held fixed, then alternating between two sets every token. Each arm reports ms per token.
static void adapter_switch_bench(const common_params & params, llama_model * model, const std::string & init,
                                 const std::vector<llama_token> & tokens) {
    const uint32_t n_prompt = 512, n_gen = 64;
    llama_adapter_lora * a = llama_adapter_lora_init(model, init.c_str());
    llama_adapter_lora * b = llama_adapter_lora_init(model, init.c_str());
    GGML_ASSERT(a != nullptr && b != nullptr);
    auto cparams = common_context_params_to_llama(params);
    cparams.n_ctx           = n_prompt + 3 * n_gen + 8;
    cparams.n_batch         = 2048;
    cparams.n_ubatch        = 2048;
    cparams.kv_unified      = true;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k          = GGML_TYPE_Q4_0;
    cparams.type_v          = GGML_TYPE_Q4_0;
    llama_context * ctx = llama_init_from_model(model, cparams);
    GGML_ASSERT(ctx != nullptr);
    float one = 1.0f;
    GGML_ASSERT(llama_set_adapters_lora(ctx, &a, 1, &one) == 0);
    llama_batch batch = llama_batch_init((int32_t) n_prompt, 0, 1);
    auto put = [&](uint32_t k, llama_token t, llama_pos p, bool out) {
        batch.token[k] = t; batch.pos[k] = p; batch.n_seq_id[k] = 1; batch.seq_id[k][0] = 0; batch.logits[k] = out;
    };
    for (uint32_t i = 0; i < n_prompt; ++i) {
        put(i, tokens[i], (llama_pos) i, i + 1 == n_prompt);
    }
    batch.n_tokens = (int32_t) n_prompt;
    GGML_ASSERT(llama_decode(ctx, batch) == 0);
    (void) llama_get_logits_ith(ctx, -1);
    llama_pos pos = (llama_pos) n_prompt;
    auto arm = [&](bool alternate) {
        const int64_t t0 = ggml_time_us();
        for (uint32_t g = 0; g < n_gen; ++g) {
            if (alternate) { // a mind with genes, then one without, as residents alternate (genes=3 / genes=0 live)
                llama_adapter_lora * set = g % 2 ? a : b;
                GGML_ASSERT(llama_set_adapters_lora(ctx, g % 3 == 0 ? nullptr : &set, g % 3 == 0 ? 0 : 1, &one) == 0);
            }
            put(0, tokens[(size_t) pos % tokens.size()], pos, true);
            batch.n_tokens = 1;
            GGML_ASSERT(llama_decode(ctx, batch) == 0);
            (void) llama_get_logits_ith(ctx, -1);
            ++pos;
        }
        return (double) (ggml_time_us() - t0) / 1000.0 / n_gen;
    };
    const double fixed  = arm(false);
    const double change = arm(true);
    const double again  = arm(false);
    printf("  adapter switch bench: %.2f ms/token with the set fixed, %.2f alternating every token, %.2f fixed again\n", fixed, change, again);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_adapter_lora_free(a);
    llama_adapter_lora_free(b);
}
// one SGD step from the fresh adapter: the step itself, -lr * the gradient it took
// WALK_LIVE_FROZEN=<its scale>,<the shadow's scale>: she wears another gene through the whole lesson, as a mind who has
// learned before does. It is read by her context, her reply and the restore, and only the shadow is trained.
// WALK_LIVE_FROZEN_ON_SEQ: her own sequence names it, as serving names a mind's genes; else the context's set holds it.
static llama_adapter_lora * g_frozen       = nullptr;
static float                g_frozen_scale = 0.0f;
static float                g_shadow_scale = 1.0f;
// WALK_LIVE_PARENT (with WALK_LIVE_FROZEN and WALK_LIVE_FROZEN_ON_SEQ): the shadow is a gene she wears, further on. Her
// sequence names that parent at the shadow's scale; her labelled rows wear the shadow in its place, and no row wears both.
static llama_adapter_lora * g_parent       = nullptr;

// her own genes, named on the sequence she is bound to
static bool names_hers(llama_context * ctx, llama_seq_id seq) {
    std::vector<llama_adapter_lora *> named;
    std::vector<float> scaled;
    if (g_frozen) { named.push_back(g_frozen); scaled.push_back(g_frozen_scale); }
    if (g_parent) { named.push_back(g_parent); scaled.push_back(g_shadow_scale); }
    return llama_set_seq_adapters_lora(ctx, seq, named.data(), named.size(), scaled.data()) == 0;
}

// She was moved from sequence `from` to `to`: a bind moves her cache, and her genes are named where she is now (Codex on
// CUDA, 2026-12-27: left behind, the mind that took her sequence wore them)
static void genes_follow(llama_context * ctx, llama_seq_id from, llama_seq_id to) {
    if (!getenv("WALK_LIVE_FROZEN_ON_SEQ") || from == to) { return; }
    llama_clear_seq_adapters_lora(ctx, from);
    GGML_ASSERT(names_hers(ctx, to));
}

// what she wears in a lesson: the shadow, and the frozen gene beside it. No shadow: her stable set.
static bool wears(llama_context * ctx, llama_adapter_lora * shadow) {
    std::vector<llama_adapter_lora *> set;
    std::vector<float> scales;
    if (shadow) { set.push_back(shadow); scales.push_back(g_shadow_scale); }
    if (getenv("WALK_LIVE_FROZEN_ON_SEQ")) {
        if (!names_hers(ctx, 0)) { return false; }
    } else if (g_frozen) { set.push_back(g_frozen); scales.push_back(g_frozen_scale); }
    return llama_set_adapters_lora(ctx, set.data(), set.size(), scales.data()) == 0;
}

// `from` moved by up to `by` in every B, saved at `path`: what a gene is some lessons on
static void write_moved(llama_model * model, const std::string & from, const std::string & path, float by, uint32_t seed) {
    llama_adapter_lora * adapter = llama_adapter_lora_init(model, from.c_str());
    GGML_ASSERT(adapter != nullptr);
    std::map<std::string, ggml_tensor *> sorted;
    for (const auto & [name, w] : adapter->ab_map) { sorted[name] = w.b; }
    uint32_t lcg = seed;
    for (const auto & [name, b] : sorted) {
        std::vector<float> values(ggml_nelements(b));
        ggml_backend_tensor_get(b, values.data(), 0, ggml_nbytes(b));
        for (float & v : values) {
            lcg = lcg * 1664525u + 1013904223u;
            v += ((float) (lcg >> 16) / 65536.0f - 0.5f) * 2.0f * by;
        }
        ggml_backend_tensor_set(b, values.data(), 0, ggml_nbytes(b));
    }
    GGML_ASSERT(llama_adapter_lora_save(adapter, path.c_str()) == 0);
    llama_adapter_lora_free(adapter);
}

// a gene that says something: a fresh one's B is zero, so its scale and its loss would show in nothing
static void write_spoken(llama_model * model, const std::string & path, const std::vector<std::string> & targets, uint32_t seed) {
    GGML_ASSERT(common_lora_write_fresh(model, path, 8, 16, targets, seed));
    write_moved(model, path, path, 0.25f, seed);
}

// how far `a` is from `ref`, of its length
static double apart_of(const std::vector<float> & a, const std::vector<float> & ref) {
    double off = 0.0, all = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { off += std::pow((double) a[i] - ref[i], 2); all += std::pow((double) ref[i], 2); }
    return std::sqrt(off/all);
}

static std::vector<float> step_delta(const common_params & params, llama_model * model, const std::string & init,
                                     const std::vector<llama_token> & tokens, const std::vector<uint8_t> & labelled,
                                     uint32_t chunk, bool exact, size_t host_budget = 0, size_t * host_bytes = nullptr,
                                     std::vector<uint8_t> * state_after = nullptr) {
    llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
    GGML_ASSERT(adapter != nullptr);
    const std::vector<float> before = adapter_params(adapter);
    g_layout = adapter_layout(adapter);

    llama_context * ctx = make_ctx(params, model, chunk);
    if (g_pinned) { // the lesson's routing as it was lived, replayed by every graph that trains its rows
        GGML_ASSERT(llama_set_pinned_experts(ctx, 0, g_pinned->n_layer, g_pinned->n_used, 0, g_pinned->n_pos, g_pinned->ids.data()));
    }
    GGML_ASSERT(wears(ctx, adapter));
    llama_opt_params lopt{};
    lopt.n_ctx_train     = 0;
    lopt.param_filter    = llama_opt_param_filter_all;
    lopt.get_opt_pars    = sgd_pars;
    lopt.optimizer_type  = GGML_OPT_OPTIMIZER_TYPE_SGD;
    lopt.adapter         = adapter;
    lopt.replaces        = g_parent;
    lopt.walk_exact      = exact;
    lopt.walk_horizon    = g_walk_horizon;
    lopt.recompute       = g_recompute;
    llama_opt_set_memory_budget(ctx, g_device_budget);
    llama_opt_init(ctx, model, lopt);
    llama_opt_set_walk_host_budget(ctx, host_budget);
    std::vector<std::vector<llama_token>> seqs = { std::vector<llama_token>(tokens.begin(), tokens.begin() + g_window + 1) };
    std::vector<std::vector<uint8_t>>     loss = { labelled };
    ggml_opt_dataset_t dataset = common_opt_dataset_init_masked(g_window, seqs, loss, tokens[0]);
    ggml_opt_result_t  result  = ggml_opt_result_init();
    llama_opt_epoch(ctx, dataset, result, nullptr, /*idata_split =*/ 1, nullptr, nullptr);
    GGML_ASSERT(!llama_opt_failed(ctx));
    {
        double l = 0.0, unc = 0.0;
        ggml_opt_result_loss(result, &l, &unc);
        printf("  chunk %3u %-5s: training loss %.6f (the forward the step saw)\n", chunk, exact ? "exact" : "plain", l);
    }
    if (host_bytes) {
        *host_bytes = llama_opt_walk_host_bytes(ctx);
    }
    g_last_graph_bytes = llama_opt_graph_bytes(ctx);
    g_last_horizon     = llama_opt_walk_horizon(ctx);
    if (state_after) {
        state_after->resize(llama_state_seq_get_size(ctx, 0));
        GGML_ASSERT(llama_state_seq_get_data(ctx, state_after->data(), state_after->size(), 0) == state_after->size());
    }
    ggml_opt_result_free(result);
    ggml_opt_dataset_free(dataset);
    llama_free(ctx);

    const std::vector<float> after = adapter_params(adapter);
    llama_adapter_lora_free(adapter);
    std::vector<float> d(before.size());
    for (size_t i = 0; i < d.size(); ++i) {
        d[i] = after[i] - before[i];
    }
    return d;
}

// her stable self's cache after [0, r0) and then [r0, r1): no adapter, decoded in chunks from
// each start as the walk decodes them (a matmul's result depends on its batch size), so a walk
// that restores its run leaves exactly these bytes
static std::vector<uint8_t> stable_state(const common_params & params, llama_model * model,
                                         const std::vector<llama_token> & tokens, uint32_t r0, uint32_t r1, uint32_t chunk) {
    llama_context * ctx = make_ctx(params, model, chunk);
    llama_batch batch = llama_opt_batch_init(chunk);
    for (const auto & [p0, p1] : { std::make_pair(0u, r0), std::make_pair(r0, r1) }) {
        for (uint32_t c0 = p0; c0 < p1; c0 += chunk) {
            const uint32_t n = std::min(c0 + chunk, p1) - c0;
            walk_batch_clear(batch);
            for (uint32_t i = 0; i < n; ++i) {
                walk_batch_add(batch, tokens[c0 + i], c0 + i, { 0 }, i + 1 == n);
            }
            GGML_ASSERT(walk_decode(ctx, batch) == 0);
        }
    }
    std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
    GGML_ASSERT(llama_state_seq_get_data(ctx, state.data(), state.size(), 0) == state.size());
    llama_opt_batch_free(batch);
    llama_free(ctx);
    return state;
}

struct agreement {
    double cosine;
    double norm_ratio;
};

// the angle and the size of a step against the reference's: a wrong direction (a misrouted
// gradient) shows in the cosine, a wrong scale (a misweighted loss) in the norm ratio
static agreement compare(const char * what, const std::vector<float> & a, const std::vector<float> & ref) {
    double dot = 0.0, na = 0.0, nr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * ref[i];
        na  += (double) a[i] * a[i];
        nr  += (double) ref[i] * ref[i];
    }
    const agreement r = { dot / std::sqrt(na * nr), std::sqrt(na / nr) };
    printf("  %s: cosine %.4f, norm ratio %.4f\n", what, r.cosine, r.norm_ratio);
    return r;
}

// a step that strays names where: the tensors whose own cosine is lowest, so a wrong op
// shows as the layers (recurrent or attention, which depth) that carry it
static void worst_tensors(const std::vector<float> & a, const std::vector<float> & ref, int n) {
    std::vector<std::pair<double, std::string>> rows;
    size_t off = 0;
    for (const auto & [name, len] : g_layout) {
        double dot = 0.0, na = 0.0, nr = 0.0;
        for (size_t i = off; i < off + len; ++i) {
            dot += (double) a[i] * ref[i];
            na  += (double) a[i] * a[i];
            nr  += (double) ref[i] * ref[i];
        }
        off += len;
        if (na > 0.0 && nr > 0.0) {
            rows.emplace_back(dot / std::sqrt(na * nr), name + " norm ratio " + std::to_string(std::sqrt(na / nr)));
        }
    }
    std::sort(rows.begin(), rows.end());
    for (int i = 0; i < n && i < (int) rows.size(); ++i) {
        printf("    worst: cosine %.4f %s\n", rows[i].first, rows[i].second.c_str());
    }
}

// Measured on the 1.5B Q4_K_M (5090): the exact walk agrees with one graph at cosine 0.998 and
// norm 0.995 (what is left is the quantized matmuls' batch-size variance: a 128-row chunk and a
// 512-row graph take different kernels); the plain walk sits at cosine 0.81, norm 2.1.

static bool same_step(const agreement & r) {
    return r.cosine > 0.995 && std::fabs(r.norm_ratio - 1.0) < 0.02;
}

static std::vector<uint8_t> sequence_state(llama_context * ctx, llama_seq_id seq) {
    std::vector<uint8_t> bytes(llama_state_seq_get_size(ctx, seq));
    GGML_ASSERT(llama_state_seq_get_data(ctx, bytes.data(), bytes.size(), seq) == bytes.size());
    return bytes;
}

static void mixed_decode(const common_params & params, llama_model * model, const std::string & init,
                         const std::vector<llama_token> & tokens, bool flash, ggml_type cache_type, uint32_t undo = 0) {
    auto cp = common_context_params_to_llama(params);
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = undo ? 8 : 2;
    cp.n_seq_max = 2;
    cp.kv_unified = true;
    cp.n_rs_seq = undo;
    cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = cp.type_v = cache_type;
    llama_context * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx);
    llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
    float scale = 1.0f;
    GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
    llama_opt_params op{};
    op.param_filter = llama_opt_param_filter_all;
    op.get_opt_pars = sgd_pars;
    op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
    op.adapter = adapter;
    llama_batch batch = llama_opt_batch_init(2);
    walk_batch_add(batch, tokens[0], 0, {0}, true);
    walk_batch_add(batch, tokens[1], 0, {1}, true);
    GGML_ASSERT(walk_decode(ctx, batch) == 0);
    const auto reference_neighbor = sequence_state(ctx, 1);
    const auto reference_target = sequence_state(ctx, 0);
    batch.label[0] = tokens[2];
    batch.pos[0] = batch.pos[1] = 1;
    GGML_ASSERT(walk_decode(ctx, batch) != 0);
    GGML_ASSERT(sequence_state(ctx, 0) == reference_target && sequence_state(ctx, 1) == reference_neighbor);
    llama_memory_clear(llama_get_memory(ctx), true);
    batch.pos[0] = batch.pos[1] = 0;
    llama_opt_init(ctx, model, op);
    const auto initial_weights = adapter_params(adapter);
    batch.label[0] = tokens[2];
    GGML_ASSERT(walk_decode(ctx, batch) == 0);
    GGML_ASSERT(llama_get_logits_ith(ctx, 0) && llama_get_logits_ith(ctx, 1));
    const auto neighbor = sequence_state(ctx, 1);
    GGML_ASSERT(neighbor == reference_neighbor);
    const auto trained = sequence_state(ctx, 0);
    GGML_ASSERT(neighbor != trained);
    const auto weights = adapter_params(adapter);
    GGML_ASSERT(weights != initial_weights);
    walk_batch_clear(batch);
    walk_batch_add(batch, tokens[2], 1, {0}, true);
    batch.label[0] = llama_vocab_n_tokens(llama_model_get_vocab(model));
    GGML_ASSERT(walk_decode(ctx, batch) != 0);
    GGML_ASSERT(sequence_state(ctx, 0) == trained && sequence_state(ctx, 1) == neighbor);
    GGML_ASSERT(adapter_params(adapter) == weights);
    batch.label[0] = tokens[3];
    GGML_ASSERT(walk_decode(ctx, batch) == 0);
    GGML_ASSERT(sequence_state(ctx, 1) == neighbor);
    GGML_ASSERT(adapter_params(adapter) != weights);
    if (undo) {
        auto * memory = llama_get_memory(ctx);
        auto * recurrent = dynamic_cast<llama_memory_recurrent *>(memory);
        if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory)) {
            recurrent = hybrid->get_mem_recr();
        }
        GGML_ASSERT(recurrent);
        recurrent->set_rs_idx(0, 1);
        const auto pending = sequence_state(ctx, 0);
        const auto pending_weights = adapter_params(adapter);
        batch.pos[0] = 2;
        GGML_ASSERT(walk_decode(ctx, batch) != 0);
        GGML_ASSERT(sequence_state(ctx, 0) == pending && sequence_state(ctx, 1) == neighbor);
        GGML_ASSERT(adapter_params(adapter) == pending_weights);
    }
    printf("mixed decode flash=%d cache=%s undo=%u: same-position sequences, neighbour preservation, admission refusal OK\n", flash, ggml_type_name(cache_type), undo);
    llama_opt_batch_free(batch);
    llama_free(ctx);
    llama_adapter_lora_free(adapter);
}

static void multi_label_decode(const common_params & params, llama_model * model, const std::string & init,
                               const std::vector<llama_token> & tokens, bool flash, ggml_type cache_type) {
    // weights empty: an unweighted batch (label_weight NULL)
    auto step = [&](const std::vector<int> & sequences, const std::vector<float> & weights = {}) {
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = 128;
        cp.n_batch = cp.n_ubatch = 2;
        cp.n_seq_max = 2;
        cp.kv_unified = true;
        cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = cache_type;
        llama_context * ctx = llama_init_from_model(model, cp);
        GGML_ASSERT(ctx);
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
        float scale = 1.0f;
        GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = sgd_pars;
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
        op.adapter = adapter;
        llama_opt_init(ctx, model, op);
        const auto before = adapter_params(adapter);
        llama_batch batch = llama_opt_batch_init(2);
        for (size_t k = 0; k < sequences.size(); ++k) {
            const int seq = sequences[k];
            walk_batch_add(batch, tokens[seq], 0, {seq}, true);
            batch.label[batch.n_tokens - 1] = tokens[seq + 2];
            if (!weights.empty()) {
                batch.label_weight[batch.n_tokens - 1] = weights[k];
            }
        }
        float * kept_weights = batch.label_weight;
        if (weights.empty()) {
            batch.label_weight = nullptr; // unweighted: the loss every backend has
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        batch.label_weight = kept_weights;
        auto delta = adapter_params(adapter);
        for (size_t i = 0; i < delta.size(); ++i) {
            delta[i] -= before[i];
        }
        llama_opt_batch_free(batch);
        llama_free(ctx);
        llama_adapter_lora_free(adapter);
        return delta;
    };
    auto mean = step({0});
    const auto second = step({1});
    for (size_t i = 0; i < mean.size(); ++i) {
        mean[i] = (mean[i] + second[i]) / 2;
    }
    const auto joint = step({0, 1});
    GGML_ASSERT(same_step(compare("two labelled sequences vs mean independent steps", joint, mean)));
    GGML_ASSERT(same_step(compare("two labelled sequences with reversed row order", step({1, 0}), joint)));
    // what this catches: the per-row weight not reaching the loss, or reaching it wrong (each row
    // counts w_i * its loss / rows, its gradient scaled by w_i; a mind's relevance per token)
    auto scaled = [](std::vector<float> v, float s) { for (float & x : v) { x *= s; } return v; };
    GGML_ASSERT(same_step(compare("weights 1,1 vs an unweighted batch", step({0, 1}, {1.0f, 1.0f}), joint)));
    GGML_ASSERT(same_step(compare("weights 2,2 vs twice the unweighted step", step({0, 1}, {2.0f, 2.0f}), scaled(joint, 2.0f))));
    GGML_ASSERT(same_step(compare("weights 1,0 vs half of row 0's own step (a mean over 2 rows)", step({0, 1}, {1.0f, 0.0f}), scaled(step({0}), 0.5f))));
}
// what this catches (MIND-PARTS §8c, llama_opt_lesson): a lesson whose labelled rows ride ordinary decodes must commit
// one step whose size and direction are the share-weighted sum of its decodes' gradients, unchanged by unlabelled rows
// of another mind in the same decodes; a cancelled lesson commits nothing and leaves nothing behind for the next; rows
// past the lesson refuse their decode. Against the whole reply in one graph it prints what the per-decode gradient
// stop costs (a measurement, not a gate: the gate is learning, Codex's criteria on #6334).
static void lesson_rows_decode(const common_params & params, llama_model * model, const std::string & init,
                               const std::vector<llama_token> & tokens, bool flash, ggml_type cache_type) {
    const int32_t context = 64, reply = 96;
    struct run_spec {
        std::vector<int32_t> shares;   // the reply's labelled rows per decode, in order; they sum to `reply`
        bool neighbour = false;        // another mind's unlabelled decode row rides every decode
        bool cancel_first = false;     // a lesson over the first share is cancelled before the real one
        int64_t declared = 0;          // the lesson's declared rows (0: the reply's)
        int32_t ubatch = 128;          // the context.s ubatch: a decode longer than it splits
        bool refuse_last = false;      // the last share.s graph is refused once (a budget of one byte), then retried
    };
    auto run = [&](const run_spec & spec, int32_t * failed_at = nullptr) {
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = 512;
        cp.n_batch = 128;
        cp.n_ubatch = spec.ubatch;
        cp.n_seq_max = 2;
        cp.kv_unified = true;
        cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = cache_type;
        llama_context * ctx = llama_init_from_model(model, cp);
        GGML_ASSERT(ctx);
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
        float scale = 1.0f;
        GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = sgd_pars;
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
        op.adapter = adapter;
        GGML_ASSERT(llama_opt_init(ctx, model, op));
        const auto before = adapter_params(adapter);
        llama_batch batch = llama_opt_batch_init(128);
        // her held context, served: unlabelled, no lesson open (inference only); the neighbour's too
        walk_batch_clear(batch);
        for (int32_t i = 0; i < context; ++i) {
            walk_batch_add(batch, tokens[i], i, {0}, false);
        }
        walk_batch_add(batch, tokens[1000], 0, {1}, true);
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        GGML_ASSERT(adapter_params(adapter) == before);
        llama_pos neighbour_pos = 1;
        auto decode_share = [&](int32_t from, int32_t n) {
            walk_batch_clear(batch);
            for (int32_t i = 0; i < n; ++i) {
                const int32_t at = context + from + i;
                walk_batch_add(batch, tokens[at], at, {0}, false);
                batch.label[batch.n_tokens - 1] = tokens[at + 1];
            }
            if (spec.neighbour) {
                walk_batch_add(batch, tokens[1000 + neighbour_pos], neighbour_pos, {1}, true);
                batch.label[batch.n_tokens - 1] = -1;
                ++neighbour_pos;
            }
            const int32_t status = walk_decode(ctx, batch);
            std::fill(batch.label, batch.label + batch.n_tokens, -1);
            return status;
        };
        if (spec.cancel_first) {
            GGML_ASSERT(llama_opt_lesson(ctx, reply));
            GGML_ASSERT(decode_share(0, reply / 2) == 0); // half the lesson: accumulated, not committed
            GGML_ASSERT(adapter_params(adapter) == before);
            GGML_ASSERT(llama_opt_lesson(ctx, 0));
            GGML_ASSERT(adapter_params(adapter) == before);
            // her sequence back to the context: an attention-only cut; a recurrent part cannot be cut back, so the
            // hybrid re-serves the context on a fresh sequence instead
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
            walk_batch_clear(batch);
            for (int32_t i = 0; i < context; ++i) {
                walk_batch_add(batch, tokens[i], i, {0}, false);
            }
            GGML_ASSERT(walk_decode(ctx, batch) == 0);
        }
        GGML_ASSERT(llama_opt_lesson(ctx, spec.declared ? spec.declared : reply));
        GGML_ASSERT(!llama_opt_lesson(ctx, reply)); // one lesson open at a time
        int32_t from = 0;
        for (size_t k = 0; k < spec.shares.size(); ++k) {
            if (spec.refuse_last && k + 1 == spec.shares.size()) {
                llama_opt_set_memory_budget(ctx, 1);
                const auto held = adapter_params(adapter);
                const bool refused = decode_share(from, spec.shares[k]) != 0;
                llama_opt_set_memory_budget(ctx, 0);
                if (!refused) { // the budget binds device memory only: a CPU run allocates on the host
                    printf("    share %zu: no device budget on this backend, refusal not exercised\n", k);
                    from += spec.shares[k];
                    break;
                }
                GGML_ASSERT(adapter_params(adapter) == held); // refused: nothing committed, the lesson still open
                GGML_ASSERT(!llama_opt_lesson(ctx, reply));
            }
            const int32_t status = decode_share(from, spec.shares[k]);
            if (status != 0) {
                GGML_ASSERT(failed_at != nullptr);
                *failed_at = (int32_t) k;
                break;
            }
            if (k + 1 < spec.shares.size()) {
                GGML_ASSERT(adapter_params(adapter) == before); // only the completing share commits
            }
            printf("    share %zu: %d rows, graph %.1f MiB\n", k, spec.shares[k], llama_opt_graph_bytes(ctx) / 1048576.0);
            from += spec.shares[k];
        }
        auto delta = adapter_params(adapter);
        for (size_t i = 0; i < delta.size(); ++i) {
            delta[i] -= before[i];
        }
        llama_opt_batch_free(batch);
        llama_free(ctx);
        llama_adapter_lora_free(adapter);
        return delta;
    };
    printf("lesson rows flash=%d cache=%s:\n", flash, ggml_type_name(cache_type));
    const auto whole = run({ { reply } });
    const auto shares = run({ { 40, 40, 16 } });
    const auto beside = run({ { 40, 40, 16 }, /*neighbour =*/ true });
    GGML_ASSERT(same_step(compare("three shares with a neighbour's decode vs three shares alone", beside, shares)));
    GGML_ASSERT(same_step(compare("whole reply after a cancelled lesson vs whole reply", run({ { reply }, false, true }), whole)));
    compare("three shares (40/40/16) vs the whole reply in one graph (the per-decode gradient stop)", shares, whole);
    compare("six shares (16 each) vs the whole reply in one graph", run({ { 16, 16, 16, 16, 16, 16 } }), whole);
    worst_tensors(shares, whole, 3);
    int32_t failed_at = -1;
    const auto past = run({ { 40, 40, 16 }, false, false, /*declared =*/ 90 }, &failed_at);
    GGML_ASSERT(failed_at == 2);
    GGML_ASSERT(std::all_of(past.begin(), past.end(), [](float d) { return d == 0.0f; })); // nothing committed
    printf("  rows past the declared lesson refuse their decode and commit nothing: OK\n");
    // what this catches (Codex on fba5a93fa): one decode split into ubatches whose first exactly completes the lesson
    // committed before its excess rows were seen; the whole decode is admitted before any ubatch steps
    failed_at = -1;
    run_spec split = { { 40 } };
    split.declared = 32;
    split.ubatch = 32;
    const auto split_past = run(split, &failed_at);
    GGML_ASSERT(failed_at == 0);
    GGML_ASSERT(std::all_of(split_past.begin(), split_past.end(), [](float d) { return d == 0.0f; }));
    printf("  an overflowing decode split so its first ubatch completes the lesson commits nothing: OK\n");
    // what this catches (Codex on fba5a93fa): a refused final share advanced and closed the lesson before its graph
    // was allocated, losing it; refused then retried, the lesson's step is the clean one
    run_spec retried = { { 40, 40, 16 } };
    retried.refuse_last = true;
    GGML_ASSERT(same_step(compare("three shares, the last refused then retried, vs three shares", run(retried), shares)));
}

// portable: the training-cost checks read them on every host, the block tests only where a file maps
// a cost's rows summed: device compute required and held, the walk's host memory
struct cost_rows {
    size_t device = 0, held = 0, walk_host = 0;
};

static void sum_cost_row(const llama_adapter_lora *, const char *, const char *, const char * kind, size_t bytes, bool host, void * ud) {
    auto * rows = static_cast<cost_rows *>(ud);
    if (!host && strcmp(kind, "shared_compute_required") == 0) { rows->device += bytes; }
    if (!host && strcmp(kind, "shared_compute_held") == 0) { rows->held += bytes; }
    if (strcmp(kind, "walk_host_required") == 0) { rows->walk_host += bytes; }
}

// what this catches (Cormac, sinks on the in-place step, llama-graph-lesson.cpp): a lesson's K/V gradient is sunk into its
// own rows, which is right only while they are the last rows its view reads (llama-kv-cache-lesson.cpp places them
// there). Against explicit attention, whose backward reads K/V whole and has no sinks, her step agrees when her cells
// sit alone, interleave with a neighbour's, fill the holes a rewind left below a neighbour, and come from a restored
// resident. Placing and trimming leave the forward unchanged: the lesson decode's logits equal the same decode's
// unlabelled, which places its rows as serving always has.
static void lesson_sunk_matches_explicit(const common_params & params, llama_model * model, const std::string & init,
                                         const std::vector<llama_token> & tokens) {
    const int32_t context = 64, reply = 32, neighbour = 48;
    enum class cells { alone, scattered, holes, restored };
    static const char * names[] = { "alone", "beside a neighbour", "in a rewind's holes", "restored" };
    struct outcome { std::vector<float> delta, logits, beside; };
    std::vector<uint8_t> resident[2]; // her served context, saved by each attention's `alone` run for its restored one
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto run = [&](bool flash, cells layout, bool labelled) {
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = 512;
        cp.n_batch = cp.n_ubatch = 128;
        cp.n_seq_max = 2;
        cp.kv_unified = true;
        cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        llama_context * ctx = llama_init_from_model(model, cp);
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
        float scale = 1.0f;
        GGML_ASSERT(ctx && adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = sgd_pars;
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
        op.adapter = adapter;
        GGML_ASSERT(llama_opt_init(ctx, model, op));
        const auto before = adapter_params(adapter);
        llama_batch batch = llama_opt_batch_init(128);
        auto serve = [&](llama_seq_id seq, int32_t from, int32_t n, int32_t tok0) {
            walk_batch_clear(batch);
            for (int32_t i = 0; i < n; ++i) {
                walk_batch_add(batch, tokens[tok0 + from + i], from + i, {seq}, false);
            }
            GGML_ASSERT(walk_decode(ctx, batch) == 0);
        };
        switch (layout) {
            case cells::alone:
                serve(0, 0, context, 0);
                resident[flash] = sequence_state(ctx, 0);
                break;
            case cells::scattered:
                for (int32_t c = 0; c < context; c += 16) {
                    serve(0, c, 16, 0);
                    serve(1, c, 16, 1000);
                }
                break;
            case cells::holes:
                // her context and more, a neighbour's above it, her sequence rewound whole (a recurrent part cannot be cut
                // back) and her context served again: it fills the lowest holes, and a reply's worth stays open below the
                // neighbour's cells, where a search from her head would put the lesson; it lands above both
                serve(0, 0, context + reply, 0);
                serve(1, 0, neighbour, 1000);
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
                serve(0, 0, context, 0);
                break;
            case cells::restored:
                serve(1, 0, neighbour, 1000);
                GGML_ASSERT(!resident[flash].empty());
                GGML_ASSERT(llama_state_seq_set_data(ctx, resident[flash].data(), resident[flash].size(), 0) == resident[flash].size());
                break;
        }
        if (labelled) {
            GGML_ASSERT(llama_opt_lesson(ctx, reply));
        }
        // where a neighbour holds cells, his own reply rides the lesson's decode: a run of his beside a run of hers, two
        // query slices where serving gathers each mind's cells (kv_rows)
        const int32_t his_at = layout == cells::scattered ? context : layout == cells::alone ? -1 : neighbour;
        walk_batch_clear(batch);
        for (int32_t i = 0; i < reply; ++i) {
            const int32_t at = context + i;
            // every row outputs, labelled or not: the logits' matmul then has one shape on both sides (a backend picks a
            // quantized head's kernel by its row count: CUDA's 1-row and 32-row paths differ by ~0.06 on the 0.5B)
            walk_batch_add(batch, tokens[at], at, {0}, true);
            if (labelled) {
                batch.label[batch.n_tokens - 1] = tokens[at + 1];
            }
        }
        for (int32_t i = 0; his_at >= 0 && i < reply; ++i) {
            walk_batch_add(batch, tokens[1000 + his_at + i], his_at + i, {1}, true);
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        std::fill(batch.label, batch.label + batch.n_tokens, -1);
        const float * l = llama_get_logits_ith(ctx, reply - 1);
        outcome out;
        out.logits.assign(l, l + n_vocab);
        if (his_at >= 0) {
            const float * b = llama_get_logits_ith(ctx, 2*reply - 1);
            out.beside.assign(b, b + n_vocab);
        }
        out.delta = adapter_params(adapter);
        for (size_t i = 0; i < out.delta.size(); ++i) {
            out.delta[i] -= before[i];
        }
        llama_opt_batch_free(batch);
        llama_free(ctx);
        llama_adapter_lora_free(adapter);
        return out;
    };
    printf("a lesson sunk into its own rows vs explicit attention (no sinks), f32 cache:\n");
    for (cells layout : { cells::alone, cells::scattered, cells::holes, cells::restored }) {
        const auto served   = run(true, layout, false);
        const auto sunk     = run(true, layout, true);
        const auto explicit_ = run(false, layout, true);
        char what[160];
        snprintf(what, sizeof(what), "her cells %s: flash attention sunk vs explicit attention", names[(int) layout]);
        GGML_ASSERT(same_step(compare(what, sunk.delta, explicit_.delta)));
        double worst = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            worst = std::max(worst, (double) std::fabs(sunk.logits[i] - served.logits[i]));
        }
        double vs_explicit = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            vs_explicit = std::max(vs_explicit, (double) std::fabs(sunk.logits[i] - explicit_.logits[i]));
        }
        double his = 0.0;
        for (size_t i = 0; i < sunk.beside.size(); ++i) {
            his = std::max(his, (double) std::fabs(sunk.beside[i] - served.beside[i]));
        }
        printf("    the lesson decode's logits vs the same decode unlabelled: max |diff| %.3g (vs explicit attention %.3g)%s\n",
               worst, vs_explicit, sunk.beside.empty() ? "" : "; her neighbour's reply in the same decode:");
        if (!sunk.beside.empty()) {
            printf("      max |diff| %.3g\n", his);
        }
        GGML_ASSERT(worst < 1e-3 && his < 1e-3);
    }
    printf("  a lesson's K/V gradient sunk into its own rows steps as explicit attention, wherever her cells are: OK\n");
}

#if defined(__unix__) || defined(__APPLE__)
// Her optimizer state in her gene's block (MIND-PARTS §8c point 3): a file-backed mapping, its first page the header
// holding the committed step count, the optimizer's tensors after it. Mapped for the whole test, never unmapped.
struct lesson_block {
    std::string path;
    void *      base     = nullptr;
    size_t      cap      = 0;
    bool        restored = false;
    int         given    = 0; // how many optimizers were placed in this block
    static const size_t header = 16384; // one page on every host this runs on, so the tensors start page-aligned
    static bool give(size_t bytes, uint64_t layout, size_t alignment, llama_opt_block * out, void * ud) {
        auto * b = static_cast<lesson_block *>(ud);
        ++b->given;
        if (header % alignment != 0 || header + bytes > b->cap) { return false; }
        auto * words = static_cast<uint64_t *>(b->base);
        if (b->restored && words[1] != layout) { return false; } // written for another layout: refused
        words[1] = layout;
        out->data     = static_cast<char *>(b->base) + header;
        out->size     = bytes;
        out->steps    = static_cast<int64_t *>(b->base); // word 0: the steps; word 1: the layout
        out->restored = b->restored;
        return true;
    }
    // a fresh file of `cap` bytes past the header, mapped shared for the whole test
    static lesson_block mapped(const std::string & path, size_t cap) {
        lesson_block b;
        b.path = path;
        b.cap  = header + cap;
        const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        GGML_ASSERT(fd >= 0 && ftruncate(fd, (off_t) b.cap) == 0);
        b.base = mmap(nullptr, b.cap, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        GGML_ASSERT(b.base != MAP_FAILED);
        close(fd);
        return b;
    }
    // demote: everything written back to its file, its resident pages given up; the next read faults them in
    void demote() const {
        GGML_ASSERT(msync(base, cap, MS_SYNC) == 0);
        GGML_ASSERT(madvise(base, cap, MADV_DONTNEED) == 0);
    }
    int64_t steps() const { return *static_cast<const int64_t *>(base); }
    std::vector<uint8_t> moments() const {
        const auto * p = static_cast<const uint8_t *>(base);
        return std::vector<uint8_t>(p + header, p + cap);
    }
};

// what this catches (Cormac on §8c point 3): an optimizer whose tensors dangle or whose moments are lost when her
// block is demoted between steps, a restored block zeroed by the allocation's reset, or a step count that does not
// travel with the block
static void lesson_block_decode(const common_params & params, llama_model * model, const std::string & init,
                                const std::vector<llama_token> & tokens) {
    const int32_t context = 64, reply = 96;
    lesson_block block = lesson_block::mapped(init + ".optimizer.block", 64u << 20);
    auto adam = [](void *) {
        auto p = ggml_opt_get_default_optimizer_params(nullptr);
        p.adamw.alpha = LR;
        p.adamw.wd = 0.0f;
        return p;
    };
    // `lessons` lessons of `reply` rows on one context from a fresh adapter, its optimizer state in `storage` when
    // given; `between` runs after each lesson but the last. The adapter's delta and the shadow's committed steps.
    auto run = [&](lesson_block * storage, int32_t lessons, const std::function<void()> & between, int64_t * steps) {
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = 512;
        cp.n_batch = cp.n_ubatch = 128;
        cp.kv_unified = true;
        llama_context * ctx = llama_init_from_model(model, cp);
        GGML_ASSERT(ctx);
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
        float scale = 1.0f;
        GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = adam;
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        op.adapter = adapter;
        op.static_storage = storage ? lesson_block::give : nullptr;
        op.static_storage_data = storage;
        GGML_ASSERT(llama_opt_init(ctx, model, op));
        const auto before = adapter_params(adapter);
        llama_batch batch = llama_opt_batch_init(128);
        walk_batch_clear(batch);
        for (int32_t i = 0; i < context; ++i) {
            walk_batch_add(batch, tokens[i], i, {0}, false);
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        for (int32_t lesson = 0; lesson < lessons; ++lesson) {
            GGML_ASSERT(llama_opt_lesson(ctx, reply));
            walk_batch_clear(batch);
            for (int32_t i = 0; i < reply; ++i) {
                const int32_t at = context + lesson * reply + i;
                walk_batch_add(batch, tokens[at], at, {0}, false);
                batch.label[batch.n_tokens - 1] = tokens[at + 1];
            }
            GGML_ASSERT(walk_decode(ctx, batch) == 0);
            std::fill(batch.label, batch.label + batch.n_tokens, -1);
            if (lesson + 1 < lessons) {
                llama_synchronize(ctx); // a demotion waits for the device's writes to her block
                between();
            }
        }
        *steps = llama_opt_shadow_steps(ctx, adapter);
        auto delta = adapter_params(adapter);
        for (size_t i = 0; i < delta.size(); ++i) {
            delta[i] -= before[i];
        }
        llama_opt_batch_free(batch);
        llama_free(ctx);
        llama_adapter_lora_free(adapter);
        return delta;
    };
    int64_t steps = 0;
    const auto owned = run(nullptr, 2, [] {}, &steps);
    GGML_ASSERT(steps == 2);
    const auto blocked = run(&block, 2, [&] { block.demote(); }, &steps);
    GGML_ASSERT(steps == 2 && block.steps() == 2);
    GGML_ASSERT(same_step(compare("two AdamW lessons, her block demoted between them, vs the optimizer's own buffer", blocked, owned)));
    // restored: one lesson fills the block; a fresh context restores it: its moments are not zeroed, its count goes on
    GGML_ASSERT(std::memset(block.base, 0, block.cap) == block.base);
    block.restored = false;
    run(&block, 1, [] {}, &steps);
    GGML_ASSERT(steps == 1 && block.steps() == 1);
    block.demote();
    const auto kept = block.moments();
    block.restored = true;
    {
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = 512;
        cp.n_batch = cp.n_ubatch = 128;
        cp.kv_unified = true;
        llama_context * ctx = llama_init_from_model(model, cp);
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
        float scale = 1.0f;
        GGML_ASSERT(ctx && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = adam;
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        op.adapter = adapter;
        op.static_storage = lesson_block::give;
        op.static_storage_data = &block;
        GGML_ASSERT(llama_opt_init(ctx, model, op));
        llama_batch batch = llama_opt_batch_init(128);
        walk_batch_clear(batch);
        for (int32_t i = 0; i < context; ++i) {
            walk_batch_add(batch, tokens[i], i, {0}, false);
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        GGML_ASSERT(llama_opt_lesson(ctx, reply));
        walk_batch_clear(batch);
        for (int32_t i = 0; i < reply; ++i) {
            walk_batch_add(batch, tokens[context + i], context + i, {0}, false);
            batch.label[batch.n_tokens - 1] = tokens[context + i + 1];
        }
        // the first labelled decode allocates the optimizer on her restored block: nothing zeroed before its step
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        llama_synchronize(ctx); // the device's writes land before her block is read, as before any demotion
        GGML_ASSERT(llama_opt_shadow_steps(ctx, adapter) == 2 && block.steps() == 2);
        GGML_ASSERT(block.moments() != kept); // the step wrote into her block: it is the optimizer's live storage
        // what this catches: her block reported as a buffer the optimizer owns. Nobody is asked to admit a block the
        // caller gave, so an owner reconciling the visit against its admissions finds bytes never admitted
        size_t owned_static = 0;
        llama_opt_visit_memory(ctx, [](const llama_adapter_lora *, const char *, const char *, const char * kind, size_t bytes, bool, void * data) {
            if (std::string(kind) == "optimizer_static") { *static_cast<size_t *>(data) += bytes; }
        }, &owned_static);
        GGML_ASSERT(owned_static == 0);
        llama_opt_batch_free(batch);
        llama_free(ctx);
        llama_adapter_lora_free(adapter);
    }
    printf("  her optimizer block: demoted between steps equals the owned buffer, restored it keeps its moments and its count: OK\n");
    munmap(block.base, block.cap);
    std::remove(block.path.c_str());
}

// what this catches: a shadow on a device that cannot map her block (CUDA) is placed in host memory with her block
// (llama_adapter_lora_init_placed HOST, what SHADOW does there): her step must equal the same lesson's step with her
// on the device, the optimizer's update landing in her host tensors and block, never on a device copy of them
static void host_shadow_same_step(const common_params & params, llama_model * model, const std::string & init,
                                  const std::vector<llama_token> & tokens) {
    const int32_t context = 64, reply = 96;
    auto run = [&](llama_adapter_placement placement, int64_t * steps) {
        lesson_block block = lesson_block::mapped(init + ".placed.block", 64u << 20);
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = 512;
        cp.n_batch = cp.n_ubatch = 128;
        cp.kv_unified = true;
        llama_context * ctx = llama_init_from_model(model, cp);
        llama_adapter_lora * adapter = llama_adapter_lora_init_placed(model, init.c_str(), placement);
        float scale = 1.0f;
        GGML_ASSERT(ctx && adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = [](void *) {
            auto p = ggml_opt_get_default_optimizer_params(nullptr);
            p.adamw.alpha = LR;
            p.adamw.wd = 0.0f;
            return p;
        };
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        op.adapter = adapter;
        op.static_storage = lesson_block::give;
        op.static_storage_data = &block;
        GGML_ASSERT(llama_opt_init(ctx, model, op));
        const auto before = adapter_params(adapter);
        llama_batch batch = llama_opt_batch_init(128);
        walk_batch_clear(batch);
        for (int32_t i = 0; i < context; ++i) {
            walk_batch_add(batch, tokens[i], i, {0}, false);
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        for (int32_t lesson = 0; lesson < 2; ++lesson) {
            // what this catches: an in-place step priced below what it allocates would grow the arena serving holds
            cost_rows priced, walked;
            const uint32_t end = (uint32_t) (context + (lesson + 1) * reply);
            GGML_ASSERT(llama_opt_in_place_cost(ctx, op, 0, reply, end, sum_cost_row, &priced));
            GGML_ASSERT(llama_opt_learn_cost(ctx, op, 0, reply, reply, end, sum_cost_row, &walked));
            GGML_ASSERT(llama_opt_lesson(ctx, reply));
            walk_batch_clear(batch);
            for (int32_t i = 0; i < reply; ++i) {
                const int32_t at = context + lesson * reply + i;
                walk_batch_add(batch, tokens[at], at, {0}, false);
                batch.label[batch.n_tokens - 1] = tokens[at + 1];
            }
            GGML_ASSERT(walk_decode(ctx, batch) == 0);
            std::fill(batch.label, batch.label + batch.n_tokens, -1);
            const size_t used = llama_opt_graph_bytes(ctx);
            printf("    in-place step %d (%s): priced %.2f MiB, the walk's tile %.2f MiB, used %.2f MiB\n", lesson,
                   placement == LLAMA_ADAPTER_PLACEMENT_HOST ? "host" : "device", priced.device / 1048576.0, walked.device / 1048576.0, used / 1048576.0);
            GGML_ASSERT(used <= priced.device);
        }
        llama_synchronize(ctx);
        *steps = block.steps();
        GGML_ASSERT(block.given == 1);
        auto delta = adapter_params(adapter);
        for (size_t i = 0; i < delta.size(); ++i) {
            delta[i] -= before[i];
        }
        llama_opt_batch_free(batch);
        llama_free(ctx);
        llama_adapter_lora_free(adapter);
        munmap(block.base, block.cap);
        std::remove(block.path.c_str());
        return delta;
    };
    int64_t device_steps = 0, host_steps = 0;
    const auto device = run(LLAMA_ADAPTER_PLACEMENT_DEVICE, &device_steps);
    const auto host   = run(LLAMA_ADAPTER_PLACEMENT_HOST, &host_steps);
    GGML_ASSERT(device_steps == 2 && host_steps == 2);
    GGML_ASSERT(same_step(compare("two AdamW lessons, her shadow and block in host memory, vs on the device", host, device)));
    printf("  her shadow in host memory steps as on the device, her optimizer in her block: OK\n");
}

// what this catches (Codex, 2026-12-07, llama-context-opt.cpp opt_select): two minds' shadows on one serving context,
// each with her own block, learning A, B, A. Only the first optimizer on a context was placed in its block; every later
// mind's moments went to a buffer of the backend's own, counted by no one and restored by no restart. Each block is
// given exactly once and holds exactly its own mind's committed steps.
static void two_shadows_two_blocks(const common_params & params, llama_model * model, const std::string & init,
                                   const std::vector<llama_token> & tokens) {
    const int32_t context = 64, reply = 32;
    lesson_block blocks[2] = { lesson_block::mapped(init + ".a.block", 64u << 20), lesson_block::mapped(init + ".b.block", 64u << 20) };
    auto cp = common_context_params_to_llama(params);
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 128;
    cp.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx);
    llama_adapter_lora * adapters[2] = { llama_adapter_lora_init(model, init.c_str()), llama_adapter_lora_init(model, init.c_str()) };
    float scales[2] = { 1.0f, 1.0f };
    GGML_ASSERT(adapters[0] && adapters[1] && llama_set_adapters_lora(ctx, adapters, 2, scales) == 0);
    auto adam = [](void *) {
        auto p = ggml_opt_get_default_optimizer_params(nullptr);
        p.adamw.alpha = LR;
        return p;
    };
    llama_batch batch = llama_opt_batch_init(128);
    walk_batch_clear(batch);
    for (int32_t i = 0; i < context; ++i) {
        walk_batch_add(batch, tokens[i], i, {0}, false);
    }
    GGML_ASSERT(walk_decode(ctx, batch) == 0);
    int32_t at = context;
    for (const int mind : { 0, 1, 0 }) {
        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = adam;
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        op.adapter = adapters[mind];
        op.static_storage = lesson_block::give;
        op.static_storage_data = &blocks[mind];
        GGML_ASSERT(llama_opt_init(ctx, model, op));
        GGML_ASSERT(llama_opt_lesson(ctx, reply));
        walk_batch_clear(batch);
        for (int32_t i = 0; i < reply; ++i, ++at) {
            walk_batch_add(batch, tokens[at], at, {0}, false);
            batch.label[batch.n_tokens - 1] = tokens[at + 1];
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        std::fill(batch.label, batch.label + batch.n_tokens, -1);
        llama_synchronize(ctx);
    }
    printf("  two shadows: A given %d, %lld steps; B given %d, %lld steps\n", blocks[0].given, (long long) blocks[0].steps(),
           blocks[1].given, (long long) blocks[1].steps());
    GGML_ASSERT(blocks[0].given == 1 && blocks[0].steps() == 2);
    GGML_ASSERT(blocks[1].given == 1 && blocks[1].steps() == 1);
    GGML_ASSERT(llama_opt_shadow_steps(ctx, adapters[0]) == 2 && llama_opt_shadow_steps(ctx, adapters[1]) == 1);
    llama_opt_batch_free(batch);
    llama_free(ctx);
    for (auto * adapter : adapters) { llama_adapter_lora_free(adapter); }
    for (auto & block : blocks) {
        munmap(block.base, block.cap);
        std::remove(block.path.c_str());
    }
    printf("  two shadows on one context, A B A: each optimizer in its own mind's block, each block her own steps: OK\n");
}
#endif

// WALK_COST_OPS: each node's own time by op and the size of what it read, summed over the measured labelled steps (the
// eval callback computes node by node, so absolute times include its syncs; the shares say where a step's time goes)
struct op_times {
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    std::map<std::string, std::pair<double, int64_t>> by_op; // ms, elements of its largest source
    bool on = false;
};

static bool time_ops(ggml_tensor * t, bool ask, void * ud) {
    auto * times = static_cast<op_times *>(ud);
    if (ask) {
        return times->on;
    }
    const auto now = std::chrono::steady_clock::now();
    int64_t widest = 0;
    for (int i = 0; i < GGML_MAX_SRC && t->src[i] != nullptr; ++i) {
        widest = std::max(widest, ggml_nelements(t->src[i]));
    }
    auto & [ms, elements] = times->by_op[ggml_op_desc(t)];
    ms += std::chrono::duration<double, std::milli>(now - times->last).count();
    elements = std::max(elements, widest);
    times->last = now;
    return true;
}

// What one labelled row adds to a one-row step at a long context (the M5, 13:06Z: ~700 ms over 4.3 ms on the 35B at
// 165k), with the shadow on every block and on the top `top` only: a measurement, printed, never a gate.
static void lesson_row_cost(const common_params & params, llama_model * model, const std::vector<llama_token> & tokens,
                            int32_t context, int32_t top) {
    const std::string init = "test-walk-exact.cost." + std::to_string(top) + ".gguf";
    GGML_ASSERT(common_lora_write_fresh(model, init, 8, 16, { "attn_q", "attn_v" }, 42, top));
    auto cp = common_context_params_to_llama(params);
    cp.n_ctx = context + 64;
    cp.n_batch = cp.n_ubatch = 512;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = getenv("WALK_COST_F16") ? GGML_TYPE_F16 : GGML_TYPE_Q8_0; // which cache: a dequantized whole cache would show here
    op_times times;
    if (getenv("WALK_COST_OPS")) {
        cp.cb_eval = time_ops;
        cp.cb_eval_user_data = &times;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
    float scale = 1.0f;
    GGML_ASSERT(ctx && adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
    llama_opt_params op{};
    op.param_filter = llama_opt_param_filter_all;
    op.get_opt_pars = sgd_pars;
    op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
    op.adapter = adapter;
    GGML_ASSERT(llama_opt_init(ctx, model, op));
    llama_batch batch = llama_opt_batch_init(512);
    for (int32_t c0 = 0; c0 < context; c0 += 512) {
        walk_batch_clear(batch);
        for (int32_t i = c0; i < std::min(c0 + 512, context); ++i) {
            walk_batch_add(batch, tokens[i % (int32_t) tokens.size()], i, {0}, false);
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
    }
    llama_pos pos = context;
    auto step = [&](bool labelled) {
        walk_batch_clear(batch);
        walk_batch_add(batch, tokens[pos % (int32_t) tokens.size()], pos, {0}, !labelled);
        if (labelled) {
            GGML_ASSERT(llama_opt_lesson(ctx, 1));
            batch.label[0] = tokens[(pos + 1) % (int32_t) tokens.size()];
        }
        const auto t0 = std::chrono::steady_clock::now();
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        llama_synchronize(ctx);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        batch.label[0] = -1;
        ++pos;
        return ms;
    };
    auto mean = [&](bool labelled) {
        step(labelled); // the first builds its graph: measured apart below
        double sum = 0.0;
        for (int i = 0; i < 8; ++i) {
            sum += step(labelled);
        }
        return sum / 8;
    };
    const double first_labelled = step(true);
    const double served = mean(false);
    times.on = getenv("WALK_COST_OPS") != nullptr;
    times.last = std::chrono::steady_clock::now();
    const double learned = mean(true);
    times.on = false;
    if (!times.by_op.empty()) {
        std::vector<std::pair<double, std::string>> ops;
        for (const auto & [op, t] : times.by_op) {
            ops.emplace_back(t.first, op + " (widest source " + std::to_string(t.second) + " elements)");
        }
        std::sort(ops.rbegin(), ops.rend());
        for (size_t i = 0; i < std::min<size_t>(ops.size(), 8); ++i) {
            printf("    %8.1f ms  %s\n", ops[i].first, ops[i].second.c_str());
        }
    }
    printf("  one row at %d cached, shadow on %s: served %.1f ms, labelled %.1f ms (+%.1f), first labelled %.1f ms\n",
        context, top > 0 ? ("the top " + std::to_string(top) + " blocks").c_str() : "every block", served, learned, learned - served, first_labelled);
    llama_opt_batch_free(batch);
    llama_free(ctx);
    llama_adapter_lora_free(adapter);
    std::remove(init.c_str());
}

// WALK_TILE_COST="16,64,256" (IN-PROCESS-LEARNING.md slice 2's gate): llama_opt_learn_cost's device price of one tile at
// each size, against the device graph the exact walk actually prepared training a fully labelled window in tiles of
// that size (its last tiles read the whole window, as the cost assumes), and its host accumulator against the walk's
// own. Fails when a cost is below what a tile used.

static int tile_cost_gate(const common_params & params, llama_model * model, const std::string & init,
                          const std::vector<llama_token> & tokens, const char * tiles) {
    int failed = 0;
    bool measured = false;
    // a mixture-of-experts lesson replays the routing she served (llama_opt_learn refuses rows serving never routed), so
    // the window is served once with capture on, as she lived it, and every tile size learns from that one record
    char arch[64], used[32];
    GGML_ASSERT(llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0);
    const bool moe = llama_model_meta_val_str(model, (std::string(arch) + ".expert_used_count").c_str(), used, sizeof(used)) > 0;
    lived_routing served;
    if (moe) {
        GGML_ASSERT(tokens.size() > g_window);
        llama_context * ctx = make_ctx(params, model, g_window);
        GGML_ASSERT(ctx && llama_set_routing_capture(ctx, true) == LLAMA_ROUTING_CAPTURE_RECORDING);
        llama_batch batch = llama_opt_batch_init((int32_t) g_window);
        walk_batch_clear(batch);
        for (uint32_t i = 0; i < g_window; ++i) {
            walk_batch_add(batch, tokens[i], (llama_pos) i, { 0 }, i + 1 == g_window);
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        llama_opt_batch_free(batch);
        served.n_layer = llama_model_n_layer(model);
        served.n_used  = model_n_expert_used(model);
        served.n_pos   = (int32_t) g_window;
        served.ids.resize((size_t) served.n_layer * g_window * served.n_used);
        GGML_ASSERT(llama_get_lived_routing(ctx, 0, 0, (int32_t) g_window, served.ids.data()));
        llama_free(ctx);
    }
    printf("  window  tile  cost MiB  actual MiB  cost/actual  walk host cost MiB  walk host actual MiB\n");
    for (const char * p = tiles; *p; ) {
        char * end = nullptr;
        const uint32_t tile = (uint32_t) strtoul(p, &end, 10);
        p = *end == ',' ? end + 1 : end;
        if (tile == 0 || tile > g_window) {
            fprintf(stderr, "FAILED: a tile of %u rows in a window of %u: each tile must be within the window\n", tile, g_window);
            return 1;
        }
        // a fresh context per side: the cost on one, and on the other the live path it prices (llama_opt_learn_begin and
        // llama_opt_learn_tile, as the core's walk runs a lesson), a final partial tile included
        struct learner {
            llama_adapter_lora * adapter;
            llama_context * ctx;
            llama_opt_params lopt;
            ~learner() { llama_free(ctx); llama_adapter_lora_free(adapter); }
        };
        // owned once: its destructor frees what it holds, so it is never copied
        auto make = [&]() {
            auto l = std::unique_ptr<learner>(new learner{ llama_adapter_lora_init(model, init.c_str()), make_ctx(params, model, tile), {} });
            float scale = 1.0f;
            GGML_ASSERT(l->adapter && l->ctx && llama_set_adapters_lora(l->ctx, &l->adapter, 1, &scale) == 0);
            l->lopt.param_filter   = llama_opt_param_filter_all;
            l->lopt.get_opt_pars   = sgd_pars;
            l->lopt.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
            l->lopt.adapter        = l->adapter;
            l->lopt.walk_exact     = true;
            GGML_ASSERT(llama_opt_init(l->ctx, model, l->lopt));
            return l;
        };
        cost_rows rows;
        {
            auto l = make();
            if (!llama_opt_learn_cost(l->ctx, l->lopt, 0, tile, g_window, g_window, sum_cost_row, &rows)) {
                fprintf(stderr, "FAILED: no cost for a tile of %u at %u: %s\n", tile, g_window, llama_opt_failure(l->ctx));
                return 1;
            }
        }
        size_t actual = 0, walk_host = 0;
        {
            auto l = make();
            GGML_ASSERT(tokens.size() > g_window);
            const std::vector<llama_token> lesson(tokens.begin(), tokens.begin() + g_window);
            const std::vector<llama_token> labels(tokens.begin() + 1, tokens.begin() + g_window + 1);
            if (moe) { // the live walk learns only what she served: her window's routing, carried in as a page-in carries it
                GGML_ASSERT(llama_set_routing_capture(l->ctx, true) == LLAMA_ROUTING_CAPTURE_RECORDING);
                GGML_ASSERT(llama_set_pinned_experts(l->ctx, 0, served.n_layer, served.n_used, 0, (int32_t) g_window, served.ids.data()));
                GGML_ASSERT(llama_set_pinned_experts(l->ctx, 0, served.n_layer, served.n_used, 0, 0, nullptr));
            }
            ggml_opt_result_t result = ggml_opt_result_init();
            if (!llama_opt_learn_begin(l->ctx, 0, 0, lesson.data(), labels.data(), (int32_t) g_window, nullptr, 0, result) ||
                    !llama_opt_learn_tile(l->ctx, tile)) {
                fprintf(stderr, "FAILED: the live walk did not begin a tile of %u at %u: %s\n", tile, g_window, llama_opt_failure(l->ctx));
                return 1;
            }
            llama_opt_learn_status status;
            while ((status = llama_opt_learn_step(l->ctx)) == LLAMA_OPT_LEARN_MORE) {}
            if (status != LLAMA_OPT_LEARN_DONE || llama_opt_failed(l->ctx)) {
                fprintf(stderr, "FAILED: the live walk of a tile of %u at %u: %s\n", tile, g_window, llama_opt_failure(l->ctx));
                return 1;
            }
            actual = llama_opt_graph_bytes(l->ctx);
            walk_host = llama_opt_walk_host_bytes(l->ctx);
            ggml_opt_result_free(result);
        }
        // nothing measured is no evidence: a walk that prepared no device graph or host memory fails the gate
        const bool under = actual == 0 || walk_host == 0 || rows.device < actual || rows.walk_host < walk_host;
        failed |= under;
        printf("  %6u  %4u  %8.1f  %10.1f  %11.3f  %18.1f  %20.1f%s\n", g_window, tile, rows.device / 1048576.0, actual / 1048576.0,
                actual ? (double) rows.device / (double) actual : 0.0, rows.walk_host / 1048576.0, walk_host / 1048576.0, under ? "  BELOW" : "");
        fflush(stdout);
        measured = true;
    }
    if (!measured) {
        fprintf(stderr, "FAILED: no tile was measured\n");
        return 1;
    }
    return failed;
}

// One lesson as it is served: a context far longer than the reply, already in the cache (n_cached), on one of several
// minds' own streams, flash attention on, the cache at a served type. What it was quoted, what its step asked for, and
// the update it made. The admission refuses growth past `ceiling`: a wrong quote costs this machine nothing.
struct served_lesson {
    struct { uint32_t context, reply, tile; } rows = {};
    ggml_type cache     = GGML_TYPE_F16;
    bool      recompute = true;

    std::map<std::string, size_t> quoted; // compute bytes by buffer type: what a node leases for the lesson
    std::map<std::string, size_t> asked;  // the most any of its steps needed of each
    std::string        failure; // "" when it learned
    std::vector<float> update;

    void run(const common_params & params, llama_model * model, const std::string & init, const std::vector<llama_token> & tokens) {
        std::vector<llama_token> text(rows.context + rows.reply + 1); // the fixed text, repeated to the length asked
        for (size_t i = 0; i < text.size(); ++i) { text[i] = tokens[i % tokens.size()]; }
        const uint32_t minds = 3;
        const llama_seq_id her = 1;
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = minds*GGML_PAD(rows.context + rows.reply + 256, 256);
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_seq_max = minds;
        cp.kv_unified = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = cache;
        llama_context * ctx = llama_init_from_model(model, cp);
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
        float scale = 1.0f;
        GGML_ASSERT(ctx && adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        const std::vector<float> before = adapter_params(adapter);
        g_layout = adapter_layout(adapter);
        char arch[64], experts[32];
        GGML_ASSERT(llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0);
        if (llama_model_meta_val_str(model, (std::string(arch) + ".expert_used_count").c_str(), experts, sizeof(experts)) > 0 && atoi(experts) > 0) {
            GGML_ASSERT(llama_set_routing_capture(ctx, true) == LLAMA_ROUTING_CAPTURE_RECORDING); // as serving runs a mixture
        }

        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = sgd_pars;
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
        op.adapter = adapter;
        op.recompute = recompute;
        op.walk_exact = true;
        op.workspace_admission = [](ggml_backend_buffer_type_t buft, size_t required, size_t, void * data) {
            // Recomputed, as a node serves it, no step may ask one byte past its quote, of any buffer type. Kept whole it
            // is only the comparison: the allocator packs its earlier tiles up to 3.9% past the widest one priced (M5,
            // 2026-12-25, 6 of 56 readings).
            auto & lesson = *static_cast<served_lesson *>(data);
            size_t & most = lesson.asked[ggml_backend_buft_name(buft)];
            most = std::max(most, required);
            const size_t quoted = lesson.quoted[ggml_backend_buft_name(buft)];
            return !lesson.recompute || required <= quoted;
        };
        op.workspace_admission_data = this;
        GGML_ASSERT(llama_opt_learn_cost(ctx, op, 0, rows.tile, rows.reply, rows.context + rows.reply,
            [](const llama_adapter_lora *, const char *, const char * buft, const char * kind, size_t bytes, bool, void * data) {
                if (strcmp(kind, "shared_compute_required") == 0) { static_cast<served_lesson *>(data)->quoted[buft] += bytes; }
            }, this));
        GGML_ASSERT(llama_opt_init(ctx, model, op));

        for (uint32_t at = 0; at < rows.context; at += cp.n_batch) {
            llama_batch batch = llama_opt_batch_init((int32_t) cp.n_batch);
            walk_batch_clear(batch);
            for (uint32_t i = at; i < std::min(rows.context, at + cp.n_batch); ++i) {
                walk_batch_add(batch, text[i], (llama_pos) i, { her }, false);
            }
            GGML_ASSERT(walk_decode(ctx, batch) == 0);
            llama_opt_batch_free(batch);
        }
        ggml_opt_result_t result = ggml_opt_result_init();
        const llama_token * reply = text.data() + rows.context;
        llama_opt_learn_status status = LLAMA_OPT_LEARN_MORE;
        if (llama_opt_learn_begin(ctx, her, (int32_t) rows.context, reply, reply + 1, (int32_t) rows.reply, nullptr, 0, result) && llama_opt_learn_tile(ctx, rows.tile)) {
            while ((status = llama_opt_learn_step(ctx)) == LLAMA_OPT_LEARN_MORE) {}
        }
        if (status != LLAMA_OPT_LEARN_DONE) { failure = llama_opt_failure(ctx); }
        ggml_opt_result_free(result);
        llama_free(ctx);
        update = adapter_params(adapter);
        for (size_t i = 0; i < update.size(); ++i) { update[i] -= before[i]; }
        llama_adapter_lora_free(adapter);
    }
};

// what this catches (the M5, 2026-12-25 16:31Z): a lesson whose step asked the device for 82.4 GB, refused after eight
// minutes of reading its context: Qwen4's layers were unknown to the recompute, so every layer's intermediates were
// alive at once. A served lesson asks no more than its quote, holds less recomputed than kept, and learns the same
// update either way. A model with one attention layer cannot tell, so ctest runs an eight-layer Qwen4.
//   WALK_SERVED_COST="context,reply,tile[/...]" (a semicolon would split ctest's own list)
static int served_cost_gate(const common_params & params, llama_model * model, const std::string & init,
                            const std::vector<llama_token> & tokens, const char * cases) {
    int failed = 0, measured = 0;
    for (const char * p = cases; *p; ) {
        served_lesson lesson;
        int used = 0;
        GGML_ASSERT(sscanf(p, "%u,%u,%u%n", &lesson.rows.context, &lesson.rows.reply, &lesson.rows.tile, &used) == 3);
        GGML_ASSERT(lesson.rows.context > 0 && lesson.rows.tile > 0 && lesson.rows.tile <= lesson.rows.reply);
        p += used;
        if (*p == '/') { ++p; }
        for (ggml_type cache : { GGML_TYPE_F16, GGML_TYPE_Q4_0 }) {
            served_lesson recomputed = lesson, kept = lesson;
            recomputed.cache = kept.cache = cache;
            kept.recompute = false;
            recomputed.run(params, model, init, tokens);
            kept.run(params, model, init, tokens);
            const bool learned = recomputed.failure.empty() && kept.failure.empty();
            printf("  %s cache, context %u, reply %u, tile %u:%s%s%s\n", ggml_type_name(cache), lesson.rows.context, lesson.rows.reply,
                    lesson.rows.tile, learned ? "" : "  FAILED: ", recomputed.failure.c_str(), kept.failure.c_str());
            size_t recomputed_bytes = 0, kept_bytes = 0;
            for (const auto & [buft, asked] : recomputed.asked) {
                printf("    %-12s recomputed asked %zu of %zu bytes quoted, kept %zu of %zu\n", buft.c_str(), asked, recomputed.quoted[buft],
                        kept.asked[buft], kept.quoted[buft]);
                recomputed_bytes += asked;
                kept_bytes       += kept.asked[buft];
            }
            const bool smaller = recomputed_bytes > 0 && recomputed_bytes < kept_bytes;
            if (!smaller) { printf("    FAILED: recompute saved nothing\n"); }
            const bool same = learned && same_step(compare("the served lesson, recomputed vs kept", recomputed.update, kept.update));
            fflush(stdout);
            failed |= !(learned && smaller && same);
            ++measured;
        }
    }
    return measured == 0 ? 1 : failed;
}

static void sparse_head_decode(const common_params & params, llama_model * model, const std::string & init,
                               const std::vector<llama_token> & tokens) {
    struct result {
        std::vector<float> delta, logits;
        std::vector<uint8_t> neighbour;
    };
    auto step = [&](int public_mode, bool reversed, bool train = true) {
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = 128;
        cp.n_batch = cp.n_ubatch = 4;
        cp.n_seq_max = 2;
        cp.kv_unified = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        auto * ctx = llama_init_from_model(model, cp);
        auto * adapter = llama_adapter_lora_init(model, init.c_str());
        GGML_ASSERT(ctx && adapter);
        float scale = 1.0f;
        GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        llama_opt_params op{};
        op.param_filter = llama_opt_param_filter_all;
        op.get_opt_pars = sgd_pars;
        op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
        op.adapter = adapter;
        if (train) {
            llama_opt_init(ctx, model, op);
        }
        const auto before = adapter_params(adapter);
        llama_batch batch = llama_opt_batch_init(3);
        int neighbour_row = -1;
        const std::vector<int> order = reversed ? std::vector<int>{2, 0, 1} : std::vector<int>{0, 1, 2};
        for (int row : order) {
            walk_batch_add(batch, tokens[row], row == 1 ? 1 : 0, {row == 2 ? 1 : 0},
                    public_mode == 2 || (public_mode == 1 && row == 2));
            if (train && row == 1) {
                batch.label[batch.n_tokens - 1] = tokens[3];
            }
            if (row == 2) {
                neighbour_row = batch.n_tokens - 1;
            }
        }
        GGML_ASSERT(walk_decode(ctx, batch) == 0);
        printf("sparse head allocation: train=%d public=%d reversed=%d cache=%s graph_bytes=%zu\n",
                train, public_mode, reversed, ggml_type_name(cp.type_k), llama_opt_graph_bytes(ctx));
        result out;
        out.delta = adapter_params(adapter);
        for (size_t i = 0; i < before.size(); ++i) {
            out.delta[i] -= before[i];
        }
        if (public_mode > 0) {
            const float * logits = llama_get_logits_ith(ctx, neighbour_row);
            GGML_ASSERT(logits);
            out.logits.assign(logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(model)));
        }
        out.neighbour = sequence_state(ctx, 1);
        llama_opt_batch_free(batch);
        llama_free(ctx);
        llama_adapter_lora_free(adapter);
        return out;
    };
    const auto dense = step(2, false);
    const auto serving = step(1, false, false);
    GGML_ASSERT(serving.logits == dense.logits);
    GGML_ASSERT(serving.neighbour == dense.neighbour);
    for (bool reversed : {false, true}) {
        for (int public_mode : {0, 1}) {
            const auto sparse = step(public_mode, reversed);
            GGML_ASSERT(same_step(compare("sparse public rows vs dense objective", sparse.delta, dense.delta)));
            GGML_ASSERT(public_mode == 0 || sparse.logits == dense.logits);
            GGML_ASSERT(sparse.neighbour == dense.neighbour);
        }
    }
    printf("sparse head: label-only rows, public logits, neighbour bytes and row reordering OK\n");
}

// the lineage the file at `path` names once it is loaded; empty for none
static std::string lineage_of(llama_model * model, const std::string & path) {
    llama_adapter_lora * adapter = llama_adapter_lora_init(model, path.c_str());
    GGML_ASSERT(adapter != nullptr);
    char named[64] = {0};
    const bool names = llama_adapter_meta_val_str(adapter, LLAMA_ADAPTER_LINEAGE, named, sizeof(named)) >= 0;
    llama_adapter_lora_free(adapter);
    return names ? named : "";
}

// What this catches: a later version of a gene read as a stranger, so a mind who wears an earlier one wears it twice while
// she learns; and two genes written from one seed read as one. A moved adapter saved is of the lineage it was loaded as.
static void a_lineage_begins_fresh_and_lasts(llama_model * model, const std::string & path, const std::vector<std::string> & targets) {
    const std::string other = path + ".other";
    GGML_ASSERT(common_lora_write_fresh(model, other, 8, 16, targets, 42));
    const std::string first = lineage_of(model, other);
    GGML_ASSERT(first.size() == 32);
    write_moved(model, other, other, 0.05f, 7);
    write_moved(model, other, other, 0.05f, 8);
    GGML_ASSERT(lineage_of(model, other) == first && "two saves on, it is still a version of the same adapter");
    GGML_ASSERT(common_lora_write_fresh(model, other, 8, 16, targets, 42));
    GGML_ASSERT(lineage_of(model, other) != first && "the same seed written again is another adapter");
    std::remove(other.c_str());
    printf("  lineage: begins with a fresh write, outlives its saves, never a seed's\n");
}

// A normal placement refusal must not enter the exception path. On Windows
// unwinding the refusal crashed the serving process. The previous loader
// returned null too, but also reported a loader error on every refusal.
static void refusal_is_not_a_load_failure(llama_model * model, const std::string & path) {
    struct admission {
        bool allow;
        size_t calls;
        size_t errors;
    };
    const auto admit = [](const char *, const char *, size_t, bool, void * data) {
        auto & state = *static_cast<admission *>(data);
        ++state.calls;
        return state.allow;
    };
    ggml_log_callback previous;
    void * user_data;
    llama_log_get(&previous, &user_data);
    admission state = {};
    llama_log_set([](ggml_log_level level, const char *, void * data) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            ++static_cast<admission *>(data)->errors;
        }
    }, &state);
    auto * refused = llama_adapter_lora_init_admitted(model, path.c_str(), admit, &state);
    llama_log_set(previous, user_data);
    GGML_ASSERT(!refused && state.calls > 0 && state.errors == 0);

    state.allow = true;
    state.calls = 0;
    auto * accepted = llama_adapter_lora_init_admitted(model, path.c_str(), admit, &state);
    GGML_ASSERT(accepted && state.calls > 0);
    llama_adapter_lora_free(accepted);
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.no_extra_bufts = true; // OUT_PROD dequantizes the standard layout only
    llama_backend_init();
    auto mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    GGML_ASSERT(model != nullptr);

    // one file per run: two runs in one directory (a measurement beside an exactness check)
    // overwrote each other's adapter and failed to load it (the M5, 2026-10-11)
    const std::string init = "test-walk-exact." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".init.gguf";
    // The adapter is in the recurrent layers too (attn_qkv). In attention alone it can sit past every recurrent layer, as it
    // does in the generated models, where no gradient goes through a recurrent state and a wrong one shows in nothing.
    const std::vector<std::string> targets = { "attn_q", "attn_v", "attn_qkv" };
    GGML_ASSERT(common_lora_write_fresh(model, init, 8, 16, targets, 42));
    refusal_is_not_a_load_failure(model, init);
    a_lineage_begins_fresh_and_lasts(model, init, targets);
    if (const char * env = getenv("WALK_LIVE_FROZEN")) {
        GGML_ASSERT(sscanf(env, "%f,%f", &g_frozen_scale, &g_shadow_scale) == 2 && g_frozen_scale != 0.0f && g_shadow_scale != 0.0f);
        write_spoken(model, init, targets, 42);
        const std::string frozen = init + ".frozen";
        write_spoken(model, frozen, targets, 43);
        g_frozen = llama_adapter_lora_init(model, frozen.c_str());
        GGML_ASSERT(g_frozen != nullptr);
        std::remove(frozen.c_str());
        if (getenv("WALK_LIVE_PARENT")) {
            GGML_ASSERT(getenv("WALK_LIVE_FROZEN_ON_SEQ") && "her own sequence names the parent");
            g_parent = llama_adapter_lora_init(model, init.c_str()); // as served; the file is then the shadow's start
            GGML_ASSERT(g_parent != nullptr);
            write_moved(model, init, init, 0.05f, 44);
        }
    }

    // Fixture provisioning for the real server protocol tests, using the same adapter owner.
    if (const char * shadow = getenv("WALK_WRITE_SHADOW")) {
        GGML_ASSERT(std::rename(init.c_str(), shadow) == 0);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // words in a fixed pseudo-random order: a window the model cannot already predict, so its
    // loss, and the gradient under test, is well above the kernels' batch-size noise
    static const char * words[] = { "room", "card", "claim", "review", "patch", "lease", "board", "turn",
        "engine", "window", "chunk", "cache", "gradient", "adapter", "verdict", "submission" };
    std::string text;
    uint32_t lcg = 12345;
    while (text.size() < 8 * REFUSAL_WINDOW) {
        lcg = lcg * 1664525u + 1013904223u;
        text += words[(lcg >> 16) % 16];
        text += (lcg >> 8) % 7 == 0 ? ".\n" : " ";
    }
    llama_context * tok_ctx = make_ctx(params, model, WINDOW);
    std::vector<llama_token> tokens = common_tokenize(tok_ctx, text, true);
    llama_free(tok_ctx);
    GGML_ASSERT(tokens.size() > REFUSAL_WINDOW + 1);

    if (getenv("WALK_HEAD_ONLY")) {
        sparse_head_decode(params, model, init, tokens);
        if (llama_model_get_tensor(model, "output.weight")) {
            const auto head_init = init + ".head.gguf";
            GGML_ASSERT(common_lora_write_fresh(model, head_init, 8, 16, { "output.weight" }, 42));
            sparse_head_decode(params, model, head_init, tokens);
            std::remove(head_init.c_str());
        } else {
            printf("output adapter: unavailable (model has no independent output.weight tensor)\n");
        }
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (const char * env = getenv("WALK_TILE_COST")) {
        if (const char * w = getenv("WALK_TILE_COST_WINDOW")) { g_window = (uint32_t) atoi(w); }
        const int failed = tile_cost_gate(params, model, init, tokens, env);
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return failed;
    }

    if (const char * env = getenv("WALK_SERVED_COST")) {
        const int failed = served_cost_gate(params, model, init, tokens, env);
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return failed;
    }

    if (const char * env = getenv("WALK_LESSON_COST")) {
        const int32_t context = atoi(env);
        for (int32_t top : { 0, 4, 1 }) {
            lesson_row_cost(params, model, tokens, context, top);
        }
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (getenv("WALK_LESSON_ONLY")) {
        lesson_rows_decode(params, model, init, tokens, false, GGML_TYPE_F32);
        lesson_rows_decode(params, model, init, tokens, true, GGML_TYPE_Q8_0);
        lesson_sunk_matches_explicit(params, model, init, tokens);
#if defined(__unix__) || defined(__APPLE__)
        lesson_block_decode(params, model, init, tokens);
        two_shadows_two_blocks(params, model, init, tokens);
        host_shadow_same_step(params, model, init, tokens);
#endif
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    if (getenv("WALK_MIXED_ONLY")) {
        multi_label_decode(params, model, init, tokens, false, GGML_TYPE_F32);
        multi_label_decode(params, model, init, tokens, true, GGML_TYPE_Q8_0);
        mixed_decode(params, model, init, tokens, false, GGML_TYPE_F32);
        for (ggml_type cache : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            mixed_decode(params, model, init, tokens, true, cache);
        }
        if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) {
            mixed_decode(params, model, init, tokens, true, GGML_TYPE_Q8_0, 2);
        }
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // MEASUREMENT MODE (WALK_MEASURE="2048,8192,..."): the device graph per chunk of a context +
    // reply window (the last 512 positions labelled), on the explicit path (F32 cache, no flash
    // attention) and through FLASH_ATTN_EXT (f16 cache, flash attention), at each window. Prints a
    // table and exits; the bytes are the run's own allocation preflight (llama_opt_graph_bytes).
    if (const char * env = getenv("WALK_MEASURE")) {
        std::string more = text;
        while (more.size() < 6 * 65536) {
            lcg = lcg * 1664525u + 1013904223u;
            more += words[(lcg >> 16) % 16];
            more += (lcg >> 8) % 7 == 0 ? ".\n" : " ";
        }
        llama_context * tc = make_ctx(params, model, WINDOW);
        const std::vector<llama_token> long_tokens = common_tokenize(tc, more, true);
        llama_free(tc);
        const uint32_t chunk = getenv("WALK_MEASURE_CHUNK") ? (uint32_t) atoi(getenv("WALK_MEASURE_CHUNK")) : 256;
        g_recompute = getenv("WALK_MEASURE_RECOMPUTE") != nullptr; // per-layer recompute, as the served runs train
        g_walk_horizon = getenv("WALK_MEASURE_HORIZON") ? (uint32_t) atoi(getenv("WALK_MEASURE_HORIZON")) : 0; // 0 = the whole window
        printf("  window  chunk  explicit MiB  flash MiB  flash q8_0 MiB  ratio\n");
        for (const char * p = env; *p; ) {
            char * end = nullptr;
            const uint32_t w = (uint32_t) strtoul(p, &end, 10);
            p = *end == ',' ? end + 1 : end;
            if (w == 0 || long_tokens.size() <= w + 1) { break; }
            g_window = w;
            std::vector<uint8_t> reply(w + 1, 0);
            for (uint32_t i = w - 511; i <= w; ++i) reply[i] = 1;
            double mib[3] = { 0, 0, 0 };
            // explicit attention at an F32 cache; flash at an f16 cache; flash at q8_0 (her lane's cache)
            const ggml_type types[3] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0 };
            // WALK_MEASURE_CACHE=q4_0|q8_0|f16: that one flash arm alone (q4_0 is what the M5 serves, and no arm above)
            const char * only = getenv("WALK_MEASURE_CACHE");
            const ggml_type one = only == nullptr ? GGML_TYPE_COUNT : strcmp(only, "q4_0") == 0 ? GGML_TYPE_Q4_0 : strcmp(only, "q8_0") == 0 ? GGML_TYPE_Q8_0 : strcmp(only, "f16") == 0 ? GGML_TYPE_F16 : GGML_TYPE_COUNT;
            if (only != nullptr && one == GGML_TYPE_COUNT) {
                fprintf(stderr, "WALK_MEASURE_CACHE=%s: q4_0, q8_0 or f16\n", only);
                return 1;
            }
            for (int a = 0; a < 3; ++a) {
                if (only != nullptr && a != 2) { continue; }
                g_cache_type = only != nullptr ? one : types[a];
                step_delta(params, model, init, long_tokens, reply, chunk, true);
                mib[a] = g_last_graph_bytes / 1048576.0;
            }
            g_cache_type = GGML_TYPE_F32;
            printf("  %6u  %5u  %12.1f  %9.1f  %14.1f  %5.2fx\n", w, chunk, mib[0], mib[1], mib[2], mib[1] > 0 ? mib[0] / mib[1] : 0.0);
            fflush(stdout);
        }
        std::remove(init.c_str());
        return 0;
    }

    // WALK_PINNED: on a mixture-of-experts base, is the tiled walk's disagreement with one graph the
    // walk, or routing flips between row shapes? Both are measured: each graph routing for itself, then
    // both replaying the routing the window was served with. If pinning restores agreement, routing
    // was the cause, and the walk replays the lived routing by design.
    if (getenv("WALK_ADAPTER_SWITCH_BENCH")) {
        adapter_switch_bench(params, model, init, tokens);
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    if (getenv("WALK_ROUTING_BENCH")) {
        routing_capture_bench(params, model, tokens);
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    if (getenv("WALK_PINNED")) {
        if (capture_records_what_serving_routed(params, model, tokens) != 0 || pinned_rows_are_per_sequence(params, model, tokens) != 0 ||
            pinned_rows_survive_graph_reuse(params, model, tokens) != 0) {
            fprintf(stderr, "FAILED: a pinned row is not its own sequence's (Codex on fork #167)\n");
            return 1;
        }
        if (getenv("WALK_PINNED_CHECKS_ONLY")) { // the routing checks alone, without the learning comparison
            std::remove(init.c_str());
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        std::vector<uint8_t> all(WINDOW + 1, 1);
        all[0] = 0;
        const uint32_t tile = getenv("WALK_PINNED_TILE") ? (uint32_t) atoi(getenv("WALK_PINNED_TILE")) : 64;
        const auto ref_routed  = step_delta(params, model, init, tokens, all, WINDOW, true);
        const auto tile_routed = step_delta(params, model, init, tokens, all, tile, true);
        compare("routed by each graph: tiles vs one graph", tile_routed, ref_routed);
        const lived_routing lived = record_routing(params, model, init, tokens);
        g_pinned = &lived;
        const auto ref_pinned  = step_delta(params, model, init, tokens, all, WINDOW, true);
        const auto tile_pinned = step_delta(params, model, init, tokens, all, tile, true);
        g_pinned = nullptr;
        const agreement pinned = compare("routing pinned as lived: tiles vs one graph", tile_pinned, ref_pinned);
        if (pinned.cosine < 0.997) {
            worst_tensors(tile_pinned, ref_pinned, 12);
        }
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        return pinned.cosine < 0.997 ? 1 : 0;
    }

    const bool recompute_only = getenv("WALK_RECOMPUTE_ONLY") != nullptr;
    const bool live_only = getenv("WALK_LIVE_ONLY") != nullptr;
    GGML_ASSERT(!(live_only && recompute_only));
    if (live_only) {
        printf("WALK_LIVE_ONLY: live-sequence and generation-restore cases only; full cache/walk suite not selected\n");
    }
    int failures = 0;
    if (!recompute_only) {
    if (!live_only) {
    {
        // 1. every position labelled: chunk = window is one graph, the true gradient
        std::vector<uint8_t> all(WINDOW + 1, 1);
        all[0] = 0;
        const auto ref   = step_delta(params, model, init, tokens, all, WINDOW, false);
        size_t full_bytes = 0;
        const auto exact = step_delta(params, model, init, tokens, all, WINDOW / 4, true, 0, &full_bytes);
        const auto plain = step_delta(params, model, init, tokens, all, WINDOW / 4, false);
        if (!same_step(compare("all labelled: exact walk in 4 chunks vs one graph", exact, ref))) {
            fprintf(stderr, "FAILED: the exact walk's step is not the window's gradient\n");
            worst_tensors(exact, ref, 24);
            ++failures;
        }
        if (same_step(compare("all labelled: plain walk in 4 chunks vs one graph", plain, ref))) {
            fprintf(stderr, "FAILED: the plain walk matches one graph too: this window cannot tell the two apart\n");
            ++failures;
        }
        if (llama_model_is_hybrid(model)) {
            // a host budget below every chunk's state snapshot: the walk checkpoints every few
            // chunks and decodes forward from the checkpoint, and the step must not change
            size_t strided_bytes = 0;
            const auto strided = step_delta(params, model, init, tokens, all, WINDOW / 4, true, full_bytes * 3 / 4, &strided_bytes);
            printf("  host memory: %.1f MiB with a snapshot per chunk, %.1f MiB checkpointed\n", full_bytes / 1048576.0, strided_bytes / 1048576.0);
            if (!(strided_bytes < full_bytes) || !same_step(compare("all labelled: checkpointed state vs a snapshot per chunk", strided, exact))) {
                fprintf(stderr, "FAILED: checkpointing the recurrent state changed the step (or saved nothing)\n");
                ++failures;
            }
        }
    }
    {
        // 1b. the served cache types. Training attends to the cache in place, as serving does:
        // every K/V it reads, the chunk's own included, is at the cache's precision, and the
        // gradient passes straight through the cast. Two claims, measured apart: the walk is
        // EXACT at that precision (against one graph reading the same cache), and what the
        // precision itself costs against the F32 gradient (printed, the served model's own).
        std::vector<uint8_t> all(WINDOW + 1, 1);
        all[0] = 0;
        const auto truth = step_delta(params, model, init, tokens, all, WINDOW, false);
        for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            g_cache_type = t;
            const auto one   = step_delta(params, model, init, tokens, all, WINDOW, false);
            const auto exact = step_delta(params, model, init, tokens, all, WINDOW / 4, true);
            g_cache_type = GGML_TYPE_F32;
            const std::string name = std::string("all labelled, ") + ggml_type_name(t) + " cache: ";
            if (!same_step(compare((name + "exact walk in 4 chunks vs one graph at the same cache").c_str(), exact, one))) {
                fprintf(stderr, "FAILED: at a %s cache the exact walk is not the window's gradient\n", ggml_type_name(t));
                ++failures;
            }
            compare((name + "one graph vs the F32 gradient (the cache's own precision)").c_str(), one, truth);
        }
    }
    {
        // 2. context, then a reply (the walk's real case): the reply trains given the context as
        // served, so only its own chunks train, and the exact walk is invariant to how the reply
        // is chunked
        std::vector<uint8_t> reply(WINDOW + 1, 0);
        for (uint32_t i = WINDOW / 2 + 37; i <= WINDOW; ++i) {
            reply[i] = 1;
        }
        const auto runs   = step_delta(params, model, init, tokens, reply, WINDOW, true); // one chunk per run
        const auto exact4 = step_delta(params, model, init, tokens, reply, WINDOW / 4, true);
        const auto plain4 = step_delta(params, model, init, tokens, reply, WINDOW / 4, false);
        if (!same_step(compare("context + reply: exact walk in 4 chunks vs one chunk per run", exact4, runs))) {
            fprintf(stderr, "FAILED: the exact walk's step depends on the chunking\n");
            ++failures;
        }
        if (same_step(compare("context + reply: plain walk in 4 chunks vs the exact walk", plain4, runs))) {
            fprintf(stderr, "FAILED: the plain walk matches the exact one: this window cannot tell the two apart\n");
            ++failures;
        }
    }

    } // !live_only
    {
        // 9. LEARNING ON A LIVE SEQUENCE (llama_opt_learn, P2). What this catches: training that
        // needs its own context, re-decodes her context, disturbs another slot, or leaves the shadow
        // in her cache. A serving-shaped context holds two sequences; sequence 0 is her context as
        // served, sequence 1 a neighbour. Her reply trains on sequence 0 from the served prefix:
        // the step must be the walk's exact step for the same window (one chunk per run), her
        // sequence must end as a stable decode of the reply would leave it, and the neighbour's
        // state must not change by a byte.
        // WALK_LIVE_LATE_LABELS=K: her reply's first K rows unlabelled, so a run starts K rows past the served prefix
        // and the walk decodes that context before it (Codex: a long unlabelled prefix must still be one tile per unit)
        const uint32_t late = getenv("WALK_LIVE_LATE_LABELS") ? (uint32_t) atoi(getenv("WALK_LIVE_LATE_LABELS")) : 0;
        std::vector<uint8_t> reply(WINDOW + 1, 0);
        for (uint32_t i = WINDOW / 2 + 37 + late; i <= WINDOW; ++i) {
            reply[i] = 1;
        }
        const llama_pos r0 = WINDOW / 2 + 36; // the first labelled position
        if (g_frozen) {
            // Read a resolvable weight difference without making the next step overflow. A fixed
            // 1e4 amplified a 27B step to weights above 9000 on both streams and a pool. Calibrate
            // once from the independent F32 reference, before either layout or the no-gene control.
            g_lr = 1.0f;
            const auto unit = step_delta(params, model, init, tokens, reply, WINDOW, true);
            float peak = 0.0f;
            for (const float value : unit) {
                GGML_ASSERT(std::isfinite(value));
                peak = std::max(peak, std::abs(value));
            }
            GGML_ASSERT(peak > 0.0f);
            // Keep the largest update within 1/16 of the seeded B scale. Never amplify
            // further than the original small-fixture probe.
            g_lr = std::min(1e4f, (0.25f / 16.0f) / peak);
            printf("  frozen step calibration: unit peak %.9g, SGD rate %.9g\n", peak, g_lr);
        }
        const auto want_f32 = step_delta(params, model, init, tokens, reply, WINDOW, true);
        // WALK_LIVE_KV_TYPE=q4_0|q8_0: the flash layouts keep a quantized cache, as serving does (the M5: Q4_0); the
        // exact step they are held to is the walk's on the same cache type
        const char * kv_env = getenv("WALK_LIVE_KV_TYPE");
        const ggml_type live_kv = kv_env == nullptr ? GGML_TYPE_F16 : strcmp(kv_env, "q4_0") == 0 ? GGML_TYPE_Q4_0 : strcmp(kv_env, "q8_0") == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_COUNT;
        GGML_ASSERT(live_kv != GGML_TYPE_COUNT && "WALK_LIVE_KV_TYPE is q4_0 or q8_0");
        g_cache_type = live_kv;
        const auto want_f16 = step_delta(params, model, init, tokens, reply, WINDOW, true);
        g_cache_type = GGML_TYPE_F32;
        const std::vector<float> frozen_before = g_frozen ? adapter_params(g_frozen) : std::vector<float>();
        if (g_frozen) {
            // What this catches: a lesson trained without a gene her context was read with. The same window's step with
            // that gene lost must be far from the one she is held to, or nothing below could tell.
            llama_adapter_lora * kept = g_frozen;
            g_frozen = nullptr;
            const auto lost = step_delta(params, model, init, tokens, reply, WINDOW, true);
            g_frozen = kept;
            const double apart = apart_of(lost, want_f32);
            printf("  a frozen gene at %.2f, the shadow at %.2f: her step without the gene is %.3e of the step apart\n", g_frozen_scale, g_shadow_scale, apart);
            if (apart < 1e-2) { // the walk is held to WALK_LIVE_CLOSE, a hundredth of it or less
                fprintf(stderr, "FAILED: the frozen gene changes too little of the step to show its loss\n");
                ++failures;
            }
        }

      // layout 2 (sage 84822e51): a POOL, one unified cache the minds share with flash attention through per-mind row
      // lists. Her cells lie among the neighbour's, and everything asserted of a stream per mind holds of it: tiles are
      // accepted, the step is the walk's exact step, her cache a stable decode, the neighbour untouched.
      for (const int layout : { 0, 1, 2 }) {
        const bool pool    = layout == 2;
        const bool streams = layout != 0; // her KV read as her own: a stream, or her list in a pool
        if (getenv("WALK_LIVE_STREAMS_ONLY") && layout != 1) { continue; } // the Core's layout alone: each mind's KV its own stream
        if (getenv("WALK_LIVE_POOL_ONLY") && !pool) { continue; }
        // unified F32 cache with explicit attention, then a stream per slot with an f16 cache and
        // flash attention: how a serving lane runs (each slot attends over its own stream)
        printf("  live sequence, %s:\n", pool ? "a pool: one unified f16 cache, flash attention through row lists" : streams ? "a stream per slot, f16 cache, flash attention" : "one unified F32 cache, explicit attention");
        size_t graph_segments = 0;
        auto two_seq_ctx = [&]() {
            auto cp = common_context_params_to_llama(params);
            cp.n_ctx = 2*WINDOW; cp.n_batch = WINDOW; cp.n_ubatch = WINDOW; cp.n_seq_max = 2; cp.kv_unified = !streams || pool;
            if (getenv("WALK_LIVE_BRACKET_NEIGHBOURS")) { cp.n_ctx = 3*WINDOW; cp.n_seq_max = 3; }
            // the donor is a third sequence; a stream per mind divides the context by three, so its streams get whole pages
            if (getenv("WALK_LIVE_SHARED")) { cp.n_ctx = (streams && !pool ? 6 : 4)*WINDOW; cp.n_seq_max = 3; }
            if (getenv("WALK_LIVE_GRAPH_SMALL_UBATCH")) { cp.n_ubatch = WINDOW / 8; }
            if (getenv("WALK_LIVE_SMALL_RESTORE_BATCH")) { cp.n_batch = cp.n_ubatch = WINDOW / 8; }
            cp.flash_attn_type = streams ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
            cp.type_k = streams ? live_kv : GGML_TYPE_F32; cp.type_v = cp.type_k;
            // Graph segmentation preserves the full token graph and its gradient.
            // This tests existing scheduler views only, NOT resumable serving yields.
            if (getenv("WALK_LIVE_GRAPH_SEGMENTS")) {
                cp.cb_eval = [](ggml_tensor *, bool ask, void * data) {
                    if (!ask) { ++*static_cast<size_t *>(data); }
                    return true;
                };
                cp.cb_eval_user_data = &graph_segments;
            }
            // WALK_LIVE_SHARED_PAGE_ROWS=n: pages of at most n rows, so a head lies past whole pages of the donor's and
            // the lesson's stream reads them where they lie (llama-kv-cache-fork.cpp); 0 or unset: pages as measured
            llama_kv_cache::persona_page_rows_at_most(getenv("WALK_LIVE_SHARED_PAGE_ROWS") ? (uint32_t) atoi(getenv("WALK_LIVE_SHARED_PAGE_ROWS")) : 0);
            llama_context * c = llama_init_from_model(model, cp);
            // small pages: the paged reserve starts at one page (llama_kv_cache::persona_reserve_n_kv), which the lesson's
            // worst-case graph (a whole stream here) does not fit, so the reserve is told the stream before one is built
            if (getenv("WALK_LIVE_SHARED_PAGE_ROWS")) {
                auto * memory = llama_get_memory(c);
                auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory);
                if (auto * attention = hybrid != nullptr ? hybrid->get_mem_attn() : dynamic_cast<llama_kv_cache *>(memory)) {
                    attention->persona_reserve_meets(attention->get_size());
                    if (auto * indexed = dynamic_cast<llama_memory_hybrid_idx *>(memory)) { // its keys track attention cell for cell
                        indexed->get_mem_idx()->persona_reserve_meets(indexed->get_mem_idx()->get_size());
                    }
                    c->persona_reserve_grow();
                }
            }
            // her rows, said as a pool's owner says them: the lists a graph reads are sized by a mind, not the pool
            if (pool) { GGML_ASSERT(llama_persona_pool_set_rows(c, cp.n_ctx)); } // a mind may fill the context, as serving says it
            if (getenv("WALK_LIVE_PINNED")) { // serving records her routing; her lesson replays it
                GGML_ASSERT(llama_set_routing_capture(c, true) == LLAMA_ROUTING_CAPTURE_RECORDING);
            }
            return c;
        };
        auto decode_span = [&](llama_context * c, llama_seq_id sq, const llama_token * t, llama_pos p0, int32_t n) {
            llama_batch b = llama_opt_batch_init(WINDOW);
            for (int32_t first = 0; first < n;) {
                const int32_t last = std::min(n, first + (int32_t) llama_n_batch(c));
                walk_batch_clear(b);
                for (int32_t i = first; i < last; ++i) {
                    walk_batch_add(b, t[i], p0 + i, { sq }, i + 1 == n);
                }
                GGML_ASSERT(walk_decode(c, b) == 0);
                first = last;
            }
            llama_opt_batch_free(b);
        };
        // The indexer caches one pooled key per complete block, in the row of the block's last cell. The other rows' slots
        // are spare: a step pads its list of blocks by writing there (kpool_pad_cells), and whether it padded depends on
        // how many blocks it had to pool, so a restored sequence (which re-pools every block) and one that never left hold
        // different spare bytes and the same cache. Poisoned in the state just read they are equal, and a sequence restored
        // from that state answers NaN the day a step reads one. Only these bytes are written: the cache's own memory may be
        // reserved address space whose pages no host write may touch.
        auto poison_spare_slots = [&](llama_context * c, llama_seq_id sq, std::vector<uint8_t> & st) {
            const auto * hyb = dynamic_cast<const llama_memory_hybrid_idx *>(llama_get_memory(c));
            const auto * idx = hyb ? hyb->get_mem_idx() : nullptr;
            const uint32_t kpool = idx ? hyb->get_kpool() : 0;
            if (kpool == 0) { return; }
            const auto & cells = idx->get_cells(sq);
            std::vector<std::pair<llama_pos, uint32_t>> held;
            for (uint32_t i = 0; i < idx->get_size(); ++i) {
                if (cells.seq_has(i, sq)) { held.emplace_back(cells.pos_get(i), i); }
            }
            std::sort(held.begin(), held.end());
            std::vector<bool> spare(idx->get_size(), false);
            for (size_t r = 0; r < held.size(); ++r) { spare[held[r].second] = r % kpool != kpool - 1; }
            // the indexer's section is the state's suffix ([TAG_HYBRID_IDX_STATE]): the same write, its rows' places kept
            struct places : llama_io_write_i {
                struct rows { size_t at, first, count, size; };
                std::vector<rows> found;
                size_t n = 0;
                void write(const void *, size_t size) override { n += size; }
                void write_tensor(ggml_tensor * t, size_t offset, size_t size) override {
                    GGML_ASSERT(offset % t->nb[1] == 0 && size % t->nb[1] == 0);
                    found.push_back({ n, offset / t->nb[1], size / t->nb[1], t->nb[1] });
                    n += size;
                }
                size_t n_bytes() override { return n; }
            } io;
            idx->state_write(io, sq, 0);
            GGML_ASSERT(io.n <= st.size() && (held.empty() || io.found.size() >= idx->get_layer_ids().size()));
            const size_t base = st.size() - io.n;
            for (const auto & rows : io.found) {
                for (size_t i = 0; i < rows.count; ++i) {
                    if (!spare[rows.first + i]) { continue; } // a complete block's pooled key
                    memset(st.data() + base + rows.at + i * rows.size + rows.size / 2, 0x7e, rows.size / 2); // f16 0x7e7e is a NaN
                }
            }
        };
        auto seq_state = [&](llama_context * c, llama_seq_id sq) {
            std::vector<uint8_t> st(llama_state_seq_get_size(c, sq));
            GGML_ASSERT(llama_state_seq_get_data(c, st.data(), st.size(), sq) == st.size());
            poison_spare_slots(c, sq, st);
            return st;
        };
        const llama_token * neighbour = tokens.data() + WINDOW + 1; // other text, beyond her window
        // her context as served: one batch, or the two a replayed head makes (WALK_LIVE_SHARED_REPLAY). A decode is
        // not byte-identical across batch splits, so the control and her own prefill take the split the lesson takes.
        const int32_t context_split = getenv("WALK_LIVE_SHARED_REPLAY") ? atoi(getenv("WALK_LIVE_SHARED_REPLAY")) : 0;
        auto decode_context = [&](llama_context * c) {
            if (getenv("WALK_LIVE_SHARED")) {
                // the control prefills in the donor's own partitions (r0/2, then to the head): a device whose kernels
                // depend on the batch (CUDA) computes 146+146 rows and 292 rows apart in the last bits, and a shared
                // head is the donor's rows, so only the same partitions are byte-comparable (Codex, the 5090)
                decode_span(c, 0, tokens.data(), 0, r0 / 2);
                decode_span(c, 0, tokens.data() + r0 / 2, r0 / 2, r0 - context_split - r0 / 2);
            } else {
                decode_span(c, 0, tokens.data(), 0, r0 - context_split);
            }
            if (context_split > 0) {
                decode_span(c, 0, tokens.data() + r0 - context_split, r0 - context_split, context_split);
            }
        };

        // The step she must take when the shadow stands in for its parent, found without telling the engine so: her prefix
        // is decoded under one set, her sequence is then told another, and every row left is labelled, so her reply is one
        // graph and nothing of the prefix is decoded again before its step.
        std::vector<float> want_parent;
        if (g_parent) {
            using set = std::vector<std::pair<llama_adapter_lora *, float>>;
            const set both = { { g_frozen, g_frozen_scale }, { g_parent, g_shadow_scale } }, alone = { { g_frozen, g_frozen_scale } };
            const auto step_over = [&](const set & prefix, const set & beside) {
                llama_adapter_lora * shadow = llama_adapter_lora_init(model, init.c_str());
                const std::vector<float> start = adapter_params(shadow);
                llama_context * c = two_seq_ctx();
                const auto names = [&](const set & worn) {
                    std::vector<llama_adapter_lora *> genes;
                    std::vector<float> scales;
                    for (const auto & [gene, scale] : worn) { genes.push_back(gene); scales.push_back(scale); }
                    GGML_ASSERT(llama_set_seq_adapters_lora(c, 0, genes.data(), genes.size(), scales.data()) == 0);
                };
                const int32_t r1 = r0 + (int32_t) late, n = WINDOW - r1;
                names(prefix);
                decode_span(c, 0, tokens.data(), 0, r1);
                names(beside);
                GGML_ASSERT(llama_set_adapters_lora(c, &shadow, 1, &g_shadow_scale) == 0);
                llama_opt_params o{};
                o.param_filter   = llama_opt_param_filter_all;
                o.get_opt_pars   = sgd_pars;
                o.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
                o.adapter        = shadow;
                llama_opt_init(c, model, o);
                const std::vector<llama_token> reply_labels(tokens.begin() + r1 + 1, tokens.begin() + WINDOW + 1);
                GGML_ASSERT(llama_opt_learn_begin(c, 0, r1, tokens.data() + r1, reply_labels.data(), n, tokens.data() + r1, n, nullptr));
                llama_opt_learn_status status;
                do { status = llama_opt_learn_step(c); } while (status == LLAMA_OPT_LEARN_MORE);
                GGML_ASSERT(status == LLAMA_OPT_LEARN_DONE);
                llama_free(c);
                std::vector<float> step = adapter_params(shadow);
                llama_adapter_lora_free(shadow);
                for (size_t i = 0; i < step.size(); ++i) { step[i] -= start[i]; }
                return step;
            };
            want_parent = step_over(both, alone);
            const double twice = apart_of(step_over(both, both), want_parent), lost = apart_of(step_over(alone, alone), want_parent);
            printf("  a shadow in its parent's place: her step with the parent worn too is %.3e of the step apart, with it lost from her prefix %.3e\n", twice, lost);
            if (twice < 1e-2 || lost < 1e-2) {
                fprintf(stderr, "FAILED: the parent changes too little of the step to show it twice or lost\n");
                ++failures;
            }
        }

        // the control: her context, then her reply, decoded plainly beside the same neighbour
        llama_context * ctl = two_seq_ctx();
        GGML_ASSERT(wears(ctl, nullptr));
        decode_span(ctl, 1, neighbour, 0, 200);
        decode_context(ctl);
        if (getenv("WALK_LIVE_BRACKET_NEIGHBOURS")) { decode_span(ctl, 2, neighbour, 0, 200); }
        decode_span(ctl, 0, tokens.data() + r0, r0, WINDOW - r0);
        const std::vector<uint8_t> want_her = seq_state(ctl, 0);
        if (getenv("WALK_LIVE_BRACKET_NEIGHBOURS")) {
            auto paired = llama_opt_batch_init(2);
            paired.n_tokens = 2;
            for (int i = 0; i < 2; ++i) {
                paired.token[i] = neighbour[200]; paired.pos[i] = 200;
                paired.n_seq_id[i] = 1; paired.seq_id[i][0] = i + 1; paired.logits[i] = true;
            }
            if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) {
                decode_span(ctl, 1, neighbour + 200, 200, 1);
                decode_span(ctl, 2, neighbour + 200, 200, 1);
            } else {
                GGML_ASSERT(walk_decode(ctl, paired) == 0);
            }
            llama_opt_batch_free(paired);
        } else {
            decode_span(ctl, 1, neighbour + 200, 200, 1);
        }
        const auto want_neighbour_turn = seq_state(ctl, 1);
        std::vector<uint8_t> want_second_neighbour;
        if (getenv("WALK_LIVE_BRACKET_NEIGHBOURS")) {
            want_second_neighbour = seq_state(ctl, 2);
        }
        // WALK_LIVE_PINNED: her routing as served, and the reference step that replays it
        lived_routing served_routing;
        std::vector<float> want_pinned;
        if (getenv("WALK_LIVE_PINNED")) {
            served_routing.n_layer = llama_model_n_layer(model);
            served_routing.n_used  = model_n_expert_used(model);
            served_routing.n_pos   = (int32_t) WINDOW;
            served_routing.ids.resize((size_t) served_routing.n_layer * WINDOW * served_routing.n_used);
            GGML_ASSERT(llama_get_lived_routing(ctl, 0, 0, (int32_t) WINDOW, served_routing.ids.data()));
            const ggml_type kept = g_cache_type;
            g_cache_type = streams ? live_kv : GGML_TYPE_F32; // the cache the live context keeps
            g_pinned     = &served_routing;
            want_pinned  = step_delta(params, model, init, tokens, reply, WINDOW, true);
            g_pinned     = nullptr;
            g_cache_type = kept;
        }
        llama_free(ctl);

        llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
        const std::vector<float> before = adapter_params(adapter);
        llama_context * ctx = two_seq_ctx();
        float scale = 1.0f;
        GGML_ASSERT(wears(ctx, nullptr));
        decode_span(ctx, 1, neighbour, 0, 200);
        decode_context(ctx); // her context, as served: the shadow goes on when the lesson begins
        if (getenv("WALK_LIVE_PINNED")) {
            // her reply was served in the control: carry its routing here, as a sequence paged in carries
            // it, then lift the pin so only her lesson replays it (the table keeps it)
            const int32_t span = (int32_t) WINDOW - r0;
            std::vector<int32_t> reply_routing((size_t) served_routing.n_layer * span * served_routing.n_used);
            for (int32_t il = 0; il < served_routing.n_layer; ++il) {
                std::memcpy(&reply_routing[(size_t) il * span * served_routing.n_used],
                            &served_routing.ids[((size_t) il * WINDOW + r0) * served_routing.n_used],
                            sizeof(int32_t) * span * served_routing.n_used);
            }
            GGML_ASSERT(llama_set_pinned_experts(ctx, 0, served_routing.n_layer, served_routing.n_used, r0, span, reply_routing.data()));
            GGML_ASSERT(llama_set_pinned_experts(ctx, 0, served_routing.n_layer, served_routing.n_used, 0, 0, nullptr));
        }
        if (getenv("WALK_LIVE_BRACKET_NEIGHBOURS")) { decode_span(ctx, 2, neighbour, 0, 200); }
        const std::vector<uint8_t> neighbour_before = seq_state(ctx, 1);
        struct admission_counts { size_t statics = 0, workspace = 0; bool allow_workspace = true; std::map<std::string, size_t> limits; } stale_admission, current_admission;
        llama_opt_params lopt{};
        lopt.param_filter   = llama_opt_param_filter_all;
        lopt.get_opt_pars   = sgd_pars;
        lopt.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
        lopt.adapter        = adapter;
        lopt.replaces       = g_parent;
        // a reply learning in tiles walks exactly (UNIFIED-PAGING.md, "A long reply learns in tiles")
        // a reply past one ubatch learns only through the exact walk (llama_opt_learn refuses it otherwise)
        lopt.walk_exact     = getenv("WALK_LIVE_TILES") != nullptr || getenv("WALK_LIVE_WINDOWS") != nullptr || getenv("WALK_LIVE_EXACT_ONLY") != nullptr
                           || getenv("WALK_LIVE_GRAPH_SMALL_UBATCH") != nullptr || getenv("WALK_LIVE_SMALL_RESTORE_BATCH") != nullptr;
        lopt.static_admission = [](ggml_backend_buffer_type_t, const char *, size_t, void * data) {
            ++static_cast<admission_counts *>(data)->statics;
            return true;
        };
        lopt.workspace_admission = [](ggml_backend_buffer_type_t buft, size_t required, size_t, void * data) {
            auto & admission = *static_cast<admission_counts *>(data);
            ++admission.workspace;
            if (!admission.allow_workspace) { return false; }
            if (admission.limits.empty()) { return true; }
            const auto limit = admission.limits.find(ggml_backend_buft_name(buft));
            return limit != admission.limits.end() && required <= limit->second;
        };
        GGML_ASSERT(wears(ctx, adapter));
        lopt.static_admission_data = lopt.workspace_admission_data = &stale_admission;
        llama_opt_init(ctx, model, lopt);
        // What this catches: renewing authority for the already selected mind must replace
        // both callback bindings; retaining a prior request's user data is a dangling lease.
        lopt.static_admission_data = lopt.workspace_admission_data = &current_admission;
        GGML_ASSERT(llama_opt_init(ctx, model, lopt));
        // What this catches: the real served-window labelled graph can be priced
        // without allocating optimizer buffers or changing either resident's KV.
        {
            const auto her_preflight = seq_state(ctx, 0);
            const auto neighbour_preflight = seq_state(ctx, 1);
            size_t requirements = 0, allocated = 0;
            struct measured_plan { size_t * total; admission_counts * admission; } plan{&requirements, &current_admission};
            const bool measured = llama_opt_measure_memory(ctx, 0,
                [](const llama_adapter_lora *, const char *, const char * buft, const char * kind,
                        size_t bytes, bool, void * data) {
                    auto & plan = *static_cast<measured_plan *>(data);
                    if (std::string(kind).find("required") != std::string::npos) { *plan.total += bytes; }
                    if (getenv("WALK_LIVE_GRAPH_NEIGHBOUR") && std::string(kind) == "shared_compute_required") {
                        plan.admission->limits[buft] = bytes;
                    }
                }, &plan);
            llama_opt_visit_memory(ctx, [](const llama_adapter_lora *, const char *, const char *,
                    const char *, size_t bytes, bool, void * data) {
                *static_cast<size_t *>(data) += bytes;
            }, &allocated);
            if (!measured || requirements == 0 || allocated != 0 || adapter_params(adapter) != before ||
                    seq_state(ctx, 0) != her_preflight || seq_state(ctx, 1) != neighbour_preflight) {
                fprintf(stderr, "FAILED: dry learning preflight changed residency/state or refused: %s\n", llama_opt_failure(ctx));
                return 1;
            }
            printf("  dry learning preflight: %zu required bytes; optimizer unallocated, both sequences unchanged\n", requirements);
        }
        std::vector<llama_token> labels(WINDOW - r0);
        for (int32_t i = 0; i < (int32_t) WINDOW - r0; ++i) {
            labels[i] = (uint32_t) i < late ? -1 : tokens[r0 + i + 1];
        }
        // refusals come before any change: her sequence byte-identical after each
        {
            const std::vector<uint8_t> her_before = seq_state(ctx, 0);
            const bool r_null = llama_opt_learn(ctx, 0, r0, tokens.data() + r0, nullptr, WINDOW - r0, nullptr);
            const bool r_long = llama_opt_learn(ctx, 0, r0, tokens.data() + r0, labels.data(), llama_n_ctx(ctx), nullptr);
            const bool r_more = llama_opt_learn(ctx, 0, r0 + 5, tokens.data() + r0, labels.data(), 10, nullptr);
            const bool same   = seq_state(ctx, 0) == her_before;
            printf("  live sequence refusals: null labels %s, past the context %s, prefix not held %s; her sequence %s\n",
                    r_null ? "ACCEPTED" : "refused", r_long ? "ACCEPTED" : "refused", r_more ? "ACCEPTED" : "refused",
                    same ? "byte-identical" : "CHANGED");
            if (r_null || r_long || r_more || !same) {
                fprintf(stderr, "FAILED: a refused live learn was accepted or changed her sequence\n");
                ++failures;
            }
        }
        // What this catches: a reply past one ubatch learns only as an exact tile walk over her own stream; a
        // cache shared among sequences cannot run one, so begin refuses before anything moves (never a plain
        // split, which lost cosine 0.949 / norm 0.889 on Qwen3.5-0.8B at ubatch 64).
        if (!streams && (uint32_t) (WINDOW - r0) > llama_n_ubatch(ctx)) {
            const std::vector<uint8_t> her_before = seq_state(ctx, 0), nb_before = seq_state(ctx, 1);
            const bool began = llama_opt_learn_begin(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0,
                tokens.data() + r0, WINDOW - r0, nullptr);
            const bool same = seq_state(ctx, 0) == her_before && seq_state(ctx, 1) == nb_before;
            printf("  shared cache, reply past one ubatch: %s; both sequences %s\n", began ? "ACCEPTED" : "refused",
                    same ? "byte-identical" : "CHANGED");
            if (began || !same) {
                fprintf(stderr, "FAILED: a shared cache began a reply it cannot walk exactly\n");
                ++failures;
            }
            llama_free(ctx);
            llama_adapter_lora_free(adapter);
            continue;
        }
        const auto generation_prefix = seq_state(ctx, 0);
        // What this catches: revoked authority must stop NEW gradients without abandoning KV
        // restoration or freeing optimizer custody. A drain is not proof the reply was learned.
        GGML_ASSERT(llama_opt_learn_begin(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0,
            tokens.data() + r0, WINDOW - r0, nullptr));
        GGML_ASSERT(llama_opt_learn_needs_gradient(ctx));
        GGML_ASSERT(llama_opt_learn_drain(ctx));
        GGML_ASSERT(llama_opt_learn_drain(ctx));
        GGML_ASSERT(!llama_opt_learn_needs_gradient(ctx));
        llama_opt_learn_status drained;
        do { drained = llama_opt_learn_step(ctx); } while (drained == LLAMA_OPT_LEARN_MORE);
        GGML_ASSERT(drained == LLAMA_OPT_LEARN_DONE);
        GGML_ASSERT(!llama_opt_learn_drain(ctx));
        GGML_ASSERT(adapter_params(adapter) == before);
        GGML_ASSERT(seq_state(ctx, 0) == want_her);
        GGML_ASSERT(seq_state(ctx, 1) == neighbour_before);
        GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());

        if (getenv("WALK_LIVE_GRAPH_CONTINUATION")) {
            GGML_ASSERT(llama_opt_learn_begin(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0,
                tokens.data() + r0, WINDOW - r0, nullptr));
            ctx->opt_reply->graph_nodes = 1;
            GGML_ASSERT(llama_opt_learn_step(ctx) == LLAMA_OPT_LEARN_MORE);
            GGML_ASSERT(ctx->opt_reply->graph_preparing);
            GGML_ASSERT(llama_opt_learn_drain(ctx));
            do { drained = llama_opt_learn_step(ctx); } while (drained == LLAMA_OPT_LEARN_MORE);
            GGML_ASSERT(drained == LLAMA_OPT_LEARN_DONE);
            GGML_ASSERT(adapter_params(adapter) == before);
            GGML_ASSERT(seq_state(ctx, 0) == want_her && seq_state(ctx, 1) == neighbour_before);
            GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());

            GGML_ASSERT(llama_opt_learn_begin(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0,
                tokens.data() + r0, WINDOW - r0, nullptr));
            ctx->opt_reply->graph_nodes = 1;
            GGML_ASSERT(llama_opt_learn_step(ctx) == LLAMA_OPT_LEARN_MORE);
            GGML_ASSERT(ctx->opt_reply->graph_preparing);
            current_admission.allow_workspace = false;
            GGML_ASSERT(llama_opt_learn_step(ctx) == LLAMA_OPT_LEARN_MORE);
            current_admission.allow_workspace = true;
            do { drained = llama_opt_learn_step(ctx); } while (drained == LLAMA_OPT_LEARN_MORE);
            GGML_ASSERT(drained == LLAMA_OPT_LEARN_FAILED);
            GGML_ASSERT(adapter_params(adapter) == before);
            GGML_ASSERT(seq_state(ctx, 0) == want_her && seq_state(ctx, 1) == neighbour_before);
            GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
        }

        // What this catches: yielding with training flags still installed, losing accumulated
        // labels between chunks, or restoring the neighbour instead of the learning sequence.
        // Neighbour inference runs at returned boundaries; learning covers the entire reply.
        if (getenv("WALK_LIVE_BRACKET_NEIGHBOURS")) {
            llama_memory_clear(llama_get_memory(ctx), true);
            decode_span(ctx, 1, neighbour, 0, 200);
            decode_span(ctx, 0, tokens.data(), 0, r0);
            decode_span(ctx, 2, neighbour, 0, 200);
        }
        // WALK_LIVE_SHARED. What this catches (IN-PROCESS-LEARNING, law 1: "her context comes from her cache ... never
        // prefilled again for learning"): a lesson whose sequence takes her context by reference must learn the step a
        // lesson that prefilled that context itself learns, leave her (the donor) untouched however far she has moved
        // on, and survive either of them letting go first. The donor decodes her context on a third sequence, takes a
        // checkpoint there, decodes 32 tokens more, and the lesson's emptied sequence takes the head with
        // llama_persona_share: attention cells by reference, the checkpoint's recurrent rows in a cell of its own.
        // WALK_LIVE_SHARED=donor_first: the donor lets go before the walk's first unit. A pool only.
        // WALK_LIVE_SHARED=donor_cut (Codex: "donor truncation during an active borrow"): after the share the donor
        // rewinds to a checkpoint of her own BELOW the head and decodes other text from there; the cells between stay
        // the lesson's. Once the lesson lets go, the head is stale for anyone else and is refused by name.
        // WALK_LIVE_SHARED=donor_rewound (Codex: a regroup pending on the donor): the donor rewinds to the head itself
        // and decodes nothing before the share, so her indexer regroup from the head on is still pending.
        // WALK_LIVE_SHARED_REPLAY=n: the head is taken n tokens before the lesson's first row and the lesson's
        // sequence decodes those n itself, forward only (the production path when her nearest checkpoint lies below
        // her prompt's end). n not a multiple of the indexer's pool puts the head inside a pool.
        const llama_seq_id donor = 2;
        std::vector<uint8_t> donor_moved_on;
        llama_persona_checkpoint head;
        llama_persona_checkpoint early; // one of the donor's own below the head
        // WALK_LIVE_SHARED_FROM: the head is a KEPT point, its recurrent rows in the caller's memory (an extent of her slab
        // in production) and none in the checkpoint: taken by take_into, shared by share_from, rewound by rewind_from.
        const bool head_kept = getenv("WALK_LIVE_SHARED_FROM") != nullptr;
        const size_t head_rows_len = head_kept ? llama_persona_checkpoint_rows_bytes(ctx) : 0;
        std::vector<uint8_t> head_rows_held(head_rows_len > 0 ? head_rows_len + 63 : 0); // 64-byte aligned inside it, on every compiler
        void * head_rows_at = head_rows_held.data();
        size_t head_rows_room = head_rows_held.size();
        uint8_t * const head_rows = head_rows_len > 0 ? (uint8_t *) std::align(64, head_rows_len, head_rows_at, head_rows_room) : nullptr;
        GGML_ASSERT(head_rows_len == 0 || head_rows != nullptr);
        size_t head_rows_written = 0;
        const auto share_head = [&](llama_seq_id her) {
            return head_kept ? llama_persona_share_from(ctx, donor, her, &head, head_rows, head_rows_written) : llama_persona_share(ctx, donor, her, &head);
        };
        const llama_persona_identity who { 0xD, 1 };
        const char * shared = getenv("WALK_LIVE_SHARED");
        bool donor_first         = shared != nullptr && strcmp(shared, "donor_first") == 0; // (cleared where her pages are lent: she cannot go first)
        const bool donor_cut     = shared != nullptr && strcmp(shared, "donor_cut") == 0;
        const bool donor_rewound = shared != nullptr && strcmp(shared, "donor_rewound") == 0;
        if (shared != nullptr) {
            // a pool shares the donor's cells by reference; a stream per mind takes her rows below the head by copy
            // (llama-kv-cache-share-streams.cpp), so the same cases run on both layouts
            const int32_t replay = getenv("WALK_LIVE_SHARED_REPLAY") ? atoi(getenv("WALK_LIVE_SHARED_REPLAY")) : 0;
            GGML_ASSERT(replay >= 0 && replay < r0 / 4);
            const llama_pos head_end = r0 - replay;
            const llama_pos early_end = r0 / 2; // 146 at the default window: inside a pool of 4, below the head
            // What this catches (Codex on the fork verb, 12-27): two streams reading one donor's pages, a short head and a
            // long one. The donor guards the LONGEST borrow, so cancelling the shorter sibling must not let her cut inside
            // the longer one; a cut above the shorter borrow is hers once the longer is gone, and what she then decodes over
            // those rows (pages the longer one read) leaves the shorter sibling byte for byte; a borrower's own cut inside
            // its borrow is refused; nobody's refusal changes anybody. Both release orders, each on a context of its own.
            // And (Codex on sage #228): a share refused while a sibling already borrows registers nothing; a clear, which
            // no one can refuse, leaving a borrower's entries at the donor's pages (the rows decoded into it next would
            // land in hers); a borrower parked through that clear read again though its rows are gone.
            if (getenv("WALK_LIVE_SHARED_SIBLINGS")) {
                GGML_ASSERT(streams && !pool && getenv("WALK_LIVE_SHARED_PAGE_ROWS") && "siblings borrow pages between streams");
                for (const int order : { 0, 1, 2, 3 }) {
                    const bool shorter_first = order == 0;
                    const char * const said = order == 0 ? "the shorter cancelled first" : order == 1 ? "the longer cancelled first" : order == 2 ? "cleared, the longer parked" : "the donor parked";
                    llama_context * sib = two_seq_ctx();
                    // (the donor is a mind on storage of her own where she will park: a lender leaves a stream only whole)
                    // (declared before the minds on them, so each is given back after its mind is freed)
                    const test_pages home_store(order == 3 ? llama_persona_storage_bytes(sib) : 0);
                    const test_pages away_store(order == 2 ? llama_persona_storage_bytes(sib) : 0);
                    llama_persona * home = order == 3 ? llama_persona_init(sib, who.persona, who.epoch) : nullptr;
                    if (order == 3) {
                        GGML_ASSERT(home != nullptr && home_store.base != nullptr && llama_persona_storage_viewable(sib));
                        GGML_ASSERT(llama_persona_storage_attach(sib, home, home_store.base, home_store.bytes) == 0 && llama_persona_bind(sib, donor, home) == 0);
                    }
                    auto * mem = llama_get_memory(sib);
                    auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem);
                    auto * attn = hyb != nullptr ? hyb->get_mem_attn() : dynamic_cast<llama_kv_cache *>(mem);
                    GGML_ASSERT(attn != nullptr);
                    llama_persona_checkpoint low, high;
                    decode_span(sib, donor, tokens.data(), 0, early_end);
                    GGML_ASSERT(sib->persona_checkpoint(donor, low.blocks, who) == llama_persona_move::done);
                    decode_span(sib, donor, tokens.data() + early_end, early_end, head_end - early_end);
                    GGML_ASSERT(sib->persona_checkpoint(donor, high.blocks, who) == llama_persona_move::done);
                    decode_span(sib, donor, neighbour, head_end, 32);
                    GGML_ASSERT((llama_persona_move) llama_persona_share(sib, donor, 0, &low) == llama_persona_move::done);
                    // the longer sibling is a mind of its own where it will park (her storage hers, as a lesson stream's
                    // is): pages in a borrow leave a stream only with the storage that borrows them
                    llama_persona * away = order == 2 ? llama_persona_init(sib, 0x51B, 1) : nullptr;
                    if (order == 2) {
                        GGML_ASSERT(away != nullptr && away_store.base != nullptr && llama_persona_storage_viewable(sib));
                        GGML_ASSERT(llama_persona_storage_attach(sib, away, away_store.base, away_store.bytes) == 0 && llama_persona_bind(sib, 1, away) == 0);
                    }
                    // the second share is refused once at its first step (the wrappers): nothing of it is registered
                    const std::vector<uint8_t> before_parent = seq_state(sib, donor), before_shorter = seq_state(sib, 0);
                    llama_kv_cache::persona_share_refuse_copy(1);
                    const llama_persona_move refused = (llama_persona_move) llama_persona_share(sib, donor, 1, &high);
                    llama_kv_cache::persona_share_refuse_copy(0);
                    const bool refused_clean = refused == llama_persona_move::copy_refused && attn->persona_borrowed_pages(1) == 0
                        && llama_memory_seq_pos_max(mem, 1) < 0 && seq_state(sib, donor) == before_parent && seq_state(sib, 0) == before_shorter;
                    GGML_ASSERT((llama_persona_move) llama_persona_share(sib, donor, 1, &high) == llama_persona_move::done);
                    const uint32_t rows = attn->persona_page_rows();
                    const uint32_t short_pages = attn->persona_borrowed_pages(0), long_pages = attn->persona_borrowed_pages(1);
                    bool ok = refused_clean && short_pages == (uint32_t) early_end / rows && long_pages == (uint32_t) head_end / rows && short_pages > 0 && long_pages > short_pages;
                    const std::vector<uint8_t> parent = seq_state(sib, donor), shorter = seq_state(sib, 0), longer = seq_state(sib, 1);
                    // a borrower's own cut inside its borrow, and the lender's letting go, are refused; nothing moved
                    ok = ok && !llama_memory_seq_rm(mem, 1, early_end, -1) && !llama_memory_seq_rm(mem, donor, -1, -1);
                    ok = ok && (llama_persona_move) llama_persona_checkpoint_rewind(sib, donor, who.persona, who.epoch, &low) == llama_persona_move::lent;
                    ok = ok && seq_state(sib, donor) == parent && seq_state(sib, 0) == shorter && seq_state(sib, 1) == longer;
                    if (order == 3) {
                        // What this catches (Codex on sage #228 at 002e0e76d8): a record read into a parked LENDER while
                        // streams still read her pages (her rows would change under them). She parks whole with her
                        // borrowers, is written (a lender holds all of her rows), is refused the read by name while either
                        // borrows, and takes it once both let go; bound again she is byte for byte.
                        const std::string record = "test-walk-exact." + std::to_string(ggml_time_us()) + ".lender.kv";
                        const llama_persona_move out = (llama_persona_move) llama_persona_save(sib, donor, home);
                        const llama_persona_move wrote = (llama_persona_move) llama_persona_write_file(home, record.c_str(), 1);
                        const llama_persona_move read_lent = (llama_persona_move) llama_persona_read_file(home, record.c_str(), 1);
                        ok = ok && out == llama_persona_move::done && wrote == llama_persona_move::done && read_lent == llama_persona_move::lent;
                        // What this catches: the pager ending the residency of a parked lender's pages while a bound
                        // stream's steps read them. Her lent pages stay resident through a let-go of all of hers, the
                        // rest go, and once nobody reads her the same call lets them go too.
                        bool resident_at[64] = {};
                        const int32_t home_pages = llama_persona_pages(home, 0, nullptr, nullptr);
                        GGML_ASSERT(home_pages > 0 && home_pages <= 64);
                        std::vector<uint64_t> page_bytes((size_t) std::max(home_pages, 0));
                        const int32_t gone = llama_persona_set_pages_resident(home, 0, home_pages, false);
                        llama_persona_pages(home, std::min(home_pages, 64), page_bytes.data(), resident_at);
                        bool lent_stay = home_pages >= (int32_t) long_pages && gone >= 0;
                        for (uint32_t p = 0; p < long_pages && lent_stay; ++p) {
                            lent_stay = resident_at[p];
                        }
                        ok = ok && lent_stay;
                        ok = ok && seq_state(sib, 0) == shorter && seq_state(sib, 1) == longer;
                        ok = ok && llama_memory_seq_rm(mem, 0, -1, -1);
                        const llama_persona_move still = (llama_persona_move) llama_persona_read_file(home, record.c_str(), 1); // one sibling still reads her
                        ok = ok && still == llama_persona_move::lent && llama_memory_seq_rm(mem, 1, -1, -1);
                        const int32_t gone_free = llama_persona_set_pages_resident(home, 0, home_pages, false); // nobody reads her now
                        llama_persona_pages(home, std::min(home_pages, 64), page_bytes.data(), resident_at);
                        ok = ok && gone_free >= (int32_t) long_pages && !resident_at[0];
                        ok = ok && llama_persona_set_pages_resident(home, 0, home_pages, true) >= gone_free;
                        const llama_persona_move read_free = (llama_persona_move) llama_persona_read_file(home, record.c_str(), 1);
                        const llama_persona_move back = (llama_persona_move) llama_persona_bind(sib, donor, home);
                        ok = ok && read_free == llama_persona_move::done && back == llama_persona_move::done && seq_state(sib, donor) == parent;
                        std::remove(record.c_str());
                        printf("  shared head, siblings (%s): %u and %u pages of %u rows read in place; %s\n", said, short_pages, long_pages, rows,
                                ok ? "her record is refused and her lent pages stay resident while she is read; both are given once she is not" : "FAILED");
                        if (!ok) {
                            fprintf(stderr, "FAILED: a parked lender: %d pages, %d let go while lent (lent stay resident: %d), %d let go after\n", (int) home_pages, (int) gone, (int) lent_stay, (int) gone_free);
                            fprintf(stderr, "FAILED: a parked lender (saved: %s, written: %s, read while lent: %s, with one left: %s, read after: %s, bound: %s)\n", llama_persona_move_name(out),
                                    llama_persona_move_name(wrote), llama_persona_move_name(read_lent), llama_persona_move_name(still), llama_persona_move_name(read_free), llama_persona_move_name(back));
                            ++failures;
                        }
                        llama_free(sib);
                        llama_persona_free(home);
                        continue;
                    }
                    if (order == 2) {
                        // the longer sibling parks: it still guards the donor's rows, and bound again it is byte for byte
                        // (the shorter one, decoded into a stream no mind is bound to, cannot be saved out: its rows would be copied from a storage that holds only some of them)
                        llama_persona * unbound = llama_persona_init(sib, 0x51C, 1);
                        ok = ok && unbound != nullptr && (llama_persona_move) llama_persona_save(sib, 0, unbound) == llama_persona_move::lent && seq_state(sib, 0) == shorter;
                        llama_persona_free(unbound);
                        ok = ok && llama_persona_save(sib, 1, away) == 0;
                        ok = ok && (llama_persona_move) llama_persona_checkpoint_rewind(sib, donor, who.persona, who.epoch, &low) == llama_persona_move::lent;
                        ok = ok && llama_persona_bind(sib, 1, away) == 0 && seq_state(sib, 1) == longer && attn->persona_borrowed_pages(1) == long_pages;
                        ok = ok && llama_persona_save(sib, 1, away) == 0;
                        const llama_persona_move parked_wrote = (llama_persona_move) llama_persona_write_file(away, "test-walk-exact.borrower.kv", 1); // a parked borrower is no record
                        if (parked_wrote != llama_persona_move::lent) { fprintf(stderr, "FAILED: a parked borrower was written: %s\n", llama_persona_move_name(parked_wrote)); ok = false; }
                        llama_memory_clear(mem, true);
                        ok = ok && attn->persona_borrowed_pages(0) == 0;
                        // the streams are used again from cell 0: the donor's rows, then others into the stream that borrowed
                        decode_span(sib, donor, tokens.data(), 0, head_end);
                        const std::vector<uint8_t> again = seq_state(sib, donor);
                        decode_span(sib, 0, tokens.data() + 100, 0, 100);
                        ok = ok && seq_state(sib, donor) == again;
                        // the parked one's rows are gone: it is refused by name wherever it would be read on its own (a
                        // record written before any file is made, a record read into it, a save into it) and bound again
                        const std::string record = "test-walk-exact." + std::to_string(ggml_time_us()) + ".revoked.kv";
                        const llama_persona_move wrote = (llama_persona_move) llama_persona_write_file(away, record.c_str(), 1);
                        std::FILE * made = std::fopen(record.c_str(), "rb");
                        ok = ok && wrote == llama_persona_move::lent && made == nullptr;
                        if (made != nullptr) { std::fclose(made); std::remove(record.c_str()); }
                        const llama_persona_move read = (llama_persona_move) llama_persona_read_file(away, record.c_str(), 1);
                        const llama_persona_move saved = (llama_persona_move) llama_persona_save(sib, 0, away);
                        const llama_persona_move back = (llama_persona_move) llama_persona_bind(sib, 1, away);
                        ok = ok && read == llama_persona_move::lent && saved == llama_persona_move::lent && back == llama_persona_move::lent;
                        llama_persona_free(away);
                        printf("  shared head, siblings (%s): %u and %u pages of %u rows read in place; %s\n", said, short_pages, long_pages, rows,
                                ok ? "the cleared borrower writes its own pages, the parked one is refused by name" : "FAILED");
                        if (!ok) {
                            fprintf(stderr, "FAILED: a clear under borrowed pages (written: %s, read: %s, saved into: %s, bound again: %s)\n",
                                    llama_persona_move_name(wrote), llama_persona_move_name(read), llama_persona_move_name(saved), llama_persona_move_name(back));
                            ++failures;
                        }
                        llama_free(sib);
                        continue;
                    }
                    if (shorter_first) {
                        // the shorter sibling is cancelled: the donor's cut inside the longer borrow is still refused
                        ok = ok && llama_memory_seq_rm(mem, 0, -1, -1);
                        ok = ok && (llama_persona_move) llama_persona_checkpoint_rewind(sib, donor, who.persona, who.epoch, &low) == llama_persona_move::lent;
                        ok = ok && seq_state(sib, donor) == parent && seq_state(sib, 1) == longer;
                        // the longer one decodes on above its head, on pages of its own, and the donor is as she was
                        decode_span(sib, 1, neighbour + 80, head_end, 8);
                        ok = ok && seq_state(sib, donor) == parent;
                        ok = ok && llama_memory_seq_rm(mem, 1, -1, -1);
                    } else {
                        // the longer sibling is cancelled: the donor's cut above the shorter borrow is hers again, and
                        // what she decodes over the rows the longer one read leaves the shorter sibling byte for byte
                        ok = ok && llama_memory_seq_rm(mem, 1, -1, -1);
                        ok = ok && (llama_persona_move) llama_persona_checkpoint_rewind(sib, donor, who.persona, who.epoch, &low) == llama_persona_move::done;
                        decode_span(sib, donor, neighbour + 40, early_end, 40);
                        ok = ok && seq_state(sib, 0) == shorter;
                        ok = ok && !llama_memory_seq_rm(mem, donor, -1, -1); // still lent below
                        ok = ok && llama_memory_seq_rm(mem, 0, -1, -1);
                    }
                    // every borrower gone: she is whole, lets go, and the streams are taken again
                    ok = ok && attn->persona_borrowed_pages(0) == 0 && attn->persona_borrowed_pages(1) == 0;
                    ok = ok && llama_memory_seq_rm(mem, donor, -1, -1);
                    printf("  shared head, siblings (%s): %u and %u pages of %u rows read in place; %s\n",
                            said, short_pages, long_pages, rows, ok ? "every refusal by name, nobody changed" : "FAILED");
                    if (!ok) {
                        fprintf(stderr, "FAILED: siblings reading one donor's pages (%s)\n", said);
                        ++failures;
                    }
                    llama_free(sib);
                }
            }
            // her own cells are let go first, so the donor's head takes the low cells she held and her reply lands
            // above them: a sequence's state is written in cell order, and the control's is position order
            const std::vector<uint8_t> prefilled = seq_state(ctx, 0);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
            decode_span(ctx, donor, tokens.data(), 0, early_end);
            GGML_ASSERT(ctx->persona_checkpoint(donor, early.blocks, who) == llama_persona_move::done);
            decode_span(ctx, donor, tokens.data() + early_end, early_end, head_end - early_end);
            if (head_kept) {
                GGML_ASSERT((llama_persona_move) llama_persona_checkpoint_take_into(ctx, donor, who.persona, who.epoch, &head, head_rows, head_rows_len, &head_rows_written) == llama_persona_move::done);
            } else {
                GGML_ASSERT(ctx->persona_checkpoint(donor, head.blocks, who) == llama_persona_move::done);
            }
            decode_span(ctx, donor, neighbour, head_end, 32);
            if (head_kept) {
                // What this catches: a kept point shared by the ordinary share (its rows are not in it), a point that
                // holds its own rows shared from outside bytes, and short bytes: each layout_mismatch, nothing taken.
                const llama_persona_move plain = (llama_persona_move) llama_persona_share(ctx, donor, 0, &head);
                const llama_persona_move own   = (llama_persona_move) llama_persona_share_from(ctx, donor, 0, &early, head_rows, head_rows_written);
                const llama_persona_move brief = head_rows_written > 0 ? (llama_persona_move) llama_persona_share_from(ctx, donor, 0, &head, head_rows, head_rows_written - 64) : llama_persona_move::layout_mismatch;
                const bool empty = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) < 0;
                const bool named = (head_rows_written == 0 || plain == llama_persona_move::layout_mismatch) && own == llama_persona_move::layout_mismatch && brief == llama_persona_move::layout_mismatch;
                printf("  shared head: a kept point (%zu bytes of rows outside it) %s\n", head_rows_written, named && empty ? "is refused the ordinary share, short bytes and a point with rows of its own, each by name" : "FAILED");
                if (!named || !empty) {
                    fprintf(stderr, "FAILED: a kept head (ordinary share: %s, own rows: %s, short: %s)\n", llama_persona_move_name(plain), llama_persona_move_name(own), llama_persona_move_name(brief));
                    return 1;
                }
            }
            if (donor_rewound) {
                GGML_ASSERT((llama_persona_move) (head_kept ? llama_persona_checkpoint_rewind_from(ctx, donor, who.persona, who.epoch, &head, head_rows, head_rows_written)
                                                              : llama_persona_checkpoint_rewind(ctx, donor, who.persona, who.epoch, &head)) == llama_persona_move::done);
            }
            // What this catches (Codex on bc2f58ec8d): a row copy the device refuses part way through a head between
            // streams leaving one cache of hers published (her indexer, or some layers) so the retry is refused as
            // "holds state". WALK_LIVE_SHARED_REFUSE: every copy of the share is refused in turn; each time the share
            // answers copy_refused and her sequence holds nothing in any cache, and the share then succeeds on the same
            // sequence.
            if (getenv("WALK_LIVE_SHARED_REFUSE")) {
                GGML_ASSERT(streams && !pool && "copies move a head only between streams");
                int refused = 0;
                for (int nth = 1;; ++nth) {
                    llama_kv_cache::persona_share_refuse_copy(nth);
                    const llama_persona_move got = (llama_persona_move) share_head(0);
                    llama_kv_cache::persona_share_refuse_copy(0);
                    if (got == llama_persona_move::done) {
                        GGML_ASSERT(refused > 0 && "no copy was reached: the fault never fired");
                        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1)); // the share below takes it again
                        break;
                    }
                    GGML_ASSERT(got == llama_persona_move::copy_refused);
                    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) < 0 && "a refused share left her holding rows");
                    ++refused;
                }
                printf("  shared head: %d copies refused in turn, each leaving her sequence empty, then taken\n", refused);
            }
            const int32_t took_head = share_head(0);
            if ((llama_persona_move) took_head != llama_persona_move::done) {
                fprintf(stderr, "FAILED: the lesson's sequence was refused the donor's head: status %d\n", (int) took_head);
                return 1;
            }
            // What this catches (the fork verb, pages by reference): a head past whole pages copied all the same; a donor
            // cut that reaches rows the lesson reads in place going through (the lesson then reads what the donor decodes
            // over them); a donor let go whole while lent. Each is refused by name and changes nothing.
            auto * attention = [&]() -> llama_kv_cache * {
                auto * memory = llama_get_memory(ctx);
                if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory)) { return hybrid->get_mem_attn(); }
                return dynamic_cast<llama_kv_cache *>(memory);
            }();
            const uint32_t page_rows = getenv("WALK_LIVE_SHARED_PAGE_ROWS") ? (uint32_t) atoi(getenv("WALK_LIVE_SHARED_PAGE_ROWS")) : 0;
            const uint32_t borrowed = attention != nullptr && streams && !pool ? attention->persona_borrowed_pages(0) : 0;
            if (page_rows > 0 && streams && !pool && attention != nullptr && attention->persona_page_rows() == page_rows) {
                printf("  shared head: %u pages of %u rows read where the donor holds them, %d rows copied\n", borrowed, page_rows, (int) head_end - (int) (borrowed * page_rows));
                if (borrowed != (uint32_t) head_end / page_rows) {
                    fprintf(stderr, "FAILED: a head at %d borrowed %u pages of %u rows\n", (int) head_end, borrowed, page_rows);
                    ++failures;
                }
            }
            if (donor_cut && borrowed > 0) {
                const llama_persona_move cut = (llama_persona_move) llama_persona_checkpoint_rewind(ctx, donor, who.persona, who.epoch, &early);
                const bool let_go = llama_memory_seq_rm(llama_get_memory(ctx), donor, -1, -1);
                if (cut != llama_persona_move::lent || let_go) {
                    fprintf(stderr, "FAILED: a donor whose pages are read cut below them: rewind %s, let go %d\n", llama_persona_move_name(cut), (int) let_go);
                    ++failures;
                }
                printf("  shared head: the donor's cut below the lent pages and her letting go were both refused by name\n");
            } else if (donor_cut) {
                GGML_ASSERT((llama_persona_move) llama_persona_checkpoint_rewind(ctx, donor, who.persona, who.epoch, &early) == llama_persona_move::done);
                decode_span(ctx, donor, neighbour + 40, early_end, 40);
            }
            // the donor lets go before the lesson decodes a row of its own (and so her replayed rows and her reply take
            // the cells the donor frees in position order: state is compared in cell order)
            if (donor_first && borrowed > 0) {
                // her pages are read in place: she cannot let go before the lesson does, by name, and the case goes on as
                // the one where the lesson lets go first
                GGML_ASSERT(!llama_memory_seq_rm(llama_get_memory(ctx), donor, -1, -1));
                printf("  shared head: the donor's letting go first was refused, her pages being read in place\n");
                donor_first = false;
            } else if (donor_first) {
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), donor, -1, -1));
            }
            if (replay > 0) {
                decode_span(ctx, 0, tokens.data() + head_end, head_end, replay);
            }
            if (!donor_first) {
                donor_moved_on = seq_state(ctx, donor);
            }
            const std::vector<uint8_t> taken = seq_state(ctx, 0);
            const bool as_prefilled = taken == prefilled;
            if (!as_prefilled) {
                size_t first = 0, differing = 0;
                for (size_t i = 0; i < std::min(taken.size(), prefilled.size()); ++i) {
                    if (taken[i] != prefilled[i]) { if (differing++ == 0) { first = i; } }
                }
                fprintf(stderr, "  shared head: %zu and %zu state bytes, %zu differ, the first at %zu\n", taken.size(), prefilled.size(), differing, first);
            }
            printf("  shared head: the lesson's sequence holds %d tokens by reference and replayed %d, %s what prefilling them left; the donor %s\n",
                    (int) head_end, (int) replay, as_prefilled ? "byte-identical to" : "DIFFERENT from",
                    donor_cut && borrowed > 0 ? "was refused her cut below the lent pages" : donor_cut ? "rewound below the head and decoded 40 others" : donor_rewound ? "stands at the head, her regroup pending" : "is 32 past");
            if (!as_prefilled) {
                fprintf(stderr, "FAILED: a shared head is not the context the lesson would have prefilled\n");
                ++failures;
            }
        }
        // WALK_LIVE_NO_RESULT: the reply asks for no loss sums, as a caller that reads none does (Cormac on sage #225:
        // a null result crashed the kept walk's size)
        ggml_opt_result_t tile_result = !getenv("WALK_LIVE_NO_RESULT") && (getenv("WALK_LIVE_TILES") || getenv("WALK_LIVE_WINDOWS") || getenv("WALK_LIVE_LOSS")) ? ggml_opt_result_init() : nullptr; // diagnostic: the learned loss
        GGML_ASSERT(llama_opt_learn_begin(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, tokens.data() + r0, WINDOW - r0, tile_result));
        // What this catches (Codex on the join): tiles that lose the gradient a later token carries into the
        // earlier ones, a walk that disturbs her neighbour between its steps, or a restore that is not her served
        // self. The reply learns through the exact walk in tiles of WINDOW / 8, one per step, and every assertion
        // below holds: the step is the walk's exact step, her cache a stable decode, the neighbour untouched.
        // the walk's layout contract, both ways: refused up front on a shared cache (the reply still learns, by its
        // ordinary path), accepted on the Core's layout, a stream per mind
        // WALK_LIVE_HOST_BUDGET=bytes: a host budget that forces a checkpoint stride above 1, so the reverse replays
        // from a stride checkpoint to each tile (Codex: that replay must still be one tile per unit)
        if (getenv("WALK_LIVE_HOST_BUDGET")) { llama_opt_set_walk_host_budget(ctx, (size_t) atoll(getenv("WALK_LIVE_HOST_BUDGET"))); }
        if (getenv("WALK_LIVE_TILES")) {
            const bool tiled = llama_opt_learn_tile(ctx, getenv("WALK_LIVE_TILE_ROWS") ? (uint32_t) atoi(getenv("WALK_LIVE_TILE_ROWS")) : WINDOW / 8);
            // What this catches (Codex on sage #229, the 5090): a pool walks only where flash attention reads a row
            // list, forward and back, on every device of the context, and CUDA has no indexed backward. There the
            // contract is the refusal by that name and nothing else: the capability is asked first, so no other
            // failure passes for it, and the pool is reported unsupported (exit 77), never passed. The stream layout
            // has its own run (WALK_LIVE_STREAMS_ONLY).
            if (pool && !llm_graph_pool_walks(ctx->get_cparams())) {
                const char * why = llama_opt_failure(ctx);
                if (tiled || why == nullptr || strstr(why, "no flash attention through row lists") == nullptr) {
                    fprintf(stderr, "FAILED: a pool with no row-list attention %s tiles: %s\n", tiled ? "accepted" : "refused", why ? why : "(no reason)");
                    return 1;
                }
                printf("    UNSUPPORTED on this backend, pool not run: %s\n", why);
                fflush(stdout);
                std::exit(77);
            }
            GGML_ASSERT(tiled == streams);
        }
        // What this catches (MIND-PARTS 8c, "the lesson plans its windows by logic"): uneven windows ending where the
        // lesson's structure ends lose the exact step. WALK_LIVE_WINDOWS="e1,e2,...": reply rows, ascending, where each
        // window ends (the last = the reply's rows); the step, her cache and the neighbour must match as for tiles.
        std::vector<uint32_t> ends; // the lesson's own windows, told again when a stopped walk begins again
        if (const char * env = getenv("WALK_LIVE_WINDOWS")) {
            for (const char * p = env; *p; ) {
                ends.push_back((uint32_t) strtoul(p, const_cast<char **>(&p), 10));
                if (*p == ',') { ++p; }
            }
            const bool windowed = llama_opt_learn_windows(ctx, ends.data(), (uint32_t) ends.size());
            if (windowed != streams) {
                fprintf(stderr, "FAILED: windows %s: %s\n", windowed ? "accepted" : "refused", llama_opt_failure(ctx));
            }
            GGML_ASSERT(windowed == streams);
        }
        // Diagnostic: change only scheduling boundaries, not the served graph/window
        // or the independent whole-reply gradient oracle. No production chunk policy.
        if (getenv("WALK_LIVE_SMALL_CHUNKS")) {
            ctx->opt_reply->chunk_tokens = WINDOW / 8;
        }
        if (getenv("WALK_LIVE_GRAPH_CONTINUATION")) {
            ctx->opt_reply->graph_nodes = 1;
        }
        // A checkpoint may not publish an optimizer/cursor pair from half a live reply.
        FILE * partial_state = tmpfile();
        GGML_ASSERT(partial_state != nullptr);
        GGML_ASSERT(!llama_opt_state_write(ctx, partial_state, "active-live-reply"));
        fclose(partial_state);
        llama_opt_learn_status progress;
        size_t snaps_most = 0, walk_most = 0; // the walk's checkpoints, and its host bytes with its gradient
        uint32_t tiled_units = 0, tiled_decoded = 0, tiled_most = 0; // every tiled step's work, for the receipt
        int yielded = 0;
        int parks = 0;
        llama_persona * parked = nullptr; // her lesson's sequence between two units (WALK_LIVE_PARK)
        llama_seq_id parked_on = 0;       // the sequence she is bound to (WALK_LIVE_PARK_RESEAT moves her)
        llama_persona * beside_her = nullptr; // the neighbour as a mind, once she trades streams with it (WALK_LIVE_PARK_RESEAT)
        bool cancelled_away = false;      // WALK_LIVE_PARK_CANCEL: the walk was drained while she was saved out
        int stops = 0;                    // WALK_LIVE_STOP: how many times the walk was kept, cancelled and resumed
        uint32_t trained_tiles = 0, replayed_rows = 0, units_since_resume = 0;
        std::vector<uint8_t> kept_walk;
        int graph_neighbour_turns = 0;
        bool shifted_neighbour_pending = false;
        bool injected_graph_failure = false;
        // What this catches (the 5090, 2026-12-26 04:47Z): a checkpoint the machine has no memory for ends the process, and
        // every mind on the node with it. The lesson ends by name, nothing is applied, she is as served, and the next learns.
        const bool no_host_memory = streams && getenv("WALK_LIVE_NO_HOST_MEMORY") != nullptr;
        const std::vector<float> untaught = no_host_memory ? adapter_params(adapter) : std::vector<float>();
        if (no_host_memory) {
            const size_t payload = llama_walk_acc::state_bytes(ctx->opt_reply->tiles->walk.recr);
            size_t request = 0;
            {
                std::vector<uint8_t> sample;
                observed_request = &request;
                sample.resize(payload);
                observed_request = nullptr;
                GGML_ASSERT(request >= payload && payload > 0);
            }
            fprintf(stderr, "checkpoint fault fixture: %zu bytes requested for %zu bytes of state\n", request, payload);
            refuse_bytes = request;
            refuse_after = atoi(getenv("WALK_LIVE_NO_HOST_MEMORY"));
        }
        std::vector<float> uncertain_weights;
        // WALK_LIVE_WIDEST="w1,w2,...". What this catches (the M5, 2026-12-26 23:38Z: every reverse tile of 128 rows held
        // the Core 25.9 s, for the length of a lesson): a unit that cannot be narrowed once its walk began, one that trains
        // more than it was told, or a tile trained in parts that loses what its later rows carry into its earlier ones (their
        // K/V gradient, their recurrent state's, or the update made before the tile's first rows). The n-th reverse unit
        // trains at most the n-th width, round and round; the step, her cache and the neighbour are held to the assertions of
        // the walk in whole tiles.
        std::vector<uint32_t> widths;
        if (const char * env = getenv("WALK_LIVE_WIDEST")) {
            for (const char * at = env; *at; ) {
                widths.push_back((uint32_t) strtoul(at, const_cast<char **>(&at), 10));
                if (*at == ',') { ++at; }
            }
            GGML_ASSERT(!widths.empty() && !llama_opt_learn_widest(ctx, 0));
        }
        uint32_t reversed = 0, reversed_rows = 0; // reverse units so far, and the rows they trained
        do {
            if (getenv("WALK_LIVE_SMALL_CHUNKS") && !llama_opt_learn_needs_gradient(ctx)) {
                ctx->opt_reply->chunk_tokens = WINDOW; // retain the control's restoration segmentation
            }
            // what this catches (Codex on c6d40d7917): a tile step that decodes more than its tile in one unit
            // (the context before a run, a reverse replay from a stride checkpoint, a run restored between runs),
            // holding the Core past the slack the tile was sized to. Each tiled step reports its own work
            // (llama_opt_learn_last_unit), and no step decodes more than one tile. Counted at the decode, since a
            // reverse pops her cache back to its checkpoint before it replays: the position she ends at hides a replay.
            const bool tiled = ctx->opt_reply != nullptr && ctx->opt_reply->tiles != nullptr;
            const uint32_t widest = widths.empty() ? 0 : widths[reversed % widths.size()];
            if (tiled && widest > 0) { GGML_ASSERT(llama_opt_learn_widest(ctx, widest)); }
            progress = llama_opt_learn_step(ctx);
            if (tiled) {
                const uint32_t trained = llama_opt_learn_last_unit(ctx).trained;
                reversed += trained > 0;
                reversed_rows += trained;
                if (widest > 0 && ctx->opt_reply && ctx->opt_reply->tiles && adapter_params(adapter) != before) {
                    fprintf(stderr, "FAILED: the adapter moved before the walk's last unit\n");
                    ++failures;
                }
                if (widest > 0 && trained > widest) {
                    fprintf(stderr, "FAILED: a reverse unit trained %u rows, told at most %u\n", trained, widest);
                    ++failures;
                }
            }
            // what this catches: a tile's step that returns with its decode only submitted. The wait then lands on whoever
            // is served next, a turn or her own bind, and the lesson's measured time reads low. The context counts tokens
            // as evaluated when they land, so a synchronize that finds none left to land moves no count.
            if (tiled) {
                const auto evaluated = [&] { const auto perf = llama_perf_context(ctx); return perf.n_p_eval + perf.n_eval; };
                const int32_t landed = evaluated();
                llama_synchronize(ctx);
                if (evaluated() != landed) {
                    fprintf(stderr, "FAILED: a tiled step returned with %d tokens submitted and not landed\n", evaluated() - landed);
                    ++failures;
                }
            }
            // what this catches (the 5090, 2026-12-26: one checkpoint a tile over 87,608 one-row tiles, until the process
            // ended): checkpoints that take more host memory than the walk said it would, or than it was given. Read from
            // the bytes held, after every unit.
            if (tiled && ctx->opt_reply && ctx->opt_reply->tiles) {
                const auto & walk = ctx->opt_reply->tiles->walk;
                size_t held = 0, count = 0;
                for (const auto & snap : ctx->opt_reply->tiles->snaps) { held += snap.capacity(); count += !snap.empty(); }
                const size_t gradient = llama_walk_acc::acc_bytes(ctx->get_model().hparams, walk.recr, walk.plan.longest_run());
                snaps_most = std::max(snaps_most, count);
                walk_most  = std::max(walk_most, gradient + held);
                const size_t given = getenv("WALK_LIVE_HOST_BUDGET") ? (size_t) atoll(getenv("WALK_LIVE_HOST_BUDGET")) : 0;
                if (held != count*llama_walk_acc::state_bytes(walk.recr)) {
                    fprintf(stderr, "FAILED: %zu checkpoints hold %zu bytes, each was priced at %zu\n", count, held, llama_walk_acc::state_bytes(walk.recr));
                    ++failures;
                }
                if (gradient + held > llama_opt_walk_host_bytes(ctx) || (given > 0 && gradient + held > given)) {
                    fprintf(stderr, "FAILED: the walk holds %zu bytes (%zu checkpoints), it said %zu and was given %zu\n",
                        gradient + held, count, llama_opt_walk_host_bytes(ctx), given);
                    ++failures;
                }
            }
            if (tiled && getenv("WALK_LIVE_TILE_ROWS")) {
                const llama_opt_learn_unit unit = llama_opt_learn_last_unit(ctx);
                ++tiled_units;
                tiled_decoded += unit.decoded;
                tiled_most = std::max(tiled_most, unit.decoded);
                if (unit.decoded > (uint32_t) atoi(getenv("WALK_LIVE_TILE_ROWS"))) {
                    fprintf(stderr, "FAILED: one tiled unit decoded %u rows, past its tile of %s\n", unit.decoded, getenv("WALK_LIVE_TILE_ROWS"));
                    ++failures;
                }
            }
            // WALK_LIVE_PARK. What this catches: a walk that must hold the Core from its first tile to its update. On
            // a Core of one cell another mind's step needs her sequence out, so between two units her lesson is parked
            // (saved to her blocks, her stream left empty), another mind decodes in the stream she left and leaves it,
            // and she is bound back before her next unit. The step, her cache and the neighbour are held to the same
            // assertions as the walk that never left (the M5, 2026-12-25: one walk held the Core 241.7 s and three
            // turns waited 216-285 s behind it).
            if (progress == LLAMA_OPT_LEARN_MORE && tiled && getenv("WALK_LIVE_PARK")) {
                if (parked == nullptr) { parked = llama_persona_init(ctx, 0xA11CE, 1); }
                GGML_ASSERT(parked != nullptr);
                // WALK_LIVE_PARK_RESEAT. What this catches (the M5, 2026-12-25 19:22Z: a lesson's stream bound back with
                // rebind=OtherSequence, its reply still naming the first; "inconsistent sequence positions", the seat
                // quarantined): a reply that cannot follow its mind. She returns on the other sequence each time, and
                // the mind that took the one she left stays there until she needs it again.
                const llama_seq_id from = parked_on;
                if (getenv("WALK_LIVE_PARK_RESEAT")) { parked_on = 1 - parked_on; }
                const int32_t out = llama_persona_save(ctx, from, parked);
                if (out != 0) { fprintf(stderr, "FAILED: her lesson could not be parked between tiles: %s\n", llama_persona_status_name(out)); }
                GGML_ASSERT(out == 0);
                GGML_ASSERT(llama_opt_learn_step(ctx) == LLAMA_OPT_LEARN_AWAY && ctx->opt_reply && "a step while she is away says so and the reply stays open");
                // WALK_LIVE_PARK_CANCEL. What this catches (Cormac on 5f29b54f4): a walk cancelled while its mind is
                // saved out (a Release, a stop, a shrink) whose reply never ends, so every later lesson on the context
                // is refused. The drain ends it there, nothing applied; she never returns; a second lesson learns.
                if (getenv("WALK_LIVE_PARK_CANCEL")) {
                    const std::vector<float> before_cancel = adapter_params(adapter);
                    GGML_ASSERT(llama_opt_learn_open(ctx) && "the reply is open while she is away");
                    GGML_ASSERT(llama_opt_learn_drain(ctx) && !llama_opt_learn_open(ctx) && "a drain while she is away ends the reply, and says so");
                    GGML_ASSERT(adapter_params(adapter) == before_cancel && "a cancelled walk applied nothing");
                    cancelled_away = true;
                    break;
                }
                decode_span(ctx, from, neighbour, 0, 24); // another mind's step in the stream she left
                if (parked_on != from) {
                    // they trade streams, each moved as a mind is: the neighbour's save and bind pass the same hooks
                    // with another identity, and must not claim her reply
                    if (beside_her == nullptr) { beside_her = llama_persona_init(ctx, 0xB0B, 1); }
                    GGML_ASSERT(beside_her != nullptr && llama_persona_save(ctx, parked_on, beside_her) == 0);
                    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), from, -1, -1));
                    GGML_ASSERT(llama_persona_bind(ctx, from, beside_her) == 0);
                    llama_persona_settle(beside_her);
                    GGML_ASSERT(ctx->opt_reply && ctx->opt_reply->away.gone && "another mind's bind does not claim her reply");
                }
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), parked_on, -1, -1));
                const int32_t back = llama_persona_bind(ctx, parked_on, parked);
                if (back != 0) { fprintf(stderr, "FAILED: her lesson could not return between tiles: %s\n", llama_persona_status_name(back)); }
                GGML_ASSERT(back == 0);
                llama_persona_settle(parked);
                genes_follow(ctx, from, parked_on);
                ++parks;
            }
            // WALK_LIVE_STOP=K. What this catches (the M5, 2026-12-25: one lesson retold from zero after each of seven
            // restarts, 2,130 of its 4,178 rows trained at the stop that ended it): a walk a stop throws away. After
            // its K-th trained tile the walk's gradient is kept, the reply is cancelled as a stop cancels it (drained,
            // her sequence restored, nothing applied, no gradient left in the optimizer), and the same reply is begun
            // again and resumed from the kept bytes: the step, her cache and the neighbour are held to the assertions
            // of the walk that was never stopped, and the adapter's digest printed below is that walk's to the bit.
            // WALK_LIVE_STOP_TWICE (Codex): a second stop lands while the resumed walk is still replaying its forward,
            // before any tile past the frontier: what was kept still stands, and it resumes from the same bytes again.
            // A resume under another tile is refused (Cormac), and the walk it was refused for is cancelled clean.
            if (progress == LLAMA_OPT_LEARN_MORE && tiled && getenv("WALK_LIVE_STOP")) {
                const llama_opt_learn_unit unit = llama_opt_learn_last_unit(ctx);
                trained_tiles += unit.trained > 0;
                if (stops > 0) {
                    ++units_since_resume;
                    if (unit.trained == 0 && llama_opt_learn_keepable(ctx, nullptr) == LLAMA_OPT_LEARN_KEEP_STANDS) { replayed_rows += unit.decoded; }
                }
                const bool first = stops == 0 && trained_tiles == (uint32_t) atoi(getenv("WALK_LIVE_STOP"));
                const bool again = stops == 1 && getenv("WALK_LIVE_STOP_TWICE") && units_since_resume == 1;
                if (first || again) {
                    size_t bytes = 0;
                    const llama_opt_learn_keeps keepable = llama_opt_learn_keepable(ctx, &bytes);
                    if (first) {
                        GGML_ASSERT(keepable == LLAMA_OPT_LEARN_KEEP_NEW && bytes > 0 && "a walk with a trained tile has something to keep");
                        kept_walk.resize(bytes);
                        const bool kept = llama_opt_learn_keep(ctx, kept_walk.data(), bytes);
                        if (!kept) { fprintf(stderr, "FAILED: the walk was not kept: %s\n", llama_opt_failure(ctx)); }
                        GGML_ASSERT(kept);
                    } else {
                        GGML_ASSERT(keepable == LLAMA_OPT_LEARN_KEEP_STANDS && "a resumed walk that trained no tile yet leaves the kept walk standing");
                    }
                    const uint32_t tile_rows = getenv("WALK_LIVE_TILE_ROWS") ? (uint32_t) atoi(getenv("WALK_LIVE_TILE_ROWS")) : WINDOW / 8;
                    const auto cancel = [&] {
                        const std::vector<float> before_cancel = adapter_params(adapter);
                        GGML_ASSERT(llama_opt_learn_drain(ctx));
                        while (llama_opt_learn_open(ctx)) { llama_opt_learn_step(ctx); }
                        GGML_ASSERT(adapter_params(adapter) == before_cancel && "a stopped walk applied nothing");
                        // (a gradient the cancel left in the optimizer would be counted twice by the resumed walk: the
                        // digest below would not be the unstopped walk's)
                        GGML_ASSERT(llama_opt_learn_keepable(ctx, nullptr) == LLAMA_OPT_LEARN_KEEP_NOTHING && "a cancelled walk has nothing open to keep");
                        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
                        GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
                        if (tile_result) { ggml_opt_result_reset(tile_result); }
                    };
                    const auto begin = [&](uint32_t rows) {
                        const bool begun = llama_opt_learn_begin(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, tokens.data() + r0, WINDOW - r0, tile_result);
                        if (!begun) { fprintf(stderr, "FAILED: the stopped reply did not begin again: %s\n", llama_opt_failure(ctx)); }
                        // the plan the kept walk was made under: her windows when the lesson planned them, else the tile
                        const bool planned = rows == tile_rows && !ends.empty()
                            ? llama_opt_learn_windows(ctx, ends.data(), (uint32_t) ends.size())
                            : llama_opt_learn_tile(ctx, rows);
                        GGML_ASSERT(begun && planned);
                    };
                    cancel();
                    if (first) {
                        begin(tile_rows / 2);
                        GGML_ASSERT(!llama_opt_learn_resume(ctx, kept_walk.data(), kept_walk.size()) && "a walk kept at one tile does not resume at another");
                        GGML_ASSERT(std::string(llama_opt_failure(ctx)).find("another reply, tile plan") != std::string::npos);
                        cancel();
                    }
                    begin(tile_rows);
                    const bool resumed = llama_opt_learn_resume(ctx, kept_walk.data(), kept_walk.size());
                    if (!resumed) { fprintf(stderr, "FAILED: the kept walk did not resume: %s\n", llama_opt_failure(ctx)); }
                    GGML_ASSERT(resumed);
                    GGML_ASSERT(llama_opt_learn_keepable(ctx, nullptr) == LLAMA_OPT_LEARN_KEEP_STANDS);
                    ++stops;
                    units_since_resume = 0;
                    continue;
                }
            }
            if (progress == LLAMA_OPT_LEARN_MORE) {
                if (getenv("WALK_LIVE_BRACKET_NEIGHBOURS") && yielded == 0) {
                    auto paired = llama_opt_batch_init(2);
                    paired.n_tokens = 2;
                    for (int i = 0; i < 2; ++i) {
                        paired.token[i] = neighbour[200]; paired.pos[i] = 200;
                        paired.n_seq_id[i] = 1; paired.seq_id[i][0] = i + 1; paired.logits[i] = true;
                    }
                    const auto held0 = seq_state(ctx, 0);
                    GGML_ASSERT(walk_decode(ctx, paired) == 0);
                    llama_opt_batch_free(paired);
                    GGML_ASSERT(ctx->opt_reply->graph_meta);
                    GGML_ASSERT(seq_state(ctx, 0) == held0);
                }
                if (getenv("WALK_LIVE_GRAPH_FAILURE") && !injected_graph_failure && !ctx->opt_reply->graph_preparing) {
                    GGML_ASSERT(ctx->opt_reply->graph_meta);
                    // Model a parameter write before failure; recovery must preserve and quarantine it, not invent rollback.
                    auto * changed = adapter->ab_map.begin()->second.a;
                    float value;
                    ggml_backend_tensor_get(changed, &value, 0, sizeof(value));
                    value += 0.125f;
                    ggml_backend_tensor_set(changed, &value, 0, sizeof(value));
                    uncertain_weights = adapter_params(adapter);
                    ctx->opt_reply->graph_nodes = -1; // fail the next continuation with live graph custody
                    injected_graph_failure = true;
                }
                if (getenv("WALK_LIVE_GRAPH_DRAIN") && yielded == 1) {
                    GGML_ASSERT(ctx->opt_reply->graph_meta);
                    GGML_ASSERT(llama_opt_learn_drain(ctx));
                    GGML_ASSERT(ctx->opt_reply->drain_graph);
                }
                if (!getenv("WALK_LIVE_NO_NEIGHBOUR") && !shifted_neighbour_pending && (!getenv("WALK_LIVE_GRAPH_CONTINUATION") || (getenv("WALK_LIVE_GRAPH_NEIGHBOUR") && yielded % 128 == 0))) {
                    // the neighbour serves on whichever sequence she is not on (Cormac on 5f29b54f4: written into
                    // sequence 1 while she was bound to it, it overwrote her lesson)
                    const llama_seq_id beside = 1 - parked_on;
                    // a sequence's state names its sequence, once in its header and once per cell: on sequence 0 the
                    // neighbour's turn is the control's with exactly those bytes naming 0, and no other byte
                    auto turn_as_wanted = [&](const std::vector<uint8_t> & got) {
                        if (beside == 1) { return got == want_neighbour_turn; }
                        size_t named = 0;
                        for (size_t b = 0; b < got.size() && got.size() == want_neighbour_turn.size(); ++b) {
                            if (got[b] == want_neighbour_turn[b]) { continue; }
                            if (got[b] != 0 || want_neighbour_turn[b] != 1) { return false; }
                            ++named;
                        }
                        return got.size() == want_neighbour_turn.size() && named >= 202; // 201 cells and a header, per memory
                    };
                    GGML_ASSERT(llama_state_seq_set_data(ctx, neighbour_before.data(), neighbour_before.size(), beside) == neighbour_before.size());
                    if (getenv("WALK_LIVE_GRAPH_SHIFT") && graph_neighbour_turns == 0 && llama_memory_can_shift(llama_get_memory(ctx))) {
                        // A queued K shift must not be consumed or silently skipped beside a retained graph.
                        llama_memory_seq_add(llama_get_memory(ctx), 1, 0, -1, 1);
                        auto shifted = llama_opt_batch_init(1);
                        shifted.n_tokens = 1;
                        shifted.token[0] = neighbour[200]; shifted.pos[0] = 201;
                        shifted.n_seq_id[0] = 1; shifted.seq_id[0][0] = 1; shifted.logits[0] = true;
                        GGML_ASSERT(walk_decode(ctx, shifted) != 0);
                        GGML_ASSERT(walk_decode(ctx, shifted) != 0);
                        llama_opt_batch_free(shifted);
                        shifted_neighbour_pending = true;
                        ++yielded;
                        continue; // keep the actual queued shift until the training graph completes
                    }
                    if (getenv("WALK_LIVE_GRAPH_NEIGHBOUR") && graph_neighbour_turns == 0) {
                        const auto held = llama_get_memory_breakdown(ctx);
                        auto denied = llama_opt_batch_init(1);
                        denied.n_tokens = 1;
                        denied.token[0] = neighbour[200]; denied.pos[0] = 200;
                        denied.n_seq_id[0] = 1; denied.seq_id[0][0] = 1; denied.logits[0] = true;
                        current_admission.allow_workspace = false;
                        GGML_ASSERT(walk_decode(ctx, denied) != 0);
                        current_admission.allow_workspace = true;
                        llama_opt_batch_free(denied);
                        const auto after_refusal = llama_get_memory_breakdown(ctx);
                        for (const auto & row : held) {
                            GGML_ASSERT(after_refusal.at(row.first).compute == row.second.compute);
                        }
                        GGML_ASSERT(llama_state_seq_set_data(ctx, neighbour_before.data(), neighbour_before.size(), 1) == neighbour_before.size());
                    }
                    decode_span(ctx, beside, neighbour + 200, 200, 1);
                    ++graph_neighbour_turns;
                    if (getenv("WALK_LIVE_TILES") && !turn_as_wanted(seq_state(ctx, beside))) { const auto got_n = seq_state(ctx, beside); size_t diff = 0, first = SIZE_MAX; for (size_t b = 0; b < std::min(got_n.size(), want_neighbour_turn.size()); ++b) { if (got_n[b] != want_neighbour_turn[b]) { ++diff; first = std::min(first, b); } } fprintf(stderr, "DEBUG neighbour differs at yield %d: size %zu vs %zu, %zu bytes differ, first at %zu\n", yielded, got_n.size(), want_neighbour_turn.size(), diff, first); }
                    GGML_ASSERT(turn_as_wanted(seq_state(ctx, beside)));
                }
                ++yielded;
            }
        } while (progress == LLAMA_OPT_LEARN_MORE);
        if (tiled_units > 0) { printf("  tiled units: %u, %u rows decoded, at most %u in one\n", tiled_units, tiled_decoded, tiled_most); }
        if (tiled_units > 0) { printf("  the walk's host memory: %zu bytes at most with %zu checkpoints, said %zu\n", walk_most, snaps_most, llama_opt_walk_host_bytes(ctx)); }
        if (cancelled_away) {
            // she never returns: her blocks are freed, and the context learns its next lesson
            llama_persona_free(parked);
            if (beside_her != nullptr) { llama_persona_free(beside_her); }
            if (tile_result) { ggml_opt_result_free(tile_result); }
            const std::vector<float> before_next = adapter_params(adapter);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
            GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
            const bool begun = llama_opt_learn_begin(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, tokens.data() + r0, WINDOW - r0, nullptr);
            if (!begun) { fprintf(stderr, "FAILED: the next lesson after a walk cancelled away: %s\n", llama_opt_failure(ctx)); }
            GGML_ASSERT(begun);
            GGML_ASSERT(llama_opt_learn_tile(ctx, getenv("WALK_LIVE_TILE_ROWS") ? (uint32_t) atoi(getenv("WALK_LIVE_TILE_ROWS")) : WINDOW / 8));
            llama_opt_learn_status next = LLAMA_OPT_LEARN_MORE;
            while (next == LLAMA_OPT_LEARN_MORE) { next = llama_opt_learn_step(ctx); }
            GGML_ASSERT(next == LLAMA_OPT_LEARN_DONE);
            GGML_ASSERT(adapter_params(adapter) != before_next && "the next lesson learned");
            llama_free(ctx);
            llama_adapter_lora_free(adapter);
            printf("  cancelled while she was away: the reply ended, nothing applied; the next lesson on the context learned\n");
            continue;
        }
        if (parked_on != 0) { // the checks below read her on sequence 0: she moves home, as any mind does
            GGML_ASSERT(llama_persona_save(ctx, parked_on, parked) == 0);
            GGML_ASSERT(llama_persona_save(ctx, 0, beside_her) == 0);
            GGML_ASSERT(llama_persona_bind(ctx, 0, parked) == 0);
            llama_persona_settle(parked);
            GGML_ASSERT(llama_persona_bind(ctx, 1, beside_her) == 0);
            llama_persona_settle(beside_her);
            genes_follow(ctx, 1, 0);
            parked_on = 0;
        }
        if (getenv("WALK_LIVE_PARK")) {
            printf("  parked between units: %d times\n", parks);
            GGML_ASSERT(parks > 1 && "WALK_LIVE_PARK asks for a tiled walk (WALK_LIVE_TILES)");
        }
        if (tile_result) { double loss = 0, unc = 0; ggml_opt_result_loss(tile_result, &loss, &unc); printf("  DEBUG tiled walk: training loss %.9f\n", loss); ggml_opt_result_free(tile_result); }
        if (getenv("WALK_LIVE_STOP") && (tiled_units > 0 || stops > 0)) { // a layout that refuses the walk has none to stop
            printf("  stopped and resumed: %d times, %zu bytes kept, %u rows replayed before the frontier\n", stops, kept_walk.size(), replayed_rows);
            GGML_ASSERT(stops == (getenv("WALK_LIVE_STOP_TWICE") ? 2 : 1) && "WALK_LIVE_STOP asks for a tiled walk with that many trained tiles");
        }
        if (getenv("WALK_LIVE_STOP") || getenv("WALK_LIVE_DIGEST")) {
            // the adapter after the lesson, to the bit: the same line from a run that was never stopped is the proof
            const std::vector<float> learned = adapter_params(adapter);
            uint64_t digest = 14695981039346656037ull;
            double norm = 0;
            for (const float w : learned) {
                uint32_t bits; memcpy(&bits, &w, sizeof(bits));
                for (int b = 0; b < 4; ++b) { digest = (digest ^ ((bits >> (8*b)) & 0xff)) * 1099511628211ull; }
                norm += (double) w * w;
            }
            printf("  adapter after the lesson: digest %016llx, norm %.9f, %zu weights\n", (unsigned long long) digest, sqrt(norm), learned.size());
        }
        GGML_ASSERT(yielded >= 1);
        if (no_host_memory) {
            GGML_ASSERT(refuse_bytes == 0 && "the allocation was asked for and refused");
            GGML_ASSERT(progress == LLAMA_OPT_LEARN_FAILED && !ctx->opt_reply);
            GGML_ASSERT(std::string(llama_opt_failure(ctx)).find("no host memory for a recurrent checkpoint") != std::string::npos);
            GGML_ASSERT(adapter_params(adapter) == untaught && seq_state(ctx, 0) == want_her);
            GGML_ASSERT(llama_state_seq_set_data(ctx, neighbour_before.data(), neighbour_before.size(), 1) == neighbour_before.size());
            decode_span(ctx, 1, neighbour + 200, 200, 1);
            GGML_ASSERT(seq_state(ctx, 1) == want_neighbour_turn);
            GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
            GGML_ASSERT(llama_opt_learn(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, nullptr));
            GGML_ASSERT(adapter_params(adapter) != untaught);
            llama_free(ctx);
            llama_adapter_lora_free(adapter);
            printf("  no memory for a checkpoint: the lesson ended by name, nothing applied, her neighbour serves, the next lesson learns\n");
            continue;
        }
        if (injected_graph_failure) {
            GGML_ASSERT(progress == LLAMA_OPT_LEARN_FAILED && !ctx->opt_reply);
            GGML_ASSERT(adapter->restore_quarantined && adapter_params(adapter) == uncertain_weights);
            GGML_ASSERT(std::string(llama_opt_failure(ctx)).find("effects uncertain") != std::string::npos);
            GGML_ASSERT(seq_state(ctx, 0) == want_her);
            FILE * refused_checkpoint = tmpfile();
            GGML_ASSERT(refused_checkpoint && !llama_opt_state_write(ctx, refused_checkpoint, "failed-graph"));
            fclose(refused_checkpoint);
            GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) != 0);
            GGML_ASSERT(llama_set_adapters_lora(ctx, nullptr, 0, nullptr) == 0);
            GGML_ASSERT(llama_state_seq_set_data(ctx, neighbour_before.data(), neighbour_before.size(), 1) == neighbour_before.size());
            decode_span(ctx, 1, neighbour + 200, 200, 1);
            GGML_ASSERT(seq_state(ctx, 1) == want_neighbour_turn);
            GGML_ASSERT(ctx->opt_release(adapter));
            auto * replacement = llama_adapter_lora_init(model, init.c_str());
            GGML_ASSERT(replacement && wears(ctx, replacement));
            lopt.adapter = replacement;
            llama_opt_init(ctx, model, lopt);
            GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
            GGML_ASSERT(llama_opt_learn(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, nullptr));
            llama_free(ctx);
            llama_adapter_lora_free(replacement);
            llama_adapter_lora_free(adapter);
            printf("  failed continuation: quarantined, stable sequence restored, neighbour serves, optimizer released\n");
            continue;
        }
        if (getenv("WALK_LIVE_GRAPH_CONTINUATION")) {
            GGML_ASSERT(yielded > 100);
            if (shifted_neighbour_pending) {
                auto * shift_control = two_seq_ctx();
                decode_span(shift_control, 1, neighbour, 0, 200);
                llama_memory_seq_add(llama_get_memory(shift_control), 1, 0, -1, 1);
                decode_span(shift_control, 1, neighbour + 200, 201, 1);
                decode_span(ctx, 1, neighbour + 200, 201, 1);
                GGML_ASSERT(seq_state(ctx, 1) == seq_state(shift_control, 1));
                llama_free(shift_control);
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 1, 0, -1));
                GGML_ASSERT(llama_state_seq_set_data(ctx, neighbour_before.data(), neighbour_before.size(), 1) == neighbour_before.size());
                decode_span(ctx, 1, neighbour + 200, 200, 1);
                printf("  queued neighbour shift: deferred twice, applied after graph, control byte-exact\n");
            } else if (getenv("WALK_LIVE_GRAPH_NEIGHBOUR")) { GGML_ASSERT(graph_neighbour_turns > 1); }
            printf("  native graph continuation returns: %d; neighbour turns: %d\n", yielded, graph_neighbour_turns);
        }
        // Restore the fixture's original neighbour for its unchanged-custody assertions below.
        GGML_ASSERT(llama_state_seq_set_data(ctx, neighbour_before.data(), neighbour_before.size(), 1) == neighbour_before.size());
        const bool learned = progress == LLAMA_OPT_LEARN_DONE;
        // What this catches (the 5090, 2026-12-10 22:48Z: two seats refused their save after one learned step each): a
        // learned reply that can no longer be saved once a LATER tiled reply accumulated a gradient and was revoked.
        // Her state writes after the learned reply; a second tiled reply trains at least one tile, is drained, and
        // restores her; her weights are what they were and her state must write again.
        if (learned && streams && getenv("WALK_LIVE_TILES")) {
            const std::vector<uint8_t> her_learned = seq_state(ctx, 0);
            const std::vector<float> weights_learned = adapter_params(adapter);
            FILE * after_learned = tmpfile();
            GGML_ASSERT(after_learned && llama_opt_state_write(ctx, after_learned, "learned"));
            fclose(after_learned);
            GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
            // Revoke a separate fully labelled reply after one reverse row. Even when the
            // measured reply fits a single tile or has one label, this one must still have
            // a gradient pending. Draining after the last row cannot undo a committed step.
            GGML_ASSERT(llama_opt_learn_begin(ctx, 0, r0, tokens.data() + r0, tokens.data() + r0 + 1, WINDOW - r0, tokens.data() + r0, WINDOW - r0, nullptr));
            GGML_ASSERT(llama_opt_learn_tile(ctx, getenv("WALK_LIVE_TILE_ROWS") ? (uint32_t) atoi(getenv("WALK_LIVE_TILE_ROWS")) : WINDOW / 8));
            GGML_ASSERT(llama_opt_learn_widest(ctx, 1));
            uint32_t trained = 0;
            llama_opt_learn_status revoked = LLAMA_OPT_LEARN_MORE;
            while (revoked == LLAMA_OPT_LEARN_MORE && trained == 0) {
                revoked = llama_opt_learn_step(ctx);
                trained += llama_opt_learn_last_unit(ctx).trained;
            }
            GGML_ASSERT(revoked == LLAMA_OPT_LEARN_MORE && trained == 1); // a gradient is accumulated, the update not made
            GGML_ASSERT(llama_opt_learn_drain(ctx));
            do { revoked = llama_opt_learn_step(ctx); } while (revoked == LLAMA_OPT_LEARN_MORE);
            GGML_ASSERT(revoked == LLAMA_OPT_LEARN_DONE);
            const bool weights_kept = adapter_params(adapter) == weights_learned;
            FILE * after_revoke = tmpfile();
            GGML_ASSERT(after_revoke != nullptr);
            const bool savable = llama_opt_state_write(ctx, after_revoke, "learned");
            fclose(after_revoke);
            printf("  learned, then a tiled reply revoked after %u trained rows: her weights %s, her state %s\n", trained,
                    weights_kept ? "unchanged" : "CHANGED", savable ? "writes" : "REFUSED");
            if (!weights_kept || !savable) {
                fprintf(stderr, "FAILED: a revoked tiled reply changed her weights or left her learned step unsavable\n");
                ++failures;
            }
            // What this catches (Astra, 2026-12-10): a state written after the revoke that is not her learned state. It
            // is restored into a FRESH context, whose next tiled reply must take the step this context takes from
            // her learned state (the control), and this context is then put back to her learned generation.
            if (weights_kept && savable) {
                const uint32_t tile = getenv("WALK_LIVE_TILE_ROWS") ? (uint32_t) atoi(getenv("WALK_LIVE_TILE_ROWS")) : WINDOW / 8;
                const auto tiled_reply = [&](llama_context * c) {
                    GGML_ASSERT(llama_opt_learn_begin(c, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, tokens.data() + r0, WINDOW - r0, nullptr));
                    GGML_ASSERT(llama_opt_learn_tile(c, tile));
                    llama_opt_learn_status status;
                    do { status = llama_opt_learn_step(c); } while (status == LLAMA_OPT_LEARN_MORE);
                    return status == LLAMA_OPT_LEARN_DONE;
                };
                GGML_ASSERT(llama_set_adapters_lora(ctx, nullptr, 0, nullptr) == 0);
                const std::string kept = init + ".revoked";
                GGML_ASSERT(llama_adapter_lora_save(adapter, kept.c_str()) == 0);
                FILE * weights = fopen(kept.c_str(), "rb");
                FILE * optimizer = tmpfile();
                GGML_ASSERT(weights && optimizer && llama_opt_state_write(ctx, optimizer, "after-revoke"));
                GGML_ASSERT(wears(ctx, adapter));
                GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
                GGML_ASSERT(tiled_reply(ctx));
                const std::vector<float> control_next = adapter_params(adapter);
                GGML_ASSERT(control_next != weights_learned);

                llama_context * fresh = two_seq_ctx();
                GGML_ASSERT(wears(fresh, adapter));
                llama_opt_init(fresh, model, lopt);
                llama_batch retained = llama_opt_batch_init(WINDOW - r0);
                walk_batch_clear(retained);
                for (uint32_t i = 0; i < WINDOW - r0; ++i) {
                    walk_batch_add(retained, tokens[r0 + i], r0 + i, {0}, true);
                    retained.label[i] = labels[i];
                }
                GGML_ASSERT(llama_opt_prepare_restore(fresh, retained));
                llama_opt_batch_free(retained);
                GGML_ASSERT(llama_set_adapters_lora(fresh, nullptr, 0, nullptr) == 0);
                rewind(weights); rewind(optimizer);
                GGML_ASSERT(llama_opt_state_restore(fresh, adapter, weights, optimizer, "after-revoke"));
                GGML_ASSERT(adapter_params(adapter) == weights_learned);
                GGML_ASSERT(wears(fresh, adapter));
                decode_span(fresh, 0, tokens.data(), 0, r0);
                GGML_ASSERT(tiled_reply(fresh));
                const std::vector<float> fresh_next = adapter_params(adapter);
                std::vector<float> fresh_step(weights_learned.size()), control_step(weights_learned.size());
                for (size_t i = 0; i < weights_learned.size(); ++i) {
                    fresh_step[i]   = fresh_next[i] - weights_learned[i];
                    control_step[i] = control_next[i] - weights_learned[i];
                }
                if (!same_step(compare("restored after a revoke, fresh context, next step vs the learned control", fresh_step, control_step))) {
                    fprintf(stderr, "FAILED: the state written after a revoke is not her learned state\n");
                    ++failures;
                }
                GGML_ASSERT(llama_set_adapters_lora(fresh, nullptr, 0, nullptr) == 0);
                llama_free(fresh);
                // this context back to her learned generation, for the enclosing comparisons
                GGML_ASSERT(llama_set_adapters_lora(ctx, nullptr, 0, nullptr) == 0);
                rewind(weights); rewind(optimizer);
                GGML_ASSERT(llama_opt_state_restore(ctx, adapter, weights, optimizer, "after-revoke"));
                GGML_ASSERT(adapter_params(adapter) == weights_learned);
                GGML_ASSERT(wears(ctx, adapter));
                fclose(weights); fclose(optimizer);
                std::remove(kept.c_str());
            }
            GGML_ASSERT(llama_state_seq_set_data(ctx, her_learned.data(), her_learned.size(), 0) == her_learned.size());
        }
        if (getenv("WALK_LIVE_GRAPH_SEGMENTS")) {
            GGML_ASSERT(graph_segments > 0);
            printf("  synchronous graph-view segments observed: %zu (not serving yields)\n", graph_segments);
        }
        GGML_ASSERT(current_admission.statics > 0 && current_admission.workspace > 0);
        GGML_ASSERT(stale_admission.statics == 0 && stale_admission.workspace == 0);
        const std::vector<uint8_t> her_after = seq_state(ctx, 0);
        const std::vector<uint8_t> neighbour_after = seq_state(ctx, 1);
        if (getenv("WALK_LIVE_BRACKET_NEIGHBOURS")) {
            GGML_ASSERT(seq_state(ctx, 2) == want_second_neighbour);
        }
        if (learned && !streams) {
            // Generation restore must prepare both components before touching weights, preserve
            // their addresses, and keep uncertain shadow state out of serving and learning.
            GGML_ASSERT(llama_set_adapters_lora(ctx, nullptr, 0, nullptr) == 0);
            const auto saved = adapter_params(adapter);
            const auto old_a = adapter->ab_map.begin()->second.a;
            const std::string checkpoint = init + ".generation";
            // Exercise aLoRA metadata custody without changing this fixture's learning template.
            adapter->alora_invocation_tokens = {tokens[0], tokens[1]};
            GGML_ASSERT(llama_adapter_lora_save(adapter, checkpoint.c_str()) == 0);
            FILE * weights = fopen(checkpoint.c_str(), "rb");
            FILE * optimizer = tmpfile();
            GGML_ASSERT(weights && optimizer && llama_opt_state_write(ctx, optimizer, "fixture-generation"));
            adapter->alora_invocation_tokens.clear();
            GGML_ASSERT(wears(ctx, adapter));
            GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
            GGML_ASSERT(llama_opt_learn(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, nullptr));
            const auto uninterrupted_next = adapter_params(adapter);
            GGML_ASSERT(llama_set_adapters_lora(ctx, nullptr, 0, nullptr) == 0);
            adapter->alora_invocation_tokens = {tokens[0], tokens[1]};
            // Change every A/B value deterministically, not just metadata or one selected tensor.
            for (const auto & entry : adapter->ab_map) {
                for (ggml_tensor * tensor : {entry.second.a, entry.second.b}) {
                    std::vector<float> changed(ggml_nelements(tensor));
                    ggml_backend_tensor_get(tensor, changed.data(), 0, ggml_nbytes(tensor));
                    for (float & value : changed) { value = value * 0.5f + 0.125f; }
                    ggml_backend_tensor_set(tensor, changed.data(), 0, ggml_nbytes(tensor));
                }
            }
            const auto changed = adapter_params(adapter);
            GGML_ASSERT(changed != saved);
            rewind(optimizer);
            GGML_ASSERT(!llama_opt_state_restore(ctx, adapter, weights, optimizer, "wrong-generation"));
            GGML_ASSERT(adapter_params(adapter) == changed && !adapter->restore_quarantined);
            rewind(weights);
            auto * prepared = llama_adapter_lora_state_prepare(adapter, weights);
            GGML_ASSERT(prepared && adapter_params(adapter) == changed);
            GGML_ASSERT(llama_adapter_lora_state_apply(adapter, prepared));
            llama_adapter_lora_state_free(prepared);
            GGML_ASSERT(adapter->restore_quarantined);
            GGML_ASSERT(llama_adapter_lora_save(adapter, checkpoint.c_str()) != 0);
            GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) != 0);
            llama_batch quarantined_batch {}; // what llama_batch_get_one returned: one token, positions and sequence inferred
            quarantined_batch.n_tokens = 1;
            quarantined_batch.token = tokens.data();
            quarantined_batch.label = labels.data() + late; // a labelled row: the guard is on training decodes
            GGML_ASSERT(walk_decode(ctx, quarantined_batch) == -3);
            GGML_ASSERT(std::string(llama_opt_failure(ctx)).find("restore is uncertain") != std::string::npos);
            GGML_ASSERT(ctx->encode(quarantined_batch) == -3); // the context's own encode, as the deprecated llama_encode calls it
            GGML_ASSERT(std::string(llama_opt_failure(ctx)).find("restore is uncertain") != std::string::npos);
            float zero_scale = 0.0f;
            GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &zero_scale) == 0);
            rewind(weights); rewind(optimizer);
            GGML_ASSERT(!llama_opt_state_restore(ctx, adapter, weights, optimizer, "wrong-generation"));
            GGML_ASSERT(adapter->restore_quarantined && adapter_params(adapter) == saved);
            GGML_ASSERT(!llama_opt_learn(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, nullptr));
            rewind(weights); rewind(optimizer);
            GGML_ASSERT(llama_opt_state_restore(ctx, adapter, weights, optimizer, "fixture-generation"));
            GGML_ASSERT(!adapter->restore_quarantined && adapter_params(adapter) == saved);
            GGML_ASSERT(adapter->ab_map.begin()->second.a == old_a);
            adapter->alora_invocation_tokens.clear();
            GGML_ASSERT(wears(ctx, adapter));
            GGML_ASSERT(llama_state_seq_set_data(ctx, generation_prefix.data(), generation_prefix.size(), 0) == generation_prefix.size());
            llama_batch retained = llama_opt_batch_init(WINDOW - r0);
            walk_batch_clear(retained);
            for (uint32_t i = 0; i < WINDOW - r0; ++i) {
                walk_batch_add(retained, tokens[r0 + i], r0 + i, {0}, true);
                retained.label[i] = labels[i];
            }
            const auto used_seq = seq_state(ctx, 0);
            const auto used_neighbour = seq_state(ctx, 1);
            GGML_ASSERT(!llama_opt_prepare_restore(ctx, retained));
            GGML_ASSERT(adapter_params(adapter) == saved);
            GGML_ASSERT(seq_state(ctx, 0) == used_seq && seq_state(ctx, 1) == used_neighbour);
            GGML_ASSERT(llama_opt_learn(ctx, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, nullptr));
            const auto resumed_next = adapter_params(adapter);
            GGML_ASSERT(llama_set_adapters_lora(ctx, nullptr, 0, nullptr) == 0);
            GGML_ASSERT(resumed_next.size() == uninterrupted_next.size());
            std::vector<float> resumed_step(saved.size()), uninterrupted_step(saved.size());
            for (size_t i = 0; i < saved.size(); ++i) {
                resumed_step[i] = resumed_next[i] - saved[i];
                uninterrupted_step[i] = uninterrupted_next[i] - saved[i];
            }
            GGML_ASSERT(same_step(compare("restored generation next step", resumed_step, uninterrupted_step)));
            // Restore the original generation for the enclosing live-sequence step comparison.
            adapter->alora_invocation_tokens = {tokens[0], tokens[1]};
            rewind(weights); rewind(optimizer);
            GGML_ASSERT(llama_opt_state_restore(ctx, adapter, weights, optimizer, "fixture-generation"));
            GGML_ASSERT(adapter_params(adapter) == saved);
            adapter->alora_invocation_tokens.clear();
            rewind(weights); rewind(optimizer);
            GGML_ASSERT(!llama_opt_state_restore(ctx, adapter, weights, optimizer, "fixture-generation"));
            GGML_ASSERT(adapter_params(adapter) == saved && !adapter->restore_quarantined);
            // A genuinely fresh context must restore without a warmup update or cache insertion.
            llama_context * fresh = two_seq_ctx();
            GGML_ASSERT(wears(fresh, adapter));
            llama_opt_init(fresh, model, lopt);
            const auto fresh_seq = seq_state(fresh, 0);
            const auto fresh_neighbour = seq_state(fresh, 1);
            GGML_ASSERT(llama_opt_prepare_restore(fresh, retained));
            GGML_ASSERT(adapter_params(adapter) == saved);
            GGML_ASSERT(seq_state(fresh, 0) == fresh_seq && seq_state(fresh, 1) == fresh_neighbour);
            FILE * uninitialized = tmpfile();
            GGML_ASSERT(uninitialized && !llama_opt_state_write(fresh, uninitialized, "fixture-generation"));
            fclose(uninitialized);
            llama_opt_batch_free(retained);
            GGML_ASSERT(llama_set_adapters_lora(fresh, nullptr, 0, nullptr) == 0);
            adapter->alora_invocation_tokens = {tokens[0], tokens[1]};
            rewind(weights); rewind(optimizer);
            GGML_ASSERT(llama_opt_state_restore(fresh, adapter, weights, optimizer, "fixture-generation"));
            adapter->alora_invocation_tokens.clear();
            GGML_ASSERT(wears(fresh, adapter));
            decode_span(fresh, 0, tokens.data(), 0, r0);
            GGML_ASSERT(llama_opt_learn(fresh, 0, r0, tokens.data() + r0, labels.data(), WINDOW - r0, nullptr));
            const auto cold_next = adapter_params(adapter);
            for (size_t i = 0; i < saved.size(); ++i) { resumed_step[i] = cold_next[i] - saved[i]; }
            GGML_ASSERT(same_step(compare("fresh context restored next step without warmup", resumed_step, uninterrupted_step)));
            GGML_ASSERT(llama_set_adapters_lora(fresh, nullptr, 0, nullptr) == 0);
            adapter->alora_invocation_tokens = {tokens[0], tokens[1]};
            rewind(weights); rewind(optimizer);
            GGML_ASSERT(llama_opt_state_restore(fresh, adapter, weights, optimizer, "fixture-generation"));
            adapter->alora_invocation_tokens.clear();
            llama_free(fresh);
            fclose(weights); fclose(optimizer);
            std::remove(checkpoint.c_str());
            printf("  generation restore: prepare refusal unchanged, aLoRA exact, addresses stable, changed weights restored, next step equivalent, quarantine recovered\n");
        }
        if (beside_her != nullptr) { llama_persona_free(beside_her); }
        if (parked != nullptr) { llama_persona_free(parked); } // after every read of her sequence: her blocks are what the stream views
        if (shared != nullptr && !donor_first) {
            // the lesson lets go first: the donor is as she was through the whole walk and after it, and still decodes
            const bool through = seq_state(ctx, donor) == donor_moved_on;
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
            const bool after_release = seq_state(ctx, donor) == donor_moved_on;
            // a head the donor has cut below is no one's to take any more
            // (a donor whose cut was refused while lent cuts now, the lesson gone: the same answer by the same road)
            if (donor_cut && seq_state(ctx, donor) == donor_moved_on && llama_memory_seq_pos_max(llama_get_memory(ctx), donor) >= r0) {
                GGML_ASSERT((llama_persona_move) llama_persona_checkpoint_rewind(ctx, donor, who.persona, who.epoch, &early) == llama_persona_move::done);
                decode_span(ctx, donor, neighbour + 40, llama_memory_seq_pos_max(llama_get_memory(ctx), donor) + 1, 40);
            }
            const llama_persona_move again = donor_cut ? (llama_persona_move) share_head(0) : llama_persona_move::checkpoint_stale;
            const bool stale_refused = again == llama_persona_move::checkpoint_stale || again == llama_persona_move::checkpoint_ahead;
            if (!stale_refused) {
                fprintf(stderr, "FAILED: a head the donor cut below was shared again: %s\n", llama_persona_move_name(again));
                ++failures;
            }
            decode_span(ctx, donor, neighbour + 80, llama_memory_seq_pos_max(llama_get_memory(ctx), donor) + 1, 1);
            printf("  shared head: the donor %s through the walk and %s after the lesson let go\n",
                    through ? "byte-identical" : "CHANGED", after_release ? "byte-identical" : "CHANGED");
            if (!through || !after_release) {
                fprintf(stderr, "FAILED: a lesson on a shared head disturbed the donor\n");
                ++failures;
            }
        }
        llama_free(ctx);
        const std::vector<float> after = adapter_params(adapter);
        llama_adapter_lora_free(adapter);
        std::vector<float> got(before.size());
        for (size_t i = 0; i < got.size(); ++i) {
            got[i] = after[i] - before[i];
        }
        if (g_frozen && adapter_params(g_frozen) != frozen_before) {
            fprintf(stderr, "FAILED: the lesson changed a gene it only read with\n");
            ++failures;
        }
        printf("  live sequence: learned=%d \"%s\"\n", (int) learned, learned ? "" : "see the log");
        const auto & want_live = g_parent ? want_parent : getenv("WALK_LIVE_PINNED") ? want_pinned : (streams ? want_f16 : want_f32);
        double off = 0.0, all = 0.0;
        for (size_t i = 0; i < got.size() && i < want_live.size(); ++i) { off += std::pow((double) got[i] - want_live[i], 2); all += std::pow((double) want_live[i], 2); }
        const double apart = std::sqrt(off/all);
        printf("  live sequence: %.3e of the step apart from the walk's exact one\n", apart);
        // On the CPU, 2026-12-27, the two generated models: 3e-7 to 5e-7 in whole tiles and in any widths; 1e-2 and more with
        // a tile's later rows' gradient lost, which the cosine below still passes. A device's kernels differ by batch
        // width (see same_step), so the bound is the CPU's.
        if (getenv("WALK_LIVE_CLOSE") && apart > atof(getenv("WALK_LIVE_CLOSE"))) {
            fprintf(stderr, "FAILED: the step is %.3e apart from the walk's exact one\n", apart);
            ++failures;
        }
        if (!learned || !same_step(compare("live sequence: her reply learned in place vs the walk's exact step", got, want_live))) {
            fprintf(stderr, "FAILED: learning on a live sequence is not the walk's step\n");
            ++failures;
        }
        const bool her_ok = her_after == want_her;
        const bool nb_ok  = neighbour_after == neighbour_before;
        printf("  live sequence: her cache %s a stable decode of the reply; the neighbour %s\n",
                her_ok ? "byte-identical to" : "DIFFERS from", nb_ok ? "byte-identical" : "CHANGED");
        if (!her_ok || !nb_ok) {
            fprintf(stderr, "FAILED: learning on a live sequence disturbed the cache\n");
            ++failures;
        }
      }
    }

    if (live_only) {
        std::remove(init.c_str());
        llama_model_free(model);
        llama_backend_free();
        printf("test-walk-exact live/generation selection: %s\n", failures ? "FAILED" : "OK");
        return failures ? 1 : 0;
    }
    {
        // 8. what this catches: a walk that leaves the shadow in her cache. The reply's cells
        // are written under the shadow while it trains, then restored, so after either walk the
        // sequence (every attention cell, the recurrent state) is byte-identical to her stable
        // self's decode of the same window: serving never reads what training wrote.
        std::vector<uint8_t> reply(WINDOW + 1, 0);
        for (uint32_t i = WINDOW / 2 + 37; i <= WINDOW; ++i) {
            reply[i] = 1;
        }
        const uint32_t r0 = WINDOW / 2 + 36; // the first labelled position (it predicts reply[r0 + 1])
        const std::vector<uint8_t> want = stable_state(params, model, tokens, r0, WINDOW, WINDOW / 4);
        for (bool exact : { true, false }) {
            std::vector<uint8_t> got;
            step_delta(params, model, init, tokens, reply, WINDOW / 4, exact, 0, nullptr, &got);
            const bool same = got == want;
            printf("  cache after the %s walk: %zu bytes, %s her stable decode\n", exact ? "exact" : "plain", got.size(),
                    same ? "byte-identical to" : "DIFFERS from");
            if (!same) {
                fprintf(stderr, "FAILED: the %s walk left the shadow in the cache\n", exact ? "exact" : "plain");
                ++failures;
            }
        }
    }

    }

    {
        // 7. per-layer recompute under the exact walk. The chunk's activations, every layer's
        // kept for the backward pass, are what a large model's chunk graph is made of (Kimi's
        // first exact run on the 5090, 2026-10-10: 5.6 GiB more at chunk 256 under every
        // gradient horizon from 1155 down to 256). Recompute keeps the layer outputs and rebuilds
        // the rest in the backward pass, so the step must not move and the graph must shrink.
        std::vector<uint8_t> reply(WINDOW + 1, 0);
        for (uint32_t i = WINDOW / 2 + 37; i <= WINDOW; ++i) {
            reply[i] = 1;
        }
        const auto kept  = step_delta(params, model, init, tokens, reply, WINDOW / 4, true);
        const size_t kept_bytes = g_last_graph_bytes;
        g_recompute = true;
        const auto rebuilt = step_delta(params, model, init, tokens, reply, WINDOW / 4, true);
        const size_t rebuilt_bytes = g_last_graph_bytes;
        g_recompute = false;
        printf("  chunk graph: %.1f MiB keeping every layer's activations, %.1f MiB with recompute\n",
                kept_bytes / 1048576.0, rebuilt_bytes / 1048576.0);
        if (!same_step(compare("context + reply: exact walk with recompute vs without", rebuilt, kept))) {
            fprintf(stderr, "FAILED: recompute changed the exact walk's step\n");
            ++failures;
        }
        if (kept_bytes == 0 && rebuilt_bytes == 0) {
            printf("  chunk graph reduction: unavailable (device-only allocation counter)\n");
        } else if (!(rebuilt_bytes < kept_bytes)) {
            fprintf(stderr, "FAILED: recompute did not shrink the exact walk's chunk graph\n");
            ++failures;
        }
    }

    if (!recompute_only) {
    {
        // 3. the host budget: a window whose accumulators and snapshots exceed it refuses by
        // name before anything runs, and the adapter is untouched
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
        const std::vector<float> before = adapter_params(adapter);
        llama_context * ctx = make_ctx(params, model, WINDOW / 4);
        float scale = 1.0f;
        GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
        llama_opt_params lopt{};
        lopt.param_filter   = llama_opt_param_filter_all;
        lopt.get_opt_pars   = sgd_pars;
        lopt.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
        lopt.adapter        = adapter;
        lopt.walk_exact     = true;
        llama_opt_init(ctx, model, lopt);
        llama_opt_set_walk_host_budget(ctx, 1);
        std::vector<std::vector<llama_token>> seqs = { std::vector<llama_token>(tokens.begin(), tokens.begin() + WINDOW + 1) };
        std::vector<std::vector<uint8_t>>     loss = { std::vector<uint8_t>(WINDOW + 1, 1) };
        ggml_opt_dataset_t dataset = common_opt_dataset_init_masked(WINDOW, seqs, loss, tokens[0]);
        llama_opt_epoch(ctx, dataset, nullptr, nullptr, /*idata_split =*/ 1, nullptr, nullptr);
        const std::string why = llama_opt_failure(ctx);
        printf("  host budget of 1 byte: failed=%d, \"%s\", needs %zu MiB\n", (int) llama_opt_failed(ctx), why.c_str(), llama_opt_walk_host_bytes(ctx) >> 20);
        if (!llama_opt_failed(ctx) || why.find("host memory") == std::string::npos || adapter_params(adapter) != before) {
            fprintf(stderr, "FAILED: a window over the host budget was not refused by name before it ran\n");
            ++failures;
        }
        ggml_opt_dataset_free(dataset);
        llama_free(ctx);
        llama_adapter_lora_free(adapter);
    }

    if (llama_model_is_hybrid(model)) {
        // 5. what this catches: a state restore that does not restore the recurrent cell's
        // position. The reverse pass restores each chunk's entry state; with the cell left at the
        // window's end, every chunk after the first restore reads as non-consecutive.
        std::vector<uint8_t> all(WINDOW + 1, 1);
        all[0] = 0;
        g_nonconsecutive = 0;
        llama_log_set(count_log, nullptr);
        step_delta(params, model, init, tokens, all, WINDOW / 4, true);
        llama_log_set(nullptr, nullptr); // the default logger again
        printf("  state restore: %d non-consecutive position warnings in the reverse pass\n", g_nonconsecutive);
        if (g_nonconsecutive != 0) {
            fprintf(stderr, "FAILED: a restored recurrent state left its cell at another position\n");
            ++failures;
        }
    }
    if (llama_model_is_hybrid(model)) {
        // 4. TRAINING IN THE SERVING CONTEXT (Joel, 2026-10-13: "training is basically llama inference with
        // backprop"). Serving keeps recurrent rollback slots for drafts; a training graph keeps one state, the
        // live one (llm_graph_context::rs_keep), so a context WITH rollback slots takes the same step as one
        // without. Was a refusal (the 5090 crash, 2026-10-07 04:09Z), which forced a second training
        // context beside serving.
        std::vector<uint8_t> all(WINDOW + 1, 1);
        const auto without = step_delta(params, model, init, tokens, all, WINDOW / 4, true);
        g_n_rs_seq = 4;
        const auto with    = step_delta(params, model, init, tokens, all, WINDOW / 4, true);
        g_n_rs_seq = 0;
        if (!same_step(compare("rollback slots: exact walk in a context with n_rs_seq 4 vs 0", with, without))) {
            fprintf(stderr, "FAILED: rollback slots changed the exact walk's step\n");
            worst_tensors(with, without, 24);
            ++failures;
        }
    }

    {
        // 6. regression for the 5090 (2026-10-10 04:34Z): after the device budget refuses a chunk
        // graph, the walk shrinks the gradient horizon and tries the chunk again. The refusal comes
        // AFTER the chunk's ubatch was applied, so the retry used to run on top of the chunk's own
        // cells and fail to prepare its ubatch at all ("init_batch: failed to prepare attention
        // ubatches"), stopping the epoch instead of reaching a horizon that fits. A budget just
        // under the measured graph refuses EVERY horizon, so this pins the retry itself: each retry
        // must reach the device preflight again (and be refused there), never fail in init_batch,
        // and the epoch then refuses by name with the adapter untouched. Needs a device: a CPU run
        // measures no graph, and says so.
        g_window = REFUSAL_WINDOW;
        std::vector<uint8_t> all(g_window + 1, 1);
        all[0] = 0;
        step_delta(params, model, init, tokens, all, WINDOW / 4, true);
        const size_t graph_bytes = g_last_graph_bytes;
        printf("  device graph: %.1f MiB per chunk\n", graph_bytes / 1048576.0);
        // the budget caps GPU memory only (ggml_opt_alloc), so a CPU-only run cannot refuse; it
        // still measures a graph (in host buffers), which is why the graph size alone was the
        // wrong test for "a CPU-only run"
        const bool cpu_only = !params.devices.empty() && params.devices[0] == nullptr;
        if (graph_bytes == 0 || cpu_only) {
            printf("  device refusal: skipped (a CPU-only run: the device budget caps GPU memory only)\n");
        } else {
            llama_adapter_lora * adapter = llama_adapter_lora_init(model, init.c_str());
            const std::vector<float> before = adapter_params(adapter);
            llama_context * ctx = make_ctx(params, model, WINDOW / 4);
            float scale = 1.0f;
            GGML_ASSERT(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0);
            llama_opt_params lopt{};
            lopt.param_filter   = llama_opt_param_filter_all;
            lopt.get_opt_pars   = sgd_pars;
            lopt.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
            lopt.adapter        = adapter;
            lopt.walk_exact     = true;
            // what a graph may add is the budget less the allocator's 512 MiB margin (ggml-opt), and
            // "add" is growth past the buffers the walk's own forward decodes already sized: one
            // byte past the margin lets a chunk graph grow by nothing, so every horizon is refused
            llama_opt_set_memory_budget(ctx, 512u*1024*1024 + 1);
            llama_opt_init(ctx, model, lopt);
            std::vector<std::vector<llama_token>> seqs = { std::vector<llama_token>(tokens.begin(), tokens.begin() + g_window + 1) };
            std::vector<std::vector<uint8_t>>     loss = { all };
            ggml_opt_dataset_t dataset = common_opt_dataset_init_masked(g_window, seqs, loss, tokens[0]);
            g_retries = 0;
            g_ubatch_failures = 0;
            g_refusals = 0;
            llama_log_set(count_log, nullptr);
            llama_opt_epoch(ctx, dataset, nullptr, nullptr, /*idata_split =*/ 1, nullptr, nullptr);
            llama_log_set(nullptr, nullptr); // the default logger again
            const std::string why = llama_opt_failure(ctx);
            printf("  device refusal: %d retries, %d graph refusals, %d ubatch failures, failed=%d \"%s\"\n",
                    g_retries, g_refusals, g_ubatch_failures, (int) llama_opt_failed(ctx), why.c_str());
            if (g_retries < 1 || g_refusals < 2 || g_ubatch_failures != 0 ||
                !llama_opt_failed(ctx) || adapter_params(adapter) != before) {
                fprintf(stderr, "FAILED: a refused chunk graph was not retried cleanly at a smaller horizon\n");
                ++failures;
            }
            ggml_opt_dataset_free(dataset);
            llama_free(ctx);
            llama_adapter_lora_free(adapter);
        }
        g_window = WINDOW;
    }

    }

    std::remove(init.c_str());
    llama_model_free(model);
    llama_backend_free();
    if (failures) {
        return 1;
    }
    printf("test-walk-exact: OK\n");
    return 0;
}
