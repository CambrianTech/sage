// Continuum fork: what one in-place learning step of a mind's shadow costs on the device, at the extents she really
// holds against the whole context, with nothing decoded and nothing allocated on the device (llama_opt_in_place_cost).
//
// Why: serving prices her in-place step as a lesson the whole context long (continuum in_work.rs row_ceiling), so on the
// 5090 (Qwen3.8-27B, 262,144-token context) one labelled row was quoted 4,461,276,544 B against 3,275,841,792 B of
// compute held, and no step ever ran (Codex, 2026-12-07, 45 refusals). This answers, before any change to serving,
// whether a row priced at her actual extent fits what serving holds.
//
// usage: llama-in-place-quote -m model.gguf -c <context> [-b n -ub n -ngl n -fa on] --gene <adapter.gguf>
//            [--placement shadow|host|device] [--rows n] --at <extent> [--at <extent> ...]
// Without --gene her fresh shadow is quoted, written as serving grows it (continuum in_work.rs grow, learn_policy's
// defaults: rank 8, alpha 16, attn_q and attn_v, every block; --seed is the low 32 bits of her persona id, which
// changes no size). The step is serving's (continuum llama safe/learn.rs shadow_params): AdamW at lr 1e-4, recompute
// on (the backward keeps each layer's residual), the exact walk over the whole window (horizon 0).
// The whole context (-c) is always quoted first: it must reproduce serving's capacity quote.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-opt.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

[[noreturn]] void fail(const char * what) {
    fprintf(stderr, "FAILED: %s\n", what);
    std::exit(1);
}

// compute the step requires and the compute serving already holds, summed over buffer types: on a device (what
// serving prices) and on the host (all of it on a CPU-only engine)
struct quote {
    size_t required = 0, held = 0, host_required = 0, host_held = 0;
};

void sum(const llama_adapter_lora *, const char *, const char *, const char * kind, size_t bytes, bool host, void * ud) {
    auto * q = static_cast<quote *>(ud);
    const bool required = std::strcmp(kind, "shared_compute_required") == 0, held = std::strcmp(kind, "shared_compute_held") == 0;
    if (required) { (host ? q->host_required : q->required) += bytes; }
    if (held) { (host ? q->host_held : q->held) += bytes; }
}

// her optimizer's moments, in plain host memory for this read-only quote (serving maps her gene block): page-aligned
struct block {
    std::vector<uint8_t> mem;
    static constexpr size_t header = 16384;
    static bool give(size_t bytes, uint64_t layout, size_t alignment, llama_opt_block * out, void * ud) {
        auto * b = static_cast<block *>(ud);
        if (header % alignment != 0) { return false; }
        b->mem.assign(header + bytes + header, 0);
        auto at = reinterpret_cast<uintptr_t>(b->mem.data());
        uint8_t * base = b->mem.data() + ((header - at % header) % header);
        reinterpret_cast<uint64_t *>(base)[1] = layout;
        out->data     = base + header;
        out->size     = bytes;
        out->steps    = reinterpret_cast<int64_t *>(base);
        out->restored = false;
        return true;
    }
};

} // namespace

int main(int argc, char ** argv) {
    std::string gene;
    llama_adapter_placement placement = LLAMA_ADAPTER_PLACEMENT_SHADOW;
    uint32_t rows = 1;
    uint32_t seed = 42;
    uint32_t horizon = 0; // serving's: the whole window
    std::vector<uint32_t> extents;
    // this tool's own flags, stripped before the common parse
    std::vector<char *> args { argv[0] };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has_value = i + 1 < argc;
        if (a == "--gene" && has_value) { gene = argv[++i]; }
        else if (a == "--horizon" && has_value) { horizon = (uint32_t) std::strtoul(argv[++i], nullptr, 10); }
        else if (a == "--seed" && has_value) { seed = (uint32_t) std::strtoul(argv[++i], nullptr, 10); }
        else if (a == "--rows" && has_value) { rows = (uint32_t) std::strtoul(argv[++i], nullptr, 10); }
        else if (a == "--at" && has_value) { extents.push_back((uint32_t) std::strtoul(argv[++i], nullptr, 10)); }
        else if (a == "--placement" && has_value) {
            const std::string p = argv[++i];
            placement = p == "host" ? LLAMA_ADAPTER_PLACEMENT_HOST : p == "device" ? LLAMA_ADAPTER_PLACEMENT_DEVICE : LLAMA_ADAPTER_PLACEMENT_SHADOW;
        } else { args.push_back(argv[i]); }
    }
    common_params params;
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) { return 1; }
    if (rows == 0) { fail("--rows must be > 0"); }
    common_init();
    llama_backend_init();

    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), common_model_params_to_llama(params));
    if (!model) { fail("the model did not load"); }
    llama_context * ctx = llama_init_from_model(model, common_context_params_to_llama(params));
    if (!ctx) { fail("no context"); }
    const uint32_t whole = llama_n_ctx(ctx);
    const bool fresh = gene.empty();
    if (fresh) {
        gene = "in-place-quote.fresh.gguf";
        if (!common_lora_write_fresh(model, gene, 8, 16.0f, { "attn_q", "attn_v" }, seed, 0)) { fail("a fresh adapter was not written"); }
    }
    llama_adapter_lora * adapter = llama_adapter_lora_init_placed(model, gene.c_str(), placement);
    float scale = 1.0f;
    if (!adapter || llama_set_adapters_lora(ctx, &adapter, 1, &scale) != 0) { fail("her adapter did not attach"); }

    block moments;
    llama_opt_params op{};
    op.param_filter = llama_opt_param_filter_all;
    op.get_opt_pars = [](void *) {
        auto p = ggml_opt_get_default_optimizer_params(nullptr);
        p.adamw.alpha = 1e-4f;
        return p;
    };
    op.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.adapter = adapter;
    op.recompute = true;
    op.walk_exact = true;
    op.walk_horizon = horizon;
    op.static_storage = block::give;
    op.static_storage_data = &moments;
    if (!llama_opt_init(ctx, model, op)) { fail(llama_opt_failure(ctx)); }

    printf("in-place step of %u labelled row(s), context %u, recompute on, exact walk, horizon %u%s, %s adapter, placement %s\n", rows, whole, horizon, horizon == 0 ? " (the whole window)" : "", fresh ? "a fresh" : "her",
           placement == LLAMA_ADAPTER_PLACEMENT_HOST ? "host" : placement == LLAMA_ADAPTER_PLACEMENT_DEVICE ? "device" : "shadow");
    printf("%10s %16s %16s %16s %5s %16s %16s\n", "extent", "device req B", "device held B", "device short B", "fits", "host req B", "host held B");
    std::vector<uint32_t> all { whole };
    all.insert(all.end(), extents.begin(), extents.end());
    for (const uint32_t extent : all) {
        if (extent < rows || extent > whole) {
            printf("%10u  skipped: outside %u..%u\n", extent, rows, whole);
            continue;
        }
        quote q;
        if (!llama_opt_in_place_cost(ctx, op, rows, extent, sum, &q)) { fail(llama_opt_failure(ctx)); }
        const long long short_by = (long long) q.required - (long long) q.held;
        printf("%10u %16zu %16zu %16lld %5s %16zu %16zu%s\n", extent, q.required, q.held, short_by > 0 ? short_by : 0LL,
               q.required <= q.held ? "yes" : "no", q.host_required, q.host_held, extent == whole ? "  (the whole context: serving's quote today)" : "");
    }
    llama_free(ctx);
    llama_adapter_lora_free(adapter);
    if (fresh) { std::remove(gene.c_str()); }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
