// Continuum fork: the validator for paging experts from flash (continuum card 0079dc63, speed path S8).
//
// It serves a real prompt on a mixture-of-experts model with routing capture on, then replays the routing she lived
// through expert caches of several sizes. Nothing here changes serving; it answers, on the real model, the questions
// a bounded expert cache is designed from:
//   - how many of a layer's experts does one prompt touch, and one decode step;
//   - what share of expert reads a cache of N experts (least recently used out) serves without a flash read;
//   - how many flash reads a prompt costs read step by step (a cache serving each ubatch in turn) against layer by
//     layer (each layer's experts once for the whole prompt).
// An expert here is one (layer, id); its bytes are the caller's to multiply (the model's own tensors say them).
//
// Usage: test-routing-reuse -m MODEL -f PROMPT_FILE [-n DECODE_TOKENS] [-ub STEP] [other common flags]

#include "arg.h"
#include "common.h"
#include "llama.h"

#include "../src/llama-context.h"

#include <algorithm>
#include <cstdio>
#include <list>
#include <set>
#include <unordered_map>
#include <vector>

// least recently used out, over (layer, id) keys; counts reads it could not serve
struct lru {
    size_t capacity;
    std::list<uint32_t> order; // most recent first
    std::unordered_map<uint32_t, std::list<uint32_t>::iterator> at;
    size_t hits = 0, misses = 0;

    explicit lru(size_t n) : capacity(n) {}
    void read(uint32_t key) {
        auto found = at.find(key);
        if (found != at.end()) {
            order.splice(order.begin(), order, found->second);
            ++hits;
            return;
        }
        ++misses;
        order.push_front(key);
        at[key] = order.begin();
        if (order.size() > capacity) {
            at.erase(order.back());
            order.pop_back();
        }
    }
    void count_from_here() { hits = misses = 0; }
};

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model *   model = init->model();
    llama_context * ctx   = init->context();
    if (model == nullptr || ctx == nullptr) {
        fprintf(stderr, "test-routing-reuse: FAILED: the model did not load\n");
        return 1;
    }
    const auto capture = llama_set_routing_capture(ctx, true);
    if (capture != LLAMA_ROUTING_CAPTURE_RECORDING) {
        fprintf(stderr, "test-routing-reuse: FAILED: routing capture answered %d: nothing to measure\n", (int) capture);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true, true);
    const int n_prompt = (int) tokens.size();
    const int n_decode = params.n_predict > 0 ? params.n_predict : 64;
    const int step     = std::max(1, std::min<int>(params.n_ubatch, n_prompt));
    if (n_prompt < 2 || n_prompt + n_decode > (int) llama_n_ctx(ctx)) {
        fprintf(stderr, "test-routing-reuse: FAILED: a prompt of %d tokens and %d to decode in a context of %u\n", n_prompt, n_decode, llama_n_ctx(ctx));
        return 1;
    }

    // serve it: her prompt in ubatches, then her own greedy tokens
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_token next = 0;
    int32_t last = -1;
    auto add = [&](llama_token token, llama_pos pos, bool logits) {
        const int32_t at = llama_batch_ext_add_token(batch, 0, token);
        if (at < 0 || !llama_batch_ext_set_pos(batch, at, &pos) || !llama_batch_ext_set_output_logits(batch, at, logits)) {
            fprintf(stderr, "test-routing-reuse: FAILED: batch add at %d\n", (int) pos);
            exit(1);
        }
        last = logits ? at : last;
    };
    for (int at = 0; at < n_prompt; at += step) {
        llama_batch_ext_clear(batch);
        const int n = std::min(step, n_prompt - at);
        for (int i = 0; i < n; ++i) {
            add(tokens[at + i], at + i, at + i + 1 == n_prompt);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "test-routing-reuse: FAILED: prompt decode at %d\n", at);
            return 1;
        }
    }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    auto greedy = [&](int row) {
        const float * logits = llama_get_logits_ith(ctx, row);
        return (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
    };
    next = greedy(last);
    for (int i = 0; i < n_decode; ++i) {
        llama_batch_ext_clear(batch);
        add(next, n_prompt + i, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "test-routing-reuse: FAILED: decode step %d\n", i);
            return 1;
        }
        next = greedy(last);
    }
    llama_synchronize(ctx);

    // what she lived
    const auto & routing = ctx->lived_routing;
    const int n_layer = routing.n_layer, n_used = routing.n_used;
    const int n_pos = n_prompt + n_decode;
    auto ids_at = [&](int pos, int il) { return routing.at(0, pos, il); };
    int routed_layers = 0;
    for (int il = 0; il < n_layer; ++il) { routed_layers += ids_at(0, il) != nullptr; }
    if (routed_layers == 0) {
        fprintf(stderr, "test-routing-reuse: FAILED: no layer of position 0 was recorded\n");
        return 1;
    }
    const int n_expert = llama_lived_routing::MAX_EXPERTS;
    auto key = [&](int il, uint8_t id) { return (uint32_t) il * (uint32_t) n_expert + id; };

    printf("routing reuse: %d prompt tokens (ubatch %d), %d decoded, %d layers (%d routed), %d of her experts used per row\n",
            n_prompt, step, n_decode, n_layer, routed_layers, n_used);

    // 1. a layer's distinct experts: over the prompt, over the decode, per decode step new to her
    size_t prompt_distinct = 0, all_distinct = 0;
    int layer_min = n_expert, layer_max = 0;
    for (int il = 0; il < n_layer; ++il) {
        if (ids_at(0, il) == nullptr) { continue; }
        std::set<uint8_t> seen;
        for (int pos = 0; pos < n_prompt; ++pos) {
            const uint8_t * ids = ids_at(pos, il);
            for (int k = 0; ids != nullptr && k < n_used; ++k) { seen.insert(ids[k]); }
        }
        prompt_distinct += seen.size();
        layer_min = std::min(layer_min, (int) seen.size());
        layer_max = std::max(layer_max, (int) seen.size());
        for (int pos = n_prompt; pos < n_pos; ++pos) {
            const uint8_t * ids = ids_at(pos, il);
            for (int k = 0; ids != nullptr && k < n_used; ++k) { seen.insert(ids[k]); }
        }
        all_distinct += seen.size();
    }
    printf("  distinct experts per routed layer over the prompt: mean %.1f (min %d, max %d); with the decode: mean %.1f\n",
            (double) prompt_distinct / routed_layers, layer_min, layer_max, (double) all_distinct / routed_layers);
    printf("  distinct experts in all: prompt %zu, prompt + decode %zu, of %d x %d layers\n",
            prompt_distinct, all_distinct, n_expert, routed_layers);

    // 2. decode reads served from a cache of N experts, warm from her prompt (order: position, then layer)
    // The routing as the expert pager's trace (EXPERT-PAGING-CONTROL-LAW.md section 3: 12 bytes little-endian,
    // tkey = FNV-1a of blk.{layer}.ffn_gate_exps.weight, then the expert), so its learner is replayed on a node
    // whose backend does not write GGML_MOE_TRACE_FILE. One key per layer: a token ends where its key reappears.
    if (const char * trace_path = getenv("ROUTING_TRACE_OUT")) {
        FILE * trace = fopen(trace_path, "wb");
        if (trace == nullptr) {
            fprintf(stderr, "test-routing-reuse: FAILED: cannot write %s\n", trace_path);
            return 1;
        }
        size_t records = 0;
        for (int pos = 0; pos < n_pos; ++pos) {
            for (int il = 0; il < n_layer; ++il) {
                const uint8_t * ids = ids_at(pos, il);
                if (ids == nullptr) { continue; }
                char name[64];
                snprintf(name, sizeof(name), "blk.%d.ffn_gate_exps.weight", il);
                uint64_t tkey = 1469598103934665603ull;
                for (const char * c = name; *c != 0; ++c) { tkey ^= (uint8_t) *c; tkey *= 1099511628211ull; }
                for (int k = 0; k < n_used; ++k) {
                    const uint32_t e = ids[k];
                    fwrite(&tkey, 8, 1, trace);
                    fwrite(&e, 4, 1, trace);
                    ++records;
                }
            }
        }
        fclose(trace);
        printf("  trace: %zu records to %s (%d positions; the first %d are the prompt)\n", records, trace_path, n_pos, n_prompt);
    }

    // A hot tier (card df00c474): the H most used experts of each layer, chosen from the prompt's routing alone,
    // and the share of the decode's routings (text the choice never saw) that land on them.
    printf("  hot set of H experts per layer, chosen by use over the prompt: share of routings on it\n");
    for (const int hot : { 8, 16, 32, 64, 128 }) {
        size_t in_prompt = 0, n_prompt_reads = 0, in_decode = 0, n_decode_reads = 0;
        for (int il = 0; il < n_layer; ++il) {
            std::vector<uint32_t> uses(n_expert, 0);
            for (int pos = 0; pos < n_prompt; ++pos) {
                const uint8_t * ids = ids_at(pos, il);
                for (int k = 0; ids != nullptr && k < n_used; ++k) { uses[ids[k]]++; }
            }
            std::vector<int> order(n_expert);
            for (int e = 0; e < n_expert; ++e) { order[e] = e; }
            std::sort(order.begin(), order.end(), [&](int x, int y) { return uses[x] > uses[y]; });
            std::vector<bool> is_hot(n_expert, false);
            for (int h = 0; h < hot; ++h) { is_hot[order[h]] = true; }
            for (int pos = 0; pos < n_pos; ++pos) {
                const uint8_t * ids = ids_at(pos, il);
                for (int k = 0; ids != nullptr && k < n_used; ++k) {
                    (pos < n_prompt ? n_prompt_reads : n_decode_reads)++;
                    if (is_hot[ids[k]]) { (pos < n_prompt ? in_prompt : in_decode)++; }
                }
            }
        }
        printf("    H %3d (%4.1f%% of her experts): prompt %.1f%%, decode %.1f%%\n", hot, 100.0 * hot / n_expert,
                n_prompt_reads ? 100.0 * in_prompt / n_prompt_reads : 0.0, n_decode_reads ? 100.0 * in_decode / n_decode_reads : 0.0);
    }

    printf("  cache of N experts, least recently used out, warm from the prompt: decode reads served without a flash read\n");
    for (const size_t capacity : { (size_t) 256, (size_t) 512, (size_t) 868, (size_t) 1024, (size_t) 2048, (size_t) 4096, (size_t) 10240 }) {
        lru cache(capacity);
        for (int pos = 0; pos < n_pos; ++pos) {
            if (pos == n_prompt) { cache.count_from_here(); }
            for (int il = 0; il < n_layer; ++il) {
                const uint8_t * ids = ids_at(pos, il);
                for (int k = 0; ids != nullptr && k < n_used; ++k) { cache.read(key(il, ids[k])); }
            }
        }
        const size_t reads = cache.hits + cache.misses;
        printf("    N %5zu: %zu of %zu (%.1f%%), %.1f flash reads per decoded token\n", capacity, cache.hits, reads,
                reads ? 100.0 * cache.hits / reads : 0.0, (double) cache.misses / n_decode);
    }

    // 3. flash reads for the prompt from a cold cache: step by step (each ubatch runs every layer) against layer by
    // layer (each layer reads the whole prompt before the next), at each cache size
    printf("  prompt from a cold cache: flash reads step by step (ubatch %d) against layer by layer\n", step);
    for (const size_t capacity : { (size_t) 256, (size_t) 512, (size_t) 868, (size_t) 1024, (size_t) 2048, (size_t) 10240 }) {
        lru by_step(capacity), by_layer(capacity);
        for (int at = 0; at < n_prompt; at += step) {
            for (int il = 0; il < n_layer; ++il) {
                for (int pos = at; pos < std::min(at + step, n_prompt); ++pos) {
                    const uint8_t * ids = ids_at(pos, il);
                    for (int k = 0; ids != nullptr && k < n_used; ++k) { by_step.read(key(il, ids[k])); }
                }
            }
        }
        for (int il = 0; il < n_layer; ++il) {
            for (int pos = 0; pos < n_prompt; ++pos) {
                const uint8_t * ids = ids_at(pos, il);
                for (int k = 0; ids != nullptr && k < n_used; ++k) { by_layer.read(key(il, ids[k])); }
            }
        }
        printf("    N %5zu: step by step %zu, layer by layer %zu (%.2fx fewer)\n", capacity, by_step.misses, by_layer.misses,
                by_layer.misses ? (double) by_step.misses / by_layer.misses : 0.0);
    }
    llama_batch_ext_free(batch);
    return 0;
}
