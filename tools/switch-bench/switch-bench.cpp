// Continuum fork: what a switch between two minds costs on this device, in the Core's shape today and in one shared
// cell pool (THE-LANE-ON-SAGE.md, "How the Core works"; UNIFIED-PAGING.md, `Pooled`).
//
// Joel, 2026-12-07: "The switches are backwards. They're supposed to be for high throughput concurrency to support many
// minds and be responsive, like a cpu core hosting many programs." Two minds, each with a context of `depth` tokens,
// take turns decoding one token at a time (a switch at every step, the worst case the lane can choose):
//
//   one-stream  the Core today: one stream holds the whole context; a switch saves the occupant's state out of it
//               (llama_persona_save) and binds the next mind's in (llama_persona_bind). With --attach each mind's
//               state is her own host memory the stream views (unified memory: no byte moves); without it her rows
//               are copied out and in (a discrete GPU today).
//   pool        both minds are sequences of one context sharing one cell pool; a switch is decoding the other sequence.
//   batch       both minds' next tokens in one decode.
//
// Each case reports the switch's time apart from the decode's, and the aggregate tokens per second. The greedy tokens
// each mind produces are compared across the cases: a layout that changes what she says is not a faster switch.

#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool g_cpu = false;

struct Args {
    std::string model;
    std::vector<int> depths = { 2048 };
    int  steps  = 32;
    int  ngl    = 99;
    bool attach = false;
    bool cpu    = false; // no device at all: weights, KV and ops on the CPU (checks the tool, not a memory kind)
};

[[noreturn]] void usage(const char * argv0) {
    fprintf(stderr, "usage: %s -m model.gguf [-d 2048,8192] [-n steps] [-ngl layers] [--attach] [--cpu]\n", argv0);
    exit(2);
}

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) { usage(argv[0]); } return argv[++i]; };
        if (k == "-m") {
            a.model = next();
        } else if (k == "-d") {
            a.depths.clear();
            std::string list = next();
            size_t at = 0;
            while (at < list.size()) {
                size_t comma = list.find(',', at);
                a.depths.push_back(std::atoi(list.substr(at, comma - at).c_str()));
                at = comma == std::string::npos ? list.size() : comma + 1;
            }
        } else if (k == "-n") {
            a.steps = std::atoi(next());
        } else if (k == "-ngl") {
            a.ngl = std::atoi(next());
        } else if (k == "--cpu") {
            a.cpu = true;
            a.ngl = 0;
        } else if (k == "--attach") {
            a.attach = true;
        } else {
            usage(argv[0]);
        }
    }
    if (a.model.empty() || a.depths.empty() || a.steps <= 0) {
        usage(argv[0]);
    }
    return a;
}

[[noreturn]] void fail(const char * what) {
    fprintf(stderr, "switch-bench: %s\n", what);
    exit(1);
}

// A mind's prompt: `depth` ordinary tokens from a fixed sequence of her own, so every case sees the same context.
std::vector<llama_token> prompt_of(const llama_vocab * vocab, int depth, uint32_t seed) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t lo = std::min<int32_t>(1000, n_vocab / 4);
    const int32_t span = std::max<int32_t>(1, std::min<int32_t>(n_vocab / 2, 20000) - lo);
    std::vector<llama_token> out(depth);
    uint32_t x = seed;
    for (auto & t : out) {
        x = x * 1664525u + 1013904223u;
        t = lo + (int32_t) ((x >> 8) % (uint32_t) span);
    }
    return out;
}

// Decode `tokens` into `seq` from position `pos0`, in chunks of the context's batch, asking logits for the last only.
void prefill(llama_context * ctx, llama_seq_id seq, const std::vector<llama_token> & tokens, llama_pos pos0) {
    const int32_t chunk = (int32_t) llama_n_batch(ctx);
    llama_batch b = llama_batch_init(chunk, 0, 1);
    for (size_t at = 0; at < tokens.size(); at += chunk) {
        const int32_t n = (int32_t) std::min<size_t>(chunk, tokens.size() - at);
        b.n_tokens = n;
        for (int32_t i = 0; i < n; ++i) {
            b.token[i]     = tokens[at + i];
            b.pos[i]       = pos0 + (llama_pos) (at + i);
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = seq;
            b.logits[i]    = at + i + 1 == tokens.size();
        }
        if (llama_decode(ctx, b) != 0) {
            fail("a prefill decode failed");
        }
    }
    llama_batch_free(b);
}

llama_token greedy(llama_context * ctx, int32_t i, int32_t n_vocab) {
    const float * logits = llama_get_logits_ith(ctx, i);
    return (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
}

// One decode of one token per (seq, token, pos) entry; returns each entry's greedy next token.
std::vector<llama_token> step(llama_context * ctx, const std::vector<llama_seq_id> & seqs, const std::vector<llama_token> & tokens,
                              const std::vector<llama_pos> & pos, int32_t n_vocab) {
    llama_batch b = llama_batch_init((int32_t) seqs.size(), 0, 1);
    b.n_tokens = (int32_t) seqs.size();
    for (size_t i = 0; i < seqs.size(); ++i) {
        b.token[i]     = tokens[i];
        b.pos[i]       = pos[i];
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = seqs[i];
        b.logits[i]    = true;
    }
    if (llama_decode(ctx, b) != 0) {
        fail("a step decode failed");
    }
    std::vector<llama_token> out(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
        out[i] = greedy(ctx, (int32_t) i, n_vocab);
    }
    llama_batch_free(b);
    return out;
}

struct Result {
    double switch_ms = 0;   // total time in switches
    double decode_ms = 0;   // total time in decodes
    int    switches  = 0;
    int    tokens    = 0;   // tokens decoded, both minds
    std::vector<llama_token> said[2];
    bool   viewable  = false;
};

llama_context * context(llama_model * model, uint32_t n_ctx, uint32_t n_seq, bool unified) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx           = n_ctx;
    p.n_batch         = 512;
    p.n_ubatch        = 512;
    p.n_seq_max       = n_seq;
    p.kv_unified      = unified;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; // the persona move needs V rows contiguous
    p.no_perf         = true;
    p.offload_kqv     = !g_cpu;
    p.op_offload      = !g_cpu;
    llama_context * ctx = llama_init_from_model(model, p);
    if (!ctx) {
        fail("the context was refused");
    }
    return ctx;
}

uint32_t window(int depth, int steps) {
    return (uint32_t) (((depth + steps + 64) + 255) / 256 * 256);
}

void * page_aligned(size_t bytes) {
    void * p = nullptr;
    if (posix_memalign(&p, 16384, (bytes + 16383) / 16384 * 16384) != 0) {
        fail("host memory for a mind's storage was refused");
    }
    return p;
}

Result one_stream(llama_model * model, int depth, int steps, bool attach) {
    Result r;
    llama_context * ctx = context(model, window(depth, steps), 1, false);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_persona * mind[2] = { llama_persona_init(ctx, 0xA, 1), llama_persona_init(ctx, 0xB, 1) };
    if (!mind[0] || !mind[1]) {
        fail("this context's memory has no persona move");
    }
    r.viewable = llama_persona_storage_viewable(ctx);
    std::vector<void *> storage;
    if (attach) {
        if (!r.viewable) {
            fail("--attach: this device cannot view host memory as a mind's storage");
        }
        const size_t bytes = llama_persona_storage_bytes(ctx);
        for (auto * m : mind) {
            void * at = page_aligned(bytes);
            storage.push_back(at);
            if (llama_persona_storage_attach(ctx, m, at, (bytes + 16383) / 16384 * 16384) != 0) {
                fail("a mind's storage was not attached");
            }
        }
    }
    llama_token next[2];
    for (int m = 0; m < 2; ++m) {
        if (attach && llama_persona_bind(ctx, 0, mind[m]) != 0) {
            fail("a fresh mind did not bind her storage");
        }
        prefill(ctx, 0, prompt_of(vocab, depth, 7u + (uint32_t) m), 0);
        next[m] = greedy(ctx, -1, n_vocab);
        if (llama_persona_save(ctx, 0, mind[m]) != 0) {
            fail("a mind was not saved after her prefill");
        }
    }
    llama_synchronize(ctx);
    for (int s = 0; s < steps; ++s) {
        for (int m = 0; m < 2; ++m) {
            const int64_t t0 = ggml_time_us();
            if (llama_persona_bind(ctx, 0, mind[m]) != 0) {
                fail("a mind did not bind");
            }
            llama_synchronize(ctx);
            const int64_t t1 = ggml_time_us();
            r.said[m].push_back(next[m]);
            next[m] = step(ctx, { 0 }, { next[m] }, { (llama_pos) (depth + s) }, n_vocab)[0];
            llama_synchronize(ctx);
            const int64_t t2 = ggml_time_us();
            if (llama_persona_save(ctx, 0, mind[m]) != 0) {
                fail("a mind was not saved");
            }
            llama_synchronize(ctx);
            const int64_t t3 = ggml_time_us();
            r.switch_ms += (t1 - t0 + t3 - t2) / 1000.0;
            r.decode_ms += (t2 - t1) / 1000.0;
            r.switches  += 1;
            r.tokens    += 1;
        }
    }
    for (auto * m : mind) {
        llama_persona_free(m);
    }
    llama_free(ctx);
    for (void * p : storage) {
        free(p);
    }
    return r;
}

Result pool(llama_model * model, int depth, int steps, bool batched) {
    Result r;
    llama_context * ctx = context(model, 2 * window(depth, steps), 2, true);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_token next[2];
    for (int m = 0; m < 2; ++m) {
        prefill(ctx, m, prompt_of(vocab, depth, 7u + (uint32_t) m), 0);
        next[m] = greedy(ctx, -1, n_vocab);
    }
    llama_synchronize(ctx);
    for (int s = 0; s < steps; ++s) {
        const llama_pos pos = (llama_pos) (depth + s);
        if (batched) {
            r.said[0].push_back(next[0]);
            r.said[1].push_back(next[1]);
            const int64_t t0 = ggml_time_us();
            const auto out = step(ctx, { 0, 1 }, { next[0], next[1] }, { pos, pos }, n_vocab);
            llama_synchronize(ctx);
            r.decode_ms += (ggml_time_us() - t0) / 1000.0;
            next[0] = out[0];
            next[1] = out[1];
            r.tokens += 2;
        } else {
            for (int m = 0; m < 2; ++m) {
                r.said[m].push_back(next[m]);
                const int64_t t0 = ggml_time_us();
                next[m] = step(ctx, { m }, { next[m] }, { pos }, n_vocab)[0];
                llama_synchronize(ctx);
                r.decode_ms += (ggml_time_us() - t0) / 1000.0;
                r.switches  += 1; // a switch here is the next decode naming the other sequence: nothing else happens
                r.tokens    += 1;
            }
        }
    }
    llama_free(ctx);
    return r;
}

int agree(const Result & a, const Result & b) {
    int same = 0;
    for (int m = 0; m < 2; ++m) {
        for (size_t i = 0; i < std::min(a.said[m].size(), b.said[m].size()); ++i) {
            same += a.said[m][i] == b.said[m][i];
        }
    }
    return same;
}

void report(const char * name, int depth, const Result & r, const Result & reference) {
    const double wall = r.switch_ms + r.decode_ms;
    printf("| %-10s | %6d | %8.3f | %8.3f | %8.2f | %5d/%-5d |\n", name, depth,
           r.switches ? r.switch_ms / r.switches : 0.0, r.decode_ms / r.tokens, r.tokens * 1000.0 / wall,
           agree(r, reference), (int) (reference.said[0].size() + reference.said[1].size()));
}

} // namespace

int main(int argc, char ** argv) {
    const Args args = parse(argc, argv);
    g_cpu = args.cpu;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = args.ngl;
    llama_model * model = llama_model_load_from_file(args.model.c_str(), mp);
    if (!model) {
        fail("the model did not load");
    }
    printf("model %s, %d steps per mind, a switch at every step, storage %s\n", args.model.c_str(), args.steps,
           args.attach ? "attached (her own host memory)" : "copied (the fork's own memory)");
    printf("| case       |  depth | switch ms | decode ms/tok | tok/s  | same tokens |\n");
    printf("|------------|--------|----------|----------|----------|-------------|\n");
    for (const int depth : args.depths) {
        const Result streamed = one_stream(model, depth, args.steps, args.attach);
        const Result pooled   = pool(model, depth, args.steps, false);
        const Result batched  = pool(model, depth, args.steps, true);
        report("one-stream", depth, streamed, streamed);
        report("pool",       depth, pooled,   streamed);
        report("batch",      depth, batched,  streamed);
        printf("(device views host memory as a mind's storage: %s)\n", streamed.viewable ? "yes" : "no");
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
