// Continuum fork: do minds whose tokens route to the same experts batch cheaper? (SPEED-BRAINSTORM, "Clustering
// policies for the controller": batch members by routing; CONTINUUM-ENGINE §10: a step costs a fixed part plus the
// expert reads of the distinct experts its tokens touch.)
//
// Real minds, real content: each mind is her own token history (the raw i32 ids a preserved mind's .tok file holds,
// the same bytes the core reads with a cast), of which the last `window` tokens are prefilled into her own stream. Then:
//   - her routing: the experts each layer chose over her last positions (llama_get_lived_routing), as one histogram
//     per layer, and every pair's similarity (cosine over the per-layer histograms);
//   - alone: each mind decodes `steps` tokens by herself, timed;
//   - paired: every pair decodes `steps` tokens together, one decode per step, timed, with the distinct experts per
//     layer their two tokens touched at each step.
// The question it answers: is a pair's step time explained by its routing overlap, by more than run-to-run noise?
// Each pair's greedy tokens are compared with the same minds decoding alone: a batch that changes what she says is
// not a faster batch.

#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string model;
    std::vector<std::string> minds;
    int  window = 2048;
    int  steps  = 32;
    int  reps   = 3;
    int  ngl    = 99;
    bool cpu    = false;
};

[[noreturn]] void usage(const char * argv0) {
    fprintf(stderr, "usage: %s -m model.gguf --mind a.tok --mind b.tok [--mind ...] [-w window] [-n steps] [-r reps] [-ngl n] [--cpu]\n", argv0);
    exit(2);
}

[[noreturn]] void fail(const char * what) {
    fprintf(stderr, "routing-batch-bench: %s\n", what);
    exit(1);
}

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) { usage(argv[0]); } return argv[++i]; };
        if (k == "-m") {
            a.model = next();
        } else if (k == "--mind") {
            a.minds.emplace_back(next());
        } else if (k == "-w") {
            a.window = std::atoi(next());
        } else if (k == "-n") {
            a.steps = std::atoi(next());
        } else if (k == "-r") {
            a.reps = std::atoi(next());
        } else if (k == "-ngl") {
            a.ngl = std::atoi(next());
        } else if (k == "--cpu") {
            a.cpu = true;
            a.ngl = 0;
        } else {
            usage(argv[0]);
        }
    }
    if (a.model.empty() || a.minds.size() < 2 || a.window <= 0 || a.steps <= 0 || a.reps <= 0) {
        usage(argv[0]);
    }
    return a;
}

// Her last `window` token ids: the file is her whole history as raw i32, in order.
std::vector<llama_token> history_tail(const std::string & path, int window) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        fail("a mind's token file did not open");
    }
    const std::streamoff bytes = in.tellg();
    const int64_t count = bytes / (std::streamoff) sizeof(llama_token);
    if (count < window) {
        fail("a mind's history is shorter than the window");
    }
    std::vector<llama_token> tail((size_t) window);
    in.seekg((count - window) * (std::streamoff) sizeof(llama_token));
    in.read(reinterpret_cast<char *>(tail.data()), (std::streamsize) (window * sizeof(llama_token)));
    if (!in) {
        fail("a mind's token file was short");
    }
    return tail;
}

int meta_int(const llama_model * model, const std::string & key) {
    char buf[64] = {};
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return 0;
    }
    return std::atoi(buf);
}

std::string meta_str(const llama_model * model, const char * key) {
    char buf[128] = {};
    if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) < 0) {
        return {};
    }
    return buf;
}

void decode(llama_context * ctx, const std::vector<llama_seq_id> & seqs, const std::vector<llama_token> & tokens,
            const std::vector<llama_pos> & pos, bool logits_last_only) {
    llama_batch b = llama_batch_init((int32_t) tokens.size(), 0, 1);
    b.n_tokens = (int32_t) tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        b.token[i]     = tokens[i];
        b.pos[i]       = pos[i];
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = seqs[i];
        b.logits[i]    = !logits_last_only || i + 1 == tokens.size();
    }
    if (llama_decode(ctx, b) != 0) {
        fail("a decode failed");
    }
    llama_batch_free(b);
}

llama_token greedy(llama_context * ctx, int32_t row, int32_t n_vocab) {
    const float * logits = llama_get_logits_ith(ctx, row);
    return (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
}

struct Mind {
    std::vector<llama_token> tail;
    llama_token next = 0;           // her greedy token after her prefill
    std::vector<float> histogram;   // [layer][expert], normalized per layer
    std::vector<llama_token> alone; // what she says by herself
    double alone_ms = 0;            // her steps by herself
    std::vector<uint8_t> state;     // her sequence after her prefill: every case starts from it
};

// Every case starts each mind from her saved prefill state. Deleting her generated positions cannot rewind a hybrid
// model's recurrent state, so her whole sequence is restored instead.
void restore(llama_context * ctx, llama_memory_t mem, const Mind & mind, llama_seq_id seq) {
    llama_memory_seq_rm(mem, seq, -1, -1);
    if (llama_state_seq_set_data(ctx, mind.state.data(), mind.state.size(), seq) != mind.state.size()) {
        fail("her prefill state did not restore");
    }
}

struct Shape {
    int n_layer = 0, n_used = 0, n_expert_bins = 256;
    bool experts = false;
};

// The experts each layer chose at positions [p0, p0 + n) of `seq`; empty when the model routes nothing.
std::vector<int32_t> routing(llama_context * ctx, const Shape & shape, llama_seq_id seq, llama_pos p0, int32_t n) {
    if (!shape.experts) {
        return {};
    }
    std::vector<int32_t> ids((size_t) shape.n_layer * n * shape.n_used, -1);
    if (!llama_get_lived_routing(ctx, seq, p0, n, ids.data())) {
        fail("her lived routing was not readable");
    }
    return ids;
}

std::vector<float> histogram_of(const Shape & shape, const std::vector<int32_t> & ids, int32_t n_pos) {
    std::vector<float> h((size_t) shape.n_layer * shape.n_expert_bins, 0.0f);
    for (int l = 0; l < shape.n_layer; ++l) {
        float total = 0;
        for (int p = 0; p < n_pos; ++p) {
            for (int u = 0; u < shape.n_used; ++u) {
                const int32_t e = ids[((size_t) l * n_pos + p) * shape.n_used + u];
                if (e >= 0 && e < shape.n_expert_bins) {
                    h[(size_t) l * shape.n_expert_bins + e] += 1;
                    total += 1;
                }
            }
        }
        for (int e = 0; e < shape.n_expert_bins && total > 0; ++e) {
            h[(size_t) l * shape.n_expert_bins + e] /= total;
        }
    }
    return h;
}

double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na  += a[i] * a[i];
        nb  += b[i] * b[i];
    }
    return na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : 0.0;
}

// Mean over steps and layers of the distinct experts two minds' tokens touched in the same step.
double union_per_layer(const Shape & shape, const std::vector<int32_t> & a, const std::vector<int32_t> & b, int32_t n_pos) {
    if (a.empty()) {
        return 0;
    }
    double sum = 0;
    int counted = 0;
    std::vector<int32_t> seen;
    for (int p = 0; p < n_pos; ++p) {
        for (int l = 0; l < shape.n_layer; ++l) {
            seen.clear();
            bool routed = false;
            for (const auto * ids : { &a, &b }) {
                for (int u = 0; u < shape.n_used; ++u) {
                    const int32_t e = (*ids)[((size_t) l * n_pos + p) * shape.n_used + u];
                    if (e >= 0) {
                        routed = true;
                        if (std::find(seen.begin(), seen.end(), e) == seen.end()) {
                            seen.push_back(e);
                        }
                    }
                }
            }
            if (routed) {
                sum += (double) seen.size();
                counted += 1;
            }
        }
    }
    return counted ? sum / counted : 0;
}

} // namespace

int main(int argc, char ** argv) {
    const Args args = parse(argc, argv);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = args.ngl;
    llama_model * model = llama_model_load_from_file(args.model.c_str(), mp);
    if (!model) {
        fail("the model did not load");
    }
    const int n_minds = (int) args.minds.size();
    const uint32_t per = (uint32_t) (((args.window + args.steps + 64) + 255) / 256 * 256);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = per * (uint32_t) n_minds;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_seq_max       = (uint32_t) n_minds;
    cp.kv_unified      = false; // a stream per mind, as serving binds them
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv     = !args.cpu;
    cp.op_offload      = !args.cpu;
    cp.no_perf         = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fail("the context was refused");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);

    Shape shape;
    shape.n_layer = llama_model_n_layer(model);
    const std::string arch = meta_str(model, "general.architecture");
    shape.n_used = meta_int(model, arch + ".expert_used_count");
    shape.experts = llama_set_routing_capture(ctx, true) == LLAMA_ROUTING_CAPTURE_RECORDING && shape.n_used > 0;

    std::vector<Mind> minds((size_t) n_minds);
    const int32_t sample = std::min(args.window, 512); // her recent routing: the positions nearest her next step
    for (int m = 0; m < n_minds; ++m) {
        Mind & mind = minds[m];
        mind.tail = history_tail(args.minds[m], args.window);
        for (int at = 0; at < args.window; at += 512) {
            const int n = std::min(512, args.window - at);
            std::vector<llama_seq_id> seqs((size_t) n, m);
            std::vector<llama_pos> pos((size_t) n);
            for (int i = 0; i < n; ++i) {
                pos[i] = at + i;
            }
            decode(ctx, seqs, std::vector<llama_token>(mind.tail.begin() + at, mind.tail.begin() + at + n), pos, true);
        }
        mind.next = greedy(ctx, -1, n_vocab);
        mind.histogram = histogram_of(shape, routing(ctx, shape, m, args.window - sample, sample), sample);
        llama_synchronize(ctx);
        mind.state.resize(llama_state_seq_get_size(ctx, m));
        if (llama_state_seq_get_data(ctx, mind.state.data(), mind.state.size(), m) != mind.state.size()) {
            fail("her prefill state did not save");
        }
    }

    // Alone: each mind's steps by herself, then her prefill state restored so every case starts the same.
    for (int m = 0; m < n_minds; ++m) {
        Mind & mind = minds[m];
        llama_token tok = mind.next;
        for (int s = 0; s < args.steps; ++s) {
            mind.alone.push_back(tok);
            const int64_t t0 = ggml_time_us();
            decode(ctx, { m }, { tok }, { (llama_pos) (args.window + s) }, false);
            tok = greedy(ctx, 0, n_vocab);
            llama_synchronize(ctx);
            mind.alone_ms += (ggml_time_us() - t0) / 1000.0;
        }
        restore(ctx, mem, mind, m);
    }

    printf("model %s (%s), %d minds, window %d, %d steps, %s\n", args.model.c_str(), arch.c_str(), n_minds, args.window,
           args.steps, shape.experts ? "routing recorded" : "no experts routed: similarity and unions are 0");
    // Each pair runs `reps` times in rotation (every pair once, then again), so drift over the run spreads across pairs.
    struct Pair { int a, b; std::vector<double> ms; int same = 0; double unions = 0; };
    std::vector<Pair> pairs;
    for (int a = 0; a < n_minds; ++a) {
        for (int b = a + 1; b < n_minds; ++b) {
            pairs.push_back({ a, b, {}, 0, 0 });
        }
    }
    for (int rep = 0; rep < args.reps; ++rep) {
        for (Pair & pair : pairs) {
            const int a = pair.a, b = pair.b;
            llama_token ta = minds[a].next, tb = minds[b].next;
            double ms = 0;
            int same = 0;
            for (int s = 0; s < args.steps; ++s) {
                same += (ta == minds[a].alone[s]) + (tb == minds[b].alone[s]);
                const llama_pos p = (llama_pos) (args.window + s);
                const int64_t t0 = ggml_time_us();
                decode(ctx, { a, b }, { ta, tb }, { p, p }, false);
                ta = greedy(ctx, 0, n_vocab);
                tb = greedy(ctx, 1, n_vocab);
                llama_synchronize(ctx);
                ms += (ggml_time_us() - t0) / 1000.0;
            }
            pair.unions = union_per_layer(shape, routing(ctx, shape, a, args.window, args.steps),
                                          routing(ctx, shape, b, args.window, args.steps), args.steps);
            restore(ctx, mem, minds[a], a);
            restore(ctx, mem, minds[b], b);
            pair.ms.push_back(ms / args.steps);
            pair.same = rep == 0 ? same : std::min(pair.same, same);
        }
    }
    printf("| pair | routing cosine | distinct experts/layer/step | pair ms/step median [min, max] of %d | alone ms/step (mean of two) | pair tok/s at median | same tokens (worst rep) |\n", args.reps);
    printf("|------|---------------:|----------------------------:|------------------------------:|----------------------------:|-----------:|------------:|\n");
    for (Pair & pair : pairs) {
        std::sort(pair.ms.begin(), pair.ms.end());
        const double median = pair.ms[pair.ms.size() / 2];
        const double alone = (minds[pair.a].alone_ms + minds[pair.b].alone_ms) / (2.0 * args.steps);
        printf("| %d+%d | %.3f | %.2f | %.2f [%.2f, %.2f] | %.2f | %.1f | %d/%d |\n", pair.a, pair.b,
               cosine(minds[pair.a].histogram, minds[pair.b].histogram), pair.unions, median, pair.ms.front(), pair.ms.back(),
               alone, 2000.0 / median, pair.same, 2 * args.steps);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
