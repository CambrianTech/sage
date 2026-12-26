// Continuum: one compute serves a step's minds wherever their streams are (src/llama-kv-cache-step-view.cpp).
//
// Six minds share a context of six streams, each in her own sequence at her own depth, her K/V in storage this test
// maps for her (the block layer's role), two of them wearing their own adapter. The same teacher-forced tokens are
// decoded by arms that differ only in where the minds sit and how a step is submitted:
//   ALONE     the schedule's placements, each mind's token in a decode of its own: what her tokens compute with
//             nobody beside her;
//   IN PLACE  before every phase its minds are moved to streams 0..k-1 in sequence order (a move is a table entry)
//             and every other mind is parked, so each step is one compute reading the streams where they are;
//   VIEWED    the schedule's placements (apart, reversed, parked and bound elsewhere), each step one decode of all its
//             minds, and where the schedule says so nothing waits for the device between a decode and what follows;
//             run again with a kept graph per set of minds (llama_set_graph_slots), as serving runs.
// What this catches:
//   - a slot of the view reading another mind's pages, a row written at a slot's address in place of her stream's, a
//     mask built against the wrong stream, an adapter's delta on another mind's rows: VIEWED equals IN PLACE byte for
//     byte at every step, every mind's saved state (her K/V rows and her recurrent state) equals it byte for byte at
//     the end, and each sits ten times closer to ALONE than two minds sit to each other;
//   - a step split into one compute per mind again: every VIEWED decode submits exactly one graph;
//   - a slot left at a stream's old pages, or pointed when nothing changed: a page first reached mid-run, a member
//     parked and bound to another stream while the step shrinks and regrows, the same sequences bound to reversed
//     streams, two minds trading streams under a step whose streams stay the same, and a step read in place between
//     viewed ones each point exactly the slots whose stream or entries changed (`pointed`), and the same minds
//     stepping again point none;
//   - a slot pointed under work still reading the view: the step before the page is reached is never waited for, so
//     the pointing itself must wait (`waited`);
//   - a mind outside a step whose recurrent cell the step's graph moved, parked while it runs: her save waits for it
//     (the fences' receipt), and she continues exactly; where the memory is attention alone the step holds nothing of
//     hers and her save waits for nothing;
//   - a step writing a row of a mind it does not hold (an indexer's padded pools took the cache's lowest cells,
//     whoever's: llama_memory_hybrid_idx_context::kpool_pad_cells): every mind's saved state is byte for byte what
//     the steps in place wrote, though the two arms seat the minds on different streams;
//   - a mind bound before her first row bound over: the memory places the next mind elsewhere and, where a stream
//     views its mind's storage, refuses a load into hers (Codex, 2026-12-25);
//   - the view growing the graph's workspace: the compute buffers VIEWED holds equal IN PLACE's.
// Where the memory has no view (its K/V is not paged: the CPU, run with `-ngl 0 --device none`), VIEWED splits into
// runs of neighbouring streams and is held to the bound ALONE is held to: sequences whose ids follow each other on
// streams that do not (the reversed phase) were one compute reading the streams between them.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "continuum-fresh-adapter.h"
#include "continuum-lazy-memory.h"
#include "../src/llama-context.h" // device_fences(): how often a CPU access waited for the device
#include "../src/llama-ext.h"     // llama_get_memory_breakdown: the compute buffers an arm holds

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

static constexpr uint32_t STREAMS = 6;
static constexpr uint32_t WINDOW  = 768; // a stream's cells: three pages of 256 rows, so a mind crosses a page mid-run
static constexpr int      MINDS   = 6;
static constexpr uint32_t CHOSEN  = UINT32_MAX; // a place whose stream the memory chooses (llama_persona_bind)

// each mind's depth before the schedule: mind 0 ends five tokens short of her second page; minds 4 and 5 hold no row
static const uint32_t depth[MINDS] = { 250, 40, 100, 60, 0, 0 };

struct place {
    int          mind;
    llama_seq_id seq;
    uint32_t     stream;
};

struct phase_t {
    const char *       what;
    std::vector<place> places;  // before the phase: each named mind parked if she is bound, then bound here
    std::vector<int>   members; // the minds of every step, in sequence order
    uint32_t           steps;
    int                unread;  // the step after which VIEWED reads no logits and waits for nothing (-1: none)
    int                parks;   // a mind outside the steps, parked right after the first decode is submitted (-1: none)
    uint32_t           pointed; // the slots VIEWED points in the phase
};

static const std::vector<phase_t> schedule = {
    { "streams apart",                                      { { 0, 0, 0 }, { 1, 2, 2 }, { 2, 4, 4 }, { 3, 5, 5 } }, { 0, 1, 2 }, 5, -1, -1, 3 },
    { "a page first reached under work still in flight",    {},                                                  { 0, 1, 2 }, 3,  0, -1, 1 },
    { "the step shrinks; a mind outside it parked mid-run", {},                                                  { 0, 2 },    3, -1,  1, 1 },
    { "the parked mind on another stream, the step regrows", { { 1, 3, 1 } },                                    { 0, 1, 2 }, 3, -1, -1, 1 },
    { "the same sequences on reversed streams",             { { 0, 0, 4 }, { 1, 3, 2 }, { 2, 4, 0 } },            { 0, 1, 2 }, 3, -1, -1, 3 },
    { "four minds, streams out of order",                   {},                                                  { 0, 1, 2, 3 }, 3, -1, -1, 1 },
    { "two minds trade streams: the step's streams the same", { { 3, 3, 2 }, { 1, 5, 5 } },                       { 0, 3, 2, 1 }, 3, -1, -1, 2 },
    { "one mind, read in place between viewed steps",       {},                                                  { 1 },       2, -1, -1, 0 },
    { "the four again: nothing to point",                   {},                                                  { 0, 3, 2, 1 }, 2, -1, -1, 0 },
    { "two minds bound before their first row",             { { 4, 1, CHOSEN }, { 5, 2, CHOSEN } },              { 0, 4, 5, 3, 2, 1 }, 3, -1, -1, 5 },
};

enum class arm { alone, in_place, viewed, viewed_kept_graphs };

static const char * name_of(arm kind) {
    switch (kind) {
        case arm::alone:              return "ALONE";
        case arm::in_place:           return "IN PLACE";
        case arm::viewed:             return "VIEWED";
        case arm::viewed_kept_graphs: return "VIEWED, kept graphs";
    }
    return "";
}

static void require(bool condition, const char * what) {
    if (!condition) {
        fprintf(stderr, "step-view: FAILED: %s\n", what);
        std::exit(1);
    }
}

static float max_diff(const std::vector<float> & x, const std::vector<float> & y) {
    float d = 0.0f;
    for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
        d = std::max(d, std::fabs(x[i] - y[i]));
    }
    return d;
}

using step_key = std::tuple<size_t, uint32_t, int>; // phase, step, mind

struct arm_result {
    std::map<step_key, std::vector<float>> logits;
    std::vector<std::vector<uint8_t>>      state;         // each mind's saved state at the end
    llama_step_view_stats                  view   = {};
    uint64_t                               decodes = 0;   // decode calls of the schedule
    uint64_t                               graphs  = 0;   // graphs they submitted
    uint64_t                               save_waited = 0; // whether the mid-run park waited for the device
    size_t                                 compute_bytes = 0;
    size_t                                 context_bytes = 0;
    uint32_t                               page_rows = 0;
    std::vector<size_t>                    resident;      // each mind's storage in physical memory at the end
    bool                                   refused_bound_over = false;
    bool                                   placed_apart       = false;
};

static arm_result run_arm(const common_params & params, llama_model * model, arm kind, llama_adapter_lora * gene_a, llama_adapter_lora * gene_b) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max       = STREAMS;
    cparams.n_ctx           = STREAMS * WINDOW;
    cparams.n_batch         = 512;
    cparams.n_ubatch        = 512;
    cparams.kv_unified      = false;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; // V rows contiguous: what a paged cache needs
    cparams.no_perf         = false;
    llama_context * ctx = llama_init_from_model(model, cparams);
    require(ctx != nullptr, "a context");
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const bool viewed_arm = kind == arm::viewed || kind == arm::viewed_kept_graphs;
    if (kind == arm::viewed_kept_graphs) {
        llama_set_graph_slots(ctx, 4);
    }

    arm_result r;
    r.page_rows = llama_persona_page_rows(ctx);

    // the minds: her storage mapped by this test and attached before her first move, where the memory has storage
    struct mind_t {
        llama_persona *              persona = nullptr;
        std::unique_ptr<lazy_memory> storage;
        llama_seq_id                 seq     = 0;     // her sequence, by the schedule
        bool                         bound   = false;
        llama_pos                    pos     = 0;     // her next position
        std::vector<llama_adapter_lora *> genes;
        std::vector<float>                scales;
    };
    std::vector<mind_t> minds(MINDS);
    const size_t storage_bytes = llama_persona_storage_bytes(ctx);
    for (int m = 0; m < MINDS; ++m) {
        minds[m].persona = llama_persona_init(ctx, 0x5EED0 + (uint64_t) m, 1);
        require(minds[m].persona != nullptr, "a persona");
        if (storage_bytes > 0) {
            const size_t page = 1u << 16;
            minds[m].storage = std::make_unique<lazy_memory>((storage_bytes + page - 1) / page * page);
            require(minds[m].storage->at != nullptr, "her storage mapped");
            require(llama_persona_storage_attach(ctx, minds[m].persona, minds[m].storage->at, minds[m].storage->n) == 0, "her storage attached");
        }
    }
    minds[0].genes = { gene_a };
    minds[0].scales = { 1.0f };
    minds[2].genes = { gene_b };
    minds[2].scales = { 0.75f };

    auto park = [&](int m) {
        if (!minds[m].bound) {
            return;
        }
        require(llama_persona_save(ctx, minds[m].seq, minds[m].persona) == 0, "a mind parks");
        require(llama_set_seq_adapters_lora(ctx, minds[m].seq, nullptr, 0, nullptr) == 0, "her sequence names no set");
        minds[m].bound = false;
    };
    auto bind = [&](int m, llama_seq_id seq, uint32_t stream) {
        minds[m].seq = seq;
        const int32_t status = stream == CHOSEN ? llama_persona_bind(ctx, seq, minds[m].persona)
                                                : llama_persona_load(ctx, seq, stream, minds[m].persona);
        if (status != 0) {
            fprintf(stderr, "step-view: mind %d to sequence %d: %s\n", m, seq, llama_persona_status_name(status));
        }
        require(status == 0, "a mind binds");
        require(llama_set_seq_adapters_lora(ctx, seq, minds[m].genes.data(), minds[m].genes.size(), minds[m].scales.data()) == 0, "her sequence names her set");
        llama_set_graph_slot_key(ctx, seq, 100 + (uint64_t) m);
        minds[m].bound = true;
    };
    // each mind's own tokens, spread over the whole vocabulary: two minds one token deep must still differ (a model's
    // lowest ids can be tokens it never trained, all of one embedding: stories15M's bytes, the M5 2026-12-25)
    auto token_of = [&](int m, llama_pos pos) {
        return (llama_token) (1 + ((int64_t) pos * 7919 + (int64_t) (m + 1) * 104729) % (n_vocab - 1));
    };

    // every mind's history, in every arm the same way: alone on stream 0, then parked
    common_batch batch(ctx);
    const llama_seq_id first_seq[MINDS] = { 0, 2, 4, 5, 1, 2 };
    for (int m = 0; m < MINDS; ++m) {
        if (depth[m] == 0) {
            continue;
        }
        bind(m, first_seq[m], 0);
        batch.clear();
        for (uint32_t i = 0; i < depth[m]; ++i) {
            batch.add(token_of(m, (llama_pos) i), (llama_pos) i, minds[m].seq, false);
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "her history decodes");
        minds[m].pos = (llama_pos) depth[m];
        park(m);
    }

    const llama_device_fences & fences = ctx->device_fences();
    for (size_t ph = 0; ph < schedule.size(); ++ph) {
        const phase_t & phase = schedule[ph];
        const llama_step_view_stats view_before = llama_get_step_view_stats(ctx);
        const int32_t reused_before = llama_perf_context(ctx).n_reused;

        // where its minds sit
        for (const place & at : phase.places) {
            park(at.mind);
        }
        if (kind == arm::in_place) {
            for (int m = 0; m < MINDS; ++m) {
                park(m);
            }
            for (const place & at : phase.places) {
                minds[at.mind].seq = at.seq;
            }
            for (size_t j = 0; j < phase.members.size(); ++j) {
                bind(phase.members[j], minds[phase.members[j]].seq, (uint32_t) j);
            }
        } else {
            for (const place & at : phase.places) {
                bind(at.mind, at.seq, at.stream);
            }
        }
        if (ph + 1 == schedule.size() && kind != arm::in_place) {
            // the two minds that hold no row: the memory placed the second on a stream of her own, and a load into
            // the first's stream is refused
            llama_memory_i * memory = llama_get_memory(ctx);
            r.placed_apart = memory->seq_stream(minds[4].seq) != memory->seq_stream(minds[5].seq);
            llama_persona * late = llama_persona_init(ctx, 0x1A7E, 1);
            require(late != nullptr, "a persona");
            park(1); // frees sequence 5, and stream 5 with it
            r.refused_bound_over = llama_persona_load(ctx, 5, memory->seq_stream(minds[4].seq), late) != 0;
            llama_persona_free(late);
            bind(1, 5, 5);
        }
        for (size_t j = 1; j < phase.members.size(); ++j) {
            require(minds[phase.members[j - 1]].seq < minds[phase.members[j]].seq, "the schedule lists a step's minds in sequence order");
        }

        for (uint32_t g = 0; g < phase.steps; ++g) {
            const bool read = (int) g != phase.unread;
            auto keep = [&](int m, int32_t row) {
                if (read) {
                    const float * l = llama_get_logits_ith(ctx, row);
                    r.logits[{ ph, g, m }].assign(l, l + n_vocab);
                }
            };
            auto parks_now = [&]() {
                if (g != 0 || phase.parks < 0 || !minds[phase.parks].bound) {
                    return;
                }
                const uint64_t waits = fences.waits();
                park(phase.parks); // submitted, never waited for: the step's graph may still be moving her recurrent cell
                r.save_waited = fences.waits() - waits;
            };
            if (kind == arm::alone) {
                for (int m : phase.members) {
                    batch.clear();
                    batch.add(token_of(m, minds[m].pos), minds[m].pos, minds[m].seq, true);
                    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "a mind steps alone");
                    keep(m, 0);
                }
                parks_now();
            } else {
                batch.clear();
                for (int m : phase.members) {
                    batch.add(token_of(m, minds[m].pos), minds[m].pos, minds[m].seq, true);
                }
                const uint64_t graphs = llama_get_graphs_submitted(ctx);
                require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "the minds step together");
                r.graphs += llama_get_graphs_submitted(ctx) - graphs;
                r.decodes += 1;
                parks_now();
                for (size_t j = 0; j < phase.members.size(); ++j) {
                    keep(phase.members[j], (int32_t) j);
                }
            }
            for (int m : phase.members) {
                minds[m].pos += 1;
            }
        }

        const llama_step_view_stats view_after = llama_get_step_view_stats(ctx);
        const uint64_t pointed = view_after.pointed - view_before.pointed;
        fprintf(stderr, "step-view: %-20s %-52s viewed %llu of %u steps, pointed %llu, waited %llu, graphs reused %d\n", name_of(kind), phase.what,
                (unsigned long long) (view_after.steps - view_before.steps), phase.steps, (unsigned long long) pointed,
                (unsigned long long) (view_after.waited - view_before.waited), llama_perf_context(ctx).n_reused - reused_before);
        if (viewed_arm && r.page_rows > 0) {
            require(pointed == phase.pointed, "the phase pointed exactly the slots whose stream or entries changed");
        }
    }
    r.view = llama_get_step_view_stats(ctx);

    // what each mind holds now, read the same way in every arm: alone on stream 0
    for (int m = 0; m < MINDS; ++m) {
        park(m);
    }
    for (int m = 0; m < MINDS; ++m) {
        bind(m, 0, 0);
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
        require(llama_state_seq_get_data(ctx, state.data(), state.size(), 0) == state.size(), "her state is read");
        r.state.push_back(std::move(state));
        park(m);
        r.resident.push_back(minds[m].storage ? minds[m].storage->resident() : 0);
    }
    for (const auto & [type, held] : llama_get_memory_breakdown(ctx)) {
        r.compute_bytes += held.compute;
        r.context_bytes += held.context;
    }
    for (mind_t & mind : minds) {
        llama_persona_free(mind.persona);
    }
    llama_free(ctx);
    return r;
}

// Every mind of a step filling her last cell at once, and every mind's first token at once: the two ends where a step
// has the fewest cells to give an indexer's padded pools. What this catches: the padding asking for a cell when every
// new cell ends a pool and every stream is full (Codex on sage #219: four minds at the last cell of a pool of four
// aborted), or when no stream holds more than one; and a mind reading her neighbours. Mind 0 is decoded beside three
// minds, then beside three others, in the same shapes: her logits are the same bytes.
static void fill_together(const common_params & params, llama_model * model) {
    static constexpr int N = 4;
    static constexpr int CELLS = 256;
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<std::vector<float>> first[2];
    std::vector<std::vector<float>> last[2];
    for (int others = 0; others < 2; ++others) {
        auto cparams = common_context_params_to_llama(params);
        cparams.n_seq_max       = N;
        cparams.n_ctx           = N * CELLS;
        cparams.n_batch         = 1024;
        cparams.n_ubatch        = 1024;
        cparams.kv_unified      = false;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * ctx = llama_init_from_model(model, cparams);
        require(ctx != nullptr, "a context");
        common_batch batch(ctx);
        // every mind's tokens [from, to) in one decode, each mind's last logits kept; the others' contents differ by run
        auto step = [&](int from, int to, std::vector<std::vector<float>> & out) {
            batch.clear();
            for (int m = 0; m < N; ++m) {
                const int64_t who = m == 0 ? 1 : 1 + m + others * N;
                for (int i = from; i < to; ++i) {
                    batch.add((llama_token) (1 + ((int64_t) i * 7919 + who * 104729) % (n_vocab - 1)), i, m, i + 1 == to);
                }
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "minds fill their windows");
            for (int m = 0; m < N; ++m) {
                const float * l = llama_get_logits_ith(ctx, (m + 1) * (to - from) - 1);
                out.emplace_back(l, l + n_vocab);
            }
        };
        std::vector<std::vector<float>> middle;
        step(0, 1, first[others]);
        step(1, CELLS - 1, middle);
        step(CELLS - 1, CELLS, last[others]);
        llama_free(ctx);
    }
    for (const auto * at : { &first, &last }) {
        for (const auto & run : *at) {
            require(run.size() == N, "every mind's logits were read");
            for (const auto & logits : run) {
                require(logits.size() == (size_t) n_vocab, "a mind's logits are the vocabulary's width");
                require(std::all_of(logits.begin(), logits.end(), [](float l) { return std::isfinite(l); }), "a mind's logits are finite");
            }
        }
        const auto & one     = (*at)[0][0];
        const auto & two     = (*at)[1][0];
        const float  another = max_diff((*at)[0][1], (*at)[1][1]);
        fprintf(stderr, "step-view: %s together: %g beside others' contents, another mind there %g\n", at == &first ? "first cells" : "last cells", max_diff(one, two), another);
        require(another > 0.0f, "the minds beside her differ between the runs");
        require(std::memcmp(one.data(), two.data(), one.size() * sizeof(float)) == 0, "a mind's logits are the same bytes whoever is beside her");
    }
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), common_model_params_to_llama(params));
    require(model != nullptr, "a model (-m)");
    llama_adapter_lora * gene_a = fresh_adapter::make(model, params.model.path, 42, "step-view");
    llama_adapter_lora * gene_b = fresh_adapter::make(model, params.model.path, 7, "step-view");

    fill_together(params, model);

    const arm_result alone    = run_arm(params, model, arm::alone, gene_a, gene_b);
    const arm_result in_place = run_arm(params, model, arm::in_place, gene_a, gene_b);
    const arm_result viewed   = run_arm(params, model, arm::viewed, gene_a, gene_b);
    const arm_result kept     = run_arm(params, model, arm::viewed_kept_graphs, gene_a, gene_b);

    const bool has_view = viewed.page_rows > 0; // a paged cache reads a step through the view
    fprintf(stderr, "step-view: the memory %s (pages of %u rows)\n", has_view ? "has a step view" : "has no step view: streams apart split as before", viewed.page_rows);

    // every step, every mind: VIEWED against IN PLACE exactly, and both against ALONE within what two minds differ by
    float worst_alone = 0.0f;
    float nearest_minds = INFINITY;
    for (const auto & [key, want] : in_place.logits) {
        const auto & [ph, g, m] = key;
        const std::vector<float> & hers = alone.logits.at(key);
        require(std::all_of(hers.begin(), hers.end(), [](float x) { return std::isfinite(x); }), "her logits are finite");
        for (const auto & [other, theirs] : alone.logits) {
            if (std::get<0>(other) == ph && std::get<1>(other) == g && std::get<2>(other) != m) {
                const float apart = max_diff(hers, theirs);
                if (apart < nearest_minds) {
                    nearest_minds = apart;
                    fprintf(stderr, "step-view: phase %zu step %u: minds %d and %d are %g apart\n", ph, g, m, std::get<2>(other), apart);
                }
            }
        }
        for (const arm_result * got : { &viewed, &kept }) {
            const std::vector<float> & logits = got->logits.at(key);
            const bool same = logits.size() == want.size() && std::memcmp(logits.data(), want.data(), want.size() * sizeof(float)) == 0;
            if (has_view && !same) {
                fprintf(stderr, "step-view: phase %zu (%s) step %u mind %d: max|diff| %g from IN PLACE\n", ph, schedule[ph].what, g, m, max_diff(logits, want));
            }
            require(!has_view || same, "a step through the view computes what the step in place computes, byte for byte");
            worst_alone = std::max(worst_alone, max_diff(logits, hers));
        }
        worst_alone = std::max(worst_alone, max_diff(want, hers));
    }
    fprintf(stderr, "step-view: farthest from ALONE %g, two minds' nearest %g\n", worst_alone, nearest_minds);
    require(worst_alone * 10.0f < nearest_minds, "each mind's step beside others is her own step");

    if (has_view) {
        bool states_equal = true;
        for (int m = 0; m < MINDS; ++m) {
            for (const arm_result * got : { &viewed, &kept }) {
                const std::vector<uint8_t> & hers = got->state[m];
                const std::vector<uint8_t> & want = in_place.state[m];
                size_t differ = 0;
                size_t first  = 0;
                size_t last   = 0;
                for (size_t i = 0; i < std::min(hers.size(), want.size()); ++i) {
                    if (hers[i] != want[i]) {
                        first = differ++ == 0 ? i : first;
                        last  = i;
                    }
                }
                if (differ > 0 || hers.size() != want.size()) {
                    fprintf(stderr, "step-view: mind %d's state: %zu B against %zu B in place, %zu B differ, from %zu to %zu\n", m, hers.size(), want.size(), differ, first, last);
                    states_equal = false;
                }
            }
        }
        require(states_equal, "every mind's rows and recurrent state are what the steps in place wrote");
        for (const arm_result * got : { &viewed, &kept }) {
            require(got->graphs == got->decodes, "every step is one compute");
            require(got->view.waited >= 1, "a slot pointed under work still reading the view waits for it");
            require(got->compute_bytes == in_place.compute_bytes || got == &kept, "the view adds nothing to the graph's workspace");
        }
        require(in_place.view.steps == 0 && in_place.graphs == in_place.decodes, "streams in order are read in place, one compute");
        // a step's graph moves the recurrent cells between its own, hers among them; with attention alone it holds
        // nothing of hers, and her park waits for nothing
        const uint64_t moved = llama_model_is_hybrid(model) || llama_model_is_recurrent(model) ? 1 : 0;
        for (const arm_result * got : { &viewed, &kept }) {
            require(got->save_waited == moved, "a mind outside the step, parked while it runs, waits for it exactly when its graph moves her cell");
        }
    }
    // a stream of a paging cache views its mind's storage from her bind on, rows or none; a copying cache's stream
    // holds only rows, so a mind with none holds nothing there to bind over
    for (const arm_result * got : { &alone, &viewed, &kept }) {
        require(got->placed_apart, "a mind bound before her first row keeps her stream");
        require(got->refused_bound_over == has_view, "a load into her stream is refused exactly where the stream views her storage");
    }

    fprintf(stderr, "step-view: %llu decodes, %llu graphs; the view read %llu, pointed %llu slots, waited %llu; context %zu B, compute %zu B (in place %zu B)\n",
            (unsigned long long) viewed.decodes, (unsigned long long) viewed.graphs, (unsigned long long) viewed.view.steps,
            (unsigned long long) viewed.view.pointed, (unsigned long long) viewed.view.waited, viewed.context_bytes, viewed.compute_bytes,
            in_place.compute_bytes);
    for (int m = 0; m < MINDS; ++m) {
        fprintf(stderr, "step-view: mind %d holds %zu B of her storage in memory (in place %zu B)\n", m, viewed.resident[m], in_place.resident[m]);
    }

    llama_adapter_lora_free(gene_a);
    llama_adapter_lora_free(gene_b);
    llama_model_free(model);
    llama_backend_free();
    printf("step-view: OK\n");
    return 0;
}
