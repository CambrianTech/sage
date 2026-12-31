// The serving graph owner supplies the same labelled head and full-window memory
// metadata to the existing optimizer allocator. No decode, KV apply, or new trainer.
#include "llama-context.h"
#include "llama-model.h"
#include "llama-batch.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-walk.h"
#include <algorithm>
#include <limits>

// One graph the quote plans: its rows and where they end in the lesson, whether it commits, and (a walk's tile) how the
// walk trains it.
struct priced_step {
    uint32_t rows = 0;
    uint32_t end  = 0;
    bool commit   = false;
    uint32_t grad_from   = 0;
    bool surrogate       = false;
    bool state_surrogate = false;
};

// The tiles of a walk whose graphs differ in kind, as the walk trains them: the last (the widest window, nothing after
// it), the one before it (the widest that also carries the later tiles' gradient, over a trimmed mask) and the first,
// which commits. Every other tile is the middle kind over a shorter window.
static std::vector<priced_step> walk_steps(const llama_walk_plan & plan, bool recurrent) {
    std::vector<priced_step> steps;
    const llama_walk_run & run = plan.runs.back();
    const auto add = [&](size_t j, bool commit) {
        const llama_walk_chunk & c = plan.chunks[j];
        steps.push_back({ c.n, c.c0 + c.n, commit, c.grad_from, c.surrogate, recurrent && j + 1 < run.j1 });
    };
    if (run.j1 - run.j0 > 1) {
        add(run.j1 - 1, false);
    }
    if (run.j1 - run.j0 > 2) {
        add(run.j1 - 2, false);
    }
    add(run.j0, true);
    return steps;
}

// A measured graph is built from a reserved ubatch, whose rows carry no sequence (ubatch_reserve leaves seq_id null).
// The graph reads each row's sequence (its adapter set, its memory), so every row is the sequence the lesson runs on,
// its logits asked for where the live step it prices asks for them (the M5, 2026-11-29: the serving graph beside a
// retained learning graph left them null, and a stream naming her genes made the adapter grouping read seq_id[i][0]
// through null, SIGSEGV). Sequence 0 for every lesson priced the graph under sequence 0's adapter set: a lesson on
// another sequence that names her frozen genes trains a graph with their deltas, which no measure had built.
static void one_sequence(llama_ubatch & ubatch, uint32_t rows, bool logits, llama_seq_id seq) {
    // the reserved ubatch's one unique sequence is 0 (ubatch_reserve): rename it, with its index
    ubatch.seq_idx[ubatch.seq_id_unq[0]] = -1;
    ubatch.seq_id_unq[0] = seq;
    ubatch.seq_idx[seq] = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        ubatch.output[i] = logits;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i] = &ubatch.seq_id_unq[0];
    }
}

bool llama_context::opt_measure_memory(llama_seq_id seq, llama_opt_memory_callback callback, void * user_data, opt_measure_phase phases, ggml_backend_sched_t held, uint32_t reply_rows, uint32_t lesson_rows, uint32_t tile_rows) {
    if (!callback || !opt_shadow || opt_reply || !memory) {
        opt_failure = "learning preflight requires a selected shadow and an idle learning boundary";
        return false;
    }
    if (seq < 0 || (uint32_t) seq >= cparams.n_seq_max) {
        opt_failure = "learning preflight names a sequence outside the context";
        return false;
    }
    if (reply_rows > cparams.n_ctx_seq || lesson_rows > cparams.n_ctx_seq) {
        opt_failure = "reply geometry exceeds the served window";
        return false;
    }
    // a lesson holds its reply: attention priced at fewer rows than it trains would underprice it
    if (lesson_rows != 0 && lesson_rows < reply_rows) {
        opt_failure = "a lesson's rows are fewer than its reply's";
        return false;
    }
    synchronize();
    opt_measured_nodes = 0;
    const auto saved_cparams = cparams;
    const auto saved_outputs = n_outputs;
    struct restore {
        llama_cparams & params;
        llama_cparams saved;
        ggml_backend_sched_t sched;
        uint32_t & outputs;
        uint32_t saved_outputs;
        int32_t & pin_n;
        int32_t saved_pin_n;
        ~restore() { ggml_backend_sched_reset(sched); params = saved; outputs = saved_outputs; pin_n = saved_pin_n; }
    } guard{cparams, saved_cparams, sched.get(), n_outputs, saved_outputs, lived_routing.pin_n, lived_routing.pin_n};
    // Scope cleanup also invalidates reuse of scheduler-rewritten graph metadata.
    ggml_backend_sched_reset(sched.get());
    for (auto & res : gf_res_prev) { res->reset(); } // both result slots
    gf_res_prev_active = nullptr;
    cparams.training = true;
    // A TILE of the exact walk (IN-PROCESS-LEARNING.md, "Memory"): the graphs llama_opt_learn_step trains a reply of
    // `reply_rows`, ending a lesson of `lesson_rows`, with in tiles of `tile_rows` (walk_steps), and the most any of
    // them holds. A tile ends inside its unit and keeps nothing, so no second arena is priced beside it: it grows
    // into the scheduler serving already holds. Its host memory is the walk's own plan's (llama_walk_plan).
    const bool tile = phases == opt_measure_phase::tile;
    // AN IN-PLACE STEP (MIND-PARTS §8c, "Her shadow is a part of her unit"): her newest `reply_rows` rows labelled in an
    // ordinary decode at the end of a context of `lesson_rows`, reading her cache as serving does and committing in the
    // step: no walk, no accumulator, nothing retained after it, so no second arena beside it
    const bool in_place = phases == opt_measure_phase::in_place_step;
    cparams.walk_active = tile;
    if (lived_routing.capture && !in_place) {
        // a lesson replays the experts she served its rows with, an input and a blend in every expert layer
        // (llama_route_experts): the pin alone decides that shape, and nothing planned here reads the table
        lived_routing.pin_n = (int32_t) std::max(reply_rows, 1u);
    }
    std::vector<priced_step> steps;
    llama_walk_acc acc; // declared after the guard: unbound before the guard restores cparams
    const llama_memory_recurrent * recr = nullptr;
    size_t walk_host = 0;
    if (tile) {
        if (tile_rows == 0 || reply_rows < tile_rows) {
            opt_failure = "a tile's cost needs a tile no longer than its reply";
            return false;
        }
        if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
            recr = hybrid->get_mem_recr();
        } else {
            recr = dynamic_cast<llama_memory_recurrent *>(memory.get());
        }
        std::vector<llama_token> labels(lesson_rows, -1);
        std::fill(labels.end() - reply_rows, labels.end(), 0);
        auto plan = llama_walk_plan::of(labels, lesson_rows, tile_rows);
        plan.mark_exact(opt_walk_horizon_req);
        const uint32_t n_pos = plan.longest_run();
        const size_t kv = llama_walk_acc::acc_bytes(model.hparams, recr, n_pos);
        const size_t state = llama_walk_acc::state_bytes(recr);
        walk_host = plan.host_bytes(plan.stride_for(opt_walk_host_budget, kv, state), kv, state);
        const uint32_t run = lesson_rows - reply_rows; // the reply's first row: the accumulator's row 0
        // by shape only: a quote allocates one layer's untouched bytes, never her gradient memory (llama-walk.h)
        if (!acc.describe(model.hparams, recr, n_pos, run, cparams)) {
            opt_failure = "the walk's gradient accumulator could not be described to price a tile";
            return false;
        }
        cparams.walk_exact = true;
        cparams.n_batch = cparams.n_ubatch = tile_rows;
        steps = walk_steps(plan, recr != nullptr);
    }
    // Shape only: attention still sees the full served memory, without token cuts.
    if (!tile) {
        // General callers need both accumulation and commit live ranges. The explicit whole-reply graph API executes
        // one commit graph, even across node yields; it never executes the accumulation-only graph.
        const uint32_t rows = reply_rows ? reply_rows : cparams.n_ctx_seq;
        const uint32_t end  = lesson_rows ? lesson_rows : rows;
        if (phases != opt_measure_phase::whole_reply_commit && !in_place) {
            steps.push_back({ rows, end, false });
        }
        steps.push_back({ rows, end, true });
    }
    size_t max_nodes = graph_max_nodes();
    if (cparams.flash_attn && !cparams.fa_back_native) {
        max_nodes += (size_t) model.hparams.n_layer() * ggml_flash_attn_ext_back_n_nodes(opt_n_ctx_train, 0);
    }
    const int n_backends = ggml_backend_sched_get_n_backends(sched.get());
    size_t static_bytes = 0, host_bytes = 0;
    std::vector<size_t> sizes(n_backends, 0);
    // Her memory as a step of `rows` rows ending at `end` reads it: her lesson's when its length is stated, otherwise the
    // whole window. Null, with the reason said, where the memory cannot describe it.
    const auto planned = [&](uint32_t end, uint32_t rows) {
        auto view = memory->init_full_single_stream(lesson_rows ? llama_planned_step{ lesson_rows, end, rows } : llama_planned_step{});
        if (view && llama_memory_status_is_fail(view->get_status())) { view.reset(); }
        if (!view) { opt_failure = "cannot describe the served memory for learning preflight"; }
        return view;
    };
    // each measured step gets fresh metadata
    for (const priced_step & step : steps) {
        const uint32_t chunk = step.rows;
        const auto mctx = planned(step.end, step.rows);
        if (!mctx) { return false; }
        cparams.walk_grad_from       = step.grad_from;
        cparams.walk_surrogate       = step.surrogate;
        cparams.walk_state_surrogate = step.state_surrogate;
        llm_graph_result res(max_nodes);
        llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
        auto ubatch = balloc.ubatch_reserve(chunk, 1);
        std::vector<llama_token> labels(chunk, 0);
        ubatch.label = labels.data();
        // The live reply uses llama_batch_init's per-row weights (initially one).
        // Weighted loss can have different backend placement and staging than the
        // unweighted kernel, so measuring that other graph underprices host memory.
        std::vector<float> label_weights(chunk, 1.0f);
        ubatch.label_weight = label_weights.data();
        // a decode that learns publishes the logits of every labelled row; a tile publishes none (llama-walk.cpp)
        one_sequence(ubatch, chunk, !tile, seq);
        n_outputs = tile ? 0 : chunk;
        if (tile || in_place) {
            // where its rows sit in the lesson: the cached positions it reads, and a tile's taps
            for (uint32_t d = 0; d < ubatch.n_pos; ++d) {
                for (uint32_t i = 0; i < chunk; ++i) {
                    ubatch.pos[d*chunk + i] = (llama_pos) (step.end - chunk + i);
                }
            }
        }
        const auto params = graph_params(&res, ubatch, mctx.get(), graph_type());
        auto * graph = model.build_graph(params);
        // an architecture that names only some layers' outputs would hold the others whole, at a cost nothing says
        const uint32_t layers = model.hparams.n_layer();
        const uint32_t named  = graph && opt_params_base.checkpoint ? llm_graph_layers_named(graph, layers) : layers;
        if (named < layers) {
            opt_failure = "the recompute knows " + std::to_string(named) + " of the model's " + std::to_string(layers) + " layer outputs (llm_graph_is_layer_output)";
            return false;
        }
        bool ok = false;
        size_t step_static = 0, step_host = 0;
        std::vector<size_t> step_sizes(n_backends, 0);
        if (graph && !res.t_loss_slices.empty()) {
            if (tile && !acc.resolve_states(res, opt_failure)) {
                ggml_backend_sched_reset(sched.get());
                return false;
            }
            const size_t count = ggml_graph_size(graph);
            opt_measured_nodes = std::max(opt_measured_nodes, (size_t) ggml_graph_n_nodes(graph)); // its nodes, not its capacity (count)
            ggml_context_ptr opt_meta(ggml_init({4*count*ggml_tensor_overhead() +
                2*ggml_graph_overhead_custom(count, true), nullptr, true}));
            auto probe = ggml_opt_init(opt_params_base);
            ggml_opt_set_next_label_weights(probe, ubatch.label_weight != nullptr);
            ggml_opt_set_next_step(probe, step.commit, 1.0f, tile ? res.t_walk_surrogate : nullptr);
            ggml_opt_prepare_alloc_slices(probe, opt_meta.get(), graph, res.get_inp_tokens(),
                    res.t_loss_slices.data(), res.t_loss_slices.size());
            if (tile) {
                // the walk's taps, registered as a trained tile registers them: their gradients are the graph's too
                for (const auto & io : res.t_walk) {
                    if (io.tk) {
                        ggml_opt_accumulate_grad(probe, io.tk, io.ak);
                        ggml_opt_accumulate_grad(probe, io.tv, io.av);
                    }
                }
                for (size_t i = 0; i < res.t_walk_state.size(); ++i) {
                    const auto & ws = res.t_walk_state[i];
                    if (ws.tap) {
                        ggml_opt_accumulate_grad(probe, ws.tap, acc.gradient(i));
                    }
                }
            }
            ok = ggml_opt_measure_alloc(probe, true, &step_static, &step_host, step_sizes.data());
            if (!ok) { opt_failure = ggml_opt_refusal(probe); }
            ggml_opt_free(probe);
        } else {
            opt_failure = "learning preflight could not build the served labelled head";
        }
        ggml_backend_sched_reset(sched.get());
        if (!ok) { return false; }
        static_bytes = std::max(static_bytes, step_static);
        host_bytes = std::max(host_bytes, step_host);
        for (int i = 0; i < n_backends; ++i) { sizes[i] = std::max(sizes[i], step_sizes[i]); }
    }
    // A suspended backward graph retains its arena while a neighbour serves.
    // Price the second arena with the same scheduler planner, never a ratio.
    // A tile retains nothing: no second arena.
    cparams.training = false;
    if (!tile && !in_place) {
        llm_graph_result res(max_nodes);
        llama_batch_allocr serving_batch(model.hparams.n_pos_per_embd());
        const auto serving_tokens = std::min(saved_cparams.n_ubatch, saved_cparams.n_ctx_seq);
        auto ubatch = serving_batch.ubatch_reserve(serving_tokens, 1);
        // the neighbour that serves beside the retained graph is not known here: priced as her own sequence serving
        one_sequence(ubatch, serving_tokens, true, seq);
        n_outputs = serving_tokens;
        const auto mctx = planned(lesson_rows, serving_tokens);
        if (!mctx) { return false; }
        const auto params = graph_params(&res, ubatch, mctx.get(), graph_type());
        auto * graph = model.build_graph(params);
        if (!graph) {
            opt_failure = "cannot measure serving workspace beside the retained learning graph";
            return false;
        }
        if (const ggml_tensor * unsupported = ggml_backend_sched_unsupported_node(sched.get(), graph)) { // Continuum: refused, never the split's assert
            opt_failure = std::string("no backend computes the serving workspace's ") + ggml_op_desc(unsupported) + " " + unsupported->name;
            return false;
        }
        std::vector<size_t> serving(n_backends, 0);
        ggml_backend_sched_measure_graph(sched.get(), graph, serving.data());
        ggml_backend_sched_reset(sched.get());
        for (int i = 0; i < n_backends; ++i) {
            if (serving[i] > std::numeric_limits<size_t>::max() - sizes[i]) {
                opt_failure = "combined serving and learning workspace size overflow";
                return false;
            }
            sizes[i] += serving[i];
        }
    }
    cparams = saved_cparams;
    auto report = [&](ggml_backend_buffer_type_t buft, const char * kind, size_t bytes) {
        auto dev = ggml_backend_buft_get_device(buft);
        callback(opt_shadow, dev ? ggml_backend_dev_name(dev) : "host", ggml_backend_buft_name(buft),
                kind, bytes, ggml_backend_buft_is_host(buft), user_data);
    };
    report(ggml_backend_get_default_buffer_type(ggml_backend_sched_get_backend(sched.get(), 0)),
            "optimizer_static_required", static_bytes);
    report(ggml_backend_cpu_buffer_type(), "optimizer_host_required", host_bytes);
    if (tile) {
        report(ggml_backend_cpu_buffer_type(), "walk_host_required", walk_host);
    }
    for (int i = 0; i < n_backends; ++i) {
        // Backends sharing a buffer type share one gallocr allocation.
        if (std::find(backend_buft.begin(), backend_buft.begin() + i, backend_buft[i]) != backend_buft.begin() + i) { continue; }
        auto backend = ggml_backend_sched_get_backend(sched.get(), i);
        report(backend_buft[i], "shared_compute_required", sizes[i]);
        report(backend_buft[i], "shared_compute_held", ggml_backend_sched_get_buffer_size(held ? held : sched.get(), backend));
    }
    return true;
}

size_t llama_opt_measured_nodes(const llama_context * ctx) {
    return ctx ? ctx->opt_measured_graph_nodes() : 0;
}

bool llama_opt_measure_memory(llama_context * ctx, llama_seq_id seq, llama_opt_memory_callback callback, void * user_data) {
    return ctx && ctx->opt_measure_memory(seq, callback, user_data, llama_context::opt_measure_phase::accumulation_and_commit);
}
