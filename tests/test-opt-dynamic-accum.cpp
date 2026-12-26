// what this catches: ggml-opt with graphs built per step (ggml_opt_prepare_alloc, the path
// llama_context's training takes) must start every optimizer period from ZERO gradient
// accumulators. Each step here is SGD on loss = sum(w * x), so its gradient is x and each
// step moves w by exactly -lr * x. If the accumulators carried the previous period's gradient,
// the second step would move w by -2 lr x, the third by -3 lr x.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static const float LR = 0.125f;
static const float X  = 2.0f;

static ggml_opt_optimizer_params sgd_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.sgd.alpha = LR;
    p.sgd.wd    = 0.0f;
    return p;
}

static ggml_opt_optimizer_params adam_pars(void *) {
    auto p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = LR;
    p.adamw.wd = 0.0f;
    return p;
}

static void run(int32_t opt_period, bool test_residency_gate = false, bool refuse_host = false, bool test_measurement = false, int graph_nodes = 0, bool use_gpu = false, bool adam = false, bool staged_measurement = false) {
    // by type, not ggml_backend_cpu_init: in a dynamically loaded backend build (CI) the CPU
    // backend is its own library
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu != nullptr);
    ggml_backend_t gpu = use_gpu ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr) : nullptr;
    CHECK(!use_gpu || gpu);
    ggml_backend_t backends[] = { gpu ? gpu : cpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, gpu ? 2 : 1, GGML_DEFAULT_GRAPH_SIZE, false, true);

    ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(sp);
    ggml_tensor * w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(w, "weight");
    ggml_set_param(w);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, gpu ? gpu : cpu);
    float w_now = 1.0f;
    ggml_backend_tensor_set(w, &w_now, 0, sizeof(float));

    ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    params.optimizer    = adam ? GGML_OPT_OPTIMIZER_TYPE_ADAMW : GGML_OPT_OPTIMIZER_TYPE_SGD;
    params.get_opt_pars = adam ? adam_pars : sgd_pars;
    params.opt_period   = opt_period;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params); // no ctx_compute: graphs are built per step
    ggml_opt_result_t  result  = ggml_opt_result_init();
    struct gate_state { bool allow = false; size_t measured = 0; bool refuse_host; bool host_seen = false; } gate{false, 0, refuse_host};
    if (test_residency_gate) {
        ggml_opt_set_static_allocation_callback(opt_ctx, [](ggml_backend_buffer_type_t,
                const char * kind, size_t bytes, void * data) {
            auto & gate = *static_cast<gate_state *>(data);
            if (strcmp(kind, "optimizer_static") == 0) { gate.measured = bytes; }
            if (strcmp(kind, "optimizer_host") == 0) { gate.host_seen = true; }
            return gate.allow || (gate.refuse_host && strcmp(kind, "optimizer_static") == 0);
        }, &gate);
    }


    bool measured_once = false;
    bool cancelled_measurement = false;
    bool cancelled_preparation = false;
    bool cancelled_checkpoint = false;
    size_t measured_static = 0, measured_host = 0;
    std::vector<size_t> measured_graph(ggml_backend_sched_get_n_backends(sched), 0);
    const int n_evals = 3 * opt_period;
    for (int i = 0; i < n_evals; ++i) {
        ggml_init_params cp = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
        ggml_context * ctx_compute = ggml_init(cp);
        ggml_tensor * x   = ggml_new_tensor_1d(ctx_compute, GGML_TYPE_F32, 1);
        ggml_tensor * out = ggml_mul(ctx_compute, w, x);
        ggml_cgraph * gf  = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(gf, out);
        if (test_measurement && !measured_once) {
            // The real optimizer graph must be measurable before either residency owner
            // allocates, then a rebuilt graph must allocate exactly the reported bytes.
            auto probe = ggml_opt_init(params);
            ggml_opt_prepare_alloc(probe, ctx_compute, gf, x, out);
            std::vector<size_t> held(measured_graph.size());
            for (size_t b = 0; b < held.size(); ++b) {
                held[b] = ggml_backend_sched_get_buffer_size(sched, backends[b]);
            }
            auto check_held = [&]() {
                for (size_t b = 0; b < held.size(); ++b) {
                    CHECK(ggml_backend_sched_get_buffer_size(sched, backends[b]) == held[b]);
                }
            };
            if (staged_measurement) {
                CHECK(ggml_opt_measure_prepare(probe, true));
                check_held();
                CHECK(!ggml_opt_alloc(probe, true));
                float unchanged = 0;
                ggml_backend_tensor_get(w, &unchanged, 0, sizeof(unchanged));
                CHECK(unchanged == w_now);
                size_t prepared_owned = 0;
                ggml_opt_visit_owned_buffers(probe, [](ggml_backend_buffer_t b, const char *, void * data) {
                    *static_cast<size_t *>(data) += ggml_backend_buffer_get_size(b);
                }, &prepared_owned);
                CHECK(prepared_owned == 0);
                if (!cancelled_measurement) {
                    ggml_opt_free(probe);
                    ggml_free(ctx_compute);
                    check_held();
                    ggml_backend_tensor_get(w, &unchanged, 0, sizeof(unchanged));
                    CHECK(unchanged == w_now);
                    cancelled_measurement = true;
                    --i;
                    continue;
                }
                CHECK(!ggml_opt_measure_prepare(probe, true));
                CHECK(!ggml_opt_measure_alloc(probe, false, &measured_static, &measured_host, measured_graph.data()));
            }
            CHECK(ggml_opt_measure_alloc(probe, true, &measured_static, &measured_host, measured_graph.data()));
            CHECK(ggml_opt_refusal(probe)[0] == '\0');
            CHECK(!ggml_opt_measure_alloc(probe, true, &measured_static, &measured_host, measured_graph.data()));
            CHECK(measured_static > 0 && measured_host > 0 && measured_graph[0] > 0);
            check_held();
            size_t owned = 0;
            ggml_opt_visit_owned_buffers(probe, [](ggml_backend_buffer_t b, const char *, void * data) {
                *static_cast<size_t *>(data) += ggml_backend_buffer_get_size(b);
            }, &owned);
            CHECK(owned == 0);
            CHECK(!ggml_opt_alloc(probe, true)); // no reuse of a dry, rewritten graph
            float unchanged = 0;
            ggml_backend_tensor_get(w, &unchanged, 0, sizeof(unchanged));
            CHECK(unchanged == w_now);
            ggml_opt_free(probe);
            ggml_free(ctx_compute);
            measured_once = true;
            --i;
            continue;
        }
        ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, x, out);
        if (test_residency_gate && !gate.allow) {
            // What this catches: denied residency is measured by the real allocator before
            // any optimizer buffer allocation, and re-preparing after admission is usable.
            CHECK(!ggml_opt_alloc(opt_ctx, true));
            CHECK(gate.measured > 0);
            CHECK(!refuse_host || gate.host_seen);
            size_t allocated = 0;
            ggml_opt_visit_owned_buffers(opt_ctx, [](ggml_backend_buffer_t b, const char *, void * data) {
                *static_cast<size_t *>(data) += ggml_backend_buffer_get_size(b);
            }, &allocated);
            CHECK(allocated == 0);
            // what this catches: a lesson cancelled after its graph was refused (the M5, 2026-12-10, three serving
            // cores lost to SIGSEGV in ggml_graph_reset): the reset finds no graph to write zeros through
            ggml_opt_reset(opt_ctx, false);
            gate.allow = true;
            ggml_free(ctx_compute);
            --i;
            continue;
        }
        if (graph_nodes > 0) {
            CHECK(ggml_opt_alloc_begin(opt_ctx, true));
            CHECK(!ggml_opt_alloc_begin(opt_ctx, true));
            CHECK(!ggml_opt_alloc(opt_ctx, false));
            CHECK(!ggml_opt_can_prepare_restore(opt_ctx));
            float held;
            ggml_backend_tensor_get(w, &held, 0, sizeof(held));
            CHECK(held == w_now);
            if (!cancelled_preparation || (i == opt_period && !cancelled_checkpoint)) {
                const bool committed_boundary = i == opt_period;
                CHECK(ggml_opt_alloc_cancel(opt_ctx));
                CHECK(!ggml_opt_alloc_cancel(opt_ctx));
                if (committed_boundary) {
                    FILE * checkpoint = tmpfile();
                    CHECK(checkpoint);
                    CHECK(ggml_opt_state_write(opt_ctx, checkpoint, "prepared-cancel"));
                    fclose(checkpoint);
                    cancelled_checkpoint = true;
                }
                cancelled_preparation = true;
                ggml_free(ctx_compute);
                --i;
                continue;
            }
        }
        CHECK(ggml_opt_alloc(opt_ctx, true));
        if (test_measurement && i == 0) {
            struct sizes { size_t device = 0; size_t host = 0; } actual;
            ggml_opt_visit_owned_buffers(opt_ctx, [](ggml_backend_buffer_t b, const char * kind, void * data) {
                auto & actual = *static_cast<sizes *>(data);
                (strcmp(kind, "optimizer_static") == 0 ? actual.device : actual.host) += ggml_backend_buffer_get_size(b);
            }, &actual);
            CHECK(actual.device == measured_static && actual.host == measured_host);
            for (size_t b = 0; b < measured_graph.size(); ++b) {
                CHECK(ggml_backend_sched_get_buffer_size(sched, backends[b]) == measured_graph[b]);
            }
        }
        if (test_residency_gate) {
            size_t allocated = 0;
            ggml_opt_visit_owned_buffers(opt_ctx, [](ggml_backend_buffer_t b, const char * kind, void * data) {
                if (strcmp(kind, "optimizer_static") == 0) { *static_cast<size_t *>(data) = ggml_backend_buffer_get_size(b); }
            }, &allocated);
            CHECK(allocated == gate.measured);
        }
        ggml_backend_tensor_set(x, &X, 0, sizeof(float));
        if (graph_nodes > 0) {
            const auto before = ggml_opt_committed_steps(opt_ctx);
            bool complete = false;
            int calls = 0;
            do {
                CHECK(++calls < 1000);
                CHECK(ggml_opt_eval_step(opt_ctx, result, graph_nodes, &complete) == GGML_STATUS_SUCCESS);
                if (!complete) { CHECK(ggml_opt_committed_steps(opt_ctx) == before); }
            } while (!complete);
            CHECK(calls > 1);
            CHECK(ggml_opt_committed_steps(opt_ctx) == before + ((i + 1) % opt_period == 0));
        } else {
            ggml_opt_eval(opt_ctx, result);
        }
        ggml_free(ctx_compute);

        float w_after;
        ggml_backend_tensor_get(w, &w_after, 0, sizeof(float));
        if ((i + 1) % opt_period == 0) {
            // one period = opt_period evals of gradient X each, scaled by nothing (LOSS_TYPE_SUM)
            const float expected = w_now - (adam ? LR : LR * X * opt_period);
            if (std::fabs(w_after - expected) > 1e-6f) {
                fprintf(stderr, "opt_period %d, step %d: w moved to %f, expected %f (from %f)\n",
                        opt_period, (i + 1) / opt_period, w_after, expected, w_now);
                exit(1);
            }
            w_now = w_after;
        } else {
            CHECK(std::fabs(w_after - w_now) < 1e-7f && "no update inside a period");
        }
    }

    ggml_opt_result_free(result);
    ggml_opt_free(opt_ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_static);
    ggml_backend_sched_free(sched);
    if (gpu) { ggml_backend_free(gpu); }
    ggml_backend_free(cpu);
}

// what this catches: ggml_opt_set_next_step, the training walk's one-step-per-window period.
// Three graphs on loss = sum(w * x): the first two only accumulate, at weights 0.5 and 0.25,
// the second with an extra term 3 * w * x; the third (weight 1) takes the step. So the step
// is SGD on (0.5 + 0.25 + 3 + 1) * x. Each graph's x is a GRAD leaf, whose gradient (the
// weight times w, plus 3 w in the second) must read back after its eval; a following period
// starts from zero.
// The learner's state as ggml_opt_state_write gives it, or empty when the write is refused.
static std::vector<uint8_t> saved_state(ggml_opt_context_t opt_ctx) {
    std::vector<uint8_t> bytes;
    FILE * file = tmpfile();
    CHECK(file);
    if (ggml_opt_state_write(opt_ctx, file, "revoked-reply")) {
        bytes.resize((size_t) ftell(file));
        rewind(file);
        CHECK(fread(bytes.data(), 1, bytes.size(), file) == bytes.size());
    }
    fclose(file);
    return bytes;
}

// revoke_after_commit, what this catches (the 5090, 2026-12-10 22:48Z, two seats refused their save after one learned
// step each): a completed update that can no longer be saved once a later reply accumulated a gradient and was
// revoked. After the first period's step her state is written; the second period's first graph only accumulates and
// is revoked (ggml_opt_reset, gradients only); her state must then write again, and the period after it steps as from a
// clean optimizer.
static void run_manual(bool abandon_first_chunk = false, bool revoke_after_commit = false) {
    // by type, not ggml_backend_cpu_init: in a dynamically loaded backend build (CI) the CPU
    // backend is its own library
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu != nullptr);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);

    ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(sp);
    ggml_tensor * w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_param(w);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, cpu);
    float w_now = 1.0f;
    ggml_backend_tensor_set(w, &w_now, 0, sizeof(float));

    ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    params.optimizer    = GGML_OPT_OPTIMIZER_TYPE_SGD;
    params.get_opt_pars = sgd_pars;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    // cross-entropy over 2 classes of logits [w x, 0] with label class 0:
    // dCE/dlogit0 = softmax0 - 1, so d/dw = (s0 - 1) x and d/dx = (s0 - 1) w
    const float scales[3] = { 0.5f, 0.25f, 1.0f };
    std::vector<uint8_t> committed;
    for (int period = 0; period < 2; ++period) {
        float expected_grad_w = 0.0f;
        for (int k = 0; k < 3; ++k) {
            ggml_init_params cp = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
            ggml_context * ctx_compute = ggml_init(cp);
            ggml_tensor * x = ggml_new_tensor_1d(ctx_compute, GGML_TYPE_F32, 1);
            ggml_set_input(x);
            ggml_set_grad(x);
            ggml_tensor * z      = ggml_new_tensor_2d(ctx_compute, GGML_TYPE_F32, 1, 1);
            ggml_set_input(z);
            ggml_tensor * wx     = ggml_reshape_2d(ctx_compute, ggml_mul(ctx_compute, w, x), 1, 1);
            ggml_tensor * logits = ggml_concat(ctx_compute, wx, z, 0); // [2, 1]
            ggml_tensor * extra  = k == 1 ? ggml_scale(ctx_compute, ggml_sum(ctx_compute, ggml_mul(ctx_compute, w, x)), 3.0f) : nullptr;
            ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
            ggml_build_forward_expand(gf, logits);
            if (extra) {
                ggml_build_forward_expand(gf, extra);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, x, logits);
            ggml_opt_set_next_step(opt_ctx, /*period_end =*/ k == 2, scales[k], extra);
            CHECK(ggml_opt_alloc(opt_ctx, true));
            ggml_backend_tensor_set(x, &X, 0, sizeof(float));
            const float zero = 0.0f, one = 1.0f;
            ggml_backend_tensor_set(z, &zero, 0, sizeof(float));
            ggml_tensor * labels = ggml_opt_labels(opt_ctx);
            ggml_backend_tensor_set(labels, &one, 0, sizeof(float));
            ggml_backend_tensor_set(labels, &zero, sizeof(float), sizeof(float));
            ggml_opt_eval(opt_ctx, nullptr);

            const float s0 = 1.0f / (1.0f + std::exp(-w_now * X));
            const float dlogit = scales[k] * (s0 - 1.0f);
            const float dx = dlogit * w_now + (k == 1 ? 3.0f * w_now : 0.0f);
            expected_grad_w += dlogit * X + (k == 1 ? 3.0f * X : 0.0f);
            ggml_tensor * gx = ggml_opt_leaf_grad(opt_ctx, x);
            CHECK(gx != nullptr && "a GRAD leaf's gradient reads back after the eval");
            float gx_val;
            ggml_backend_tensor_get(gx, &gx_val, 0, sizeof(float));
            if (std::fabs(gx_val - dx) > 1e-5f) {
                fprintf(stderr, "period %d graph %d: dL/dx %f, expected %f\n", period, k, gx_val, dx);
                exit(1);
            }
            // What this catches: revoking a partial live reply clears only its accumulated
            // gradients, and the next complete period must match a clean optimizer.
            if (abandon_first_chunk && period == 0 && k == 0) {
                ggml_opt_reset(opt_ctx, false);
                expected_grad_w = 0.0f;
            }
            if (revoke_after_commit && period == 0 && k == 2) {
                committed = saved_state(opt_ctx);
                CHECK(!committed.empty() && "a completed update is savable");
            }
            if (revoke_after_commit && period == 1 && k == 0) {
                CHECK(saved_state(opt_ctx).empty() && "a gradient accumulated past the update is not a state to save");
                ggml_opt_reset(opt_ctx, false);
                expected_grad_w = 0.0f;
                // the same state but for her spent gradient, which the write holds and the next period zeroes
                CHECK(saved_state(opt_ctx).size() == committed.size() && "revoking the reply leaves her last update savable");
            }
            ggml_free(ctx_compute);

            float w_after;
            ggml_backend_tensor_get(w, &w_after, 0, sizeof(float));
            if (k < 2) {
                CHECK(std::fabs(w_after - w_now) < 1e-7f && "no step before the period ends");
            } else {
                const float expected = w_now - LR * expected_grad_w;
                if (std::fabs(w_after - expected) > 1e-5f) {
                    fprintf(stderr, "period %d: w moved to %f, expected %f (from %f)\n", period, w_after, expected, w_now);
                    exit(1);
                }
                w_now = w_after;
            }
        }
    }

    ggml_opt_free(opt_ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_static);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

// what this catches: an update whose gradient is not finite, or is finite and overflows when AdamW squares it, left in
// the parameters or the moments (the M5, 2026-12-17: every tensor of a shadow NaN at its first step). Refused, it leaves
// the weight, both moments and the step count bit for bit as they were, her last update still savable, and the next
// good update lands where it does for a learner that never met the bad ones.
//
// Two parameters learn: `w`, whose gradient is each evaluation's x, and `u`, whose gradient is always 1, so an undone
// update must also put back a tensor that was itself fine. An update takes `period` evaluations; one bad gradient in
// any of them drops them all.
static void run_update_undone(bool use_gpu) {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu = use_gpu ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr) : nullptr;
    CHECK(cpu && (!use_gpu || gpu));
    ggml_backend_t backends[] = { gpu ? gpu : cpu, cpu };
    using weights = std::array<float, 2>;

    auto learn = [&](int period, std::vector<float> xs) {
        CHECK(xs.size() % period == 0);
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, gpu ? 2 : 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
        ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_static = ggml_init(sp);
        ggml_tensor * w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
        ggml_tensor * u = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
        ggml_set_name(w, "w");
        ggml_set_name(u, "u");
        ggml_set_param(w);
        ggml_set_param(u);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, backends[0]);
        auto read = [&]() {
            weights at;
            ggml_backend_tensor_get(w, &at[0], 0, sizeof(float));
            ggml_backend_tensor_get(u, &at[1], 0, sizeof(float));
            return at;
        };
        weights now = { 1.0f, 1.0f };
        ggml_backend_tensor_set(w, &now[0], 0, sizeof(float));
        ggml_backend_tensor_set(u, &now[1], 0, sizeof(float));
        ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
        params.optimizer    = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        params.get_opt_pars = adam_pars;
        params.opt_period   = period;
        ggml_opt_context_t opt_ctx = ggml_opt_init(params);
        bool committed = false, good = true;
        for (size_t at = 0; at < xs.size(); ++at) {
            const float x_val = xs[at];
            ggml_init_params cp = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
            ggml_context * ctx_compute = ggml_init(cp);
            ggml_tensor * x   = ggml_new_tensor_1d(ctx_compute, GGML_TYPE_F32, 1);
            ggml_tensor * out = ggml_add(ctx_compute, ggml_mul(ctx_compute, w, x), u);
            ggml_cgraph * gf  = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
            ggml_build_forward_expand(gf, out);
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, x, out);
            CHECK(ggml_opt_alloc(opt_ctx, true));
            ggml_backend_tensor_set(x, &x_val, 0, sizeof(float));
            const int64_t steps = ggml_opt_committed_steps(opt_ctx);
            ggml_opt_eval(opt_ctx, nullptr);
            ggml_free(ctx_compute);
            good = (at % period == 0 || good) && std::isfinite(x_val) && std::isfinite(x_val * x_val);
            const bool    ends  = (at + 1) % period == 0;
            const weights after = read();
            const bool    moved = memcmp(&after, &now, sizeof(after)) != 0;
            if ((ggml_opt_refusal(opt_ctx)[0] != '\0') != (ends && !good) || moved != (ends && good)) {
                fprintf(stderr, "period %d, evaluation %zu, gradient %g: w %g -> %g, u %g -> %g, refusal \"%s\"\n", period, at, x_val,
                        now[0], after[0], now[1], after[1], ggml_opt_refusal(opt_ctx));
                exit(1);
            }
            CHECK(ggml_opt_update_undone(opt_ctx) == (ends && !good));
            CHECK(ggml_opt_committed_steps(opt_ctx) == steps + (ends && good));
            committed = committed || (ends && good);
            // only a completed update is a state to save, and an undone one leaves the last savable
            if (ends) { CHECK(saved_state(opt_ctx).empty() == !committed); }
            now = after;
        }
        ggml_opt_free(opt_ctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx_static);
        ggml_backend_sched_free(sched);
        return now;
    };
    // the moments and the step count are those of the good updates alone, or the next good one would land elsewhere
    auto same = [&](int period, std::vector<float> clean, std::vector<float> met) {
        const weights a = learn(period, clean), b = learn(period, met);
        CHECK(memcmp(&a, &b, sizeof(a)) == 0 && "a learner that met bad updates stands where one that did not does");
    };
    same(1, { 2.0f, 3.0f, -1.0f }, { 2.0f, NAN, 3.0f, 1e25f, INFINITY, -1.0f });
    same(1, { 2.0f, 3.0f },        { NAN, 2.0f, 3.0f });   // the very first update: nothing was ever committed
    same(1, { 2.0f, 3.0f },        { 1e25f, 2.0f, 3.0f });
    same(2, { 2.0f, 3.0f, -1.0f, 4.0f }, { 2.0f, 3.0f, 1.0f, NAN, -1.0f, 4.0f });   // the second evaluation of a period
    same(2, { 2.0f, 3.0f, -1.0f, 4.0f }, { 2.0f, 3.0f, 1.0f, 1e25f, -1.0f, 4.0f });
    same(2, { 2.0f, 3.0f },              { NAN, 1.0f, 2.0f, 3.0f });                // the first one, in the first period
    if (gpu) { ggml_backend_free(gpu); }
    ggml_backend_free(cpu);
    printf("PASS an update that is not finite is undone whole (%s)\n", use_gpu ? "gpu" : "cpu");
}

// what this catches: the CPU backend refusing the learn graph's loss. The loss labels each row by index (I32), with
// per-row weights; upstream's supports_op takes only F32 inputs for it (#33190), so on a node whose learn graph runs
// on the CPU no backend took the node and the scheduler aborted (IntelMac, 2026-12-10, continuum card c03134d0).
static void run_cpu_takes_the_indexed_loss() {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr);
    ggml_init_params cp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * logits  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 3);
    ggml_tensor * one_hot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 3);
    ggml_tensor * indexed = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    ggml_tensor * weights = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    ggml_tensor * grad    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    CHECK(ggml_backend_supports_op(cpu, ggml_cross_entropy_loss(ctx, logits, one_hot)));
    CHECK(ggml_backend_supports_op(cpu, ggml_cross_entropy_loss(ctx, logits, indexed)));
    CHECK(ggml_backend_supports_op(cpu, ggml_cross_entropy_loss_weighted(ctx, logits, indexed, weights)));
    CHECK(ggml_backend_supports_op(cpu, ggml_cross_entropy_loss_back(ctx, grad, logits, one_hot)));
    CHECK(ggml_backend_supports_op(cpu, ggml_cross_entropy_loss_back(ctx, grad, logits, indexed)));
    // a label layout the kernels assert against is refused here, where the scheduler can place it, never taken and
    // aborted in the kernel: one-hot rows read through a transpose are not dense
    ggml_tensor * strided = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 8));
    CHECK(!ggml_backend_supports_op(cpu, ggml_cross_entropy_loss(ctx, logits, strided)));
    CHECK(!ggml_backend_supports_op(cpu, ggml_cross_entropy_loss_back(ctx, grad, logits, strided)));
    ggml_free(ctx);
    ggml_backend_free(cpu);
    printf("PASS the CPU backend takes the loss labelled by index, weighted or not, and its backward; refuses strided labels\n");
}

static void run_out_prod_broadcast(ggml_type type, bool transpose) {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr);
    ggml_init_params cp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 2, 2, 2);
    ggml_tensor * a = ggml_cast(ctx, input, type);
    ggml_tensor * decoded = ggml_cast(ctx, a, GGML_TYPE_F32);
    ggml_tensor * b_storage = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, transpose ? 2 : 1, transpose ? 1 : 2, 4, 4);
    ggml_tensor * b = transpose ? ggml_transpose(ctx, b_storage) : b_storage;
    ggml_tensor * out = ggml_out_prod(ctx, a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_build_forward_expand(graph, decoded);
    CHECK(ggml_backend_supports_op(cpu, out));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    float av[32 * 2 * 2 * 2], bv[2 * 4 * 4];
    for (int batch = 0; batch < 4; ++batch) {
        for (int row = 0; row < 2; ++row) {
            for (int x = 0; x < 32; ++x) {
                av[(batch * 2 + row) * 32 + x] = float((batch + 1) * (row + 1));
            }
        }
    }
    for (int batch = 0; batch < 16; ++batch) {
        bv[batch * 2] = float(batch + 1);
        bv[batch * 2 + 1] = -float(batch + 2);
    }
    ggml_backend_tensor_set(input, av, 0, sizeof(av));
    ggml_backend_tensor_set(b_storage, bv, 0, sizeof(bv));
    CHECK(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    float actual[32 * 4 * 4];
    ggml_backend_tensor_get(out, actual, 0, sizeof(actual));
    ggml_backend_tensor_get(decoded, av, 0, sizeof(av));
    for (int z = 0; z < 4; ++z) {
        for (int y = 0; y < 4; ++y) {
            const int a_batch = (z / 2) * 2 + y / 2;
            const int b_batch = z * 4 + y;
            for (int x = 0; x < 32; ++x) {
                const float expected = av[a_batch * 64 + x] * bv[b_batch * 2]
                    + av[a_batch * 64 + 32 + x] * bv[b_batch * 2 + 1];
                if (std::fabs(actual[b_batch * 32 + x] - expected) >= 1e-4f) {
                    fprintf(stderr, "out_prod type=%s transpose=%d y=%d z=%d actual=%g expected=%g\n",
                            ggml_type_name(type), transpose, y, z, actual[b_batch * 32 + x], expected);
                }
                CHECK(std::fabs(actual[b_batch * 32 + x] - expected) < 1e-4f);
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

static void run_cache_view_gradient(ggml_type type) {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * storage = ggml_init(sp);
    ggml_tensor * weights = ggml_new_tensor_2d(storage, GGML_TYPE_F32, 32, 1);
    ggml_tensor * cache = ggml_new_tensor_2d(storage, type, 32, 4);
    ggml_set_param(weights);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(storage, cpu);
    float values[32];
    for (float & value : values) { value = 1.0f; }
    ggml_backend_tensor_set(weights, values, 0, sizeof(values));
    ggml_backend_tensor_memset(cache, 0, 0, ggml_nbytes(cache));
    ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    params.optimizer = GGML_OPT_OPTIMIZER_TYPE_SGD;
    params.get_opt_pars = sgd_pars;
    ggml_opt_context_t opt = ggml_opt_init(params);
    ggml_init_params cp = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * row = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_input(row);
    ggml_tensor * written = ggml_set_rows(ctx, cache, weights, row);
    ggml_tensor * view = ggml_view_2d(ctx, written, 32, 1, written->nb[1], 2 * written->nb[1]);
    view = ggml_cast(ctx, view, GGML_TYPE_F32);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(graph, view);
    ggml_opt_prepare_alloc(opt, ctx, graph, row, view);
    CHECK(ggml_opt_alloc(opt, true));
    const int32_t index = 2;
    ggml_backend_tensor_set(row, &index, 0, sizeof(index));
    ggml_opt_eval(opt, nullptr);
    CHECK(ggml_opt_refusal(opt)[0] == '\0');
    ggml_backend_tensor_get(weights, values, 0, sizeof(values));
    for (float value : values) { CHECK(std::fabs(value - (1.0f - LR)) < 1e-6f); }
    ggml_opt_free(opt);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(storage);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

static void run_label_projection(bool projected) {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * storage = ggml_init(sp);
    ggml_tensor * weights = ggml_new_tensor_2d(storage, GGML_TYPE_F32, 2, 4);
    ggml_tensor * identity = ggml_new_tensor_2d(storage, GGML_TYPE_F32, 2, 2);
    ggml_set_param(weights);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(storage, cpu);
    const float before[] = { 8.0f, -8.0f, 0.5f, -0.5f, -8.0f, 8.0f, 0.25f, 0.75f };
    const float eye[] = { 1, 0, 0, 1 };
    ggml_backend_tensor_set(weights, before, 0, sizeof(before));
    ggml_backend_tensor_set(identity, eye, 0, sizeof(eye));
    ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY_TARGETS);
    params.optimizer = GGML_OPT_OPTIMIZER_TYPE_SGD;
    params.get_opt_pars = sgd_pars;
    ggml_opt_context_t opt = ggml_opt_init(params);
    ggml_init_params cp = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
    ggml_context * graph_ctx = ggml_init(cp);
    ggml_tensor * base = ggml_mul_mat(graph_ctx, identity, weights);
    ggml_prec_set_acc(base, GGML_PREC_F32); // upstream renamed ggml_mul_mat_set_prec
    ggml_tensor * rows = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_I32, 2);
    ggml_tensor * public_rows = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_I32, 3);
    ggml_set_input(rows);
    ggml_set_input(public_rows);
    ggml_tensor * selected = ggml_add(graph_ctx, ggml_get_rows(graph_ctx, base, rows),
            ggml_get_rows(graph_ctx, ggml_scale(graph_ctx, base, 0.25f), rows));
    ggml_tensor * logits = ggml_set_rows(graph_ctx, ggml_dup(graph_ctx, base), selected, rows);
    ggml_cgraph * gf = ggml_new_graph_custom(graph_ctx, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, logits);
    ggml_tensor * public_logits = nullptr;
    ggml_tensor * public_shadow = nullptr;
    ggml_tensor * local_shadow[2] = {};
    if (projected) {
        public_shadow = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_I32, 1);
        ggml_set_input(public_shadow);
        for (auto & local : local_shadow) {
            local = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_I32, 1);
            ggml_set_input(local);
        }
        ggml_tensor * slices[2];
        CHECK(ggml_opt_project_head(graph_ctx, gf, weights, logits, rows, public_rows, rows,
                public_shadow, local_shadow, 1, &public_logits, slices, 2) == 2);
        ggml_opt_prepare_alloc_slices(opt, graph_ctx, gf, rows, slices, 2);
    } else {
        public_logits = ggml_get_rows(graph_ctx, logits, public_rows);
        ggml_build_forward_expand(gf, public_logits);
        ggml_opt_prepare_alloc(opt, graph_ctx, gf, rows, ggml_get_rows(graph_ctx, logits, rows));
    }
    ggml_set_output(public_logits);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        auto * node = ggml_graph_node(gf, i);
        if (node->op == GGML_OP_MUL_MAT) {
            CHECK(node->op_params[0] == GGML_PREC_F32);
        }
    }
    CHECK(ggml_opt_alloc(opt, true));
    const int32_t labels[] = { 1, 3 }, public_ids[] = { 2, 1, 0 }, targets[] = { 0, 1 };
    ggml_backend_tensor_set(rows, labels, 0, sizeof(labels));
    ggml_backend_tensor_set(public_rows, public_ids, 0, sizeof(public_ids));
    if (projected) {
        const int32_t public_label = 1, local_label = 0;
        ggml_backend_tensor_set(public_shadow, &public_label, 0, sizeof(public_label));
        for (auto * local : local_shadow) {
            ggml_backend_tensor_set(local, &local_label, 0, sizeof(local_label));
        }
    }
    ggml_backend_tensor_set(ggml_opt_labels(opt), targets, 0, sizeof(targets));
    ggml_opt_eval(opt, nullptr);
    CHECK(ggml_opt_refusal(opt)[0] == '\0');
    float after[8], served[6];
    ggml_backend_tensor_get(weights, after, 0, sizeof(after));
    ggml_backend_tensor_get(public_logits, served, 0, sizeof(served));
    for (int row = 0; row < 4; ++row) {
        const bool labelled = row == 1 || row == 3;
        const float p0 = 1.0f / (1.0f + std::exp(1.25f * (before[2*row + 1] - before[2*row])));
        const float delta = labelled ? LR * 1.25f * ((row == 1 ? 1.0f : 0.0f) - p0) / 2 : 0;
        CHECK(std::fabs(after[2*row] - before[2*row] - delta) < 1e-6f);
        CHECK(std::fabs(after[2*row + 1] - before[2*row + 1] + delta) < 1e-6f);
    }
    for (int row = 0; row < 3; ++row) {
        const float scale = public_ids[row] == 1 ? 1.25f : 1;
        for (int col = 0; col < 2; ++col) {
            CHECK(served[2*row + col] == before[2*public_ids[row] + col] * scale);
        }
    }
    ggml_opt_free(opt);
    ggml_free(graph_ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(storage);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}
// what this catches: a training graph the loss's gradient cannot pass through (here an in-place
// clamp, a view with no backward) must refuse ggml_opt_alloc by the op's name, not abort: the
// abort took the M5's serving engine down on the 35B-A3B's first /train (2026-11-01). The same
// context then trains a graph it can differentiate.
static void run_refuses_graph_without_backward(bool measurement = false) {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);

    ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(sp);
    ggml_tensor * w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_param(w);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, cpu);
    const float w0 = 1.0f;
    ggml_backend_tensor_set(w, &w0, 0, sizeof(float));

    ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    params.optimizer    = GGML_OPT_OPTIMIZER_TYPE_SGD;
    params.get_opt_pars = sgd_pars;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    for (const bool differentiable : { false, true }) {
        ggml_init_params cp = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
        ggml_context * ctx_compute = ggml_init(cp);
        ggml_tensor * x   = ggml_new_tensor_1d(ctx_compute, GGML_TYPE_F32, 1);
        ggml_tensor * wx  = ggml_mul(ctx_compute, w, x);
        ggml_tensor * out = differentiable ? ggml_clamp(ctx_compute, wx, -8.0f, 8.0f) : ggml_clamp_inplace(ctx_compute, wx, -8.0f, 8.0f);
        ggml_cgraph * gf  = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(gf, out);
        ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, x, out);
        if (!differentiable) {
            CHECK(!(measurement ? ggml_opt_measure_prepare(opt_ctx, true) : ggml_opt_alloc(opt_ctx, true)));
            CHECK(std::strstr(ggml_opt_refusal(opt_ctx), "no backward through CLAMP") != nullptr);
            if (measurement) {
                size_t device = 0, host = 0, graph = 0;
                CHECK(!ggml_opt_measure_alloc(opt_ctx, true, &device, &host, &graph));
                CHECK(!ggml_opt_alloc(opt_ctx, true));
                ggml_opt_free(opt_ctx);
                opt_ctx = ggml_opt_init(params);
                float unchanged = 0;
                ggml_backend_tensor_get(w, &unchanged, 0, sizeof(unchanged));
                CHECK(unchanged == w0);
            }
        } else {
            CHECK(ggml_opt_alloc(opt_ctx, true));
            ggml_backend_tensor_set(x, &X, 0, sizeof(float));
            ggml_opt_eval(opt_ctx, nullptr);
            CHECK(ggml_opt_refusal(opt_ctx)[0] == '\0');
            float w_after;
            ggml_backend_tensor_get(w, &w_after, 0, sizeof(float));
            // |w x| = 2 is inside the clamp, so its gradient is x and SGD moves w by -lr x
            CHECK(std::fabs(w_after - (w0 - LR * X)) < 1e-6f);
        }
        ggml_free(ctx_compute);
    }

    ggml_opt_free(opt_ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_static);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

// what this catches: the MoE router's normalization, weights / clamp(sum_rows(weights), eps, inf)
// (llama-graph.cpp build_moe_ffn), with more than one expert used: the divisor is broadcast over
// the experts, and DIV's backward gave it a gradient of the dividend's shape. The build asserted
// on it and aborted the M5's serving engine during a /train on the 35B-A3B (8 experts used,
// 2026-11-07); the toy MoE in test-llama-archs uses 1, where the two shapes agree. Here w is the
// router's two weights for one token, the loss is w0 / (w0 + w1), and one SGD step must move w by
// -lr * (w1, -w0) / (w0 + w1)^2: the dividend's path and the broadcast divisor's, summed.
static void run_trains_through_broadcast_divisor() {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);

    ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(sp);
    ggml_tensor * w = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, 2, 1); // [n_expert_used, n_tokens]
    ggml_set_param(w);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, cpu);
    const float w0[2] = { 1.0f, 3.0f };
    ggml_backend_tensor_set(w, w0, 0, sizeof(w0));

    ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    params.optimizer    = GGML_OPT_OPTIMIZER_TYPE_SGD;
    params.get_opt_pars = sgd_pars;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    ggml_init_params cp = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
    ggml_context * ctx_compute = ggml_init(cp);
    ggml_tensor * pick = ggml_new_tensor_2d(ctx_compute, GGML_TYPE_F32, 2, 1); // which normalized weight is the loss
    ggml_tensor * sum  = ggml_clamp(ctx_compute, ggml_sum_rows(ctx_compute, w), 6.103515625e-5f, INFINITY); // [1, n_tokens]
    ggml_tensor * out  = ggml_mul(ctx_compute, ggml_div(ctx_compute, w, sum), pick);
    ggml_cgraph * gf   = ggml_new_graph_custom(ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, out);
    ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, pick, out);
    CHECK(ggml_opt_alloc(opt_ctx, true));
    CHECK(ggml_opt_refusal(opt_ctx)[0] == '\0');
    const float pick0[2] = { 1.0f, 0.0f };
    ggml_backend_tensor_set(pick, pick0, 0, sizeof(pick0));
    ggml_opt_eval(opt_ctx, nullptr);
    CHECK(ggml_opt_refusal(opt_ctx)[0] == '\0');
    float w_after[2];
    ggml_backend_tensor_get(w, w_after, 0, sizeof(w_after));
    const float s2 = (w0[0] + w0[1]) * (w0[0] + w0[1]);
    CHECK(std::fabs(w_after[0] - (w0[0] - LR * ( w0[1] / s2))) < 1e-6f);
    CHECK(std::fabs(w_after[1] - (w0[1] - LR * (-w0[0] / s2))) < 1e-6f);

    ggml_free(ctx_compute);
    ggml_opt_free(opt_ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_static);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

// what this catches: a backward that gives a source a gradient of another shape must be returned
// by ggml_build_backward_expand_or_refuse, naming the node, never asserted: the assert is what took
// the serving process down. The break is made here by a gradient accumulator of the wrong shape
// (w has 1 element, its accumulator 2), so the test needs no op with a broken backward.
static void run_refuses_misshaped_gradient() {
    ggml_init_params cp = { 64 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_param(w);
    ggml_tensor * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * out = ggml_mul(ctx, w, x);
    ggml_set_name(out, "w_times_x");
    ggml_set_loss(out);
    ggml_cgraph * gb = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gb, out);

    ggml_tensor * grad_accs[GGML_DEFAULT_GRAPH_SIZE] = { nullptr };
    for (int i = 0; i < ggml_graph_n_nodes(gb); ++i) {
        if (ggml_graph_node(gb, i) == w) {
            grad_accs[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
        }
    }
    const char * why = nullptr;
    const ggml_tensor * refused = ggml_build_backward_expand_or_refuse(ctx, gb, grad_accs, &why);
    CHECK(refused == out);
    CHECK(why != nullptr && std::strstr(why, "src[0]") != nullptr);
    ggml_free(ctx);
}

// what this catches: a score that only ranks (qwen4exp's lightning indexer: an op with no backward, read by an I32 top-k)
// refusing every lesson because it depends on her weights, though no gradient reaches it (the 5090, 2026-12-08,
// indexer_score-7); and the refusal lost where such an op does feed the loss. NORM stands in: it has no backward.
static void run_a_ranking_score_needs_no_backward() {
    for (const bool score_in_loss : { false, true }) {
        ggml_init_params cp = { 64 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
        ggml_context * ctx = ggml_init(cp);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_set_param(w);
        ggml_tensor * y     = ggml_mul(ctx, w, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4));
        ggml_tensor * score = ggml_norm(ctx, ggml_reshape_2d(ctx, y, 4, 1), 1e-6f);
        ggml_set_name(score, "score");
        ggml_tensor * pick   = ggml_argmax(ctx, score); // I32: the ranking's only reader
        ggml_tensor * picked = ggml_get_rows(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 4), pick);
        ggml_tensor * loss   = ggml_add(ctx, ggml_sum(ctx, y), ggml_sum(ctx, picked));
        if (score_in_loss) {
            loss = ggml_add(ctx, loss, ggml_sum(ctx, score));
        }
        ggml_set_loss(loss);
        ggml_cgraph * gb = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(gb, loss);
        const char * why = nullptr;
        const ggml_tensor * refused = ggml_build_backward_expand_or_refuse(ctx, gb, nullptr, &why);
        if (score_in_loss) {
            CHECK(refused == score);
            CHECK(why != nullptr && std::strstr(why, "no backward") != nullptr);
        } else {
            CHECK(refused == nullptr);
            CHECK(ggml_graph_get_grad(gb, w) != nullptr);
            CHECK(ggml_graph_get_grad(gb, score) == nullptr);
        }
        ggml_free(ctx);
    }
}

// One mind's trainable weight and optimizer on a SHARED scheduler, the way a serving context keeps
// one optimizer per shadow (llama_context::opt_minds).
struct mind {
    ggml_context       * ctx_static = nullptr;
    ggml_tensor        * w          = nullptr;
    ggml_backend_buffer_t buf       = nullptr;
    ggml_opt_context_t   opt        = nullptr;
    ggml_opt_result_t    result     = nullptr;
    ggml_context       * ctx_compute = nullptr;
};

static mind mind_on(ggml_backend_sched_t sched, ggml_backend_t backend) {
    mind m;
    ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, true };
    m.ctx_static = ggml_init(sp);
    m.w = ggml_new_tensor_1d(m.ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(m.w, "weight");
    ggml_set_param(m.w);
    m.buf = ggml_backend_alloc_ctx_tensors(m.ctx_static, backend);
    const float one = 1.0f;
    ggml_backend_tensor_set(m.w, &one, 0, sizeof(float));
    ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    params.optimizer    = GGML_OPT_OPTIMIZER_TYPE_SGD;
    params.get_opt_pars = sgd_pars;
    m.opt    = ggml_opt_init(params);
    m.result = ggml_opt_result_init();
    return m;
}

// Prepare and allocate this mind's next step, then run one graph node of it: the step is left
// part-way, the shared scheduler pending on this mind's graph. Returns whether it completed.
static bool begin_step(mind & m) {
    ggml_init_params cp = { GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true };
    m.ctx_compute = ggml_init(cp);
    ggml_tensor * x   = ggml_new_tensor_1d(m.ctx_compute, GGML_TYPE_F32, 1);
    ggml_tensor * out = ggml_mul(m.ctx_compute, m.w, x);
    ggml_cgraph * gf  = ggml_new_graph_custom(m.ctx_compute, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, out);
    ggml_opt_prepare_alloc(m.opt, m.ctx_compute, gf, x, out);
    CHECK(ggml_opt_alloc(m.opt, true));
    ggml_backend_tensor_set(x, &X, 0, sizeof(float));
    bool complete = false;
    CHECK(ggml_opt_eval_step(m.opt, m.result, 1, &complete) == GGML_STATUS_SUCCESS);
    return complete;
}

// what this catches: a recomputed graph that names no layer output trained with every layer's intermediates alive at
// once instead of being refused (Qwen4 on the M5, 2026-12-25: 82.4 GB asked for one lesson's step)
static void run_refuses_recompute_without_a_layer_output() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&backend, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    for (const bool named : { true, false }) {
        ggml_context * ctx_static = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
        ggml_set_param(w);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
        ggml_opt_params params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
        params.optimizer    = GGML_OPT_OPTIMIZER_TYPE_SGD;
        params.get_opt_pars = sgd_pars;
        params.checkpoint   = [](const ggml_tensor * node) { return std::strcmp(node->name, "layer") == 0; };
        ggml_opt_context_t opt = ggml_opt_init(params);
        ggml_context * ctx = ggml_init({ GGML_DEFAULT_GRAPH_SIZE * ggml_tensor_overhead() + 4 * ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true), nullptr, true });
        ggml_tensor * x     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_tensor * layer = ggml_mul(ctx, w, x);
        ggml_set_name(layer, named ? "layer" : "something else");
        ggml_tensor * out = ggml_scale(ctx, layer, 2.0f);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(gf, out);
        ggml_opt_prepare_alloc(opt, ctx, gf, x, out);
        CHECK(ggml_opt_alloc(opt, true) == named);
        CHECK((std::strstr(ggml_opt_refusal(opt), "names none") != nullptr) == !named);
        ggml_opt_free(opt);
        ggml_backend_sched_reset(sched);
        ggml_free(ctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx_static);
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(backend);
}

static void finish_step(mind & m) {
    bool complete = false;
    int calls = 0;
    do {
        CHECK(++calls < 1000);
        CHECK(ggml_opt_eval_step(m.opt, m.result, 1, &complete) == GGML_STATUS_SUCCESS);
    } while (!complete);
    ggml_free(m.ctx_compute);
    m.ctx_compute = nullptr;
}

static float weight(const mind & m) {
    float w = 0;
    ggml_backend_tensor_get(m.w, &w, 0, sizeof(w));
    return w;
}

static void release(mind & m) {
    if (m.opt) { ggml_opt_free(m.opt); }
    ggml_opt_result_free(m.result);
    ggml_backend_buffer_free(m.buf);
    ggml_free(m.ctx_static);
}

// what this catches (fork #106 reproducer, learn-unload-during-learn.py): freeing an IDLE mind's
// optimizer while another mind's graph is part-way through the shared scheduler aborted the engine,
// because ggml_opt_free asserted the whole scheduler had no pending graph. Freeing touches only the
// idle mind's own buffers, so the other mind's step must finish with exactly the update it would
// make alone. Built with -fsanitize=address, a freed buffer the live graph still read fails loudly.
static void run_frees_idle_mind_while_another_steps() {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu != nullptr);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    mind a = mind_on(sched, cpu);
    mind b = mind_on(sched, cpu);
    // B learns a whole step first, so it holds optimizer buffers and a graph copy of its own
    if (!begin_step(b)) { finish_step(b); } else { ggml_free(b.ctx_compute); b.ctx_compute = nullptr; }
    CHECK(std::fabs(weight(b) - (1.0f - LR * X)) < 1e-6f);
    CHECK(!ggml_backend_sched_graph_pending(sched));
    // A starts and stops part-way: the scheduler is now pending on A's graph, not B's
    CHECK(!begin_step(a));
    CHECK(ggml_backend_sched_graph_pending(sched));
    CHECK(!ggml_backend_sched_graph_pending_for(sched, nullptr));
    ggml_opt_free(b.opt); // the idle mind unloads mid-way through A's step
    b.opt = nullptr;
    CHECK(ggml_backend_sched_graph_pending(sched));
    finish_step(a);
    CHECK(!ggml_backend_sched_graph_pending(sched));
    CHECK(std::fabs(weight(a) - (1.0f - LR * X)) < 1e-6f);
    release(a);
    release(b);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    printf("PASS an idle mind's optimizer frees while another mind's step is in flight\n");
}

// what this catches: the narrowed guard widening into no guard. A context whose OWN graph is
// part-way through the scheduler must still refuse to be freed (it would free tensors the
// scheduler reads next), so ggml_opt_free must abort. Observed in a child process.
static void run_free_own_pending_graph_aborts() {
#if defined(__unix__) || defined(__APPLE__)
    fflush(stdout);
    fflush(stderr);
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_t backends[] = { cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
        mind a = mind_on(sched, cpu);
        if (begin_step(a)) { _exit(2); } // the step must be left part-way for this case to mean anything
        ggml_opt_free(a.opt);            // must abort: A's own graph is in flight
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    printf("PASS freeing a context whose own graph is in flight still aborts\n");
#else
    printf("SKIP freeing a context whose own graph is in flight: needs fork() to observe the abort\n");
#endif
}

int main() {
    ggml_backend_load_all();
    for (int period : {1, 2, 3}) { run(period, false, false, false, 1); }
    for (int period : {1, 2, 3}) { run(period, false, false, false, 1, false, true); }
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        for (int period : {1, 2, 3}) { run(period, false, false, false, 1, true); }
        for (int period : {1, 2, 3}) { run(period, false, false, false, 1, true, true); }
        run(1, false, false, true, 0, true, false, true);
        run(1, false, false, true, 0, true, true, true);
        printf("PASS CUDA staged measurement matches both backend allocations\n");
        printf("PASS CUDA optimizer continuation commits once across periods 1/2/3\n");
    }
    run_update_undone(false);
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) { run_update_undone(true); }
    run_cpu_takes_the_indexed_loss();
    run(1);
    run(2);
    run(1, true);
    // Static admission alone must not allocate when the host lease is refused.
    run(1, true, true);
    run(1, false, false, true);
    run(1, false, false, true, 0, false, false, true);
    run_manual();
    run_manual(true);
    run_manual(false, true);
    run_refuses_graph_without_backward();
    run_refuses_graph_without_backward(true);
    run_trains_through_broadcast_divisor();
    run_refuses_misshaped_gradient();
    run_a_ranking_score_needs_no_backward();
    run_refuses_recompute_without_a_layer_output();
    run_label_projection(false);
    run_label_projection(true);
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        run_cache_view_gradient(type);
        run_out_prod_broadcast(type, false);
        run_out_prod_broadcast(type, true);
    }
    run_frees_idle_mind_while_another_steps();
    run_free_own_pending_graph_aborts();
    printf("test-opt-dynamic-accum: OK\n");
    return 0;
}
