// what this catches: GGML_TENSOR_FLAG_GRAD, a leaf whose gradient the backward computes while
// no optimizer updates it (the training walk reads the gradient of the cached prefix K/V this
// way). The leaf must get its exact gradient beside a real parameter's, and a leaf WITHOUT the
// flag must stay a constant with no gradient.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

// The 5090 stopped at 87,569 rows of width 5,120. Build that backward
// without allocating its payload, including a strided view ACC cannot encode.
static void check_deep_view(int width, int first, bool strided) {
    ggml_context * ctx = ggml_init({ 128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, true), nullptr, true });
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, true);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, first + 39);
    ggml_set_param(x);
    ggml_tensor * part = ggml_view_2d(ctx, x, width - int(strided), 39, x->nb[1], first*x->nb[1]);
    ggml_tensor * loss = ggml_sum(ctx, part);
    ggml_set_loss(loss);
    ggml_build_forward_expand(graph, loss);
    const char * why = nullptr;
    ggml_tensor * refusal = ggml_graph_backward_refusal(graph, &why);
    if (strided) {
        CHECK(refusal == part && why);
        CHECK(ggml_build_backward_expand_or_refuse(ctx, graph, nullptr, &why) == part);
    } else {
        CHECK(refusal == nullptr);
        CHECK(!ggml_build_backward_expand_or_refuse(ctx, graph, nullptr, &why));
        ggml_tensor * grad = ggml_graph_get_grad(graph, x);
        CHECK(grad && ggml_are_same_shape(grad, x));
        CHECK(grad->op == GGML_OP_PAD && grad->op_params[2] == first && grad->op_params[3] == 0);
    }
    ggml_free(ctx);
}

// Two views of one source. The overlap must contribute twice, padding never.
static void check_view_sum(ggml_backend_t backend) {
    ggml_context * ctx = ggml_init({ 128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, true), nullptr, true });
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, true);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 17, 13);
    ggml_set_param(x);
    auto term = [&](int row) {
        return ggml_sum(ctx, ggml_sqr(ctx, ggml_view_2d(ctx, x, 17, 3, x->nb[1], row*x->nb[1])));
    };
    ggml_tensor * loss = ggml_add(ctx, term(7), term(8));
    ggml_set_loss(loss);
    ggml_build_forward_expand(graph, loss);
    ggml_build_backward_expand(ctx, graph, nullptr);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    float data[17*13];
    for (int i = 0; i < 17*13; ++i) { data[i] = float(i); }
    ggml_backend_tensor_set(x, data, 0, sizeof(data));
    ggml_graph_reset(graph);
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(ggml_graph_get_grad(graph, x), data, 0, sizeof(data));
    for (int i = 0; i < 17*13; ++i) {
        const int row = i/17;
        CHECK(data[i] == 2*i*((row >= 7 && row < 10) + (row >= 8 && row < 11)));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}


int main() {
    // by type, not a CPU-backend symbol: in a dynamically loaded backend build (CI) the CPU
    // backend is its own library
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr);
    check_deep_view(5120, 87569, false);
    check_deep_view(4096, 65536, false);
    check_deep_view(4096, 65536, true);
    check_view_sum(cpu);

    ggml_init_params params = { 64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true) * 2, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    const int n = 4;
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n); // the GRAD leaf
    ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n); // a real parameter
    ggml_tensor * c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n); // a plain constant
    ggml_set_grad(x);
    ggml_set_param(w);

    // loss = sum((w * x + c)^2): d/dx = 2 (w x + c) w, d/dw = 2 (w x + c) x
    ggml_tensor * y    = ggml_add(ctx, ggml_mul(ctx, w, x), c);
    ggml_tensor * loss = ggml_sum(ctx, ggml_sqr(ctx, y));
    ggml_set_loss(loss);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
    ggml_build_forward_expand(gf, loss);
    ggml_cgraph * gb = ggml_graph_dup(ctx, gf, true);
    ggml_build_backward_expand(ctx, gb, nullptr);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf != nullptr);
    for (int i = 0; i < n; ++i) {
        const float xi = 0.5f + i, wi = 1.0f - 0.25f * i, ci = 2.0f;
        ggml_backend_tensor_set(x, &xi, i * sizeof(float), sizeof(float));
        ggml_backend_tensor_set(w, &wi, i * sizeof(float), sizeof(float));
        ggml_backend_tensor_set(c, &ci, i * sizeof(float), sizeof(float));
    }
    ggml_graph_reset(gb); // loss grad = 1, every other grad = 0
    CHECK(ggml_backend_graph_compute(cpu, gb) == GGML_STATUS_SUCCESS);

    ggml_tensor * gx = ggml_graph_get_grad(gb, x);
    ggml_tensor * gw = ggml_graph_get_grad(gb, w);
    CHECK(gx != nullptr && "a GRAD leaf gets a gradient");
    CHECK(gw != nullptr && "a PARAM still gets its gradient");
    CHECK(ggml_graph_get_grad(gb, c) == nullptr && "an unflagged constant gets none");
    for (int i = 0; i < n; ++i) {
        const float xi = 0.5f + i, wi = 1.0f - 0.25f * i, yi = wi * xi + 2.0f;
        float gxi, gwi;
        ggml_backend_tensor_get(gx, &gxi, i * sizeof(float), sizeof(float));
        ggml_backend_tensor_get(gw, &gwi, i * sizeof(float), sizeof(float));
        CHECK(std::fabs(gxi - 2.0f * yi * wi) < 1e-5f);
        CHECK(std::fabs(gwi - 2.0f * yi * xi) < 1e-5f);
    }
    CHECK(!(x->flags & GGML_TENSOR_FLAG_PARAM) && "the GRAD leaf is not a parameter");
    // regression: GRAD first shared COMPUTE's bit, so every computed node read as a GRAD leaf and
    // the backward asked for gradients of the quantized weights (GGML_ASSERT in the 1.5B walk)
    for (int i = 0; i < ggml_graph_n_nodes(gb); ++i) {
        ggml_tensor * node = ggml_graph_node(gb, i);
        CHECK((node == x || !(node->flags & GGML_TENSOR_FLAG_GRAD)) && "only the flagged leaf is a GRAD leaf");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    printf("test-grad-leaf: OK\n");
    return 0;
}
