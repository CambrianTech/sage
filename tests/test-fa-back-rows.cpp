// Continuum fork (sage card 84822e51): ggml_flash_attn_back through a row list equals the same op over those rows
// gathered into a K/V of their own, byte for byte, on the CPU reference every backend's kernel is compared against
// (test-backend-ops compares backends to it, so it cannot tell a list both sides ignore from one both read).
//
// what this catches: a reference that reads key j at row j of the cache instead of row kv_rows[j], or sizes dK/dV by
// the cache's rows instead of the list's.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> run(bool listed, int64_t kv0) {
    constexpr int64_t D = 64, N = 9, H = 4, HKV = 2, M = 40, POOL = 257, PAD = 3;
    ggml_init_params ip = { 64u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N, H);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, listed ? POOL : M, HKV);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, listed ? POOL : M, HKV);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, M, N);
    ggml_tensor * d = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, N);
    ggml_tensor * r = listed ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M) : nullptr;

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    auto fill = [&](ggml_tensor * t) { float * p = (float *) t->data; for (int64_t i = 0; i < ggml_nelements(t); ++i) { p[i] = u(rng); } };
    fill(q);
    fill(d);
    // the keys' values, the same in both layouts: key j, head h lives at row at(j)
    std::vector<float> kk((size_t) (D*M*HKV)), vv((size_t) (D*M*HKV));
    for (auto & x : kk) { x = u(rng); }
    for (auto & x : vv) { x = u(rng); }
    // unsorted and interleaved, as a pool leaves her cells: 97 is coprime with POOL, and the walk wraps it several times
    auto at = [&](int64_t j) { return listed ? (j*97 + 3) % POOL : j; };
    if (listed) {
        fill(k); // other minds' rows: anything, never read
        fill(v);
        // the last PAD entries are a list's pad: -1, hidden from every query
        for (int64_t j = 0; j < M; ++j) { ((int32_t *) r->data)[j] = j < M - PAD ? (int32_t) at(j) : -1; }
    }
    for (int64_t h = 0; h < HKV; ++h) {
        for (int64_t j = 0; j < (listed ? M - PAD : M); ++j) {
            memcpy((char *) k->data + at(j)*k->nb[1] + h*k->nb[2], &kk[(size_t) ((h*M + j)*D)], D*sizeof(float));
            memcpy((char *) v->data + at(j)*v->nb[1] + h*v->nb[2], &vv[(size_t) ((h*M + j)*D)], D*sizeof(float));
        }
    }
    // a causal-like mask: query i reads keys [0, M - PAD - N + i]; the pad is read by none
    for (int64_t i = 0; i < N; ++i) {
        for (int64_t j = 0; j < M; ++j) {
            ((ggml_fp16_t *) m->data)[i*M + j] = ggml_fp32_to_fp16(j <= M - PAD - N + i ? 0.0f : -INFINITY);
        }
    }
    ggml_tensor * out = ggml_flash_attn_back(ctx, q, k, v, r, m, d, 1.0f/sqrtf((float) D), kv0);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    // dQ, dK, dV: everything before the per-row scratch
    const size_t n = ggml_flash_attn_back_offset(out, 3)/sizeof(float);
    std::vector<float> res((float *) out->data, (float *) out->data + n);
    ggml_free(ctx);
    return res;
}

int main() {
    for (int64_t kv0 : { (int64_t) 0, (int64_t) 28 }) {
        const std::vector<float> gathered = run(false, kv0), listed = run(true, kv0);
        const bool same = gathered.size() == listed.size() && memcmp(gathered.data(), listed.data(), gathered.size()*sizeof(float)) == 0;
        double norm = 0;
        for (float x : listed) { norm += (double) x*x; }
        fprintf(stderr, "test-fa-back-rows: kv0 %lld: %zu floats, norm %.4f, listed == gathered byte for byte: %d\n",
                (long long) kv0, listed.size(), sqrt(norm), same ? 1 : 0);
        if (!same || norm == 0) {
            fprintf(stderr, "test-fa-back-rows: FAILED\n");
            return 1;
        }
    }
    return 0;
}
