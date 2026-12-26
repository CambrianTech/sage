// Continuum tests: a fresh adapter whose delta is nonzero, for the tests that wear one (test-seq-adapters.cpp,
// test-step-view.cpp). A freshly written adapter's B is zero, so its delta would be nothing to test.
#pragma once

#include "common.h"
#include "llama.h"
#include "gguf.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace fresh_adapter {
inline bool ends_with(const std::string & s, const std::string & tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

inline void fill(ggml_tensor * t, std::mt19937 & rng, float bound) {
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    std::uniform_real_distribution<float> u(-bound, bound);
    float * v = (float *) t->data;
    for (int64_t j = 0; j < ggml_nelements(t); ++j) {
        v[j] = u(rng);
    }
}

// a fresh adapter with B drawn as A is, so its delta is nonzero; on a mixture of experts it also adapts every expert
// weight ([n_in, n_out, n_expert]: A [n_in, rank, n_expert], B [rank, n_out, n_expert]), so build_lora_mm_id is tested.
// `test` names the file it is written to and loaded from, removed before this returns.
inline llama_adapter_lora * make(llama_model * model, const std::string & model_path, uint32_t seed, const char * test) {
    constexpr int64_t rank = 8;
    const std::string path = std::string(test) + "." + std::to_string(seed) + "." +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf";
    GGML_ASSERT(common_lora_write_fresh(model, path, (int32_t) rank, 16, { "attn_q", "attn_v", "ffn_up", "ffn_down" }, seed));
    ggml_context * data = nullptr;
    gguf_context * in = gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &data });
    GGML_ASSERT(in != nullptr && data != nullptr);
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    std::mt19937 rng(seed);
    for (int64_t i = 0; i < gguf_get_n_tensors(in); ++i) {
        ggml_tensor * t = ggml_get_tensor(data, gguf_get_tensor_name(in, i));
        if (ends_with(ggml_get_name(t), ".lora_b")) {
            fill(t, rng, 0.02f);
        }
        gguf_add_tensor(out, t);
    }

    ggml_context * shapes = nullptr;
    gguf_context * base = gguf_init_from_file(model_path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ &shapes });
    GGML_ASSERT(base != nullptr && shapes != nullptr);
    std::vector<std::pair<const ggml_tensor *, std::string>> experts;
    for (int64_t i = 0; i < gguf_get_n_tensors(base); ++i) {
        const std::string name = gguf_get_tensor_name(base, i);
        if (ends_with(name, "_exps.weight")) {
            experts.emplace_back(ggml_get_tensor(shapes, name.c_str()), name);
        }
    }
    ggml_context * extra = ggml_init({ /*.mem_size =*/ experts.size() * 2 * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true });
    std::vector<std::vector<float>> owned;
    owned.reserve(experts.size() * 2);
    for (const auto & [w, name] : experts) {
        ggml_tensor * a = ggml_new_tensor_3d(extra, GGML_TYPE_F32, w->ne[0], rank, w->ne[2]);
        ggml_tensor * b = ggml_new_tensor_3d(extra, GGML_TYPE_F32, rank, w->ne[1], w->ne[2]);
        ggml_set_name(a, (name + ".lora_a").c_str());
        ggml_set_name(b, (name + ".lora_b").c_str());
        for (ggml_tensor * t : { a, b }) {
            owned.emplace_back(ggml_nelements(t));
            t->data = owned.back().data();
            fill(t, rng, t == a ? 1.0f / std::sqrt((float) w->ne[0]) : 0.02f);
            gguf_add_tensor(out, t);
        }
    }
    GGML_ASSERT(gguf_write_to_file(out, path.c_str(), false));
    printf("%s: adapter %u adapts %lld expert weights\n", test, seed, (long long) experts.size());
    gguf_free(base);
    ggml_free(shapes);
    ggml_free(extra);
    gguf_free(out);
    gguf_free(in);
    ggml_free(data);
    llama_adapter_lora * loaded = llama_adapter_lora_init(model, path.c_str());
    GGML_ASSERT(loaded != nullptr);
    std::remove(path.c_str());
    return loaded;
}
} // namespace fresh_adapter
