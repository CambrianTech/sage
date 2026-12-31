#include "../src/llama-walk.h"
#include "../src/llama-cparams.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-graph.h"
#include "../src/models/models.h"
#include <cstdio>
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "failed at %d: %s\n", __LINE__, #expr); return false; } } while (0)
static bool check(bool ple, bool quote, bool replay) {
    auto model = std::make_unique<llama_model_qwen4exp>(llama_model_default_params());
    auto & hp = model->hparams;
    hp.n_layer_all = 2;
    hp.is_recr_impl[0] = hp.is_recr_impl[1] = 1;
    hp.ssm_d_inner = 12;
    hp.ssm_d_conv = 4;
    hp.ssm_d_state = 4;
    hp.ssm_n_group = 1;
    hp.ssm_dt_rank = 3;
    hp.n_embd = 8;
    hp.ple_n_heads = ple ? 1 : 0;
    hp.ple_conv_kernel = 3;
    hp.ple_ngram_size = 2;
    hp.dsv4_hc_mult = 2;
    hp.is_ple_impl[1] = ple;
    llama_memory_recurrent mem(*model, false, GGML_TYPE_F32, GGML_TYPE_F32, false, 2, 2, replay ? 2 : 0, replay, nullptr);
    llama_cparams cp{};
    llama_walk_acc acc;
    CHECK(quote ? acc.describe(hp, &mem, 4, 0, cp) : acc.init(hp, &mem, 4, cp));
    size_t bytes = 0, gradients = 0;
    llm_graph_result result(128);
    // Independent of the walk's descriptor. Pin the existing on-disk order,
    // including empty slots, and register only the actual history tensors.
    size_t slot = 0;
    for (size_t layer = 0; layer < 2; ++layer) {
        for (auto * row : { mem.r_l[layer], mem.s_l[layer], mem.p_l[layer],
                            mem.spk_l[layer], mem.spv_l[layer], mem.spgb_l[layer] }) {
            CHECK(mem.persona_tensors().at(slot++) == row);
            if (row) { bytes += row->nb[1]; }
        }
        for (auto * row : { mem.r_l[layer], mem.s_l[layer], mem.p_l[layer] }) {
            if (!row) { continue; }
            result.walk_state_of(row);
            gradients += row->ne[0]*sizeof(float);
        }
    }
    CHECK(mem.persona_tensors().size() == slot);
    CHECK(result.t_walk_state.size() == (ple ? 5 : 4));
    fprintf(stderr, "ple=%d quote=%d payload=%zu quoted=%zu accumulator=%zu\n", ple, quote, bytes,
            acc.state_bytes(&mem), acc.acc_bytes(hp, &mem, 4));
    std::string why;
    CHECK(acc.resolve_states(result, why));
    for (size_t i = 0; i < result.t_walk_state.size(); ++i) {
        CHECK(acc.gradient(i)->ne[0] == result.t_walk_state[i].cache->ne[0]);
        CHECK(acc.gradient(i)->ne[1] == 1);
        CHECK(acc.gradient(i)->type == GGML_TYPE_F32);
    }
    auto & last = result.t_walk_state.back();
    last.tap = last.cache; // two rows instead of one
    CHECK(!acc.resolve_states(result, why) && why.find("shape mismatch") != std::string::npos);
    last.tap = nullptr;
    ggml_tensor other{};
    ggml_set_name(&other, "unknown_state");
    result.walk_state_of(&other);
    CHECK(!acc.resolve_states(result, why) && why.find("unknown_state") != std::string::npos);
    result.t_walk_state.pop_back();
    CHECK(acc.resolve_states(result, why));
    // a checkpoint is what the memory writes: its adjoint rows and their framing (test-walk-exact holds real ones to this)
    CHECK(acc.state_bytes(&mem) == sizeof(uint32_t) + sizeof(llama_seq_id) + mem.state_cell_bytes());
    CHECK(acc.state_bytes(&mem) > gradients);
    CHECK(replay ? bytes > gradients : bytes == gradients);
    CHECK(gradients == acc.acc_bytes(hp, &mem, 4));
    return true;
}
int main() {
    for (bool quote : { true, false }) {
        for (bool ple : { false, true }) {
            for (bool replay : { false, true }) {
                if (!check(ple, quote, replay)) { return 1; }
            }
        }
    }
    return 0;
}
