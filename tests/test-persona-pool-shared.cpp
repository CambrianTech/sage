// Continuum fork (CONTINUUM-ENGINE section 6, S5 "Shared prefixes across minds"): two minds of ONE unified KV pool
// hold a common head once. The second mind takes the head by reference (llama_memory_seq_cp: her sequence is added to
// the donor's cells, her recurrent state is the donor's at the head's end) and prefills only her own tail. -m a model.
//
// what this catches: a shared head that is not the head she would have prefilled herself (her tail's logits and her
// next steps differ from a mind that prefilled head and tail alone), a donor's page-out that takes the shared cells with her (the other mind's next steps
// must equal never having shared), a donor who returns changed (her steps after her page-in equal never having left),
// and a mind's append writing into a shared cell (the donor's steps after the other appended equal her reference).
// A second pool shares late: the donor is TAIL + STEPS tokens past the head when the other mind takes it
// (llama_persona_share with the checkpoint the donor took at the head), which catches a head whose recurrent state is
// the donor's present one, and a share that changes either mind.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include "../src/llama-context.h"
#include "../src/llama-model.h"
#include "../src/llama-persona.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "test-persona-pool-shared: FAILED: %s\n", message);
        exit(1);
    }
}

static void require_move(int32_t got, llama_persona_move want, const char * what) {
    if (got != (int32_t) want) {
        fprintf(stderr, "test-persona-pool-shared: FAILED: %s: %s, want %s\n", what,
                llama_persona_move_name((llama_persona_move) got), llama_persona_move_name(want));
        exit(1);
    }
}

static constexpr int MINDS  = 2;
static constexpr int HEAD   = 96; // the tokens both minds begin with
static constexpr int TAIL   = 24; // each mind's own tokens after it
static constexpr int STEPS  = 40;
static constexpr int WINDOW = 512;
static constexpr int DONOR = 0, HER = 1;

using logits_t = std::vector<float>;

static bool identical(const logits_t & a, const logits_t & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// one unified pool of MINDS sequences
struct pool {
    llama_context *          ctx = nullptr;
    llama_batch_ext *        batch = nullptr;
    int                      n_vocab = 0;
    std::vector<llama_pos>   pos = std::vector<llama_pos>(MINDS, 0);
    std::vector<llama_token> next = std::vector<llama_token>(MINDS, 0);

    explicit pool(llama_model * model) {
        llama_context_params p = llama_context_default_params();
        p.n_ctx           = WINDOW * MINDS;
        p.n_batch         = WINDOW;
        p.n_ubatch        = WINDOW;
        p.n_seq_max       = MINDS;
        p.kv_unified      = true;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx = llama_init_from_model(model, p);
        require(ctx != nullptr, "pool context");
        batch   = llama_batch_ext_init(ctx);
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    }
    ~pool() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }

    // `n` tokens of the stream `seed` draws, appended to `mind` in one decode; the last one's logits
    logits_t append(int mind, uint32_t seed, int n) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> pick(10, n_vocab - 1);
        llama_batch_ext_clear(batch);
        int32_t last = -1;
        for (int i = 0; i < n; ++i) {
            last = llama_batch_ext_add_token(batch, mind, pick(rng));
            require(last >= 0, "batch add");
            require(llama_batch_ext_set_pos(batch, last, &pos[mind]), "batch pos");
            ++pos[mind];
            require(llama_batch_ext_set_output_logits(batch, last, i + 1 == n), "batch output");
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode");
        const float * l = llama_get_logits_ith(ctx, last);
        logits_t out(l, l + n_vocab);
        next[mind] = (llama_token) (std::max_element(out.begin(), out.end()) - out.begin());
        return out;
    }
    // her next token (her own greedy choice), one step
    logits_t step(int mind) {
        llama_batch_ext_clear(batch);
        const int32_t at = llama_batch_ext_add_token(batch, mind, next[mind]);
        require(at >= 0, "batch add");
        require(llama_batch_ext_set_pos(batch, at, &pos[mind]), "batch pos");
        ++pos[mind];
        require(llama_batch_ext_set_output_logits(batch, at, true), "batch output");
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "step");
        const float * l = llama_get_logits_ith(ctx, at);
        logits_t out(l, l + n_vocab);
        next[mind] = (llama_token) (std::max_element(out.begin(), out.end()) - out.begin());
        return out;
    }
    // the head by reference: her sequence joins the donor's cells, and she stands at its end
    void share_head() {
        llama_memory_seq_cp(llama_get_memory(ctx), DONOR, HER, 0, HEAD);
        pos[HER] = HEAD;
    }
};

static constexpr uint32_t SEED_HEAD = 7, SEED_DONOR = 100, SEED_HER = 200;

int main(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = params.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mp);
    require(model != nullptr, "model");

    // the references: each mind alone, prefilling head then tail herself, in the same decode shapes
    logits_t ref_tail[MINDS];
    std::vector<logits_t> ref_steps[MINDS];
    const uint32_t seed[MINDS] = { SEED_DONOR, SEED_HER };
    for (int mind = 0; mind < MINDS; ++mind) {
        pool r(model);
        r.append(mind, SEED_HEAD, HEAD);
        ref_tail[mind] = r.append(mind, seed[mind], TAIL);
        for (int s = 0; s < 2 * STEPS; ++s) {
            ref_steps[mind].push_back(r.step(mind));
        }
    }

    pool m(model);
    m.append(DONOR, SEED_HEAD, HEAD);
    // she takes the head while the donor stands at its end: the recurrent state she inherits is the head's
    m.share_head();
    const bool her_tail = identical(m.append(HER, SEED_HER, TAIL), ref_tail[HER]);
    const bool donor_tail = identical(m.append(DONOR, SEED_DONOR, TAIL), ref_tail[DONOR]);

    size_t same[MINDS] = { 0, 0 };
    for (int s = 0; s < STEPS; ++s) {
        for (int mind = 0; mind < MINDS; ++mind) {
            same[mind] += identical(m.step(mind), ref_steps[mind][s]);
        }
    }

    // the donor pages out: the head's cells stay for her
    const llama_persona_identity who { 0xD, 1 };
    llama_persona_blocks out;
    require_move((int32_t) m.ctx->persona_prepare(out), llama_persona_move::done, "prepare the donor");
    require_move((int32_t) m.ctx->persona_save(DONOR, out, who), llama_persona_move::done, "the donor pages out");
    size_t alone = 0;
    for (int s = STEPS; s < 2 * STEPS; ++s) {
        alone += identical(m.step(HER), ref_steps[HER][s]);
    }
    // and back in: her steps equal never having left
    require_move((int32_t) m.ctx->persona_load(DONOR, 0, out, who), llama_persona_move::done, "the donor pages back in");
    size_t back = 0;
    for (int s = STEPS; s < 2 * STEPS; ++s) {
        back += identical(m.step(DONOR), ref_steps[DONOR][s]);
    }

    fprintf(stderr, "test-persona-pool-shared: head %d tokens taken by reference; her tail byte-identical=%d, the donor's=%d; "
            "%d steps each byte-identical=%zu and %zu; hers with the donor paged out=%zu of %d; the donor's after her page-in=%zu of %d\n",
            HEAD, (int) her_tail, (int) donor_tail, STEPS, same[HER], same[DONOR], alone, STEPS, back, STEPS);
    require(her_tail, "her tail after a shared head equals prefilling the head herself");
    require(donor_tail, "the donor's tail is unchanged by the share");
    require(same[HER] == (size_t) STEPS && same[DONOR] == (size_t) STEPS, "both minds' steps equal never having shared");
    require(alone == (size_t) STEPS, "her steps with the donor paged out equal never having shared");
    require(back == (size_t) STEPS, "the donor's steps after her page-in equal never having left");

    // the donor has moved on: she is far past the head when another mind arrives (llama_persona_share). The head's
    // recurrent state is the checkpoint the donor took as she passed it, never where the donor stands now.
    {
        pool late(model);
        late.append(DONOR, SEED_HEAD, HEAD);
        llama_persona_checkpoint head;
        llama_persona_checkpoint never;
        require_move((int32_t) late.ctx->persona_checkpoint(DONOR, head.blocks, who), llama_persona_move::done, "the donor's checkpoint at the head");
        const bool donor_on = identical(late.append(DONOR, SEED_DONOR, TAIL), ref_tail[DONOR]);
        size_t before = 0;
        for (int s = 0; s < STEPS; ++s) {
            before += identical(late.step(DONOR), ref_steps[DONOR][s]);
        }
        require_move(llama_persona_share(late.ctx, DONOR, HER, &never), llama_persona_move::no_checkpoint, "a checkpoint never taken shares nothing");
        require_move(llama_persona_share(late.ctx, DONOR, DONOR, &head), llama_persona_move::invalid_seq, "a mind does not share with herself");
        require_move(llama_persona_share(late.ctx, DONOR, HER, &head), llama_persona_move::done, "she takes the head the donor passed");
        require_move(llama_persona_share(late.ctx, DONOR, HER, &head), llama_persona_move::seq_holds_state, "a sequence that holds state takes no head");
        late.pos[HER] = HEAD;
        const bool late_tail = identical(late.append(HER, SEED_HER, TAIL), ref_tail[HER]);
        size_t hers = 0, donors = 0;
        for (int s = 0; s < STEPS; ++s) {
            hers   += identical(late.step(HER), ref_steps[HER][s]);
            donors += identical(late.step(DONOR), ref_steps[DONOR][STEPS + s]);
        }
        fprintf(stderr, "test-persona-pool-shared: the donor %d tokens past the head when she arrives: her tail byte-identical=%d, "
                "her steps=%zu of %d, the donor's before=%zu and after=%zu of %d\n", TAIL + STEPS, (int) late_tail, hers, STEPS, before, donors, STEPS);
        require(donor_on && before == (size_t) STEPS, "the donor past her checkpoint equals her reference");
        require(late_tail, "her tail after a head the donor had passed equals prefilling the head herself");
        require(hers == (size_t) STEPS, "her steps after a late share equal never having shared");
        require(donors == (size_t) STEPS, "the donor's steps after a late share equal never having shared");
    }

    llama_model_free(model);
    fprintf(stderr, "test-persona-pool-shared: ok\n");
    return 0;
}
