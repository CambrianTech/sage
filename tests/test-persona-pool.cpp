// Continuum fork (card f3f7b030): minds as sequences of ONE unified KV pool, each attending to her own cells through
// per-sequence row lists (ggml_flash_attn_ext_rows), against one stream per mind; and a mind paged out of the pool and
// back in under pressure (llama-kv-cache-pool.cpp). -m a model; -ctk/-ctv the type K and V are stored as.
//
// what this catches: a pool whose rows path reads another mind's cells (cells interleave here: three minds of
// different prompt lengths take turns appending), a backend where the kv_rows probe fails (the pool is refused by
// name, never the dense mask over every mind's cells), a graph rebuilt on every step (n_reused must rise), a page that
// loses or reorders her rows (her next tokens after a page-in, into cells the others fragmented, equal never having
// left), a page that resets her checkpoints (a rewind to one taken before her page-out restores her without a
// prefill), and one mind's rewind revoking another mind's checkpoint (receipts are per sequence).
#include "arg.h"
#include "common.h"
#include "llama.h"

#include "../src/llama-context.h"
#include "../src/llama-model.h"
#include "../src/llama-persona.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "test-persona-pool: FAILED: %s\n", message);
        exit(1);
    }
}

static void require_move(int32_t got, llama_persona_move want, const char * what) {
    if (got != (int32_t) want) {
        fprintf(stderr, "test-persona-pool: FAILED: %s: %s, want %s\n", what, llama_persona_move_name((llama_persona_move) got),
                llama_persona_move_name(want));
        exit(1);
    }
}

static constexpr int MINDS = 3;
static constexpr int STEPS = 200;
static constexpr int PROMPT[MINDS] = { 40, 56, 72 }; // different lengths, so her cells interleave in the pool
static constexpr int WINDOW = 512;

using logits_t = std::vector<float>;

static bool identical(const logits_t & a, const logits_t & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static llama_token greedy(const logits_t & l) {
    return (llama_token) (std::max_element(l.begin(), l.end()) - l.begin());
}

// the type every context here stores K and V as: -ctk/-ctv, so a node gates the pool at the cache type it serves.
// A backend may give a pool and a stream different attention kernels for one type and the same for another (CUDA
// sm120, 2026-12-10: f16 K/V through kv_rows steps on MMA_F16 where a stream steps on VEC, fattn.cu
// ggml_cuda_get_best_fattn_kernel, and the logits part by 0.26; q8_0 takes VEC in both and is the same bytes)
static ggml_type KV_TYPE_K = GGML_TYPE_F16;
static ggml_type KV_TYPE_V = GGML_TYPE_F16;

// one context of MINDS sequences: a pool (unified) or a stream each
struct minds {
    llama_context *          ctx = nullptr;
    llama_batch_ext *        batch = nullptr;
    int                      n_vocab = 0;
    std::vector<llama_pos>   pos = std::vector<llama_pos>(MINDS, 0);
    std::vector<llama_token> next = std::vector<llama_token>(MINDS, 0);

    minds(llama_model * model, bool pool) {
        llama_context_params p = llama_context_default_params();
        p.n_ctx           = WINDOW * MINDS; // the pool is the minds' windows together; streams split it per mind
        p.n_batch         = WINDOW;
        p.n_ubatch        = WINDOW;
        p.n_seq_max       = MINDS;
        p.kv_unified      = pool;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        p.type_k          = KV_TYPE_K;
        p.type_v          = KV_TYPE_V;
        ctx = llama_init_from_model(model, p);
        require(ctx != nullptr, pool ? "pool context" : "stream context");
        batch   = llama_batch_ext_init(ctx);
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    }
    ~minds() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }

    int32_t add(int mind, llama_token t, bool logits) {
        const int32_t at = llama_batch_ext_add_token(batch, mind, t);
        require(at >= 0, "batch add");
        require(llama_batch_ext_set_pos(batch, at, &pos[mind]), "batch pos");
        ++pos[mind];
        require(llama_batch_ext_set_output_logits(batch, at, logits), "batch output");
        return at;
    }
    logits_t take(int32_t at, int mind) {
        const float * l = llama_get_logits_ith(ctx, at);
        logits_t out(l, l + n_vocab);
        next[mind] = greedy(out);
        return out;
    }
    void decode(const char * what) {
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, what);
    }

    // her prompt: tokens drawn from the vocabulary by her own seed
    logits_t prefill(int mind) {
        std::mt19937 rng(1000 + mind);
        std::uniform_int_distribution<int> pick(10, n_vocab - 1);
        llama_batch_ext_clear(batch);
        int32_t last = -1;
        for (int i = 0; i < PROMPT[mind]; ++i) {
            last = add(mind, pick(rng), i + 1 == PROMPT[mind]);
        }
        decode("prefill");
        return take(last, mind);
    }
    // her next token (her own greedy choice), one step
    logits_t step(int mind) {
        llama_batch_ext_clear(batch);
        const int32_t at = add(mind, next[mind], true);
        decode("step");
        return take(at, mind);
    }
    // `token` at her position `at` (after a rewind)
    logits_t step_at(int mind, llama_pos at, llama_token token) {
        pos[mind]  = at;
        next[mind] = token;
        return step(mind);
    }
    int reused() const { return llama_perf_context(ctx).n_reused; }
};

// the pool against a stream each: every step's logits, 200 rotating and one batched step of all three
static void pool_equals_streams(llama_model * model) {
    std::vector<logits_t> by[2];
    // the pool run decodes the tokens the streams run chose: where the two layouts' kernels are not bitwise equal
    // (CUDA: ~2e-6 on the tiny Qwen4, 2026-12-10), one flipped near-tie would otherwise send the runs down different
    // tokens and every later step would compare unrelated logits
    std::vector<llama_token> chose;
    size_t forced = 0;
    int reused[2] = { 0, 0 };
    double step_ms[2] = { 0, 0 };
    bool kv_rows = false;
    for (int pool = 0; pool < 2; ++pool) {
        minds m(model, pool == 1);
        if (pool == 1) {
            kv_rows = m.ctx->get_cparams().fused_kv_rows;
            require(kv_rows, "the kv_rows probe failed on this backend: the pool would attend every mind's cells");
        }
        auto follow = [&](int mind) {
            if (pool == 0) {
                chose.push_back(m.next[mind]);
            } else {
                m.next[mind] = chose[forced++];
            }
        };
        for (int i = 0; i < MINDS; ++i) {
            by[pool].push_back(m.prefill(i));
            follow(i);
        }
        const int64_t t0 = ggml_time_us();
        for (int s = 0; s < STEPS; ++s) {
            by[pool].push_back(m.step(s % MINDS));
            follow(s % MINDS);
        }
        step_ms[pool] = (ggml_time_us() - t0) / 1000.0 / STEPS;
        llama_batch_ext_clear(m.batch); // every mind in one step (the lane's batched decode)
        std::vector<int32_t> at;
        for (int i = 0; i < MINDS; ++i) {
            at.push_back(m.add(i, m.next[i], true));
        }
        m.decode("batched step");
        for (int i = 0; i < MINDS; ++i) {
            by[pool].push_back(m.take(at[i], i));
        }
        reused[pool] = m.reused();
    }
    size_t same = 0, same_token = 0;
    float  max_diff = 0.0f;
    // by kind of step: the prefills, the rotating single steps, the one batched step
    const char * const kinds[3] = { "prefill", "rotating", "batched" };
    float  kind_diff[3] = { 0.0f, 0.0f, 0.0f };
    long   first = -1;
    for (size_t i = 0; i < by[0].size(); ++i) {
        const int kind = i < (size_t) MINDS ? 0 : i < (size_t) (MINDS + STEPS) ? 1 : 2;
        const bool bytes = identical(by[0][i], by[1][i]);
        same       += bytes;
        same_token += greedy(by[0][i]) == greedy(by[1][i]);
        float diff = 0.0f;
        for (size_t j = 0; j < by[0][i].size(); ++j) {
            diff = std::max(diff, std::fabs(by[0][i][j] - by[1][i][j]));
        }
        if (!bytes && first < 0) {
            first = (long) i;
            fprintf(stderr, "test-persona-pool: first mismatch at step %zu (%s): max|diff|=%g\n", i, kinds[kind], diff);
        }
        kind_diff[kind] = std::max(kind_diff[kind], diff);
        max_diff        = std::max(max_diff, diff);
    }
    fprintf(stderr, "test-persona-pool: max|diff| by kind: prefill %g, rotating %g, batched %g\n", kind_diff[0], kind_diff[1], kind_diff[2]);
    const size_t n = by[1].size();
    fprintf(stderr, "test-persona-pool: kv_rows probe: pool=%s\n", kv_rows ? "enabled" : "not supported");
    fprintf(stderr, "test-persona-pool: %zu steps (%d prefills, %d rotating, %d in one batch): byte-identical=%zu same-token=%zu max|diff|=%g\n",
            n, MINDS, STEPS, MINDS, same, same_token, max_diff);
    fprintf(stderr, "test-persona-pool: graphs reused: pool=%d streams=%d; rotating step: pool %.3f ms, streams %.3f ms; bytes moved between minds: 0 (no bind)\n",
            reused[1], reused[0], step_ms[1], step_ms[0]);
    require(same_token == n, "every step picks the same token in the pool as on her own stream");
    require(same == n, "every step's logits byte-identical in the pool and on her own stream");
    require(reused[1] > 0, "the pool reuses its graph across minds' steps");
}

// a mind paged out of the pool and back in, against the same mind never paged. `stored`: her rows page into storage
// this test owns (the block layer's role: her mapped file), sized by the rows the pool's owner gives a mind, so one
// mind's storage in the pool is what it is on a stream of her own and not the pool's whole width.
static void paged_equals_resident(llama_model * model, bool stored) {
    constexpr int A = 0, B = 1, C = 2;
    constexpr int WARM = 30, AFTER = 50, OTHERS = 30;
    const llama_persona_identity who_a { 0xA, 1 };

    // the reference: A never leaves; her next AFTER steps after the warm-up rotation
    std::vector<logits_t> ref;
    {
        minds r(model, true);
        for (int i = 0; i < MINDS; ++i) {
            r.prefill(i);
        }
        for (int s = 0; s < WARM; ++s) {
            r.step(s % MINDS);
        }
        for (int s = 0; s < AFTER; ++s) {
            ref.push_back(r.step(A));
        }
    }

    minds m(model, true);
    for (int i = 0; i < MINDS; ++i) {
        m.prefill(i);
    }
    for (int s = 0; s < WARM; ++s) {
        m.step(s % MINDS);
    }
    // checkpoints of A and B where A's reference begins
    llama_persona_checkpoint * cp_a = llama_persona_checkpoint_init();
    llama_persona_checkpoint * cp_b = llama_persona_checkpoint_init();
    require(cp_a && cp_b, "checkpoints");
    require_move(llama_persona_checkpoint_take(m.ctx, A, 0xA, 1, cp_a), llama_persona_move::done, "A's checkpoint");
    require_move(llama_persona_checkpoint_take(m.ctx, B, 0xB, 1, cp_b), llama_persona_move::done, "B's checkpoint");
    const llama_pos   at_a  = llama_persona_checkpoint_pos(cp_a) + 1;
    const llama_pos   at_b  = llama_persona_checkpoint_pos(cp_b) + 1;
    const llama_token tok_a = m.next[A];
    const llama_token tok_b = m.next[B];

    std::vector<logits_t> got;
    for (int s = 0; s < 5; ++s) {
        got.push_back(m.step(A));
    }
    const logits_t b_first = m.step(B);

    // A pages out; B and C write into the cells she freed, so her page-in finds them fragmented
    llama_persona_blocks a;
    require_move((int32_t) m.ctx->persona_prepare(a), llama_persona_move::done, "prepare A");
    std::vector<uint8_t> mem_a;
    size_t storage = 0;
    if (stored) {
        size_t on_a_stream = 0;
        {
            minds each(model, false);
            on_a_stream = llama_persona_storage_bytes(each.ctx);
        }
        require(llama_persona_storage_bytes(m.ctx) == 0, "a pool has no storage until its owner says a mind's rows");
        require(!llama_persona_pool_set_rows(m.ctx, 0) && !llama_persona_pool_set_rows(m.ctx, WINDOW * MINDS + 1),
                "rows of nothing, or of more than the pool, are not a mind's");
        require(llama_persona_pool_set_rows(m.ctx, WINDOW), "the owner gives a mind her window");
        storage = llama_persona_storage_bytes(m.ctx);
        require(storage > 0, "in a pool every memory gives a mind storage her owner holds");
        if (on_a_stream > 0) {
            require(storage == on_a_stream, "one mind's storage in the pool is her storage on a stream of her own");
        } // else: a memory with an indexer has storage only in a pool (her keys follow her attention and recurrent rows)
        const size_t page = 1u << 16;
        mem_a.resize(storage + 2 * page);
        void * base = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(mem_a.data()) + page - 1) & ~(uintptr_t) (page - 1));
        require_move((int32_t) llama_get_memory(m.ctx)->persona_attach_storage(a, base, storage + page), llama_persona_move::done,
                     "her storage attached");
        // the owner changes what it gives: her storage keeps the rows it was built with
        require(llama_persona_pool_set_rows(m.ctx, WINDOW / 2) && llama_persona_storage_bytes(m.ctx) < storage,
                "a smaller allowance is a smaller storage for the next mind");
    }
    require_move((int32_t) m.ctx->persona_save(A, a, who_a), llama_persona_move::done, "A pages out");
    const uint64_t out_bytes = a.moved.kv;
    require(llama_memory_seq_pos_max(llama_get_memory(m.ctx), A) < 0, "A holds nothing in the pool once paged out");
    for (int s = 0; s < OTHERS; ++s) {
        m.step(s % 2 == 0 ? B : C);
    }
    require_move((int32_t) m.ctx->persona_load(A, 0, a, who_a), llama_persona_move::done, "A pages back in");
    const uint64_t in_bytes = a.moved.kv;
    while ((int) got.size() < AFTER) {
        got.push_back(m.step(A));
    }
    size_t same = 0;
    for (int s = 0; s < AFTER; ++s) {
        same += identical(ref[s], got[s]);
    }

    // A rewinds to the checkpoint she took before her page-out: her lineage travelled with her
    require_move(llama_persona_checkpoint_rewind(m.ctx, A, 0xA, 1, cp_a), llama_persona_move::done,
                 "A rewinds to a checkpoint taken before her page-out");
    const bool a_rewound = identical(m.step_at(A, at_a, tok_a), ref[0]);
    // A's rewind cut only A's cells: B's checkpoint still holds
    require_move(llama_persona_checkpoint_rewind(m.ctx, B, 0xB, 1, cp_b), llama_persona_move::done,
                 "B's checkpoint survives A's rewind");
    const logits_t b_again = m.step_at(B, at_b, tok_b);
    const bool b_rewound = identical(b_again, b_first);

    fprintf(stderr, "test-persona-pool: paged%s: her storage %zu bytes; out %llu bytes, in %llu bytes; her next %d steps byte-identical=%zu of %d; "
            "rewind to a pre-page checkpoint byte-identical=%d; B's checkpoint after A's rewind byte-identical=%d\n",
            stored ? " into her storage" : "", storage, (unsigned long long) out_bytes, (unsigned long long) in_bytes, AFTER, same, AFTER,
            (int) a_rewound, (int) b_rewound);
    require(out_bytes > 0 && in_bytes == out_bytes, "a page moves her rows out and the same rows back");
    require(same == (size_t) AFTER, "her steps after a page-in equal never having left");
    require(a_rewound, "her rewind after a page restores her without a prefill");
    require(b_rewound, "B rewinds to her own checkpoint after A's rewind");
    llama_persona_checkpoint_free(cp_a);
    llama_persona_checkpoint_free(cp_b);
}

// a mind whose context holds an image (embedding rows without tokens, one shared M-RoPE time position and a grid of
// 2D positions) pages out and back in while the others write into the cells she freed: her next steps equal never
// having left. Image cells share a position, so this catches a page that reorders equal-position cells or drops their
// 2D positions.
static void paged_image_equals_resident(llama_model * model) {
    constexpr int A = 0, GRID = 4, AFTER = 40, OTHERS = 30;
    const llama_persona_identity who_a { 0xA, 2 };
    const int n_embd = llama_model_n_embd(model);
    std::vector<float> image((size_t) GRID * GRID * n_embd);
    std::mt19937 rng(77);
    std::normal_distribution<float> value(0.0f, 0.02f);
    for (auto & v : image) {
        v = value(rng);
    }

    // her context: a text prompt, an image, then her own steps
    auto with_image = [&](minds & m) {
        for (int i = 0; i < MINDS; ++i) {
            m.prefill(i);
        }
        const uint32_t n_pos = m.ctx->get_model().hparams.n_pos_per_embd();
        const llama_pos t = m.pos[A];
        llama_batch_ext_clear(m.batch);
        int32_t last = -1;
        for (int r = 0; r < GRID * GRID; ++r) {
            const llama_embd row = { image.data() + (size_t) r * n_embd, 1, (size_t) n_embd };
            last = llama_batch_ext_add_embd(m.batch, A, row);
            require(last >= 0, "image row into the batch");
            // [t, y, x, z] under M-RoPE: every row at her time position, laid out on the grid
            const llama_pos p[4] = { n_pos > 1 ? t : t + r, r / GRID, r % GRID, 0 };
            require(llama_batch_ext_set_pos(m.batch, last, p), "image row position");
            require(llama_batch_ext_set_output_logits(m.batch, last, r + 1 == GRID * GRID), "image row output");
        }
        m.decode("image");
        m.pos[A] = n_pos > 1 ? t + GRID : t + GRID * GRID; // her next text position follows the image
        m.take(last, A);
        return n_pos;
    };

    std::vector<logits_t> ref;
    uint32_t n_pos = 0;
    {
        minds r(model, true);
        n_pos = with_image(r);
        for (int s = 0; s < AFTER; ++s) {
            ref.push_back(r.step(A));
        }
    }
    minds m(model, true);
    with_image(m);
    std::vector<logits_t> got;
    for (int s = 0; s < 5; ++s) {
        got.push_back(m.step(A));
    }
    llama_persona_blocks a;
    require_move((int32_t) m.ctx->persona_prepare(a), llama_persona_move::done, "prepare A (image)");
    require_move((int32_t) m.ctx->persona_save(A, a, who_a), llama_persona_move::done, "A with an image pages out");
    for (int s = 0; s < OTHERS; ++s) {
        m.step(1 + s % 2);
    }
    require_move((int32_t) m.ctx->persona_load(A, 0, a, who_a), llama_persona_move::done, "A with an image pages back in");
    while ((int) got.size() < AFTER) {
        got.push_back(m.step(A));
    }
    size_t same = 0;
    for (int s = 0; s < AFTER; ++s) {
        same += identical(ref[s], got[s]);
    }
    fprintf(stderr, "test-persona-pool: paged with an image (%d rows, %u positions per row): out %llu bytes; her next %d steps byte-identical=%zu of %d\n",
            GRID * GRID, n_pos, (unsigned long long) a.moved.kv, AFTER, same, AFTER);
    require(same == (size_t) AFTER, "a mind with an image in her context pages out and in unchanged");
}

// Tiles: a mind's oldest rows leave the pool while her newer rows stay, the others write into the cells she freed, a
// step of hers is then a fault that names the range it needs, and with her rows back her next steps equal never having
// left. Twice: her oldest half in one move; and in two tiles, the newer of them brought back first.
static void oldest_rows_out_and_back(llama_model * model) {
    constexpr int A = 0, B = 1, C = 2, WARM = 30, AFTER = 50, OTHERS = 30;
    std::vector<logits_t> ref;
    {
        minds r(model, true);
        for (int i = 0; i < MINDS; ++i) {
            r.prefill(i);
        }
        for (int s = 0; s < WARM; ++s) {
            r.step(s % MINDS);
        }
        for (int s = 0; s < AFTER; ++s) {
            ref.push_back(r.step(A));
        }
    }
    for (const bool two_tiles : { false, true }) {
        minds m(model, true);
        require(llama_persona_pool_set_rows(m.ctx, WINDOW), "the owner gives a mind her window");
        for (int i = 0; i < MINDS; ++i) {
            m.prefill(i);
        }
        llama_persona_checkpoint * cp_old = llama_persona_checkpoint_init();
        require_move(llama_persona_checkpoint_take(m.ctx, A, 0xA, 1, cp_old), llama_persona_move::done, "A's checkpoint after her prompt");
        const llama_pos cp_at = llama_persona_checkpoint_pos(cp_old);
        for (int s = 0; s < WARM; ++s) {
            m.step(s % MINDS);
        }
        llama_persona_blocks a;
        require_move((int32_t) m.ctx->persona_prepare(a), llama_persona_move::done, "prepare A (tiles)");
        const size_t storage = llama_persona_storage_bytes(m.ctx);
        const size_t page = 1u << 16;
        std::vector<uint8_t> mem_a(storage + 2 * page);
        void * base = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(mem_a.data()) + page - 1) & ~(uintptr_t) (page - 1));
        require_move((int32_t) llama_get_memory(m.ctx)->persona_attach_storage(a, base, storage + page), llama_persona_move::done, "her storage attached (tiles)");

        const llama_pos half = (m.pos[A] / 2) & ~(llama_pos) 3, quarter = (half / 2) & ~(llama_pos) 3; // whole indexer pools
        const uint32_t free_before = llama_persona_pool_free_cells(m.ctx);
        llama_pos p0 = -1, p1 = -1;
        require(!llama_persona_pool_fault(m.ctx, A, &p0, &p1), "all of her is in: no fault");
        if (two_tiles) {
            require_move((int32_t) m.ctx->persona_pool_save_below(A, quarter, a), llama_persona_move::done, "her oldest tile out");
        }
        require_move((int32_t) m.ctx->persona_pool_save_below(A, half, a), llama_persona_move::done, "her rows below half out");
        const uint32_t freed = llama_persona_pool_free_cells(m.ctx) - free_before;
        require(freed == (uint32_t) half, "her oldest rows freed their cells");
        require(llama_memory_seq_pos_max(llama_get_memory(m.ctx), A) == m.pos[A] - 1, "her newest rows stayed in the pool");
        llama_persona_blocks whole;
        require_move((int32_t) m.ctx->persona_prepare(whole), llama_persona_move::done, "prepare (whole save while rows are out)");
        require_move((int32_t) m.ctx->persona_save(A, whole, { 0xA, 9 }), llama_persona_move::rows_out, "a whole save waits for her rows out by range");
        for (int s = 0; s < OTHERS; ++s) {
            m.step(s % 2 == 0 ? B : C); // into the cells she freed
        }
        // a step of hers is a fault naming the range, and nothing is written
        llama_batch_ext_clear(m.batch);
        m.add(A, m.next[A], true);
        require(llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, m.batch) != 0, "a step that needs rows out of the pool faults");
        --m.pos[A];
        require(llama_persona_pool_fault(m.ctx, A, &p0, &p1) && p0 == 0 && p1 == half, "the fault names the range her step needs");
        if (two_tiles) {
            require_move((int32_t) m.ctx->persona_pool_load_from(A, quarter, a), llama_persona_move::done, "the newer of her tiles out comes back first");
            require(llama_persona_pool_fault(m.ctx, A, &p0, &p1) && p0 == 0 && p1 == quarter, "the fault narrows to what is still out");
        }
        require_move((int32_t) m.ctx->persona_pool_load_from(A, 0, a), llama_persona_move::done, "her oldest rows come back");

        require(!llama_persona_pool_fault(m.ctx, A, &p0, &p1), "all of her is in again");
        size_t same = 0;
        for (int s = 0; s < AFTER; ++s) {
            same += identical(ref[s], m.step(A));
        }
        fprintf(stderr, "test-persona-pool: tiles (%s): her rows below %d of %d out, %u cells freed, a step faulted on [0, %d); "
                "back in, her next %d steps byte-identical=%zu of %d\n", two_tiles ? "two, newer back first" : "her oldest half",
                (int) half, (int) m.pos[A] - AFTER, freed, (int) half, AFTER, same, AFTER);
        require(same == (size_t) AFTER, "her steps after her oldest rows went out and came back equal never having left");
        // a rewind to a checkpoint inside rows that are out is the same fault; with them back it is her rewind
        require_move((int32_t) m.ctx->persona_pool_save_below(A, cp_at + 8, a), llama_persona_move::done, "rows past her checkpoint out");
        require_move(llama_persona_checkpoint_rewind(m.ctx, A, 0xA, 1, cp_old), llama_persona_move::rows_out, "a rewind into rows that are out faults");
        require(llama_memory_seq_pos_max(llama_get_memory(m.ctx), A) == m.pos[A] - 1, "the refused rewind cut nothing");
        require_move((int32_t) m.ctx->persona_pool_load_from(A, 0, a), llama_persona_move::done, "her rows come back for the rewind");
        require_move(llama_persona_checkpoint_rewind(m.ctx, A, 0xA, 1, cp_old), llama_persona_move::done, "her rewind, all of her in");
        llama_persona_checkpoint_free(cp_old);
    }
}

// Tiles under a shared head: B holds A's first rows by reference. A's oldest rows going out free only the cells she
// alone holds (a shared cell frees nothing and stays, so B loses nothing and A's return is never a second copy): B's
// steps while A is partly out, and A's after her rows are back, equal the same run with nobody paged, and the pool
// holds exactly the cells it held before.
static void oldest_rows_out_under_a_shared_head(llama_model * model) {
    constexpr int A = 0, B = 1, PAST = 20, BELOW = 10, EACH = 20;
    auto run = [&](bool paged, bool & shares) {
        std::vector<logits_t> out;
        minds m(model, true);
        require(llama_persona_pool_set_rows(m.ctx, WINDOW), "the owner gives a mind her window");
        m.prefill(A);
        llama_persona_checkpoint * head = llama_persona_checkpoint_init();
        require_move(llama_persona_checkpoint_take(m.ctx, A, 0xA, 1, head), llama_persona_move::done, "A's checkpoint at the head");
        const llama_pos head_end = m.pos[A];
        for (int s = 0; s < PAST; ++s) {
            m.step(A);
        }
        const int32_t shared = llama_persona_share(m.ctx, A, B, head);
        llama_persona_checkpoint_free(head);
        shares = shared == (int32_t) llama_persona_move::done;
        if (!shares) {
            return out; // this memory does not share a head (an indexer beside the KV): nothing to check here
        }
        m.pos[B]  = head_end;
        m.next[B] = 17;
        const uint32_t used = (uint32_t) (WINDOW * MINDS) - llama_persona_pool_free_cells(m.ctx);
        llama_persona_blocks a;
        std::vector<uint8_t> mem_a;
        if (paged) {
            require_move((int32_t) m.ctx->persona_prepare(a), llama_persona_move::done, "prepare A (shared head)");
            const size_t storage = llama_persona_storage_bytes(m.ctx);
            const size_t page = 1u << 16;
            mem_a.resize(storage + 2 * page);
            void * base = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(mem_a.data()) + page - 1) & ~(uintptr_t) (page - 1));
            require_move((int32_t) llama_get_memory(m.ctx)->persona_attach_storage(a, base, storage + page), llama_persona_move::done, "her storage attached (shared head)");
            require_move((int32_t) m.ctx->persona_pool_save_below(A, head_end + BELOW, a), llama_persona_move::done, "A's rows below past the head out");
            const uint32_t now = (uint32_t) (WINDOW * MINDS) - llama_persona_pool_free_cells(m.ctx);
            require(used - now == (uint32_t) BELOW, "only the cells she alone holds were freed: the shared head stayed");
        }
        for (int s = 0; s < EACH; ++s) {
            out.push_back(m.step(B)); // B attends to the head while A is partly out
        }
        if (paged) {
            require_move((int32_t) m.ctx->persona_pool_load_from(A, 0, a), llama_persona_move::done, "A's rows come back");
            const uint32_t now = (uint32_t) (WINDOW * MINDS) - llama_persona_pool_free_cells(m.ctx);
            require(now == used + (uint32_t) EACH, "the pool holds what it held, and B's new rows: no second copy of the head");
        }
        for (int s = 0; s < EACH; ++s) {
            out.push_back(m.step(A));
        }
        return out;
    };
    bool shares = false;
    const auto ref = run(false, shares);
    if (!shares) {
        fprintf(stderr, "test-persona-pool: tiles under a shared head: this memory shares no head\n");
        return;
    }
    const auto got = run(true, shares);
    size_t same = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        same += identical(ref[i], got[i]);
    }
    fprintf(stderr, "test-persona-pool: tiles under a shared head: %d of A's own rows out, the head stayed; B's %d steps meanwhile and "
            "A's %d after byte-identical=%zu of %zu\n", BELOW, EACH, EACH, same, ref.size());
    require(same == ref.size(), "B's steps while A was partly out and A's after equal nobody having been paged");
}

// A restart in a pool: her rows saved into her attached storage and her record written, the context gone, a new pool
// context, her storage attached again, her record read, she binds and continues as if nothing happened. `rows_then`
// and `rows_now`: the rows the owner gave a mind before and after the restart.
// `gap`: positions she passes over before her steps, so she lived to a position past the rows her record holds
static void survives_a_restart(llama_model * model, uint32_t rows_then, uint32_t rows_now, int gap = 0) {
    constexpr int A = 0, WARM = 30, AFTER = 20;
    std::vector<logits_t> ref;
    {
        minds r(model, true);
        if (gap > 0) { llama_set_routing_capture(r.ctx, true); } // her routing is kept by position (a dense model keeps none)
        for (int i = 0; i < MINDS; ++i) { r.prefill(i); }
        r.pos[A] += gap;
        for (int s = 0; s < WARM; ++s) { r.step(s % MINDS); }
        for (int s = 0; s < AFTER; ++s) { ref.push_back(r.step(A)); }
    }
    const std::string path = "test-persona-pool-restart.cpb";
    const size_t page = 1u << 16;
    std::vector<uint8_t> mem;
    void * base = nullptr;
    size_t stored = 0;
    llama_pos pos_a = 0;
    llama_token next_a = 0;
    {
        minds m(model, true);
        require(llama_persona_pool_set_rows(m.ctx, rows_then), "the owner gives a mind her rows");
        if (gap > 0) { llama_set_routing_capture(m.ctx, true); } // her routing is kept by position (a dense model keeps none)
        for (int i = 0; i < MINDS; ++i) { m.prefill(i); }
        m.pos[A] += gap;
        for (int s = 0; s < WARM; ++s) { m.step(s % MINDS); }
        stored = llama_persona_storage_bytes(m.ctx);
        mem.resize(8 * stored + 2 * page); // room for the storage a later context may ask for
        base = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(mem.data()) + page - 1) & ~(uintptr_t) (page - 1));
        llama_persona * a = llama_persona_init(m.ctx, 0xA, 1);
        require(a != nullptr, "her persona");
        require_move(llama_persona_storage_attach(m.ctx, a, base, stored + page), llama_persona_move::done, "her storage attached");
        require_move(llama_persona_save(m.ctx, A, a), llama_persona_move::done, "her save before the stop");
        require_move(llama_persona_write_file(a, path.c_str(), 5), llama_persona_move::done, "her record written");
        llama_persona_free(a);
        pos_a = m.pos[A];
        next_a = m.next[A];
    }
    minds m(model, true);
    if (gap > 0) { llama_set_routing_capture(m.ctx, true); }
    require(llama_persona_pool_set_rows(m.ctx, rows_now), "the owner gives a mind her rows after the restart");
    const size_t now = llama_persona_storage_bytes(m.ctx);
    llama_persona * back = llama_persona_init(m.ctx, 0xA, 1);
    require(back != nullptr, "her persona after the restart");
    require_move(llama_persona_storage_attach(m.ctx, back, base, now + page), llama_persona_move::done, "her storage attached again");
    const int32_t read = llama_persona_read_file(back, path.c_str(), 5);
    fprintf(stderr, "test-persona-pool: restart, rows %u then %u: storage %zu then %zu bytes, her record reads: %s\n",
            rows_then, rows_now, stored, now, llama_persona_status_name(read));
    require_move(read, llama_persona_move::done, "her record reads after a restart");
    require_move(llama_persona_bind(m.ctx, A, back), llama_persona_move::done, "she binds after a restart");
    m.pos[A] = pos_a;
    m.next[A] = next_a;
    size_t same = 0;
    for (int s = 0; s < AFTER; ++s) { same += identical(ref[s], m.step(A)); }
    fprintf(stderr, "test-persona-pool: restart, rows %u then %u: her next %d steps byte-identical=%zu of %d\n", rows_then, rows_now, AFTER, same, AFTER);
    require(same == (size_t) AFTER, "her steps after a restart equal never having stopped");
    llama_persona_free(back);
    std::remove(path.c_str());
}

// The worst-case graph is reserved at a mind's rows, one pad of them until the pool's owner says more. A mind who
// grows past what was reserved is still served (the scheduler retakes the reserve when it meets the wider graph), and
// when the owner gives her window the reserve is retaken once. What she computes is the same whenever the owner spoke:
// before her prompt, after it, or never. Against a stream of her own the tokens are compared and the largest
// difference printed: past 512 cells the CPU kernel chunks a stream's K/V and not a row list, so the sums are taken
// in another order there (measured below; a kernel matter, not this reserve's).
static void grows_past_the_reserve(llama_model * model) {
    constexpr int A = 0, LONG = 300, AFTER = 20; // 300 rows: past one pad of 256
    enum said { never, before, after };
    auto run = [&](bool pool, said when) {
        minds m(model, pool);
        std::vector<logits_t> out;
        std::mt19937 rng(4242);
        std::uniform_int_distribution<int> pick(10, m.n_vocab - 1);
        if (when == before) {
            require(!llama_persona_pool_set_minds(m.ctx, 0) && !llama_persona_pool_set_minds(m.ctx, MINDS + 1), "no such number of minds");
            require(llama_persona_pool_set_minds(m.ctx, 1), "one mind a step, said before the rows so they are reserved at that width");
            require(llama_persona_pool_set_rows(m.ctx, WINDOW), "the owner gives her window before her prompt");
            // two minds in one batch: refused before anything is computed, and nothing of either is written
            llama_batch_ext_clear(m.batch);
            m.add(A, 11, true);
            m.add(1, 12, true);
            require(llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, m.batch) != 0, "more minds than the owner said step together are refused");
            require(llama_memory_seq_pos_max(llama_get_memory(m.ctx), A) < 0 && llama_memory_seq_pos_max(llama_get_memory(m.ctx), 1) < 0,
                    "a refused batch wrote nothing");
            m.pos[A] = 0;
            m.pos[1] = 0;
        }
        llama_batch_ext_clear(m.batch);
        int32_t last = -1;
        for (int i = 0; i < LONG; ++i) {
            last = m.add(A, pick(rng), i + 1 == LONG);
        }
        m.decode("a prompt longer than the reserve");
        out.push_back(m.take(last, A));
        if (when == after) {
            require(llama_persona_pool_set_rows(m.ctx, WINDOW), "the owner gives her window after her prompt");
        }
        for (int s = 0; s < AFTER; ++s) {
            out.push_back(m.step(A));
        }
        return out;
    };
    const auto each = run(false, never);
    const auto ref  = run(true, before);
    const auto late = run(true, after);
    const auto none = run(true, never);
    size_t same_late = 0, same_none = 0, same_stream = 0, same_token = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        same_late   += identical(ref[i], late[i]);
        same_none   += identical(ref[i], none[i]);
        same_stream += identical(ref[i], each[i]);
        same_token  += greedy(ref[i]) == greedy(each[i]);
        for (size_t j = 0; j < ref[i].size(); ++j) {
            max_diff = std::max(max_diff, std::fabs(ref[i][j] - each[i][j]));
        }
    }
    fprintf(stderr, "test-persona-pool: past the reserve (%d rows, reserved for 256): byte-identical to rows said before her prompt: "
            "said after %zu of %zu, never said %zu of %zu; against a stream of her own: byte-identical %zu, same-token %zu of %zu, max|diff|=%g\n",
            LONG, same_late, ref.size(), same_none, ref.size(), same_stream, same_token, ref.size(), (double) max_diff);
    require(same_late == ref.size(), "the reserve retaken at her window changes nothing she computes");
    require(same_none == ref.size(), "a mind past the reserve is served the same with the reserve never raised");
    require(same_token == ref.size(), "her tokens equal a stream of her own");
}

// the pool under pressure and a mind paged many times: (1) a page-in into a pool with fewer free cells than her rows is
// refused (no_free_cell) and changes nothing; once another mind's cells are cut she pages in; (2) she pages out and
// back in before each of her next steps. Her steps equal never having left: she attends only to her own cells, so her
// outputs are a function of her own history alone.
static void pressure_and_repeated_pages(llama_model * model) {
    constexpr int A = 0, B = 1, C = 2, STEPS_A = 40;
    const llama_persona_identity who_a { 0xA, 3 };

    std::vector<logits_t> ref;
    {
        minds r(model, true);
        r.prefill(A);
        for (int s = 0; s < STEPS_A; ++s) {
            ref.push_back(r.step(A));
        }
    }

    minds m(model, true);
    m.prefill(A);
    m.prefill(B);
    m.prefill(C);
    std::vector<logits_t> got;
    got.push_back(m.step(A));
    llama_memory_t mem = llama_get_memory(m.ctx);

    // (1) A out; C fills the pool until fewer cells are free than A's rows
    llama_persona_blocks a;
    require_move((int32_t) m.ctx->persona_prepare(a), llama_persona_move::done, "prepare A (pressure)");
    require_move((int32_t) m.ctx->persona_save(A, a, who_a), llama_persona_move::done, "A out before the pool fills");
    // with A out, the pool holds B and C: their cells are their positions (none shared)
    const uint32_t a_rows = (uint32_t) m.pos[A];
    const uint32_t size   = llama_n_ctx(m.ctx);
    auto used = [&] { return (uint32_t) (m.pos[B] + m.pos[C]); };
    while (size - used() >= a_rows) {
        const uint32_t room = size - used() - a_rows + 1; // just past what she needs
        llama_batch_ext_clear(m.batch);
        for (uint32_t i = 0; i < std::min<uint32_t>(room, WINDOW); ++i) {
            m.add(C, 11 + (i % 97), false);
        }
        m.decode("C fills the pool");
    }
    const uint32_t used_full = used();
    require(llama_persona_pool_free_cells(m.ctx) == size - used_full && size - used_full < a_rows,
            "the pool's free count is the cells no mind holds, and says beforehand that she does not fit");
    require(llama_memory_seq_pos_max(mem, C) + 1 == m.pos[C], "C holds every position she decoded");
    require_move((int32_t) m.ctx->persona_load(A, 0, a, who_a), llama_persona_move::no_free_cell,
                 "a page-in into a pool without room is refused");
    require(llama_memory_seq_pos_max(mem, A) < 0 && llama_memory_seq_pos_max(mem, C) + 1 == m.pos[C],
            "a refused page-in changes nothing");
    // C leaves the pool (retired): room for A
    require(llama_memory_seq_rm(mem, C, -1, -1), "C leaves the pool");
    m.pos[C] = 0;
    require(llama_persona_pool_free_cells(m.ctx) == size - used() && size - used() >= a_rows, "the free count says she fits once C left");
    require_move((int32_t) m.ctx->persona_load(A, 0, a, who_a), llama_persona_move::done, "A pages in once there is room");

    // (2) out and in before each of her next steps
    int pages = 0;
    while ((int) got.size() < STEPS_A) {
        require_move((int32_t) m.ctx->persona_save(A, a, who_a), llama_persona_move::done, "A out (repeated)");
        m.step(B);
        require_move((int32_t) m.ctx->persona_load(A, 0, a, who_a), llama_persona_move::done, "A in (repeated)");
        ++pages;
        got.push_back(m.step(A));
    }
    size_t same = 0;
    for (int s = 0; s < STEPS_A; ++s) {
        same += identical(ref[s], got[s]);
    }
    fprintf(stderr, "test-persona-pool: pressure: pool %u cells, %u used when full, A %u rows: no_free_cell then done; "
            "%d pages between her steps; her %d steps byte-identical=%zu of %d\n",
            size, used_full, a_rows, pages + 1, STEPS_A, same, STEPS_A);
    require(same == (size_t) STEPS_A, "her steps equal never having left, under pressure and paged before each step");
}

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

    KV_TYPE_K = params.cache_type_k;
    KV_TYPE_V = params.cache_type_v;
    fprintf(stderr, "test-persona-pool: K as %s, V as %s\n", ggml_type_name(KV_TYPE_K), ggml_type_name(KV_TYPE_V));

    pool_equals_streams(model);
    paged_equals_resident(model, false);
    paged_equals_resident(model, true);
    paged_image_equals_resident(model);
    pressure_and_repeated_pages(model);
    grows_past_the_reserve(model);
    survives_a_restart(model, WINDOW, WINDOW);
    // regression for the M5 2026-12-11 (6c50a2f1 cold at three restarts): what this catches: a record bounded by the rows she holds, refusing a mind who lived more positions
    survives_a_restart(model, WINDOW, WINDOW, 64);
    oldest_rows_out_and_back(model);
    oldest_rows_out_under_a_shared_head(model);

    llama_model_free(model);
    fprintf(stderr, "test-persona-pool: ok\n");
    return 0;
}
