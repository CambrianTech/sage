// what this catches: moving a persona's state between the memory and host memory (llama_context::persona_save /
// persona_load, CONTINUUM-ENGINE 4.14) changing her state, or a refused move changing anything. Every move must leave
// her next tokens' logits byte-identical to decoding in place: out of one stream and into another bound to her own
// sequence id, the mirror direction, a same-stream round trip, and two live personas exchanging streams. Refusals
// (stream holding state, blocks not prepared, layout mismatch, sequence holding state) must be typed and change
// nothing. Runs on a plain KV model and on a hybrid (attention + recurrent, e.g. a tiny random qwen35moe from
// `test-llama-archs -a qwen35moe -o DIR`); the same interface covers both.
//
// Measure mode (-n N, a prompt of N tokens): only the timed move runs. It reports what recomputing her costs (the
// prefill of her N tokens) against the fenced save and load of her native state (bytes, ms, GB/s), and still requires
// her next tokens to be byte-identical after the move.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include "../src/llama-context.h"
#include "../src/llama-persona.h"
#include "../src/llama-persona-kept.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-memory-hybrid-idx.h"

#include <algorithm>
#include <atomic>
#include <new>
#include <cmath>
#include <cerrno>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "continuum-lazy-memory.h"

// allocation fault injection: while armed, every allocation in this process throws std::bad_alloc
static std::atomic<bool> g_fail_alloc { false };

static void * checked_alloc(std::size_t n) {
    if (g_fail_alloc.load(std::memory_order_relaxed)) {
        throw std::bad_alloc();
    }
    if (void * p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
void * operator new(std::size_t n) { return checked_alloc(n); }
void * operator new[](std::size_t n) { return checked_alloc(n); }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, std::size_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }

// this run's own directory for the files it writes: runs at once (ctest -j, two nodes' builds on one host) never share
// a path, so one run never reads a file another run removed (an uncaught file_size error, 16 of 24 under load, 12-10)
// (removed at exit, whichever path returns; held for the process so the exit handler outlives every static)
static std::filesystem::path scratch(const char * name) {
    static const std::filesystem::path * dir = [] {
        auto * d = new std::filesystem::path(std::filesystem::temp_directory_path() /
                       ("test-persona-blocks-" + std::to_string(std::random_device{}()) + "-" + std::to_string(std::random_device{}())));
        std::filesystem::create_directories(*d);
        return d;
    }();
    static const bool removed_at_exit = std::atexit([] {
        std::error_code ignored; // a run that cannot clean its own scratch leaves it in the temp directory, nothing more
        std::filesystem::remove_all(*dir, ignored);
    }) == 0;
    (void) removed_at_exit;
    return *dir / name;
}

static void require(bool condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "FAILED: %s\n", message);
        std::exit(1);
    }
}

static void require_move(llama_persona_move got, llama_persona_move want, const char * what) {
    if (got != want) {
        fprintf(stderr, "FAILED: %s: got %s, want %s\n", what, llama_persona_move_name(got), llama_persona_move_name(want));
        std::exit(1);
    }
}

static void require_identical(const char * what, const std::vector<float> & want, const std::vector<float> & got) {
    float max_diff = 0.0f;
    for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
        max_diff = std::max(max_diff, std::fabs(want[i] - got[i]));
    }
    const bool identical = want.size() == got.size() && std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0;
    fprintf(stderr, "%s: byte-identical=%d max|diff|=%g\n", what, identical ? 1 : 0, max_diff);
    require(identical, what);
}

static void require_finite(const char * what, const std::vector<float> & got) {
    require(std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }), what);
}

// the owners in this test: each persona's blocks are saved and loaded under her identity
static const llama_persona_identity A { 0xA, 1 };
static const llama_persona_identity B { 0xB, 1 };

struct fixture {
    llama_context * ctx     = nullptr;
    int             n_vocab = 0;
    int             n_prompt = 24;

    std::vector<float> decode_one(llama_seq_id seq, llama_token token, llama_pos pos) {
        common_batch b(ctx);
        b.add(token, pos, seq, true);
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "decode a token");
        const float * l = llama_get_logits_ith(ctx, 0);
        std::vector<float> out(l, l + n_vocab);
        return out;
    }

    // drafted tokens verified in ONE ubatch, as serving verifies a draft: the recurrent memory snapshots
    // the state after each of them, so a rejected tail rolls back to a snapshot this ubatch wrote
    void decode_drafts(llama_seq_id seq, const std::vector<llama_token> & tokens, llama_pos pos) {
        common_batch b(ctx);
        for (size_t i = 0; i < tokens.size(); ++i) {
            b.add(tokens[i], pos + (llama_pos) i, seq, true);
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "decode the drafts");
    }


    // her prompt (salt makes two personas' prompts differ), decoded in batches of n_batch
    int n_batch = 2048;
    void prompt(llama_seq_id seq, int salt) {
        common_batch b(ctx);
        for (int i0 = 0; i0 < n_prompt; i0 += n_batch) {
            b.clear();
            for (int i = i0; i < std::min(n_prompt, i0 + n_batch); ++i) {
                b.add(1 + (i * 7 + salt * 13) % (n_vocab - 1), i, seq, false);
            }
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "decode a prompt");
        }
    }

    // her next two tokens decoded in place from a clear memory: the reference
    std::vector<std::vector<float>> reference(llama_seq_id seq, int salt) {
        llama_memory_clear(llama_get_memory(ctx), true);
        prompt(seq, salt);
        std::vector<std::vector<float>> out;
        out.push_back(decode_one(seq, 3 % n_vocab, n_prompt));
        out.push_back(decode_one(seq, 5 % n_vocab, n_prompt + 1));
        return out;
    }

    void require_continues(const char * what, llama_seq_id seq, const std::vector<std::vector<float>> & ref) {
        char label[160];
        snprintf(label, sizeof(label), "%s: first token", what);
        require_identical(label, ref[0], decode_one(seq, 3 % n_vocab, n_prompt));
        snprintf(label, sizeof(label), "%s: second token", what);
        require_identical(label, ref[1], decode_one(seq, 5 % n_vocab, n_prompt + 1));
    }

    llama_pos pos_max(llama_seq_id seq) const { return llama_memory_seq_pos_max(llama_get_memory(ctx), seq); }
};

// the bytes of each scratch a context's streams view while no mind is bound: one per K/V cache (attention, indexer)
static std::vector<size_t> scratch_sizes(llama_context * ctx) {
    std::vector<size_t> out;
    llama_memory_i * memory = llama_get_memory(ctx);
    auto add = [&](const llama_kv_cache * kv) {
        if (kv != nullptr && kv->persona_storage_bytes() > 0) {
            out.push_back(kv->persona_storage_bytes());
        }
    };
    add(dynamic_cast<llama_kv_cache *>(memory));
    if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory)) {
        add(hybrid->get_mem_attn());
    }
    if (auto * indexed = dynamic_cast<llama_memory_hybrid_idx *>(memory)) {
        add(indexed->get_mem_idx());
    }
    return out;
}

// what this catches (the M5, 2026-12-23..25: every gene signature of one bucket and two of a mind's memories embedded as
// 1024 NaN): a stream's scratch taken from the allocator, which hands back a freed block with its bytes. The rows no
// step wrote are read under the attention mask, so what the process had freed before a context was made decided that
// context's outputs. A request on a stream no mind is bound to computes the same finite logits whatever was freed.
static void an_unbound_stream_reads_zero_where_it_wrote_nothing(const common_params & given, const fixture & shape) {
    // one stream over a window wide enough that its scratch is a block the allocator keeps and hands back whole (32 MB
    // at the generated models' 1 KiB a cell; macOS did so from 14 to 117 MB, 2026-12-25)
    common_params params = given;
    params.n_parallel = 1;
    params.n_ctx      = 32768;
    params.warmup     = false; // a warmup's clear zeroes the page it reached: a context serving makes runs none
    std::vector<size_t> scratches;
    auto request = [&](const char * what) {
        common_init_result_ptr init = common_init_from_params(params);
        fixture f = shape;
        f.ctx = init->context();
        require(f.ctx != nullptr, "a context of its own for the request");
        scratches = scratch_sizes(f.ctx);
        const auto logits = f.reference(0, 1);
        for (const auto & token : logits) {
            require_finite(what, token);
        }
        return logits;
    };
    const auto clean = request("a request on an unbound stream computes finite logits");
    // blocks of each scratch's size freed with every 16-bit value in them a NaN: what a dropped buffer of text or floats
    // leaves for the next allocation of that size
    std::vector<std::pair<void *, size_t>> blocks;
    for (size_t bytes : scratches) {
        for (int i = 0; i < 4; ++i) {
            blocks.emplace_back(std::malloc(bytes), bytes);
            require(blocks.back().first != nullptr, "a block of a scratch's size");
        }
    }
    for (auto [block, bytes] : blocks) {
        std::memset(block, 0xFF, bytes);
    }
    for (auto [block, bytes] : blocks) {
        std::free(block);
    }
    const auto after = request("a request on an unbound stream computes finite logits after blocks of NaN were freed");
    require_identical("an unbound stream after blocks of NaN were freed: first token", clean[0], after[0]);
    require_identical("an unbound stream after blocks of NaN were freed: second token", clean[1], after[1]);
}

// what this catches (Cormac's review of c779bf631): the cut a write makes to the rows a stream keeps for each mind.
// A write in the middle of her range keeps the larger untouched side, so only the smaller side and the written rows
// are copied again; a write beside it leaves it whole; a load holds hers whole and cuts every other mind's.
static void kept_ranges_cut_by_writes() {
    llama_persona_kept kept;
    kept.hold(7, 26);
    kept.written(6, 7); // her rows 6..7 rewritten: [0,6) is smaller than [8,26)
    llama_persona_kept::range r = kept.of(7);
    require(r.lo == 8 && r.hi == 26, "a middle write keeps the larger side past it");
    kept.hold(7, 26);
    kept.written(20, 21); // [0,20) is larger than [22,26)
    r = kept.of(7);
    require(r.lo == 0 && r.hi == 20, "a middle write keeps the larger side before it");
    kept.hold(7, 26);
    kept.written(26, 40); // past her rows
    r = kept.of(7);
    require(r.lo == 0 && r.hi == 26, "a write beside her rows leaves them whole");
    kept.hold(9, 8); // another mind's 8 rows overwrite her first 8
    r = kept.of(7);
    require(r.lo == 8 && r.hi == 26 && kept.of(9).hi == 8, "a load holds hers and cuts the others");
    kept.written(0, 30);
    require(kept.of(7).hi == 0 && kept.of(9).hi == 0 && kept.ranges.empty(), "a write over everything ends every claim");
    require(kept.of(0).hi == 0, "rows never stored are never kept");
    // what this catches (the M5, 2026-12-09 22:28Z: same-stream binds copying a median 362 MB): one batch filling a
    // hole below her end and appending past it cut every row between them. Each contiguous run cuts only itself.
    kept.hold(7, 26);
    kept.written(std::vector<uint32_t>{ 27, 26, 3, 28 }); // row 3 (a hole) and an append at 26..28, out of order
    r = kept.of(7);
    require(r.lo == 4 && r.hi == 26, "a hole and an append cut only the hole's side, never the rows between them");
    fprintf(stderr, "kept ranges: middle, beside, load, whole and run-by-run writes cut as specified\n");
}

// what this catches: borrowed rows (a checkpoint written into her slab) that free or outlive the caller's memory, lose
// the view when moved or swapped, count the caller's bytes as their own, or grow into memory they were not given.
static void test_borrowed_rows() {
    std::vector<uint8_t> extent(64, 0xAB);
    llama_persona_rows rows;
    rows.resize(16);
    std::memset(rows.data(), 0x11, 16);
    rows.bind(extent.data(), 48);
    require(rows.bound() && rows.data() == extent.data() && rows.size() == 48, "bound rows view the caller's bytes");
    require(rows.capacity() == 0, "bound rows own no host bytes: the buffer they held is freed");
    rows.resize(48);
    require(rows.bound() && rows.data() == extent.data(), "a resize to the size it views keeps the view");

    llama_persona_rows moved(std::move(rows));
    require(moved.bound() && moved.data() == extent.data() && moved.size() == 48, "a move carries the view");
    require(!rows.bound() && rows.data() == nullptr && rows.empty(), "the moved-from rows hold no pointer");

    llama_persona_rows owned;
    owned.resize(8);
    std::memset(owned.data(), 0x22, 8);
    owned.swap(moved);
    require(owned.bound() && owned.data() == extent.data() && owned.size() == 48, "a swap carries the view");
    require(!moved.bound() && moved.size() == 8 && moved.data()[0] == 0x22, "and the owned rows the other way");

    owned.data()[0] = 0x33;
    owned.resize(56); // another size: leaves the caller's memory, the kept bytes copied once
    require(!owned.bound() && owned.data() != extent.data() && owned.size() == 56, "a view never grows in place");
    require(owned.data()[0] == 0x33 && owned.data()[47] == 0xAB, "its bytes went with it");
    require(extent[48] == 0xAB && extent[63] == 0xAB, "and nothing was written past the view");

    llama_persona_rows again;
    again.bind(extent.data(), 32);
    again.unbind();
    require(!again.bound() && again.data() == nullptr && again.empty() && again.capacity() == 0, "unbound rows hold no pointer");
    again.bind(extent.data(), 0);
    require(!again.bound() && again.empty(), "a view of nothing is no view");
}

int main(int argc, char ** argv) {
    test_borrowed_rows(); // needs no model
    common_params params;
    params.kv_unified      = false; // one attention stream per sequence
    params.n_parallel      = 2;
    params.n_ctx           = 512;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; // V rows contiguous
    // --test-rs-seq N: the speculative configuration serving uses (draft-mtp, n_max N), which gives the context N
    // rollback snapshot groups (common_params_speculative::need_n_rs_seq); stripped before the common parse
    std::vector<char *> args(argv, argv + argc);
    // --test-core N: the Core's own shape (one stream, so a move is by pointer where the buffers are host-addressed):
    // two minds of N prompt tokens switched A, B, A, B; each one's next tokens must equal her isolated control
    int core_depth = 0;
    for (size_t i = 1; i + 1 < args.size(); ++i) {
        if (std::strcmp(args[i], "--test-core") == 0) {
            core_depth     = std::atoi(args[i + 1]);
            params.n_parallel = 1;
            params.n_ctx   = core_depth + 64;
            args.erase(args.begin() + i, args.begin() + i + 2);
            break;
        }
    }
    // --core-window W: the Core's window W cells, past what the minds use (serving: the model's whole window, each mind
    // holding a part of it), so her storage is mostly never reached
    for (size_t i = 1; i + 1 < args.size(); ++i) {
        if (std::strcmp(args[i], "--core-window") == 0) {
            params.n_ctx = std::atoi(args[i + 1]);
            args.erase(args.begin() + i, args.begin() + i + 2);
            break;
        }
    }
    // --core-streams S: the same Core test on a context of S streams, each her whole window (UNIFIED-PAGING "A mind's
    // memory": her storage is one slot at any stream count, copied by changed rows where one stream cannot view it)
    for (size_t i = 1; i + 1 < args.size(); ++i) {
        if (std::strcmp(args[i], "--core-streams") == 0) {
            const int streams = std::atoi(args[i + 1]);
            params.n_parallel = streams;
            params.n_ctx      = (core_depth + 64) * streams;
            args.erase(args.begin() + i, args.begin() + i + 2);
            break;
        }
    }
    for (size_t i = 1; i + 1 < args.size(); ++i) {
        if (std::strcmp(args[i], "--test-rs-seq") == 0) {
            params.speculative.types       = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            params.speculative.draft.n_max = std::atoi(args[i + 1]);
            args.erase(args.begin() + i, args.begin() + i + 2);
            break;
        }
    }
    kept_ranges_cut_by_writes();
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    ggml_backend_load_all();
    common_init_result_ptr init = common_init_from_params(params);
    fixture f;
    f.ctx = init->context();
    require(f.ctx != nullptr, "context");
    f.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(f.ctx)));
    llama_context & ctx = *f.ctx;

    f.n_batch = (int) llama_n_batch(f.ctx);
    an_unbound_stream_reads_zero_where_it_wrote_nothing(params, f);

    llama_persona_blocks a, b;
    require_move(ctx.persona_prepare(a), llama_persona_move::done, "prepare persona a");
    require_move(ctx.persona_prepare(b), llama_persona_move::done, "prepare persona b");

    if (core_depth > 0) {
        // what this catches (Codex's validator for a move by pointer): a switch that leaves a built graph reading the
        // other mind's storage, or a storage exchanged with the wrong layer. A and B at the same shape, switched
        // A/B/A/B through one stream; each mind's next tokens equal her own isolated control after every switch.
        f.n_prompt = core_depth;
        auto control = [&](int salt) {
            llama_memory_clear(llama_get_memory(f.ctx), true);
            f.prompt(0, salt);
            return f.reference(0, salt);
        };
        const auto ref_a = control(1);
        const auto ref_b = control(2);
        int64_t moved_us = 0;
        int moves = 0;
        auto timed = [&](llama_persona_move got, const char * what) {
            require_move(got, llama_persona_move::done, what);
            ++moves;
        };
        auto switch_to = [&](llama_persona_blocks & out, const llama_persona_identity & out_who, llama_persona_blocks & in, const llama_persona_identity & in_who, const char * what) {
            llama_synchronize(f.ctx);
            const int64_t t = ggml_time_us();
            timed(ctx.persona_save(0, out, out_who), what);
            timed(ctx.persona_load(0, 0, in, in_who), what);
            const int64_t us = ggml_time_us() - t;
            moved_us += us;
            fprintf(stderr, "core: switch %.3f ms: %s\n", us / 1e3, what);
        };
        // each mind's storage is memory this test owns (the block layer's role: her mapped file), attached before her
        // first move; page-aligned by hand so the check runs the same on every platform
        const size_t storage = llama_persona_storage_bytes(f.ctx);
        // her storage attaches on every device (UNIFIED-PAGING.md "One kind of block"): viewed where the KV device wraps
        // host memory, her rows' home that moves copy through where it cannot (CUDA). Both run every check below.
        require(storage > 0, "the Core has storage for her");
        fprintf(stderr, "core: her storage: attached, %s\n", llama_persona_storage_viewable(f.ctx) ? "viewed by the device" : "copied through (a slot of several streams, or a discrete device)");
        const size_t page = 1u << 16;
        lazy_memory mem_a(storage + page), mem_b(storage + page);
        require(mem_a.at != nullptr && mem_b.at != nullptr, "her storage mapped");
        auto aligned = [&](lazy_memory & m) { return m.at; }; // mapped memory starts on a page
        const size_t attachable = storage + page;
        require_move(llama_get_memory(f.ctx)->persona_attach_storage(a, aligned(mem_a), attachable), llama_persona_move::done, "A's storage attached");
        require_move(llama_get_memory(f.ctx)->persona_attach_storage(b, aligned(mem_b), attachable), llama_persona_move::done, "B's storage attached");
        require_move(llama_get_memory(f.ctx)->persona_attach_storage(a, aligned(mem_a), attachable), llama_persona_move::stream_not_empty, "attached once");
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);                                   // A in the stream
        require_move(ctx.persona_save(0, a, A), llama_persona_move::done, "A out to bring B in");
        f.prompt(0, 2);                                   // B in the emptied stream
        switch_to(b, B, a, A, "B out, A in");
        // her prompt's end kept, so she is cut back to it as serving cuts her (a checkpoint rewind: a recurrent memory
        // refuses a plain seq_rm no snapshot covers)
        llama_persona_checkpoint * boundary = llama_persona_checkpoint_init();
        require(boundary != nullptr, "a checkpoint at A's prompt end");
        require_move((llama_persona_move) llama_persona_checkpoint_take(f.ctx, 0, A.persona, A.epoch, boundary), llama_persona_move::done, "A's prompt end kept");
        f.require_continues("A after B", 0, ref_a);
        // A decoded two tokens past her control; her control's next two were measured from n_prompt, so cut her back
        require_move((llama_persona_move) llama_persona_checkpoint_rewind(f.ctx, 0, A.persona, A.epoch, boundary), llama_persona_move::done, "A cut back to her prompt end");
        llama_persona_checkpoint_free(boundary);
        switch_to(a, A, b, B, "A out, B in");
        // what this catches (the M5, 2026-12-21: a first step past 200k ran 94 ms against 40): a bind that regroups and
        // re-pools every pool of hers though her cells came back where they were. Where the memory pools indexer keys,
        // B binds with the layout she left with and nothing pending, and A leaves with hers
        auto * pooled = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(f.ctx));
        const bool kpool = pooled != nullptr && pooled->get_mem_idx() != nullptr && pooled->get_kpool() > 0;
        if (kpool) {
            require(!b.idx_layout.held, "B bound: her kept layout was given back");
            require(pooled->mem_idx_stale_get()[0] == llama_memory_hybrid_idx::POS_CLEAN, "B bound with her pools as she left them: nothing regroups");
            require(a.idx_layout.held, "A left with her layout");
            require(a.idx_layout.stale == f.n_prompt, "A left with the cut she made pending on her layout");
        }
        f.require_continues("B after A", 0, ref_b);
        switch_to(b, B, a, A, "B out, A in, for the timing");
        // what this catches (Codex): a bind restoring her layout clean over an edit she left pending. A was cut back to
        // n_prompt before she left, never decoded after: that edit is still to regroup when she returns
        if (kpool) {
            require(pooled->mem_idx_stale_get()[0] == f.n_prompt, "A returns with the edit she left pending");
        }
        // what this catches: a carried layout that selects other pools than a full regroup would: after her cut and two
        // switches, her next tokens equal her control (built in place from a clear memory, every pool grouped fresh)
        f.require_continues("A after her pending cut was carried", 0, ref_a);
        llama_memory_seq_rm(llama_get_memory(f.ctx), 0, f.n_prompt, -1);
        if (kpool) {
            fprintf(stderr, "core: pooled indexer layout kept across switches; her pending cut at %d carried\n", f.n_prompt);
        }
        switch_to(a, A, b, B, "A out, B in, for the timing");
        // the graph a move costs (measured last: a recurrent state cannot be cut back after): B's first token after
        // her switch (a graph built against the new storage) against her second (the graph reused); switched again first
        const int64_t t_first = ggml_time_us();
        f.decode_one(0, 7 % f.n_vocab, f.n_prompt + 2);
        llama_synchronize(f.ctx);
        const int64_t first_us = ggml_time_us() - t_first;
        const int64_t t_second = ggml_time_us();
        f.decode_one(0, 11 % f.n_vocab, f.n_prompt + 3);
        llama_synchronize(f.ctx);
        const int64_t second_us = ggml_time_us() - t_second;
        fprintf(stderr, "core: token after a switch %.2f ms, the next %.2f ms\n", first_us / 1e3, second_us / 1e3);
        // what this catches (the M5, 2026-12-12): her whole window made resident by a bind, though she uses a part of it
        fprintf(stderr, "core: her storage %.1f MB each; resident A %.1f MB, B %.1f MB (%d of %u cells used)\n", storage / 1e6,
                mem_a.resident() / 1e6, mem_b.resident() / 1e6, f.n_prompt + 4, llama_n_ctx(f.ctx));
        // what this catches (the Rust engine binds a new mind before her first token, 2026-11-25): a fresh bind of
        // blocks never saved (no sequence yet) renaming sequence -1, which wrote past the cells' arrays and corrupted
        // the heap. Fresh blocks with attached storage bind, decode straight into it, and continue as her control.
        {
            llama_persona_blocks fresh;
            require_move(ctx.persona_prepare(fresh), llama_persona_move::done, "prepare a fresh mind");
            lazy_memory mem_c(storage + page);
            require_move(llama_get_memory(f.ctx)->persona_attach_storage(fresh, aligned(mem_c), attachable), llama_persona_move::done, "her storage attached");
            // what this catches (the M5, 2026-12-21 18:47Z): attached storage no page of which is wrapped yet read as one
            // resident page of her whole window, so a mind restored from her file was bound with no room made for her
            const bool held_nothing = fresh.kv.storage.page_count() == 0 && fresh.kv.storage.reached_bytes() == 0;
            switch_to(b, B, fresh, A, "B out, a fresh mind in");
            f.prompt(0, 1);
            // what this catches (the M5, 2026-12-12 16:41Z): every parked mind's reached pages stayed resident until the
            // device's working set was spent and a command buffer failed out of memory. The memory owner ends a parked
            // mind's residency (UNIFIED-PAGING.md "The pager"); her bind requests it again, and she reads as her control.
            switch_to(fresh, A, b, B, "the fresh mind parks, B in");
            llama_kv_storage & hers = fresh.kv.storage;
            const uint32_t n = hers.page_count();
            // more than one page is storage read by page, whatever it says of itself: --core-window 768 gives three
            require(n <= 1 || held_nothing, "attached, not yet bound: the device held nothing of hers");
            if (n > 1) { // her storage read by page (a device that views her storage, at a window of several pages)
                require(b.kv.storage.viewer != nullptr && hers.viewer == nullptr, "B bound, she is parked");
                std::vector<size_t> bytes(n);
                uint32_t reached = 0, first = n, second = n;
                for (uint32_t p = 0; p < n; ++p) {
                    bytes[p] = hers.page_bytes(p);
                    if (bytes[p] > 0) {
                        ++reached;
                        second = first < n && second == n ? p : second;
                        first  = std::min(first, p);
                    }
                }
                // what this catches (Codex on 23de09be0): a mind inside one page proves nothing of releasing one page of
                // several; her prompt crosses a page boundary and never reaches the last page
                require(reached >= 2 && second < n, "her rows reach at least two pages");
                require(n < 3 || reached < n, "and leave one untouched");
                // what this catches (the M5, 2026-12-21 15:58Z): relief could only end her whole residency, so a 1 GB
                // deficit let a 6.6 GB mind go and she refaulted all of it 1.7 s later. One page goes alone.
                const size_t before = hers.reached_bytes();
                require(hers.set_pages_resident(first, 1, false) == 1, "one page of hers let go while she is parked");
                require(!hers.page_resident(first), "that page is let go");
                require(hers.page_resident(second), "her other reached page stays resident");
                for (uint32_t p = 0; p < n; ++p) {
                    require(p == first || hers.page_resident(p), "every other page stays resident");
                    require(hers.page_bytes(p) == bytes[p], "no page's bytes change: residency is not storage");
                }
                require(hers.reached_bytes() == before, "her reached bytes are her storage, whatever is resident");
                require(hers.set_pages_resident(first, 1, false) == 0, "ending it again changes nothing");
                fprintf(stderr, "core: one page of her residency ended while parked: %u pages of %u reached, %.1f MB on the device\n", reached, n, before / 1e6);
            } else {
                fprintf(stderr, "core: her storage is not read by page here (%u pages): no page to end\n", n);
            }
            switch_to(b, B, fresh, A, "B out, the fresh mind back");
            for (uint32_t p = 0; p < fresh.kv.storage.page_count(); ++p) {
                require(fresh.kv.storage.page_resident(p), "her bind requested the page she had let go");
            }
            f.require_continues("a fresh mind bound before her first token, parked and back", 0, ref_a);
            require_move(ctx.persona_save(0, fresh, A), llama_persona_move::done, "the fresh mind out");
            require(fresh.seq == 0, "her blocks carry the sequence she was saved from");
        }
        uintmax_t with_rows = 0; // her file with her rows in it, for the same prompt: what her record must undercut
        // her file from her own storage, read into a fresh persona and bound on the Core: she continues as her control
        {
            auto st = [](int32_t s) { return (llama_persona_move) s; };
            const std::string path = scratch("core.cpb").string();
            llama_memory_clear(llama_get_memory(f.ctx), true);
            f.prompt(0, 1);
            llama_persona * saved = llama_persona_init(f.ctx, 0xC, 1);
            require(saved != nullptr, "a persona to write");
            require_move(st(llama_persona_save(f.ctx, 0, saved)), llama_persona_move::done, "her save on the Core");
            const int64_t t_write = ggml_time_us();
            require_move(st(llama_persona_write_file(saved, path.c_str(), 7)), llama_persona_move::done, "her file from her storage");
            const int64_t written_us = ggml_time_us() - t_write;
            // what this catches (Codex, #205): her file read over blocks that still hold the pool layout she left a slot
            // with. The read replaces her rows, so the layout goes with them, or a bind would take cells the file never
            // wrote for hers; a read refused before it writes leaves her blocks, layout too, as they were.
            if (kpool) {
                require(saved->blocks.idx_layout.held, "she left the slot with her layout");
                require(st(llama_persona_read_file(saved, path.c_str(), 8)) != llama_persona_move::done, "a file of another generation is refused");
                require(saved->blocks.idx_layout.held, "a refused read leaves her layout as it was");
                require_move(st(llama_persona_read_file(saved, path.c_str(), 7)), llama_persona_move::done, "her file read over her own blocks");
                require(!saved->blocks.idx_layout.held, "a read that replaced her rows dropped the layout that named the old ones");
                llama_memory_clear(llama_get_memory(f.ctx), true);
                require_move(st(llama_persona_bind(f.ctx, 0, saved)), llama_persona_move::done, "she binds from her file over her own blocks");
                require(pooled->mem_idx_stale_get()[0] == 0, "her pools regroup whole from the cells her file brought");
                f.require_continues("her after her file over her own blocks", 0, ref_a);
                require_move(st(llama_persona_save(f.ctx, 0, saved)), llama_persona_move::done, "she leaves the stream for the next read");
            }
            llama_persona_free(saved);
            llama_persona * back = llama_persona_init(f.ctx, 0xC, 1);
            require(back != nullptr, "a fresh persona to read into");
            const int64_t t_read = ggml_time_us();
            require_move(st(llama_persona_read_file(back, path.c_str(), 7)), llama_persona_move::done, "her file into her storage");
            const int64_t read_us = ggml_time_us() - t_read;
            require_move(st(llama_persona_bind(f.ctx, 0, back)), llama_persona_move::done, "she binds from her file");
            f.require_continues("her after her file", 0, ref_a);
            llama_persona_free(back);
            const auto bytes = std::filesystem::file_size(path);
            with_rows = bytes;
            std::remove(path.c_str());
            fprintf(stderr, "core: her file %.1f MB, write %.1f ms, read %.1f ms\n", bytes / 1e6, written_us / 1e3, read_us / 1e3);
        }
        // what this catches (UNIFIED-PAGING slice 2, custody by rename): her attention rows copied through a staging
        // buffer at every stop and back at every restore, though her attached storage (her mapped file) already holds
        // them. With storage attached her record carries none of her rows; a fresh persona that attaches the same memory
        // takes only her record and continues as her control. Without attached storage the record is refused.
        {
            auto st = [](int32_t s) { return (llama_persona_move) s; };
            const std::string path = scratch("core-attached.cpb").string();
            lazy_memory mem_c(storage + page);
            llama_memory_clear(llama_get_memory(f.ctx), true);
            llama_persona * saved = llama_persona_init(f.ctx, 0xD, 1);
            require(saved != nullptr, "a persona to write");
            require_move(st(llama_persona_storage_attach(f.ctx, saved, aligned(mem_c), attachable)), llama_persona_move::done, "her storage attached");
            require_move(st(llama_persona_bind(f.ctx, 0, saved)), llama_persona_move::done, "she binds her own storage fresh");
            f.prompt(0, 1);
            require_move(st(llama_persona_save(f.ctx, 0, saved)), llama_persona_move::done, "her save into her own storage");
            const int64_t t_write = ggml_time_us();
            require_move(st(llama_persona_write_file(saved, path.c_str(), 11)), llama_persona_move::done, "her record, her rows left in her storage");
            const int64_t written_us = ggml_time_us() - t_write;
            llama_persona_free(saved); // her memory (mem_c) outlives her, as her mapped file does
            llama_persona * bare = llama_persona_init(f.ctx, 0xD, 1);
            require(bare != nullptr, "a persona without storage");
            require_move(st(llama_persona_read_file(bare, path.c_str(), 11)), llama_persona_move::file_mismatch, "a record of rows in storage needs her storage attached");
            // what this catches: a refused record that does not say which check refused it (the M5, 2026-12-10)
            require(std::strstr(llama_persona_last_file_refusal(bare), "storage") != nullptr, "the refusal names her storage");
            llama_persona_free(bare);
            llama_persona * back = llama_persona_init(f.ctx, 0xD, 1);
            require(back != nullptr, "a fresh persona to read into");
            require_move(st(llama_persona_storage_attach(f.ctx, back, aligned(mem_c), attachable)), llama_persona_move::done, "her same storage attached");
            const int64_t t_read = ggml_time_us();
            require_move(st(llama_persona_read_file(back, path.c_str(), 11)), llama_persona_move::done, "her record over her storage");
            const int64_t read_us = ggml_time_us() - t_read;
            llama_memory_clear(llama_get_memory(f.ctx), true);
            require_move(st(llama_persona_bind(f.ctx, 0, back)), llama_persona_move::done, "she binds from her record and her storage");
            f.require_continues("her after her record over her storage", 0, ref_a);
            llama_persona_free(back);
            const auto bytes = std::filesystem::file_size(path);
            std::remove(path.c_str());
            require(with_rows > 0 && bytes < with_rows, "her record carries none of her attention rows (her recurrent rows stay in it)");
            fprintf(stderr, "core: her record %.1f KB over %.1f MB of attached storage, write %.2f ms, read %.2f ms\n", bytes / 1e3, storage / 1e6, written_us / 1e3, read_us / 1e3);
        }
        // what this catches (the M5 on 5919f9264): her storage losing its kind in a move (device_views not carried
        // by llama_kv_storage's move), so a device that views her storage copied through it on every switch
        require(a.kv.storage.viewed() == llama_persona_storage_viewable(f.ctx) && b.kv.storage.viewed() == llama_persona_storage_viewable(f.ctx),
                "her storage moves as the device can: viewed where it views, copied through where it cannot");
        // the move's kind from the storage itself (Codex on 5919f9264: the label read attachment, which every device
        // has now, and said "by pointer" on CUDA, where every move copies)
        // every switch above, the first save of a mind decoded before her storage was attached included (that one
        // carries her rows into her storage once); each switch's own time is the line above it
        fprintf(stderr, "core: depth %d, %d moves in %d switches, %.3f ms in all, %s\n", core_depth, moves, moves / 2, moved_us / 1e3,
                a.kv.storage.viewed() && b.kv.storage.viewed() ? "by pointer (viewed)" : "by copy through her storage");
        fprintf(stderr, "core: device waits %llu, skipped %llu (llama-device-fences)\n", (unsigned long long) f.ctx->device_fences().waits(),
                (unsigned long long) f.ctx->device_fences().skips());
        return 0;
    }

    if (params.n_predict > 0) {
        // measure mode: what recomputing her costs (prefill) vs her native state moved out and back. Recurrent state
        // cannot be rolled back, so the in-place reference comes from a second, clean run.
        f.n_prompt = params.n_predict;
        llama_memory_clear(llama_get_memory(f.ctx), true);
        const int64_t t0 = ggml_time_us();
        f.prompt(0, 1);
        llama_synchronize(f.ctx);
        const int64_t t_prefill = ggml_time_us() - t0;

        const int64_t t1 = ggml_time_us();
        require_move(ctx.persona_save(0, a, A), llama_persona_move::done, "her state out");
        const int64_t t_save = ggml_time_us() - t1;
        size_t bytes = 0;
        for (const auto & v : a.kv.k) { bytes += v.size(); }
        for (const auto & v : a.kv.v) { bytes += v.size(); }
        for (const auto & v : a.rs.rows) { bytes += v.size(); }
        const uint32_t other = 1 - llama_get_memory(f.ctx)->seq_stream(0);
        const int64_t t2 = ggml_time_us();
        require_move(ctx.persona_load(0, other, a, A), llama_persona_move::done, "her state into the other stream");
        const int64_t t_load = ggml_time_us() - t2;
        std::vector<std::vector<float>> moved;
        moved.push_back(f.decode_one(0, 3 % f.n_vocab, f.n_prompt));
        moved.push_back(f.decode_one(0, 5 % f.n_vocab, f.n_prompt + 1));

        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        f.require_continues("her next tokens after the timed move", 0, moved);

        const double gb = bytes / 1e9;
        fprintf(stderr, "measure: n_prompt=%d state=%.1f MB | recompute (prefill) %.1f ms (%.0f tok/s) | "
                        "save %.2f ms (%.2f GB/s) | load %.2f ms (%.2f GB/s) | load is %.0fx faster than recompute\n",
                f.n_prompt, bytes / 1e6, t_prefill / 1e3, f.n_prompt / (t_prefill / 1e6),
                t_save / 1e3, gb / (t_save / 1e6), t_load / 1e3, gb / (t_load / 1e6), (double) t_prefill / t_load);
        return 0;
    }

    const auto ref_a0 = f.reference(0, 1); // persona a on sequence 0
    const auto ref_b1 = f.reference(1, 2); // persona b on sequence 1

    // 1. out of stream 0, into stream 1 bound to her own sequence 0
    llama_memory_clear(llama_get_memory(f.ctx), true);
    f.prompt(0, 1);
    require_move(ctx.persona_save(0, a, A), llama_persona_move::done, "a out");
    require(f.pos_max(0) < 0, "nothing of a is left in the memory");
    require(a.seq == 0, "her blocks carry her sequence");
    // what this catches: the native load trusting its caller. a's blocks under b's identity are refused before
    // anything is written, on the native path itself, not only the public seam.
    require_move(ctx.persona_load(0, 1, a, B), llama_persona_move::wrong_owner, "a's blocks refused under b's identity");
    require(f.pos_max(1) < 0, "the refused load wrote nothing");
    require_move(ctx.persona_load(0, 1, a, A), llama_persona_move::done, "a into stream 1");
    require(f.pos_max(0) == f.n_prompt - 1, "a's sequence holds her prompt");
    f.require_continues("a moved to stream 1", 0, ref_a0);

    // 1b. what this catches: a mind bound only back as the sequence she was saved from, so two streams cannot serve
    // any number of minds. Saved as sequence 0, she binds as sequence 1: her cells answer to 1, nothing is left on 0,
    // and she continues byte-identically.
    llama_memory_clear(llama_get_memory(f.ctx), true);
    f.prompt(0, 1);
    require_move(ctx.persona_save(0, a, A), llama_persona_move::done, "a out (to rebind as another sequence)");
    require_move(ctx.persona_load(1, 1, a, A), llama_persona_move::done, "a bound as sequence 1");
    require(f.pos_max(1) == f.n_prompt - 1 && f.pos_max(0) < 0, "her cells answer to sequence 1 only");
    f.require_continues("a continues as sequence 1", 1, ref_a0);

    // 2. the mirror: b's sequence 1 out of its stream and into the other
    llama_memory_clear(llama_get_memory(f.ctx), true);
    f.prompt(1, 2);
    const uint32_t b_stream = llama_get_memory(f.ctx)->seq_stream(1);
    require_move(ctx.persona_save(1, b, B), llama_persona_move::done, "b out");
    require_move(ctx.persona_load(1, 1 - b_stream, b, B), llama_persona_move::done, "b into the other stream");
    f.require_continues("b moved to the other stream", 1, ref_b1);

    // 3. same-stream round trip
    llama_memory_clear(llama_get_memory(f.ctx), true);
    f.prompt(0, 1);
    const uint32_t a_stream = llama_get_memory(f.ctx)->seq_stream(0);
    require_move(ctx.persona_save(0, a, A), llama_persona_move::done, "a out (round trip)");
    require_move(ctx.persona_load(0, a_stream, a, A), llama_persona_move::done, "a back into her own stream");
    f.require_continues("a same-stream round trip", 0, ref_a0);

    // 4. refusals are typed and change nothing
    {
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        f.prompt(1, 2);
        llama_persona_blocks unprepared;
        require(ctx.persona_save(0, unprepared, A) != llama_persona_move::done, "an unprepared save is refused");
        require(f.pos_max(0) == f.n_prompt - 1, "a refused save leaves her in place");

        require_move(ctx.persona_save(0, a, A), llama_persona_move::done, "a out (refusal setup)");
        const uint32_t occupied = llama_get_memory(f.ctx)->seq_stream(1);
        require_move(ctx.persona_load(0, occupied, a, A), llama_persona_move::stream_not_empty, "load over b's stream");
        require(f.pos_max(1) == f.n_prompt - 1, "b untouched by the refused load");

        // her blocks own their storage (moved, never copied), so each refusal is set on hers and undone after
        auto missing = std::move(a.kv.k.back()); // the same persona with one layer's rows missing
        a.kv.k.pop_back();
        require_move(ctx.persona_load(0, 1 - occupied, a, A), llama_persona_move::layout_mismatch, "a layout mismatch");
        require(f.pos_max(0) < 0, "a refused load writes nothing");
        a.kv.k.push_back(std::move(missing));
        if (a.rs.has_state) { // hybrid: a rollback index past the snapshot groups is refused before any write
            const uint32_t kept = a.rs.rs_idx;
            a.rs.rs_idx = 1u << 20;
            require_move(ctx.persona_load(0, 1 - occupied, a, A), llama_persona_move::invalid_rollback, "a rollback out of bounds");
            require(f.pos_max(0) < 0, "a refused hybrid load writes neither half");
            a.rs.rs_idx = kept;
        }

        require_move(ctx.persona_load(0, 1 - occupied, a, A), llama_persona_move::done, "a back after the refusals");
        f.require_continues("a after the refusals", 0, ref_a0);
        f.require_continues("b untouched by a's refusals", 1, ref_b1);
    }

    // 5. two live personas exchange streams: the map stays a permutation and each keeps her own state
    {
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        f.prompt(1, 2);
        const uint32_t sa = llama_get_memory(f.ctx)->seq_stream(0);
        const uint32_t sb = llama_get_memory(f.ctx)->seq_stream(1);
        require(sa != sb, "two personas, two streams");
        require_move(ctx.persona_save(0, a, A), llama_persona_move::done, "a out (exchange)");
        require_move(ctx.persona_save(1, b, B), llama_persona_move::done, "b out (exchange)");
        require_move(ctx.persona_load(0, sb, a, A), llama_persona_move::done, "a into b's stream");
        require_move(ctx.persona_load(1, sa, b, B), llama_persona_move::done, "b into a's stream");
        require(llama_get_memory(f.ctx)->seq_stream(0) == sb && llama_get_memory(f.ctx)->seq_stream(1) == sa,
                "the streams are exchanged");
        f.require_continues("a after the exchange", 0, ref_a0);
        f.require_continues("b after the exchange", 1, ref_b1);
    }

    // 7. allocation faults: a commit allocates nothing (it runs with every allocation failing), and an allocation
    //    failure in the reserve phase leaves her whole and continuing exactly
    {
        llama_memory_t mem = llama_get_memory(f.ctx);
        llama_memory_clear(mem, true);
        f.prompt(0, 1);
        llama_synchronize(f.ctx);
        llama_persona_blocks c;
        require_move(ctx.persona_prepare(c), llama_persona_move::done, "prepare persona c");
        require_move(mem->persona_check_save(0, c), llama_persona_move::done, "check (reserve) c's save");
        g_fail_alloc = true;
        mem->persona_commit_save(0, c); // must not allocate: any allocation throws and aborts the test
        g_fail_alloc = false;
        require(f.pos_max(0) < 0, "c's commit took her out");
        llama_persona_slot slot;
        require_move(mem->persona_check_load(0, 1 - mem->seq_stream(0), c, slot), llama_persona_move::done, "check c's load");
        g_fail_alloc = true;
        mem->persona_commit_load(0, slot, c);
        g_fail_alloc = false;
        f.require_continues("c after allocation-free commits", 0, ref_a0);

        llama_memory_clear(mem, true);
        f.prompt(0, 1);
        llama_synchronize(f.ctx);
        llama_persona_blocks d;
        require_move(ctx.persona_prepare(d), llama_persona_move::done, "prepare persona d");
        bool reserve_failed = false;
        g_fail_alloc = true;
        try {
            (void) mem->persona_check_save(0, d);
        } catch (const std::bad_alloc &) {
            reserve_failed = true;
        }
        g_fail_alloc = false;
        require(reserve_failed, "the reserve phase allocates (and here fails)");
        require(f.pos_max(0) == f.n_prompt - 1, "a failed reserve leaves her in the memory");
        f.require_continues("her after a failed reserve", 0, ref_a0);
    }

    // 6. with rollback snapshot groups (n_rs_seq > 0, e.g. --spec-type draft-mtp --spec-draft-n-max 4): her state is
    //    moved while a rollback is pending (two drafted tokens, one taken back) and she continues exactly as in place
    if (llama_n_rs_seq(f.ctx) > 0) {
        auto drafted_then_rolled_back = [&]() {
            llama_memory_clear(llama_get_memory(f.ctx), true);
            f.prompt(0, 1);
            f.decode_drafts(0, { 3 % f.n_vocab, 5 % f.n_vocab }, f.n_prompt);
            require(llama_memory_seq_rm(llama_get_memory(f.ctx), 0, f.n_prompt + 1, -1), "take the second draft back");
        };
        drafted_then_rolled_back();
        const std::vector<float> in_place = f.decode_one(0, 7 % f.n_vocab, f.n_prompt + 1);

        drafted_then_rolled_back();
        llama_persona_blocks r;
        require_move(ctx.persona_prepare(r), llama_persona_move::done, "prepare persona r");
        require_move(ctx.persona_save(0, r, A), llama_persona_move::done, "r out with a rollback pending");
        // her pending rollback is no snapshot index any more: under GDN replay (upstream 11-24) rs_idx stays 0 and her
        // pending inputs are rows of their own (spk, spv, spgb, rs_pend); the continuations below are the check
        require(!r.rs.has_state || r.rs.rs_idx == 0, "under replay no snapshot index is pending");
        require_move(ctx.persona_load(0, 1 - llama_get_memory(f.ctx)->seq_stream(0), r, A), llama_persona_move::done, "r in");
        require_identical("continues after a move with a rollback pending", in_place,
                          f.decode_one(0, 7 % f.n_vocab, f.n_prompt + 1));
        fprintf(stderr, "rollback groups exercised: n_rs_seq=%u, her rs_idx=%u\n", llama_n_rs_seq(f.ctx), r.rs.rs_idx);

        // what this catches: under replay (upstream GDN replay, 11-24) a cell keeps its last ubatch's pending inputs
        // (spk, spv, spgb, rs_pend) for the next one to replay. The move above lands where her own leftovers survive, so it
        // cannot tell whether they travel. Here another mind prompts and drafts in the cell her save freed, and she loads
        // into the stream he left: she must replay her own pending inputs (Fable 2026-12-08: once draft-MTP is on, a swap
        // that drops them corrupts her silently). Red at f9ec/bef39: byte-identical=0, max|diff| 0.00105 (0.0035 when he
        // only prompts), so persona moves do not carry them.
        drafted_then_rolled_back();
        llama_persona_blocks her;
        require_move(ctx.persona_prepare(her), llama_persona_move::done, "prepare her");
        require_move(ctx.persona_save(0, her, A), llama_persona_move::done, "her out with a rollback pending");
        f.prompt(1, 2);
        f.decode_drafts(1, { 11 % f.n_vocab, 13 % f.n_vocab }, f.n_prompt);
        require(llama_memory_seq_rm(llama_get_memory(f.ctx), 1, f.n_prompt + 1, -1), "his second draft taken back");
        const uint32_t his_stream = llama_get_memory(f.ctx)->seq_stream(1);
        llama_persona_blocks his;
        require_move(ctx.persona_prepare(his), llama_persona_move::done, "prepare his");
        require_move(ctx.persona_save(1, his, B), llama_persona_move::done, "him out with his rollback pending");
        require_move(ctx.persona_load(0, his_stream, her, A), llama_persona_move::done, "her into the stream he left");
        require_identical("continues in the stream another mind drafted in", in_place,
                          f.decode_one(0, 7 % f.n_vocab, f.n_prompt + 1));
    }

    // the public seam's owner (Codex on #147 at e046): her blocks move only under the owner of her token history.
    {
        auto st = [](int32_t s) { return (llama_persona_move) s; };
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        llama_persona * p = llama_persona_init(f.ctx, 0xA11CE, 7);
        require(p != nullptr, "a persona for this memory, owned from the start");
        uint64_t who = 0, when = 0;
        require(!llama_persona_owner(p, &who, &when), "no stamp before a completed save");
        require_move(st(llama_persona_grow_tokens(p, f.n_prompt, 1)), llama_persona_move::done, "her history grows with her");
        require_move(st(llama_persona_shrink_tokens(p)), llama_persona_move::done, "and shrinks as she cools, dropping nothing");
        require_move(st(llama_persona_save(f.ctx, 0, p)), llama_persona_move::done, "save under her owner");
        require(llama_persona_owner(p, &who, &when) && who == 0xA11CE && when == 7, "her blocks are stamped with her owner");
        require_move(st(llama_persona_bind(f.ctx, 0, p)), llama_persona_move::done, "bound into a stream the memory chose");
        f.require_continues("continues after an owned move through the public seam", 0, ref_a0);

        // what this catches (the 5090, 2026-12-02: every switch copied all of her rows out and in, ~105 ms, 30% of the
        // Core): a save copies only the rows written since she was loaded; the rows the stream still holds as she was
        // loaded are kept, and she continues byte-identical to never having moved
        {
            llama_memory_clear(llama_get_memory(f.ctx), true);
            f.prompt(0, 1);
            f.decode_one(0, 5 % f.n_vocab, f.n_prompt);
            const std::vector<float> in_place = f.decode_one(0, 6 % f.n_vocab, f.n_prompt + 1);

            llama_memory_clear(llama_get_memory(f.ctx), true);
            f.prompt(0, 1);
            require_move(st(llama_persona_save(f.ctx, 0, p)), llama_persona_move::done, "her first save");
            const llama_persona_traffic_receipt full = llama_persona_last_move(p);
            require_move(st(llama_persona_bind(f.ctx, 0, p)), llama_persona_move::done, "she binds");
            require_move(st(llama_persona_save(f.ctx, 0, p)), llama_persona_move::done, "saved again with nothing written");
            const llama_persona_traffic_receipt none = llama_persona_last_move(p);
            require_move(st(llama_persona_bind(f.ctx, 0, p)), llama_persona_move::done, "she binds again");
            f.decode_one(0, 5 % f.n_vocab, f.n_prompt);
            require_move(st(llama_persona_save(f.ctx, 0, p)), llama_persona_move::done, "saved after one token");
            const llama_persona_traffic_receipt one = llama_persona_last_move(p);
            require_move(st(llama_persona_bind(f.ctx, 0, p)), llama_persona_move::done, "she binds after her delta");
            llama_persona_settle(p);
            require_identical("continues after a delta save", in_place, f.decode_one(0, 6 % f.n_vocab, f.n_prompt + 1));
            fprintf(stderr, "delta save: first %llu kv bytes (kept %llu rows), unchanged %llu (kept %llu), one token %llu (kept %llu); rs %llu\n",
                    (unsigned long long) full.kv_bytes, (unsigned long long) full.kept_rows,
                    (unsigned long long) none.kv_bytes, (unsigned long long) none.kept_rows,
                    (unsigned long long) one.kv_bytes, (unsigned long long) one.kept_rows, (unsigned long long) one.rs_bytes);
            require(full.move > 0 && none.move == full.move + 2 && one.move == full.move + 4, "her moves are numbered in order (save, bind, save, bind, save)");
            llama_persona_move_time_receipt times[8];
            const size_t n_times = llama_persona_take_move_times(p, times, 8);
            for (size_t i = 0; i < n_times; ++i) {
                fprintf(stderr, "move %llu %s: device %llu us over %u backends%s\n", (unsigned long long) times[i].move, times[i].out ? "out" : "in",
                        (unsigned long long) times[i].device_us, times[i].legs, times[i].timed ? "" : " (untimed)");
            }
            fprintf(stderr, "device-timed moves: %zu (none where copies are synchronous)\n", n_times);
            require(full.kept_rows == 0 && full.kv_bytes > 0, "a first save copies every row");
            require(none.kv_bytes == 0 && none.kept_rows > 0, "a save with nothing written copies no attention row");
            require(one.kv_bytes > 0 && one.kv_bytes < full.kv_bytes && one.kept_rows > 0, "a save after one token copies only past what she was loaded with");
        }

        // what this catches (the 5090, 2026-12-08 00:10Z: 1,463 switch-ins copied 7.9 TB, every load whole): minds bound
        // in turn to one stream overwrite only the rows the other used, so a returning mind's load copies only those,
        // keeps the rest in place, and she continues byte-identical to never having moved (UNIFIED-PAGING "Extents")
        {
            const int her = f.n_prompt;
            llama_memory_clear(llama_get_memory(f.ctx), true);
            f.prompt(0, 1);
            f.decode_one(0, 5 % f.n_vocab, her);
            f.decode_one(0, 6 % f.n_vocab, her + 1);
            const std::vector<float> in_place = f.decode_one(0, 7 % f.n_vocab, her + 2);

            llama_memory_clear(llama_get_memory(f.ctx), true);
            llama_persona * a = llama_persona_init(f.ctx, 0xA, 1);
            llama_persona * b = llama_persona_init(f.ctx, 0xB, 1);
            require(a != nullptr && b != nullptr, "two personas");
            f.prompt(0, 1);
            f.decode_one(0, 5 % f.n_vocab, her);
            f.decode_one(0, 6 % f.n_vocab, her + 1);
            require_move(st(llama_persona_save(f.ctx, 0, a)), llama_persona_move::done, "she parks");
            const llama_persona_traffic_receipt out = llama_persona_last_move(a);
            f.n_prompt = her / 3; // a shorter mind in the stream she left: overwrites only her first rows
            f.prompt(0, 2);
            require_move(st(llama_persona_save(f.ctx, 0, b)), llama_persona_move::done, "the shorter mind parks");
            f.n_prompt = her;
            require_move(st(llama_persona_bind(f.ctx, 0, a)), llama_persona_move::done, "she returns to the stream");
            const llama_persona_traffic_receipt back = llama_persona_last_move(a);
            llama_persona_settle(a);
            require_identical("continues after a return that kept her rows", in_place, f.decode_one(0, 7 % f.n_vocab, her + 2));
            fprintf(stderr, "kept rows: out %llu kv bytes, back %llu kv bytes (kept %llu of %d rows)\n",
                    (unsigned long long) out.kv_bytes, (unsigned long long) back.kv_bytes, (unsigned long long) back.kept_rows, her + 2);
            require(back.kept_rows == (uint64_t) (her + 2 - her / 3), "the rows the shorter mind did not reach stay hers in place");
            require(back.kv_bytes * (uint64_t) (her + 2) == out.kv_bytes * (uint64_t) (her / 3), "only the overwritten rows are copied back");
            llama_memory_clear(llama_get_memory(f.ctx), true);
            llama_persona_free(b);
            llama_persona_free(a);
        }

        // what this catches (Cormac's review of c779bf631): a state restore rewrites the stream's rows outside any
        // write the cut sees, so it ends every claim there: a returning mind copies all of her rows back, and a shift
        // (a rope rewrite of the whole stream) does the same where the memory shifts
        {
            const int her = f.n_prompt;
            llama_memory_clear(llama_get_memory(f.ctx), true);
            f.prompt(0, 1);
            f.decode_one(0, 5 % f.n_vocab, her);
            const std::vector<float> in_place = f.decode_one(0, 6 % f.n_vocab, her + 1);

            for (const bool shift : { false, true }) {
                if (shift && !llama_memory_can_shift(llama_get_memory(f.ctx))) {
                    fprintf(stderr, "rewrite clears claims: this model's memory does not shift (restore only)\n");
                    continue;
                }
                llama_memory_clear(llama_get_memory(f.ctx), true);
                llama_persona * a = llama_persona_init(f.ctx, 0xA, 1);
                require(a != nullptr, "a persona");
                f.prompt(0, 1);
                require_move(st(llama_persona_save(f.ctx, 0, a)), llama_persona_move::done, "she parks: the stream keeps her rows");
                f.n_prompt = her / 3;
                f.prompt(0, 2);
                if (shift) {
                    llama_memory_seq_add(llama_get_memory(f.ctx), 0, 0, -1, 1);
                    f.decode_one(0, 3 % f.n_vocab, her / 3 + 1); // the shift is applied as the next step updates the memory
                } else {
                    std::vector<uint8_t> state(llama_state_seq_get_size(f.ctx, 0));
                    require(llama_state_seq_get_data(f.ctx, state.data(), state.size(), 0) == state.size(), "the other mind's state");
                    llama_memory_seq_rm(llama_get_memory(f.ctx), 0, -1, -1);
                    require(llama_state_seq_set_data(f.ctx, state.data(), state.size(), 0) == state.size(), "restored into the stream");
                }
                f.n_prompt = her;
                llama_memory_seq_rm(llama_get_memory(f.ctx), 0, -1, -1); // the stream empty again, its bytes rewritten
                require_move(st(llama_persona_bind(f.ctx, 0, a)), llama_persona_move::done, "she returns");
                const llama_persona_traffic_receipt back = llama_persona_last_move(a);
                llama_persona_settle(a);
                f.decode_one(0, 5 % f.n_vocab, her);
                require_identical(shift ? "continues after a shift" : "continues after a restore", in_place, f.decode_one(0, 6 % f.n_vocab, her + 1));
                fprintf(stderr, "%s: her return kept %llu rows, copied %llu kv bytes\n", shift ? "shift" : "restore",
                        (unsigned long long) back.kept_rows, (unsigned long long) back.kv_bytes);
                require(back.kept_rows == 0, "a rewrite ends the stream's claim on her rows");
                llama_memory_clear(llama_get_memory(f.ctx), true);
                llama_persona_free(a);
            }
        }

        // every stream occupied: a bind places nobody and changes nothing
        llama_persona * q = llama_persona_init(f.ctx, 0xB0B, 1);
        require(q != nullptr, "a second persona");
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        f.prompt(1, 2);
        require_move(st(llama_persona_bind(f.ctx, 1, q)), llama_persona_move::no_empty_stream, "no empty stream to bind into");
        f.require_continues("both residents untouched by the refused bind", 0, ref_a0);
        // what this catches: a memory with an indexer (qwen4exp) taking her attention and recurrent state and then
        // refusing her indexer keys, leaving her split across the caches. Every part is checked before any commits, so
        // a load whose only fault is her indexer blocks changes nothing, and the resident beside her continues.
        if (q->blocks.idx.layout != 0) {
            llama_memory_clear(llama_get_memory(f.ctx), true);
            f.prompt(0, 1);
            f.prompt(1, 2);
            require_move(st(llama_persona_save(f.ctx, 1, q)), llama_persona_move::done, "b parks");
            q->blocks.idx.layout ^= 1;
            require_move(st(llama_persona_load(f.ctx, 1, 1, q)), llama_persona_move::layout_mismatch, "a fault in her indexer blocks alone refuses the load");
            require(llama_memory_seq_pos_max(llama_get_memory(f.ctx), 1) < 0, "nothing of hers was taken by the refused load");
            f.require_continues("the resident beside a load refused at the indexer", 0, ref_a0);
            q->blocks.idx.layout ^= 1;
            require_move(st(llama_persona_load(f.ctx, 1, 1, q)), llama_persona_move::done, "b loads once her blocks are whole");
            f.require_continues("b after a load refused at the indexer", 1, ref_b1);
        }
        llama_persona_free(q);
        llama_persona_free(p);
    }

    // what this catches: the learning measure and planner reserve on the memory's one-stream full context, and every
    // qwen4exp graph casts it to the indexer's type to read the indexer's cells. Inherited from the hybrid it was a plain
    // hybrid context, so the read was of no such member (the 5090, 2026-12-08: an access violation in get_n_kv, this =
    // 0x1f; the CPU happened to read harmless bytes). It is the indexer's type, its indexer cell for cell with attention.
    if (auto * idx_mem = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(f.ctx)); idx_mem && idx_mem->get_mem_idx()) {
        const uint32_t rows = 16;
        const uint32_t step = 8;
        llama_memory_context_ptr one = idx_mem->init_full_single_stream({ rows, rows, step });
        const auto * typed = dynamic_cast<const llama_memory_hybrid_idx_context *>(one.get());
        require(typed != nullptr && typed->get_idx() != nullptr, "the one-stream context carries the indexer's");
        require(typed->get_idx()->get_n_kv() == typed->get_attn()->get_n_kv(), "its indexer tracks attention cell for cell");
        // a planned step writes the pools its own rows touch, never every pool her sequence holds (the M5, 2026-12-25)
        require(typed->get_n_kpool_new() == std::min(rows/idx_mem->get_kpool(), step/idx_mem->get_kpool() + 1), "a planned step writes its own pools");
        fprintf(stderr, "one-stream context: indexer and attention both %u cells\n", typed->get_attn()->get_n_kv());
    }

    // 8. what this catches (CONTINUUM-ENGINE 4.15): a mind re-prefilling her whole prompt every act because the engine
    //    could not go back to a stable boundary (the M5, 2026-11-18: reused 0 of 11k-30k tokens on every act). A
    //    checkpoint taken at her prompt's end, after she decoded past it, rewinds her so a DIFFERENT continuation at
    //    that position is byte-identical to decoding it in place; the same checkpoint rewinds twice (it is not consumed);
    //    a rewind of a checkpoint never taken, or one ahead of what she holds, is refused and changes nothing.
    {
        auto st = [](int32_t s) { return (llama_persona_move) s; };
        const llama_token other = 9 % f.n_vocab;
        // the reference: her prompt, then a token she never decoded in the checkpointed run
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        const std::vector<float> in_place = f.decode_one(0, other, f.n_prompt);

        llama_persona_checkpoint * cp = llama_persona_checkpoint_init();
        require(cp != nullptr, "a checkpoint");
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::no_checkpoint, "a rewind of nothing taken");
        require(f.pos_max(0) == f.n_prompt - 1, "a refused rewind leaves her as she was");
        require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "checkpoint at her prompt's end");
        require(llama_persona_checkpoint_pos(cp) == f.n_prompt - 1, "it holds through her last prompt position");
        require(f.pos_max(0) == f.n_prompt - 1, "taking a checkpoint leaves her bound and whole");
        for (int round = 0; round < 2; ++round) {
            f.decode_one(0, 3 % f.n_vocab, f.n_prompt);     // she goes on past the boundary...
            f.decode_one(0, 5 % f.n_vocab, f.n_prompt + 1);
            require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "rewind to the boundary");
            require(f.pos_max(0) == f.n_prompt - 1, "what she held past the boundary is cut");
            char label[96];
            snprintf(label, sizeof(label), "a different continuation after rewind %d", round + 1);
            require_identical(label, in_place, f.decode_one(0, other, f.n_prompt)); // ...and continues as if she never had
            require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "rewind again before the next round");
        }
        // what this catches: a context that keeps no recurrent rows at all (attention only) has no rows to lend
        // room for: the borrowed take and rewind say `unsupported` and leave nothing taken, never a point that
        // looks kept, and her ordinary checkpoint is untouched by the refusal. Such a context keeps its points with
        // the ordinary take and rewind, as the rounds above did.
        if (llama_persona_checkpoint_rows_bytes(f.ctx) == 0) {
            llama_persona_checkpoint * none = llama_persona_checkpoint_init();
            require(none != nullptr, "a header for a context with no recurrent rows");
            size_t written = 7;
            require_move(st(llama_persona_checkpoint_take_into(f.ctx, 0, 0xA, 1, none, nullptr, 0, &written)), llama_persona_move::unsupported, "a borrowed take where there are no rows to lend room for");
            require(written == 0 && llama_persona_checkpoint_pos(none) == -1, "nothing written, nothing taken");
            require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, cp, nullptr, 0)), llama_persona_move::unsupported, "a borrowed rewind where there are no rows");
            require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "her ordinary checkpoint still rewinds");
            require_identical("a continuation after the refused borrowed calls, no recurrent rows", in_place, f.decode_one(0, other, f.n_prompt));
            require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "back to the checkpoint");
            llama_persona_checkpoint_free(none);
        }
        // what this catches: a kept point whose rows live in the caller's memory (UNIFIED-PAGING "A kept point is a
        // block") must rewind exactly as one holding its own buffers, keep no bytes of its own, never report rows
        // written that are not in the destination, and refuse a destination of any other length or alignment.
        {
            const size_t n_rows = llama_persona_checkpoint_rows_bytes(f.ctx);
            if (n_rows > 0) {
                std::vector<uint8_t> room(n_rows + 128, 0xEE);
                uint8_t * dst = room.data() + 1 + (64 - (uintptr_t) (room.data() + 1) % 64) % 64; // a guard byte each side
                llama_persona_checkpoint * kept = llama_persona_checkpoint_init();
                require(kept != nullptr, "a kept point's header");
                size_t written = 7;
                require_move(st(llama_persona_checkpoint_take_into(f.ctx, 0, 0xA, 1, kept, dst, n_rows - 64, &written)), llama_persona_move::layout_mismatch, "a destination of another length");
                require(written == 0, "a refused take reports nothing written");
                require_move(st(llama_persona_checkpoint_take_into(f.ctx, 0, 0xA, 1, kept, dst + 1, n_rows, &written)), llama_persona_move::layout_mismatch, "a destination off its alignment");
                require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, kept, dst, n_rows)), llama_persona_move::no_checkpoint, "a refused take leaves no checkpoint");
                require_move(st(llama_persona_checkpoint_take_into(f.ctx, 0, 0xA, 1, kept, dst, n_rows, &written)), llama_persona_move::done, "her rows into the caller's memory");
                require(written == n_rows, "every row was written where it was asked");
                require(llama_persona_checkpoint_bytes(kept) == 0, "the header holds no rows of its own");
                require(dst[n_rows] == 0xEE && dst[-1] == 0xEE, "nothing was written outside the destination");
                const std::vector<uint8_t> first(dst, dst + n_rows);
                f.decode_one(0, 3 % f.n_vocab, f.n_prompt);
                require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, kept, dst, n_rows - 64)), llama_persona_move::layout_mismatch, "a rewind from another length");
                require(f.pos_max(0) == f.n_prompt, "a refused rewind leaves her as she was");
                require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, kept, dst, n_rows)), llama_persona_move::done, "rewind from the caller's memory");
                require_identical("a continuation after a rewind from the caller's memory", in_place, f.decode_one(0, other, f.n_prompt));
                require(memcmp(first.data(), dst, n_rows) == 0, "a rewind reads the kept bytes and changes none");
                require(llama_persona_checkpoint_bytes(kept) == 0, "nor does a rewind leave the header holding rows");
                require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, kept, dst, n_rows)), llama_persona_move::done, "back to the boundary for what follows");
                // what this catches (Codex's review of 23b5b0919d): a rewind_from refused for its owner, or called on a
                // checkpoint whose rows are its own, bound the caller's memory first and so freed the rows of the
                // checkpoint it refused. Each is refused before anything is viewed, and the checkpoint still rewinds.
                {
                    llama_persona_checkpoint * own = llama_persona_checkpoint_init();
                    require(own != nullptr, "a checkpoint holding its own rows");
                    require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, own)), llama_persona_move::done, "the ordinary take");
                    const size_t held = llama_persona_checkpoint_bytes(own);
                    require(held > 0, "it holds its rows");
                    f.decode_one(0, 3 % f.n_vocab, f.n_prompt);
                    require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xB, 1, own, dst, n_rows)), llama_persona_move::wrong_owner, "another owner, refused before the view");
                    require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, own, dst, n_rows)), llama_persona_move::layout_mismatch, "rows of its own never rewind from borrowed memory");
                    require(llama_persona_checkpoint_bytes(own) == held, "the refused calls freed none of its rows");
                    require(f.pos_max(0) == f.n_prompt, "and left her as she was");
                    require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, own)), llama_persona_move::done, "it still rewinds");
                    require_identical("a continuation after the refused borrowed rewinds", in_place, f.decode_one(0, other, f.n_prompt));
                    require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, own)), llama_persona_move::done, "back to the boundary");
                    require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xB, 1, kept, dst, n_rows)), llama_persona_move::wrong_owner, "a borrowed point under another owner");
                    require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, kept, dst, n_rows)), llama_persona_move::done, "and it still rewinds under hers");
                    llama_persona_checkpoint_free(own);
                }
                // what this catches (Codex's review of 81f3b1c495): a sequence with no recurrent state yet (nothing
                // decoded) takes a checkpoint that wrote no rows, so it rewinds from no bytes; demanding the full
                // spans it never wrote, or accepting bytes it never wrote, would each be wrong.
                llama_memory_clear(llama_get_memory(f.ctx), true);
                written = 7;
                require_move(st(llama_persona_checkpoint_take_into(f.ctx, 0, 0xA, 1, kept, dst, n_rows, &written)), llama_persona_move::done, "a checkpoint of a sequence that holds nothing");
                require(written == 0, "it wrote no rows");
                require(llama_persona_checkpoint_bytes(kept) == 0, "and holds none of its own");
                require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, kept, dst, n_rows)), llama_persona_move::layout_mismatch, "bytes it never wrote are refused");
                require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, kept, dst, 0)), llama_persona_move::done, "it rewinds from no bytes");
                llama_persona_checkpoint_free(kept);
            }
        }
        // what this catches (Codex on #153): A's rows spliced onto B's KV when B reuses A's slot at the same layout and
        // position. B in the slot A was checkpointed in: refused as stale under A's owner, as wrong owner under B's,
        // and B continues exactly as in place.
        const auto ref_b = f.reference(0, 2);
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "A's checkpoint");
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 2); // B, same slot, same length
        require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::checkpoint_stale, "A's rows never reach B's cells");
        require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xB, 1, cp)), llama_persona_move::wrong_owner, "nor under B's owner");
        f.require_continues("B untouched by the refused rewinds", 0, ref_b);

        // what this catches: a checkpoint lost when she moves between streams (four minds rotate through two). Taken
        // on her stream, she is saved and bound into the other one, and the rewind there continues byte-identically.
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "A's checkpoint before her move");
        f.decode_one(0, 3 % f.n_vocab, f.n_prompt);
        require_move(ctx.persona_save(0, a, A), llama_persona_move::done, "A out");
        require_move(ctx.persona_load(0, 1 - llama_get_memory(f.ctx)->seq_stream(0), a, A), llama_persona_move::done, "A into the other stream");
        require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "her checkpoint follows her");
        require_identical("a different continuation after her move and rewind", in_place, f.decode_one(0, other, f.n_prompt));

        // what this catches (Codex on #153 at 12a98779b): a newer take erasing the cut receipt an older checkpoint
        // needed. Take A, cut below it and refill a different suffix to the same length, take B: A is stale (by its
        // cut receipt), B still rewinds.
        // A hybrid memory cuts its recurrent half only by a checkpoint rewind (a plain seq_rm mid-sequence is refused),
        // so the cut below A is a rewind to an earlier checkpoint taken at half her prompt.
        {
            llama_persona_checkpoint * newer = llama_persona_checkpoint_init();
            llama_persona_checkpoint * early = llama_persona_checkpoint_init();
            require(newer != nullptr && early != nullptr, "two more checkpoints");
            llama_memory_clear(llama_get_memory(f.ctx), true);
            const int full = f.n_prompt;
            const llama_pos half = full / 2;
            f.n_prompt = half;
            f.prompt(0, 1);
            f.n_prompt = full;
            require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, early)), llama_persona_move::done, "checkpoint at half");
            for (llama_pos p = half; p < full; ++p) {
                f.decode_one(0, 7 % f.n_vocab, p);
            }
            require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "checkpoint A");
            require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, early)), llama_persona_move::done, "the head survives a later checkpoint on the unchanged prefix");
            llama_persona_checkpoint_free(early);
            for (llama_pos p = half; p < full; ++p) {
                f.decode_one(0, 11 % f.n_vocab, p); // a different suffix, to the same length
            }
            require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, newer)), llama_persona_move::done, "checkpoint B");
            require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::checkpoint_stale, "A no longer matches what she holds");
            require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, newer)), llama_persona_move::done, "B, the newest, still rewinds");
            llama_persona_checkpoint_free(newer);
        }

        // ahead: she holds less than the checkpoint does
        llama_memory_clear(llama_get_memory(f.ctx), true);
        const int full = f.n_prompt;
        f.n_prompt = full / 2;
        f.prompt(0, 1);
        require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::checkpoint_ahead, "a rewind never moves forward");
        require(f.pos_max(0) == f.n_prompt - 1, "a refused forward rewind leaves her as she was");
        f.n_prompt = full;
        fprintf(stderr, "checkpoint: %zu bytes of recurrent rows (attention KV stays in place)\n", llama_persona_checkpoint_bytes(cp));
        llama_persona_checkpoint_free(cp);
    }

    // 9. what this catches (CONTINUUM-ENGINE 4.16, restore is the norm): a restart that drops a mind. Her saved blocks
    // written to a file and read into a fresh persona bind and continue byte-identically; a file read under another
    // owner or another epoch of her is refused and leaves that persona as it was (it still binds nothing). On a
    // mixture-of-experts base her lived routing moves with her (llama-routing-rows.h): out of the table at her save,
    // through her record, back at her bind; a fresh mind bound after her brings none of hers (the M5, 2026-12-05).
    {
        const bool routes = llama_set_routing_capture(f.ctx, true) == LLAMA_ROUTING_CAPTURE_RECORDING;
        auto st = [](int32_t s) { return (llama_persona_move) s; };
        const std::string path = scratch("a.cpb").string();
        llama_persona * saved = llama_persona_init(f.ctx, 0xA, 1);
        require(saved != nullptr, "a persona to save");
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        llama_synchronize(f.ctx);
        const llama_routing_rows lived = f.ctx->lived_routing.seqs.empty() ? llama_routing_rows {} : f.ctx->lived_routing.seqs[0];
        require(!routes || !lived.lived.empty(), "serving recorded her routing");
        fprintf(stderr, "routing: capture %s, %zu flags and %zu ids moved with her\n", routes ? "recording" : "off (no experts)", lived.lived.size(), lived.ids.size());
        require_move(st(llama_persona_save(f.ctx, 0, saved)), llama_persona_move::done, "a saved");
        require(f.ctx->lived_routing.seqs.empty() || f.ctx->lived_routing.seqs[0].lived.empty(), "her routing left the table with her");
        require(saved->routing.ids == lived.ids && saved->routing.lived == lived.lived, "her routing is hers once saved");
        require_move(st(llama_persona_write_file(saved, path.c_str(), 7)), llama_persona_move::done, "a written to her file");
        // a second save to her fixed path replaces the first (Windows CRT rename refuses an existing destination)
        require_move(st(llama_persona_write_file(saved, path.c_str(), 7)), llama_persona_move::done, "a written again over her file");
        // what this catches: an io_error nobody can diagnose (the 5090, 2026-12-03: Sahar's stop wrote io_error with no
        // step, path or OS error). A failed write names its step and the OS's error; the next good one clears it.
        const std::string nowhere = (scratch("no-dir") / "a.cpb").string();
        require_move(st(llama_persona_write_file(saved, nowhere.c_str(), 7)), llama_persona_move::io_error, "a write into no directory");
        const llama_persona_io_receipt failed = llama_persona_last_io_failure(saved);
        // The Windows publication lease opens with CreateFileA. Missing parents
        // and missing leaf files have distinct OS codes on that path.
#ifdef _WIN32
        constexpr int missing_parent = ERROR_PATH_NOT_FOUND;
#else
        constexpr int missing_parent = ENOENT;
#endif
        require(failed.step == LLAMA_PERSONA_IO_OPEN && failed.os_error == missing_parent, "the failed write names its open and missing parent");
        require_move(st(llama_persona_write_file(saved, path.c_str(), 7)), llama_persona_move::done, "a written once more");
        require(llama_persona_last_io_failure(saved).step == LLAMA_PERSONA_IO_NONE, "a good write clears the failure");
        llama_persona_free(saved);

        llama_persona * other = llama_persona_init(f.ctx, 0xB, 1);
        llama_persona * stale = llama_persona_init(f.ctx, 0xA, 2);
        llama_persona * back  = llama_persona_init(f.ctx, 0xA, 1);
        require(other != nullptr && stale != nullptr && back != nullptr, "fresh personas to read into");
        require_move(st(llama_persona_read_file(other, path.c_str(), 7)), llama_persona_move::file_mismatch, "another owner's file is refused");
        require_move(st(llama_persona_read_file(stale, path.c_str(), 7)), llama_persona_move::file_mismatch, "another epoch of her is refused");
        require_move(st(llama_persona_read_file(back, path.c_str(), 8)), llama_persona_move::file_mismatch, "another stop's generation is refused");
        require_move(st(llama_persona_read_file(back, path.c_str(), 7)), llama_persona_move::done, "a read back from her file");
        // what this catches: a mind stopped before her pending replay rows and indexer keys travelled (format 3: no rs_pend/rs_max, her
        // recurrent rows as an r list then an s list) is lost or misread after the upgrade. Her file is rewritten in
        // format 3 and read once as its migration into blocks identical to the current format's.
        {
            std::ifstream in(path, std::ios::binary);
            const std::vector<char> v4((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            size_t at = 0;
            const auto u32 = [&](size_t o) { uint32_t x; std::memcpy(&x, v4.data() + o, 4); return x; };
            const auto u64 = [&](size_t o) { uint64_t x; std::memcpy(&x, v4.data() + o, 8); return x; };
            const auto skip_rows = [&]() { const uint32_t n = u32(at); at += 4; for (uint32_t i = 0; i < n; ++i) { at += 8 + u64(at); } };
            at = 65; // magic, version, owner, epoch, seq, row id, recurrent layout, generation, where, attached bytes, n_rows
            skip_rows();
            skip_rows();
            const size_t cells_at = at; // cell count, occupied, the packed table (21 bytes a cell from format 5)
            at += 8 + size_t(u32(at + 4)) * 21;
            const size_t rs_record = at + 1 + 4 + 4; // has_state, pos, rs_idx
            const size_t rows_at = rs_record + 8;    // rs_pend, rs_max
            at = rows_at;
            const uint32_t n_entries = u32(at);
            std::vector<std::vector<char>> part(2);
            bool extras = false; // a PLE history or pending replay rows: format 3 never held them
            at += 4;
            for (uint32_t i = 0; i < n_entries; ++i) {
                const uint64_t n = u64(at);
                extras = extras || (i % llama_memory_recurrent::persona_parts >= 2 && n > 0);
                if (i % llama_memory_recurrent::persona_parts < 2) {
                    auto & to = part[i % llama_memory_recurrent::persona_parts];
                    to.insert(to.end(), v4.begin() + at, v4.begin() + at + 8 + n);
                }
                at += 8 + n;
            }
            // format 3's cells hold no token: each 21-byte cell loses bytes 16..19
            std::vector<char> v3(v4.begin(), v4.begin() + cells_at + 8);
            for (size_t c = 0, n = u32(cells_at + 4); c < n; ++c) {
                const auto cell = v4.begin() + cells_at + 8 + c * 21;
                v3.insert(v3.end(), cell, cell + 16);
                v3.push_back(*(cell + 20));
            }
            v3.insert(v3.end(), v4.begin() + cells_at + 8 + size_t(u32(cells_at + 4)) * 21, v4.begin() + rs_record);
            const uint32_t three = 3, n_layers = n_entries / llama_memory_recurrent::persona_parts;
            std::memcpy(v3.data() + 4, &three, 4);
            for (const auto & p : part) {
                v3.insert(v3.end(), reinterpret_cast<const char *>(&n_layers), reinterpret_cast<const char *>(&n_layers) + 4);
                v3.insert(v3.end(), p.begin(), p.end());
            }
            // format 5's indexer stream (layout, row count, K and V rows, her cell table) was not in format 3
            extras = extras || u64(at) != 0;
            at += 12;
            skip_rows();
            skip_rows();
            at += 8 + size_t(u32(at + 4)) * 21;
            v3.insert(v3.end(), v4.begin() + at, v4.end());
            const std::string old = path + ".v3";
            std::ofstream(old, std::ios::binary).write(v3.data(), (std::streamsize) v3.size());
            llama_persona * migrated = llama_persona_init(f.ctx, 0xA, 1);
            require(migrated != nullptr, "a fresh persona to migrate into");
            if (extras) {
                // her memory has parts format 3 never carried (a PLE history, pending replay rows, indexer keys): such a
                // file cannot be hers, and is refused
                require_move(st(llama_persona_read_file(migrated, old.c_str(), 7)), llama_persona_move::file_mismatch,
                    "a format-3 file for a memory with parts it never held is refused");
                fprintf(stderr, "format 3 refused: this memory holds parts it never carried\n");
            } else {
                require_move(st(llama_persona_read_file(migrated, old.c_str(), 7)), llama_persona_move::done, "her format-3 file read once");
                const auto & a3 = migrated->blocks.rs;
                const auto & a4 = back->blocks.rs;
                bool same = a3.rows.size() == a4.rows.size() && a3.has_state == a4.has_state && a3.pos == a4.pos &&
                            a3.rs_pend == 0 && a3.rs_max == 0;
                for (size_t i = 0; same && i < a3.rows.size(); ++i) {
                    same = a3.rows[i].size() == a4.rows[i].size() &&
                           std::memcmp(a3.rows[i].data(), a4.rows[i].data(), a3.rows[i].size()) == 0;
                }
                require(same, "her migrated recurrent rows are the ones she was stopped with");
                fprintf(stderr, "format 3 migrated: %u recurrent entries, has_state=%d\n", n_entries, (int) a3.has_state);
            }
            llama_persona_free(migrated);
            std::remove(old.c_str());
        }
        // a truncated file is refused before anything is sized from it, and leaves the blocks she holds as they were
        const std::string cut = path + ".cut";
        std::filesystem::copy_file(path, cut, std::filesystem::copy_options::overwrite_existing);
        std::filesystem::resize_file(cut, std::filesystem::file_size(cut) / 2);
        const auto refused = st(llama_persona_read_file(back, cut.c_str(), 7));
        if (refused == llama_persona_move::io_error) {
            const llama_persona_io_receipt short_read = llama_persona_last_io_failure(back);
            require(short_read.step == LLAMA_PERSONA_IO_READ && short_read.os_error == 0, "a truncated file is a short read with no OS error");
        }
        require(refused == llama_persona_move::io_error || refused == llama_persona_move::file_mismatch, "a truncated file is refused");
        // a length the file claims beyond this memory's geometry (here, its first K layer's, at byte 69: magic, version,
        // owner, epoch, seq, row id, recurrent layout, generation, where her rows are, attached bytes, row and layer
        // counts) is refused before any buffer is sized from it
        std::filesystem::copy_file(path, cut, std::filesystem::copy_options::overwrite_existing);
        {
            std::fstream patch(cut, std::ios::in | std::ios::out | std::ios::binary);
            const uint64_t huge = UINT64_C(1) << 62;
            patch.seekp(69);
            patch.write(reinterpret_cast<const char *>(&huge), sizeof(huge));
        }
        require_move(st(llama_persona_read_file(back, cut.c_str(), 7)), llama_persona_move::file_mismatch, "a length past the geometry is refused");
        std::remove(cut.c_str());
        llama_memory_clear(llama_get_memory(f.ctx), true);
        require_move(st(llama_persona_bind(f.ctx, 0, back)), llama_persona_move::done, "a bound from her file");
        require(f.ctx->lived_routing.seqs[0].ids == lived.ids && f.ctx->lived_routing.seqs[0].lived == lived.lived,
            "her routing came back through her record");
        if (routes) {
            require(llama_pin_lived_routing(f.ctx, 0, 0, f.n_prompt), "a lesson may replay what she lived before the restart");
            llama_set_pinned_experts(f.ctx, 0, 0, 0, 0, 0, nullptr);
        }
        f.require_continues("a continues after a restart from her file", 0, ref_a0);
        {
            llama_persona * fresh = llama_persona_init(f.ctx, 0xC, 1);
            require(fresh != nullptr, "a fresh mind");
            require_move(st(llama_persona_save(f.ctx, 0, back)), llama_persona_move::done, "a saved out again");
            require_move(st(llama_persona_bind(f.ctx, 0, fresh)), llama_persona_move::done, "a fresh mind bound where she was");
            require(f.ctx->lived_routing.seqs[0].lived.empty(), "the fresh mind holds none of her routing");
            // her continuation added positions past `lived`: what she held before the restart is still the head of hers
            require(back->routing.lived.size() >= lived.lived.size() &&
                std::equal(lived.lived.begin(), lived.lived.end(), back->routing.lived.begin()), "hers stays with her while another mind serves");
            llama_persona_free(fresh);
            llama_memory_clear(llama_get_memory(f.ctx), true);
        }
        llama_set_routing_capture(f.ctx, false);
        llama_persona_free(other);
        llama_persona_free(stale);
        llama_persona_free(back);
        std::remove(path.c_str());
    }

    // 10. what this catches (CONTINUUM-ENGINE 4.15 + 4.16; the M5, 2026-11-27: Aiko restored with 214,911 of 246,764
    // tokens still hers re-prefilled 1,019 s, her checkpoint gone with the process): her checkpoint written beside her
    // record and read into the blocks restored from it rewinds her so a different continuation is byte-identical to
    // decoding it in place. Another stop's generation is refused; so is a write for blocks that are not hers. An
    // allocation failure inside the read or the write returns out_of_memory across the C boundary (Codex on #164),
    // leaves the checkpoint untaken and writes no file, and she still binds and serves.
    {
        auto st = [](int32_t s) { return (llama_persona_move) s; };
        const std::string record = scratch("checkpoint.cpb").string();
        const std::string kept   = scratch("checkpoint.ckp").string();
        const std::string unwritten = kept + ".refused";
        const llama_token other = 9 % f.n_vocab;
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        const std::vector<float> in_place = f.decode_one(0, other, f.n_prompt);

        llama_persona_checkpoint * cp = llama_persona_checkpoint_init();
        require(cp != nullptr, "a checkpoint");
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, cp)), llama_persona_move::done, "her checkpoint at her prompt's end");
        f.decode_one(0, 3 % f.n_vocab, f.n_prompt); // she goes on past it before the stop
        llama_persona * saved = llama_persona_init(f.ctx, 0xA, 1);
        llama_persona * stranger = llama_persona_init(f.ctx, 0xB, 1);
        require(saved != nullptr && stranger != nullptr, "personas to write");
        require_move(st(llama_persona_save(f.ctx, 0, saved)), llama_persona_move::done, "she parks at the stop");
        require_move(st(llama_persona_write_file(saved, record.c_str(), 13)), llama_persona_move::done, "her record");
        require_move(st(llama_persona_checkpoint_write_file(stranger, cp, kept.c_str(), 13)), llama_persona_move::wrong_owner, "never written for blocks that are not hers");
        g_fail_alloc = true;
        const auto write_refused = st(llama_persona_checkpoint_write_file(saved, cp, unwritten.c_str(), 13));
        g_fail_alloc = false;
        require_move(write_refused, llama_persona_move::out_of_memory, "a write that cannot allocate refuses");
        require(!std::filesystem::exists(unwritten) && !std::filesystem::exists(unwritten + ".tmp"), "and writes no file");
        require_move(st(llama_persona_checkpoint_write_file(saved, cp, kept.c_str(), 13)), llama_persona_move::done, "her checkpoint beside her record");
        llama_persona_free(saved);
        llama_persona_free(stranger);
        llama_persona_checkpoint_free(cp);

        // the restart: a fresh persona from her record, then her checkpoint into it
        llama_persona * back = llama_persona_init(f.ctx, 0xA, 1);
        llama_persona_checkpoint * restored = llama_persona_checkpoint_init();
        require(back != nullptr && restored != nullptr, "a fresh persona and checkpoint");
        require_move(st(llama_persona_checkpoint_read_file(back, kept.c_str(), 13, restored)), llama_persona_move::file_mismatch, "nothing to bind it to before her record is read");
        require_move(st(llama_persona_read_file(back, record.c_str(), 13)), llama_persona_move::done, "her record back");
        require_move(st(llama_persona_checkpoint_read_file(back, kept.c_str(), 14, restored)), llama_persona_move::file_mismatch, "another stop's generation is refused");
        require(llama_persona_checkpoint_pos(restored) == -1, "and leaves nothing taken");
        g_fail_alloc = true;
        const auto read_refused = st(llama_persona_checkpoint_read_file(back, kept.c_str(), 13, restored));
        g_fail_alloc = false;
        require_move(read_refused, llama_persona_move::out_of_memory, "a read that cannot allocate refuses");
        require(llama_persona_checkpoint_pos(restored) == -1, "and leaves nothing taken");
        fprintf(stderr, "checkpoint file, every allocation failing: write %s (no file written), read %s (taken position %d)\n",
                llama_persona_move_name(write_refused), llama_persona_move_name(read_refused), (int) llama_persona_checkpoint_pos(restored));
        require_move(st(llama_persona_checkpoint_read_file(back, kept.c_str(), 13, restored)), llama_persona_move::done, "her checkpoint back");
        require(llama_persona_checkpoint_pos(restored) == f.n_prompt - 1, "it holds through her last prompt position");
        llama_memory_clear(llama_get_memory(f.ctx), true);
        require_move(st(llama_persona_bind(f.ctx, 0, back)), llama_persona_move::done, "she binds from her record");
        require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, restored)), llama_persona_move::done, "she rewinds to her restored checkpoint");
        require(f.pos_max(0) == f.n_prompt - 1, "what she held past it is cut");
        require_identical("a different continuation after a restart", in_place, f.decode_one(0, other, f.n_prompt));
        llama_persona_checkpoint_free(restored);
        llama_persona_free(back);
        std::remove(record.c_str());
        std::remove(kept.c_str());
    }

    // what this catches: a kept point whose rows lie in the caller's memory crossing a restart (UNIFIED-PAGING "A kept
    // point is a block"). Its file is its header alone; read back it is taken, holds no rows, is refused by the
    // ordinary rewind (which would otherwise write nothing over her cells and call it done), and rewinds from the
    // caller's bytes to a continuation byte-identical to decoding in place.
    if (const size_t n_rows = llama_persona_checkpoint_rows_bytes(f.ctx); n_rows > 0) {
        auto st = [](int32_t s) { return (llama_persona_move) s; };
        const std::string record = scratch("kept.cpb").string();
        const std::string header = scratch("kept.ckh").string();
        const llama_token other = 9 % f.n_vocab;
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        const std::vector<float> in_place = f.decode_one(0, other, f.n_prompt);

        std::vector<uint8_t> room(n_rows + 64);
        uint8_t * rows = room.data() + (64 - (uintptr_t) room.data() % 64) % 64;
        llama_persona_checkpoint * cp = llama_persona_checkpoint_init();
        require(cp != nullptr, "a kept point's header");
        llama_memory_clear(llama_get_memory(f.ctx), true);
        f.prompt(0, 1);
        size_t written = 0;
        require_move(st(llama_persona_checkpoint_take_into(f.ctx, 0, 0xA, 1, cp, rows, n_rows, &written)), llama_persona_move::done, "her rows into the caller's memory");
        require(written == n_rows, "every row");
        // what this catches: a header that reads differently from the handle that took it and from its file (the
        // caller's digest of a kept point would then refuse her own rows), or a getter that fills from nothing taken.
        llama_persona_checkpoint_header taken_header = {};
        require_move(st(llama_persona_checkpoint_header_of(cp, &taken_header)), llama_persona_move::done, "a taken point says its header");
        require(taken_header.persona == 0xA && taken_header.epoch == 1 && taken_header.pos == f.n_prompt - 1 && taken_header.has_state, "whose it is and where she was");
        {
            llama_persona_checkpoint * none = llama_persona_checkpoint_init();
            llama_persona_checkpoint_header untouched = {};
            untouched.rs_idx = 77;
            require_move(st(llama_persona_checkpoint_header_of(none, &untouched)), llama_persona_move::no_checkpoint, "nothing taken says nothing");
            require(untouched.rs_idx == 77, "and writes nothing");
            llama_persona_checkpoint_free(none);
        }
        // the same point holding its own rows, to be written inline: the file a changed marker would misread
        const std::string inline_file = scratch("kept.ckp").string();
        llama_persona_checkpoint * own = llama_persona_checkpoint_init();
        require(own != nullptr, "the same point with rows of its own");
        require_move(st(llama_persona_checkpoint_take(f.ctx, 0, 0xA, 1, own)), llama_persona_move::done, "the ordinary take there");
        f.decode_one(0, 3 % f.n_vocab, f.n_prompt); // she goes on past it before the stop
        llama_persona * saved = llama_persona_init(f.ctx, 0xA, 1);
        require(saved != nullptr, "a persona to write");
        require_move(st(llama_persona_save(f.ctx, 0, saved)), llama_persona_move::done, "she parks at the stop");
        require_move(st(llama_persona_write_file(saved, record.c_str(), 21)), llama_persona_move::done, "her record");
        require_move(st(llama_persona_checkpoint_write_file(saved, cp, header.c_str(), 21)), llama_persona_move::done, "her point's header beside her record");
        require(std::filesystem::file_size(header) < 128, "the file is a header: none of her rows are in it");
        require_move(st(llama_persona_checkpoint_write_file(saved, own, inline_file.c_str(), 21)), llama_persona_move::done, "the same point's rows inline");
        llama_persona_checkpoint_free(own);
        llama_persona_free(saved);
        llama_persona_checkpoint_free(cp);

        llama_persona * back = llama_persona_init(f.ctx, 0xA, 1);
        llama_persona_checkpoint * restored = llama_persona_checkpoint_init();
        require(back != nullptr && restored != nullptr, "a fresh persona and header");
        require_move(st(llama_persona_read_file(back, record.c_str(), 21)), llama_persona_move::done, "her record back");
        require_move(st(llama_persona_checkpoint_read_file(back, header.c_str(), 22, restored)), llama_persona_move::file_mismatch, "another stop's generation is refused");
        // what this catches (Codex's review of 4c01b65893): a marker that is neither value read as a header, and an
        // inline file whose marker was changed read as a header with its rows ignored. Each is refused before her
        // cells are marked, takes nothing, and the true header still reads after.
        {
            const size_t marker = 4 + 4 + 8 + 8 + 8 + 8 + sizeof(llama_pos) + 1 + sizeof(llama_pos) + 4;
            auto changed = [&](const std::string & from, const char * name, uint8_t to, bool one_more) {
                std::vector<char> bytes;
                {
                    std::ifstream in(from, std::ios::binary);
                    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
                }
                require(bytes.size() > marker, "the file reaches its marker");
                bytes[marker] = (char) to;
                if (one_more) {
                    bytes.push_back(0);
                }
                const std::string path = scratch(name).string();
                std::ofstream(path, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
                return path;
            };
            const std::string wrong[] = {
                changed(header, "kept.marker2", 2, false),      // not a value this writes
                changed(inline_file, "kept.flipped", 1, false), // rows follow a header that says they do not
                changed(header, "kept.longer", 1, true),        // a byte past the header
            };
            for (const std::string & path : wrong) {
                require_move(st(llama_persona_checkpoint_read_file(back, path.c_str(), 21, restored)), llama_persona_move::file_mismatch, path.c_str());
                require(llama_persona_checkpoint_pos(restored) == -1, "a refused file leaves nothing taken");
                std::remove(path.c_str());
            }
        }
        require_move(st(llama_persona_checkpoint_read_file(back, header.c_str(), 21, restored)), llama_persona_move::done, "her header back");
        require(llama_persona_checkpoint_pos(restored) == f.n_prompt - 1, "it holds through her last prompt position");
        require(llama_persona_checkpoint_bytes(restored) == 0, "and no rows of its own");
        {
            llama_persona_checkpoint_header read_header = {};
            require_move(st(llama_persona_checkpoint_header_of(restored, &read_header)), llama_persona_move::done, "the header read back says itself");
            require(read_header.persona == taken_header.persona && read_header.epoch == taken_header.epoch && read_header.layout == taken_header.layout &&
                    read_header.pos == taken_header.pos && read_header.rs_pos == taken_header.rs_pos && read_header.rs_idx == taken_header.rs_idx &&
                    read_header.rs_pend == taken_header.rs_pend && read_header.rs_max == taken_header.rs_max && read_header.has_state == taken_header.has_state,
                    "field for field what the take said, across the write and the read");
        }
        // what this catches (the M5, 2027-01-01: 158 points read back whole into buffers of their own, 10.5 GB, written
        // out again at every stop because nothing moved them into her slab): an inline checkpoint read straight into
        // the caller's memory. The room receives byte for byte what the take wrote there, the handle holds her header
        // and no rows, and it rewinds her from that room. A room of another length, a file cut short and a refused
        // generation take nothing and say nothing was written; a header alone reads as ever and leaves the room unused.
        std::vector<uint8_t> room_back(n_rows + 64, 0xEE);
        uint8_t * landed = room_back.data() + (64 - (uintptr_t) room_back.data() % 64) % 64;
        llama_persona_checkpoint * into = llama_persona_checkpoint_init();
        require(into != nullptr, "a header for the point read into the caller's room");
        {
            size_t got = 7;
            require_move(st(llama_persona_checkpoint_read_file_into(back, inline_file.c_str(), 21, into, landed, n_rows - 64, &got)), llama_persona_move::file_mismatch, "a room of another length");
            require(got == 0 && llama_persona_checkpoint_pos(into) == -1, "takes nothing and reports nothing written");
            got = 7;
            require_move(st(llama_persona_checkpoint_read_file_into(back, inline_file.c_str(), 21, into, landed + 1, n_rows, &got)), llama_persona_move::file_mismatch, "a room off its boundary");
            require(got == 0 && llama_persona_checkpoint_pos(into) == -1, "takes nothing");
            got = 7;
            require_move(st(llama_persona_checkpoint_read_file_into(back, inline_file.c_str(), 22, into, landed, n_rows, &got)), llama_persona_move::file_mismatch, "another stop's generation");
            require(got == 0 && llama_persona_checkpoint_pos(into) == -1, "takes nothing");
            const std::string cut = scratch("kept.cut").string();
            {
                std::ifstream in(inline_file, std::ios::binary);
                std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                std::ofstream(cut, std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size() - 1);
            }
            got = 7;
            require(st(llama_persona_checkpoint_read_file_into(back, cut.c_str(), 21, into, landed, n_rows, &got)) != llama_persona_move::done, "a file cut short inside her rows is refused");
            require(got == 0 && llama_persona_checkpoint_pos(into) == -1, "its header is never published over a partial room");
            std::remove(cut.c_str());
            got = 7;
            require_move(st(llama_persona_checkpoint_read_file_into(back, header.c_str(), 21, into, landed, n_rows, &got)), llama_persona_move::done, "a header alone reads as ever");
            require(got == 0 && llama_persona_checkpoint_bytes(into) == 0, "with nothing landed in the room");
            got = 7;
            require_move(st(llama_persona_checkpoint_read_file_into(back, inline_file.c_str(), 21, into, landed, n_rows, &got)), llama_persona_move::done, "her inline rows into the caller's room");
            require(got == n_rows, "every row landed");
            require(llama_persona_checkpoint_bytes(into) == 0, "the handle holds her header and no rows of its own");
            require(memcmp(landed, rows, n_rows) == 0, "byte for byte what the take wrote into a room, the bytes between tensors included");
            llama_persona_checkpoint_header into_header = {};
            require_move(st(llama_persona_checkpoint_header_of(into, &into_header)), llama_persona_move::done, "it says its header");
            require(into_header.pos == taken_header.pos && into_header.rs_pos == taken_header.rs_pos && into_header.rs_idx == taken_header.rs_idx &&
                    into_header.rs_pend == taken_header.rs_pend && into_header.rs_max == taken_header.rs_max && into_header.has_state == taken_header.has_state,
                    "the header the take said");
        }
        llama_memory_clear(llama_get_memory(f.ctx), true);
        require_move(st(llama_persona_bind(f.ctx, 0, back)), llama_persona_move::done, "she binds from her record");
        require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, restored)), llama_persona_move::layout_mismatch, "a header alone never rewinds her");
        require_move(st(llama_persona_checkpoint_rewind(f.ctx, 0, 0xA, 1, into)), llama_persona_move::layout_mismatch, "nor one whose rows were read into a room");
        require(f.pos_max(0) == f.n_prompt, "the refusal leaves her as she was");
        require_move(st(llama_persona_checkpoint_rewind_from(f.ctx, 0, 0xA, 1, into, landed, n_rows)), llama_persona_move::done, "paired with the rows read from her file it rewinds her");
        llama_persona_checkpoint_free(into);
        require(f.pos_max(0) == f.n_prompt - 1, "what she held past it is cut");
        require_identical("a different continuation after a restart, rows from the caller's memory", in_place, f.decode_one(0, other, f.n_prompt));
        llama_persona_checkpoint_free(restored);
        llama_persona_free(back);
        std::remove(record.c_str());
        std::remove(header.c_str());
        std::remove(inline_file.c_str());
    }

    fprintf(stderr, "test-persona-blocks: ok (%zu attention layers, %zu recurrent layers)\n", a.kv.k.size(), a.rs.rows.size() / llama_memory_recurrent::persona_parts);
    return 0;
}
