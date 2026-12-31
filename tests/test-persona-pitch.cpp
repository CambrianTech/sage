// A mind preserved from a wide window and restored into a narrower one, and back (llama_persona_file_storage).
//
// Her attention rows stay in the storage she was saved over, and each plane of it is as long as the window it was built
// for. Read into a narrower stream, every plane after the first starts where the WIDE window put it; saved again, her
// record must still say so. A plane read from the wrong place is a mind continuing from rows that are not hers, and no
// status reports that, so her next tokens are held against a control decoded in place, byte for byte.
//
// usage: test-persona-pitch -m model.gguf

#include "common.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <random>
#include <string>
#include <vector>

static constexpr uint32_t WIDE = 1024, NARROW = 512;
static constexpr uint64_t HER = 0xD, EPOCH = 1;

static void require(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAILED: %s\n", what);
        std::exit(1);
    }
}

static void done(int32_t status, const char * what) {
    if (status != 0) {
        fprintf(stderr, "FAILED: %s: %s\n", what, llama_persona_status_name(status));
        std::exit(1);
    }
}

static void refused(int32_t status, const char * what) { require(status != 0, what); }

// her storage: memory the caller owns and that outlives her, as her mapped file does
struct memory {
    static constexpr size_t PAGE = 1u << 16;
    std::vector<uint8_t> bytes;
    explicit memory(size_t n) : bytes(n + PAGE) {}
    void * at() { return (void *) (((uintptr_t) bytes.data() + PAGE - 1) / PAGE * PAGE); }
};

struct stream {
    llama_context * ctx;
    int             n_vocab;

    stream(llama_model * model, uint32_t window) {
        auto params            = llama_context_default_params();
        params.n_ctx           = window;
        params.n_batch         = window;
        params.n_seq_max       = 1;
        params.kv_unified      = false;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx     = llama_init_from_model(model, params);
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        require(ctx != nullptr && llama_n_ctx(ctx) == window, "a stream of the window asked for");
    }
    ~stream() { llama_free(ctx); }

    void clear() { llama_memory_clear(llama_get_memory(ctx), true); }

    // tokens [from, to) of one fixed text; the last one's logits
    std::vector<float> read(int from, int to) {
        common_batch batch(ctx);
        for (int i = from; i < to; ++i) {
            batch.add(1 + (i * 7 + 13) % (n_vocab - 1), i, 0, i + 1 == to);
        }
        const int32_t status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        require(status == 0, "decode");
        const float * logits = llama_get_logits_ith(ctx, -1);
        return std::vector<float>(logits, logits + n_vocab);
    }
};

static void same(const std::vector<float> & want, const std::vector<float> & got, const char * what) {
    require(want.size() == got.size() && std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0, what);
    fprintf(stderr, "ok: %s\n", what);
}

int main(int argc, char ** argv) {
    require(argc == 3 && std::strcmp(argv[1], "-m") == 0, "usage: test-persona-pitch -m model.gguf");
    ggml_backend_load_all();
    llama_backend_init();
    // The generated Qwen4 selects 131072 tokens, which is all of them: her index keys could be zeros and no logit would
    // change. At 64 of 300 they decide what she reads. A model without an indexer has no such key and ignores this.
    llama_model_kv_override few[2] = {};
    std::snprintf(few[0].key, sizeof(few[0].key), "qwen4exp.attention.indexer.top_k");
    few[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    few[0].val_i64 = 64;
    auto load         = llama_model_default_params();
    load.kv_overrides = few;
    llama_model * model = llama_model_load_from_file(argv[2], load);
    require(model != nullptr, "the model");

    const auto dir = std::filesystem::temp_directory_path() / ("test-persona-pitch-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    const std::string from_wide = (dir / "wide.cpb").string(), from_narrow = (dir / "narrow.cpb").string(), too_long = (dir / "long.cpb").string();
    {
        stream wide(model, WIDE), narrow(model, NARROW);
        const int n = 300; // more than one page of rows, less than the narrow window

        // the controls: the same text decoded in place in each window
        wide.read(0, n);
        wide.read(n, n + 1);
        wide.read(n + 1, n + 2);
        const auto wide_after = wide.read(n + 2, n + 3);
        narrow.read(0, n);
        const auto narrow_1 = narrow.read(n, n + 1);
        const auto narrow_2 = narrow.read(n + 1, n + 2);
        const auto narrow_3 = narrow.read(n + 2, n + 3);

        // preserved from the wide window, her rows left in her storage
        const size_t wide_bytes = llama_persona_storage_bytes(wide.ctx), narrow_bytes = llama_persona_storage_bytes(narrow.ctx);
        require(narrow_bytes > 0 && wide_bytes > narrow_bytes, "a wider window has longer planes");
        memory hers(wide_bytes);
        wide.clear();
        llama_persona * her = llama_persona_init(wide.ctx, HER, EPOCH);
        done(llama_persona_storage_attach(wide.ctx, her, hers.at(), wide_bytes), "her storage attached");
        done(llama_persona_bind(wide.ctx, 0, her), "she binds fresh");
        wide.read(0, n);
        done(llama_persona_save(wide.ctx, 0, her), "she is saved");
        done(llama_persona_write_file(her, from_wide.c_str(), 1), "her record from the wide window");
        llama_persona_free(her);

        // quoted before her storage is opened, then read into the narrow window
        size_t quoted = 0;
        llama_persona_storage_plan plan = {};
        her = llama_persona_init(wide.ctx, HER, EPOCH);
        done(llama_persona_plan_file(wide.ctx, her, from_wide.c_str(), 1, &plan), "same window plan");
        require(!plan.grow && plan.source_bytes == wide_bytes && plan.writable_bytes == wide_bytes &&
                plan.source_rows == WIDE && plan.occupied_rows == uint32_t(n), "no replacement at equal pitch");
        done(llama_persona_file_storage(wide.ctx, her, from_wide.c_str(), 1, &quoted), "same window storage quote");
        require(quoted == wide_bytes, "the quote covers every part of her original mapping");
        refused(llama_persona_storage_attach(wide.ctx, her, hers.at(), quoted - 1), "a truncated mapping is refused");
        done(llama_persona_storage_attach(wide.ctx, her, hers.at(), quoted), "the complete mapping attaches after refusal");
        done(llama_persona_read_file(her, from_wide.c_str(), 1), "same window record");
        llama_persona_free(her);
        her = llama_persona_init(narrow.ctx, HER, EPOCH);
        refused(llama_persona_file_storage(narrow.ctx, her, from_wide.c_str(), 2, &quoted), "another stop's generation is not quoted");
        done(llama_persona_plan_file(narrow.ctx, her, from_wide.c_str(), 1, &plan), "wide source plan");
        require(!plan.grow && plan.source_bytes == wide_bytes && plan.writable_bytes == wide_bytes &&
                plan.source_rows == WIDE && plan.occupied_rows == uint32_t(n), "retain a wide source at its original pitch");
        const auto status = llama_persona_file_storage(narrow.ctx, her, from_wide.c_str(), 1, &quoted);
        if (status != 0) { fprintf(stderr, "reason: %s\n", llama_persona_last_file_refusal(her)); }
        done(status, "her storage is quoted");
        require(quoted == wide_bytes, "the quote is the storage she was saved over");
        done(llama_persona_storage_attach(narrow.ctx, her, hers.at(), quoted), "her wide storage under a narrow stream");
        done(llama_persona_read_file(her, from_wide.c_str(), 1), "her record into the narrow window");
        narrow.clear();
        done(llama_persona_bind(narrow.ctx, 0, her), "she binds in the narrow window");
        same(narrow_1, narrow.read(n, n + 1), "wide to narrow: her first token");
        same(narrow_2, narrow.read(n + 1, n + 2), "wide to narrow: her second token");

        // saved from the narrow window, she still names the wide planes
        done(llama_persona_save(narrow.ctx, 0, her), "she is saved from the narrow window");
        done(llama_persona_write_file(her, from_narrow.c_str(), 3), "her record from the narrow window");
        llama_persona_free(her);

        // two stops in a row on the narrow window: her second record must name the planes her first one did
        her = llama_persona_init(narrow.ctx, HER, EPOCH);
        done(llama_persona_file_storage(narrow.ctx, her, from_narrow.c_str(), 3, &quoted), "her second record is quoted in the narrow window");
        require(quoted == wide_bytes, "her second record names the storage she has");
        // over a copy: a token she decodes and never saves still moves the storage under her on, past her record
        memory copy(wide_bytes);
        std::memcpy(copy.at(), hers.at(), wide_bytes);
        done(llama_persona_storage_attach(narrow.ctx, her, copy.at(), quoted), "her wide storage under the narrow stream again");
        done(llama_persona_read_file(her, from_narrow.c_str(), 3), "her second record into the narrow window");
        narrow.clear();
        done(llama_persona_bind(narrow.ctx, 0, her), "she binds in the narrow window again");
        same(narrow_3, narrow.read(n + 2, n + 3), "narrow to narrow: her third token");
        narrow.clear(); // the stream lets the copy go before it ends
        llama_persona_free(her);

        her = llama_persona_init(wide.ctx, HER, EPOCH);
        done(llama_persona_file_storage(wide.ctx, her, from_narrow.c_str(), 3, &quoted), "her storage is quoted again");
        require(quoted == wide_bytes, "saved from a narrow window, she keeps the storage she has");
        done(llama_persona_storage_attach(wide.ctx, her, hers.at(), quoted), "her storage under the wide stream again");
        done(llama_persona_read_file(her, from_narrow.c_str(), 3), "her record back into the wide window");
        wide.clear();
        done(llama_persona_bind(wide.ctx, 0, her), "she binds in the wide window");
        same(wide_after, wide.read(n + 2, n + 3), "narrow to wide: the token after both of hers");
        llama_persona_free(her);

        // more rows than the narrow window holds: refused before any storage is opened
        memory longer(wide_bytes);
        wide.clear();
        her = llama_persona_init(wide.ctx, HER, EPOCH);
        done(llama_persona_storage_attach(wide.ctx, her, longer.at(), wide_bytes), "storage for a longer mind");
        done(llama_persona_bind(wide.ctx, 0, her), "she binds fresh");
        wide.read(0, NARROW + 1);
        done(llama_persona_save(wide.ctx, 0, her), "the longer mind is saved");
        done(llama_persona_write_file(her, too_long.c_str(), 4), "her record");
        llama_persona_free(her);
        her = llama_persona_init(narrow.ctx, HER, EPOCH);
        refused(llama_persona_file_storage(narrow.ctx, her, too_long.c_str(), 4, &quoted), "one row too many for the narrow window is refused");
        require(quoted == 0, "a refusal quotes nothing");
        llama_persona_free(her);

        // built for the narrow window, she has no room for a wide one: refused, never read past her planes
        memory small(narrow_bytes);
        narrow.clear();
        her = llama_persona_init(narrow.ctx, HER, EPOCH);
        done(llama_persona_storage_attach(narrow.ctx, her, small.at(), narrow_bytes), "narrow storage");
        done(llama_persona_bind(narrow.ctx, 0, her), "she binds fresh");
        narrow.read(0, n);
        done(llama_persona_save(narrow.ctx, 0, her), "she is saved over narrow storage");
        done(llama_persona_write_file(her, from_narrow.c_str(), 5), "her record over narrow storage");
        llama_persona_free(her);
        her = llama_persona_init(wide.ctx, HER, EPOCH);
        done(llama_persona_plan_file(wide.ctx, her, from_narrow.c_str(), 5, &plan), "quote a narrow source");
        require(plan.grow && plan.source_bytes == narrow_bytes && plan.writable_bytes == wide_bytes &&
                plan.source_rows == NARROW && plan.occupied_rows == uint32_t(n), "exact occupied source and writable target");
        refused(llama_persona_storage_attach(wide.ctx, her, small.at(), plan.source_bytes), "a source is never a writable attachment");
        refused(llama_persona_plan_file(wide.ctx, her, from_narrow.c_str(), 6, &plan), "a stale generation is never a source");
        require(!plan.grow && !plan.source_bytes && !plan.writable_bytes, "failed quote leaves no usable extent");
        refused(llama_persona_file_storage(wide.ctx, her, from_narrow.c_str(), 5, &quoted), "narrow planes cannot cover a wide stream");
        require(quoted == 0, "an undersized plane is never attached as wide");

        // A wider boot needs new storage. The same record must remain usable if that boot
        // fails, including after a rejected extent or an interrupted publication.
        const auto before = small.bytes;
        memory grown(wide_bytes);
        done(llama_persona_storage_attach(wide.ctx, her, grown.at(), wide_bytes), "fresh wide destination");
        const auto untouched = grown.bytes;
        llama_persona_source * src = nullptr;
        const auto prepare = [&](const void * ptr, size_t bytes) {
            return llama_persona_source_init(wide.ctx, her, ptr, bytes, NARROW, &src);
        };
        refused(prepare(grown.at(), narrow_bytes), "overlap cannot destroy the only recovery copy");
        refused(prepare(small.at(), narrow_bytes - 1), "truncated planes cannot grow");
        refused(prepare(small.at(), narrow_bytes + 1), "overlong planes cannot grow");
        require(src == nullptr, "a refused source has no worker handle");
        done(prepare(small.at(), narrow_bytes), "driver describes source without reading the rows");
        refused(llama_persona_read_expanded(her, from_narrow.c_str(), 4, src), "a different generation is not a growth source");
        require(untouched == grown.bytes, "rejected growth wrote no destination bytes");
        auto transfer = std::async(std::launch::async, [her, src, &from_narrow] {
            return llama_persona_read_expanded(her, from_narrow.c_str(), 5, src);
        });
        done(transfer.get(), "worker expands into a complete wider mapping without a context");
        refused(llama_persona_read_expanded(her, from_narrow.c_str(), 5, src), "a completed destination cannot be overwritten");
        llama_persona_source_free(src);
        wide.clear();
        done(llama_persona_bind(wide.ctx, 0, her), "bind after growth");
        wide.read(n, n + 1);
        wide.read(n + 1, n + 2);
        same(wide_after, wide.read(n + 2, n + 3), "grown continuation equals the uninterrupted wide control");
        wide.read(n + 3, NARROW + 1);
        done(llama_persona_save(wide.ctx, 0, her), "saved past the old plane boundary");
        done(llama_persona_write_file(her, from_wide.c_str(), 6), "publish the new physical capacity");
        llama_persona_free(her);
        require(before == small.bytes, "growth never writes the retained narrow source");
        her = llama_persona_init(wide.ctx, HER, EPOCH);
        done(llama_persona_file_storage(wide.ctx, her, from_wide.c_str(), 6, &quoted), "grown storage reopens normally");
        require(quoted == wide_bytes, "republished planes span the new window");
        done(llama_persona_storage_attach(wide.ctx, her, grown.at(), quoted), "reattach grown storage");
        done(llama_persona_read_file(her, from_wide.c_str(), 6), "read back the expanded generation");
        llama_persona_free(her);
    }
    std::error_code ignored; // a run that cannot clean its scratch leaves it in the temp directory, nothing more
    std::filesystem::remove_all(dir, ignored);
    llama_model_free(model);
    fprintf(stderr, "persona pitch: wide %u, narrow %u, all held\n", WIDE, NARROW);
    return 0;
}
