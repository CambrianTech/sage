// A mind saved by one build of this library and restored by another: what a node does when its pin moves.
//
// Not a ctest: it takes two builds. Compile this file once against the build that saves and once, with -DRESTORES, against
// the build that restores (llama_persona_file_storage is newer than some savers), each linked to its own libraries:
//
//   saver    -m model.gguf -d DIR -c 1024 -ngl 99     writes her record, her mapped bytes and her next two tokens' logits
//   restorer -m model.gguf -d DIR -c 512  -ngl 99     restores her over those bytes; the tokens must be the saver's
//   restorer ... --wipe 5                             zeroes the last fifth of her bytes first: must FAIL
//
// Use the eight-layer qwen4exp (test-llama-archs -a qwen4exp -l 8 -o DIR): two layers keep one index plane, and the last
// fifth of their bytes is rows she never reached.

#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static constexpr int      N     = 300;
static constexpr uint64_t HER   = 0xD;
static constexpr uint64_t EPOCH = 1;

static void require(bool ok, const char * what) {
    if (!ok) {
        printf("FAILED: %s\n", what);
        std::exit(1);
    }
}

static void done(int32_t status, const char * what) {
    if (status != 0) {
        printf("FAILED: %s: %s\n", what, llama_persona_status_name(status));
        std::exit(1);
    }
}

// memory that starts on a page on every platform, as her mapped file does
struct mapped {
    static constexpr size_t PAGE = 1u << 16;
    std::vector<char> bytes;
    explicit mapped(size_t n) : bytes(n + PAGE) {}
    char * at() { return (char *) (((uintptr_t) bytes.data() + PAGE - 1) / PAGE * PAGE); }
};

[[maybe_unused]] static void write_file(const std::string & path, const void * data, size_t n) {
    std::ofstream out(path, std::ios::binary);
    out.write((const char *) data, (std::streamsize) n);
    require(out.good(), "a file is written");
}

[[maybe_unused]] static std::vector<char> read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    require(in.good(), "a file is read");
    return std::vector<char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// tokens [from, to) of one fixed text; the last one's logits
static std::vector<float> decode(llama_context * ctx, int n_vocab, int from, int to) {
    llama_batch batch = llama_batch_init(to - from, 0, 1);
    for (int i = from; i < to; ++i) {
        const int k        = batch.n_tokens++;
        batch.token[k]     = 1 + (i * 7 + 13) % (n_vocab - 1);
        batch.pos[k]       = i;
        batch.n_seq_id[k]  = 1;
        batch.seq_id[k][0] = 0;
        batch.logits[k]    = i + 1 == to;
    }
    require(llama_decode(ctx, batch) == 0, "decode");
    llama_batch_free(batch);
    const float * logits = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(logits, logits + n_vocab);
}

int main(int argc, char ** argv) {
    std::string path, dir;
    int         window = 0, layers = 0, wipe = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        if (flag == "-m") { path = argv[i + 1]; }
        else if (flag == "-d") { dir = argv[i + 1]; }
        else if (flag == "-c") { window = std::atoi(argv[i + 1]); }
        else if (flag == "-ngl") { layers = std::atoi(argv[i + 1]); }
        else if (flag == "--wipe") { wipe = std::atoi(argv[i + 1]); }
        else { require(false, "a known flag"); }
    }
    require(!path.empty() && !dir.empty() && window > N, "usage: -m model.gguf -d DIR -c WINDOW [-ngl N] [--wipe K]");
    ggml_backend_load_all();
    llama_backend_init();

    // the generated Qwen4 selects every token unless told otherwise, and then her index keys decide nothing
    llama_model_kv_override few[2] = {};
    std::snprintf(few[0].key, sizeof(few[0].key), "qwen4exp.attention.indexer.top_k");
    few[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    few[0].val_i64 = 64;
    auto load         = llama_model_default_params();
    load.n_gpu_layers = layers;
    load.kv_overrides = few;
    llama_model * model = llama_model_load_from_file(path.c_str(), load);
    require(model != nullptr, "the model");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    auto params            = llama_context_default_params();
    params.n_ctx           = window;
    params.n_batch         = window;
    params.n_seq_max       = 1;
    params.kv_unified      = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, params);
    require(ctx != nullptr, "the context");
    const std::string record = dir + "/her.cpb", kv = dir + "/her.kv", first = dir + "/first", second = dir + "/second";
    llama_persona * her = llama_persona_init(ctx, HER, EPOCH);
    require(her != nullptr, "a persona");

#ifndef RESTORES
    require(wipe == 0, "--wipe is the restorer's");
    decode(ctx, n_vocab, 0, N);
    for (int i = 0; i < 2; ++i) {
        const auto logits = decode(ctx, n_vocab, N + i, N + i + 1);
        write_file(i == 0 ? first : second, logits.data(), logits.size() * sizeof(float));
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    const size_t bytes = llama_persona_storage_bytes(ctx);
    mapped hers(bytes);
    done(llama_persona_storage_attach(ctx, her, hers.at(), bytes), "her storage attached");
    done(llama_persona_bind(ctx, 0, her), "she binds fresh");
    decode(ctx, n_vocab, 0, N);
    done(llama_persona_save(ctx, 0, her), "she is saved");
    done(llama_persona_write_file(her, record.c_str(), 1), "her record");
    write_file(kv, hers.at(), bytes);
    printf("saved: window %d, %zu bytes\n", window, bytes);
#else
    size_t        quoted = 0;
    const int32_t status = llama_persona_file_storage(ctx, her, record.c_str(), 1, &quoted);
    if (status != 0) {
        printf("reason: %s\n", llama_persona_last_file_refusal(her));
    }
    done(status, "her storage is quoted");
    const auto saved = read_file(kv);
    require(quoted == saved.size(), "the quote is the saver's storage");
    mapped hers(quoted);
    std::memcpy(hers.at(), saved.data(), quoted);
    if (wipe > 1) {
        std::memset(hers.at() + quoted - quoted / wipe, 0, quoted / wipe);
    }
    done(llama_persona_storage_attach(ctx, her, hers.at(), quoted), "her storage attached");
    done(llama_persona_read_file(her, record.c_str(), 1), "her record read");
    done(llama_persona_bind(ctx, 0, her), "she binds");
    for (int i = 0; i < 2; ++i) {
        const auto got  = decode(ctx, n_vocab, N + i, N + i + 1);
        const auto want = read_file(i == 0 ? first : second);
        require(want.size() == got.size() * sizeof(float) && std::memcmp(got.data(), want.data(), want.size()) == 0, i == 0 ? "her first token" : "her second token");
    }
    printf("restored: window %d, both tokens byte-identical to the saver's\n", window);
#endif
    std::fflush(stdout);
    std::_Exit(0); // her storage is this frame's memory: nothing of the library may run after it is gone
}
