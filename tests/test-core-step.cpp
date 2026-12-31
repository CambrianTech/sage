// Continuum: one mind's decode step on the Core's own context, timed, so a live step can be compared to llama-bench's.
//
// The Core runs one stream (n_seq_max 1) over the model's whole window, her K/V in storage the block layer gives her
// (a mapped file, attached once, then bound), decoding one token per step and reading its logits before the next.
// llama-bench runs a context sized to its test with K/V in the context's own buffer. This harness runs the Core's
// shape with each difference switchable, so whatever a live step pays beyond llama-bench is named by the arm that
// pays it. What this catches: a step whose device time grows with the window or with her storage, not her depth.
//
//   CORE_STEP_CTX      the context's window (default: the model's training window)
//   CORE_STEP_DEPTH    tokens prefilled before the timed decode (default 1000)
//   CORE_STEP_STORAGE  none (the context's own K/V) | anon (anonymous mapping) | file (a sparse mapped file, the Core's)
//   CORE_STEP_FILE     where the file arm maps her storage (default ./core-step.kv)

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static constexpr int N_GEN = 128;

static std::string env_or(const char * name, const char * fallback) {
    const char * set = getenv(name);
    return set ? set : fallback;
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), common_model_params_to_llama(params));
    GGML_ASSERT(model != nullptr);

    const uint32_t     window  = (uint32_t) std::stoul(env_or("CORE_STEP_CTX", std::to_string(llama_model_n_ctx_train(model)).c_str()));
    const uint32_t     depth   = (uint32_t) std::stoul(env_or("CORE_STEP_DEPTH", "1000"));
    const std::string  storage = env_or("CORE_STEP_STORAGE", "file");

    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max       = 1;
    cparams.n_ctx           = window;
    cparams.n_batch         = 2048;
    cparams.n_ubatch        = 2048;
    cparams.kv_unified      = false;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k          = GGML_TYPE_Q4_0;
    cparams.type_v          = GGML_TYPE_Q4_0;
    llama_context * ctx = llama_init_from_model(model, cparams);
    GGML_ASSERT(ctx != nullptr);

    // her genes: every adapter -m was given (--lora), worn by the context as a resident's set is
    std::vector<llama_adapter_lora *> genes;
    std::vector<float>                scales;
    for (const auto & lora : params.lora_adapters) {
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, lora.path.c_str());
        GGML_ASSERT(adapter != nullptr);
        genes.push_back(adapter);
        scales.push_back(lora.scale);
    }
    if (!genes.empty()) {
        GGML_ASSERT(llama_set_adapters_lora(ctx, genes.data(), genes.size(), scales.data()) == 0);
    }

    void *  mapped = nullptr;
    size_t  bytes  = 0;
    llama_persona * persona = nullptr;
    if (storage != "none") {
        bytes = llama_persona_storage_bytes(ctx);
        GGML_ASSERT(bytes > 0 && "this context's memory cannot view her storage");
        const size_t page = (size_t) getpagesize();
        bytes = (bytes + page - 1) / page * page;
        if (storage == "file") {
            const std::string path = env_or("CORE_STEP_FILE", "core-step.kv");
            const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
            GGML_ASSERT(fd >= 0 && ftruncate(fd, (off_t) bytes) == 0);
            mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            unlink(path.c_str());
        } else {
            GGML_ASSERT(storage == "anon");
            mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        }
        GGML_ASSERT(mapped != MAP_FAILED);
        persona = llama_persona_init(ctx, 0xC0DE, 1);
        GGML_ASSERT(persona != nullptr);
        GGML_ASSERT(llama_persona_storage_attach(ctx, persona, mapped, bytes) == 0);
        GGML_ASSERT(llama_persona_bind(ctx, 0, persona) == 0);
    }

    // her history: a prompt that wraps, since depth is what is measured, not novelty
    std::string text;
    uint32_t lcg = 12345;
    static const char * words[] = { "room", "card", "claim", "review", "patch", "lease", "board", "turn" };
    while (text.size() < 8 * (size_t) depth + 64) {
        lcg = lcg * 1664525u + 1013904223u;
        text += words[(lcg >> 16) % 8];
        text += (lcg >> 8) % 7 == 0 ? ".\n" : " ";
    }
    std::vector<llama_token> tokens = common_tokenize(llama_model_get_vocab(model), text, true, false);
    GGML_ASSERT(tokens.size() >= depth);
    tokens.resize(depth);

    for (size_t i = 0; i < tokens.size(); i += 2048) {
        const int32_t n = (int32_t) std::min<size_t>(2048, tokens.size() - i);
        GGML_ASSERT(llama_decode(ctx, llama_batch_get_one(tokens.data() + i, n)) == 0);
    }
    llama_synchronize(ctx);

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_token next = tokens.back();
    double submit_ms = 0.0, wait_ms = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N_GEN; ++i) {
        const auto a = std::chrono::steady_clock::now();
        GGML_ASSERT(llama_decode(ctx, llama_batch_get_one(&next, 1)) == 0);
        const auto b = std::chrono::steady_clock::now();
        llama_synchronize(ctx);
        const auto c = std::chrono::steady_clock::now();
        submit_ms += std::chrono::duration<double, std::milli>(b - a).count();
        wait_ms   += std::chrono::duration<double, std::milli>(c - b).count();
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (llama_token t = 1; t < n_vocab; ++t) {
            if (logits[t] > logits[best]) {
                best = t;
            }
        }
        next = best;
    }
    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    printf("core step: window %u, depth %u, storage %s, genes %zu: %.2f ms/token (submit %.2f, device wait %.2f, the rest %.2f), graphs reused %d\n",
           window, depth, storage.c_str(), genes.size(), total_ms / N_GEN, submit_ms / N_GEN, wait_ms / N_GEN,
           (total_ms - submit_ms - wait_ms) / N_GEN, llama_perf_context(ctx).n_reused);

    for (llama_adapter_lora * adapter : genes) {
        llama_adapter_lora_free(adapter);
    }
    if (persona) {
        llama_persona_free(persona);
    }
    llama_free(ctx);
    if (mapped) {
        munmap(mapped, bytes);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
