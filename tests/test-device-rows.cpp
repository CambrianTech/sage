// Continuum: embedding rows on the device (src/llama-device-rows.h), read by decodes in place of host floats.
//
//     test-device-rows <any text GGUF> [gpu layers]
//
// The rows are the model's own embeddings of a text, so the same prompt can be decoded three ways. What this catches:
//   - a step that gathers the wrong rows, or its rows at the wrong place: logits must be bit-identical to the same steps
//     fed the same floats from the host, whole and split at arbitrary points, and must change when rows are swapped;
//   - a reader let go while a later step of its own, or another context, still reads: two sequences on one context and
//     a second context share one buffer, and it is freed only after both contexts released it;
//   - a batch naming a row the buffer does not hold, or rows of another width, that reaches the device.
//   - a kept graph taken for a new buffer's because the allocator gave it a freed one's address: rows replaced again and
//     again on one context, with other contents and no text between, answer as a fresh context does.

#include "llama.h"
#include "../src/llama-ext.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

namespace {
struct prompt {
    std::vector<llama_token> tokens;
    std::vector<float>       host;  // [n_embd_inp, tokens]
    size_t                   width;
};

llama_context * open(llama_model * model, uint32_t seqs) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx      = 512 * seqs;
    params.n_batch    = 512;
    params.n_ubatch   = 512;
    params.n_seq_max  = seqs;
    params.kv_unified = false;
    llama_context * ctx = llama_init_from_model(model, params);
    CHECK(ctx != nullptr);
    return ctx;
}

// Rows [from, to) of the prompt as one step of `seq`: from `rows` in the order given, or from the host when null.
int32_t step(llama_context * ctx, const prompt & text, llama_seq_id seq, llama_device_rows * rows, const std::vector<int32_t> & order, size_t from, size_t to) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    CHECK(rows == nullptr || llama_batch_ext_set_device_rows(batch, rows));
    for (size_t i = from; i < to; ++i) {
        const int32_t row = order[i];
        const int32_t at = rows != nullptr ? llama_batch_ext_add_embd_row(batch, seq, row)
                                           : llama_batch_ext_add_embd(batch, seq, { text.host.data() + row * text.width, 1, text.width });
        CHECK(at == (int32_t) (i - from));
        const llama_pos p = (llama_pos) i;
        const llama_pos pos[4] = { p, p, p, p };
        CHECK(llama_batch_ext_set_pos(batch, at, pos));
        CHECK(llama_batch_ext_set_output_logits(batch, at, i + 1 == to));
    }
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    return rc;
}

std::vector<float> answer(llama_model * model, const prompt & text, llama_device_rows * rows, const std::vector<int32_t> & order, const std::vector<size_t> & ends) {
    llama_context * ctx = open(model, 1);
    size_t from = 0;
    for (const size_t end : ends) {
        CHECK(step(ctx, text, 0, rows, order, from, end) == 0);
        from = end;
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    CHECK(logits != nullptr);
    std::vector<float> out(logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(model)));
    CHECK(rows == nullptr || llama_device_rows_release(ctx, rows));
    llama_free(ctx);
    return out;
}

bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <text GGUF> [gpu layers]\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = argc > 2 ? std::atoi(argv[2]) : 999;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    CHECK(model != nullptr);

    prompt text;
    const std::string words = "The mill stood by the river, and its wheel turned through every season of the year. The capital of Kansas is";
    text.tokens.resize(128);
    const int32_t n = llama_tokenize(llama_model_get_vocab(model), words.data(), (int32_t) words.size(), text.tokens.data(), (int32_t) text.tokens.size(), true, true);
    CHECK(n > 8);
    text.tokens.resize(n);
    text.width = (size_t) llama_model_n_embd_inp(model);
    text.host.resize(text.width * n);
    CHECK(llama_model_get_tok_embd_rows(model, text.tokens.data(), n, text.host.data()) > 0);

    llama_context * a = open(model, 2);
    llama_context * b = open(model, 1);
    const llama_device_rows_shape shape = llama_device_rows_shape_for(a, n);
    CHECK(shape.n_embd == (int64_t) text.width && shape.n_rows == n && shape.dev != nullptr);
    CHECK(llama_device_rows_bytes(shape) >= text.host.size() * sizeof(float));
    llama_device_rows * rows = llama_device_rows_init(shape);
    CHECK(rows != nullptr);
    ggml_backend_tensor_set(llama_device_rows_tensor(rows), text.host.data(), 0, text.host.size() * sizeof(float));
    printf("%d rows of %zu on %s, %zu bytes\n", n, text.width, ggml_backend_dev_name(shape.dev), llama_device_rows_bytes(shape));

    // the same numbers whichever memory the rows came from, whole and in steps
    std::vector<int32_t> order(n);
    for (int32_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    const std::vector<std::vector<size_t>> cuts = { { (size_t) n }, { 1, 4, (size_t) n - 1, (size_t) n } };
    for (const auto & ends : cuts) {
        CHECK(same(answer(model, text, rows, order, ends), answer(model, text, nullptr, order, ends)));
    }
    std::vector<int32_t> swapped = order;
    std::swap(swapped[n - 2], swapped[1]);
    CHECK(!same(answer(model, text, rows, swapped, cuts[0]), answer(model, text, rows, order, cuts[0])));
    CHECK(same(answer(model, text, rows, swapped, cuts[0]), answer(model, text, nullptr, swapped, cuts[0])));

    // three readers of one buffer: two sequences of A, one of B; each context lets go of its own, once its work landed
    CHECK(step(a, text, 0, rows, order, 0, n) == 0);
    llama_synchronize(a);
    CHECK(step(a, text, 1, rows, order, 0, n) == 0);
    CHECK(step(b, text, 0, rows, order, 0, n) == 0);
    CHECK(!llama_device_rows_release(a, rows)); // sequence 0's step landed, sequence 1's did not
    CHECK(!llama_device_rows_free(rows));
    llama_synchronize(a);
    CHECK(llama_device_rows_release(a, rows));
    CHECK(llama_device_rows_release(a, rows)); // again: nothing left to let go of
    CHECK(!llama_device_rows_free(rows));      // B still reads
    llama_synchronize(b);
    CHECK(llama_device_rows_release(b, rows));

    // one buffer after another on one context, each holding the rows in another order: none is taken for the last
    size_t returned = 0; // buffers whose tensor came back at the address of the one just freed
    for (int32_t round = 0; round < 8; ++round) {
        std::vector<int32_t> turned(n);
        for (int32_t i = 0; i < n; ++i) {
            turned[i] = (i + round) % n;
        }
        const ggml_tensor * freed = llama_device_rows_tensor(rows);
        CHECK(llama_device_rows_free(rows));
        rows = llama_device_rows_init(shape);
        CHECK(rows != nullptr);
        returned += llama_device_rows_tensor(rows) == freed;
        for (int32_t i = 0; i < n; ++i) {
            ggml_backend_tensor_set(llama_device_rows_tensor(rows), text.host.data() + turned[i] * text.width, i * text.width * sizeof(float), text.width * sizeof(float));
        }
        for (const int32_t again : { 0, 1 }) { // a graph is kept for the same buffer, never for another at its address
            llama_memory_seq_rm(llama_get_memory(b), 0, -1, -1);
            const int32_t reused = llama_perf_context(b).n_reused;
            CHECK(step(b, text, 0, rows, order, 0, n) == 0);
            CHECK(llama_perf_context(b).n_reused - reused == again);
        }
        const float * logits = llama_get_logits_ith(b, -1);
        const std::vector<float> replaced(logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(model)));
        CHECK(same(replaced, answer(model, text, nullptr, turned, cuts[0])));
        llama_synchronize(b);
        CHECK(llama_device_rows_release(b, rows));
    }
    printf("8 buffers one after another, %zu at the address just freed\n", returned);

    // refused before the device sees them
    std::vector<int32_t> past = order;
    past[3] = n;
    llama_memory_seq_rm(llama_get_memory(b), 0, -1, -1);
    CHECK(step(b, text, 0, rows, past, 0, n) == -1);
    CHECK(llama_device_rows_free(rows)); // a refused batch is no reader
    llama_device_rows * narrow = llama_device_rows_init({ shape.dev, shape.n_embd / 2, n });
    CHECK(narrow != nullptr);
    CHECK(step(b, text, 0, narrow, order, 0, n) == -1);
    CHECK(llama_device_rows_free(narrow));
    CHECK(llama_device_rows_init({ shape.dev, shape.n_embd, 0 }) == nullptr);
    CHECK(llama_device_rows_init({ shape.dev, INT64_MAX / 8, 1 << 20 }) == nullptr);

    llama_free(a);
    llama_free(b);
    llama_model_free(model);
    llama_backend_free();
    printf("device rows: ok\n");
    return 0;
}
