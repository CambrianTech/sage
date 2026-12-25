// Continuum: an image encoded into device rows (mtmd_encode_rows) is the image the host path returns, bit for bit.
//
//     test-mtmd-rows <text GGUF> <its projector> <image> [rounds]
//
// The text model is opened for its vocabulary and width alone: none of its weights are allocated or read. What this catches: rows
// written at the wrong place or by a graph that differs from the host path's, a neighbour overwritten, and an answer
// other than the typed one for rows that cannot hold the image. It prints what each path costs.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

namespace {
double ms_since(std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
}

double median(std::vector<double> all) {
    std::sort(all.begin(), all.end());
    return all[all.size() / 2];
}
}

int main(int argc, char ** argv) {
    CHECK(argc >= 4);
    const int rounds = argc > 4 ? std::atoi(argv[4]) : 5;
    CHECK(rounds > 0);
    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params text = llama_model_default_params();
    text.no_alloc = true;
    text.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(argv[1], text);
    CHECK(model != nullptr);
    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = true;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, params);
    CHECK(ctx != nullptr);

    mtmd_bitmap * image = mtmd_helper_bitmap_init_from_file(ctx, argv[3], false, mtmd_helper_init_opt_default()).bitmap;
    CHECK(image != nullptr);
    const std::string prompt = mtmd_default_marker();
    const mtmd_input_text input { prompt.c_str(), prompt.size(), false, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * images[] = { image };
    CHECK(mtmd_tokenize(ctx, chunks, &input, images, 1) == 0);
    const mtmd_input_chunk * chunk = nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            chunk = mtmd_input_chunks_get(chunks, i);
        }
    }
    CHECK(chunk != nullptr);
    const int64_t n     = (int64_t) mtmd_input_chunk_get_n_tokens(chunk);
    const int64_t width = llama_model_n_embd_inp(model);

    // the host path, whole: the rows are read back, so a decode has its floats to upload
    std::vector<float> host;
    std::vector<double> by_host, by_device;
    for (int i = 0; i < rounds; ++i) {
        const auto began = std::chrono::steady_clock::now();
        CHECK(mtmd_encode_chunk(ctx, chunk) == 0);
        const float * out = mtmd_get_output_embd(ctx);
        host.assign(out, out + n * width);
        by_host.push_back(ms_since(began));
    }

    // three rows on either side of the image, which no encode may touch
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu == nullptr) { gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU); }
    const ggml_backend_dev_t dev = gpu != nullptr ? gpu : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const int64_t margin = 3;
    llama_device_rows * rows = llama_device_rows_init({ dev, width, n + 2 * margin });
    CHECK(rows != nullptr);
    ggml_tensor * tensor = llama_device_rows_tensor(rows);
    std::vector<float> untouched(ggml_nelements(tensor), 7.0f);
    ggml_backend_tensor_set(tensor, untouched.data(), 0, ggml_nbytes(tensor));
    for (int i = 0; i < rounds; ++i) {
        const auto began = std::chrono::steady_clock::now();
        CHECK(mtmd_encode_rows(ctx, chunk, nullptr, rows, margin) == MTMD_ROWS_WRITTEN);
        by_device.push_back(ms_since(began));
    }
    std::vector<float> got(untouched.size());
    ggml_backend_tensor_get(tensor, got.data(), 0, ggml_nbytes(tensor));
    CHECK(std::memcmp(got.data() + margin * width, host.data(), host.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(got.data(), untouched.data(), margin * width * sizeof(float)) == 0);
    CHECK(std::memcmp(got.data() + (margin + n) * width, untouched.data(), margin * width * sizeof(float)) == 0);

    // refused before anything runs, each by its own name
    CHECK(mtmd_encode_rows(ctx, chunk, nullptr, rows, 2 * margin + 1) == MTMD_ROWS_NO_ROOM);
    CHECK(mtmd_encode_rows(ctx, chunk, nullptr, rows, -1) == MTMD_ROWS_NO_ROOM);
    llama_device_rows * narrow = llama_device_rows_init({ dev, width - 1, n });
    CHECK(mtmd_encode_rows(ctx, chunk, nullptr, narrow, 0) == MTMD_ROWS_NO_ROOM);
    CHECK(llama_device_rows_free(narrow));

    printf("%lld rows of %lld on %s: encode %.1f ms to the host, %.1f ms to the device (median of %d)\n", (long long) n, (long long) width,
            ggml_backend_dev_name(dev), median(by_host), median(by_device), rounds);
    CHECK(llama_device_rows_free(rows));
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(image);
    mtmd_free(ctx);
    llama_model_free(model);
    printf("mtmd rows: ok\n");
    return 0;
}
