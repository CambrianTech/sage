// Continuum: an image encoded into device rows (mtmd_encode_rows) is the image the host path returns, bit for bit.
//
//     test-mtmd-rows <text GGUF> <its projector> <image> [rounds] [cpu]
//
// The text model is opened for its vocabulary and width alone: none of its weights are allocated or read. What this catches: rows
// written at the wrong place or by a graph that differs from the host path's, a neighbour overwritten, and an answer
// other than the typed one for rows that cannot hold the image. It prints what each path costs.
//
// And a camera frame: on every device that holds the projector (`cpu` holds it there), into rows on every device, the
// frame uploaded as fitted floats gives the rows of the same picture sent as an image. What this catches: a backend, or
// a pair of devices, on which a frame is refused, lands late or lands wrong.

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

namespace {
// One flat colour: any resize of it is itself, so what a camera's fit must hand over is known exactly.
constexpr unsigned char COLOUR[3] = { 200, 90, 30 };

struct camera {
    std::vector<float> fitted;
    int  landings = 0;
    bool landed   = false;
};

bool upload(void * user, const mtmd_frame_target * target) {
    auto & from = *static_cast<camera *>(user);
    const int64_t pixels = target->input->ne[0] * target->input->ne[1];
    from.fitted.resize(pixels * 3);
    for (int c = 0; c < 3; ++c) {
        std::fill_n(from.fitted.begin() + c * pixels, pixels, (COLOUR[c] / 255.0f - target->mean[c]) / target->stddev[c]);
    }
    const size_t bytes = from.fitted.size() * sizeof(float);
    CHECK(!mtmd_frame_upload(target, from.fitted.data(), bytes - sizeof(float))); // a caller's wrong size, writing nothing
    return mtmd_frame_upload(target, from.fitted.data(), bytes);
}

bool write_frame(void * user, mtmd_frame_permit * permit) {
    const bool queued = mtmd_frame_submit(permit, upload, user);
    mtmd_frame_release(permit);
    return queued;
}

void frame_landed(void * user, bool success) {
    auto & from = *static_cast<camera *>(user);
    ++from.landings;
    from.landed = success;
}

// The image chunk of a bitmap alone in its prompt; `chunks` owns it.
const mtmd_input_chunk * chunk_of(mtmd_context * ctx, const mtmd_bitmap * image, mtmd_input_chunks * chunks) {
    const std::string prompt = mtmd_default_marker();
    const mtmd_input_text input { prompt.c_str(), prompt.size(), false, true };
    CHECK(mtmd_tokenize(ctx, chunks, &input, &image, 1) == 0);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return mtmd_input_chunks_get(chunks, i);
        }
    }
    return nullptr;
}

void a_frame_is_the_same_picture_on_every_device(mtmd_context * ctx, int64_t width) {
    const uint32_t nx = 320, ny = 240;
    std::vector<unsigned char> pixels(nx * ny * 3);
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = COLOUR[i % 3];
    }
    mtmd_bitmap * picture = mtmd_bitmap_init(nx, ny, pixels.data());
    mtmd_bitmap * shape   = mtmd_bitmap_init(nx, ny, nullptr); // what a camera's surface is to the tokenizer
    mtmd_input_chunks * seen = mtmd_input_chunks_init();
    mtmd_input_chunks * live = mtmd_input_chunks_init();
    const mtmd_input_chunk * image = chunk_of(ctx, picture, seen);
    const mtmd_input_chunk * frame = chunk_of(ctx, shape, live);
    CHECK(image != nullptr && frame != nullptr);
    const int64_t n = (int64_t) mtmd_input_chunk_get_n_tokens(image);
    CHECK((int64_t) mtmd_input_chunk_get_n_tokens(frame) == n);
    CHECK(mtmd_encode_chunk(ctx, image) == 0);
    const float * out = mtmd_get_output_embd(ctx);
    const std::vector<float> expected(out, out + n * width);

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto kind = ggml_backend_dev_type(dev);
        if (kind != GGML_BACKEND_DEVICE_TYPE_CPU && kind != GGML_BACKEND_DEVICE_TYPE_GPU && kind != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue; // an accelerator has no memory of its own for rows
        }
        llama_device_rows * rows = llama_device_rows_init({ dev, width, n + 2 });
        CHECK(rows != nullptr);
        ggml_tensor * tensor = llama_device_rows_tensor(rows);
        std::vector<float> got((n + 2) * width, 7.0f);
        ggml_backend_tensor_set(tensor, got.data(), 0, ggml_nbytes(tensor));
        camera from;
        const mtmd_frame look { write_frame, frame_landed, &from };
        const auto began = std::chrono::steady_clock::now();
        CHECK(mtmd_encode_rows(ctx, frame, &look, rows, 1) == MTMD_ROWS_WRITTEN);
        const double took = ms_since(began);
        CHECK(from.landings == 1 && from.landed);
        ggml_backend_tensor_get(tensor, got.data(), 0, ggml_nbytes(tensor));
        CHECK(std::memcmp(got.data() + width, expected.data(), expected.size() * sizeof(float)) == 0);
        CHECK(std::all_of(got.begin(), got.begin() + width, [](float x) { return x == 7.0f; }));
        CHECK(std::all_of(got.end() - width, got.end(), [](float x) { return x == 7.0f; }));
        printf("a frame, projector on %s, %lld rows on %s: %.1f ms, the picture bit for bit\n",
                ggml_backend_name(mtmd_frame_backend(ctx)), (long long) n, ggml_backend_dev_name(dev), took);
        CHECK(llama_device_rows_free(rows));
    }
    mtmd_input_chunks_free(seen);
    mtmd_input_chunks_free(live);
    mtmd_bitmap_free(picture);
    mtmd_bitmap_free(shape);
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
    params.use_gpu = argc <= 5 || std::strcmp(argv[5], "cpu") != 0;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, params);
    CHECK(ctx != nullptr);
    // Without the warmup the encoder takes what its pictures need, and grows for a larger one; the bits are the same.
    params.warmup = false;
    mtmd_context * lean = mtmd_init_from_file(argv[2], model, params);
    CHECK(lean != nullptr);
    CHECK(mtmd_image_compute_bytes(lean) == 0);
    a_frame_is_the_same_picture_on_every_device(lean, llama_model_n_embd_inp(model));
    const size_t small = mtmd_image_compute_bytes(lean);
    CHECK(small > 0 && small < mtmd_image_compute_bytes(ctx));
    printf("the encoder's compute memory: %.1f MiB warmed up for its largest input, %.1f MiB for a 320 x 240 picture\n",
            mtmd_image_compute_bytes(ctx) / 1048576.0, small / 1048576.0);
    mtmd_free(lean);
    a_frame_is_the_same_picture_on_every_device(ctx, llama_model_n_embd_inp(model));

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
