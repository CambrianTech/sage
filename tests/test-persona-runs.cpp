// Exact disjoint KV transfers through the same stream views used by the cache.
// The host fills and verifies the fixture. Only copy_run moves lesson rows.
#include "llama-persona-rows.h"
#include "ggml-alloc.h"

#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed %d: %s\n", __LINE__, #x); return false; } } while (0)

static bool exercise(ggml_backend_dev_t device) {
    std::vector<ggml_backend_ptr> queues;
    queues.emplace_back(ggml_backend_dev_init(device, nullptr));
    CHECK(queues.front());
    llama_persona_copier copier;
    copier.build(queues);
    for (auto type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        constexpr int rows = 1024;
        ggml_context_ptr ctx(ggml_init({ 65536, nullptr, true }));
        CHECK(ctx);
        auto * pool = ggml_new_tensor_3d(ctx.get(), type, 256, rows, 2);
        auto * from = ggml_view_2d(ctx.get(), pool, 256, rows, pool->nb[1], 0);
        auto * to   = ggml_view_2d(ctx.get(), pool, 256, rows, pool->nb[1], pool->nb[2]);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), queues.front().get()));
        CHECK(buf);
        std::vector<unsigned char> bytes(ggml_nbytes(pool), 0xbd);
        const size_t half = bytes.size() / 2;
        for (size_t i = 0; i < half; ++i) {
            bytes[i] = (unsigned char) ((i * 13 + i / 251) % 251);
        }
        ggml_backend_tensor_set(pool, bytes.data(), 0, bytes.size());
        llama_persona_pending pending;
        CHECK(!copier.copy_run(from, from, 0, 1, rows - 1, pending));
        CHECK(!copier.copy_run(from, to, rows, 0, 1, pending));
        CHECK(!copier.copy_run(from, to, 1, 0, SIZE_MAX, pending));
        CHECK(!copier.copy_run(from, to, 0, 0, 0, pending));
        CHECK(pending.copies() == 0);
        pending.begin(1, false);
        CHECK(copier.copy_run(from, to, 0, 0, 7, pending));
        CHECK(copier.copy_run(from, to, 197, 173, 97, pending));
        CHECK(copier.copy_run(from, to, rows - 9, rows - 9, 9, pending));
        CHECK(!copier.copy_run(from, to, 0, rows - 1, 2, pending));
        pending.seal();
        pending.settle();
        std::vector<unsigned char> after(bytes.size());
        ggml_backend_tensor_get(pool, after.data(), 0, after.size());
        for (size_t i = 0; i < half; ++i) {
            const size_t r = i / pool->nb[1];
            const bool shifted = r >= 173 && r < 270;
            const bool copied = r < 7 || shifted || r >= rows - 9;
            CHECK(after[i] == bytes[i]);
            CHECK(after[i + half] == (copied ? bytes[i + (shifted ? 24 * pool->nb[1] : 0)] : 0xbd));
        }
        std::printf("%s %s: 3 runs, 113 rows, %zu queued copies\n", ggml_backend_dev_name(device),
                    ggml_type_name(type), (size_t) pending.copies());
    }
    return true;
}

int main(int argc, char ** argv) {
    const bool require_gpu = argc == 2 && std::strcmp(argv[1], "--require-gpu") == 0;
    if (argc != 1 && !require_gpu) {
        std::fprintf(stderr, "usage: test-persona-runs [--require-gpu]\n");
        return 1;
    }
    ggml_backend_load_all();
    size_t cpus = 0, gpus = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        // The Metal registry is MTL. Select by device type so integrated GPUs
        // run the same proof as discrete GPUs, regardless of backend name.
        const auto type = ggml_backend_dev_type(dev);
        const bool gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        if (!gpu && type != GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        if (!exercise(dev)) {
            return 1;
        }
        if (gpu) {
            ++gpus;
        } else {
            ++cpus;
        }
    }
    std::printf("devices exercised: %zu CPU, %zu GPU\n", cpus, gpus);
    if (require_gpu && !gpus) {
        std::fprintf(stderr, "GPU proof requested but no GPU ran\n");
        return 1;
    }
    return cpus || gpus ? 0 : 1;
}
