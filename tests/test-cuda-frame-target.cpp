// A borrowed projector input is a bounded range on its backend's own stream.
// This test needs CUDA, but no model or camera.
#include "ggml-cuda.h"
#include "ggml-cuda-frame.h"
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct observation {
    int visits = 0;
    void * expected;
    bool accept;
};

static bool write_input(const ggml_cuda_frame_target * target, void * user) {
    auto & seen = *static_cast<observation *>(user);
    ++seen.visits;
    int device = -1;
    REQUIRE(cudaGetDevice(&device) == cudaSuccess && device == target->device);
    REQUIRE(target->width == 31 && target->height == 17 && target->data == seen.expected);
    if (!seen.accept) {
        return false;
    }
    const auto stream = static_cast<cudaStream_t>(target->stream);
    REQUIRE(stream != nullptr);
    return cudaMemsetAsync(target->data, 0x31, target->width * target->height * 3 * sizeof(float), stream) == cudaSuccess;
}

int main() {
    auto backend = ggml_backend_cuda_init(0);
    REQUIRE(backend);
    auto * ctx = ggml_init({2 * ggml_tensor_overhead() + 4096, nullptr, true});
    REQUIRE(ctx);
    auto * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 31, 17, 3, 1);
    const size_t bytes = ggml_nbytes(input);
    const size_t guard = ggml_backend_get_alignment(backend);
    auto buffer = ggml_backend_alloc_buffer(backend, ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(backend), input) + guard * 2);
    REQUIRE(buffer);
    auto * base = static_cast<unsigned char *>(ggml_backend_buffer_get_base(buffer));
    REQUIRE(ggml_backend_tensor_alloc(buffer, input, base + guard) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_clear(buffer, 0x5a);
    observation seen{0, input->data, false};
    auto write = [&]() { return ggml_backend_cuda_write_frame(backend, input, write_input, &seen); };
    REQUIRE(!write()); // a tensor with no input flag
    ggml_set_input(input);
    REQUIRE(!ggml_backend_cuda_write_frame(nullptr, input, write_input, &seen));
    REQUIRE(!ggml_backend_cuda_write_frame(backend, nullptr, write_input, &seen));
    REQUIRE(!ggml_backend_cuda_write_frame(backend, input, nullptr, &seen));
    auto valid = *input;
    input->ne[2] = 1;
    REQUIRE(!write());
    *input = valid;
    input->nb[1] += 4;
    REQUIRE(!write());
    *input = valid;
    input->type = GGML_TYPE_F16;
    REQUIRE(!write());
    *input = valid;
    input->data = base + ggml_backend_buffer_get_size(buffer) - 4;
    REQUIRE(!write());
    *input = valid;
    REQUIRE(seen.visits == 0);
    REQUIRE(!write() && seen.visits == 1);
    seen.accept = true;
    REQUIRE(write() && seen.visits == 2);
    std::vector<unsigned char> got(bytes);
    ggml_backend_tensor_get_async(backend, input, got.data(), 0, bytes);
    ggml_backend_synchronize(backend);
    for (unsigned char c : got) { REQUIRE(c == 0x31); }
    std::vector<unsigned char> border(guard);
    for (auto * ptr : {base, base + guard + bytes}) {
        REQUIRE(cudaMemcpy(border.data(), ptr, guard, cudaMemcpyDeviceToHost) == cudaSuccess);
        for (unsigned char c : border) { REQUIRE(c == 0x5a); }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    puts("CUDA frame target: refusals, range guards, write and ordered backend read passed");
}
