// A borrowed projector input is a bounded range on its backend's own queue.
// This test needs Metal, but no model or camera. Its CUDA twin is test-cuda-frame-target.cpp.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "ggml-metal-frame.h"
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

enum class answer { refuse, uncommitted, elsewhere, write };

struct observation {
    int visits = 0;
    answer give = answer::refuse;
    id<MTLCommandQueue> other = nil;
    id<MTLCommandBuffer> returned = nil; // this test's own reference, as a writer keeps one until its frame has landed

    void keep(id<MTLCommandBuffer> work) {
        [returned release];
        returned = [work retain];
    }
};

// Fills the lent range with 0x31 bytes in one blit on the queue it is told to use.
static id<MTLCommandBuffer> fill(const ggml_metal_frame_target * target, id<MTLCommandQueue> queue) {
    id<MTLBuffer> lent = (id<MTLBuffer>) target->buffer;
    id<MTLCommandBuffer> work = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [work blitCommandEncoder];
    [blit fillBuffer:lent range:NSMakeRange(target->offset, size_t(target->width) * target->height * 3 * sizeof(float)) value:0x31];
    [blit endEncoding];
    return work;
}

static void * write_input(const ggml_metal_frame_target * target, void * user) {
    auto & seen = *static_cast<observation *>(user);
    ++seen.visits;
    REQUIRE(target->width == 31 && target->height == 17 && target->buffer != nullptr && target->queue != nullptr);
    REQUIRE(target->offset % sizeof(float) == 0);
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>) target->queue;
    switch (seen.give) {
        case answer::refuse:
            return nullptr;
        case answer::uncommitted:
            seen.keep(fill(target, queue));
            return (void *) seen.returned;
        case answer::elsewhere:
            seen.keep(fill(target, seen.other));
            [seen.returned commit];
            return (void *) seen.returned;
        case answer::write:
            seen.keep(fill(target, queue));
            [seen.returned commit];
            return (void *) seen.returned;
    }
    return nullptr;
}

int main() {
    @autoreleasepool {
        auto backend = ggml_backend_metal_init();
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
        observation seen;
        auto write = [&]() { return ggml_backend_metal_write_frame(backend, input, write_input, &seen); };
        REQUIRE(!write()); // a tensor with no input flag
        ggml_set_input(input);
        REQUIRE(!ggml_backend_metal_write_frame(nullptr, input, write_input, &seen));
        REQUIRE(!ggml_backend_metal_write_frame(backend, nullptr, write_input, &seen));
        REQUIRE(!ggml_backend_metal_write_frame(backend, input, nullptr, &seen));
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

        // a writer's refusal, a buffer it never committed and one it committed on another queue are all refused,
        // and none of them leaves the backend waiting on, or failed by, work it did not take
        REQUIRE(!write() && seen.visits == 1);
        seen.give = answer::uncommitted;
        REQUIRE(!write() && seen.visits == 2);
        seen.give = answer::elsewhere;
        seen.other = [MTLCreateSystemDefaultDevice() newCommandQueue];
        REQUIRE(seen.other != nil);
        REQUIRE(!write() && seen.visits == 3);
        REQUIRE([seen.returned status] == MTLCommandBufferStatusCompleted); // waited out before the refusal returned
        ggml_backend_synchronize(backend);
        ggml_backend_buffer_clear(buffer, 0x5a); // the stray write did land in the range: put the fixture back

        seen.give = answer::write;
        REQUIRE(write() && seen.visits == 4);
        // the frame is the backend's own work now: its synchronize alone waits for it and finds no error
        ggml_backend_synchronize(backend);
        REQUIRE([seen.returned status] == MTLCommandBufferStatusCompleted);
        // and what the backend runs next reads every byte written
        std::vector<unsigned char> got(bytes);
        ggml_backend_tensor_get_async(backend, input, got.data(), 0, bytes);
        ggml_backend_synchronize(backend);
        for (unsigned char c : got) { REQUIRE(c == 0x31); }
        // and nothing outside the lent range was touched
        std::vector<unsigned char> whole(ggml_backend_buffer_get_size(buffer));
        auto probe = *input;
        probe.data = base;
        probe.ne[0] = int64_t(whole.size() / sizeof(float));
        probe.ne[1] = probe.ne[2] = probe.ne[3] = 1;
        probe.nb[1] = probe.nb[2] = probe.nb[3] = probe.nb[0] * size_t(probe.ne[0]);
        ggml_backend_tensor_get(&probe, whole.data(), 0, size_t(probe.ne[0]) * sizeof(float));
        for (size_t i = 0; i < guard; ++i) { REQUIRE(whole[i] == 0x5a); }
        for (size_t i = guard + bytes; i < size_t(probe.ne[0]) * sizeof(float); ++i) { REQUIRE(whole[i] == 0x5a); }

        [seen.returned release];
        [seen.other release];
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
        puts("Metal frame target: refusals, range guards, write and ordered backend read passed");
    }
}
