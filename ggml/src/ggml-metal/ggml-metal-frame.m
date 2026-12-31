// Continuum fork: a camera frame is written into the projector's input on the device, by its caller's own
// kernels, in the order this backend runs its graphs (ggml-metal-frame.h). Nothing here touches pixels.

#import "ggml-metal-frame.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"
#import "ggml-metal.h"
#import "ggml-metal-context.h"
#import "ggml-metal-device.h"

#import <Metal/Metal.h>

#include <limits.h>
#include <stdint.h>

struct ggml_metal_frame_call {
    const struct ggml_tensor * input;
    struct ggml_metal_buffer_id range;
    ggml_metal_frame_writer writer;
    void * user;
};

// Runs on the context's own queue (ggml_metal_ordered): the writer's one committed buffer is what it returns.
static void * ggml_metal_frame_run(void * queue, void * opaque) {
    const struct ggml_metal_frame_call * call = (const struct ggml_metal_frame_call *) opaque;
    const struct ggml_metal_frame_target target = {
        (void *) call->range.metal, call->range.offs, queue,
        (uint32_t) call->input->ne[0], (uint32_t) call->input->ne[1],
    };
    return call->writer(&target, call->user);
}

bool ggml_backend_metal_write_frame(ggml_backend_t backend, struct ggml_tensor * input,
        ggml_metal_frame_writer writer, void * user) {
    if (!writer || !ggml_backend_is_metal(backend) || !input || !input->buffer || !input->data || input->view_src ||
        !(input->flags & GGML_TENSOR_FLAG_INPUT) || input->type != GGML_TYPE_F32 ||
        input->ne[0] <= 0 || input->ne[0] > INT_MAX || input->ne[1] <= 0 || input->ne[1] > INT_MAX ||
        input->ne[2] != 3 || input->ne[3] != 1 ||
        (size_t) input->ne[0] > SIZE_MAX / (3 * sizeof(float)) / (size_t) input->ne[1] ||
        !ggml_is_contiguous(input)) {
        return false;
    }
    if (!ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(input->buffer))) {
        return false;
    }
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(input->buffer);
    const uintptr_t data = (uintptr_t) input->data;
    const size_t size = ggml_backend_buffer_get_size(input->buffer);
    if (!base || data < base || data % _Alignof(float) != 0 || data - base > size ||
            ggml_nbytes(input) > size - (data - base)) {
        return false;
    }
    struct ggml_metal_frame_call call = {
        input, ggml_metal_buffer_get_id((ggml_metal_buffer_t) input->buffer->context, input), writer, user,
    };
    id<MTLBuffer> lent = (id<MTLBuffer>) call.range.metal;
    if (lent == nil || call.range.offs % _Alignof(float) != 0 || call.range.offs > [lent length] ||
            ggml_nbytes(input) > [lent length] - call.range.offs) {
        return false;
    }
    return ggml_metal_ordered((ggml_metal_t) backend->context, ggml_metal_frame_run, &call);
}
