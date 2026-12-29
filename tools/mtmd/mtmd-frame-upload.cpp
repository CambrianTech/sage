// Continuum: a camera frame reaches the projector on every backend, by the upload each one already has (mtmd.h).
#include "mtmd.h"

#include "ggml.h"
#include "ggml-backend.h"

bool mtmd_frame_upload(const mtmd_frame_target * target, const void * fitted, size_t bytes) {
    if (!target || !target->backend || !target->input || !fitted) {
        return false;
    }
    ggml_tensor * input = target->input;
    if (!input->data || input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) || bytes != ggml_nbytes(input)) {
        return false;
    }
    ggml_backend_tensor_set_async(target->backend, input, fitted, 0, bytes);
    return true;
}
