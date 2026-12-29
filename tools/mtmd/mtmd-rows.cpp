// Continuum: a projector's graph ends in device rows (mtmd-rows.h).
#include "mtmd-rows.h"

bool mtmd_rows_tail::append(ggml_cgraph * gf, const mtmd_rows_sink & sink, ggml_backend_t backend) {
    ggml_tensor * out  = ggml_graph_node(gf, -1);
    ggml_tensor * rows = llama_device_rows_tensor(sink.rows);
    if (out->ne[0] != rows->ne[0] || ggml_nrows(out) != sink.n || sink.at < 0 || sink.n > rows->ne[1] - sink.at) {
        return false;
    }
    ctx.reset(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, /*no_alloc=*/ true }));
    if (!ctx) {
        return false;
    }
    // the output's own shape over the sink's memory: one device copy, whatever its batch dimensions
    const size_t row = rows->nb[1];
    ggml_tensor * at = ggml_view_4d(ctx.get(), rows, out->ne[0], out->ne[1], out->ne[2], out->ne[3],
            row, row * out->ne[1], row * out->ne[1] * out->ne[2], row * sink.at);
    if (ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(rows->buffer))) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx.get(), out, at));
        return true;
    }
    if (!ggml_is_contiguous(out) || ggml_backend_view_init(at) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_set_output(out); // its memory is not given to another node before `deliver`
    from = out;
    into = at;
    return true;
}

void mtmd_rows_tail::deliver() {
    if (from) {
        ggml_backend_tensor_copy(from, into);
    }
}
