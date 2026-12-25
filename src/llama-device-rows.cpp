// Continuum: embedding rows on the device (llama-device-rows.h).
#include "llama-device-rows.h"

#include "llama-batch.h"
#include "llama-context.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <cinttypes>
#include <exception>
#include <limits>

llama_device_rows_reads::~llama_device_rows_reads() {
    for (auto & [rows, gen] : last) {
        rows->readers.fetch_sub(1, std::memory_order_release);
    }
}

void llama_device_rows_reads::begin(llama_device_rows * rows) {
    current = rows;
    // in flight until end() says which work was the last: a decode that throws between the two never reads as landed
    if (last.insert_or_assign(rows, std::numeric_limits<uint64_t>::max()).second) {
        rows->readers.fetch_add(1, std::memory_order_relaxed);
    }
}

void llama_device_rows_reads::end(uint64_t newest) {
    if (current != nullptr) {
        last[current] = newest;
        current = nullptr;
    }
}

bool llama_device_rows_reads::release(llama_device_rows * rows, uint64_t landed) {
    const auto it = last.find(rows);
    if (it == last.end()) {
        return true; // no step here ever read them, or they were released already
    }
    if (it->second > landed) {
        return false;
    }
    last.erase(it);
    rows->readers.fetch_sub(1, std::memory_order_release);
    return true;
}

// Whether every row this batch names is one its device rows hold, at this context's width, where a backend of this
// context can read them. Said in full before anything is computed.
bool llama_context::device_rows_readable(const llama_batch_ext & batch) const {
    const ggml_tensor * rows = batch.device_rows->tensor;
    if (rows->ne[0] != model.hparams.n_embd_inp()) {
        LLAMA_LOG_ERROR("%s: device rows are %" PRId64 " wide, this context reads %u\n", __func__, rows->ne[0], model.hparams.n_embd_inp());
        return false;
    }
    for (const auto & token : batch.tokens) {
        if (token.embd_row >= rows->ne[1]) {
            LLAMA_LOG_ERROR("%s: row %d is past the %" PRId64 " device rows\n", __func__, token.embd_row, rows->ne[1]);
            return false;
        }
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(rows->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }
    LLAMA_LOG_ERROR("%s: no backend of this context reads %s\n", __func__, ggml_backend_buft_name(buft));
    return false;
}

bool llama_context::device_rows_release(llama_device_rows * rows) {
    return rows_read.release(rows, fences.landed());
}

// The input rows of a step on device rows: its row numbers go up, the rows themselves stay where they are.
ggml_tensor * llm_graph_context::build_inp_device_rows(llm_graph_input_embd & inp) const {
    GGML_ASSERT(layer_inp_src != nullptr && layer_inp_src->ne[0] == hparams.n_embd_inp());
    inp.embd_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    cb(inp.embd_rows, "inp_device_rows", -1);
    ggml_set_input(inp.embd_rows);
    return ggml_get_rows(ctx0, layer_inp_src, inp.embd_rows);
}

// the public seam

// A shape's tensor, described and not allocated. Null: no device, or a size no buffer can have.
static ggml_context_ptr device_rows_describe(const llama_device_rows_shape & shape, ggml_tensor *& tensor) {
    const int64_t width = (int64_t) sizeof(float);
    if (shape.dev == nullptr || shape.n_embd <= 0 || shape.n_rows <= 0 || shape.n_rows > std::numeric_limits<int32_t>::max() ||
        shape.n_embd > std::numeric_limits<int64_t>::max() / width / shape.n_rows) {
        return nullptr;
    }
    ggml_context_ptr ctx { ggml_init({ ggml_tensor_overhead(), nullptr, /*no_alloc=*/ true }) };
    if (ctx) {
        tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, shape.n_embd, shape.n_rows);
        ggml_set_name(tensor, "device_rows");
    }
    return ctx;
}

llama_device_rows_shape llama_device_rows_shape_for(const llama_context * ctx, int64_t n_rows) {
    const auto & model = ctx->get_model();
    return { model.dev_layer(0), (int64_t) model.hparams.n_embd_inp(), n_rows };
}

size_t llama_device_rows_bytes(llama_device_rows_shape shape) {
    ggml_tensor * tensor = nullptr;
    const ggml_context_ptr ctx = device_rows_describe(shape, tensor);
    return ctx ? ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), ggml_backend_dev_buffer_type(shape.dev)) : 0;
}

llama_device_rows * llama_device_rows_init(llama_device_rows_shape shape) {
    static std::atomic<uint64_t> last_id { 0 };
    try { // a device's allocator may throw, and nothing thrown crosses this seam: a refusal is null
        ggml_tensor * tensor = nullptr;
        ggml_context_ptr ctx = device_rows_describe(shape, tensor);
        if (!ctx) {
            return nullptr;
        }
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(shape.dev)) };
        if (!buf) {
            return nullptr;
        }
        return new llama_device_rows { last_id.fetch_add(1, std::memory_order_relaxed) + 1, std::move(ctx), std::move(buf), tensor, { 0 } };
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: device rows were not allocated: %s\n", __func__, err.what());
        return nullptr;
    }
}

bool llama_device_rows_free(llama_device_rows * rows) {
    if (rows != nullptr && rows->readers.load(std::memory_order_acquire) != 0) {
        return false;
    }
    delete rows;
    return true;
}

ggml_tensor * llama_device_rows_tensor(llama_device_rows * rows) {
    return rows->tensor;
}

bool llama_device_rows_release(llama_context * ctx, llama_device_rows * rows) {
    return ctx->device_rows_release(rows);
}

bool llama_batch_ext_set_device_rows(llama_batch_ext * batch, llama_device_rows * rows) {
    if (rows == nullptr || (batch->device_rows != nullptr && batch->device_rows != rows && !batch->tokens.empty())) {
        return false; // entries already added name rows of another buffer
    }
    batch->device_rows = rows;
    return true;
}
