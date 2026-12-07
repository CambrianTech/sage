// Continuum fork: see llama-reserve.h.
#include "llama-reserve.h"

#include "ggml-alloc.h"
#include "ggml-backend-reserve.h"
#include "ggml.h"

#include <algorithm>

namespace llama_reserve {

namespace {

// the reserve interface of the backend `buft` belongs to, or nullptr
const ggml_backend_reserve_i * interface_of(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    return static_cast<const ggml_backend_reserve_i *>(ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_RESERVE_PROC));
}

const ggml_backend_reserve_i * interface_of(ggml_backend_buffer_t buffer) {
    return buffer == nullptr ? nullptr : interface_of(ggml_backend_buffer_get_type(buffer));
}

// where `t`'s bytes start in its buffer
size_t offset_of(const ggml_tensor * t) {
    return static_cast<size_t>(static_cast<const char *>(t->data) - static_cast<const char *>(ggml_backend_buffer_get_base(t->buffer)));
}

} // namespace

ggml_backend_buffer_t alloc(ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    const ggml_backend_reserve_i * iface = interface_of(buft);
    if (iface == nullptr) {
        return nullptr;
    }
    const size_t size = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
    if (size == 0) {
        return nullptr;
    }
    ggml_backend_buffer_t buffer = iface->reserve(buft, size);
    if (buffer == nullptr) {
        return nullptr;
    }
    ggml_tallocr talloc = ggml_tallocr_new(buffer);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data != nullptr || t->view_src != nullptr) {
            continue;
        }
        if (ggml_tallocr_alloc(&talloc, t) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
    }
    // views over them take their memory, as a whole allocation's do
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data == nullptr && t->view_src != nullptr && t->view_src->buffer == buffer) {
            if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                ggml_backend_buffer_free(buffer);
                return nullptr;
            }
        }
    }
    return buffer;
}

bool reserved(ggml_backend_buffer_t buffer) {
    const ggml_backend_reserve_i * iface = interface_of(buffer);
    return iface != nullptr && iface->committed(buffer) < ggml_backend_buffer_get_size(buffer);
}

bool commit_rows(const ggml_tensor * t, int64_t rows) {
    if (t == nullptr || t->buffer == nullptr || t->data == nullptr) {
        return true;
    }
    const ggml_backend_reserve_i * iface = interface_of(t->buffer);
    if (iface == nullptr) {
        return true;
    }
    rows = std::clamp<int64_t>(rows, 0, t->ne[1]);
    const size_t at = offset_of(t);
    for (int64_t s = 0; s < t->ne[2]; ++s) {
        if (!iface->commit(t->buffer, at + size_t(s) * t->nb[2], size_t(rows) * t->nb[1])) {
            return false;
        }
    }
    return true;
}

size_t release_rows(const ggml_tensor * t, int64_t keep) {
    if (t == nullptr || t->buffer == nullptr || t->data == nullptr) {
        return 0;
    }
    const ggml_backend_reserve_i * iface = interface_of(t->buffer);
    if (iface == nullptr) {
        return 0;
    }
    keep = std::clamp<int64_t>(keep, 0, t->ne[1]);
    const size_t at = offset_of(t);
    size_t released = 0;
    for (int64_t s = 0; s < t->ne[2]; ++s) {
        const size_t from = at + size_t(s) * t->nb[2] + size_t(keep) * t->nb[1];
        released += iface->decommit(t->buffer, from, size_t(t->ne[1] - keep) * t->nb[1]);
    }
    return released;
}

size_t held(ggml_backend_buffer_t buffer) {
    const ggml_backend_reserve_i * iface = interface_of(buffer);
    return iface == nullptr ? ggml_backend_buffer_get_size(buffer) : iface->committed(buffer);
}

} // namespace llama_reserve
