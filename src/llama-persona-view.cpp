// Continuum fork (UNIFIED-PAGING.md, slices 2 and 2c): see llama-persona-view.h. Kept in its own file so upstream's
// caches merge without touching it.
#include "llama-persona-view.h"

#include "ggml-cpu.h"

#include <algorithm>

namespace llama_persona_view {

namespace {

struct placement {
    ggml_backend_dev_t dev        = nullptr;
    bool               one_device = true;
    bool               valid      = true;
    size_t             bytes      = 0;
    size_t             largest    = 0;
};

// the device a buffer type lives on; host memory whose buffer type names none (upstream's CPU and CPU_Mapped buffer
// types, ggml-backend.cpp "FIXME") is the CPU device's
ggml_backend_dev_t device_of(ggml_backend_buffer_type_t buft) {
    const ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev == nullptr && ggml_backend_buft_is_host(buft) ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : dev;
}

// `each(index, offset)` for every present tensor of `own`, in order; the bytes and device of the whole run
template <typename Each>
placement lay_out(const std::vector<ggml_tensor *> & own, Each && each, std::optional<plane_pitch> pitch = std::nullopt) {
    placement out;
    for (size_t i = 0; i < own.size(); ++i) {
        const ggml_tensor * t = own[i];
        if (t == nullptr) {
            continue;
        }
        const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        const ggml_backend_dev_t dev = device_of(buft);
        out.one_device = out.one_device && (out.dev == nullptr || out.dev == dev);
        out.dev = dev;
        const size_t align = ggml_backend_buft_get_alignment(buft);
        if (align == 0 || out.bytes > SIZE_MAX - (align - 1)) {
            out.valid = false;
            return out;
        }
        const size_t offset = GGML_PAD(out.bytes, align);
        const size_t logical = ggml_nbytes(t);
        size_t span = logical;
        if (pitch) {
            if (!ggml_is_contiguous(t) || !ggml_is_matrix(t) || t->nb[1] == 0 ||
                pitch->rows == 0 || (pitch->role == plane_pitch::use::writable && pitch->rows < t->ne[1]) || pitch->rows > SIZE_MAX / t->nb[1]) {
                out.valid = false;
                return out;
            }
            span = pitch->rows * t->nb[1];
        }
        if (span > SIZE_MAX - offset) {
            out.valid = false;
            return out;
        }
        each(i, offset);
        out.bytes = offset + span;
        out.largest = std::max(out.largest, logical);
    }
    return out;
}

void no_placement(size_t, size_t) {}

// a context holding metadata for `n` tensors
ggml_context * metadata_for(size_t n) {
    ggml_init_params params = { /*.mem_size =*/ std::max<size_t>(n, 1) * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    return ggml_init(params);
}

} // namespace

size_t bytes(const std::vector<ggml_tensor *> & own, std::optional<plane_pitch> pitch) {
    const placement p = lay_out(own, no_placement, pitch);
    return p.valid && p.one_device && p.dev != nullptr ? p.bytes : 0;
}

bool wraps_host_memory(ggml_backend_buffer_type_t buft) {
    const ggml_backend_dev_t dev = device_of(buft);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.caps.buffer_from_host_ptr;
}

bool viewable(const std::vector<ggml_tensor *> & own) {
    const placement probe = lay_out(own, no_placement);
    if (!probe.valid || !probe.one_device) {
        return false;
    }
    const auto first = std::find_if(own.begin(), own.end(), [](const ggml_tensor * t) { return t != nullptr; });
    return first != own.end() && wraps_host_memory(ggml_backend_buffer_get_type((*first)->buffer));
}

llama_persona_move attach(const std::vector<ggml_tensor *> & own, void * base, size_t n, viewing how, tensors & out, std::optional<plane_pitch> pitch) {
    if (base == nullptr) {
        return llama_persona_move::unsupported;
    }
    // A saved source may describe fewer rows than the live tensor. Never expose it as a writable view.
    if ((pitch && pitch->role == plane_pitch::use::source_only) != (how == viewing::archive)) {
        return llama_persona_move::layout_mismatch;
    }
    const placement probe = lay_out(own, no_placement, pitch);
    if (!probe.valid || (pitch && n > after(probe.bytes))) {
        return llama_persona_move::layout_mismatch;
    }
    if (!probe.one_device || probe.dev == nullptr) {
        return llama_persona_move::unsupported;
    }
    const bool device_views = how != viewing::archive && how != viewing::copied && viewable(own);
    if (n < probe.bytes) {
        return llama_persona_move::layout_mismatch;
    }
    tensors fresh;
    ggml_context * ctx = metadata_for(own.size());
    if (ctx == nullptr) {
        return llama_persona_move::out_of_memory;
    }
    fresh.ctxs.emplace_back(ctx);
    if (how == viewing::archive) {
        // Metadata only. No writable backend buffer or device alias is created.
        fresh.t.resize(own.size());
        lay_out(own, [&](size_t i, size_t offset) {
            const auto * t = own[i];
            fresh.t[i] = ggml_new_tensor_2d(ctx, t->type, t->ne[0], pitch->rows);
            fresh.t[i]->data = static_cast<char *>(base) + offset;
        }, pitch);
        out = std::move(fresh);
        return llama_persona_move::done;
    }
    for (const ggml_tensor * t : own) {
        fresh.t.push_back(t ? ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne) : nullptr);
    }
    // the one difference by device: who reads the bytes where they lie
    ggml_backend_buffer_t buf = device_views && how == viewing::whole ? ggml_backend_dev_buffer_from_host_ptr(probe.dev, base, n, probe.largest)
                                                                      : ggml_backend_cpu_buffer_from_ptr(base, n);
    if (buf == nullptr) {
        return llama_persona_move::out_of_memory;
    }
    fresh.bufs.emplace_back(buf);
    char * at = static_cast<char *>(base);
    bool placed = true;
    lay_out(own, [&](size_t i, size_t offset) {
        placed = placed && ggml_backend_tensor_alloc(buf, fresh.t[i], at + offset) == GGML_STATUS_SUCCESS;
    }, pitch);
    if (!placed) {
        return llama_persona_move::layout_mismatch;
    }
    fresh.device_views = device_views;
    fresh.by_page = device_views && how == viewing::by_page;
    fresh.dev = device_views ? probe.dev : nullptr; // the device that reads her: her whole storage's buffer, or her pages'
    out = std::move(fresh);
    return llama_persona_move::done;
}

void point(const std::vector<ggml_tensor *> & own, const std::vector<ggml_tensor *> * to, std::vector<memory> & saved) {
    if (saved.empty()) {
        for (const ggml_tensor * t : own) {
            saved.push_back(t ? memory { t->data, t->buffer, t->extra } : memory {});
        }
    }
    for (size_t i = 0; i < own.size(); ++i) {
        ggml_tensor * t = own[i];
        if (t == nullptr) {
            continue;
        }
        const memory m = to ? memory { (*to)[i]->data, (*to)[i]->buffer, (*to)[i]->extra } : saved[i];
        t->data   = m.data;
        t->buffer = m.buffer;
        t->extra  = m.extra;
    }
}

size_t after(size_t bytes) {
    constexpr size_t PAGE = 64 * 1024;
    return GGML_PAD(bytes, PAGE);
}

} // namespace llama_persona_view
