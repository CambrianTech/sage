#include "llama-walk.h"

#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-hparams.h"
#include "llama-memory-recurrent.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstring>

llama_walk_plan llama_walk_plan::of(const std::vector<llama_token> & labels, uint32_t n_ctx, uint32_t n_batch,
        const std::vector<uint32_t> & edges) {
    GGML_ASSERT(n_batch > 0 && labels.size() >= n_ctx);
    llama_walk_plan plan;
    for (int64_t i = (int64_t) n_ctx - 1; i >= 0; --i) {
        if (labels[i] >= 0) {
            plan.last_label = i;
            break;
        }
    }
    for (uint32_t p = 0; (int64_t) p <= plan.last_label; ) {
        const bool labelled = labels[p] >= 0;
        uint32_t end = p;
        while ((int64_t) end <= plan.last_label && (labels[end] >= 0) == labelled) {
            ++end;
        }
        const size_t j0 = plan.chunks.size();
        for (uint32_t c0 = p, n = 0; c0 < end; c0 += n) {
            uint32_t to = std::min(c0 + n_batch, end);
            const auto edge = std::upper_bound(edges.begin(), edges.end(), c0);
            if (edge != edges.end() && *edge < to) {
                to = *edge;
            }
            n = to - c0;
            plan.chunks.push_back({ c0, n, labelled ? n : 0 });
            plan.n_labels += labelled ? n : 0;
        }
        if (labelled) {
            plan.runs.push_back({ j0, plan.chunks.size() });
        }
        p = end;
    }
    return plan;
}

uint32_t llama_walk_plan::grad_from(uint32_t c0, uint32_t horizon) {
    return horizon == 0 || c0 < horizon ? 0 : c0 - horizon;
}

void llama_walk_plan::mark_exact(uint32_t horizon) {
    for (llama_walk_chunk & c : chunks) {
        c.needed     = false;
        c.surrogate  = false;
        c.period_end = false;
    }
    for (const llama_walk_run & r : runs) {
        uint32_t reach = UINT32_MAX; // the lowest position a later chunk of the run reaches
        for (size_t j = r.j1; j-- > r.j0; ) {
            llama_walk_chunk & c = chunks[j];
            c.needed     = true;
            c.surrogate  = reach < c.c0 + c.n;
            c.grad_from  = std::max(begin(r), grad_from(c.c0, horizon));
            c.loss_scale = (float) c.n_labels / (float) n_labels;
            reach = std::min(reach, c.grad_from);
        }
    }
    GGML_ASSERT(!runs.empty());
    first = (int64_t) runs.back().j0;
    chunks[first].period_end = true;
}

uint32_t llama_walk_plan::longest_run() const {
    uint32_t n = 0;
    for (const llama_walk_run & r : runs) {
        n = std::max(n, end(r) - begin(r));
    }
    return n;
}

size_t llama_walk_plan::host_bytes(size_t stride, size_t kv_bytes, size_t state_bytes) const {
    size_t n_checkpoints = 0;
    for (const llama_walk_run & r : runs) {
        n_checkpoints = std::max(n_checkpoints, (r.j1 - r.j0 + stride - 1)/stride);
    }
    return kv_bytes + n_checkpoints*state_bytes;
}

size_t llama_walk_plan::stride_for(size_t budget, size_t kv_bytes, size_t state_bytes) const {
    size_t longest = 1;
    for (const llama_walk_run & r : runs) {
        longest = std::max(longest, r.j1 - r.j0);
    }
    size_t stride = 1;
    if (budget > 0) {
        while (stride < longest && host_bytes(stride, kv_bytes, state_bytes) > budget) {
            ++stride;
        }
    }
    return stride;
}

size_t llama_walk_acc::kv_bytes(const llama_hparams & hparams, uint32_t n_pos) {
    size_t bytes = 0;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.is_recr(il)) {
            bytes += (size_t) n_pos*(hparams.n_embd_k_gqa(il) + hparams.n_embd_v_gqa(il))*sizeof(float);
        }
    }
    return bytes;
}

// Checkpoint payload, F32 adjoints and their keys all follow the memory owner's
// layout. Qwen4's PLE convolution has a separate history alongside R and S.
template<class F>
static void gradient_rows(const llama_memory_recurrent * recr, F visit) {
    if (recr) {
        for (size_t slot = 0; slot < recr->persona_tensors().size(); ++slot) {
            if (const auto * row = recr->persona_gradient_source(slot)) { visit(row); }
        }
    }
}

size_t llama_walk_acc::state_bytes(const llama_memory_recurrent * recr) {
    // llama_context::state_seq_get_size: the format's mark and the sequence, then the memory's own
    return recr ? sizeof(uint32_t) + sizeof(llama_seq_id) + recr->state_cell_bytes() : 0;
}

size_t llama_walk_acc::acc_bytes(const llama_hparams & hparams, const llama_memory_recurrent * recr, uint32_t n_pos) {
    size_t bytes = kv_bytes(hparams, n_pos);
    gradient_rows(recr, [&](const ggml_tensor * row) { bytes += row->ne[0]*sizeof(float); });
    return bytes;
}

bool llama_walk_acc::resolve_states(const llm_graph_result & graph, std::string & why) {
    resolved.clear();
    for (const auto & ws : graph.t_walk_state) {
        const auto it = state.find(ws.cache);
        const auto * name = ws.cache ? ws.cache->name : "(null)";
        if (it == state.end()) {
            why = std::string("walk has no recurrent gradient for ") + name;
            return false;
        }
        const auto count = ggml_nelements(it->second);
        if ((ws.tap && ggml_nelements(ws.tap) != count) || (ws.gs && ggml_nelements(ws.gs) != count)) {
            why = std::string("walk recurrent gradient shape mismatch for ") + name;
            return false;
        }
        resolved.push_back(it->second);
    }
    return true;
}

void llama_walk_acc::shape(const llama_hparams & hparams, const llama_memory_recurrent * recr, uint32_t n_pos) {
    const uint32_t n_layer = hparams.n_layer();
    k.assign(n_layer, nullptr);
    v.assign(n_layer, nullptr);
    state.clear();
    state_ready = false;
    resolved.clear();
    const size_t slots = 2*n_layer + (recr ? recr->persona_tensors().size() : 0);
    ctx.reset(ggml_init({ slots*ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true }));
    gradient_rows(recr, [&](const ggml_tensor * row) {
        state.emplace(row, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, row->ne[0], 1));
    });
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (hparams.is_recr(il)) {
            continue;
        }
        k[il] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, hparams.n_embd_k_gqa(il), n_pos);
        v[il] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, hparams.n_embd_v_gqa(il), n_pos);
    }
}

bool llama_walk_acc::init(const llama_hparams & hparams, const llama_memory_recurrent * recr, uint32_t n_pos, llama_cparams & cparams) {
    shape(hparams, recr, n_pos);
    described = false;
    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    if (!buf) {
        return false;
    }
    ggml_backend_buffer_clear(buf.get(), 0);
    bind(cparams);
    return true;
}

bool llama_walk_acc::describe(const llama_hparams & hparams, const llama_memory_recurrent * recr, uint32_t n_pos, uint32_t run_base, llama_cparams & cparams) {
    shape(hparams, recr, n_pos);
    described = true;
    size_t largest = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        largest = std::max(largest, ggml_nbytes(t));
    }
    buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), largest));
    if (!buf) {
        return false;
    }
    void * at = ggml_backend_buffer_get_base(buf.get());
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (ggml_backend_tensor_alloc(buf.get(), t, at) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    base = run_base;
    bind(cparams);
    return true;
}

void llama_walk_acc::bind(llama_cparams & cparams) {
    bound = &cparams;
    cparams.walk_acc_k = k.data();
    cparams.walk_acc_v = v.data();
    cparams.walk_acc_base = base;
}

void llama_walk_acc::unbind() {
    if (bound != nullptr) {
        bound->walk_acc_k = nullptr;
        bound->walk_acc_v = nullptr;
        bound->walk_acc_base = 0;
        bound = nullptr;
    }
}

void llama_walk_acc::start_run(uint32_t run_base) {
    GGML_ASSERT(!described && "a described accumulator prices a walk: it never runs one");
    ggml_backend_buffer_clear(buf.get(), 0);
    state_ready = false;
    base = run_base;
    if (bound != nullptr) {
        bound->walk_acc_base = base;
    }
}

size_t llama_walk_acc::kept_bytes() const {
    return buf && !described ? ggml_backend_buffer_get_size(buf.get()) : 0;
}

bool llama_walk_acc::keep(void * dst, size_t size) const {
    if (size == 0 || size != kept_bytes()) {
        return false;
    }
    memcpy(dst, ggml_backend_buffer_get_base(buf.get()), size);
    return true;
}

bool llama_walk_acc::adopt(const void * src, size_t size, uint32_t run_base, bool ready) {
    if (size == 0 || size != kept_bytes() || run_base != base) {
        return false;
    }
    memcpy(ggml_backend_buffer_get_base(buf.get()), src, size);
    state_ready = ready;
    return true;
}

llama_walk_acc::~llama_walk_acc() {
    unbind();
}

void llama_walk_fill(llama_batch & batch, const std::vector<llama_token> & tokens, uint32_t c0, uint32_t n, llama_seq_id seq) {
    batch.n_tokens = n;
    for (uint32_t i = 0; i < n; ++i) {
        batch.token   [i]    = tokens[c0 + i];
        batch.pos     [i]    = c0 + i;
        batch.n_seq_id[i]    = 1;
        batch.seq_id  [i][0] = seq;
        batch.logits  [i]    = false;
    }
}
