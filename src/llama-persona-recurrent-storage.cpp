// Continuum fork (UNIFIED-PAGING.md, slice 2c): a mind's recurrent state in storage of her own, for life, viewed by
// pointer exactly as her attention KV is. On the Core the recurrent memory has one cell, so each layer's r, s and p
// tensors are exactly her rows in every snapshot group: binding her points them at her storage and parking her points
// them back. Measured before (M5, Qwen3.6-35B-A3B, 62.8 MiB of state): a switch copied it out and in, p50 3.16 ms.
// The hybrid memory lays her two parts out in one run of memory (her one mapped file, or one reservation in VRAM).
// Kept in its own file so upstream's memories merge without touching it.
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-persona-view.h"

#include <algorithm>
#include <utility>

bool llama_memory_recurrent::persona_by_pointer() const {
    return size == 1;
}

uint32_t llama_memory_recurrent::persona_groups() const {
    return rs_replay ? 1 : 1 + n_rs_seq;
}

namespace {
using memory = llama_memory_recurrent;
enum class row_role { history, pending_input };
struct recurrent_part {
    std::vector<ggml_tensor *> memory::* layers;
    row_role role;
};

// The order is the persisted cell layout. A new part declares its role here
// so checkpoint custody and gradient allocation follow the same description.
constexpr recurrent_part cell_layout[] = {
    { &memory::r_l,    row_role::history },
    { &memory::s_l,    row_role::history },
    { &memory::p_l,    row_role::history },
    { &memory::spk_l,  row_role::pending_input },
    { &memory::spv_l,  row_role::pending_input },
    { &memory::spgb_l, row_role::pending_input },
};
static_assert(sizeof(cell_layout)/sizeof(cell_layout[0]) == memory::persona_parts);
}

const ggml_tensor * llama_memory_recurrent::persona_gradient_source(size_t slot) const {
    return cell_layout[slot % persona_parts].role == row_role::history ? persona_list[slot] : nullptr;
}

std::vector<ggml_tensor *> llama_memory_recurrent::persona_collect() const {
    std::vector<ggml_tensor *> own;
    own.reserve(persona_parts * r_l.size());
    const auto at = [](const std::vector<ggml_tensor *> & v, size_t il) { return il < v.size() ? v[il] : nullptr; };
    for (size_t il = 0; il < r_l.size(); ++il) {
        for (const auto & part : cell_layout) {
            own.push_back(at(this->*part.layers, il));
        }
    }
    return own;
}

size_t llama_memory_recurrent::persona_rows_bytes(const ggml_tensor * t) const {
    return t ? ggml_row_size(t->type, t->ne[0]) * persona_groups() : 0;
}

bool llama_memory_recurrent::persona_checkpoint_spans(std::vector<size_t> & bytes) const {
    const std::vector<ggml_tensor *> & own = persona_tensors();
    bytes.resize(own.size());
    for (size_t i = 0; i < own.size(); ++i) {
        bytes[i] = persona_rows_bytes(own[i]);
    }
    return true;
}

void llama_memory_recurrent::persona_reserve(std::vector<llama_persona_rows> & rows, bool has_state) const {
    const std::vector<ggml_tensor *> & own = persona_tensors();
    rows.resize(own.size());
    for (size_t i = 0; i < own.size(); ++i) {
        rows[i].resize(has_state ? persona_rows_bytes(own[i]) : 0);
    }
}

bool llama_memory_recurrent::persona_rows_whole(const std::vector<llama_persona_rows> & rows) const {
    const std::vector<ggml_tensor *> & own = persona_tensors();
    if (rows.size() != own.size()) {
        return false;
    }
    for (size_t i = 0; i < own.size(); ++i) {
        if (rows[i].size() != persona_rows_bytes(own[i])) {
            return false;
        }
    }
    return true;
}

void llama_memory_recurrent::persona_view(llama_rs_storage * storage) {
    llama_persona_view::point(persona_tensors(), storage ? &storage->own.t : nullptr, persona_own);
    if (persona_viewed != nullptr) {
        persona_viewed->viewer = nullptr;
    }
    if (storage != nullptr) {
        storage->viewer = this;
    }
    persona_viewed = storage;
}

// While she is viewed the memory reads her storage, so a clear zeroes hers and leaves its own buffers (which no one
// reads until it views them again); otherwise the upstream clear of its own buffers runs.
bool llama_memory_recurrent::persona_clear_view() {
    if (persona_viewed == nullptr) {
        return false;
    }
    for (ggml_tensor * t : persona_tensors()) {
        if (t != nullptr) {
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
    }
    return true;
}

// At one cell her storage is the tensors whole (viewed by pointer); at more, it is her one cell's rows of every state
// tensor (persona_tensors: r, s, p and the pending replay inputs) in every snapshot group, the rows a move copies, so at any cell count her state has a home (her mapped file).
llama_memory_recurrent::persona_slot llama_memory_recurrent::persona_slot_tensors() const {
    persona_slot slot;
    const std::vector<ggml_tensor *> & own = persona_tensors();
    if (persona_by_pointer()) {
        slot.t = own;
        return slot;
    }
    ggml_init_params params = { /*.mem_size =*/ std::max<size_t>(own.size(), 1) * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    slot.ctx.reset(ggml_init(params));
    const uint32_t n_groups = persona_groups();
    for (size_t i = 0; i < own.size(); ++i) {
        const ggml_tensor * t = own[i];
        if (t == nullptr || slot.ctx == nullptr) {
            slot.t.push_back(nullptr);
            continue;
        }
        ggml_tensor * rows = ggml_new_tensor_2d(slot.ctx.get(), t->type, t->ne[0], n_groups);
        rows->buffer = t->buffer; // its device, for the layout; never read through
        slot.t.push_back(rows);
    }
    return slot;
}

size_t llama_memory_recurrent::persona_storage_bytes(std::optional<llama_persona_view::plane_pitch> pitch) const {
    if (pitch) {
        return 0;
    }
    return llama_persona_view::bytes(persona_slot_tensors().t);
}

bool llama_memory_recurrent::persona_storage_viewable() const {
    return persona_by_pointer() && persona_storage_bytes() > 0 && llama_persona_view::viewable(persona_tensors());
}

llama_persona_move llama_memory_recurrent::persona_attach_storage(llama_persona_blocks & blocks, void * base, size_t bytes) const {
    if (blocks.rs.storage.held()) {
        return llama_persona_move::stream_not_empty;
    }
    return llama_persona_view::attach(persona_slot_tensors().t, base, bytes,
        blocks.kv.storage.pitch && blocks.kv.storage.pitch->role == llama_persona_view::plane_pitch::use::source_only ?
        llama_persona_view::viewing::copied : persona_by_pointer() ? llama_persona_view::viewing::whole : llama_persona_view::viewing::copied, blocks.rs.storage.own);
}

llama_memory_recurrent::~llama_memory_recurrent() {
    if (persona_viewed != nullptr) {
        persona_view(nullptr);
    }
}

// A storage dropped while viewed points the memory back at its own first; a viewed storage never moves.
llama_rs_storage::llama_rs_storage(llama_rs_storage && other) noexcept : own(std::move(other.own)) {
    GGML_ASSERT(other.viewer == nullptr && "a viewed storage never moves");
}

llama_rs_storage & llama_rs_storage::operator=(llama_rs_storage && other) noexcept {
    GGML_ASSERT(viewer == nullptr && other.viewer == nullptr && "a viewed storage never moves");
    own = std::move(other.own);
    return *this;
}

llama_rs_storage::~llama_rs_storage() {
    if (viewer != nullptr) {
        viewer->persona_view(nullptr);
    }
}

uint32_t llama_memory_hybrid::persona_page_rows() const {
    return mem_attn->persona_page_rows(); // her recurrent rows are one cell, wrapped whole
}

// The hybrid: her attention storage first, her recurrent storage after it at a page boundary, in one run of memory.
// A memory whose recurrent half has no storage (not the Core's one cell) moves her recurrent rows by copy.
size_t llama_memory_hybrid::persona_storage_bytes(std::optional<llama_persona_view::plane_pitch> pitch) const {
    const size_t attn = mem_attn->persona_storage_bytes(pitch);
    const size_t recr = mem_recr->persona_storage_bytes();
    if (attn == 0) {
        return 0;
    }
    return recr == 0 ? attn : llama_persona_view::after(attn) + recr;
}

// Her KV storage's kind (llama_persona_storage_viewable): the attention memory's, viewed at any stream count since its
// K and V are paged (llama-kv-cache-pages.cpp). Her recurrent state is viewed at one cell and copied by her rows at
// more, until it reads through page tables as well (UNIFIED-PAGING.md, "Paged K/V below every model").
bool llama_memory_hybrid::persona_storage_viewable() const {
    return mem_attn->persona_storage_viewable();
}

llama_persona_move llama_memory_hybrid::persona_attach_storage(llama_persona_blocks & blocks, void * base, size_t bytes) const {
    const size_t attn_bytes = mem_attn->persona_storage_bytes(blocks.kv.storage.pitch);
    const size_t recr_bytes = mem_recr->persona_storage_bytes();
    if (recr_bytes == 0) {
        return mem_attn->persona_attach_storage(blocks, base, bytes);
    }
    const size_t at = llama_persona_view::after(attn_bytes);
    if (base == nullptr || bytes < at + recr_bytes) {
        return base == nullptr ? llama_persona_move::unsupported : llama_persona_move::layout_mismatch;
    }
    const llama_persona_move attn = mem_attn->persona_attach_storage(blocks, base, at);
    if (attn != llama_persona_move::done) {
        return attn;
    }
    const llama_persona_move recr = mem_recr->persona_attach_storage(blocks, static_cast<char *>(base) + at, bytes - at);
    if (recr != llama_persona_move::done) {
        blocks.kv.storage = llama_kv_storage {};
        return recr;
    }
    blocks.kv.storage.attached_bytes = at + recr_bytes; // her record names the whole run: both parts are in it
    return llama_persona_move::done;
}
