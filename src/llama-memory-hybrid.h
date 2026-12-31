#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"

#include <memory>
#include <vector>

//
// llama_memory_hybrid
//

// utilizes instances of llama_memory_recurrent and llama_kv_cache to
//   support models where each layer may be either attention-based or recurrent

class llama_memory_hybrid : public llama_memory_i {
public:
    llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr);

    ~llama_memory_hybrid() = default;

    //
    // llama_memory_i
    //

    const char * training_error(const llama_batch & batch, bool flash_attn) const override;
    bool seq_rm_attention(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override; // Continuum (llama-memory-train.cpp)

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_full_single_stream(const llama_planned_step & step) override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;
    bool has_pending_update() const override { return mem_attn->has_pending_update() || mem_recr->has_pending_update(); }

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    std::vector<llama_memory_cells> cell_usage() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid specific API
    //

    llama_kv_cache * get_mem_attn() const;

    // her whole state: both halves are checked (and the destination reserved) before either commits
    llama_persona_move persona_prepare(llama_persona_blocks & blocks) const override;
    llama_persona_move persona_check_save(llama_seq_id seq_id, llama_persona_blocks & out) const override;
    llama_device_access persona_save_access(llama_seq_id seq_id, const llama_persona_blocks & out) const override;
    llama_device_access persona_load_access(const llama_persona_blocks & in) const override;
    llama_persona_move persona_empty_stream(const llama_persona_blocks & in, uint32_t & stream) const override {
        return mem_attn->persona_empty_stream(in, stream);
    }
    // her attention and recurrent storage in one run of memory (llama-persona-recurrent-storage.cpp)
    size_t persona_storage_bytes(std::optional<llama_persona_view::plane_pitch> pitch = std::nullopt) const override;
    uint32_t persona_page_rows() const override;
    uint32_t persona_pool_free_cells() const override { return mem_attn->persona_pool_free_cells(); }
    bool persona_pool_set_rows(uint32_t rows) override { return mem_attn->persona_pool_set_rows(rows); }
    uint32_t persona_pool_rows() const override { return mem_attn->persona_pool_rows(); }
    bool persona_reserve_outgrown() override { return mem_attn->persona_reserve_outgrown(); }
    bool persona_checkpoint_spans(std::vector<size_t> & bytes) const override { return mem_recr->persona_checkpoint_spans(bytes); }
    bool persona_pooled() const override { return mem_attn->persona_pooled(); }
    void lesson_listed(bool listed) override { mem_attn->lesson_listed(listed); }
    // her recurrent state is one cell, needed at every step: it stays; only her attention rows are paged by range
    llama_persona_move persona_pool_save_below(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & out) override { return mem_attn->persona_pool_save_below(seq_id, pos, out); }
    llama_persona_move persona_pool_load_from(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & in) override { return mem_attn->persona_pool_load_from(seq_id, pos, in); }
    llama_pos persona_pool_out_below(llama_seq_id seq_id) const override { return mem_attn->persona_pool_out_below(seq_id); }
    bool persona_storage_viewable() const override;
    llama_persona_move persona_attach_storage(llama_persona_blocks & blocks, void * base, size_t bytes) const override;
    llama_persona_move persona_check_load(llama_seq_id seq_id, uint32_t stream, const llama_persona_blocks & in,
                                          llama_persona_slot & slot) const override;
    void persona_copy_with(const llama_persona_copier * copier) override;
    // Continuum: its attention reads a step through the step view, its recurrent part fences the cells a step moves
    void persona_fences_with(llama_device_fences * fences) override { mem_attn->persona_fences_with(fences); mem_recr->persona_fences_with(fences); }
    void graph_streams(const llama_ubatch & ubatch, std::vector<uint32_t> & out) const override { mem_attn->graph_streams(ubatch, out); }
    llama_step_view_stats persona_step_view_stats() const override { return mem_attn->persona_step_view_stats(); }
    void persona_commit_save(llama_seq_id seq_id, llama_persona_blocks & out) override;
    void persona_commit_load(llama_seq_id seq_id, llama_persona_slot & slot, llama_persona_blocks & in) override;
    llama_persona_move persona_check_checkpoint(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out) const override;
    void persona_commit_checkpoint(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out) override;
    llama_persona_move persona_check_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in) const override;
    void persona_commit_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in) override;
    llama_persona_move persona_check_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) const override; // llama-persona-share.cpp
    void persona_commit_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) override;

    uint32_t seq_stream(llama_seq_id seq_id) const override { return mem_attn->seq_stream(seq_id); }
    llama_memory_recurrent * get_mem_recr() const;

private:
    const llama_hparams & hparams;

    const std::unique_ptr<llama_kv_cache> mem_attn;
    const std::unique_ptr<llama_memory_recurrent> mem_recr;
};

class llama_memory_hybrid_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // init failure
    explicit llama_memory_hybrid_context(llama_memory_status status);

    // init full
    explicit llama_memory_hybrid_context(llama_memory_hybrid * mem);

    // Continuum: one sequence's planned step (init_full_single_stream)
    llama_memory_hybrid_context(llama_memory_hybrid * mem, const llama_planned_step & step);

    // init update
    explicit llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize);

    // init success
    llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_hybrid_context
    //

    const llama_kv_cache_context * get_attn() const;
    const llama_memory_recurrent_context * get_recr() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_attn;
    const llama_memory_context_ptr ctx_recr;

    const llama_memory_status status;
};
