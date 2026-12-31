#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-persona-kept.h"
#include "llama-memory.h"

#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false);

    ~llama_kv_cache(); // Continuum fork: releases the storage its stream views (llama-persona-storage.cpp)

    //
    // llama_memory_i
    //

    const char * training_error(const llama_batch & batch, bool flash_attn) const override;

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_full_single_stream(const llama_planned_step & step) override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;
    bool has_pending_update() const override { return get_has_shift() || !sc_info.empty(); }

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
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    bool supports_row_gradients() const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // Continuum fork (CONTINUUM-ENGINE 4.14): her used rows of her stream copied raw per layer, her cells exchanged by
    // swap with an already-empty object (never reset or walked), her own sequence id bound to the stream she lands on
    // (seq_to_stream stays a permutation; her cells are never retagged). Requires each stream to be one sequence's (a
    // stream per sequence, or one stream and one sequence; never unified KV shared by several) and flash attention.
    llama_persona_move persona_prepare(llama_persona_blocks & blocks) const override;
    void persona_copy_with(const llama_persona_copier * copier) override;
    // Continuum: rows of a stream written outside a persona move (a decode's cells, a shift, a stream copy, a clear, a
    // session read) are no longer the rows it was loaded from: her next save copies them (llama-kv-cache-persona.cpp)
    void persona_written(const slot_info & sinfo);
    void persona_rewritten(uint32_t strm); // every row of `strm`; n_stream or more: of every stream
    uint64_t persona_layout() const { return persona_layout_id; }
    // which of her blocks this cache's moves fill: her attention, unless a memory says it is the indexer's (hybrid_idx)
    void persona_moves(llama_kv_part part) { persona_part = part; }
    llama_persona_move persona_empty_stream(const llama_persona_blocks & in, uint32_t & stream) const override;
    // every stream belongs to one sequence: a stream per sequence, or one stream and one sequence
    bool persona_streams_are_own() const;
    // one stream holds every sequence (a unified pool, card f3f7b030): a mind pages in and out (llama-kv-cache-pool.cpp)
    bool persona_pool() const;
    uint32_t persona_pool_free_cells() const override;
    bool persona_pool_set_rows(uint32_t rows) override;
    void lesson_listed(bool listed) override; // Continuum: llama-kv-cache-lesson.cpp
    // the row lists' width the worst-case graph is reserved at: `full` unless this is a pool whose owner said a mind's rows
    uint32_t persona_pool_reserve_rows(uint32_t full) const;
    uint32_t persona_pool_rows() const override { return persona_rows; }
    bool persona_pooled() const override { return persona_pool(); }
    llama_persona_move persona_pool_save_below(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & out) override;
    llama_persona_move persona_pool_load_from(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & in) override;
    llama_pos persona_pool_out_below(llama_seq_id seq_id) const override;
    // per sequence: the position below which rows of hers are out of the pool (0: all in)
    std::vector<llama_pos> persona_out;
    llama_persona_move persona_pool_check_save(llama_seq_id seq_id, llama_persona_blocks & out) const;
    void persona_pool_commit_save(llama_seq_id seq_id, llama_persona_blocks & out);
    llama_persona_move persona_pool_check_load(llama_seq_id seq_id, uint32_t stream, const llama_persona_blocks & in,
                                               llama_persona_slot & slot) const;
    void persona_pool_commit_load(llama_seq_id seq_id, llama_persona_slot & slot, llama_persona_blocks & in);
    // a move by pointer (llama-persona-storage.cpp): the Core's one stream on host-addressed buffers
    bool persona_by_pointer() const;
    // the cache's own tensors, each layer's K then V: the order a mind's storage is laid out and viewed in
    std::vector<ggml_tensor *> persona_tensors() const;
    // one stream's slot of each, the shape a mind's storage takes at any stream count
    std::vector<ggml_tensor *> persona_slot_tensors() const;
    // the rows a mind's storage holds in a pool (llama-kv-cache-pool.cpp); 0 until its owner sets it: no storage
    uint32_t persona_rows = 0;
    bool lesson_list = false; // a lesson's backward reads her row list: its rows need not be the stream's top cells
    // the stream views a mind's storage (nullptr: its own memory); a mind's storage never changes hands
    void persona_view(uint32_t s, llama_kv_storage * storage);
    // Continuum (llama-kv-cache-pages.cpp): each layer's K and V are paged tensors, pages of `persona_pages.rows` cells
    // of a stream, so binding a mind to a stream rewrites that stream's entries and every op reads her storage in place;
    // her storage is wrapped for the device a page at a time, as her rows reach it
    bool persona_paged() const;
    // its worst-case graph is reserved at the rows its minds have reached, whole pages, never at its address space
    uint32_t persona_reserve_n_kv(uint32_t full) const;
    void persona_reserve_meets(uint32_t n_kv); // a step's n_kv (llama_kv_cache_context::apply)
    bool persona_reserve_outgrown() override;
    bool persona_pages_plan(const std::vector<ggml_backend_buffer_type_t> & bufts); // whether it pages: before K and V are allocated
    ggml_backend_buffer_t persona_alloc(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft);
    void persona_pages_init();
    void persona_point_pages(uint32_t s, llama_kv_storage & storage);
    static void * persona_scratch_memory(size_t bytes);
    llama_kv_storage persona_scratch_storage(void * base, size_t bytes) const; // llama-persona-storage.cpp
    bool persona_occupied(uint32_t s) const; // llama-persona-storage.cpp: stream `s` holds rows or views a mind's storage
    void persona_reach(llama_kv_storage & storage, uint32_t from, uint32_t to);
    void persona_reach_written(const slot_info & sinfo);
    // Continuum (llama-kv-cache-step-view.cpp): a step whose minds' streams are not one ascending run of neighbours
    // reads them through the view, `n_stream` more streams of each paged root that are never memory: slot j is pointed
    // at the pages member j's stream reads, so one graph serves the step and nothing of a mind moves or is renamed
    bool persona_step_view() const;                         // whether it has one: it pages, and waits through the context's fences
    llama_seq_follows persona_seq_follows() const;          // init_batch: which sequences one ubatch of this cache may hold
    uint32_t persona_step_view_slots() const;               // how many slots, decided before the roots are placed
    void persona_step_view_widen(ggml_context * ctx) const; // persona_alloc: the view's streams of each root
    void persona_step_view_init();                          // persona_pages_init: every slot reading zeros
    void persona_fences_with(llama_device_fences * fences) override;
    void persona_step_view_plan(slot_info & sinfo) const;   // find_slot: the streams the step's K/V views are built at
    void persona_step_view_point(const slot_info & sinfo);  // apply: its slots at its members' pages
    void graph_streams(const llama_ubatch & ubatch, std::vector<uint32_t> & out) const override;
    llama_step_view_stats persona_step_view_stats() const override;
    void persona_pages_breakdown(std::map<ggml_backend_buffer_type_t, size_t> & ret) const; // its tables and zero page
    void persona_clear_reached(llama_kv_storage & storage);
    // the memory stream `s` of layer `i` reads now (her storage, or the stream's own page), unpaged: for host copies,
    // state io and the K shift
    ggml_tensor * persona_stream_k(size_t i, uint32_t s) const;
    ggml_tensor * persona_stream_v(size_t i, uint32_t s) const;
    // zero what the stream reads now (its own buffers or a mind's), never a parked mind's storage
    bool persona_clear_view();
    size_t persona_storage_bytes(std::optional<llama_persona_view::plane_pitch> pitch = std::nullopt) const override;
    uint32_t persona_page_rows() const override;
    bool persona_storage_viewable() const override;
    llama_persona_move persona_attach_storage(llama_persona_blocks & blocks, void * base, size_t bytes) const override;
    llama_persona_move persona_check_save(llama_seq_id seq_id, llama_persona_blocks & out) const override;
    llama_device_access persona_save_access(llama_seq_id seq_id, const llama_persona_blocks & out) const override;
    llama_device_access persona_load_access(const llama_persona_blocks & in) const override;
    llama_persona_move persona_check_load(llama_seq_id seq_id, uint32_t stream, const llama_persona_blocks & in,
                                          llama_persona_slot & slot) const override;
    void persona_commit_save(llama_seq_id seq_id, llama_persona_blocks & out) override;
    void persona_commit_load(llama_seq_id seq_id, llama_persona_slot & slot, llama_persona_blocks & in) override;
    llama_persona_move persona_check_checkpoint(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out) const override;
    void persona_commit_checkpoint(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out) override;
    llama_persona_move persona_check_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in) const override;
    void persona_commit_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in) override;
    llama_persona_move persona_check_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) const override; // llama-persona-share.cpp
    void persona_commit_share(llama_seq_id donor, llama_seq_id her, const llama_persona_checkpoint_blocks & head, llama_persona_slot & slot) override;

    // Continuum (llama-kv-cache-share-streams.cpp): a stream per sequence takes the donor's rows below a head by copy
    // `by_reference`: whole pages below the head may be read where the donor holds them (llama-kv-cache-fork.cpp)
    llama_persona_move persona_check_share_streams(llama_seq_id donor, llama_seq_id her, llama_pos head, llama_kv_share_rows & rows, bool by_reference) const;
    // copies, then publishes, apart: a memory of several caches publishes none of them until every copy was accepted
    bool persona_copy_share_streams(llama_seq_id donor, llama_seq_id her, llama_kv_share_rows & rows, llama_persona_pending & pending);
    void persona_publish_share_streams(llama_seq_id her, llama_kv_share_rows & rows);
    // Continuum (llama-kv-cache-fork.cpp): pages one stream reads of another's
    uint32_t persona_borrowable(uint32_t from, uint32_t to, const std::vector<uint32_t> & src) const;
    bool persona_wrap_borrow(uint32_t from, uint32_t to, llama_kv_share_rows & rows);
    void persona_publish_borrow(uint32_t to, llama_kv_share_rows & rows);
    // whether a cut of `seq_id` from position `p0` on reaches rows in pages lent or borrowed
    bool persona_cut_reaches_lent(llama_seq_id seq_id, llama_pos p0) const;
    // a cut about to happen: one that empties a borrower lets go of what it borrows; true: refused, nothing changes
    bool persona_cut_refused(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void persona_release_borrows(); // every viewed storage lets go (the cache is going away)
    // every stream is emptied (clear): viewed borrowers let go and read their own storage, parked ones are revoked
    void persona_borrows_emptied();
    // stream `dst` is about to be overwritten whole from `src` (a cross-stream seq_cp): its borrow is let go and its
    // borrowers revoked; a source that borrows holds no whole copy of its rows and stops the process
    void persona_borrow_overwritten(uint32_t src, uint32_t dst);
    bool persona_in_borrow(uint32_t stream) const; // the storage it views lends or borrows pages
    // whether saving `stream` out to `hers` would copy rows and leave the storage in a borrow behind: a borrower's rows
    // are not all in the storage it views, and a lender's stay read after her cells are gone
    bool persona_save_leaves_borrow(uint32_t stream, const llama_kv_storage & hers) const;
    bool persona_any_borrow() const;
    // whether the device reads `at` (inside `buf`) through `table` (llama-kv-cache-pages.cpp)
    bool persona_page_addressable(const ggml_tensor * table, ggml_backend_buffer_t buf, const void * at) const;
    // rows `[first, last)` of a stream's K (or V) written out, each from where it is read: hers, or the lender's below her borrow
    void persona_write_rows(llama_io_write_i & io, ggml_tensor * own, size_t layer, bool is_v, uint32_t strm, uint32_t first, uint32_t last, size_t row_bytes) const;
    uint32_t persona_borrowed_pages(llama_seq_id seq_id) const; // how many pages her stream reads of another's
    static void persona_page_rows_at_most(uint32_t rows); // a test's pages: at most this many rows (0: as measured)
    static void persona_share_refuse_copy(int nth); // a test's fault: the nth row copy from now is refused (0: none)

    uint32_t seq_stream(llama_seq_id seq_id) const override { return seq_to_stream[seq_id]; }
    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    // the cells a step's view is padded to; a learning measure pads its lesson by the same (Continuum)
    static constexpr uint32_t n_kv_pad = 256;
    uint32_t get_n_kv(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;
    // Continuum fork (card 745d1ea3): the inverse of the kv_rows lists set_input_attn_mask writes for `ubatch`
    llama_kv_row_map kv_row_map(const llama_ubatch & ubatch, uint32_t n_rows) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, ggml_tensor * written = nullptr) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo, ggml_tensor * written = nullptr) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // Continuum: a lesson's rows above every used cell of her stream, and the end of the view that reads them
    // (llama-kv-cache-lesson.cpp)
    bool lesson_on_top(const llama_ubatch & ubatch, uint32_t s, uint32_t n_tokens, const llama_kv_cells & cells, std::vector<uint32_t> & idxs) const;
    uint32_t lesson_view_end(const slot_info & sinfo) const;
    uint32_t lesson_list_end(const slot_info & sinfo, const llama_ubatch & ubatch, uint32_t n_rows) const;
    uint32_t walk_list_end(const llama_ubatch & ubatch, uint32_t n_rows) const;
    void     fill_kv_rows(const llama_ubatch & ubatch, int32_t * data, int64_t n_rows, int64_t n_slices) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch, bool row_gradients = false) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch, bool row_gradients = false) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;
    std::vector<llama_persona_memory> persona_own;        // per layer K then V: the stream's own memory, before its first view
    std::vector<llama_kv_storage *> persona_viewed; // per stream: the mind's storage it views now, or nullptr
    struct persona_scratch_free { size_t bytes = 0; void operator()(void * memory) const; }; // unmaps the `bytes` mapped
    struct {
        bool                                 planned = false; // decided before the roots are allocated (persona_pages_plan)
        std::vector<ggml_context_ptr>        ctxs;
        std::vector<ggml_backend_buffer_ptr> bufs;
        std::vector<ggml_backend_buffer_ptr> roots;        // the layers' K and V: address space only (ggml_backend_buft_alloc_reserved)
        std::vector<ggml_tensor *>           k, v;         // per layer: the page tables (I64, [stream * n_stream + page])
        uint32_t                             rows = 0;     // cells per page
        uint32_t                             n_stream = 0; // pages per stream
        uint32_t                             reserved = 0; // rows the worst-case graph was last reserved at (0: one page)
        uint32_t                             reached  = 0; // the widest n_kv a step has needed
        std::vector<int64_t>                 placing;      // one stream's entries while they are placed (persona_point_pages): sized once, so a commit or a revoke allocates nothing
        ggml_backend_buffer_ptr              zero;         // the page a bound mind's unreached pages read: zeros
        // per stream: what it views while no mind is bound (a request no mind owns, a warmup), storage like hers over
        // anonymous memory the OS maps (zero where no row was written), reached a page at a time; it takes only the
        // pages its rows reach
        std::vector<std::unique_ptr<void, persona_scratch_free>> scratch_memory;
        std::vector<llama_kv_storage>        scratch;
        // the step view (llama-kv-cache-step-view.cpp): the streams past `n_stream` of each root and of each table
        uint32_t                             view_slots = 0; // how many (0: no view), decided before the roots are placed
        std::vector<uint64_t>                entries;        // per stream: bumped whenever its table entries change
        struct view_slot {
            uint32_t stream  = UINT32_MAX; // the stream whose pages it reads (none yet)
            uint64_t entries = 0;          // at that stream's entries
        };
        std::vector<view_slot>               view;           // per slot: what it aliases now
        llama_step_view_stats                view_stats = {};
    } persona_pages;
    llama_device_fences * persona_fences = nullptr; // the context's owner of waiting on the device (persona_fences_with)
    const llama_persona_copier * persona_copier = nullptr; // how her rows move without storage of her own (the context's)
    std::vector<llama_persona_kept> persona_kept;
    llama_kv_part               persona_part = llama_kv_part::attention; // persona_moves        // per stream: the rows it still holds of each mind's stored rows

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // this memory's persona layout fingerprint, computed once at construction (the allocation layout is immutable)
    uint64_t persona_layout_id = 0;
    uint64_t persona_rows_id   = 0; // the layout without the stream size: what a persona file restores against
    uint64_t compute_persona_layout(bool with_size) const;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv, bool single_stream = false, uint32_t rows = 0);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;
    llama_kv_row_map kv_row_map(const llama_ubatch & ubatch) const; // Continuum fork (card 745d1ea3): of the ubatch being set
    uint32_t get_lesson_view_end() const; // Continuum: llama-kv-cache-lesson.cpp
    uint32_t get_lesson_list_end(const llama_ubatch & ubatch, uint32_t n_rows) const;
    uint32_t get_walk_list_end(const llama_ubatch & ubatch, uint32_t n_rows) const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, ggml_tensor * written = nullptr) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, ggml_tensor * written = nullptr) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch, bool row_gradients = false) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch, bool row_gradients = false) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;

    // Continuum: a reserve (graph measure) context's rows, unpadded: the end of a lesson's view it prices
    // (get_lesson_view_end); 0 for a live context, whose end is her stream's top cell
    uint32_t reserve_rows = 0;
};
