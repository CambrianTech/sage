#pragma once

// Continuum fork (CONTINUUM-ENGINE 4.14): a persona's execution state, out of the memory pool, as native blocks.
// Moving a persona between the pool and host memory is raw row copies plus her small records; nothing is walked,
// serialized or recomputed. Every move is two-phase: check (decides every condition, reserves the destination and every
// byte and node the commit needs; refuses with a typed outcome) and commit (copies, swaps and reserved-node inserts:
// nothing allocates, so it cannot fail), so a refusal never leaves her split.

#include "llama.h"
#include "llama-kv-cells.h"
#include "llama-persona-rows.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <set>
#include <vector>

// Physical rows between planes in attached storage. Logical tensors retain the live stream shape.
namespace llama_persona_view {
struct plane_pitch {
    enum class use { writable, source_only };
    explicit plane_pitch(uint32_t capacity, use access = use::writable) : role(access), rows(capacity) {}
    use role;
    uint32_t rows;
};
}

// her attention KV in storage of her own, for life, on the Core (one stream): per KV layer a K and a V tensor shaped
// exactly as the Core's one stream, over memory the caller owns (her mapped file). The stream views it while she is
// bound; it never changes hands.
class llama_kv_cache;

struct llama_kv_storage {
    std::vector<ggml_context_ptr>        ctxs; // her tensors' metadata
    std::vector<ggml_backend_buffer_ptr> bufs; // the memory her tensors point into (hers for life)
    std::vector<ggml_tensor *> k; // per KV layer
    std::vector<ggml_tensor *> v; // per KV layer (nullptr for a layer without V)
    // where the cache pages (llama-kv-cache-pages.cpp), k and v above are host tensors over her memory (for the host's
    // reads and writes, touching only the rows they move), and the device reads her a page at a time: [tensor * pages
    // per stream + page], each layer's K then V, wrapped on `dev` once her rows reach it (nullptr until then). Where
    // the cache does not page, `bufs` is one device buffer over her whole storage on `dev`. `dev` is null where the
    // device does not view her (her rows are copied).
    std::vector<ggml_backend_buffer_ptr> pages;
    ggml_backend_dev_t                   dev = nullptr;
    // the cache whose stream views this storage now, or nullptr: a storage dropped while viewed first
    // points that stream back at its own memory, so a stream never views freed memory
    llama_kv_cache * viewer = nullptr;
    uint32_t viewer_stream = 0; // the stream of `viewer` that views it
    // nonzero only when her storage is memory the caller owns (her mapped file): her rows are already in it, so
    // her record never carries them, and a record that says so binds only to storage of exactly these bytes
    size_t attached_bytes = 0;
    std::optional<llama_persona_view::plane_pitch> pitch;
    // whether the device reads and writes her storage where it lies (unified memory, the CPU, or storage reserved in
    // the device's own memory), so the stream views it; otherwise (a discrete GPU over her mapped file) it is her rows'
    // home on the host and a move copies rows between it and the stream (UNIFIED-PAGING.md, "One kind of block")
    bool device_views = false;
    // whether the device reads her a page at a time: `bufs` is then the host's buffer over her whole window, never the
    // device's, and until her rows first reach a page (a mind restored from her file, not yet bound) the device holds
    // nothing of hers. Counted as one resident page of her whole window, a restored mind's bind was priced at nothing
    // and no room was made for it (the M5, 2026-12-21 18:47Z: 8 GB bound unpriced)
    bool by_page = false;
    bool unwrapped() const { return by_page && pages.empty(); }
    // pages per stream where the cache pages (set when her rows first reach a page), so `pages` is [tensor * n_pages + p]
    uint32_t n_pages = 0;
    // per page `p` of a stream, whether the memory owner ended its residency while she is parked (UNIFIED-PAGING.md,
    // "The pager"), never a swap's; a bind requests every page again that the owner had not. A page is let go or kept
    // across every layer's K and V at once, so relief gives back what an arrival lacks and no more (the M5, 12-21: a
    // whole 6.6 GB mind let go for a 1 GB deficit, refaulted 1.7 s later, 20 times a minute). Where the cache does not
    // page, page 0 is her whole storage's buffer. Empty: nothing was ever let go.
    std::vector<uint8_t> let_go;
    // Whole pages below a head read where another storage holds them (llama-kv-cache-fork.cpp): for pages `[0, pages)`
    // her table entries are placed at the lender's memory through wrappers of her own (`wraps`: [tensor * pages + p]),
    // `base` each tensor's memory in the lender. She never writes them, and they are not hers to count or let go.
    struct llama_kv_borrow {
        llama_kv_storage *                   from  = nullptr;
        uint32_t                             pages = 0;
        std::vector<ggml_backend_buffer_ptr> wraps;
        std::vector<const char *>            base;
        // the lender's rows below this borrow are gone (her streams were cleared or overwritten while this storage was
        // parked): it reads nothing of hers any more and is refused wherever it would be read again
        bool                                 revoked = false;
    };
    llama_kv_borrow                 borrow;
    std::vector<llama_kv_storage *> borrowers; // the storages reading pages of this one: its rows below them stay as they are
    bool borrows(uint32_t p) const { return p < borrow.pages; }
    // the pages of this storage others read: [0, lent_end), the longest borrow (a sibling's shorter one is inside it)
    uint32_t lent_end() const;
    // let go of what she borrows; her entries must be placed again by the cache viewing her
    void release_borrow();
    // the rows she borrows are gone: she reads no page of the lender's again, and says so where she is read (`revoked`)
    void revoke_borrow();
    // The one answer to "can this storage be read on its own": every row her cells name is in it. Not while it reads
    // pages of another's (a record of it would lack them), and never again once those were revoked (her cells name
    // rows no one holds): a revoked storage is only freed. Asked wherever her rows leave or enter by themselves: a
    // record written or read, a save by copy, a load.
    bool whole() const { return borrow.from == nullptr && !borrow.revoked; }
    // nothing of a borrow, past or present: the only state a storage may be moved in
    bool never_lent() const { return whole() && borrow.pages == 0 && borrowers.empty(); }
    // where page `p` of tensor `tensor` is read: its device buffer (nullptr: not reached) and its memory
    std::pair<ggml_backend_buffer_t, const char *> page_at(size_t tensor, uint32_t n, uint32_t p, const ggml_tensor * hers, size_t bytes) const {
        if (borrows(p)) {
            return { borrow.wraps[tensor * borrow.pages + p].get(), borrow.base[tensor] + size_t(p) * bytes };
        }
        return { pages.empty() ? nullptr : pages[tensor * n + p].get(), static_cast<const char *>(hers->data) + size_t(p) * bytes };
    }
    bool held() const { return !k.empty(); }
    // the device buffers over her storage: the pages her rows reached where the cache pages, else her whole storage's
    // buffer where the device views it (none where her rows are copied)
    template <typename Each> void each_device_buffer(Each && each) const {
        if (dev == nullptr || unwrapped()) {
            return;
        }
        for (const auto & buf : pages.empty() ? bufs : pages) {
            if (buf != nullptr) {
                each(buf.get());
            }
        }
    }
    // the device buffers of page `p`: its run of rows in every layer's K and V (her whole storage where unpaged)
    template <typename Each> void each_page_buffer(uint32_t p, Each && each) const {
        if (dev == nullptr || unwrapped()) {
            return;
        }
        if (pages.empty()) {
            for (const auto & buf : bufs) {
                if (p == 0 && buf != nullptr) {
                    each(buf.get());
                }
            }
            return;
        }
        for (size_t t = 0; n_pages != 0 && t < pages.size() / n_pages; ++t) {
            const auto & buf = pages[t * n_pages + p];
            if (buf != nullptr) {
                each(buf.get());
            }
        }
    }
    // the bytes of her storage the device has wrapped: what her residency pins
    size_t reached_bytes() const;
    // her pages as the memory owner keeps them: how many a stream has (1 where her storage is one buffer, 0 where the
    // device does not view her), each one's bytes across every layer (0 where her rows have not reached it), and
    // whether it is resident
    uint32_t page_count() const;
    size_t page_bytes(uint32_t p) const;
    bool page_resident(uint32_t p) const;
    // pages `[first, first + count)` made resident (`true`) or let go (`false`); the pages whose residency changed
    uint32_t set_pages_resident(uint32_t first, uint32_t count, bool want);
    // every page requested again (a bind reads all of her); whether any had been let go
    bool request_all();
    bool viewed() const { return held() && device_views; }
    bool copied() const { return held() && !device_views; }

    llama_kv_storage() = default;
    llama_kv_storage(const llama_kv_storage &) = delete;
    llama_kv_storage & operator=(const llama_kv_storage &) = delete;
    llama_kv_storage(llama_kv_storage && other) noexcept;
    llama_kv_storage & operator=(llama_kv_storage && other) noexcept;
    ~llama_kv_storage();
};

// her attention state: per KV layer, the rows she uses of one stream, and her cell metadata OWNED here (exchanged with
// the stream's by swap; the stream receives an already-empty object, so a move never resets or walks cells)
struct llama_kv_stream_blocks {
    // the cache these blocks were prepared for: its layout fingerprint, the same without the stream size (what a file
    // restores against: a restart's window may differ), and the bytes of one K and one V row per layer, recorded for a
    // file read to check before it allocates
    uint64_t                          layout      = 0;
    uint64_t                          rows_layout = 0;
    std::vector<size_t>               k_row; // per KV layer: bytes of one K row
    std::vector<size_t>               v_row; // per KV layer: bytes of one V row (0 for a layer without V)
    uint32_t                          n_rows = 0;
    // a unified pool: the pool's cells, the most she may hold. Her cells out of a pool are COMPACT (exactly her rows of
    // them, llama_kv_cells::gather), so `cells` below is empty until she is saved and says nothing of what fits: a file
    // read bounds her record by this and sizes her cells from her rows. 0: a stream of her own, bounded by `cells`.
    uint32_t                          pool_most = 0;
    // the Core (one stream): her KV in her own storage (k and v below stay empty), viewed or copied through
    llama_kv_storage                  storage;
    // no storage of her own (a memory of several streams): her rows copied out into host memory of the fork's
    std::vector<llama_persona_rows> k;     // per KV layer: n_rows rows of K
    std::vector<llama_persona_rows> v;     // per KV layer: n_rows rows of V (empty for a layer without V)
    // which rows these are: set when a stream is loaded from them, cleared when the CPU writes them (a file restore).
    // A stream remembers whose rows it was loaded from and how many it still holds unchanged, so her next save copies
    // only the rows past those (a context only appends: a switch moves her new rows, never her whole history)
    uint64_t                        rows_id = 0;
    llama_kv_cells                    cells; // hers while she is out; an empty, stream-sized object while she is in
    // a unified pool (card f3f7b030): her cells there, ordered by position, from a page-out's check to its commit
    std::vector<uint32_t>             pool_cells;
};

// a memory tensor's own data, recorded before its first view so a view can point it back (llama-persona-view.h)
struct llama_persona_memory {
    void *                data   = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    void *                extra  = nullptr;
};

// a mind's tensors shaped exactly as a memory's own list, and the memory they live in (llama-persona-view.h)
struct llama_persona_tensors {
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<ggml_tensor *>           t;
    bool                                 device_views = false; // see llama_kv_storage::device_views
    bool                                 by_page      = false; // see llama_kv_storage::by_page
    ggml_backend_dev_t                   dev = nullptr;        // by page: the device that wraps her pages (llama_kv_storage::dev)
};

// her recurrent state in storage of her own, for life, on the Core (one cell, so each layer's r, s and p tensors are
// exactly her rows in every snapshot group): the memory views it while she is bound, so a switch copies none of it
// (UNIFIED-PAGING.md, slice 2c). Laid out after her KV in the same run of memory.
class llama_memory_recurrent;

struct llama_rs_storage {
    llama_persona_tensors    own; // per recurrent layer r, s, p (nullptr where the memory has none), layer-major
    // the memory viewing this storage now, or nullptr: a storage dropped while viewed first points it back
    llama_memory_recurrent * viewer = nullptr;
    bool held() const { return !own.t.empty(); }
    bool viewed() const { return held() && own.device_views; }
    bool copied() const { return held() && !own.device_views; }

    llama_rs_storage() = default;
    llama_rs_storage(const llama_rs_storage &) = delete;
    llama_rs_storage & operator=(const llama_rs_storage &) = delete;
    llama_rs_storage(llama_rs_storage && other) noexcept;
    llama_rs_storage & operator=(llama_rs_storage && other) noexcept;
    ~llama_rs_storage();
};

// her recurrent state: per layer, her row in every snapshot group (live group 0, then the rollback groups), and her
// cell's record
struct llama_rs_seq_blocks {
    bool                              has_state = false;
    llama_pos                         pos       = -1;
    uint32_t                          rs_idx    = 0;
    // under GDN replay her cell holds the inputs of her last ubatch's newest tokens for the next ubatch to replay: how many
    // (rs_pend), and the largest rollback that ubatch guarantees (rs_max); they travel with her rows
    uint32_t                          rs_pend   = 0;
    uint32_t                          rs_max    = 0;
    // the Core: her rows in her own storage, viewed by pointer (rows below stay empty)
    llama_rs_storage                  storage;
    // per entry of llama_memory_recurrent::persona_tensors() (per layer r, s, p, spk, spv, spgb): her rows in every snapshot
    // group, group-major; empty where the memory has no such tensor
    std::vector<llama_persona_rows>   rows;
};

// the byte geometry of this memory's rows, recorded once by persona_prepare from the memory's own tensors: a read of her
// file checks every length against it BEFORE allocating, so a truncated or foreign file is refused without sizing any
// buffer from what the file claims (Codex on CambrianTech/llama.cpp#155)
struct llama_persona_geometry {
    std::vector<size_t> rs_bytes; // per entry of the recurrent memory's persona_tensors(): bytes of her rows in every
                                  // snapshot group (0 where the memory has no such tensor)
};

// her identity travels with her blocks: the sequence her metadata is tagged with, and the layout of the memory they
// were prepared for (a fingerprint of layer count, stream size, row types and sizes, snapshot groups)
// Who a move is for: the persona and epoch whose token history the blocks belong to.
struct llama_persona_identity {
    uint64_t persona = 0;
    uint64_t epoch   = 0;
};

// what her last save or load moved: the receipt a swap reports, counted as queued (bytes, never estimated)
struct llama_persona_traffic {
    uint64_t kv        = 0; // attention rows copied
    uint64_t rs        = 0; // recurrent rows copied
    uint64_t kept_rows = 0; // attention rows a save did not copy: the stream still held them as she was loaded
    uint64_t waited    = 0; // backends this move waited on for her previous move's copies (0: they had landed)
    uint64_t move      = 0; // which of her moves this is (her blocks count them from 1): what its device time names
};

// Her indexer's pool layout as she left a slot (llama-persona-hybrid-idx.cpp): which of her cells make each pool, and
// the stale position pending on it, so a bind that finds her cells where they were regroups and re-pools nothing. Moved
// in and out by vector moves, so a commit allocates nothing; held only between her leaving a slot and binding again.
struct llama_persona_idx_layout {
    bool                                          held    = false;
    llama_pos                                     pos_min = 0;
    std::vector<std::pair<llama_pos, uint32_t>>   cells; // position and stream-local cell, sorted by position
    std::vector<uint32_t>                         pools;
    size_t                                        j_next  = 0;
    llama_pos                                     stale   = 0;

    void drop() {
        held = false;
        cells.clear();
        pools.clear();
    }
};

struct llama_persona_blocks {
    // what her last move left queued on the device (llama-persona-rows.h): declared first, so a move-assign settles it
    // before her old rows are replaced, and settled by the destructor before any row is freed
    llama_persona_pending  pending;
    // why her last file write or read failed (llama_persona_last_io_failure): written by those calls, which take her const
    mutable llama_persona_io_receipt io_failed { LLAMA_PERSONA_IO_NONE, 0 };
    // which check of her last file read refused her record (llama_persona_last_file_refusal); a literal, or null
    const char *           file_refused = nullptr;
    llama_seq_id           seq       = -1;
    // whose blocks these are: the owner of her token history when they were saved (persona + epoch), stamped by a
    // completed save and checked by every load, native or public, before anything is written; never retagged
    bool                   owned       = false;
    uint64_t               owner       = 0;
    uint64_t               owner_epoch = 0;

    bool belongs_to(const llama_persona_identity & who) const {
        return !owned || (owner == who.persona && owner_epoch == who.epoch);
    }
    uint64_t               rs_layout = 0;
    llama_persona_geometry geometry;
    llama_kv_stream_blocks kv;
    // the indexer's pooled keys (llama_memory_hybrid_idx: a third cache, attention-shaped): moved by the same verbs as
    // her attention, so her next ubatch finds every key she pooled. Unprepared (layout 0) in a memory without one.
    llama_kv_stream_blocks idx;
    // her indexer's pool layout and its pending stale position (llama-persona-hybrid-idx.cpp), kept with her so a bind
    // that finds her cells where they were regroups and re-pools nothing; none until she leaves a slot with one, and
    // dropped whenever her rows are replaced (the M5, 2026-12-21: a first step past 200k ran 94 ms against 40 regrouping
    // and re-pooling every block she had)
    llama_persona_idx_layout idx_layout;
    llama_rs_seq_blocks    rs;
    llama_persona_traffic  moved; // her last move's copies (reset as each save or load begins)
    uint64_t               moves = 0; // her moves so far

    llama_persona_blocks() = default;
    llama_persona_blocks(llama_persona_blocks &&) noexcept = default;
    llama_persona_blocks & operator=(llama_persona_blocks &&) noexcept = default;
    ~llama_persona_blocks() { pending.settle(); }
};

// which of her attention-shaped blocks a KV cache moves: her attention, or the indexer's pooled keys
enum class llama_kv_part { attention, indexer };

inline llama_kv_stream_blocks & llama_kv_part_of(llama_persona_blocks & b, llama_kv_part part) {
    return part == llama_kv_part::indexer ? b.idx : b.kv;
}

inline const llama_kv_stream_blocks & llama_kv_part_of(const llama_persona_blocks & b, llama_kv_part part) {
    return part == llama_kv_part::indexer ? b.idx : b.kv;
}

// where a load puts her, reserved by the check phase: the attention stream, the recurrent cell, and the cell's
// sequence-set node (built in the check phase so the commit inserts it without allocating)
// The rows a stream takes from another's below a head, by copy: the donor's cells in position order (`src`), the cells
// they land in (`dst`), and their positions and tokens as one cells object carrying the donor's sequence.
struct llama_kv_share_rows {
    struct run { uint32_t src, dst, count; }; // one physical run of the donor's cells and where it lands
    std::vector<uint32_t> src, dst;
    std::vector<run>      runs; // found once, at the check: every layer's K and V copy the same runs
    llama_kv_cells        cells;
    // whole pages below the head read where the donor holds them, never copied (llama-kv-cache-fork.cpp): how many,
    // decided at the check; the wrappers over them, made before any copy and installed only at the publish
    uint32_t                          borrow = 0;
    llama_kv_storage::llama_kv_borrow lent;
};

struct llama_persona_slot {
    uint32_t                          stream = 0;
    int32_t                           cell   = -1;
    std::set<llama_seq_id>::node_type node;
    std::vector<uint32_t>             pool_cells; // a unified pool: the free cells her page-in writes, one per row
    // a head shared between streams (llama-kv-cache-share-streams.cpp): the donor's rows below it and where they land,
    // gathered at the check so the commit allocates nothing; the attention's, then the sparse-attention indexer's
    llama_kv_share_rows               share, share_idx;
    llama_persona_pending *           pending = nullptr; // the owner of the copies the commit queues
    bool                              refused = false;   // the device refused a row copy: nothing of hers was published
};

enum class llama_persona_move {
    done,
    unsupported,        // this memory has no persona move
    no_such_stream,     // stream out of range, or the cache is unified (one stream holds every sequence)
    transposed_v,       // V is stored transposed (flash attention off): her V rows are not contiguous
    stream_not_empty,   // a load requires an empty stream
    cells_not_prepared, // her blocks do not hold an empty, stream-sized cells object (persona_prepare once)
    layout_mismatch,    // her blocks do not match this memory's layers, row sizes or groups
    invalid_seq,        // sequence id out of range
    seq_holds_state,    // a load requires her sequence to hold no state
    shared_cell,        // her recurrent cell is shared with another sequence: not hers alone to move
    no_free_cell,       // no free recurrent cell, or not enough free cells in a unified pool, to load into
    wrong_persona,      // her blocks belong to another sequence (her metadata is tagged with it; never retagged)
    invalid_rollback,   // her rollback index exceeds this memory's snapshot groups
    wrong_owner,        // her blocks were saved by another persona or another epoch of her
    out_of_memory,      // growing or shrinking her token history failed to allocate; nothing changed
    no_empty_stream,    // a bind found no empty stream to place her in
    no_checkpoint,      // a rewind was asked of a checkpoint never taken
    checkpoint_ahead,   // a rewind was asked to a position past what she holds: a rewind never moves forward
    checkpoint_stale,   // her cells are not the lineage the checkpoint was taken from, or were cut at or below it since
    io_error,           // her blocks' file could not be written or read whole
    file_mismatch,      // her blocks' file is not hers or not this memory's (owner, epoch, layout, sizes): nothing was read
    rows_out,           // a page fault: rows of hers this needs are out of the pool (llama_persona_pool_fault names them)
    copy_refused,       // a head shared between streams: the device refused a row copy; her stream holds nothing of it
    lent,               // a cut, a record or a second share reaches rows in pages one stream reads of another's (llama-kv-cache-fork.cpp)
};

// A kept point's rows in the caller's memory (UNIFIED-PAGING.md, "A kept point is a block"): the tensors' rows lie one
// after another, each at this boundary, and the bytes between them are zero. One owner of the boundary, for the take
// that writes them there and the file read that lands them there.
constexpr size_t llama_persona_kept_align = 64;
inline size_t llama_persona_kept_span(size_t bytes) {
    return (bytes + llama_persona_kept_align - 1) / llama_persona_kept_align * llama_persona_kept_align;
}

// A copy of a bound persona at one of her positions, taken WITHOUT moving her: her recurrent rows (every snapshot
// group), her recurrent position and rollback index. Her attention KV is not copied: it stays in place, and a rewind
// cuts it back past the checkpoint's position. So a checkpoint costs her recurrent rows, never her KV (CONTINUUM-ENGINE
// 4.15: a request whose prefix matches her up to a stable boundary prefills only what follows it).
struct llama_persona_checkpoint_blocks {
    bool                taken     = false;
    llama_seq_id        seq       = -1;
    llama_pos           pos       = -1; // her last position held when taken (attention and recurrent agree)
    // whose it is (the persona and epoch it was taken for) and the lineage of the cells it was taken from: a rewind is
    // refused for another owner, or for cells that are not that lineage or were cut at or below `pos` since (a slot
    // reused by another mind, a restart, an eviction), so her rows are never spliced onto someone else's KV
    llama_persona_identity owner;
    uint64_t            lineage   = 0;
    llama_kv_cells::checkpoint_position mark;
    uint64_t            rs_layout = 0;
    llama_rs_seq_blocks rs;
};

const char * llama_persona_move_name(llama_persona_move m);
