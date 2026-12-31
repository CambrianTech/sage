// Continuum fork (CONTINUUM-ENGINE 4.14): a mind's KV moves through a context (save, load, bind, checkpoint, rewind)
// and their public seam, kept beside llama-context.cpp so upstream's context merges without touching it.
#include "llama-context.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-persona.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <new>
#include <stdexcept>
#include <vector>

llama_persona_move llama_context::persona_checkpoint(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out, const llama_persona_identity & who) {
    // Her buffers are reused take after take (no copy of the previous checkpoint). Any refused take, an unsupported
    // memory included, leaves no checkpoint at all, so a later rewind refuses (no_checkpoint) instead of restoring a
    // stale one (Codex on #153).
    out.taken = false;
    if (!memory) {
        return llama_persona_move::unsupported;
    }
    fences.before_cpu(seq_id, llama_device_access::reads); // her rows are copied out: the last work on her lands first
    const llama_persona_move checked = memory->persona_check_checkpoint(seq_id, out);
    if (checked != llama_persona_move::done) {
        return checked;
    }
    memory->persona_commit_checkpoint(seq_id, out);
    out.owner = who;
    out.taken = true;
    return llama_persona_move::done;
}

llama_persona_move llama_context::persona_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in, const llama_persona_identity & who) {
    if (!memory) {
        return llama_persona_move::unsupported;
    }
    if (in.taken && (in.owner.persona != who.persona || in.owner.epoch != who.epoch)) {
        return llama_persona_move::wrong_owner; // refused before anything is written
    }
    fences.before_cpu(seq_id, llama_device_access::writes); // her rows are written back after her queued work lands
    const llama_persona_move checked = memory->persona_check_rewind(seq_id, in);
    if (checked != llama_persona_move::done) {
        return checked; // refused before anything is written: she stays exactly as she was
    }
    memory->persona_commit_rewind(seq_id, in);
    return llama_persona_move::done;
}

// A kept point's rows in the caller's memory (UNIFIED-PAGING.md, "A kept point is a block"). The tensors' rows lie one
// after another in it, each at a 64-byte boundary; the handle views them only for the length of the call, so it holds
// her header and no pointer into a slab that may move after.
static const size_t persona_kept_align = 64;

static size_t persona_kept_span(size_t bytes) {
    return (bytes + persona_kept_align - 1) / persona_kept_align * persona_kept_align;
}

// View `at` as the checkpoint's rows, tensor by tensor. False, viewing nothing, unless `len` is exactly their bytes.
static bool persona_kept_bind(const std::vector<size_t> & spans, std::vector<llama_persona_rows> & rows, uint8_t * at, size_t len) {
    size_t total = 0;
    for (size_t bytes : spans) {
        total += persona_kept_span(bytes);
    }
    if (at == nullptr || len != total || (uintptr_t) at % persona_kept_align != 0) {
        return false;
    }
    rows.resize(spans.size());
    size_t off = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        rows[i].bind(at + off, spans[i]); // a checkpoint's rows queue no copies of their own: nothing to settle
        off += persona_kept_span(spans[i]);
    }
    return true;
}

// Whether every tensor's rows still view their span of `at`: a row that left for a buffer of its own was not kept.
static bool persona_kept_whole(const std::vector<size_t> & spans, const std::vector<llama_persona_rows> & rows, const uint8_t * at) {
    if (rows.size() != spans.size()) {
        return false;
    }
    size_t off = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (spans[i] > 0 && (!rows[i].bound() || rows[i].data() != at + off || rows[i].size() != spans[i])) {
            return false;
        }
        off += persona_kept_span(spans[i]);
    }
    return true;
}

// Whether a checkpoint's rows are buffers of its own (the ordinary take). Viewing the caller's memory through such a
// handle would free them, so a borrowed-rows call refuses it before it binds anything.
static bool persona_kept_owns(const std::vector<llama_persona_rows> & rows) {
    for (const llama_persona_rows & row : rows) {
        if (!row.bound() && (row.capacity() > 0 || !row.empty())) {
            return true;
        }
    }
    return false;
}

static void persona_kept_unbind(std::vector<llama_persona_rows> & rows) {
    for (llama_persona_rows & row : rows) {
        if (row.bound()) {
            row.unbind();
        }
    }
}

size_t llama_context::persona_checkpoint_rows_bytes() const {
    std::vector<size_t> spans;
    if (!memory || !memory->persona_checkpoint_spans(spans)) {
        return 0;
    }
    size_t total = 0;
    for (size_t bytes : spans) {
        total += persona_kept_span(bytes);
    }
    return total;
}

// The ordinary take, its rows written straight into `dst`: the take's own check reserves each tensor's rows at the
// size already viewed, which keeps the view, and its commit copies into it. `written` is `len` when `dst` received
// every row and 0 when she holds no recurrent state to keep. Anything else is refused and leaves no checkpoint: a row
// that silently went to a buffer of its own is never reported as kept.
llama_persona_move llama_context::persona_checkpoint_into(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out, const llama_persona_identity & who, uint8_t * dst, size_t len, size_t * written) {
    out.taken = false;
    *written = 0;
    std::vector<size_t> spans;
    if (!memory || !memory->persona_checkpoint_spans(spans)) {
        return llama_persona_move::unsupported;
    }
    if (!persona_kept_bind(spans, out.rs.rows, dst, len)) {
        return llama_persona_move::layout_mismatch;
    }
    const llama_persona_move took = persona_checkpoint(seq_id, out, who); // the commit's copies are synchronous: landed here
    const bool whole = took == llama_persona_move::done && out.rs.has_state && persona_kept_whole(spans, out.rs.rows, dst);
    const bool stateless = took == llama_persona_move::done && !out.rs.has_state;
    persona_kept_unbind(out.rs.rows);
    if (whole) {
        size_t off = 0;
        for (size_t bytes : spans) { // the bytes between tensors are part of what is kept and saved: never left as found
            const size_t span = persona_kept_span(bytes);
            memset(dst + off + bytes, 0, span - bytes);
            off += span;
        }
        *written = len;
        return llama_persona_move::done;
    }
    if (stateless) {
        return llama_persona_move::done; // a checkpoint with no rows: nothing was written, nothing is viewed
    }
    out.taken = false;
    return took != llama_persona_move::done ? took : llama_persona_move::layout_mismatch;
}

// The ordinary rewind, reading her rows from `src` (the extent `persona_checkpoint_into` wrote, pinned by the caller
// for this call). The writes back to her cells are synchronous, so `src` is not read after this returns.
llama_persona_move llama_context::persona_rewind_from(llama_seq_id seq_id, llama_persona_checkpoint_blocks & in, const llama_persona_identity & who, const uint8_t * src, size_t len) {
    std::vector<size_t> spans;
    if (!memory || !memory->persona_checkpoint_spans(spans)) {
        return llama_persona_move::unsupported;
    }
    if (!in.taken) {
        return llama_persona_move::no_checkpoint;
    }
    // Every refusal that can be known without her rows comes before the view: binding frees a buffer the handle owns,
    // so a refused call on a checkpoint of the ordinary take would otherwise destroy the checkpoint it refused.
    if (in.owner.persona != who.persona || in.owner.epoch != who.epoch) {
        return llama_persona_move::wrong_owner;
    }
    if (persona_kept_owns(in.rs.rows)) {
        return llama_persona_move::layout_mismatch; // its rows are its own: it rewinds by the ordinary rewind
    }
    if (!in.rs.has_state) { // taken with no recurrent state: `take_into` wrote nothing, so there is nothing to read
        return len == 0 ? persona_rewind(seq_id, in, who) : llama_persona_move::layout_mismatch;
    }
    if (!persona_kept_bind(spans, in.rs.rows, const_cast<uint8_t *>(src), len)) { // viewed to be read only
        return llama_persona_move::layout_mismatch;
    }
    const llama_persona_move moved = persona_rewind(seq_id, in, who);
    persona_kept_unbind(in.rs.rows);
    return moved;
}

// The share (llama-persona-share.cpp), reading the head's recurrent rows from `src` as `persona_rewind_from` does: a
// kept point's rows lie in an extent of the donor's slab, never in the checkpoint, so without this the only heads a
// lesson could take are the ones nobody keeps. Her recurrent cell is written before this returns, so `src` is not read
// after it; whose head she may take is the caller's to decide, as for the share.
llama_persona_move llama_context::persona_share_from(llama_seq_id donor, llama_seq_id her, llama_persona_checkpoint_blocks & head, const uint8_t * src, size_t len) {
    std::vector<size_t> spans;
    if (!memory || !memory->persona_checkpoint_spans(spans)) {
        return llama_persona_move::unsupported;
    }
    if (!head.taken) {
        return llama_persona_move::no_checkpoint;
    }
    if (persona_kept_owns(head.rs.rows)) {
        return llama_persona_move::layout_mismatch; // its rows are its own: it is shared by the ordinary share
    }
    if (!head.rs.has_state) { // taken with no recurrent state: there is nothing to read
        return len == 0 ? persona_share(donor, her, head) : llama_persona_move::layout_mismatch;
    }
    if (!persona_kept_bind(spans, head.rs.rows, const_cast<uint8_t *>(src), len)) { // viewed to be read only
        return llama_persona_move::layout_mismatch;
    }
    const llama_persona_move moved = persona_share(donor, her, head);
    persona_kept_unbind(head.rs.rows);
    return moved;
}

llama_persona_move llama_context::persona_prepare(llama_persona_blocks & blocks) const {
    return memory ? memory->persona_prepare(blocks) : llama_persona_move::unsupported;
}

llama_persona_move llama_context::persona_save(llama_seq_id seq_id, llama_persona_blocks & out, const llama_persona_identity & who) {
    if (!memory) {
        return llama_persona_move::unsupported;
    }
    persona_copies_ready();
    // only a save that reads her rows on the CPU waits, and only for the last work on her sequence
    fences.before_cpu(seq_id, memory->persona_save_access(seq_id, out));
    // the check may grow her host rows on the CPU: her copies still queued from her last move land first
    const uint64_t waits_before = out.pending.waits();
    out.pending.settle();
    out.moved = {};
    out.moved.waited = out.pending.waits() - waits_before;
    out.moved.move = ++out.moves;
    out.pending.begin(out.moved.move, true);
    const llama_persona_move checked = memory->persona_check_save(seq_id, out);
    if (checked != llama_persona_move::done) {
        return checked;
    }
    memory->persona_commit_save(seq_id, out);
    out.pending.seal(); // her copies are queued behind her work; the CPU waits for them only to read, grow or free her rows
    persona_moved();
    out.owned       = true; // a completed save stamps her blocks with her owner
    out.owner       = who.persona;
    out.owner_epoch = who.epoch;
    return llama_persona_move::done;
}

llama_persona_move llama_context::persona_load(llama_seq_id seq_id, uint32_t stream, llama_persona_blocks & in, const llama_persona_identity & who) {
    if (!memory) {
        return llama_persona_move::unsupported;
    }
    if (!in.belongs_to(who)) {
        return llama_persona_move::wrong_owner; // refused before anything is written
    }
    persona_copies_ready();
    // a pointer load writes nothing; a load by bytes from the CPU writes the stream's memory, which the stream's previous
    // occupant's queued work may still read, so it waits for all submitted work; a load queued on the device runs behind it
    fences.before_cpu_all(memory->persona_load_access(in));
    llama_persona_slot slot;
    in.moved = {};
    in.moved.move = ++in.moves;
    in.pending.begin(in.moved.move, false);
    const llama_persona_move checked = memory->persona_check_load(seq_id, stream, in, slot);
    if (checked != llama_persona_move::done) {
        return checked;
    }
    memory->persona_commit_load(seq_id, slot, in);
    in.pending.seal();
    persona_moved();
    return llama_persona_move::done;
}

// The copier is built from the context's backends, which exist only after its memory: once, before the first move.
void llama_context::persona_copies_ready() {
    if (persona_copier.built() || !memory) {
        return;
    }
    persona_copier.build(backends);
    memory->persona_copy_with(&persona_copier);
}

llama_persona_move llama_context::persona_bind(llama_seq_id seq_id, llama_persona_blocks & in, const llama_persona_identity & who) {
    if (!memory) {
        return llama_persona_move::unsupported;
    }
    uint32_t stream = 0;
    const llama_persona_move chosen = memory->persona_empty_stream(in, stream);
    if (chosen != llama_persona_move::done) {
        return chosen;
    }
    return persona_load(seq_id, stream, in, who);
}

// Continuum fork (CONTINUUM-ENGINE 4.14): the public seam of a persona's move (llama-persona-blocks.h); the persona
// object itself is in llama-persona.h.

// Her owner grows her history ahead of need, between acts: an append on the hot path only writes into it.
int32_t llama_persona_grow_tokens(llama_persona * persona, size_t more_tokens, size_t more_receipts) {
    return (int32_t) (persona->tokens->grow(more_tokens, more_receipts) ? llama_persona_move::done : llama_persona_move::out_of_memory);
}

// As she cools her owner gives back the room she does not hold; nothing she holds is dropped.
int32_t llama_persona_shrink_tokens(llama_persona * persona) {
    return (int32_t) (persona->tokens->shrink() ? llama_persona_move::done : llama_persona_move::out_of_memory);
}

llama_persona_append_receipt llama_persona_append(llama_persona * persona, const llama_persona_append_header * header,
                                                  const llama_token * delta, size_t n) {
    llama_persona_append_receipt out = { (int32_t) llama_persona_append_status::invalid, 0, 0, 0 };
    if (header == nullptr) {
        return out;
    }
    llama_persona_append_request h;
    h.persona    = header->persona;
    h.epoch      = header->epoch;
    h.seq        = header->seq;
    h.frontier   = header->frontier;
    h.request.hi = header->request_hi;
    h.request.lo = header->request_lo;
    const llama_persona_receipt r = persona->tokens->append(h, delta, n);
    out.status = (int32_t) r.status;
    out.seq    = r.seq;
    out.from   = r.from;
    out.to     = r.to;
    return out;
}

const llama_token * llama_persona_token_ids(const llama_persona * persona, uint64_t * n) {
    *n = persona->tokens->frontier();
    return persona->tokens->data();
}

const char * llama_persona_append_status_name(int32_t status) {
    return llama_persona_append_status_name((llama_persona_append_status) status);
}

llama_persona * llama_persona_init(llama_context * ctx, uint64_t persona_id, uint64_t epoch) {
    auto * persona = new (std::nothrow) llama_persona();
    if (persona == nullptr) {
        return nullptr;
    }
    persona->tokens.reset(new (std::nothrow) llama_persona_tokens(persona_id, epoch));
    if (persona->tokens == nullptr || ctx->persona_prepare(persona->blocks) != llama_persona_move::done) {
        delete persona;
        return nullptr;
    }
    return persona;
}

void llama_persona_free(llama_persona * persona) {
    delete persona;
}

// Her blocks move only under her owner (the persona and epoch of her token history): the native save stamps them,
// the native load and bind refuse blocks stamped by anyone else, so no path skips the check.
static llama_persona_identity identity_of(const llama_persona * persona) {
    return { persona->tokens->persona(), persona->tokens->epoch() };
}

// Her lived routing moves with her blocks (llama-routing-rows.h): out of the table at her save, into it at her load
// or bind, only when the move itself succeeded.
int32_t llama_persona_save(llama_context * ctx, llama_seq_id seq_id, llama_persona * persona) {
    const llama_persona_move moved = ctx->persona_save(seq_id, persona->blocks, identity_of(persona));
    if (moved == llama_persona_move::done) {
        persona->routing = ctx->routing_take(seq_id);
        ctx->opt_reply_left(seq_id, persona->tokens->persona(), persona->tokens->epoch()); // llama-context-learn-park.cpp
    }
    return (int32_t) moved;
}

int32_t llama_persona_load(llama_context * ctx, llama_seq_id seq_id, uint32_t stream, llama_persona * persona) {
    const llama_persona_move moved = ctx->persona_load(seq_id, stream, persona->blocks, identity_of(persona));
    if (moved == llama_persona_move::done) {
        ctx->routing_give(seq_id, std::move(persona->routing));
        ctx->opt_reply_returned(seq_id, persona->tokens->persona(), persona->tokens->epoch()); // llama-context-learn-park.cpp
    }
    return (int32_t) moved;
}

int32_t llama_persona_bind(llama_context * ctx, llama_seq_id seq_id, llama_persona * persona) {
    const llama_persona_move moved = ctx->persona_bind(seq_id, persona->blocks, identity_of(persona));
    if (moved == llama_persona_move::done) {
        ctx->routing_give(seq_id, std::move(persona->routing));
        ctx->opt_reply_returned(seq_id, persona->tokens->persona(), persona->tokens->epoch()); // llama-context-learn-park.cpp
    }
    return (int32_t) moved;
}

// Whose blocks these are, as stamped by the last completed save (false before any).
bool llama_persona_owner(const llama_persona * persona, uint64_t * persona_id, uint64_t * epoch) {
    if (!persona->blocks.owned) {
        return false;
    }
    *persona_id = persona->blocks.owner;
    *epoch      = persona->blocks.owner_epoch;
    return true;
}

llama_persona_checkpoint * llama_persona_checkpoint_init(void) {
    return new (std::nothrow) llama_persona_checkpoint();
}

void llama_persona_checkpoint_free(llama_persona_checkpoint * checkpoint) {
    delete checkpoint;
}

int32_t llama_persona_checkpoint_take(llama_context * ctx, llama_seq_id seq_id, uint64_t persona_id, uint64_t epoch, llama_persona_checkpoint * out) {
    return (int32_t) ctx->persona_checkpoint(seq_id, out->blocks, llama_persona_identity { persona_id, epoch });
}

int32_t llama_persona_checkpoint_rewind(llama_context * ctx, llama_seq_id seq_id, uint64_t persona_id, uint64_t epoch, const llama_persona_checkpoint * in) {
    return (int32_t) ctx->persona_rewind(seq_id, in->blocks, llama_persona_identity { persona_id, epoch });
}

size_t llama_persona_checkpoint_rows_bytes(const llama_context * ctx) {
    return ctx->persona_checkpoint_rows_bytes();
}

int32_t llama_persona_checkpoint_take_into(llama_context * ctx, llama_seq_id seq_id, uint64_t persona_id, uint64_t epoch, llama_persona_checkpoint * out, uint8_t * dst, size_t len, size_t * written) {
    return (int32_t) ctx->persona_checkpoint_into(seq_id, out->blocks, llama_persona_identity { persona_id, epoch }, dst, len, written);
}

int32_t llama_persona_checkpoint_rewind_from(llama_context * ctx, llama_seq_id seq_id, uint64_t persona_id, uint64_t epoch, llama_persona_checkpoint * in, const uint8_t * src, size_t len) {
    return (int32_t) ctx->persona_rewind_from(seq_id, in->blocks, llama_persona_identity { persona_id, epoch }, src, len);
}

int32_t llama_persona_share_from(llama_context * ctx, llama_seq_id donor, llama_seq_id her, llama_persona_checkpoint * head, const uint8_t * src, size_t len) {
    return (int32_t) ctx->persona_share_from(donor, her, head->blocks, src, len);
}

llama_pos llama_persona_checkpoint_pos(const llama_persona_checkpoint * checkpoint) {
    return checkpoint->blocks.taken ? checkpoint->blocks.pos : -1;
}

int32_t llama_persona_checkpoint_header_of(const llama_persona_checkpoint * checkpoint, llama_persona_checkpoint_header * out) {
    const llama_persona_checkpoint_blocks & c = checkpoint->blocks;
    if (!c.taken) {
        return (int32_t) llama_persona_move::no_checkpoint;
    }
    out->persona   = c.owner.persona;
    out->epoch     = c.owner.epoch;
    out->layout    = c.rs_layout;
    out->pos       = c.pos;
    out->rs_pos    = c.rs.pos;
    out->rs_idx    = c.rs.rs_idx;
    out->rs_pend   = c.rs.rs_pend;
    out->rs_max    = c.rs.rs_max;
    out->has_state = c.rs.has_state;
    return (int32_t) llama_persona_move::done;
}

// Her attention's storage and the indexer's pooled keys' (a memory without an indexer holds none there): one residency
// per page, so page `p` is her rows' run in both. Their pages are the same runs or the indexer holds none; anything else
// is refused (-2), never a page of one paired with a different run of the other.
namespace {
int32_t persona_page_count(const llama_persona * persona) {
    const uint32_t kv  = persona->blocks.kv.storage.page_count();
    const uint32_t idx = persona->blocks.idx.storage.page_count();
    if (kv != 0 && idx != 0 && kv != idx) {
        return -2;
    }
    return (int32_t) std::max(kv, idx);
}
} // namespace

int32_t llama_persona_pages(const llama_persona * persona, int32_t cap, uint64_t * bytes, bool * resident) {
    const int32_t n = persona_page_count(persona);
    if (n < 0 || cap < 0 || (cap > 0 && (bytes == nullptr || resident == nullptr))) {
        return n < 0 ? n : -3;
    }
    const llama_kv_storage & kv  = persona->blocks.kv.storage;
    const llama_kv_storage & idx = persona->blocks.idx.storage;
    for (int32_t p = 0; p < std::min(n, cap); ++p) {
        bytes[p]    = kv.page_bytes((uint32_t) p) + idx.page_bytes((uint32_t) p);
        resident[p] = kv.page_resident((uint32_t) p) && idx.page_resident((uint32_t) p);
    }
    return n;
}

int32_t llama_persona_set_pages_resident(llama_persona * persona, int32_t first, int32_t count, bool resident) {
    llama_kv_storage * parts[] = { &persona->blocks.kv.storage, &persona->blocks.idx.storage };
    if (!resident && std::any_of(std::begin(parts), std::end(parts), [](const llama_kv_storage * s) { return s->viewer != nullptr; })) {
        return -1;
    }
    const int32_t n = persona_page_count(persona);
    if (n < 0) {
        return n;
    }
    if (first < 0 || count < 0 || first > n || count > n - first) {
        return -3;
    }
    // A page another stream reads where it lies (llama-kv-cache-fork.cpp) stays resident, whole: a step reads it, and a
    // page is one unit in every storage of hers. It is not counted, so the pager reads back that it was not given.
    int32_t lent = 0;
    for (const llama_kv_storage * storage : parts) {
        lent = std::max(lent, resident ? 0 : (int32_t) storage->lent_end());
    }
    // a page counts once whichever of her storages it changed in: the indexer may hold none of a page her rows reach
    int32_t changed = 0;
    for (int32_t p = std::max(first, lent); p < first + count; ++p) {
        uint32_t here = 0;
        for (llama_kv_storage * storage : parts) {
            here += storage->set_pages_resident((uint32_t) p, 1, resident);
        }
        changed += here > 0;
    }
    return changed;
}

bool llama_context::last_graph_gpu(int64_t * busy_us, int64_t * span_us, int64_t * gap_us) const {
    for (const ggml_backend_ptr & backend : backends) {
        if (ggml_backend_last_graph_gpu(backend.get(), busy_us, span_us, gap_us)) {
            return true;
        }
    }
    return false;
}

void llama_context::profile_next_graph() {
    for (const ggml_backend_ptr & backend : backends) {
        ggml_backend_profile_next_graph(backend.get());
    }
}

int32_t llama_context::last_graph_ops(llama_op_time * out, int32_t cap) const {
    std::vector<ggml_backend_op_time> got((size_t) std::max(cap, 0));
    for (const ggml_backend_ptr & backend : backends) {
        const int n = ggml_backend_last_graph_ops(backend.get(), got.data(), cap);
        if (n > 0) {
            for (int i = 0; i < n; ++i) {
                out[i] = { ggml_op_name(got[i].op), got[i].gpu_us, got[i].kernels, got[i].groups, got[i].threads, got[i].again_us, got[i].rows, got[i].row_bytes, got[i].listed, got[i].variant };
            }
            return n;
        }
    }
    return 0;
}

void llama_profile_next_graph(llama_context * ctx) {
    ctx->profile_next_graph();
}

int32_t llama_last_graph_ops(const llama_context * ctx, llama_op_time * out, int32_t cap) {
    return ctx->last_graph_ops(out, cap);
}

bool llama_last_graph_gpu(const llama_context * ctx, int64_t * busy_us, int64_t * span_us, int64_t * gap_us) {
    return ctx->last_graph_gpu(busy_us, span_us, gap_us);
}

size_t llama_persona_reached_bytes(const llama_persona * persona) {
    return persona->blocks.kv.storage.reached_bytes() + persona->blocks.idx.storage.reached_bytes();
}

bool llama_persona_device_memory(const llama_persona * persona, size_t * working_set, size_t * allocated) {
    ggml_backend_dev_t dev = persona->blocks.kv.storage.dev;
    if (dev == nullptr || working_set == nullptr || !ggml_backend_dev_allocated(dev, allocated)) {
        return false;
    }
    size_t free = 0;
    ggml_backend_dev_memory(dev, &free, working_set);
    return true;
}

bool llama_context::recover() {
    bool recovered = true;
    for (auto & backend : backends) {
        recovered = ggml_backend_recover(backend.get()) && recovered;
    }
    ggml_backend_sched_reset(sched.get());
    return recovered;
}

bool llama_context::failed() const {
    for (const auto & backend : backends) {
        if (ggml_backend_failed(backend.get())) {
            return true;
        }
    }
    return false;
}

bool llama_context_failed(const llama_context * ctx) {
    return ctx != nullptr && ctx->failed();
}

bool llama_context_recover(llama_context * ctx) {
    return ctx != nullptr && ctx->recover();
}

bool llama_context_device_account(const llama_context * ctx, llama_device_account * out) {
    if (ctx == nullptr || out == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = nullptr;
    for (const auto & [buft, data] : ctx->memory_breakdown()) {
        ggml_backend_dev_t at = ggml_backend_buft_get_device(buft);
        if (at != nullptr && ggml_backend_dev_type(at) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            dev = at;
            break;
        }
    }
    llama_device_account account = {};
    if (dev == nullptr || !ggml_backend_dev_allocated(dev, &account.allocated)) {
        return false;
    }
    size_t free = 0;
    ggml_backend_dev_memory(dev, &free, &account.working_set);
    for (const auto & [buft, data] : ctx->memory_breakdown()) {
        if (ggml_backend_buft_get_device(buft) == dev) {
            account.model   += data.model;
            account.context += data.context;
            account.compute += data.compute;
        }
    }
    *out = account;
    return true;
}

size_t llama_persona_routing_bytes(const llama_persona * persona) {
    return persona->routing.bytes();
}

llama_persona_traffic_receipt llama_persona_last_move(const llama_persona * persona) {
    const auto & m = persona->blocks.moved;
    return { m.kv, m.rs, m.kept_rows, m.waited, m.move };
}

size_t llama_persona_take_move_times(const llama_persona * persona, llama_persona_move_time_receipt * out, size_t cap) {
    llama_persona_move_time got[8];
    size_t n = 0;
    while (n < cap) {
        const size_t k = persona->blocks.pending.take(got, std::min(cap - n, (size_t) 8));
        if (k == 0) {
            break;
        }
        for (size_t i = 0; i < k; ++i) {
            out[n + i] = { got[i].move, got[i].out, got[i].device_us, got[i].legs, got[i].timed };
        }
        n += k;
    }
    return n;
}

bool llama_persona_settle(const llama_persona * persona) {
    const uint64_t before = persona->blocks.pending.waits();
    persona->blocks.pending.settle();
    return persona->blocks.pending.waits() != before;
}

size_t llama_persona_checkpoint_bytes(const llama_persona_checkpoint * checkpoint) {
    // what its buffers hold allocated (capacity, not the last take's size): what the governor must count
    size_t bytes = 0;
    for (const auto & row : checkpoint->blocks.rs.rows) {
        bytes += row.capacity();
    }
    return bytes;
}

// the public statuses are the moves they name
static_assert((int32_t) llama_persona_move::done == LLAMA_PERSONA_STATUS_DONE, "llama_persona_status: done");
static_assert((int32_t) llama_persona_move::no_free_cell == LLAMA_PERSONA_STATUS_NO_FREE_CELL, "llama_persona_status: no_free_cell");
static_assert((int32_t) llama_persona_move::rows_out == LLAMA_PERSONA_STATUS_ROWS_OUT, "llama_persona_status: rows_out");
static_assert((int32_t) llama_persona_move::lent == LLAMA_PERSONA_STATUS_LENT, "llama_persona_status: lent");

const char * llama_persona_status_name(int32_t status) {
    return llama_persona_move_name((llama_persona_move) status);
}

// A move by pointer leaves every built graph's KV views at addresses the stream no longer owns, so none is reused:
// the next decode builds against the stream's new storage (the same reset a memory update takes, llama-context.cpp).
void llama_context::persona_moved() {
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
}

uint64_t llama_get_graphs_submitted(const llama_context * ctx) {
    return ctx->device_fences().newest();
}

size_t llama_persona_storage_bytes(const llama_context * ctx) {
    const llama_memory_t memory = llama_get_memory(ctx);
    return memory ? memory->persona_storage_bytes() : 0;
}

uint32_t llama_persona_page_rows(const llama_context * ctx) {
    const llama_memory_t memory = llama_get_memory(ctx);
    return memory ? memory->persona_page_rows() : 0;
}

uint32_t llama_persona_pool_free_cells(const llama_context * ctx) {
    const llama_memory_t memory = llama_get_memory(ctx);
    return memory ? memory->persona_pool_free_cells() : 0;
}

bool llama_persona_pool_set_rows(llama_context * ctx, uint32_t rows) {
    return ctx->persona_pool_set_rows(rows);
}

// A paged cache reserves its worst-case graph at the rows its minds have reached (llama-kv-cache-pages.cpp): a step
// that reached past them retakes the reserve, whole pages wider, after its memory is applied and before its graph is
// built, so the scheduler never meets a graph larger than it holds (it would retake it at that one step's width, again
// at each 256-row pad).
void llama_context::persona_reserve_grow() {
    if (memory && memory->persona_reserve_outgrown()) {
        sched_need_reserve = true;
        sched_reserve();
    }
}

// The worst-case graph is reserved at a mind's rows (llama_kv_cache::persona_pool_reserve_rows), so more rows than
// it was last reserved for retakes it here, before this returns: what the context holds is then true for whoever
// reads memory next (an admission check), not only after a first decode. Fewer needs nothing (an upper bound).
// false with the rows kept when the retake could not be allocated: the next decode tries again and says why.
bool llama_context::persona_pool_set_rows(uint32_t rows) {
    if (!memory) {
        return false;
    }
    const uint32_t before = memory->persona_pool_rows();
    if (!memory->persona_pool_set_rows(rows)) {
        return false;
    }
    sched_need_reserve = sched_need_reserve || rows > before;
    try {
        sched_reserve();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: the reserve at %u rows was not taken: %s\n", __func__, rows, err.what());
        sched_need_reserve = true;
        return false;
    }
    return true;
}

// The minds one step carries. The worst-case graph was reserved for every sequence of the context in one ubatch,
// each at her full rows: on Metal with a Q4_0 pool of 4 x 262,144 that is 20,488 MiB of compute against a stream's
// 3,218, and 6,658 at one mind a step (Fable, the M5, 2026-12-10 17:36Z). How many minds step together is the
// lane's choice by its cost model, so its owner says it here and says it again when it changes; more than before
// retakes the reserve before this returns, as for rows. A reserve never shrinks, so the owner says the minds BEFORE
// the rows at a start (the reserve is one pad of rows then, and the rows' retake is taken at this width): said after,
// the rows were already reserved for every sequence (Fable, the M5, 17:58Z: 5,307 MiB either way, 2,997 said first).
bool llama_context::persona_pool_set_minds(uint32_t minds) {
    if (!memory || !memory->persona_pooled() || minds == 0 || minds > cparams.n_seq_max) {
        return false; // not a pool, or no such number of minds
    }
    const uint32_t before = persona_pool_reserve_seqs();
    persona_pool_minds = minds;
    sched_need_reserve = sched_need_reserve || minds > before;
    try {
        sched_reserve();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: the reserve for %u minds a step was not taken: %s\n", __func__, minds, err.what());
        sched_need_reserve = true;
        return false;
    }
    return true;
}

// The minds a step carries, said at creation (llama_context_params.n_seq_step), so the context's first reserve is
// taken at that width. Said only after, the creation reserve covered every sequence at her full rows, and a model whose
// attention scales with them could not be made at all: Qwen4 at a 1,048,576-cell pool with 20 sequences planned
// 75,156 MiB of Metal compute against 7,974 at one (llama-fit-params, the M5, 2026-12-11 22:0xZ); creation asked
// 78,803,302,016 bytes and was refused (21:23:29Z).
uint32_t llama_context::persona_pool_minds_at_creation(uint32_t n_seq_step, uint32_t n_seq_max) {
    return n_seq_step == 0 ? 0 : std::min(n_seq_step, n_seq_max);
}

uint32_t llama_context::persona_pool_reserve_seqs() const {
    return persona_pool_minds == 0 ? cparams.n_seq_max : std::min(persona_pool_minds, cparams.n_seq_max);
}

// A batch carrying more minds than its owner said step together is the caller's defect, answered before anything
// is computed: served, it would retake the reserve at a width nobody budgeted.
bool llama_context::persona_pool_refuses(const llama_batch_ext & batch) const {
    std::unordered_set<llama_seq_id> minds;
    for (const auto & token : batch.tokens) {
        minds.insert(token.seq_ids.begin(), token.seq_ids.end());
    }
    // a page fault: rows of hers this step attends to are out of the pool. Her owner reads the range
    // (llama_persona_pool_fault), brings it in and asks again; nothing was computed or written.
    for (const llama_seq_id seq_id : minds) {
        const llama_pos below = memory ? memory->persona_pool_out_below(seq_id) : 0;
        if (below > 0) {
            LLAMA_LOG_ERROR("%s: sequence %d has rows out of the pool below position %d\n", __func__, seq_id, below);
            return true;
        }
    }
    if (persona_pool_minds == 0 || minds.size() <= persona_pool_minds) {
        return false;
    }
    LLAMA_LOG_ERROR("%s: the batch carries %zu minds; the pool's owner said %u step together\n", __func__, minds.size(), persona_pool_minds);
    return true;
}

// Range moves take the same care as a whole save and load: her queued copies land before the CPU touches her rows,
// and the graphs built over the pool's cells are dropped after.
llama_persona_move llama_context::persona_pool_save_below(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & out) {
    if (!memory) {
        return llama_persona_move::unsupported;
    }
    persona_copies_ready();
    fences.before_cpu(seq_id, memory->persona_save_access(seq_id, out));
    out.pending.settle();
    out.moved = {};
    out.moved.move = ++out.moves;
    out.pending.begin(out.moved.move, true);
    const llama_persona_move moved = memory->persona_pool_save_below(seq_id, pos, out);
    out.pending.seal();
    persona_moved();
    return moved;
}

llama_persona_move llama_context::persona_pool_load_from(llama_seq_id seq_id, llama_pos pos, llama_persona_blocks & in) {
    if (!memory) {
        return llama_persona_move::unsupported;
    }
    persona_copies_ready();
    fences.before_cpu_all(memory->persona_load_access(in));
    in.pending.settle();
    in.moved = {};
    in.moved.move = ++in.moves;
    in.pending.begin(in.moved.move, false);
    const llama_persona_move moved = memory->persona_pool_load_from(seq_id, pos, in);
    in.pending.seal();
    persona_moved();
    return moved;
}

int32_t llama_persona_pool_save_below(llama_context * ctx, llama_seq_id seq_id, llama_pos pos, llama_persona * persona) {
    return (int32_t) ctx->persona_pool_save_below(seq_id, pos, persona->blocks);
}

int32_t llama_persona_pool_load_from(llama_context * ctx, llama_seq_id seq_id, llama_pos pos, llama_persona * persona) {
    return (int32_t) ctx->persona_pool_load_from(seq_id, pos, persona->blocks);
}

bool llama_persona_pool_fault(const llama_context * ctx, llama_seq_id seq_id, llama_pos * p0, llama_pos * p1) {
    const llama_memory_t memory = llama_get_memory(ctx);
    const llama_pos below = memory ? memory->persona_pool_out_below(seq_id) : 0;
    if (below <= 0 || p0 == nullptr || p1 == nullptr) {
        return false;
    }
    *p0 = 0; // dense attention reads every row: all of hers below `below`. A sparse memory narrows this later.
    *p1 = below;
    return true;
}

bool llama_persona_pool_set_minds(llama_context * ctx, uint32_t minds) {
    return ctx->persona_pool_set_minds(minds);
}

uint32_t llama_persona_pool_rows(const llama_context * ctx) {
    const llama_memory_t memory = llama_get_memory(ctx);
    return memory ? memory->persona_pool_rows() : 0;
}

int32_t llama_persona_storage_attach(llama_context * ctx, llama_persona * persona, void * base, size_t bytes) {
    const llama_memory_t memory = llama_get_memory(ctx);
    if (memory == nullptr) {
        return (int32_t) llama_persona_move::unsupported;
    }
    return (int32_t) memory->persona_attach_storage(persona->blocks, base, bytes);
}

bool llama_persona_storage_viewable(const llama_context * ctx) {
    const llama_memory_t memory = llama_get_memory(ctx);
    return memory && memory->persona_storage_viewable();
}
