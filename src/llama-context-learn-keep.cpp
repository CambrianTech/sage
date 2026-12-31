// Continuum (IN-PROCESS-LEARNING.md, "Across a stop"): an open tiled walk kept over a stop, and resumed.
//
// What a walk's reverse tiles produce is its gradient so far: the K/V and recurrent-state accumulator of the run
// being walked, the adapter's accumulated gradient, the loss sums, and the frontier (which run, which tiles of it are
// trained). Everything else a walk holds is its forward: shadow decodes and recurrent checkpoints, a function of the
// context, the adapter and the tile plan, cheap beside a reverse tile, and never read past the tile being trained (a
// reverse tile rewinds to its checkpoint and drops every later cell). So a stop keeps the gradient and the frontier,
// and the sequence is restored to its served prefix as for any cancel; the resumed walk decodes the runs before the
// frontier as served, replays the kept run's forward up to the frontier, adopts the gradient there and goes on.
//
// The bytes say only the walk's shape. Whether the model, the adapter's weights and the optimizer's moments are the
// ones the walk was kept under is its owner's to say: it keeps them with the walk.

#include "llama-context-learn-tiles.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-opt.h"

#include <cstring>

namespace {

constexpr uint32_t KEPT_MAGIC  = 0x54504b57; // "WKPT"
constexpr uint32_t KEPT_FORMAT = 2; // 2: a tile may be trained in part

struct kept_header {
    uint32_t magic;
    uint32_t format;
    uint64_t shape;        // the walk's shape (below): a kept walk resumes only in a walk of the same one
    uint64_t run;          // the run being walked
    uint64_t chunk;        // its tiles [chunk, j1) are trained
    uint32_t base;         // the accumulator's run base
    uint32_t state_ready;  // a recurrent-state gradient is carried across the frontier
    int32_t  period_index; // the optimizer's place in its period
    uint32_t cut;          // and this many rows of the tile before them, from its end
    uint64_t acc_bytes;    // 0: the run's reverse had not begun (earlier runs' gradient only)
    uint64_t grad_bytes;
    uint64_t result_bytes;
};

struct fnv {
    uint64_t h = 14695981039346656037ull;
    void bytes(const void * data, size_t n) {
        const auto * p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < n; ++i) { h = (h ^ p[i]) * 1099511628211ull; }
    }
    template <typename T> void value(T v) { bytes(&v, sizeof(v)); }
};

} // namespace

// Everything the gradient's meaning depends on inside the walk: the reply and its labels, where it sits, the tile
// plan with its exact marks, the horizon, and the accumulator's size (the model's layers and the run's length).
static uint64_t kept_shape(const llama_context::opt_tiles & t, llama_pos prefix, int32_t n_train, uint32_t horizon) {
    fnv f;
    f.value<int64_t>(prefix);
    f.value<int64_t>(n_train);
    f.value<uint32_t>(t.tile);
    f.value<uint32_t>(horizon);
    f.value<uint64_t>(t.tokens.size());
    f.bytes(t.tokens.data(), t.tokens.size() * sizeof(llama_token));
    f.bytes(t.labels.data(), t.labels.size() * sizeof(llama_token));
    const auto & plan = t.walk.plan;
    f.value<uint64_t>(plan.chunks.size());
    for (const auto & c : plan.chunks) {
        f.value<uint32_t>(c.c0);
        f.value<uint32_t>(c.n);
        f.value<uint32_t>(c.n_labels);
        f.value<uint32_t>(c.grad_from);
        f.value<uint8_t>(c.surrogate);
        f.value<uint8_t>(c.needed);
        f.value<uint8_t>(c.period_end);
        f.value<float>(c.loss_scale);
    }
    f.value<uint64_t>(plan.runs.size());
    for (const auto & r : plan.runs) {
        f.value<uint64_t>(r.j0);
        f.value<uint64_t>(r.j1);
    }
    f.value<uint64_t>(t.walk.acc.kept_bytes());
    return f.h;
}

// The frontier an open walk stands at between two units: the run, and how far down its reverse has come. A run whose
// forward is still going (or not begun) has no reverse tile done: its frontier is its end, with no accumulator.
static bool kept_frontier(const llama_context::opt_tiles & t, size_t & run, size_t & chunk, uint32_t & cut, bool & acc) {
    if (t.run >= t.walk.plan.runs.size()) {
        return false;
    }
    const llama_walk_run & r = t.walk.plan.runs[t.run];
    const bool reversing = t.reverse && !t.before;
    run   = t.run;
    chunk = reversing ? t.chunk : r.j1;
    cut   = reversing ? t.cut : 0;
    acc   = reversing && (t.chunk < r.j1 || t.cut > 0);
    return t.run > 0 || acc; // something was trained: an earlier run whole, or a tile of this one
}

// A keep or a resume that is refused says why and changes nothing: the walk goes on (or starts) as if it was never
// asked, so the reason is left for llama_opt_failure without the stop opt_fail asks of a step.
static bool kept_refused(std::string & failure, const std::string & why) {
    LLAMA_LOG_ERROR("%s: %s\n", __func__, why.c_str());
    failure = why;
    return false;
}

llama_opt_learn_keeps llama_context::opt_learn_keepable(size_t * bytes) {
    if (bytes != nullptr) { *bytes = 0; }
    // her sequence may be saved out (a walk parked between two units): nothing kept is on it
    if (!opt_reply || !opt_reply->tiles || opt_reply->restoring || !opt_reply->failure.empty()) {
        return LLAMA_OPT_LEARN_KEEP_NOTHING;
    }
    const auto & t = *opt_reply->tiles;
    if (t.kept.stands) {
        return LLAMA_OPT_LEARN_KEEP_STANDS; // no tile trained since it was resumed: what its owner holds is the walk
    }
    size_t run = 0, chunk = 0;
    uint32_t cut = 0;
    bool acc = false;
    const size_t grad = ggml_opt_period_size(opt_ctx);
    if (!kept_frontier(t, run, chunk, cut, acc) || grad == 0) {
        return LLAMA_OPT_LEARN_KEEP_NOTHING;
    }
    if (bytes != nullptr) {
        *bytes = sizeof(kept_header) + (acc ? t.walk.acc.kept_bytes() : 0) + grad + ggml_opt_result_size(opt_reply->result);
    }
    return LLAMA_OPT_LEARN_KEEP_NEW;
}

bool llama_context::opt_learn_keep(void * dst, size_t size) {
    size_t want = 0;
    if (dst == nullptr || opt_learn_keepable(&want) != LLAMA_OPT_LEARN_KEEP_NEW || want != size) {
        return kept_refused(opt_failure, "llama_opt_learn_keep: nothing to keep at this boundary, or not the size llama_opt_learn_keepable gave");
    }
    synchronize(); // the last unit's gradient is in memory before it is read
    const auto & s = *opt_reply;
    const auto & t = *s.tiles;
    size_t run = 0, chunk = 0;
    uint32_t cut = 0;
    bool acc = false;
    kept_frontier(t, run, chunk, cut, acc);
    kept_header head{};
    head.magic        = KEPT_MAGIC;
    head.format       = KEPT_FORMAT;
    head.shape        = kept_shape(t, s.prefix, s.n_train, opt_walk_horizon);
    head.run          = run;
    head.chunk        = chunk;
    head.cut          = cut;
    head.base         = t.walk.acc.run_base();
    head.state_ready  = acc && t.walk.acc.state_ready;
    head.acc_bytes    = acc ? t.walk.acc.kept_bytes() : 0;
    head.grad_bytes   = ggml_opt_period_size(opt_ctx);
    head.result_bytes = ggml_opt_result_size(s.result);
    auto * at = static_cast<uint8_t *>(dst) + sizeof(head);
    if (acc && !t.walk.acc.keep(at, head.acc_bytes)) {
        return kept_refused(opt_failure, "llama_opt_learn_keep: the walk's accumulator could not be read");
    }
    at += head.acc_bytes;
    if (!ggml_opt_period_keep(opt_ctx, at, head.grad_bytes, &head.period_index)) {
        return kept_refused(opt_failure, "llama_opt_learn_keep: the adapter's accumulated gradient could not be read");
    }
    at += head.grad_bytes;
    if (!ggml_opt_result_keep(s.result, at, head.result_bytes)) {
        return kept_refused(opt_failure, "llama_opt_learn_keep: the reply's loss sums could not be read");
    }
    memcpy(dst, &head, sizeof(head));
    return true;
}

bool llama_context::opt_learn_resume(const void * src, size_t size) {
    const auto refuse = [this](const std::string & why) {
        return kept_refused(opt_failure, "llama_opt_learn_resume: " + why);
    };
    if (!opt_reply || !opt_reply->tiles) {
        return refuse("begin the reply and give its tiles first");
    }
    auto & s = *opt_reply;
    auto & t = *s.tiles;
    if (s.cursor != 0 || s.restoring || t.run != 0 || !t.before || t.reverse || t.span_at < t.span_to || t.kept.pending) {
        return refuse("call it once, before the walk's first step");
    }
    kept_header head;
    if (src == nullptr || size < sizeof(head)) {
        return refuse("no kept walk in these bytes");
    }
    memcpy(&head, src, sizeof(head));
    if (head.magic != KEPT_MAGIC || head.format != KEPT_FORMAT) {
        return refuse("these bytes are not a kept walk of this format");
    }
    const size_t body = size - sizeof(head);
    if (head.acc_bytes > body || head.grad_bytes > body - head.acc_bytes
            || head.result_bytes != body - head.acc_bytes - head.grad_bytes) {
        return refuse("the kept walk is cut short");
    }
    if (head.shape != kept_shape(t, s.prefix, s.n_train, opt_walk_horizon)) {
        return refuse("the kept walk is of another reply, tile plan, horizon or model");
    }
    const auto & runs = t.walk.plan.runs;
    if (head.run >= runs.size()) {
        return refuse("the kept walk names a run this reply does not have");
    }
    const llama_walk_run & run = runs[head.run];
    const bool acc = head.acc_bytes != 0;
    const bool in_run = head.chunk > run.j0 && head.chunk <= run.j1 && head.cut < t.walk.plan.chunks[head.chunk - 1].n;
    if (acc ? (!in_run || (head.chunk == run.j1 && head.cut == 0) || head.acc_bytes != t.walk.acc.kept_bytes())
            : (head.chunk != run.j1 || head.cut != 0 || head.run == 0)) {
        return refuse("the kept walk's frontier is not in its run");
    }
    const auto * at = static_cast<const uint8_t *>(src) + sizeof(head);
    const uint8_t * kept_acc = at;
    at += head.acc_bytes;
    if (!ggml_opt_period_adopt(opt_ctx, at, head.grad_bytes, head.period_index)) {
        return refuse("this optimizer's period has begun, or its graphs are static: it cannot continue a kept one");
    }
    at += head.grad_bytes;
    if (!ggml_opt_result_adopt(s.result, at, head.result_bytes)) {
        ggml_opt_period_forget(opt_ctx);
        return refuse("the kept walk's loss sums are malformed");
    }
    t.kept.pending     = true;
    t.kept.stands      = true;
    t.kept.chunk       = head.chunk;
    t.kept.cut         = head.cut;
    t.kept.base        = head.base;
    t.kept.state_ready = head.state_ready != 0;
    t.kept.acc.assign(kept_acc, kept_acc + head.acc_bytes);
    // the runs before it were trained: they are decoded as served, with the context before the kept run
    t.run = head.run;
    return true;
}

// The replayed forward reached the kept frontier, and the accumulator was just cleared for this run: it takes the
// kept gradient instead, and the reverse goes on below the frontier. false: the kept gradient is not this run's.
bool llama_context::opt_tiles_adopt(opt_tiles & t, uint32_t run_base) {
    if (!t.kept.pending) {
        return true;
    }
    t.kept.pending = false;
    t.cut = t.kept.cut;
    bool ok = true;
    if (!t.kept.acc.empty()) {
        ok = t.kept.base == run_base && t.walk.acc.adopt(t.kept.acc.data(), t.kept.acc.size(), run_base, t.kept.state_ready);
    }
    t.kept.acc.clear();
    t.kept.acc.shrink_to_fit();
    return ok;
}

llama_opt_learn_keeps llama_opt_learn_keepable(llama_context * ctx, size_t * bytes) {
    if (ctx == nullptr) {
        if (bytes != nullptr) { *bytes = 0; }
        return LLAMA_OPT_LEARN_KEEP_NOTHING;
    }
    return ctx->opt_learn_keepable(bytes);
}
bool llama_opt_learn_keep(llama_context * ctx, void * dst, size_t size) { return ctx && ctx->opt_learn_keep(dst, size); }
bool llama_opt_learn_resume(llama_context * ctx, const void * src, size_t size) { return ctx && ctx->opt_learn_resume(src, size); }
