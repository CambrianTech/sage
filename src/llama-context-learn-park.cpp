// Continuum: a reply open between two tiles follows its mind.
//
// A tiled reply holds the Core one tile at a time (llama-context-learn-tiles.cpp). Between two tiles her sequence may
// be saved out so another mind decodes in the stream she left, and she may be bound back to ANY free sequence: which
// physical stream holds a mind is only her name while bound. Everything the reply keeps by sequence is therefore
// hers, not the stream's: the reply's own sequence, the walk's, and the pin of her lived routing. They leave the
// context at her save and take the sequence of her next bind, at the one owner of her move (llama_persona_save,
// llama_persona_bind, llama_persona_load), so no caller re-seats a reply by hand.
//
// What it prevents (the M5, 2026-12-25 19:22Z): a lesson's stream bound back to another sequence while its reply
// still named the first; the next tile decoded into the first sequence, where another mind's rows now were ("the
// tokens of sequence 0 in the input batch have inconsistent sequence positions"), and the seat was quarantined.
// And a quieter one: while she was away her pin still named the stream she left, so a mind bound there would have
// replayed routing at her positions.

#include "llama-context.h"

#include "llama-impl.h"

// Her save moved the reply's sequence out: the reply names no sequence, and her pin is lifted, until she returns.
void llama_context::opt_reply_left(llama_seq_id seq, uint64_t persona, uint64_t epoch) {
    if (!opt_reply || opt_reply->away.gone || opt_reply->seq != seq) {
        return;
    }
    auto & away   = opt_reply->away;
    away.gone     = true;
    away.persona  = persona;
    away.epoch    = epoch;
    away.pinned   = lived_routing.pin_n > 0 && lived_routing.pin_seq == seq;
    if (away.pinned) {
        lived_routing.pin_seq = -1; // no row of any sequence is pinned while she is away; the span is kept for her return
    }
    opt_reply->seq = -1;
    opt_reply_walk_seq(-1);
}

// She is bound to `seq`: the reply, its walk and her pin are on it.
void llama_context::opt_reply_returned(llama_seq_id seq, uint64_t persona, uint64_t epoch) {
    if (!opt_reply || !opt_reply->away.gone || opt_reply->away.persona != persona || opt_reply->away.epoch != epoch) {
        return;
    }
    opt_reply->seq = seq;
    opt_reply_walk_seq(seq);
    if (opt_reply->away.pinned) {
        lived_routing.pin_seq = seq;
    }
    opt_reply->away = {};
}

// A step while its mind is away has no sequence to decode into: said by its own status (LLAMA_OPT_LEARN_AWAY), and the
// reply stays open for her return. FAILED keeps its one meaning, a reply that has ended.
bool llama_context::opt_reply_is_away() {
    if (!opt_reply || !opt_reply->away.gone) {
        return false;
    }
    opt_failure = "llama_opt_learn_step: the reply's mind is saved out: bind her before her next tile";
    LLAMA_LOG_ERROR("%s\n", opt_failure.c_str());
    return true;
}

// A drain while she is away ends the reply here. A drained reply only restores her served tail, and there is no
// sequence to restore: her owner empties what she holds past her served prefix, or re-prefills it, when it binds her
// again. What ends is everything the context kept for the reply: the gradient its tiles accumulated (never applied;
// moments and committed updates stay), the tiles, the pin's span, and the optimizer's custody, so the next lesson on
// this context begins. A graph that already ran update nodes cannot be finished without her sequence: its effects are
// uncertain and its shadow is quarantined, as for any graph that fails.
bool llama_context::opt_reply_drained_away() {
    if (!opt_reply || !opt_reply->away.gone) {
        return false;
    }
    synchronize();
    if (opt_reply->graph_preparing) {
        ggml_opt_alloc_cancel(opt_ctx);
    } else if (opt_reply->graph_meta) {
        opt_failure = "a reply was drained while its mind was saved out, mid-graph; parameter effects uncertain; shadow quarantined";
        LLAMA_LOG_ERROR("%s\n", opt_failure.c_str());
        opt_shadow_quarantine();
    }
    if (!opt_reply->restoring) {
        ggml_opt_reset(opt_ctx, false);
    }
    cparams.training    = false;
    cparams.walk_active = false;
    opt_reply.reset();
    clear_pin();
    return true;
}

bool llama_opt_learn_open(const llama_context * ctx) {
    return ctx->opt_reply != nullptr;
}
