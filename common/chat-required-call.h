#pragma once

// What a model may write between its reasoning and its tool calls.
//
// A caller that requires a call (tool_choice "required", or a named function) is owed one from
// the first token after the reasoning. Free text there is unbounded, so a model could answer in
// prose until its token limit and return no call at all (Qwen4-35B-A3B, 2026-12-24: 2 of 4
// required requests ended on length with no call, one after 1,500 tokens). When no call is
// required the content before one is parsed as content, as before.

#include "chat-peg-parser.h"

inline common_peg_parser common_chat_before_calls(common_chat_peg_builder & p, bool call_required,
                                                   const common_peg_parser & content) {
    return call_required ? p.eps() : p.content(content);
}
