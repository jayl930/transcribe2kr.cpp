// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2kr.cpp Authors
//
// (transcribe2kr) repetition-loop detection and repair helpers for one decoded chunk
#pragma once

#include "t2-align.h"

#include <cstdint>
#include <string>
#include <vector>

struct t2_guard_params {
    int   word_run          = 5;    // the same word this many times in a row
    int   block_words       = 8;    // a block of this many words ...
    int   block_repeats     = 3;    // ... seen this many times
    int   tok_min_repeats   = 4;    // a token block repeated back to back this many times ...
    int   tok_min_span      = 12;   // ... spanning at least this many tokens (transcribe.cpp PR #153)
    float compression_ratio = 2.4f; // zlib ratio of the text (<= 0: off)
    float max_words_per_s   = 5.0f; // words per second inside any `density_window_s` window (<= 0: off)
    float density_window_s  = 3.0f;
};

// detection bits (also the public T2_SEG_* flags)
enum {
    T2_GUARD_WORD_RUN    = 1 << 0,
    T2_GUARD_BLOCK       = 1 << 1,
    T2_GUARD_TOKEN_REP   = 1 << 2,
    T2_GUARD_COMPRESSION = 1 << 3,
    T2_GUARD_DENSITY     = 1 << 4,
    T2_GUARD_LENGTH      = 1 << 5, // hit the token cap / max length
};

// text- and token-level checks (no timestamps needed)
int t2_guard_check_text(const t2_guard_params & gp, const std::vector<int32_t> & tokens, const std::string & text);

// timestamp-level check: too many words in a short window
int t2_guard_check_density(const t2_guard_params & gp, const std::vector<t2_timed_word> & words);

// zlib compression ratio of `text` (bytes / compressed bytes); 0 for short text
float t2_compression_ratio(const std::string & text);

// keep one copy of every block of tokens repeated back to back (>= 4 copies, or >= 3 copies spanning >= 12 tokens)
std::vector<int32_t> t2_guard_trim_tokens(const std::vector<int32_t> & tokens, std::vector<float> * logprobs);

// (transcribe2kr) hotwords: is `word` a near miss of `hot` (similar spelling, compared on Hangul jamo / lowercase
// characters; a word may carry a trailing particle), and is it already an exact match
bool t2_hot_near_miss(const std::string & word, const std::string & hot, bool & exact);

// merge a hotword-biased transcript into the plain one: only replacements whose new words contain a hotword
// and whose old words are near misses of it are taken; everything else stays as the plain decode had it
std::string t2_hot_merge(const std::string & plain, const std::string & biased, const std::vector<std::string> & hot,
                         int & n_changed);
