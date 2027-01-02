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

// (transcribe2kr) what hotwords and words are compared by: Hangul syllables split into jamo, ASCII lowercased,
// punctuation dropped
std::vector<uint32_t> t2_hot_letters(const std::string & s);

// (transcribe2kr) the hotwords of a context and what is made from them once. Everything here depends on the strings
// (and the tokens on the vocabulary, so a list belongs to one context).
struct t2_hot_list {
    std::vector<std::string>           words;
    std::vector<std::vector<uint32_t>> letters; // t2_hot_letters of every word
    std::vector<std::vector<int32_t>>  tokens;  // of every word, filled by the caller when first needed

    // Take the caller's list, without its NULL and empty strings. When it holds the same strings in the same
    // order as `words`, everything is kept; otherwise it is prepared anew, and `tokens` is emptied. True if anew.
    bool set(const char * const * hotwords, int n_hotwords);
};

// (transcribe2kr) is a word a near miss of a hotword (similar spelling; a word may carry a trailing particle), and
// is it already an exact match. Both are given by their t2_hot_letters.
bool t2_hot_near_miss(const std::vector<uint32_t> & word, const std::vector<uint32_t> & hot, bool & exact);

// merge a hotword-biased transcript into the plain one: only replacements whose new words contain a hotword
// and whose old words are near misses of it are taken; everything else stays as the plain decode had it
std::string t2_hot_merge(const std::string & plain, const std::string & biased, const t2_hot_list & hot,
                         int & n_changed);
