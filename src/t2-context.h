// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// the context behind the C API, shared by the offline (transcribe2.cpp) and streaming (t2-stream.cpp) paths
#pragma once

#include "transcribe2.h"

#include "t2-align.h"
#include "t2-guard.h"
#include "t2-model.h"
#include "t2-tokenizer.h"

#include <cstdint>
#include <string>
#include <vector>

struct t2_segment {
    std::string          text;
    double               t0 = 0.0;
    double               t1 = 0.0;
    std::vector<int32_t> tokens; // generated tokens (no prompt, no eos)
    std::vector<float>   logprobs; // (transcribe2kr) per token, empty if unknown
    int                  flags = 0;
};

struct t2_context {
    t2_context_params cparams;
    t2_model          model;
    t2_vocab          vocab;
    t2_runtime        rt;

    // results of the last run
    std::string                text;
    std::vector<t2_segment>    segments;
    std::vector<t2_timed_word> words;
    std::vector<float>         word_logprob; // (transcribe2kr) parallel to words
    std::vector<int>           word_segment;
    std::vector<std::string>   unaligned;
    std::string                align_error;
    bool                       has_align_error = false;

    // (transcribe2kr) the hotwords of the last greedy run, for the next one with the same strings. The tokens are
    // made with `vocab`, which never changes after t2_init_from_file.
    t2_hot_list hot;

    // (transcribe2kr) abort polling for the current run
    bool (*abort_cb)(void *) = nullptr;
    void * abort_ud          = nullptr;
    bool   should_abort() const { return abort_cb && abort_cb(abort_ud); }

    // timings
    int64_t t_load_us = 0;
    int64_t t_mel_us  = 0;
    int64_t t_full_us = 0;
    int     n_full    = 0;
    double  audio_s   = 0.0;
};

bool t2_is_auto_language(const char * lang);

// decoder prompt: ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|mode|> <|lang|unklang|>
// `language_out` is the language code, empty for automatic detection
bool t2_build_prompt(t2_context * ctx, const char * language, enum t2_transcript_mode mode,
                     std::vector<int32_t> & prompt, std::string & language_out);

// First maximum in one nonempty row of decoder logits, including ties.
int32_t t2_greedy_token(const float * logits, int n_vocab);

struct t2_beam_candidate {
    float   score;
    int32_t beam;
    int32_t token;
};

// Top 2*N continuations across N beams, ordered by score then by (beam, token).
std::vector<t2_beam_candidate> t2_beam_candidates(const float * logits, int n_vocab,
                                                  const std::vector<float> & running_scores, int n_threads);

// greedy decoding of n_seq sequences (decoder slots 0 .. n_seq-1) that all start with `prompt`
int t2_greedy_decode(t2_context * ctx, const std::vector<int32_t> & prompt, int max_length, int n_seq,
                     const std::vector<bool> & skip, std::vector<std::vector<int32_t>> & generated);
