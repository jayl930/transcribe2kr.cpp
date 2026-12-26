// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2kr.cpp Authors
//
// (transcribe2kr) Silero VAD v6 (16 kHz) on the CPU, and the speech regions / transcription chunks
// built from its per-window speech probabilities. The model and the region rules follow
// silero-vad (MIT License, Copyright (c) 2020-present Silero Team); this is an independent
// C++ implementation. Weights: scripts/convert-silero-vad.py.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct t2_silero_model {
    // weights, f32, PyTorch layouts
    std::vector<float> stft;           // [258][256]
    std::vector<float> conv_w[4];      // reordered to [out][k][in]
    std::vector<float> conv_b[4];
    int                conv_in[4]  = { 129, 128, 64, 64 };
    int                conv_out[4] = { 128, 64, 64, 128 };
    int                conv_stride[4] = { 1, 2, 2, 1 };
    std::vector<float> w_ih, w_hh;     // [512][128]
    std::vector<float> b_gates;        // b_ih + b_hh, [512]
    std::vector<float> final_w;        // [128]
    float              final_b = 0.0f;

    bool load(const std::string & path, std::string & err);
};

static constexpr int T2_SILERO_WINDOW  = 512; // samples per probability (32 ms)
static constexpr int T2_SILERO_CONTEXT = 64;

// speech probability of each 512-sample window (the last one zero padded), as silero-vad computes
// it window by window with its recurrent state
std::vector<float> t2_silero_probs(const t2_silero_model & m, const float * x, int64_t n);

// what silero-vad carries from one window to the next, for audio that arrives piece by piece
struct t2_silero_stream {
    std::vector<float> context = std::vector<float>(T2_SILERO_CONTEXT, 0.0f); // end of the last window
    std::vector<float> h       = std::vector<float>(128, 0.0f);
    std::vector<float> c       = std::vector<float>(128, 0.0f);
    std::vector<float> rest;                                                  // samples short of a window
};

// speech probability of each window that `x` completes; the rest waits in `st`. Any split of the same
// audio gives the probabilities t2_silero_probs gives for all of it
std::vector<float> t2_silero_push(const t2_silero_model & m, t2_silero_stream & st, const float * x, int64_t n);

struct t2_vad_rules {
    float threshold      = 0.5f;
    float neg_threshold  = -1.0f; // < 0: max(threshold - 0.15, 0.01)
    int   min_speech_ms  = 250;
    int   min_silence_ms = 100;
    int   speech_pad_ms  = 30;
};

// speech regions in samples, as silero-vad's get_speech_timestamps (no maximum speech length)
std::vector<std::pair<int64_t, int64_t>> t2_vad_regions(const std::vector<float> & probs, int64_t n_samples,
                                                        int sample_rate, const t2_vad_rules & r);

// transcription chunks in samples: regions closer than bridge_s are joined, padded by pad_s, and
// packed together while the gap stays under max(bridge_s, 0.5) and the chunk under max_chunk_s
// (a longer single region is left whole: t2_full splits it at quiet points)
std::vector<std::pair<int64_t, int64_t>> t2_vad_chunks(const std::vector<std::pair<int64_t, int64_t>> & regions,
                                                       int64_t n_samples, int sample_rate, double bridge_s,
                                                       double pad_s, double max_chunk_s);
