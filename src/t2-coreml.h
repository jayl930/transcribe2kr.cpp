// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// (transcribe2kr) The conformer blocks on the Apple Neural Engine, from the models written by
// scripts/convert-coreml-encoder.py. The rest of the encoder (final norm, cross-attention K/V, alignment
// heads) and the decoder stay in ggml.

#pragma once

#include "t2-common.h"

#include <functional>
#include <vector>

struct t2_hparams;
struct t2_coreml;

// Residuals [n_enc][n_enc_state] of one chunk, computed outside ggml.
struct t2_enc_taps {
    std::vector<float> last, ts, bnd; // after the last block, hp.ts_layer and hp.bnd_layer
};

// One chunk of a group, see t2_coreml_encode.
struct t2_coreml_chunk {
    const float * mel;
    int           n_frames, n_enc;
    t2_enc_taps * taps;
};

#ifdef T2_COREML

// Load the models of a converted folder. The first load of a model on a Mac takes long (Core ML compiles it
// for the Neural Engine and caches the result). nullptr, with a warning, when they cannot be used.
// rolling: keep no part loaded between runs, see t2_context_params.coreml_rolling.
t2_coreml * t2_coreml_load(const char * dir, bool rolling);
void        t2_coreml_free(t2_coreml * cm);

// Whether the folder was converted from a model of these dimensions.
bool t2_coreml_matches(const t2_coreml * cm, const t2_hparams & hp);

// Run one chunk of [n_frames][n_mels] features with n_enc encoder frames. prepare_next, if any, runs on this
// thread while the chunk is computed and may overwrite mel. False when the chunk failed or does not fit:
// encode it with ggml instead. With a fallback, t2_coreml_usable turns false after repeated failures or slow runs.
bool t2_coreml_encode(t2_coreml * cm, const float * mel, int n_frames, int n_enc, t2_enc_taps & taps,
                      const std::function<void()> & prepare_next);
bool t2_coreml_usable(const t2_coreml * cm);

// Whether the model file has the encoder that ggml would run instead. Without one Core ML stays in use however it
// does: a slow run still gives its result, and the next may work again.
void t2_coreml_set_fallback(t2_coreml * cm, bool has_encoder);

// Rolling: send all the chunks through each part before the next is loaded. Empty taps are left for those that
// don't fit, or for all when it failed: encode them one by one.
bool t2_coreml_rolling(const t2_coreml * cm);
void t2_coreml_encode_group(t2_coreml * cm, const std::vector<t2_coreml_chunk> & chunks);

// Length of the window a chunk of n_enc encoder frames runs in. Changing it between chunks costs about as much
// as a chunk, so encode those of one window together.
int t2_coreml_window(const t2_coreml * cm, int n_enc);

#else

inline t2_coreml * t2_coreml_load(const char *, bool) {
    T2_LOG_WARN("%s: built without T2_COREML, using the ggml encoder\n", __func__);
    return nullptr;
}
inline void t2_coreml_free(t2_coreml *) {}
inline bool t2_coreml_matches(const t2_coreml *, const t2_hparams &) { return false; }
inline bool t2_coreml_encode(t2_coreml *, const float *, int, int, t2_enc_taps &, const std::function<void()> &) {
    return false;
}
inline bool t2_coreml_usable(const t2_coreml *) { return false; }
inline void t2_coreml_set_fallback(t2_coreml *, bool) {}
inline bool t2_coreml_rolling(const t2_coreml *) { return false; }
inline void t2_coreml_encode_group(t2_coreml *, const std::vector<t2_coreml_chunk> &) {}
inline int  t2_coreml_window(const t2_coreml *, int) { return 0; }

#endif
