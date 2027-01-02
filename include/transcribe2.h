// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// transcribe2.cpp — C/C++ inference for Cohere Transcribe 2 (cohere_asr_v2)
//
// transcribe2kr.cpp: a Korean-focused fork (https://github.com/jayl930/transcribe2kr.cpp).
// Its additions to this header are marked "(transcribe2kr)".
//
// Typical use:
//
//     struct t2_context * ctx = t2_init_from_file("cohere-transcribe-2.0-nano-f16.gguf",
//                                                 t2_context_default_params());
//     struct t2_full_params p = t2_full_default_params();
//     p.language = "en";                 // NULL or "auto": let the model detect it
//     p.word_timestamps = true;
//     if (t2_full(ctx, p, pcm, n_samples) == 0) {
//         printf("%s\n", t2_full_get_text(ctx));
//         for (int i = 0; i < t2_full_n_words(ctx); ++i) { ... }
//     }
//     t2_free(ctx);
//
// Audio is 16 kHz mono float PCM in [-1, 1] (see t2_load_audio_file()).

#ifndef TRANSCRIBE2_H
#define TRANSCRIBE2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef T2_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef T2_BUILD
#            define T2_API __declspec(dllexport)
#        else
#            define T2_API __declspec(dllimport)
#        endif
#    else
#        define T2_API __attribute__((visibility("default")))
#    endif
#else
#    define T2_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define T2_SAMPLE_RATE 16000

struct t2_context;

enum t2_transcript_mode {
    T2_MODE_VERBATIM = 0, // keeps fillers ("uh") and repetitions
    T2_MODE_CLEAN    = 1, // removes them (dictation style)
};

enum t2_timestamps {
    T2_TIMESTAMPS_NONE     = 0,
    T2_TIMESTAMPS_CTC      = 1, // word timestamp (CTC) head only, 80 ms resolution
    T2_TIMESTAMPS_BOUNDARY = 2, // CTC head refined by the word boundary head, 10 ms resolution
};

enum t2_log_level {
    T2_LOG_LEVEL_ERROR = 0,
    T2_LOG_LEVEL_WARN  = 1,
    T2_LOG_LEVEL_INFO  = 2,
    T2_LOG_LEVEL_DEBUG = 3,
};

typedef void (*t2_log_callback)(enum t2_log_level level, const char * text, void * user_data);

struct t2_context_params {
    bool use_gpu;    // use a GPU backend (Metal, CUDA, Vulkan, ...) when available
    int  gpu_device; // index among the GPU devices
    int  n_threads;  // CPU threads (<= 0: number of performance cores)
    bool flash_attn; // use flash attention where the backend supports it
    int  n_batch;    // audio chunks decoded in parallel (<= 0: 8)
    // (transcribe2kr) optional folder written by scripts/convert-coreml-encoder.py from the same checkpoint:
    // runs the encoder on the Apple Neural Engine. Chunks it cannot run, or all of them when the folder cannot
    // be used, go to the usual encoder. macOS prepares the models on the first load, which takes about a
    // minute, and again when the folder moves or the program or macOS is updated. Needs macOS 15.
    // A model file written with `transcribe2-quantize ... --no-encoder` has no usual encoder: it needs this
    // folder, and a chunk Core ML cannot run fails instead of going to the GPU.
    const char * coreml_encoder;
    // (transcribe2kr) load each part of coreml_encoder for every run and let it go after it, instead of keeping
    // all of them: about 2 GB less wired memory, for about 0.15 s more per run and more CPU work. t2_full with
    // the loop guard or another option of the fork sends a batch of chunks through each part, so a long file
    // takes no longer. The results are the same.
    bool coreml_rolling;
};

typedef void (*t2_progress_callback)(struct t2_context * ctx, int progress /* 0-100 */, void * user_data);
// called after each audio chunk is transcribed; return false to abort
typedef bool (*t2_segment_callback)(struct t2_context * ctx, int i_segment, void * user_data);
// (transcribe2kr) polled before every encoder run and decoder step; return true to stop now.
// t2_full() then returns T2_ERR_ABORTED and keeps no results.
typedef bool (*t2_abort_callback)(void * user_data);
#define T2_ERR_ABORTED (-10)

struct t2_full_params {
    const char *            language;        // ISO 639-1 code ("en", "zh", ...) or NULL / "auto"
    enum t2_transcript_mode transcript_mode;
    enum t2_timestamps      timestamps;
    int                     max_length;      // max decoder length incl. the prompt (<= 0: model default, 512)
    int                     beam_size;       // <= 1: greedy decoding (the official default), else beam search
    float                   length_penalty;  // beam search: score / generated_length^length_penalty (1.0)
    bool                    dither;          // feature-extractor dither, as transformers does (deterministic)
    int                     n_threads;       // <= 0: context default

    t2_progress_callback progress_callback;
    void *               progress_user_data;
    t2_segment_callback  segment_callback;
    void *               segment_user_data;

    // ---- transcribe2kr additions (greedy decoding only) ----
    bool           loop_guard;              // detect repetition loops per chunk and repair them (false)
    float          guard_compression_ratio; // zlib ratio of a chunk's text above this = loop (2.4; <= 0: off)
    float          guard_max_words_per_s;   // words/s inside any 3 s window above this = loop (5.0; <= 0: off)
    int            guard_temperature_steps; // temperature fallback retries 0.2 apart (3: 0.2, 0.4, 0.6; 0: off)
    bool           guard_split;             // still looping: split the chunk at its quietest point near the
                                            // middle and transcribe both halves again (true)
    float          max_tokens_per_s;        // stop decoding a chunk at this many tokens per second of audio (0: off)
    unsigned int   seed;                    // temperature sampling seed (0)
    const double * chunk_bounds;            // optional caller-chosen chunks: n_chunk_bounds pairs (t0, t1) in
    int            n_chunk_bounds;          // seconds; audio outside them is skipped, longer ones are split
    const char * const * hotwords;          // optional words/names: where the plain transcript has a near miss
                                            // (similar spelling), the chunk is decoded again favouring them and
                                            // only those near misses are replaced (greedy only)
    int            n_hotwords;
    float          hotword_bias;            // log-prob reward for a whole hotword, spread over its tokens (8.0)
    t2_abort_callback abort_callback;       // optional: stop within one decoder step (see t2_abort_callback)
    void *            abort_user_data;
    bool           skip_logprobs;           // for a caller that reads no log-probabilities: don't compute them, the
                                            // *_logprob getters then return NAN; text, times and flags stay the
                                            // same (false)
};

// segment flags (transcribe2kr): what the loop guard detected and what it did
enum t2_segment_flag {
    T2_SEG_WORD_RUN    = 1 << 0,  // the same word >= 5 times in a row
    T2_SEG_BLOCK       = 1 << 1,  // an 8-word block seen >= 3 times
    T2_SEG_TOKEN_REP   = 1 << 2,  // a token block repeated back to back >= 4 times over >= 12 tokens
    T2_SEG_COMPRESSION = 1 << 3,  // text compresses too well
    T2_SEG_DENSITY     = 1 << 4,  // too many words per second
    T2_SEG_LENGTH      = 1 << 5,  // hit the token cap or the max length
    T2_SEG_TEMPERATURE = 1 << 8,  // repaired by temperature fallback
    T2_SEG_SPLIT       = 1 << 9,  // this segment is half of a chunk that was split and redone
    T2_SEG_TRIMMED     = 1 << 10, // repeats were cut down to one copy (the speech under them may be lost)
    T2_SEG_HOTWORD     = 1 << 11, // a near miss of a hotword was replaced by it
};

T2_API struct t2_context_params t2_context_default_params(void);
T2_API struct t2_full_params    t2_full_default_params(void);

// Metal on Apple silicon may map the GGUF directly. Keep the file contents
// unchanged until t2_free. To update a model, replace the file atomically.
// Metal contexts with multiple decoder slots allocate their KV caches on
// demand. A later transcription can fail if the caches cannot grow.
T2_API struct t2_context * t2_init_from_file(const char * path_model, struct t2_context_params params);
T2_API void                t2_free(struct t2_context * ctx);

// Transcribe 16 kHz mono PCM. Audio longer than ~30 s is split at quiet points into chunks
// (each <= 35 s) that are transcribed independently and joined. Returns 0 on success.
T2_API int t2_full(struct t2_context * ctx, struct t2_full_params params, const float * samples, int n_samples);

// Forced alignment: time the words of `text` (which should cover all the speech) on the audio.
// The results are read with the t2_full_* word getters. Returns 0 on success.
T2_API int t2_align(struct t2_context * ctx, struct t2_full_params params, const float * samples, int n_samples,
                    const char * text);

// ---- results of the last t2_full() / t2_align() ----

T2_API const char * t2_full_get_text(struct t2_context * ctx); // the whole transcript

// one segment per audio chunk
T2_API int          t2_full_n_segments(struct t2_context * ctx);
T2_API const char * t2_full_get_segment_text(struct t2_context * ctx, int i_segment);
T2_API double       t2_full_get_segment_t0(struct t2_context * ctx, int i_segment); // seconds
T2_API double       t2_full_get_segment_t1(struct t2_context * ctx, int i_segment);
T2_API int          t2_full_n_tokens(struct t2_context * ctx, int i_segment);      // generated tokens (no prompt)
T2_API int          t2_full_get_token_id(struct t2_context * ctx, int i_segment, int i_token);
// (transcribe2kr) log-probability of each generated token (greedy decoding without skip_logprobs; NAN otherwise),
// their mean per segment, the guard flags of a segment, and whether a person should check it (any loop was detected)
T2_API float        t2_full_get_token_logprob(struct t2_context * ctx, int i_segment, int i_token);
T2_API float        t2_full_get_segment_avg_logprob(struct t2_context * ctx, int i_segment);
T2_API int          t2_full_get_segment_flags(struct t2_context * ctx, int i_segment);
T2_API bool         t2_full_get_segment_needs_review(struct t2_context * ctx, int i_segment);

// words with timestamps (when params.timestamps != T2_TIMESTAMPS_NONE)
T2_API int          t2_full_n_words(struct t2_context * ctx);
T2_API const char * t2_full_get_word_text(struct t2_context * ctx, int i_word);
T2_API double       t2_full_get_word_t0(struct t2_context * ctx, int i_word); // seconds
T2_API double       t2_full_get_word_t1(struct t2_context * ctx, int i_word);
// (transcribe2kr) mean token log-probability of a word (NAN with skip_logprobs, or if its tokens could not be
// matched) and its segment
T2_API float        t2_full_get_word_avg_logprob(struct t2_context * ctx, int i_word);
T2_API int          t2_full_get_word_segment(struct t2_context * ctx, int i_word);
// words that could not be aligned (e.g. text past the end of the audio in t2_align)
T2_API int          t2_full_n_unaligned_words(struct t2_context * ctx);
T2_API const char * t2_full_get_unaligned_word_text(struct t2_context * ctx, int i);
T2_API const char * t2_full_get_alignment_error(struct t2_context * ctx); // NULL if none

// ---- (transcribe2kr) Silero VAD v6 ----
//
// Speech regions from Silero VAD (16 kHz model, CPU), and transcription chunks built from them
// to pass as t2_full_params.chunk_bounds so silence is never decoded. Weights:
// scripts/convert-silero-vad.py (Silero VAD is MIT licensed).
//
//     struct t2_silero * vad = t2_silero_init("silero-vad-v6.gguf");
//     double * bounds = NULL;
//     int n = t2_silero_chunks(vad, pcm, n_samples, t2_vad_default_params(), &bounds);
//     p.chunk_bounds = bounds; p.n_chunk_bounds = n;   // n == 0: no speech
//     t2_full(ctx, p, pcm, n_samples);
//     t2_vad_free(bounds);

struct t2_silero;

struct t2_vad_params {
    float  threshold;      // speech probability that starts speech (0.3)
    float  neg_threshold;  // ... and below which it ends (< 0: threshold - 0.15)
    int    min_speech_ms;  // shorter speech is dropped (250)
    int    min_silence_ms; // silence that ends speech (100)
    int    speech_pad_ms;  // padding of each region (30)
    double bridge_s;       // chunks: regions closer than this are joined (2.0)
    double pad_s;          // chunks: extra padding of the joined regions (0.25)
    double max_chunk_s;    // chunks: regions are packed together up to this length (35)
};

T2_API struct t2_vad_params t2_vad_default_params(void);

T2_API struct t2_silero * t2_silero_init(const char * path_model); // NULL on error
T2_API void               t2_silero_free(struct t2_silero * vad);

// speech probability of each 32 ms (512-sample) window; returns the count (< 0 on error),
// *probs is released with t2_vad_free()
T2_API int t2_silero_probs(struct t2_silero * vad, const float * samples, int n_samples, float ** probs);
// speech regions: returns the count (< 0 on error), *bounds holds (t0, t1) pairs in seconds
T2_API int t2_silero_regions(struct t2_silero * vad, const float * samples, int n_samples,
                             struct t2_vad_params params, double ** bounds);
// transcription chunks for t2_full_params.chunk_bounds: count (< 0 on error), (t0, t1) pairs in seconds
T2_API int t2_silero_chunks(struct t2_silero * vad, const float * samples, int n_samples,
                            struct t2_vad_params params, double ** bounds);
T2_API void t2_vad_free(void * p);

// Audio that arrives piece by piece: one state per audio stream carries the model's memory between calls.
// Pushing the pieces gives the same probabilities as t2_silero_probs() on all of the audio, one for each
// 512-sample window that is complete; samples short of a window wait for the next push. States may share a
// t2_silero, also from different threads; it must outlive them. A state is used by one thread at a time.
struct t2_silero_state;

T2_API struct t2_silero_state * t2_silero_state_init(const struct t2_silero * vad); // NULL on error
T2_API void                     t2_silero_state_reset(struct t2_silero_state * state); // start of new audio
T2_API void                     t2_silero_state_free(struct t2_silero_state * state);
// returns the count (0 when no window is complete yet, < 0 on error), *probs is released with t2_vad_free()
T2_API int t2_silero_push(struct t2_silero_state * state, const float * samples, int n_samples, float ** probs);

// ---- streaming (real-time) transcription ----
//
// Cohere Transcribe 2 is an offline model; streaming re-transcribes a sliding audio buffer
// (<= 30 s) every `step_ms` of new audio and emits the words two consecutive hypotheses agree on
// (LocalAgreement-2), using the model's own word timestamps to trim the buffer between words.
// Committed words are forced as decoder prefix in the next updates. See docs/streaming.md.
//
//     struct t2_stream * st = t2_stream_init(ctx, t2_stream_default_params());
//     while (capturing) {
//         t2_stream_feed(st, pcm, n);                            // 16 kHz mono, any chunk size
//         printf("%s", t2_stream_get_new_text(st));              // newly committed (final) text
//         show(t2_stream_get_partial(st));                       // current unconfirmed tail
//     }
//     t2_stream_finish(st);                                      // commit what is left
//     t2_stream_free(st);

struct t2_stream;

struct t2_stream_params {
    const char *            language;        // ISO 639-1 code or NULL / "auto"
    enum t2_transcript_mode transcript_mode;
    int                     step_ms;         // run an update after this much new audio (500)
    int                     guard_ms;        // never commit a word ending this close to the buffer end (200)
    int                     endpoint_ms;     // a pause this long after the last word ends the utterance (800)
    int                     trim_ms;         // trim the buffer at a committed sentence / pause beyond this (15000)
    int                     max_buffer_ms;   // hard limit of the buffer (30000; the model takes <= 35 s)
    int                     agreement;       // LocalAgreement-n: hypotheses that must agree to commit (2)
    bool                    force_prefix;    // decode the committed words in the buffer as a forced prefix (true)
    bool                    vad;             // energy VAD to skip silence and end utterances (true)
    float                   vad_snr_db;      // VAD: speech is this much above the noise floor (10)
    enum t2_timestamps      timestamps;      // word times: T2_TIMESTAMPS_BOUNDARY (10 ms) or _CTC (80 ms)
    bool                    dither;          // feature-extractor dither (true)
};

T2_API struct t2_stream_params t2_stream_default_params(void);

T2_API struct t2_stream * t2_stream_init(struct t2_context * ctx, struct t2_stream_params params);
T2_API void               t2_stream_free(struct t2_stream * st);

// Append audio; runs an update when step_ms of new audio has accumulated.
// Returns 1 if an update ran, 0 if not, < 0 on error.
T2_API int t2_stream_feed(struct t2_stream * st, const float * samples, int n_samples);
// Run an update now (returns 1 if the model ran, 0 if skipped, < 0 on error).
T2_API int t2_stream_update(struct t2_stream * st);
// End of input: transcribe what is left and commit everything. Returns 0 on success.
T2_API int t2_stream_finish(struct t2_stream * st);
// Drop the audio and the pending hypothesis (the committed text is kept).
T2_API void t2_stream_reset(struct t2_stream * st);

T2_API const char * t2_stream_get_text(struct t2_stream * st);     // all committed text (utterances on separate lines)
T2_API const char * t2_stream_get_new_text(struct t2_stream * st); // text committed by the last feed / update / finish
T2_API const char * t2_stream_get_partial(struct t2_stream * st);  // unconfirmed text after the committed text
T2_API bool         t2_stream_is_endpoint(struct t2_stream * st);  // the last update ended an utterance
T2_API double       t2_stream_get_time(struct t2_stream * st);     // seconds of audio fed so far

// committed words with absolute times (seconds since the first sample fed)
T2_API int          t2_stream_n_words(struct t2_stream * st);
T2_API const char * t2_stream_get_word_text(struct t2_stream * st, int i);
T2_API double       t2_stream_get_word_t0(struct t2_stream * st, int i);
T2_API double       t2_stream_get_word_t1(struct t2_stream * st, int i);
T2_API double       t2_stream_get_word_commit_time(struct t2_stream * st, int i); // stream time when committed
T2_API int          t2_stream_n_new_words(struct t2_stream * st);  // words committed by the last call

// ---- model info / misc ----

T2_API int          t2_n_vocab(struct t2_context * ctx);
T2_API const char * t2_token_to_str(struct t2_context * ctx, int token_id);
T2_API int          t2_n_languages(struct t2_context * ctx);
T2_API const char * t2_language_str(struct t2_context * ctx, int i);
T2_API const char * t2_model_name(struct t2_context * ctx);
T2_API const char * t2_backend_name(struct t2_context * ctx);

T2_API void         t2_print_timings(struct t2_context * ctx);
T2_API void         t2_reset_timings(struct t2_context * ctx);
T2_API const char * t2_print_system_info(void);

T2_API void t2_log_set(t2_log_callback callback, void * user_data);

// Load an audio file as 16 kHz mono float PCM. WAV (PCM 8/16/24/32-bit, float32/64) is read
// natively; other formats are decoded with `ffmpeg` if it is installed.
// On success returns 0 and *samples must be released with t2_free_audio().
T2_API int  t2_load_audio_file(const char * path, float ** samples, int * n_samples);
T2_API void t2_free_audio(float * samples);

#ifdef __cplusplus
}
#endif

#endif // TRANSCRIBE2_H
