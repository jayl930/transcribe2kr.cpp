// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// transcribe2-cli: transcribe audio files with Cohere Transcribe 2
#include "transcribe2.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(GGML_USE_METAL)
#include <dispatch/dispatch.h>
#include <sys/stat.h>
#endif

struct cli_params {
    std::string              model;
    std::vector<std::string> files;
    std::string              language = "auto";
    bool                     clean    = false;
    int                      timestamps = T2_TIMESTAMPS_NONE;
    int                      n_threads  = 0;
    bool                     use_gpu    = true;
    int                      gpu_device = 0;
    bool                     flash_attn = true;
    int                      n_batch    = 0;
    std::string              coreml_encoder; // (transcribe2kr)
    bool                     coreml_rolling = false; // (transcribe2kr)
    bool                     dither     = true;
    int                      max_length = 0;
    int                      beam_size  = 1;
    float                    length_penalty = 1.0f;
    std::string              align_text;
    bool                     align      = false;
    bool                     out_txt    = false;
    bool                     out_json   = false;
    bool                     out_srt    = false;
    bool                     out_vtt    = false;
    std::string              out_prefix;
    bool                     print_words = false;
    bool                     no_prints   = false;
    bool                     print_timings = true;
    // (transcribe2kr)
    bool                     guard       = false;
    bool                     guard_split = true;
    int                      temp_steps  = 3;
    float                    guard_cr    = 2.4f;
    float                    guard_wps   = 5.0f;
    float                    max_tps     = 0.0f;
    unsigned                 seed        = 0;
    std::vector<double>      chunk_bounds;
    std::vector<std::string> hotwords;
    float                    hotword_bias = 8.0f;
    std::string              vad_model;
    float                    vad_threshold = 0.3f;
    bool                     vad_only      = false;
};

static void usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s -m MODEL.gguf [options] FILE [FILE ...]\n"
            "\n"
            "options:\n"
            "  -m,  --model PATH        GGUF model (scripts/convert-hf-to-gguf.py)\n"
            "  -f,  --file PATH         audio file (WAV natively, other formats via ffmpeg); may repeat\n"
            "  -l,  --language LANG     ar de el en es fr it ja ko nl pl pt vi zh, or auto (default: auto)\n"
            "       --clean             clean transcript (drop fillers / repetitions); default: verbatim\n"
            "  -wt, --word-timestamps   word timestamps (10 ms, word boundary head)\n"
            "       --ctc-timestamps    word timestamps from the CTC head only (80 ms)\n"
            "       --align TEXT        forced alignment: time the words of TEXT on the audio\n"
            "       --align-file PATH   forced alignment with the text read from PATH\n"
            "  -t,  --threads N         CPU threads (default: performance cores)\n"
            "  -ng, --no-gpu            run on the CPU only\n"
            "  -dev, --device N         GPU device index (default: 0)\n"
            "  -nfa, --no-flash-attn    do not use flash attention\n"
            "  -b,  --batch N           audio chunks (35 s) decoded in parallel (default: 8)\n"
            "       --no-dither         disable the feature-extractor dither\n"
            "       --max-length N      max decoder length incl. the prompt (default: 512)\n"
            "  -bs, --beam-size N       beam search with N beams (default: 1 = greedy, as the official default)\n"
            "       --length-penalty F  beam search length penalty (default: 1.0)\n"
            "  -otxt                    write FILE.txt\n"
            "  -ojson                   write FILE.json (text, segments, words)\n"
            "  -osrt                    write FILE.srt (needs word timestamps)\n"
            "  -ovtt                    write FILE.vtt (needs word timestamps)\n"
            "  -of, --output-file PFX   output path prefix (default: the input path)\n"
            "  -pw, --print-words       print the timed words\n"
            "transcribe2kr:\n"
            "  --guard                  detect repetition loops per chunk and repair them\n"
            "  --no-guard-split         do not split looping chunks (temperature fallback, then trim)\n"
            "  --guard-temps N          temperature fallback retries, 0.2 apart (3)\n"
            "  --guard-cr X             compression-ratio threshold (2.4, 0: off)\n"
            "  --guard-wps X            words/s threshold in a 3 s window (5.0, 0: off)\n"
            "  --max-tps X              stop decoding a chunk at X tokens per second of audio (0: off)\n"
            "  --seed N                 temperature sampling seed (0)\n"
            "  --hotword WORD           favour this word or name while decoding (repeatable)\n"
            "  --hotword-bias X         log-prob reward for a whole hotword (8.0)\n"
            "  --chunks FILE            transcribe only these chunks: lines \"t0 t1\" in seconds\n"
            "  --coreml-encoder DIR     run the encoder on the Apple Neural Engine (scripts/convert-coreml-encoder.py)\n"
            "  --coreml-rolling         with --coreml-encoder: load its parts for each run instead of keeping them (2 GB less memory)\n"
            "  --vad-model FILE         Silero VAD weights: transcribe only the speech it finds\n"
            "  --vad-threshold X        Silero speech threshold (0.3)\n"
            "  --vad-only               print the Silero speech regions and chunks, do not transcribe\n"
            "  -np, --no-prints         only print the transcript\n"
            "  -h,  --help\n",
            argv0);
}

static bool parse_args(int argc, char ** argv, cli_params & p) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s needs a value\n", what);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            usage(argv[0]);
            exit(0);
        } else if (a == "-m" || a == "--model") {
            p.model = next("--model");
        } else if (a == "-f" || a == "--file") {
            p.files.push_back(next("--file"));
        } else if (a == "-l" || a == "--language") {
            p.language = next("--language");
        } else if (a == "--clean") {
            p.clean = true;
        } else if (a == "--verbatim") {
            p.clean = false;
        } else if (a == "-wt" || a == "--word-timestamps") {
            p.timestamps = T2_TIMESTAMPS_BOUNDARY;
        } else if (a == "--ctc-timestamps") {
            p.timestamps = T2_TIMESTAMPS_CTC;
        } else if (a == "--align") {
            p.align      = true;
            p.align_text = next("--align");
        } else if (a == "--align-file") {
            const char * path = next("--align-file");
            FILE * f = fopen(path, "rb");
            if (!f) {
                fprintf(stderr, "error: cannot open %s\n", path);
                exit(1);
            }
            std::string s;
            char buf[4096];
            size_t n;
            while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
                s.append(buf, n);
            }
            fclose(f);
            p.align      = true;
            p.align_text = s;
        } else if (a == "-t" || a == "--threads") {
            p.n_threads = atoi(next("--threads"));
        } else if (a == "-ng" || a == "--no-gpu") {
            p.use_gpu = false;
        } else if (a == "-dev" || a == "--device") {
            p.gpu_device = atoi(next("--device"));
        } else if (a == "-fa" || a == "--flash-attn") {
            p.flash_attn = true;
        } else if (a == "-nfa" || a == "--no-flash-attn") {
            p.flash_attn = false;
        } else if (a == "-b" || a == "--batch") {
            p.n_batch = atoi(next("--batch"));
        } else if (a == "--no-dither") {
            p.dither = false;
        } else if (a == "--max-length") {
            p.max_length = atoi(next("--max-length"));
        } else if (a == "-bs" || a == "--beam-size") {
            p.beam_size = atoi(next("--beam-size"));
        } else if (a == "--length-penalty") {
            p.length_penalty = (float) atof(next("--length-penalty"));
        } else if (a == "-otxt") {
            p.out_txt = true;
        } else if (a == "-ojson") {
            p.out_json = true;
        } else if (a == "-osrt") {
            p.out_srt = true;
        } else if (a == "-ovtt") {
            p.out_vtt = true;
        } else if (a == "-of" || a == "--output-file") {
            p.out_prefix = next("--output-file");
        } else if (a == "-pw" || a == "--print-words") {
            p.print_words = true;
        } else if (a == "--guard") {
            p.guard = true;
        } else if (a == "--no-guard-split") {
            p.guard_split = false;
        } else if (a == "--guard-temps") {
            p.temp_steps = atoi(next("--guard-temps"));
        } else if (a == "--guard-cr") {
            p.guard_cr = (float) atof(next("--guard-cr"));
        } else if (a == "--guard-wps") {
            p.guard_wps = (float) atof(next("--guard-wps"));
        } else if (a == "--max-tps") {
            p.max_tps = (float) atof(next("--max-tps"));
        } else if (a == "--seed") {
            p.seed = (unsigned) atoi(next("--seed"));
        } else if (a == "--hotword") {
            p.hotwords.push_back(next("--hotword"));
        } else if (a == "--hotword-bias") {
            p.hotword_bias = (float) atof(next("--hotword-bias"));
        } else if (a == "--coreml-encoder") {
            p.coreml_encoder = next("--coreml-encoder");
        } else if (a == "--coreml-rolling") {
            p.coreml_rolling = true;
        } else if (a == "--vad-model") {
            p.vad_model = next("--vad-model");
        } else if (a == "--vad-threshold") {
            p.vad_threshold = (float) atof(next("--vad-threshold"));
        } else if (a == "--vad-only") {
            p.vad_only = true;
        } else if (a == "--chunks") {
            FILE * f = fopen(next("--chunks"), "r");
            if (!f) {
                fprintf(stderr, "error: cannot read the chunks file\n");
                return false;
            }
            double t0, t1;
            while (fscanf(f, "%lf %lf", &t0, &t1) == 2) {
                p.chunk_bounds.push_back(t0);
                p.chunk_bounds.push_back(t1);
            }
            fclose(f);
        } else if (a == "-np" || a == "--no-prints") {
            p.no_prints = true;
        } else if (!a.empty() && a[0] == '-') {
            fprintf(stderr, "error: unknown option %s\n", a.c_str());
            usage(argv[0]);
            return false;
        } else {
            p.files.push_back(a);
        }
    }
    if (p.model.empty() || p.files.empty()) {
        usage(argv[0]);
        return false;
    }
    if ((p.out_srt || p.out_vtt || p.print_words) && p.timestamps == T2_TIMESTAMPS_NONE) {
        p.timestamps = T2_TIMESTAMPS_BOUNDARY;
    }
    if (p.align && p.timestamps == T2_TIMESTAMPS_NONE) {
        p.timestamps = T2_TIMESTAMPS_BOUNDARY;
    }
    return true;
}

static std::string json_escape(const std::string & s) {
    std::string r;
    r.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n"; break;
            case '\r': r += "\\r"; break;
            case '\t': r += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    r += buf;
                } else {
                    r += (char) c;
                }
        }
    }
    return r;
}

static std::string fmt_time(double t, bool comma) {
    if (t < 0) {
        t = 0;
    }
    long long ms = (long long) (t * 1000.0 + 0.5);
    const long long h = ms / 3600000;
    ms -= h * 3600000;
    const long long m = ms / 60000;
    ms -= m * 60000;
    const long long s = ms / 1000;
    ms -= s * 1000;
    char buf[64];
    snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld%c%03lld", h, m, s, comma ? ',' : '.', ms);
    return buf;
}

struct cue {
    double      t0, t1;
    std::string text;
};

// group timed words into subtitle cues: at most ~42 characters, split at pauses and, when the cue is
// long enough, after sentence-final punctuation
static std::vector<cue> make_cues(t2_context * ctx, bool no_space) {
    const size_t max_chars = no_space ? 24 : 42;
    std::vector<cue> cues;
    const int n = t2_full_n_words(ctx);
    cue cur{ 0, 0, "" };
    auto chars = [](const std::string & s) {
        size_t c = 0;
        for (unsigned char ch : s) {
            c += (ch & 0xC0) != 0x80;
        }
        return c;
    };
    for (int i = 0; i < n; ++i) {
        const std::string w  = t2_full_get_word_text(ctx, i);
        const double      t0 = t2_full_get_word_t0(ctx, i);
        const double      t1 = t2_full_get_word_t1(ctx, i);
        if (!cur.text.empty() && (chars(cur.text) + chars(w) + 1 > max_chars || t0 - cur.t1 > 0.8)) {
            cues.push_back(cur);
            cur.text.clear();
        }
        if (cur.text.empty()) {
            cur.t0 = t0;
        } else if (!no_space) {
            cur.text += ' ';
        }
        cur.text += w;
        cur.t1 = t1;
        const std::string end3 = w.size() >= 3 ? w.substr(w.size() - 3) : "";
        const bool sentence_end = (!w.empty() && strchr(".?!", w.back())) || end3 == "\xE3\x80\x82" /* 。 */ ||
                                  end3 == "\xEF\xBC\x9F" /* ？ */ || end3 == "\xEF\xBC\x81" /* ！ */;
        if (sentence_end && chars(cur.text) >= max_chars / 2) {
            cues.push_back(cur);
            cur.text.clear();
        }
    }
    if (!cur.text.empty()) {
        cues.push_back(cur);
    }
    return cues;
}

static bool write_file(const std::string & path, const std::string & content) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "error: cannot write %s\n", path.c_str());
        return false;
    }
    fwrite(content.data(), 1, content.size(), f);
    fclose(f);
    fprintf(stderr, "output written to %s\n", path.c_str());
    return true;
}

struct cli_audio {
    std::unique_ptr<float, decltype(&t2_free_audio)> pcm{nullptr, t2_free_audio};
    int n = 0;

    void load(const std::string & path) {
        float * samples = nullptr;
        if (t2_load_audio_file(path.c_str(), &samples, &n) == 0) {
            pcm.reset(samples);
        }
    }
};

#if defined(__APPLE__) && defined(GGML_USE_METAL)
static bool regular_file(const std::string & path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// At most one file is in flight. Its path lives in the immutable argument
// list and the worker never touches the model or the current audio buffer.
class audio_prefetch {
    dispatch_group_t group = nullptr;
    const std::string * path = nullptr;
    cli_audio next;

public:
    audio_prefetch() = default;
    audio_prefetch(const audio_prefetch &) = delete;
    audio_prefetch & operator=(const audio_prefetch &) = delete;

    ~audio_prefetch() {
        if (group) {
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            dispatch_release(group);
        }
    }

    void start(const std::string & file) {
        if (!regular_file(file)) return;
        if (!group) group = dispatch_group_create();
        path = &file;
        dispatch_group_async_f(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), this, [](void * arg) {
            auto * job = static_cast<audio_prefetch *>(arg);
            job->next.load(*job->path);
        });
    }

    cli_audio take(const std::string & file) {
        if (path) {
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            path = nullptr;
            return std::move(next);
        }
        cli_audio audio;
        audio.load(file);
        return audio;
    }
};
#endif

int main(int argc, char ** argv) {
    cli_params p;
    if (!parse_args(argc, argv, p)) {
        return 1;
    }
    if (p.no_prints) {
        t2_log_set([](enum t2_log_level level, const char * text, void *) {
            if (level <= T2_LOG_LEVEL_WARN) {
                fputs(text, stderr);
            }
        }, nullptr);
    }

    t2_context_params cp = t2_context_default_params();
    cp.use_gpu    = p.use_gpu;
    cp.gpu_device = p.gpu_device;
    cp.n_threads  = p.n_threads;
    cp.flash_attn = p.flash_attn;
    cp.n_batch    = p.n_batch;
    cp.coreml_encoder = p.coreml_encoder.empty() ? nullptr : p.coreml_encoder.c_str();
    cp.coreml_rolling = p.coreml_rolling;
#if defined(__APPLE__) && defined(GGML_USE_METAL)
    audio_prefetch input;
    if (cp.use_gpu && regular_file(p.model)) input.start(p.files.front());
    // A later input may be an output of the current file. Preserve the
    // original ordering whenever the CLI can write files.
    const bool lookahead = cp.use_gpu && !p.out_txt && !p.out_json && !p.out_srt && !p.out_vtt;
#endif
    t2_context * ctx = t2_init_from_file(p.model.c_str(), cp);
    if (!ctx) {
        fprintf(stderr, "error: failed to load %s\n", p.model.c_str());
        return 1;
    }

    t2_full_params fp = t2_full_default_params();
    fp.language        = p.language.c_str();
    fp.transcript_mode = p.clean ? T2_MODE_CLEAN : T2_MODE_VERBATIM;
    fp.timestamps      = (t2_timestamps) p.timestamps;
    fp.dither          = p.dither;
    fp.max_length      = p.max_length;
    fp.beam_size       = p.beam_size;
    fp.length_penalty  = p.length_penalty;
    fp.n_threads       = p.n_threads;
    fp.loop_guard              = p.guard;
    fp.guard_split             = p.guard_split;
    fp.guard_temperature_steps = p.temp_steps;
    fp.guard_compression_ratio = p.guard_cr;
    fp.guard_max_words_per_s   = p.guard_wps;
    fp.max_tokens_per_s        = p.max_tps;
    fp.seed                    = p.seed;
    fp.chunk_bounds            = p.chunk_bounds.empty() ? nullptr : p.chunk_bounds.data();
    fp.n_chunk_bounds          = (int) p.chunk_bounds.size() / 2;
    std::vector<const char *> hot;
    for (const auto & h : p.hotwords) {
        hot.push_back(h.c_str());
    }
    fp.hotwords     = hot.empty() ? nullptr : hot.data();
    fp.n_hotwords   = (int) hot.size();
    fp.hotword_bias = p.hotword_bias;

    t2_silero * vad = nullptr;
    if (!p.vad_model.empty()) {
        vad = t2_silero_init(p.vad_model.c_str());
        if (!vad) {
            fprintf(stderr, "error: failed to load %s\n", p.vad_model.c_str());
            t2_free(ctx);
            return 1;
        }
    }

    int rc = 0;
    for (size_t i = 0; i < p.files.size(); ++i) {
        const auto & file = p.files[i];
#if defined(__APPLE__) && defined(GGML_USE_METAL)
        cli_audio audio = input.take(file);
        if (lookahead && i + 1 < p.files.size()) input.start(p.files[i + 1]);
#else
        cli_audio audio;
        audio.load(file);
#endif
        if (!audio.pcm) {
            fprintf(stderr, "error: failed to read %s\n", file.c_str());
            rc = 1;
            continue;
        }
        const int n = audio.n;
        if (!p.no_prints) {
            fprintf(stderr, "\n%s: %.2f s of audio, language %s, %s mode\n", file.c_str(), n / (double) T2_SAMPLE_RATE,
                    p.language.c_str(), p.clean ? "clean" : "verbatim");
        }
        double * vad_bounds = nullptr;
        if (vad) {
            t2_vad_params vp = t2_vad_default_params();
            vp.threshold     = p.vad_threshold;
            const auto    tv = std::chrono::steady_clock::now();
            const int     nc = t2_silero_chunks(vad, audio.pcm.get(), n, vp, &vad_bounds);
            if (nc < 0) {
                fprintf(stderr, "error: VAD failed on %s\n", file.c_str());
                audio.pcm.reset();
                rc = 1;
                continue;
            }
            double speech = 0.0;
            for (int i = 0; i < nc; ++i) {
                speech += vad_bounds[2 * i + 1] - vad_bounds[2 * i];
            }
            if (!p.no_prints || p.vad_only) {
                fprintf(stderr, "silero: %d chunks, %.1f of %.1f s, %.2f s\n", nc, speech, n / (double) T2_SAMPLE_RATE,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count());
            }
            if (p.vad_only) {
                double * reg = nullptr;
                const int nr = t2_silero_regions(vad, audio.pcm.get(), n, vp, &reg);
                for (int i = 0; i < nr; ++i) {
                    printf("region %.3f %.3f\n", reg[2 * i], reg[2 * i + 1]);
                }
                for (int i = 0; i < nc; ++i) {
                    printf("chunk %.3f %.3f\n", vad_bounds[2 * i], vad_bounds[2 * i + 1]);
                }
                t2_vad_free(reg);
                t2_vad_free(vad_bounds);
                audio.pcm.reset();
                continue;
            }
            if (nc == 0) {
                printf("\n");
                t2_vad_free(vad_bounds);
                audio.pcm.reset();
                continue;
            }
            fp.chunk_bounds   = vad_bounds;
            fp.n_chunk_bounds = nc;
        }
        const int res = p.align ? t2_align(ctx, fp, audio.pcm.get(), n, p.align_text.c_str()) : t2_full(ctx, fp, audio.pcm.get(), n);
        if (vad) {
            t2_vad_free(vad_bounds);
            fp.chunk_bounds   = nullptr;
            fp.n_chunk_bounds = 0;
        }
        audio.pcm.reset();
        if (res != 0) {
            fprintf(stderr, "error: transcription of %s failed (%d)\n", file.c_str(), res);
            rc = 1;
            continue;
        }

        const std::string text = t2_full_get_text(ctx);
        if (!p.align) {
            printf("%s\n", text.c_str());
            fflush(stdout);
        }
        const int n_words = t2_full_n_words(ctx);
        if (p.print_words || p.align) {
            for (int i = 0; i < n_words; ++i) {
                printf("[%7.2f - %7.2f] %s\n", t2_full_get_word_t0(ctx, i), t2_full_get_word_t1(ctx, i),
                       t2_full_get_word_text(ctx, i));
            }
            for (int i = 0; i < t2_full_n_unaligned_words(ctx); ++i) {
                printf("[unaligned] %s\n", t2_full_get_unaligned_word_text(ctx, i));
            }
        }
        if (const char * err = t2_full_get_alignment_error(ctx)) {
            fprintf(stderr, "alignment: %s\n", err);
        }

        const std::string prefix = p.out_prefix.empty() ? file : p.out_prefix;
        const bool no_space = p.language == "zh" || p.language == "ja";
        if (p.out_txt) {
            write_file(prefix + ".txt", text + "\n");
        }
        if (p.out_json) {
            std::string j = "{\n";
            j += "  \"text\": \"" + json_escape(text) + "\",\n";
            j += "  \"language\": \"" + json_escape(p.language) + "\",\n";
            j += "  \"segments\": [";
            for (int i = 0; i < t2_full_n_segments(ctx); ++i) {
                char buf[320];
                const float slp = t2_full_get_segment_avg_logprob(ctx, i);
                snprintf(buf, sizeof(buf), "%s\n    {\"start\": %.3f, \"end\": %.3f, \"n_tokens\": %d, \"avg_logprob\": %s, "
                         "\"flags\": %d, \"needs_review\": %s, \"text\": \"", i ? "," : "",
                         t2_full_get_segment_t0(ctx, i), t2_full_get_segment_t1(ctx, i), t2_full_n_tokens(ctx, i),
                         std::isnan(slp) ? "null" : std::to_string(slp).c_str(), t2_full_get_segment_flags(ctx, i),
                         t2_full_get_segment_needs_review(ctx, i) ? "true" : "false");
                j += buf;
                j += json_escape(t2_full_get_segment_text(ctx, i));
                j += "\"}";
            }
            j += "\n  ],\n  \"words\": [";
            for (int i = 0; i < n_words; ++i) {
                char buf[320];
                const float wlp = t2_full_get_word_avg_logprob(ctx, i);
                snprintf(buf, sizeof(buf), "%s\n    {\"start\": %.2f, \"end\": %.2f, \"segment\": %d, \"logprob\": %s, \"text\": \"",
                         i ? "," : "", t2_full_get_word_t0(ctx, i), t2_full_get_word_t1(ctx, i),
                         t2_full_get_word_segment(ctx, i), std::isnan(wlp) ? "null" : std::to_string(wlp).c_str());
                j += buf;
                j += json_escape(t2_full_get_word_text(ctx, i));
                j += "\"}";
            }
            j += "\n  ]\n}\n";
            write_file(prefix + ".json", j);
        }
        if (p.out_srt || p.out_vtt) {
            const auto cues = make_cues(ctx, no_space);
            if (p.out_srt) {
                std::string s;
                for (size_t i = 0; i < cues.size(); ++i) {
                    s += std::to_string(i + 1) + "\n" + fmt_time(cues[i].t0, true) + " --> " +
                         fmt_time(cues[i].t1, true) + "\n" + cues[i].text + "\n\n";
                }
                write_file(prefix + ".srt", s);
            }
            if (p.out_vtt) {
                std::string s = "WEBVTT\n\n";
                for (const auto & c : cues) {
                    s += fmt_time(c.t0, false) + " --> " + fmt_time(c.t1, false) + "\n" + c.text + "\n\n";
                }
                write_file(prefix + ".vtt", s);
            }
        }
    }

    if (!p.no_prints) {
        t2_print_timings(ctx);
    }
    t2_silero_free(vad);
    t2_free(ctx);
    return rc;
}
