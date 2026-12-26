// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2kr.cpp Authors
#include "t2-silero.h"

#include "transcribe2.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __APPLE__
#    define ACCELERATE_NEW_LAPACK
#    include <Accelerate/Accelerate.h>
#endif

// C[M][N] = A[M][K] * B[N][K]^T (row major)
static void gemm_nt(const float * A, const float * B, float * C, int M, int N, int K) {
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, K, B, K, 0.0f, C, N);
#else
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                s += A[(size_t) i * K + k] * B[(size_t) j * K + k];
            }
            C[(size_t) i * N + j] = s;
        }
    }
#endif
}

// y[M] += A[M][K] * x[K]
static void gemv_acc(const float * A, const float * x, float * y, int M, int K) {
#ifdef __APPLE__
    cblas_sgemv(CblasRowMajor, CblasNoTrans, M, K, 1.0f, A, K, x, 1, 1.0f, y, 1);
#else
    for (int i = 0; i < M; ++i) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            s += A[(size_t) i * K + k] * x[k];
        }
        y[i] += s;
    }
#endif
}

static float sigmoid(float v) {
    return 1.0f / (1.0f + std::exp(-v));
}

bool t2_silero_model::load(const std::string & path, std::string & err) {
    ggml_context *   tctx = nullptr;
    gguf_init_params gp   = { /*no_alloc*/ false, /*ctx*/ &tctx };
    gguf_context *   g    = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        err = "cannot read " + path;
        return false;
    }
    auto get = [&](const char * name, std::vector<float> & out, size_t n) -> bool {
        ggml_tensor * t = ggml_get_tensor(tctx, name);
        if (!t || t->type != GGML_TYPE_F32 || (size_t) ggml_nelements(t) != n) {
            err = std::string("bad or missing tensor ") + name;
            return false;
        }
        const float * d = (const float *) t->data;
        out.assign(d, d + n);
        return true;
    };
    bool ok = get("stft_conv.weight", stft, 258 * 256);
    for (int l = 0; ok && l < 4; ++l) {
        const int  ci = conv_in[l], co = conv_out[l];
        const auto nw = std::string("conv") + std::to_string(l + 1) + ".weight";
        const auto nb = std::string("conv") + std::to_string(l + 1) + ".bias";
        std::vector<float> w;
        ok = get(nw.c_str(), w, (size_t) co * ci * 3) && get(nb.c_str(), conv_b[l], co);
        if (ok) {
            conv_w[l].resize(w.size());
            for (int o = 0; o < co; ++o) {
                for (int i = 0; i < ci; ++i) {
                    for (int k = 0; k < 3; ++k) {
                        conv_w[l][((size_t) o * 3 + k) * ci + i] = w[((size_t) o * ci + i) * 3 + k];
                    }
                }
            }
        }
    }
    std::vector<float> b_ih, b_hh, fb;
    ok = ok && get("lstm_cell.weight_ih", w_ih, 512 * 128) && get("lstm_cell.weight_hh", w_hh, 512 * 128) &&
         get("lstm_cell.bias_ih", b_ih, 512) && get("lstm_cell.bias_hh", b_hh, 512) &&
         get("final_conv.weight", final_w, 128) && get("final_conv.bias", fb, 1);
    if (ok) {
        b_gates.resize(512);
        for (int i = 0; i < 512; ++i) {
            b_gates[i] = b_ih[i] + b_hh[i];
        }
        final_b = fb[0];
    }
    gguf_free(g);
    ggml_free(tctx);
    return ok;
}

// conv1d k=3 pad=1 + ReLU over a block of windows; in: [nw][T][ci] -> out: [nw][T_out][co]
static void conv_block(const t2_silero_model & m, int l, const std::vector<float> & in, int nw, int T,
                       std::vector<float> & out, int & T_out, std::vector<float> & col) {
    const int ci = m.conv_in[l], co = m.conv_out[l], s = m.conv_stride[l];
    T_out = (T + 2 - 3) / s + 1;
    const int K = 3 * ci;
    col.assign((size_t) nw * T_out * K, 0.0f);
    for (int w = 0; w < nw; ++w) {
        for (int t = 0; t < T_out; ++t) {
            float * row = col.data() + ((size_t) w * T_out + t) * K;
            for (int k = 0; k < 3; ++k) {
                const int src = t * s + k - 1;
                if (src >= 0 && src < T) {
                    std::memcpy(row + (size_t) k * ci, in.data() + ((size_t) w * T + src) * ci, ci * sizeof(float));
                }
            }
        }
    }
    out.resize((size_t) nw * T_out * co);
    gemm_nt(col.data(), m.conv_w[l].data(), out.data(), nw * T_out, co, K);
    for (size_t r = 0; r < (size_t) nw * T_out; ++r) {
        float * o = out.data() + r * co;
        for (int c = 0; c < co; ++c) {
            o[c] = std::max(0.0f, o[c] + m.conv_b[l][c]);
        }
    }
}

// appends the probabilities of `nwt` whole windows at x to `probs` and moves the state past them
static void run_windows(const t2_silero_model & m, t2_silero_stream & st, const float * x, int64_t nwt,
                        std::vector<float> & probs) {
    const int W = T2_SILERO_WINDOW, C = T2_SILERO_CONTEXT;
    if (nwt == 0) {
        return;
    }
    const size_t first = probs.size();
    probs.resize(first + (size_t) nwt);
    const int BLOCK = 1024;
    const int L     = W + C;      // 576 samples into the model
    const int P     = L + C;      // 640 after the right reflection pad
    const int NF    = 4;          // stft frames per window: (640 - 256) / 128 + 1

    std::vector<float> frames, spec, mag, a, b, col, gx;
    std::vector<float> gates(512);
    std::vector<float> & h = st.h;
    std::vector<float> & c = st.c;
    std::vector<float> buf(P);

    for (int64_t w0 = 0; w0 < nwt; w0 += BLOCK) {
        const int nw = (int) std::min<int64_t>(BLOCK, nwt - w0);
        frames.resize((size_t) nw * NF * 256);
        for (int w = 0; w < nw; ++w) {
            const float * start = x + (w0 + w) * W; // first sample of the window
            std::memcpy(buf.data(), w0 + w == 0 ? st.context.data() : start - C, C * sizeof(float));
            std::memcpy(buf.data() + C, start, W * sizeof(float));
            for (int j = 0; j < C; ++j) {
                buf[L + j] = buf[L - 2 - j];
            }
            for (int f = 0; f < NF; ++f) {
                std::memcpy(frames.data() + ((size_t) w * NF + f) * 256, buf.data() + f * 128, 256 * sizeof(float));
            }
        }
        spec.resize((size_t) nw * NF * 258);
        gemm_nt(frames.data(), m.stft.data(), spec.data(), nw * NF, 258, 256);
        mag.resize((size_t) nw * NF * 129);
        for (size_t r = 0; r < (size_t) nw * NF; ++r) {
            const float * s = spec.data() + r * 258;
            for (int f = 0; f < 129; ++f) {
                mag[r * 129 + f] = std::sqrt(s[f] * s[f] + s[129 + f] * s[129 + f]);
            }
        }
        int T = NF, T1 = 0;
        conv_block(m, 0, mag, nw, T, a, T1, col);
        T = T1;
        conv_block(m, 1, a, nw, T, b, T1, col);
        T = T1;
        conv_block(m, 2, b, nw, T, a, T1, col);
        T = T1;
        conv_block(m, 3, a, nw, T, b, T1, col); // T1 == 1: b is [nw][128]
        gx.resize((size_t) nw * 512);
        gemm_nt(b.data(), m.w_ih.data(), gx.data(), nw, 512, 128);
        for (int w = 0; w < nw; ++w) {
            for (int i = 0; i < 512; ++i) {
                gates[i] = gx[(size_t) w * 512 + i] + m.b_gates[i];
            }
            gemv_acc(m.w_hh.data(), h.data(), gates.data(), 512, 128);
            float z = m.final_b;
            for (int i = 0; i < 128; ++i) {
                const float ig = sigmoid(gates[i]);
                const float fg = sigmoid(gates[128 + i]);
                const float gg = std::tanh(gates[256 + i]);
                const float og = sigmoid(gates[384 + i]);
                c[i] = fg * c[i] + ig * gg;
                h[i] = og * std::tanh(c[i]);
                z += m.final_w[i] * std::max(0.0f, h[i]);
            }
            probs[first + (size_t) (w0 + w)] = sigmoid(z);
        }
    }
    st.context.assign(x + nwt * W - C, x + nwt * W);
}

std::vector<float> t2_silero_push(const t2_silero_model & m, t2_silero_stream & st, const float * x, int64_t n) {
    const int64_t      W = T2_SILERO_WINDOW;
    std::vector<float> probs;
    if (!st.rest.empty()) {
        const int64_t take = std::min<int64_t>(n, W - (int64_t) st.rest.size());
        st.rest.insert(st.rest.end(), x, x + take);
        x += take;
        n -= take;
        if ((int64_t) st.rest.size() < W) {
            return probs;
        }
        run_windows(m, st, st.rest.data(), 1, probs);
        st.rest.clear();
    }
    const int64_t whole = n / W;
    run_windows(m, st, x, whole, probs);
    st.rest.assign(x + whole * W, x + n);
    return probs;
}

std::vector<float> t2_silero_probs(const t2_silero_model & m, const float * x, int64_t n) {
    t2_silero_stream   st;
    std::vector<float> probs = t2_silero_push(m, st, x, n);
    if (!st.rest.empty()) {
        st.rest.resize(T2_SILERO_WINDOW, 0.0f);
        run_windows(m, st, st.rest.data(), 1, probs);
    }
    return probs;
}

std::vector<std::pair<int64_t, int64_t>> t2_vad_regions(const std::vector<float> & probs, int64_t n_samples,
                                                        int sr, const t2_vad_rules & r) {
    const int    W           = T2_SILERO_WINDOW;
    const double min_speech  = sr * r.min_speech_ms / 1000.0;
    const double pad         = sr * r.speech_pad_ms / 1000.0;
    const double min_silence = sr * r.min_silence_ms / 1000.0;
    const float  neg         = r.neg_threshold >= 0.0f ? r.neg_threshold : std::max(r.threshold - 0.15f, 0.01f);

    std::vector<std::pair<int64_t, int64_t>> sp;
    bool    triggered = false;
    int64_t start = 0, temp_end = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const int64_t cur = (int64_t) W * (int64_t) i;
        const float   p   = probs[i];
        if (p >= r.threshold && temp_end) {
            temp_end = 0;
        }
        if (p >= r.threshold && !triggered) {
            triggered = true;
            start     = cur;
            continue;
        }
        if (p < neg && triggered) {
            if (!temp_end) {
                temp_end = cur;
            }
            if (cur - temp_end < min_silence) {
                continue;
            }
            if (temp_end - start > min_speech) {
                sp.push_back({ start, temp_end });
            }
            temp_end  = 0;
            triggered = false;
        }
    }
    if (triggered && n_samples - start > min_speech) {
        sp.push_back({ start, n_samples });
    }
    for (size_t i = 0; i < sp.size(); ++i) {
        if (i == 0) {
            sp[i].first = std::max<int64_t>(0, (int64_t) (sp[i].first - pad));
        }
        if (i + 1 < sp.size()) {
            const int64_t gap = sp[i + 1].first - sp[i].second;
            if (gap < 2 * pad) {
                sp[i].second += gap / 2;
                sp[i + 1].first = std::max<int64_t>(0, sp[i + 1].first - gap / 2);
            } else {
                sp[i].second    = std::min<int64_t>(n_samples, (int64_t) (sp[i].second + pad));
                sp[i + 1].first = std::max<int64_t>(0, (int64_t) (sp[i + 1].first - pad));
            }
        } else {
            sp[i].second = std::min<int64_t>(n_samples, (int64_t) (sp[i].second + pad));
        }
    }
    return sp;
}

std::vector<std::pair<int64_t, int64_t>> t2_vad_chunks(const std::vector<std::pair<int64_t, int64_t>> & regions,
                                                       int64_t n, int sr, double bridge_s, double pad_s,
                                                       double max_chunk_s) {
    std::vector<std::pair<int64_t, int64_t>> merged;
    for (auto [a, b] : regions) {
        if (!merged.empty() && a - merged.back().second < bridge_s * sr) {
            merged.back().second = std::max(merged.back().second, b);
        } else {
            merged.push_back({ a, b });
        }
    }
    const int64_t pad = (int64_t) (pad_s * sr);
    std::vector<std::pair<int64_t, int64_t>> out;
    for (auto [a, b] : merged) {
        a = std::max<int64_t>(0, a - pad);
        b = std::min<int64_t>(n, b + pad);
        if (!out.empty() && a < out.back().second) {
            a = out.back().second;
        }
        if (b <= a) {
            continue;
        }
        if (!out.empty() && a - out.back().second < std::max(bridge_s, 0.5) * sr &&
            b - out.back().first <= max_chunk_s * sr) {
            out.back().second = b;
        } else {
            out.push_back({ a, b });
        }
    }
    return out;
}

// ---- C API ----

struct t2_silero {
    t2_silero_model m;
};

struct t2_silero_state {
    const t2_silero * vad;
    t2_silero_stream  stream;
};

extern "C" {

struct t2_vad_params t2_vad_default_params(void) {
    t2_vad_params p;
    p.threshold      = 0.3f;
    p.neg_threshold  = -1.0f;
    p.min_speech_ms  = 250;
    p.min_silence_ms = 100;
    p.speech_pad_ms  = 30;
    p.bridge_s       = 2.0;
    p.pad_s          = 0.25;
    p.max_chunk_s    = 35.0;
    return p;
}

struct t2_silero * t2_silero_init(const char * path) {
    if (!path) {
        return nullptr;
    }
    auto *      v = new t2_silero();
    std::string err;
    if (!v->m.load(path, err)) {
        fprintf(stderr, "t2_silero_init: %s\n", err.c_str());
        delete v;
        return nullptr;
    }
    return v;
}

void t2_silero_free(struct t2_silero * v) {
    delete v;
}

void t2_vad_free(void * p) {
    free(p);
}

static int to_floats(const std::vector<float> & p, float ** out) {
    *out = (float *) malloc(std::max<size_t>(1, p.size()) * sizeof(float));
    if (!*out) {
        return -1;
    }
    std::copy(p.begin(), p.end(), *out);
    return (int) p.size();
}

int t2_silero_probs(struct t2_silero * v, const float * x, int n, float ** out) {
    if (!v || !out || (n > 0 && !x) || n < 0) {
        return -1;
    }
    return to_floats(t2_silero_probs(v->m, x, n), out);
}

struct t2_silero_state * t2_silero_state_init(const struct t2_silero * v) {
    return v ? new t2_silero_state{ v, {} } : nullptr;
}

void t2_silero_state_reset(struct t2_silero_state * s) {
    if (s) {
        s->stream = {};
    }
}

void t2_silero_state_free(struct t2_silero_state * s) {
    delete s;
}

int t2_silero_push(struct t2_silero_state * s, const float * x, int n, float ** out) {
    if (!s || !out || (n > 0 && !x) || n < 0) {
        return -1;
    }
    return to_floats(t2_silero_push(s->vad->m, s->stream, x, n), out);
}

static t2_vad_rules rules_of(const t2_vad_params & p) {
    t2_vad_rules r;
    r.threshold      = p.threshold;
    r.neg_threshold  = p.neg_threshold;
    r.min_speech_ms  = p.min_speech_ms;
    r.min_silence_ms = p.min_silence_ms;
    r.speech_pad_ms  = p.speech_pad_ms;
    return r;
}

static int to_seconds(const std::vector<std::pair<int64_t, int64_t>> & v, double ** out) {
    *out = (double *) malloc(std::max<size_t>(1, v.size()) * 2 * sizeof(double));
    if (!*out) {
        return -1;
    }
    for (size_t i = 0; i < v.size(); ++i) {
        (*out)[2 * i]     = (double) v[i].first / T2_SAMPLE_RATE;
        (*out)[2 * i + 1] = (double) v[i].second / T2_SAMPLE_RATE;
    }
    return (int) v.size();
}

int t2_silero_regions(struct t2_silero * v, const float * x, int n, struct t2_vad_params p, double ** out) {
    if (!v || !out || (n > 0 && !x) || n < 0) {
        return -1;
    }
    const auto probs = t2_silero_probs(v->m, x, n);
    return to_seconds(t2_vad_regions(probs, n, T2_SAMPLE_RATE, rules_of(p)), out);
}

int t2_silero_chunks(struct t2_silero * v, const float * x, int n, struct t2_vad_params p, double ** out) {
    if (!v || !out || (n > 0 && !x) || n < 0) {
        return -1;
    }
    const auto probs   = t2_silero_probs(v->m, x, n);
    const auto regions = t2_vad_regions(probs, n, T2_SAMPLE_RATE, rules_of(p));
    return to_seconds(t2_vad_chunks(regions, n, T2_SAMPLE_RATE, p.bridge_s, p.pad_s, p.max_chunk_s), out);
}

} // extern "C"
