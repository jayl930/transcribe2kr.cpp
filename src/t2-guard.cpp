// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
//
// (Tact fork) repetition-loop detection and repair helpers

#include "t2-guard.h"

#include <zlib.h>

#include <algorithm>
#include <map>
#include <sstream>

static std::vector<std::string> split_words(const std::string & text) {
    std::vector<std::string> w;
    std::istringstream is(text);
    std::string s;
    while (is >> s) {
        w.push_back(s);
    }
    return w;
}

float t2_compression_ratio(const std::string & text) {
    if (text.size() < 60) {
        return 0.0f;
    }
    uLongf n = compressBound((uLong) text.size());
    std::vector<Bytef> buf(n);
    if (compress2(buf.data(), &n, (const Bytef *) text.data(), (uLong) text.size(), 6) != Z_OK || n == 0) {
        return 0.0f;
    }
    return (float) text.size() / (float) n;
}

// longest back-to-back repetition of a block of period p: returns copies (>= 1)
static int repeats_at(const std::vector<int32_t> & t, size_t i, size_t p) {
    int k = 1;
    while (i + (k + 1) * p <= t.size() && std::equal(t.begin() + i, t.begin() + i + p, t.begin() + i + k * p)) {
        ++k;
    }
    return k;
}

int t2_guard_check_text(const t2_guard_params & gp, const std::vector<int32_t> & tokens, const std::string & text) {
    int flags = 0;
    const auto w = split_words(text);
    int run = 1;
    for (size_t i = 1; i < w.size() && gp.word_run > 1; ++i) {
        run = w[i] == w[i - 1] ? run + 1 : 1;
        if (run >= gp.word_run) {
            flags |= T2_GUARD_WORD_RUN;
            break;
        }
    }
    if (gp.block_words > 0 && (int) w.size() >= gp.block_words) {
        std::map<std::string, int> seen;
        for (size_t i = 0; i + gp.block_words <= w.size(); ++i) {
            std::string key;
            for (int k = 0; k < gp.block_words; ++k) {
                key += w[i + k];
                key += '\x1f';
            }
            if (++seen[key] >= gp.block_repeats) {
                flags |= T2_GUARD_BLOCK;
                break;
            }
        }
    }
    const size_t n = tokens.size();
    for (size_t i = 0; i < n && !(flags & T2_GUARD_TOKEN_REP); ++i) {
        for (size_t p = 1; p <= 64 && i + 2 * p <= n; ++p) {
            const int k = repeats_at(tokens, i, p);
            if (k >= gp.tok_min_repeats && (int) (k * p) >= gp.tok_min_span) {
                flags |= T2_GUARD_TOKEN_REP;
                break;
            }
        }
    }
    if (gp.compression_ratio > 0.0f && t2_compression_ratio(text) > gp.compression_ratio) {
        flags |= T2_GUARD_COMPRESSION;
    }
    return flags;
}

int t2_guard_check_density(const t2_guard_params & gp, const std::vector<t2_timed_word> & words) {
    if (gp.max_words_per_s <= 0.0f || words.empty()) {
        return 0;
    }
    const double win = gp.density_window_s;
    const size_t lim = (size_t) (gp.max_words_per_s * win);
    size_t j = 0;
    for (size_t i = 0; i < words.size(); ++i) {
        while (words[i].t0 - words[j].t0 > win) {
            ++j;
        }
        if (i - j + 1 > lim) {
            return T2_GUARD_DENSITY;
        }
    }
    return 0;
}

std::vector<int32_t> t2_guard_trim_tokens(const std::vector<int32_t> & t, std::vector<float> * lp) {
    std::vector<int32_t> out;
    std::vector<float>   out_lp;
    size_t i = 0;
    while (i < t.size()) {
        size_t best_p = 0, best_span = 0;
        for (size_t p = 1; p <= 64 && i + 2 * p <= t.size(); ++p) {
            const int k = repeats_at(t, i, p);
            const size_t span = (size_t) k * p;
            if ((k >= 4 || (k >= 3 && span >= 12)) && span > best_span) {
                best_p = p;
                best_span = span;
            }
        }
        const size_t keep = best_p ? best_p : 1;
        for (size_t k = 0; k < keep; ++k) {
            out.push_back(t[i + k]);
            if (lp) {
                out_lp.push_back((*lp)[i + k]);
            }
        }
        i += best_p ? best_span : 1;
    }
    if (lp) {
        lp->swap(out_lp);
    }
    return out;
}
