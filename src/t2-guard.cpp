// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2kr.cpp Authors
//
// (transcribe2kr) repetition-loop detection and repair helpers

#include "t2-guard.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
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

// ---------------------------------------------------------------------------
// hotwords
// ---------------------------------------------------------------------------

static std::vector<uint32_t> codepoints(const std::string & s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        uint32_t cp; int n;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c >> 5) == 6) { cp = c & 0x1f; n = 2; }
        else if ((c >> 4) == 14) { cp = c & 0x0f; n = 3; }
        else { cp = c & 0x07; n = 4; }
        for (int k = 1; k < n && i + k < s.size(); ++k) {
            cp = (cp << 6) | ((unsigned char) s[i + k] & 0x3f);
        }
        out.push_back(cp);
        i += n;
    }
    return out;
}

std::vector<uint32_t> t2_hot_letters(const std::string & s) {
    std::vector<uint32_t> out;
    for (uint32_t cp : codepoints(s)) {
        if (cp >= 0xAC00 && cp <= 0xD7A3) {
            const uint32_t idx = cp - 0xAC00;
            out.push_back(0x1100 + idx / 588);
            out.push_back(0x1161 + (idx % 588) / 28);
            if (idx % 28) {
                out.push_back(0x11A7 + idx % 28);
            }
        } else if (cp < 0x80) {
            if (isalnum((int) cp)) {
                out.push_back((uint32_t) tolower((int) cp));
            }
        } else {
            out.push_back(cp);
        }
    }
    return out;
}

bool t2_hot_list::set(const char * const * hotwords, int n_hotwords) {
    std::vector<std::string> list;
    for (int i = 0; hotwords && i < n_hotwords; ++i) {
        if (hotwords[i] && hotwords[i][0]) {
            list.push_back(hotwords[i]);
        }
    }
    if (list == words) {
        return false;
    }
    words.swap(list);
    letters.clear();
    for (const auto & w : words) {
        letters.push_back(t2_hot_letters(w));
    }
    tokens.clear();
    return true;
}

static int edit_distance(const std::vector<uint32_t> & a, size_t na, const std::vector<uint32_t> & b) {
    std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) {
        prev[j] = (int) j;
    }
    for (size_t i = 1; i <= na; ++i) {
        cur[0] = (int) i;
        for (size_t j = 1; j <= b.size(); ++j) {
            cur[j] = std::min({ prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1) });
        }
        prev.swap(cur);
    }
    return prev[b.size()];
}

bool t2_hot_near_miss(const std::vector<uint32_t> & w, const std::vector<uint32_t> & h, bool & exact) {
    exact = false;
    if (h.size() < 3 || w.empty()) {
        return false;
    }
    if (w.size() >= h.size() && std::equal(h.begin(), h.end(), w.begin())) {
        exact = true; // the word starts with the hotword
        return false;
    }
    // compare the hotword with prefixes of the word (a particle may follow)
    int best = 1 << 30;
    const size_t lo = h.size() > 3 ? h.size() - 3 : 1;
    for (size_t n = lo; n <= std::min(w.size(), h.size() + 3); ++n) {
        best = std::min(best, edit_distance(w, n, h));
    }
    const int tol = std::max(1, (int) (0.34 * h.size()));
    return best > 0 && best <= tol;
}

std::string t2_hot_merge(const std::string & plain, const std::string & biased, const t2_hot_list & hot,
                         int & n_changed) {
    n_changed = 0;
    const auto a = split_words(plain), b = split_words(biased);
    const size_t n = a.size(), m = b.size();
    // LCS table on words
    std::vector<std::vector<int>> L(n + 1, std::vector<int>(m + 1, 0));
    for (size_t i = n; i-- > 0;) {
        for (size_t j = m; j-- > 0;) {
            L[i][j] = a[i] == b[j] ? L[i + 1][j + 1] + 1 : std::max(L[i + 1][j], L[i][j + 1]);
        }
    }
    std::vector<std::string> out;
    size_t i = 0, j = 0;
    while (i < n || j < m) {
        if (i < n && j < m && a[i] == b[j]) {
            out.push_back(a[i]); ++i; ++j;
            continue;
        }
        // a differing region: advance to the next common word
        size_t i2 = i, j2 = j;
        while (i2 < n || j2 < m) {
            if (i2 < n && j2 < m && a[i2] == b[j2] && L[i2][j2] == L[i][j]) {
                break;
            }
            if (j2 < m && (i2 >= n || L[i2][j2 + 1] >= L[i2 + 1][j2])) {
                ++j2;
            } else {
                ++i2;
            }
        }
        bool take = i2 > i && j2 > j && i2 - i <= 3 && j2 - j <= 3;
        if (take) {
            bool has_hot = false;
            for (size_t k = j; k < j2 && !has_hot; ++k) {
                const auto word = t2_hot_letters(b[k]);
                for (const auto & h : hot.letters) {
                    bool ex = false;
                    t2_hot_near_miss(word, h, ex);
                    has_hot = has_hot || ex;
                }
            }
            bool all_near = true;
            for (size_t k = i; k < i2 && all_near; ++k) {
                bool near = false;
                const auto word = t2_hot_letters(a[k]);
                for (const auto & h : hot.letters) {
                    bool ex = false;
                    near = near || t2_hot_near_miss(word, h, ex);
                }
                all_near = near;
            }
            take = has_hot && all_near;
        }
        if (take) {
            out.insert(out.end(), b.begin() + j, b.begin() + j2);
            ++n_changed;
        } else {
            out.insert(out.end(), a.begin() + i, a.begin() + i2);
        }
        i = i2; j = j2;
    }
    std::string s;
    for (const auto & w : out) {
        s += (s.empty() ? "" : " ") + w;
    }
    return s;
}
