// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
// (transcribe2kr) When to give up on the Neural Engine. Plain C++, so it is tested without Core ML.

#pragma once

#include <algorithm>
#include <limits>
#include <vector>

// Gives up after a few runs in a row that failed or were slow, as long as there is another encoder to go to.
// Without one, late results are better than none, and a failed run says nothing about the next.
struct t2_coreml_rule {
    // A chunk this many times slower than the best one like it, and by this much, is slow.
    static constexpr double SLOW_FACTOR = 3.0;
    static constexpr double SLOW_MIN_S  = 0.3;
    static constexpr int    MAX_STRIKES = 2;

    static constexpr double UNKNOWN_S = std::numeric_limits<double>::infinity(); // best time before the first chunk

    // How long a chunk took, and the best time of chunks like it.
    struct chunk_time {
        double   seconds;
        double * best_s;
    };

    bool has_fallback = true; // whether the model file has the ggml encoder
    bool usable       = true;
    int  n_failed = 0, n_slow = 0;

    void failed() {
        n_failed++;
        judge();
    }

    // A run that worked, of one chunk or a group. It is one strike at most, and none when any chunk kept up.
    void succeeded(const std::vector<chunk_time> & chunks) {
        n_failed = 0;
        bool slow = !chunks.empty();
        for (const auto & c : chunks) {
            if (c.seconds <= SLOW_FACTOR * *c.best_s || c.seconds <= *c.best_s + SLOW_MIN_S) {
                slow      = false;
                *c.best_s = std::min(*c.best_s, c.seconds);
            }
        }
        n_slow = slow ? n_slow + 1 : 0;
        judge();
    }

private:
    void judge() {
        if (has_fallback && std::max(n_failed, n_slow) >= MAX_STRIKES) {
            usable = false;
        }
    }
};
