// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The transcribe2.cpp Authors
#include "t2-coreml.h"

#include "t2-common.h"
#include "t2-model.h"

#import <CoreML/CoreML.h>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <limits>
#include <map>

struct t2_coreml {
    struct window {
        MLMultiArray * cos, * sin;
        // Fastest run of parts that ran before, and of parts just loaded: their first run takes longer.
        double         best_s[2] = { std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity() };
    };
    NSArray<NSURL *> *   urls;
    NSArray<MLModel *> * parts; // empty when rolling
    MLModelConfiguration * config;
    bool                 rolling;
    int                  ts_part, bnd_part;
    int                  ts_layer, bnd_layer, n_layer; // last block of those parts and of the encoder
    int                  width, head_dim, n_mels;
    float                scale;                        // of the residuals in the models' outputs
    std::map<int, window> windows;                     // by length in encoder frames
    dispatch_queue_t     queue;
    int                  n_failed = 0, n_slow = 0;
    bool                 usable   = true;
};

// A run this many times slower than the best one of its window, and by this much, counts as slow.
static constexpr double T2_COREML_SLOW_FACTOR = 3.0;
static constexpr double T2_COREML_SLOW_MIN_S  = 0.3;
static constexpr int    T2_COREML_MAX_STRIKES = 2;

static double uptime_s() {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; // stands still while the Mac sleeps
}

// Half precision array of fill(row, column), zeros where fill is not called.
template <typename F>
static MLMultiArray * make_array(NSArray<NSNumber *> * shape, size_t rows, size_t cols, size_t row_stride, F && fill) {
    NSError *      error = nil;
    MLMultiArray * a = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&error];
    if (!a) {
        T2_LOG_WARN("%s: %s\n", __func__, error.localizedDescription.UTF8String);
        return nil;
    }
    [a getMutableBytesWithHandler:^(void * bytes, NSInteger size, NSArray<NSNumber *> *) {
        memset(bytes, 0, size);
        std::vector<float> row(cols);
        for (size_t r = 0; r < rows; ++r) {
            fill(r, row.data());
            ggml_fp32_to_fp16_row(row.data(), static_cast<ggml_fp16_t *>(bytes) + r * row_stride, (int64_t) cols);
        }
    }];
    return a;
}

// The first n_enc rows of an output [1, T, width] without the scale. False if any value is not finite.
static bool read_rows(MLMultiArray * a, int n_enc, int width, float scale, std::vector<float> & out) {
    if (!a || a.dataType != MLMultiArrayDataTypeFloat16 || a.shape.count != 3 || a.shape[1].intValue < n_enc ||
        a.shape[2].intValue != width || a.strides[2].intValue != 1) {
        return false;
    }
    out.resize((size_t) n_enc * width);
    float * dst    = out.data();
    const size_t stride = a.strides[1].unsignedLongValue;
    [a getBytesWithHandler:^(const void * bytes, NSInteger) {
        for (int r = 0; r < n_enc; ++r) {
            ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(bytes) + r * stride, dst + (size_t) r * width, width);
        }
    }];
    bool finite = true;
    for (float & v : out) {
        finite = finite && std::isfinite(v);
        v /= scale;
    }
    return finite;
}

static t2_coreml * load(NSString * dir, bool rolling) {
    auto fail = [&](const char * what) {
        T2_LOG_WARN("t2_coreml_load: %s: %s, using the ggml encoder\n", dir.UTF8String, what);
        return nullptr;
    };
    if (@available(macOS 15.0, iOS 18.0, *)) {
    } else {
        return fail("needs macOS 15");
    }
    const double   start = uptime_s();
    NSData *       json  = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"encoder.json"]];
    NSDictionary * meta  = json ? [NSJSONSerialization JSONObjectWithData:json options:0 error:nil] : nil;
    if (![meta isKindOfClass:NSDictionary.class] || [meta[@"format"] intValue] != 1 || [meta[@"type"] isEqual:@"f32"]) {
        return fail("no usable encoder.json");
    }
    std::unique_ptr<t2_coreml> cm(new t2_coreml);
    NSArray * ranges = meta[@"parts"];
    cm->ts_part  = [meta[@"word_timestamp_part"] intValue];
    cm->bnd_part = [meta[@"word_boundary_part"] intValue];
    cm->width    = [meta[@"width"] intValue];
    cm->head_dim = [meta[@"head_dim"] intValue];
    cm->n_mels   = [meta[@"mels"] intValue];
    cm->scale    = [meta[@"scale"] floatValue];
    const int n_parts = (int) ranges.count;
    if (n_parts == 0 || cm->ts_part < 0 || cm->ts_part >= n_parts || cm->bnd_part < 0 || cm->bnd_part >= n_parts ||
        cm->scale <= 0 || cm->head_dim <= 0) {
        return fail("invalid encoder.json");
    }
    cm->ts_layer  = [ranges[cm->ts_part][1] intValue] - 1;
    cm->bnd_layer = [ranges[cm->bnd_part][1] intValue] - 1;
    cm->n_layer   = [ranges.lastObject[1] intValue];

    MLModelConfiguration * config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSMutableArray * parts = [NSMutableArray new];
    NSMutableArray * urls  = [NSMutableArray new];
    for (int i = 0; i < n_parts; ++i) {
        @autoreleasepool {
            NSString * path  = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"encoder-%d.mlmodelc", i]];
            NSError *  error = nil;
            [urls addObject:[NSURL fileURLWithPath:path]];
            // Also when rolling: Core ML compiles the part now if it has to, not during the first run.
            MLModel * model = [MLModel modelWithContentsOfURL:urls[i] configuration:config error:&error];
            if (!model) {
                return fail(error.localizedDescription.UTF8String);
            }
            if (!rolling) {
                [parts addObject:model];
            }
        }
    }
    cm->urls    = urls;
    cm->parts   = parts;
    cm->config  = config;
    cm->rolling = rolling;
    cm->queue = dispatch_queue_create("transcribe2.coreml", DISPATCH_QUEUE_SERIAL);
    for (NSNumber * w in meta[@"windows"]) {
        cm->windows[w.intValue] = {};
    }
    T2_LOG_INFO("t2_coreml_load: encoder blocks on the Neural Engine, %d parts, loaded in %.2f s\n", n_parts,
                uptime_s() - start);
    return cm.release();
}

t2_coreml * t2_coreml_load(const char * dir, bool rolling) {
    @autoreleasepool {
        @try {
            return load(@(dir), rolling);
        } @catch (NSException * e) {
            T2_LOG_WARN("%s: %s: %s, using the ggml encoder\n", __func__, dir, e.reason.UTF8String);
            return nullptr;
        }
    }
}

void t2_coreml_free(t2_coreml * cm) {
    @autoreleasepool {
        delete cm;
    }
}

bool t2_coreml_matches(const t2_coreml * cm, const t2_hparams & hp) {
    return cm->width == hp.n_enc_state && cm->head_dim == hp.enc_head_dim && cm->n_mels == hp.n_mels &&
           cm->n_layer == hp.n_enc_layer && cm->ts_layer == hp.ts_layer && cm->bnd_layer == hp.bnd_layer &&
           hp.sub_factor == 8 && hp.sub_stride == 2 && hp.enc_rope_base == 10000.0f;
}

bool t2_coreml_usable(const t2_coreml * cm) {
    return cm && cm->usable;
}

int t2_coreml_window(const t2_coreml * cm, int n_enc) {
    const auto it = cm->windows.lower_bound(n_enc);
    return it == cm->windows.end() ? 0 : it->first;
}

// The features of the first part, plus what every part takes.
static NSMutableDictionary * make_inputs(t2_coreml * cm, t2_coreml::window & w, int T, const float * mel, int n_frames,
                                         int n_enc, NSMutableDictionary * common) {
    const int hd = cm->head_dim;
    if (!w.cos || !w.sin) {
        auto rope = [&](double (*fn)(double)) {
            return make_array(@[@1, @(T), @1, @(hd)], T, hd, hd, [&](size_t t, float * row) {
                for (int i = 0; i < hd; ++i) {
                    row[i] = (float) fn((double) t * std::pow(10000.0, -2.0 * (i % (hd / 2)) / hd));
                }
            });
        };
        w.cos = rope(std::cos);
        w.sin = rope(std::sin);
    }
    common[@"cos"]  = w.cos;
    common[@"sin"]  = w.sin;
    common[@"keep"] = make_array(@[@1, @1, @(T)], 1, n_enc, T, [&](size_t, float * row) { std::fill_n(row, n_enc, 1.0f); });
    common[@"mask"] = make_array(@[@1, @1, @(T), @(T)], T, T, T, [&](size_t, float * row) {
        std::fill_n(row, n_enc, 0.0f);
        std::fill(row + n_enc, row + T, -10000.0f);
    });
    NSMutableDictionary * in = [common mutableCopy];
    in[@"mel"] = make_array(@[@1, @(8 * T), @(cm->n_mels)], n_frames, cm->n_mels, cm->n_mels, [&](size_t r, float * row) {
        std::copy_n(mel + r * cm->n_mels, cm->n_mels, row);
    });
    for (int i = 0, n = n_frames; i < 3; ++i) {
        n = (n - 1) / 2 + 1;
        in[[NSString stringWithFormat:@"keep%d", i]] = make_array(
            @[@1, @1, @(T << (2 - i)), @1], 1, n, n, [&](size_t, float * row) { std::fill_n(row, n, 1.0f); });
    }
    return in.count == common.count + 4 && common.count == 4 ? in : nil;
}

// A chunk on its way through the parts.
struct coreml_job {
    t2_coreml::window * window;
    int                 n_enc;
    t2_enc_taps *       taps;
    NSDictionary *      in, * common;
    double              seconds = 0; // in the models, without loading them
};

static bool run_part(t2_coreml * cm, int i, MLModel * model, coreml_job & job) {
    NSError *    error = nil;
    const double start = uptime_s();
    MLDictionaryFeatureProvider * features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:job.in error:&error];
    id<MLFeatureProvider> result = features ? [model predictionFromFeatures:features error:&error] : nil;
    MLMultiArray * x = [result featureValueForName:@"out"].multiArrayValue;
    if (!x) {
        T2_LOG_WARN("t2_coreml_encode: part %d: %s\n", i, error.localizedDescription.UTF8String ?: "no output");
        return false;
    }
    t2_enc_taps & taps = *job.taps;
    if ((i == cm->ts_part && !read_rows(x, job.n_enc, cm->width, cm->scale, taps.ts)) ||
        (i == cm->bnd_part && !read_rows(x, job.n_enc, cm->width, cm->scale, taps.bnd)) ||
        (i == (int) cm->urls.count - 1 && !read_rows(x, job.n_enc, cm->width, cm->scale, taps.last))) {
        T2_LOG_WARN("t2_coreml_encode: unusable values from part %d\n", i);
        return false;
    }
    NSMutableDictionary * next = [job.common mutableCopy];
    next[@"x"] = x;
    job.in = next;
    job.seconds += uptime_s() - start;
    return true;
}

static MLModel * load_part(t2_coreml * cm, int i) {
    NSError * error = nil;
    MLModel * model = [MLModel modelWithContentsOfURL:cm->urls[i] configuration:cm->config error:&error];
    if (!model) {
        T2_LOG_WARN("t2_coreml_encode: loading part %d: %s\n", i, error.localizedDescription.UTF8String);
    }
    return model;
}

// All the jobs through one part, then the next. Rolling, a part is loaded while the one before it runs.
static bool run_parts(t2_coreml * cm, std::vector<coreml_job> & jobs) {
    const int        n_parts = (int) cm->urls.count;
    __block MLModel * next   = nil;
    dispatch_group_t loading = dispatch_group_create();
    dispatch_queue_t queue   = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    void (^prepare)(int)     = ^(int i) {
        dispatch_group_async(loading, queue, ^{
            @autoreleasepool {
                @try {
                    next = load_part(cm, i);
                } @catch (NSException * e) {
                    T2_LOG_WARN("t2_coreml_encode: %s\n", e.reason.UTF8String);
                }
            }
        });
    };
    if (cm->rolling) {
        prepare(0);
    }
    bool ok = true;
    for (int i = 0; ok && i < n_parts; ++i) {
        @autoreleasepool {
            @try {
                MLModel * model = nil;
                if (cm->rolling) {
                    dispatch_group_wait(loading, DISPATCH_TIME_FOREVER);
                    model = next;
                    next  = nil;
                    if (model && i + 1 < n_parts) {
                        prepare(i + 1);
                    }
                } else {
                    model = cm->parts[i];
                }
                ok = model != nil;
                for (size_t j = 0; ok && j < jobs.size(); ++j) {
                    ok = run_part(cm, i, model, jobs[j]);
                }
            } @catch (NSException * e) {
                T2_LOG_WARN("t2_coreml_encode: %s\n", e.reason.UTF8String);
                ok = false;
            }
        }
    }
    dispatch_group_wait(loading, DISPATCH_TIME_FOREVER); // it uses cm
    return ok;
}

// Rolling, not at the caller's priority: loading and starting the parts is CPU work, which would wait behind
// everything else on a busy Mac.
static bool run_jobs(t2_coreml * cm, std::vector<coreml_job> & jobs) {
    if (!cm->rolling) {
        return run_parts(cm, jobs);
    }
    __block bool              ok    = false;
    std::vector<coreml_job> * all   = &jobs;
    dispatch_group_t          group = dispatch_group_create();
    dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ ok = run_parts(cm, *all); });
    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    return ok;
}

static bool make_job(t2_coreml * cm, const t2_coreml_chunk & chunk, coreml_job & job) {
    const auto it = cm->windows.lower_bound(chunk.n_enc);
    if (it == cm->windows.end() || chunk.n_frames < 1) {
        return false; // too long for the models: not a failure
    }
    NSMutableDictionary * common = [NSMutableDictionary new];
    job.window = &it->second;
    job.n_enc  = chunk.n_enc;
    job.taps   = chunk.taps;
    job.in     = make_inputs(cm, it->second, it->first, chunk.mel, chunk.n_frames, chunk.n_enc, common);
    job.common = common;
    return true;
}

// Counts failures and slow runs, and gives up on the Neural Engine after a few in a row.
static void note_result(t2_coreml * cm, bool ok, const std::vector<coreml_job> & jobs) {
    if (!ok) {
        cm->n_failed++;
    }
    for (size_t j = 0; ok && j < jobs.size(); ++j) {
        const double seconds = jobs[j].seconds;
        double &     best_s  = jobs[j].window->best_s[cm->rolling && j == 0];
        if (seconds > T2_COREML_SLOW_FACTOR * best_s && seconds > best_s + T2_COREML_SLOW_MIN_S) {
            cm->n_slow++; // the result is still good
        } else {
            cm->n_slow = 0;
            best_s     = std::min(best_s, seconds);
        }
    }
    if (cm->usable && std::max(cm->n_failed, cm->n_slow) >= T2_COREML_MAX_STRIKES) {
        cm->usable = false;
        T2_LOG_WARN("t2_coreml_encode: the Neural Engine %s repeatedly, using the ggml encoder from here on\n",
                    cm->n_failed >= T2_COREML_MAX_STRIKES ? "failed" : "was slow");
    }
}

bool t2_coreml_encode(t2_coreml * cm, const float * mel, int n_frames, int n_enc, t2_enc_taps & taps,
                      const std::function<void()> & prepare_next) {
    @autoreleasepool {
        std::vector<coreml_job> jobs(1);
        if (!make_job(cm, { mel, n_frames, n_enc, &taps }, jobs[0])) {
            return false;
        }
        bool ok = false;
        if (jobs[0].in) {
            bool *                    done = &ok;
            std::vector<coreml_job> * all  = &jobs;
            if (prepare_next) {
                dispatch_group_t group = dispatch_group_create();
                dispatch_group_async(group, cm->queue, ^{ *done = run_jobs(cm, *all); });
                prepare_next();
                dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            } else {
                ok = run_jobs(cm, jobs);
            }
        }
        T2_LOG_DEBUG("%s: %d frames: %.1f ms\n", __func__, n_enc, jobs[0].seconds * 1e3);
        note_result(cm, ok, jobs);
        return ok;
    }
}

bool t2_coreml_rolling(const t2_coreml * cm) {
    return cm && cm->usable && cm->rolling;
}

void t2_coreml_encode_group(t2_coreml * cm, const std::vector<t2_coreml_chunk> & chunks) {
    @autoreleasepool {
        std::vector<coreml_job> jobs;
        for (const auto & chunk : chunks) {
            coreml_job job;
            if (make_job(cm, chunk, job) && job.in) {
                jobs.push_back(job);
            }
        }
        if (jobs.empty()) {
            return;
        }
        // Changing the window between chunks costs time, in every part.
        std::stable_sort(jobs.begin(), jobs.end(),
                         [](const coreml_job & a, const coreml_job & b) { return a.window < b.window; });
        const bool ok = run_jobs(cm, jobs);
        note_result(cm, ok, jobs);
        for (auto & job : jobs) {
            if (!ok) {
                *job.taps = {};
            }
        }
    }
}
