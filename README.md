# transcribe2kr.cpp

**Local Korean speech-to-text for long meetings on Apple Silicon.**
[Cohere Transcribe 2](https://cohere.com/blog/transcribe-2) (2B) in C/C++, with the encoder on the
Apple Neural Engine and the decoder on Metal. Runs offline with no Python or PyTorch at runtime.

> 긴 한국어 회의를 Mac에서 빠르고 발열 적게 전사하는 엔진입니다. 인코더를 Neural Engine으로 옮겨
> 95분 회의를 1분 남짓에 끝내며, 정확도는 GPU와 사실상 같습니다. 반복 루프 방지, 이름·용어 힌트,
> Silero VAD를 더했고, macOS 앱 [Tact](https://github.com/jayl930/tact)의 전사 엔진으로 쓰입니다.

| On a fanless M4 MacBook Air | Metal (GPU) | **Neural Engine** |
| --- | ---: | ---: |
| 95-minute meeting | 2 min 58 s | **1 min 3 s** (90× real time) |
| Energy for that meeting | 3,486 J | **996 J** |
| Chip temperature after a 10-minute meeting | 88–91°C | **67–69°C** |
| Korean error rate (FLEURS, 382 sentences) | 2.25% | **2.25%** |

## Background

Cohere Transcribe 2 is accurate on Korean, but running it on a laptop for long meetings exposes two
issues that short benchmark clips miss:

1. **Repetition loops.** Backchannels (네, 아), quiet far-field speech, and background noise push
   greedy decoding into loops ("네. 네. 네. …" ×190) that wipe out the rest of a 35 s chunk.
2. **Heat and throttling.** The encoder accounts for 82–88% of the compute. On the GPU it draws
   15–17 W, so a fanless MacBook Air throttles after about a minute—dropping to ~6 W on a 95-minute
   meeting and heating up the laptop while you work.

## Results

Measured on an Apple M4 MacBook Air (24 GB, fanless), macOS 27, 2B model, with the flags a meeting
app uses (`-l ko -wt --guard --max-tps 8`, Silero VAD). The Mac was idle and cooled down before each
run. See [Measurement setup](#measurement-setup).

### Speed, power, and heat

| | Metal (GPU) | Neural Engine |
| --- | ---: | ---: |
| 10-min meeting, speech chunks | 16 s | **7.2 s** |
| 10-min meeting, cut at speaker changes (as Tact does) | 17.0 s | **10.3 s** |
| Encoder alone, 10-min meeting | 14.0 s | **3.9–4.4 s** |
| 95-min meeting | 178 s | **63 s** |
| Mac average power, 10-min meeting | 26 W | **11–14 W** |
| Mac average power, 95-min meeting | 20 W* | **16 W** |
| Energy, 95-min meeting | 3,486 J | **996 J** |
| Chip temperature at the end, 10-min meeting | 88–91°C | **67–69°C** |
| Chip temperature at the end, 95-min meeting | — | **64°C** |
| System memory in use while transcribing | +2.7 GB | +2.7 GB |

\* Lower than the 10-minute run because the GPU throttles: after about a minute its power falls from
~15 W to ~6 W.

Inside the Tact app (where speaker diarization runs first), a 10-minute meeting takes 14–16 s instead
of 20 s, at 11–14 W instead of 24 W, and peaks at 74–75°C instead of 87°C.

### Accuracy

| Test set | Metric | Metal (GPU) | Neural Engine | Same text |
| --- | --- | ---: | ---: | ---: |
| FLEURS Korean, test (382 sentences) | CER | 2.246% | 2.246% | 379 / 382 |
| Zeroth Korean (457 sentences) | CER | 4.61% | 4.63% | 449 / 457 |
| FLEURS English, test (647 sentences, 106 min) | WER | 5.17% | 5.15% | 628 / 647 |

On 10-minute Korean meeting recordings, 0.2–0.5% of characters differ between the two engines,
typically a single word in a sentence. Word timestamps agree within 20 ms for 99.5% of words.

Output is not bit-identical because the Neural Engine computes in fp16 and stores int8 weights with
one scale per row instead of one per 32 values. Where the two disagree, the official fp32 model more
often matches the GPU (21 of 27 spots in one meeting), though overall error rates on the test sets
are effectively the same. Leaving `--coreml-encoder` off keeps the GPU output.

### Repetition loops

In 10- and 95-minute test meetings, plain greedy decoding lost whole chunks to loops (including a
"B.C.C.C…" loop in the 95-minute recording). With `--guard` enabled, no chunks were lost. The guard
only adds time on chunks that actually loop: 3–10% total overhead with 2B.

### Measurement setup

- **Speed:** wall time of `transcribe2-cli` from start to exit, including model and audio loading.
- **Power and heat:** Mac power from SMC or `powermetrics`, chip temperature from SMC, idle and
  cooled down before each run.
- **Memory:** growth in wired memory during a run and peak process footprint (`/usr/bin/time -l`).
- **Accuracy:** CER and WER on official test splits using the same text normalizer for both engines.
  (FLEURS English scores British spellings and missing reference spans as errors for both engines.)
- **Conversion checks:** each Core ML part was first checked in fp32 on CPU against the official
  `transformers` model (max relative error `1.7e-4` across all 48 blocks) and verified for padding
  equivalence (to `2.3e-5`), before testing int8 weights and fp16 compute.
- **Not tested yet:** other Macs (M1–M3, 8 GB RAM), macOS 15, live recordings.

## How it works

```
audio ──► Silero VAD ──► speech chunks (≤ 35 s, or caller-provided turns)
            │
            ▼
        log-mel (C++, bit-exact with transformers)
            │
            ▼
   ┌─────────────────────────────────────────────┐
   │ Neural Engine (Core ML)                     │
   │ subsampling + 48 conformer blocks           │──► falls back to Metal
   │ 6 parts, int8 weights, fp16 compute         │    per chunk on failure
   └─────────────────────────────────────────────┘
            │ residuals after blocks 8, 24, and 48
            ▼
   ┌─────────────────────────────────────────────┐
   │ Metal (ggml)                                │
   │ final norm, cross-attention K/V,            │
   │ CTC + word-boundary heads (10 ms timestamps)│
   │ greedy decoder ─► loop guard ─► hotwords    │
   └─────────────────────────────────────────────┘
            │
            ▼
   words with timestamps, log-probs, review flags
```

- **Why split here:** the encoder does most of the work and runs well on the Neural Engine. The
  decoder is small, sequential, and 6–8× slower on the Neural Engine, so it stays on Metal with the
  KV caches.
- **fp16 safety:** a few residual channels reach 7,000 and one feed-forward product reaches 26,000
  (fp16 max is 65,504). Each branch added to the residual is scaled by 1/8 (folded into the weights),
  and RMSNorm divides by the max value first to avoid overflow.
- **Two window sizes** (12 s and 35 s): short chunks skip paying for 35 s of compute, and macOS only
  has to compile two shapes.
- **First run:** macOS compiles the Core ML models for the Neural Engine once (~1 min), and again if
  the folder moves or the app or macOS updates. Subsequent loads take ~0.2 s. Meeting apps should
  warm this up in the background and use Metal until ready (as Tact does).
- **Memory:** the six parts hold about 2.4 GB of wired memory while they are loaded. With
  `--coreml-rolling` (`coreml_rolling` in the C API) each run loads a part while the one before it
  runs and lets it go after it: on an M4 MacBook Air live pieces took 0.3–0.5 GB on average instead
  of 2.4 GB, with the text 0.2 s later, and a 10-minute file peaked at 1.25 GB instead of 2.98 GB at
  the same speed. The output is the same.

## What this project adds

Built on top of [hydai/transcribe2.cpp](https://github.com/hydai/transcribe2.cpp), a ggml port that
matches the official `transformers` output exactly:

- **Neural Engine encoder** (`--coreml-encoder`): Core ML conversion and runtime integration
  alongside Metal, with per-chunk fallback.
- **Loop guard** (`--guard`): checks each chunk for word runs (same word ×5), repeated 8-word blocks
  (×3), repeated token blocks, zlib compression ratio above 2.4, and more than 5 words/s. Looping
  chunks retry at temperature 0.2 / 0.4 / 0.6, then split at their quietest point and re-decode, and
  as a last resort get trimmed. Segment flags record what happened; `needs_review` marks items to
  check manually.
- **Token cap** (`--max-tps 8`): stops decoding at a set number of tokens per second of audio.
- **Silero VAD v6** in C++ (Accelerate, 1.2 MB weights bundled): matches PyTorch to `5e-6` and scans
  a 10-minute recording in 0.11 s. Skips silences of 2 s or longer. Leaves Korean FLEURS CER unchanged
  while running ~30% faster.
- **Hotwords** (`--hotword`): attendee names or terms. Re-decodes a chunk only when the initial
  transcript has a near miss (similar jamo spelling), replacing just that span.
- **Caller chunks** (`--chunks`): custom chunk boundaries such as speaker turns from a diarizer.
  Cutting at speaker changes in Tact reduced mixed-speaker lines from 11% to 1.4%.
- **Log-probs** per token, word, and segment for highlighting uncertain words.
- **`transcribe2.xcframework`** for macOS apps (`import transcribe2` from Swift).

Use the **2B** model for meetings. Nano works, but loops more, does not support hotwords, and has no
Neural Engine conversion.

## Quick start

```bash
git clone --recursive https://github.com/jayl930/transcribe2kr.cpp && cd transcribe2kr.cpp
make                                  # build (Metal and Core ML on macOS)
```

Download prebuilt models from
[Hugging Face](https://huggingface.co/Jayl930/cohere-transcribe-2.0-transcribe2kr-GGUF)
(`cohere-transcribe-2.0-q8_0.gguf`, plus `cohere-transcribe-2.0-encoder-coreml.zip` unzipped into a
`coreml-encoder` directory for the Neural Engine), or build them locally:

```bash
make models MODEL=2b                  # download, convert and quantize 2B (q8_0)
pip install numpy gguf coremltools    # the Core ML step also needs Xcode
python scripts/convert-coreml-encoder.py models/cohere-transcribe-2.0 -o models/coreml-encoder
```

Transcribe a Korean meeting with all features enabled:

```bash
./build/bin/transcribe2-cli -m models/cohere-transcribe-2.0-q8_0.gguf -l ko \
    --coreml-encoder models/coreml-encoder \
    --guard --max-tps 8 --vad-model assets/silero-vad-v6.gguf \
    --hotword 김민수 --hotword 온프레미스 \
    -wt -ojson meeting.m4a
```

Omit `--coreml-encoder` to run entirely on Metal. `make help` lists build targets. Non-WAV formats
are decoded via `ffmpeg`.

### Added options

| Option | Meaning |
| --- | --- |
| `--coreml-encoder DIR` | Run the encoder on the Neural Engine (macOS 15+, Apple Silicon) |
| `--coreml-rolling` | With `--coreml-encoder`: load the encoder's parts for each run instead of keeping them (about 2 GB less memory) |
| `--guard` | Detect and repair repetition loops |
| `--guard-temps N`, `--no-guard-split` | Temperature retries (3); disable splitting |
| `--guard-cr X`, `--guard-wps X` | Compression ratio (2.4) and words/s (5.0) thresholds |
| `--max-tps X` | Token cap per second of audio (0: off; 8 recommended) |
| `--vad-model FILE`, `--vad-threshold X` | Silero VAD: transcribe only speech (threshold 0.3) |
| `--vad-only` | Print detected speech regions and chunks only |
| `--chunks FILE` | Transcribe only these chunks (`t0 t1` per line, seconds) |
| `--hotword WORD`, `--hotword-bias X` | Names or terms to favor (repeatable; bias 8.0) |

Upstream options still work: `-l`, `--clean`, `-wt`, `-otxt -ojson -osrt -ovtt`, `-b N`, forced
alignment, and streaming. See the [upstream README](docs/upstream-README.zh-TW.md) (Chinese) and the
English [design](docs/feasibility-and-design.md) and [streaming](docs/streaming.md) notes.

## C API

```c
#include "transcribe2.h"

struct t2_context_params cp = t2_context_default_params();
cp.coreml_encoder = "models/coreml-encoder";             // optional: Neural Engine
cp.coreml_rolling = true;                                // optional: about 2 GB less memory, text 0.2 s later
struct t2_context * ctx = t2_init_from_file("model.gguf", cp);
struct t2_silero  * vad = t2_silero_init("assets/silero-vad-v6.gguf");

float * pcm; int n;
t2_load_audio_file("meeting.wav", &pcm, &n);            // 16 kHz mono float

double * chunks = NULL;
int n_chunks = t2_silero_chunks(vad, pcm, n, t2_vad_default_params(), &chunks);

struct t2_full_params p = t2_full_default_params();
p.language         = "ko";
p.timestamps       = T2_TIMESTAMPS_BOUNDARY;
p.loop_guard       = true;
p.max_tokens_per_s = 8;
p.chunk_bounds     = chunks;
p.n_chunk_bounds   = n_chunks;

if (n_chunks > 0 && t2_full(ctx, p, pcm, n) == 0) {
    for (int i = 0; i < t2_full_n_segments(ctx); ++i)
        printf("%s%s\n", t2_full_get_segment_needs_review(ctx, i) ? "[check] " : "",
               t2_full_get_segment_text(ctx, i));
}
t2_vad_free(chunks);
t2_free_audio(pcm);
t2_silero_free(vad);
t2_free(ctx);
```

To cancel a run, set `p.abort_callback` (and `p.abort_user_data`). It is polled before every encoder
run and decoder step, so `t2_full` returns `T2_ERR_ABORTED` within one step and discards partial
results.

For audio that is still being recorded, `t2_silero_state_init` and `t2_silero_push` keep Silero's memory
between calls: push the audio piece by piece and get the probability of each finished 32 ms window.

Set `p.skip_logprobs = true` if you read no log-probs: they are then not computed, the getters return
`NAN`, and text, times and flags stay the same.

The full API, including segment flags and log-probs, is in [`include/transcribe2.h`](include/transcribe2.h).
Function names keep upstream's `t2_` prefix to make merging upstream fixes straightforward.

### macOS framework

```bash
scripts/build-xcframework.sh          # → build-apple/transcribe2.xcframework
```

## Files added

```
src/t2-coreml.*                     encoder on the Apple Neural Engine
scripts/convert-coreml-encoder.py   Core ML conversion from the official checkpoint
src/t2-guard.*                      loop detection and repair
src/t2-silero.*                     Silero VAD v6 in C++
assets/silero-vad-v6.gguf           Silero VAD weights (MIT)
scripts/convert-silero-vad.py       builds the weights file from the silero-vad package
scripts/build-xcframework.sh        macOS framework build
```

Changes inside upstream files are marked `(transcribe2kr)`.

## License and credits

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream authors and third-party notices, including Silero VAD (MIT). Model weights are not included; Cohere releases Transcribe 2 under Apache 2.0.

Built on [hydai/transcribe2.cpp](https://github.com/hydai/transcribe2.cpp) and
[ggml](https://github.com/ggml-org/ggml), with loop-guard ideas from
[whisper.cpp](https://github.com/ggml-org/whisper.cpp) and VAD from
[Silero](https://github.com/snakers4/silero-vad).

This is a community project not affiliated with, endorsed by, or sponsored by Cohere. "Cohere" and "Transcribe" are trademarks of their owners and are used only to identify the model this software runs.
