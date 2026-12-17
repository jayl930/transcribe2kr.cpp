# transcribe2kr.cpp

Local Korean speech-to-text for long, real-world meetings, built on
[Cohere Transcribe 2](https://cohere.com/blog/transcribe-2)
([2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) /
[Nano 450M](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)) and
[ggml](https://github.com/ggml-org/ggml). No Python or PyTorch at runtime.

> 긴 한국어 회의를 로컬에서 안정적으로 전사하기 위한 엔진입니다. 반복 루프 방지, Silero VAD,
> 이름·용어 힌트를 추가했고, macOS 앱 [Tact](https://github.com/jayl930/tact)의 전사 엔진으로 쓰입니다.

This is a fork of [hydai/transcribe2.cpp](https://github.com/hydai/transcribe2.cpp). The upstream
engine matches the official `transformers` output exactly. This fork adds what long Korean meetings
need on top of it. The model still supports its other 13 languages, but this repo is tuned and
tested for Korean.

## What this fork adds

Real meetings break the plain model in ways short benchmark clips don't. Backchannels (네, 아),
quiet voices far from the mic, and background noise make greedy decoding fall into **repetition
loops** ("네. 네. 네. …" ×190) that wipe out the real speech in that ~35 s chunk. This fork fixes
that and adds a few things a meeting app needs:

- **Loop guard.** Every chunk is checked for word runs (the same word ×5), repeated 8-word blocks
  (×3), repeated token blocks, a too-high zlib compression ratio (> 2.4) and too many words per
  second (> 5). A looping chunk is retried at temperature 0.2 / 0.4 / 0.6. If it still loops, it is
  split at its quietest point and both halves are decoded again. As a last resort the repeats are
  trimmed. Each segment carries flags saying what happened, and `needs_review` marks anything a
  person should check.
- **Token cap.** Decoding stops at a set number of tokens per second of audio (8 works well).
- **Silero VAD v6**, rewritten in C++ (Accelerate, ~1.2 MB of weights bundled). It matches the
  official PyTorch model to 5e-6 and runs a 10-minute recording in 0.11 s. Only silences of 2 s or
  more are skipped, so almost no speech is lost.
- **Hotwords.** Pass attendee names or terms. A chunk is decoded again only where the plain
  transcript has a near miss (similar jamo spelling), and only that span is replaced. 2B only.
- **Log-probs** per token, word and segment, to highlight words worth a second look.
- **Caller chunks.** Pass your own chunk boundaries, for example speaker turns from a diarizer.
- **`transcribe2.xcframework`** for macOS apps (Apple Silicon, Metal, `import transcribe2` from Swift).

## Results (Korean)

Apple M4 MacBook Air (24 GB), macOS 27.

| | 2B q8_0 | Nano q8_0 |
| --- | ---: | ---: |
| FLEURS-ko CER (100 utterances) | 2.46% | ~3.1% |
| Loops on real meetings (10 min, 95 min), upstream → this fork | loops → 0 | 9 → 0 |

On a 95-minute in-person meeting with the 2B model: 24× real time with the guard alone, and 33×
with Silero VAD on. The guard costs 3–10% (2B) or ~15% (Nano), and only on chunks that loop.

Use **2B** for meetings. Nano is faster but loops more and can't use hotwords.

## Quick start

```bash
git clone --recursive https://github.com/jayl930/transcribe2kr.cpp && cd transcribe2kr.cpp
make                                  # build (Metal on macOS)
make models MODEL=2b                  # download, convert and quantize 2B (q8_0)
```

Transcribe a Korean meeting with everything on:

```bash
./build/bin/transcribe2-cli -m models/cohere-transcribe-2.0-q8_0.gguf -l ko \
    --guard --max-tps 8 --vad-model assets/silero-vad-v6.gguf \
    --hotword 김민수 --hotword 온프레미스 \
    -wt -ojson meeting.m4a
```

`make help` lists all build targets. Formats other than WAV are decoded with `ffmpeg`.

### Options added by this fork

| Option | Meaning |
| --- | --- |
| `--guard` | Detect and repair repetition loops |
| `--guard-temps N`, `--no-guard-split` | Temperature retries (3); turn off splitting |
| `--guard-cr X`, `--guard-wps X` | Compression ratio (2.4) and words/s (5.0) thresholds |
| `--max-tps X` | Token cap per second of audio (0: off; 8 recommended) |
| `--vad-model FILE`, `--vad-threshold X` | Silero VAD: transcribe only speech (threshold 0.3) |
| `--vad-only` | Print the speech regions and chunks only |
| `--chunks FILE` | Transcribe only these chunks (`t0 t1` per line, seconds) |
| `--hotword WORD`, `--hotword-bias X` | Names or terms to favour (repeatable; bias 8.0) |

All upstream options still work: `-l`, `--clean`, `-wt`, `-otxt -ojson -osrt -ovtt`, `-b N`,
forced alignment and streaming. See [the upstream README](docs/upstream-README.zh-TW.md) (Chinese) and the English [design](docs/feasibility-and-design.md) and [streaming](docs/streaming.md) notes.

## C API

```c
#include "transcribe2.h"

struct t2_context * ctx = t2_init_from_file("model.gguf", t2_context_default_params());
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

To cancel a run, set `p.abort_callback` (and `p.abort_user_data`): it is polled before every encoder run and
decoder step, so `t2_full` returns `T2_ERR_ABORTED` within one step (well under a second with the 2B model) and keeps
no results.

The full API, including segment flags and log-probs, is in [`include/transcribe2.h`](include/transcribe2.h).
Function names keep upstream's `t2_` prefix so upstream fixes can still be merged.

### macOS framework

```bash
scripts/build-xcframework.sh          # → build-apple/transcribe2.xcframework
```

## Encoder on the Apple Neural Engine

```bash
pip install numpy gguf coremltools
python scripts/convert-coreml-encoder.py models/cohere-transcribe-2.0 -o cohere-encoder
transcribe2-cli -m model.gguf --coreml-encoder cohere-encoder audio.wav
```

Core ML runs the encoder blocks and Metal everything else. If it fails, the Metal encoder takes over. The first
run takes about a minute longer, while macOS prepares the models. Needs macOS 15.

## Files added by this fork

```
src/t2-guard.*                  loop detection and repair
src/t2-silero.*                 Silero VAD v6 in C++
assets/silero-vad-v6.gguf       Silero VAD weights (MIT)
scripts/convert-silero-vad.py   makes the weights file from the silero-vad package
src/t2-coreml.*                 encoder blocks on the Apple Neural Engine
scripts/convert-coreml-encoder.py   makes its Core ML models from the official checkpoint
scripts/build-xcframework.sh    macOS framework build
```

Changes inside upstream files are marked `(transcribe2kr)`.

## License

[Apache License 2.0](LICENSE), like upstream. See [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the upstream authors and third-party code,
including Silero VAD (MIT). Model weights are not included: Cohere releases Transcribe 2 under
Apache 2.0.

This is a community project. It is not affiliated with, endorsed by, or sponsored by Cohere.
"Cohere" and "Transcribe" are trademarks of their owners and are used only to name the model this
software runs.

Thanks to [hydai/transcribe2.cpp](https://github.com/hydai/transcribe2.cpp) for the engine,
[whisper.cpp](https://github.com/ggml-org/whisper.cpp) for the loop-guard ideas, and
[Silero](https://github.com/snakers4/silero-vad) for the VAD.
