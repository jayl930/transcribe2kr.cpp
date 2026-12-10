# Streaming Recognition: Mainstream Approaches and the transcribe2.cpp Design

_From upstream [transcribe2.cpp](https://github.com/hydai/transcribe2.cpp), translated from Chinese. The measurements below are upstream's (Apple M5 Max)._

Cohere Transcribe 2 is an **offline** model: the encoder is a FastConformer with bidirectional attention, trained to see the whole audio clip at once,
and the model card states plainly "No native streaming". To get real-time (streaming) recognition, the only option is the same one the Whisper ecosystem uses:
add a "streaming strategy" layer around the offline model. It keeps re-recognizing the most recent audio, then decides which words are stable enough to emit.

## 1. How the Mainstream Frameworks Do It

| Framework | Model | Streaming strategy | Pros | Cons |
| --- | --- | --- | --- | --- |
| **whisper.cpp** `whisper-stream` | Whisper | (a) Fixed-step sliding window: every `--step` (e.g. 500 ms), re-recognize the most recent `--length` (e.g. 5 s) of audio as a whole and overwrite the same line; every `length/step` updates, start a new line, keep `--keep` ms of overlap, and use the previous line's text as the prompt. (b) VAD mode: every 2 seconds, use an energy VAD (`vad_simple`: high-pass filter + energy of the last 1 s vs. energy of the whole segment) to decide whether a sentence has finished, and only then recognize the most recent `--length` of audio | Simple | (a) No distinction between stable and unstable text; window boundaries cut or duplicate words. (b) Latency is at least one full sentence |
| **whisper_streaming** (UFAL, 2023) | Whisper | **LocalAgreement-2**: the audio buffer keeps growing; every time at least 1 s of new audio arrives, the whole buffer is re-recognized (with word timestamps), and only the **longest common prefix** of two consecutive hypotheses is confirmed and emitted. When the buffer exceeds 15 s, it is trimmed at the end of an already-confirmed sentence/segment. The last 200 characters of confirmed text are used as the init prompt. Optional Silero VAD for sentence segmentation (VAC) | High quality, stable; about 3.3 s latency in the paper | Recomputes the whole buffer every time; needs word timestamps |
| **SimulStreaming** (UFAL, 2025) | Whisper | **AlignAtt**: decode token by token and watch where cross-attention aligns; as soon as attention falls into the last `frame_threshold` frames of the audio (the "danger zone"), stop and wait for more audio | About 5x faster than whisper_streaming, lower latency | Needs cross-attention weights and threshold tuning |
| **WhisperLive** (Collabora) | faster-whisper / TensorRT | VAD filtering; repeatedly recognize unconfirmed audio; treat all segments except the last as complete; force confirmation if the same output repeats N times; trim beyond 25 s | Complete engineering (WebSocket server) | Depends on Whisper's segment splitting |
| **sherpa-onnx** | Native streaming models (Zipformer transducer, Paraformer) + offline models | Native streaming models decode chunk by chunk. Offline models use **Silero VAD to split sentences**: while the speaker is talking, the current sentence is re-decoded every 0.2 s to give a "tentative result", and a final decode runs once the VAD detects the end of the sentence | Simple, low latency | No mid-sentence confirmation for long sentences; needs a VAD model |
| **NeMo** | FastConformer CTC/RNNT (cache-aware), Canary (AED) | Cache-aware streaming needs a model **trained with limited right-side context**; AED uses synchronization policies such as wait-k / AlignAtt | True low latency | Needs a specially trained model |
| **vLLM** (officially recommended) | Cohere Transcribe 2, etc. | Split into segments by VAD, then stream each segment's result over a WebSocket | High throughput | Sentence-level only; no partial results within a sentence |

In summary, for encoder-decoder models that are **not trained for streaming**, the mainstream approaches fall into three groups:

1. **VAD sentence splitting + re-decoding** (whisper.cpp VAD mode, sherpa-onnx, vLLM, WhisperLive): output is per sentence,
   and within a sentence there are only tentative results.
2. **Overlapping window + agreement confirmation** (LocalAgreement in whisper_streaming): stable words can be confirmed at any moment,
   but word timestamps are needed to trim the buffer.
3. **Attention-alignment synchronization policy** (AlignAtt in SimulStreaming): decoding itself avoids the incomplete tail of the audio.

## 2. Transcribe 2's Characteristics

| Property | Impact on streaming |
| --- | --- |
| Encoder has global bidirectional attention and is not trained for streaming | Cache-aware streaming is not possible; every update must recompute the encoder over the whole buffer (but this is fast: Nano on Metal takes only about 25 ms for 35 s) |
| **No text prompt support** | Cannot extend context with an init prompt as Whisper does, so confirmed text is used as a forced decoder prefix instead (see below) |
| **Built-in word timestamps** (CTC head 80 ms, boundary head 10 ms, from the same encoder pass as the transcription) | The timestamps LocalAgreement needs are readily available, and they also allow trimming the buffer exactly between words and detecting end-of-sentence pauses |
| **No hallucination on silence** (HushBench 0%) | VAD is not required for correctness; it is only used to save compute and to split sentences |
| Automatic language detection is less accurate for audio shorter than 4 s | Specifying the language is recommended for streaming; automatic mode also works |

## 3. The transcribe2.cpp Streaming Design

It adopts whisper_streaming's **LocalAgreement-2** as the core, then uses the model's own timestamps and a "forced prefix" to cover what Whisper cannot do:

```
audio --feed--> buffer (<= 30 s, starting from the end of some confirmed word)
                 | one update for every step_ms (default 500 ms) of new audio:
                 v
  (1) Energy VAD: no speech in the buffer and no pending words -> keep only the last 1 s, skip
  (2) Features + encoder (over the whole buffer)
  (3) Decoder: prompt + "confirmed words in the buffer" as a forced prefix (one prefill), then greedily decode only the new words after it
  (4) Alignment head: align the whole text to the buffer -> start/end time of each new word (10 ms)
  (5) LocalAgreement-2: longest common prefix of the new and previous hypotheses -> confirm (final)
      Plus a guard: a word whose end is less than guard_ms (default 200 ms) from the end of the buffer is not confirmed, to avoid confirming a half-cut word
  (6) Endpoint: VAD silence after the last word >= endpoint_ms (default 800 ms) -> confirm everything, start a new line,
      and restart the buffer from just after the last word
  (7) Trim: buffer > trim_ms (default 15 s) -> cut the earlier part at a confirmed sentence end (. ? ! etc.) or at the longest pause between confirmed words;
      buffer > max_ms (30 s, model limit 35 s) -> force-confirm the earlier words, then trim
```

Differences from other approaches:

* **Forced prefix instead of init prompt**: the confirmed words in the buffer are fed to the decoder as forced tokens (one prefill, no step-by-step decoding),
  so the model only has to continue with the new words. Benefits: (1) the confirmed part is guaranteed to stay consistent, with no changed or repeated words caused by re-recognition;
  (2) it saves the time of repeated decoding; (3) the model still sees both the audio and the text, so context (capitalization, punctuation) carries over.
* **Timestamps come from the model itself**: no separate alignment model is needed, and trim points fall in the gaps between words, so words are never cut.
* **Guard + LocalAgreement**: conceptually close to AlignAtt's "danger zone at the tail", but decided using the alignment head's timestamps,
  so there is no need to extract cross-attention.
* **VAD only saves compute and splits sentences**: a simple built-in energy VAD (adaptive noise floor) is used, so no separate VAD model needs to be downloaded.

## 4. API and Tools

* C API: `t2_stream_init` / `t2_stream_feed` (feed audio; updates automatically when needed) / `t2_stream_finish`,
  plus query functions for confirmed text, tentative text, word timestamps, and endpoint events (see `include/transcribe2.h`).
* `transcribe2-stream`: 16 kHz PCM from the microphone (miniaudio), a file (fed at real-time speed or as fast as possible with `--fast`), or stdin;
  in the terminal, confirmed text is shown normally and tentative text is overwritten live in gray; `--json` outputs events for programmatic use;
  in file mode it reports the confirmation latency (end of the word -> time it was confirmed) and the final result.

## 5. Measurements (Apple M5 Max)

`transcribe2-stream --fast --compare`: processes the whole file in streaming fashion (latency is measured in stream time, i.e. the lower bound with compute time not counted),
and compares against the offline transcription from the same model. Latency = time the word was confirmed - time the word ended in the audio.

98.6 seconds of English (Nano q8_0, Metal, `-l en`):

| Setting | Mean latency | Median | p90 | WER difference vs. offline transcription | Compute speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--step 250` | 0.54 s | 0.48 s | 0.88 s | 3.03% | 11x real time |
| **Default** (step 500, guard 200, LocalAgreement-2, forced prefix) | 1.00 s | 0.88 s | 1.29 s | 1.82% | 20x real time |
| `--step 1000` | 1.68 s | 1.59 s | 2.18 s | 1.82% | 34x real time |
| `--agreement 3` | 1.55 s | 1.35 s | 2.13 s | 1.82% | 19x real time |
| `--no-prefix` (no forced prefix; re-decodes the whole buffer each time, like whisper_streaming) | 0.87 s | 0.83 s | 1.22 s | 1.82% | 14x real time |
| `--ctc` (80 ms timestamps) | 0.94 s | 0.86 s | 1.28 s | 1.82% | 20x real time |

The remaining 1.82% difference is concentrated in passages where the model itself is uncertain (for example, hearing the same ambiguous word as "Oroctive" or "Prerogative").
The forced prefix saves about 30% of compute with identical output.

Other observations:

* **8.4 minutes, 14 languages alternating (automatic language detection)**: mean latency 0.83 s (Nano) / 0.79 s (2B),
  compute 18x / 7.8x real time; the character-level difference from the offline result is 5.96%. Comparing the differences showed that several sentences were **missed by the offline run but present in the streaming run**
  (offline splits the audio into 35 s segments, and when a segment contains two languages, automatic language mode occasionally skips one of them); streaming splits sentences at pauses, and detects the language of each sentence independently.
* **CJK**: Chinese and Japanese are confirmed per token, with confirmation latency of 0.7-0.9 s. For streaming, byte-fallback tokens are merged back into complete characters
  (the official timestamp code treats each byte as a separate "�" character; offline mode still matches the official behavior).
* **CPU only** (6 threads + Accelerate): Nano 4.4x real time, 2B 1.25x real time (`--step 1000` is recommended for 2B on CPU).
* Microphone (miniaudio), stdin (`ffmpeg ... -f s16le - | transcribe2-stream -m ... -`), and real-time file playback have all been tested.

## 6. Usage

```bash
make stream L=en                                   # microphone
make stream FILE=talk.wav L=en                     # stream a file at real-time speed
./build/bin/transcribe2-stream -m model.gguf -l zh --json              # JSON events (partial / final / endpoint)
./build/bin/transcribe2-stream -m model.gguf -l en --fast --compare a.wav  # latency and accuracy evaluation
```
