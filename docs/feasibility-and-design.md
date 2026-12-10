# transcribe2.cpp — Feasibility Analysis and Design

_From upstream [transcribe2.cpp](https://github.com/hydai/transcribe2.cpp), translated from Chinese. It records how the port was designed and validated; the measurements are upstream's (Apple M5 Max)._

This document records the feasibility analysis and design decisions for porting Cohere Transcribe 2
(`CohereLabs/cohere-transcribe-2.0` and `CohereLabs/cohere-transcribe-2.0-nano`) to a pure C/C++ inference program.

## 1. Target Model Overview

| Item | Transcribe 2 (2B) | Transcribe 2 Nano (450M) |
| --- | --- | --- |
| Weights | `model.safetensors` BF16, 4.29 GB | `model.safetensors` BF16, 0.91 GB |
| Parameters | 2147M (encoder blocks 1968M, decoder 152M, alignment heads 21M) | 456M (encoder 358M, decoder 85M, alignment heads 13M) |
| Encoder | FastConformer variant, 48 layers, d=1280, 8 heads (head_dim 160), FFN 3840 | 24 layers, d=768, 8 heads (head_dim 96), FFN 2304 |
| Decoder | Transformer, 8 layers, d=1024, GQA 8q/4kv, head_dim 128, FFN 3072 | 4 layers, otherwise same as left |
| Vocabulary | 16384 (SentencePiece-style BPE, byte fallback) | Same as left |
| Alignment heads | CTC head (reads layer 8, 14965 classes) + word boundary head (reads layer 24) | CTC head (layer 8) + boundary head (layer 18) |
| License | Apache 2.0 | Apache 2.0 |

The official implementations exist only in Python (`cohere_asr_v2` in `transformers`, vLLM, fast-gpu-asr).

### 1.1 Complete Inference Data Flow

```
waveform (16 kHz mono float)
  │  When >30 s: cut at the lowest-energy 0.1 s position within the last 5 s of each 35 s window (each segment is inferred independently)
  ▼
Feature extraction (CohereAsrFeatureExtractor)
  dither 1e-5 (torch.randn seeded with the number of valid samples, deterministic)
  → pre-emphasis 0.97 → STFT(n_fft 512, win 400 symmetric Hann, hop 160, center, zero padding)
  → |X|² → 128-dim Slaney mel → log(x + 2^-24)
  → per-mel-bin mean / std (unbiased) normalization along the time axis, padding filled with 0
  ▼
Encoder
  Subsampling (×8): Conv2d(1→256,3x3,s2) SiLU → [DWConv2d(3x3,s2) → PWConv 1x1 → SiLU] ×2
                     → flatten(256×16) → Linear(4096→d)
  N × Macaron Conformer block (pre-RMSNorm, eps=2^-32):
      x += 0.5·SwiGLU-FFN(RMSNorm(x))                    (FFN has bias)
      x += MHSA(RMSNorm(x))  — per-head q/k RMSNorm → RoPE(NeoX, θ=1e4) → bidirectional attention
      x += ConvModule(RMSNorm(x)) — PW(d→2d) → GLU → DWConv1d(k=9) → BatchNorm → SiLU → PW(d→d)
      x += 0.5·SwiGLU-FFN(RMSNorm(x))
  RMSNorm
  ▼
Linear(d_enc → 1024) (encoder_bridge)
  ▼
Decoder (autoregressive, greedy, max_length 512)
  prompt = ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|or|clean|> <|lang|or|unklang|>
  per layer: x += GQA-SelfAttn(RMSNorm(x))  (q/k norm + RoPE)
             x += CrossAttn(RMSNorm(x))     (q/k norm, no RoPE)
             x += SwiGLU-MLP(RMSNorm(x))
  RMSNorm → project to logits with tied embedding → argmax, until <|endoftext|>
  ▼
BPE detokenize (▁→space, <0xXX> byte fallback, strip leading space)
  ▼
(Optional) word timestamps
  CTC head: encoder layer 8 output → Linear → log_softmax (80 ms/frame)
  text → convert to CTC labels with the alignment tokenizer → Viterbi forced alignment
  boundary head: layer 24 output projection + subframe embedding + mel Conv1d → 4 dilated conv blocks
                 → word start/end logits every 10 ms → dynamic programming refines each word's start and end
```

## 2. Feasibility Analysis

### 2.1 Operator Coverage — Feasible

All operators are common building blocks; there are no custom CUDA kernels or special ops:

| Model component | Required operation | ggml equivalent |
| --- | --- | --- |
| Subsampling | Conv2d, depthwise Conv2d (stride 2) | `ggml_conv_2d` (im2col+matmul), `ggml_conv_2d_dw_direct` |
| Linear / 1x1 conv | GEMM | `ggml_mul_mat` (supports F16/BF16/quantized weights) |
| RMSNorm, q/k norm | RMSNorm | `ggml_rms_norm` |
| RoPE | NeoX-style rotate_half | `ggml_rope_ext(GGML_ROPE_TYPE_NEOX)` |
| Attention | softmax(QKᵀ)V, GQA, KV cache | `ggml_mul_mat`+`ggml_soft_max_ext` or `ggml_flash_attn_ext` |
| SwiGLU | silu(a)·b | `ggml_swiglu_split` |
| GLU | a·sigmoid(b) | `ggml_sigmoid`+`ggml_mul` |
| Depthwise Conv1d (k=9) | Per-channel convolution along the time axis | `ggml_ssm_conv` (input is transposed/padded first) |
| BatchNorm (inference) | Affine transform | Folded into the depthwise conv weights at conversion time |
| boundary head | GroupNorm(1 group), dilated Conv1d, GELU(erf) | `ggml_norm`, shifted matmul accumulation, `ggml_gelu_erf` |

Known limitation: Metal's flash attention does not support head_dim 160 (the 2B encoder), so the encoder uses plain
`mul_mat + soft_max` attention (each segment has at most about 440 encoder frames, so the attention matrix is small and the impact is minor).

### 2.2 Compute and Memory — Feasible

* The encoder needs roughly "parameter count × 2" FLOPs per output frame (80 ms): about 4 GFLOP/frame for 2B,
  so a 35 s segment (about 438 frames) takes about 1.7 TFLOP; Nano takes about 0.35 TFLOP.
* The decoder needs about 0.27 GFLOP per token (2B), which is negligible next to the encoder, but it is sequential (latency is mostly kernel launch overhead).
* Weight memory: 2B F16 ≈ 4.3 GB, Q8_0 ≈ 2.3 GB, Q4_K ≈ 1.3 GB; Nano F16 ≈ 0.9 GB.
* Conclusion: it runs on CPU (Apple Silicon / x86 AVX2), and Metal / CUDA can reach tens to hundreds of times real time.

### 2.3 Numerical Consistency Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| dither uses `torch.randn` (seeded with the sample count) | Reproduce PyTorch CPU's mt19937 + Box-Muller (in groups of 16) algorithm in C++, giving bit-exact results |
| STFT / mel details (symmetric Hann, padding position, Slaney mel) | Port step by step from the transformers source; the mel filterbank is computed in Python at conversion time and stored in the GGUF |
| Error from F16 / quantization | Build reference dumps (Python float32) and compare layer by layer; verify word-for-word transcripts and timestamps against the `tests/samples.json` shipped in the HF repo (28 clips, 14 languages) |
| Batch padding masks | For single-sequence inference, truncate the sequence to its valid length, which is mathematically equivalent to HF's masked version (see §3.4) |
| Tokenizer normalization (precompiled charsmap, NFKC, casefold, Unicode categories) | Transcription needs only decode (simple); the encode side required by timestamps is implemented with a darts-clone trie parser + utf8proc |
| Tie-breaking rules in CTC forced alignment | Port line by line from the torchaudio CPU implementation |

### 2.4 Existing Ecosystem

The model card lists mlx-audio (Python/MLX), CrispASR (a multi-model ggml hub), and cohere_transcribe_rs (Rust).
This shows the port is feasible; this project is **specifically for Transcribe 2, with zero Python runtime dependencies,
as an embeddable C/C++ library + CLI**, and takes the official transformers implementation as the only source of truth (it does not consult code from other ports).

**Conclusion: feasible.** The main work is (1) building the encoder/decoder compute graphs with ggml, (2) bit-exact alignment of feature extraction,
and (3) timestamp post-processing (tokenizer encode + forced alignment + DP).

## 3. Design

### 3.1 Technology Choices

* **Tensor backend: ggml** (git submodule). Reasons: same ecosystem as whisper.cpp / llama.cpp;
  a single codebase supports CPU (NEON/AVX), Metal, CUDA, and Vulkan, with built-in quantization (Q8_0/Q5_K/Q4_K…) and the GGUF format.
* **Model format: GGUF**. `scripts/convert-hf-to-gguf.py` converts safetensors + config + tokenizer into a single file;
  the C++ tool `transcribe2-quantize` can quantize further.
* **Language: C++17**, exposing a C API (`include/transcribe2.h`) to make bindings for other languages easy.
* **Audio input**: built-in WAV reader (PCM16/24/32, float32, multi-channel averaging, resampling); other formats can be converted with `ffmpeg`.

### 3.2 Directory Structure

```
transcribe2.cpp/
├── CMakeLists.txt
├── ggml/                      # submodule
├── include/transcribe2.h      # C API
├── src/
│   ├── transcribe2.cpp        # context, model loading, high-level flow (segmentation, decoding, merging)
│   ├── t2-model.{h,cpp}       # GGUF loading, encoder/decoder/alignment-head compute graphs
│   ├── t2-audio.{h,cpp}       # WAV reading, resampling, long-audio segmentation
│   ├── t2-mel.{h,cpp}         # feature extraction (including torch-compatible RNG, FFT)
│   ├── t2-tokenizer.{h,cpp}   # BPE decode / encode, normalizer
│   └── t2-align.{h,cpp}       # CTC forced alignment, word boundary DP
├── tools/
│   ├── cli/                   # transcribe2-cli
│   └── quantize/              # transcribe2-quantize
├── scripts/
│   ├── convert-hf-to-gguf.py  # HF → GGUF
│   ├── reference.py           # generate reference outputs / intermediate tensors with transformers
│   └── run-samples.py         # validate with the official tests/samples.json
└── docs/
```

### 3.3 GGUF Contents

* **Hyperparameters**: encoder / decoder / alignment-head config, feature extraction parameters, prompt-related token ids.
* **Tokenizer**: main vocabulary (16384 pieces + types + merges), alignment vocabulary (14965 + merges),
  SentencePiece precompiled charsmap (bytes).
* **Preprocessing constants**: mel filterbank (128×257, F32).
* **Tensors**: renamed to short names (e.g. `enc.blk.3.attn_q.weight`); 1x1 convs flattened into 2D matrices;
  BatchNorm folded into the depthwise conv; norm weights, biases, and conv kernels kept in F32, large matrices in F16 (or BF16/F32/Q8_0).

### 3.4 Why a Single Sequence Can Be Truncated Without Masks

HF's batch implementation zeroes out frames beyond the valid length after each subsampling conv, masks padding keys in attention,
and zeroes padding frames before the depthwise conv in the conv module. For a single sequence, after truncating the input to the valid length
`L = n_samples / 160` and the encoder frames to `ceil(L/8)`, the neighbors seen by each valid frame
(the zero padding of the convolutions, the key set of attention) are exactly the same as in the masked version, so all masking can be omitted.
Each segment cut from long audio is processed separately.

### 3.5 Execution Flow (C API)

```c
struct t2_context * ctx = t2_init_from_file("cohere-transcribe-2.0-nano-f16.gguf", cparams);
struct t2_full_params p = t2_full_default_params();
p.language = "en";            // NULL = auto-detect (<|unklang|>)
p.transcript_mode = T2_MODE_VERBATIM;
p.word_timestamps = true;
t2_full(ctx, p, pcm, n_samples);
for (int i = 0; i < t2_full_n_words(ctx); ++i) { ... }
```

### 3.6 Validation Strategy

1. `scripts/reference.py` runs the same audio through transformers (float32, CPU) and outputs the mel,
   per-layer encoder outputs, decoder logits, and token sequence, saved as `.npy`.
2. The C++ side provides a `--dump` debug option that outputs the same tensors, and `scripts/compare.py` computes the maximum absolute/relative error.
3. End to end: compare transcript text and word timestamps against the `tests/samples.json` shipped in the HF repo
   (28 FLEURS clips, 14 languages, two modes).

### 3.7 Development Phases (one commit per phase)

1. Project skeleton, feasibility analysis and design document
2. Python reference tooling (transformers reference outputs / intermediate tensor dumps)
3. HF → GGUF converter
4. C++ skeleton: CMake + ggml + WAV reading + feature extraction (compared value by value against the reference)
5. Encoder compute graph (compared layer by layer against the reference)
6. Decoder + greedy decoding + detokenize → end-to-end transcription
7. Long-audio segmentation, CLI output formats (txt / json / srt / vtt)
8. Word timestamps (CTC head + forced alignment + boundary head + DP)
9. Performance: Metal / multithreading, quantization tool, benchmark
10. Tests (samples.json regression test) and documentation

## 4. Implementation Results and Design Changes

Below are the changes made during implementation relative to the original design, along with measured results.

### 4.1 Differences from the Original Design

* **Fused projection weights (GGUF format v2)**: at conversion time, the q/k/v of the encoder / decoder self-attention, the
  gate/up of SwiGLU, and the k/v of cross-attention are each concatenated into one matrix, reducing the kernel count (about 28 kernels/layer per decoder step).
  At load time `cohere_asr_v2.t2.format_version` is checked, and an old format prompts the user to reconvert.
* **Parallel multi-segment decoding**: the segments cut from long audio (each ≤ 35 s) are decoded in lockstep as a batch (up to 8 segments by default), and each segment has its own
  cross-attention K/V and self-attention cache slot; segments of different lengths are handled with a mask. On GPU the decoder is mainly limited by
  kernel launch latency, and parallel decoding reduces the number of decoding steps for 98.6 s of audio from 269 to 101.
* **flash attention**: used on shapes the backend supports (determined by measuring with `ggml_backend_supports_op`), with an F16 KV cache;
  otherwise it falls back to `mul_mat + soft_max`, and the V cache is stored transposed. Metal does not support head_dim 160, so the 2B encoder always takes the plain path.
* **depthwise conv**: the subsampling 2D depthwise conv is computed directly in channel-contiguous (CWHN) layout,
  with the kernel stored channel-first at conversion time; the conformer's 1D depthwise conv uses `ggml_ssm_conv`.
* **CPU backend**: on macOS, ggml's BLAS (Accelerate) backend handles large matrix multiplications, about 5× faster than plain ggml CPU;
  the thread count defaults to the number of performance cores (6 on M5 Max), and using all 18 cores is in fact much slower.

### 4.2 Numerical Validation

| Item | Result |
| --- | --- |
| mel features (with dither) | Relative RMS error 2e-6 (`torch.randn` reproduced bit-exactly) |
| encoder, all layers (Nano f32 CPU) | Relative RMS error ≤ 3e-5 |
| decoder logits (teacher forcing) | Relative RMS error 8e-7 |
| samples.json (Nano f32 CPU) | Transcripts 56/56, timestamps 953/953 × 2 fully identical |
| samples.json (2B f16 Metal) | Transcripts 56/56 identical, timestamps 100% within 20 ms |
| Long audio / multilingual / forced alignment | Cut points, text, and word timestamps identical to transformers |

F32 weights on Metal still show a relative error of about 1e-3: ggml-metal's matrix multiplication accumulates inputs internally in half precision, which is expected behavior.

### 4.3 Performance (Apple M5 Max, 98.6 s of audio)

| Model | Metal RTFx | CPU RTFx |
| --- | ---: | ---: |
| 2B f16 / q8_0 | 220 / 230 | 22 / 24 |
| Nano f16 / q8_0 | 440 / 509 | 79 / 90 |

On Metal, the 2B encoder takes about 82 ms per 35 s segment (about 20 TFLOPS, using the Metal tensor API), and the decoder takes about 1.8 ms per step.

### 4.4 Later Additions

* **beam search**: the official transformers supports it through the generic `generate(num_beams=N)` (default is greedy). The
  `GenerationMixin._beam_search` was ported, and its output matches transformers word for word; the beams of one segment occupy consecutive decoder slots,
  and the self-attention cache is reordered each step with `get_rows`.
* **Streaming recognition**: see [streaming.md](streaming.md).
* **Makefile**: `make` / `make models` / `make run` / `make stream` / `make test`.

### 4.5 Possible Improvements

* Batched encoder computation across segments, and decoder graph reuse, to further reduce GPU kernel launch overhead.
* Streaming: earlier confirmation using cross-attention (AlignAtt) or CTC probabilities; optional Silero VAD.
