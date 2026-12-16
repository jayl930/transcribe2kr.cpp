#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The transcribe2.cpp Authors
"""
(transcribe2kr) Convert the conformer blocks of a Cohere Transcribe 2 checkpoint (Hugging Face layout)
into Core ML models for the Apple Neural Engine.

    python scripts/convert-coreml-encoder.py models/cohere-transcribe-2.0 -o cohere-encoder

The output folder holds one compiled model per part (encoder-0.mlmodelc, ...) and encoder.json. The
parts run in order. They are cut right after the blocks read by the word timestamp and the word
boundary heads, so ggml gets the three residuals it needs (after those blocks and the last one) as
plain part outputs. The final norm, the cross-attention K/V and the alignment heads stay in ggml.

Inputs, for a window of T encoder frames:
    mel         [1, 8T, 128]         part 0: normalized log-mel, zero after the last frame
    keep0..2    [1, 1, 4T|2T|T, 1]   part 0: 1 for the frames each subsampling stage makes from the
                                     chunk, n -> (n - 1) / 2 + 1, and 0 after them
    x           [1, T, D]            other parts: output of the part before
    keep        [1, 1, T]            1 for frames of a chunk, 0 for padding
    mask        [1, 1, T, T]         added to the attention logits: 0 to attend, -10000 not to
    cos, sin    [1, T, 1, head dim]  rotary embedding
Output "out" [1, T, D]: the residual times encoder.json's "scale".

Padding is zeroed before every convolution over time and masked out of attention, so the valid frames
equal those of an unpadded run.

Half precision needs care, as a few channels of the residual reach 7000 and the largest product inside a
feed-forward 26000, close to the limit of 65504:
  * every branch that adds to the residual is scaled by 1/8. The factor is folded into the weights, for
    the feed-forwards into up_proj so that the gate * up product shrinks too. RMSNorm cancels it.
  * RMSNorm squares x / (max|x| / 4), not x, and multiplies x itself by the combined factor. No square
    overflows, and small channels beside a large one never become subnormal.

Linear layers get int8 weights per output channel, quantized from the checkpoint; the rest is half
precision. Needs numpy, gguf and coremltools, and Xcode's coremlcompiler.
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("hf_to_gguf", Path(__file__).with_name("convert-hf-to-gguf.py"))
hf_to_gguf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_to_gguf)

SCALE = 1 / 8  # of the residual; a power of two, so undoing it is exact


class Encoder:
    def __init__(self, folder, dtype):
        self.st = hf_to_gguf.SafeTensors(str(Path(folder) / "model.safetensors"))
        config = json.loads((Path(folder) / "config.json").read_text())
        self.cfg = config["encoder_config"]
        self.align = config["alignment_head_config"]
        self.f = dtype
        self.D = self.cfg["hidden_size"]
        self.H = self.cfg["num_attention_heads"]
        self.hd = self.cfg.get("head_dim") or self.D // self.H
        self.n_layer = self.cfg["num_hidden_layers"]

    def w(self, name, scale=1.0):
        return (self.st.get("encoder." + name) * np.float32(scale)).astype(self.f)

    # ---- graph pieces ----

    def linear(self, x, name, scale=1.0, bias=True):
        from coremltools.converters.mil import Builder as mb
        w = self.w(name + ".weight", scale)
        args = {"bias": self.w(name + ".bias", scale)} if bias else {}
        return mb.linear(x=x, weight=w.reshape(w.shape[:2]), **args)

    def rms_norm(self, x, name):
        from coremltools.converters.mil import Builder as mb
        f = self.f
        # 4 / max|x|; the mean of (4x / max|x|)^2 is at least 16 / width
        k = mb.real_div(x=f(4), y=mb.maximum(x=mb.reduce_max(x=mb.abs(x=x), axes=[-1], keep_dims=True), y=f(2 ** -10)))
        y = mb.mul(x=x, y=k)
        r = mb.maximum(x=mb.reduce_mean(x=mb.mul(x=y, y=y), axes=[-1], keep_dims=True), y=f(2 ** -8))
        return mb.mul(x=mb.mul(x=x, y=mb.mul(x=k, y=mb.rsqrt(x=r, epsilon=f(0)))), y=self.w(name + ".weight"))

    def feed_forward(self, x, p, i):
        from coremltools.converters.mil import Builder as mb
        h = self.rms_norm(x, f"{p}norm_feed_forward{i}")
        q = f"{p}feed_forward{i}."
        # half-step residual
        s = SCALE * 0.5
        h = mb.mul(x=mb.silu(x=self.linear(h, q + "gate_proj")), y=self.linear(h, q + "up_proj", s))
        down = mb.linear(x=h, weight=self.w(q + "down_proj.weight"), bias=self.w(q + "down_proj.bias", s))
        return mb.add(x=x, y=down)

    def rope(self, x, cos, sin):
        from coremltools.converters.mil import Builder as mb
        a, b = mb.split(x=x, num_splits=2, axis=-1)
        rot = mb.concat(values=[mb.mul(x=b, y=self.f(-1)), a], axis=-1)
        return mb.transpose(x=mb.add(x=mb.mul(x=x, y=cos), y=mb.mul(x=rot, y=sin)), perm=[0, 2, 1, 3])

    def block(self, x, il, v):
        from coremltools.converters.mil import Builder as mb
        f, p, D, H, hd = self.f, f"layers.{il}.", self.D, self.H, self.hd
        x = self.feed_forward(x, p, 1)

        h = self.rms_norm(x, p + "norm_self_att")
        q, k, val = (mb.reshape(x=self.linear(h, f"{p}self_attn.linear_{n}", bias=False), shape=[1, -1, H, hd]) for n in "qkv")
        q = self.rope(self.rms_norm(q, p + "self_attn.q_norm"), v["cos"], v["sin"])
        k = self.rope(self.rms_norm(k, p + "self_attn.k_norm"), v["cos"], v["sin"])
        a = mb.mul(x=mb.matmul(x=q, y=k, transpose_y=True), y=f(hd ** -0.5))
        a = mb.matmul(x=mb.softmax(x=mb.add(x=a, y=v["mask"]), axis=-1), y=mb.transpose(x=val, perm=[0, 2, 1, 3]))
        a = mb.reshape(x=mb.transpose(x=a, perm=[0, 2, 1, 3]), shape=[1, -1, D])
        x = mb.add(x=x, y=self.linear(a, p + "self_attn.linear_out", SCALE))

        h = self.linear(self.rms_norm(x, p + "norm_conv"), p + "conv.pointwise_conv1")
        a, b = mb.split(x=h, num_splits=2, axis=-1)
        h = mb.mul(x=mb.transpose(x=mb.mul(x=a, y=mb.sigmoid(x=b)), perm=[0, 2, 1]), y=v["keep"])
        bn = {n: self.st.get(f"encoder.{p}conv.batch_norm.{n}") for n in ("weight", "bias", "running_mean", "running_var")}
        dw, db = hf_to_gguf.fold_batchnorm(self.st.get(f"encoder.{p}conv.depthwise_conv.weight"),
                                           self.st.get(f"encoder.{p}conv.depthwise_conv.bias"),
                                           bn["weight"], bn["bias"], bn["running_mean"], bn["running_var"])
        pad = dw.shape[-1] // 2
        h = mb.conv(x=h, weight=dw.astype(f), bias=db.astype(f), groups=D, pad_type="custom", pad=[pad, pad])
        h = mb.transpose(x=mb.silu(x=h), perm=[0, 2, 1])
        x = mb.add(x=x, y=self.linear(h, p + "conv.pointwise_conv2", SCALE))
        return self.feed_forward(x, p, 2)

    def subsample(self, v):
        from coremltools.converters.mil import Builder as mb
        def conv(x, n, **kw):
            return mb.conv(x=x, weight=self.w(f"pre_encode.conv.{n}.weight"), bias=self.w(f"pre_encode.conv.{n}.bias"), **kw)
        down = {"strides": [2, 2], "pad_type": "custom", "pad": [1, 1, 1, 1]}
        h = mb.silu(x=conv(mb.expand_dims(x=v["mel"], axes=[1]), 0, **down))
        for i, n in enumerate((2, 5)):
            h = conv(mb.mul(x=h, y=v[f"keep{i}"]), n, groups=h.shape[1], **down)
            h = mb.silu(x=conv(h, n + 1))
        h = mb.mul(x=h, y=v["keep2"])
        w = self.w("pre_encode.out.weight")
        h = mb.reshape(x=mb.transpose(x=h, perm=[0, 2, 1, 3]), shape=[1, -1, w.shape[1]])  # [1, T, C * F]
        return self.linear(h, "pre_encode.out", SCALE)

    # ---- models ----

    def parts(self):
        """[first, last) blocks, at most 9 each, cut after the two alignment layers"""
        cuts = [0, self.align["word_timestamp_layer"] + 1, self.align["word_boundary_layer"] + 1, self.n_layer]
        out = []
        for a, b in zip(cuts, cuts[1:]):
            n = -(-(b - a) // 9)
            edges = [a + -(-(b - a) * i // n) for i in range(n + 1)]
            out += zip(edges, edges[1:])
        return out

    def convert(self, first, last, windows, quantize, every_block=False):
        import coremltools as ct
        import coremltools.optimize.coreml as cto
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import get_new_symbol, types

        mels = self.cfg["num_mel_bins"]
        inputs = {"mel": lambda t: (1, 8 * t, mels), "keep0": lambda t: (1, 1, 4 * t, 1),
                  "keep1": lambda t: (1, 1, 2 * t, 1), "keep2": lambda t: (1, 1, t, 1)} if first == 0 else {
                  "x": lambda t: (1, t, self.D)}
        inputs |= {"keep": lambda t: (1, 1, t), "mask": lambda t: (1, 1, t, t),
                   "cos": lambda t: (1, t, 1, self.hd), "sin": lambda t: (1, t, 1, self.hd)}
        kind, symbols = types.fp16 if self.f is np.float16 else types.fp32, {}

        def shape(make):
            shapes = [make(t) for t in windows]
            return shapes[0] if len(shapes) == 1 else ct.EnumeratedShapes(shapes=shapes, default=shapes[-1])

        def placeholder(make):
            dims = list(zip(*(make(t) for t in windows)))
            return mb.TensorSpec(shape=tuple(d[0] if len(set(d)) == 1 else symbols.setdefault(d, get_new_symbol())
                                             for d in dims), dtype=kind)

        def body(**v):
            x, outs = self.subsample(v) if first == 0 else v["x"], []
            for il in range(first, last):
                x = self.block(x, il, v)
                if every_block and il < last - 1:
                    outs.append(mb.identity(x=x, name=f"block{il}"))
            return tuple(outs + [mb.identity(x=x, name="out")])

        # mb.program takes the input names from the function's signature
        args, scope = ", ".join(inputs), {"body": body}
        exec(f"def fn({args}):\n    return body({', '.join(f'{n}={n}' for n in inputs)})", scope)
        prog = mb.program(input_specs=[placeholder(m) for m in inputs.values()], opset_version=ct.target.macOS15)(scope["fn"])
        model = ct.convert(
            prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
            inputs=[ct.TensorType(name=n, shape=shape(m), dtype=self.f) for n, m in inputs.items()],
            compute_precision=ct.precision.FLOAT16 if self.f is np.float16 else ct.precision.FLOAT32,
            compute_units=ct.ComputeUnit.CPU_ONLY, skip_model_load=True)
        if quantize:
            # only the linear layers are this large
            model = cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=500_000)))
        return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="folder with config.json and model.safetensors")
    ap.add_argument("-o", "--output", required=True, help="folder to create")
    ap.add_argument("--windows", type=int, nargs="+", default=[150, 438],
                    help="window lengths in encoder frames (80 ms); a chunk runs in the shortest that fits")
    ap.add_argument("--type", choices=["int8", "f16", "f32"], default="int8", help="f16 and f32 are for validation")
    ap.add_argument("--only", type=int, nargs="+", help="convert only these parts")
    ap.add_argument("--every-block", action="store_true", help="also output every block (validation)")
    args = ap.parse_args()

    enc = Encoder(args.model, np.float32 if args.type == "f32" else np.float16)
    out, windows, parts = Path(args.output), sorted(args.windows), enc.parts()
    out.mkdir(parents=True, exist_ok=True)
    for i, (first, last) in enumerate(parts):
        if args.only and i not in args.only:
            continue
        print(f"part {i}: blocks {first}..{last - 1}", flush=True)
        model = enc.convert(first, last, windows, args.type == "int8", args.every_block)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            package = Path(tmp) / f"encoder-{i}.mlpackage"
            model.save(str(package))
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), tmp], check=True, stdout=subprocess.DEVNULL)
            target = out / f"encoder-{i}.mlmodelc"
            shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(Path(tmp) / target.name), target)
    (out / "encoder.json").write_text(json.dumps({
        "format": 1, "type": args.type, "windows": windows, "parts": [list(p) for p in parts], "scale": SCALE,
        "width": enc.D, "head_dim": enc.hd, "mels": enc.cfg["num_mel_bins"],
        "word_timestamp_part": [p[1] for p in parts].index(enc.align["word_timestamp_layer"] + 1),
        "word_boundary_part": [p[1] for p in parts].index(enc.align["word_boundary_layer"] + 1),
    }, indent=1) + "\n")


if __name__ == "__main__":
    main()
