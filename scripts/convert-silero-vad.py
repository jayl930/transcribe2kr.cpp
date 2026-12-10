#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert the Silero VAD v6 16 kHz weights (silero_vad_16k.safetensors, MIT License,
Copyright (c) 2020-present Silero Team) to a small GGUF file read by src/t2-silero.cpp.

    python scripts/convert-silero-vad.py silero_vad_16k.safetensors -o models/silero-vad-v6.gguf

The safetensors file ships in the `silero-vad` pip package (silero_vad/data/). Only the Python
standard library and numpy are needed: the GGUF writer below covers the subset used here
(string/uint32 metadata, f32 tensors).
"""

import argparse
import json
import struct

import numpy as np

NAMES = [
    "stft_conv.weight",
    "conv1.weight", "conv1.bias",
    "conv2.weight", "conv2.bias",
    "conv3.weight", "conv3.bias",
    "conv4.weight", "conv4.bias",
    "lstm_cell.weight_ih", "lstm_cell.weight_hh", "lstm_cell.bias_ih", "lstm_cell.bias_hh",
    "final_conv.weight", "final_conv.bias",
]

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
ALIGN = 32


def read_safetensors(path):
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    header = json.loads(b[8:8 + n])
    base = 8 + n
    out = {}
    for k, e in header.items():
        if k == "__metadata__":
            continue
        assert e["dtype"] == "F32", (k, e["dtype"])
        s, t = e["data_offsets"]
        out[k] = np.frombuffer(b[base + s:base + t], dtype=np.float32).reshape(e["shape"])
    return out


def gguf_str(s):
    s = s.encode()
    return struct.pack("<Q", len(s)) + s


def write_gguf(path, kv, tensors):
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv:
        head += gguf_str(k)
        if isinstance(v, str):
            head += struct.pack("<I", GGUF_TYPE_STRING) + gguf_str(v)
        else:
            head += struct.pack("<II", GGUF_TYPE_UINT32, v)
    offset = 0
    blobs = []
    for name, a in tensors:
        a = np.ascontiguousarray(a, dtype=np.float32)
        dims = list(reversed(a.shape))  # ggml order: fastest dimension first
        head += gguf_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        head += struct.pack("<IQ", GGML_TYPE_F32, offset)
        data = a.tobytes()
        pad = (-len(data)) % ALIGN
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
    head += b"\0" * ((-len(head)) % ALIGN)
    with open(path, "wb") as f:
        f.write(head)
        for d in blobs:
            f.write(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("safetensors")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    w = read_safetensors(args.safetensors)
    missing = [n for n in NAMES if n not in w]
    if missing:
        raise SystemExit(f"missing tensors: {missing}")
    kv = [
        ("general.architecture", "silero-vad"),
        ("general.name", "Silero VAD v6 (16 kHz)"),
        ("general.license", "MIT"),
        ("silero.sample_rate", 16000),
        ("silero.window", 512),
        ("silero.context", 64),
    ]
    write_gguf(args.out, kv, [(n, w[n]) for n in NAMES])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
