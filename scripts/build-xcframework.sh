#!/bin/sh
# (transcribe2kr) Build transcribe2.xcframework for macOS (Apple Silicon): libtranscribe2 + ggml
# (CPU, BLAS/Accelerate, Metal with the shaders embedded) merged into one static library, with
# the C header and a Swift module map (`import transcribe2`).
#
#     scripts/build-xcframework.sh [OUT_DIR]      # default: build-apple/
set -eu
cd "$(dirname "$0")/.."
OUT=${1:-build-apple}
B=build-apple/cmake
rm -rf "$B" "$OUT/transcribe2.xcframework"
mkdir -p "$OUT"
cmake -S . -B "$B" -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
    -DBUILD_SHARED_LIBS=OFF \
    -DT2_BUILD_TOOLS=OFF -DT2_BUILD_TESTS=OFF -DT2_MINIAUDIO=OFF \
    -DGGML_NATIVE=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_BLAS=ON -DGGML_ACCELERATE=ON -DGGML_OPENMP=OFF >/dev/null
cmake --build "$B" -j "$(sysctl -n hw.ncpu)" >/dev/null
LIBS=$(find "$B" -name 'libtranscribe2.a' -o -name 'libggml*.a')
libtool -static -o "$B/libtranscribe2-all.a" $LIBS 2>/dev/null
H="$B/headers"
mkdir -p "$H"
cp include/transcribe2.h include/module.modulemap "$H/"
xcodebuild -create-xcframework -library "$B/libtranscribe2-all.a" -headers "$H" \
    -output "$OUT/transcribe2.xcframework" >/dev/null
echo "$OUT/transcribe2.xcframework"
