#!/usr/bin/env bash
# Build SVT-AV1-HDR and its small C bridge for this processor. Without them,
# Locallery encodes thumbnails with Pillow.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

for tool in git cc cmake nasm; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    printf 'Missing build tool: %s.\n' "$tool" >&2
    exit 1
  fi
done

source_dir=third_party/SVT-AV1-HDR
git submodule update --init --depth 1 "$source_dir"

build_dir=native/build
cmake -S "$source_dir" -B "$build_dir/svt" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OUTPUT_DIRECTORY="$PWD/$build_dir/svt/" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTING=OFF -DBUILD_APPS=OFF -DNATIVE=ON -DSVT_AV1_LTO=OFF -DLOG_QUIET=ON
cmake --build "$build_dir/svt" --parallel

# Replaced in one step, so a running app never loads a half-written library.
cc -O3 -march=native -shared -fPIC -Wall -I "$source_dir/Source/API" \
  native/svt_avif.c "$build_dir/svt/libSvtAv1Enc.a" -lpthread -lm \
  -o "$build_dir/libsvt_avif.so.new"
mv -- "$build_dir/libsvt_avif.so.new" "$build_dir/libsvt_avif.so"
