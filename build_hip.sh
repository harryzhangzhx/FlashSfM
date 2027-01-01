#!/bin/bash
# Build the HIP backend (flashsfm/libflashsfm_hip.so). Select it with FLASHSFM_BACKEND=hip.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${HIP_ARCH:-}" ]; then
  for tool in rocm_agent_enumerator /opt/rocm/bin/rocm_agent_enumerator; do
    if command -v "$tool" >/dev/null 2>&1; then
      HIP_ARCH=$("$tool" 2>/dev/null | awk '/^gfx[0-9a-z]+$/ && $0 != "gfx000" {print; exit}')
      [ -n "${HIP_ARCH:-}" ] && break
    fi
  done
fi
if [ -z "${HIP_ARCH:-}" ]; then
  echo "No AMD GPU architecture detected; set HIP_ARCH explicitly (e.g. HIP_ARCH=gfx1103)" >&2
  exit 1
fi
case "$HIP_ARCH" in
  gfx10*|gfx11*|gfx12*) ;;
  *) echo "unsupported HIP_ARCH=$HIP_ARCH: FlashSfM requires wave32 (gfx10xx/gfx11xx/gfx12xx)" >&2; exit 1 ;;
esac
HIPCC=${HIPCC:-hipcc}
if ! command -v "$HIPCC" >/dev/null 2>&1; then
  if [ -x /opt/rocm/bin/hipcc ]; then HIPCC=/opt/rocm/bin/hipcc
  else echo "hipcc not found; set HIPCC or install ROCm" >&2; exit 1; fi
fi
BUILD=${BUILD_DIR:-build/hip-$HIP_ARCH}
while [[ "$BUILD" == */ && "$BUILD" != "/" ]]; do BUILD=${BUILD%/}; done
case "$BUILD" in
  ""|"/"|"."|"..") echo "Invalid BUILD_DIR=$BUILD" >&2; exit 2 ;;
esac
OUT=flashsfm/libflashsfm_hip.so
MARKER=.flashsfm-hip-build
MARKER_VALUE=flashsfm-hip-build-v1
is_build_dir() {
  [ -d "$1" ] && [ ! -L "$1" ] && [ -f "$1/$MARKER" ] && [ ! -L "$1/$MARKER" ] &&
    [ "$(cat "$1/$MARKER" 2>/dev/null)" = "$MARKER_VALUE" ]
}
if [ -e "$BUILD" ] || [ -L "$BUILD" ]; then
  if ! is_build_dir "$BUILD"; then
    echo "BUILD_DIR=$BUILD already exists and is not a FlashSfM build directory; refusing to replace it" >&2
    exit 1
  fi
fi
mkdir -p -- "$(dirname -- "$BUILD")" "$(dirname -- "$OUT")"
TMP=$(mktemp -d -- "${BUILD}.tmp.XXXXXX")
OUT_TMP=
cleanup() {
  rm -rf -- "$TMP"
  [ -z "$OUT_TMP" ] || rm -f -- "$OUT_TMP"
}
trap cleanup EXIT
printf '%s\n' "$MARKER_VALUE" > "$TMP/$MARKER"
pids=()
objs=()
for f in csrc/*.cu; do
  o="$TMP/$(basename "$f" .cu).o"
  objs+=("$o")
  "$HIPCC" -O3 -std=c++17 -ffast-math --offload-arch="$HIP_ARCH" -DUSE_HIP -fPIC \
    -Wno-unused-command-line-argument -c "$f" -o "$o" &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
[ "$rc" -eq 0 ] || exit "$rc"
g++ -O3 -march=native -ffast-math -fopenmp-simd -std=c++17 -fPIC -c csrc/ra.cpp -o "$TMP/ra.o"
objs+=("$TMP/ra.o")
"$HIPCC" -shared "${objs[@]}" --offload-arch="$HIP_ARCH" -o "$TMP/libflashsfm_hip.so"
OUT_TMP=$(mktemp -- "${OUT}.tmp.XXXXXX")
mv -- "$TMP/libflashsfm_hip.so" "$OUT_TMP"
if [ -e "$BUILD" ] || [ -L "$BUILD" ]; then
  if ! is_build_dir "$BUILD"; then
    echo "BUILD_DIR=$BUILD changed while building; refusing to replace it" >&2
    exit 1
  fi
  rm -rf -- "$BUILD"
fi
mv -- "$TMP" "$BUILD"
mv -f -- "$OUT_TMP" "$OUT"
trap - EXIT
OUT_TMP=
echo "built $OUT for $HIP_ARCH"
