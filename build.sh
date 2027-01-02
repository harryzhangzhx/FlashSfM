#!/bin/bash
# Builds flashsfm/libflashsfm.so (plain C ABI, loaded through ctypes; no torch headers needed)
set -e; cd "$(dirname "$0")"
NVCC=${NVCC:-toolchain/cuda/bin/nvcc}
mkdir -p build; pids=()
for f in csrc/*.cu; do o=build/$(basename $f .cu).o
  if [ ! -f $o ] || [ $f -nt $o ] || [ csrc/common.h -nt $o ] || [ csrc/mat.h -nt $o ] || [ csrc/fisheye.h -nt $o ]; then $NVCC -O3 -std=c++17 --use_fast_math -arch=${CUDA_ARCH:-sm_89} -diag-suppress 177 -Xcompiler -fPIC,-O3,-march=native -c $f -o $o & pids+=($!); fi; done
for p in "${pids[@]}"; do wait $p; done
g++ -O3 -march=native -ffast-math -fopenmp-simd -std=c++17 -fPIC -c csrc/ra.cpp -o build/ra.o
$NVCC -shared build/*.o -o flashsfm/libflashsfm.so
