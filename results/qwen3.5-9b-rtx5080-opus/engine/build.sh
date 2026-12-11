#!/usr/bin/env bash
# Builds engine/bin/evo-engine. Relative paths only; works from any checkout location.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin build
# EVO_XFLAGS: optional extra nvcc flags for local sweeps (e.g. -DU2R=6); unset in framework builds
NVCC="${CUDA_HOME:+$CUDA_HOME/bin/}nvcc"
CCBIN=()
HOSTCXX="${EVO_HOST_CXX:-}"
if [ -z "$HOSTCXX" ] && command -v g++-15 >/dev/null 2>&1; then HOSTCXX=g++-15; fi
if [ -n "$HOSTCXX" ]; then CCBIN=(-ccbin "$HOSTCXX"); fi
"$NVCC" "${CCBIN[@]}" -O3 -std=c++17 -arch=sm_120 -lineinfo \
    -Xcompiler -O3,-Wall \
    ${EVO_XFLAGS:-} -o bin/evo-engine src/main.cu
echo "built bin/evo-engine" >&2
