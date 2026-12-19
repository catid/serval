#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${SERVAL_SRC_DIR:-}" ]]; then
    SRC_ROOT="$SERVAL_SRC_DIR"
elif [[ -f "$SCRIPT_DIR/../../include/serval/serval_c.h" && -f "$SCRIPT_DIR/../../src/serval_c.cpp" ]]; then
    SRC_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
else
    echo "error: could not locate Serval source root; set SERVAL_SRC_DIR" >&2
    exit 1
fi

CXX="${CXX:-c++}"
AR="${AR:-ar}"
ARCH="$(uname -m)"
OS="$(uname -s)"
MAX_JOBS=12

OUT_DIR="$SCRIPT_DIR/native"
OBJ_DIR="$OUT_DIR/obj"
rm -rf "$OBJ_DIR"
mkdir -p "$OUT_DIR/include/serval" "$OBJ_DIR"
cp -f "$SRC_ROOT/include/serval/serval_c.h" "$OUT_DIR/include/serval/serval_c.h"

supports_flags() {
    "$CXX" -std=c++20 -x c++ -fsyntax-only "$@" - <<< 'int main(){return 0;}' >/dev/null 2>&1
}

COMMON_FLAGS=(
    -std=c++20 -O3 -fPIC
    -fno-exceptions -fno-rtti -fno-lto
    -Wall -Wextra
    -DSERVAL_C_STATIC
    -DSERVAL_ENABLE_EXPERIMENTAL_V2=0
    "-I$SRC_ROOT/include"
    "-I$SRC_ROOT/src"
    "-I$SRC_ROOT/src/internal"
    "-I$SCRIPT_DIR/native_src"
)

BASELINE_FLAGS=()
CORE_DEFS=()
LEAF_JOBS=()

if [[ "$ARCH" == "x86_64" || "$ARCH" == "amd64" ]]; then
    CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_X86_SIMD=1)
    for f in -march=x86-64 -mtune=generic \
             -mno-sse3 -mno-ssse3 -mno-sse4.1 -mno-sse4.2 \
             -mno-pclmul -mno-vpclmulqdq -mno-aes -mno-vaes -mno-sha \
             -mno-adx -mno-rdrnd -mno-rdseed \
             -mno-avx -mno-avx2 -mno-avx512f -mno-avx512vl -mno-avx512bw \
             -mno-avx512dq -mno-avx512cd -mno-avx512vbmi -mno-avx512vbmi2 \
             -mno-gfni -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe \
             -mno-popcnt -mno-fma -mno-f16c -mno-cx16 -mno-sse2avx; do
        if supports_flags "$f"; then
            BASELINE_FLAGS+=("$f")
        fi
    done

    SIMD_NEG=()
    for f in -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe -mno-aes -mno-vaes \
             -mno-sha -mno-adx -mno-rdrnd -mno-rdseed -mno-cx16; do
        if supports_flags "$f"; then
            SIMD_NEG+=("$f")
        fi
    done

    if supports_flags -mssse3 -mpclmul; then
        CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_SSSE3_KERNELS=1)
        SSSE3_FL=(-march=x86-64 -mssse3 -mpclmul -mno-sse4.1 -mno-sse4.2 -mno-avx -mno-avx2 -mno-avx512f -mno-gfni -mno-vpclmulqdq -mno-popcnt -mno-fma -mno-f16c "${SIMD_NEG[@]}")
        supports_flags -mno-sse2avx && SSSE3_FL+=(-mno-sse2avx)
        LEAF_JOBS+=("ssse3_k|src/internal/kernels/kernels_ssse3.cpp|-DCHEETAH_RATELESS_TU_SSSE3=1 ${SSSE3_FL[*]}")
        LEAF_JOBS+=("ssse3_v2|src/internal/v2_stream/v2_stream_ssse3.cpp|-DCHEETAH_RATELESS_TU_SSSE3=1 ${SSSE3_FL[*]}")
    fi
    if supports_flags -mavx -mssse3 -mpclmul; then
        CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_AVX128_KERNELS=1)
        AVX128_FL=(-march=x86-64 -mavx -mssse3 -mpclmul -mprefer-vector-width=128 -mno-avx2 -mno-avx512f -mno-gfni -mno-vpclmulqdq -mno-fma -mno-f16c "${SIMD_NEG[@]}")
        supports_flags -fno-tree-loop-vectorize && AVX128_FL+=(-fno-tree-loop-vectorize -fno-tree-slp-vectorize)
        LEAF_JOBS+=("avx128_k|src/internal/kernels/kernels_avx128.cpp|-DCHEETAH_RATELESS_TU_AVX128=1 ${AVX128_FL[*]}")
    fi
    if supports_flags -mavx2 -mssse3 -mpclmul; then
        CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_AVX2_KERNELS=1)
        AVX2_FL=(-march=x86-64 -mavx2 -mssse3 -mpclmul -mno-gfni -mno-vpclmulqdq -mno-avx512f -mno-fma -mno-f16c "${SIMD_NEG[@]}")
        LEAF_JOBS+=("avx2_fwht|src/internal/core/fwht_avx2.cpp|-DCHEETAH_RATELESS_TU_AVX2=1 ${AVX2_FL[*]}")
        LEAF_JOBS+=("avx2_k|src/internal/kernels/kernels_avx2.cpp|-DCHEETAH_RATELESS_TU_AVX2=1 ${AVX2_FL[*]}")
        LEAF_JOBS+=("avx2_v2|src/internal/v2_stream/v2_stream_avx2.cpp|-DCHEETAH_RATELESS_TU_AVX2=1 ${AVX2_FL[*]}")
    fi
    if supports_flags -mavx2 -mgfni -mvpclmulqdq; then
        CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS=1)
        AVX2G_FL=(-march=x86-64 -mavx2 -mgfni -mvpclmulqdq -mno-avx512f -mno-fma -mno-f16c "${SIMD_NEG[@]}")
        LEAF_JOBS+=("avx2g_k|src/internal/kernels/kernels_avx2_gfni.cpp|-DCHEETAH_RATELESS_TU_AVX2_GFNI=1 -DCHEETAH_ENABLE_GFNI=1 ${AVX2G_FL[*]}")
        LEAF_JOBS+=("avx2g_v2|src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp|-DCHEETAH_RATELESS_TU_AVX2_GFNI=1 -DCHEETAH_ENABLE_GFNI=1 ${AVX2G_FL[*]}")
        LEAF_JOBS+=("avx2g_uep|src/internal/v2_stream/v2_stream_uep_avx2_gfni.cpp|-DCHEETAH_RATELESS_TU_AVX2_GFNI=1 -DCHEETAH_ENABLE_GFNI=1 ${AVX2G_FL[*]}")
    fi
    if supports_flags -mavx512f -mavx512bw -mavx512vl -mavx512dq; then
        CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_AVX512_KERNELS=1 -DCHEETAH_RATELESS_HAS_FWHT_AVX512=1)
        AVX512_FL=(-march=x86-64 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mprefer-vector-width=512 -mno-gfni -mno-vpclmulqdq -mno-avx512vbmi -mno-avx512vbmi2 "${SIMD_NEG[@]}")
        LEAF_JOBS+=("avx512_fwht|src/internal/core/fwht_avx512.cpp|-DCHEETAH_RATELESS_TU_AVX512=1 ${AVX512_FL[*]}")
        LEAF_JOBS+=("avx512_k|src/internal/kernels/kernels_avx512.cpp|-DCHEETAH_RATELESS_TU_AVX512=1 ${AVX512_FL[*]}")
        LEAF_JOBS+=("avx512_v2|src/internal/v2_stream/v2_stream_avx512.cpp|-DCHEETAH_RATELESS_TU_AVX512=1 ${AVX512_FL[*]}")
    fi
    if supports_flags -mavx512f -mavx512bw -mavx512vl -mavx512dq -mgfni -mvpclmulqdq; then
        CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS=1)
        AVX512G_FL=(-march=x86-64 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mgfni -mvpclmulqdq -mprefer-vector-width=512 -mno-avx512vbmi -mno-avx512vbmi2 "${SIMD_NEG[@]}")
        LEAF_JOBS+=("avx512g_k|src/internal/kernels/kernels_avx512_gfni.cpp|-DCHEETAH_RATELESS_TU_AVX512_GFNI=1 -DCHEETAH_ENABLE_GFNI=1 ${AVX512G_FL[*]}")
        LEAF_JOBS+=("avx512g_v2|src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp|-DCHEETAH_RATELESS_TU_AVX512_GFNI=1 -DCHEETAH_ENABLE_GFNI=1 ${AVX512G_FL[*]}")
        LEAF_JOBS+=("avx512g_uep|src/internal/v2_stream/v2_stream_uep_avx512_gfni.cpp|-DCHEETAH_RATELESS_TU_AVX512_GFNI=1 -DCHEETAH_ENABLE_GFNI=1 ${AVX512G_FL[*]}")
    fi
elif [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
    ARM64_BASE_STR="-march=armv8-a"
    ARM64_SHA3_FL=(-march=armv8-a+sha3)
    if [[ "$OS" == "Darwin" ]]; then
        BASELINE_FLAGS+=(-mcpu=generic -march=armv8-a)
        ARM64_BASE_STR="-mcpu=generic -march=armv8-a"
        ARM64_SHA3_FL=(-mcpu=generic -march=armv8-a+sha3)
    else
        BASELINE_FLAGS+=(-march=armv8-a)
    fi
    CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_NEON=1 -DCHEETAH_RATELESS_HAS_NEON_KERNELS=1 -DCHEETAH_RATELESS_HAS_FWHT_NEON=1)
    LEAF_JOBS+=("neon_fwht|src/internal/core/fwht_neon.cpp|-DCHEETAH_RATELESS_TU_NEON=1 ${ARM64_BASE_STR}")
    LEAF_JOBS+=("neon_k|src/internal/kernels/kernels_neon.cpp|-DCHEETAH_RATELESS_TU_NEON=1 ${ARM64_BASE_STR}")
    LEAF_JOBS+=("neon_v2|src/internal/v2_stream/v2_stream_neon.cpp|-DCHEETAH_RATELESS_TU_NEON=1 ${ARM64_BASE_STR}")
    if supports_flags "${ARM64_SHA3_FL[@]}"; then
        CORE_DEFS+=(-DCHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS=1)
        LEAF_JOBS+=("neon_sha3_k|src/internal/kernels/kernels_neon_sha3.cpp|-DCHEETAH_RATELESS_TU_NEON_SHA3=1 ${ARM64_SHA3_FL[*]}")
        LEAF_JOBS+=("neon_sha3_v2|src/internal/v2_stream/v2_stream_neon_sha3.cpp|-DCHEETAH_RATELESS_TU_NEON_SHA3=1 ${ARM64_SHA3_FL[*]}")
    fi
fi

BASELINE_SOURCES=(
    src/workspace.cpp
    src/cheetah_rateless_cpu.cpp
    src/internal/core/tower_tables.cpp
    src/internal/core/fwht_scalar.cpp
    src/internal/kernels/kernels_dispatch.cpp
    src/internal/kernels/kernels_scalar.cpp
    src/internal/poly/poly_trees.cpp
    src/internal/poly/locators.cpp
    src/internal/stream/stream_encoder.cpp
    src/internal/stream/stream_decoder.cpp
    src/internal/v2_common/v2_primitives.cpp
    src/internal/v2_stream/m2_dec.cpp
    src/internal/v2_stream/r4_stream.cpp
    src/internal/v2_stream/t32_stream.cpp
    src/internal/v2_stream/t64_stream.cpp
    src/internal/v2_stream/uep_stream.cpp
    src/internal/v2_stream/v2_stream_scalar.cpp
    src/internal/v2_stream/v2_stream_dispatch.cpp
    src/serval_c.cpp
    src/serval_c_stream.cpp
    src/serval_v2_c.cpp
)

OBJS=()
RUNNING=0
PIDS=()

wait_batch() {
    if (( RUNNING == 0 )); then
        return 0
    fi
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done
    PIDS=()
    RUNNING=0
}

launch_compile() {
    local obj="$1"
    shift
    OBJS+=("$obj")
    "$CXX" "${COMMON_FLAGS[@]}" "$@" -c -o "$obj" &
    PIDS+=($!)
    RUNNING=$((RUNNING + 1))
    if (( RUNNING >= MAX_JOBS )); then
        wait_batch
    fi
}

for rel in "${BASELINE_SOURCES[@]}"; do
    stem="$(basename "${rel%.cpp}")"
    launch_compile "$OBJ_DIR/${stem}.o" "${BASELINE_FLAGS[@]}" "${CORE_DEFS[@]}" "$SRC_ROOT/$rel"
done
launch_compile "$OBJ_DIR/serval_go_bridge.o" "${BASELINE_FLAGS[@]}" "$SCRIPT_DIR/native_src/serval_go_bridge.cpp"

for entry in "${LEAF_JOBS[@]}"; do
    IFS='|' read -r name rel flags <<< "$entry"
    read -r -a leaf_arr <<< "$flags"
    launch_compile "$OBJ_DIR/leaf_${name}.o" "${CORE_DEFS[@]}" "${leaf_arr[@]}" "$SRC_ROOT/$rel"
done
wait_batch

rm -f "$OUT_DIR/libserval.a"
"$AR" rcs "$OUT_DIR/libserval.a" "${OBJS[@]}"
rm -rf "$OBJ_DIR"
echo "Built $OUT_DIR/libserval.a (${#OBJS[@]} TUs, arch=$ARCH)"
