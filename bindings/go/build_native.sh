#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${SERVAL_SRC_DIR:-}" ]]; then
    SRC_ROOT="$SERVAL_SRC_DIR"
elif [[ -f "$SCRIPT_DIR/../../include/serval/serval.h" && -f "$SCRIPT_DIR/../../src/serval_c.cpp" ]]; then
    SRC_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
else
    echo "error: could not locate Serval source root; set SERVAL_SRC_DIR" >&2
    exit 1
fi

MANIFEST="$SRC_ROOT/cmake/native_sources.manifest"
if [[ ! -f "$MANIFEST" ]]; then
    echo "error: missing native source manifest $MANIFEST" >&2
    exit 1
fi

CXX="${CXX:-c++}"
AR="${AR:-ar}"
GO_TARGET_ARCH="${GOARCH:-}"
if [[ -z "${GO_TARGET_ARCH}" ]] && command -v go >/dev/null 2>&1; then
    GO_TARGET_ARCH="$(go env GOARCH 2>/dev/null || true)"
fi
case "${GO_TARGET_ARCH}" in
    amd64) ARCH="x86_64" ;;
    arm64) ARCH="arm64" ;;
    "")    ARCH="$(uname -m)" ;;
    *)     ARCH="${GO_TARGET_ARCH}" ;;
esac
GO_TARGET_OS="${GOOS:-}"
if [[ -z "${GO_TARGET_OS}" ]] && command -v go >/dev/null 2>&1; then
    GO_TARGET_OS="$(go env GOOS 2>/dev/null || true)"
fi
case "${GO_TARGET_OS}" in
    darwin) OS="Darwin" ;;
    linux)  OS="Linux" ;;
    "")     OS="$(uname -s)" ;;
    *)      OS="${GO_TARGET_OS}" ;;
esac
MAX_JOBS="${MAX_JOBS:-8}"

OUT_DIR="$SCRIPT_DIR/native"
OBJ_DIR="$OUT_DIR/obj"
rm -rf "$OBJ_DIR" "$OUT_DIR/include"
mkdir -p "$OUT_DIR/include/serval" "$OBJ_DIR"
cp -f "$SRC_ROOT/include/serval/serval.h" "$OUT_DIR/include/serval/serval.h"

supports_flags() {
    "$CXX" -std=c++20 -x c++ -fsyntax-only "$@" - <<< 'int main(){return 0;}' >/dev/null 2>&1
}

is_non_apple_clang_lt19() {
    "$CXX" -std=c++20 -x c++ -fsyntax-only - >/dev/null 2>&1 <<'EOF'
#if defined(__clang__) && !defined(__apple_build_version__) && (__clang_major__ < 19)
int main(){return 0;}
#else
#error not clang_lt19
#endif
EOF
}

manifest_sources_for_tier() {
    local want="$1"
    while IFS='|' read -r tier rel; do
        [[ -z "${tier// }" || "${tier:0:1}" == "#" ]] && continue
        if [[ "$tier" == "$want" ]]; then
            printf '%s
' "$rel"
        fi
    done < "$MANIFEST"
}

COMMON_FLAGS=(
    -std=c++20 -O3 -fPIC
    -fno-exceptions -fno-rtti -fno-lto
    -Wall -Wextra
    -DSERVAL_BUILDING=1
    "-I$SRC_ROOT/include"
    "-I$SRC_ROOT/src"
    "-I$SRC_ROOT/src/internal"
    "-I$SCRIPT_DIR/native_src"
)

BASELINE_FLAGS=()
CORE_DEFS=()
LEAF_JOBS=()

add_tier_jobs() {
    local tier="$1"
    local flags_str="$2"
    local tier_lc
    tier_lc="$(printf '%s' "$tier" | tr '[:upper:]' '[:lower:]')"
    local idx=0
    local rel
    while IFS= read -r rel; do
        [[ -z "$rel" ]] && continue
        local base
        base="$(basename "$rel" .cpp)"
        LEAF_JOBS+=("${tier_lc}_${idx}_${base}|${rel}|${flags_str}")
        idx=$((idx + 1))
    done < <(manifest_sources_for_tier "$tier")
}

if [[ "$ARCH" == "x86_64" || "$ARCH" == "amd64" ]]; then
    CORE_DEFS+=(-DSERVAL_HAS_X86_SIMD=1)
    for f in -march=x86-64 -mtune=generic              -mno-sse3 -mno-ssse3 -mno-sse4.1 -mno-sse4.2              -mno-pclmul -mno-vpclmulqdq -mno-aes -mno-vaes -mno-sha              -mno-adx -mno-rdrnd -mno-rdseed              -mno-avx -mno-avx2 -mno-avx512f -mno-avx512vl -mno-avx512bw              -mno-avx512dq -mno-avx512cd -mno-avx512vbmi -mno-avx512vbmi2              -mno-gfni -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe              -mno-popcnt -mno-fma -mno-f16c -mno-cx16 -mno-sse2avx; do
        if supports_flags "$f"; then
            BASELINE_FLAGS+=("$f")
        fi
    done

    SIMD_NEG=()
    for f in -mno-pclmul -mno-vpclmulqdq -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe              -mno-aes -mno-vaes -mno-sha -mno-adx -mno-rdrnd -mno-rdseed -mno-cx16; do
        if supports_flags "$f"; then
            SIMD_NEG+=("$f")
        fi
    done

    TUNE_FL=()
    for tf in -mtune=znver5 -mtune=znver4 -mtune=znver3 -mtune=generic; do
        if supports_flags "$tf"; then
            TUNE_FL=("$tf")
            break
        fi
    done

    CLANG18_FL=()
    if is_non_apple_clang_lt19 && supports_flags -mllvm -unroll-runtime=false; then
        CLANG18_FL=(-mllvm -unroll-runtime=false)
    fi

    if supports_flags -mssse3; then
        CORE_DEFS+=(-DSERVAL_HAS_SSSE3_KERNELS=1)
        SSSE3_FL=(-march=x86-64 -mssse3 -mno-sse4.1 -mno-sse4.2 -mno-avx -mno-avx2 -mno-avx512f -mno-gfni -mno-popcnt -mno-fma -mno-f16c ${TUNE_FL[@]+"${TUNE_FL[@]}"} ${SIMD_NEG[@]+"${SIMD_NEG[@]}"} ${CLANG18_FL[@]+"${CLANG18_FL[@]}"})
        supports_flags -mno-sse2avx && SSSE3_FL+=(-mno-sse2avx)
        add_tier_jobs "SSSE3" "-DSERVAL_TU_SSSE3=1 ${SSSE3_FL[*]}"
    fi
    if supports_flags -mavx -mssse3; then
        CORE_DEFS+=(-DSERVAL_HAS_AVX128_KERNELS=1)
        AVX128_FL=(-march=x86-64 -mavx -mssse3 -mno-avx2 -mno-avx512f -mno-gfni -mno-fma -mno-f16c ${TUNE_FL[@]+"${TUNE_FL[@]}"} ${SIMD_NEG[@]+"${SIMD_NEG[@]}"} ${CLANG18_FL[@]+"${CLANG18_FL[@]}"})
        supports_flags -mprefer-vector-width=128 && AVX128_FL+=(-mprefer-vector-width=128)
        if supports_flags -fno-tree-loop-vectorize; then
            AVX128_FL+=(-fno-tree-loop-vectorize -fno-tree-slp-vectorize)
        elif supports_flags -fno-vectorize; then
            AVX128_FL+=(-fno-vectorize -fno-slp-vectorize)
        fi
        add_tier_jobs "AVX128" "-DSERVAL_TU_AVX128=1 ${AVX128_FL[*]}"
    fi
    if supports_flags -mavx2 -mssse3; then
        CORE_DEFS+=(-DSERVAL_HAS_AVX2_KERNELS=1)
        AVX2_FL=(-march=x86-64 -mavx2 -mssse3 -mno-gfni -mno-avx512f -mno-fma -mno-f16c ${TUNE_FL[@]+"${TUNE_FL[@]}"} ${SIMD_NEG[@]+"${SIMD_NEG[@]}"} ${CLANG18_FL[@]+"${CLANG18_FL[@]}"})
        add_tier_jobs "AVX2" "-DSERVAL_TU_AVX2=1 ${AVX2_FL[*]}"
    fi
    if supports_flags -mavx2 -mgfni; then
        CORE_DEFS+=(-DSERVAL_HAS_AVX2_GFNI_KERNELS=1)
        AVX2G_FL=(-march=x86-64 -mavx2 -mgfni -mno-avx512f -mno-fma -mno-f16c ${TUNE_FL[@]+"${TUNE_FL[@]}"} ${SIMD_NEG[@]+"${SIMD_NEG[@]}"} ${CLANG18_FL[@]+"${CLANG18_FL[@]}"})
        add_tier_jobs "AVX2_GFNI" "-DSERVAL_TU_AVX2_GFNI=1 -DSERVAL_ENABLE_GFNI=1 ${AVX2G_FL[*]}"
    fi
    if supports_flags -mavx512f -mavx512bw -mavx512vl -mavx512dq; then
        CORE_DEFS+=(-DSERVAL_HAS_AVX512_KERNELS=1)
        AVX512_FL=(-march=x86-64 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mno-gfni -mno-avx512vbmi -mno-avx512vbmi2 ${TUNE_FL[@]+"${TUNE_FL[@]}"} ${SIMD_NEG[@]+"${SIMD_NEG[@]}"} ${CLANG18_FL[@]+"${CLANG18_FL[@]}"})
        supports_flags -mprefer-vector-width=512 && AVX512_FL+=(-mprefer-vector-width=512)
        add_tier_jobs "AVX512" "-DSERVAL_TU_AVX512=1 ${AVX512_FL[*]}"
    fi
    if supports_flags -mavx512f -mavx512bw -mavx512vl -mavx512dq -mgfni; then
        CORE_DEFS+=(-DSERVAL_HAS_AVX512_GFNI_KERNELS=1)
        AVX512G_FL=(-march=x86-64 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mgfni -mno-avx512vbmi -mno-avx512vbmi2 ${TUNE_FL[@]+"${TUNE_FL[@]}"} ${SIMD_NEG[@]+"${SIMD_NEG[@]}"} ${CLANG18_FL[@]+"${CLANG18_FL[@]}"})
        supports_flags -mprefer-vector-width=512 && AVX512G_FL+=(-mprefer-vector-width=512)
        add_tier_jobs "AVX512_GFNI" "-DSERVAL_TU_AVX512_GFNI=1 -DSERVAL_ENABLE_GFNI=1 ${AVX512G_FL[*]}"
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
    CORE_DEFS+=(-DSERVAL_HAS_NEON=1 -DSERVAL_HAS_NEON_KERNELS=1)
    if "$CXX" -std=c++20 -x c++ -fsyntax-only "${BASELINE_FLAGS[@]}" - >/dev/null 2>&1 <<'EOF'
#include <arm_neon.h>
#if defined(__clang__)
__attribute__((target("aes,pmull")))
#else
__attribute__((target("+crypto")))
#endif
poly128_t f(poly64_t a, poly64_t b) { return vmull_p64(a, b); }
int main() { return (int)f(1, 2); }
EOF
    then
        CORE_DEFS+=(-DSERVAL_HAS_NEON_PMULL_KERNELS=1)
        add_tier_jobs "NEON_PMULL" "-DSERVAL_TU_NEON_PMULL=1 -DSERVAL_HAS_NEON_PMULL_KERNELS=1 ${ARM64_BASE_STR}"
    fi
    add_tier_jobs "NEON" "-DSERVAL_TU_NEON=1 ${ARM64_BASE_STR}"
    if supports_flags "${ARM64_SHA3_FL[@]}"; then
        CORE_DEFS+=(-DSERVAL_HAS_NEON_SHA3_KERNELS=1)
        add_tier_jobs "NEON_SHA3" "-DSERVAL_TU_NEON_SHA3=1 ${ARM64_SHA3_FL[*]}"
    fi
fi

BASELINE_SOURCES=()
while IFS= read -r rel; do
    [[ -z "$rel" ]] && continue
    BASELINE_SOURCES+=("$rel")
done < <(manifest_sources_for_tier "BASELINE")

OBJS=()
PIDS=()
throttle() {
    while [[ "${#PIDS[@]}" -ge "$MAX_JOBS" ]]; do
        wait "${PIDS[0]}"
        PIDS=("${PIDS[@]:1}")
    done
}

for rel in "${BASELINE_SOURCES[@]}"; do
    base="$(basename "$rel" .cpp)"
    obj="$OBJ_DIR/base_${base}.o"
    OBJS+=("$obj")
    throttle
    "$CXX" "${COMMON_FLAGS[@]}" ${BASELINE_FLAGS[@]+"${BASELINE_FLAGS[@]}"} ${CORE_DEFS[@]+"${CORE_DEFS[@]}"} -c "$SRC_ROOT/$rel" -o "$obj" &
    PIDS+=("$!")
done

obj="$OBJ_DIR/serval_go_bridge.o"
OBJS+=("$obj")
throttle
"$CXX" "${COMMON_FLAGS[@]}" ${BASELINE_FLAGS[@]+"${BASELINE_FLAGS[@]}"} -c "$SCRIPT_DIR/native_src/serval_go_bridge.cpp" -o "$obj" &
PIDS+=("$!")

for spec in ${LEAF_JOBS[@]+"${LEAF_JOBS[@]}"}; do
    IFS='|' read -r name rel fl_str <<< "$spec"
    obj="$OBJ_DIR/leaf_${name}.o"
    OBJS+=("$obj")
    read -r -a fl_arr <<< "$fl_str"
    throttle
    "$CXX" "${COMMON_FLAGS[@]}" ${CORE_DEFS[@]+"${CORE_DEFS[@]}"} ${fl_arr[@]+"${fl_arr[@]}"} -c "$SRC_ROOT/$rel" -o "$obj" &
    PIDS+=("$!")
done

for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    wait "$pid"
done

rm -f "$OUT_DIR/libserval.a"
"$AR" rcs "$OUT_DIR/libserval.a" "${OBJS[@]}"
rm -rf "$OBJ_DIR"
