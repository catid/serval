#!/usr/bin/env bash
# Build freestanding 0-import WebAssembly SIMD128 & Scalar reactor modules for Serval:
#   - serval_simd128.wasm (-msimd128 per-TU SIMD128 leaves + -mno-simd128 baseline)
#   - serval_scalar.wasm  (pure -mno-simd128 scalar baseline, 0 v128 instructions)
# Set WASM_RELAXED_SIMD=ON for an additional *_relaxed_simd128.wasm.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${BUILD_ROOT:-${REPO_ROOT}/build-wasm}"
OUT_DIR="${SERVAL_WASM_OUT_DIR:-${BUILD_ROOT}/dist}"
JOBS="${JOBS:-4}"

WASI_SYSROOT="${WASI_SYSROOT:-}"
if [[ -z "${WASI_SYSROOT}" ]]; then
    for cand in "${WASI_SDK_PATH:+${WASI_SDK_PATH}/share/wasi-sysroot}" "/opt/wasi-sdk/share/wasi-sysroot" "/usr/share/wasi-sysroot"; do
        if [[ -n "${cand}" && -d "${cand}" ]]; then
            WASI_SYSROOT="${cand}"
            break
        fi
    done
fi
if [[ -z "${WASI_SYSROOT}" || ! -d "${WASI_SYSROOT}" ]]; then
    echo "ERROR: WASI_SYSROOT not found; set WASI_SYSROOT=/path/to/wasi-sysroot or WASI_SDK_PATH=/path/to/wasi-sdk" >&2
    exit 1
fi

WASM_CLANG_RESOURCE_DIR="${WASM_CLANG_RESOURCE_DIR:-}"

CC_BIN="${CC:-}"
if [[ -z "${CC_BIN}" ]]; then
    if [[ -n "${WASI_SDK_PATH:-}" && -x "${WASI_SDK_PATH}/bin/clang" ]]; then
        CC_BIN="${WASI_SDK_PATH}/bin/clang"
    else
        for c in clang-20 clang-19 clang-18 clang; do
            if command -v "${c}" >/dev/null 2>&1; then CC_BIN="$(command -v "${c}")"; break; fi
        done
    fi
elif command -v "${CC_BIN}" >/dev/null 2>&1; then
    CC_BIN="$(command -v "${CC_BIN}")"
fi
if [[ -z "${CC_BIN}" || ! -x "${CC_BIN}" ]]; then
    echo "ERROR: No wasm32-capable C compiler (clang) found; set CC=/path/to/clang" >&2
    exit 1
fi

CXX_BIN="${CXX:-}"
if [[ -z "${CXX_BIN}" ]]; then
    if [[ -n "${WASI_SDK_PATH:-}" && -x "${WASI_SDK_PATH}/bin/clang++" ]]; then
        CXX_BIN="${WASI_SDK_PATH}/bin/clang++"
    else
        for c in clang++-20 clang++-19 clang++-18 clang++; do
            if command -v "${c}" >/dev/null 2>&1; then CXX_BIN="$(command -v "${c}")"; break; fi
        done
    fi
elif command -v "${CXX_BIN}" >/dev/null 2>&1; then
    CXX_BIN="$(command -v "${CXX_BIN}")"
fi
if [[ -z "${CXX_BIN}" || ! -x "${CXX_BIN}" ]]; then
    echo "ERROR: No wasm32-capable C++ compiler (clang++) found; set CXX=/path/to/clang++" >&2
    exit 1
fi

RES_ARGS=()
if [[ -n "${WASM_CLANG_RESOURCE_DIR}" ]]; then
    RES_ARGS+=("-resource-dir=${WASM_CLANG_RESOURCE_DIR}")
fi

EXPORTS=(
    malloc
    free
    serval_version
    serval_status_string
    serval_active_isa
    serval_isa_supported
    serval_plan
    serval_encoder_create
    serval_encoder_destroy
    serval_encoder_reset
    serval_encoder_add_source
    serval_encoder_emit_repair
    serval_encoder_emit_repair_batch
    serval_decoder_create
    serval_decoder_destroy
    serval_decoder_reset
    serval_decoder_add_source
    serval_decoder_add_repair
    serval_decoder_add_repair_batch
    serval_decoder_peek_recovered
    serval_decoder_pop_recovered
    serval_decoder_flush
    serval_decoder_stats
)
EXPORT_LDFLAGS=()
for sym in "${EXPORTS[@]}"; do
    EXPORT_LDFLAGS+=("-Wl,--export=${sym}")
done

mkdir -p "${BUILD_ROOT}" "${OUT_DIR}"

STUBS_OBJ="${BUILD_ROOT}/wasi_freestanding_stubs.o"
"${CC_BIN}" --target=wasm32-wasi --sysroot="${WASI_SYSROOT}" "${RES_ARGS[@]}" \
    -O3 -mno-simd128 -fno-lto -Wall -Wextra -Werror \
    -c "${REPO_ROOT}/cmake/wasi_freestanding_stubs.c" -o "${STUBS_OBJ}"

build_variant() {
    local name="$1"
    local simd_opt="$2"
    local relaxed_opt="${3:-OFF}"
    local bdir="${BUILD_ROOT}/${name}"
    local out_wasm="${OUT_DIR}/serval_${name}.wasm"

    rm -rf "${bdir}"
    cmake -S "${REPO_ROOT}" -B "${bdir}" \
        -DCMAKE_TOOLCHAIN_FILE="${REPO_ROOT}/cmake/wasm32.toolchain.cmake" \
        -DSERVAL_WASM_RELAXED_SIMD="${relaxed_opt}" \
        -DCMAKE_C_COMPILER="${CC_BIN}" \
        -DCMAKE_CXX_COMPILER="${CXX_BIN}" \
        -DWASI_SYSROOT="${WASI_SYSROOT}" \
        -DWASM_CLANG_RESOURCE_DIR="${WASM_CLANG_RESOURCE_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DSERVAL_ENABLE_WASM_SIMD128="${simd_opt}" \
        -DSERVAL_BUILD_SHARED=OFF \
        -DSERVAL_BUILD_TESTS=OFF \
        -DSERVAL_BUILD_BENCHMARKS=OFF \
        -DSERVAL_BUILD_EXAMPLES=OFF \
        -DSERVAL_INSTALL=OFF

    cmake --build "${bdir}" -j "${JOBS}"

    "${CXX_BIN}" --target=wasm32-wasi --sysroot="${WASI_SYSROOT}" "${RES_ARGS[@]}" \
        -O3 -fno-exceptions -fno-rtti -fno-lto -mexec-model=reactor \
        -Wl,--no-entry -Wl,--stack-first -Wl,-z,stack-size=262144 -Wl,--gc-sections -Wl,--strip-all \
        "${EXPORT_LDFLAGS[@]}" \
        "${bdir}/libserval.a" \
        "${STUBS_OBJ}" \
        -o "${out_wasm}"
}

build_variant "simd128" "ON"
build_variant "scalar"  "OFF"
if [[ "${WASM_RELAXED_SIMD:-${SERVAL_WASM_RELAXED_SIMD:-OFF}}" == ON ]]; then
    build_variant relaxed_simd128 ON ON
fi

python3 -B "${REPO_ROOT}/tests/audit_isa.py" \
    --build-dir "${BUILD_ROOT}/simd128" \
    --hooks-off \
    --wasm-simd-module "${OUT_DIR}/serval_simd128.wasm" \
    --wasm-scalar-module "${OUT_DIR}/serval_scalar.wasm"

python3 -B "${REPO_ROOT}/tests/audit_isa.py" \
    --build-dir "${BUILD_ROOT}/scalar" \
    --hooks-off

if [[ "${WASM_RELAXED_SIMD:-${SERVAL_WASM_RELAXED_SIMD:-OFF}}" == ON ]]; then
    python3 -B "${REPO_ROOT}/tests/audit_isa.py" \
        --build-dir "${BUILD_ROOT}/relaxed_simd128" \
        --hooks-off \
        --wasm-relaxed-module "${OUT_DIR}/serval_relaxed_simd128.wasm"
    ls -lh "${OUT_DIR}/serval_relaxed_simd128.wasm" "${OUT_DIR}/serval_simd128.wasm" "${OUT_DIR}/serval_scalar.wasm"
else
    ls -lh "${OUT_DIR}/serval_simd128.wasm" "${OUT_DIR}/serval_scalar.wasm"
fi
