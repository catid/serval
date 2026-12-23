#!/usr/bin/env bash
# Cross-compile Serval for Android NDK (arm64-v8a, armeabi-v7a, x86_64)
# with mandatory Android 15+ 16 KiB ELF page alignment (-Wl,-z,max-page-size=16384).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NDK_DIR="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
if [[ -z "${NDK_DIR}" || ! -f "${NDK_DIR}/build/cmake/android.toolchain.cmake" ]]; then
    echo "ERROR: Set ANDROID_NDK_HOME (or ANDROID_NDK_ROOT) to a valid Android NDK r23+ path." >&2
    exit 1
fi

OUT_BASE="${1:-${ROOT_DIR}/build-android}"
API_LEVEL="${ANDROID_API_LEVEL:-24}"
JOBS="${JOBS:-4}"
read -r -a ABIS <<< "${ANDROID_ABIS:-arm64-v8a armeabi-v7a x86_64}"

for abi in "${ABIS[@]}"; do
    bdir="${OUT_BASE}/${abi}"
    cmake -S "${ROOT_DIR}" -B "${bdir}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="${NDK_DIR}/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI="${abi}" \
        -DANDROID_PLATFORM="android-${API_LEVEL}" \
        -DSERVAL_ANDROID_16K_PAGES=ON \
        -DSERVAL_BUILD_SHARED=ON \
        -DSERVAL_BUILD_TESTS="${SERVAL_BUILD_TESTS:-OFF}" \
        -DSERVAL_BUILD_EXAMPLES=OFF \
        -DSERVAL_BUILD_BENCHMARKS=OFF
    cmake --build "${bdir}" --config Release -j "${JOBS}"

    so_path="$(find "${bdir}" -maxdepth 2 -name "libserval.so*" -type f | head -n 1)"
    if [[ -n "${so_path}" ]]; then
        readelf_bin="$(find "${NDK_DIR}/toolchains/llvm/prebuilt" -name "llvm-readelf" | head -n 1 || true)"
        readelf_bin="${readelf_bin:-readelf}"
        python3 -B - "${readelf_bin}" "${so_path}" "${abi}" << "PY"
import subprocess, sys, re
out = subprocess.check_output([sys.argv[1], "-W", "-l", sys.argv[2]], text=True)
aligns = [int(m.group(1), 16) for m in re.finditer(r"^\s*LOAD\b.*?(0x[0-9a-fA-F]+)\s*$", out, re.M)]
if not aligns or min(aligns) < 0x4000:
    raise SystemExit(f"ERROR: {sys.argv[3]}: {sys.argv[2]} bad LOAD aligns: {[hex(a) for a in aligns]}")
print(f"[PASS] {sys.argv[3]}: {sys.argv[2]} LOAD aligns = {[hex(a) for a in aligns]}")
PY
    else
        echo "ERROR: ${abi}: libserval.so was not produced under ${bdir}" >&2
        exit 1
    fi
done
