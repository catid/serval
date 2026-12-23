#!/usr/bin/env bash
# Build Serval.xcframework for iOS (arm64 device + arm64/x86_64 simulator).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/build-ios-xcframework}"
DEPLOY_TARGET="${IOS_DEPLOYMENT_TARGET:-15.0}"

build_slice() {
    local plat="$1"
    local bdir="${OUT_DIR}/${plat}"
    cmake -S "${ROOT_DIR}" -B "${bdir}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="${ROOT_DIR}/cmake/ios.toolchain.cmake" \
        -DSERVAL_IOS_PLATFORM="${plat}" \
        -DCMAKE_OSX_DEPLOYMENT_TARGET="${DEPLOY_TARGET}" \
        -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="${bdir}" \
        -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE="${bdir}" \
        -DSERVAL_BUILD_SHARED=OFF \
        -DSERVAL_BUILD_TESTS=OFF \
        -DSERVAL_BUILD_EXAMPLES=OFF \
        -DSERVAL_BUILD_BENCHMARKS=OFF
    cmake --build "${bdir}" --config Release --target serval --parallel
}

build_slice OS64
build_slice SIMULATORARM64
build_slice SIMULATOR64

mkdir -p "${OUT_DIR}/sim-universal"
lipo -create \
    "${OUT_DIR}/SIMULATORARM64/libserval.a" \
    "${OUT_DIR}/SIMULATOR64/libserval.a" \
    -output "${OUT_DIR}/sim-universal/libserval.a"

rm -rf "${OUT_DIR}/Serval.xcframework"
xcodebuild -create-xcframework \
    -library "${OUT_DIR}/OS64/libserval.a" -headers "${ROOT_DIR}/include" \
    -library "${OUT_DIR}/sim-universal/libserval.a" -headers "${ROOT_DIR}/include" \
    -output "${OUT_DIR}/Serval.xcframework"

echo "Built ${OUT_DIR}/Serval.xcframework"
