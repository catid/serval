#!/usr/bin/env bash
# Stage Serval headers, C++20 sources, native_sources.manifest, and LICENSE before `cargo package` / `cargo publish`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEST="${SCRIPT_DIR}/serval-sys/_csrc"

rm -rf "${DEST}"
mkdir -p "${DEST}/cmake"
cp -R "${REPO_ROOT}/include" "${DEST}/include"
cp -R "${REPO_ROOT}/src" "${DEST}/src"
cp -f "${REPO_ROOT}/cmake/native_sources.manifest" "${DEST}/cmake/native_sources.manifest"
cp -f "${REPO_ROOT}/License.md" "${SCRIPT_DIR}/serval-sys/LICENSE"
cp -f "${REPO_ROOT}/License.md" "${SCRIPT_DIR}/LICENSE"
echo "Staged Serval sources and LICENSE into ${DEST}"
