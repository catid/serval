#!/usr/bin/env bash
set -euo pipefail

# Reproducibly fetches third-party streaming competitor repositories into a
# gitignored build directory (default: build-competitors/deps).
# NEVER modifies git-tracked source trees.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
BUILD_DIR="${1:-$REPO_ROOT/build-competitors}"
DEPS_DIR="$BUILD_DIR/deps"

mkdir -p "$DEPS_DIR"

clone_if_missing() {
    local name="$1"
    local url="$2"
    if [ ! -d "$DEPS_DIR/$name" ]; then
        echo "[fetch_deps] Cloning $name from $url ..."
        git clone --depth 1 --recursive "$url" "$DEPS_DIR/$name"
    else
        echo "[fetch_deps] $name already present ($(git -C "$DEPS_DIR/$name" rev-parse --short HEAD))"
    fi
}

clone_if_missing siamese           https://github.com/catid/siamese.git
clone_if_missing CauchyCaterpillar https://github.com/catid/CauchyCaterpillar.git
clone_if_missing swif-codec        https://github.com/irtf-nwcrg/swif-codec.git

echo "[fetch_deps] Done."
