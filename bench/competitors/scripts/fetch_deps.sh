#!/usr/bin/env bash
set -euo pipefail

# Reproducibly fetches third-party competitor repositories into a gitignored
# build directory (default: /home/catid/stream/build-competitors/deps).
# NEVER modifies git-tracked source trees or /home/catid/{cheetah,leopard}.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
BUILD_DIR="${1:-$REPO_ROOT/build-competitors}"
DEPS_DIR="$BUILD_DIR/deps"
TOOLS_DIR="$BUILD_DIR/tools"

mkdir -p "$DEPS_DIR" "$TOOLS_DIR"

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

clone_if_missing wirehair          https://github.com/catid/wirehair.git
clone_if_missing raptorq           https://github.com/cberner/raptorq.git
clone_if_missing fecal             https://github.com/catid/fecal.git
clone_if_missing siamese           https://github.com/catid/siamese.git
clone_if_missing CauchyCaterpillar https://github.com/catid/CauchyCaterpillar.git
clone_if_missing swif-codec        https://github.com/irtf-nwcrg/swif-codec.git

# Ensure Rust >= 1.85 (edition 2024 + GFNI intrinsics for cberner/raptorq v2.0.2+)
# Installs strictly inside $TOOLS_DIR/rust-1.93.0 if system rustc is older.
NEED_LOCAL_RUST=1
if command -v rustc >/dev/null 2>&1; then
    RUST_VER="$(rustc --version | awk '{print $2}')"
    RUST_MAJOR="$(echo "$RUST_VER" | cut -d. -f1)"
    RUST_MINOR="$(echo "$RUST_VER" | cut -d. -f2)"
    if [ "$RUST_MAJOR" -gt 1 ] || { [ "$RUST_MAJOR" -eq 1 ] && [ "$RUST_MINOR" -ge 89 ]; }; then
        NEED_LOCAL_RUST=0
        echo "[fetch_deps] System rustc $RUST_VER supports edition 2024 + GFNI"
    fi
fi

if [ "$NEED_LOCAL_RUST" -eq 1 ]; then
    if [ ! -x "$TOOLS_DIR/rust-1.93.0/bin/cargo" ]; then
        echo "[fetch_deps] Installing standalone Rust 1.93.0 into $TOOLS_DIR/rust-1.93.0 ..."
        (
            cd "$TOOLS_DIR"
            curl -fsSL https://static.rust-lang.org/dist/rust-1.93.0-x86_64-unknown-linux-gnu.tar.xz -o rust-1.93.0.tar.xz
            tar -xf rust-1.93.0.tar.xz
            ./rust-1.93.0-x86_64-unknown-linux-gnu/install.sh \
                --prefix="$TOOLS_DIR/rust-1.93.0" \
                --without=rust-docs,rust-docs-json-preview,clippy-preview,rustfmt-preview,rust-analyzer-preview \
                --disable-ldconfig
            rm -rf rust-1.93.0.tar.xz rust-1.93.0-x86_64-unknown-linux-gnu
        )
    else
        echo "[fetch_deps] Standalone Rust 1.93.0 already installed at $TOOLS_DIR/rust-1.93.0"
    fi
fi

echo "[fetch_deps] Done."
