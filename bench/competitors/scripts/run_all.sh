#!/usr/bin/env bash
set -euo pipefail

# Reproducible end-to-end build, memcmp verification gate, and serial benchmark
# execution script for Serval streaming competitor baselines (siamese,
# CauchyCaterpillar, swif-codec).
#
# Usage:
#   ./run_all.sh [--verify-only] [--skip-build] [--only all|mode2]
#                [--build-dir DIR] [--results-dir DIR]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$COMP_DIR/../.." && pwd)"
DEFAULT_BUILD_DIR="$REPO_ROOT/build-competitors"
BUILD_DIR="$DEFAULT_BUILD_DIR"
RESULTS_DIR="$REPO_ROOT/results/competitors"

VERIFY_ONLY=0
SKIP_BUILD=0
ONLY_SUITE="mode2"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify-only) VERIFY_ONLY=1; shift ;;
        --skip-build)  SKIP_BUILD=1; shift ;;
        --only)
            if [[ $# -lt 2 ]]; then echo "ERROR: --only requires a value" >&2; exit 2; fi
            ONLY_SUITE="$2"; shift 2 ;;
        --build-dir)
            if [[ $# -lt 2 ]]; then echo "ERROR: --build-dir requires a value" >&2; exit 2; fi
            BUILD_DIR="$2"; shift 2 ;;
        --results-dir)
            if [[ $# -lt 2 ]]; then echo "ERROR: --results-dir requires a value" >&2; exit 2; fi
            RESULTS_DIR="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

case "$ONLY_SUITE" in
    all|mode2) ;;
    *) echo "ERROR: Invalid --only value '$ONLY_SUITE' (expected: all|mode2)" >&2; exit 2 ;;
esac

mkdir -p "$BUILD_DIR" "$RESULTS_DIR"

# Step 1 & 2: Fetch streaming deps and configure/build Mode 2 competitor targets in Release
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    "$SCRIPT_DIR/fetch_deps.sh" "$BUILD_DIR"
    echo "=== Configuring streaming competitor build in $BUILD_DIR ==="
    cmake -S "$COMP_DIR" -B "$BUILD_DIR" \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCOMPETITOR_DEPS_DIR="$BUILD_DIR/deps"
    echo "=== Building streaming competitor benchmark targets ==="
    cmake --build "$BUILD_DIR" -j"$(nproc)"
fi

find_bin() {
    local name="$1"
    for p in "$BUILD_DIR/$name" "$BUILD_DIR/mode2/$name"; do
        if [[ -x "$p" ]]; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

require_bin() {
    local name="$1"
    local path=""
    if ! path="$(find_bin "$name")"; then
        echo "  [ERROR] Required benchmark binary '$name' not found under $BUILD_DIR!" >&2
        return 1
    fi
    echo "$path"
}

# Step 3: Mandatory fast memcmp verification gate across EVERY required binary
VERIFY_BINS=(bench_siamese bench_ccat bench_swif)

echo "=== Running mandatory --verify-only memcmp gate (${#VERIFY_BINS[@]} required binaries) ==="
VERIFIED_COUNT=0
MISSING_COUNT=0
FAILED_COUNT=0
for b in "${VERIFY_BINS[@]}"; do
    if bin="$(find_bin "$b")"; then
        echo "  [verify] $b -> $bin"
        if "$bin" --verify-only; then
            VERIFIED_COUNT=$((VERIFIED_COUNT + 1))
        else
            echo "  [FAIL] $b --verify-only exited non-zero!" >&2
            FAILED_COUNT=$((FAILED_COUNT + 1))
        fi
    else
        echo "  [ERROR] Required verifier binary '$b' not found in $BUILD_DIR!" >&2
        MISSING_COUNT=$((MISSING_COUNT + 1))
    fi
done

if [[ "$MISSING_COUNT" -gt 0 || "$FAILED_COUNT" -gt 0 || "$VERIFIED_COUNT" -eq 0 ]]; then
    echo "=== --verify-only FAILED (verified=${VERIFIED_COUNT}/${#VERIFY_BINS[@]}, missing=${MISSING_COUNT}, failed=${FAILED_COUNT}) ===" >&2
    exit 1
fi

if [[ "$VERIFY_ONLY" -eq 1 ]]; then
    echo "=== --verify-only PASSED (${VERIFIED_COUNT}/${#VERIFY_BINS[@]} required streaming competitors verified) ==="
    exit 0
fi

# Step 4: Record environment metadata
{
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "hostname=$(hostname)"
    echo "cpu_model=$(lscpu | awk -F: '/Model name/{gsub(/^[ \t]+/,"",$2); print $2; exit}')"
    echo "cpu_cores=$(nproc)"
    echo "kernel=$(uname -srm)"
    echo "gxx=$(g++ --version | head -n 1)"
    for d in siamese CauchyCaterpillar swif-codec; do
        if [[ -d "$BUILD_DIR/deps/$d/.git" ]]; then
            echo "commit_${d}=$(git -C "$BUILD_DIR/deps/$d" rev-parse --short HEAD)"
        fi
    done
} > "$RESULTS_DIR/environment.txt"

# Step 5: Run full streaming benchmark matrix SERIALLY (zero cross-benchmark contention!)
echo "=== Running Mode 2 (Causal Sliding-Window Streaming) Matrix ==="
rm -f "$RESULTS_DIR/mode2_streaming.csv"
first=1
for b in bench_siamese bench_ccat bench_swif; do
    bin="$(require_bin "$b")"
    echo "  -> $b"
    if [[ "$first" -eq 1 ]]; then
        "$bin" --out "$RESULTS_DIR/mode2_streaming.csv"
        first=0
    else
        "$bin" --out "$RESULTS_DIR/mode2_streaming.csv" --append
    fi
done

echo "=== Running Mode 2 Progressive ('CauchyCaterpillar Mode') Competitor Suite ==="
rm -f "$RESULTS_DIR/competitor_progressive_m2.csv"
bin="$(require_bin bench_ccat)"
"$bin" --progressive-only --progressive-out "$RESULTS_DIR/competitor_progressive_m2.csv"
bin="$(require_bin bench_siamese)"
"$bin" --progressive-only --progressive-out "$RESULTS_DIR/competitor_progressive_m2.csv" --progressive-append

echo "=== Streaming competitor benchmarks complete! Results in $RESULTS_DIR ==="
