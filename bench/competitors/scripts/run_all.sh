#!/usr/bin/env bash
set -euo pipefail

# Reproducible end-to-end build, memcmp verification gate, and serial benchmark
# execution script for all serval competitor baselines.
#
# Usage:
#   ./run_all.sh [--verify-only] [--skip-build] [--only all|mode1|mode2|fixed]
#                [--mc-trials N] [--build-dir DIR] [--results-dir DIR]
#   (Note: --only mode1 includes Mode 1 Monte Carlo.)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$COMP_DIR/../.." && pwd)"
DEFAULT_BUILD_DIR="$REPO_ROOT/build-competitors"
BUILD_DIR="$DEFAULT_BUILD_DIR"
RESULTS_DIR="$REPO_ROOT/results/competitors"

VERIFY_ONLY=0
SKIP_BUILD=0
ONLY_SUITE="all"
MC_TRIALS=10000
MC_TRIALS_SET=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify-only) VERIFY_ONLY=1; shift ;;
        --skip-build)  SKIP_BUILD=1; shift ;;
        --only)
            if [[ $# -lt 2 ]]; then echo "ERROR: --only requires a value" >&2; exit 2; fi
            ONLY_SUITE="$2"; shift 2 ;;
        --mc-trials)
            if [[ $# -lt 2 ]]; then echo "ERROR: --mc-trials requires a value" >&2; exit 2; fi
            MC_TRIALS="$2"; MC_TRIALS_SET=1; shift 2 ;;
        --build-dir)
            if [[ $# -lt 2 ]]; then echo "ERROR: --build-dir requires a value" >&2; exit 2; fi
            BUILD_DIR="$2"; shift 2 ;;
        --results-dir)
            if [[ $# -lt 2 ]]; then echo "ERROR: --results-dir requires a value" >&2; exit 2; fi
            RESULTS_DIR="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "$VERIFY_ONLY" -eq 1 && "$MC_TRIALS_SET" -eq 0 ]]; then
    MC_TRIALS=100
fi

case "$ONLY_SUITE" in
    all|mode1|mode2|fixed) ;;
    *) echo "ERROR: Invalid --only value '$ONLY_SUITE' (expected: all|mode1|mode2|fixed)" >&2; exit 2 ;;
esac

if ! [[ "$MC_TRIALS" =~ ^[1-9][0-9]*$ ]] || (( ${#MC_TRIALS} > 8 )) || (( MC_TRIALS > 10000000 )); then
    echo "ERROR: Invalid --mc-trials value '$MC_TRIALS' (expected integer 1..10000000)" >&2
    exit 2
fi

RESOLVED_DEFAULT_BUILD_DIR="$(realpath -m "$DEFAULT_BUILD_DIR")"
RESOLVED_BUILD_DIR="$(realpath -m "$BUILD_DIR")"
if [[ "$SKIP_BUILD" -eq 0 && "$RESOLVED_BUILD_DIR" != "$RESOLVED_DEFAULT_BUILD_DIR" ]]; then
    echo "ERROR: Custom --build-dir '$BUILD_DIR' requires --skip-build because bench/competitors/raptorq_ffi/Cargo.toml resolves raptorq relative to '$DEFAULT_BUILD_DIR/deps/raptorq'." >&2
    exit 2
fi

mkdir -p "$BUILD_DIR" "$RESULTS_DIR"

# Step 1 & 2: Fetch deps and configure/build unified competitor targets in Release
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    "$SCRIPT_DIR/fetch_deps.sh" "$BUILD_DIR"
    echo "=== Configuring unified competitor build in $BUILD_DIR ==="
    cmake -S "$COMP_DIR" -B "$BUILD_DIR" \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCOMPETITOR_DEPS_DIR="$BUILD_DIR/deps" \
        -DCOMPETITOR_TOOLS_DIR="$BUILD_DIR/tools" \
        -DCHEETAH_SOURCE_DIR=/home/catid/cheetah \
        -DLEOPARD_SOURCE_DIR=/home/catid/leopard
    echo "=== Building all competitor benchmark targets ==="
    cmake --build "$BUILD_DIR" -j"$(nproc)"
fi

find_bin() {
    local name="$1"
    for p in "$BUILD_DIR/$name" "$BUILD_DIR/mode1/$name" "$BUILD_DIR/mode2/$name" "$BUILD_DIR/fixed/$name"; do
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
case "$ONLY_SUITE" in
    all)   VERIFY_BINS=(bench_wirehair bench_raptorq bench_fecal bench_siamese bench_ccat bench_swif bench_cheetah bench_leopard bench_isal) ;;
    mode1) VERIFY_BINS=(bench_wirehair bench_raptorq bench_fecal) ;;
    mode2) VERIFY_BINS=(bench_siamese bench_ccat bench_swif) ;;
    fixed) VERIFY_BINS=(bench_cheetah bench_leopard bench_isal) ;;
esac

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
    echo "=== --verify-only PASSED (${VERIFIED_COUNT}/${#VERIFY_BINS[@]} required competitors verified) ==="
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
    if [[ -x "$BUILD_DIR/tools/rust-1.93.0/bin/rustc" ]]; then
        echo "rustc=$("$BUILD_DIR/tools/rust-1.93.0/bin/rustc" --version)"
    else
        echo "rustc=$(rustc --version)"
    fi
    for d in wirehair raptorq fecal siamese CauchyCaterpillar swif-codec; do
        if [[ -d "$BUILD_DIR/deps/$d/.git" ]]; then
            echo "commit_${d}=$(git -C "$BUILD_DIR/deps/$d" rev-parse --short HEAD)"
        fi
    done
    echo "commit_cheetah=$(git -C /home/catid/cheetah rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "commit_leopard=$(git -C /home/catid/leopard rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$RESULTS_DIR/environment.txt"

# Step 5: Run full benchmark matrix SERIALLY (zero cross-benchmark contention!)
if [[ "$ONLY_SUITE" == "all" || "$ONLY_SUITE" == "mode1" ]]; then
    echo "=== Running Mode 1 (Block Fountain) Matrix ==="
    rm -f "$RESULTS_DIR/mode1_fountain.csv" "$RESULTS_DIR/mode1_montecarlo.csv"
    bin="$(require_bin bench_wirehair)"
    echo "  -> bench_wirehair (matrix + ${MC_TRIALS}-trial Monte Carlo)"
    "$bin" --out "$RESULTS_DIR/mode1_fountain.csv" \
           --mc-out "$RESULTS_DIR/mode1_montecarlo.csv" --mc-trials "$MC_TRIALS"
    bin="$(require_bin bench_raptorq)"
    echo "  -> bench_raptorq (matrix + ${MC_TRIALS}-trial Monte Carlo)"
    "$bin" --out "$RESULTS_DIR/mode1_fountain.csv" --append \
           --mc-out "$RESULTS_DIR/mode1_montecarlo.csv" --mc-append --mc-trials "$MC_TRIALS"
    bin="$(require_bin bench_fecal)"
    echo "  -> bench_fecal (matrix)"
    "$bin" --out "$RESULTS_DIR/mode1_fountain.csv" --append
    echo "=== Running Mode 1 Streaming-File Delivery Competitor Suite ==="
    rm -f "$RESULTS_DIR/competitor_streaming_file.csv"
    bin="$(require_bin bench_wirehair)"
    "$bin" --streaming-file-only --streaming-file-out "$RESULTS_DIR/competitor_streaming_file.csv"
    bin="$(require_bin bench_raptorq)"
    "$bin" --streaming-file-only --streaming-file-out "$RESULTS_DIR/competitor_streaming_file.csv" --streaming-file-append
fi

if [[ "$ONLY_SUITE" == "all" || "$ONLY_SUITE" == "mode2" ]]; then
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
fi

if [[ "$ONLY_SUITE" == "all" || "$ONLY_SUITE" == "fixed" ]]; then
    echo "=== Running Fixed-Rate MDS Ceiling ('Rateless Tax') Matrix ==="
    rm -f "$RESULTS_DIR/fixed_rate_mds.csv"
    first=1
    for b in bench_cheetah bench_leopard bench_isal; do
        bin="$(require_bin "$b")"
        echo "  -> $b"
        if [[ "$first" -eq 1 ]]; then
            "$bin" --out "$RESULTS_DIR/fixed_rate_mds.csv"
            first=0
        else
            "$bin" --out "$RESULTS_DIR/fixed_rate_mds.csv" --append
        fi
    done
fi

# Step 6: Generate SUMMARY.md (only for complete --only all runs so partial suites never mix stale CSVs)
if [[ "$ONLY_SUITE" == "all" && -f "$SCRIPT_DIR/summarize_results.py" ]]; then
    python3 -B "$SCRIPT_DIR/summarize_results.py" "$RESULTS_DIR" "$RESULTS_DIR/SUMMARY.md"
elif [[ "$ONLY_SUITE" != "all" ]]; then
    echo "=== Partial suite '--only $ONLY_SUITE' complete (skipping full 4-CSV SUMMARY.md generation) ==="
fi

echo "=== Competitor benchmarks complete! Results in $RESULTS_DIR ==="
