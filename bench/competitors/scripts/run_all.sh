#!/usr/bin/env bash
set -euo pipefail

# Reproducible end-to-end build, memcmp verification gate, and serial benchmark
# execution script for all serval competitor baselines.
#
# Usage:
#   ./run_all.sh [--verify-only] [--skip-build] [--only mode1|mode2|fixed|mc]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$COMP_DIR/../.." && pwd)"
BUILD_DIR="$REPO_ROOT/build-competitors"
RESULTS_DIR="$REPO_ROOT/results/competitors"

VERIFY_ONLY=0
SKIP_BUILD=0
ONLY_SUITE="all"
MC_TRIALS=10000

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify-only) VERIFY_ONLY=1; MC_TRIALS=100; shift ;;
        --skip-build)  SKIP_BUILD=1; shift ;;
        --only)        ONLY_SUITE="$2"; shift 2 ;;
        --mc-trials)   MC_TRIALS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

mkdir -p "$BUILD_DIR" "$RESULTS_DIR"

# Step 1: Fetch competitor deps into build-competitors/deps (gitignored)
"$SCRIPT_DIR/fetch_deps.sh" "$BUILD_DIR"

# Step 2: Configure & Build unified competitor targets in Release
if [[ "$SKIP_BUILD" -eq 0 ]]; then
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

# Step 3: Mandatory fast memcmp verification gate across EVERY built binary
echo "=== Running mandatory --verify-only memcmp gate ==="
for b in bench_wirehair bench_raptorq bench_fecal bench_siamese bench_ccat bench_swif bench_cheetah bench_leopard bench_isal; do
    if bin="$(find_bin "$b")"; then
        echo "  [verify] $b -> $bin"
        "$bin" --verify-only
    else
        echo "  [WARN] Binary $b not found!"
    fi
done

if [[ "$VERIFY_ONLY" -eq 1 ]]; then
    echo "=== --verify-only PASSED for all built competitors ==="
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
    if bin="$(find_bin bench_wirehair)"; then
        echo "  -> bench_wirehair (matrix + ${MC_TRIALS}-trial Monte Carlo)"
        "$bin" --out "$RESULTS_DIR/mode1_fountain.csv" \
               --mc-out "$RESULTS_DIR/mode1_montecarlo.csv" --mc-trials "$MC_TRIALS"
    fi
    if bin="$(find_bin bench_raptorq)"; then
        echo "  -> bench_raptorq (matrix + ${MC_TRIALS}-trial Monte Carlo)"
        "$bin" --out "$RESULTS_DIR/mode1_fountain.csv" --append \
               --mc-out "$RESULTS_DIR/mode1_montecarlo.csv" --mc-append --mc-trials "$MC_TRIALS"
    fi
    if bin="$(find_bin bench_fecal)"; then
        echo "  -> bench_fecal (matrix)"
        "$bin" --out "$RESULTS_DIR/mode1_fountain.csv" --append
    fi
    echo "=== Running Mode 1 Streaming-File Delivery Competitor Suite ==="
    rm -f "$RESULTS_DIR/competitor_streaming_file.csv"
    if bin="$(find_bin bench_wirehair)"; then
        "$bin" --streaming-file-only --streaming-file-out "$RESULTS_DIR/competitor_streaming_file.csv"
    fi
    if bin="$(find_bin bench_raptorq)"; then
        "$bin" --streaming-file-only --streaming-file-out "$RESULTS_DIR/competitor_streaming_file.csv" --streaming-file-append
    fi
fi

if [[ "$ONLY_SUITE" == "all" || "$ONLY_SUITE" == "mode2" ]]; then
    echo "=== Running Mode 2 (Causal Sliding-Window Streaming) Matrix ==="
    rm -f "$RESULTS_DIR/mode2_streaming.csv"
    first=1
    for b in bench_siamese bench_ccat bench_swif; do
        if bin="$(find_bin "$b")"; then
            echo "  -> $b"
            if [[ "$first" -eq 1 ]]; then
                "$bin" --out "$RESULTS_DIR/mode2_streaming.csv"
                first=0
            else
                "$bin" --out "$RESULTS_DIR/mode2_streaming.csv" --append
            fi
        fi
    done
    echo "=== Running Mode 2 Progressive ('CauchyCaterpillar Mode') Competitor Suite ==="
    rm -f "$RESULTS_DIR/competitor_progressive_m2.csv"
    if bin="$(find_bin bench_ccat)"; then
        "$bin" --progressive-only --progressive-out "$RESULTS_DIR/competitor_progressive_m2.csv"
    fi
    if bin="$(find_bin bench_siamese)"; then
        "$bin" --progressive-only --progressive-out "$RESULTS_DIR/competitor_progressive_m2.csv" --progressive-append
    fi
fi

if [[ "$ONLY_SUITE" == "all" || "$ONLY_SUITE" == "fixed" ]]; then
    echo "=== Running Fixed-Rate MDS Ceiling ('Rateless Tax') Matrix ==="
    rm -f "$RESULTS_DIR/fixed_rate_mds.csv"
    first=1
    for b in bench_cheetah bench_leopard bench_isal; do
        if bin="$(find_bin "$b")"; then
            echo "  -> $b"
            if [[ "$first" -eq 1 ]]; then
                "$bin" --out "$RESULTS_DIR/fixed_rate_mds.csv"
                first=0
            else
                "$bin" --out "$RESULTS_DIR/fixed_rate_mds.csv" --append
            fi
        fi
    done
fi

# Step 6: Generate SUMMARY.md
if [[ -f "$SCRIPT_DIR/summarize_results.py" ]]; then
    python3 "$SCRIPT_DIR/summarize_results.py" "$RESULTS_DIR" "$RESULTS_DIR/SUMMARY.md"
fi

echo "=== All competitor benchmarks complete! Results in $RESULTS_DIR ==="
