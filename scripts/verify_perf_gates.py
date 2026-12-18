#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Fail-closed Performance Non-Regression, ISA/ABI/Stack & Spec-Anchor Gate for Serval.

Mechanically enforces AGENTS.md Section 3 (Spec Fidelity, Performance Non-Regression & Release Gates):
  1. `--self-test`:
       Runs 29 deterministic in-memory positive & negative self-tests proving seeded
       instruction-count, paired-A/B throughput, M2-DEC stack-usage (> 2,048 B),
       .text/.rodata budget, 107-symbol SERVAL_1.0 ABI, strict `.gnu.version_d` section
       matching, banned 0x11B / block-fountain / exception / RTTI symbols, hot-path heap
       allocations, dead v2_stream kernel-dispatch slots, nullptr KernelTable bindings,
       missing documented-engine callers, deleted CSV rows, duplicate/malformed CSV headers,
       disallowed/unverified CSV row statuses, row-specific active/inactive zero parity,
       7.4a verification-latency direction, pinned historical portability L99 exemptions,
       normalized duplicate numeric losses, >5% CSV regressions, and <0.70x L99 loss cliffs
       all FAIL CLOSED.
  2. `--check-source [repo_root]`:
       Enforces AGENTS.md Repo Spec Anchor synchronization, 0 banned symbols / exceptions /
       RTTI, 0 hot-path heap allocations in SIMD leaves & v2 streaming engines, 0 nullptr
       slots across all 8 ISA 51-slot KernelTable initializers, 0 dead dispatch_* slots in
       v2_stream_kernels_dispatch.hpp, and >= 1 non-test production caller in src/ for
       every documented engine & fastpath.
  3. `--check-build <build_dir>` (and optional `--baseline-build <base_dir>`):
       - Invokes `tests/audit_isa.py --build-dir <build_dir> --hooks-off --require-shared --check-linked-elfs`
         and verifies `107/107` `SERVAL_1.0` exports.
       - Enforces `-fstack-usage <= 2,048 B` across `*m2_dec*.su` and `< 4,096 B` across `*uep_stream*.su`.
       - Enforces `.text` and `.rodata` section budgets on `libserval.so` (and 0-byte EP growth
         vs `--baseline-build` when `SERVAL_ENABLE_EXPERIMENTAL_V2=OFF`).
       - Enforces user-space instruction parity on EP v1 & v2 (`R4`, `M2-DEC`, `T32`):
         * Static ELF `objdump -d` disassembled instruction-count parity across EP v1/v2 TUs
           vs `--baseline-build` (`<= --max-insn-drift-pct`), AND
         * Dynamic `perf stat -e instructions:u -x,` parity when Linux PMU access is open
           (`perf_event_paranoid <= 2`, or required via `--require-pmu`).
       - Runs paired interleaved ABBA throughput comparison on `bench_serval_v2` (`r4`, `m2`, `t32`)
         when `--baseline-build` and `--run-ab` are supplied (`<= --ab-max-regression-pct`, 95% CI).
  4. `--results-dir <dir>` / `--baseline-dir <base> --candidate-dir <cand>`:
       Validates canonical `results/*.csv` schemas (unique headers, exact complete registered
       columns, exact per-row width), per-schema allowed active (`verified == 1`) vs historical
       inactive (`verified == 0`) statuses, row-specific active (`> 0`) vs inactive (`== 0.0`)
       metric parity, multi-loss `L99` non-collapse (`L99 >= 0.70 * L_ref` across all usable
       `L5`/`L10`/`L50` reference points, with single-point exemptions restricted strictly to
       the 16 pinned historical portability rows), ratchet-only row preservation (`0` deleted
       or de-verified rows), and finite `[0.0, 5.0]%` noise band vs baseline CSVs.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

FROZEN_MAX_NOISE_PCT = 5.0
FROZEN_LOSS_CLIFF_MIN_RATIO = 0.70
M2_DEC_MAX_STACK_BYTES_EXCLUSIVE = 2049  # Tightened R4-K08 bound: <= 2048 B (<= 2 KiB)
UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE = 4096  # Strictly < 4096 B (< 4 KiB) on uep_stream.cpp
EXPECTED_ABI_EXPORTS = 107
DEFAULT_TEXT_MAX_BYTES = 4_600_000
DEFAULT_RODATA_MAX_BYTES = 320_000
DEFAULT_MAX_INSN_DRIFT_PCT = 0.5
DEFAULT_AB_MAX_REGRESSION_PCT = 2.0

# Complete per-schema metric registries across ALL 15 canonical results/*.csv files (incl. serval_montecarlo.csv):
#   - CANONICAL_CSV_SPECS defines (fname, key_cols, req_cols, tput_cols) [higher-is-better]
#   - CANONICAL_CSV_LATENCY_COLS defines lower-is-better latency/cycle/workspace/RAM columns
#   - _expected_zero_metric_columns(fname, row, row_idx) defines the exact row-specific inactive/submode-off
#     metric cells that MUST equal +0.0 (while requiring > 0.0 on every other populated metric cell and ALWAYS
#     rejecting -0.0, < 0, NaN, Inf, and any 0 -> nonzero or nonzero -> 0 drift across throughput and latency).
#   - CANONICAL_CSV_META_COLS enumerates non-metric metadata/count columns so load_csv_rows mechanically verifies
#     100% exact schema equality (key_cols | meta_cols | tput_cols | lat_cols == CSV header) on every canonical CSV!
CANONICAL_CSV_LATENCY_COLS: Dict[str, Tuple[str, ...]] = {
    "serval_v2_benchmarks.csv": (
        "enc_p50_us",
        "dec_p50_us",
        "dec_p99_us",
        "dec_cyc_per_pkt",
        "combined_ns",
        "emit_p50_ns",
        "emit_p99_ns",
        "add_src_p50_ns",
        "add_rep_p50_ns",
        "dec_rep_p50_ns",
        "ws_bytes",
        "enc_ws",
        "dec_ws",
        "logical_ram_bytes",
        "ram_ratio",
    ),
    "serval_stream_m2_progressive.csv": (
        "reset_p50_us",
        "add_src_p50_us",
        "add_src_p99_us",
        "add_src_p999_us",
        "emit_rep_p50_us",
        "emit_rep_p99_us",
        "emit_rep_p999_us",
        "staggered_first_rec_p50_us",
        "staggered_first_rec_p99_us",
        "e1_first_rec_p50_us",
        "e1_first_rec_p99_us",
    ),
    "serval_stream_m2_bursts.csv": (
        "burst_rec_p50_us",
        "burst_rec_p99_us",
    ),
    "serval_mode2_vs_cauchy.csv": (
        "repair_emit_p50_us",
        "repair_emit_p99_us",
        "burst_rec_p50_us",
        "burst_rec_p99_us",
        "cauchy_rep_p50_us",
        "cauchy_rep_p99_us",
    ),
    "serval_stream_m1_recovery.csv": (
        "dec_p50_us",
        "dec_p99_us",
    ),
    "serval_stream_m1_repair_gen.csv": (
        "seq_single_us_per_sym",
        "seq_batch_us_per_sym",
        "rand_single_us_per_sym",
    ),
    "serval_stream_m1_setup.csv": (
        "reset_p50_us",
        "bulk_p50_us",
        "bulk_p99_us",
        "prog_add_p50_us",
        "prog_add_p99_us",
        "prog_add_p999_us",
        "prog_post_last_p50_us",
        "prog_post_last_p99_us",
        "prog_total_p50_us",
    ),
    "serval_ttfr.csv": (
        "stream_post_last_p50_us",
        "stream_post_last_p99_us",
        "stream_total_p50_us",
        "bulk_ttfr_p50_us",
        "bulk_ttfr_p99_us",
    ),
    "serval_diode.csv": (
        "setup_us",
        "rebase_us",
        "p50_us",
        "p99_us",
        "batch_p50_us",
        "batch_p95_us",
        "batch_p99_us",
        "batch_p999_us",
        "batch_max_us",
        "cold_first_batch_us",
    ),
    "serval_horizon.csv": (
        "decode_us_p50",
        "decode_us_p99",
    ),
    "serval_mode1_scaling.csv": (
        "setup_us_p50",
        "encode_us_p50",
        "encode_us_p99",
        "decode_us_p50",
        "decode_us_p99",
    ),
    "next_wave_highlights.csv": (
        "median_us",
        "p10_us",
        "p90_us",
        "virtual_bytes",
        "resident_bytes",
    ),
    "serval_montecarlo.csv": (
        "wall_ms",
    ),
}

# wave_d_r2_highlights.csv metric directions per feature:
#   - feature "7.4a" stores `verify_p50_us` in `primary_metric` (lower-is-better latency; R44-P0-1)
#   - features {"7.5a", "F3-Alt"} store throughput (GB/s) in `secondary_metric` (higher-is-better)
#   - all other features store higher-is-better throughput/speedup in `primary_metric` and
#     lower-is-better latency/overhead% in `secondary_metric`.
WAVE_D_KNOWN_FEATURES: FrozenSet[str] = frozenset({
    "F3-Alt",
    "F2-A",
    "F1-A1/A2/C",
    "7.4a",
    "7.5a",
    "4B.1/4B.2/4B.4",
    "R2-2A-Enc-Surgical",
})
WAVE_D_PRIMARY_LAT_FEATURES: FrozenSet[str] = frozenset({"7.4a"})
WAVE_D_SECONDARY_TPUT_FEATURES: FrozenSet[str] = frozenset({"7.5a", "F3-Alt"})

# Per-schema allowed `(active_statuses, inactive_statuses)` (R44-P1-2).
# Schemas without a `status` column map to `(frozenset({""}), frozenset())`.
CANONICAL_CSV_ALLOWED_STATUSES: Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]] = {
    "serval_v2_benchmarks.csv": (frozenset({""}), frozenset()),
    "serval_stream_m2_progressive.csv": (frozenset({""}), frozenset()),
    "serval_stream_m2_bursts.csv": (frozenset({"ok"}), frozenset()),
    "serval_mode2_vs_cauchy.csv": (frozenset({"ok"}), frozenset({"infeasible_window"})),
    "serval_stream_m1_recovery.csv": (frozenset({""}), frozenset()),
    "serval_stream_m1_repair_gen.csv": (frozenset({""}), frozenset()),
    "serval_stream_m1_setup.csv": (frozenset({""}), frozenset()),
    "serval_ttfr.csv": (frozenset({""}), frozenset()),
    "serval_diode.csv": (frozenset({"ok"}), frozenset()),
    "serval_horizon.csv": (frozenset({""}), frozenset()),
    "serval_mode1_scaling.csv": (frozenset({"ok"}), frozenset({"skipped_slow"})),
    "serval_scalar_portability.csv": (frozenset({""}), frozenset()),
    "next_wave_highlights.csv": (frozenset({"ok"}), frozenset({"unsupported_W"})),
    "wave_d_r2_highlights.csv": (frozenset({""}), frozenset()),
    "serval_montecarlo.csv": (frozenset({""}), frozenset()),
}

# Integer-valued key columns normalized before duplicate-key and loss-curve checks (R44-P2-3).
CANONICAL_CSV_INT_KEY_COLS: Dict[str, FrozenSet[str]] = {
    "serval_v2_benchmarks.csv": frozenset({"K", "W", "S", "loss", "reorder", "cadence", "burst"}),
    "serval_stream_m2_progressive.csv": frozenset({"W", "S"}),
    "serval_stream_m2_bursts.csv": frozenset({"W", "S", "burst_e"}),
    "serval_mode2_vs_cauchy.csv": frozenset({"threads", "W", "S", "loss_param"}),
    "serval_stream_m1_recovery.csv": frozenset({"K", "S", "e0", "max_coord"}),
    "serval_stream_m1_repair_gen.csv": frozenset({"K", "S"}),
    "serval_stream_m1_setup.csv": frozenset({"threads", "K", "S"}),
    "serval_ttfr.csv": frozenset({"K", "S"}),
    "serval_diode.csv": frozenset({"threads", "K", "S", "start_coord", "batch_or_e0"}),
    "serval_horizon.csv": frozenset({"K", "S", "e0", "max_packet_id"}),
    "serval_mode1_scaling.csv": frozenset({"threads", "K", "S", "horizon_start_id"}),
    "serval_scalar_portability.csv": frozenset({"threads", "K_or_W", "S"}),
    "next_wave_highlights.csv": frozenset({"threads", "K_or_W", "S"}),
    "wave_d_r2_highlights.csv": frozenset(),
    "serval_montecarlo.csv": frozenset({"K", "S", "threads"}),
}

# Exact 16 historical non-primary portability single-point L99 spot-check groups in serval_v2_benchmarks.csv
# (`(suite, isa, K, W, S, reorder, cadence, burst)`). Every other L99 group MUST provide >= 1 usable
# reference loss in {5, 10, 50} covering the exact same throughput metric(s) (R44-P2-2).
HISTORICAL_PORTABILITY_SINGLE_L99_GROUPS: FrozenSet[Tuple[str, ...]] = frozenset({
    ("p32", "avx2", "4096", "", "1408", "", "", ""),
    ("p32", "avx2_gfni", "4096", "", "1408", "", "", ""),
    ("p32", "avx512", "4096", "", "1408", "", "", ""),
    ("p32", "scalar", "4096", "", "1408", "", "", ""),
    ("pc", "avx128", "1024", "", "1408", "", "", ""),
    ("pc", "avx128", "4096", "", "1408", "", "", ""),
    ("pc", "avx2", "1024", "", "1408", "", "", ""),
    ("pc", "avx2", "4096", "", "1408", "", "", ""),
    ("pc", "avx2_gfni", "1024", "", "1408", "", "", ""),
    ("pc", "avx2_gfni", "4096", "", "1408", "", "", ""),
    ("pc", "avx512", "1024", "", "1408", "", "", ""),
    ("pc", "avx512", "4096", "", "1408", "", "", ""),
    ("pc", "scalar", "1024", "", "1408", "", "", ""),
    ("pc", "scalar", "4096", "", "1408", "", "", ""),
    ("pc", "ssse3", "1024", "", "1408", "", "", ""),
    ("pc", "ssse3", "4096", "", "1408", "", "", ""),
})

CANONICAL_CSV_META_COLS: Dict[str, Tuple[str, ...]] = {
    "serval_v2_benchmarks.csv": ("verified",),
    "serval_stream_m2_progressive.csv": ("staggered_e", "verified"),
    "serval_stream_m2_bursts.csv": ("status", "verified", "notes"),
    "serval_mode2_vs_cauchy.csv": (
        "status",
        "verified",
        "num_source_pkts",
        "num_repair_pkts",
        "recovered_pkts",
        "per_worker_source_pkts",
        "per_worker_repair_pkts",
        "per_worker_recovered_pkts",
        "notes",
    ),
    "serval_stream_m1_recovery.csv": ("tier", "regime", "verified"),
    "serval_stream_m1_repair_gen.csv": ("start_coord", "tier", "batch_count", "fresh_count", "verified"),
    "serval_stream_m1_setup.csv": ("file_bytes", "verified"),
    "serval_ttfr.csv": ("verified",),
    "serval_diode.csv": ("status", "tier", "regime", "verified", "timed_batches", "epoch_rebase_batches", "notes"),
    "serval_horizon.csv": ("tier", "regime", "verified"),
    "serval_mode1_scaling.csv": ("horizon_start_id", "status", "tier", "regime", "samples", "verified", "notes"),
    "serval_scalar_portability.csv": ("verified",),
    "next_wave_highlights.csv": ("status", "verified", "notes"),
    "wave_d_r2_highlights.csv": ("secondary_metric", "verified", "details_json"),
    "serval_montecarlo.csv": ("trials", "fail_at_K", "verified_trials"),
}

CANONICAL_CSV_SPECS: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        "serval_v2_benchmarks.csv",
        ("suite", "isa", "K", "W", "S", "loss", "reorder", "cadence", "burst"),
        ("suite", "isa", "S", "verified"),
        ("enc_gbs", "dec_gbs"),
    ),
    (
        "serval_stream_m2_progressive.csv",
        ("isa", "W", "S", "repair_rate_pct", "output_copy_mode"),
        ("isa", "W", "S", "repair_rate_pct", "add_src_gbps", "emit_rep_mpps", "emit_rep_gbps", "uniform_dec_gbps", "verified"),
        ("add_src_gbps", "emit_rep_mpps", "emit_rep_gbps", "uniform_dec_gbps", "staggered_dec_gbps"),
    ),
    (
        "serval_stream_m2_bursts.csv",
        ("isa", "W", "S", "repair_rate_pct", "burst_e", "output_copy_mode"),
        ("isa", "W", "S", "repair_rate_pct", "burst_e", "status", "decode_gbps", "verified"),
        ("decode_gbps",),
    ),
    (
        "serval_mode2_vs_cauchy.csv",
        ("isa", "threads", "W", "S", "repair_rate_pct", "loss_pattern", "loss_param", "placement", "output_copy_mode"),
        ("isa", "threads", "W", "S", "encode_mpps", "encode_gbps", "decode_gbps", "verified"),
        ("encode_mpps", "encode_gbps", "decode_gbps", "cauchy_enc_gbps", "enc_speedup_vs_cauchy", "rep_p99_speedup_vs_cauchy"),
    ),
    (
        "serval_stream_m1_recovery.csv",
        ("isa", "K", "S", "pattern", "e0", "max_coord"),
        ("isa", "K", "S", "pattern", "dec_gbps", "verified"),
        ("dec_gbps",),
    ),
    (
        "serval_stream_m1_repair_gen.csv",
        ("isa", "K", "S", "tier_label"),
        ("isa", "K", "S", "tier_label", "seq_single_gbps", "seq_batch_gbps", "verified"),
        ("seq_single_mpps", "seq_single_gbps", "seq_batch_mpps", "seq_batch_gbps", "rand_single_mpps", "rand_single_gbps"),
    ),
    (
        "serval_stream_m1_setup.csv",
        ("isa", "threads", "K", "S"),
        ("isa", "threads", "K", "S", "bulk_gbps", "prog_total_gbps", "verified"),
        ("bulk_gbps", "prog_total_gbps"),
    ),
    (
        "serval_ttfr.csv",
        ("isa", "K", "S"),
        ("isa", "K", "S", "speedup", "verified"),
        ("speedup",),
    ),
    (
        "serval_diode.csv",
        ("isa", "role", "threads", "scale_mode", "K", "S", "scenario", "start_coord", "batch_or_e0", "placement"),
        ("isa", "role", "threads", "K", "S", "steady_gbps", "sustained_gbps", "epoch_payload_gbps", "verified"),
        ("steady_gbps", "sustained_gbps", "epoch_payload_gbps"),
    ),
    (
        "serval_horizon.csv",
        ("isa", "kind", "K", "S", "loss_pct", "e0", "max_packet_id"),
        ("isa", "kind", "K", "S", "decode_gbps", "verified"),
        ("decode_gbps",),
    ),
    (
        "serval_mode1_scaling.csv",
        ("isa", "threads", "scale_mode", "K", "S", "loss_pct", "horizon_start_id"),
        ("isa", "threads", "K", "S", "loss_pct", "encode_gbps", "decode_gbps", "verified"),
        ("encode_gbps", "decode_gbps"),
    ),
    (
        "serval_scalar_portability.csv",
        ("suite", "isa", "threads", "K_or_W", "S", "param"),
        ("suite", "isa", "K_or_W", "S", "encode_gbps", "decode_gbps", "verified"),
        ("encode_gbps", "decode_gbps"),
    ),
    (
        "next_wave_highlights.csv",
        ("feature", "subpath", "codec", "isa", "threads", "placement", "K_or_W", "S", "param", "op"),
        ("feature", "subpath", "codec", "isa", "K_or_W", "S", "param", "op", "verified"),
        ("encode_gbps", "decode_gbps", "throughput_metric"),
    ),
    (
        "wave_d_r2_highlights.csv",
        ("feature", "label"),
        ("feature", "label", "primary_metric", "secondary_metric", "verified"),
        ("primary_metric",),
    ),
    (
        "serval_montecarlo.csv",
        ("isa", "K", "S", "loss_pct", "threads"),
        ("isa", "K", "S", "loss_pct", "trials", "fail_at_K", "verified_trials", "wall_ms", "threads"),
        (),
    ),
)

BANNED_V2_0X11B_RE = re.compile(r"\b0[xX]0*11[bB](?:[uUlL]+)?\b")
BANNED_FOUNTAIN_RE = re.compile(
    r"\b(?:mode1_fountain|fountain_block_encode|fountain_block_decode|lt_luby_degree_sample)\b"
)
BANNED_EXC_RTTI_RE = re.compile(r"\b(?:throw|try|catch|dynamic_cast|typeid)\b")

HOT_ALLOC_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "C heap allocation",
        re.compile(r"\b(?:malloc|calloc|realloc|aligned_alloc|posix_memalign|_aligned_malloc)\s*\("),
    ),
    ("C++ operator new", re.compile(r"\bnew\s+(?!\()([a-zA-Z_][a-zA-Z0-9_:<>*\s]*)\b")),
    (
        "STL dynamic container growth",
        re.compile(r"\.(?:resize|reserve|push_back|emplace_back|assign)\s*\("),
    ),
    ("std::make_unique / make_shared", re.compile(r"\bstd::make_(?:unique|shared)\b")),
)

EP_OBJECT_SUFFIXES: Tuple[str, ...] = (
    "src/internal/stream/stream_encoder.cpp.o",
    "src/internal/stream/stream_decoder.cpp.o",
    "src/internal/kernels/kernels_avx512_gfni.cpp.o",
    "src/internal/v2_stream/r4_stream.cpp.o",
    "src/internal/v2_stream/m2_dec.cpp.o",
    "src/internal/v2_stream/t32_stream.cpp.o",
    "src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp.o",
)


class GateFailure(RuntimeError):
    """Raised when any fail-closed verification check fails."""


# ---------------------------------------------------------------------------
# 1. C/C++ Comment, String & `#if 0` Stripping
# ---------------------------------------------------------------------------


def strip_comments_and_strings(src: str) -> str:
    """Replace C/C++ comments and string/char literals with spaces, preserving newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if src[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == quote:
                    break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def strip_if0_blocks(code: str) -> str:
    """Blank out `#if 0 ... #endif` blocks while keeping line numbers intact."""
    lines = code.splitlines(keepends=True)
    out: List[str] = []
    depth = 0
    if0_depth: Optional[int] = None
    if_re = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b(.*)$")
    elif_else_re = re.compile(r"^\s*#\s*(elif|else)\b")
    endif_re = re.compile(r"^\s*#\s*endif\b")
    for line in lines:
        m_if = if_re.match(line)
        if m_if:
            depth += 1
            if if0_depth is None and m_if.group(1) == "if" and m_if.group(2).strip() == "0":
                if0_depth = depth
        elif if0_depth is not None and depth == if0_depth and elif_else_re.match(line):
            # Conservative: `#if 0 ... #else` restores active code on `#else`
            if line.lstrip().startswith("#") and re.match(r"^\s*#\s*else\b", line):
                if0_depth = None
                out.append("\n" if line.endswith("\n") else "")
                continue
        elif endif_re.match(line):
            if if0_depth is not None and depth == if0_depth:
                if0_depth = None
                depth -= 1
                out.append("\n" if line.endswith("\n") else "")
                continue
            if depth > 0:
                depth -= 1
        if if0_depth is not None:
            out.append("\n" if line.endswith("\n") else "")
        else:
            out.append(line)
    return "".join(out)


def clean_cpp_source(raw: str) -> str:
    return strip_if0_blocks(strip_comments_and_strings(raw))


# ---------------------------------------------------------------------------
# 2. Source Spec-Anchor Audit (`--check-source`)
# ---------------------------------------------------------------------------


def check_source_tree(repo_root: Path) -> List[str]:
    """Verify AGENTS.md Spec Anchor, banned symbols, zero hot allocs, and kernel callers."""
    notes: List[str] = []
    agents_md = repo_root / "AGENTS.md"
    if not agents_md.is_file():
        raise GateFailure(f"Missing AGENTS.md at {agents_md}")
    agents_txt = agents_md.read_text(encoding="utf-8")
    required_anchor_tokens = (
        "### Repo Spec Anchor",
        "Core Invariants:",
        "Banned Regressions:",
        "Primary Floors:",
        "0x11D",
        "107",
        "SERVAL_1.0",
        "### Mandatory Anti-Regression Rules",
        "1. **Machine-Checked Spec Anchor:**",
        "2. **Fail-Closed Pre-Push Gates",
        "3. **No Zero-Payload Pivots",
        "4. **Separation of Powers",
        "5. **Hard Stop-and-Ask on Tradeoffs",
    )
    for tok in required_anchor_tokens:
        if tok not in agents_txt:
            raise GateFailure(f"AGENTS.md missing required Spec Anchor token: {tok!r}")
    notes.append("AGENTS.md Spec Anchor & 5 Mandatory Rules verified")

    inc_dir = repo_root / "include"
    src_dir = repo_root / "src"
    if not inc_dir.is_dir() or not src_dir.is_dir():
        raise GateFailure(f"Missing include/ or src/ under {repo_root}")

    cpp_files = sorted(
        p for p in list(inc_dir.rglob("*")) + list(src_dir.rglob("*"))
        if p.is_file() and p.suffix in (".h", ".hpp", ".c", ".cpp")
    )
    if not cpp_files:
        raise GateFailure("No C/C++ files found under include/ or src/")

    cleaned: Dict[Path, str] = {}
    for p in cpp_files:
        rel = p.relative_to(repo_root).as_posix()
        code = clean_cpp_source(p.read_text(encoding="utf-8"))
        cleaned[p] = code

        # 1. Zero block-fountain reintroductions anywhere in include/ or src/
        m_fountain = BANNED_FOUNTAIN_RE.search(code)
        if m_fountain:
            raise GateFailure(f"Banned block-fountain symbol {m_fountain.group(0)!r} in {rel}")

        # 2. Zero C++ exceptions or RTTI tokens anywhere in include/ or src/
        m_exc = BANNED_EXC_RTTI_RE.search(code)
        if m_exc:
            raise GateFailure(f"Banned exception/RTTI token {m_exc.group(0)!r} in {rel}")

        # 3. Zero 0x11B polynomial literals in v2 sources/headers or serval_c.h
        if rel.startswith("src/internal/v2_") or rel in ("src/serval_v2_c.cpp", "include/serval/serval_c.h"):
            m_11b = BANNED_V2_0X11B_RE.search(code)
            if m_11b:
                raise GateFailure(f"Banned 0x11B polynomial literal {m_11b.group(0)!r} in {rel}")

        # 4. Zero hot-path heap allocations in SIMD leaves and v2 streaming engines
        is_hot_leaf = (
            rel.startswith("src/internal/kernels/kernels_")
            or rel.startswith("src/internal/core/fwht_")
            or rel.startswith("src/internal/v2_stream/")
        )
        if is_hot_leaf and p.suffix == ".cpp":
            for label, pat in HOT_ALLOC_PATTERNS:
                m_alloc = pat.search(code)
                if m_alloc:
                    raise GateFailure(
                        f"Hot-path allocation ({label}: {m_alloc.group(0).strip()!r}) in {rel}"
                    )

    # 5. Verify all 51 KernelTable slots have 0 nullptr bindings across all 8 ISA TUs
    kh_path = repo_root / "src/internal/kernels/kernels.hpp"
    if not kh_path.is_file():
        raise GateFailure("Missing src/internal/kernels/kernels.hpp")
    kh_clean = cleaned[kh_path]
    kt_slots = [s for s in re.findall(r"\bX\s*\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)", kh_clean) if s != "slot"]
    if len(kt_slots) < 51:
        raise GateFailure(f"Expected >= 51 KernelTable slots in kernels.hpp, found {len(kt_slots)}")
    isa_kernel_tus = sorted((repo_root / "src/internal/kernels").glob("kernels_*.cpp"))
    isa_table_tus = [p for p in isa_kernel_tus if p.name != "kernels_dispatch.cpp"]
    if len(isa_table_tus) < 8:
        raise GateFailure(f"Expected 8 ISA kernel TUs, found {len(isa_table_tus)}")
    for p in isa_table_tus:
        rel = p.relative_to(repo_root).as_posix()
        code = cleaned[p]
        m_tbl = re.search(r"constexpr\s+KernelTable\s+[a-zA-Z0-9_]+\s*\{([^}]*)\}", code, re.DOTALL)
        if not m_tbl:
            raise GateFailure(f"Missing constexpr KernelTable initializer in {rel}")
        if re.search(r"\b(?:nullptr|NULL)\b", m_tbl.group(1)):
            raise GateFailure(f"Nullptr slot binding inside KernelTable initializer in {rel}")

    # 6. Verify 0 dead dispatch_* slots in v2_stream_kernels_dispatch.hpp
    v2_disp_hdr = repo_root / "src/internal/v2_stream/v2_stream_kernels_dispatch.hpp"
    if not v2_disp_hdr.is_file():
        raise GateFailure("Missing src/internal/v2_stream/v2_stream_kernels_dispatch.hpp")
    dispatch_fns = re.findall(
        r"\bstatic\s+inline\s+void\s+(dispatch_[a-zA-Z0-9_]+)\s*\(",
        cleaned[v2_disp_hdr],
    )
    if not dispatch_fns:
        raise GateFailure("No dispatch_* functions parsed in v2_stream_kernels_dispatch.hpp")
    non_disp_srcs = [
        code for p, code in cleaned.items()
        if p.is_relative_to(src_dir)
        and p.suffix == ".cpp"
        and p.name != "v2_stream_dispatch.cpp"
    ]
    for fn in dispatch_fns:
        call_re = re.compile(r"\b" + re.escape(fn) + r"\s*\(")
        if not any(call_re.search(c) for c in non_disp_srcs):
            raise GateFailure(f"Dead v2_stream kernel dispatch slot with 0 production callers: {fn}")

    # 7. Verify >= 1 non-test production caller in src/ for every documented engine & fastpath
    all_src_cpp = "\n".join(
        code for p, code in cleaned.items() if p.is_relative_to(src_dir) and p.suffix == ".cpp"
    )
    required_callers: Tuple[Tuple[str, re.Pattern[str]], ...] = (
        ("v1 StreamEncoder", re.compile(r"\bStreamEncoder\b")),
        ("v1 StreamDecoder", re.compile(r"\bStreamDecoder\b")),
        ("v2 M2-DEC create", re.compile(r"\bm2_decoder_create\s*\(")),
        ("v2 M2-DEC add_repair", re.compile(r"\bm2_decoder_add_repair\s*\(")),
        ("v2 R4/stream encoder_emit_repair", re.compile(r"\bencoder_emit_repair\s*\(")),
        ("v2 T32 t32_encoder_emit_repair", re.compile(r"\bt32_encoder_emit_repair\s*\(")),
        ("v2 UEP uep_encoder_emit_repair", re.compile(r"\buep_encoder_emit_repair\s*\(")),
        ("v2 UEP uep_decoder_add_repair", re.compile(r"\buep_decoder_add_repair\s*\(")),
        ("v2 T64 t64_encoder_emit_repair", re.compile(r"\bt64_encoder_emit_repair\s*\(")),
        ("v2 planar SIMD packet_mul_add_gf32", re.compile(r"\bpacket_mul_add_gf32\s*\(")),
        ("v2 R4 moments r4_row_moments", re.compile(r"\br4_row_moments\s*\(")),
        ("v1 GF32 row SIMD fastpath", re.compile(r"(?:\.|->)mac4_rows_gf32\b")),
    )
    for label, pat in required_callers:
        if not pat.search(all_src_cpp):
            raise GateFailure(f"Documented engine/fastpath has 0 production callers in src/: {label}")

    notes.append(
        f"Source clean ({len(cpp_files)} files, {len(isa_table_tus)} ISA tables x {len(kt_slots)} slots, "
        f"{len(dispatch_fns)}/19+ v2 dispatch slots live)"
    )
    return notes


# ---------------------------------------------------------------------------
# 3. Stack Usage, ELF Sections, Instruction Parity & Paired A/B (`--check-build`)
# ---------------------------------------------------------------------------


def parse_su_lines(su_text: str, source_label: str = "<su>") -> List[Tuple[str, int, str]]:
    """Parse GCC/Clang `-fstack-usage` `.su` output into `(func_loc, frame_bytes, qualifier)`."""
    entries: List[Tuple[str, int, str]] = []
    for lineno, raw in enumerate(su_text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise GateFailure(f"Malformed .su entry at {source_label}:{lineno}: {raw!r}")
        func_loc = parts[0]
        try:
            frame_bytes = int(parts[1].strip())
        except ValueError as exc:
            raise GateFailure(f"Invalid stack byte count at {source_label}:{lineno}: {parts[1]!r}") from exc
        qual = parts[2].strip()
        entries.append((func_loc, frame_bytes, qual))
    return entries


def check_m2_dec_stack_usage(
    su_files: Sequence[Path],
    max_bytes_exclusive: int = M2_DEC_MAX_STACK_BYTES_EXCLUSIVE,
    label: str = "M2-DEC",
) -> Tuple[int, str]:
    """Fail closed if no `.su` file exists or any function has stack >= max_bytes_exclusive."""
    if not su_files:
        raise GateFailure(
            f"No {label} .su stack-usage file found in build directory (compile with -fstack-usage)"
        )
    worst_bytes = -1
    worst_fn = ""
    total_fns = 0
    for su in su_files:
        entries = parse_su_lines(su.read_text(encoding="utf-8", errors="replace"), str(su))
        for fn, b, qual in entries:
            total_fns += 1
            if "unbounded" in qual:
                raise GateFailure(f"Unbounded dynamic stack allocation in {label}: {fn} ({b} B, {qual})")
            if b >= max_bytes_exclusive:
                raise GateFailure(
                    f"{label} stack frame {b} B >= {max_bytes_exclusive} B limit (<= {max_bytes_exclusive - 1} B) in {fn}"
                )
            if b > worst_bytes:
                worst_bytes = b
                worst_fn = fn
    if total_fns == 0:
        raise GateFailure(f"{label} .su file(s) contained 0 parsed functions")
    return worst_bytes, worst_fn


def parse_elf_sections_size_a(size_output: str) -> Dict[str, int]:
    """Parse `size -A` output into `{section_name: size_bytes}`."""
    secs: Dict[str, int] = {}
    for raw in size_output.splitlines():
        parts = raw.split()
        if len(parts) >= 2 and parts[0].startswith("."):
            try:
                secs[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return secs


def check_section_budgets(
    secs: Dict[str, int],
    max_text: int = DEFAULT_TEXT_MAX_BYTES,
    max_rodata: int = DEFAULT_RODATA_MAX_BYTES,
    baseline_secs: Optional[Dict[str, int]] = None,
    experimental_v2_on: bool = False,
    max_ep_growth_bytes: int = 0,
) -> str:
    if ".text" not in secs or ".rodata" not in secs:
        raise GateFailure(f"ELF section map missing .text or .rodata: {secs}")
    text_b = secs[".text"]
    ro_b = secs[".rodata"]
    if text_b > max_text:
        raise GateFailure(f"libserval.so .text {text_b} B exceeds budget {max_text} B")
    if ro_b > max_rodata:
        raise GateFailure(f"libserval.so .rodata {ro_b} B exceeds budget {max_rodata} B")
    if baseline_secs is not None and not experimental_v2_on:
        b_text = baseline_secs.get(".text", text_b)
        b_ro = baseline_secs.get(".rodata", ro_b)
        if text_b - b_text > max_ep_growth_bytes:
            raise GateFailure(
                f"EP-only build .text grew by +{text_b - b_text} B vs baseline ({b_text} -> {text_b} B) "
                f"exceeding +{max_ep_growth_bytes} B limit"
            )
        if ro_b - b_ro > max_ep_growth_bytes:
            raise GateFailure(
                f"EP-only build .rodata grew by +{ro_b - b_ro} B vs baseline ({b_ro} -> {ro_b} B) "
                f"exceeding +{max_ep_growth_bytes} B limit"
            )
    return f".text={text_b} B (<= {max_text}), .rodata={ro_b} B (<= {max_rodata})"


def parse_audit_isa_abi_count(audit_stdout: str, expected_exports: int = EXPECTED_ABI_EXPORTS) -> int:
    m = re.search(r"libserval\.so=(\d+)/(\d+)\s+exports", audit_stdout)
    if not m:
        raise GateFailure(f"audit_isa.py output missing libserval.so=N/M exports token: {audit_stdout!r}")
    got, exp = int(m.group(1)), int(m.group(2))
    if got != expected_exports or exp != expected_exports:
        raise GateFailure(
            f"ABI export count mismatch: got {got}/{exp}, required {expected_exports}/{expected_exports}"
        )
    return got


def parse_perf_stat_instructions_csv(perf_stderr: str) -> int:
    """Parse `perf stat -e instructions:u -x,` CSV stderr and return retired user-space instructions."""
    for raw in perf_stderr.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split(",")
        if len(cols) >= 3 and "instructions" in cols[2]:
            val_s = cols[0].strip()
            if val_s in ("<not supported>", "<not counted>", ""):
                raise GateFailure(f"perf stat did not count instructions:u: {raw!r}")
            try:
                return int(float(val_s))
            except ValueError as exc:
                raise GateFailure(f"Unparseable perf stat count in {raw!r}") from exc
    raise GateFailure(f"No instructions event found in perf stat output: {perf_stderr!r}")


def compare_instruction_counts(
    base_insns: Dict[str, int],
    cand_insns: Dict[str, int],
    max_drift_pct: float = DEFAULT_MAX_INSN_DRIFT_PCT,
) -> List[str]:
    notes: List[str] = []
    for key, b_val in sorted(base_insns.items()):
        if key not in cand_insns:
            raise GateFailure(f"Candidate missing instruction-parity target {key!r}")
        c_val = cand_insns[key]
        if b_val <= 0:
            raise GateFailure(f"Invalid baseline instruction count {b_val} for {key!r}")
        drift_pct = 100.0 * (c_val - b_val) / float(b_val)
        if drift_pct > max_drift_pct:
            raise GateFailure(
                f"Instruction count regression on {key}: baseline={b_val}, candidate={c_val} "
                f"(+{drift_pct:.3f}% > +{max_drift_pct:.3f}% max)"
            )
        notes.append(f"{key}: {b_val} -> {c_val} ({drift_pct:+.3f}%)")
    return notes


def count_objdump_instructions(obj_path: Path) -> int:
    proc = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    insn_re = re.compile(r"^\s*[0-9a-fA-F]+:\s+\S")
    return sum(1 for line in proc.stdout.splitlines() if insn_re.match(line))


def collect_ep_object_insns(build_dir: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    base = build_dir / "CMakeFiles/cheetah_rateless.dir"
    for suffix in EP_OBJECT_SUFFIXES:
        obj = base / suffix
        if not obj.is_file():
            raise GateFailure(f"Missing EP object file {obj}")
        out[Path(suffix).name] = count_objdump_instructions(obj)
    return out


def evaluate_paired_ab_samples(
    label: str,
    base_gbs: Sequence[float],
    cand_gbs: Sequence[float],
    max_regression_pct: float = DEFAULT_AB_MAX_REGRESSION_PCT,
) -> str:
    """Evaluate paired ABBA throughput samples (`cand / base`) with 95% CI and median gate."""
    if len(base_gbs) != len(cand_gbs) or len(base_gbs) < 3:
        raise GateFailure(f"Paired A/B {label} requires >= 3 matched pairs, got {len(base_gbs)}")
    log_ratios: List[float] = []
    for b, c in zip(base_gbs, cand_gbs):
        if b <= 0.0 or c <= 0.0:
            raise GateFailure(f"Non-positive throughput sample in {label}: base={b}, cand={c}")
        log_ratios.append(math.log(c / b))
    n = len(log_ratios)
    mean_lr = statistics.mean(log_ratios)
    sd_lr = statistics.stdev(log_ratios) if n > 1 else 0.0
    half_ci = 1.96 * sd_lr / math.sqrt(n)
    med_b = statistics.median(base_gbs)
    med_c = statistics.median(cand_gbs)
    delta_med_pct = 100.0 * (med_c - med_b) / med_b
    lcb_pct = 100.0 * (math.exp(mean_lr - half_ci) - 1.0)
    ucb_pct = 100.0 * (math.exp(mean_lr + half_ci) - 1.0)
    if delta_med_pct < -max_regression_pct:
        raise GateFailure(
            f"Paired A/B median regression on {label}: base={med_b:.4f} GB/s, cand={med_c:.4f} GB/s "
            f"({delta_med_pct:+.2f}% < -{max_regression_pct:.2f}%, 95% CI [{lcb_pct:+.2f}%, {ucb_pct:+.2f}%])"
        )
    return (
        f"{label}: base_med={med_b:.4f} GB/s, cand_med={med_c:.4f} GB/s "
        f"(delta={delta_med_pct:+.2f}%, 95% CI [{lcb_pct:+.2f}%, {ucb_pct:+.2f}%])"
    )


def parse_bench_v2_gbs(stdout_txt: str) -> float:
    """Extract verified GB/s from bench_serval_v2 key=value or CSV stdout."""
    for raw in stdout_txt.splitlines():
        line = raw.strip()
        if not line or line.startswith("["):
            continue
        if "verified=" in line:
            kv = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
            if kv.get("verified") != "1":
                raise GateFailure(f"bench_serval_v2 unverified output: {line}")
            for gbs_key in ("dec_gbs", "enc_gbs"):
                if gbs_key in kv and float(kv[gbs_key]) > 0.0:
                    return float(kv[gbs_key])
            s_bytes = float(kv.get("S", "1408"))
            for ns_key in ("combined_ns", "dec_rep_p50_ns", "dec_p50_ns", "emit_p50_ns"):
                if ns_key in kv and float(kv[ns_key]) > 0.0:
                    return s_bytes / float(kv[ns_key])
    raise GateFailure(f"Could not parse verified throughput row from bench_serval_v2 output: {stdout_txt!r}")


def detect_experimental_v2_flag(build_dir: Path) -> bool:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return False
    txt = cache.read_text(encoding="utf-8", errors="replace")
    return bool(re.search(r"^SERVAL_ENABLE_EXPERIMENTAL_V2:BOOL=(?:ON|TRUE|1)\s*$", txt, re.MULTILINE))


def pmu_instructions_available() -> bool:
    if shutil.which("perf") is None:
        return False
    paranoid = Path("/proc/sys/kernel/perf_event_paranoid")
    if paranoid.is_file():
        try:
            if int(paranoid.read_text().strip()) > 2:
                return False
        except ValueError:
            return False
    proc = subprocess.run(
        ["perf", "stat", "-e", "instructions:u", "-x,", "true"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def check_build_dir(
    repo_root: Path,
    build_dir: Path,
    baseline_build: Optional[Path] = None,
    require_pmu: bool = False,
    run_ab: bool = False,
    ab_rounds: int = 5,
    ab_cpu: int = 58,
    max_insn_drift_pct: float = DEFAULT_MAX_INSN_DRIFT_PCT,
    ab_max_regression_pct: float = DEFAULT_AB_MAX_REGRESSION_PCT,
) -> List[str]:
    notes: List[str] = []
    if not build_dir.is_dir():
        raise GateFailure(f"Build directory does not exist: {build_dir}")

    # 1. Invoke tests/audit_isa.py --hooks-off --require-shared --check-linked-elfs
    audit_py = repo_root / "tests/audit_isa.py"
    if not audit_py.is_file():
        raise GateFailure(f"Missing {audit_py}")
    proc_isa = subprocess.run(
        [
            sys.executable,
            "-B",
            str(audit_py),
            "--build-dir",
            str(build_dir),
            "--hooks-off",
            "--require-shared",
            "--check-linked-elfs",
        ],
        capture_output=True,
        text=True,
    )
    if proc_isa.returncode != 0:
        raise GateFailure(
            f"audit_isa.py failed (rc={proc_isa.returncode}):\n{proc_isa.stdout}\n{proc_isa.stderr}"
        )
    exports_n = parse_audit_isa_abi_count(proc_isa.stdout, EXPECTED_ABI_EXPORTS)
    notes.append(f"audit_isa.py clean ({exports_n}/{EXPECTED_ABI_EXPORTS} SERVAL_1.0 exports)")

    # 2. Enforce M2-DEC stack frame <= 2048 B and UEP stack frame < 4096 B (R4-K08, B15)
    su_files = sorted(build_dir.rglob("*m2_dec*.su"))
    worst_stack, _worst_fn = check_m2_dec_stack_usage(su_files, M2_DEC_MAX_STACK_BYTES_EXCLUSIVE)
    notes.append(f"M2-DEC stack frame max={worst_stack} B < {M2_DEC_MAX_STACK_BYTES_EXCLUSIVE} B (<= 2048 B)")

    uep_su_files = sorted(build_dir.rglob("*uep_stream*.su"))
    worst_uep_stack, _worst_uep_fn = check_m2_dec_stack_usage(
        uep_su_files, UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE, label="UEP-STREAM"
    )
    notes.append(
        f"UEP-STREAM stack frame max={worst_uep_stack} B < {UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE} B"
    )

    # 3. Enforce .text / .rodata budgets on libserval.so
    so_candidates = sorted(p for p in build_dir.glob("libserval.so*") if not p.is_symlink() and p.is_file())
    if not so_candidates:
        raise GateFailure(f"No real libserval.so* binary found in {build_dir}")
    proc_sz = subprocess.run(["size", "-A", str(so_candidates[0])], capture_output=True, text=True, check=True)
    cand_secs = parse_elf_sections_size_a(proc_sz.stdout)
    base_secs: Optional[Dict[str, int]] = None
    if baseline_build is not None:
        base_so = sorted(p for p in baseline_build.glob("libserval.so*") if not p.is_symlink() and p.is_file())
        if not base_so:
            raise GateFailure(f"No real libserval.so* binary found in baseline {baseline_build}")
        proc_bsz = subprocess.run(["size", "-A", str(base_so[0])], capture_output=True, text=True, check=True)
        base_secs = parse_elf_sections_size_a(proc_bsz.stdout)
    exp_v2_on = detect_experimental_v2_flag(build_dir)
    sec_note = check_section_budgets(
        cand_secs,
        baseline_secs=base_secs,
        experimental_v2_on=exp_v2_on,
        max_ep_growth_bytes=0,
    )
    notes.append(f"ELF sections clean ({sec_note}, EXPERIMENTAL_V2={'ON' if exp_v2_on else 'OFF'})")

    # 4. Static & PMU user-space instruction parity vs baseline_build
    has_pmu = pmu_instructions_available()
    if require_pmu and not has_pmu:
        raise GateFailure("Hardware PMU instructions:u unavailable (perf_event_paranoid > 2) with --require-pmu")

    if baseline_build is not None:
        base_obj_insns = collect_ep_object_insns(baseline_build)
        cand_obj_insns = collect_ep_object_insns(build_dir)
        allowed_static_drift = max_insn_drift_pct if exp_v2_on else 0.0
        insn_notes = compare_instruction_counts(base_obj_insns, cand_obj_insns, allowed_static_drift)
        notes.append(f"Static EP object instruction parity PASS ({len(insn_notes)} TUs)")

        if has_pmu:
            base_bin = baseline_build / "bench_serval_v2"
            cand_bin = build_dir / "bench_serval_v2"
            if not base_bin.is_file() or not cand_bin.is_file():
                raise GateFailure("Missing bench_serval_v2 in baseline or candidate build for PMU parity")
            workloads = {
                "v2_r4": ["--suite", "r4", "--w", "1024", "--s", "1408", "--loss", "10", "--cadence", "4", "--warmup", "0", "--reps", "3"],
                "v2_m2": ["--suite", "m2", "--w", "128", "--s", "1408", "--loss", "10", "--reorder", "0", "--warmup", "0", "--reps", "3"],
                "v2_t32": ["--suite", "t32", "--w", "64", "--s", "64", "--burst", "2", "--warmup", "0", "--reps", "3"],
            }
            pmu_base: Dict[str, int] = {}
            pmu_cand: Dict[str, int] = {}
            for wname, wargs in workloads.items():
                pb = subprocess.run(
                    ["perf", "stat", "-e", "instructions:u", "-x,", str(base_bin), *wargs],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                pc = subprocess.run(
                    ["perf", "stat", "-e", "instructions:u", "-x,", str(cand_bin), *wargs],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                pmu_base[wname] = parse_perf_stat_instructions_csv(pb.stderr)
                pmu_cand[wname] = parse_perf_stat_instructions_csv(pc.stderr)
            compare_instruction_counts(pmu_base, pmu_cand, max_insn_drift_pct)
            notes.append("Dynamic PMU instructions:u parity PASS (v2_r4, v2_m2, v2_t32)")

        if run_ab:
            base_bin = baseline_build / "bench_serval_v2"
            cand_bin = build_dir / "bench_serval_v2"
            if not base_bin.is_file() or not cand_bin.is_file():
                raise GateFailure("Missing bench_serval_v2 for --run-ab paired shootout")
            ab_workloads = (
                ("v2_r4_W1024_S1408", ["--suite", "r4", "--w", "1024", "--s", "1408", "--loss", "10", "--cadence", "4", "--warmup", "2", "--reps", "15"]),
                ("v2_m2_W128_S1408", ["--suite", "m2", "--w", "128", "--s", "1408", "--loss", "10", "--reorder", "0", "--warmup", "3", "--reps", "35"]),
                ("v2_t32_W64_S64", ["--suite", "t32", "--w", "64", "--s", "64", "--burst", "2", "--warmup", "3", "--reps", "35"]),
            )
            for wname, wargs in ab_workloads:
                b_samples: List[float] = []
                c_samples: List[float] = []
                for r in range(ab_rounds):
                    order = ((base_bin, b_samples), (cand_bin, c_samples)) if (r % 2 == 0) else ((cand_bin, c_samples), (base_bin, b_samples))
                    for exe, bucket in order:
                        cmd_prefix = ["taskset", "-c", str(ab_cpu)] if (ab_cpu >= 0 and shutil.which("taskset")) else []
                        proc = subprocess.run([*cmd_prefix, str(exe), *wargs], capture_output=True, text=True, check=True)
                        bucket.append(parse_bench_v2_gbs(proc.stdout))
                notes.append(evaluate_paired_ab_samples(wname, b_samples, c_samples, ab_max_regression_pct))

    return notes


# ---------------------------------------------------------------------------
# 4. CSV Schema, Verification, Loss-Cliff & Non-Regression (`--results-dir`)
# ---------------------------------------------------------------------------


def _known_schema_columns(
    fname: str,
    key_cols: Tuple[str, ...],
    tput_cols: Tuple[str, ...],
) -> FrozenSet[str]:
    lat_cols_base = CANONICAL_CSV_LATENCY_COLS.get(fname, ())
    meta_cols = CANONICAL_CSV_META_COLS.get(fname, ())
    return frozenset(key_cols) | frozenset(meta_cols) | frozenset(tput_cols) | frozenset(lat_cols_base)


def load_csv_rows(
    csv_path: Path,
    required_cols: Sequence[str],
    expected_schema_cols: Optional[FrozenSet[str]] = None,
) -> List[Dict[str, str]]:
    """Parse canonical CSV strictly via `csv.reader`, rejecting duplicate/blank headers,
    unregistered or missing registered schema columns, and any row width mismatch (R44-P1-1)."""
    if not csv_path.is_file():
        raise GateFailure(f"Missing canonical benchmark CSV: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        raw_reader = csv.reader(fh)
        try:
            raw_header = next(raw_reader)
        except StopIteration as exc:
            raise GateFailure(f"Empty CSV header in {csv_path}") from exc
        if not raw_header:
            raise GateFailure(f"Empty CSV header in {csv_path}")

        header: List[str] = []
        seen_hdr: Set[str] = set()
        dup_hdr: List[str] = []
        for col_i, raw_h in enumerate(raw_header, 1):
            h = raw_h.strip()
            if not h:
                raise GateFailure(f"Blank CSV header column #{col_i} in {csv_path.name}")
            if h in seen_hdr:
                dup_hdr.append(h)
            else:
                seen_hdr.add(h)
            header.append(h)
        if dup_hdr:
            raise GateFailure(f"Duplicate CSV header column(s) in {csv_path.name}: {dup_hdr}")

        hdr_set = frozenset(header)
        if expected_schema_cols is not None:
            unregistered = sorted(hdr_set - expected_schema_cols)
            if unregistered:
                raise GateFailure(f"Unregistered columns in {csv_path.name} escaping gate registry: {unregistered}")
        missing_req = [c for c in required_cols if c not in hdr_set]
        if missing_req:
            raise GateFailure(f"CSV {csv_path.name} missing required columns: {missing_req}")
        if expected_schema_cols is not None:
            missing_reg = sorted(expected_schema_cols - hdr_set)
            if missing_reg:
                raise GateFailure(f"CSV {csv_path.name} missing registered schema columns: {missing_reg}")

        ncols = len(header)
        rows: List[Dict[str, str]] = []
        for lineno, raw_row in enumerate(raw_reader, 2):
            if len(raw_row) != ncols:
                raise GateFailure(
                    f"Row width mismatch in {csv_path.name} line {lineno}: "
                    f"got {len(raw_row)} columns, expected {ncols}"
                )
            rows.append({header[i]: raw_row[i] for i in range(ncols)})
    if not rows:
        raise GateFailure(f"CSV {csv_path.name} contains 0 data rows")
    return rows


def _canonicalize_key_token(fname: str, col: str, raw_val: str, row_idx: int) -> str:
    val = (raw_val or "").strip()
    if not val:
        return ""
    if col in CANONICAL_CSV_INT_KEY_COLS.get(fname, frozenset()):
        if not re.match(r"^[+]?\d+$", val):
            raise GateFailure(f"Non-integer key token {col}={raw_val!r} at {fname} row {row_idx}")
        return str(int(val, 10))
    return val


def _canonical_row_key(
    fname: str,
    key_cols: Sequence[str],
    row: Dict[str, str],
    row_idx: int,
) -> Tuple[str, ...]:
    return tuple(_canonicalize_key_token(fname, col, row.get(col, ""), row_idx) for col in key_cols)


def _validate_row_status_and_verified(
    fname: str,
    row: Dict[str, str],
    row_idx: int,
) -> Tuple[str, bool]:
    """Enforce per-schema allowed active/inactive statuses and verified==1/0 parity (R44-P1-2)."""
    if fname not in CANONICAL_CSV_ALLOWED_STATUSES:
        raise GateFailure(f"Missing allowed-status registry for {fname}")
    active_st, inactive_st = CANONICAL_CSV_ALLOWED_STATUSES[fname]
    has_status_col = "status" in row
    st = (row.get("status") or "").strip() if has_status_col else ""
    if st not in active_st and st not in inactive_st:
        raise GateFailure(
            f"Disallowed status={st!r} at {fname} row {row_idx} "
            f"(allowed active={sorted(active_st)}, inactive={sorted(inactive_st)})"
        )
    is_active = st in active_st
    if "verified" in row:
        ver = (row.get("verified") or "").strip()
        if is_active and ver != "1":
            raise GateFailure(f"{fname} row {row_idx} (status={st or 'ok'!r}) has verified={ver!r} != '1'")
        if (not is_active) and ver != "0":
            raise GateFailure(f"{fname} inactive row {row_idx} (status={st!r}) has verified={ver!r} != '0'")
    if fname == "serval_montecarlo.csv":
        try:
            trials_v = int((row.get("trials") or "0").strip())
            fail_v = int((row.get("fail_at_K") or "-1").strip())
            ver_v = int((row.get("verified_trials") or "0").strip())
        except ValueError as exc:
            raise GateFailure(f"Non-integer verification counter in {fname} row {row_idx}") from exc
        if trials_v <= 0 or fail_v != 0 or ver_v != trials_v:
            raise GateFailure(
                f"serval_montecarlo.csv row {row_idx} failed verification: "
                f"trials={trials_v}, fail_at_K={fail_v}, verified_trials={ver_v}"
            )
    return st, is_active


def _row_metric_columns(
    fname: str,
    row: Dict[str, str],
    tput_cols: Tuple[str, ...],
    lat_cols: Tuple[str, ...],
    row_idx: int = 0,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    if fname == "wave_d_r2_highlights.csv":
        feat = (row.get("feature") or "").strip()
        if feat not in WAVE_D_KNOWN_FEATURES:
            raise GateFailure(f"Unregistered feature={feat!r} in {fname} row {row_idx}")
        p_tput: Tuple[str, ...] = () if feat in WAVE_D_PRIMARY_LAT_FEATURES else ("primary_metric",)
        p_lat: Tuple[str, ...] = ("primary_metric",) if feat in WAVE_D_PRIMARY_LAT_FEATURES else ()
        s_tput: Tuple[str, ...] = ("secondary_metric",) if feat in WAVE_D_SECONDARY_TPUT_FEATURES else ()
        s_lat: Tuple[str, ...] = () if feat in WAVE_D_SECONDARY_TPUT_FEATURES else ("secondary_metric",)
        return p_tput + s_tput, p_lat + s_lat
    return tput_cols, lat_cols


def _expected_zero_metric_columns(
    fname: str,
    row: Dict[str, str],
    row_idx: int,
) -> FrozenSet[str]:
    """Exact deterministic row-specific inactive/submode-off zero-metric bijection (R44-P2-1).

    Every metric column in the returned set MUST equal +0.0 on this row; every other populated
    metric column on this row MUST be strictly positive (> 0.0).
    """
    st = (row.get("status") or "").strip()
    if fname == "serval_mode2_vs_cauchy.csv":
        if st == "infeasible_window":
            return frozenset({
                "encode_mpps",
                "encode_gbps",
                "decode_gbps",
                "cauchy_enc_gbps",
                "enc_speedup_vs_cauchy",
                "rep_p99_speedup_vs_cauchy",
                "repair_emit_p50_us",
                "repair_emit_p99_us",
                "burst_rec_p50_us",
                "burst_rec_p99_us",
                "cauchy_rep_p50_us",
                "cauchy_rep_p99_us",
            })
        threads = int(_canonicalize_key_token(fname, "threads", row.get("threads", ""), row_idx) or "0")
        if threads > 1:
            return frozenset({
                "cauchy_enc_gbps",
                "enc_speedup_vs_cauchy",
                "rep_p99_speedup_vs_cauchy",
                "repair_emit_p50_us",
                "repair_emit_p99_us",
                "burst_rec_p50_us",
                "burst_rec_p99_us",
                "cauchy_rep_p50_us",
                "cauchy_rep_p99_us",
            })
        lp = (row.get("loss_pattern") or "").strip()
        if lp == "uniform":
            return frozenset({"burst_rec_p50_us", "burst_rec_p99_us"})
        if lp == "burst":
            return frozenset({
                "cauchy_enc_gbps",
                "enc_speedup_vs_cauchy",
                "rep_p99_speedup_vs_cauchy",
                "cauchy_rep_p50_us",
                "cauchy_rep_p99_us",
            })
        raise GateFailure(f"Unregistered loss_pattern={lp!r} in {fname} row {row_idx}")

    if fname == "serval_stream_m1_setup.csv":
        threads = int(_canonicalize_key_token(fname, "threads", row.get("threads", ""), row_idx) or "0")
        if threads > 1:
            return frozenset({
                "prog_total_gbps",
                "prog_add_p50_us",
                "prog_add_p99_us",
                "prog_add_p999_us",
                "prog_post_last_p50_us",
                "prog_post_last_p99_us",
                "prog_total_p50_us",
            })
        return frozenset()

    if fname == "serval_diode.csv":
        role = (row.get("role") or "").strip()
        if role == "receiver":
            return frozenset({"setup_us", "rebase_us", "cold_first_batch_us"})
        if role == "sender":
            return frozenset()
        raise GateFailure(f"Unregistered role={role!r} in {fname} row {row_idx}")

    if fname == "serval_mode1_scaling.csv":
        if st == "skipped_slow":
            return frozenset({
                "encode_gbps",
                "decode_gbps",
                "setup_us_p50",
                "encode_us_p50",
                "encode_us_p99",
                "decode_us_p50",
                "decode_us_p99",
            })
        return frozenset()

    if fname == "next_wave_highlights.csv":
        if st == "unsupported_W":
            return frozenset({
                "encode_gbps",
                "decode_gbps",
                "throughput_metric",
                "median_us",
                "p10_us",
                "p90_us",
                "virtual_bytes",
                "resident_bytes",
            })
        feat = (row.get("feature") or "").strip()
        op = (row.get("op") or "").strip()
        if feat == "NW-1_M2_Scale" and op == "enc_dec_stream":
            return frozenset({"virtual_bytes", "resident_bytes"})
        if feat == "NW-1_RSS" and op == "hot_rss":
            return frozenset({"encode_gbps", "decode_gbps", "median_us", "p10_us", "p90_us"})
        if feat in ("NW-4_2A", "NW-4_2B"):
            if op == "plan_init":
                return frozenset({"encode_gbps", "decode_gbps", "resident_bytes"})
            if op in ("oneshot_decode", "plan_stripe"):
                return frozenset({"encode_gbps", "resident_bytes"})
        if feat == "NW-4_EXP7" and op in ("c2m", "m2c"):
            return frozenset({"decode_gbps", "virtual_bytes", "resident_bytes"})
        raise GateFailure(f"Unregistered feature/op ({feat!r}/{op!r}) in {fname} row {row_idx}")

    return frozenset()


def _parse_and_validate_metric_cell(
    fname: str,
    row_idx: int,
    mc: str,
    ms: str,
    expect_exact_zero: bool,
    kind_label: str,
) -> float:
    try:
        mv = float(ms)
    except ValueError as exc:
        raise GateFailure(f"Non-numeric {kind_label} metric {mc}={ms!r} at {fname} row {row_idx}") from exc
    if not math.isfinite(mv):
        raise GateFailure(f"Non-finite (NaN/Inf) {kind_label} metric {mc}={ms!r} at {fname} row {row_idx}")
    if math.copysign(1.0, mv) < 0.0:
        raise GateFailure(f"Non-positive {kind_label} metric {mc}={ms!r} at {fname} row {row_idx}")
    if expect_exact_zero:
        if mv != 0.0:
            raise GateFailure(
                f"Unexpected nonzero {kind_label} metric {mc}={ms!r} on inactive cell at {fname} row {row_idx}"
            )
    elif mv <= 0.0:
        raise GateFailure(f"Non-positive {kind_label} metric {mc}={ms!r} at {fname} row {row_idx}")
    return mv


def check_results_dir(
    results_dir: Path,
    loss_cliff_min_ratio: float = FROZEN_LOSS_CLIFF_MIN_RATIO,
) -> List[str]:
    notes: List[str] = []
    total_rows = 0
    active_verified_rows = 0
    verified_flag_rows = 0
    montecarlo_rows = 0
    inactive_rows = 0
    checked_loss_pairs = 0
    single_point_l99_groups = 0
    for fname, key_cols, req_cols, tput_cols in CANONICAL_CSV_SPECS:
        cpath = results_dir / fname
        known_cols = _known_schema_columns(fname, key_cols, tput_cols)
        rows = load_csv_rows(cpath, req_cols, expected_schema_cols=known_cols)
        total_rows += len(rows)
        lat_cols_base = CANONICAL_CSV_LATENCY_COLS.get(fname, ())

        seen_keys: Set[Tuple[str, ...]] = set()
        for idx, r in enumerate(rows, 1):
            rk = _canonical_row_key(fname, key_cols, r, idx)
            if rk in seen_keys:
                raise GateFailure(f"Duplicate key row {rk} at {fname} row {idx}")
            seen_keys.add(rk)

            _st, is_active = _validate_row_status_and_verified(fname, r, idx)
            if is_active:
                active_verified_rows += 1
                if fname == "serval_montecarlo.csv":
                    montecarlo_rows += 1
                else:
                    verified_flag_rows += 1
            else:
                inactive_rows += 1

            row_tput_cols, row_lat_cols = _row_metric_columns(fname, r, tput_cols, lat_cols_base, idx)
            exp_zeros = _expected_zero_metric_columns(fname, r, idx)
            has_positive_metric = False
            for mc in row_tput_cols:
                ms = (r.get(mc) or "").strip()
                if ms:
                    mv = _parse_and_validate_metric_cell(
                        fname, idx, mc, ms, mc in exp_zeros, "throughput"
                    )
                    if mv > 0.0:
                        has_positive_metric = True
                elif fname != "serval_v2_benchmarks.csv":
                    raise GateFailure(f"Blank throughput metric {mc} at {fname} row {idx}")
            for mc in row_lat_cols:
                ms = (r.get(mc) or "").strip()
                if ms:
                    mv = _parse_and_validate_metric_cell(
                        fname, idx, mc, ms, mc in exp_zeros, "latency"
                    )
                    if mv > 0.0:
                        has_positive_metric = True
                elif fname != "serval_v2_benchmarks.csv":
                    raise GateFailure(f"Blank latency metric {mc} at {fname} row {idx}")

            if is_active and not has_positive_metric:
                raise GateFailure(f"{fname} row {idx} ({rk}) has zero strictly positive throughput or latency metrics")

        if fname == "serval_v2_benchmarks.csv":
            # Enforce L99 >= 0.70 * L_ref across all multi-point (suite, isa, K, W, S, reorder, cadence, burst)
            # loss curves (including decoder-only rows where enc_gbs is blank), pin reference-free L99 exemptions
            # strictly to HISTORICAL_PORTABILITY_SINGLE_L99_GROUPS (R44-P2-2), and reject duplicate numeric losses
            # within any group (R44-P2-3).
            by_group: Dict[Tuple[str, ...], Dict[int, Tuple[float, float]]] = {}
            for r_idx, r in enumerate(rows, 1):
                loss_s = _canonicalize_key_token(fname, "loss", r.get("loss", ""), r_idx)
                if not loss_s:
                    continue
                enc_s = (r.get("enc_gbs") or "").strip()
                dec_s = (r.get("dec_gbs") or "").strip()
                if not enc_s and not dec_s:
                    raise GateFailure(
                        f"Loss-indexed row {r_idx} (loss={loss_s}) in {fname} missing both enc_gbs and dec_gbs"
                    )
                gkey = (
                    r["suite"].strip(),
                    r["isa"].strip(),
                    _canonicalize_key_token(fname, "K", r.get("K", ""), r_idx),
                    _canonicalize_key_token(fname, "W", r.get("W", ""), r_idx),
                    _canonicalize_key_token(fname, "S", r.get("S", ""), r_idx),
                    _canonicalize_key_token(fname, "reorder", r.get("reorder", ""), r_idx),
                    _canonicalize_key_token(fname, "cadence", r.get("cadence", ""), r_idx),
                    _canonicalize_key_token(fname, "burst", r.get("burst", ""), r_idx),
                )
                loss_int = int(loss_s, 10)
                grp_map = by_group.setdefault(gkey, {})
                if loss_int in grp_map:
                    raise GateFailure(f"Duplicate numeric loss={loss_int} in group {gkey} at {fname} row {r_idx}")
                grp_map[loss_int] = (
                    float(enc_s) if enc_s else 0.0,
                    float(dec_s) if dec_s else 0.0,
                )
            for gkey, lmap in by_group.items():
                if 99 in lmap:
                    enc99, dec99 = lmap[99]
                    refs_present = [rl for rl in (5, 10, 50) if rl in lmap]
                    if not refs_present:
                        if len(lmap) == 1 and gkey in HISTORICAL_PORTABILITY_SINGLE_L99_GROUPS:
                            single_point_l99_groups += 1
                            continue
                        raise GateFailure(
                            f"L99 group {gkey} (losses={sorted(lmap)}) missing required reference loss in {{5, 10, 50}}"
                        )
                    for ref_loss in refs_present:
                        enc_ref, dec_ref = lmap[ref_loss]
                        if (enc99 > 0.0 and enc_ref <= 0.0) or (dec99 > 0.0 and dec_ref <= 0.0):
                            raise GateFailure(
                                f"L99 group {gkey} reference L{ref_loss} missing usable throughput metric matching L99"
                            )
                        checked_loss_pairs += 1
                        if enc_ref > 0.0 and enc99 < loss_cliff_min_ratio * enc_ref:
                            raise GateFailure(
                                f"Encode loss cliff on {gkey}: L99={enc99:.4f} < "
                                f"{loss_cliff_min_ratio:.2f} * L{ref_loss}={enc_ref:.4f}"
                            )
                        if dec_ref > 0.0 and dec99 < loss_cliff_min_ratio * dec_ref:
                            raise GateFailure(
                                f"Decode loss cliff on {gkey}: L99={dec99:.4f} < "
                                f"{loss_cliff_min_ratio:.2f} * L{ref_loss}={dec_ref:.4f}"
                            )
            if checked_loss_pairs == 0:
                raise GateFailure("serval_v2_benchmarks.csv contains 0 multi-loss L99 reference pairs")
    notes.append(
        f"Validated {len(CANONICAL_CSV_SPECS)} canonical CSVs "
        f"({total_rows} total rows: {active_verified_rows} active verified "
        f"[{verified_flag_rows} verified=1 + {montecarlo_rows} montecarlo] + "
        f"{inactive_rows} historical inactive verified=0; "
        f"{checked_loss_pairs} L99 ref pairs + {single_point_l99_groups} pinned portability L99 rows, 0 loss cliffs)"
    )
    return notes


def compare_results_dirs(
    base_dir: Path,
    cand_dir: Path,
    max_noise_pct: float = FROZEN_MAX_NOISE_PCT,
) -> List[str]:
    if not math.isfinite(max_noise_pct) or not (0.0 <= max_noise_pct <= FROZEN_MAX_NOISE_PCT):
        raise GateFailure(
            f"Invalid max_noise_pct={max_noise_pct!r}: must be finite and within [0.0, {FROZEN_MAX_NOISE_PCT:.1f}]"
        )
    check_results_dir(base_dir)
    check_results_dir(cand_dir)
    compared_cells = 0
    for fname, key_cols, req_cols, tput_cols in CANONICAL_CSV_SPECS:
        known_cols = _known_schema_columns(fname, key_cols, tput_cols)
        b_rows = load_csv_rows(base_dir / fname, req_cols, expected_schema_cols=known_cols)
        c_rows = load_csv_rows(cand_dir / fname, req_cols, expected_schema_cols=known_cols)
        c_map: Dict[Tuple[str, ...], Tuple[int, Dict[str, str]]] = {}
        for c_idx, cr_item in enumerate(c_rows, 1):
            ck = _canonical_row_key(fname, key_cols, cr_item, c_idx)
            if ck in c_map:
                raise GateFailure(f"Duplicate candidate row key {ck} in {fname}")
            c_map[ck] = (c_idx, cr_item)
        lat_cols_base = CANONICAL_CSV_LATENCY_COLS.get(fname, ())
        for row_i, br in enumerate(b_rows, 1):
            k = _canonical_row_key(fname, key_cols, br, row_i)
            if k not in c_map:
                raise GateFailure(f"Ratchet violation: deleted baseline row {k} from {fname}")
            c_idx, cr = c_map[k]

            st_b, b_active = _validate_row_status_and_verified(fname, br, row_i)
            st_c, c_active = _validate_row_status_and_verified(fname, cr, c_idx)
            if b_active and not c_active:
                raise GateFailure(
                    f"Candidate downgraded active baseline row {k} in {fname}: status {st_b or 'ok'!r} -> {st_c!r}"
                )
            if st_c != st_b:
                raise GateFailure(
                    f"Candidate altered row status on {k} in {fname}: base={st_b!r}, cand={st_c!r}"
                )

            row_tput_cols, row_lat_cols = _row_metric_columns(fname, br, tput_cols, lat_cols_base, row_i)
            b_exp_zeros = _expected_zero_metric_columns(fname, br, row_i)
            c_exp_zeros = _expected_zero_metric_columns(fname, cr, c_idx)
            row_compared = 0
            for metric in row_tput_cols:
                bs = (br.get(metric) or "").strip()
                cs = (cr.get(metric) or "").strip()
                if not bs:
                    if cs:
                        _parse_and_validate_metric_cell(fname, c_idx, metric, cs, metric in c_exp_zeros, "throughput")
                    continue
                if not cs:
                    raise GateFailure(f"Candidate blanked throughput metric {metric} on row {k} in {fname}")
                b_val = _parse_and_validate_metric_cell(fname, row_i, metric, bs, metric in b_exp_zeros, "throughput")
                c_val = _parse_and_validate_metric_cell(fname, c_idx, metric, cs, metric in c_exp_zeros, "throughput")
                if b_val > 0.0:
                    if c_val <= 0.0:
                        raise GateFailure(
                            f"Non-positive candidate throughput metric {metric} on row {k} in {fname}: "
                            f"base={b_val:.4f}, cand={c_val:.4f}"
                        )
                    floor = b_val * (1.0 - max_noise_pct / 100.0)
                    if c_val < floor:
                        reg_pct = 100.0 * (b_val - c_val) / b_val
                        raise GateFailure(
                            f"Throughput regression in {fname} {k} {metric}: "
                            f"base={b_val:.4f}, cand={c_val:.4f} (-{reg_pct:.2f}% > {max_noise_pct:.2f}%)"
                        )
                    compared_cells += 1
                    row_compared += 1
                elif c_val != 0.0:
                    raise GateFailure(
                        f"Unexpected nonzero throughput metric {metric} on inactive cell {k} in {fname}: "
                        f"base=0.0, cand={c_val:.4f}"
                    )
            for metric in row_lat_cols:
                bs = (br.get(metric) or "").strip()
                cs = (cr.get(metric) or "").strip()
                if not bs:
                    if cs:
                        _parse_and_validate_metric_cell(fname, c_idx, metric, cs, metric in c_exp_zeros, "latency")
                    continue
                if not cs:
                    raise GateFailure(f"Candidate blanked latency metric {metric} on row {k} in {fname}")
                b_val = _parse_and_validate_metric_cell(fname, row_i, metric, bs, metric in b_exp_zeros, "latency")
                c_val = _parse_and_validate_metric_cell(fname, c_idx, metric, cs, metric in c_exp_zeros, "latency")
                if b_val > 0.0:
                    if c_val <= 0.0:
                        raise GateFailure(
                            f"Non-positive candidate latency metric {metric} on row {k} in {fname}: "
                            f"base={b_val:.4f}, cand={c_val:.4f}"
                        )
                    ceil_val = b_val * (1.0 + max_noise_pct / 100.0)
                    if c_val > ceil_val:
                        reg_pct = 100.0 * (c_val - b_val) / b_val
                        raise GateFailure(
                            f"Latency regression in {fname} {k} {metric}: "
                            f"base={b_val:.4f}, cand={c_val:.4f} (+{reg_pct:.2f}% > {max_noise_pct:.2f}%)"
                        )
                    compared_cells += 1
                    row_compared += 1
                elif c_val != 0.0:
                    raise GateFailure(
                        f"Unexpected nonzero latency metric {metric} on inactive row {k} in {fname}: "
                        f"base=0.0, cand={c_val:.4f}"
                    )
            if b_active and row_compared == 0:
                raise GateFailure(f"Uncovered canonical row {k} in {fname}: 0 metrics compared")
    return [f"Baseline vs candidate CSV comparison PASS ({compared_cells} metric cells within {max_noise_pct:.1f}%)"]


# ---------------------------------------------------------------------------
# 5. Deterministic 29-Case Self-Test Suite (`--self-test`)
# ---------------------------------------------------------------------------


def expect_gate_failure(name: str, fn: Callable[[], object], substr: str) -> None:
    try:
        fn()
    except GateFailure as exc:
        if substr.lower() not in str(exc).lower():
            raise GateFailure(
                f"Self-test {name!r} raised GateFailure({exc!s}), expected substring {substr!r}"
            ) from exc
        return
    raise GateFailure(f"Self-test {name!r} DID NOT FAIL CLOSED (expected {substr!r})!")


def copy_minimal_repo_fixture(src_repo: Path, dst_repo: Path) -> None:
    shutil.copy2(src_repo / "AGENTS.md", dst_repo / "AGENTS.md")
    shutil.copytree(src_repo / "include", dst_repo / "include")
    shutil.copytree(src_repo / "src", dst_repo / "src")
    shutil.copytree(src_repo / "results", dst_repo / "results")


def run_self_tests(repo_root: Path) -> List[str]:
    passed: List[str] = []

    # Case 1: Clean live source & live results directory pass
    check_source_tree(repo_root)
    check_results_dir(repo_root / "results")
    compare_results_dirs(repo_root / "results", repo_root / "results")
    passed.append("01_clean_live_source_and_results_pass")

    with tempfile.TemporaryDirectory(prefix="serval_gate_selftest_") as tmp:
        fix = Path(tmp) / "repo"
        fix.mkdir()
        copy_minimal_repo_fixture(repo_root, fix)

        # Case 2: Seeded 0x11B polynomial in v2 source fails closed
        r4_cpp = fix / "src/internal/v2_stream/r4_stream.cpp"
        orig_r4 = r4_cpp.read_text(encoding="utf-8")
        r4_cpp.write_text(orig_r4 + "\nstatic constexpr unsigned kBadPoly = 0x11Bu;\n", encoding="utf-8")
        expect_gate_failure("02_banned_0x11b", lambda: check_source_tree(fix), "0x11B")
        r4_cpp.write_text(orig_r4, encoding="utf-8")
        passed.append("02_banned_0x11b_rejected")

        # Case 3: Seeded block-fountain symbol fails closed
        r4_cpp.write_text(orig_r4 + "\nvoid mode1_fountain() {}\n", encoding="utf-8")
        expect_gate_failure("03_banned_fountain", lambda: check_source_tree(fix), "block-fountain")
        r4_cpp.write_text(orig_r4, encoding="utf-8")
        passed.append("03_banned_block_fountain_rejected")

        # Case 4: Seeded exception/RTTI token fails closed
        r4_cpp.write_text(orig_r4 + "\nvoid bad_exc() { try {} catch (...) {} }\n", encoding="utf-8")
        expect_gate_failure("04_banned_exception", lambda: check_source_tree(fix), "exception/RTTI")
        r4_cpp.write_text(orig_r4, encoding="utf-8")
        passed.append("04_banned_exception_rtti_rejected")

        # Case 5: Seeded hot-path heap allocation in SIMD leaf / v2 engine fails closed
        r4_cpp.write_text(orig_r4 + "\nvoid* bad_alloc() { return malloc(64); }\n", encoding="utf-8")
        expect_gate_failure("05_hot_alloc", lambda: check_source_tree(fix), "Hot-path allocation")
        r4_cpp.write_text(orig_r4, encoding="utf-8")
        passed.append("05_hot_path_heap_alloc_rejected")

        # Case 6: Seeded dead v2_stream dispatch_* slot fails closed
        disp_h = fix / "src/internal/v2_stream/v2_stream_kernels_dispatch.hpp"
        orig_disp = disp_h.read_text(encoding="utf-8")
        disp_h.write_text(
            orig_disp + "\nstatic inline void dispatch_dead_gf4_shift_slot(int) {}\n",
            encoding="utf-8",
        )
        expect_gate_failure("06_dead_v2_slot", lambda: check_source_tree(fix), "Dead v2_stream")
        disp_h.write_text(orig_disp, encoding="utf-8")
        passed.append("06_dead_v2_dispatch_slot_rejected")

        # Case 7: Seeded nullptr KernelTable binding fails closed
        k_sc = fix / "src/internal/kernels/kernels_scalar.cpp"
        orig_ksc = k_sc.read_text(encoding="utf-8")
        mut_ksc = re.sub(
            r"(constexpr\s+KernelTable\s+kScalarKernelTable\s*\{[^,]+,[^,]+,\s*)([a-zA-Z0-9_:&]+)",
            r"\1nullptr",
            orig_ksc,
            count=1,
        )
        k_sc.write_text(mut_ksc, encoding="utf-8")
        expect_gate_failure("07_nullptr_kt", lambda: check_source_tree(fix), "Nullptr slot")
        k_sc.write_text(orig_ksc, encoding="utf-8")
        passed.append("07_nullptr_kernel_table_slot_rejected")

        # Case 8: Seeded missing documented-engine production caller fails closed
        saved_08 = {}
        for cp in (fix / "src").rglob("*.cpp"):
            txt08 = cp.read_text(encoding="utf-8")
            if "t32_encoder_emit_repair" in txt08:
                saved_08[cp] = txt08
                cp.write_text(txt08.replace("t32_encoder_emit_repair", "t32_enc_renamed"), encoding="utf-8")
        expect_gate_failure("08_missing_caller", lambda: check_source_tree(fix), "0 production callers")
        for cp, txt08 in saved_08.items():
            cp.write_text(txt08, encoding="utf-8")
        passed.append("08_missing_documented_caller_rejected")

        # Case 9: Seeded M2-DEC stack frame > 2048 B and UEP stack >= 4096 B fail closed
        su_ok = Path(tmp) / "m2_dec_ok.su"
        su_bad = Path(tmp) / "m2_dec_bad.su"
        su_ok.write_text("m2_dec.cpp:1298:10:fn\t1872\tstatic\n", encoding="utf-8")
        su_bad.write_text("m2_dec.cpp:4234:10:fn\t2064\tstatic\n", encoding="utf-8")
        w, _ = check_m2_dec_stack_usage([su_ok], M2_DEC_MAX_STACK_BYTES_EXCLUSIVE)
        if w != 1872:
            raise GateFailure(f"Expected 1872, got {w}")
        expect_gate_failure(
            "09_m2_stack_2064",
            lambda: check_m2_dec_stack_usage([su_bad], M2_DEC_MAX_STACK_BYTES_EXCLUSIVE),
            "2064 B",
        )
        uep_ok = Path(tmp) / "uep_stream_ok.su"
        uep_bad = Path(tmp) / "uep_stream_bad.su"
        uep_ok.write_text("uep_stream.cpp:1176:10:fn\t1824\tdynamic,bounded\n", encoding="utf-8")
        uep_bad.write_text("uep_stream.cpp:1176:10:fn\t4096\tstatic\n", encoding="utf-8")
        wu, _ = check_m2_dec_stack_usage([uep_ok], UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE, label="UEP-STREAM")
        if wu != 1824:
            raise GateFailure(f"Expected 1824, got {wu}")
        expect_gate_failure(
            "09b_uep_stack_4096",
            lambda: check_m2_dec_stack_usage([uep_bad], UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE, label="UEP-STREAM"),
            "UEP-STREAM stack frame 4096 B",
        )
        passed.append("09_m2_dec_2048_and_uep_4096_stack_bounds_enforced")

        # Case 10: Seeded .text / .rodata budget or EP growth overflow fails closed
        base_sec = {".text": 4198899, ".rodata": 248320}
        check_section_budgets(base_sec, baseline_secs=base_sec, experimental_v2_on=False)
        expect_gate_failure(
            "10_ep_text_growth",
            lambda: check_section_budgets(
                {".text": 4198963, ".rodata": 248320},
                baseline_secs=base_sec,
                experimental_v2_on=False,
                max_ep_growth_bytes=0,
            ),
            "EP-only build .text grew",
        )
        passed.append("10_ep_section_growth_rejected")

        # Case 11: Seeded ABI symbol export mismatch (106/107 or 108/108) fails closed
        if parse_audit_isa_abi_count("PASS: libserval.so=107/107 exports") != 107:
            raise GateFailure("Expected 107 exports")
        expect_gate_failure(
            "11_abi_99",
            lambda: parse_audit_isa_abi_count("PASS: libserval.so=99/99 exports"),
            "ABI export count mismatch",
        )
        passed.append("11_abi_export_mismatch_rejected")

        # Case 12: Seeded perf stat instructions:u regression fails closed
        b_ins = parse_perf_stat_instructions_csv("10000000,,instructions:u,4123456,100.00,,\n")
        c_ok = parse_perf_stat_instructions_csv("10002000,,instructions:u,4123456,100.00,,\n")
        c_bad = parse_perf_stat_instructions_csv("10150000,,instructions:u,4123456,100.00,,\n")
        compare_instruction_counts({"r4": b_ins}, {"r4": c_ok}, max_drift_pct=0.5)
        expect_gate_failure(
            "12_insn_reg",
            lambda: compare_instruction_counts({"r4": b_ins}, {"r4": c_bad}, max_drift_pct=0.5),
            "Instruction count regression",
        )
        passed.append("12_instructions_retired_regression_rejected")

        # Case 13: Seeded paired interleaved A/B throughput regression fails closed
        evaluate_paired_ab_samples("r4", [5.00, 5.02, 4.99, 5.01], [5.01, 5.00, 5.00, 5.02], 2.0)
        expect_gate_failure(
            "13_ab_reg",
            lambda: evaluate_paired_ab_samples("r4", [5.00, 5.02, 4.99, 5.01], [4.80, 4.81, 4.79, 4.80], 2.0),
            "Paired A/B median regression",
        )
        passed.append("13_paired_ab_regression_rejected")

        # Case 14: Seeded deleted CSV row (ratchet violation) fails closed
        cand_res = Path(tmp) / "cand_results"
        shutil.copytree(fix / "results", cand_res)
        v2_csv = cand_res / "serval_v2_benchmarks.csv"
        orig_lines = v2_csv.read_text(encoding="utf-8").splitlines(keepends=True)
        v2_csv.write_text("".join(orig_lines[:-1]), encoding="utf-8")
        expect_gate_failure(
            "14_deleted_row",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Ratchet violation",
        )
        v2_csv.write_text("".join(orig_lines), encoding="utf-8")
        passed.append("14_deleted_csv_row_rejected")

        # Case 15: Seeded verified=0 CSV row fails closed
        bad_ver = orig_lines[:-1] + [re.sub(r",1(\r?\n)$", r",0\1", orig_lines[-1])]
        v2_csv.write_text("".join(bad_ver), encoding="utf-8")
        expect_gate_failure("15_unverified", lambda: check_results_dir(cand_res), "verified=")
        v2_csv.write_text("".join(orig_lines), encoding="utf-8")
        passed.append("15_unverified_csv_row_rejected")

        # Case 16: Seeded >5% throughput regression AND <0.70x L99 loss cliff fail closed
        mut_rows: List[str] = [orig_lines[0]]
        mutated = False
        for ln in orig_lines[1:]:
            if ln.startswith("pc,avx512_gfni,1024,,1408,99,") and not mutated:
                cols = ln.rstrip("\r\n").split(",")
                # Drop enc_gbs from 4.2008 -> 2.5000 (triggers BOTH <0.70*L5 cliff AND >5% regression)
                cols[9] = "2.5000"
                mut_rows.append(",".join(cols) + "\n")
                mutated = True
            else:
                mut_rows.append(ln)
        if not mutated:
            raise GateFailure("Failed to locate pc L99 row")
        v2_csv.write_text("".join(mut_rows), encoding="utf-8")
        expect_gate_failure("16a_loss_cliff", lambda: check_results_dir(cand_res), "loss cliff")
        # Also test pure 8% regression above 0.70 cliff
        mut_rows2: List[str] = [orig_lines[0]]
        for ln in orig_lines[1:]:
            if ln.startswith("m2,avx512_gfni,,128,1408,5,0,"):
                cols = ln.rstrip("\r\n").split(",")
                cols[10] = f"{float(cols[10]) * 0.91:.4f}"
                mut_rows2.append(",".join(cols) + "\n")
            else:
                mut_rows2.append(ln)
        v2_csv.write_text("".join(mut_rows2), encoding="utf-8")
        expect_gate_failure(
            "16b_tput_reg",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Throughput regression",
        )
        passed.append("16_loss_cliff_and_throughput_regression_rejected")

        # Case 17: Seeded NaN metric and duplicate key row in candidate CSV fail closed
        v2_csv = fix / "results/serval_v2_benchmarks.csv"
        orig_v2_csv = v2_csv.read_text(encoding="utf-8")
        v2_lines = orig_v2_csv.splitlines()
        v2_csv.write_text("\n".join(v2_lines + [v2_lines[-1]]) + "\n", encoding="utf-8")
        expect_gate_failure("17a_dup_csv_key", lambda: check_results_dir(fix / "results"), "Duplicate key row")
        hdr_cols = v2_lines[0].split(",")
        enc_idx = hdr_cols.index("enc_gbs")
        nan_row = v2_lines[-1].split(",")
        nan_row[enc_idx] = "nan"
        v2_csv.write_text("\n".join(v2_lines[:-1] + [",".join(nan_row)]) + "\n", encoding="utf-8")
        expect_gate_failure("17b_nan_csv_metric", lambda: check_results_dir(fix / "results"), "Non-finite")
        v2_csv.write_text(orig_v2_csv, encoding="utf-8")
        passed.append("17_duplicate_key_and_nan_csv_rejected")

        # Case 18: Seeded R4/T32 latency regression (>5% emit_p50_ns on blank-enc_gbs row) fails closed (P0-5)
        cand_v2 = cand_res / "serval_v2_benchmarks.csv"
        cand_v2.write_text(orig_v2_csv, encoding="utf-8")
        emit_idx = hdr_cols.index("emit_p50_ns")
        lat_rows: List[str] = [v2_lines[0]]
        lat_mutated = False
        for ln in v2_lines[1:]:
            if ln.startswith("r4,avx512_gfni,") and not lat_mutated:
                cols = ln.split(",")
                cols[emit_idx] = f"{float(cols[emit_idx]) * 1.12:.2f}"
                lat_rows.append(",".join(cols))
                lat_mutated = True
            else:
                lat_rows.append(ln)
        if not lat_mutated:
            raise GateFailure("Failed to locate r4 row for latency self-test")
        cand_v2.write_text("\n".join(lat_rows) + "\n", encoding="utf-8")
        expect_gate_failure(
            "18_r4_latency_reg",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Latency regression",
        )
        cand_v2.write_text(orig_v2_csv, encoding="utf-8")
        passed.append("18_r4_t32_latency_regression_rejected")

        # Case 19: Nonpositive latency cells (0 and -1 ns) on canonical lines (r4, m2, t32) and decoder-only L99 cliff fail closed (R42-P0-1, R42-P2-8b)
        comb_idx = hdr_cols.index("combined_ns")
        decrep_idx = hdr_cols.index("dec_rep_p50_ns")
        for tag, prefix, col_i, bad_val in (
            ("19a_r4_emit_zero", "r4,avx512_gfni,", emit_idx, "0"),
            ("19b_r4_comb_neg", "r4,avx512_gfni,", comb_idx, "-1"),
            ("19c_m2_decrep_zero", "m2,avx512_gfni,", decrep_idx, "0"),
        ):
            bad_rows: List[str] = [v2_lines[0]]
            did_mut = False
            for ln in v2_lines[1:]:
                if ln.startswith(prefix) and not did_mut:
                    cols = ln.split(",")
                    cols[col_i] = bad_val
                    bad_rows.append(",".join(cols))
                    did_mut = True
                else:
                    bad_rows.append(ln)
            if not did_mut:
                raise GateFailure(f"Failed to locate {prefix} row for {tag}")
            cand_v2.write_text("\n".join(bad_rows) + "\n", encoding="utf-8")
            expect_gate_failure(tag + "_check", lambda: check_results_dir(cand_res), "Non-positive latency metric")
            expect_gate_failure(
                tag + "_cmp",
                lambda: compare_results_dirs(fix / "results", cand_res),
                "Non-positive latency metric",
            )
        # Decoder-only m2 synthetic L99 loss cliff (< 0.70 * L10 with blank enc_gbs)
        m2_ref_cols: Optional[List[str]] = None
        for ln in v2_lines[1:]:
            if ln.startswith("m2,avx512_gfni,,128,1408,10,0,"):
                m2_ref_cols = ln.split(",")
                break
        if m2_ref_cols is None:
            raise GateFailure("Failed to locate m2 L10 reference row for 19d")
        loss_idx = hdr_cols.index("loss")
        dec_idx = hdr_cols.index("dec_gbs")
        m2_l99 = list(m2_ref_cols)
        m2_l99[loss_idx] = "99"
        m2_l99[dec_idx] = f"{float(m2_ref_cols[dec_idx]) * 0.50:.4f}"
        cand_v2.write_text("\n".join(v2_lines + [",".join(m2_l99)]) + "\n", encoding="utf-8")
        expect_gate_failure("19d_m2_deconly_cliff", lambda: check_results_dir(cand_res), "Decode loss cliff")
        cand_v2.write_text(orig_v2_csv, encoding="utf-8")
        passed.append("19_nonpositive_latency_and_deconly_cliff_rejected")

        # Case 20: Unbounded or non-finite --max-noise-pct (6.0, -0.1, NaN, Inf) fails closed (R42-P1-3)
        for tag, bad_noise in (
            ("20a_noise_gt5", 6.0),
            ("20b_noise_neg", -0.1),
            ("20c_noise_nan", float("nan")),
            ("20d_noise_inf", float("inf")),
        ):
            expect_gate_failure(
                tag,
                lambda bn=bad_noise: compare_results_dirs(fix / "results", cand_res, max_noise_pct=bn),
                "Invalid max_noise_pct",
            )
        passed.append("20_invalid_max_noise_pct_rejected")

        # Case 21: Complete per-schema metric registry rejects mutations on emit_p99_ns, enc_p50_us,
        # dec_p50_us, dec_p99_us, add_src_p50_us (-0.0), and emit_rep_mpps (R43-P0-1)
        def _mutate_csv_cell(csv_path: Path, pred_fn: Callable[[Dict[str, str]], bool], col: str, new_val: str) -> None:
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                rdr = csv.DictReader(fh)
                fnames = list(rdr.fieldnames or [])
                rlist = list(rdr)
            hit = False
            for r_item in rlist:
                if pred_fn(r_item) and (r_item.get(col) or "").strip():
                    r_item[col] = new_val
                    hit = True
                    break
            if not hit:
                raise GateFailure(f"Self-test failed to locate populated {col} in {csv_path.name}")
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=fnames, lineterminator="\n")
                wr.writeheader()
                wr.writerows(rlist)

        for tag, col_name, bad_val, exp_msg in (
            ("21a_emit_p99_zero", "emit_p99_ns", "0", "Non-positive latency metric emit_p99_ns"),
            ("21b_emit_p99_neg", "emit_p99_ns", "-1", "Non-positive latency metric emit_p99_ns"),
            ("21c_emit_p99_nan", "emit_p99_ns", "NaN", "Non-finite (NaN/Inf) latency metric emit_p99_ns"),
            ("21d_emit_p99_inf", "emit_p99_ns", "inf", "Non-finite (NaN/Inf) latency metric emit_p99_ns"),
            ("21e_enc_p50_zero", "enc_p50_us", "0", "Non-positive latency metric enc_p50_us"),
            ("21f_dec_p50_neg", "dec_p50_us", "-1", "Non-positive latency metric dec_p50_us"),
            ("21g_dec_p99_blank", "dec_p99_us", "", "Candidate blanked latency metric dec_p99_us"),
            ("21h_dec_p99_spike", "dec_p99_us", "9999999", "Latency regression in serval_v2_benchmarks.csv"),
        ):
            _mutate_csv_cell(cand_v2, lambda _r: True, col_name, bad_val)
            expect_gate_failure(tag, lambda: compare_results_dirs(fix / "results", cand_res), exp_msg)
            cand_v2.write_text(orig_v2_csv, encoding="utf-8")

        cand_m2p = cand_res / "serval_stream_m2_progressive.csv"
        orig_m2p_csv = cand_m2p.read_text(encoding="utf-8")
        _mutate_csv_cell(cand_m2p, lambda _r: True, "add_src_p50_us", "-0.0")
        expect_gate_failure(
            "21i_m2p_add_src_neg_zero",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Non-positive latency metric add_src_p50_us",
        )
        cand_m2p.write_text(orig_m2p_csv, encoding="utf-8")

        _mutate_csv_cell(cand_m2p, lambda _r: True, "emit_rep_mpps", "0")
        expect_gate_failure(
            "21j_m2p_emit_rep_mpps_zero",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Non-positive throughput metric emit_rep_mpps",
        )
        cand_m2p.write_text(orig_m2p_csv, encoding="utf-8")

        _mutate_csv_cell(cand_m2p, lambda _r: True, "emit_rep_mpps", "0.000001")
        expect_gate_failure(
            "21k_m2p_emit_rep_mpps_reg",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Throughput regression in serval_stream_m2_progressive.csv",
        )
        cand_m2p.write_text(orig_m2p_csv, encoding="utf-8")
        passed.append("21_full_schema_latency_and_tput_columns_enforced")

        # Case 22: Unregistered CSV column and primary-ISA L99 group missing {5, 10, 50} fail closed (R43-P0-1, R43-P2-6)
        v2_lines = orig_v2_csv.splitlines()
        cand_v2.write_text(
            v2_lines[0] + ",sneaky_unregistered_col\n" + "\n".join(ln + ",123" for ln in v2_lines[1:]) + "\n",
            encoding="utf-8",
        )
        expect_gate_failure("22a_unregistered_col", lambda: check_results_dir(cand_res), "Unregistered columns")
        cand_v2.write_text(orig_v2_csv, encoding="utf-8")
        with cand_v2.open("r", encoding="utf-8", newline="") as fh:
            v2_fnames = list(next(csv.reader(fh)))
        orphan_row = {fn_k: "" for fn_k in v2_fnames}
        orphan_row.update({"suite": "m2", "isa": "avx512_gfni", "W": "9999", "S": "1408", "loss": "99", "reorder": "0", "cadence": "10", "burst": "1", "dec_gbs": "2.5000", "verified": "1"})
        cand_v2.write_text(
            orig_v2_csv + ",".join(orphan_row[fn_k] for fn_k in v2_fnames) + "\n",
            encoding="utf-8",
        )
        expect_gate_failure(
            "22b_primary_l99_no_ref",
            lambda: check_results_dir(cand_res),
            "missing required reference loss",
        )
        cand_v2.write_text(orig_v2_csv, encoding="utf-8")
        passed.append("22_unregistered_column_and_orphan_l99_rejected")

        # Case 23: R44-P0-1 — wave_d_r2_highlights.csv feature "7.4a" primary_metric (`verify_p50_us`) is lower-is-better latency
        cand_wd = cand_res / "wave_d_r2_highlights.csv"
        orig_wd_csv = cand_wd.read_text(encoding="utf-8")
        for lbl_74a in ("K=64", "K=1024", "K=4096"):
            # Doubling latency MUST fail closed
            _mutate_csv_cell(
                cand_wd,
                lambda r_it, lb=lbl_74a: r_it.get("feature") == "7.4a" and r_it.get("label") == lb,
                "primary_metric",
                "9999.0",
            )
            expect_gate_failure(
                f"23a_74a_double_{lbl_74a}",
                lambda: compare_results_dirs(fix / "results", cand_res),
                "Latency regression in wave_d_r2_highlights.csv",
            )
            cand_wd.write_text(orig_wd_csv, encoding="utf-8")
            # Halving latency MUST pass
            with cand_wd.open("r", encoding="utf-8", newline="") as fh:
                wd_rdr = csv.DictReader(fh)
                wd_fnames = list(wd_rdr.fieldnames or [])
                wd_rows = list(wd_rdr)
            for r_it in wd_rows:
                if r_it.get("feature") == "7.4a" and r_it.get("label") == lbl_74a:
                    r_it["primary_metric"] = f"{float(r_it['primary_metric']) * 0.5:.6f}"
            with cand_wd.open("w", encoding="utf-8", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=wd_fnames, lineterminator="\n")
                wr.writeheader()
                wr.writerows(wd_rows)
            compare_results_dirs(fix / "results", cand_res)
            cand_wd.write_text(orig_wd_csv, encoding="utf-8")
        _mutate_csv_cell(cand_wd, lambda _r: True, "feature", "UNKNOWN_WAVE_D_FEAT")
        expect_gate_failure("23b_unknown_waved_feat", lambda: check_results_dir(cand_res), "Unregistered feature=")
        cand_wd.write_text(orig_wd_csv, encoding="utf-8")
        passed.append("23_wave_d_74a_verification_latency_direction_enforced")

        # Case 24: R44-P1-1 — Duplicate CSV headers, missing registered non-required columns, and row-width mismatches fail closed
        cand_v2.write_text(
            v2_lines[0] + ",emit_p99_ns\n"
            + "\n".join(ln.replace(",120.0,", ",NaN,") + ",120.0" for ln in v2_lines[1:]) + "\n",
            encoding="utf-8",
        )
        expect_gate_failure("24a_dup_header_check", lambda: check_results_dir(cand_res), "Duplicate CSV header")
        expect_gate_failure(
            "24b_dup_header_cmp",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Duplicate CSV header",
        )
        # Drop registered non-required column `emit_p99_ns`
        ep99_idx = v2_fnames.index("emit_p99_ns")
        stripped_lines = [
            ",".join(col for ci, col in enumerate(ln.split(",")) if ci != ep99_idx)
            for ln in v2_lines
        ]
        cand_v2.write_text("\n".join(stripped_lines) + "\n", encoding="utf-8")
        expect_gate_failure(
            "24c_missing_registered_col",
            lambda: check_results_dir(cand_res),
            "missing registered schema columns",
        )
        # Extra trailing field on one data row
        cand_v2.write_text(v2_lines[0] + "\n" + v2_lines[1] + ",EXTRA_CELL\n" + "\n".join(v2_lines[2:]) + "\n", encoding="utf-8")
        expect_gate_failure("24d_row_width_wide", lambda: check_results_dir(cand_res), "Row width mismatch")
        # Short row missing trailing field
        cand_v2.write_text(v2_lines[0] + "\n" + ",".join(v2_lines[1].split(",")[:-1]) + "\n" + "\n".join(v2_lines[2:]) + "\n", encoding="utf-8")
        expect_gate_failure("24e_row_width_short", lambda: check_results_dir(cand_res), "Row width mismatch")
        cand_v2.write_text(orig_v2_csv, encoding="utf-8")
        passed.append("24_duplicate_header_missing_schema_col_and_row_width_rejected")

        # Case 25: R44-P1-2 — Unknown status with verified=0 and candidate de-verification of active baseline keys fail closed
        cand_diode = cand_res / "serval_diode.csv"
        orig_diode_csv = cand_diode.read_text(encoding="utf-8")
        diode_lines = orig_diode_csv.splitlines()
        diode_hdr = diode_lines[0].split(",")
        d_st_idx = diode_hdr.index("status")
        d_ver_idx = diode_hdr.index("verified")
        d_row1 = diode_lines[1].split(",")
        d_row1[d_st_idx] = "unknown_custom_status"
        d_row1[d_ver_idx] = "0"
        cand_diode.write_text("\n".join([diode_lines[0], ",".join(d_row1)] + diode_lines[2:]) + "\n", encoding="utf-8")
        expect_gate_failure("25a_diode_unknown_status_check", lambda: check_results_dir(cand_res), "Disallowed status=")
        expect_gate_failure(
            "25b_diode_unknown_status_cmp",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Disallowed status=",
        )
        cand_diode.write_text(orig_diode_csv, encoding="utf-8")

        # Downgrading an active `ok`/`verified=1` row in serval_mode1_scaling.csv to `skipped_slow`/`verified=0` fails compare_results_dirs
        cand_m1s = cand_res / "serval_mode1_scaling.csv"
        orig_m1s_csv = cand_m1s.read_text(encoding="utf-8")
        with cand_m1s.open("r", encoding="utf-8", newline="") as fh:
            m1s_rdr = csv.DictReader(fh)
            m1s_fnames = list(m1s_rdr.fieldnames or [])
            m1s_rows = list(m1s_rdr)
        for r_it in m1s_rows:
            if r_it.get("status") == "ok":
                r_it["status"] = "skipped_slow"
                r_it["verified"] = "0"
                for zc in ("encode_gbps", "decode_gbps", "setup_us_p50", "encode_us_p50", "encode_us_p99", "decode_us_p50", "decode_us_p99"):
                    r_it[zc] = "0"
                break
        with cand_m1s.open("w", encoding="utf-8", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=m1s_fnames, lineterminator="\n")
            wr.writeheader()
            wr.writerows(m1s_rows)
        expect_gate_failure(
            "25c_downgraded_active_baseline_key",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Candidate downgraded active baseline row",
        )
        cand_m1s.write_text(orig_m1s_csv, encoding="utf-8")
        passed.append("25_allowed_statuses_and_active_key_verification_enforced")

        # Case 26: R44-P2-1 — Row-specific zero bijection rejects zeroing active cells AND rejects inactive 0 -> 777 throughput mutation
        _mutate_csv_cell(cand_diode, lambda r_it: r_it.get("role") == "sender", "setup_us", "0")
        expect_gate_failure("26a_diode_sender_setup_zero", lambda: check_results_dir(cand_res), "Non-positive latency metric setup_us")
        cand_diode.write_text(orig_diode_csv, encoding="utf-8")

        cand_m2c = cand_res / "serval_mode2_vs_cauchy.csv"
        orig_m2c_csv = cand_m2c.read_text(encoding="utf-8")
        _mutate_csv_cell(
            cand_m2c,
            lambda r_it: r_it.get("status") == "ok" and r_it.get("threads") == "1" and r_it.get("loss_pattern") == "uniform",
            "cauchy_enc_gbps",
            "0",
        )
        expect_gate_failure(
            "26b_m2c_active_cauchy_zero",
            lambda: check_results_dir(cand_res),
            "Non-positive throughput metric cauchy_enc_gbps",
        )
        cand_m2c.write_text(orig_m2c_csv, encoding="utf-8")

        # Mutate inactive cauchy_enc_gbps from 0 -> 777 on row 3 (`1T` `burst` `status=ok`)
        _mutate_csv_cell(
            cand_m2c,
            lambda r_it: r_it.get("status") == "ok" and r_it.get("threads") == "1" and r_it.get("loss_pattern") == "burst",
            "cauchy_enc_gbps",
            "777",
        )
        expect_gate_failure(
            "26c_m2c_inactive_cauchy_nonzero_check",
            lambda: check_results_dir(cand_res),
            "Unexpected nonzero throughput metric cauchy_enc_gbps",
        )
        expect_gate_failure(
            "26d_m2c_inactive_cauchy_nonzero_cmp",
            lambda: compare_results_dirs(fix / "results", cand_res),
            "Unexpected nonzero throughput metric cauchy_enc_gbps",
        )
        cand_m2c.write_text(orig_m2c_csv, encoding="utf-8")

        cand_setup = cand_res / "serval_stream_m1_setup.csv"
        orig_setup_csv = cand_setup.read_text(encoding="utf-8")
        _mutate_csv_cell(cand_setup, lambda r_it: r_it.get("threads") == "1", "prog_total_gbps", "0")
        expect_gate_failure(
            "26e_m1_setup_1t_prog_zero",
            lambda: check_results_dir(cand_res),
            "Non-positive throughput metric prog_total_gbps",
        )
        cand_setup.write_text(orig_setup_csv, encoding="utf-8")
        passed.append("26_row_specific_zero_bijection_and_inactive_tput_parity_enforced")

        # Case 27: R44-P2-2 — Non-primary unpinned single-point L99 group and blank-metric L99 row fail closed
        non_primary_l99 = {fn_k: "" for fn_k in v2_fnames}
        non_primary_l99.update({
            "suite": "m2", "isa": "avx2", "W": "9999", "S": "1408", "loss": "99",
            "reorder": "0", "cadence": "10", "burst": "1", "dec_gbs": "2.5000", "verified": "1",
        })
        cand_v2.write_text(
            orig_v2_csv + ",".join(non_primary_l99[fn_k] for fn_k in v2_fnames) + "\n",
            encoding="utf-8",
        )
        expect_gate_failure(
            "27a_nonprimary_unpinned_l99",
            lambda: check_results_dir(cand_res),
            "missing required reference loss",
        )
        blank_tput_l99 = dict(non_primary_l99)
        blank_tput_l99["dec_gbs"] = ""
        blank_tput_l99["dec_rep_p50_ns"] = "250.0"
        cand_v2.write_text(
            orig_v2_csv + ",".join(blank_tput_l99[fn_k] for fn_k in v2_fnames) + "\n",
            encoding="utf-8",
        )
        expect_gate_failure(
            "27b_blank_tput_l99",
            lambda: check_results_dir(cand_res),
            "missing both enc_gbs and dec_gbs",
        )
        cand_v2.write_text(orig_v2_csv, encoding="utf-8")
        passed.append("27_pinned_historical_l99_allowlist_enforced")

        # Case 28: R44-P2-3 — Numerically duplicate losses ("99" and "099") cannot overwrite a collapsed L99 cliff
        if m2_ref_cols is None:
            raise GateFailure("Missing m2_ref_cols for Case 28")
        m2_l99_collapsed = list(m2_ref_cols)
        m2_l99_collapsed[loss_idx] = "99"
        m2_l99_collapsed[dec_idx] = f"{float(m2_ref_cols[dec_idx]) * 0.40:.4f}"
        m2_l099_healthy = list(m2_ref_cols)
        m2_l099_healthy[loss_idx] = "099"
        m2_l099_healthy[dec_idx] = m2_ref_cols[dec_idx]
        cand_v2.write_text(
            "\n".join(v2_lines + [",".join(m2_l99_collapsed), ",".join(m2_l099_healthy)]) + "\n",
            encoding="utf-8",
        )
        expect_gate_failure("28_dup_numeric_loss_099", lambda: check_results_dir(cand_res), "Duplicate key row")
        cand_v2.write_text(orig_v2_csv, encoding="utf-8")
        passed.append("28_normalized_numeric_loss_duplicate_rejected")

        # Case 29: R44-P2-4 — Strict exact `.gnu.version_d` section matching in audit_isa.py rejects `.gnu.version_d.extra`
        import importlib.util
        audit_spec = importlib.util.spec_from_file_location("audit_isa_mod", repo_root / "tests/audit_isa.py")
        if audit_spec is None or audit_spec.loader is None:
            raise GateFailure("Could not load tests/audit_isa.py for self-test 29")
        audit_mod = importlib.util.module_from_spec(audit_spec)
        audit_spec.loader.exec_module(audit_mod)
        good_ver = (
            "Version definition section '.gnu.version_d' contains 2 entries:\n"
            "  000000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: libserval.so.1\n"
            "  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: SERVAL_1.0\n"
        )
        ok_has, ok_cnt, ok_bad = audit_mod.parse_verdef_readelf_output(good_ver)
        if not (ok_has and ok_cnt == 1 and not ok_bad):
            raise GateFailure(f"Expected valid .gnu.version_d parse, got {(ok_has, ok_cnt, ok_bad)}")
        bad_extra_ver = good_ver.replace("'.gnu.version_d'", "'.gnu.version_d.extra'")
        b_has, b_cnt, b_bad = audit_mod.parse_verdef_readelf_output(bad_extra_ver)
        if b_has or b_cnt != 0 or "section:.gnu.version_d.extra" not in b_bad:
            raise GateFailure(f"Failed to reject .gnu.version_d.extra: {(b_has, b_cnt, b_bad)}")
        bad_sym_hdr = good_ver.replace("Version definition section", "Version symbols section")
        s_has, s_cnt, _s_bad = audit_mod.parse_verdef_readelf_output(bad_sym_hdr)
        if s_has or s_cnt != 0:
            raise GateFailure(f"Failed to reject non-definition section heading: {(s_has, s_cnt)}")
        passed.append("29_exact_gnu_version_d_section_name_enforced")

    return passed


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Serval fail-closed Spec-Anchor & Performance Gate")
    ap.add_argument("--self-test", action="store_true", help="Run 29 positive & negative fail-closed self-tests")
    ap.add_argument("--check-source", nargs="?", const=".", metavar="REPO_ROOT", help="Audit source Spec Anchor")
    ap.add_argument("--check-build", metavar="BUILD_DIR", help="Audit hooks-off shared build, ABI, stack & sections")
    ap.add_argument("--baseline-build", metavar="BASE_BUILD_DIR", help="Baseline build for static/PMU insn & A/B parity")
    ap.add_argument("--run-ab", action="store_true", help="Run paired interleaved ABBA microbenchmark vs --baseline-build")
    ap.add_argument("--ab-rounds", type=int, default=5, help="Paired ABBA rounds per suite (default: 5)")
    ap.add_argument("--ab-cpu", type=int, default=58, help="CPU core to pin paired A/B runs via taskset (-1 to disable)")
    ap.add_argument("--ab-max-regression-pct", type=float, default=DEFAULT_AB_MAX_REGRESSION_PCT)
    ap.add_argument("--max-insn-drift-pct", type=float, default=DEFAULT_MAX_INSN_DRIFT_PCT)
    ap.add_argument("--require-pmu", action="store_true", help="Fail closed if Linux PMU instructions:u is blocked")
    ap.add_argument("--results-dir", metavar="DIR", help="Validate canonical results/*.csv directory")
    ap.add_argument("--baseline-dir", metavar="DIR", help="Pinned baseline results/*.csv directory")
    ap.add_argument("--candidate-dir", metavar="DIR", help="Candidate results/*.csv directory")
    ap.add_argument("--max-noise-pct", type=float, default=FROZEN_MAX_NOISE_PCT)
    args = ap.parse_args(argv)

    script_repo_root = Path(__file__).resolve().parent.parent
    ran_any = False

    try:
        if not math.isfinite(args.max_noise_pct) or not (0.0 <= args.max_noise_pct <= FROZEN_MAX_NOISE_PCT):
            raise GateFailure(
                f"Invalid --max-noise-pct={args.max_noise_pct!r}: must be finite and within [0.0, {FROZEN_MAX_NOISE_PCT:.1f}]"
            )
        if not math.isfinite(args.max_insn_drift_pct) or args.max_insn_drift_pct < 0.0:
            raise GateFailure(f"Invalid --max-insn-drift-pct={args.max_insn_drift_pct!r}")
        if not math.isfinite(args.ab_max_regression_pct) or args.ab_max_regression_pct < 0.0:
            raise GateFailure(f"Invalid --ab-max-regression-pct={args.ab_max_regression_pct!r}")
        if args.self_test:
            ran_any = True
            tests = run_self_tests(script_repo_root)
            print(f"[PASS] --self-test: {len(tests)}/{len(tests)} positive & negative fail-closed gates passed")

        if args.check_source is not None:
            ran_any = True
            root = Path(args.check_source).resolve()
            for note in check_source_tree(root):
                print(f"[PASS] --check-source: {note}")

        if args.results_dir is not None:
            ran_any = True
            for note in check_results_dir(Path(args.results_dir).resolve()):
                print(f"[PASS] --results-dir: {note}")

        if args.baseline_dir is not None or args.candidate_dir is not None:
            if not args.baseline_dir or not args.candidate_dir:
                raise GateFailure("Both --baseline-dir and --candidate-dir must be provided together")
            ran_any = True
            for note in compare_results_dirs(
                Path(args.baseline_dir).resolve(),
                Path(args.candidate_dir).resolve(),
                args.max_noise_pct,
            ):
                print(f"[PASS] --compare-results: {note}")

        if args.check_build is not None:
            ran_any = True
            bdir = Path(args.check_build).resolve()
            base_bdir = Path(args.baseline_build).resolve() if args.baseline_build else None
            for note in check_build_dir(
                script_repo_root,
                bdir,
                baseline_build=base_bdir,
                require_pmu=args.require_pmu,
                run_ab=args.run_ab,
                ab_rounds=args.ab_rounds,
                ab_cpu=args.ab_cpu,
                max_insn_drift_pct=args.max_insn_drift_pct,
                ab_max_regression_pct=args.ab_max_regression_pct,
            ):
                print(f"[PASS] --check-build: {note}")

        if not ran_any:
            # Default invocation with no flags validates live repo source + results/*.csv
            for note in check_source_tree(script_repo_root):
                print(f"[PASS] --check-source: {note}")
            for note in check_results_dir(script_repo_root / "results"):
                print(f"[PASS] --results-dir: {note}")

    except GateFailure as exc:
        print(f"[FAIL] verify_perf_gates.py: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
