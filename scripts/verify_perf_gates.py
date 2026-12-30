#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Fail-closed Performance Non-Regression, ISA/ABI/Stack & Spec-Anchor Gate for Unified Serval.

Mechanically enforces AGENTS.md Section 3 (Spec Fidelity, Performance Non-Regression & Release Gates):
  1. `--self-test`:
       Runs deterministic in-memory positive & negative self-tests proving seeded
       instruction-count, paired-A/B throughput, M2-DEC stack-usage (> 1,824 B),
       UEP stack-usage (>= 4,096 B), library stack-usage (> 12,288 B),
       .text (<= 1.5 MB) / .rodata (<= 320 KB) budgets, exact 21-symbol SERVAL_1.0 ABI,
       strict single-block `src/serval.map` & `.gnu.version_d` section matching,
       banned 0x11B / block-fountain / legacy v1-v2-cheetah_rateless / exception / RTTI symbols,
       hot-path heap allocations, dead or drifted 17-op v2_stream kernel-dispatch slots,
       nullptr or drifted 9-slot KernelTable bindings, missing documented-engine callers
       (R4, Cauchy overflow, M2-DEC, T32 renewal, Priority UEP + GF8->GF32 promotion),
       deleted CSV rows, duplicate/malformed CSV headers, unverified CSV rows,
       pinned historical portability L99 exemptions, normalized duplicate numeric/decimal keys,
       >5% CSV regressions, and <0.70x L99 loss cliffs all FAIL CLOSED.
  2. `--check-source [repo_root]`:
       Enforces AGENTS.md Repo Spec Anchor synchronization, 21-symbol SERVAL_1.0 manifest
       equality across `include/serval/serval.h`, `cmake/c_api.cmake`, and `src/serval.map`,
       0 banned legacy/fountain/0x11B/exception/RTTI symbols, 0 hot-path heap allocations,
       exact 9 KernelTable slots across all 8 ISA TUs with 0 nullptr bindings, exact 17
       live dispatch_* slots in v2_stream_kernels_dispatch.hpp, and >= 1 production caller
       in src/ for every documented engine & fastpath.
  3. `--check-build <build_dir>` (and optional `--baseline-build <base_dir>`):
       - Invokes `tests/audit_isa.py --build-dir <build_dir> --hooks-off --require-shared --check-linked-elfs`
         and verifies `21/21` `SERVAL_1.0` exports and complete `libserval.a`.
       - Verifies compiled object relocation/symbol reachability from `serval_c.cpp.o` to all
         unified backends (`R4` + Cauchy overflow, `M2-DEC`, `T32`, `UEP`).
       - Enforces `-fstack-usage <= 1,824 B` across `*m2_dec*.su`, `< 4,096 B` across `*uep_stream*.su`,
         and `<= 12,288 B` across all compiled library `.su` files.
       - Enforces `.text <= 1,500,000 B` and `.rodata <= 320,000 B` on `libserval.so`.
       - Enforces static SIMD-leaf instruction parity, dynamic PMU `instructions:u` parity,
         and paired interleaved ABBA throughput non-regression vs `--baseline-build`.
  4. `--results-dir <dir>` / `--baseline-dir <base> --candidate-dir <cand>`:
       Validates all 3 mandatory `0x11D` benchmark CSVs (`serval_v2_benchmarks.csv`,
       `r4_stage3_multi_isa_sr_ab.csv`, and `r4_stage1_sfu_multistream.csv`) with per-engine
       matrix coverage, active L99/L10 tail-cliff checks, and zero loosened performance floors.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

FROZEN_MAX_NOISE_PCT = 5.0
FROZEN_LOSS_CLIFF_MIN_RATIO = 0.70
M2_DEC_MAX_STACK_BYTES_EXCLUSIVE = 1825       # Tightened unified M2-DEC bound: <= 1,824 B
UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE = 4096   # Strictly < 4,096 B on uep_stream.cpp
ALL_TU_MAX_STACK_BYTES_EXCLUSIVE = 12289      # <= 12,288 B across all library TUs
EXPECTED_ABI_EXPORTS = 21
EXPECTED_KERNEL_TABLE_SLOTS = 9
EXPECTED_STREAM_DISPATCH_OPS = 17
DEFAULT_TEXT_MAX_BYTES = 1_500_000            # Unified reachable x86/ARM64 .text <= 1.5 MB
DEFAULT_RODATA_MAX_BYTES = 320_000
DEFAULT_MAX_INSN_DRIFT_PCT = 0.5
FROZEN_MAX_INSN_DRIFT_CEILING_PCT = 2.0
DEFAULT_AB_MAX_REGRESSION_PCT = 2.0
FROZEN_MAX_AB_REGRESSION_CEILING_PCT = 5.0
FROZEN_MAX_SECTION_GROWTH_BYTES = 0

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
    "r4_stage3_multi_isa_sr_ab.csv": (
        "enc_ws_bytes",
        "dec_ws_bytes",
        "p50_us",
        "p95_us",
        "p99_us",
        "p999_us",
    ),
    "r4_stage1_sfu_multistream.csv": (
        "enc_ws_bytes",
        "dec_ws_bytes",
        "p50_us",
        "p95_us",
        "p99_us",
        "p999_us",
    ),
}

CANONICAL_CSV_ALLOWED_STATUSES: Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]] = {
    "serval_v2_benchmarks.csv": (frozenset({""}), frozenset()),
    "r4_stage3_multi_isa_sr_ab.csv": (frozenset({""}), frozenset()),
    "r4_stage1_sfu_multistream.csv": (frozenset({""}), frozenset()),
}

CANONICAL_CSV_INT_KEY_COLS: Dict[str, FrozenSet[str]] = {
    "serval_v2_benchmarks.csv": frozenset({"K", "W", "S", "loss", "reorder", "cadence", "burst", "threads"}),
    "r4_stage3_multi_isa_sr_ab.csv": frozenset({"threads", "streams_per_thread", "total_concurrent_streams"}),
    "r4_stage1_sfu_multistream.csv": frozenset({"threads", "streams_per_thread", "total_concurrent_streams"}),
}

CANONICAL_CSV_DECIMAL_KEY_COLS: Dict[str, FrozenSet[str]] = {
    "serval_v2_benchmarks.csv": frozenset(),
    "r4_stage3_multi_isa_sr_ab.csv": frozenset(),
    "r4_stage1_sfu_multistream.csv": frozenset(),
}

# Explicit Archive-to-Unified (SERVAL_1.0) Row Mapping (Design §17.2 / P0-01):
#   - 100% of active unified suites & engines are mandatory & fail-closed.
#   - Only documented retired historical suites / tournament SR engines may be omitted
#     in refreshed unified CSVs (never active m2, r4, t32, or active UEP rows!).
ACTIVE_UNIFIED_V2_SUITES: FrozenSet[str] = frozenset({"m2", "r4", "t32"})
RETIRED_ARCHIVE_V2_SUITES: FrozenSet[str] = frozenset({
    "b32_heavy", "cauchy32", "cauchy_small", "p32", "pc", "t64",
})
ACTIVE_UNIFIED_UEP_ENGINES: FrozenSet[str] = frozenset({
    "V2_STREAM_R4",
    "V2_STREAM_R4_FullSlot1204",
    "V2_UEP_GF16_M3",
    "V2_UEP_GF8_M1_Schur",
    "V2_UEP_GF8_M1_Schur_FullScope",
})
RETIRED_ARCHIVE_UEP_ENGINES: FrozenSet[str] = frozenset({
    "V2_UEP_GF32_M4",
    "V2_UEP_GF8_JeffReid_SR4",
    "V2_UEP_GF8_JeffReid_SR4_HFirst",
    "V2_UEP_GF8_JeffReid_SR6",
    "V2_UEP_GF8_JeffReid_SR6_MatchedK24",
})

_V2_BLOCK_REQ_COLS: FrozenSet[str] = frozenset({
    "suite", "isa", "K", "S", "loss",
    "enc_gbs", "dec_gbs", "enc_p50_us", "dec_p50_us", "dec_p99_us",
    "dec_cyc_per_pkt", "ws_bytes", "logical_ram_bytes", "ram_ratio", "verified",
})
V2_SUITE_REQUIRED_COLS: Dict[str, FrozenSet[str]] = {
    "b32_heavy": _V2_BLOCK_REQ_COLS,
    "cauchy32": _V2_BLOCK_REQ_COLS,
    "cauchy_small": _V2_BLOCK_REQ_COLS,
    "p32": _V2_BLOCK_REQ_COLS,
    "pc": _V2_BLOCK_REQ_COLS,
    "m2": frozenset({
        "suite", "isa", "W", "S", "loss", "reorder",
        "dec_gbs", "add_src_p50_ns", "add_rep_p50_ns", "enc_ws", "dec_ws", "verified",
    }),
    "r4": frozenset({
        "suite", "isa", "W", "S", "cadence",
        "combined_ns", "emit_p50_ns", "emit_p99_ns", "enc_ws", "verified",
    }),
    "t32": frozenset({
        "suite", "isa", "W", "S", "burst",
        "emit_p50_ns", "emit_p99_ns", "dec_rep_p50_ns", "enc_ws", "dec_ws", "verified",
    }),
    "t64": frozenset({
        "suite", "isa", "W", "S", "burst",
        "emit_p50_ns", "emit_p99_ns", "dec_rep_p50_ns", "enc_ws", "dec_ws", "verified",
    }),
}

ALLOWED_BOUNDED_SU_QUALIFIERS: FrozenSet[str] = frozenset({
    "static",
    "dynamic,bounded",
})

STUDENT_T_975: Dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
    26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
}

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

CANONICAL_CSV_WORKLOAD_COLS: Dict[str, Tuple[str, ...]] = {
    "serval_v2_benchmarks.csv": (),
    "r4_stage3_multi_isa_sr_ab.csv": ("verified_pkts",),
    "r4_stage1_sfu_multistream.csv": ("verified_pkts",),
}

CANONICAL_CSV_META_COLS: Dict[str, Tuple[str, ...]] = {
    "serval_v2_benchmarks.csv": ("verified",),
    "r4_stage3_multi_isa_sr_ab.csv": ("ci95_offered_GBps", "git_sha", "bin_sha256"),
    "r4_stage1_sfu_multistream.csv": ("ci95_offered_GBps", "git_sha", "bin_sha256"),
}

CANONICAL_CSV_OPTIONAL_KEY_COLS: Dict[str, Tuple[str, ...]] = {
    "serval_v2_benchmarks.csv": ("threads", "cache_regime"),
}

ALLOWED_CACHE_REGIMES: FrozenSet[str] = frozenset({
    "L1_L2_warm",
    "LLC_warm_8x",
    "Cold_SFU_32x",
})

CANONICAL_CSV_SPECS: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        "serval_v2_benchmarks.csv",
        ("suite", "isa", "K", "W", "S", "loss", "reorder", "cadence", "burst", "threads", "cache_regime"),
        ("suite", "isa", "S", "verified"),
        ("enc_gbs", "dec_gbs"),
    ),
)

UEP_MANDATORY_CSV_SPECS: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        "r4_stage3_multi_isa_sr_ab.csv",
        ("engine", "operation", "cache_regime", "threads", "streams_per_thread", "total_concurrent_streams", "isa"),
        ("engine", "operation", "cache_regime", "threads", "offered_media_GBps", "wire_GBps", "p50_us", "p99_us", "isa"),
        ("offered_media_GBps", "mean_offered_GBps", "recovered_media_GBps", "wire_GBps"),
    ),
    (
        "r4_stage1_sfu_multistream.csv",
        ("engine", "operation", "cache_regime", "threads", "streams_per_thread", "total_concurrent_streams", "isa"),
        ("engine", "operation", "cache_regime", "threads", "offered_media_GBps", "wire_GBps", "p50_us", "p99_us", "isa"),
        ("offered_media_GBps", "mean_offered_GBps", "recovered_media_GBps", "wire_GBps"),
    ),
)

BANNED_V2_0X11B_RE = re.compile(r"\b0[xX]0*11[bB](?:[uUlL]+)?\b")
BANNED_FOUNTAIN_RE = re.compile(
    r"\b(?:mode1_fountain|fountain_block_encode|fountain_block_decode|lt_luby_degree_sample)\b"
)
BANNED_EXC_RTTI_RE = re.compile(r"\b(?:throw|try|catch|dynamic_cast|typeid)\b")
BANNED_LEGACY_API_RE = re.compile(
    r"\b(?:cheetah_rateless|serval_stream_v2_|serval_stream_encoder|serval_stream_decoder|"
    r"SERVAL_C_API|serval_v2_options_t|t64_encoder_|t64_decoder_)\b"
)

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

ACTIVE_ENGINE_OBJECT_SUFFIXES: Tuple[str, ...] = (
    "src/internal/v2_stream/r4_stream.cpp.o",
    "src/internal/v2_stream/m2_dec.cpp.o",
    "src/internal/v2_stream/t32_stream.cpp.o",
    "src/internal/v2_stream/uep_stream.cpp.o",
)

X86_SIMD_LEAF_OBJECT_SUFFIXES: Tuple[str, ...] = (
    "src/internal/kernels/kernels_avx512_gfni.cpp.o",
    "src/internal/kernels/kernels_avx2_gfni.cpp.o",
    "src/internal/v2_stream/v2_stream_avx512.cpp.o",
    "src/internal/v2_stream/v2_stream_avx2.cpp.o",
    "src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp.o",
    "src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp.o",
    "src/internal/v2_stream/v2_stream_uep_avx512_gfni.cpp.o",
    "src/internal/v2_stream/v2_stream_uep_avx2_gfni.cpp.o",
)

ARM64_SIMD_LEAF_OBJECT_SUFFIXES: Tuple[str, ...] = (
    "src/internal/kernels/kernels_neon.cpp.o",
    "src/internal/v2_stream/v2_stream_neon.cpp.o",
)

ARM64_OPTIONAL_SHA3_LEAF_OBJECT_SUFFIXES: Tuple[str, ...] = (
    "src/internal/kernels/kernels_neon_sha3.cpp.o",
    "src/internal/v2_stream/v2_stream_neon_sha3.cpp.o",
)


class GateFailure(RuntimeError):
    """Raised when any fail-closed verification check fails."""


def _default_cpuset_safe_cpu() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = sorted(os.sched_getaffinity(0))
            if aff:
                return 2 if 2 in aff else aff[0]
        except OSError:
            pass
    return 0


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


def strip_comments_only(src: str) -> str:
    """Strip C/C++ comments while preserving string/char literals and line numbers."""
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
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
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
            m_elif = re.match(r"^\s*#\s*elif\b(.*)$", line)
            if re.match(r"^\s*#\s*else\b", line) or (m_elif and m_elif.group(1).strip() != "0"):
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


def _load_audit_isa_module(repo_root: Path):
    audit_py = repo_root / "tests" / "audit_isa.py"
    if not audit_py.is_file():
        return None
    spec = importlib.util.spec_from_file_location("audit_isa_mod", audit_py)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 2. Source Spec-Anchor Audit (`--check-source`)
# ---------------------------------------------------------------------------


def check_source_tree(repo_root: Path) -> List[str]:
    """Verify AGENTS.md Spec Anchor, 21-symbol manifest, banned symbols, zero hot allocs, and callers."""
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
    m_sec = re.search(
        r"###\s+Repo Spec Anchor.*?(?=###\s+Mandatory Anti-Regression Rules)",
        agents_txt,
        re.DOTALL,
    )
    if not m_sec:
        raise GateFailure("AGENTS.md missing structured '### Repo Spec Anchor' subsection before Mandatory Rules")
    anchor_body = m_sec.group(0)
    for label_cl, pat_cl in (
        ("0x11D", r"\b0x11D\b"),
        ("ARMv8.0-A", r"\bARMv8\.0-A\b"),
        ("R4", r"\bR4\b"),
        ("M2-DEC", r"\bM2-DEC\b"),
        ("T32", r"\bT32\b"),
        ("UEP", r"\bUEP\b"),
        ("Cauchy", r"\bCauchy\b"),
        ("21-symbol SERVAL_1.0 C99 ABI", r"\bexact\s+`?21`?-symbol\s+`?SERVAL_1\.0`?\s+C99\s+ABI\b"),
        ("SERVAL_1.0", r"\bSERVAL_1\.0\b"),
        ("audit_isa.py command", r"audit_isa\.py --hooks-off --require-shared --check-linked-elfs"),
        ("block-fountain", r"\bblock-fountain\b"),
        ("hot-path heap allocations", r"hot-path heap allocations"),
        ("%zmm", r"%zmm\b"),
        ("results/*.csv", r"results/\*\.csv"),
    ):
        if not re.search(pat_cl, anchor_body):
            raise GateFailure(f"AGENTS.md Repo Spec Anchor subsection missing required clause: {label_cl!r}")
    if "<= 5%" not in agents_txt or "L99 >= 0.70x" not in agents_txt:
        raise GateFailure("AGENTS.md Mandatory Rules missing pinned <= 5% noise and L99 >= 0.70x floor clauses")
    notes.append("AGENTS.md Spec Anchor & 5 Mandatory Rules verified")

    inc_dir = repo_root / "include"
    src_dir = repo_root / "src"
    if not inc_dir.is_dir() or not src_dir.is_dir():
        raise GateFailure(f"Missing include/ or src/ under {repo_root}")

    for legacy_path in (
        inc_dir / "serval" / "serval_c.h",
        inc_dir / "cheetah_rateless.hpp",
        inc_dir / "cheetah_rateless",
    ):
        if legacy_path.exists():
            raise GateFailure(f"Forbidden legacy header path present: {legacy_path}")

    # Verify 21-symbol SERVAL_1.0 manifest parity across serval.h, cmake/c_api.cmake, and src/serval.map
    audit_mod = _load_audit_isa_module(repo_root)
    if audit_mod is not None and (repo_root / "cmake" / "c_api.cmake").is_file():
        try:
            h_syms = audit_mod.parse_header_c_exports(inc_dir / "serval" / "serval.h")
            c_syms = audit_mod.parse_cmake_c_manifest(repo_root / "cmake" / "c_api.cmake")
            m_syms = audit_mod.parse_version_script_manifest(src_dir / "serval.map")
        except RuntimeError as exc:
            raise GateFailure(f"SERVAL_1.0 {EXPECTED_ABI_EXPORTS}-symbol manifest check failed: {exc}") from exc
        if not (len(h_syms) == EXPECTED_ABI_EXPORTS and h_syms == c_syms == m_syms):
            raise GateFailure(
                f"SERVAL_1.0 manifest mismatch across serval.h ({len(h_syms)}), "
                f"c_api.cmake ({len(c_syms)}), and serval.map ({len(m_syms)})"
            )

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

        # 3. Zero 0x11B polynomial literals anywhere in include/ or src/
        m_11b = BANNED_V2_0X11B_RE.search(code)
        if m_11b:
            raise GateFailure(f"Banned 0x11B polynomial literal {m_11b.group(0)!r} in {rel}")

        # 4. Zero legacy v1 / cheetah_rateless / T64 API or type identifiers in include/ or src/
        m_leg = BANNED_LEGACY_API_RE.search(code)
        if m_leg:
            raise GateFailure(f"Banned legacy symbol {m_leg.group(0)!r} in {rel}")

        # 5. Zero hot-path heap allocations in SIMD leaves, streaming engines, and C ABI entrypoints
        is_hot_leaf = (
            rel.startswith("src/internal/kernels/kernels_")
            or rel.startswith("src/internal/v2_stream/")
            or rel.startswith("src/internal/v2_common/")
            or rel == "src/serval_c.cpp"
        )
        if is_hot_leaf and p.suffix in (".cpp", ".hpp", ".h"):
            for label, pat in HOT_ALLOC_PATTERNS:
                m_alloc = pat.search(code)
                if m_alloc:
                    raise GateFailure(
                        f"Hot-path allocation ({label}: {m_alloc.group(0).strip()!r}) in {rel}"
                    )

    # 6. Verify exact 9 KernelTable slots have 0 nullptr bindings across all 8 ISA TUs
    kh_path = repo_root / "src/internal/kernels/kernels.hpp"
    if not kh_path.is_file():
        raise GateFailure("Missing src/internal/kernels/kernels.hpp")
    kh_clean = cleaned[kh_path]
    kt_slots = [s for s in re.findall(r"\bX\s*\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)", kh_clean) if s != "slot"]
    if len(kt_slots) != EXPECTED_KERNEL_TABLE_SLOTS:
        raise GateFailure(
            f"Expected exact {EXPECTED_KERNEL_TABLE_SLOTS} KernelTable slots in kernels.hpp, found {len(kt_slots)}"
        )
    isa_kernel_tus = sorted((repo_root / "src/internal/kernels").glob("kernels_*.cpp"))
    isa_table_tus = [p for p in isa_kernel_tus if p.name != "kernels_dispatch.cpp"]
    if len(isa_table_tus) != 9:
        raise GateFailure(f"Expected 9 ISA kernel TUs, found {len(isa_table_tus)}")
    for p in isa_table_tus:
        rel = p.relative_to(repo_root).as_posix()
        active_with_strings = strip_if0_blocks(strip_comments_only(p.read_text(encoding="utf-8")))
        tbl_matches = list(
            re.finditer(r"constexpr\s+KernelTable\s+[a-zA-Z0-9_]+\s*(?:=\s*)?\{([^}]*)\}", active_with_strings, re.DOTALL)
        )
        if not tbl_matches:
            raise GateFailure(f"Missing constexpr KernelTable initializer in {rel}")
        for m_tbl in tbl_matches:
            raw_entries = [e.strip() for e in m_tbl.group(1).split(",") if e.strip()]
            if len(raw_entries) != len(kt_slots) + 2:
                raise GateFailure(
                    f"Incomplete KernelTable initializer in {rel}: got {len(raw_entries)} entries, expected {len(kt_slots) + 2}"
                )
            for slot_i, slot_expr in enumerate(raw_entries[2:]):
                if (
                    re.search(r"\b(?:nullptr|NULL)\b", slot_expr)
                    or re.fullmatch(r"(?:\([^)]*\)\s*)*0[xX]?0*[uUlL]*", slot_expr)
                    or not re.fullmatch(r"&?[a-zA-Z_][a-zA-Z0-9_:]*", slot_expr)
                ):
                    raise GateFailure(
                        f"Nullptr slot (zero/invalid) binding at index {slot_i} ({slot_expr!r}) inside KernelTable initializer in {rel}"
                    )

    # 7. Verify exact 17 dispatch_* slots in v2_stream_kernels_dispatch.hpp with 0 dead slots
    v2_disp_hdr = repo_root / "src/internal/v2_stream/v2_stream_kernels_dispatch.hpp"
    if not v2_disp_hdr.is_file():
        raise GateFailure("Missing src/internal/v2_stream/v2_stream_kernels_dispatch.hpp")
    dispatch_fns = re.findall(
        r"\bstatic\s+inline\s+void\s+(dispatch_[a-zA-Z0-9_]+)\s*\(",
        cleaned[v2_disp_hdr],
    )
    if len(dispatch_fns) != EXPECTED_STREAM_DISPATCH_OPS:
        raise GateFailure(
            f"Expected exact {EXPECTED_STREAM_DISPATCH_OPS} dispatch_* ops in v2_stream_kernels_dispatch.hpp, "
            f"found {len(dispatch_fns)}"
        )
    non_disp_srcs = [
        code for p, code in cleaned.items()
        if p.is_relative_to(src_dir)
        and p.suffix == ".cpp"
    ]
    for fn in dispatch_fns:
        call_re = re.compile(r"\b" + re.escape(fn) + r"\s*\(")
        if not any(call_re.search(c) for c in non_disp_srcs):
            raise GateFailure(f"Dead v2_stream kernel dispatch slot with 0 production callers: {fn}")

    # 8. Verify >= 1 non-defining production caller in src/ for every documented engine & fastpath
    src_cpp_by_name: Dict[str, str] = {
        p.name: code for p, code in cleaned.items() if p.is_relative_to(src_dir) and p.suffix == ".cpp"
    }
    required_callers: Tuple[Tuple[str, re.Pattern[str], FrozenSet[str]], ...] = (
        ("Rolling R4 r4_encoder_create", re.compile(r"\br4_encoder_create\s*\("), frozenset({"r4_stream.cpp"})),
        ("Rolling R4 r4_encoder_emit_repair", re.compile(r"\br4_encoder_emit_repair\s*\("), frozenset({"r4_stream.cpp"})),
        ("Overflow Cauchy r4_encoder_emit_cauchy_overflow", re.compile(r"\br4_encoder_emit_cauchy_overflow\s*\("), frozenset({"r4_stream.cpp"})),
        ("M2-DEC m2_decoder_create", re.compile(r"\bm2_decoder_create\s*\("), frozenset({"m2_dec.cpp"})),
        ("M2-DEC m2_decoder_add_repair", re.compile(r"\bm2_decoder_add_repair\s*\("), frozenset({"m2_dec.cpp"})),
        ("M2-DEC m2_decoder_flush_horizon", re.compile(r"\bm2_decoder_flush_horizon\s*\("), frozenset({"m2_dec.cpp"})),
        ("Tiny T32 t32_encoder_emit_next_repair", re.compile(r"\bt32_encoder_emit_next_repair\s*\("), frozenset({"t32_stream.cpp"})),
        ("Tiny T32 t32_decoder_add_repair_wire", re.compile(r"\bt32_decoder_add_repair_wire\s*\("), frozenset({"t32_stream.cpp"})),
        ("Priority UEP uep_encoder_emit_request", re.compile(r"\buep_encoder_emit_request\s*\("), frozenset({"uep_stream.cpp"})),
        ("Priority UEP uep_decoder_add_repair_wire", re.compile(r"\buep_decoder_add_repair_wire\s*\("), frozenset({"uep_stream.cpp"})),
        ("Planar SIMD dispatch_stream_mul_add_gf32_1src", re.compile(r"\bdispatch_stream_mul_add_gf32_1src\s*\("), frozenset()),
        ("R4 moments r4_row_moments", re.compile(r"\br4_row_moments\s*\("), frozenset({"v2_primitives.cpp"})),
    )
    for label, pat, exclude_names in required_callers:
        caller_corpus = "\n".join(
            code for fname_k, code in src_cpp_by_name.items() if fname_k not in exclude_names
        )
        if not pat.search(caller_corpus):
            raise GateFailure(f"Documented engine/fastpath has 0 production callers in src/: {label}")

    # Verify intra-TU GF8->GF32 promotion has both definition and >= 1 call inside uep_stream.cpp
    uep_code = src_cpp_by_name.get("uep_stream.cpp", "")
    if len(re.findall(r"\bpromote_uep_decoder_gf8_to_gf32\s*\(", uep_code)) < 2:
        raise GateFailure("Documented Priority UEP GF8->GF32 promotion has 0 production callers in uep_stream.cpp")

    notes.append(
        f"Source clean ({len(cpp_files)} files, {len(isa_table_tus)} ISA tables x {len(kt_slots)} slots, "
        f"{len(dispatch_fns)}/{EXPECTED_STREAM_DISPATCH_OPS} stream dispatch slots live, 21/21 SERVAL_1.0 ABI)"
    )
    return notes


# ---------------------------------------------------------------------------
# 3. Stack Usage, ELF Sections, Instruction Parity & Paired A/B (`--check-build`)
# ---------------------------------------------------------------------------


def parse_su_lines(su_text: str, source_label: str = "<su>") -> List[Tuple[str, int, str]]:
    """Parse GCC/Clang `-fstack-usage` `.su` output strictly into `(func_loc, frame_bytes, qualifier)`."""
    entries: List[Tuple[str, int, str]] = []
    for lineno, raw in enumerate(su_text.splitlines(), 1):
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise GateFailure(f"Malformed .su entry at {source_label}:{lineno}: {raw!r}")
        func_loc = parts[0].strip()
        if not func_loc:
            raise GateFailure(f"Empty function identifier in .su entry at {source_label}:{lineno}: {raw!r}")
        size_tok = parts[1].strip()
        if not re.fullmatch(r"\d+", size_tok):
            raise GateFailure(f"Invalid/negative stack byte count at {source_label}:{lineno}: {parts[1]!r}")
        frame_bytes = int(size_tok, 10)
        qual = parts[2].strip()
        if qual not in ALLOWED_BOUNDED_SU_QUALIFIERS:
            raise GateFailure(
                f"Unbounded or unrecognized .su stack qualifier {qual!r} at {source_label}:{lineno} "
                f"(allowed bounded qualifiers: {sorted(ALLOWED_BOUNDED_SU_QUALIFIERS)})"
            )
        entries.append((func_loc, frame_bytes, qual))
    return entries


def check_m2_dec_stack_usage(
    su_files: Sequence[Path],
    max_bytes_exclusive: int = M2_DEC_MAX_STACK_BYTES_EXCLUSIVE,
    label: str = "M2-DEC",
) -> Tuple[int, str]:
    """Fail closed if no `.su` file exists, any entry is unbounded/malformed, or any frame >= max_bytes_exclusive."""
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
            if qual not in ALLOWED_BOUNDED_SU_QUALIFIERS:
                raise GateFailure(f"Unbounded dynamic stack allocation in {label}: {fn} ({b} B, {qual})")
            if b < 0:
                raise GateFailure(f"Negative stack frame {b} B in {label}: {fn}")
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
    enforce_zero_growth: bool = False,
    max_growth_bytes: int = 0,
) -> str:
    if ".text" not in secs or ".rodata" not in secs:
        raise GateFailure(f"ELF section map missing .text or .rodata: {secs}")
    text_b = secs[".text"]
    ro_b = secs[".rodata"]
    if text_b <= 0 or ro_b <= 0:
        raise GateFailure(f"Invalid non-positive candidate ELF section size: {secs}")
    if text_b > max_text:
        raise GateFailure(f"libserval.so .text {text_b} B exceeds budget {max_text} B")
    if ro_b > max_rodata:
        raise GateFailure(f"libserval.so .rodata {ro_b} B exceeds budget {max_rodata} B")
    if baseline_secs is not None:
        if ".text" not in baseline_secs or ".rodata" not in baseline_secs:
            raise GateFailure(f"Baseline ELF section map missing .text or .rodata: {baseline_secs}")
        b_text = baseline_secs[".text"]
        b_ro = baseline_secs[".rodata"]
        if b_text <= 0 or b_ro <= 0:
            raise GateFailure(f"Invalid non-positive baseline ELF section size: {baseline_secs}")
        if enforce_zero_growth:
            if max_growth_bytes < 0 or max_growth_bytes > FROZEN_MAX_SECTION_GROWTH_BYTES:
                raise GateFailure(
                    f"Invalid max_growth_bytes={max_growth_bytes!r}: zero-growth gate requires [0, {FROZEN_MAX_SECTION_GROWTH_BYTES}]"
                )
            if text_b - b_text > max_growth_bytes:
                raise GateFailure(
                    f"Build .text grew by +{text_b - b_text} B vs baseline ({b_text} -> {text_b} B) "
                    f"exceeding +{max_growth_bytes} B zero-growth limit"
                )
            if ro_b - b_ro > max_growth_bytes:
                raise GateFailure(
                    f"Build .rodata grew by +{ro_b - b_ro} B vs baseline ({b_ro} -> {ro_b} B) "
                    f"exceeding +{max_growth_bytes} B zero-growth limit"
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
                cnt = int(float(val_s))
            except ValueError as exc:
                raise GateFailure(f"Unparseable perf stat count in {raw!r}") from exc
            if cnt <= 0:
                raise GateFailure(f"Non-positive perf stat instruction count {cnt} in {raw!r}")
            return cnt
    raise GateFailure(f"No instructions event found in perf stat output: {perf_stderr!r}")


def compare_instruction_counts(
    base_insns: Dict[str, int],
    cand_insns: Dict[str, int],
    max_drift_pct: float = DEFAULT_MAX_INSN_DRIFT_PCT,
) -> List[str]:
    if not math.isfinite(max_drift_pct) or not (0.0 <= max_drift_pct <= FROZEN_MAX_INSN_DRIFT_CEILING_PCT):
        raise GateFailure(
            f"Invalid max_drift_pct={max_drift_pct!r}: must be within [0.0, {FROZEN_MAX_INSN_DRIFT_CEILING_PCT:.1f}]"
        )
    if not base_insns:
        raise GateFailure("Empty baseline instruction count map")
    notes: List[str] = []
    for key, b_val in sorted(base_insns.items()):
        if key not in cand_insns:
            raise GateFailure(f"Candidate missing instruction-parity target {key!r}")
        c_val = cand_insns[key]
        if b_val <= 0:
            raise GateFailure(f"Invalid baseline instruction count {b_val} for {key!r}")
        if c_val <= 0:
            raise GateFailure(f"Invalid candidate instruction count {c_val} for {key!r}")
        drift_pct = 100.0 * (c_val - b_val) / float(b_val)
        if drift_pct > max_drift_pct:
            raise GateFailure(
                f"Instruction count regression on {key}: baseline={b_val}, candidate={c_val} "
                f"(+{drift_pct:.3f}% > +{max_drift_pct:.3f}% max)"
            )
        notes.append(f"{key}: {b_val} -> {c_val} ({drift_pct:+.3f}%)")
    return notes


def _resolve_objdump_for_elf(obj_path: Path) -> str:
    hdr = subprocess.run(["readelf", "-h", str(obj_path)], capture_output=True, text=True, check=True).stdout
    if "AArch64" in hdr:
        for cand in ("aarch64-linux-gnu-objdump", "llvm-objdump", "objdump"):
            if shutil.which(cand):
                return cand
    return shutil.which("objdump") or shutil.which("llvm-objdump") or "objdump"


def count_objdump_instructions(obj_path: Path) -> int:
    objdump_bin = _resolve_objdump_for_elf(obj_path)
    proc = subprocess.run(
        [objdump_bin, "-d", "--no-show-raw-insn", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    insn_re = re.compile(r"^\s*[0-9a-fA-F]+:\s+\S")
    return sum(1 for line in proc.stdout.splitlines() if insn_re.match(line))


def _resolve_lib_obj_root(build_dir: Path) -> Path:
    for cand_name in ("serval.dir", "cheetah_rateless.dir"):
        p = build_dir / "CMakeFiles" / cand_name
        if p.is_dir():
            return p
    raise GateFailure(f"Missing CMakeFiles/{{serval,cheetah_rateless}}.dir under {build_dir}")


def _locate_obj_with_fallback(base: Path, suffix: str) -> Optional[Path]:
    obj = base / suffix
    if obj.is_file():
        return obj
    alt = base / suffix.replace("src/internal/", "src/")
    if alt.is_file():
        return alt
    return None


def collect_parity_object_insns(build_dir: Path) -> Dict[str, int]:
    """Collect active engine TUs + architecture-appropriate (x86-64 or ARM64) SIMD leaf instruction counts."""
    out: Dict[str, int] = {}
    base = _resolve_lib_obj_root(build_dir)
    for suffix in ACTIVE_ENGINE_OBJECT_SUFFIXES:
        obj = _locate_obj_with_fallback(base, suffix)
        if obj is None:
            raise GateFailure(f"Missing active engine object file {base / suffix}")
        out[Path(suffix).name] = count_objdump_instructions(obj)

    has_x86 = _locate_obj_with_fallback(base, X86_SIMD_LEAF_OBJECT_SUFFIXES[0]) is not None
    has_arm64 = _locate_obj_with_fallback(base, ARM64_SIMD_LEAF_OBJECT_SUFFIXES[0]) is not None
    if not has_x86 and not has_arm64:
        raise GateFailure(f"Build {build_dir} missing both x86-64 and ARM64 SIMD leaf objects for instruction parity")

    if has_x86:
        for suffix in X86_SIMD_LEAF_OBJECT_SUFFIXES:
            obj = _locate_obj_with_fallback(base, suffix)
            if obj is None:
                raise GateFailure(f"Missing x86-64 SIMD leaf object file {base / suffix}")
            out[Path(suffix).name] = count_objdump_instructions(obj)
    else:
        for suffix in ARM64_SIMD_LEAF_OBJECT_SUFFIXES:
            obj = _locate_obj_with_fallback(base, suffix)
            if obj is None:
                raise GateFailure(f"Missing ARM64 NEON leaf object file {base / suffix}")
            out[Path(suffix).name] = count_objdump_instructions(obj)
        for suffix in ARM64_OPTIONAL_SHA3_LEAF_OBJECT_SUFFIXES:
            obj = _locate_obj_with_fallback(base, suffix)
            if obj is not None:
                out[Path(suffix).name] = count_objdump_instructions(obj)
    return out


def verify_compiled_backend_reachability(repo_root: Path, build_dir: Path) -> str:
    """Verify 2-hop compiled relocation edges: serval_c.cpp.o -> all 4 active engines -> all 17 v2_stream leaf ops."""
    base = _resolve_lib_obj_root(build_dir)
    c_obj = base / "src/serval_c.cpp.o"
    if not c_obj.is_file():
        raise GateFailure(f"Missing compiled C ABI object {c_obj} for reachability check")
    nm_bin = shutil.which("nm") or shutil.which("aarch64-linux-gnu-nm") or shutil.which("llvm-nm") or "nm"
    nm_u = subprocess.run([nm_bin, "-C", "-u", str(c_obj)], capture_output=True, text=True, check=True).stdout
    required_edges = (
        "r4_encoder_create",
        "r4_encoder_emit_repair",
        "r4_encoder_emit_cauchy_overflow",
        "m2_decoder_create",
        "m2_decoder_add_repair",
        "m2_decoder_flush_horizon",
        "t32_encoder_create",
        "t32_encoder_emit_next_repair",
        "t32_decoder_add_repair_wire",
        "uep_encoder_create",
        "uep_encoder_emit_request",
        "uep_decoder_add_repair_wire",
    )
    missing = [sym for sym in required_edges if sym not in nm_u]
    if missing:
        raise GateFailure(f"Compiled serval_c.cpp.o missing relocation edge(s) to unified backends: {missing}")

    disp_hdr = repo_root / "src/internal/v2_stream/v2_stream_kernels_dispatch.hpp"
    disp_txt = strip_if0_blocks(strip_comments_and_strings(disp_hdr.read_text(encoding="utf-8")))
    op_bases = re.findall(r"\bstatic\s+inline\s+void\s+dispatch_([a-zA-Z0-9_]+)\s*\(", disp_txt)
    if len(op_bases) != EXPECTED_STREAM_DISPATCH_OPS:
        raise GateFailure(
            f"Expected {EXPECTED_STREAM_DISPATCH_OPS} dispatch_* ops in {disp_hdr}, parsed {len(op_bases)}"
        )

    engine_u_parts: List[str] = []
    for suffix in ACTIVE_ENGINE_OBJECT_SUFFIXES:
        e_obj = _locate_obj_with_fallback(base, suffix)
        if e_obj is None:
            raise GateFailure(f"Missing compiled active engine object {base / suffix}")
        engine_u_parts.append(
            subprocess.run([nm_bin, "-C", "-u", str(e_obj)], capture_output=True, text=True, check=True).stdout
        )
    engine_u_all = "\n".join(engine_u_parts)
    dead_compiled_ops = [op for op in op_bases if f"{op}_scalar" not in engine_u_all]
    if dead_compiled_ops:
        raise GateFailure(
            f"Compiled active engine objects have 0 relocation edges to v2_stream leaf op(s): {dead_compiled_ops}"
        )
    return (
        f"compiled 2-hop relocation reachability verified "
        f"({len(required_edges)}/{len(required_edges)} C-ABI->engine edges, "
        f"{len(op_bases)}/{EXPECTED_STREAM_DISPATCH_OPS} engine->v2_stream leaf ops)"
    )


def _student_t_975(df: int) -> float:
    if df <= 0:
        raise GateFailure(f"Invalid degrees of freedom df={df}")
    if df in STUDENT_T_975:
        return STUDENT_T_975[df]
    z = 1.959963984540054
    return z + (z ** 3 + z) / (4.0 * df) + (5.0 * z ** 5 + 16.0 * z ** 3 + 3.0 * z) / (96.0 * df * df)


def evaluate_paired_ab_samples(
    label: str,
    base_gbs: Sequence[float],
    cand_gbs: Sequence[float],
    max_regression_pct: float = DEFAULT_AB_MAX_REGRESSION_PCT,
) -> str:
    """Evaluate paired ABBA throughput ratios (`cand_i / base_i`) with paired median/GM gate and 95% Student's t CI."""
    if not math.isfinite(max_regression_pct) or not (0.0 <= max_regression_pct <= FROZEN_MAX_AB_REGRESSION_CEILING_PCT):
        raise GateFailure(f"Invalid max_regression_pct={max_regression_pct!r}: must be within [0.0, {FROZEN_MAX_AB_REGRESSION_CEILING_PCT:.1f}]")
    if len(base_gbs) != len(cand_gbs) or len(base_gbs) < 3:
        raise GateFailure(f"Paired A/B {label} requires >= 3 matched pairs, got {len(base_gbs)}")
    ratios: List[float] = []
    log_ratios: List[float] = []
    for b, c in zip(base_gbs, cand_gbs):
        if not (math.isfinite(b) and math.isfinite(c)) or b <= 0.0 or c <= 0.0:
            raise GateFailure(f"Non-positive throughput sample in {label}: base={b}, cand={c}")
        r = c / b
        ratios.append(r)
        log_ratios.append(math.log(r))
    n = len(log_ratios)
    df = n - 1
    mean_lr = statistics.mean(log_ratios)
    sd_lr = statistics.stdev(log_ratios) if n > 1 else 0.0
    t_crit = _student_t_975(df)
    half_ci = t_crit * sd_lr / math.sqrt(n)
    med_ratio = statistics.median(ratios)
    gm_ratio = math.exp(mean_lr)
    paired_med_delta_pct = 100.0 * (med_ratio - 1.0)
    paired_gm_delta_pct = 100.0 * (gm_ratio - 1.0)
    lcb_pct = 100.0 * (math.exp(mean_lr - half_ci) - 1.0)
    ucb_pct = 100.0 * (math.exp(mean_lr + half_ci) - 1.0)
    med_b = statistics.median(base_gbs)
    med_c = statistics.median(cand_gbs)
    marginal_med_delta_pct = 100.0 * (med_c - med_b) / med_b
    tol_floor = -(max_regression_pct + 1e-9)
    if (
        paired_med_delta_pct < tol_floor
        or paired_gm_delta_pct < tol_floor
        or marginal_med_delta_pct < tol_floor
    ):
        raise GateFailure(
            f"Paired A/B median regression on {label}: base_med={med_b:.4f} GB/s, cand_med={med_c:.4f} GB/s "
            f"(paired_med={paired_med_delta_pct:+.2f}%, paired_gm={paired_gm_delta_pct:+.2f}%, "
            f"marginal_med={marginal_med_delta_pct:+.2f}% < -{max_regression_pct:.2f}%, "
            f"95% t-CI[df={df}] [{lcb_pct:+.2f}%, {ucb_pct:+.2f}%])"
        )
    return (
        f"{label}: base_med={med_b:.4f} GB/s, cand_med={med_c:.4f} GB/s "
        f"(paired_med={paired_med_delta_pct:+.2f}%, paired_gm={paired_gm_delta_pct:+.2f}%, "
        f"marginal_med={marginal_med_delta_pct:+.2f}%, "
        f"95% t-CI[df={df}] [{lcb_pct:+.2f}%, {ucb_pct:+.2f}%])"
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


BENCH_WORK_VOLUME_KEYS: Tuple[str, ...] = (
    "suite",
    "W",
    "S",
    "loss",
    "reorder",
    "cadence",
    "burst",
    "rollovers_done",
    "emits",
    "add_total",
    "late_rx_n",
    "lost",
    "lost_recovered",
    "lost_unrecovered",
    "popped",
    "add_src_n",
    "add_rep_n",
    "pop_n",
    "t32_wire_bytes_emitted",
    "len_mix_mask",
    "verified",
)


def extract_bench_work_signature(stdout_txt: str) -> Dict[str, str]:
    """Extract deterministic work-volume & verification counters from bench_serval stdout."""
    for raw in stdout_txt.splitlines():
        line = raw.strip()
        if not line or line.startswith("["):
            continue
        if "suite=" in line and "verified=" in line:
            kv = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
            sig = {k: kv[k] for k in BENCH_WORK_VOLUME_KEYS if k in kv}
            if not sig or "suite" not in sig or "verified" not in sig:
                break
            return sig
    raise GateFailure(f"Could not extract benchmark work signature from stdout: {stdout_txt!r}")


def assert_matching_bench_work(label: str, base_stdout: str, cand_stdout: str) -> None:
    """Fail closed if baseline and candidate benchmark invocations executed unequal work."""
    b_sig = extract_bench_work_signature(base_stdout)
    c_sig = extract_bench_work_signature(cand_stdout)
    # Require identical present work-volume keys and values across both runs
    all_keys = sorted(set(b_sig) | set(c_sig))
    mismatches = [
        f"{k}: base={b_sig.get(k, '<missing>')!r} vs cand={c_sig.get(k, '<missing>')!r}"
        for k in all_keys
        if b_sig.get(k) != c_sig.get(k)
    ]
    if mismatches:
        raise GateFailure(
            f"Unequal benchmark invocation work on {label} ({', '.join(mismatches)}); "
            f"use the same harness revision and flags across both libraries"
        )


def _bench_dynamically_links_serval_so(bench_bin: Path) -> bool:
    readelf_bin = shutil.which("readelf") or shutil.which("aarch64-linux-gnu-readelf") or "readelf"
    try:
        proc = subprocess.run([readelf_bin, "-d", str(bench_bin)], capture_output=True, text=True, check=True)
    except Exception:
        return False
    return bool(re.search(r"Shared library:\s*\[libserval\.so(?:\.[0-9]+)*\]", proc.stdout))


def _prepare_same_harness_invocation(
    baseline_build: Path,
    cand_build: Path,
    cand_bin: Path,
) -> Tuple[Path, Dict[str, str], Path, Dict[str, str]]:
    """Require driving BOTH libraries through the identical dynamically linked candidate harness via LD_PRELOAD."""
    base_so_list = sorted(p for p in baseline_build.glob("libserval.so*") if not p.is_symlink() and p.is_file())
    cand_so_list = sorted(p for p in cand_build.glob("libserval.so*") if not p.is_symlink() and p.is_file())
    if not base_so_list:
        raise GateFailure(
            f"Common-harness parity requires shared libserval.so* in baseline build {baseline_build}"
        )
    if not cand_so_list:
        raise GateFailure(
            f"Common-harness parity requires shared libserval.so* in candidate build {cand_build}"
        )
    if not _bench_dynamically_links_serval_so(cand_bin):
        raise GateFailure(
            f"Common-harness parity requires candidate {cand_bin} dynamically linked to libserval.so "
            f"(refusing separate-executable fallback across harness revisions)"
        )
    base_env = dict(os.environ)
    cand_env = dict(os.environ)
    base_ld = str(baseline_build.resolve())
    cand_ld = str(cand_build.resolve())
    old_ld = os.environ.get("LD_LIBRARY_PATH", "")
    base_env["LD_LIBRARY_PATH"] = f"{base_ld}:{old_ld}" if old_ld else base_ld
    cand_env["LD_LIBRARY_PATH"] = f"{cand_ld}:{old_ld}" if old_ld else cand_ld
    base_env["LD_PRELOAD"] = str(base_so_list[0].resolve())
    cand_env["LD_PRELOAD"] = str(cand_so_list[0].resolve())
    return cand_bin, base_env, cand_bin, cand_env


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
    ab_cpu: int = 2,
    max_insn_drift_pct: float = DEFAULT_MAX_INSN_DRIFT_PCT,
    ab_max_regression_pct: float = DEFAULT_AB_MAX_REGRESSION_PCT,
) -> List[str]:
    notes: List[str] = []
    if not build_dir.is_dir():
        raise GateFailure(f"Build directory does not exist: {build_dir}")

    # 1. Invoke tests/audit_isa.py --hooks-off --require-shared --check-linked-elfs (+ bench_serval if built)
    audit_py = repo_root / "tests/audit_isa.py"
    if not audit_py.is_file():
        raise GateFailure(f"Missing {audit_py}")
    audit_cmd = [
        sys.executable,
        "-B",
        str(audit_py),
        "--build-dir",
        str(build_dir),
        "--hooks-off",
        "--require-shared",
        "--check-linked-elfs",
    ]
    cand_bench_elf = build_dir / "bench_serval"
    if cand_bench_elf.is_file():
        audit_cmd.extend(["--linked-elf", str(cand_bench_elf)])
    proc_isa = subprocess.run(
        audit_cmd,
        capture_output=True,
        text=True,
    )
    if proc_isa.returncode != 0:
        raise GateFailure(
            f"audit_isa.py failed (rc={proc_isa.returncode}):\n{proc_isa.stdout}\n{proc_isa.stderr}"
        )
    exports_n = parse_audit_isa_abi_count(proc_isa.stdout, EXPECTED_ABI_EXPORTS)
    notes.append(f"audit_isa.py clean ({exports_n}/{EXPECTED_ABI_EXPORTS} SERVAL_1.0 exports)")

    # 2. Verify 2-hop compiled relocation reachability (serval_c -> 4 engines -> 17 v2_stream leaf ops)
    notes.append(verify_compiled_backend_reachability(repo_root, build_dir))

    # 3. Enforce M2-DEC <= 1824 B, UEP < 4096 B, and ALL library TUs <= 12288 B
    su_files = sorted(build_dir.rglob("*m2_dec*.su"))
    worst_stack, _worst_fn = check_m2_dec_stack_usage(su_files, M2_DEC_MAX_STACK_BYTES_EXCLUSIVE)
    notes.append(f"M2-DEC stack frame max={worst_stack} B < {M2_DEC_MAX_STACK_BYTES_EXCLUSIVE} B (<= 1824 B)")

    uep_su_files = sorted(build_dir.rglob("*uep_stream*.su"))
    worst_uep_stack, _worst_uep_fn = check_m2_dec_stack_usage(
        uep_su_files, UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE, label="UEP-STREAM"
    )
    notes.append(f"UEP-STREAM stack frame max={worst_uep_stack} B < {UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE} B")

    all_lib_su: List[Path] = []
    for tgt_d in ("serval.dir", "serval_shared.dir"):
        td = build_dir / "CMakeFiles" / tgt_d
        if td.is_dir():
            all_lib_su.extend(sorted(td.rglob("*.su")))
    worst_all_stack, worst_all_fn = check_m2_dec_stack_usage(
        all_lib_su, ALL_TU_MAX_STACK_BYTES_EXCLUSIVE, label="ALL-LIB-TUS"
    )
    notes.append(
        f"ALL-LIB-TUS stack frame max={worst_all_stack} B <= {ALL_TU_MAX_STACK_BYTES_EXCLUSIVE - 1} B ({worst_all_fn})"
    )

    # 4. Enforce .text / .rodata budgets on libserval.so
    so_candidates = sorted(p for p in build_dir.glob("libserval.so*") if not p.is_symlink() and p.is_file())
    if not so_candidates:
        raise GateFailure(f"No real libserval.so* binary found in {build_dir}")
    size_bin = shutil.which("size") or shutil.which("aarch64-linux-gnu-size") or shutil.which("llvm-size") or "size"
    proc_sz = subprocess.run([size_bin, "-A", str(so_candidates[0])], capture_output=True, text=True, check=True)
    cand_secs = parse_elf_sections_size_a(proc_sz.stdout)
    base_secs: Optional[Dict[str, int]] = None
    if baseline_build is not None:
        base_so = sorted(p for p in baseline_build.glob("libserval.so*") if not p.is_symlink() and p.is_file())
        if not base_so:
            raise GateFailure(f"No real libserval.so* binary found in baseline {baseline_build}")
        proc_bsz = subprocess.run([size_bin, "-A", str(base_so[0])], capture_output=True, text=True, check=True)
        base_secs = parse_elf_sections_size_a(proc_bsz.stdout)
    sec_note = check_section_budgets(
        cand_secs,
        baseline_secs=base_secs,
        enforce_zero_growth=(base_secs is not None),
        max_growth_bytes=FROZEN_MAX_SECTION_GROWTH_BYTES,
    )
    if base_secs is not None and ".text" in base_secs:
        notes.append(
            f"ELF sections clean ({sec_note}; baseline .text={base_secs['.text']} B -> {cand_secs['.text']} B, "
            f".rodata={base_secs['.rodata']} B -> {cand_secs['.rodata']} B, max_growth=+0 B)"
        )
    else:
        notes.append(f"ELF sections clean ({sec_note})")

    # 5. Static active-engine + arch SIMD-leaf & PMU instruction parity + Paired ABBA vs baseline_build
    has_pmu = pmu_instructions_available()
    if require_pmu and not has_pmu:
        raise GateFailure("Hardware PMU instructions:u unavailable (perf_event_paranoid > 2) with --require-pmu")

    def _locate_bench_bin(bdir: Path) -> Optional[Path]:
        for bname in ("bench_serval", "bench_serval_v2"):
            p = bdir / bname
            if p.is_file():
                return p
        return None

    if baseline_build is not None:
        base_obj_insns = collect_parity_object_insns(baseline_build)
        cand_obj_insns = collect_parity_object_insns(build_dir)
        insn_notes = compare_instruction_counts(base_obj_insns, cand_obj_insns, max_insn_drift_pct)
        notes.append(f"Static active-engine & SIMD-leaf instruction parity PASS ({len(insn_notes)} TUs)")

        if has_pmu:
            cand_bin = _locate_bench_bin(build_dir)
            if cand_bin is None:
                raise GateFailure("Missing bench_serval in candidate build for PMU parity")
            b_exe, b_env, c_exe, c_env = _prepare_same_harness_invocation(
                baseline_build, build_dir, cand_bin
            )
            workloads = {
                "v2_r4": ["--suite", "r4", "--w", "1024", "--s", "1408", "--loss", "10", "--cadence", "4", "--warmup", "0", "--reps", "3"],
                "v2_m2": ["--suite", "m2", "--w", "128", "--s", "1408", "--loss", "10", "--reorder", "0", "--warmup", "0", "--reps", "3"],
                "v2_t32": ["--suite", "t32", "--w", "64", "--s", "64", "--burst", "2", "--warmup", "0", "--reps", "3"],
            }
            pmu_base: Dict[str, int] = {}
            pmu_cand: Dict[str, int] = {}
            for wname, wargs in workloads.items():
                for tag_v, exe_v, env_v in (("baseline", b_exe, b_env), ("candidate", c_exe, c_env)):
                    ver_proc = subprocess.run(
                        [str(exe_v), *wargs, "--smoke"],
                        capture_output=True,
                        text=True,
                        env=env_v,
                        check=True,
                    )
                    if "verified=1" not in ver_proc.stdout:
                        raise GateFailure(f"{tag_v.capitalize()} pre-PMU verification failed on {wname}: {ver_proc.stdout!r}")
                pmu_args = [*wargs, "--no-verify"]
                pb = subprocess.run(
                    ["perf", "stat", "-e", "instructions:u", "-x,", str(b_exe), *pmu_args],
                    capture_output=True,
                    text=True,
                    env=b_env,
                    check=True,
                )
                pc = subprocess.run(
                    ["perf", "stat", "-e", "instructions:u", "-x,", str(c_exe), *pmu_args],
                    capture_output=True,
                    text=True,
                    env=c_env,
                    check=True,
                )
                assert_matching_bench_work(f"PMU:{wname}", pb.stdout, pc.stdout)
                pmu_base[wname] = parse_perf_stat_instructions_csv(pb.stderr)
                pmu_cand[wname] = parse_perf_stat_instructions_csv(pc.stderr)
            compare_instruction_counts(pmu_base, pmu_cand, max_insn_drift_pct)
            notes.append("Dynamic PMU instructions:u parity PASS (same-harness pure-engine --no-verify: v2_r4, v2_m2, v2_t32)")

        if run_ab:
            cand_bin = _locate_bench_bin(build_dir)
            if cand_bin is None:
                raise GateFailure("Missing bench_serval in candidate build for --run-ab paired shootout")
            b_exe, b_env, c_exe, c_env = _prepare_same_harness_invocation(
                baseline_build, build_dir, cand_bin
            )
            ab_workloads = (
                ("v2_r4_W1024_S1408", ["--suite", "r4", "--w", "1024", "--s", "1408", "--loss", "10", "--cadence", "4", "--warmup", "2", "--reps", "15"]),
                ("v2_m2_W128_S1408", ["--suite", "m2", "--w", "128", "--s", "1408", "--loss", "10", "--reorder", "0", "--warmup", "3", "--reps", "35"]),
                ("v2_t32_W64_S64", ["--suite", "t32", "--w", "64", "--s", "64", "--burst", "2", "--warmup", "3", "--reps", "35"]),
            )
            for wname, wargs in ab_workloads:
                b_samples: List[float] = []
                c_samples: List[float] = []
                for r in range(ab_rounds):
                    pair_specs = (
                        ((b_exe, b_env, b_samples), (c_exe, c_env, c_samples))
                        if (r % 2 == 0)
                        else ((c_exe, c_env, c_samples), (b_exe, b_env, b_samples))
                    )
                    round_outs: Dict[int, str] = {}
                    for idx_p, (exe, env_p, bucket) in enumerate(pair_specs):
                        cmd_prefix = ["taskset", "-c", str(ab_cpu)] if (ab_cpu >= 0 and shutil.which("taskset")) else []
                        proc = subprocess.run([*cmd_prefix, str(exe), *wargs], capture_output=True, text=True, env=env_p, check=True)
                        round_outs[idx_p] = proc.stdout
                        bucket.append(parse_bench_v2_gbs(proc.stdout))
                    b_out = round_outs[0] if (r % 2 == 0) else round_outs[1]
                    c_out = round_outs[1] if (r % 2 == 0) else round_outs[0]
                    assert_matching_bench_work(f"AB:{wname}", b_out, c_out)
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
    workload_cols = CANONICAL_CSV_WORKLOAD_COLS.get(fname, ())
    meta_cols = CANONICAL_CSV_META_COLS.get(fname, ())
    opt_keys = frozenset(CANONICAL_CSV_OPTIONAL_KEY_COLS.get(fname, ()))
    return (
        (frozenset(key_cols) - opt_keys)
        | frozenset(workload_cols)
        | frozenset(meta_cols)
        | frozenset(tput_cols)
        | frozenset(lat_cols_base)
    )


def load_csv_rows(
    csv_path: Path,
    required_cols: Sequence[str],
    expected_schema_cols: Optional[FrozenSet[str]] = None,
    optional_schema_cols: FrozenSet[str] = frozenset(),
) -> List[Dict[str, str]]:
    """Parse canonical CSV strictly via `csv.reader`, rejecting duplicate/blank headers,
    unregistered or missing registered schema columns, and any row width mismatch."""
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
        eff_opt = optional_schema_cols | frozenset(CANONICAL_CSV_OPTIONAL_KEY_COLS.get(csv_path.name, ()))
        if expected_schema_cols is not None:
            unregistered = sorted(hdr_set - (expected_schema_cols | eff_opt))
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


def _canonicalize_decimal_token(raw_val: str, ctx: str) -> str:
    """Context-independent exact canonicalization of finite non-negative decimals."""
    val = (raw_val or "").strip()
    if not re.fullmatch(r"[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", val):
        raise GateFailure(f"Non-decimal key token {raw_val!r} at {ctx}")
    try:
        dec = Decimal(val)
    except InvalidOperation as exc:
        raise GateFailure(f"Non-decimal key token {raw_val!r} at {ctx}") from exc
    if not dec.is_finite() or dec < 0:
        raise GateFailure(f"Invalid/non-finite decimal key token {raw_val!r} at {ctx}")
    tup = dec.as_tuple()
    if not isinstance(tup.exponent, int):
        raise GateFailure(f"Non-finite decimal exponent {raw_val!r} at {ctx}")
    digs = list(tup.digits)
    exp = tup.exponent
    while digs and digs[0] == 0:
        digs.pop(0)
    if not digs:
        return "0"
    while len(digs) > 1 and digs[-1] == 0:
        digs.pop()
        exp += 1
    if exp < -1000 or exp > 1000 or len(digs) > 1000:
        raise GateFailure(f"Out-of-range decimal key representation {raw_val!r} at {ctx}")
    dstr = "".join(str(d) for d in digs)
    if exp >= 0:
        return dstr + ("0" * exp)
    pos = len(dstr) + exp
    if pos > 0:
        return dstr[:pos] + "." + dstr[pos:]
    return "0." + ("0" * (-pos)) + dstr


def _canonicalize_key_token(fname: str, col: str, raw_val: str, row_idx: int) -> str:
    val = (raw_val or "").strip()
    if not val:
        return ""
    if col in CANONICAL_CSV_INT_KEY_COLS.get(fname, frozenset()):
        if not re.match(r"^[+]?\d+$", val):
            raise GateFailure(f"Non-integer key token {col}={raw_val!r} at {fname} row {row_idx}")
        return str(int(val, 10))
    if col in CANONICAL_CSV_DECIMAL_KEY_COLS.get(fname, frozenset()):
        return _canonicalize_decimal_token(val, f"{fname} row {row_idx} col {col}")
    return val


def _canonicalize_workload_value(fname: str, col: str, raw_val: str, row_idx: int) -> str:
    val = (raw_val or "").strip()
    if re.fullmatch(r"[+]?\d+", val):
        return str(int(val, 10))
    return val


def _canonical_row_key(
    fname: str,
    key_cols: Sequence[str],
    row: Dict[str, str],
    row_idx: int,
) -> Tuple[str, ...]:
    opt_cols = CANONICAL_CSV_OPTIONAL_KEY_COLS.get(fname, ())
    toks: List[str] = []
    for col in key_cols:
        if col in opt_cols and col not in row:
            toks.append("1" if col == "threads" else "L1_L2_warm")
            continue
        raw_v = row.get(col, "")
        if col in opt_cols and not (raw_v or "").strip():
            raise GateFailure(f"Blank primary-key column {col!r} at {fname} row {row_idx}")
        ctok = _canonicalize_key_token(fname, col, raw_v, row_idx)
        if col == "threads":
            if not ctok or int(ctok, 10) <= 0:
                raise GateFailure(f"Invalid non-positive threads={raw_v!r} at {fname} row {row_idx}")
        elif col == "cache_regime":
            if ctok not in ALLOWED_CACHE_REGIMES:
                raise GateFailure(
                    f"Unrecognized cache_regime={raw_v!r} at {fname} row {row_idx} "
                    f"(allowed: {sorted(ALLOWED_CACHE_REGIMES)})"
                )
        toks.append(ctok)
    return tuple(toks)


def _validate_row_status_and_verified(
    fname: str,
    row: Dict[str, str],
    row_idx: int,
) -> Tuple[str, bool]:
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
    if fname in ("r4_stage3_multi_isa_sr_ab.csv", "r4_stage1_sfu_multistream.csv"):
        op = (row.get("operation") or "").strip()
        try:
            ver_pkts = int((row.get("verified_pkts") or "-1").strip())
        except ValueError as exc:
            raise GateFailure(f"Non-integer verified_pkts at {fname} row {row_idx}") from exc
        if op == "Encode":
            if ver_pkts != 0:
                raise GateFailure(f"{fname} Encode row {row_idx} expected verified_pkts=0, got {ver_pkts}")
        elif ver_pkts <= 0:
            raise GateFailure(f"{fname} {op} row {row_idx} has non-positive verified_pkts={ver_pkts}")
    return st, is_active


def _expected_zero_metric_columns(
    fname: str,
    row: Dict[str, str],
    row_idx: int,
) -> FrozenSet[str]:
    if fname in ("r4_stage3_multi_isa_sr_ab.csv", "r4_stage1_sfu_multistream.csv"):
        op = (row.get("operation") or "").strip()
        if op == "Encode":
            return frozenset({"recovered_media_GBps"})
        if op in ("Decode", "SFU_Relay"):
            return frozenset()
        raise GateFailure(f"Unregistered operation={op!r} in {fname} row {row_idx}")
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


def _is_retired_archive_row(fname: str, row: Dict[str, str], row_idx: int) -> bool:
    """Classify a CSV row as active unified vs retired archive using the explicit frozen mapping."""
    if fname == "serval_v2_benchmarks.csv":
        suite = (row.get("suite") or "").strip()
        if suite in ACTIVE_UNIFIED_V2_SUITES:
            return False
        if suite in RETIRED_ARCHIVE_V2_SUITES:
            return True
        raise GateFailure(f"Unclassified suite={suite!r} at {fname} row {row_idx}")
    if fname in ("r4_stage3_multi_isa_sr_ab.csv", "r4_stage1_sfu_multistream.csv"):
        eng = (row.get("engine") or "").strip()
        if eng in ACTIVE_UNIFIED_UEP_ENGINES:
            return False
        if eng in RETIRED_ARCHIVE_UEP_ENGINES:
            return True
        raise GateFailure(f"Unclassified engine={eng!r} at {fname} row {row_idx}")
    return False


def _resolve_active_csv_specs(
    results_dir: Path,
) -> List[Tuple[Path, str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]]:
    """Resolve ALL mandatory canonical 0x11D Serval CSVs (never silently omitting UEP/MT/cold CSVs!)."""
    specs: List[Tuple[Path, str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = []
    for fname, key_cols, req_cols, tput_cols in CANONICAL_CSV_SPECS:
        cpath = results_dir / fname
        if not cpath.is_file():
            raise GateFailure(f"Missing mandatory canonical benchmark CSV: {cpath}")
        specs.append((cpath, fname, key_cols, req_cols, tput_cols))
    for uep_fname, uep_keys, uep_req, uep_tput in UEP_MANDATORY_CSV_SPECS:
        if (results_dir / uep_fname).is_file():
            specs.append((results_dir / uep_fname, uep_fname, uep_keys, uep_req, uep_tput))
        else:
            sib = results_dir.parent / "simulations" / "uep_eval" / "results" / uep_fname
            if not sib.is_file():
                raise GateFailure(
                    f"Missing mandatory UEP/multi-thread/cache-regime CSV {uep_fname} "
                    f"(checked {results_dir / uep_fname} and {sib})"
                )
            specs.append((sib, uep_fname, uep_keys, uep_req, uep_tput))
    return specs


REQUIRED_THREAD_CACHE_CELLS: FrozenSet[Tuple[str, str]] = frozenset({
    ("1T", "L1_L2_warm"),
    ("1T", "Cold_SFU_32x"),
    ("MT", "L1_L2_warm"),
    ("MT", "Cold_SFU_32x"),
})
REQUIRED_UEP_OPERATIONS: FrozenSet[str] = frozenset({"Encode", "Decode", "SFU_Relay"})


def check_results_dir(
    results_dir: Path,
    loss_cliff_min_ratio: float = FROZEN_LOSS_CLIFF_MIN_RATIO,
    *,
    allow_historical_baseline: bool = False,
) -> List[str]:
    notes: List[str] = []
    total_rows = 0
    active_verified_rows = 0
    inactive_rows = 0
    checked_loss_pairs = 0
    checked_active_l99_pairs = 0
    checked_active_m2_loss_pairs = 0
    single_point_l99_groups = 0
    saw_retired_rows = False
    seen_active_v2_suites: Set[str] = set()
    seen_active_uep_engines: Set[str] = set()

    # Joint coverage maps (P0-01: never accumulate threads, caches, ops, or ISAs independently!)
    v2_joint_thread_cache: Dict[str, Set[Tuple[str, str]]] = {}
    baseline_sfu_thread_cache: Dict[str, Set[Tuple[str, str]]] = {}
    uep_joint_cell_isas: Dict[Tuple[str, str, str, str], Set[str]] = {}

    v2_suite_windows: Dict[str, Set[str]] = {}
    v2_suite_isas: Dict[str, Set[str]] = {}
    v2_suite_losses: Dict[str, Set[int]] = {}
    v2_suite_reorders: Set[str] = set()
    v2_suite_cadences: Set[str] = set()
    v2_suite_bursts: Set[str] = set()

    resolved_specs = _resolve_active_csv_specs(results_dir)
    for cpath, fname, key_cols, req_cols, tput_cols in resolved_specs:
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
            else:
                inactive_rows += 1

            exp_zeros = _expected_zero_metric_columns(fname, r, idx)
            has_positive_metric = False
            for mc in tput_cols:
                ms = (r.get(mc) or "").strip()
                if ms:
                    mv = _parse_and_validate_metric_cell(
                        fname, idx, mc, ms, mc in exp_zeros, "throughput"
                    )
                    if mv > 0.0:
                        has_positive_metric = True
                elif fname != "serval_v2_benchmarks.csv":
                    raise GateFailure(f"Blank throughput metric {mc} at {fname} row {idx}")
            for mc in lat_cols_base:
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

            if _is_retired_archive_row(fname, r, idx):
                if not allow_historical_baseline:
                    raise GateFailure(
                        f"Retired historical archive row {rk} at {fname} row {idx} is forbidden in candidate results; "
                        f"archive exemptions apply strictly to baseline validation"
                    )
                saw_retired_rows = True
            else:
                if fname == "serval_v2_benchmarks.csv":
                    sn = r["suite"].strip()
                    seen_active_v2_suites.add(sn)
                    v2_suite_isas.setdefault(sn, set()).add(r["isa"].strip())
                    w_tok = _canonicalize_key_token(fname, "W", r.get("W", ""), idx)
                    if w_tok:
                        v2_suite_windows.setdefault(sn, set()).add(w_tok)
                    l_tok = _canonicalize_key_token(fname, "loss", r.get("loss", ""), idx)
                    if l_tok:
                        v2_suite_losses.setdefault(sn, set()).add(int(l_tok, 10))
                    if sn == "m2":
                        v2_suite_reorders.add(_canonicalize_key_token(fname, "reorder", r.get("reorder", ""), idx))
                    elif sn == "r4":
                        v2_suite_cadences.add(_canonicalize_key_token(fname, "cadence", r.get("cadence", ""), idx))
                    elif sn == "t32":
                        v2_suite_bursts.add(_canonicalize_key_token(fname, "burst", r.get("burst", ""), idx))
                    th_tok = "1" if "threads" not in r else _canonicalize_key_token(fname, "threads", r.get("threads", ""), idx)
                    cr_tok = "L1_L2_warm" if "cache_regime" not in r else (r.get("cache_regime") or "").strip()
                    t_bucket = "1T" if int(th_tok, 10) == 1 else "MT"
                    v2_joint_thread_cache.setdefault(sn, set()).add((t_bucket, cr_tok))
                elif fname in ("r4_stage3_multi_isa_sr_ab.csv", "r4_stage1_sfu_multistream.csv"):
                    eng = r["engine"].strip()
                    op = r["operation"].strip()
                    seen_active_uep_engines.add(eng)
                    th_i = int(_canonicalize_key_token(fname, "threads", r.get("threads", ""), idx), 10)
                    t_reg = "1T" if th_i == 1 else "MT"
                    creg = (r.get("cache_regime") or "").strip()
                    isa_tok = r["isa"].strip()
                    if creg and isa_tok:
                        uep_joint_cell_isas.setdefault((eng, op, t_reg, creg), set()).add(isa_tok)
                    # Cross-CSV SFU inheritance is restricted strictly to historical baseline validation!
                    if allow_historical_baseline and eng == "V2_STREAM_R4" and creg:
                        mapped_fam = "r4" if op == "Encode" else ("m2" if op == "Decode" else "")
                        if mapped_fam:
                            baseline_sfu_thread_cache.setdefault(mapped_fam, set()).add((t_reg, creg))

        if fname == "serval_v2_benchmarks.csv":
            for r_idx, r in enumerate(rows, 1):
                sname = (r.get("suite") or "").strip()
                if sname not in V2_SUITE_REQUIRED_COLS:
                    raise GateFailure(
                        f"Unregistered v2 benchmark suite={sname!r} at {fname} row {r_idx} "
                        f"(allowed: {sorted(V2_SUITE_REQUIRED_COLS)})"
                    )
                loss_chk = _canonicalize_key_token(fname, "loss", r.get("loss", ""), r_idx)
                enc_chk = (r.get("enc_gbs") or "").strip()
                dec_chk = (r.get("dec_gbs") or "").strip()
                if loss_chk and not enc_chk and not dec_chk:
                    raise GateFailure(
                        f"Loss-indexed row {r_idx} (loss={loss_chk}) in {fname} missing both enc_gbs and dec_gbs"
                    )
                missing_suite_cols = sorted(
                    c for c in V2_SUITE_REQUIRED_COLS[sname] if not (r.get(c) or "").strip()
                )
                if missing_suite_cols:
                    raise GateFailure(
                        f"Incomplete v2 suite={sname!r} row {r_idx} in {fname}: "
                        f"missing required columns {missing_suite_cols}"
                    )

            by_group: Dict[Tuple[str, ...], Dict[int, Tuple[float, float, float]]] = {}
            for r_idx, r in enumerate(rows, 1):
                loss_s = _canonicalize_key_token(fname, "loss", r.get("loss", ""), r_idx)
                if not loss_s:
                    continue
                enc_s = (r.get("enc_gbs") or "").strip()
                dec_s = (r.get("dec_gbs") or "").strip()
                rep_ns_s = (r.get("add_rep_p50_ns") or "").strip()
                s_bytes = float(_canonicalize_key_token(fname, "S", r.get("S", ""), r_idx))
                rep_tput = (s_bytes / float(rep_ns_s)) if (rep_ns_s and float(rep_ns_s) > 0.0) else 0.0
                th_k = "1" if "threads" not in r else _canonicalize_key_token(fname, "threads", r.get("threads", ""), r_idx)
                cr_k = "L1_L2_warm" if "cache_regime" not in r else (r.get("cache_regime") or "").strip()
                gkey = (
                    r["suite"].strip(),
                    r["isa"].strip(),
                    _canonicalize_key_token(fname, "K", r.get("K", ""), r_idx),
                    _canonicalize_key_token(fname, "W", r.get("W", ""), r_idx),
                    _canonicalize_key_token(fname, "S", r.get("S", ""), r_idx),
                    _canonicalize_key_token(fname, "reorder", r.get("reorder", ""), r_idx),
                    _canonicalize_key_token(fname, "cadence", r.get("cadence", ""), r_idx),
                    _canonicalize_key_token(fname, "burst", r.get("burst", ""), r_idx),
                    th_k,
                    cr_k,
                )
                loss_int = int(loss_s, 10)
                grp_map = by_group.setdefault(gkey, {})
                if loss_int in grp_map:
                    raise GateFailure(f"Duplicate numeric loss={loss_int} in group {gkey} at {fname} row {r_idx}")
                grp_map[loss_int] = (
                    float(enc_s) if enc_s else 0.0,
                    float(dec_s) if dec_s else 0.0,
                    rep_tput,
                )
            for gkey, lmap in by_group.items():
                if gkey[0] == "m2":
                    if 99 in lmap:
                        if 10 not in lmap:
                            raise GateFailure(f"Active m2 L99 group {gkey} missing mandatory L10 reference row")
                        _, _, rep99 = lmap[99]
                        _, _, rep10 = lmap[10]
                        checked_active_l99_pairs += 1
                        checked_loss_pairs += 1
                        if rep99 < loss_cliff_min_ratio * rep10:
                            raise GateFailure(
                                f"Active m2 L99/L10 loss cliff on {gkey}: "
                                f"L99={rep99:.4f} GB/s < {loss_cliff_min_ratio:.2f} * L10={rep10:.4f} GB/s"
                            )
                    if len(lmap) >= 2:
                        sorted_losses = sorted(lmap)
                        for i_lo, lo_l in enumerate(sorted_losses):
                            _, _, rep_lo = lmap[lo_l]
                            if lo_l <= 0 or rep_lo <= 0.0:
                                raise GateFailure(f"Active m2 group {gkey} has non-positive L{lo_l} repair throughput")
                            for hi_l in sorted_losses[i_lo + 1:]:
                                _, _, rep_hi = lmap[hi_l]
                                checked_active_m2_loss_pairs += 1
                                if rep_hi < loss_cliff_min_ratio * rep_lo:
                                    raise GateFailure(
                                        f"Active streaming m2 decode loss cliff on {gkey}: "
                                        f"L{hi_l} rep_tput={rep_hi:.4f} GB/s < "
                                        f"{loss_cliff_min_ratio:.2f} * L{lo_l} rep_tput={rep_lo:.4f} GB/s"
                                    )
                elif 99 in lmap:
                    enc99, dec99, _ = lmap[99]
                    refs_present = [rl for rl in (5, 10, 50) if rl in lmap]
                    if not refs_present:
                        if (
                            allow_historical_baseline
                            and len(lmap) == 1
                            and gkey[:8] in HISTORICAL_PORTABILITY_SINGLE_L99_GROUPS
                        ):
                            single_point_l99_groups += 1
                            continue
                        raise GateFailure(
                            f"L99 group {gkey} (losses={sorted(lmap)}) missing required reference loss in {{5, 10, 50}}"
                        )
                    for ref_loss in refs_present:
                        enc_ref, dec_ref, _ = lmap[ref_loss]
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
            if checked_active_m2_loss_pairs == 0:
                raise GateFailure("serval_v2_benchmarks.csv contains 0 active streaming m2 multi-loss pairs")
            if checked_loss_pairs == 0:
                raise GateFailure("serval_v2_benchmarks.csv contains 0 L99 reference pairs")
            if (not allow_historical_baseline or not saw_retired_rows) and checked_active_l99_pairs == 0:
                raise GateFailure(
                    "Active unified serval_v2_benchmarks.csv missing mandatory active m2 L99/L10 reference pair"
                )

    missing_v2 = sorted(ACTIVE_UNIFIED_V2_SUITES - seen_active_v2_suites)
    if missing_v2:
        raise GateFailure(f"Results matrix missing active unified suite(s): {missing_v2}")
    missing_uep = sorted(ACTIVE_UNIFIED_UEP_ENGINES - seen_active_uep_engines)
    if missing_uep:
        raise GateFailure(f"Results matrix missing active unified UEP/R4 engine(s): {missing_uep}")

    # Enforce per-suite operating-point breadth in serval_v2_benchmarks.csv
    if len(v2_suite_windows.get("m2", set())) < 4 or len(v2_suite_losses.get("m2", set())) < 4 or not ({"0", "16"} <= v2_suite_reorders):
        raise GateFailure(
            f"Incomplete m2 streaming matrix coverage: W={sorted(v2_suite_windows.get('m2', set()))}, "
            f"losses={sorted(v2_suite_losses.get('m2', set()))}, reorders={sorted(v2_suite_reorders)}"
        )
    if len(v2_suite_windows.get("r4", set())) < 4 or not ({"4", "10"} <= v2_suite_cadences):
        raise GateFailure(
            f"Incomplete r4 streaming matrix coverage: W={sorted(v2_suite_windows.get('r4', set()))}, "
            f"cadences={sorted(v2_suite_cadences)}"
        )
    if not ({"1", "2", "3"} <= v2_suite_bursts) or len(v2_suite_isas.get("t32", set())) < 6:
        raise GateFailure(
            f"Incomplete t32 burst/ISA matrix coverage: bursts={sorted(v2_suite_bursts)}, "
            f"isas={sorted(v2_suite_isas.get('t32', set()))}"
        )

    # Enforce full 4D joint (engine x operation x threads_bucket x cache_regime x >=6 ISAs) on all active UEP/R4 engines!
    for uep_eng in sorted(ACTIVE_UNIFIED_UEP_ENGINES):
        for req_op in sorted(REQUIRED_UEP_OPERATIONS):
            for req_tc in sorted(REQUIRED_THREAD_CACHE_CELLS):
                cell_isas = uep_joint_cell_isas.get((uep_eng, req_op, req_tc[0], req_tc[1]), set())
                if len(cell_isas) < 6:
                    raise GateFailure(
                        f"Engine {uep_eng!r} missing joint ({req_op}, {req_tc[0]}, {req_tc[1]}) multi-ISA coverage "
                        f"(expected >= 6 ISAs, saw {len(cell_isas)}: {sorted(cell_isas)})"
                    )

    # Enforce joint 2x2 {(1T, L1_L2_warm), (1T, Cold_SFU_32x), (MT, L1_L2_warm), (MT, Cold_SFU_32x)} on v2 suites!
    # On candidates (not allow_historical_baseline), ALL THREE suites (m2, r4, t32) MUST satisfy all 4 joint cells
    # directly inside serval_v2_benchmarks.csv without inheriting from fixed SFU rows!
    if not allow_historical_baseline or not saw_retired_rows:
        for v2_sn in ("m2", "r4", "t32"):
            seen_tc = v2_joint_thread_cache.get(v2_sn, set())
            missing_tc = sorted(REQUIRED_THREAD_CACHE_CELLS - seen_tc)
            if missing_tc:
                raise GateFailure(
                    f"Suite {v2_sn!r} in serval_v2_benchmarks.csv missing direct joint (threads, cache_regime) cell(s) "
                    f"{missing_tc} (saw {sorted(seen_tc)})"
                )
    else:
        for v2_sn in ("m2", "r4"):
            seen_tc = v2_joint_thread_cache.get(v2_sn, set()) | baseline_sfu_thread_cache.get(v2_sn, set())
            missing_tc = sorted(REQUIRED_THREAD_CACHE_CELLS - seen_tc)
            if missing_tc:
                raise GateFailure(
                    f"Baseline engine {v2_sn!r} missing joint (threads, cache_regime) cell(s) {missing_tc}"
                )

    notes.append(
        f"Validated {len(resolved_specs)} mandatory 0x11D CSV(s) "
        f"({total_rows} total rows: {active_verified_rows} active verified + {inactive_rows} inactive; "
        f"joint per-engine (1T/MT x warm/cold) verified; {checked_active_m2_loss_pairs} active m2 loss pairs + "
        f"{checked_loss_pairs} L99 ref pairs, 0 loss cliffs)"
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
    if not base_dir.is_dir():
        raise GateFailure(f"Baseline results directory does not exist: {base_dir}")
    if not cand_dir.is_dir():
        raise GateFailure(f"Candidate results directory does not exist: {cand_dir}")
    if os.path.samefile(base_dir, cand_dir) or base_dir.resolve() == cand_dir.resolve():
        raise GateFailure(
            f"Refusing self-comparison: baseline ({base_dir}) and candidate ({cand_dir}) refer to the identical directory"
        )

    # Historical exemptions apply strictly to baseline validation; candidate validation is unconditionally active-only!
    check_results_dir(base_dir, allow_historical_baseline=True)
    check_results_dir(cand_dir, allow_historical_baseline=False)

    base_specs = _resolve_active_csv_specs(base_dir)
    cand_by_name = {fn: cp for cp, fn, *_ in _resolve_active_csv_specs(cand_dir)}
    compared_cells = 0
    mapped_retired_rows = 0
    for b_path, fname, key_cols, req_cols, tput_cols in base_specs:
        if fname not in cand_by_name:
            raise GateFailure(f"Candidate results missing required baseline CSV {fname}")
        c_path = cand_by_name[fname]
        if os.path.samefile(b_path, c_path) or b_path.resolve() == c_path.resolve():
            raise GateFailure(
                f"Candidate CSV {c_path} resolves or links to the identical file as baseline CSV {b_path}; "
                f"refusing self-comparison"
            )
        known_cols = _known_schema_columns(fname, key_cols, tput_cols)
        b_rows = load_csv_rows(b_path, req_cols, expected_schema_cols=known_cols)
        c_rows = load_csv_rows(c_path, req_cols, expected_schema_cols=known_cols)
        c_map: Dict[Tuple[str, ...], Tuple[int, Dict[str, str]]] = {}
        for c_idx, cr_item in enumerate(c_rows, 1):
            ck = _canonical_row_key(fname, key_cols, cr_item, c_idx)
            if ck in c_map:
                raise GateFailure(f"Duplicate candidate row key {ck} in {fname}")
            c_map[ck] = (c_idx, cr_item)
        lat_cols_base = CANONICAL_CSV_LATENCY_COLS.get(fname, ())
        for row_i, br in enumerate(b_rows, 1):
            k = _canonical_row_key(fname, key_cols, br, row_i)
            is_retired = _is_retired_archive_row(fname, br, row_i)
            if k not in c_map:
                if is_retired:
                    mapped_retired_rows += 1
                    continue
                raise GateFailure(f"Ratchet violation: deleted active baseline row {k} from {fname}")
            if is_retired:
                raise GateFailure(
                    f"Candidate retained retired historical row {k} in {fname}; candidate CSVs must be active-only"
                )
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

            for wcol in CANONICAL_CSV_WORKLOAD_COLS.get(fname, ()):
                bw = _canonicalize_workload_value(fname, wcol, br.get(wcol, ""), row_i)
                cw = _canonicalize_workload_value(fname, wcol, cr.get(wcol, ""), c_idx)
                if bw != cw:
                    raise GateFailure(
                        f"Workload mismatch on {fname} row {k} column {wcol!r}: base={bw!r}, cand={cw!r}"
                    )

            b_exp_zeros = _expected_zero_metric_columns(fname, br, row_i)
            c_exp_zeros = _expected_zero_metric_columns(fname, cr, c_idx)
            row_compared = 0
            for metric in tput_cols:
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
            for metric in lat_cols_base:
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
    return [f"Baseline vs candidate CSV comparison PASS ({compared_cells} metric cells within {max_noise_pct:.1f}%, {mapped_retired_rows} retired archive rows mapped)"]


# ---------------------------------------------------------------------------
# 5. Deterministic Fail-Closed Self-Test Suite (`--self-test`)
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
    shutil.copytree(src_repo / "cmake", dst_repo / "cmake")
    shutil.copytree(src_repo / "tests", dst_repo / "tests")
    shutil.copytree(src_repo / "results", dst_repo / "results")
    dst_uep = dst_repo / "simulations/uep_eval/results"
    dst_uep.mkdir(parents=True, exist_ok=True)
    for uep_fn in ("r4_stage3_multi_isa_sr_ab.csv", "r4_stage1_sfu_multistream.csv"):
        uep_csv = src_repo / "simulations/uep_eval/results" / uep_fn
        if uep_csv.is_file():
            shutil.copy2(uep_csv, dst_uep / uep_csv.name)


def run_self_tests(repo_root: Path) -> List[str]:
    passed: List[str] = []

    # Case 1: Clean live source, baseline results check, and fail-closed self-comparison rejection
    check_source_tree(repo_root)
    check_results_dir(repo_root / "results", allow_historical_baseline=True)
    expect_gate_failure(
        "01b_same_dir_self_compare_rejected",
        lambda: compare_results_dirs(repo_root / "results", repo_root / "results"),
        "self-comparison",
    )
    assert_matching_bench_work(
        "01c_equal_work_ok",
        "bench_serval suite=r4 W=1024 S=1408 cadence=4 rollovers_done=3 emits=192 add_total=768 verified=0\n",
        "bench_serval suite=r4 W=1024 S=1408 cadence=4 rollovers_done=3 emits=192 add_total=768 verified=0\n",
    )
    expect_gate_failure(
        "01d_unequal_pmu_work_rejected",
        lambda: assert_matching_bench_work(
            "PMU:v2_r4",
            "bench_serval suite=r4 W=1024 S=1408 cadence=4 rollovers_done=300 emits=19200 add_total=76800 late_rx_n=16 verified=0\n",
            "bench_serval suite=r4 W=1024 S=1408 cadence=4 rollovers_done=3 emits=192 add_total=768 late_rx_n=0 verified=0\n",
        ),
        "Unequal benchmark invocation work",
    )
    with tempfile.TemporaryDirectory(prefix="serval_same_harness_") as sh_tmp:
        sh_b = Path(sh_tmp) / "base_b"
        sh_c = Path(sh_tmp) / "cand_b"
        sh_b.mkdir()
        sh_c.mkdir()
        fake_bin = sh_c / "bench_serval"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        expect_gate_failure(
            "01e_missing_base_so_rejected",
            lambda: _prepare_same_harness_invocation(sh_b, sh_c, fake_bin),
            "Common-harness parity requires shared libserval.so*",
        )
        (sh_b / "libserval.so.1.0.0").write_bytes(b"ELF")
        (sh_c / "libserval.so.1.0.0").write_bytes(b"ELF")
        expect_gate_failure(
            "01f_static_bench_bin_rejected",
            lambda: _prepare_same_harness_invocation(sh_b, sh_c, fake_bin),
            "refusing separate-executable fallback",
        )
    passed.append("01_clean_live_source_results_and_self_compare_guards_pass")

    with tempfile.TemporaryDirectory(prefix="serval_gate_selftest_") as tmp:
        fix = Path(tmp) / "repo"
        fix.mkdir()
        copy_minimal_repo_fixture(repo_root, fix)

        r4_cpp = fix / "src/internal/v2_stream/r4_stream.cpp"
        orig_r4 = r4_cpp.read_text(encoding="utf-8")

        # Case 2: Seeded 0x11B polynomial fails closed
        r4_cpp.write_text(orig_r4 + "\nstatic constexpr unsigned kBadPoly = 0x11Bu;\n", encoding="utf-8")
        expect_gate_failure("02_banned_0x11b", lambda: check_source_tree(fix), "0x11B")
        r4_cpp.write_text(orig_r4, encoding="utf-8")
        passed.append("02_banned_0x11b_rejected")

        # Case 3: Seeded block-fountain & legacy v1/cheetah_rateless symbols fail closed
        r4_cpp.write_text(orig_r4 + "\nvoid mode1_fountain() {}\n", encoding="utf-8")
        expect_gate_failure("03a_banned_fountain", lambda: check_source_tree(fix), "block-fountain")
        r4_cpp.write_text(orig_r4 + "\nint cheetah_rateless = 1;\n", encoding="utf-8")
        expect_gate_failure("03b_banned_legacy", lambda: check_source_tree(fix), "Banned legacy symbol")
        r4_cpp.write_text(orig_r4, encoding="utf-8")
        passed.append("03_banned_fountain_and_legacy_symbols_rejected")

        # Case 4: Seeded exception/RTTI token fails closed
        r4_cpp.write_text(orig_r4 + "\nvoid bad_exc() { try {} catch (...) {} }\n", encoding="utf-8")
        expect_gate_failure("04_banned_exception", lambda: check_source_tree(fix), "exception/RTTI")
        r4_cpp.write_text(orig_r4, encoding="utf-8")
        passed.append("04_banned_exception_rtti_rejected")

        # Case 5: Seeded hot-path heap allocation in engine OR serval_c.cpp fails closed
        r4_cpp.write_text(orig_r4 + "\nvoid* bad_alloc() { return malloc(64); }\n", encoding="utf-8")
        expect_gate_failure("05a_hot_alloc_r4", lambda: check_source_tree(fix), "Hot-path allocation")
        r4_cpp.write_text(orig_r4, encoding="utf-8")
        sc_cpp = fix / "src/serval_c.cpp"
        orig_sc = sc_cpp.read_text(encoding="utf-8")
        sc_cpp.write_text(orig_sc + "\nvoid* bad_c_alloc() { return calloc(1, 64); }\n", encoding="utf-8")
        expect_gate_failure("05b_hot_alloc_c_api", lambda: check_source_tree(fix), "Hot-path allocation")
        sc_cpp.write_text(orig_sc, encoding="utf-8")
        passed.append("05_hot_path_heap_alloc_rejected")

        # Case 6: Seeded dead or drifted 17-op v2_stream dispatch_* slot fails closed
        disp_h = fix / "src/internal/v2_stream/v2_stream_kernels_dispatch.hpp"
        orig_disp = disp_h.read_text(encoding="utf-8")
        disp_h.write_text(
            orig_disp + "\nstatic inline void dispatch_dead_gf4_shift_slot(int) {}\n",
            encoding="utf-8",
        )
        expect_gate_failure("06_drifted_v2_slot", lambda: check_source_tree(fix), "Expected exact 17")
        mut_dead_disp = orig_disp.replace("dispatch_stream_uep_dot_gf32_1dst", "dispatch_stream_dead_unused_op", 1)
        disp_h.write_text(mut_dead_disp, encoding="utf-8")
        expect_gate_failure("06b_dead_v2_slot", lambda: check_source_tree(fix), "Dead v2_stream")
        disp_h.write_text(orig_disp, encoding="utf-8")
        passed.append("06_exact_17_and_dead_stream_dispatch_slots_enforced")

        # Case 7: Seeded nullptr or drifted 9-slot KernelTable binding fails closed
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

        # Case 8: Missing documented-engine callers (Cauchy overflow, Tiny renewal, Priority UEP) fail closed
        sc_cpp.write_text(orig_sc.replace("r4_encoder_emit_cauchy_overflow", "r4_overflow_removed"), encoding="utf-8")
        expect_gate_failure("08a_missing_overflow", lambda: check_source_tree(fix), "0 production callers")
        sc_cpp.write_text(orig_sc.replace("t32_encoder_emit_next_repair", "t32_removed"), encoding="utf-8")
        expect_gate_failure("08b_missing_tiny", lambda: check_source_tree(fix), "0 production callers")
        sc_cpp.write_text(orig_sc.replace("uep_encoder_emit_request", "uep_removed"), encoding="utf-8")
        expect_gate_failure("08c_missing_uep", lambda: check_source_tree(fix), "0 production callers")
        sc_cpp.write_text(orig_sc, encoding="utf-8")
        passed.append("08_missing_overflow_tiny_and_uep_callers_rejected")

        # Case 9: Tightened M2-DEC <= 1824 B, UEP < 4096 B, and ALL-LIB-TUS <= 12288 B stack bounds enforced
        su_ok = Path(tmp) / "m2_dec_ok.su"
        su_bad = Path(tmp) / "m2_dec_bad.su"
        su_ok.write_text("m2_dec.cpp:1298:10:fn\t1824\tstatic\n", encoding="utf-8")
        su_bad.write_text("m2_dec.cpp:4234:10:fn\t1825\tstatic\n", encoding="utf-8")
        w, _ = check_m2_dec_stack_usage([su_ok], M2_DEC_MAX_STACK_BYTES_EXCLUSIVE)
        if w != 1824:
            raise GateFailure(f"Expected 1824, got {w}")
        expect_gate_failure(
            "09a_m2_stack_1825",
            lambda: check_m2_dec_stack_usage([su_bad], M2_DEC_MAX_STACK_BYTES_EXCLUSIVE),
            "1825 B",
        )
        uep_bad = Path(tmp) / "uep_stream_bad.su"
        uep_bad.write_text("uep_stream.cpp:1176:10:fn\t4096\tstatic\n", encoding="utf-8")
        expect_gate_failure(
            "09b_uep_stack_4096",
            lambda: check_m2_dec_stack_usage([uep_bad], UEP_STREAM_MAX_STACK_BYTES_EXCLUSIVE, label="UEP-STREAM"),
            "UEP-STREAM stack frame 4096 B",
        )
        lib_bad = Path(tmp) / "lib_bad.su"
        lib_bad.write_text("t32_stream.cpp:100:1:fn\t12289\tstatic\n", encoding="utf-8")
        expect_gate_failure(
            "09c_lib_stack_12289",
            lambda: check_m2_dec_stack_usage([lib_bad], ALL_TU_MAX_STACK_BYTES_EXCLUSIVE, label="ALL-LIB-TUS"),
            "ALL-LIB-TUS stack frame 12289 B",
        )
        passed.append("09_m2_1824_uep_4096_and_lib_12288_stack_bounds_enforced")

        # Case 10: .text > 1.5 MB, .rodata > 320 KB, and +1 B zero-growth relative section limits fail closed
        check_section_budgets(
            {".text": 980_000, ".rodata": 176_000},
            baseline_secs={".text": 980_000, ".rodata": 176_000},
            enforce_zero_growth=True,
        )
        expect_gate_failure(
            "10a_text_over_1_5mb",
            lambda: check_section_budgets({".text": 1_500_001, ".rodata": 178_816}),
            "exceeds budget",
        )
        expect_gate_failure(
            "10b_rodata_over_320kb",
            lambda: check_section_budgets({".text": 1_004_266, ".rodata": 320_001}),
            "exceeds budget",
        )
        expect_gate_failure(
            "10c_text_plus_1b_zero_growth",
            lambda: check_section_budgets(
                {".text": 980_001, ".rodata": 176_000},
                baseline_secs={".text": 980_000, ".rodata": 176_000},
                enforce_zero_growth=True,
            ),
            "zero-growth limit",
        )
        expect_gate_failure(
            "10d_rodata_plus_1b_zero_growth",
            lambda: check_section_budgets(
                {".text": 980_000, ".rodata": 176_001},
                baseline_secs={".text": 980_000, ".rodata": 176_000},
                enforce_zero_growth=True,
            ),
            "zero-growth limit",
        )
        passed.append("10_tightened_1_5mb_text_rodata_and_0b_zero_growth_enforced")

        # Case 11: Seeded ABI symbol export mismatch (20/21 or 101/101) fails closed
        if parse_audit_isa_abi_count("PASS: libserval.so=21/21 exports") != 21:
            raise GateFailure("Expected 21 exports")
        expect_gate_failure(
            "11a_abi_20",
            lambda: parse_audit_isa_abi_count("PASS: libserval.so=20/21 exports"),
            "ABI export count mismatch",
        )
        expect_gate_failure(
            "11b_abi_101",
            lambda: parse_audit_isa_abi_count("PASS: libserval.so=101/101 exports"),
            "ABI export count mismatch",
        )
        passed.append("11_exact_22_abi_export_count_enforced")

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

        # Case 13: Paired interleaved A/B throughput regression & Student's t CI enforced
        evaluate_paired_ab_samples("r4", [5.00, 5.02, 4.99, 5.01], [5.01, 5.00, 5.00, 5.02], 2.0)
        expect_gate_failure(
            "13a_ab_reg",
            lambda: evaluate_paired_ab_samples("r4", [5.00, 5.02, 4.99, 5.01], [4.80, 4.81, 4.79, 4.80], 2.0),
            "Paired A/B median regression",
        )
        expect_gate_failure(
            "13b_paired_ratio_reg",
            lambda: evaluate_paired_ab_samples(
                "r4", [90.0, 100.0, 110.0, 120.0, 130.0], [80.0, 140.0, 105.0, 110.0, 115.0], 2.0
            ),
            "Paired A/B median regression",
        )
        evaluate_paired_ab_samples(
            "r4", [100.0, 100.0, 100.0, 100.0, 100.0], [98.0, 98.0, 98.0, 98.0, 98.0], 2.0
        )
        passed.append("13_paired_ab_and_student_t_ci_enforced")

        # Case 14: Full joint (1T/MT x warm/cold) matrix per engine, active m2 L99/L10, candidate archive ban,
        #          and same-dir / sibling-fallback / hard-link self-comparison rejection (P0-01)
        synth_base = Path(tmp) / "synth_base"
        synth_cand = Path(tmp) / "synth_cand"
        for sroot in (synth_base, synth_cand):
            (sroot / "results").mkdir(parents=True)
            (sroot / "simulations/uep_eval/results").mkdir(parents=True)

        v2_hdr = (
            "suite,isa,K,W,S,loss,reorder,cadence,burst,threads,cache_regime,"
            "enc_gbs,dec_gbs,enc_p50_us,dec_p50_us,dec_p99_us,dec_cyc_per_pkt,"
            "combined_ns,emit_p50_ns,emit_p99_ns,add_src_p50_ns,add_rep_p50_ns,dec_rep_p50_ns,"
            "ws_bytes,enc_ws,dec_ws,logical_ram_bytes,ram_ratio,verified\n"
        )
        v2_hdr_cols = v2_hdr.rstrip("\r\n").split(",")
        v2_dec_gbs_idx = v2_hdr_cols.index("dec_gbs")
        v2_add_rep_idx = v2_hdr_cols.index("add_rep_p50_ns")
        v2_emit_p50_idx = v2_hdr_cols.index("emit_p50_ns")
        v2_loss_idx = v2_hdr_cols.index("loss")

        isas6 = ("avx512_gfni", "avx512", "avx2_gfni", "avx2", "ssse3", "scalar")
        synth_v2_rows: List[str] = [v2_hdr]
        for isa_n in isas6:
            for w_n in ("128", "1024", "4096", "8192"):
                for reo_n in ("0", "16"):
                    for loss_n, dec_g, rep_ns in (
                        ("5", "6.90", "1100.0"),
                        ("10", "6.20", "1000.0"),
                        ("15", "4.80", "930.0"),
                        ("25", "3.30", "810.0"),
                        ("99", "1.80", "650.0"),
                    ):
                        if isa_n != "avx512_gfni" and (w_n != "128" or reo_n != "0" or loss_n not in ("10", "99")):
                            continue
                        synth_v2_rows.append(
                            f"m2,{isa_n},,{w_n},1408,{loss_n},{reo_n},,,1,L1_L2_warm,,{dec_g},,,,,,,,30.0,{rep_ns},,,246080,1531200,,,1\n"
                        )
            for w_n in ("128", "1024", "4096", "8192"):
                for cad_n in ("4", "10"):
                    if isa_n != "avx512_gfni" and (w_n != "1024" or cad_n != "4"):
                        continue
                    synth_v2_rows.append(
                        f"r4,{isa_n},,{w_n},1408,,,{cad_n},,1,L1_L2_warm,,,,,,,340.0,820.0,1100.0,130.0,,,,1718720,,,,1\n"
                    )
            for b_n in ("1", "2", "3"):
                synth_v2_rows.append(
                    f"t32,{isa_n},,64,64,,,,{b_n},1,L1_L2_warm,,,,,,,,130.0,160.0,20.0,,270.0,,5568,138432,,,1\n"
                )
        # Direct joint (1T/cold, MT/warm, MT/cold) rows for m2, r4, AND t32 inside serval_v2_benchmarks.csv!
        for th_n, cr_n in (("1", "Cold_SFU_32x"), ("8", "L1_L2_warm"), ("8", "Cold_SFU_32x")):
            synth_v2_rows.append(
                f"m2,avx512_gfni,,128,1408,10,0,,,{th_n},{cr_n},,5.80,,,,,,,,34.0,1080.0,,,246080,1531200,,,1\n"
            )
            synth_v2_rows.append(
                f"m2,avx512_gfni,,128,1408,99,0,,,{th_n},{cr_n},,1.75,,,,,,,,34.0,720.0,,,246080,1531200,,,1\n"
            )
            synth_v2_rows.append(
                f"r4,avx512_gfni,,1024,1408,,,4,,{th_n},{cr_n},,,,,,,365.0,880.0,1160.0,140.0,,,,1718720,,,,1\n"
            )
            synth_v2_rows.append(
                f"t32,avx512_gfni,,64,64,,,,2,{th_n},{cr_n},,,,,,,,140.0,180.0,23.0,,290.0,,5568,138432,,,1\n"
            )

        uep_hdr = (
            "engine,operation,cache_regime,threads,streams_per_thread,total_concurrent_streams,"
            "enc_ws_bytes,dec_ws_bytes,offered_media_GBps,mean_offered_GBps,ci95_offered_GBps,"
            "recovered_media_GBps,wire_GBps,p50_us,p95_us,p99_us,p999_us,verified_pkts,isa,git_sha,bin_sha256\n"
        )
        uep_isas = ("Avx512Gfni", "Avx512", "Avx2Gfni", "Avx2", "Ssse3", "Scalar")
        synth_s3_rows: List[str] = [uep_hdr]
        synth_s1_rows: List[str] = [uep_hdr]
        for eng_n in sorted(ACTIVE_UNIFIED_UEP_ENGINES):
            for op_n in ("Encode", "Decode", "SFU_Relay"):
                rec_v = "0" if op_n == "Encode" else "2.5000"
                ver_p = "0" if op_n == "Encode" else "2400"
                for cr_n, spt in (("L1_L2_warm", "1"), ("Cold_SFU_32x", "32")):
                    for th_n in ("1", "8"):
                        tot_s = str(int(th_n) * int(spt))
                        synth_s1_rows.append(
                            f"{eng_n},{op_n},{cr_n},{th_n},{spt},{tot_s},170112,410624,5.0000,4.9900,0.0100,{rec_v},6.2500,3.10,3.30,3.50,4.20,{ver_p},Avx512Gfni,deadbeef,cafebabe\n"
                        )
                        for u_isa in uep_isas:
                            synth_s3_rows.append(
                                f"{eng_n},{op_n},{cr_n},{th_n},{spt},{tot_s},170112,410624,5.0000,4.9900,0.0100,{rec_v},6.2500,3.10,3.30,3.50,4.20,{ver_p},{u_isa},deadbeef,cafebabe\n"
                            )

        for sroot in (synth_base, synth_cand):
            (sroot / "results/serval_v2_benchmarks.csv").write_text("".join(synth_v2_rows), encoding="utf-8")
            (sroot / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv").write_text("".join(synth_s3_rows), encoding="utf-8")
            (sroot / "simulations/uep_eval/results/r4_stage1_sfu_multistream.csv").write_text("".join(synth_s1_rows), encoding="utf-8")

        check_results_dir(synth_cand / "results")
        compare_results_dirs(synth_base / "results", synth_cand / "results")

        # 14a: Active-only candidate missing active m2 L99 rows MUST fail closed!
        no_l99_rows = [synth_v2_rows[0]] + [ln for ln in synth_v2_rows[1:] if ",99," not in ln]
        (synth_cand / "results/serval_v2_benchmarks.csv").write_text("".join(no_l99_rows), encoding="utf-8")
        expect_gate_failure("14a_missing_active_l99", lambda: check_results_dir(synth_cand / "results"), "L99")

        # 14b: Active-only candidate missing ONLY T32 1T/Cold (having 1T/warm, MT/warm, MT/cold) MUST fail closed!
        no_t32_1t_cold = [
            synth_v2_rows[0]
        ] + [ln for ln in synth_v2_rows[1:] if not (ln.startswith("t32,") and ",1,Cold_SFU_32x," in ln)]
        (synth_cand / "results/serval_v2_benchmarks.csv").write_text("".join(no_t32_1t_cold), encoding="utf-8")
        expect_gate_failure("14b_missing_t32_joint_1t_cold", lambda: check_results_dir(synth_cand / "results"), "('1T', 'Cold_SFU_32x')")

        # 14b2: Active-only candidate missing direct M2 MT/Cold in serval_v2_benchmarks.csv (even when V2_STREAM_R4 SFU exists) MUST fail closed!
        no_m2_direct_cold = [
            synth_v2_rows[0]
        ] + [ln for ln in synth_v2_rows[1:] if not (ln.startswith("m2,") and ",Cold_SFU_32x," in ln)]
        (synth_cand / "results/serval_v2_benchmarks.csv").write_text("".join(no_m2_direct_cold), encoding="utf-8")
        expect_gate_failure("14b2_no_sfu_inheritance_on_cand", lambda: check_results_dir(synth_cand / "results"), "Suite 'm2'")
        (synth_cand / "results/serval_v2_benchmarks.csv").write_text("".join(synth_v2_rows), encoding="utf-8")

        # 14b3: UEP missing 1 ISA in a single joint (Encode, 1T, Cold_SFU_32x) cell MUST fail closed!
        missing_one_joint_uep = [synth_s3_rows[0]] + [
            ln for ln in synth_s3_rows[1:]
            if not (ln.startswith("V2_UEP_GF16_M3,Encode,Cold_SFU_32x,1,") and ",Scalar," in ln)
        ]
        (synth_cand / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv").write_text(
            "".join(missing_one_joint_uep), encoding="utf-8"
        )
        expect_gate_failure(
            "14b3_missing_uep_joint_cell_isa",
            lambda: check_results_dir(synth_cand / "results"),
            "missing joint (Encode, 1T, Cold_SFU_32x) multi-ISA coverage",
        )
        (synth_cand / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv").write_text(
            "".join(synth_s3_rows), encoding="utf-8"
        )

        # 14c (P1-R2-01): Independent synthetic active m2 L99/L10 loss cliff (<0.70x repair throughput) MUST fail closed!
        l99_cliff_rows: List[str] = [synth_v2_rows[0]]
        for ln in synth_v2_rows[1:]:
            if ln.startswith("m2,avx512_gfni,,128,1408,99,0,"):
                cols = ln.rstrip("\r\n").split(",")
                cols[v2_add_rep_idx] = "2000.0"  # L10 is 1000.0 ns -> L99 rep_tput = 0.50x < 0.70x L10!
                l99_cliff_rows.append(",".join(cols) + "\n")
            else:
                l99_cliff_rows.append(ln)
        (synth_cand / "results/serval_v2_benchmarks.csv").write_text("".join(l99_cliff_rows), encoding="utf-8")
        expect_gate_failure("14c_synth_active_l99_cliff", lambda: check_results_dir(synth_cand / "results"), "L99/L10 loss cliff")
        (synth_cand / "results/serval_v2_benchmarks.csv").write_text("".join(synth_v2_rows), encoding="utf-8")

        # 14d: Sibling directories resolving to the SAME fallback UEP CSV file OR hard-linked CSV MUST fail closed!
        sib_parent = Path(tmp) / "sib_shared"
        (sib_parent / "base_res").mkdir(parents=True)
        (sib_parent / "cand_res").mkdir(parents=True)
        (sib_parent / "simulations/uep_eval/results").mkdir(parents=True)
        (sib_parent / "base_res/serval_v2_benchmarks.csv").write_text("".join(synth_v2_rows), encoding="utf-8")
        (sib_parent / "cand_res/serval_v2_benchmarks.csv").write_text("".join(synth_v2_rows), encoding="utf-8")
        (sib_parent / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv").write_text("".join(synth_s3_rows), encoding="utf-8")
        (sib_parent / "simulations/uep_eval/results/r4_stage1_sfu_multistream.csv").write_text("".join(synth_s1_rows), encoding="utf-8")
        expect_gate_failure(
            "14d_sibling_shared_uep_fallback",
            lambda: compare_results_dirs(sib_parent / "base_res", sib_parent / "cand_res"),
            "identical file as baseline CSV",
        )
        hl_cand = Path(tmp) / "hl_cand"
        (hl_cand / "results").mkdir(parents=True)
        (hl_cand / "simulations/uep_eval/results").mkdir(parents=True)
        os.link(synth_base / "results/serval_v2_benchmarks.csv", hl_cand / "results/serval_v2_benchmarks.csv")
        (hl_cand / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv").write_text("".join(synth_s3_rows), encoding="utf-8")
        (hl_cand / "simulations/uep_eval/results/r4_stage1_sfu_multistream.csv").write_text("".join(synth_s1_rows), encoding="utf-8")
        expect_gate_failure(
            "14d2_hardlink_self_compare",
            lambda: compare_results_dirs(synth_base / "results", hl_cand / "results"),
            "identical file as baseline CSV",
        )

        # Build self-contained synthetic historical fixture (independent of live repo results/*.csv after Step 2 refresh!)
        hist_base = Path(tmp) / "hist_base"
        (hist_base / "results").mkdir(parents=True)
        (hist_base / "simulations/uep_eval/results").mkdir(parents=True)
        hist_v2_rows = list(synth_v2_rows) + [
            "pc,avx512_gfni,256,,1408,10,,,,1,L1_L2_warm,12.0,9.5,20.0,30.0,35.0,100.0,,,,,,,65536,,,360448,0.18,1\n",
            "pc,avx512_gfni,256,,1408,99,,,,1,L1_L2_warm,11.5,9.0,21.0,31.0,36.0,105.0,,,,,,,65536,,,360448,0.18,1\n",
        ]
        (hist_base / "results/serval_v2_benchmarks.csv").write_text("".join(hist_v2_rows), encoding="utf-8")
        (hist_base / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv").write_text("".join(synth_s3_rows), encoding="utf-8")
        (hist_base / "simulations/uep_eval/results/r4_stage1_sfu_multistream.csv").write_text("".join(synth_s1_rows), encoding="utf-8")

        # 14d3: Candidate retaining historical retired archive rows MUST fail closed even if ALL retired rows are retained!
        expect_gate_failure(
            "14d3_retired_rows_forbidden_in_candidate",
            lambda: check_results_dir(hist_base / "results"),
            "forbidden in candidate results",
        )
        cand_with_retired = Path(tmp) / "cand_with_retired"
        shutil.copytree(hist_base / "results", cand_with_retired / "results")
        shutil.copytree(hist_base / "simulations", cand_with_retired / "simulations")
        expect_gate_failure(
            "14d4_compare_rejects_retired_rows_in_candidate",
            lambda: compare_results_dirs(hist_base / "results", cand_with_retired / "results"),
            "forbidden in candidate results",
        )

        # 14e..14g: Ratchet deletion, unverified flag, and missing mandatory UEP CSV on active candidate
        cand_res = synth_cand / "results"
        v2_csv = cand_res / "serval_v2_benchmarks.csv"
        orig_lines = list(synth_v2_rows)
        v2_csv.write_text("".join([orig_lines[0]] + orig_lines[2:]), encoding="utf-8")
        expect_gate_failure(
            "14e_deleted_active_row",
            lambda: compare_results_dirs(synth_base / "results", cand_res),
            "Ratchet violation: deleted active baseline row",
        )
        bad_ver = orig_lines[:-1] + [re.sub(r",1(\r?\n)$", r",0\1", orig_lines[-1])]
        v2_csv.write_text("".join(bad_ver), encoding="utf-8")
        expect_gate_failure("14f_unverified", lambda: check_results_dir(cand_res), "verified=")
        v2_csv.write_text("".join(orig_lines), encoding="utf-8")
        uep_s3 = synth_cand / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv"
        uep_s3_bak = synth_cand / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv.bak"
        uep_s3.rename(uep_s3_bak)
        expect_gate_failure("14g_missing_mandatory_uep_csv", lambda: check_results_dir(cand_res), "Missing mandatory UEP")
        uep_s3_bak.rename(uep_s3)

        # 14h: Historical baseline (with retired archive rows) -> active-only unified candidate comparison PASSES!
        hist_cmp_notes = compare_results_dirs(hist_base / "results", cand_res)
        if not any("2 retired archive rows mapped" in n for n in hist_cmp_notes):
            raise GateFailure(f"Expected 2 retired archive rows mapped in {hist_cmp_notes!r}")
        passed.append("14_joint_matrix_active_l99_archive_ban_and_self_compare_enforced")

        # Case 15 (incl. P1-R3-01 header-indexed column lookup on 29-column layout!):
        # >5% throughput regression (M2-DEC & UEP), >5% R4 latency regression, and unweighted active m2 loss cliff fail closed
        m2_cliff_rows: List[str] = [orig_lines[0]]
        for ln in orig_lines[1:]:
            if ln.startswith("m2,avx512_gfni,,128,1408,25,0,"):
                cols = ln.rstrip("\r\n").split(",")
                cols[v2_add_rep_idx] = "1800.0"  # L10 is 1000.0 ns -> L25 rep_tput = 0.55x < 0.70x!
                m2_cliff_rows.append(",".join(cols) + "\n")
            else:
                m2_cliff_rows.append(ln)
        v2_csv.write_text("".join(m2_cliff_rows), encoding="utf-8")
        expect_gate_failure("15a_loss_cliff", lambda: check_results_dir(cand_res), "loss cliff")
        v2_csv.write_text("".join(orig_lines), encoding="utf-8")

        mut_rows2: List[str] = [orig_lines[0]]
        for ln in orig_lines[1:]:
            if ln.startswith("m2,avx512_gfni,,128,1408,5,0,"):
                cols = ln.rstrip("\r\n").split(",")
                cols[v2_dec_gbs_idx] = f"{float(cols[v2_dec_gbs_idx]) * 0.91:.4f}"
                mut_rows2.append(",".join(cols) + "\n")
            else:
                mut_rows2.append(ln)
        v2_csv.write_text("".join(mut_rows2), encoding="utf-8")
        expect_gate_failure(
            "15b_m2_tput_reg",
            lambda: compare_results_dirs(synth_base / "results", cand_res),
            "Throughput regression",
        )

        orig_v2_csv = "".join(orig_lines)
        v2_lines = orig_v2_csv.splitlines()
        lat_rows: List[str] = [v2_lines[0]]
        lat_mutated = False
        for ln in v2_lines[1:]:
            if ln.startswith("r4,avx512_gfni,") and not lat_mutated:
                cols = ln.split(",")
                cols[v2_emit_p50_idx] = f"{float(cols[v2_emit_p50_idx]) * 1.12:.2f}"
                lat_rows.append(",".join(cols))
                lat_mutated = True
            else:
                lat_rows.append(ln)
        if not lat_mutated:
            raise GateFailure("Failed to locate r4 row for 15c_r4_latency_reg")
        v2_csv.write_text("\n".join(lat_rows) + "\n", encoding="utf-8")
        expect_gate_failure(
            "15c_r4_latency_reg",
            lambda: compare_results_dirs(synth_base / "results", cand_res),
            "Latency regression",
        )
        v2_csv.write_text(orig_v2_csv, encoding="utf-8")

        cand_uep_csv = synth_cand / "simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv"
        if cand_uep_csv.is_file():
            orig_uep_txt = cand_uep_csv.read_text(encoding="utf-8")
            uep_lines = orig_uep_txt.splitlines()
            uep_hdr_cols = uep_lines[0].split(",")
            off_idx = uep_hdr_cols.index("offered_media_GBps")
            rec_idx = uep_hdr_cols.index("recovered_media_GBps")
            r1 = uep_lines[1].split(",")
            r1[off_idx] = f"{float(r1[off_idx]) * 0.90:.4f}"
            cand_uep_csv.write_text("\n".join([uep_lines[0], ",".join(r1)] + uep_lines[2:]) + "\n", encoding="utf-8")
            expect_gate_failure(
                "15d_uep_tput_reg",
                lambda: compare_results_dirs(synth_base / "results", cand_res),
                "Throughput regression in r4_stage3_multi_isa_sr_ab.csv",
            )
            r1_bad0 = uep_lines[1].split(",")
            r1_bad0[rec_idx] = "1.23"
            cand_uep_csv.write_text("\n".join([uep_lines[0], ",".join(r1_bad0)] + uep_lines[2:]) + "\n", encoding="utf-8")
            expect_gate_failure(
                "15e_uep_encode_nonzero_rec",
                lambda: check_results_dir(cand_res),
                "Unexpected nonzero throughput metric recovered_media_GBps",
            )
            cand_uep_csv.write_text(orig_uep_txt, encoding="utf-8")
        passed.append("15_m2_r4_t32_and_uep_floor_regressions_rejected")

        # Case 16: Duplicate CSV headers, missing columns, row width mismatch, and normalized duplicate numeric loss ("099") fail closed
        v2_csv.write_text(
            v2_lines[0] + ",emit_p99_ns\n" + "\n".join(ln + ",120.0" for ln in v2_lines[1:]) + "\n",
            encoding="utf-8",
        )
        expect_gate_failure("16a_dup_hdr", lambda: check_results_dir(cand_res), "Duplicate CSV header")
        v2_csv.write_text(v2_lines[0] + "\n" + v2_lines[1] + ",EXTRA\n" + "\n".join(v2_lines[2:]) + "\n", encoding="utf-8")
        expect_gate_failure("16b_row_width", lambda: check_results_dir(cand_res), "Row width mismatch")

        m2_ref_cols = next(ln.split(",") for ln in v2_lines[1:] if ln.startswith("m2,avx512_gfni,,128,1408,99,0,,,1,L1_L2_warm,"))
        m2_l099_dup = list(m2_ref_cols)
        m2_l099_dup[v2_loss_idx] = "099"
        v2_csv.write_text("\n".join(v2_lines + [",".join(m2_l099_dup)]) + "\n", encoding="utf-8")
        expect_gate_failure("16c_dup_numeric_loss_099", lambda: check_results_dir(cand_res), "Duplicate key row")
        v2_csv.write_text(orig_v2_csv, encoding="utf-8")
        passed.append("16_csv_schema_integrity_and_numeric_key_canon_enforced")

        # Case 17: Strict `.gnu.version_d`, CLI dependency validation, `.su` dynamic qualifier rejection, and AGENTS.md 21-symbol anchor binding
        audit_mod = _load_audit_isa_module(repo_root)
        if audit_mod is None:
            raise GateFailure("Could not load tests/audit_isa.py")
        good_ver = (
            "Version definition section '.gnu.version_d' contains 2 entries:\n"
            "  000000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: libserval.so.1\n"
            "  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 1  Name: SERVAL_1.0\n"
        )
        ok_has, ok_cnt, ok_bad = audit_mod.parse_verdef_readelf_output(good_ver)
        if not (ok_has and ok_cnt == 1 and not ok_bad):
            raise GateFailure("Valid .gnu.version_d rejected")
        b_has, b_cnt, b_bad = audit_mod.parse_verdef_readelf_output(
            good_ver.replace("'.gnu.version_d'", "'.gnu.version_d.extra'")
        )
        if b_has or b_cnt != 0 or "section:.gnu.version_d.extra" not in b_bad:
            raise GateFailure("Failed to reject .gnu.version_d.extra")

        for tag_su, su_body, substr_su in (
            ("17a_dynamic", "uep_stream.cpp:10:1:fn\t64\tdynamic\n", "Unbounded or unrecognized"),
            ("17b_neg", "m2_dec.cpp:10:1:fn\t-1\tstatic\n", "Invalid/negative stack byte count"),
            ("17c_empty_fn", "\t64\tstatic\n", "Empty function identifier"),
        ):
            su_t = Path(tmp) / f"{tag_su}.su"
            su_t.write_text(su_body, encoding="utf-8")
            expect_gate_failure(tag_su, lambda p_su=su_t: check_m2_dec_stack_usage([p_su]), substr_su)

        for bad_cli in (
            ["--check-build", "/tmp", "--baseline-build", "/tmp", "--max-insn-drift-pct", "2.5"],
            ["--check-build", "/tmp", "--baseline-build", "/tmp", "--run-ab", "--ab-max-regression-pct", "6.0"],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                if main(bad_cli) == 0:
                    raise GateFailure(f"CLI accepted out-of-ceiling tolerance: {bad_cli}")
        with contextlib.redirect_stderr(io.StringIO()):
            rc_cli = main(["--results-dir", str(cand_res), "--run-ab", "--require-pmu", "--baseline-build", "/nonexistent"])
        if rc_cli == 0:
            raise GateFailure("CLI accepted --run-ab without --check-build")

        ag_p = fix / "AGENTS.md"
        orig_ag = ag_p.read_text(encoding="utf-8")
        ag_p.write_text(orig_ag.replace("`21`-symbol", "`101`-symbol"), encoding="utf-8")
        expect_gate_failure("17d_anchor_abi_21", lambda: check_source_tree(fix), "21-symbol SERVAL_1.0 C99 ABI")
        ag_p.write_text(orig_ag, encoding="utf-8")
        passed.append("17_verdef_cli_su_and_21_symbol_anchor_enforced")

    return passed


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified Serval fail-closed Spec-Anchor & Performance Gate")
    ap.add_argument("--self-test", action="store_true", help="Run positive & negative fail-closed self-tests")
    ap.add_argument("--check-source", nargs="?", const=".", metavar="REPO_ROOT", help="Audit source Spec Anchor")
    ap.add_argument("--check-build", metavar="BUILD_DIR", help="Audit hooks-off shared build, ABI, stack & sections")
    ap.add_argument("--baseline-build", metavar="BASE_BUILD_DIR", help="Baseline build for static/PMU insn & A/B parity")
    ap.add_argument("--run-ab", action="store_true", help="Run paired interleaved ABBA microbenchmark vs --baseline-build")
    ap.add_argument("--ab-rounds", type=int, default=None, help="Paired ABBA rounds per suite (default: 5; requires --run-ab)")
    ap.add_argument("--ab-cpu", type=int, default=None, help="CPU core to pin paired A/B runs via taskset (-1 to disable; requires --run-ab)")
    ap.add_argument("--ab-max-regression-pct", type=float, default=None, help=f"Max paired A/B regression %% (default: {DEFAULT_AB_MAX_REGRESSION_PCT}; requires --run-ab)")
    ap.add_argument("--max-insn-drift-pct", type=float, default=None, help=f"Max static/PMU instruction drift %% (default: {DEFAULT_MAX_INSN_DRIFT_PCT}; requires --baseline-build)")
    ap.add_argument("--require-pmu", action="store_true", help="Fail closed if Linux PMU instructions:u is blocked (requires --check-build & --baseline-build)")
    ap.add_argument("--results-dir", metavar="DIR", help="Validate canonical results/*.csv directory")
    ap.add_argument("--baseline-dir", metavar="DIR", help="Pinned baseline results/*.csv directory")
    ap.add_argument("--candidate-dir", metavar="DIR", help="Candidate results/*.csv directory")
    ap.add_argument("--max-noise-pct", type=float, default=FROZEN_MAX_NOISE_PCT)
    return ap


def validate_cli_args(args: argparse.Namespace) -> Tuple[int, int, float, float]:
    """Fail-closed upfront validation of CLI option dependencies, non-empty paths, and numeric bounds."""
    for opt_name, opt_val in (
        ("--check-source", args.check_source),
        ("--check-build", args.check_build),
        ("--baseline-build", args.baseline_build),
        ("--results-dir", args.results_dir),
        ("--baseline-dir", args.baseline_dir),
        ("--candidate-dir", args.candidate_dir),
    ):
        if opt_val is not None and not str(opt_val).strip():
            raise GateFailure(f"Option {opt_name} requires a non-empty path (got {opt_val!r})")
    if not math.isfinite(args.max_noise_pct) or not (0.0 <= args.max_noise_pct <= FROZEN_MAX_NOISE_PCT):
        raise GateFailure(
            f"Invalid --max-noise-pct={args.max_noise_pct!r}: must be finite and within [0.0, {FROZEN_MAX_NOISE_PCT:.1f}]"
        )
    if (args.baseline_dir is None) != (args.candidate_dir is None):
        raise GateFailure("Both --baseline-dir and --candidate-dir must be provided together")

    build_dependent_used: List[str] = []
    if args.baseline_build is not None:
        build_dependent_used.append("--baseline-build")
    if args.run_ab:
        build_dependent_used.append("--run-ab")
    if args.require_pmu:
        build_dependent_used.append("--require-pmu")
    if args.ab_rounds is not None:
        build_dependent_used.append("--ab-rounds")
    if args.ab_cpu is not None:
        build_dependent_used.append("--ab-cpu")
    if args.ab_max_regression_pct is not None:
        build_dependent_used.append("--ab-max-regression-pct")
    if args.max_insn_drift_pct is not None:
        build_dependent_used.append("--max-insn-drift-pct")

    if build_dependent_used and args.check_build is None:
        raise GateFailure(f"Build-specific option(s) {build_dependent_used} require --check-build")

    baseline_dependent_used: List[str] = []
    if args.run_ab:
        baseline_dependent_used.append("--run-ab")
    if args.require_pmu:
        baseline_dependent_used.append("--require-pmu")
    if args.ab_rounds is not None:
        baseline_dependent_used.append("--ab-rounds")
    if args.ab_cpu is not None:
        baseline_dependent_used.append("--ab-cpu")
    if args.ab_max_regression_pct is not None:
        baseline_dependent_used.append("--ab-max-regression-pct")
    if args.max_insn_drift_pct is not None:
        baseline_dependent_used.append("--max-insn-drift-pct")

    if baseline_dependent_used and args.baseline_build is None:
        raise GateFailure(f"Baseline-comparison option(s) {baseline_dependent_used} require --baseline-build")

    ab_dependent_used: List[str] = []
    if args.ab_rounds is not None:
        ab_dependent_used.append("--ab-rounds")
    if args.ab_cpu is not None:
        ab_dependent_used.append("--ab-cpu")
    if args.ab_max_regression_pct is not None:
        ab_dependent_used.append("--ab-max-regression-pct")
    if ab_dependent_used and not args.run_ab:
        raise GateFailure(f"A/B option(s) {ab_dependent_used} require --run-ab")

    eff_ab_rounds = 5 if args.ab_rounds is None else args.ab_rounds
    eff_ab_cpu = _default_cpuset_safe_cpu() if args.ab_cpu is None else args.ab_cpu
    eff_ab_max_reg = DEFAULT_AB_MAX_REGRESSION_PCT if args.ab_max_regression_pct is None else args.ab_max_regression_pct
    eff_max_insn = DEFAULT_MAX_INSN_DRIFT_PCT if args.max_insn_drift_pct is None else args.max_insn_drift_pct

    if eff_ab_rounds < 3:
        raise GateFailure(f"Invalid --ab-rounds={eff_ab_rounds!r}: must be >= 3")
    if not math.isfinite(eff_max_insn) or not (0.0 <= eff_max_insn <= FROZEN_MAX_INSN_DRIFT_CEILING_PCT):
        raise GateFailure(
            f"Invalid --max-insn-drift-pct={eff_max_insn!r}: must be within [0.0, {FROZEN_MAX_INSN_DRIFT_CEILING_PCT:.1f}]"
        )
    if not math.isfinite(eff_ab_max_reg) or not (0.0 <= eff_ab_max_reg <= FROZEN_MAX_AB_REGRESSION_CEILING_PCT):
        raise GateFailure(
            f"Invalid --ab-max-regression-pct={eff_ab_max_reg!r}: must be within [0.0, {FROZEN_MAX_AB_REGRESSION_CEILING_PCT:.1f}]"
        )
    return eff_ab_rounds, eff_ab_cpu, eff_ab_max_reg, eff_max_insn


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    script_repo_root = Path(__file__).resolve().parent.parent
    ran_any = False

    try:
        eff_ab_rounds, eff_ab_cpu, eff_ab_max_reg, eff_max_insn = validate_cli_args(args)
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
            base_bdir = Path(args.baseline_build).resolve() if args.baseline_build is not None else None
            for note in check_build_dir(
                script_repo_root,
                bdir,
                baseline_build=base_bdir,
                require_pmu=args.require_pmu,
                run_ab=args.run_ab,
                ab_rounds=eff_ab_rounds,
                ab_cpu=eff_ab_cpu,
                max_insn_drift_pct=eff_max_insn,
                ab_max_regression_pct=eff_ab_max_reg,
            ):
                print(f"[PASS] --check-build: {note}")

        if not ran_any:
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
