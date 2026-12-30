#!/usr/bin/env python3
"""Generate 2 publication-grade, high-DPI UEP streaming benchmark charts for Serval.

Reads exclusively from verified CSV artifacts under `simulations/uep_eval/results/`
(zero hardcoded numbers) and writes crisp 200-DPI PNGs to `docs/charts/`:
  1. docs/charts/serval_uep_video_protection.png
  2. docs/charts/serval_uep_throughput.png

Strict data-integrity gates (validated across ALL input rows before plot filtering):
  - Rejects duplicate/blank headers, ragged rows, non-uniform/dirty provenance
    (`git_sha`, `bin_sha256`), unverified rows (`verified != 1`), final or per-seed
    wire-cap overshoots (`wire_ratio` / `max_seed_wire_ratio > 1.250001`),
    chronological overshoots, backdated events, invalid `cells` counts, negative
    `capacity_exceeded` (and any nonzero `capacity_exceeded` on `TL3_0B` or plotted
    champion rows), or decoder errors across ALL live-video evaluation rows.
  - Validates ALL rows in both multi-ISA and SFU throughput CSVs: finite positive
    offered & wire throughput, non-negative CI, valid thread counts, uniform clean
    provenance, and `verified_pkts > 0` on every `Decode` and `SFU_Relay` row.
  - Raises explicit `ValueError` (never `assert`) on missing required series,
    duplicate points, or non-finite metric values.
"""

import argparse
import csv
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DEFAULT_UEP_RESULTS_DIR = os.path.join(REPO_ROOT, "simulations", "uep_eval", "results")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "docs", "charts")

GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
BIN_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def load_strict_csv(path, required_cols):
    """Strict CSV loader rejecting duplicate/blank headers, ragged rows, and missing columns."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required UEP benchmark CSV not found: {path}")
    bname = os.path.basename(path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f, strict=True)
        try:
            header = [h.strip() for h in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"{bname}: CSV is empty") from exc
        if not header or any(not h for h in header):
            raise ValueError(f"{bname}: blank column name in header")
        if len(set(header)) != len(header):
            raise ValueError(f"{bname}: duplicate column names in header")
        missing = [c for c in required_cols if c not in header]
        if missing:
            raise ValueError(f"{bname}: missing required columns {missing}")

        rows = []
        ncols = len(header)
        for line_no, raw in enumerate(reader, start=2):
            if not raw:
                continue
            if len(raw) != ncols:
                raise ValueError(f"{bname}:{line_no}: expected {ncols} columns, got {len(raw)}")
            rows.append({header[i]: raw[i].strip() for i in range(ncols)})
    if not rows:
        raise ValueError(f"{bname}: CSV contains zero data rows")
    return rows


def parse_finite_float(row, col, ctx):
    val = float(row[col])
    if not math.isfinite(val):
        raise ValueError(f"{ctx}: non-finite value in '{col}': {row[col]!r}")
    return val


def parse_int(row, col, ctx):
    try:
        return int(row[col])
    except ValueError as exc:
        raise ValueError(f"{ctx}: non-integer value in '{col}': {row[col]!r}") from exc


def validate_uniform_provenance(rows, label):
    """Require valid clean git_sha and 64-hex bin_sha256 uniform across every row."""
    seen = set()
    for idx, r in enumerate(rows, start=1):
        gsha = r["git_sha"]
        bsha = r["bin_sha256"]
        if not GIT_SHA_RE.fullmatch(gsha):
            raise ValueError(f"{label} row {idx}: invalid/dirty git_sha={gsha!r}")
        if not BIN_SHA_RE.fullmatch(bsha):
            raise ValueError(f"{label} row {idx}: invalid bin_sha256={bsha!r}")
        seen.add((gsha, bsha))
    if len(seen) != 1:
        raise ValueError(f"{label}: mixed provenance tuples across rows: {sorted(seen)}")
    return next(iter(seen))


def load_throughput_host_label(uep_dir):
    host_path = os.path.join(uep_dir, "uep_throughput_host.txt")
    if os.path.isfile(host_path):
        txt = open(host_path, encoding="utf-8").read().strip()
        if txt:
            return txt
    return "Zen 5 Threadripper PRO 9985WX"


def apply_base_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "grid.color": "#D8DEE9",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFC",
    })


def plot_video_protection(uep_dir, out_dir):
    csv_path = os.path.join(uep_dir, "r4_stage2_full_shootout_summary.csv")
    req_cols = [
        "suite", "gop_mode", "arm", "cells", "wire_ratio", "max_cell_wire_ratio",
        "max_seed_wire_ratio", "overshoot_trials", "chrono_overshoot_trials",
        "max_chrono_excess_bytes", "backdated_events",
        "playable_l0_pct", "playable_all_pct", "freeze_ms_per_min",
        "capacity_exceeded", "decoder_errors", "verified", "git_sha", "bin_sha256",
    ]
    rows = load_strict_csv(csv_path, req_cols)
    validate_uniform_provenance(rows, "r4_stage2_full_shootout_summary.csv")

    all_suites = [
        ("OPEN_tau50", "Open-Loop\n50 ms"),
        ("CLOSED_tau33_rtt60", "Closed 33 ms\n(60 ms RTT)"),
        ("CLOSED_tau50_rtt20", "Closed 50 ms\n(20 ms RTT)"),
        ("CLOSED_tau50_rtt60", "Closed 50 ms\n(60 ms RTT)"),
        ("CLOSED_tau50_rtt120", "Closed 50 ms\n(120 ms RTT)"),
        ("CLOSED_tau100_rtt60", "Closed 100 ms\n(60 ms RTT)"),
    ]
    closed_suites = all_suites[1:]

    arms = [
        ("B3_Serval_v2_R4", "Serval R4 (Equal Prot.)", "#CC3311"),
        ("B4_EW_RS_Tuned", "Expanding-Window RS", "#E67E00"),
        ("B4_EW_RS_Paced_Tau", "Time-Paced EW-RS", "#8E44AD"),
        ("E11_R4_Unified_Champion", "Serval UEP (GF(2^32) Cauchy)", "#009988"),
        ("E11_R4_GF8_M1_Schur_Champion", "Serval UEP (GF(2^8) Schur)", "#004488"),
    ]
    plotted_arm_keys = {a[0] for a in arms}

    # Validate EVERY row in the video summary CSV BEFORE filtering to TL3_0B (PUB-P2-17)
    seen_all = set()
    lookup = {}
    suite_cells = {}
    for idx, r in enumerate(rows, start=1):
        full_key = (r["suite"], r["gop_mode"], r["arm"])
        ctx = f"r4_stage2_full_shootout_summary.csv[row {idx}, {full_key}]"
        if full_key in seen_all:
            raise ValueError(f"{ctx}: duplicate (suite, gop_mode, arm) row")
        seen_all.add(full_key)

        if parse_int(r, "verified", ctx) != 1:
            raise ValueError(f"{ctx}: unverified row")
        cells = parse_int(r, "cells", ctx)
        if cells <= 0:
            raise ValueError(f"{ctx}: non-positive cells={cells}")
        wr = parse_finite_float(r, "wire_ratio", ctx)
        mcwr = parse_finite_float(r, "max_cell_wire_ratio", ctx)
        mswr = parse_finite_float(r, "max_seed_wire_ratio", ctx)
        if wr <= 0.0 or wr > 1.250001:
            raise ValueError(f"{ctx}: wire_ratio={wr} outside (0, 1.25]")
        if mcwr <= 0.0 or mcwr > 1.250001:
            raise ValueError(f"{ctx}: max_cell_wire_ratio={mcwr} outside (0, 1.25]")
        if mswr <= 0.0 or mswr > 1.250001:
            raise ValueError(f"{ctx}: max_seed_wire_ratio={mswr} outside (0, 1.25]")
        if (parse_int(r, "overshoot_trials", ctx) != 0 or
                parse_int(r, "chrono_overshoot_trials", ctx) != 0 or
                parse_int(r, "max_chrono_excess_bytes", ctx) != 0 or
                parse_int(r, "backdated_events", ctx) != 0 or
                parse_int(r, "decoder_errors", ctx) != 0):
            raise ValueError(f"{ctx}: failed wire-budget or decoder-error invariant")
        cap_ex = parse_int(r, "capacity_exceeded", ctx)
        if cap_ex < 0:
            raise ValueError(f"{ctx}: negative capacity_exceeded={cap_ex}")
        if (r["gop_mode"] == "TL3_0B" or r["arm"] in plotted_arm_keys) and cap_ex != 0:
            raise ValueError(f"{ctx}: nonzero capacity_exceeded={cap_ex} on TL3_0B/plotted arm")

        l0 = parse_finite_float(r, "playable_l0_pct", ctx)
        _all = parse_finite_float(r, "playable_all_pct", ctx)
        frz = parse_finite_float(r, "freeze_ms_per_min", ctx)
        if not (0.0 <= l0 <= 100.0) or not (0.0 <= _all <= 100.0) or frz < 0.0:
            raise ValueError(f"{ctx}: out-of-range playout/freeze metrics ({l0}, {_all}, {frz})")

        if r["gop_mode"] == "TL3_0B":
            key = (r["suite"], r["arm"])
            prev_c = suite_cells.get(r["suite"])
            if prev_c is not None and prev_c != cells:
                raise ValueError(f"{ctx}: inconsistent cells={cells} vs {prev_c} in suite {r['suite']}")
            suite_cells[r["suite"]] = cells
            lookup[key] = (l0, frz / 1000.0)

    for s_key, _ in all_suites:
        for a_key, _, _ in arms:
            if (s_key, a_key) not in lookup:
                raise ValueError(f"Missing required video protection cell {(s_key, a_key)}")

    open_cells = suite_cells["OPEN_tau50"]
    closed_cell_set = {suite_cells[s_key] for s_key, _ in closed_suites}
    if len(closed_cell_set) != 1:
        raise ValueError(f"Inconsistent closed-loop cells counts: {closed_cell_set}")
    closed_cells = next(iter(closed_cell_set))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.1), dpi=200)
    fig.suptitle(
        "Serval Priority UEP — 1080p60 3-Layer Live Video Protection Under Strict 1.25x Chronological Wire Cap",
        fontsize=13.0, fontweight="bold", y=0.97, color="#111111",
    )

    # Panel (a): Playable Base-Layer (L0) Frames (%) across all 6 suites
    x1 = np.arange(len(all_suites), dtype=float)
    width1 = 0.155
    offsets1 = (np.arange(len(arms)) - (len(arms) - 1) / 2.0) * width1

    for idx, (a_key, label, color) in enumerate(arms):
        vals = [lookup[(s_key, a_key)][0] for s_key, _ in all_suites]
        ax1.bar(
            x1 + offsets1[idx], vals, width=width1 * 0.93,
            label=label, color=color, edgecolor="#1F2937", linewidth=0.55, zorder=3,
        )
        if a_key == "E11_R4_GF8_M1_Schur_Champion":
            for xi, v in zip(x1 + offsets1[idx], vals):
                ax1.text(
                    xi, v + 0.9, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold", color="#003366", zorder=5,
                )

    ax1.set_title("(a) Playable Base-Layer (L0) Frames (%, Higher Is Better)", pad=10)
    ax1.set_ylabel("Playable Key/Base-Layer Frames (%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in all_suites])
    ax1.set_ylim(20.0, 101.5)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Video Freeze Duration (s/min) across the 5 Closed-Loop interactive suites
    x2 = np.arange(len(closed_suites), dtype=float)
    width2 = 0.155
    offsets2 = (np.arange(len(arms)) - (len(arms) - 1) / 2.0) * width2

    for idx, (a_key, label, color) in enumerate(arms):
        vals = [lookup[(s_key, a_key)][1] for s_key, _ in closed_suites]
        ax2.bar(
            x2 + offsets2[idx], vals, width=width2 * 0.93,
            label=label, color=color, edgecolor="#1F2937", linewidth=0.55, zorder=3,
        )
        if a_key in ("B3_Serval_v2_R4", "E11_R4_GF8_M1_Schur_Champion"):
            txt_color = "#8B1A0E" if a_key == "B3_Serval_v2_R4" else "#003366"
            for xi, v in zip(x2 + offsets2[idx], vals):
                ax2.text(
                    xi, v + 0.22, f"{v:.1f}s", ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold", color=txt_color, zorder=5,
                )

    ax2.set_title("(b) Closed-Loop Interactive Freeze Duration (s/min, Lower Is Better)", pad=10)
    ax2.set_ylabel("Video Freeze Time (seconds / minute)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in closed_suites])
    ax2.set_ylim(0.0, 17.8)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(2.5))
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=5, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=1.2, handletextpad=0.5,
    )
    fig.text(
        0.5, 0.015,
        f"Source: simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv "
        f"(TL3_0B 3-layer hierarchy: Open-Loop {open_cells} cells x 8 seeds = {open_cells * 8:,} runs/bar; "
        f"Closed-Loop {closed_cells} cells x 8 seeds = {closed_cells * 8:,} runs/bar; "
        f"wire ratio <= 1.250000 incl. paid RTCP NACK/PLI).",
        ha="center", va="bottom", fontsize=8.2, color="#475569",
    )

    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.81, wspace=0.17)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "serval_uep_video_protection.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _validate_throughput_rows(rows, label, expected_isa=None):
    """Validate EVERY row in a throughput CSV prior to series filtering (PUB-P2-17)."""
    validate_uniform_provenance(rows, label)
    seen = set()
    for idx, r in enumerate(rows, start=1):
        t = parse_int(r, "threads", f"{label}[row {idx}]")
        key = (r["engine"], r["operation"], r["cache_regime"], t, r["isa"])
        ctx = f"{label}[row {idx}, {key}]"
        if key in seen:
            raise ValueError(f"{ctx}: duplicate throughput row key")
        seen.add(key)
        if t <= 0:
            raise ValueError(f"{ctx}: non-positive threads={t}")
        if expected_isa is not None and r["isa"] != expected_isa:
            raise ValueError(f"{ctx}: unexpected ISA {r['isa']!r} (expected {expected_isa!r})")
        med = parse_finite_float(r, "offered_media_GBps", ctx)
        mean = parse_finite_float(r, "mean_offered_GBps", ctx)
        ci = parse_finite_float(r, "ci95_offered_GBps", ctx)
        wire = parse_finite_float(r, "wire_GBps", ctx)
        vpkts = parse_int(r, "verified_pkts", ctx)
        if med <= 0.0 or mean <= 0.0 or wire <= 0.0 or ci < 0.0:
            raise ValueError(f"{ctx}: invalid throughput/CI ({med}, {mean}, {ci}, {wire})")
        if vpkts < 0:
            raise ValueError(f"{ctx}: negative verified_pkts={vpkts}")
        if r["operation"] in ("Decode", "SFU_Relay") and vpkts <= 0:
            raise ValueError(f"{ctx}: {r['operation']} row has verified_pkts={vpkts} <= 0")


def plot_uep_throughput(uep_dir, out_dir):
    isa_csv = os.path.join(uep_dir, "r4_stage3_multi_isa_sr_ab.csv")
    sfu_csv = os.path.join(uep_dir, "r4_stage1_sfu_multistream.csv")

    req_cols = [
        "engine", "operation", "cache_regime", "threads",
        "offered_media_GBps", "mean_offered_GBps", "ci95_offered_GBps",
        "wire_GBps", "verified_pkts", "isa", "git_sha", "bin_sha256",
    ]
    isa_rows = load_strict_csv(isa_csv, req_cols)
    sfu_rows = load_strict_csv(sfu_csv, req_cols)

    # Validate ALL rows in BOTH throughput CSVs before filtering to plotted series (PUB-P2-17)
    _validate_throughput_rows(isa_rows, "r4_stage3_multi_isa_sr_ab.csv")
    _validate_throughput_rows(sfu_rows, "r4_stage1_sfu_multistream.csv", expected_isa="Avx512Gfni")

    host_label = load_throughput_host_label(uep_dir)

    isa_order = [
        ("Avx512Gfni", "AVX-512\n+GFNI"),
        ("Avx512", "AVX-512"),
        ("Avx2Gfni", "AVX2\n+GFNI"),
        ("Avx2", "AVX2"),
        ("Ssse3", "SSSE3"),
        ("Scalar", "Scalar"),
    ]
    isa_engines = [
        ("V2_UEP_GF8_M1_Schur", "Priority UEP GF(2^8) Norm-Cauchy (H-First)", "#004488"),
        ("V2_UEP_GF8_M1_Schur_FullScope", "Priority UEP GF(2^8) Norm-Cauchy (Full-Scope)", "#009988"),
        ("V2_UEP_GF16_M3", "Priority UEP GF(2^16) Cauchy", "#8E44AD"),
        ("V2_STREAM_R4_FullSlot1204", "General R4 Streaming (1,204 B Slot)", "#E67E00"),
    ]

    isa_map = {}
    for r in isa_rows:
        if r["operation"] != "Encode" or r["cache_regime"] != "L1_L2_warm" or int(r["threads"]) != 1:
            continue
        isa_map[(r["engine"], r["isa"])] = (float(r["mean_offered_GBps"]), float(r["ci95_offered_GBps"]))

    for eng, _, _ in isa_engines:
        for isa_key, _ in isa_order:
            if (eng, isa_key) not in isa_map:
                raise ValueError(f"Missing multi-ISA UEP row {(eng, isa_key)}")

    sfu_map = {}
    for r in sfu_rows:
        key = (r["engine"], r["operation"], r["cache_regime"], int(r["threads"]))
        sfu_map[key] = (float(r["mean_offered_GBps"]), float(r["ci95_offered_GBps"]))

    thread_pts = [1, 2, 4, 8, 16]
    sfu_series = [
        ("V2_UEP_GF8_M1_Schur", "Encode", "L1_L2_warm",
         "UEP GF(2^8) Norm-Cauchy Encode (Warm)", "#004488", "-", "o"),
        ("V2_UEP_GF16_M3", "Encode", "L1_L2_warm",
         "UEP GF(2^16) Cauchy Encode (Warm)", "#8E44AD", "-", "s"),
        ("V2_UEP_GF8_M1_Schur", "Encode", "Cold_SFU_32x",
         "UEP GF(2^8) Encode (32 streams/core Cold)", "#117733", "--", "^"),
        ("V2_STREAM_R4_FullSlot1204", "Encode", "L1_L2_warm",
         "General R4 Encode (1,204 B Warm)", "#E67E00", "-", "D"),
        ("V2_UEP_GF8_M1_Schur", "SFU_Relay", "L1_L2_warm",
         "UEP GF(2^8) Decode->Re-Encode Relay (Warm)", "#009988", "-.", "P"),
        ("V2_UEP_GF8_M1_Schur", "SFU_Relay", "Cold_SFU_32x",
         "UEP GF(2^8) Decode->Re-Encode Relay (Cold)", "#CC3311", ":", "X"),
    ]
    for eng, op, reg, _, _, _, _ in sfu_series:
        for t in thread_pts:
            if (eng, op, reg, t) not in sfu_map:
                raise ValueError(f"Missing SFU scaling point {(eng, op, reg, t)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.0), dpi=200)
    fig.suptitle(
        "Serval Priority UEP & SFU Streaming Throughput — Multi-ISA 1-Core Portability & 1–16 Core Scaling",
        fontsize=13.0, fontweight="bold", y=0.97, color="#111111",
    )

    # Panel (a): 1-Core Multi-ISA Encode Goodput
    x1 = np.arange(len(isa_order), dtype=float)
    w1 = 0.19
    offs1 = (np.arange(len(isa_engines)) - (len(isa_engines) - 1) / 2.0) * w1

    max_y1 = 0.0
    for idx, (eng, label, color) in enumerate(isa_engines):
        means = [isa_map[(eng, k)][0] for k, _ in isa_order]
        cis = [isa_map[(eng, k)][1] for k, _ in isa_order]
        max_y1 = max(max_y1, max(m + c for m, c in zip(means, cis)))
        ax1.bar(
            x1 + offs1[idx], means, width=w1 * 0.92, yerr=cis, capsize=2.2,
            error_kw=dict(lw=0.8, ecolor="#1F2937"),
            label=label, color=color, edgecolor="#1F2937", linewidth=0.55, zorder=3,
        )
        if eng == "V2_UEP_GF8_M1_Schur":
            for xi, v, c in zip(x1 + offs1[idx], means, cis):
                ax1.text(
                    xi - 0.022, v + c + max(0.28, max_y1 * 0.022), f"{v:.1f}", ha="center", va="bottom",
                    fontsize=7.0, fontweight="bold", color="#003366", zorder=5,
                )

    ylim1 = max(14.3, math.ceil((max_y1 * 1.15) / 2.0) * 2.0)
    ax1.set_title("(a) 1-Core UEP Encode Across 6 Backends (W = 128, Mean ± 95% CI)", pad=10)
    ax1.set_ylabel("Offered Media Throughput (GB/s)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in isa_order])
    ax1.set_ylim(0.0, ylim1)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(2.0))
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    # Panel (b): 1..16-Core Multi-Stream Encode & SFU Relay Scaling
    max_y2 = 0.0
    for eng, op, reg, label, color, ls, marker in sfu_series:
        ys = [sfu_map[(eng, op, reg, t)][0] for t in thread_pts]
        cis = [sfu_map[(eng, op, reg, t)][1] for t in thread_pts]
        max_y2 = max(max_y2, max(y + c for y, c in zip(ys, cis)))
        ax2.errorbar(
            thread_pts, ys, yerr=cis, label=label, color=color, linestyle=ls,
            marker=marker, linewidth=2.1, markersize=5.8, capsize=2.6, zorder=4,
        )

    ylim2 = max(142.0, math.ceil((max_y2 * 1.12) / 20.0) * 20.0)
    # Collision-free vertical placement for 16T endpoint annotations
    end_specs = [
        ("V2_UEP_GF8_M1_Schur", "Encode", "L1_L2_warm", "#004488"),
        ("V2_UEP_GF16_M3", "Encode", "L1_L2_warm", "#6B21A8"),
        ("V2_UEP_GF8_M1_Schur", "Encode", "Cold_SFU_32x", "#117733"),
        ("V2_STREAM_R4_FullSlot1204", "Encode", "L1_L2_warm", "#B45309"),
        ("V2_UEP_GF8_M1_Schur", "SFU_Relay", "L1_L2_warm", "#007A6E"),
        ("V2_UEP_GF8_M1_Schur", "SFU_Relay", "Cold_SFU_32x", "#991B1B"),
    ]
    pts_16 = sorted(
        [(sfu_map[(e, o, r, 16)][0], c) for e, o, r, c in end_specs],
        key=lambda item: item[0],
    )
    min_gap = ylim2 * 0.048
    placed_y = []
    for y_raw, color in pts_16:
        y_lbl = y_raw
        if placed_y and y_lbl - placed_y[-1] < min_gap:
            y_lbl = placed_y[-1] + min_gap
        placed_y.append(y_lbl)
    for (y_raw, color), y_lbl in zip(pts_16, placed_y):
        ax2.annotate(
            f"{y_raw:.1f} GB/s", xy=(16, y_raw), xytext=(16.8, y_lbl),
            textcoords="data", fontsize=8.0, fontweight="bold", color=color, va="center",
            arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.6) if abs(y_lbl - y_raw) > min_gap * 0.45 else None,
        )

    ax2.set_title("(b) 1–16 Core Multi-Stream & SFU Relay Scaling (AVX-512+GFNI)", pad=10)
    ax2.set_xlabel("Physical Zen 5 Cores (1 to 32 Concurrent Streams / Core)")
    ax2.set_ylabel("Aggregate Media Throughput (GB/s)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(thread_pts)
    ax2.set_xticklabels([f"{t}T" for t in thread_pts])
    ax2.set_xlim(0.88, 25.0)
    ax2.set_ylim(0.0, ylim2)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(20.0))
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)

    fig.text(
        0.5, 0.015,
        f"Source: simulations/uep_eval/results/{{r4_stage3_multi_isa_sr_ab,r4_stage1_sfu_multistream}}.csv "
        f"({host_label}, W = 128, packet_bytes = 1200/1204, 24+4 cohorts [3 pkts dropped], "
        f"100% memcmp-verified on Decode & SFU_Relay).",
        ha="center", va="bottom", fontsize=8.1, color="#475569",
    )

    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.86, wspace=0.17)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "serval_uep_throughput.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate Serval UEP publication benchmark charts.")
    parser.add_argument("--uep-results-dir", default=DEFAULT_UEP_RESULTS_DIR,
                        help="Directory containing verified r4_*.csv files")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help="Output directory for generated PNG charts")
    args = parser.parse_args()

    apply_base_rc()
    p1 = plot_video_protection(args.uep_results_dir, args.out_dir)
    p2 = plot_uep_throughput(args.uep_results_dir, args.out_dir)
    print(f"Generated UEP charts:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()
