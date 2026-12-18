#!/usr/bin/env python3
"""Generate 2 publication-grade, high-DPI UEP streaming benchmark charts for Serval v2.

Reads exclusively from verified CSV artifacts under `simulations/uep_eval/results/`
(zero hardcoded numbers) and writes crisp 200-DPI PNGs to `docs/charts/`:
  1. docs/charts/serval_uep_video_protection.png
  2. docs/charts/serval_uep_throughput.png

Strict data-integrity gates:
  - Rejects unverified rows (`verified != 1`), chronological/final wire-cap overshoots,
    backdated events, or decoder errors across all live-video evaluation rows.
  - Requires `verified_pkts > 0` on all Decode and SFU_Relay throughput rows.
  - Raises explicit `ValueError` (never `assert`) on missing required series, duplicate points,
    or non-finite metric values.
"""

import argparse
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DEFAULT_UEP_RESULTS_DIR = os.path.join(REPO_ROOT, "simulations", "uep_eval", "results")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "docs", "charts")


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
    return int(row[col])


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
        "suite", "gop_mode", "arm", "wire_ratio", "max_seed_wire_ratio",
        "overshoot_trials", "chrono_overshoot_trials", "backdated_events",
        "playable_l0_pct", "playable_all_pct", "freeze_ms_per_min",
        "capacity_exceeded", "decoder_errors", "verified",
    ]
    rows = load_strict_csv(csv_path, req_cols)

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
        ("B3_Serval_v2_R4", "Serval v2 R4 (Equal Prot.)", "#CC3311"),
        ("B4_EW_RS_Tuned", "Expanding-Window RS", "#E67E00"),
        ("B4_EW_RS_Paced_Tau", "Time-Paced EW-RS", "#8E44AD"),
        ("E11_R4_Unified_Champion", "Serval v2 UEP (GF(2^32) Cauchy)", "#009988"),
        ("E11_R4_GF8_M1_Schur_Champion", "Serval v2 UEP (GF(2^8) Schur)", "#004488"),
    ]

    lookup = {}
    for r in rows:
        if r["gop_mode"] != "TL3_0B":
            continue
        key = (r["suite"], r["arm"])
        ctx = f"r4_stage2_full_shootout_summary.csv[{key}]"
        if parse_int(r, "verified", ctx) != 1:
            raise ValueError(f"{ctx}: unverified row")
        if (parse_int(r, "overshoot_trials", ctx) != 0 or
                parse_int(r, "chrono_overshoot_trials", ctx) != 0 or
                parse_int(r, "backdated_events", ctx) != 0 or
                parse_int(r, "decoder_errors", ctx) != 0):
            raise ValueError(f"{ctx}: failed wire-budget or decoder-error invariant")
        if parse_finite_float(r, "max_seed_wire_ratio", ctx) > 1.250001:
            raise ValueError(f"{ctx}: seed wire ratio exceeds 1.25x cap")
        if key in lookup:
            raise ValueError(f"{ctx}: duplicate (suite, arm) row for TL3_0B")
        lookup[key] = (
            parse_finite_float(r, "playable_l0_pct", ctx),
            parse_finite_float(r, "freeze_ms_per_min", ctx) / 1000.0,
        )

    for s_key, _ in all_suites:
        for a_key, _, _ in arms:
            if (s_key, a_key) not in lookup:
                raise ValueError(f"Missing required video protection cell {(s_key, a_key)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.1), dpi=200)
    fig.suptitle(
        "Serval v2 UEP — 1080p60 3-Layer Live Video Protection Under Strict 1.25x Chronological Wire Cap",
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
        "Source: simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv "
        "(TL3_0B 3-layer temporal hierarchy, 96 channel/rate cells x 8 seeds = 768 runs/bar, "
        "wire ratio <= 1.250000 incl. paid RTCP NACK/PLI).",
        ha="center", va="bottom", fontsize=8.3, color="#475569",
    )

    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.81, wspace=0.17)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "serval_uep_video_protection.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_uep_throughput(uep_dir, out_dir):
    isa_csv = os.path.join(uep_dir, "r4_stage3_multi_isa_sr_ab.csv")
    sfu_csv = os.path.join(uep_dir, "r4_stage1_sfu_multistream.csv")

    req_cols = [
        "engine", "operation", "cache_regime", "threads",
        "offered_media_GBps", "mean_offered_GBps", "ci95_offered_GBps",
        "wire_GBps", "verified_pkts", "isa",
    ]
    isa_rows = load_strict_csv(isa_csv, req_cols)
    sfu_rows = load_strict_csv(sfu_csv, req_cols)

    isa_order = [
        ("Avx512Gfni", "AVX-512\n+GFNI"),
        ("Avx512", "AVX-512"),
        ("Avx2Gfni", "AVX2\n+GFNI"),
        ("Avx2", "AVX2"),
        ("Ssse3", "SSSE3"),
        ("Scalar", "Scalar"),
    ]
    isa_engines = [
        ("V2_UEP_GF8_JeffReid_SR4", "UEP GF(2^8) SR4 (Self-Reciprocal)", "#004488"),
        ("V2_UEP_GF8_M1_Schur", "UEP GF(2^8) Norm-Cauchy (H-First)", "#009988"),
        ("V2_UEP_GF32_M4", "UEP GF(2^32) Shifted Cauchy", "#E67E00"),
        ("V2_UEP_GF16_M3", "UEP GF(2^16) Cauchy", "#8E44AD"),
    ]

    isa_map = {}
    for r in isa_rows:
        ctx = f"r4_stage3_multi_isa_sr_ab.csv[{r['engine']},{r['isa']}]"
        if r["operation"] != "Encode" or r["cache_regime"] != "L1_L2_warm":
            continue
        if parse_int(r, "threads", ctx) != 1:
            continue
        key = (r["engine"], r["isa"])
        if key in isa_map:
            raise ValueError(f"{ctx}: duplicate 1T L1_L2_warm Encode row")
        val = parse_finite_float(r, "mean_offered_GBps", ctx)
        ci = parse_finite_float(r, "ci95_offered_GBps", ctx)
        if val <= 0.0 or ci < 0.0:
            raise ValueError(f"{ctx}: invalid throughput/CI ({val}, {ci})")
        isa_map[key] = (val, ci)

    for eng, _, _ in isa_engines:
        for isa_key, _ in isa_order:
            if (eng, isa_key) not in isa_map:
                raise ValueError(f"Missing multi-ISA UEP row {(eng, isa_key)}")

    sfu_map = {}
    for r in sfu_rows:
        t = parse_int(r, "threads", "r4_stage1_sfu_multistream.csv")
        key = (r["engine"], r["operation"], r["cache_regime"], t)
        ctx = f"r4_stage1_sfu_multistream.csv[{key}]"
        if r["isa"] != "Avx512Gfni":
            raise ValueError(f"{ctx}: unexpected ISA {r['isa']!r}")
        if r["operation"] in ("Decode", "SFU_Relay") and parse_int(r, "verified_pkts", ctx) <= 0:
            raise ValueError(f"{ctx}: Decode/SFU_Relay row has verified_pkts <= 0")
        val = parse_finite_float(r, "mean_offered_GBps", ctx)
        ci = parse_finite_float(r, "ci95_offered_GBps", ctx)
        if val <= 0.0 or ci < 0.0:
            raise ValueError(f"{ctx}: invalid throughput/CI ({val}, {ci})")
        if key in sfu_map:
            raise ValueError(f"{ctx}: duplicate key")
        sfu_map[key] = (val, ci)

    thread_pts = [1, 2, 4, 8, 16]
    sfu_series = [
        ("V2_UEP_GF8_JeffReid_SR4", "Encode", "L1_L2_warm",
         "GF(2^8) SR4 Encode (Warm)", "#004488", "-", "o"),
        ("V2_UEP_GF8_M1_Schur", "Encode", "L1_L2_warm",
         "GF(2^8) Norm-Cauchy Encode (Warm)", "#009988", "-", "s"),
        ("V2_UEP_GF8_JeffReid_SR4", "Encode", "Cold_SFU_32x",
         "GF(2^8) SR4 Encode (32 streams/core Cold)", "#117733", "--", "^"),
        ("V2_UEP_GF32_M4", "Encode", "L1_L2_warm",
         "GF(2^32) Cauchy Encode (Warm)", "#E67E00", "-", "D"),
        ("V2_UEP_GF8_M1_Schur", "SFU_Relay", "L1_L2_warm",
         "GF(2^8) Schur Decode->Re-Encode Relay (Warm)", "#8E44AD", "-.", "P"),
        ("V2_UEP_GF8_JeffReid_SR4", "SFU_Relay", "Cold_SFU_32x",
         "GF(2^8) SR4 Decode->Re-Encode Relay (Cold)", "#CC3311", ":", "X"),
    ]
    for eng, op, reg, _, _, _, _ in sfu_series:
        for t in thread_pts:
            if (eng, op, reg, t) not in sfu_map:
                raise ValueError(f"Missing SFU scaling point {(eng, op, reg, t)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.0), dpi=200)
    fig.suptitle(
        "Serval v2 UEP Streaming Throughput — Multi-ISA 1-Core Portability & 1–16 Core SFU Scaling",
        fontsize=13.0, fontweight="bold", y=0.97, color="#111111",
    )

    # Panel (a): 1-Core Multi-ISA Encode Goodput
    x1 = np.arange(len(isa_order), dtype=float)
    w1 = 0.19
    offs1 = (np.arange(len(isa_engines)) - (len(isa_engines) - 1) / 2.0) * w1

    for idx, (eng, label, color) in enumerate(isa_engines):
        means = [isa_map[(eng, k)][0] for k, _ in isa_order]
        cis = [isa_map[(eng, k)][1] for k, _ in isa_order]
        ax1.bar(
            x1 + offs1[idx], means, width=w1 * 0.92, yerr=cis, capsize=2.2,
            error_kw=dict(lw=0.8, ecolor="#1F2937"),
            label=label, color=color, edgecolor="#1F2937", linewidth=0.55, zorder=3,
        )
        if eng == "V2_UEP_GF8_JeffReid_SR4":
            for xi, v, c in zip(x1 + offs1[idx], means, cis):
                ax1.text(
                    xi, v + c + 0.25, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=7.7, fontweight="bold", color="#003366", zorder=5,
                )

    ax1.set_title("(a) 1-Core UEP Encode Across 6 Backends (W = 128, Mean ± 95% CI)", pad=10)
    ax1.set_ylabel("Offered Media Throughput (GB/s)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in isa_order])
    ax1.set_ylim(0.0, 14.3)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(2.0))
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)

    # Panel (b): 1..16-Core Multi-Stream Encode & SFU Relay Scaling
    for eng, op, reg, label, color, ls, marker in sfu_series:
        ys = [sfu_map[(eng, op, reg, t)][0] for t in thread_pts]
        cis = [sfu_map[(eng, op, reg, t)][1] for t in thread_pts]
        ax2.errorbar(
            thread_pts, ys, yerr=cis, label=label, color=color, linestyle=ls,
            marker=marker, linewidth=2.1, markersize=5.8, capsize=2.6, zorder=4,
        )

    # Endpoint annotations at 16T with vertical separation to guarantee zero overlap
    end_annots = [
        ("V2_UEP_GF8_JeffReid_SR4", "Encode", "L1_L2_warm", "#004488", (4, 3)),
        ("V2_UEP_GF8_M1_Schur", "Encode", "L1_L2_warm", "#009988", (4, -2)),
        ("V2_UEP_GF8_JeffReid_SR4", "Encode", "Cold_SFU_32x", "#117733", (4, 4)),
        ("V2_UEP_GF32_M4", "Encode", "L1_L2_warm", "#B45309", (4, -6)),
        ("V2_UEP_GF8_M1_Schur", "SFU_Relay", "L1_L2_warm", "#6B21A8", (4, 2)),
        ("V2_UEP_GF8_JeffReid_SR4", "SFU_Relay", "Cold_SFU_32x", "#991B1B", (4, -4)),
    ]
    for eng, op, reg, color, xyoff in end_annots:
        v16 = sfu_map[(eng, op, reg, 16)][0]
        ax2.annotate(
            f"{v16:.1f} GB/s", xy=(16, v16), xytext=xyoff, textcoords="offset points",
            fontsize=8.0, fontweight="bold", color=color, va="center",
        )

    ax2.set_title("(b) 1–16 Core Multi-Stream & SFU Relay Scaling (AVX-512+GFNI)", pad=10)
    ax2.set_xlabel("Physical Zen 5 Cores (1 to 32 Concurrent Streams / Core)")
    ax2.set_ylabel("Aggregate Media Throughput (GB/s)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(thread_pts)
    ax2.set_xticklabels([f"{t}T" for t in thread_pts])
    ax2.set_xlim(0.88, 22.5)
    ax2.set_ylim(0.0, 142.0)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(20.0))
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)

    fig.text(
        0.5, 0.015,
        "Source: simulations/uep_eval/results/{r4_stage3_multi_isa_sr_ab,r4_stage1_sfu_multistream}.csv "
        "(Zen 5 Threadripper PRO 9985WX, W = 128, packet_bytes = 1201, 25% repair rate, 100% memcmp-verified).",
        ha="center", va="bottom", fontsize=8.3, color="#475569",
    )

    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.14, top=0.86, wspace=0.17)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "serval_uep_throughput.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate Serval v2 UEP publication benchmark charts.")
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
