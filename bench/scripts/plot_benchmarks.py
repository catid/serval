#!/usr/bin/env python3
"""Generate 6 publication-grade, high-DPI log-scale benchmark charts for Serval.

Reads exclusively from measured CSV files under `results/` and `results/competitors/`
(zero hardcoded numbers) and writes crisp 200-DPI PNGs to `docs/charts/`:
  1. docs/charts/mode1_isa_scaling.png
  2. docs/charts/mode1_vs_competitors.png
  3. docs/charts/diode_isa_throughput.png
  4. docs/charts/horizon_isa_independence.png
  5. docs/charts/mode2_isa_and_competitors.png
  6. docs/charts/multicore_64t_scaling.png
"""

import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
COMP_DIR = os.path.join(RESULTS_DIR, "competitors")
OUT_DIR = os.path.join(REPO_ROOT, "docs", "charts")

# High-contrast, colorblind-safe palette for the 6 x86-64 CPU ISAs
ISA_ORDER = ["avx512_gfni", "avx512", "avx2_gfni", "avx2", "avx128", "ssse3"]
ISA_STYLE = {
    "avx512_gfni": dict(label="AVX-512+GFNI", color="#004488", ls="-",  marker="o", lw=2.5, ms=6.2, zorder=6),
    "avx512":      dict(label="AVX-512",      color="#00A8E8", ls="-",  marker="^", lw=2.1, ms=5.8, zorder=5),
    "avx2_gfni":   dict(label="AVX2+GFNI",    color="#117733", ls="--", marker="s", lw=2.2, ms=5.6, zorder=4),
    "avx2":        dict(label="AVX2",         color="#E67E00", ls="--", marker="D", lw=2.1, ms=5.4, zorder=3),
    "avx128":      dict(label="AVX-128",      color="#AA3377", ls="-.", marker="p", lw=2.0, ms=6.0, zorder=2),
    "ssse3":       dict(label="SSSE3",        color="#CC3311", ls=":",  marker="X", lw=2.0, ms=5.8, zorder=1),
}

# Distinct high-contrast palette for competitor codecs
CODEC_STYLE = {
    "serval_512": dict(label="Serval (AVX-512+GFNI)", color="#004488", ls="-",  marker="o", lw=2.6, ms=6.4, zorder=8),
    "serval_256": dict(label="Serval (AVX2)",         color="#009988", ls="-",  marker="s", lw=2.2, ms=5.8, zorder=7),
    "wirehair_v1":dict(label="Wirehair V1 (AVX-512+GFNI)", color="#D62728", ls="--", marker="^", lw=2.1, ms=6.0, zorder=6),
    "wirehair_v2":dict(label="Wirehair V2 (AVX-512+GFNI)", color="#D99B00", ls="-.", marker="v", lw=2.1, ms=6.0, zorder=5),
    "raptorq":    dict(label="RaptorQ (cberner, GFNI)",    color="#8E44AD", ls=":",  marker="D", lw=2.1, ms=5.4, zorder=4),
    "fecal":      dict(label="Fecal (AVX2)",               color="#8C564B", ls="-.", marker="P", lw=1.9, ms=5.8, zorder=3),
    "siamese":    dict(label="Siamese (AVX2)",             color="#D62728", ls="--", marker="^", lw=2.1, ms=6.0, zorder=6),
    "ccat":       dict(label="CauchyCaterpillar (AVX2)",   color="#F37021", ls="-.", marker="D", lw=2.2, ms=8.0, zorder=9),
    "swif":       dict(label="SWiF-Codec (RFC 8681)",      color="#8E44AD", ls=":",  marker="X", lw=2.1, ms=6.0, zorder=4),
    "cauchy_ref": dict(label="Direct SIMD Cauchy O(W)",    color="#555555", ls=":",  marker=".", lw=1.8, ms=6.5, zorder=2),
    "cheetah":    dict(label="Cheetah Fixed RS (R=K)",     color="#222222", ls=":",  marker="*", lw=2.0, ms=7.2, zorder=5),
    "leopard":    dict(label="Leopard2 Fixed RS (R=K)",    color="#6B8E23", ls="--", marker="h", lw=2.0, ms=6.0, zorder=4),
}


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def configure_rc():
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "legend.framealpha": 0.96,
        "legend.edgecolor": "#CCCCCC",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
    })


POW2_LABELS = {
    1024: "1K",
    2048: "2K",
    4096: "4K",
    8192: "8K",
    16384: "16K",
    32768: "32K",
    65536: "64K",
    131072: "128K",
    262144: "256K",
    524288: "512K",
    16777216: "16.8M",
}


def fmt_count(x, _pos=None):
    if x <= 0:
        return ""
    xi = int(round(x))
    if abs(x - xi) < 1e-6 and xi in POW2_LABELS:
        return POW2_LABELS[xi]
    if x >= 1e9:
        v = x / 1e9
        return f"{v:.3g}B"
    if x >= 1e6:
        v = x / 1e6
        return f"{v:.3g}M"
    if x >= 1e3:
        v = x / 1e3
        return f"{v:.3g}K"
    return f"{x:g}"


def fmt_gbps(y, _pos=None):
    if y <= 0:
        return ""
    if y >= 1000:
        return f"{y/1000:g} TB/s"
    if y >= 1:
        return f"{y:g}"
    return f"{y:g}"


def style_log_axes(ax, xticks=None, yticks=None, xfmt=fmt_count, yfmt=fmt_gbps, xlog=True, ylog=True):
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    if xticks is not None:
        ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(xfmt))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    if yticks is not None:
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(yfmt))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    else:
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(yfmt))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which="major", color="#D0D4DC", linestyle="-", linewidth=0.75, alpha=0.9)
    ax.grid(True, which="minor", color="#E8EBF0", linestyle=":", linewidth=0.5, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig, filename):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[plot_benchmarks] Wrote {path}")


# ============================================================================
# Chart 1: Mode 1 Block Fountain Encode & Decode across all 6 CPU ISAs
# ============================================================================
def plot_mode1_isa_scaling():
    rows = load_csv(os.path.join(RESULTS_DIR, "serval_mode1_scaling.csv"))
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["status"] != "ok":
            continue
        if r["threads"] != "1" or r["scale_mode"] != "single_stream":
            continue
        if r["loss_pct"] != "50.0" or r["horizon_start_id"] != "0":
            continue
        S = int(r["S"])
        if S not in (1408, 65536):
            continue
        K = int(r["K"])
        isa = r["isa"]
        data[(S, "enc")][isa].append((K, float(r["encode_gbps"])))
        data[(S, "dec")][isa].append((K, float(r["decode_gbps"])))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    panels = [
        (axes[0, 0], (1408, "enc"),  "Mode 1 Encode — S = 1,408 B (MTU, 50% Loss, 1T)"),
        (axes[0, 1], (1408, "dec"),  "Mode 1 Decode — S = 1,408 B (MTU, 50% Loss, 1T)"),
        (axes[1, 0], (65536, "enc"), "Mode 1 Encode — S = 64 KiB (Bulk, 50% Loss, 1T)"),
        (axes[1, 1], (65536, "dec"), "Mode 1 Decode — S = 64 KiB (Bulk, 50% Loss, 1T)"),
    ]

    xticks = [64, 256, 1024, 4096, 16384, 65536, 262144]
    yticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]

    handles, labels = [], []
    for idx, (ax, key, title) in enumerate(panels):
        for isa in ISA_ORDER:
            pts = sorted(data[key].get(isa, []))
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            st = ISA_STYLE[isa]
            line, = ax.plot(xs, ys, label=st["label"], color=st["color"], ls=st["ls"],
                            marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                            markeredgecolor="#FFFFFF", markeredgewidth=0.6)
            if idx == 0:
                handles.append(line)
                labels.append(st["label"])

        ax.set_title(title, pad=8)
        ax.set_xlabel("Source Packets K (log scale)")
        ax.set_ylabel("Effective Payload Throughput (GB/s)")
        style_log_axes(ax, xticks=xticks, yticks=yticks)
        ax.set_xlim(48, 360000)
        ax.set_ylim(0.12, 32)

    fig.suptitle("Serval Mode 1 (Block Fountain): Multi-ISA CPU Throughput Scaling (1 Core, Threadripper 9980X)",
                 fontsize=13.5, fontweight="bold", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=6, frameon=True, handlelength=2.4, columnspacing=1.2)
    fig.text(0.5, 0.005,
             "Active field tier at 50% loss (by max_coord): K = 64 uses Tier 1 GF(2^8); K = 1K–16K use Tier 2 GF(2^16); "
             "K = 50K–256K use Tier 3 GF(2^32) (since next_pow2(50,000) = 65,536).",
             ha="center", fontsize=8.5, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.025, 1, 0.905])
    save_fig(fig, "mode1_isa_scaling.png")


# ============================================================================
# Chart 2: Mode 1 Encode & Decode vs Competitors (log-log)
# ============================================================================
def plot_mode1_vs_competitors():
    serval_rows = load_csv(os.path.join(RESULTS_DIR, "serval_mode1_scaling.csv"))
    comp_rows = load_csv(os.path.join(COMP_DIR, "mode1_fountain.csv"))

    series = defaultdict(lambda: defaultdict(list))
    for r in serval_rows:
        if r["status"] != "ok" or r["threads"] != "1" or r["scale_mode"] != "single_stream":
            continue
        if r["loss_pct"] != "50.0" or r["horizon_start_id"] != "0":
            continue
        S = int(r["S"])
        K = int(r["K"])
        if r["isa"] == "avx512_gfni":
            series[(S, "enc")]["serval_512"].append((K, float(r["encode_gbps"])))
            series[(S, "dec")]["serval_512"].append((K, float(r["decode_gbps"])))
        elif r["isa"] == "avx2":
            series[(S, "enc")]["serval_256"].append((K, float(r["encode_gbps"])))
            series[(S, "dec")]["serval_256"].append((K, float(r["decode_gbps"])))

    for r in comp_rows:
        if r["status"] != "ok" or r["threads"] != "1" or r["scale_mode"] != "single_stream":
            continue
        if r["loss_pct"] != "50.0" or r["horizon_start_id"] != "0":
            continue
        S = int(r["S"])
        K = int(r["K"])
        key_c = None
        if r["codec"] == "wirehair" and r["variant"] == "wirehair_v1_reuse":
            key_c = "wirehair_v1"
        elif r["codec"] == "wirehair" and r["variant"] == "wirehair_v2_borrowed":
            key_c = "wirehair_v2"
        elif r["codec"] == "raptorq":
            key_c = "raptorq"
        elif r["codec"] == "fecal":
            key_c = "fecal"
        if key_c:
            series[(S, "enc")][key_c].append((K, float(r["encode_gbps"])))
            series[(S, "dec")][key_c].append((K, float(r["decode_gbps"])))

    codec_order = ["serval_512", "serval_256", "wirehair_v1", "wirehair_v2", "raptorq", "fecal"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    panels = [
        (axes[0, 0], (1408, "enc"),  "Mode 1 Encode — S = 1,408 B (50% Loss, 1T)"),
        (axes[0, 1], (1408, "dec"),  "Mode 1 Decode — S = 1,408 B (50% Loss, 1T)"),
        (axes[1, 0], (65536, "enc"), "Mode 1 Encode — S = 64 KiB* (50% Loss, 1T)"),
        (axes[1, 1], (65536, "dec"), "Mode 1 Decode — S = 64 KiB* (50% Loss, 1T)"),
    ]

    xticks = [64, 256, 1024, 4096, 16384, 65536, 262144]
    yticks = [0.002, 0.01, 0.05, 0.2, 0.5, 1, 2, 5, 10, 20, 50]

    handles, labels = [], []
    for idx, (ax, key, title) in enumerate(panels):
        for ck in codec_order:
            pts = sorted(series[key].get(ck, []))
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            st = CODEC_STYLE[ck]
            line, = ax.plot(xs, ys, label=st["label"], color=st["color"], ls=st["ls"],
                            marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                            markeredgecolor="#FFFFFF", markeredgewidth=0.6)
            if idx == 0:
                handles.append(line)
                labels.append(st["label"])

        ax.set_title(title, pad=8)
        ax.set_xlabel("Source Packets K (log scale)")
        ax.set_ylabel("Effective Payload Throughput (GB/s)")
        style_log_axes(ax, xticks=xticks, yticks=yticks)
        ax.set_xlim(48, 360000)
        if key[1] == "dec":
            ax.set_ylim(0.0015, 32)
        else:
            ax.set_ylim(0.05, 32)
        # Capability ceiling lines for RaptorQ (56,403) & Wirehair (64,000)
        ax.axvline(56403, color="#8E44AD", ls=":", lw=1.0, alpha=0.65)
        ax.axvline(64000, color="#D62728", ls="--", lw=1.0, alpha=0.65)
        y_top = ax.get_ylim()[1]
        ax.text(50000, y_top * 0.72, "RaptorQ\nmax 56.4K", fontsize=7.5, color="#8E44AD", ha="right", va="top")
        ax.text(72000, y_top * 0.72, "Wirehair\nmax 64K", fontsize=7.5, color="#D62728", ha="left", va="top")

    fig.suptitle("Mode 1 (Block Fountain): Serval vs. Wirehair, RaptorQ & Fecal (1 Core, 50% Loss)",
                 fontsize=13.5, fontweight="bold", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=3, frameon=True, handlelength=2.4, columnspacing=1.5)
    fig.text(0.5, 0.005,
             "*RaptorQ RFC 6330 16-bit symbol size T maxes at 65,528 B for Al=8; Serval & Wirehair encode exact 65,536 B. "
             "Fecal O(E³) skipped at K>=50K (1,408 B) and K>=16K (64 KiB), and unsupported_K at K=262K.",
             ha="center", fontsize=8.4, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.025, 1, 0.895])
    save_fig(fig, "mode1_vs_competitors.png")


# ============================================================================
# Chart 3: Optical-Diode Steady-State (id=4B) across all 6 CPU ISAs
# ============================================================================
def plot_diode_isa_throughput():
    rows = load_csv(os.path.join(RESULTS_DIR, "serval_diode.csv"))
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["status"] != "ok" or r["S"] != "1408" or r["threads"] != "1":
            continue
        K = int(r["K"])
        if K not in (128, 256, 1024, 4096, 16384):
            continue
        isa = r["isa"]
        sc = r["scenario"]
        role = r["role"]
        gbps = float(r["sustained_gbps"])
        if role == "sender" and sc == "id_4b_333":
            data["sender_4b"][isa].append((K, gbps))
        elif role == "receiver" and sc == "intra_ep_4b_lj50":
            data["rec_lj50"][isa].append((K, gbps))
        elif role == "receiver" and sc == "two_ep_ffff0000":
            data["rec_2ep"][isa].append((K, gbps))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    panels = [
        (axes[0], "sender_4b", "Diode Sender (id = 4B+333)\nSustained Full 65K-Pkt Epoch (incl. Rebase)"),
        (axes[1], "rec_lj50",  "Diode Receiver (id = 4B)\nIntra-Epoch 50% Late-Join Decode"),
        (axes[2], "rec_2ep",   "Diode Receiver (0xFFFF0000)\n2-Epoch Straddle Decode"),
    ]
    xticks = [128, 256, 1024, 4096, 16384]
    yticks_s = [0.5, 1, 2, 5, 10, 20, 40]
    yticks_r = [0.2, 0.5, 1, 2, 5, 10]

    handles, labels = [], []
    for idx, (ax, key, title) in enumerate(panels):
        for isa in ISA_ORDER:
            pts = sorted(data[key].get(isa, []))
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            st = ISA_STYLE[isa]
            line, = ax.plot(xs, ys, label=st["label"], color=st["color"], ls=st["ls"],
                            marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                            markeredgecolor="#FFFFFF", markeredgewidth=0.6)
            if idx == 0:
                handles.append(line)
                labels.append(st["label"])
        ax.set_title(title, pad=8)
        ax.set_xlabel("Source Packets K (log scale)")
        if idx == 0:
            ax.set_ylabel("Effective Payload Throughput (GB/s)")
            style_log_axes(ax, xticks=xticks, yticks=yticks_s)
            ax.set_ylim(0.7, 35)
        else:
            style_log_axes(ax, xticks=xticks, yticks=yticks_r)
            ax.set_ylim(0.25, 8.0)
        ax.set_xlim(96, 22000)

    fig.suptitle("Serval Optical-Diode Steady-State (symbol_id ≈ 4 Billion, S = 1,408 B, 1 Core, Power-of-Two K Sweep)",
                 fontsize=13.0, fontweight="bold", y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92),
               ncol=6, frameon=True, handlelength=2.4, columnspacing=1.2)
    fig.text(0.5, 0.005,
             "Plots the power-of-two sweep K ∈ {128, 256, 1K, 4K, 16K}; non-power-of-two K = 1,000 receiver rows are reported in BENCHMARKS.md §2.2.",
             ha="center", fontsize=8.4, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.035, 1, 0.85])
    save_fig(fig, "diode_isa_throughput.png")


# ============================================================================
# Chart 4: Horizon Independence (symbol_id 256 -> 4B) across all 6 CPU ISAs
# ============================================================================
def plot_horizon_isa_independence():
    rows = load_csv(os.path.join(RESULTS_DIR, "serval_horizon.csv"))
    diode_rows = load_csv(os.path.join(RESULTS_DIR, "serval_diode.csv"))

    dense = defaultdict(list)
    sparse = defaultdict(list)
    for r in rows:
        isa = r["isa"]
        if r["kind"] == "horizon_dense":
            dense[isa].append((int(r["max_packet_id"]), float(r["decode_gbps"])))
        elif r["kind"] == "horizon_sparse":
            sparse[isa].append((int(r["max_packet_id"]), float(r["decode_gbps"])))

    # Also collect sender diode sustained throughput across horizon (256 -> 1M -> 4B at K=1024, S=1408, 1T)
    sender_hz = defaultdict(list)
    for r in diode_rows:
        if r["status"] != "ok" or r["role"] != "sender" or r["K"] != "1024" or r["S"] != "1408" or r["threads"] != "1":
            continue
        sc = int(r["start_coord"])
        sender_hz[r["isa"]].append((sc, float(r["sustained_gbps"])))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    handles, labels = [], []

    # Panel 1: Sender Horizon (start_coord 1024 -> 1M -> 4B)
    ax0 = axes[0]
    for isa in ISA_ORDER:
        pts = sorted(sender_hz.get(isa, []))
        if not pts:
            continue
        st = ISA_STYLE[isa]
        line, = ax0.plot([p[0] for p in pts], [p[1] for p in pts],
                         label=st["label"], color=st["color"], ls=st["ls"],
                         marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                         markeredgecolor="#FFFFFF", markeredgewidth=0.6)
        handles.append(line)
        labels.append(st["label"])
    ax0.set_title("Diode Sender Horizon (K = 1,024)\nstart_coord: 1K → 1M → 4B", pad=8)
    ax0.set_xlabel("Starting Symbol Coordinate (log scale)")
    ax0.set_ylabel("Effective Payload Throughput (GB/s)")
    style_log_axes(ax0, xticks=[1024, 65536, 1000000, 100000000, 4000000000],
                   yticks=[1, 2, 5, 10, 20, 30])
    ax0.set_xlim(512, 8e9)
    ax0.set_ylim(2.0, 25)
    ax0.axvline(16777215, color="#8E44AD", ls="--", lw=1.1, alpha=0.75)
    ax0.text(14e6, 22.5, "RaptorQ\n24-bit ESI cap", fontsize=7.6, color="#8E44AD", ha="right", va="top")

    # Panel 2: Dense-Block Decoder Horizon (2K -> 4B)
    ax1 = axes[1]
    for isa in ISA_ORDER:
        pts = sorted(dense.get(isa, []))
        if not pts:
            continue
        st = ISA_STYLE[isa]
        ax1.plot([p[0] for p in pts], [p[1] for p in pts],
                 color=st["color"], ls=st["ls"], marker=st["marker"],
                 lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                 markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    ax1.set_title("Decoder Dense Horizon (K = 1,024, 50% Loss)\nmax_packet_id: 2K → 4B", pad=8)
    ax1.set_xlabel("Max Received Packet ID (log scale)")
    style_log_axes(ax1, xticks=[2048, 10000, 100000, 1000000, 100000000, 4000000000],
                   yticks=[0.5, 1, 2, 5, 10])
    ax1.set_xlim(1024, 8e9)
    ax1.set_ylim(0.6, 8.0)
    ax1.axvline(65536, color="#777777", ls=":", lw=0.9, alpha=0.7)
    ax1.axvline(16777215, color="#8E44AD", ls="--", lw=1.1, alpha=0.75)
    ax1.text(78000, 0.66, "Tier 3\nGF(2³²)", fontsize=7.5, color="#666666", ha="left", va="bottom")
    ax1.text(14e6, 7.2, "RaptorQ\n24-bit cap", fontsize=7.6, color="#8E44AD", ha="right", va="top")

    # Panel 3: Sparse Scattered Decoder Horizon (524K -> 4B)
    ax2 = axes[2]
    for isa in ISA_ORDER:
        pts = sorted(sparse.get(isa, []))
        if not pts:
            continue
        st = ISA_STYLE[isa]
        ax2.plot([p[0] for p in pts], [p[1] for p in pts],
                 color=st["color"], ls=st["ls"], marker=st["marker"],
                 lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                 markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    ax2.set_title("Decoder Sparse Horizon (K = 1,024, Scattered)\nmax_packet_id: 524K → 4B", pad=8)
    ax2.set_xlabel("Max Received Packet ID (log scale)")
    style_log_axes(ax2, xticks=[524288, 5000000, 50000000, 500000000, 4000000000],
                   yticks=[0.2, 0.5, 1, 2])
    ax2.set_xlim(300000, 8e9)
    ax2.set_ylim(0.22, 1.8)
    ax2.axvline(16777215, color="#8E44AD", ls="--", lw=1.1, alpha=0.75)
    ax2.text(22e6, 1.62, "RaptorQ\n24-bit cap", fontsize=7.6, color="#8E44AD", ha="left", va="top")

    fig.suptitle("Throughput Across Packet-ID Horizons up to 4 Billion (K = 1,024, S = 1,408 B, 1 Core)",
                 fontsize=13.2, fontweight="bold", y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92),
               ncol=6, frameon=True, handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    save_fig(fig, "horizon_isa_independence.png")


# ============================================================================
# Chart 5: Mode 2 Sliding-Window Streaming (Left: 6 ISAs, Right: vs Competitors)
# ============================================================================
def plot_mode2_isa_and_competitors():
    s_rows = load_csv(os.path.join(RESULTS_DIR, "serval_mode2_vs_cauchy.csv"))
    c_rows = load_csv(os.path.join(COMP_DIR, "mode2_streaming.csv"))

    # Use 25% repair / 15% uniform drop (S=1408, 1T) where ALL 6 Serval ISAs (incl. AVX-128)
    # and ALL 3 competitors (Siamese, CauchyCaterpillar, SWiF-Codec) + Direct SIMD Cauchy have exact data!
    isa_enc = defaultdict(list)
    isa_dec = defaultdict(list)
    cauchy_enc_full = []
    cauchy_enc_slice = []

    for r in s_rows:
        if r["status"] != "ok" or r["threads"] != "1" or r["S"] != "1408":
            continue
        if r["repair_rate_pct"] != "25.0" or r["loss_pattern"] != "uniform":
            continue
        W = int(r["W"])
        isa = r["isa"]
        isa_enc[isa].append((W, float(r["encode_gbps"])))
        isa_dec[isa].append((W, float(r["decode_gbps"])))
        if isa == "avx512_gfni":
            if "cauchy_steady_slice" in r.get("notes", ""):
                cauchy_enc_slice.append((W, float(r["cauchy_enc_gbps"]), float(r["enc_speedup_vs_cauchy"])))
            else:
                cauchy_enc_full.append((W, float(r["cauchy_enc_gbps"])))

    comp_enc = defaultdict(list)
    comp_dec = defaultdict(list)
    comp_enc["serval_512"] = sorted(isa_enc["avx512_gfni"])
    comp_dec["serval_512"] = sorted(isa_dec["avx512_gfni"])
    comp_enc["serval_256"] = sorted(isa_enc["avx2"])
    comp_dec["serval_256"] = sorted(isa_dec["avx2"])
    comp_enc["cauchy_ref"] = sorted(cauchy_enc_full)

    for r in c_rows:
        if r["status"] != "ok" or r["threads"] != "1" or r["S"] != "1408":
            continue
        if r["repair_rate_pct"] != "25.0" or r["loss_pattern"] != "uniform":
            continue
        W = int(r["W"])
        ck = r["codec"]
        if ck in ("siamese", "ccat", "swif"):
            comp_enc[ck].append((W, float(r["encode_gbps"])))
            comp_dec[ck].append((W, float(r["decode_gbps"])))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4))
    xticks = [128, 256, 1024, 4096, 16384]

    # Left column: 6 CPU ISAs
    isa_handles, isa_labels = [], []
    for row_idx, (ax, dct, metric) in enumerate([
        (axes[0, 0], isa_enc, "Mode 2 Encode — All 6 CPU ISAs (25% Repair, 15% Loss)"),
        (axes[1, 0], isa_dec, "Mode 2 Decode — All 6 CPU ISAs (25% Repair, 15% Loss)"),
    ]):
        for isa in ISA_ORDER:
            pts = sorted(dct.get(isa, []))
            if not pts:
                continue
            st = ISA_STYLE[isa]
            lbl = st["label"] + (" (W=128,1K)" if isa == "avx128" else "")
            line, = ax.plot([p[0] for p in pts], [p[1] for p in pts],
                            label=lbl, color=st["color"], ls=st["ls"],
                            marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                            markeredgecolor="#FFFFFF", markeredgewidth=0.6)
            if row_idx == 0:
                isa_handles.append(line)
                isa_labels.append(lbl)
        ax.set_title(metric, pad=8)
        ax.set_xlabel("Sliding Window Width W (log scale)")
        ax.set_ylabel("Effective Payload Throughput (GB/s)")
        style_log_axes(ax, xticks=xticks, yticks=[0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
        ax.set_xlim(96, 22000)
        ax.set_ylim(0.06, 9.5)

    axes[0, 0].legend(isa_handles, isa_labels, loc="lower left", ncol=2, fontsize=8.3, frameon=True)

    # Right column: vs Competitors
    comp_order_enc = ["serval_512", "serval_256", "siamese", "ccat", "swif", "cauchy_ref"]
    comp_order_dec = ["serval_512", "serval_256", "siamese", "ccat", "swif"]
    for row_idx, (ax, dct, order, metric) in enumerate([
        (axes[0, 1], comp_enc, comp_order_enc, "Mode 2 Encode — Serval vs. Competitors (25% Repair, 15% Loss)"),
        (axes[1, 1], comp_dec, comp_order_dec, "Mode 2 Decode — Serval vs. Competitors (25% Repair, 15% Loss)"),
    ]):
        c_handles, c_labels = [], []
        for ck in order:
            pts = sorted(dct.get(ck, []))
            if not pts:
                continue
            st = CODEC_STYLE[ck]
            if ck == "ccat":
                line, = ax.plot([p[0] for p in pts], [p[1] for p in pts],
                                label=st["label"], color=st["color"], ls=st["ls"],
                                marker=st["marker"], lw=st["lw"], ms=9.0, zorder=st["zorder"],
                                markerfacecolor="none", markeredgecolor=st["color"], markeredgewidth=2.0)
            else:
                line, = ax.plot([p[0] for p in pts], [p[1] for p in pts],
                                label=st["label"], color=st["color"], ls=st["ls"],
                                marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                                markeredgecolor="#FFFFFF", markeredgewidth=0.6)
            c_handles.append(line)
            c_labels.append(st["label"])
        if row_idx == 0 and cauchy_enc_slice:
            # Plot W=16K cauchy_steady_slice=256 separately so full-trace Serval is never visually compared to a 256-src slice
            sw, sc_gbps, spd = cauchy_enc_slice[0]
            ax.plot([sw], [sc_gbps], color="#555555", ls="none", marker="o", ms=7.2,
                    markerfacecolor="none", markeredgecolor="#555555", markeredgewidth=1.6, zorder=5)
            ax.annotate(f"256-src slice\n({spd:.1f}× matched)",
                        xy=(sw, sc_gbps), xytext=(sw * 0.56, sc_gbps * 1.15),
                        fontsize=7.3, color="#444444", ha="right", va="center",
                        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8))
        ax.set_title(metric, pad=8)
        ax.set_xlabel("Sliding Window Width W (log scale)")
        ax.set_ylabel("Effective Payload Throughput (GB/s)")
        style_log_axes(ax, xticks=xticks, yticks=[0.001, 0.005, 0.02, 0.1, 0.5, 1, 2, 5, 10])
        ax.set_xlim(96, 22000)
        ax.set_ylim(0.0008, 12)
        # Capability markers
        ax.axvline(192, color="#F37021", ls=":", lw=1.0, alpha=0.75)
        ax.axvline(16000, color="#D62728", ls="--", lw=1.0, alpha=0.7)
        ax.text(210, 9.2, "CCat\nmax 192", fontsize=7.5, color="#F37021", ha="left", va="top")
        ax.text(14500, 9.2, "Siamese\nmax 16,000", fontsize=7.5, color="#D62728", ha="right", va="top")
        ax.legend(c_handles, c_labels, loc="lower left", ncol=2 if row_idx == 0 else 1, fontsize=8.1, frameon=True)

    fig.suptitle("Mode 2 (Causal Sliding-Window Streaming, S = 1,408 B, 1 Core): Multi-ISA Scaling & Competitors",
                 fontsize=13.5, fontweight="bold", y=0.99)
    slice_spd = cauchy_enc_slice[0][2] if cauchy_enc_slice else 0.0
    fig.text(0.5, 0.004,
             f"Notes: Direct Cauchy W=16K uses 256-src steady slice (open circle; matched Serval speedup {slice_spd:.1f}×). "
             "SWiF W=16K = 100-src enc-only probe (0.0007 GB/s, decode skipped, ver=0).\n"
             "1,408 B 25% trace lengths — Serval full (W=128/256/1K/4K/16K): 2,048/2,048/4,096/8,192/32,768; "
             "Siamese (128/1K/4K): 2,048/4,096/8,192; CCat (128): 2,048; AVX-128 (128/1K): 256/2,048; SWiF (128/1K/4K): 512/1,536/4,608.",
             ha="center", fontsize=7.5, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.044, 1, 0.96])
    save_fig(fig, "mode2_isa_and_competitors.png")


# ============================================================================
# Chart 6: 64-Core Threadripper Scaling across Operating Points & ISAs
# ============================================================================
def plot_multicore_64t_scaling():
    m1_s = load_csv(os.path.join(RESULTS_DIR, "serval_mode1_scaling.csv"))
    m2_s = load_csv(os.path.join(RESULTS_DIR, "serval_mode2_vs_cauchy.csv"))
    dd_s = load_csv(os.path.join(RESULTS_DIR, "serval_diode.csv"))
    m1_c = load_csv(os.path.join(COMP_DIR, "mode1_fountain.csv"))
    fx_c = load_csv(os.path.join(COMP_DIR, "fixed_rate_mds.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4))
    tticks = [1, 8, 32, 64]

    # --- Panel 1 (Top-Left): Serval AVX-512+GFNI 1..64 Core Scaling across Operating Points ---
    ax0 = axes[0, 0]
    ops = [
        ("M1 Multi-Stream Dec (K=1K, 1408B)",  "#004488", "-",  "o", []),
        ("M1 Multi-Stream Enc (K=1K, 1408B)",  "#00A8E8", "--", "^", []),
        ("M1 Single-Stream Dec (K=4K, 64KiB)", "#117733", "-",  "s", []),
        ("M1 Single-Stream Enc (K=4K, 64KiB)", "#6B8E23", "--", "D", []),
        ("M2 Multi-Stream Enc (W=1K, 10%)",    "#E67E00", "-",  "p", []),
        ("M2 Multi-Stream Dec (W=1K, 10%)",    "#CC3311", "--", "X", []),
    ]
    for r in m1_s:
        if r["isa"] != "avx512_gfni" or r["status"] != "ok" or r["loss_pct"] != "50.0" or r["horizon_start_id"] != "0":
            continue
        t = int(r["threads"])
        if r["scale_mode"] == "multi_stream" and r["K"] == "1024" and r["S"] == "1408":
            ops[0][4].append((t, float(r["decode_gbps"])))
            ops[1][4].append((t, float(r["encode_gbps"])))
        elif r["scale_mode"] == "single_stream" and r["K"] == "4096" and r["S"] == "65536":
            ops[2][4].append((t, float(r["decode_gbps"])))
            ops[3][4].append((t, float(r["encode_gbps"])))
    for r in m2_s:
        if r["isa"] != "avx512_gfni" or r["status"] != "ok" or r["W"] != "1024" or r["S"] != "1408":
            continue
        if r["repair_rate_pct"] != "10.0" or r["loss_pattern"] != "uniform":
            continue
        t = int(r["threads"])
        ops[4][4].append((t, float(r["encode_gbps"])))
        ops[5][4].append((t, float(r["decode_gbps"])))

    for lbl, col, ls, mk, pts in ops:
        pts = sorted(pts)
        ax0.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl, color=col, ls=ls, marker=mk,
                 lw=2.2, ms=6.0, markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    ax0.set_title("Serval (AVX-512+GFNI): 1 → 64 Core Scaling by Workload", pad=8)
    ax0.set_xlabel("Physical CPU Cores (log scale)")
    ax0.set_ylabel("Aggregate Payload Throughput (GB/s)")
    style_log_axes(ax0, xticks=tticks, yticks=[1, 2, 5, 10, 20, 50, 100])
    ax0.set_xlim(0.8, 85)
    ax0.set_ylim(2.0, 130)
    ax0.legend(loc="upper left", fontsize=8.0, frameon=True)

    # --- Panel 2 (Top-Right): Mode 1 Multi-Stream DECODE Scaling vs Competitors (K=1024, S=1408B, 50%) ---
    ax1 = axes[0, 1]
    dec_mt = defaultdict(list)
    for r in m1_s:
        if r["status"] == "ok" and r["scale_mode"] == "multi_stream" and r["K"] == "1024" and r["S"] == "1408" and r["loss_pct"] == "50.0":
            if r["isa"] == "avx512_gfni":
                dec_mt["serval_512"].append((int(r["threads"]), float(r["decode_gbps"])))
            elif r["isa"] == "avx2":
                dec_mt["serval_256"].append((int(r["threads"]), float(r["decode_gbps"])))
    for r in m1_c:
        if r["status"] != "ok" or r["scale_mode"] != "multi_stream" or r["K"] != "1024" or r["S"] != "1408" or r["loss_pct"] != "50.0":
            continue
        t = int(r["threads"])
        if r["codec"] == "wirehair" and r["variant"] == "wirehair_v1_reuse":
            dec_mt["wirehair_v1"].append((t, float(r["decode_gbps"])))
        elif r["codec"] == "wirehair" and r["variant"] == "wirehair_v2_borrowed":
            dec_mt["wirehair_v2"].append((t, float(r["decode_gbps"])))
        elif r["codec"] == "raptorq":
            dec_mt["raptorq"].append((t, float(r["decode_gbps"])))
        elif r["codec"] == "fecal":
            dec_mt["fecal"].append((t, float(r["decode_gbps"])))
    for r in fx_c:
        if r["status"] != "ok" or r["scale_mode"] != "multi_stream" or r["K"] != "1024" or r["R"] != "1024" or r["S"] != "1408":
            continue
        t = int(r["threads"])
        if r["codec"] == "cheetah" and r["variant"] == "auto_avx512_gfni":
            dec_mt["cheetah"].append((t, float(r["decode_gbps"])))
        elif r["codec"] == "leopard2" and r["variant"] == "leo2_gfni":
            dec_mt["leopard"].append((t, float(r["decode_gbps"])))

    for ck in ["cheetah", "leopard", "serval_512", "serval_256", "wirehair_v1", "wirehair_v2", "raptorq", "fecal"]:
        pts = sorted(dec_mt.get(ck, []))
        if not pts:
            continue
        assert len(pts) == len({p[0] for p in pts}), f"Duplicate thread points in {ck}: {pts}"
        st = CODEC_STYLE[ck]
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], label=st["label"],
                 color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"],
                 zorder=st["zorder"], markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    ax1.set_title("Multi-Stream Decode: Rateless (50%, e₀=507) vs. Fixed RS (R=K, e₀=1,024)", pad=8, fontsize=10.4)
    ax1.set_xlabel("Physical CPU Cores (log scale)")
    ax1.set_ylabel("Aggregate Payload Throughput (GB/s)")
    style_log_axes(ax1, xticks=tticks, yticks=[0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 300, 1000])
    ax1.set_xlim(0.8, 85)
    ax1.set_ylim(0.12, 1600)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)

    # --- Panel 3 (Bottom-Left): 64-Core Optical-Diode Throughput vs K (Sender & Receiver) ---
    ax2 = axes[1, 0]
    diode_64 = defaultdict(list)
    for r in dd_s:
        if r["status"] != "ok" or r["S"] != "1408" or r["threads"] != "64":
            continue
        K = int(r["K"])
        if K not in (128, 256, 1024, 4096, 16384):
            continue
        isa = r["isa"]
        if r["role"] == "sender" and r["scenario"] == "id_4b_333" and isa in ("avx512_gfni", "avx512", "avx2_gfni"):
            diode_64[("snd", isa)].append((K, float(r["sustained_gbps"])))
        elif r["role"] == "receiver" and r["scenario"] == "intra_ep_4b_lj50" and isa in ("avx512_gfni", "avx512", "avx2_gfni"):
            diode_64[("rec", isa)].append((K, float(r["sustained_gbps"])))

    for isa in ["avx512_gfni", "avx512", "avx2_gfni"]:
        st = ISA_STYLE[isa]
        pts_s = sorted(diode_64[("snd", isa)])
        pts_r = sorted(diode_64[("rec", isa)])
        if pts_s:
            ax2.plot([p[0] for p in pts_s], [p[1] for p in pts_s],
                     label=f"Sender 4B ({st['label']})", color=st["color"], ls="-",
                     marker=st["marker"], lw=2.3, ms=6.0, markeredgecolor="#FFFFFF", markeredgewidth=0.6)
        if pts_r:
            ax2.plot([p[0] for p in pts_r], [p[1] for p in pts_r],
                     label=f"Receiver 4B LJ50 ({st['label']})", color=st["color"], ls="--",
                     marker=st["marker"], lw=1.9, ms=5.5, alpha=0.82, markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    ax2.set_title("64-Core Optical-Diode Throughput (Power-of-Two K, id ≈ 4B, 1,408 B)", pad=8, fontsize=10.5)
    ax2.set_xlabel("Source Packets K (log scale)")
    ax2.set_ylabel("Aggregate Payload Throughput (GB/s)")
    style_log_axes(ax2, xticks=[128, 256, 1024, 4096, 16384], yticks=[2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax2.set_xlim(96, 22000)
    ax2.set_ylim(2.5, 1600)
    ax2.legend(loc="upper right", ncol=1, fontsize=7.4, frameon=True)

    # --- Panel 4 (Bottom-Right): 64-Core Throughput Across All 5 Measured 64T ISAs (Log Grouped Bars) ---
    ax3 = axes[1, 1]
    isas_64 = ["avx512_gfni", "avx512", "avx2_gfni", "avx2", "ssse3"]
    workloads = [
        "Diode Sender 4B\nWorker-0 Steady*",
        "Mode 1 Enc\n(K=1K, 50%)",
        "Mode 1 Dec\n(K=1K, 50%)",
        "Diode Recv\n4B LJ50 (K=1K)",
    ]
    vals = {isa: [0.0, 0.0, 0.0, 0.0] for isa in isas_64}
    for r in dd_s:
        if r["status"] == "ok" and r["S"] == "1408" and r["threads"] == "64" and r["K"] == "1024" and r["isa"] in vals:
            if r["role"] == "sender" and r["scenario"] == "id_4b_333":
                # Use apples-to-apples steady_gbps across all 5 ISAs (avx2/ssse3 64T ran --quick batches=8 vs --full batches=256)
                vals[r["isa"]][0] = float(r["steady_gbps"])
            elif r["role"] == "receiver" and r["scenario"] == "intra_ep_4b_lj50":
                vals[r["isa"]][3] = float(r["sustained_gbps"])
    for r in m1_s:
        if r["status"] == "ok" and r["S"] == "1408" and r["threads"] == "64" and r["scale_mode"] == "multi_stream" and r["K"] == "1024" and r["loss_pct"] == "50.0" and r["isa"] in vals:
            vals[r["isa"]][1] = float(r["encode_gbps"])
            vals[r["isa"]][2] = float(r["decode_gbps"])

    x = np.arange(len(workloads))
    width = 0.155
    for idx, isa in enumerate(isas_64):
        st = ISA_STYLE[isa]
        offset = (idx - 2) * width
        bars = ax3.bar(x + offset, vals[isa], width=width * 0.92, label=st["label"],
                       color=st["color"], edgecolor="#FFFFFF", linewidth=0.5, zorder=3)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax3.text(b.get_x() + b.get_width() / 2.0, h * 1.08, f"{h:.0f}",
                         ha="center", va="bottom", fontsize=7.0, rotation=90, color="#222222")

    ax3.set_title("64-Core Throughput Across CPU ISAs (S = 1,408 B)", pad=8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(workloads, fontsize=8.8)
    ax3.set_ylabel("Aggregate Payload Throughput (GB/s)")
    style_log_axes(ax3, xticks=None, yticks=[10, 20, 50, 100, 200, 500, 1000], xlog=False, ylog=True)
    ax3.set_ylim(10, 1800)
    ax3.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    fig.suptitle("64-Core AMD Threadripper 9980X Scaling Across Operating Points, ISAs & Competitors",
                 fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.004,
             "*Bottom-Right Diode Sender bars (K=1K) show worker-0 extrapolated steady rate (64 × batch_bytes / worker-0 median batch time; "
             "256-batch --full for top 3 ISAs vs. 8-batch --quick for AVX2/SSSE3); all-worker sustained full-epoch rates are 338–350 GB/s (Bottom-Left).",
             ha="center", fontsize=7.9, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.028, 1, 0.96])
    save_fig(fig, "multicore_64t_scaling.png")


def main():
    configure_rc()
    plot_mode1_isa_scaling()
    plot_mode1_vs_competitors()
    plot_diode_isa_throughput()
    plot_horizon_isa_independence()
    plot_mode2_isa_and_competitors()
    plot_multicore_64t_scaling()
    print("[plot_benchmarks] All 6 charts generated successfully!")


if __name__ == "__main__":
    main()
