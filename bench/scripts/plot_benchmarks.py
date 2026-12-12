#!/usr/bin/env python3
"""Generate 6 publication-grade, high-DPI log-scale benchmark charts for Serval.

Reads exclusively from verified CSV files under `results/` and `results/competitors/`
(zero hardcoded numbers) and writes crisp 200-DPI PNGs to `docs/charts/`:
  1. docs/charts/mode1_isa_scaling.png
  2. docs/charts/mode1_vs_competitors.png
  3. docs/charts/diode_isa_throughput.png
  4. docs/charts/horizon_isa_independence.png
  5. docs/charts/mode2_isa_and_competitors.png
  6. docs/charts/multicore_64t_scaling.png

Strict data-integrity gates (B4 / B10):
  - Rejects unverified (`verified != 1`) rows across ALL 6 charts (never plots unverified data).
  - Uses typed numeric comparisons (`int`, `float` within epsilon) instead of brittle strings.
  - Enforces explicit `K`, `S`, `loss_param`, `placement`, and `output_copy_mode` filters.
  - Raises explicit `ValueError` (never `assert`) on missing required series, duplicate x-points,
    or non-positive/non-finite log-scale values.
  - Plots all-worker complete-epoch throughput in Chart 6 Bottom-Right (no worker-0 extrapolation
    and never plots 0.0 placeholder bars on a log y-axis).
"""

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "results")
DEFAULT_COMP_DIR = os.path.join(DEFAULT_RESULTS_DIR, "competitors")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "docs", "charts")

RESULTS_DIR = DEFAULT_RESULTS_DIR
COMP_DIR = DEFAULT_COMP_DIR
OUT_DIR = DEFAULT_OUT_DIR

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

# Distinct high-contrast palette for competitor codecs (ISA labels are populated dynamically from CSVs)
CODEC_STYLE = {
    "serval_512":  dict(base_label="Serval",              label="Serval (AVX-512+GFNI)", color="#004488", ls="-",  marker="o", lw=2.6, ms=6.4, zorder=8),
    "serval_256":  dict(base_label="Serval",              label="Serval (AVX2)",         color="#009988", ls="-",  marker="s", lw=2.2, ms=5.8, zorder=7),
    "wirehair_v1": dict(base_label="Wirehair V1",         label="Wirehair V1",           color="#D62728", ls="--", marker="^", lw=2.1, ms=6.0, zorder=6),
    "wirehair_v2": dict(base_label="Wirehair V2",         label="Wirehair V2",           color="#D99B00", ls="-.", marker="v", lw=2.1, ms=6.0, zorder=5),
    "raptorq":     dict(base_label="RaptorQ (cberner)",   label="RaptorQ (cberner)",     color="#8E44AD", ls=":",  marker="D", lw=2.1, ms=5.4, zorder=4),
    "fecal":       dict(base_label="Fecal",               label="Fecal",                 color="#8C564B", ls="-.", marker="P", lw=1.9, ms=5.8, zorder=3),
    "siamese":     dict(base_label="Siamese",             label="Siamese",               color="#D62728", ls="--", marker="^", lw=2.1, ms=6.0, zorder=6),
    "ccat":        dict(base_label="CauchyCaterpillar",   label="CauchyCaterpillar",     color="#F37021", ls="-.", marker="D", lw=2.2, ms=8.0, zorder=9),
    "swif":        dict(base_label="SWiF-Codec RFC 8681", label="SWiF-Codec RFC 8681",   color="#8E44AD", ls=":",  marker="X", lw=2.1, ms=6.0, zorder=4),
    "cauchy_ref":  dict(base_label="Direct SIMD Cauchy O(W)", label="Direct SIMD Cauchy O(W)", color="#555555", ls=":", marker=".", lw=1.8, ms=6.5, zorder=2),
    "cheetah":     dict(base_label="Cheetah Fixed RS (R=K)",  label="Cheetah Fixed RS (R=K)",  color="#222222", ls=":", marker="*", lw=2.0, ms=7.2, zorder=5),
    "leopard":     dict(base_label="Leopard2 Fixed RS (R=K)", label="Leopard2 Fixed RS (R=K)", color="#6B8E23", ls="--", marker="h", lw=2.0, ms=6.0, zorder=4),
}

ISA_DISPLAY = {
    "avx512_gfni": "AVX-512+GFNI",
    "avx512":      "AVX-512",
    "avx2_gfni":   "AVX2+GFNI",
    "avx2":        "AVX2",
    "auto_avx2":   "AVX2",
    "avx128":      "AVX-128",
    "ssse3":       "SSSE3",
    "scalar":      "Scalar",
}

APPROVED_PLACEMENTS = {"compact", "ccd_spread"}
APPROVED_COPY_MODES = {"copy_staged", "ptr_only", "encode_only"}
WAVE_C4_M2_COLS = (
    "per_worker_source_pkts", "per_worker_repair_pkts", "per_worker_recovered_pkts",
    "placement", "output_copy_mode",
)


def format_isa_label(isa_raw):
    s = (isa_raw or "").strip()
    if not s:
        return "unknown ISA"
    return ISA_DISPLAY.get(s.lower(), s)


def resolve_codec_label(ck, isa_map, ctx=""):
    """Format legend label dynamically from CSV `isa` values (never hardcoded)."""
    st = CODEC_STYLE[ck]
    if ck == "cauchy_ref":
        return st["label"]
    isas = isa_map.get(ck)
    if not isas:
        return st["label"]
    if len(isas) > 1:
        raise ValueError(f"{ctx}: conflicting ISA labels {sorted(isas)} for series '{ck}'")
    isa_str = format_isa_label(next(iter(isas)))
    if ck == "raptorq":
        return f"RaptorQ (cberner, {isa_str})"
    if ck == "swif":
        return f"SWiF-Codec (RFC 8681, {isa_str})"
    if ck in ("cheetah", "leopard"):
        base = "Cheetah Fixed RS" if ck == "cheetah" else "Leopard2 Fixed RS"
        return f"{base} (R=K, {isa_str})"
    return f"{st['base_label']} ({isa_str})"


# ============================================================================
# Strict Typed CSV Loading & Validation Helpers (B10 / P0-4 / P0-2 / P1-7)
# ============================================================================
def load_csv(path, required_cols=None, require_m2_c4_group=False):
    """Strict CSV loader rejecting strict-CSV syntax errors, embedded newlines, duplicate/blank headers,
    mismatched row widths, missing required columns, and partial Wave C-4 Mode 2 column groups."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required benchmark CSV not found: {path}")
    bname = os.path.basename(path)
    try:
        with open(path, newline="") as f:
            reader = csv.reader(f, strict=True)
            try:
                raw_header = next(reader)
            except StopIteration as exc:
                raise ValueError(f"Benchmark CSV is empty: {path}") from exc
            if not raw_header:
                raise ValueError(f"{bname}: empty CSV header")
            if any("\n" in cell or "\r" in cell for cell in raw_header):
                raise ValueError(f"{bname}: embedded newline inside CSV header")
            header = []
            seen = set()
            for col_idx, raw_col in enumerate(raw_header):
                col = raw_col.strip()
                if not col:
                    raise ValueError(f"{bname}: blank column name at header index {col_idx}")
                if col in seen:
                    raise ValueError(f"{bname}: duplicate column header {col!r}")
                seen.add(col)
                header.append(col)
            if required_cols is not None:
                missing = [c for c in required_cols if c not in seen]
                if missing:
                    raise ValueError(f"{bname}: missing required column(s): {missing}")
            if require_m2_c4_group:
                c4_present = [c for c in WAVE_C4_M2_COLS if c in seen]
                if 0 < len(c4_present) < len(WAVE_C4_M2_COLS):
                    raise ValueError(
                        f"{bname}: partial Wave C-4 Mode 2 columns present ({c4_present}); "
                        f"expected all 5 of {list(WAVE_C4_M2_COLS)} or none"
                    )
            rows = []
            for line_num, raw_row in enumerate(reader, start=2):
                if any("\n" in cell or "\r" in cell for cell in raw_row):
                    raise ValueError(f"{bname}:{line_num}: embedded newline inside CSV field")
                if len(raw_row) != len(header):
                    raise ValueError(
                        f"{bname}:{line_num}: row width {len(raw_row)} != header width {len(header)}"
                    )
                rows.append(dict(zip(header, raw_row)))
    except csv.Error as exc:
        raise ValueError(f"{bname}: strict CSV parse error: {exc}") from exc
    if not rows:
        raise ValueError(f"Benchmark CSV has header only (0 data rows): {path}")
    return rows


def as_str(row, col, ctx=""):
    if col not in row:
        raise ValueError(f"{ctx}: missing required column {col!r}")
    return (row[col] or "").strip()


def as_int(row, col, ctx=""):
    if col not in row:
        raise ValueError(f"{ctx}: missing required column {col!r}")
    try:
        return int(str(row[col]).strip())
    except Exception as exc:
        raise ValueError(f"{ctx}: invalid integer {col}={row.get(col)!r}") from exc


def as_float(row, col, ctx=""):
    if col not in row:
        raise ValueError(f"{ctx}: missing required column {col!r}")
    try:
        v = float(str(row[col]).strip())
    except Exception as exc:
        raise ValueError(f"{ctx}: invalid float {col}={row.get(col)!r}") from exc
    if not math.isfinite(v):
        raise ValueError(f"{ctx}: non-finite float {col}={v!r}")
    return v


def float_eq(row, col, target, tol=1e-6, ctx=""):
    return abs(as_float(row, col, ctx) - target) <= tol


def is_verified_ok(row, ctx=""):
    """Return True iff row is an executable `ok` row; raises ValueError if an `ok` row is unverified."""
    if "status" in row and as_str(row, "status", ctx) != "ok":
        return False
    ver = as_int(row, "verified", ctx)
    if ver != 1:
        raise ValueError(f"{ctx}: refusing to plot unverified row (verified={ver}, row={row})")
    return True


def is_compact_placement(row, ctx=""):
    """Select canonical `compact` placement rows; reject invalid placement values or lone `ccd_spread`."""
    if "placement" in row:
        pl = as_str(row, "placement", ctx)
        if pl not in APPROVED_PLACEMENTS:
            raise ValueError(f"{ctx}: invalid placement={pl!r}")
        return pl == "compact"
    notes = row.get("notes") or ""
    m = re.search(r"\bplacement=([^\s;,]+)", notes)
    if m:
        pl = m.group(1).strip()
        if pl not in APPROVED_PLACEMENTS:
            raise ValueError(f"{ctx}: invalid notes placement={pl!r}")
        return pl == "compact"
    return True


def is_compact_staged(row, ctx=""):
    """Select canonical compact + copy_staged rows while validating Wave C-4 enum columns."""
    if not is_compact_placement(row, ctx):
        return False
    if "output_copy_mode" in row:
        cm = as_str(row, "output_copy_mode", ctx)
        if cm not in APPROVED_COPY_MODES:
            raise ValueError(f"{ctx}: invalid output_copy_mode={cm!r}")
        return cm == "copy_staged"
    return True


def diode_epoch_gbps(row, ctx=""):
    """Read complete-interval epoch throughput (Wave C-4 `epoch_payload_gbps` or legacy `sustained_gbps`)."""
    if row.get("epoch_payload_gbps") not in (None, ""):
        return as_float(row, "epoch_payload_gbps", ctx)
    return as_float(row, "sustained_gbps", ctx)


def diode_timed_batches(row, ctx=""):
    """Extract per-worker timed batch count and cross-check against `per_worker_batches=<N>` notes (P1-10)."""
    notes = row.get("notes") or ""
    m_pw = re.search(r"\bper_worker_batches=(\d+)", notes)
    pw_notes_nb = int(m_pw.group(1)) if m_pw else None
    if row.get("timed_batches") not in (None, ""):
        col_nb = as_int(row, "timed_batches", ctx)
        if pw_notes_nb is not None and col_nb != pw_notes_nb:
            raise ValueError(
                f"{ctx}: contradictory diode batch counts timed_batches={col_nb} != "
                f"per_worker_batches={pw_notes_nb} in notes"
            )
        return col_nb
    if pw_notes_nb is not None:
        return pw_notes_nb
    m = re.search(r"\bbatches=(\d+)", notes)
    if m:
        return int(m.group(1))
    return None


def validate_series(name, pts, require_positive=True):
    """Sort & validate (x, y) series; raises explicit ValueError on duplicates or non-positive values."""
    if not pts:
        raise ValueError(f"Missing required plotted series: {name}")
    ordered = sorted(pts, key=lambda p: p[0])
    seen_x = set()
    for x, y in ordered:
        if x in seen_x:
            raise ValueError(f"Duplicate x-point x={x} in series '{name}': {ordered}")
        seen_x.add(x)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Non-finite point ({x}, {y}) in series '{name}'")
        if require_positive and (x <= 0 or y <= 0):
            raise ValueError(f"Non-positive log-axis point ({x}, {y}) in series '{name}'")
    return ordered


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
    path = os.path.join(RESULTS_DIR, "serval_mode1_scaling.csv")
    rows = load_csv(
        path,
        required_cols=[
            "isa", "threads", "scale_mode", "K", "S", "loss_pct",
            "horizon_start_id", "status", "encode_gbps", "decode_gbps", "verified",
        ],
    )
    data = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows, 2):
        ctx = f"serval_mode1_scaling.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_int(r, "threads", ctx) != 1 or as_str(r, "scale_mode", ctx) != "single_stream":
            continue
        if not float_eq(r, "loss_pct", 50.0, ctx=ctx) or as_int(r, "horizon_start_id", ctx) != 0:
            continue
        S = as_int(r, "S", ctx)
        if S not in (1408, 65536):
            continue
        K = as_int(r, "K", ctx)
        isa = as_str(r, "isa", ctx)
        if isa not in ISA_STYLE:
            continue
        data[(S, "enc")][isa].append((K, as_float(r, "encode_gbps", ctx)))
        data[(S, "dec")][isa].append((K, as_float(r, "decode_gbps", ctx)))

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
        missing_isas = [isa for isa in ISA_ORDER if not data[key].get(isa)]
        if missing_isas:
            raise ValueError(f"Chart 1 panel {key} missing required ISA(s): {missing_isas}")
        for isa in ISA_ORDER:
            pts = validate_series(f"chart1:{key}:{isa}", data[key][isa])
            st = ISA_STYLE[isa]
            line, = ax.plot([p[0] for p in pts], [p[1] for p in pts], label=st["label"],
                            color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                            ms=st["ms"], zorder=st["zorder"], markeredgecolor="#FFFFFF", markeredgewidth=0.6)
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
    serval_rows = load_csv(
        os.path.join(RESULTS_DIR, "serval_mode1_scaling.csv"),
        required_cols=[
            "isa", "threads", "scale_mode", "K", "S", "loss_pct",
            "horizon_start_id", "status", "encode_gbps", "decode_gbps", "verified",
        ],
    )
    comp_rows = load_csv(
        os.path.join(COMP_DIR, "mode1_fountain.csv"),
        required_cols=[
            "codec", "variant", "isa", "threads", "scale_mode", "K", "S", "loss_pct",
            "horizon_start_id", "status", "encode_gbps", "decode_gbps", "verified",
        ],
    )

    series = defaultdict(lambda: defaultdict(list))
    codec_isas = defaultdict(set)
    for i, r in enumerate(serval_rows, 2):
        ctx = f"serval_mode1_scaling.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_int(r, "threads", ctx) != 1 or as_str(r, "scale_mode", ctx) != "single_stream":
            continue
        if not float_eq(r, "loss_pct", 50.0, ctx=ctx) or as_int(r, "horizon_start_id", ctx) != 0:
            continue
        S = as_int(r, "S", ctx)
        if S not in (1408, 65536):
            continue
        K = as_int(r, "K", ctx)
        isa = as_str(r, "isa", ctx)
        if isa == "avx512_gfni":
            series[(S, "enc")]["serval_512"].append((K, as_float(r, "encode_gbps", ctx)))
            series[(S, "dec")]["serval_512"].append((K, as_float(r, "decode_gbps", ctx)))
            codec_isas["serval_512"].add(isa)
        elif isa == "avx2":
            series[(S, "enc")]["serval_256"].append((K, as_float(r, "encode_gbps", ctx)))
            series[(S, "dec")]["serval_256"].append((K, as_float(r, "decode_gbps", ctx)))
            codec_isas["serval_256"].add(isa)

    for i, r in enumerate(comp_rows, 2):
        ctx = f"mode1_fountain.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_int(r, "threads", ctx) != 1 or as_str(r, "scale_mode", ctx) != "single_stream":
            continue
        if not float_eq(r, "loss_pct", 50.0, ctx=ctx) or as_int(r, "horizon_start_id", ctx) != 0:
            continue
        S = as_int(r, "S", ctx)
        if S not in (1408, 65536):
            continue
        K = as_int(r, "K", ctx)
        key_c = None
        codec = as_str(r, "codec", ctx)
        variant = as_str(r, "variant", ctx)
        if codec == "wirehair" and variant == "wirehair_v1_reuse":
            key_c = "wirehair_v1"
        elif codec == "wirehair" and variant == "wirehair_v2_borrowed":
            key_c = "wirehair_v2"
        elif codec == "raptorq":
            key_c = "raptorq"
        elif codec == "fecal":
            key_c = "fecal"
        if key_c:
            isa = as_str(r, "isa", ctx)
            series[(S, "enc")][key_c].append((K, as_float(r, "encode_gbps", ctx)))
            series[(S, "dec")][key_c].append((K, as_float(r, "decode_gbps", ctx)))
            codec_isas[key_c].add(isa)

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
        missing_codecs = [ck for ck in codec_order if not series[key].get(ck)]
        if missing_codecs:
            raise ValueError(f"Chart 2 panel {key} missing required codec(s): {missing_codecs}")
        for ck in codec_order:
            pts = validate_series(f"chart2:{key}:{ck}", series[key][ck])
            st = CODEC_STYLE[ck]
            lbl = resolve_codec_label(ck, codec_isas, ctx=f"chart2:{key}")
            line, = ax.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl,
                            color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                            ms=st["ms"], zorder=st["zorder"], markeredgecolor="#FFFFFF", markeredgewidth=0.6)
            if idx == 0:
                handles.append(line)
                labels.append(lbl)

        ax.set_title(title, pad=8)
        ax.set_xlabel("Source Packets K (log scale)")
        ax.set_ylabel("Effective Payload Throughput (GB/s)")
        style_log_axes(ax, xticks=xticks, yticks=yticks)
        ax.set_xlim(48, 360000)
        if key[1] == "dec":
            ax.set_ylim(0.0015, 32)
        else:
            ax.set_ylim(0.05, 32)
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
    rows = load_csv(
        os.path.join(RESULTS_DIR, "serval_diode.csv"),
        required_cols=[
            "isa", "role", "threads", "K", "S", "scenario", "batch_or_e0", "status", "sustained_gbps", "verified",
        ],
    )
    data = defaultdict(lambda: defaultdict(list))
    sender_epoch_pkts = []
    for i, r in enumerate(rows, 2):
        ctx = f"serval_diode.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_int(r, "S", ctx) != 1408 or as_int(r, "threads", ctx) != 1:
            continue
        K = as_int(r, "K", ctx)
        if K not in (128, 256, 1024, 4096, 16384):
            continue
        isa = as_str(r, "isa", ctx)
        if isa not in ISA_STYLE:
            continue
        sc = as_str(r, "scenario", ctx)
        role = as_str(r, "role", ctx)
        gbps = diode_epoch_gbps(r, ctx)
        if role == "sender" and sc == "id_4b_333":
            nb = diode_timed_batches(r, ctx)
            bsz = as_int(r, "batch_or_e0", ctx)
            if nb is None or nb <= 0 or bsz <= 0:
                raise ValueError(f"{ctx}: invalid Chart 3 diode sender batch metadata nb={nb} batch_or_e0={bsz}")
            sender_epoch_pkts.append(nb * bsz)
            data["sender_4b"][isa].append((K, gbps))
        elif role == "receiver" and sc == "intra_ep_4b_lj50":
            data["rec_lj50"][isa].append((K, gbps))
        elif role == "receiver" and sc == "two_ep_ffff0000":
            data["rec_2ep"][isa].append((K, gbps))

    sender_full_epoch = bool(sender_epoch_pkts) and all(pk >= 65536 for pk in sender_epoch_pkts)
    sender_title = (
        "Diode Sender (id = 4B+333)\nSustained Full 65K-Pkt Epoch (incl. Rebase)"
        if sender_full_epoch
        else f"Diode Sender (id = 4B+333)\nSustained Partial Epoch ({min(sender_epoch_pkts):,}–{max(sender_epoch_pkts):,} pkts)"
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    panels = [
        (axes[0], "sender_4b", sender_title),
        (axes[1], "rec_lj50",  "Diode Receiver (id = 4B)\nIntra-Epoch 50% Late-Join Decode"),
        (axes[2], "rec_2ep",   "Diode Receiver (0xFFFF0000)\n2-Epoch Straddle Decode"),
    ]
    xticks = [128, 256, 1024, 4096, 16384]
    yticks_s = [0.5, 1, 2, 5, 10, 20, 40]
    yticks_r = [0.2, 0.5, 1, 2, 5, 10]

    handles, labels = [], []
    for idx, (ax, key, title) in enumerate(panels):
        missing_isas = [isa for isa in ISA_ORDER if not data[key].get(isa)]
        if missing_isas:
            raise ValueError(f"Chart 3 panel {key} missing required ISA(s): {missing_isas}")
        for isa in ISA_ORDER:
            pts = validate_series(f"chart3:{key}:{isa}", data[key][isa])
            st = ISA_STYLE[isa]
            line, = ax.plot([p[0] for p in pts], [p[1] for p in pts], label=st["label"],
                            color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                            ms=st["ms"], zorder=st["zorder"], markeredgecolor="#FFFFFF", markeredgewidth=0.6)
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
    rows = load_csv(
        os.path.join(RESULTS_DIR, "serval_horizon.csv"),
        required_cols=["isa", "kind", "K", "S", "loss_pct", "max_packet_id", "decode_gbps", "verified"],
    )
    diode_rows = load_csv(
        os.path.join(RESULTS_DIR, "serval_diode.csv"),
        required_cols=[
            "isa", "role", "threads", "K", "S", "start_coord", "status", "sustained_gbps", "verified",
        ],
    )

    dense = defaultdict(list)
    sparse = defaultdict(list)
    for i, r in enumerate(rows, 2):
        ctx = f"serval_horizon.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        # B10 / P1-10: Explicit K=1024, S=1408, compact placement, and loss_pct=50.0 (for dense) filters
        if as_int(r, "K", ctx) != 1024 or as_int(r, "S", ctx) != 1408:
            continue
        isa = as_str(r, "isa", ctx)
        if isa not in ISA_STYLE:
            continue
        kind = as_str(r, "kind", ctx)
        if kind == "horizon_dense":
            if not float_eq(r, "loss_pct", 50.0, ctx=ctx):
                continue
            dense[isa].append((as_int(r, "max_packet_id", ctx), as_float(r, "decode_gbps", ctx)))
        elif kind == "horizon_sparse":
            sparse[isa].append((as_int(r, "max_packet_id", ctx), as_float(r, "decode_gbps", ctx)))

    sender_hz = defaultdict(list)
    for i, r in enumerate(diode_rows, 2):
        ctx = f"serval_diode.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_str(r, "role", ctx) != "sender":
            continue
        if as_int(r, "K", ctx) != 1024 or as_int(r, "S", ctx) != 1408 or as_int(r, "threads", ctx) != 1:
            continue
        isa = as_str(r, "isa", ctx)
        if isa not in ISA_STYLE:
            continue
        sender_hz[isa].append((as_int(r, "start_coord", ctx), diode_epoch_gbps(r, ctx)))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    handles, labels = [], []

    # Panel 1: Sender Horizon (start_coord 1024 -> 1M -> 4B)
    ax0 = axes[0]
    missing_p0 = [isa for isa in ISA_ORDER if not sender_hz.get(isa)]
    if missing_p0:
        raise ValueError(f"Chart 4 Panel 1 (sender_hz) missing required ISA(s): {missing_p0}")
    for isa in ISA_ORDER:
        pts = validate_series(f"chart4:sender_hz:{isa}", sender_hz[isa])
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
    ax0.set_ylim(2.0, 32)
    ax0.axvline(16777215, color="#8E44AD", ls="--", lw=1.1, alpha=0.75)
    ax0.text(14e6, 29.0, "RaptorQ\n24-bit ESI cap", fontsize=7.6, color="#8E44AD", ha="right", va="top")

    # Panel 2: Dense-Block Decoder Horizon (2K -> 4B)
    ax1 = axes[1]
    missing_p1 = [isa for isa in ISA_ORDER if not dense.get(isa)]
    if missing_p1:
        raise ValueError(f"Chart 4 Panel 2 (dense) missing required ISA(s): {missing_p1}")
    for isa in ISA_ORDER:
        pts = validate_series(f"chart4:dense:{isa}", dense[isa])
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
    missing_p2 = [isa for isa in ISA_ORDER if not sparse.get(isa)]
    if missing_p2:
        raise ValueError(f"Chart 4 Panel 3 (sparse) missing required ISA(s): {missing_p2}")
    for isa in ISA_ORDER:
        pts = validate_series(f"chart4:sparse:{isa}", sparse[isa])
        st = ISA_STYLE[isa]
        ax2.plot([p[0] for p in pts], [p[1] for p in pts],
                 color=st["color"], ls=st["ls"], marker=st["marker"],
                 lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                 markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    ax2.set_title("Decoder Sparse Horizon (K = 1,024, Scattered)\nmax_packet_id: 524K → 4B", pad=8)
    ax2.set_xlabel("Max Received Packet ID (log scale)")
    style_log_axes(ax2, xticks=[524288, 5000000, 50000000, 500000000, 4000000000],
                   yticks=[0.2, 0.5, 1, 2, 3])
    ax2.set_xlim(300000, 8e9)
    ax2.set_ylim(0.20, 3.0)
    ax2.axvline(16777215, color="#8E44AD", ls="--", lw=1.1, alpha=0.75)
    ax2.text(22e6, 2.75, "RaptorQ\n24-bit cap", fontsize=7.6, color="#8E44AD", ha="left", va="top")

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
    s_rows = load_csv(
        os.path.join(RESULTS_DIR, "serval_mode2_vs_cauchy.csv"),
        required_cols=[
            "isa", "threads", "W", "S", "repair_rate_pct", "loss_pattern", "loss_param",
            "status", "encode_gbps", "decode_gbps", "cauchy_enc_gbps",
            "enc_speedup_vs_cauchy", "verified", "notes",
        ],
        require_m2_c4_group=True,
    )
    c_rows = load_csv(
        os.path.join(COMP_DIR, "mode2_streaming.csv"),
        required_cols=[
            "codec", "isa", "threads", "W", "S", "repair_rate_pct", "loss_pattern", "loss_param",
            "status", "num_source_pkts", "encode_gbps", "decode_gbps", "verified",
        ],
        require_m2_c4_group=True,
    )

    isa_enc = defaultdict(list)
    isa_dec = defaultdict(list)
    cauchy_enc_full = []
    cauchy_enc_slice = []
    codec_isas = defaultdict(set)

    for i, r in enumerate(s_rows, 2):
        ctx = f"serval_mode2_vs_cauchy.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_staged(r, ctx):
            continue
        if as_int(r, "threads", ctx) != 1 or as_int(r, "S", ctx) != 1408:
            continue
        # B10: Explicit typed repair_rate_pct=25.0, loss_pattern="uniform", loss_param=15 filters
        if not float_eq(r, "repair_rate_pct", 25.0, ctx=ctx):
            continue
        if as_str(r, "loss_pattern", ctx) != "uniform" or as_int(r, "loss_param", ctx) != 15:
            continue
        W = as_int(r, "W", ctx)
        isa = as_str(r, "isa", ctx)
        if isa not in ISA_STYLE:
            continue
        isa_enc[isa].append((W, as_float(r, "encode_gbps", ctx)))
        isa_dec[isa].append((W, as_float(r, "decode_gbps", ctx)))
        if isa == "avx512_gfni":
            codec_isas["serval_512"].add(isa)
            c_gbps = as_float(r, "cauchy_enc_gbps", ctx)
            if c_gbps < 0.0:
                raise ValueError(f"{ctx}: negative cauchy_enc_gbps={c_gbps}")
            if c_gbps > 0.0:
                notes = r.get("notes") or ""
                if "cauchy_steady_slice" in notes:
                    m_sl = re.search(r"\bcauchy_steady_slice=(\d+)", notes)
                    if not m_sl or int(m_sl.group(1)) <= 0:
                        raise ValueError(f"{ctx}: invalid cauchy_steady_slice note {notes!r}")
                    slice_n = int(m_sl.group(1))
                    spd = as_float(r, "enc_speedup_vs_cauchy", ctx)
                    if spd <= 0.0:
                        raise ValueError(f"{ctx}: non-positive enc_speedup_vs_cauchy={spd}")
                    cauchy_enc_slice.append((W, c_gbps, spd, slice_n))
                else:
                    cauchy_enc_full.append((W, c_gbps))
        elif isa == "avx2":
            codec_isas["serval_256"].add(isa)

    # P1-14: Validate unique W across all cauchy_enc_slice points & disjoint from full points
    cauchy_enc_slice.sort(key=lambda t: t[0])
    seen_slice_w = set()
    full_w_set = {w for w, _ in cauchy_enc_full}
    for sw, sc_gbps, spd, slice_n in cauchy_enc_slice:
        if sw in seen_slice_w:
            raise ValueError(f"Chart 5 duplicate cauchy_enc_slice window W={sw}")
        if sw in full_w_set:
            raise ValueError(f"Chart 5 cauchy_enc_slice W={sw} overlaps full cauchy_enc series")
        seen_slice_w.add(sw)
        if sc_gbps <= 0.0 or spd <= 0.0 or slice_n <= 0:
            raise ValueError(f"Chart 5 invalid cauchy_enc_slice entry: {(sw, sc_gbps, spd, slice_n)}")

    comp_enc = defaultdict(list)
    comp_dec = defaultdict(list)
    comp_enc["serval_512"] = list(isa_enc["avx512_gfni"])
    comp_dec["serval_512"] = list(isa_dec["avx512_gfni"])
    comp_enc["serval_256"] = list(isa_enc["avx2"])
    comp_dec["serval_256"] = list(isa_dec["avx2"])
    comp_enc["cauchy_ref"] = list(cauchy_enc_full)

    swif_16k_probe = None
    for i, r in enumerate(c_rows, 2):
        ctx = f"mode2_streaming.csv:{i}"
        if as_int(r, "threads", ctx) != 1 or as_int(r, "S", ctx) != 1408:
            continue
        if not float_eq(r, "repair_rate_pct", 25.0, ctx=ctx):
            continue
        if as_str(r, "loss_pattern", ctx) != "uniform" or as_int(r, "loss_param", ctx) != 15:
            continue
        W = as_int(r, "W", ctx)
        ck = as_str(r, "codec", ctx)
        if as_str(r, "status", ctx) == "skipped_slow" and ck == "swif" and W == 16384:
            if is_compact_placement(r, ctx):
                ver_p = as_int(r, "verified", ctx)
                nsrc_p = as_int(r, "num_source_pkts", ctx)
                egbps_p = as_float(r, "encode_gbps", ctx)
                if ver_p != 0 or nsrc_p <= 0 or egbps_p <= 0.0:
                    raise ValueError(
                        f"{ctx}: invalid SWiF 16K skipped_slow probe row "
                        f"(verified={ver_p}, num_source_pkts={nsrc_p}, encode_gbps={egbps_p})"
                    )
                if "output_copy_mode" in r and as_str(r, "output_copy_mode", ctx) != "encode_only":
                    raise ValueError(
                        f"{ctx}: SWiF 16K skipped_slow probe has output_copy_mode={r['output_copy_mode']!r} != 'encode_only'"
                    )
                swif_16k_probe = (nsrc_p, egbps_p)
            continue
        if not is_compact_staged(r, ctx):
            continue
        if not is_verified_ok(r, ctx):
            continue
        if ck in ("siamese", "ccat", "swif"):
            comp_enc[ck].append((W, as_float(r, "encode_gbps", ctx)))
            comp_dec[ck].append((W, as_float(r, "decode_gbps", ctx)))
            codec_isas[ck].add(as_str(r, "isa", ctx))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4))
    xticks = [128, 256, 1024, 4096, 16384]

    # Left column: All 6 CPU ISAs (require all 6 ISAs to be present)
    isa_handles, isa_labels = [], []
    for row_idx, (ax, dct, metric) in enumerate([
        (axes[0, 0], isa_enc, "Mode 2 Encode — All 6 CPU ISAs (25% Repair, 15% Loss)"),
        (axes[1, 0], isa_dec, "Mode 2 Decode — All 6 CPU ISAs (25% Repair, 15% Loss)"),
    ]):
        missing_isas = [isa for isa in ISA_ORDER if not dct.get(isa)]
        if missing_isas:
            raise ValueError(f"Chart 5 left panel {row_idx} missing required ISA(s): {missing_isas}")
        for isa in ISA_ORDER:
            pts = validate_series(f"chart5:isa:{row_idx}:{isa}", dct[isa])
            st = ISA_STYLE[isa]
            lbl = st["label"] + (f" (W={','.join(fmt_count(p[0]) for p in pts)})" if len(pts) < 5 else "")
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

    # Right column: vs Competitors (require all expected series)
    comp_order_enc = ["serval_512", "serval_256", "siamese", "ccat", "swif", "cauchy_ref"]
    comp_order_dec = ["serval_512", "serval_256", "siamese", "ccat", "swif"]
    for row_idx, (ax, dct, order, metric) in enumerate([
        (axes[0, 1], comp_enc, comp_order_enc, "Mode 2 Encode — Serval vs. Competitors (25% Repair, 15% Loss)"),
        (axes[1, 1], comp_dec, comp_order_dec, "Mode 2 Decode — Serval vs. Competitors (25% Repair, 15% Loss)"),
    ]):
        missing_comp = [
            ck for ck in order
            if not dct.get(ck) and not (row_idx == 0 and ck == "cauchy_ref" and cauchy_enc_slice)
        ]
        if missing_comp:
            raise ValueError(f"Chart 5 right panel {row_idx} missing required series: {missing_comp}")
        c_handles, c_labels = [], []
        all_xs, all_ys = [], []
        for ck in order:
            if not dct.get(ck):
                continue
            pts = validate_series(f"chart5:comp:{row_idx}:{ck}", dct[ck])
            all_xs.extend(p[0] for p in pts)
            all_ys.extend(p[1] for p in pts)
            st = CODEC_STYLE[ck]
            lbl = resolve_codec_label(ck, codec_isas, ctx=f"chart5:comp:{row_idx}")
            if ck == "ccat":
                line, = ax.plot([p[0] for p in pts], [p[1] for p in pts],
                                label=lbl, color=st["color"], ls=st["ls"],
                                marker=st["marker"], lw=st["lw"], ms=9.0, zorder=st["zorder"],
                                markerfacecolor="none", markeredgecolor=st["color"], markeredgewidth=2.0)
            else:
                line, = ax.plot([p[0] for p in pts], [p[1] for p in pts],
                                label=lbl, color=st["color"], ls=st["ls"],
                                marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                                markeredgecolor="#FFFFFF", markeredgewidth=0.6)
            c_handles.append(line)
            c_labels.append(lbl)
        if row_idx == 0 and cauchy_enc_slice:
            for sl_idx, (sw, sc_gbps, spd, slice_n) in enumerate(cauchy_enc_slice):
                all_xs.append(sw)
                all_ys.append(sc_gbps)
                ax.plot([sw], [sc_gbps], color="#555555", ls="none", marker="o", ms=7.2,
                        markerfacecolor="none", markeredgecolor="#555555", markeredgewidth=1.6, zorder=5)
                y_mult = 1.15 if (sl_idx % 2 == 0) else 0.72
                ax.annotate(f"{slice_n}-src slice\n({spd:.1f}× matched)",
                            xy=(sw, sc_gbps), xytext=(sw * 0.56, sc_gbps * y_mult),
                            fontsize=7.3, color="#444444", ha="right", va="center",
                            arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8))
        ax.set_title(metric, pad=8)
        ax.set_xlabel("Sliding Window Width W (log scale)")
        ax.set_ylabel("Effective Payload Throughput (GB/s)")
        ymin = min(0.0008, min(all_ys) * 0.65)
        ymax = max(20.0, max(all_ys) * 1.4)
        xmin = min(96.0, min(all_xs) * 0.75)
        xmax = max(22000.0, max(all_xs) * 1.35)
        yticks_r = [0.0002, 0.0005, 0.001, 0.005, 0.02, 0.1, 0.5, 1, 2, 5, 10, 20]
        yticks_r = [t for t in yticks_r if ymin * 0.9 <= t <= ymax * 1.1]
        style_log_axes(ax, xticks=xticks, yticks=yticks_r)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.axvline(192, color="#F37021", ls=":", lw=1.0, alpha=0.75)
        ax.axvline(16000, color="#D62728", ls="--", lw=1.0, alpha=0.7)
        ax.text(210, ymax * 0.825, "CCat\nmax 192", fontsize=7.5, color="#F37021", ha="left", va="top")
        ax.text(14500, ymax * 0.825, "Siamese\nmax 16,000", fontsize=7.5, color="#D62728", ha="right", va="top")
        ax.legend(c_handles, c_labels,
                  loc="lower left" if row_idx == 0 else "center left",
                  bbox_to_anchor=None if row_idx == 0 else (0.012, 0.49),
                  ncol=2, fontsize=8.1, frameon=True)

    fig.suptitle("Mode 2 (Causal Sliding-Window Streaming, S = 1,408 B, 1 Core): Multi-ISA Scaling & Competitors",
                 fontsize=13.5, fontweight="bold", y=0.99)
    # B10 / P1-14 / P2-6: Dynamic annotations strictly from CSV rows
    if cauchy_enc_slice:
        sl_desc = "; ".join(
            f"W={fmt_count(sw)} uses {slice_n}-src steady slice ({spd:.1f}× matched)"
            for sw, _, spd, slice_n in cauchy_enc_slice
        )
        cauchy_note = f"Direct Cauchy open circle(s): {sl_desc}."
    else:
        cauchy_note = "Direct Cauchy steady slice: N/A (all plotted windows use full traces)."
    swif_16k_verified = (
        any(w == 16384 for w, _ in comp_enc["swif"])
        and any(w == 16384 for w, _ in comp_dec["swif"])
    )
    if swif_16k_verified:
        swif_note = "SWiF W=16K verified (plotted)."
    elif swif_16k_probe is not None:
        swif_note = f"SWiF W=16K = {swif_16k_probe[0]}-src enc-only probe ({swif_16k_probe[1]:.4f} GB/s, decode skipped, ver=0)."
    else:
        swif_note = "SWiF W=16K: decode skipped (not plotted)."
    s2_has_c4 = bool(s_rows) and ("output_copy_mode" in s_rows[0])
    c2_has_c4 = bool(c_rows) and ("output_copy_mode" in c_rows[0])
    if s2_has_c4 and c2_has_c4:
        mode_note = "Only verified (verified=1) compact copy_staged configurations are plotted."
    elif s2_has_c4 or c2_has_c4:
        mode_note = (
            "Only verified (verified=1) rows are plotted "
            "(Wave C-4 CSVs filtered to compact copy_staged; legacy pre-C4 CSVs lack placement/output_copy_mode)."
        )
    else:
        mode_note = (
            "Only verified (verified=1) rows are plotted "
            "(legacy pre-C4 CSVs lack placement/output_copy_mode columns)."
        )
    fig.text(0.5, 0.004,
             f"Notes: {cauchy_note} {swif_note}\n"
             f"{mode_note}",
             ha="center", fontsize=7.8, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.040, 1, 0.96])
    save_fig(fig, "mode2_isa_and_competitors.png")


# ============================================================================
# Chart 6: 64-Core Threadripper Scaling across Operating Points & ISAs
# ============================================================================
def plot_multicore_64t_scaling():
    m1_s = load_csv(
        os.path.join(RESULTS_DIR, "serval_mode1_scaling.csv"),
        required_cols=[
            "isa", "threads", "scale_mode", "K", "S", "loss_pct",
            "horizon_start_id", "status", "encode_gbps", "decode_gbps", "verified",
        ],
    )
    m2_s = load_csv(
        os.path.join(RESULTS_DIR, "serval_mode2_vs_cauchy.csv"),
        required_cols=[
            "isa", "threads", "W", "S", "repair_rate_pct", "loss_pattern", "loss_param",
            "status", "encode_gbps", "decode_gbps", "verified",
        ],
        require_m2_c4_group=True,
    )
    dd_s = load_csv(
        os.path.join(RESULTS_DIR, "serval_diode.csv"),
        required_cols=[
            "isa", "role", "threads", "K", "S", "scenario", "batch_or_e0",
            "status", "sustained_gbps", "verified",
        ],
    )
    m1_c = load_csv(
        os.path.join(COMP_DIR, "mode1_fountain.csv"),
        required_cols=[
            "codec", "variant", "isa", "threads", "scale_mode", "K", "S", "loss_pct",
            "horizon_start_id", "status", "decode_gbps", "verified",
        ],
    )
    fx_c = load_csv(
        os.path.join(COMP_DIR, "fixed_rate_mds.csv"),
        required_cols=[
            "codec", "variant", "isa", "threads", "scale_mode", "K", "R", "S",
            "erased_originals", "status", "decode_gbps", "verified",
        ],
    )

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
    for i, r in enumerate(m1_s, 2):
        ctx = f"serval_mode1_scaling.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_str(r, "isa", ctx) != "avx512_gfni":
            continue
        if not float_eq(r, "loss_pct", 50.0, ctx=ctx) or as_int(r, "horizon_start_id", ctx) != 0:
            continue
        t = as_int(r, "threads", ctx)
        K = as_int(r, "K", ctx)
        S = as_int(r, "S", ctx)
        sm = as_str(r, "scale_mode", ctx)
        if sm == "multi_stream" and K == 1024 and S == 1408:
            ops[0][4].append((t, as_float(r, "decode_gbps", ctx)))
            ops[1][4].append((t, as_float(r, "encode_gbps", ctx)))
        elif sm == "single_stream" and K == 4096 and S == 65536:
            ops[2][4].append((t, as_float(r, "decode_gbps", ctx)))
            ops[3][4].append((t, as_float(r, "encode_gbps", ctx)))

    for i, r in enumerate(m2_s, 2):
        ctx = f"serval_mode2_vs_cauchy.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_staged(r, ctx):
            continue
        if as_str(r, "isa", ctx) != "avx512_gfni":
            continue
        if as_int(r, "W", ctx) != 1024 or as_int(r, "S", ctx) != 1408:
            continue
        if not float_eq(r, "repair_rate_pct", 10.0, ctx=ctx):
            continue
        if as_str(r, "loss_pattern", ctx) != "uniform" or as_int(r, "loss_param", ctx) != 5:
            continue
        t = as_int(r, "threads", ctx)
        ops[4][4].append((t, as_float(r, "encode_gbps", ctx)))
        ops[5][4].append((t, as_float(r, "decode_gbps", ctx)))

    for lbl, col, ls, mk, raw_pts in ops:
        pts = validate_series(f"chart6:p1:{lbl}", raw_pts)
        ax0.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl, color=col, ls=ls, marker=mk,
                 lw=2.2, ms=6.0, markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    ax0.set_title("Serval (AVX-512+GFNI): 1 → 64 Core Scaling by Workload (Compact Pinning)", pad=8, fontsize=10.5)
    ax0.set_xlabel("Physical CPU Cores (log scale)")
    ax0.set_ylabel("Aggregate Payload Throughput (GB/s)")
    style_log_axes(ax0, xticks=tticks, yticks=[1, 2, 5, 10, 20, 50, 100, 200])
    ax0.set_xlim(0.8, 85)
    ax0.set_ylim(2.0, 260)
    ax0.legend(loc="upper left", fontsize=8.0, frameon=True)

    # --- Panel 2 (Top-Right): Mode 1 Multi-Stream DECODE Scaling vs Competitors (K=1024, S=1408B, 50%) ---
    ax1 = axes[0, 1]
    dec_mt = defaultdict(list)
    p2_isas = defaultdict(set)
    e0_50pct_vals = set()
    for i, r in enumerate(m1_s, 2):
        ctx = f"serval_mode1_scaling.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_int(r, "K", ctx) != 1024 or as_int(r, "S", ctx) != 1408:
            continue
        if not float_eq(r, "loss_pct", 50.0, ctx=ctx) or as_int(r, "horizon_start_id", ctx) != 0:
            continue
        isa = as_str(r, "isa", ctx)
        if isa == "avx512_gfni":
            m_e0 = re.search(r"\be0=(\d+)", r.get("notes") or "")
            if m_e0:
                e0_50pct_vals.add(int(m_e0.group(1)))
        if as_str(r, "scale_mode", ctx) != "multi_stream":
            continue
        if isa == "avx512_gfni":
            dec_mt["serval_512"].append((as_int(r, "threads", ctx), as_float(r, "decode_gbps", ctx)))
            p2_isas["serval_512"].add(isa)
        elif isa == "avx2":
            dec_mt["serval_256"].append((as_int(r, "threads", ctx), as_float(r, "decode_gbps", ctx)))
            p2_isas["serval_256"].add(isa)

    if len(e0_50pct_vals) > 1:
        raise ValueError(f"Chart 6 Panel 2 conflicting Serval 50% e0 values: {sorted(e0_50pct_vals)}")
    e0_50pct = next(iter(e0_50pct_vals)) if e0_50pct_vals else None

    for i, r in enumerate(m1_c, 2):
        ctx = f"mode1_fountain.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_str(r, "scale_mode", ctx) != "multi_stream":
            continue
        if as_int(r, "K", ctx) != 1024 or as_int(r, "S", ctx) != 1408:
            continue
        if not float_eq(r, "loss_pct", 50.0, ctx=ctx) or as_int(r, "horizon_start_id", ctx) != 0:
            continue
        t = as_int(r, "threads", ctx)
        codec = as_str(r, "codec", ctx)
        variant = as_str(r, "variant", ctx)
        isa = as_str(r, "isa", ctx)
        if codec == "wirehair" and variant == "wirehair_v1_reuse":
            dec_mt["wirehair_v1"].append((t, as_float(r, "decode_gbps", ctx)))
            p2_isas["wirehair_v1"].add(isa)
        elif codec == "wirehair" and variant == "wirehair_v2_borrowed":
            dec_mt["wirehair_v2"].append((t, as_float(r, "decode_gbps", ctx)))
            p2_isas["wirehair_v2"].add(isa)
        elif codec == "raptorq":
            dec_mt["raptorq"].append((t, as_float(r, "decode_gbps", ctx)))
            p2_isas["raptorq"].add(isa)
        elif codec == "fecal":
            dec_mt["fecal"].append((t, as_float(r, "decode_gbps", ctx)))
            p2_isas["fecal"].add(isa)

    fx_e0_vals = set()
    for i, r in enumerate(fx_c, 2):
        ctx = f"fixed_rate_mds.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_str(r, "scale_mode", ctx) != "multi_stream":
            continue
        if as_int(r, "K", ctx) != 1024 or as_int(r, "R", ctx) != 1024 or as_int(r, "S", ctx) != 1408:
            continue
        t = as_int(r, "threads", ctx)
        codec = as_str(r, "codec", ctx)
        variant = as_str(r, "variant", ctx)
        isa = as_str(r, "isa", ctx)
        fx_e0 = as_int(r, "erased_originals", ctx)
        if fx_e0 <= 0:
            raise ValueError(f"{ctx}: invalid fixed-rate erased_originals={fx_e0}")
        if codec == "cheetah" and variant == "auto_avx512_gfni":
            dec_mt["cheetah"].append((t, as_float(r, "decode_gbps", ctx)))
            p2_isas["cheetah"].add(isa)
            fx_e0_vals.add(fx_e0)
        elif codec == "leopard2" and variant == "leo2_gfni":
            dec_mt["leopard"].append((t, as_float(r, "decode_gbps", ctx)))
            p2_isas["leopard"].add(isa)
            fx_e0_vals.add(fx_e0)

    p2_order = ["cheetah", "leopard", "serval_512", "serval_256", "wirehair_v1", "wirehair_v2", "raptorq", "fecal"]
    missing_p2 = [ck for ck in p2_order if not dec_mt.get(ck)]
    if missing_p2:
        raise ValueError(f"Chart 6 Panel 2 missing required series: {missing_p2}")
    if len(fx_e0_vals) != 1:
        raise ValueError(f"Chart 6 Panel 2 expected single matched fixed-rate erased_originals, got {sorted(fx_e0_vals)}")
    fx_e0 = next(iter(fx_e0_vals))

    for ck in p2_order:
        pts = validate_series(f"chart6:p2:{ck}", dec_mt[ck])
        st = CODEC_STYLE[ck]
        lbl = resolve_codec_label(ck, p2_isas, ctx="chart6:p2")
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl,
                 color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], ms=st["ms"],
                 zorder=st["zorder"], markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    if e0_50pct is not None:
        ax1.set_title(f"Multi-Stream Decode: Rateless (50%, e₀={e0_50pct}) vs. Fixed RS (R=K, e₀={fx_e0:,})", pad=8, fontsize=10.3)
    else:
        ax1.set_title(f"Multi-Stream Decode: Rateless (50% Loss) vs. Fixed RS (R=K, e₀={fx_e0:,})", pad=8, fontsize=10.3)
    ax1.set_xlabel("Physical CPU Cores (log scale)")
    ax1.set_ylabel("Aggregate Payload Throughput (GB/s)")
    style_log_axes(ax1, xticks=tticks, yticks=[0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 300, 1000])
    ax1.set_xlim(0.8, 85)
    ax1.set_ylim(0.12, 1600)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.4, frameon=True)

    # --- Panel 3 (Bottom-Left): 64-Core Optical-Diode Throughput vs K (Sender & Receiver) ---
    ax2 = axes[1, 0]
    p3_isas = ["avx512_gfni", "avx512", "avx2_gfni"]
    diode_64 = defaultdict(list)
    for i, r in enumerate(dd_s, 2):
        ctx = f"serval_diode.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_int(r, "S", ctx) != 1408 or as_int(r, "threads", ctx) != 64:
            continue
        K = as_int(r, "K", ctx)
        if K not in (128, 256, 1024, 4096, 16384):
            continue
        isa = as_str(r, "isa", ctx)
        if isa not in p3_isas:
            continue
        role = as_str(r, "role", ctx)
        sc = as_str(r, "scenario", ctx)
        if role == "sender" and sc == "id_4b_333":
            diode_64[("snd", isa)].append((K, diode_epoch_gbps(r, ctx)))
        elif role == "receiver" and sc == "intra_ep_4b_lj50":
            diode_64[("rec", isa)].append((K, diode_epoch_gbps(r, ctx)))

    missing_p3 = [
        f"{role}:{isa}"
        for isa in p3_isas
        for role in ("snd", "rec")
        if not diode_64[(role, isa)]
    ]
    if missing_p3:
        raise ValueError(f"Chart 6 Panel 3 missing required 64T compact diode series: {missing_p3}")
    for isa in p3_isas:
        st = ISA_STYLE[isa]
        pts_s = validate_series(f"chart6:p3:snd:{isa}", diode_64[("snd", isa)])
        ax2.plot([p[0] for p in pts_s], [p[1] for p in pts_s],
                 label=f"Sender 4B ({st['label']})", color=st["color"], ls="-",
                 marker=st["marker"], lw=2.3, ms=6.0, markeredgecolor="#FFFFFF", markeredgewidth=0.6)
        pts_r = validate_series(f"chart6:p3:rec:{isa}", diode_64[("rec", isa)])
        ax2.plot([p[0] for p in pts_r], [p[1] for p in pts_r],
                 label=f"Receiver 4B LJ50 ({st['label']})", color=st["color"], ls="--",
                 marker=st["marker"], lw=1.9, ms=5.5, alpha=0.82, markeredgecolor="#FFFFFF", markeredgewidth=0.6)
    ax2.set_title("64-Core Optical-Diode Throughput (Compact, Power-of-Two K, id ≈ 4B)", pad=8, fontsize=10.3)
    ax2.set_xlabel("Source Packets K (log scale)")
    ax2.set_ylabel("Aggregate Payload Throughput (GB/s)")
    style_log_axes(ax2, xticks=[128, 256, 1024, 4096, 16384], yticks=[2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax2.set_xlim(96, 22000)
    ax2.set_ylim(2.5, 1600)
    ax2.legend(loc="upper right", ncol=1, fontsize=7.4, frameon=True)

    # --- Panel 4 (Bottom-Right): 64-Core All-Worker Sustained Throughput Across ISAs (B4 / B10 / P1-12) ---
    # Strictly plots compact-pinned all-worker throughput (NO worker-0 extrapolation!),
    # validates batch counts & full-epoch completeness, and NEVER plots 0.0 on log y-axis.
    ax3 = axes[1, 1]
    isas_64 = list(ISA_ORDER)
    vals = {isa: [None, None, None, None] for isa in isas_64}
    sender_rows_64 = {}
    for i, r in enumerate(dd_s, 2):
        ctx = f"serval_diode.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_int(r, "S", ctx) != 1408 or as_int(r, "threads", ctx) != 64 or as_int(r, "K", ctx) != 1024:
            continue
        isa = as_str(r, "isa", ctx)
        if isa not in vals:
            continue
        role = as_str(r, "role", ctx)
        sc = as_str(r, "scenario", ctx)
        if role == "sender" and sc == "id_4b_333":
            if isa in sender_rows_64:
                raise ValueError(f"Duplicate 64T compact diode sender row for ISA={isa}")
            nb = diode_timed_batches(r, ctx)
            bsz = as_int(r, "batch_or_e0", ctx)
            if nb is None or nb <= 0:
                raise ValueError(f"{ctx}: missing/invalid diode sender timed_batches for ISA={isa}")
            if bsz <= 0:
                raise ValueError(f"{ctx}: invalid diode sender batch_or_e0={bsz} for ISA={isa}")
            sender_rows_64[isa] = (diode_epoch_gbps(r, ctx), nb, bsz)
        elif role == "receiver" and sc == "intra_ep_4b_lj50":
            if vals[isa][3] is not None:
                raise ValueError(f"Duplicate 64T compact diode receiver row for ISA={isa}")
            vals[isa][3] = diode_epoch_gbps(r, ctx)

    for i, r in enumerate(m1_s, 2):
        ctx = f"serval_mode1_scaling.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        if not is_compact_placement(r, ctx):
            continue
        if as_int(r, "S", ctx) != 1408 or as_int(r, "threads", ctx) != 64:
            continue
        if as_str(r, "scale_mode", ctx) != "multi_stream" or as_int(r, "K", ctx) != 1024:
            continue
        if not float_eq(r, "loss_pct", 50.0, ctx=ctx) or as_int(r, "horizon_start_id", ctx) != 0:
            continue
        isa = as_str(r, "isa", ctx)
        if isa not in vals:
            continue
        if vals[isa][1] is not None or vals[isa][2] is not None:
            raise ValueError(f"Duplicate 64T compact Mode 1 row for ISA={isa}")
        vals[isa][1] = as_float(r, "encode_gbps", ctx)
        vals[isa][2] = as_float(r, "decode_gbps", ctx)

    # Require ALL 6 expected ISAs to have verified compact rows for every workload (no silent drops!)
    missing_sender = [isa for isa in isas_64 if isa not in sender_rows_64]
    missing_m1 = [isa for isa in isas_64 if vals[isa][1] is None or vals[isa][2] is None]
    missing_recv = [isa for isa in isas_64 if vals[isa][3] is None]
    if missing_sender or missing_m1 or missing_recv:
        raise ValueError(
            f"Chart 6 Panel 4 missing required compact 64T ISA rows: "
            f"sender={missing_sender}, mode1={missing_m1}, recv={missing_recv}"
        )

    batch_sizes = {bsz for _, _, bsz in sender_rows_64.values()}
    if len(batch_sizes) != 1:
        raise ValueError(f"Chart 6 Panel 4 conflicting diode sender batch sizes: {sorted(batch_sizes)}")
    ref_batch_size = next(iter(batch_sizes))
    ref_batches = max(nb for _, nb, _ in sender_rows_64.values())
    ref_pkts = ref_batches * ref_batch_size
    is_complete_epoch = (ref_pkts >= 65536)

    unmatched_sender_isas = []
    plotted_sender_isas = []
    for isa in isas_64:
        ep_gbps, nb, _ = sender_rows_64[isa]
        if nb != ref_batches:
            unmatched_sender_isas.append((isa, nb))
        else:
            vals[isa][0] = ep_gbps
            plotted_sender_isas.append(isa)

    workloads = [
        "Diode Sender 4B\nAll-Worker Epoch*" if is_complete_epoch else f"Diode Sender 4B\nAll-Worker ({ref_batches}b)*",
        "Mode 1 Enc\n(K=1K, 50%)",
        "Mode 1 Dec\n(K=1K, 50%)",
        "Diode Recv\n4B LJ50 (K=1K)",
    ]

    # Validate positivity of every present bar & compute dynamic y-ceiling
    max_bar = 0.0
    total_bars = 0
    for isa in isas_64:
        for w_idx, v in enumerate(vals[isa]):
            if v is not None:
                if not math.isfinite(v) or v <= 0.0:
                    raise ValueError(f"Chart 6 Panel 4 non-positive bar {isa}[{w_idx}]={v}")
                max_bar = max(max_bar, v)
                total_bars += 1
    if total_bars == 0:
        raise ValueError("Chart 6 Panel 4 has zero verified bars")

    x = np.arange(len(workloads))
    width = 0.132
    for idx, isa in enumerate(isas_64):
        st = ISA_STYLE[isa]
        offset = (idx - (len(isas_64) - 1) / 2.0) * width
        # Plot ONLY positive present bars (never pass 0.0 to ax.bar on a log y-axis!)
        xs_present = []
        hs_present = []
        for w_idx, v in enumerate(vals[isa]):
            if v is not None:
                xs_present.append(x[w_idx] + offset)
                hs_present.append(v)
        if xs_present:
            bars = ax3.bar(xs_present, hs_present, width=width * 0.90, label=st["label"],
                           color=st["color"], edgecolor="#FFFFFF", linewidth=0.5, zorder=3)
            for b in bars:
                h = b.get_height()
                ax3.text(b.get_x() + b.get_width() / 2.0, h * 1.08, f"{h:.0f}",
                         ha="center", va="bottom", fontsize=6.6, rotation=90, color="#222222")
        # Mark any unmatched quick-mode diode sender slot cleanly at baseline without plotting a 0 bar
        if vals[isa][0] is None and isa in sender_rows_64:
            _, nb, _ = sender_rows_64[isa]
            ax3.text(x[0] + offset, 11.2, f"N/A\n({nb}b)",
                     ha="center", va="bottom", fontsize=6.2, color="#777777", rotation=90)

    ax3.set_title("64-Core All-Worker Sustained Throughput Across CPU ISAs (Compact, 1,408 B)", pad=8, fontsize=10.1)
    ax3.set_xticks(x)
    ax3.set_xticklabels(workloads, fontsize=8.8)
    ax3.set_ylabel("Aggregate Payload Throughput (GB/s)")
    y_top = max(1200.0, max_bar * 2.2)
    style_log_axes(ax3, xticks=None, yticks=[10, 20, 50, 100, 200, 500, 1000], xlog=False, ylog=True)
    ax3.set_ylim(10, y_top)
    ax3.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    epoch_phrase = (
        f"complete-epoch ({ref_batches}-batch, {ref_pkts:,}-pkt)"
        if is_complete_epoch
        else f"partial-epoch ({ref_batches}-batch, {ref_pkts:,}-pkt < 65,536)"
    )
    if unmatched_sender_isas:
        skipped_desc = ", ".join(f"{ISA_STYLE[i]['label']} ({nb}b)" for i, nb in unmatched_sender_isas)
        footnote = (
            f"*Bottom-Right Diode Sender bars (K=1K, id≈4B, compact) report all-worker {epoch_phrase} throughput "
            f"for {len(plotted_sender_isas)}/{len(isas_64)} ISAs; omitted shorter-run series: {skipped_desc}."
        )
    else:
        footnote = (
            f"*Bottom-Right Diode Sender bars (K=1K, id≈4B, compact) report all-worker {epoch_phrase} throughput "
            f"across all {len(plotted_sender_isas)} ISAs (zero worker-0 extrapolation)."
        )

    fig.suptitle("64-Core AMD Threadripper 9980X Scaling Across Operating Points, ISAs & Competitors",
                 fontsize=13.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.004, footnote, ha="center", fontsize=7.9, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.028, 1, 0.96])
    save_fig(fig, "multicore_64t_scaling.png")


def main():
    global RESULTS_DIR, COMP_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Generate 6 verified benchmark charts for Serval.")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory with serval_*.csv")
    parser.add_argument("--comp-dir", default=None, help="Directory with competitor CSVs (default: <results-dir>/competitors)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for PNG charts")
    args = parser.parse_args()

    RESULTS_DIR = args.results_dir
    COMP_DIR = args.comp_dir if args.comp_dir else os.path.join(RESULTS_DIR, "competitors")
    OUT_DIR = args.out_dir

    configure_rc()
    plot_mode1_isa_scaling()
    plot_mode1_vs_competitors()
    plot_diode_isa_throughput()
    plot_horizon_isa_independence()
    plot_mode2_isa_and_competitors()
    plot_multicore_64t_scaling()
    print("[plot_benchmarks] All 6 publication charts generated successfully.")


if __name__ == "__main__":
    main()
