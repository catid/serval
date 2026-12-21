#!/usr/bin/env python3
"""Generate 2 publication-grade, high-DPI streaming benchmark charts for Serval.

Reads exclusively from verified CSV files under `results/` and `results/competitors/`
(zero hardcoded numbers) and writes crisp 200-DPI PNGs to `docs/charts/`:
  1. docs/charts/mode2_isa_and_competitors.png
  2. docs/charts/v2_streaming_m2_r4_tiny.png

Strict data-integrity gates:
  - Rejects unverified (`verified != 1`) rows across ALL charts (never plots unverified data).
  - Uses typed numeric comparisons (`int`, `float` within epsilon) instead of brittle strings.
  - Enforces explicit `W`, `S`, `loss_param`, `placement`, and `output_copy_mode` filters.
  - Raises explicit `ValueError` (never `assert`) on missing required series, duplicate x-points,
    or non-positive/non-finite log-scale values.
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
ISA_ORDER = ["avx512_gfni", "avx512", "avx2_gfni", "avx2", "avx128", "ssse3", "scalar"]
ISA_STYLE = {
    "avx512_gfni": dict(label="AVX-512+GFNI", color="#004488", ls="-",  marker="o", lw=2.5, ms=6.2, zorder=7),
    "avx512":      dict(label="AVX-512",      color="#00A8E8", ls="-",  marker="^", lw=2.1, ms=5.8, zorder=6),
    "avx2_gfni":   dict(label="AVX2+GFNI",    color="#117733", ls="--", marker="s", lw=2.2, ms=5.6, zorder=5),
    "avx2":        dict(label="AVX2",         color="#E67E00", ls="--", marker="D", lw=2.1, ms=5.4, zorder=4),
    "avx128":      dict(label="AVX-128",      color="#AA3377", ls="-.", marker="p", lw=2.0, ms=6.0, zorder=3),
    "ssse3":       dict(label="SSSE3",        color="#CC3311", ls=":",  marker="X", lw=2.0, ms=5.8, zorder=2),
    "scalar":      dict(label="Scalar",       color="#444444", ls=":",  marker="v", lw=1.9, ms=5.4, zorder=1),
}

# Distinct high-contrast palette for streaming competitor codecs (ISA labels populated dynamically from CSVs)
CODEC_STYLE = {
    "serval_512": dict(base_label="Serval",                  label="Serval (AVX-512+GFNI)",    color="#004488", ls="-",  marker="o", lw=2.6, ms=6.4, zorder=8),
    "serval_256": dict(base_label="Serval",                  label="Serval (AVX2)",            color="#009988", ls="-",  marker="s", lw=2.2, ms=5.8, zorder=7),
    "siamese":    dict(base_label="Siamese",                 label="Siamese",                  color="#D62728", ls="--", marker="^", lw=2.1, ms=6.0, zorder=6),
    "ccat":       dict(base_label="CauchyCaterpillar",       label="CauchyCaterpillar",        color="#F37021", ls="-.", marker="D", lw=2.2, ms=8.0, zorder=9),
    "swif":       dict(base_label="SWiF-Codec RFC 8681",     label="SWiF-Codec RFC 8681",      color="#8E44AD", ls=":",  marker="X", lw=2.1, ms=6.0, zorder=4),
    "cauchy_ref": dict(base_label="Direct SIMD Cauchy O(W)", label="Direct SIMD Cauchy O(W)",  color="#555555", ls=":",  marker=".", lw=1.8, ms=6.5, zorder=2),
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
    if ck == "swif":
        return f"SWiF-Codec (RFC 8681, {isa_str})"
    return f"{st['base_label']} ({isa_str})"


# ============================================================================
# Strict Typed CSV Loading & Validation Helpers (B10 / P0-4 / P0-2 / P1-7)
# ============================================================================
def load_csv(path, required_cols=None, require_m2_c4_group=False):
    """Strict CSV loader rejecting strict-CSV syntax errors, embedded newlines, duplicate/blank headers,
    mismatched row widths, missing required columns, and partial Wave C-4 streaming column groups."""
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
                        f"{bname}: partial Wave C-4 streaming columns present ({c4_present}); "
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
# Chart 1: Unified Causal Sliding-Window Streaming (7 ISAs & vs Competitors)
# ============================================================================
def _parse_sched_meta(row, ctx=""):
    t_val = as_int(row, "threads", ctx)
    if t_val <= 0:
        raise ValueError(f"{ctx}: non-positive threads={t_val}")
    reg_val = as_str(row, "cache_regime", ctx)
    if not reg_val:
        raise ValueError(f"{ctx}: blank cache_regime")
    return t_val, reg_val


def _is_1t_warm(row, ctx=""):
    t_val, reg_val = _parse_sched_meta(row, ctx)
    return t_val == 1 and reg_val == "L1_L2_warm"


def plot_mode2_isa_and_competitors():
    v2_rows = load_csv(
        os.path.join(RESULTS_DIR, "serval_v2_benchmarks.csv"),
        required_cols=[
            "suite", "isa", "W", "S", "loss", "reorder", "cadence",
            "threads", "cache_regime", "dec_gbs", "combined_ns", "verified",
        ],
    )
    c_rows = load_csv(
        os.path.join(COMP_DIR, "mode2_streaming.csv"),
        required_cols=[
            "codec", "isa", "threads", "W", "S", "repair_rate_pct", "loss_pattern", "loss_param",
            "status", "num_source_pkts", "encode_gbps", "decode_gbps", "verified",
        ],
        require_m2_c4_group=True,
    )

    r4_enc_by_isa = {}
    r4_enc_win = defaultdict(list)
    m2_dec_isa = defaultdict(list)
    m2_dec_15 = defaultdict(list)
    codec_isas = defaultdict(set)

    for i, r in enumerate(v2_rows, 2):
        ctx = f"serval_v2_benchmarks.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        suite = as_str(r, "suite", ctx)
        if suite not in ("m2", "r4", "t32"):
            raise ValueError(f"{ctx}: unexpected retired/unknown suite={suite!r}")
        if not _is_1t_warm(r, ctx):
            continue
        isa = as_str(r, "isa", ctx).lower()
        W = as_int(r, "W", ctx)
        S = as_int(r, "S", ctx)
        if S != 1408:
            continue

        if suite == "r4":
            cad = as_int(r, "cadence", ctx)
            comb_ns = as_float(r, "combined_ns", ctx)
            if comb_ns <= 0.0:
                raise ValueError(f"{ctx}: non-positive combined_ns={comb_ns}")
            enc_gbps = float(S) / comb_ns
            if cad == 4:
                r4_enc_win[isa].append((W, enc_gbps))
                if W == 1024 and isa in ISA_STYLE:
                    if isa in r4_enc_by_isa:
                        raise ValueError(f"{ctx}: duplicate R4 W=1024 cad=4 row for {isa}")
                    r4_enc_by_isa[isa] = enc_gbps
                if isa == "avx512_gfni":
                    codec_isas["serval_512"].add(isa)
                elif isa == "avx2":
                    codec_isas["serval_256"].add(isa)
        elif suite == "m2":
            loss = as_int(r, "loss", ctx)
            reord = as_int(r, "reorder", ctx)
            dec_gbps = as_float(r, "dec_gbs", ctx)
            if dec_gbps <= 0.0:
                raise ValueError(f"{ctx}: non-positive dec_gbs={dec_gbps}")
            if loss == 5 and reord == 0 and isa in ISA_STYLE:
                m2_dec_isa[isa].append((W, dec_gbps))
            if loss == 15 and reord == 0:
                m2_dec_15[isa].append((W, dec_gbps))
                if isa == "avx512_gfni":
                    codec_isas["serval_512"].add(isa)

    missing_r4_isas = [isa for isa in ISA_ORDER if isa not in r4_enc_by_isa]
    if missing_r4_isas:
        raise ValueError(f"Chart 1 missing R4 W=1024 7-ISA encode rows: {missing_r4_isas}")
    missing_m2_isas = [isa for isa in ISA_ORDER if not m2_dec_isa.get(isa)]
    if missing_m2_isas:
        raise ValueError(f"Chart 1 missing M2-DEC 7-ISA decode rows: {missing_m2_isas}")

    comp_enc = defaultdict(list)
    comp_dec = defaultdict(list)
    comp_enc["serval_512"] = list(r4_enc_win["avx512_gfni"])
    comp_enc["serval_256"] = list(r4_enc_win["avx2"])
    comp_dec["serval_512"] = list(m2_dec_15["avx512_gfni"])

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
    xticks = [128, 256, 1024, 4096, 8192, 16384]

    # Top-left: R4 Encode Goodput across all 7 CPU ISAs (W=1024, 25% repair rate)
    ax_e_isa = axes[0, 0]
    x_isa = np.arange(len(ISA_ORDER), dtype=float)
    e_vals = [r4_enc_by_isa[isa] for isa in ISA_ORDER]
    e_colors = [ISA_STYLE[isa]["color"] for isa in ISA_ORDER]
    bars = ax_e_isa.bar(x_isa, e_vals, width=0.58, color=e_colors, edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
    for b, v in zip(bars, e_vals):
        ax_e_isa.text(
            b.get_x() + b.get_width() / 2.0, v * 1.07,
            f"{v:.2f}" if v >= 0.2 else f"{v:.3f}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#111111",
        )
    style_log_axes(ax_e_isa, xticks=None, yticks=[0.05, 0.1, 0.2, 0.5, 1, 2, 5], xlog=False, ylog=True)
    ax_e_isa.set_xticks(x_isa)
    ax_e_isa.set_xticklabels([V2_ISA_TICK[i] for i in ISA_ORDER], fontsize=8.4)
    ax_e_isa.set_title("Serval R4 Encode — All 7 CPU Backends (W = 1,024, 25% Repair)", pad=8)
    ax_e_isa.set_ylabel("Offered Media Throughput (GB/s)")
    ax_e_isa.set_ylim(min(0.04, min(e_vals) * 0.60), max(8.0, max(e_vals) * 1.75))

    # Bottom-left: M2-DEC Decode Goodput across all 7 CPU ISAs (W = 128..4096, 5% loss)
    ax_d_isa = axes[1, 0]
    d_handles, d_labels = [], []
    d_all_y = []
    for isa in ISA_ORDER:
        pts = validate_series(f"chart1:m2_isa:{isa}", m2_dec_isa[isa])
        d_all_y.extend(p[1] for p in pts)
        st = ISA_STYLE[isa]
        line, = ax_d_isa.plot(
            [p[0] for p in pts], [p[1] for p in pts],
            label=st["label"], color=st["color"], ls=st["ls"],
            marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
            markeredgecolor="#FFFFFF", markeredgewidth=0.6,
        )
        d_handles.append(line)
        d_labels.append(st["label"])
    style_log_axes(ax_d_isa, xticks=[128, 1024, 4096, 8192], yticks=[0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax_d_isa.set_title("Serval M2-DEC Decode — All 7 CPU Backends (5% Loss, In-Order)", pad=8)
    ax_d_isa.set_xlabel("Sliding Window Width W (log scale)")
    ax_d_isa.set_ylabel("Decode Goodput (GB/s)")
    ax_d_isa.set_xlim(96, 11000)
    ax_d_isa.set_ylim(min(0.04, min(d_all_y) * 0.62), max(14.0, max(d_all_y) * 1.45))
    ax_d_isa.legend(d_handles, d_labels, loc="lower left", ncol=2, fontsize=8.0, frameon=True)

    # Right column: vs External Competitors
    comp_order_enc = ["serval_512", "serval_256", "siamese", "ccat", "swif"]
    comp_order_dec = ["serval_512", "siamese", "ccat", "swif"]
    for row_idx, (ax, dct, order, metric) in enumerate([
        (axes[0, 1], comp_enc, comp_order_enc, "Serval R4 Encode vs. Competitors (25% Repair, S = 1,408 B)"),
        (axes[1, 1], comp_dec, comp_order_dec, "Serval M2-DEC Decode vs. Competitors (15% Loss, S = 1,408 B)"),
    ]):
        missing_comp = [ck for ck in order if not dct.get(ck)]
        if missing_comp:
            raise ValueError(f"Chart 1 right panel {row_idx} missing required series: {missing_comp}")
        c_handles, c_labels = [], []
        all_xs, all_ys = [], []
        for ck in order:
            pts = validate_series(f"chart1:comp:{row_idx}:{ck}", dct[ck])
            all_xs.extend(p[0] for p in pts)
            all_ys.extend(p[1] for p in pts)
            st = CODEC_STYLE[ck]
            lbl = resolve_codec_label(ck, codec_isas, ctx=f"chart1:comp:{row_idx}")
            if ck == "ccat":
                line, = ax.plot(
                    [p[0] for p in pts], [p[1] for p in pts],
                    label=lbl, color=st["color"], ls=st["ls"],
                    marker=st["marker"], lw=st["lw"], ms=9.0, zorder=st["zorder"],
                    markerfacecolor="none", markeredgecolor=st["color"], markeredgewidth=2.0,
                )
            else:
                line, = ax.plot(
                    [p[0] for p in pts], [p[1] for p in pts],
                    label=lbl, color=st["color"], ls=st["ls"],
                    marker=st["marker"], lw=st["lw"], ms=st["ms"], zorder=st["zorder"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.6,
                )
            c_handles.append(line)
            c_labels.append(lbl)
        ax.set_title(metric, pad=8)
        ax.set_xlabel("Sliding Window Width W (log scale)")
        ax.set_ylabel("Effective Payload Throughput (GB/s)")
        ymin = min(0.0008, min(all_ys) * 0.65)
        ymax = max(20.0, max(all_ys) * 1.45)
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
        ax.legend(c_handles, c_labels, loc="lower left", ncol=2, fontsize=8.0, frameon=True)

    fig.suptitle(
        "Serval Causal Sliding-Window Streaming (S = 1,408 B, 1 Core): Multi-ISA Portability & External Competitors",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    if swif_16k_probe is not None:
        swif_note = f"SWiF W=16K = {swif_16k_probe[0]}-src enc-only probe ({swif_16k_probe[1]:.4f} GB/s, decode skipped, ver=0)."
    else:
        swif_note = "SWiF W=16K: decode skipped (not plotted)."
    fig.text(
        0.5, 0.006,
        f"Notes: Serval R4 encode goodput = S / combined_ns at 25% repair cadence (c = 4). {swif_note}\n"
        f"Only verified (verified=1) rows are plotted across results/serval_v2_benchmarks.csv and results/competitors/mode2_streaming.csv.",
        ha="center", fontsize=7.8, color="#555555", style="italic",
    )
    fig.tight_layout(rect=[0, 0.040, 1, 0.96])
    save_fig(fig, "mode2_isa_and_competitors.png")


# ============================================================================
# Colorblind-Safe Okabe-Ito Palette & Helpers for Low-Latency Streaming Charts
# ============================================================================
OKABE_ITO = {
    "blue":    "#0072B2",
    "green":   "#009E73",
    "verm":    "#D55E00",
    "orange":  "#E69F00",
    "purple":  "#CC79A7",
    "sky":     "#56B4E9",
    "navy":    "#004488",
    "charcoal": "#333333",
}

V2_ISA_ORDER = ["avx512_gfni", "avx512", "avx2_gfni", "avx2", "avx128", "ssse3", "scalar"]
V2_ISA_TICK = {
    "avx512_gfni": "AVX-512\n+GFNI",
    "avx512":      "AVX-512",
    "avx2_gfni":   "AVX2\n+GFNI",
    "avx2":        "AVX2",
    "avx128":      "AVX-128",
    "ssse3":       "SSSE3",
    "scalar":      "Scalar",
}


def _put_unique(store, key, val, ctx):
    if key in store:
        raise ValueError(f"{ctx}: duplicate verified row for key {key!r}")
    store[key] = val


def _style_linear_axes(ax, y_grid=True):
    if y_grid:
        ax.grid(True, axis="y", which="major", color="#D0D4DC", linestyle="-", linewidth=0.75, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _fmt_us(y, _pos=None):
    if y <= 0:
        return ""
    if y < 1.0:
        return f"{y:g}"
    return f"{y:g}"


def _fmt_ns(y, _pos=None):
    if y <= 0:
        return ""
    if y >= 1000.0:
        v = y / 1000.0
        return f"{v:g} us"
    return f"{y:g} ns"


# Chart 2: Low-Latency Causal Streaming (M2-DEC, R4 vs Siamese, Tiny 67-Byte Framing)
# ============================================================================
def plot_v2_streaming_m2_r4_tiny():
    v2_path = os.path.join(RESULTS_DIR, "serval_v2_benchmarks.csv")
    siam_path = os.path.join(COMP_DIR, "siamese_progressive_fresh.csv")

    v2_rows = load_csv(
        v2_path,
        required_cols=[
            "suite", "isa", "W", "S", "loss", "reorder", "cadence", "burst",
            "threads", "cache_regime", "dec_gbs", "combined_ns", "emit_p50_ns", "emit_p99_ns",
            "dec_rep_p50_ns", "enc_ws", "dec_ws", "verified",
        ],
    )
    siam_rows = load_csv(
        siam_path,
        required_cols=[
            "codec", "variant", "isa", "W", "S", "repair_rate_pct", "status",
            "emit_rep_p50_us", "emit_rep_p99_us", "output_copy_mode", "verified", "notes",
        ],
    )

    m2_map = {}
    r4_map = {}
    tiny_map = {}
    seen_all = set()

    for i, r in enumerate(v2_rows, 2):
        ctx = f"serval_v2_benchmarks.csv:{i}"
        if not is_verified_ok(r, ctx):
            continue
        suite = as_str(r, "suite", ctx)
        if suite not in ("m2", "r4", "t32"):
            raise ValueError(f"{ctx}: unexpected retired/unknown suite={suite!r}")
        isa = as_str(r, "isa", ctx).lower()
        W = as_int(r, "W", ctx)
        S = as_int(r, "S", ctx)
        t_val, reg_val = _parse_sched_meta(r, ctx)
        is_1t_w = (t_val == 1 and reg_val == "L1_L2_warm")

        if suite == "m2":
            loss = as_int(r, "loss", ctx)
            reord = as_int(r, "reorder", ctx)
            dec = as_float(r, "dec_gbs", ctx)
            dec_ws = as_int(r, "dec_ws", ctx)
            if dec <= 0.0:
                raise ValueError(f"{ctx}: non-positive m2 dec_gbs={dec}")
            full_k = ("m2", isa, W, S, loss, reord, t_val, reg_val)
            if full_k in seen_all:
                raise ValueError(f"{ctx}: duplicate verified row {full_k!r}")
            seen_all.add(full_k)
            if is_1t_w:
                _put_unique(m2_map, (isa, W, S, loss, reord), dict(dec=dec, dec_ws=dec_ws), ctx)
        elif suite == "r4":
            cad = as_int(r, "cadence", ctx)
            e50 = as_float(r, "emit_p50_ns", ctx)
            e99 = as_float(r, "emit_p99_ns", ctx)
            comb = as_float(r, "combined_ns", ctx)
            enc_ws = as_int(r, "enc_ws", ctx)
            if e50 <= 0.0 or e99 < e50 or comb <= 0.0:
                raise ValueError(f"{ctx}: invalid r4 latencies ({e50}, {e99}, {comb})")
            full_k = ("r4", isa, W, S, cad, t_val, reg_val)
            if full_k in seen_all:
                raise ValueError(f"{ctx}: duplicate verified row {full_k!r}")
            seen_all.add(full_k)
            if is_1t_w:
                _put_unique(
                    r4_map, (isa, W, S, cad),
                    dict(p50_ns=e50, p99_ns=e99, combined_ns=comb, enc_ws=enc_ws),
                    ctx,
                )
        elif suite == "t32":
            burst = as_int(r, "burst", ctx)
            e50 = as_float(r, "emit_p50_ns", ctx)
            d50 = as_float(r, "dec_rep_p50_ns", ctx)
            enc_ws = as_int(r, "enc_ws", ctx)
            dec_ws = as_int(r, "dec_ws", ctx)
            if e50 <= 0.0 or d50 <= 0.0:
                raise ValueError(f"{ctx}: non-positive t32 latencies ({e50}, {d50})")
            full_k = ("t32", isa, W, S, burst, t_val, reg_val)
            if full_k in seen_all:
                raise ValueError(f"{ctx}: duplicate verified row {full_k!r}")
            seen_all.add(full_k)
            if is_1t_w:
                _put_unique(
                    tiny_map, ("t32", isa, W, S, burst),
                    dict(emit_ns=e50, dec_ns=d50, enc_ws=enc_ws, dec_ws=dec_ws),
                    ctx,
                )

    siam_map = {}
    siam_isas = set()
    siam_max_w_limit = None
    siam_unsupported_ws = set()
    for i, r in enumerate(siam_rows, 2):
        ctx = f"siamese_progressive_fresh.csv:{i}"
        if as_str(r, "codec", ctx) != "siamese" or as_int(r, "S", ctx) != 1408:
            continue
        if not is_compact_staged(r, ctx):
            continue
        status = as_str(r, "status", ctx)
        W = as_int(r, "W", ctx)
        if status == "unsupported_W":
            siam_unsupported_ws.add(W)
            notes = as_str(r, "notes", ctx)
            m_lim = re.search(r"SIAMESE_MAX_PACKETS=(\d+)", notes)
            if m_lim:
                siam_max_w_limit = int(m_lim.group(1))
            continue
        if not is_verified_ok(r, ctx):
            continue
        rate = int(round(as_float(r, "repair_rate_pct", ctx)))
        if rate not in (10, 25):
            continue
        isa = as_str(r, "isa", ctx).lower()
        p50_us = as_float(r, "emit_rep_p50_us", ctx)
        p99_us = as_float(r, "emit_rep_p99_us", ctx)
        if p50_us <= 0.0 or p99_us < p50_us:
            raise ValueError(f"{ctx}: invalid Siamese emit_rep ({p50_us}, {p99_us})")
        siam_isas.add(isa)
        _put_unique(siam_map, (rate, W), dict(p50_us=p50_us, p99_us=p99_us), ctx)

    if len(siam_isas) != 1:
        raise ValueError(f"siamese_progressive_fresh.csv: expected 1 ISA, got {sorted(siam_isas)}")
    siam_isa_lbl = format_isa_label(next(iter(siam_isas)))

    fig, axes = plt.subplots(3, 2, figsize=(15.2, 13.0))
    ax_m2_loss, ax_m2_isa = axes[0, 0], axes[0, 1]
    ax_r4_win, ax_r4_isa = axes[1, 0], axes[1, 1]
    ax_t32, ax_t64 = axes[2, 0], axes[2, 1]

    # ---- Panel A: M2-DEC Decode Goodput vs Loss (5..25%) & Reorder (0 vs 16) ----
    losses = [5, 10, 15, 25]
    m2_curves = [
        (128,  0,  "W = 128, In-Order (R = 0)",   OKABE_ITO["blue"],   "-",  "o"),
        (1024, 0,  "W = 1,024, In-Order (R = 0)", OKABE_ITO["green"],  "-",  "s"),
        (128,  16, "W = 128, Reorder 16 (R = 16)", OKABE_ITO["verm"],  "--", "^"),
        (1024, 16, "W = 1,024, Reorder 16 (R = 16)", OKABE_ITO["purple"], "-.", "D"),
    ]
    m2_peak = 0.0
    for w_val, r_val, clbl, ccol, cls, cmk in m2_curves:
        pts = []
        for l_val in losses:
            key = ("avx512_gfni", w_val, 1408, l_val, r_val)
            if key not in m2_map:
                raise ValueError(f"Missing M2-DEC row: {key}")
            pts.append((l_val, m2_map[key]["dec"]))
        ordered = validate_series(f"M2-DEC W={w_val} R={r_val}", pts, require_positive=True)
        xs = [p[0] for p in ordered]
        ys = [p[1] for p in ordered]
        m2_peak = max(m2_peak, max(ys))
        ax_m2_loss.plot(
            xs, ys, label=clbl, color=ccol, linestyle=cls, marker=cmk,
            linewidth=2.3, markersize=6.2, zorder=4,
        )
        for xv, yv in zip(xs, ys):
            if r_val == 0:
                ax_m2_loss.text(
                    xv, yv + 0.16, f"{yv:.2f}",
                    ha="center", va="bottom",
                    fontsize=7.3, color=ccol, fontweight="bold",
                )
            elif xv in (5, 25):
                if w_val == 128:
                    # Place cleanly above-left of the orange R=16 marker, clear of both green R=0 and purple R=16
                    dx = -0.35 if xv == 25 else 0.0
                    dy = 0.14 if xv == 25 else 0.16
                    va_mode = "bottom"
                else:
                    dx = 0.0
                    dy = -0.24
                    va_mode = "top"
                ax_m2_loss.text(
                    xv + dx, yv + dy, f"{yv:.2f}",
                    ha="center", va=va_mode,
                    fontsize=7.3, color=ccol, fontweight="bold",
                )

    ws128_mib = m2_map[("avx512_gfni", 128, 1408, 5, 0)]["dec_ws"] / (1024.0 * 1024.0)
    ws1024_mib = m2_map[("avx512_gfni", 1024, 1408, 5, 0)]["dec_ws"] / (1024.0 * 1024.0)
    _style_linear_axes(ax_m2_loss)
    ax_m2_loss.grid(True, axis="x", color="#E4E7EE", linestyle=":", linewidth=0.6)
    ax_m2_loss.set_title("A. M2-DEC Decode Goodput vs Loss & Packet Reordering (AVX-512+GFNI, 1,408 B)", pad=8, fontsize=10.5)
    ax_m2_loss.set_xticks(losses)
    ax_m2_loss.set_xticklabels([f"{l}%" for l in losses])
    ax_m2_loss.set_xlabel("Uniform Packet Loss Rate")
    ax_m2_loss.set_ylabel("Decode Goodput (GB/s)")
    ax_m2_loss.set_xlim(3.5, 26.5)
    ax_m2_loss.set_ylim(0.0, m2_peak * 1.24)
    ax_m2_loss.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax_m2_loss.text(
        0.025, 0.05,
        f"Fixed Decoder Workspace: {ws128_mib:.2f} MiB (W=128) | {ws1024_mib:.2f} MiB (W=1,024)",
        transform=ax_m2_loss.transAxes, ha="left", va="bottom", fontsize=7.9, color="#222222",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F9FC", edgecolor="#B8C2D1", alpha=0.95),
    )

    # ---- Panel B: M2-DEC 7-Backend Portability (AVX-512+GFNI -> Scalar) ----
    m2_isa_series = [
        (128,  5,  0,  "W=128, L5%, R=0",   OKABE_ITO["blue"]),
        (1024, 5,  0,  "W=1,024, L5%, R=0", OKABE_ITO["green"]),
        (1024, 10, 16, "W=1,024, L10%, R=16", OKABE_ITO["verm"]),
    ]
    x_isa = np.arange(len(V2_ISA_ORDER), dtype=float)
    w_m2 = 0.25
    m2_isa_max, m2_isa_min = 0.0, 1e9
    for j, (w_v, l_v, r_v, slbl, scol) in enumerate(m2_isa_series):
        vals = []
        for isa in V2_ISA_ORDER:
            key = (isa, w_v, 1408, l_v, r_v)
            if key not in m2_map:
                raise ValueError(f"Missing M2-DEC 7-ISA row: {key}")
            v = m2_map[key]["dec"]
            vals.append(v)
            m2_isa_max = max(m2_isa_max, v)
            m2_isa_min = min(m2_isa_min, v)
        offs = (j - 1.0) * (w_m2 * 1.05)
        bars = ax_m2_isa.bar(
            x_isa + offs, vals, width=w_m2, color=scol,
            edgecolor="#FFFFFF", linewidth=0.5, label=slbl, zorder=3,
        )
        for b, v in zip(bars, vals):
            fmt_s = f"{v:.2f}" if v >= 0.2 else f"{v:.3f}"
            ax_m2_isa.text(
                b.get_x() + b.get_width() / 2.0, v * 1.07, fmt_s,
                ha="center", va="bottom", fontsize=6.4, rotation=90, color="#222222",
            )

    style_log_axes(
        ax_m2_isa, xticks=None, yticks=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
        xlog=False, ylog=True,
    )
    ax_m2_isa.set_title("B. M2-DEC 7-Backend Portability Across x86-64 & Scalar (1,408 B, 1T)", pad=8, fontsize=10.5)
    ax_m2_isa.set_xticks(x_isa)
    ax_m2_isa.set_xticklabels([V2_ISA_TICK[i] for i in V2_ISA_ORDER], fontsize=8.4)
    ax_m2_isa.set_ylabel("Decode Goodput (GB/s, log scale)")
    ax_m2_isa.set_ylim(min(0.045, m2_isa_min * 0.58), max(18.0, m2_isa_max * 2.6))
    ax_m2_isa.legend(loc="upper right", fontsize=8.3, frameon=True)

    # ---- Panel C: R4 Repair Emit Latency (p50 & p99 band) vs Fresh Siamese (W=128..16,384) ----
    r4_ws = [128, 1024, 4096, 8192, 16384]
    siam_ws = [128, 256, 1024, 4096]
    r4_win_specs = [
        ("r4",   4,  "Serval R4 (25% / cad=4, AVX-512+GFNI)",  OKABE_ITO["blue"],   "-",  "o"),
        ("r4",   10, "Serval R4 (10% / cad=10, AVX-512+GFNI)", OKABE_ITO["green"],  "-",  "s"),
        ("siam", 25, f"Siamese (25% rate, {siam_isa_lbl})",       OKABE_ITO["verm"],   "--", "^"),
        ("siam", 10, f"Siamese (10% rate, {siam_isa_lbl})",       OKABE_ITO["orange"], "-.", "v"),
    ]
    for kind, param, slbl, scol, sls, smk in r4_win_specs:
        if kind == "r4":
            pts50 = []
            pts99 = []
            for w_v in r4_ws:
                key = ("avx512_gfni", w_v, 1408, param)
                if key not in r4_map:
                    raise ValueError(f"Missing R4 row: {key}")
                pts50.append((w_v, r4_map[key]["p50_ns"] / 1000.0))
                pts99.append((w_v, r4_map[key]["p99_ns"] / 1000.0))
        else:
            pts50 = []
            pts99 = []
            for w_v in siam_ws:
                key = (param, w_v)
                if key not in siam_map:
                    raise ValueError(f"Missing Siamese fresh row: {key}")
                pts50.append((w_v, siam_map[key]["p50_us"]))
                pts99.append((w_v, siam_map[key]["p99_us"]))

        ord50 = validate_series(f"{slbl} p50", pts50, require_positive=True)
        ord99 = validate_series(f"{slbl} p99", pts99, require_positive=True)
        xs = [p[0] for p in ord50]
        y50 = [p[1] for p in ord50]
        y99 = [p[1] for p in ord99]
        ax_r4_win.plot(
            xs, y50, label=f"{slbl} p50 (shaded: p99)", color=scol,
            linestyle=sls, marker=smk, linewidth=2.3, markersize=6.0, zorder=5,
        )
        ax_r4_win.plot(xs, y99, color=scol, linestyle=":", linewidth=1.1, alpha=0.85, zorder=4)
        ax_r4_win.fill_between(xs, y50, y99, color=scol, alpha=0.13, zorder=2)

    if siam_unsupported_ws:
        lim_x = float(siam_max_w_limit) if siam_max_w_limit else float(min(siam_unsupported_ws))
        ax_r4_win.axvline(lim_x, color=OKABE_ITO["verm"], linestyle=":", linewidth=1.4, zorder=3)
        ax_r4_win.text(
            lim_x * 0.93, 26.0,
            f"Siamese cap\n(W ≤ {int(lim_x):,})",
            ha="right", va="top", fontsize=7.7, color=OKABE_ITO["verm"], fontweight="bold",
        )

    r4_1k_ns = r4_map[("avx512_gfni", 1024, 1408, 4)]["p50_ns"]
    siam_1k_ns = siam_map[(25, 1024)]["p50_us"] * 1000.0
    r4_4k_us = r4_map[("avx512_gfni", 4096, 1408, 4)]["p50_ns"] / 1000.0
    siam_4k_us = siam_map[(25, 4096)]["p50_us"]
    r4_4k_p99_us = r4_map[("avx512_gfni", 4096, 1408, 10)]["p99_ns"] / 1000.0
    siam_4k_p99_us = siam_map[(10, 4096)]["p99_us"]

    style_log_axes(
        ax_r4_win,
        xticks=[128, 256, 1024, 4096, 8192, 16384],
        yticks=[0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
        xfmt=fmt_count, yfmt=_fmt_us, xlog=True, ylog=True,
    )
    ax_r4_win.set_title("C. R4 Repair Emit Latency (p50 & p99 Band) vs Fresh Siamese (1,408 B, 1T)", pad=8, fontsize=10.5)
    ax_r4_win.set_xlabel("Sliding Window W (packets)")
    ax_r4_win.set_ylabel("Per-Repair Emit Latency (us, log)")
    ax_r4_win.set_xlim(100, 21000)
    ax_r4_win.set_ylim(0.24, 95.0)
    ax_r4_win.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax_r4_win.text(
        0.98, 0.05,
        f"W=1K (25%): {r4_1k_ns:.0f} ns vs {siam_1k_ns:,.0f} ns ({siam_1k_ns / r4_1k_ns:.2f}x faster)\n"
        f"W=4K (25%): {r4_4k_us:.2f} us vs {siam_4k_us:.2f} us ({siam_4k_us / r4_4k_us:.1f}x faster)\n"
        f"W=4K (10% p99): {r4_4k_p99_us:.2f} us vs {siam_4k_p99_us:.1f} us ({siam_4k_p99_us / r4_4k_p99_us:.1f}x tighter)",
        transform=ax_r4_win.transAxes, ha="right", va="bottom", fontsize=7.7, color="#111111",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F7F9FC", edgecolor="#B8C2D1", alpha=0.96),
    )

    # ---- Panel D: R4 7-Backend Portability (W=1,024, S=1,408 B, cadence=4) ----
    r4_isa_specs = [
        ("combined_ns", "Amortized Combined / Pkt (ns)", OKABE_ITO["green"]),
        ("p50_ns",      "Repair Emit p50 (ns)",          OKABE_ITO["blue"]),
        ("p99_ns",      "Repair Emit p99 (ns)",          OKABE_ITO["purple"]),
    ]
    w_r4 = 0.25
    r4_isa_max, r4_isa_min = 0.0, 1e9
    for j, (mkey, slbl, scol) in enumerate(r4_isa_specs):
        vals = []
        for isa in V2_ISA_ORDER:
            key = (isa, 1024, 1408, 4)
            if key not in r4_map:
                raise ValueError(f"Missing R4 7-ISA row: {key}")
            v = r4_map[key][mkey]
            vals.append(v)
            r4_isa_max = max(r4_isa_max, v)
            r4_isa_min = min(r4_isa_min, v)
        offs = (j - 1.0) * (w_r4 * 1.05)
        bars = ax_r4_isa.bar(
            x_isa + offs, vals, width=w_r4, color=scol,
            edgecolor="#FFFFFF", linewidth=0.5, label=slbl, zorder=3,
        )
        if mkey == "p50_ns":
            for b, v in zip(bars, vals):
                lbl_v = f"{v / 1000.0:.1f}us" if v >= 10000.0 else f"{v:.0f}"
                ax_r4_isa.text(
                    b.get_x() + b.get_width() / 2.0, v * 1.10, lbl_v,
                    ha="center", va="bottom", fontsize=6.6, rotation=90,
                    color="#111111", fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
                )

    ax_r4_isa.axhline(
        siam_1k_ns, color=OKABE_ITO["verm"], linestyle="--", linewidth=1.35, zorder=4,
        label=f"Siamese W=1K 25% Emit p50 ({siam_isa_lbl}: {siam_1k_ns:.0f} ns)",
    )
    style_log_axes(
        ax_r4_isa, xticks=None,
        yticks=[200, 500, 1000, 2000, 5000, 10000, 30000],
        yfmt=_fmt_ns, xlog=False, ylog=True,
    )
    ax_r4_isa.set_title("D. R4 7-Backend Emit Latency Across x86-64 & Scalar (W = 1,024, 25% Rate, 1T)", pad=8, fontsize=10.5)
    ax_r4_isa.set_xticks(x_isa)
    ax_r4_isa.set_xticklabels([V2_ISA_TICK[i] for i in V2_ISA_ORDER], fontsize=8.4)
    ax_r4_isa.set_ylabel("Latency (log scale, lower is better)")
    ax_r4_isa.set_ylim(min(170.0, r4_isa_min * 0.65), max(85000.0, r4_isa_max * 2.6))
    ax_r4_isa.legend(loc="upper left", fontsize=7.8, frameon=True)

    # ---- Panel E: Tiny 67-Byte Framing (burst 1..3, W=64, S=64 B) ----
    tiny_isas = [
        ("avx512_gfni", "AVX-512+GFNI", OKABE_ITO["blue"],   OKABE_ITO["sky"]),
        ("avx2_gfni",   "AVX2+GFNI",    OKABE_ITO["green"],  OKABE_ITO["orange"]),
        ("scalar",      "Scalar",       OKABE_ITO["charcoal"], OKABE_ITO["purple"]),
    ]
    bursts = [1, 2, 3]
    xb = np.arange(len(bursts), dtype=float)
    wb = 0.125
    tmax, tmin = 0.0, 1e9
    ref_rec = None
    for idx_i, (isa_k, isa_lbl, col_emit, col_dec) in enumerate(tiny_isas):
        emits, decs = [], []
        for b_v in bursts:
            key = ("t32", isa_k, 64, 64, b_v)
            if key not in tiny_map:
                raise ValueError(f"Missing t32 row: {key}")
            rec = tiny_map[key]
            ref_rec = rec
            emits.append(rec["emit_ns"])
            decs.append(rec["dec_ns"])
            tmax = max(tmax, rec["emit_ns"], rec["dec_ns"])
            tmin = min(tmin, rec["emit_ns"], rec["dec_ns"])
        slot_emit = (2 * idx_i - 2.5) * (wb * 1.06)
        slot_dec = (2 * idx_i - 1.5) * (wb * 1.06)
        b_em = ax_t32.bar(
            xb + slot_emit, emits, width=wb, color=col_emit,
            edgecolor="#FFFFFF", linewidth=0.5, label=f"{isa_lbl} Emit p50", zorder=3,
        )
        b_dc = ax_t32.bar(
            xb + slot_dec, decs, width=wb, color=col_dec,
            edgecolor="#FFFFFF", linewidth=0.5, label=f"{isa_lbl} Per-Repair Decode p50", zorder=3,
        )
        for b, v in list(zip(b_em, emits)) + list(zip(b_dc, decs)):
            ax_t32.text(
                b.get_x() + b.get_width() / 2.0, v * 1.07, f"{v:.0f}",
                ha="center", va="bottom", fontsize=6.4, rotation=90, color="#222222",
            )

    tot_kib = (ref_rec["enc_ws"] + ref_rec["dec_ws"]) / 1024.0
    style_log_axes(
        ax_t32, xticks=None, yticks=[100, 200, 500, 1000, 2000, 5000],
        yfmt=_fmt_ns, xlog=False, ylog=True,
    )
    ax_t32.set_title("E. Tiny 67-Byte Emit & Per-Repair Decode p50 (W = 64, S = 64 B, Burst = 1..3)", pad=8, fontsize=10.3)
    ax_t32.set_xticks(xb)
    ax_t32.set_xticklabels([f"Burst = {b}" for b in bursts], fontsize=9.0)
    ax_t32.set_ylabel("p50 Latency (log scale)")
    ax_t32.set_ylim(min(75.0, tmin * 0.68), max(21000.0, tmax * 6.2))
    ax_t32.legend(loc="upper left", ncol=2, fontsize=7.2, frameon=True)
    ax_t32.text(
        0.985, 0.965,
        f"Total Enc + Dec RAM:\n{tot_kib:.1f} KiB ({ref_rec['enc_ws'] / 1024.0:.1f} + {ref_rec['dec_ws'] / 1024.0:.1f} KiB)",
        transform=ax_t32.transAxes, ha="right", va="top", fontsize=7.6, color="#111111",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F9FC", edgecolor="#B8C2D1", alpha=0.96),
    )

    # ---- Panel F: Tiny 67-Byte All-6-ISA Portability (W=64, S=64 B, Burst=3) ----
    t32_all_isas = ["avx512_gfni", "avx512", "avx2_gfni", "avx2", "ssse3", "scalar"]
    xf = np.arange(len(t32_all_isas), dtype=float)
    wf = 0.34
    em_all, dc_all = [], []
    for isa_k in t32_all_isas:
        key = ("t32", isa_k, 64, 64, 3)
        if key not in tiny_map:
            raise ValueError(f"Missing t32 6-ISA burst=3 row: {key}")
        em_all.append(tiny_map[key]["emit_ns"])
        dc_all.append(tiny_map[key]["dec_ns"])
    b_fe = ax_t64.bar(
        xf - wf * 0.53, em_all, width=wf, color=OKABE_ITO["blue"],
        edgecolor="#FFFFFF", linewidth=0.5, label="Repair Emit p50 (ns)", zorder=3,
    )
    b_fd = ax_t64.bar(
        xf + wf * 0.53, dc_all, width=wf, color=OKABE_ITO["green"],
        edgecolor="#FFFFFF", linewidth=0.5, label="Per-Repair Decode p50 (ns)", zorder=3,
    )
    for b, v in list(zip(b_fe, em_all)) + list(zip(b_fd, dc_all)):
        ax_t64.text(
            b.get_x() + b.get_width() / 2.0, v * 1.08, f"{v:.0f}",
            ha="center", va="bottom", fontsize=6.8, rotation=90, color="#111111", fontweight="bold",
        )
    fmax = max(max(em_all), max(dc_all))
    fmin = min(min(em_all), min(dc_all))
    style_log_axes(
        ax_t64, xticks=None, yticks=[100, 200, 500, 1000, 2000, 5000],
        yfmt=_fmt_ns, xlog=False, ylog=True,
    )
    ax_t64.set_title("F. Tiny 67-Byte 6-ISA Emit & Per-Repair Decode p50 (W = 64, S = 64 B, Burst = 3)", pad=8, fontsize=10.3)
    ax_t64.set_xticks(xf)
    ax_t64.set_xticklabels([V2_ISA_TICK[i] for i in t32_all_isas], fontsize=8.4)
    ax_t64.set_ylabel("p50 Latency (log scale)")
    ax_t64.set_ylim(min(75.0, fmin * 0.68), max(16000.0, fmax * 4.5))
    ax_t64.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Serval Low-Latency Causal Streaming: M2-DEC, R4 vs Fresh Siamese, and Tiny 67-Byte Variable-Length Framing",
        fontsize=13.5, fontweight="bold", y=0.993,
    )
    fig.tight_layout(rect=[0, 0.0, 1, 0.978])
    save_fig(fig, "v2_streaming_m2_r4_tiny.png")


def main():
    global RESULTS_DIR, COMP_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Generate 2 verified streaming benchmark charts for Serval.")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory with serval_*.csv")
    parser.add_argument("--comp-dir", default=None, help="Directory with competitor CSVs (default: <results-dir>/competitors)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for PNG charts")
    args = parser.parse_args()

    RESULTS_DIR = args.results_dir
    COMP_DIR = args.comp_dir if args.comp_dir else os.path.join(RESULTS_DIR, "competitors")
    OUT_DIR = args.out_dir

    configure_rc()
    plot_mode2_isa_and_competitors()
    plot_v2_streaming_m2_r4_tiny()
    print("[plot_benchmarks] All 2 streaming publication charts generated successfully.")


if __name__ == "__main__":
    main()
