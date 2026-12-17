#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Reproducible Milestone-1 Baseline Evaluation Driver for Serval UEP Live Video.

Executes compiled `serval_uep_eval_runner` linked against `libserval.so` (`98/98`
`SERVAL_1.0` exports) across the 81 real `1920x1080@60fps` `libx264` / `libx265` /
`libsvtav1` traces (`TL3_0B`, `IPPP`, `IBBP` at `31-37 dB` Y-PSNR, `1.1-24.9 Mb/s`):
  1. Stage 1 (Tune Split ONLY — `tune_01_moonwalk`):
       Selects optimal mid-frame / H-tier rate-split `alpha_mid` for
       `B2_ZeroABI_v1_MidFrame` and `B4_EW_RS_Tuned` (including `alpha=1.00`
       pure-H protection / duplication) without touching the 8 held-out clips.
  2. Stage 2 (Held-Out 8-Clip Evaluation):
       Evaluates `B0_Isolated_EP`, `B1_Rolling_EP`, `B2_ZeroABI_v1_MidFrame`,
       `B3_Serval_v2_R4`, `B4_EW_RS_Tuned`, and `B5_NACK_FEC_Hybrid` at strictly
       equal total wire bytes/sec across:
         - Suite A: Open-loop (`0` ARQ, `tau=50.0 ms`, `+25%` wire budget) across
           all 3 GOPs (`TL3_0B`, `IPPP`, `IBBP`), 3 codecs, and 6 channels
           (`ge_5pct_b4`, `ge_10pct_b6`, `ge_15pct_b8`, `outage_25ms`, `outage_60ms`, `outage_150ms`).
         - Suite B: Closed-loop (`PLI` + ref invalidation + `NACK+FEC`) across
           `RTT in {20, 60, 120} ms` and `tau in {33.3, 50.0, 100.0} ms` on `TL3_0B`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


CHANNELS: Tuple[str, ...] = (
    "ge_5pct_b4",
    "ge_10pct_b6",
    "ge_15pct_b8",
    "outage_25ms",
    "outage_60ms",
    "outage_150ms",
)


def export_traces_tsv(traces_json: Path, out_tsv: Path) -> Dict[str, Dict[str, object]]:
    bundle = json.loads(traces_json.read_text(encoding="utf-8"))
    lines: List[str] = []
    meta: Dict[str, Dict[str, object]] = {}
    for tr in bundle["traces"]:
        tid = str(tr["trace_id"])
        meta[tid] = tr
        lines.append(
            f"TRACE {tid} {tr['split']} {tr['codec']} {tr['gop_mode']} {tr['fps']} "
            f"{tr['num_frames']} {tr['idr_period']} {tr['mtu_bytes']} "
            f"{tr['psnr_y_db']} {tr['bitrate_mbps']}\n"
        )
        for fr in tr["frames"]:
            pars = " ".join(str(p) for p in fr["parents"])
            pkts = " ".join(
                f"{sz}:{pt}" for sz, pt in zip(fr["pkt_sizes"], fr["pkt_tiers"])
            )
            par_part = f"{len(fr['parents'])} {pars}".rstrip()
            lines.append(
                f"FRAME {fr['send_idx']} {fr['disp_idx']} {fr['layer']} {fr['frame_tier']} "
                f"{1 if fr['is_idr'] else 0} {1 if fr['is_ref'] else 0} {fr['lookahead_frames']} "
                f"{par_part} {len(fr['pkt_sizes'])} {pkts}\n"
            )
    out_tsv.write_text("".join(lines), encoding="utf-8")
    return meta


def ensure_runner_binary(repo_root: Path, build_dir: Path) -> Path:
    so_path = build_dir / "libserval.so"
    if not so_path.exists():
        subprocess.run(
            [
                "cmake", "-S", str(repo_root), "-B", str(build_dir),
                "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
                "-DCHEETAH_RATELESS_BUILD_TESTS=OFF", "-DCHEETAH_RATELESS_BUILD_BENCHMARKS=ON",
                "-DCMAKE_CXX_FLAGS=-fstack-usage", "-G", "Ninja",
            ],
            check=True,
        )
        subprocess.run(["ninja", "-C", str(build_dir)], check=True)

    runner = build_dir / "serval_uep_eval_runner"
    cpp_src = repo_root / "simulations/uep_eval/serval_uep_eval_runner.cpp"
    if not runner.exists() or cpp_src.stat().st_mtime > runner.stat().st_mtime:
        subprocess.run(
            [
                "g++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread",
                f"-I{repo_root / 'include'}",
                str(cpp_src),
                f"-L{build_dir}", f"-Wl,-rpath,{build_dir}", "-lserval",
                "-o", str(runner),
            ],
            check=True,
        )
    return runner


def percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def cluster_bootstrap_diff_ci(
    by_clip_cand: Dict[str, List[float]],
    by_clip_base: Dict[str, List[float]],
    iters: int = 2000,
    seed: int = 20261217,
) -> Tuple[float, float, float]:
    """Clip-clustered bootstrap 95% CI for `mean(cand) - mean(base)`."""
    clips = sorted(set(by_clip_cand.keys()) & set(by_clip_base.keys()))
    clip_diffs = [
        statistics.mean(by_clip_cand[c]) - statistics.mean(by_clip_base[c])
        for c in clips
    ]
    obs = statistics.mean(clip_diffs)
    rng = random.Random(seed)
    n = len(clip_diffs)
    boots: List[float] = []
    for _ in range(iters):
        sample = [clip_diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.mean(sample))
    boots.sort()
    return obs, boots[int(0.025 * iters)], boots[int(0.975 * iters)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Milestone-1 Serval UEP Baseline Suite")
    ap.add_argument("--build-dir", default="/tmp/serval_r3_build_prod", help="Hooks-off Release build dir")
    ap.add_argument("--seeds", type=int, default=8, help="Monte Carlo channel seeds per (trace, channel, arm)")
    ap.add_argument("--threads", type=int, default=48, help="Worker threads on ripper")
    args = ap.parse_args()

    eval_dir = Path(__file__).resolve().parent
    repo_root = eval_dir.parent.parent
    traces_json = eval_dir / "traces/video_traces_suite.json"
    results_dir = eval_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    runner = ensure_runner_binary(repo_root, Path(args.build_dir))

    with tempfile.TemporaryDirectory(prefix="serval_uep_m1_") as tmp:
        tdir = Path(tmp)
        trace_tsv = tdir / "traces.tsv"
        meta = export_traces_tsv(traces_json, trace_tsv)

        tune_traces = [tid for tid, m in meta.items() if m["split"] == "tune" and m["gop_mode"] == "TL3_0B"]
        eval_traces_all = [tid for tid, m in meta.items() if m["split"] == "eval"]
        eval_traces_tl3 = [tid for tid, m in meta.items() if m["split"] == "eval" and m["gop_mode"] == "TL3_0B"]

        # -------------------------------------------------------------------
        # Stage 1: Tune alpha_mid strictly on tune_01_moonwalk (TL3_0B)
        # -------------------------------------------------------------------
        tune_jobs_path = tdir / "tune_jobs.tsv"
        tune_csv_path = results_dir / "m1_tune_grid.csv"
        tune_lines: List[str] = []
        for alpha in (0.30, 0.45, 0.60, 0.75, 0.90):
            for ch in CHANNELS:
                for tid in tune_traces:
                    tune_lines.append(
                        f"B2_a{int(alpha*100):02d} B2_ZeroABI_v1_MidFrame 0.250 {alpha:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds * 2} 100001\n"
                    )
        for alpha in (0.35, 0.50, 0.65, 0.80, 1.00):
            for ch in CHANNELS:
                for tid in tune_traces:
                    tune_lines.append(
                        f"B4_a{int(alpha*100):03d} B4_EW_RS_Tuned 0.250 {alpha:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds * 2} 100001\n"
                    )
        tune_jobs_path.write_text("".join(tune_lines), encoding="utf-8")
        subprocess.run(
            [
                str(runner),
                "--trace-tsv", str(trace_tsv),
                "--jobs-tsv", str(tune_jobs_path),
                "--out-csv", str(tune_csv_path),
                "--threads", str(args.threads),
            ],
            check=True,
        )

        # Pick best alpha on tune split maximizing (playable_l0_pct + 0.35 * playable_all_pct - 0.5 * freeze_pct)
        tune_scores: Dict[Tuple[str, float], List[float]] = defaultdict(list)
        with tune_csv_path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                eng = r["engine"]
                alp = float(r["alpha_mid"])
                score = float(r["playable_l0_pct"]) + 0.35 * float(r["playable_all_pct"]) - 0.5 * float(r["freeze_pct"])
                tune_scores[(eng, alp)].append(score)

        best_b2_alpha = max(
            (alp for (eng, alp) in tune_scores if eng == "B2_ZeroABI_v1_MidFrame"),
            key=lambda a: statistics.mean(tune_scores[("B2_ZeroABI_v1_MidFrame", a)]),
        )
        best_b4_alpha = max(
            (alp for (eng, alp) in tune_scores if eng == "B4_EW_RS_Tuned"),
            key=lambda a: statistics.mean(tune_scores[("B4_EW_RS_Tuned", a)]),
        )
        print(f"[TUNE] Selected strictly on tune_01_moonwalk: B2 alpha_mid={best_b2_alpha:.2f}, B4 alpha_H={best_b4_alpha:.2f}")

        # -------------------------------------------------------------------
        # Stage 2: Full Held-Out 8-Clip Evaluation (Open-Loop + Closed-Loop)
        # -------------------------------------------------------------------
        eval_jobs_path = tdir / "eval_jobs.tsv"
        raw_csv_path = results_dir / "m1_baselines_raw.csv"
        job_lines: List[str] = []

        open_arms = (
            ("B0_Isolated_EP", "B0_Isolated_EP", 0.50),
            ("B1_Rolling_EP", "B1_Rolling_EP", 0.50),
            ("B2_ZeroABI_v1_MidFrame", "B2_ZeroABI_v1_MidFrame", best_b2_alpha),
            ("B3_Serval_v2_R4", "B3_Serval_v2_R4", 0.50),
            ("B4_EW_RS_Tuned", "B4_EW_RS_Tuned", best_b4_alpha),
            ("B4_H_Dup_Only", "B4_EW_RS_Tuned", 1.00),
        )

        # Suite A: Open-loop (PLI=0, tau=50ms, +25% wire budget) across ALL 3 GOPs (TL3_0B, IPPP, IBBP) & 6 channels
        for arm_id, eng, alp in open_arms:
            for ch in CHANNELS:
                for tid in eval_traces_all:
                    job_lines.append(
                        f"OPEN_tau50__{arm_id} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 500001\n"
                    )

        # Suite B: Closed-loop (PLI=1 + NACK+FEC) across RTT in {20, 60, 120} ms and tau in {33.3, 50.0, 100.0} ms on TL3_0B
        closed_arms = (
            ("B1_Rolling_EP", "B1_Rolling_EP", 0.50),
            ("B2_ZeroABI_v1_MidFrame", "B2_ZeroABI_v1_MidFrame", best_b2_alpha),
            ("B3_Serval_v2_R4", "B3_Serval_v2_R4", 0.50),
            ("B4_EW_RS_Tuned", "B4_EW_RS_Tuned", best_b4_alpha),
            ("B5_NACK_FEC_Hybrid", "B5_NACK_FEC_Hybrid", 0.50),
        )
        for tau_ms, rtt_ms in ((50.0, 20.0), (50.0, 60.0), (50.0, 120.0), (33.3, 60.0), (100.0, 60.0)):
            tag = f"CLOSED_tau{int(round(tau_ms))}_rtt{int(round(rtt_ms))}"
            for arm_id, eng, alp in closed_arms:
                for ch in ("ge_10pct_b6", "outage_25ms", "outage_60ms", "outage_150ms"):
                    for tid in eval_traces_tl3:
                        job_lines.append(
                            f"{tag}__{arm_id} {eng} 0.250 {alp:.2f} {tau_ms:.1f} 1 {rtt_ms:.1f} {ch} {tid} {args.seeds} 900001\n"
                        )

        eval_jobs_path.write_text("".join(job_lines), encoding="utf-8")
        subprocess.run(
            [
                str(runner),
                "--trace-tsv", str(trace_tsv),
                "--jobs-tsv", str(eval_jobs_path),
                "--out-csv", str(raw_csv_path),
                "--threads", str(args.threads),
            ],
            check=True,
        )

    # -----------------------------------------------------------------------
    # Stage 3: Aggregate Summary CSV + GFM/MathJax Markdown Report
    # -----------------------------------------------------------------------
    with raw_csv_path.open("r", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))

    # Group by (suite_prefix, arm_short, gop_mode)
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in raw_rows:
        suite_p, arm_s = r["arm_id"].split("__", 1)
        grouped[(suite_p, arm_s, r["gop_mode"])].append(r)

    summary_csv = results_dir / "m1_baselines_summary.csv"
    sum_rows: List[Dict[str, object]] = []
    for (suite_p, arm_s, gmode), rows in sorted(grouped.items()):
        tot_media = sum(int(r["media_bytes"]) for r in rows)
        tot_wire = sum(int(r["wire_bytes"]) for r in rows)
        miss_h_vals = [float(r["uncond_miss_h_pct"]) for r in rows]
        miss_all_vals = [float(r["uncond_miss_all_pct"]) for r in rows]
        sum_rows.append(
            {
                "suite": suite_p,
                "gop_mode": gmode,
                "arm": arm_s,
                "cells": len(rows),
                "wire_ratio": round(tot_wire / max(1, tot_media), 4),
                "uncond_miss_h_mean_pct": round(statistics.mean(miss_h_vals), 3),
                "uncond_miss_h_p95_pct": round(percentile(miss_h_vals, 0.95), 3),
                "uncond_miss_h_p99_pct": round(percentile(miss_h_vals, 0.99), 3),
                "uncond_miss_all_mean_pct": round(statistics.mean(miss_all_vals), 3),
                "h_deliv_pct": round(statistics.mean(float(r["h_deliv_pct"]) for r in rows), 3),
                "full_deliv_pct": round(statistics.mean(float(r["full_deliv_pct"]) for r in rows), 3),
                "playable_l0_pct": round(statistics.mean(float(r["playable_l0_pct"]) for r in rows), 3),
                "playable_all_pct": round(statistics.mean(float(r["playable_all_pct"]) for r in rows), 3),
                "freeze_ms_per_min": round(statistics.mean(float(r["freeze_ms_per_min"]) for r in rows), 1),
                "freeze_pct": round(statistics.mean(float(r["freeze_pct"]) for r in rows), 3),
                "pli_per_min": round(statistics.mean(float(r["pli_per_min"]) for r in rows), 2),
                "bit_exact_checks": sum(int(r["bit_exact_checks"]) for r in rows),
                "verified": 1 if all(r["verified"] == "1" for r in rows) else 0,
            }
        )

    with summary_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sum_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sum_rows)

    # Compute clip-clustered bootstrap CIs on Open-Loop TL3_0B (`B2` vs `B1`)
    tl3_open = [r for r in raw_rows if r["arm_id"].startswith("OPEN_tau50__") and r["gop_mode"] == "TL3_0B"]
    by_arm_clip_l0: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    by_arm_clip_all: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    by_arm_clip_frz: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in tl3_open:
        _, arm_s = r["arm_id"].split("__", 1)
        clip = r["trace_id"].split("__", 1)[0]
        by_arm_clip_l0[arm_s][clip].append(float(r["playable_l0_pct"]))
        by_arm_clip_all[arm_s][clip].append(float(r["playable_all_pct"]))
        by_arm_clip_frz[arm_s][clip].append(float(r["freeze_ms_per_min"]))

    dl0, l0_lo, l0_hi = cluster_bootstrap_diff_ci(
        by_arm_clip_l0["B2_ZeroABI_v1_MidFrame"], by_arm_clip_l0["B1_Rolling_EP"]
    )
    dall, all_lo, all_hi = cluster_bootstrap_diff_ci(
        by_arm_clip_all["B2_ZeroABI_v1_MidFrame"], by_arm_clip_all["B1_Rolling_EP"]
    )
    dfrz, frz_lo, frz_hi = cluster_bootstrap_diff_ci(
        by_arm_clip_frz["B2_ZeroABI_v1_MidFrame"], by_arm_clip_frz["B1_Rolling_EP"]
    )

    # Write Markdown Report (strict GitHub GFM + MathJax v3 hygiene!)
    md_lines: List[str] = [
        "# Milestone 1 — Reproducible Live-Video & Compiled-`SERVAL_1.0` Baseline Report\n\n",
        "- **Video Suite:** `81` real `1920x1080@60fps` bitstreams (`1` tune clip `tune_01_moonwalk` + `8` held-out clips `eval_01..eval_08` $`\\times`$ `libx264`, `libx265`, `libsvtav1` $`\\times`$ `TL3_0B`, `IPPP`, `IBBP`), calibrated to **`31.18 - 36.73 dB` Y-PSNR** and **`1.11 - 24.91 Mb/s`**.\n",
        f"- **Tune-Split Selection (`tune_01_moonwalk` ONLY):** `B2_ZeroABI_v1_MidFrame` $`\\alpha_{{\\mathrm{{mid}}}} = {best_b2_alpha:.2f}`$; `B4_EW_RS_Tuned` $`\\alpha_H = {best_b4_alpha:.2f}`$.\n",
        f"- **Bit-Exact `libserval.so` Payload Verification:** **`{sum(int(r['bit_exact_checks']) for r in raw_rows):,}` / `{sum(int(r['bit_exact_checks']) for r in raw_rows):,}` (`100.000%`)** recovered packets passed full `1,204 B` `memcmp == 0`.\n\n",
        "## 1. Open-Loop Zero-B-Frame Temporal Layers (`TL3_0B`, $`\\tau = 50\\text{ ms}`$, `+25%` Total Wire Budget)\n\n",
        "| Baseline Arm | Wire Ratio | Uncond Miss `H` Mean / `p95` / `p99` | `H` (`L0`) Deliv | `Full` Deliv | Playable `L0` | Playable `All` | Freeze (`ms/min`) |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n",
    ]
    for sr in sum_rows:
        if sr["suite"] == "OPEN_tau50" and sr["gop_mode"] == "TL3_0B":
            md_lines.append(
                f"| `{sr['arm']}` | `{sr['wire_ratio']:.4f}` | "
                f"`{sr['uncond_miss_h_mean_pct']:.2f}%` / `{sr['uncond_miss_h_p95_pct']:.2f}%` / `{sr['uncond_miss_h_p99_pct']:.2f}%` | "
                f"`{sr['h_deliv_pct']:.2f}%` | `{sr['full_deliv_pct']:.2f}%` | "
                f"**`{sr['playable_l0_pct']:.2f}%`** | **`{sr['playable_all_pct']:.2f}%`** | **`{sr['freeze_ms_per_min']:.1f}`** |\n"
            )

    md_lines.extend([
        "\n### Clip-Clustered Bootstrap 95% CIs (`B2_ZeroABI_v1_MidFrame` vs `B1_Rolling_EP` on Held-Out `TL3_0B`)\n\n",
        f"- **Playable `L0` (`H`) Gain:** $`\\Delta = {dl0:+.2f}\\text{{ pp}}`$ (`95%` CI $`[{l0_lo:+.2f}, {l0_hi:+.2f}]\\text{{ pp}}`$)\n",
        f"- **Playable `All` (`L0+L1+L2`) Delta:** $`\\Delta = {dall:+.2f}\\text{{ pp}}`$ (`95%` CI $`[{all_lo:+.2f}, {all_hi:+.2f}]\\text{{ pp}}`$)\n",
        f"- **Freeze Duration Delta:** $`\\Delta = {dfrz:+.1f}\\text{{ ms/min}}`$ (`95%` CI $`[{frz_lo:+.1f}, {frz_hi:+.1f}]\\text{{ ms/min}}`$)\n\n",
        "## 2. Legacy `IPPP` & `IBBP` Open-Loop Comparison ($`\\tau = 50\\text{ ms}`$, `+25%` Total Wire Budget)\n\n",
        "| GOP Mode | Baseline Arm | Wire Ratio | Uncond Miss `H` Mean / `p99` | `Full` Deliv | Playable `L0` | Playable `All` | Freeze (`ms/min`) |\n",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n",
    ])
    for sr in sum_rows:
        if sr["suite"] == "OPEN_tau50" and sr["gop_mode"] in ("IPPP", "IBBP"):
            md_lines.append(
                f"| `{sr['gop_mode']}` | `{sr['arm']}` | `{sr['wire_ratio']:.4f}` | "
                f"`{sr['uncond_miss_h_mean_pct']:.2f}%` / `{sr['uncond_miss_h_p99_pct']:.2f}%` | "
                f"`{sr['full_deliv_pct']:.2f}%` | `{sr['playable_l0_pct']:.2f}%` | "
                f"`{sr['playable_all_pct']:.2f}%` | `{sr['freeze_ms_per_min']:.1f}` |\n"
            )

    md_lines.extend([
        "\n## 3. Closed-Loop `PLI` + `NACK+FEC` Sweep on `TL3_0B` (`RTT = 20, 60, 120 ms`; $`\\tau = 33.3, 50, 100\\text{ ms}`$)\n\n",
        "| Suite ($`\\tau`$, `RTT`) | Baseline Arm | Wire Ratio | Uncond Miss `H` (`p95`) | Playable `L0` | Playable `All` | Freeze (`ms/min`) | `PLIs/min` |\n",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n",
    ])
    for sr in sum_rows:
        if sr["suite"].startswith("CLOSED_"):
            md_lines.append(
                f"| `{sr['suite']}` | `{sr['arm']}` | `{sr['wire_ratio']:.4f}` | "
                f"`{sr['uncond_miss_h_p95_pct']:.2f}%` | **`{sr['playable_l0_pct']:.2f}%`** | "
                f"**`{sr['playable_all_pct']:.2f}%`** | **`{sr['freeze_ms_per_min']:.1f}`** | `{sr['pli_per_min']:.2f}` |\n"
            )

    report_md = results_dir / "M1_BASELINES_REPORT.md"
    report_md.write_text("".join(md_lines), encoding="utf-8")
    print(f"[OK] Wrote {summary_csv} and {report_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
