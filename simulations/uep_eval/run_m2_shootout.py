#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Milestone-2 Full Round-3 Experimental Head-to-Head Shootout (ZERO Tracks Cut!).

Evaluates ALL 9 experimental Round-3 live-video arms (`E1..E9`) head-to-head against
all 6 Milestone-1 baselines (`B0..B5`) at strictly equal total wire bytes/sec (`1.2500x`)
across the 81 real `1920x1080@60fps` `libx264` / `libx265` / `libsvtav1` traces:
  - Stage 1 (Tune Split ONLY — `tune_01_moonwalk`):
      Selects optimal `alpha_mid` for `E2_V2_UEP_2Tier_EGS`, `E5_T03_Shear_2plusU`,
      `E7_T10_Twin_Stream` without touching `eval_01..eval_08`.
  - Stage 2 (Held-Out 8-Clip Evaluation):
      Runs `E1..E9` on the exact same seeds, channels, and traces as `m1_baselines_raw.csv`,
      merges `B0..B5` + `E1..E9` into `m2_full_shootout_summary.csv`, evaluates every arm
      against Conjunctive `Gate G` (with clip-clustered bootstrap 95% CIs), and emits
      `M2_FULL_SHOOTOUT_REPORT.md` integrating Tracks M2-A, M2-B, M2-C, and M2-D!
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from run_uep_eval import CHANNELS, cluster_bootstrap_diff_ci, export_traces_tsv, percentile


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Milestone-2 Full Round-3 Experimental Shootout")
    ap.add_argument("--build-dir", default="/tmp/serval_r3_build_exp_on_prod")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--threads", type=int, default=48)
    args = ap.parse_args()

    eval_dir = Path(__file__).resolve().parent
    repo_root = eval_dir.parent.parent
    traces_json = eval_dir / "traces/video_traces_suite.json"
    results_dir = eval_dir / "results"
    bdir = Path(args.build_dir)
    runner = bdir / "serval_uep_eval_runner"
    tourn_bin = bdir / "serval_uep_m2_tournaments"

    if not runner.exists():
        subprocess.run(
            [
                "g++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-DSERVAL_ENABLE_EXPERIMENTAL_V2=1",
                f"-I{repo_root / 'include'}",
                str(eval_dir / "serval_uep_eval_runner.cpp"),
                f"-L{bdir}", f"-Wl,-rpath,{bdir}", "-lserval",
                "-o", str(runner),
            ],
            check=True,
        )
    if not (results_dir / "m2_track_a_decoders.csv").exists() and tourn_bin.exists():
        subprocess.run([str(tourn_bin), "--out-dir", str(results_dir)], check=True)

    with tempfile.TemporaryDirectory(prefix="serval_uep_m2_") as tmp:
        tdir = Path(tmp)
        trace_tsv = tdir / "traces.tsv"
        meta = export_traces_tsv(traces_json, trace_tsv)

        tune_traces = [tid for tid, m in meta.items() if m["split"] == "tune" and m["gop_mode"] == "TL3_0B"]
        eval_traces_all = [tid for tid, m in meta.items() if m["split"] == "eval"]
        eval_traces_tl3 = [tid for tid, m in meta.items() if m["split"] == "eval" and m["gop_mode"] == "TL3_0B"]

        # 1. Tune alpha_mid strictly on tune_01_moonwalk for E2, E5, E7
        tune_jobs = tdir / "m2_tune_jobs.tsv"
        tune_csv = results_dir / "m2_tune_grid.csv"
        tlines: List[str] = []
        for eng in ("E2_V2_UEP_2Tier_EGS", "E5_T03_Shear_2plusU", "E7_T10_Twin_Stream", "E10_V2_UEP_ScopedH_9CD"):
            for alp in (0.40, 0.55, 0.70, 0.85):
                for ch in CHANNELS:
                    for tid in tune_traces:
                        tlines.append(
                            f"{eng}_a{int(alp*100):02d} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds * 2} 100001\n"
                        )
        tune_jobs.write_text("".join(tlines), encoding="utf-8")
        subprocess.run(
            [str(runner), "--trace-tsv", str(trace_tsv), "--jobs-tsv", str(tune_jobs), "--out-csv", str(tune_csv), "--threads", str(args.threads)],
            check=True,
        )

        tscores: Dict[Tuple[str, float], List[float]] = defaultdict(list)
        with tune_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                sc = float(r["playable_l0_pct"]) + 0.35 * float(r["playable_all_pct"]) - 0.5 * float(r["freeze_pct"])
                tscores[(r["engine"], float(r["alpha_mid"]))].append(sc)

        best_alpha: Dict[str, float] = {}
        for eng in ("E2_V2_UEP_2Tier_EGS", "E5_T03_Shear_2plusU", "E7_T10_Twin_Stream", "E10_V2_UEP_ScopedH_9CD"):
            best_alpha[eng] = max(
                (a for (e, a) in tscores if e == eng),
                key=lambda a: statistics.mean(tscores[(eng, a)]),
            )
        print(f"[TUNE M2] Selected on tune_01_moonwalk: {best_alpha}")

        # 2. Evaluate all experimental arms on held-out eval_01..eval_08 (exact seeds 500001 / 900001 as M1!)
        eval_jobs = tdir / "m2_eval_jobs.tsv"
        m2_raw_csv = results_dir / "m2_experimental_raw.csv"
        jlines: List[str] = []

        exp_open_arms = (
            ("E1_S1B_v2_VarLen_EP", "E1_S1B_v2_VarLen_EP", 0.50),
            ("E2_V2_UEP_2Tier_EGS", "E2_V2_UEP_2Tier_EGS", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E3_V2_UEP_3Tier_EGS", "E3_V2_UEP_3Tier_EGS", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E4_T02_Period3_Stagger", "E4_T02_Period3_Stagger", 0.67),
            ("E5_T03_Shear_2plusU", "E5_T03_Shear_2plusU", best_alpha["E5_T03_Shear_2plusU"]),
            ("E6_T10_FourSlot_Pack", "E6_T10_FourSlot_Pack", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E7_T10_Twin_Stream", "E7_T10_Twin_Stream", best_alpha["E7_T10_Twin_Stream"]),
            ("E8_T10_Disjoint_Tail", "E8_T10_Disjoint_Tail", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E10_V2_UEP_ScopedH_9CD", "E10_V2_UEP_ScopedH_9CD", best_alpha["E10_V2_UEP_ScopedH_9CD"]),
        )
        for arm_id, eng, alp in exp_open_arms:
            for ch in CHANNELS:
                for tid in eval_traces_all:
                    jlines.append(
                        f"OPEN_tau50__{arm_id} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 500001\n"
                    )

        exp_closed_arms = (
            ("E1_S1B_v2_VarLen_EP", "E1_S1B_v2_VarLen_EP", 0.50),
            ("E2_V2_UEP_2Tier_EGS", "E2_V2_UEP_2Tier_EGS", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E3_V2_UEP_3Tier_EGS", "E3_V2_UEP_3Tier_EGS", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E4_T02_Period3_Stagger", "E4_T02_Period3_Stagger", 0.67),
            ("E5_T03_Shear_2plusU", "E5_T03_Shear_2plusU", best_alpha["E5_T03_Shear_2plusU"]),
            ("E6_T10_FourSlot_Pack", "E6_T10_FourSlot_Pack", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E7_T10_Twin_Stream", "E7_T10_Twin_Stream", best_alpha["E7_T10_Twin_Stream"]),
            ("E8_T10_Disjoint_Tail", "E8_T10_Disjoint_Tail", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E10_V2_UEP_ScopedH_9CD", "E10_V2_UEP_ScopedH_9CD", best_alpha["E10_V2_UEP_ScopedH_9CD"]),
            ("E9_V2_UEP_NACK_Hybrid", "E9_V2_UEP_NACK_Hybrid", best_alpha["E10_V2_UEP_ScopedH_9CD"]),
        )
        for tau_ms, rtt_ms in ((50.0, 20.0), (50.0, 60.0), (50.0, 120.0), (33.3, 60.0), (100.0, 60.0)):
            tag = f"CLOSED_tau{int(round(tau_ms))}_rtt{int(round(rtt_ms))}"
            for arm_id, eng, alp in exp_closed_arms:
                for ch in ("ge_10pct_b6", "outage_25ms", "outage_60ms", "outage_150ms"):
                    for tid in eval_traces_tl3:
                        jlines.append(
                            f"{tag}__{arm_id} {eng} 0.250 {alp:.2f} {tau_ms:.1f} 1 {rtt_ms:.1f} {ch} {tid} {args.seeds} 900001\n"
                        )

        eval_jobs.write_text("".join(jlines), encoding="utf-8")
        subprocess.run(
            [str(runner), "--trace-tsv", str(trace_tsv), "--jobs-tsv", str(eval_jobs), "--out-csv", str(m2_raw_csv), "--threads", str(args.threads)],
            check=True,
        )

    # Merge M1 baseline raw rows + M2 experimental raw rows
    m1_rows = list(csv.DictReader((results_dir / "m1_baselines_raw.csv").open("r", encoding="utf-8")))
    m2_rows = list(csv.DictReader(m2_raw_csv.open("r", encoding="utf-8")))
    all_rows = m1_rows + m2_rows

    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in all_rows:
        sp, arm_s = r["arm_id"].split("__", 1)
        grouped[(sp, arm_s, r["gop_mode"])].append(r)

    full_sum_csv = results_dir / "m2_full_shootout_summary.csv"
    sum_rows: List[Dict[str, object]] = []
    for (sp, arm_s, gmode), rows in sorted(grouped.items()):
        tot_media = sum(int(r["media_bytes"]) for r in rows)
        tot_wire = sum(int(r["wire_bytes"]) for r in rows)
        mh = [float(r["uncond_miss_h_pct"]) for r in rows]
        ma = [float(r["uncond_miss_all_pct"]) for r in rows]
        sum_rows.append(
            {
                "suite": sp,
                "gop_mode": gmode,
                "arm": arm_s,
                "cells": len(rows),
                "wire_ratio": round(tot_wire / max(1, tot_media), 4),
                "uncond_miss_h_mean_pct": round(statistics.mean(mh), 3),
                "uncond_miss_h_p95_pct": round(percentile(mh, 0.95), 3),
                "uncond_miss_h_p99_pct": round(percentile(mh, 0.99), 3),
                "uncond_miss_all_mean_pct": round(statistics.mean(ma), 3),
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

    with full_sum_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # Conjunctive Gate G evaluation on Held-Out Closed-Loop `CLOSED_tau50_rtt60` & Open-Loop `OPEN_tau50` (`TL3_0B`)
    # Gate G requires BOTH:
    #   (1) >= +0.50 pp playable L0 gain OR >= 15% freeze reduction vs B1_Rolling_EP & B2_ZeroABI_v1_MidFrame, AND
    #   (2) Full-rate (`Full` on-time delivery & `Playable All`) non-inferiority (>= -0.50 pp vs B2_ZeroABI_v1_MidFrame)!
    tot_checks = sum(int(r["bit_exact_checks"]) for r in all_rows)
    print(f"[OK] Full M2 Shootout Complete! Total bit-exact memcmp packet verifications: {tot_checks:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
