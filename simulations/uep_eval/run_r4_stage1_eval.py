#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Round-4 Stage-1 Honest Baseline & Round-3 Re-Evaluation Driver (ZERO Tracks Cut!).

Executes compiled `serval_uep_eval_runner` (with all Stage-1 F5..F13 & R4-H01..H05 fixes):
  1. Unified 7-point alpha tuning strictly on `tune_01_moonwalk` across B2, B4, E2, E5, E7, E10.
  2. Full held-out 8-clip evaluation across ALL 6 suites (`OPEN_tau50` across TL3_0B/IPPP/IBBP +
     5 closed-loop `(tau, RTT)` suites) and ALL baseline + E1..E10 arms + 2x2 E10 ablation!
  3. Hard fail-closed assertion on `0` wire-budget overshoot trials (`wire_ratio <= 1.250000`)
     and `0` decoder errors, plus clip-clustered t-distribution (df=7) & bootstrap 95% CIs
     against BOTH `B1/B2` and `B3/B4` (`F12`).
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from run_uep_eval import CHANNELS, export_traces_tsv, percentile

T_CRIT_DF7_95 = 2.3646242515927844  # Exact two-sided 95% Student-t critical value for 8 clips (df = 7)


def cluster_stats_diff(
    by_clip_cand: Dict[str, List[float]],
    by_clip_base: Dict[str, List[float]],
    iters: int = 4000,
    seed: int = 20261217,
) -> Tuple[float, float, float, float, float]:
    """Return `(mean_diff, t_ci_lo, t_ci_hi, boot_ci_lo, boot_ci_hi)` across 8 held-out clips."""
    clips = sorted(set(by_clip_cand.keys()) & set(by_clip_base.keys()))
    diffs = [statistics.mean(by_clip_cand[c]) - statistics.mean(by_clip_base[c]) for c in clips]
    n = len(diffs)
    obs = statistics.mean(diffs)
    if n < 2:
        return obs, obs, obs, obs, obs
    sd = statistics.stdev(diffs)
    half_t = T_CRIT_DF7_95 * sd / math.sqrt(n)

    rng = random.Random(seed)
    boots = [statistics.mean([diffs[rng.randrange(n)] for _ in range(n)]) for _ in range(iters)]
    boots.sort()
    return obs, obs - half_t, obs + half_t, boots[int(0.025 * iters)], boots[int(0.975 * iters)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Round-4 Stage-1 Honest Evaluation Suite")
    ap.add_argument("--build-dir", default="/tmp/serval_r4_exp_on_prod")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--prefix", default="r4_stage1")
    ap.add_argument("--udp-ip-overhead", type=int, default=0)
    args = ap.parse_args()

    eval_dir = Path(__file__).resolve().parent
    traces_json = eval_dir / "traces/video_traces_suite.json"
    results_dir = eval_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    runner = Path(args.build_dir) / "serval_uep_eval_runner"
    if not runner.exists():
        raise FileNotFoundError(f"Missing compiled runner: {runner}")

    alpha_grid = (0.30, 0.45, 0.55, 0.65, 0.75, 0.85, 1.00)
    tunable_engines = (
        "B2_ZeroABI_v1_MidFrame",
        "B4_EW_RS_Tuned",
        "E2_V2_UEP_2Tier_EGS",
        "E5_T03_Shear_2plusU",
        "E7_T10_Twin_Stream",
        "E10_V2_UEP_ScopedH_9CD",
    )

    with tempfile.TemporaryDirectory(prefix="serval_r4_s1_") as tmp:
        tdir = Path(tmp)
        trace_tsv = tdir / "traces.tsv"
        meta = export_traces_tsv(traces_json, trace_tsv)

        tune_traces = [tid for tid, m in meta.items() if m["split"] == "tune" and m["gop_mode"] == "TL3_0B"]
        eval_traces_all = [tid for tid, m in meta.items() if m["split"] == "eval"]
        eval_traces_tl3 = [tid for tid, m in meta.items() if m["split"] == "eval" and m["gop_mode"] == "TL3_0B"]

        # 1. Unified Tuning Pass strictly on tune_01_moonwalk (0 held-out leakage!)
        tune_jobs = tdir / "tune_jobs.tsv"
        tune_csv = results_dir / f"{args.prefix}_tune_grid.csv"
        tlines: List[str] = []
        for eng in tunable_engines:
            for alp in alpha_grid:
                for ch in CHANNELS:
                    for tid in tune_traces:
                        tlines.append(
                            f"{eng}_a{int(round(alp*100)):03d} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds * 2} 100001\n"
                        )
        tune_jobs.write_text("".join(tlines), encoding="utf-8")
        subprocess.run(
            [
                str(runner),
                "--trace-tsv", str(trace_tsv),
                "--jobs-tsv", str(tune_jobs),
                "--out-csv", str(tune_csv),
                "--threads", str(args.threads),
                "--udp-ip-overhead", str(args.udp_ip_overhead),
            ],
            check=True,
        )

        tscores: Dict[Tuple[str, float], List[float]] = defaultdict(list)
        with tune_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                sc = float(r["playable_l0_pct"]) + 0.35 * float(r["playable_all_pct"]) - 0.5 * float(r["freeze_pct"])
                tscores[(r["engine"], float(r["alpha_mid"]))].append(sc)

        best_alpha: Dict[str, float] = {}
        for eng in tunable_engines:
            best_alpha[eng] = max(
                (a for (e, a) in tscores if e == eng),
                key=lambda a: statistics.mean(tscores[(eng, a)]),
            )
        print(f"[TUNE {args.prefix}] Unified 7-pt grid on tune_01_moonwalk: {best_alpha}")

        # 2. Full Held-Out 8-Clip Evaluation across ALL 6 Suites + 2x2 E10 Ablation
        eval_jobs = tdir / "eval_jobs.tsv"
        raw_csv = results_dir / f"{args.prefix}_eval_raw.csv"
        jlines: List[str] = []

        open_arms = (
            ("B0_Isolated_EP", "B0_Isolated_EP", 0.50),
            ("B1_Rolling_EP", "B1_Rolling_EP", 0.50),
            ("B2_ZeroABI_v1_MidFrame", "B2_ZeroABI_v1_MidFrame", best_alpha["B2_ZeroABI_v1_MidFrame"]),
            ("B3_Serval_v2_R4", "B3_Serval_v2_R4", 0.50),
            ("B4_EW_RS_Tuned", "B4_EW_RS_Tuned", best_alpha["B4_EW_RS_Tuned"]),
            ("B4_H_Dup_Only", "B4_H_Dup_Only", 1.00),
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
        for arm_id, eng, alp in open_arms:
            for ch in CHANNELS:
                for tid in eval_traces_all:
                    jlines.append(
                        f"OPEN_tau50__{arm_id} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 500001\n"
                    )

        # 2x2 E10 Diagnostic Ablation on OPEN_tau50 TL3_0B (isolating & 0x7u mask fix vs CRN channel fix!)
        e10_alp = best_alpha["E10_V2_UEP_ScopedH_9CD"]
        for abl_id in ("E10_Abl_MaskBug_CRN", "E10_Abl_LegacyIdx_MaskBug", "E10_Abl_LegacyIdx_MaskFixed"):
            for ch in CHANNELS:
                for tid in eval_traces_tl3:
                    jlines.append(
                        f"OPEN_tau50__{abl_id} {abl_id} 0.250 {e10_alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 500001\n"
                    )

        closed_arms = (
            ("B1_Rolling_EP", "B1_Rolling_EP", 0.50),
            ("B2_ZeroABI_v1_MidFrame", "B2_ZeroABI_v1_MidFrame", best_alpha["B2_ZeroABI_v1_MidFrame"]),
            ("B3_Serval_v2_R4", "B3_Serval_v2_R4", 0.50),
            ("B4_EW_RS_Tuned", "B4_EW_RS_Tuned", best_alpha["B4_EW_RS_Tuned"]),
            ("B5_NACK_FEC_Hybrid", "B5_NACK_FEC_Hybrid", 0.50),
            ("E1_S1B_v2_VarLen_EP", "E1_S1B_v2_VarLen_EP", 0.50),
            ("E2_V2_UEP_2Tier_EGS", "E2_V2_UEP_2Tier_EGS", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E3_V2_UEP_3Tier_EGS", "E3_V2_UEP_3Tier_EGS", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E4_T02_Period3_Stagger", "E4_T02_Period3_Stagger", 0.67),
            ("E5_T03_Shear_2plusU", "E5_T03_Shear_2plusU", best_alpha["E5_T03_Shear_2plusU"]),
            ("E6_T10_FourSlot_Pack", "E6_T10_FourSlot_Pack", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E7_T10_Twin_Stream", "E7_T10_Twin_Stream", best_alpha["E7_T10_Twin_Stream"]),
            ("E8_T10_Disjoint_Tail", "E8_T10_Disjoint_Tail", best_alpha["E2_V2_UEP_2Tier_EGS"]),
            ("E9_V2_UEP_NACK_Hybrid", "E9_V2_UEP_NACK_Hybrid", best_alpha["E10_V2_UEP_ScopedH_9CD"]),
            ("E10_V2_UEP_ScopedH_9CD", "E10_V2_UEP_ScopedH_9CD", best_alpha["E10_V2_UEP_ScopedH_9CD"]),
        )
        for tau_ms, rtt_ms in ((50.0, 20.0), (50.0, 60.0), (50.0, 120.0), (33.3, 60.0), (100.0, 60.0)):
            tag = f"CLOSED_tau{int(round(tau_ms))}_rtt{int(round(rtt_ms))}"
            for arm_id, eng, alp in closed_arms:
                for ch in ("ge_10pct_b6", "outage_25ms", "outage_60ms", "outage_150ms"):
                    for tid in eval_traces_tl3:
                        jlines.append(
                            f"{tag}__{arm_id} {eng} 0.250 {alp:.2f} {tau_ms:.1f} 1 {rtt_ms:.1f} {ch} {tid} {args.seeds} 900001\n"
                        )

        eval_jobs.write_text("".join(jlines), encoding="utf-8")
        subprocess.run(
            [
                str(runner),
                "--trace-tsv", str(trace_tsv),
                "--jobs-tsv", str(eval_jobs),
                "--out-csv", str(raw_csv),
                "--threads", str(args.threads),
                "--udp-ip-overhead", str(args.udp_ip_overhead),
            ],
            check=True,
        )

    # 3. Audit every single raw row for strict causal wire ceiling & 0 decoder errors!
    raw_rows = list(csv.DictReader(raw_csv.open("r", encoding="utf-8")))
    max_wire_ratio = 0.0
    tot_overshoots = 0
    tot_dec_errs = 0
    for r in raw_rows:
        wr = float(r["wire_ratio"])
        if wr > max_wire_ratio:
            max_wire_ratio = wr
        tot_overshoots += int(r["overshoot_trials"])
        tot_dec_errs += int(r["decoder_errors"])
        if int(r["verified"]) != 1 or int(r["overshoot_trials"]) != 0 or int(r["decoder_errors"]) != 0:
            raise RuntimeError(f"Audit failure on row {r['arm_id']} {r['trace_id']}: wr={wr}")
        if int(r["wire_bytes"]) * 1000 > int(r["media_bytes"]) * 1250:
            raise RuntimeError(f"Exact 4W<=5M violation on {r['arm_id']} {r['trace_id']}")

    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in raw_rows:
        sp, arm_s = r["arm_id"].split("__", 1)
        grouped[(sp, arm_s, r["gop_mode"])].append(r)

    sum_csv = results_dir / f"{args.prefix}_eval_summary.csv"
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
                "wire_ratio": round(tot_wire / max(1, tot_media), 6),
                "max_cell_wire_ratio": round(max(float(r["wire_ratio"]) for r in rows), 6),
                "overshoot_trials": sum(int(r["overshoot_trials"]) for r in rows),
                "uncond_miss_h_mean_pct": round(statistics.mean(mh), 3),
                "uncond_miss_h_p95_pct": round(percentile(mh, 0.95), 3),
                "uncond_miss_h_p99_pct": round(percentile(mh, 0.99), 3),
                "uncond_miss_all_mean_pct": round(statistics.mean(ma), 3),
                "h_deliv_pct": round(statistics.mean(float(r["h_deliv_pct"]) for r in rows), 3),
                "full_deliv_pct": round(statistics.mean(float(r["full_deliv_pct"]) for r in rows), 3),
                "playable_l0_pct": round(statistics.mean(float(r["playable_l0_pct"]) for r in rows), 3),
                "playable_all_pct": round(statistics.mean(float(r["playable_all_pct"]) for r in rows), 3),
                "freeze_ms_per_min": round(statistics.mean(float(r["freeze_ms_per_min"]) for r in rows), 1),
                "dag_freeze_ms_per_min": round(statistics.mean(float(r["dag_freeze_ms_per_min"]) for r in rows), 1),
                "freeze_pct": round(statistics.mean(float(r["freeze_pct"]) for r in rows), 3),
                "pli_per_min": round(statistics.mean(float(r["pli_per_min"]) for r in rows), 2),
                "nack_sent": sum(int(r["nack_sent"]) for r in rows),
                "libserval_verified_pkts": sum(int(r["libserval_verified_pkts"]) for r in rows),
                "sim_verified_pkts": sum(int(r["sim_verified_pkts"]) for r in rows),
                "decoder_errors": sum(int(r["decoder_errors"]) for r in rows),
                "verified": 1,
            }
        )

    with sum_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # 4. Conjunctive Gate G Audit across ALL 6 TL3_0B Suites vs BOTH B1/B2 AND B3/B4 (`F12`)!
    suites_tl3 = (
        "OPEN_tau50",
        "CLOSED_tau33_rtt60",
        "CLOSED_tau50_rtt20",
        "CLOSED_tau50_rtt60",
        "CLOSED_tau50_rtt120",
        "CLOSED_tau100_rtt60",
    )
    gate_rows: List[Dict[str, object]] = []
    for sp in suites_tl3:
        srows = [r for r in raw_rows if r["arm_id"].startswith(f"{sp}__") and r["gop_mode"] == "TL3_0B"]
        by_arm_l0: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        by_arm_all: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        by_arm_frz: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for r in srows:
            _, arm_s = r["arm_id"].split("__", 1)
            clip = r["trace_id"].split("__", 1)[0]
            by_arm_l0[arm_s][clip].append(float(r["playable_l0_pct"]))
            by_arm_all[arm_s][clip].append(float(r["playable_all_pct"]))
            by_arm_frz[arm_s][clip].append(float(r["freeze_ms_per_min"]))

        for cand in sorted(by_arm_l0.keys()):
            if not cand.startswith("E"):
                continue
            for base in ("B1_Rolling_EP", "B2_ZeroABI_v1_MidFrame", "B3_Serval_v2_R4", "B4_EW_RS_Tuned"):
                if base not in by_arm_l0:
                    continue
                dl0, tl0_lo, tl0_hi, bl0_lo, bl0_hi = cluster_stats_diff(by_arm_l0[cand], by_arm_l0[base])
                dall, tall_lo, tall_hi, ball_lo, ball_hi = cluster_stats_diff(by_arm_all[cand], by_arm_all[base])
                dfrz, tfrz_lo, tfrz_hi, bfrz_lo, bfrz_hi = cluster_stats_diff(by_arm_frz[cand], by_arm_frz[base])
                base_frz_mean = statistics.mean(
                    statistics.mean(v) for v in by_arm_frz[base].values()
                )
                frz_red_pct = -100.0 * dfrz / max(1e-6, base_frz_mean)
                pass_gain = (dl0 >= 0.50) or (frz_red_pct >= 15.0)
                pass_noninf = (dall >= -0.50)
                gate_rows.append(
                    {
                        "suite": sp,
                        "candidate": cand,
                        "baseline": base,
                        "delta_l0_pp": round(dl0, 3),
                        "l0_t95_lo": round(tl0_lo, 3),
                        "l0_t95_hi": round(tl0_hi, 3),
                        "l0_boot95_lo": round(bl0_lo, 3),
                        "l0_boot95_hi": round(bl0_hi, 3),
                        "delta_all_pp": round(dall, 3),
                        "all_t95_lo": round(tall_lo, 3),
                        "all_t95_hi": round(tall_hi, 3),
                        "delta_freeze_ms_min": round(dfrz, 1),
                        "freeze_red_pct": round(frz_red_pct, 2),
                        "frz_t95_lo": round(tfrz_lo, 1),
                        "frz_t95_hi": round(tfrz_hi, 1),
                        "gate_g_vs_base": 1 if (pass_gain and pass_noninf) else 0,
                    }
                )

    gate_csv = results_dir / f"{args.prefix}_gate_g_audit.csv"
    with gate_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(gate_rows[0].keys()))
        w.writeheader()
        w.writerows(gate_rows)

    print(
        f"[OK] {args.prefix} complete! rows={len(raw_rows)}, max_wire_ratio={max_wire_ratio:.6f} (<=1.250000), "
        f"overshoots={tot_overshoots}, dec_errs={tot_dec_errs}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
