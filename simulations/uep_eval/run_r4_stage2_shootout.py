#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Round-4 Stage-2 Live-Video UEP Breakthrough Shootout (`R4-A1..A8` & `E11` Champions).

Evaluates all Round-4 Stage-2 algorithmic ablations (`R4_A1..A5`) and unified champions
(`E11_R4_Unified_Champion`, `E11_R4_GF8_M1_Schur_Champion`) on the exact same CRN seeds,
strict `4W <= 5M` causal wire budget, and 8 held-out clips across ALL 6 suites
(`OPEN_tau50` across `TL3_0B/IPPP/IBBP` + all 5 closed-loop `(tau, RTT)` suites including
`CLOSED_tau33_rtt60`), merging cleanly with `r4_stage1_eval_raw.csv` (`B0..B5`, `E1..E10`)!
"""

from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from run_r4_stage1_eval import cluster_stats_diff
from run_uep_eval import CHANNELS, export_traces_tsv, percentile


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Round-4 Stage-2 Video Recovery Breakthrough Shootout")
    ap.add_argument("--build-dir", default="/tmp/serval_r4_exp_on_prod")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--stage1-raw", default="r4_stage1_eval_raw.csv")
    ap.add_argument("--prefix", default="r4_stage2")
    ap.add_argument("--udp-ip-overhead", type=int, default=0)
    ap.add_argument("--run-udpip28-sensitivity", action="store_true")
    args = ap.parse_args()

    eval_dir = Path(__file__).resolve().parent
    traces_json = eval_dir / "traces/video_traces_suite.json"
    results_dir = eval_dir / "results"
    runner = Path(args.build_dir) / "serval_uep_eval_runner"
    if not runner.exists():
        raise FileNotFoundError(f"Missing compiled runner: {runner}")

    r4_arms = (
        "R4_A4_Intra_IDR_Parity",
        "R4_A1_Adaptive_Scoped_Stagger",
        "R4_A2_Unified_Adaptive_NACK_UEP",
        "R4_A3_VarLen_7Class_Reinvest",
        "R4_A5_RefLayer_3Tier_Priority",
        "E11_R4_Unified_Champion",
        "E11_R4_GF8_M1_Schur_Champion",
    )
    alpha_grid = (0.45, 0.55, 0.65, 0.72, 0.78, 0.85)

    with tempfile.TemporaryDirectory(prefix="serval_r4_s2_") as tmp:
        tdir = Path(tmp)
        trace_tsv = tdir / "traces.tsv"
        meta = export_traces_tsv(traces_json, trace_tsv)

        tune_traces = [tid for tid, m in meta.items() if m["split"] == "tune" and m["gop_mode"] == "TL3_0B"]
        eval_traces_all = [tid for tid, m in meta.items() if m["split"] == "eval"]
        eval_traces_tl3 = [tid for tid, m in meta.items() if m["split"] == "eval" and m["gop_mode"] == "TL3_0B"]

        # 1. Tune strictly on tune_01_moonwalk (maximizing joint L0 + All - Freeze objective with All non-inferiority!)
        tune_jobs = tdir / "s2_tune_jobs.tsv"
        tune_csv = results_dir / f"{args.prefix}_tune_grid.csv"
        tlines: List[str] = []
        for eng in r4_arms:
            for alp in alpha_grid:
                for ch in CHANNELS:
                    for tid in tune_traces:
                        tlines.append(
                            f"{eng}_open_a{int(round(alp*100)):03d} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 100001\n"
                        )
                        tlines.append(
                            f"{eng}_clos_a{int(round(alp*100)):03d} {eng} 0.250 {alp:.2f} 50.0 1 60.0 {ch} {tid} {args.seeds} 100501\n"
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
                # Balanced conjunctive Gate G objective on tune_01_moonwalk (protects both L0 AND Playable All!)
                sc = float(r["playable_l0_pct"]) + 0.65 * float(r["playable_all_pct"]) - 0.60 * float(r["freeze_pct"])
                tscores[(r["engine"], float(r["alpha_mid"]))].append(sc)

        best_alpha: Dict[str, float] = {}
        for eng in r4_arms:
            best_alpha[eng] = max(
                (a for (e, a) in tscores if e == eng),
                key=lambda a: statistics.mean(tscores[(eng, a)]),
            )
        print(f"[TUNE {args.prefix}] Selected strictly on tune_01_moonwalk: {best_alpha}")

        # 2. Full Held-Out 8-Clip Evaluation across ALL 6 Suites
        eval_jobs = tdir / "s2_eval_jobs.tsv"
        s2_raw_csv = results_dir / f"{args.prefix}_only_raw.csv"
        jlines: List[str] = []

        for eng in r4_arms:
            alp = best_alpha[eng]
            for ch in CHANNELS:
                for tid in eval_traces_all:
                    jlines.append(
                        f"OPEN_tau50__{eng} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 500001\n"
                    )

        for tau_ms, rtt_ms in ((50.0, 20.0), (50.0, 60.0), (50.0, 120.0), (33.3, 60.0), (100.0, 60.0)):
            tag = f"CLOSED_tau{int(round(tau_ms))}_rtt{int(round(rtt_ms))}"
            for eng in r4_arms:
                alp = best_alpha[eng]
                for ch in ("ge_10pct_b6", "outage_25ms", "outage_60ms", "outage_150ms"):
                    for tid in eval_traces_tl3:
                        jlines.append(
                            f"{tag}__{eng} {eng} 0.250 {alp:.2f} {tau_ms:.1f} 1 {rtt_ms:.1f} {ch} {tid} {args.seeds} 900001\n"
                        )

        eval_jobs.write_text("".join(jlines), encoding="utf-8")
        subprocess.run(
            [
                str(runner),
                "--trace-tsv", str(trace_tsv),
                "--jobs-tsv", str(eval_jobs),
                "--out-csv", str(s2_raw_csv),
                "--threads", str(args.threads),
                "--udp-ip-overhead", str(args.udp_ip_overhead),
            ],
            check=True,
        )

        if args.run_udpip28_sensitivity:
            u28_jobs = tdir / "s2_udpip28_jobs.tsv"
            u28_raw_csv = results_dir / f"{args.prefix}_udpip28_raw.csv"
            u28_sum_csv = results_dir / f"{args.prefix}_udpip28_sensitivity.csv"
            ulines: List[str] = []
            u28_arms = [
                ("B1_Rolling_EP", 1.00),
                ("B3_Serval_v2_R4", 1.00),
                ("B4_EW_RS_Tuned", 0.85),
                ("E10_V2_UEP_ScopedH_9CD", 0.85),
                ("E11_R4_Unified_Champion", best_alpha["E11_R4_Unified_Champion"]),
                ("E11_R4_GF8_M1_Schur_Champion", best_alpha["E11_R4_GF8_M1_Schur_Champion"]),
            ]
            for eng, alp in u28_arms:
                for ch in CHANNELS:
                    for tid in eval_traces_tl3:
                        ulines.append(
                            f"OPEN_tau50__{eng} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 500001\n"
                        )
            for tau_ms, rtt_ms in ((33.3, 60.0), (50.0, 20.0), (50.0, 60.0), (100.0, 60.0)):
                tag = f"CLOSED_tau{int(round(tau_ms))}_rtt{int(round(rtt_ms))}"
                for eng, alp in u28_arms:
                    for ch in ("ge_10pct_b6", "outage_25ms", "outage_60ms", "outage_150ms"):
                        for tid in eval_traces_tl3:
                            ulines.append(
                                f"{tag}__{eng} {eng} 0.250 {alp:.2f} {tau_ms:.1f} 1 {rtt_ms:.1f} {ch} {tid} {args.seeds} 900001\n"
                            )
            u28_jobs.write_text("".join(ulines), encoding="utf-8")
            subprocess.run(
                [
                    str(runner),
                    "--trace-tsv", str(trace_tsv),
                    "--jobs-tsv", str(u28_jobs),
                    "--out-csv", str(u28_raw_csv),
                    "--threads", str(args.threads),
                    "--udp-ip-overhead", "28",
                ],
                check=True,
            )
            u28_rows = list(csv.DictReader(u28_raw_csv.open("r", encoding="utf-8")))
            u28_grp: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
            for r in u28_rows:
                sp, arm_s = r["arm_id"].split("__", 1)
                u28_grp[(sp, arm_s)].append(r)
            u28_out = []
            for (sp, arm_s), rlist in sorted(u28_grp.items()):
                tot_m = sum(int(x["media_bytes"]) for x in rlist)
                tot_w = sum(int(x["wire_bytes"]) for x in rlist)
                u28_out.append({
                    "suite": sp,
                    "arm": arm_s,
                    "udp_ip_overhead_b": 28,
                    "cells": len(rlist),
                    "wire_ratio": round(tot_w / max(1, tot_m), 6),
                    "overshoot_trials": sum(int(x["overshoot_trials"]) for x in rlist),
                    "playable_l0_pct": round(statistics.mean(float(x["playable_l0_pct"]) for x in rlist), 4),
                    "playable_all_pct": round(statistics.mean(float(x["playable_all_pct"]) for x in rlist), 4),
                    "freeze_ms_per_min": round(statistics.mean(float(x["freeze_ms_per_min"]) for x in rlist), 2),
                    "decoder_errors": sum(int(x["decoder_errors"]) for x in rlist),
                })
            with u28_sum_csv.open("w", encoding="utf-8", newline="") as ufh:
                uw = csv.DictWriter(ufh, fieldnames=list(u28_out[0].keys()))
                uw.writeheader()
                uw.writerows(u28_out)
            print(f"[OK] Wrote +28B IPv4/UDP framing sensitivity summary: {u28_sum_csv}")

    s1_rows = list(csv.DictReader((results_dir / args.stage1_raw).open("r", encoding="utf-8")))
    s2_rows = list(csv.DictReader(s2_raw_csv.open("r", encoding="utf-8")))
    for r in s2_rows:
        if int(r["verified"]) != 1 or int(r["overshoot_trials"]) != 0 or int(r["decoder_errors"]) != 0:
            raise RuntimeError(f"Stage-2 audit failure on {r['arm_id']} {r['trace_id']}")
        if int(r["wire_bytes"]) * 1000 > int(r["media_bytes"]) * 1250:
            raise RuntimeError(f"Exact 4W<=5M violation on {r['arm_id']} {r['trace_id']}")

    all_rows = s1_rows + s2_rows
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in all_rows:
        sp, arm_s = r["arm_id"].split("__", 1)
        grouped[(sp, arm_s, r["gop_mode"])].append(r)

    full_sum_csv = results_dir / f"{args.prefix}_full_shootout_summary.csv"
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

    with full_sum_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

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
        srows = [r for r in all_rows if r["arm_id"].startswith(f"{sp}__") and r["gop_mode"] == "TL3_0B"]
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
            if not (cand.startswith("E") or cand.startswith("R4_")):
                continue
            for base in ("B1_Rolling_EP", "B2_ZeroABI_v1_MidFrame", "B3_Serval_v2_R4", "B4_EW_RS_Tuned"):
                if base not in by_arm_l0:
                    continue
                dl0, tl0_lo, tl0_hi, bl0_lo, bl0_hi = cluster_stats_diff(by_arm_l0[cand], by_arm_l0[base])
                dall, tall_lo, tall_hi, ball_lo, ball_hi = cluster_stats_diff(by_arm_all[cand], by_arm_all[base])
                dfrz, tfrz_lo, tfrz_hi, bfrz_lo, bfrz_hi = cluster_stats_diff(by_arm_frz[cand], by_arm_frz[base])
                base_frz_mean = statistics.mean(statistics.mean(v) for v in by_arm_frz[base].values())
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

    print(f"[OK] {args.prefix} complete! Wrote {full_sum_csv} and {gate_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
