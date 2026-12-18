#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Round-4.1 Stage-2 Live-Video UEP Breakthrough Shootout (`R4-A1..A8` & `E11` Champions).

Closes Fable Pass-2 E1, E2, E5, E9, E10, E11, E12:
  1. Uses the EXACT SAME 7-point `UNIFIED_ALPHA_GRID`, open+closed `tune_01_moonwalk` suite,
     and `unified_tune_objective` as Stage 1 (`E9` zero tuning asymmetry!).
  2. Evaluates all Round-4 Stage-2 algorithmic ablations (`R4_A1..A5`) and unified champions
     (`E11_R4_Unified_Champion`, `E11_R4_GF8_M1_Schur_Champion`) on the exact same CRN seeds,
     strict `4W <= 5M` causal wire budget, and 8 held-out clips across ALL 6 suites,
     merging cleanly with `r4_stage1_eval_raw.csv` (`B0..B5` incl. `B4_EW_RS_Paced_Tau`,
     `B2_ZeroABI_v1_NACK`, `B4_EW_RS_NACK`, and `E1..E10`).
  3. Audits literal §5.3 Student-t CI `Gate G` (`gate_g_ci_sec53`), Holm-Bonferroni step-down
     multiplicity-adjusted `gate_g_holm`, and point-estimate `gate_g_point` (`E1`).
  4. Runs held-out outage-duration generalization (`outage_18ms`, `outage_25ms`, `outage_32ms`,
     `outage_45ms`) and symmetric reverse-path outage (`rev_outage_ratio = 1.0` vs `0.25`)
     sensitivity (`E2`, `E5`), plus `+28 B` IPv4/UDP framing sensitivity.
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

from run_r4_stage1_eval import (
    UNIFIED_ALPHA_GRID,
    compute_gate_g_rows,
    unified_tune_objective,
)
from run_uep_eval import CHANNELS, export_traces_tsv, percentile

REQUIRED_RAW_COLS = {
    "arm_id", "engine", "channel", "gop_mode", "trace_id", "media_bytes", "wire_bytes", "wire_ratio",
    "overshoot_trials", "chrono_overshoot_trials", "max_chrono_excess_bytes",
    "nack_sent", "retx_sent", "retx_wire_bytes", "libserval_verified_pkts", "sim_verified_pkts",
    "capacity_exceeded", "decoder_errors", "verified", "git_sha", "bin_sha256",
}


def load_and_audit_raw_csv(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        missing = REQUIRED_RAW_COLS - set(rdr.fieldnames or ())
        if missing:
            raise RuntimeError(f"Missing required raw CSV columns in {csv_path}: {sorted(missing)}")
        rows = list(rdr)
    if not rows:
        raise RuntimeError(f"Empty raw CSV: {csv_path}")
    for r in rows:
        if (
            int(r["verified"]) != 1
            or int(r["overshoot_trials"]) != 0
            or int(r["chrono_overshoot_trials"]) != 0
            or int(r["max_chrono_excess_bytes"]) != 0
            or int(r["decoder_errors"]) != 0
        ):
            raise RuntimeError(
                f"Audit failure in {csv_path} on {r['arm_id']} {r['trace_id']}: "
                f"overshoots={r['overshoot_trials']}, chrono_overshoots={r['chrono_overshoot_trials']}, "
                f"max_excess={r['max_chrono_excess_bytes']}, dec_errs={r['decoder_errors']}"
            )
        if int(r["wire_bytes"]) * 1000 > int(r["media_bytes"]) * 1250:
            raise RuntimeError(f"Exact 4W<=5M violation in {csv_path} on {r['arm_id']} {r['trace_id']}")
        if r["git_sha"] in ("", "unknown") or r["bin_sha256"] in ("", "unavailable"):
            raise RuntimeError(f"Invalid provenance in {csv_path}: {r['git_sha']} / {r['bin_sha256']}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Round-4.1 Stage-2 Video Recovery Breakthrough Shootout")
    ap.add_argument("--build-dir", default="/tmp/serval_r41_exp_on_prod")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--stage1-raw", default="r4_stage1_eval_raw.csv")
    ap.add_argument("--prefix", default="r4_stage2")
    ap.add_argument("--udp-ip-overhead", type=int, default=0)
    ap.add_argument("--run-udpip28-sensitivity", action="store_true")
    ap.add_argument("--run-heldout-generalization", action="store_true", default=True)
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

    with tempfile.TemporaryDirectory(prefix="serval_r4_s2_") as tmp:
        tdir = Path(tmp)
        trace_tsv = tdir / "traces.tsv"
        meta = export_traces_tsv(traces_json, trace_tsv)

        tune_traces = [tid for tid, m in meta.items() if m["split"] == "tune" and m["gop_mode"] == "TL3_0B"]
        eval_traces_all = [tid for tid, m in meta.items() if m["split"] == "eval"]
        eval_traces_tl3 = [tid for tid, m in meta.items() if m["split"] == "eval" and m["gop_mode"] == "TL3_0B"]

        # 1. Symmetric tune strictly on tune_01_moonwalk (EXACT same 7-pt grid, suite & objective as Stage 1! E9)
        tune_jobs = tdir / "s2_tune_jobs.tsv"
        tune_csv = results_dir / f"{args.prefix}_tune_grid.csv"
        tlines: List[str] = []
        for eng in r4_arms:
            for alp in UNIFIED_ALPHA_GRID:
                for ch in CHANNELS:
                    for tid in tune_traces:
                        tlines.append(
                            f"{eng}_open_a{int(round(alp*100)):03d} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 100001\n"
                        )
                        tlines.append(
                            f"{eng}_clos60_a{int(round(alp*100)):03d} {eng} 0.250 {alp:.2f} 50.0 1 60.0 {ch} {tid} {args.seeds} 100501\n"
                        )
                        tlines.append(
                            f"{eng}_clos20_a{int(round(alp*100)):03d} {eng} 0.250 {alp:.2f} 50.0 1 20.0 {ch} {tid} {args.seeds} 100901\n"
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
                tscores[(r["engine"], float(r["alpha_mid"]))].append(unified_tune_objective(r))

        best_alpha: Dict[str, float] = {}
        for eng in r4_arms:
            best_alpha[eng] = max(
                (a for (e, a) in tscores if e == eng),
                key=lambda a: statistics.mean(tscores[(eng, a)]),
            )
        print(f"[TUNE {args.prefix}] Symmetric 7-pt open+closed grid on tune_01_moonwalk: {best_alpha}")

        # Read tuned baseline alphas from Stage-1 raw CSV so sensitivity sweeps use exact tuned baseline alphas!
        s1_rows = load_and_audit_raw_csv(results_dir / args.stage1_raw)
        s1_alpha: Dict[str, float] = {}
        for r in s1_rows:
            s1_alpha[r["engine"]] = float(r["alpha_mid"])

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

        # 3. Held-Out Outage Durations (18/25/32/45 ms) & Symmetric Reverse-Outage (rev=1.0 vs 0.25) Audit (`E2, E5`)
        if args.run_heldout_generalization:
            gen_arms = [
                ("B1_Rolling_EP", s1_alpha.get("B1_Rolling_EP", 0.50)),
                ("B2_ZeroABI_v1_NACK", s1_alpha.get("B2_ZeroABI_v1_NACK", 0.75)),
                ("B3_Serval_v2_R4", s1_alpha.get("B3_Serval_v2_R4", 0.50)),
                ("B4_EW_RS_Tuned", s1_alpha.get("B4_EW_RS_Tuned", 0.85)),
                ("B4_EW_RS_Paced_Tau", s1_alpha.get("B4_EW_RS_Paced_Tau", 0.75)),
                ("B4_EW_RS_NACK", s1_alpha.get("B4_EW_RS_NACK", 0.75)),
                ("E11_R4_Unified_Champion", best_alpha["E11_R4_Unified_Champion"]),
                ("E11_R4_GF8_M1_Schur_Champion", best_alpha["E11_R4_GF8_M1_Schur_Champion"]),
            ]
            heldout_chs = ("outage_18ms", "outage_25ms", "outage_32ms", "outage_45ms")
            gen_summary_rows: List[Dict[str, object]] = []

            for rev_ratio in (0.25, 1.00):
                g_jobs = tdir / f"s2_gen_rev{int(round(rev_ratio*100))}.tsv"
                g_raw = results_dir / f"{args.prefix}_outage_gen_rev{int(round(rev_ratio*100)):03d}_raw.csv"
                glines: List[str] = []
                for eng, alp in gen_arms:
                    for ch in heldout_chs:
                        for tid in eval_traces_tl3:
                            if rev_ratio == 0.25:
                                glines.append(
                                    f"OPEN_tau50__{eng} {eng} 0.250 {alp:.2f} 50.0 0 60.0 {ch} {tid} {args.seeds} 710001\n"
                                )
                            glines.append(
                                f"CLOSED_tau33_rtt60__{eng} {eng} 0.250 {alp:.2f} 33.3 1 60.0 {ch} {tid} {args.seeds} 720001\n"
                            )
                            glines.append(
                                f"CLOSED_tau50_rtt20__{eng} {eng} 0.250 {alp:.2f} 50.0 1 20.0 {ch} {tid} {args.seeds} 730001\n"
                            )
                g_jobs.write_text("".join(glines), encoding="utf-8")
                subprocess.run(
                    [
                        str(runner),
                        "--trace-tsv", str(trace_tsv),
                        "--jobs-tsv", str(g_jobs),
                        "--out-csv", str(g_raw),
                        "--threads", str(args.threads),
                        "--udp-ip-overhead", str(args.udp_ip_overhead),
                        "--rev-outage-ratio", f"{rev_ratio:.2f}",
                    ],
                    check=True,
                )
                g_rows = load_and_audit_raw_csv(g_raw)
                g_grp: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
                for r in g_rows:
                    sp, arm_s = r["arm_id"].split("__", 1)
                    g_grp[(sp, r["channel"], arm_s)].append(r)

                for (sp, ch_name, arm_s), rlist in sorted(g_grp.items()):
                    tot_m = sum(int(x["media_bytes"]) for x in rlist)
                    tot_w = sum(int(x["wire_bytes"]) for x in rlist)
                    gen_summary_rows.append(
                        {
                            "suite": sp,
                            "channel": ch_name,
                            "rev_outage_ratio": rev_ratio,
                            "arm": arm_s,
                            "cells": len(rlist),
                            "wire_ratio": round(tot_w / max(1, tot_m), 6),
                            "overshoot_trials": sum(int(x["overshoot_trials"]) for x in rlist),
                            "chrono_overshoot_trials": sum(int(x["chrono_overshoot_trials"]) for x in rlist),
                            "max_chrono_excess_bytes": max(int(x["max_chrono_excess_bytes"]) for x in rlist),
                            "playable_l0_pct": round(statistics.mean(float(x["playable_l0_pct"]) for x in rlist), 3),
                            "playable_all_pct": round(statistics.mean(float(x["playable_all_pct"]) for x in rlist), 3),
                            "freeze_ms_per_min": round(statistics.mean(float(x["freeze_ms_per_min"]) for x in rlist), 1),
                            "nack_sent": sum(int(x["nack_sent"]) for x in rlist),
                            "retx_sent": sum(int(x["retx_sent"]) for x in rlist),
                            "retx_wire_bytes": sum(int(x["retx_wire_bytes"]) for x in rlist),
                            "capacity_exceeded": sum(int(x["capacity_exceeded"]) for x in rlist),
                            "decoder_errors": sum(int(x["decoder_errors"]) for x in rlist),
                            "git_sha": rlist[0]["git_sha"],
                            "bin_sha256": rlist[0]["bin_sha256"],
                        }
                    )

            gen_csv = results_dir / f"{args.prefix}_heldout_outage_generalization.csv"
            with gen_csv.open("w", encoding="utf-8", newline="") as gfh:
                gw = csv.DictWriter(gfh, fieldnames=list(gen_summary_rows[0].keys()))
                gw.writeheader()
                gw.writerows(gen_summary_rows)
            print(f"[OK] Wrote held-out 18/25/32/45ms & rev-outage generalization summary: {gen_csv}")

        # 4. +28 B Full IPv4/UDP Framing Sensitivity
        if args.run_udpip28_sensitivity:
            u28_jobs = tdir / "s2_udpip28_jobs.tsv"
            u28_raw_csv = results_dir / f"{args.prefix}_udpip28_raw.csv"
            u28_sum_csv = results_dir / f"{args.prefix}_udpip28_sensitivity.csv"
            ulines: List[str] = []
            u28_arms = [
                ("B1_Rolling_EP", s1_alpha.get("B1_Rolling_EP", 0.50)),
                ("B3_Serval_v2_R4", s1_alpha.get("B3_Serval_v2_R4", 0.50)),
                ("B4_EW_RS_Tuned", s1_alpha.get("B4_EW_RS_Tuned", 0.85)),
                ("B4_EW_RS_Paced_Tau", s1_alpha.get("B4_EW_RS_Paced_Tau", 0.75)),
                ("B4_EW_RS_NACK", s1_alpha.get("B4_EW_RS_NACK", 0.75)),
                ("E10_V2_UEP_ScopedH_9CD", s1_alpha.get("E10_V2_UEP_ScopedH_9CD", 0.75)),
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
            u28_rows = load_and_audit_raw_csv(u28_raw_csv)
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
                    "chrono_overshoot_trials": sum(int(x["chrono_overshoot_trials"]) for x in rlist),
                    "max_chrono_excess_bytes": max(int(x["max_chrono_excess_bytes"]) for x in rlist),
                    "playable_l0_pct": round(statistics.mean(float(x["playable_l0_pct"]) for x in rlist), 4),
                    "playable_all_pct": round(statistics.mean(float(x["playable_all_pct"]) for x in rlist), 4),
                    "freeze_ms_per_min": round(statistics.mean(float(x["freeze_ms_per_min"]) for x in rlist), 2),
                    "nack_sent": sum(int(x["nack_sent"]) for x in rlist),
                    "retx_sent": sum(int(x["retx_sent"]) for x in rlist),
                    "retx_wire_bytes": sum(int(x["retx_wire_bytes"]) for x in rlist),
                    "capacity_exceeded": sum(int(x["capacity_exceeded"]) for x in rlist),
                    "decoder_errors": sum(int(x["decoder_errors"]) for x in rlist),
                    "git_sha": rlist[0]["git_sha"],
                    "bin_sha256": rlist[0]["bin_sha256"],
                })
            with u28_sum_csv.open("w", encoding="utf-8", newline="") as ufh:
                uw = csv.DictWriter(ufh, fieldnames=list(u28_out[0].keys()))
                uw.writeheader()
                uw.writerows(u28_out)
            print(f"[OK] Wrote +28B IPv4/UDP framing sensitivity summary: {u28_sum_csv}")

    s2_rows = load_and_audit_raw_csv(s2_raw_csv)

    all_rows = s1_rows + s2_rows
    git_shas = sorted({r["git_sha"] for r in all_rows})
    bin_shas = sorted({r["bin_sha256"] for r in all_rows})
    if len(git_shas) != 1 or len(bin_shas) != 1 or git_shas[0] in ("", "unknown") or bin_shas[0] in ("", "unavailable"):
        raise RuntimeError(f"Mismatched or missing Stage-1/Stage-2 provenance: git_shas={git_shas}, bin_shas={bin_shas}")
    git_sha = git_shas[0]
    bin_sha = bin_shas[0]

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
                "chrono_overshoot_trials": sum(int(r["chrono_overshoot_trials"]) for r in rows),
                "max_chrono_excess_bytes": max(int(r["max_chrono_excess_bytes"]) for r in rows),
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
                "retx_sent": sum(int(r["retx_sent"]) for r in rows),
                "retx_wire_bytes": sum(int(r["retx_wire_bytes"]) for r in rows),
                "libserval_verified_pkts": sum(int(r["libserval_verified_pkts"]) for r in rows),
                "sim_verified_pkts": sum(int(r["sim_verified_pkts"]) for r in rows),
                "capacity_exceeded": sum(int(r["capacity_exceeded"]) for r in rows),
                "decoder_errors": sum(int(r["decoder_errors"]) for r in rows),
                "verified": 1,
                "git_sha": git_sha,
                "bin_sha256": bin_sha,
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
    gate_rows = compute_gate_g_rows(
        all_rows,
        suites_tl3,
        lambda c: c.startswith("E") or c.startswith("R4_"),
    )
    for gr in gate_rows:
        gr["git_sha"] = git_sha
        gr["bin_sha256"] = bin_sha

    gate_csv = results_dir / f"{args.prefix}_gate_g_audit.csv"
    with gate_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(gate_rows[0].keys()))
        w.writeheader()
        w.writerows(gate_rows)

    for champ in ("E11_R4_Unified_Champion", "E11_R4_GF8_M1_Schur_Champion"):
        c4 = [g for g in gate_rows if g["candidate"] == champ and g["baseline_tier"] == "canonical_4"]
        up = [g for g in gate_rows if g["candidate"] == champ and g["baseline_tier"] == "upgraded_paced_nack"]
        print(
            f"[GATE G {champ}] canonical_4 (N={len(c4)}): sec53_ci={sum(int(g['gate_g_ci_sec53']) for g in c4)}/{len(c4)}, "
            f"holm={sum(int(g['gate_g_holm']) for g in c4)}/{len(c4)}, "
            f"point={sum(int(g['gate_g_point']) for g in c4)}/{len(c4)} | "
            f"upgraded_paced_nack (N={len(up)}): sec53_ci={sum(int(g['gate_g_ci_sec53']) for g in up)}/{len(up)}, "
            f"holm={sum(int(g['gate_g_holm']) for g in up)}/{len(up)}, "
            f"point={sum(int(g['gate_g_point']) for g in up)}/{len(up)}"
        )

    print(f"[OK] {args.prefix} complete! Wrote {full_sum_csv} and {gate_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
