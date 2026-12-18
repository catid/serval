#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Round-4.1 Stage-1 Honest Baseline & Round-3 Re-Evaluation Driver (ZERO Tracks Cut!).

Closes Fable Pass-2 E1, E2, E5, E9, E10, E11, E12:
  1. Symmetric 7-point alpha tuning strictly on `tune_01_moonwalk` across BOTH open-loop
     and closed-loop tune cells with the exact same balanced Gate-G objective used in Stage 2,
     covering B2, B2_NACK, B4_Tuned, B4_Paced_Tau, B4_NACK, E2, E5, E7, E10 (`E9`).
  2. Full held-out 8-clip evaluation across ALL 6 suites (`OPEN_tau50` across TL3_0B/IPPP/IBBP +
     5 closed-loop `(tau, RTT)` suites) and ALL baseline + E1..E10 arms + 2x2 E10 ablation,
     including `B4_EW_RS_Paced_Tau` (`E2`) and `B2_ZeroABI_v1_NACK` / `B4_EW_RS_NACK` (`E5`).
  3. Hard fail-closed assertion on `0` wire-budget overshoot trials (`wire_ratio <= 1.250000`)
     and `0` decoder errors, plus literal §5.3 Student-t CI `Gate G` (`gate_g_ci_sec53`),
     Holm-Bonferroni step-down multiplicity-corrected `gate_g_holm`, and point-estimate
     `gate_g_point` (`E1`).
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from run_uep_eval import CHANNELS, export_traces_tsv, percentile

T_CRIT_DF7_95 = 2.3646242515927844  # Exact two-sided 95% Student-t critical value for 8 clips (df = 7)
UNIFIED_ALPHA_GRID: Tuple[float, ...] = (0.30, 0.45, 0.55, 0.65, 0.75, 0.85, 1.00)
CLEAN_GIT_SHA_RE = re.compile(r"^[0-9a-f]{12}$")
BIN_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SHARED_REQUIRED_RAW_COLS = {
    "arm_id", "engine", "channel", "gop_mode", "trace_id", "seeds", "media_bytes", "wire_bytes", "wire_ratio",
    "max_seed_wire_ratio", "overshoot_trials", "chrono_overshoot_trials", "max_chrono_excess_bytes",
    "backdated_events", "pli_sent", "pli_wire_bytes", "nack_sent", "retx_sent", "retx_wire_bytes",
    "libserval_verified_pkts", "sim_verified_pkts", "capacity_exceeded", "decoder_errors",
    "seed_receipts", "verified", "git_sha", "bin_sha256",
}


def validate_and_extract_dataset_provenance(
    rows: Sequence[Dict[str, str]],
    source_label: str,
    expected_tuple: Optional[Tuple[str, str]] = None,
) -> Tuple[str, str]:
    """Validate clean 12-hex `git_sha` + 64-hex `bin_sha256` on EVERY row and enforce a single dataset tuple (`R44-P2-8`)."""
    if not rows:
        raise RuntimeError(f"Empty dataset for provenance validation: {source_label}")
    seen: set[Tuple[str, str]] = set()
    for idx, r in enumerate(rows, 1):
        gsha = (r.get("git_sha") or "").strip()
        bsha = (r.get("bin_sha256") or "").strip()
        if not CLEAN_GIT_SHA_RE.fullmatch(gsha):
            raise RuntimeError(
                f"Invalid or dirty git_sha={gsha!r} at {source_label} row {idx} (require clean 12-hex ^[0-9a-f]{{12}}$)"
            )
        if not BIN_SHA256_RE.fullmatch(bsha):
            raise RuntimeError(
                f"Invalid bin_sha256={bsha!r} at {source_label} row {idx} (require 64-hex ^[0-9a-f]{{64}}$)"
            )
        seen.add((gsha, bsha))
    if len(seen) != 1:
        raise RuntimeError(f"Mixed provenance tuples in {source_label}: {sorted(seen)}")
    sole = next(iter(seen))
    if expected_tuple is not None and sole != expected_tuple:
        raise RuntimeError(f"Provenance mismatch in {source_label}: got {sole}, expected {expected_tuple}")
    return sole


def load_and_audit_raw_eval_csv(
    csv_path: Path,
    expected_prov: Optional[Tuple[str, str]] = None,
) -> Tuple[List[Dict[str, str]], Tuple[str, str]]:
    """Fail-closed raw CSV loader verifying schema, per-row clean provenance, 4W<=5M, 0 backdated admissions,
    and per-seed chronological receipts across every individual seed run (`R44-P1-4`, `R44-P2-8`)."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        raw_rdr = csv.reader(fh, strict=True)
        try:
            raw_hdr = next(raw_rdr)
        except StopIteration as exc:
            raise RuntimeError(f"Empty raw CSV header: {csv_path}") from exc
        header = [h.strip() for h in raw_hdr]
        if not header or any(not h for h in header):
            raise RuntimeError(f"Blank header column in raw CSV: {csv_path}")
        if len(set(header)) != len(header):
            dups = sorted(h for h in set(header) if header.count(h) > 1)
            raise RuntimeError(f"Duplicate header column(s) {dups} in raw CSV: {csv_path}")
        missing = SHARED_REQUIRED_RAW_COLS - set(header)
        if missing:
            raise RuntimeError(f"Missing required raw CSV columns in {csv_path}: {sorted(missing)}")
        ncols = len(header)
        rows = []
        for lineno, raw_row in enumerate(raw_rdr, start=2):
            if not raw_row:
                continue
            if len(raw_row) != ncols:
                raise RuntimeError(
                    f"Ragged row width at {csv_path}:{lineno}: got {len(raw_row)} columns, expected {ncols}"
                )
            rows.append({header[i]: raw_row[i] for i in range(ncols)})
    if not rows:
        raise RuntimeError(f"Empty raw CSV: {csv_path}")
    prov = validate_and_extract_dataset_provenance(rows, str(csv_path), expected_tuple=expected_prov)

    for idx, r in enumerate(rows, 1):
        n_seeds = int(r["seeds"])
        media_tot = int(r["media_bytes"])
        wire_tot = int(r["wire_bytes"])
        if n_seeds <= 0 or (media_tot % n_seeds) != 0:
            raise RuntimeError(f"Invalid seeds/media_bytes at {csv_path}:{idx}: seeds={n_seeds}, media={media_tot}")
        media_per_seed = media_tot // n_seeds
        if (
            int(r["verified"]) != 1
            or int(r["overshoot_trials"]) != 0
            or int(r["chrono_overshoot_trials"]) != 0
            or int(r["max_chrono_excess_bytes"]) != 0
            or int(r["backdated_events"]) != 0
            or int(r["decoder_errors"]) != 0
        ):
            raise RuntimeError(
                f"Audit failure in {csv_path}:{idx} on {r['arm_id']} {r['trace_id']}: "
                f"overshoots={r['overshoot_trials']}, chrono_overshoots={r['chrono_overshoot_trials']}, "
                f"max_excess={r['max_chrono_excess_bytes']}, backdated={r['backdated_events']}, "
                f"dec_errs={r['decoder_errors']}"
            )
        if wire_tot * 1000 > media_tot * 1250:
            raise RuntimeError(f"Aggregate 4W<=5M violation in {csv_path}:{idx} on {r['arm_id']} {r['trace_id']}")
        pli_n = int(r["pli_sent"])
        pli_b = int(r["pli_wire_bytes"])
        if (pli_n == 0) != (pli_b == 0):
            raise RuntimeError(f"PLI count/bytes mismatch in {csv_path}:{idx}: pli_sent={pli_n}, pli_wire_bytes={pli_b}")
        retx_n = int(r["retx_sent"])
        retx_b = int(r["retx_wire_bytes"])
        if (retx_n == 0) != (retx_b == 0):
            raise RuntimeError(f"Retx count/bytes mismatch in {csv_path}:{idx}: retx_sent={retx_n}, retx_wire_bytes={retx_b}")

        # Verify independent per-seed receipts (`wire_b:nack_n:retx_n:retx_b:pli_n:pli_b:ex_b:bd_n` x n_seeds)
        rec_str = (r.get("seed_receipts") or "").strip()
        parts = [p for p in rec_str.split(";") if p]
        if len(parts) != n_seeds:
            raise RuntimeError(f"Expected {n_seeds} per-seed receipts at {csv_path}:{idx}, got {len(parts)}")
        sum_w = sum_nack = sum_retx = sum_retx_b = sum_pli = sum_pli_b = 0
        for si, tok in enumerate(parts):
            fields = tok.split(":")
            if len(fields) != 8:
                raise RuntimeError(f"Malformed seed receipt {tok!r} at {csv_path}:{idx} seed {si}")
            sw, snack, sretx, sretx_b, spli, spli_b, sex, sbd = (int(v) for v in fields)
            if sw * 1000 > media_per_seed * 1250:
                raise RuntimeError(
                    f"Per-seed 4W<=5M ceiling violation at {csv_path}:{idx} seed {si}: wire={sw}, media={media_per_seed}"
                )
            if sex != 0 or sbd != 0:
                raise RuntimeError(
                    f"Per-seed chronological/backdate violation at {csv_path}:{idx} seed {si}: ex={sex}, bd={sbd}"
                )
            sum_w += sw
            sum_nack += snack
            sum_retx += sretx
            sum_retx_b += sretx_b
            sum_pli += spli
            sum_pli_b += spli_b
        if (
            sum_w != wire_tot
            or sum_nack != int(r["nack_sent"])
            or sum_retx != retx_n
            or sum_retx_b != retx_b
            or sum_pli != pli_n
            or sum_pli_b != pli_b
        ):
            raise RuntimeError(f"Per-seed receipt sum mismatch at {csv_path}:{idx} on {r['arm_id']} {r['trace_id']}")
    return rows, prov


def student_t7_cdf(t_val: float) -> float:
    """Exact closed-form Student-t CDF for df = 7 (machine-precision elementary form)."""
    if math.isnan(t_val):
        return 0.5
    if math.isinf(t_val):
        return 1.0 if t_val > 0.0 else 0.0
    theta = math.atan(t_val / math.sqrt(7.0))
    c = math.cos(theta)
    s = math.sin(theta)
    c2 = c * c
    poly = 1.0 + (2.0 / 3.0) * c2 + (8.0 / 15.0) * c2 * c2
    return min(1.0, max(0.0, 0.5 + (theta + s * c * poly) / math.pi))


def one_sided_t7_pvalue_geq(diffs: Sequence[float], threshold: float) -> float:
    """One-sided p-value for H0: mu <= threshold vs H1: mu > threshold (df = 7)."""
    n = len(diffs)
    obs = statistics.mean(diffs)
    if n < 2:
        return 0.0 if obs > threshold else 1.0
    sd = statistics.stdev(diffs)
    if sd <= 1e-12:
        return 0.0 if obs >= threshold else 1.0
    se = sd / math.sqrt(n)
    t_stat = (obs - threshold) / se
    return 1.0 - student_t7_cdf(t_stat)


def one_sided_t7_pvalue_leq(diffs: Sequence[float], threshold: float) -> float:
    """One-sided p-value for H0: mu >= threshold vs H1: mu < threshold (df = 7)."""
    n = len(diffs)
    obs = statistics.mean(diffs)
    if n < 2:
        return 0.0 if obs < threshold else 1.0
    sd = statistics.stdev(diffs)
    if sd <= 1e-12:
        return 0.0 if obs <= threshold else 1.0
    se = sd / math.sqrt(n)
    t_stat = (threshold - obs) / se
    return 1.0 - student_t7_cdf(t_stat)


def unified_tune_objective(row: Dict[str, str]) -> float:
    """Symmetric tune objective used identically across ALL baseline and R4/UEP arms (`E9`)."""
    return (
        float(row["playable_l0_pct"])
        + 0.65 * float(row["playable_all_pct"])
        - 0.60 * float(row["freeze_pct"])
    )


def cluster_stats_diff(
    by_clip_cand: Dict[str, List[float]],
    by_clip_base: Dict[str, List[float]],
    iters: int = 4000,
    seed: int = 20261217,
) -> Tuple[float, float, float, float, float, List[float]]:
    """Return `(mean_diff, t_ci_lo, t_ci_hi, boot_ci_lo, boot_ci_hi, clip_diffs)` across 8 held-out clips."""
    clips = sorted(set(by_clip_cand.keys()) & set(by_clip_base.keys()))
    diffs = [statistics.mean(by_clip_cand[c]) - statistics.mean(by_clip_base[c]) for c in clips]
    n = len(diffs)
    obs = statistics.mean(diffs)
    if n < 2:
        return obs, obs, obs, obs, obs, diffs
    sd = statistics.stdev(diffs)
    half_t = T_CRIT_DF7_95 * sd / math.sqrt(n)

    rng = random.Random(seed)
    boots = [statistics.mean([diffs[rng.randrange(n)] for _ in range(n)]) for _ in range(iters)]
    boots.sort()
    return obs, obs - half_t, obs + half_t, boots[int(0.025 * iters)], boots[int(0.975 * iters)], diffs


def compute_gate_g_rows(
    all_rows: Sequence[Dict[str, str]],
    suites_tl3: Sequence[str],
    cand_predicate,
) -> List[Dict[str, object]]:
    """Compute literal §5.3 CI Gate G, Holm-Bonferroni step-down Gate G, and point-estimate Gate G (`E1`)."""
    canonical_bases = ("B1_Rolling_EP", "B2_ZeroABI_v1_MidFrame", "B3_Serval_v2_R4", "B4_EW_RS_Tuned")
    upgraded_bases = ("B4_EW_RS_Paced_Tau", "B2_ZeroABI_v1_NACK", "B4_EW_RS_NACK")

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
            if not cand_predicate(cand):
                continue
            for base in canonical_bases + upgraded_bases:
                if base not in by_arm_l0:
                    continue
                tier = "canonical_4" if base in canonical_bases else "upgraded_paced_nack"
                dl0, tl0_lo, tl0_hi, bl0_lo, bl0_hi, diffs_l0 = cluster_stats_diff(by_arm_l0[cand], by_arm_l0[base])
                dall, tall_lo, tall_hi, _ball_lo, _ball_hi, diffs_all = cluster_stats_diff(
                    by_arm_all[cand], by_arm_all[base]
                )
                dfrz, tfrz_lo, tfrz_hi, _bfrz_lo, _bfrz_hi, diffs_frz = cluster_stats_diff(
                    by_arm_frz[cand], by_arm_frz[base]
                )
                base_frz_mean = statistics.mean(statistics.mean(v) for v in by_arm_frz[base].values())
                frz_red_pct = -100.0 * dfrz / max(1e-6, base_frz_mean)

                # 1. Legacy point-estimate check (for transparent side-by-side comparison)
                point_pass = int(((dl0 >= 0.50) or (frz_red_pct >= 15.0)) and (dall >= -0.50))

                # 2. Exact literal §5.3 CI Gate G predicate (`E1`):
                #    G(b) = [(L_b >= 0.50) or (C_b >= 15.0%)] and (A_b >= -0.50) and (F_b <= 0.0)
                ci_sec53_pass = int(
                    ((tl0_lo >= 0.50) or (frz_red_pct >= 15.0))
                    and (tall_lo >= -0.50)
                    and (tfrz_hi <= 0.0)
                )

                # 3. Valid Intersection-Union + Bonferroni-Disjunction one-sided Student-t (df=7) p-value (`P1-5`):
                #    - Paired per-clip relative freeze margin `0.85 * b_frz_i - c_frz_i >= 0` (exact paired variance!)
                #    - Valid 2-arm disjunction multiplicity bound `p_disj = min(1.0, 2.0 * min(p_l0_gain, p_frz_gain15))`
                #    - Full float64 precision retained through Holm-Bonferroni step-down before CSV rounding!
                common_clips = sorted(set(by_arm_frz[cand].keys()) & set(by_arm_frz[base].keys()))
                diffs_rel_frz15 = [
                    0.85 * statistics.mean(by_arm_frz[base][cl]) - statistics.mean(by_arm_frz[cand][cl])
                    for cl in common_clips
                ]
                p_l0_gain = one_sided_t7_pvalue_geq(diffs_l0, 0.50)
                p_frz_gain15 = one_sided_t7_pvalue_geq(diffs_rel_frz15, 0.0)
                p_disj = min(1.0, 2.0 * min(p_l0_gain, p_frz_gain15))
                p_all_noninf = one_sided_t7_pvalue_geq(diffs_all, -0.50)
                p_frz_noninf = one_sided_t7_pvalue_leq(diffs_frz, 0.0)
                p_conj = max(p_disj, p_all_noninf, p_frz_noninf)

                gate_rows.append(
                    {
                        "suite": sp,
                        "candidate": cand,
                        "baseline": base,
                        "baseline_tier": tier,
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
                        "_p_conj_exact": p_conj,
                        "p_conj_raw": p_conj,
                        "p_conj_holm": 1.0,
                        "gate_g_vs_base": ci_sec53_pass,
                        "gate_g_ci_sec53": ci_sec53_pass,
                        "gate_g_holm": 0,
                        "gate_g_point": point_pass,
                    }
                )

    # Apply Holm-Bonferroni step-down multiplicity correction on full unrounded float64 p-values!
    by_family: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, gr in enumerate(gate_rows):
        by_family[(str(gr["candidate"]), str(gr["baseline_tier"]))].append(idx)

    for (_cand, _tier), idxs in by_family.items():
        m = len(idxs)
        sorted_idxs = sorted(idxs, key=lambda i: float(gate_rows[i]["_p_conj_exact"]))
        running_max_adj = 0.0
        still_rejecting = True
        for rank, row_idx in enumerate(sorted_idxs):
            raw_p = float(gate_rows[row_idx]["_p_conj_exact"])
            adj_p = min(1.0, max(running_max_adj, raw_p * float(m - rank)))
            running_max_adj = adj_p
            gate_rows[row_idx]["p_conj_raw"] = round(raw_p, 6)
            gate_rows[row_idx]["p_conj_holm"] = round(adj_p, 6)
            if still_rejecting and adj_p <= 0.025:
                gate_rows[row_idx]["gate_g_holm"] = 1
            else:
                still_rejecting = False
                gate_rows[row_idx]["gate_g_holm"] = 0

    for gr in gate_rows:
        gr.pop("_p_conj_exact", None)

    return gate_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Round-4.1 Stage-1 Honest Evaluation Suite")
    ap.add_argument("--build-dir", default="/tmp/serval_r41_exp_on_prod")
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

    tunable_engines = (
        "B2_ZeroABI_v1_MidFrame",
        "B2_ZeroABI_v1_NACK",
        "B4_EW_RS_Tuned",
        "B4_EW_RS_Paced_Tau",
        "B4_EW_RS_NACK",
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

        # 1. Symmetric Unified Tuning Pass strictly on tune_01_moonwalk (open + closed, identical grid & objective! E9)
        tune_jobs = tdir / "tune_jobs.tsv"
        tune_csv = results_dir / f"{args.prefix}_tune_grid.csv"
        tlines: List[str] = []
        for eng in tunable_engines:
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

        tune_rows, tune_prov = load_and_audit_raw_eval_csv(tune_csv)
        tscores: Dict[Tuple[str, float], List[float]] = defaultdict(list)
        for r in tune_rows:
            tscores[(r["engine"], float(r["alpha_mid"]))].append(unified_tune_objective(r))

        best_alpha: Dict[str, float] = {}
        for eng in tunable_engines:
            best_alpha[eng] = max(
                (a for (e, a) in tscores if e == eng),
                key=lambda a: statistics.mean(tscores[(eng, a)]),
            )
        print(f"[TUNE {args.prefix}] Symmetric 7-pt open+closed grid on tune_01_moonwalk: {best_alpha}")

        # 2. Full Held-Out 8-Clip Evaluation across ALL 6 Suites + 2x2 E10 Ablation + Paced/NACK Baselines
        eval_jobs = tdir / "eval_jobs.tsv"
        raw_csv = results_dir / f"{args.prefix}_eval_raw.csv"
        jlines: List[str] = []

        open_arms = (
            ("B0_Isolated_EP", "B0_Isolated_EP", 0.50),
            ("B1_Rolling_EP", "B1_Rolling_EP", 0.50),
            ("B2_ZeroABI_v1_MidFrame", "B2_ZeroABI_v1_MidFrame", best_alpha["B2_ZeroABI_v1_MidFrame"]),
            ("B3_Serval_v2_R4", "B3_Serval_v2_R4", 0.50),
            ("B4_EW_RS_Tuned", "B4_EW_RS_Tuned", best_alpha["B4_EW_RS_Tuned"]),
            ("B4_EW_RS_Paced_Tau", "B4_EW_RS_Paced_Tau", best_alpha["B4_EW_RS_Paced_Tau"]),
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

        # 2x2 E10 Diagnostic Ablation on OPEN_tau50 TL3_0B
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
            ("B2_ZeroABI_v1_NACK", "B2_ZeroABI_v1_NACK", best_alpha["B2_ZeroABI_v1_NACK"]),
            ("B3_Serval_v2_R4", "B3_Serval_v2_R4", 0.50),
            ("B4_EW_RS_Tuned", "B4_EW_RS_Tuned", best_alpha["B4_EW_RS_Tuned"]),
            ("B4_EW_RS_Paced_Tau", "B4_EW_RS_Paced_Tau", best_alpha["B4_EW_RS_Paced_Tau"]),
            ("B4_EW_RS_NACK", "B4_EW_RS_NACK", best_alpha["B4_EW_RS_NACK"]),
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

    # 3. Audit every single raw row & per-seed receipt for strict causal wire ceiling, clean provenance & 0 decoder errors!
    raw_rows, (git_sha, bin_sha) = load_and_audit_raw_eval_csv(raw_csv, expected_prov=tune_prov)

    max_wire_ratio = max(float(r["wire_ratio"]) for r in raw_rows)
    max_seed_wr = max(float(r["max_seed_wire_ratio"]) for r in raw_rows)
    tot_overshoots = sum(int(r["overshoot_trials"]) for r in raw_rows)
    tot_chrono_overshoots = sum(int(r["chrono_overshoot_trials"]) for r in raw_rows)
    max_chrono_excess = max(int(r["max_chrono_excess_bytes"]) for r in raw_rows)
    tot_backdated = sum(int(r["backdated_events"]) for r in raw_rows)
    tot_dec_errs = sum(int(r["decoder_errors"]) for r in raw_rows)
    tot_cap_exc = sum(int(r["capacity_exceeded"]) for r in raw_rows)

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
                "max_seed_wire_ratio": round(max(float(r["max_seed_wire_ratio"]) for r in rows), 6),
                "overshoot_trials": sum(int(r["overshoot_trials"]) for r in rows),
                "chrono_overshoot_trials": sum(int(r["chrono_overshoot_trials"]) for r in rows),
                "max_chrono_excess_bytes": max(int(r["max_chrono_excess_bytes"]) for r in rows),
                "backdated_events": sum(int(r["backdated_events"]) for r in rows),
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
                "pli_sent": sum(int(r["pli_sent"]) for r in rows),
                "pli_wire_bytes": sum(int(r["pli_wire_bytes"]) for r in rows),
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

    with sum_csv.open("w", encoding="utf-8", newline="") as fh:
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
    gate_rows = compute_gate_g_rows(raw_rows, suites_tl3, lambda c: c.startswith("E"))
    for gr in gate_rows:
        gr["git_sha"] = git_sha
        gr["bin_sha256"] = bin_sha

    gate_csv = results_dir / f"{args.prefix}_gate_g_audit.csv"
    with gate_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(gate_rows[0].keys()))
        w.writeheader()
        w.writerows(gate_rows)

    print(
        f"[OK] {args.prefix} complete! rows={len(raw_rows)}, max_wire_ratio={max_wire_ratio:.6f}, "
        f"max_seed_wire_ratio={max_seed_wr:.6f} (<=1.250000), overshoots={tot_overshoots}, "
        f"chrono_overshoots={tot_chrono_overshoots}, max_chrono_excess={max_chrono_excess}, "
        f"backdated_events={tot_backdated}, cap_exceeded={tot_cap_exc}, dec_errs={tot_dec_errs}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
