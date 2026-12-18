#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Round-4.4 Stage-3A Compiled-Library Paired Benchmarks (`E4`, `E8`, `E12`, `E14`, `O1..O5`):
  1. Single-Binary Direct `R4-K05` Fold-Kernel ABBA (`serval_uep_k05_fold_abba`, 15 paired 4-run B-A-A-B
     blocks with Student-t 95% CIs, zero cross-tree code-alignment confounding, plus split
     `fold_emit_ns` vs `nonfold_emit_ns` and `fold_share_pct`).
  2. End-to-End `bench_serval_v2` 15 alternating 2-run (`BA`/`AB`) paired blocks (`7` full `B-A-A-B`
     cycles + `B-A`, `base` vs `cand` binaries) across `r4` (`emit_p50_ns`, `emit_mean_ns`, `combined_ns`)
     and `m2` (`dec_gbs`), with Student-t 95% CIs and digest-bound SHA-256 binary build provenance.
  3. Multi-ISA Interleaved-ISA Paired Sweep of Jeff Reid Self-Reciprocal (`R4_SR` / `R6_SR`,
     Correspondence with Jeff Reid <jeffareid@jeffareid.net>) vs `M1_Schur`, `GF16_M3`, `GF32_M4`,
     and `STREAM_R4` across all 6 x86-64 ISAs (`1T` & `8T`, `L1_L2_warm` & `Cold_SFU_32x`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


STUDENT_T_975 = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    30: 2.0423,
}


def student_t_975(n: int) -> float:
    if n <= 1:
        return 0.0
    df = n - 1
    if df in STUDENT_T_975:
        return STUDENT_T_975[df]
    if df < 30:
        return 1.95996 + 2.372 / df
    return 1.95996 + 2.372 / df


def paired_geomean_and_ci95(num_vals: List[float], den_vals: List[float]) -> Tuple[float, float, float]:
    """Return geometric mean and Student-t 95% CI (geomean, lo, hi) for paired ratio `num / den` (`P1-3`)."""
    lrs = [math.log(max(1e-12, a) / max(1e-12, b)) for a, b in zip(num_vals, den_vals)]
    n = len(lrs)
    if n < 2:
        r = math.exp(lrs[0]) if n == 1 else 1.0
        return (r, r, r)
    mean_lr = statistics.mean(lrs)
    sd_lr = statistics.stdev(lrs)
    hw = student_t_975(n) * sd_lr / math.sqrt(n)
    return (math.exp(mean_lr), math.exp(mean_lr - hw), math.exp(mean_lr + hw))


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    nbytes = 0
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
            nbytes += len(chunk)
    if nbytes == 0:
        raise RuntimeError(f"Empty binary file: {p}")
    return h.hexdigest()


def resolve_digest_bound_provenance(bin_path: str, prov_path: str = "") -> Tuple[str, str]:
    """Verify digest-bound `<bin>.provenance.json` manifest (`R43-P2-8`): no live-checkout or script-HEAD fallback."""
    bpath = Path(bin_path).resolve()
    if not bpath.is_file():
        raise RuntimeError(f"Binary not found: {bpath}")
    actual_sha256 = sha256_file(str(bpath))
    mpath = Path(prov_path).resolve() if prov_path else Path(f"{bpath}.provenance.json")
    if not mpath.is_file():
        raise RuntimeError(
            f"Missing digest-bound build provenance manifest {mpath} for external binary {bpath} "
            f"(stamp at build time with stamp_binary_provenance.py)"
        )
    data = json.loads(mpath.read_text(encoding="utf-8"))
    rec_sha256 = str(data.get("bin_sha256", "")).strip()
    git_sha = str(data.get("git_sha", "")).strip()
    if rec_sha256 != actual_sha256:
        raise RuntimeError(
            f"Digest mismatch for {bpath}: manifest {mpath} has bin_sha256={rec_sha256}, "
            f"actual={actual_sha256}"
        )
    if not re.fullmatch(r"[0-9a-f]{12}(?:-dirty)?", git_sha):
        raise RuntimeError(f"Invalid git_sha '{git_sha}' in provenance manifest {mpath}")
    return (git_sha, actual_sha256)


def parse_kv_line(out: str) -> Dict[str, str]:
    kv: Dict[str, str] = {}
    for line in out.splitlines():
        if line.startswith("bench_serval_v2 "):
            for tok in line.strip().split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
    return kv


def run_cmd_pinned(cpu: int, cmd: List[str]) -> Dict[str, str]:
    res = subprocess.run(
        ["taskset", "-c", str(cpu)] + cmd,
        check=True,
        capture_output=True,
        text=True,
    )
    kv = parse_kv_line(res.stdout)
    if not kv or kv.get("verified") != "1":
        raise RuntimeError(f"Verification failed on {cmd}: stdout={res.stdout}")
    return kv


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Stage-3A Direct & End-to-End R4-K05 ABBA + Multi-ISA SR4/SR6 A/B")
    ap.add_argument("--base-bin", default="/tmp/serval_r44_main_prod/bench_serval_v2")
    ap.add_argument("--cand-bin", default="/tmp/serval_r44_exp_off_prod/bench_serval_v2")
    ap.add_argument("--base-provenance", default="", help="Optional <base-bin>.provenance.json path")
    ap.add_argument("--cand-provenance", default="", help="Optional <cand-bin>.provenance.json path")
    ap.add_argument("--direct-fold-bin", default="/tmp/serval_r44_exp_on/serval_uep_k05_fold_abba")
    ap.add_argument("--sfu-bin", default="/tmp/serval_r44_exp_on/serval_uep_sfu_bench")
    ap.add_argument("--abba-cpu", type=int, default=48)
    ap.add_argument("--base-cpu", type=int, default=48)
    ap.add_argument("--abba-blocks", type=int, default=15)
    ap.add_argument("--skip-sr-ab", action="store_true", help="Skip multi-ISA SR4/SR6 sweep if already up to date")
    args = ap.parse_args()

    results_dir = Path(__file__).resolve().parent / "results"
    k05_csv = results_dir / "r4_stage3_k05_abba.csv"
    direct_tmp_csv = results_dir / ".r4_k05_direct_tmp.csv"
    sr_csv = results_dir / "r4_stage3_multi_isa_sr_ab.csv"

    base_git_sha, base_sha256 = resolve_digest_bound_provenance(args.base_bin, args.base_provenance)
    cand_git_sha, cand_sha256 = resolve_digest_bound_provenance(args.cand_bin, args.cand_provenance)
    g_sha = f"{base_git_sha}:{cand_git_sha}"

    # 1. Run Single-Binary Direct Fold-Kernel + Split Fold-vs-NonFold Emit ABBA (15 blocks)
    print(f"[Stage-3A] Running {args.abba_blocks}-block Single-Binary Direct Fold ABBA on CPU {args.abba_cpu}...")
    subprocess.run(
        [
            args.direct_fold_bin,
            "--out-csv", str(direct_tmp_csv),
            "--cpu", str(args.abba_cpu),
            "--blocks", str(args.abba_blocks),
        ],
        check=True,
    )

    k05_rows: List[Dict[str, object]] = []
    with direct_tmp_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            k05_rows.append({
                "suite": row["suite"],
                "isa": row["isa"],
                "w": int(row["w"]),
                "d": int(row["d"]),
                "metric": row["metric"],
                "base_median": round(float(row["base_median"]), 2),
                "cand_k05_median": round(float(row["cand_k05_median"]), 2),
                "speedup_x": round(float(row["speedup_x"]), 4),
                "ci95_lo_x": round(float(row["ci95_lo_x"]), 4),
                "ci95_hi_x": round(float(row["ci95_hi_x"]), 4),
                "emit_mean_speedup_x": round(float(row["speedup_x"]), 4),
                "combined_speedup_x": round(float(row["speedup_x"]), 4),
                "fold_emit_ns": "" if row["suite"].startswith("o1_gf32_") else round(float(row["fold_emit_ns"]), 2),
                "nonfold_emit_ns": "" if row["suite"].startswith("o1_gf32_") else round(float(row["nonfold_emit_ns"]), 2),
                "fold_share_pct": round(float(row["fold_share_pct"]), 2),
                "blocks": int(row["blocks"]),
                "verified": int(row["verified"]),
                "git_sha": row["git_sha"],
                "bin_sha256": row["bin_sha256"],
            })
    direct_tmp_csv.unlink(missing_ok=True)

    # 2. Run End-to-End bench_serval_v2 15-block Paired ABBA (r4_encode & m2_decode_loss10)
    isas = ("avx512_gfni", "avx512", "avx2_gfni", "avx2", "ssse3", "scalar")
    r4_ws = (64, 128, 1024, 4096, 16384)
    m2_ws = (128, 1024, 4096)

    print(f"[Stage-3A] Running {args.abba_blocks} alternating 2-run (BA/AB) paired blocks of End-to-End bench_serval_v2 on CPU {args.abba_cpu}...")
    for isa in isas:
        for w in r4_ws:
            rollovers = 30 if (isa == "scalar" and w >= 4096) else (80 if w <= 1024 else 45)
            common = ["--suite", "r4", "--isa", isa, "--w", str(w), "--s", "1408",
                      "--cadence", "4", "--rollovers", str(rollovers), "--warmup", "1", "--reps", "5"]
            base_emit_p50, cand_emit_p50 = [], []
            base_emit_mean, cand_emit_mean = [], []
            base_comb, cand_comb = [], []

            for blk in range(args.abba_blocks):
                order = (("B", args.base_bin), ("A", args.cand_bin)) if (blk % 2 == 0) else (("A", args.cand_bin), ("B", args.base_bin))
                for tag, bpath in order:
                    kv = run_cmd_pinned(args.abba_cpu, [bpath] + common)
                    if tag == "B":
                        base_emit_p50.append(float(kv["emit_p50_ns"]))
                        base_emit_mean.append(float(kv["emit_mean_ns"]))
                        base_comb.append(float(kv["combined_ns"]))
                    else:
                        cand_emit_p50.append(float(kv["emit_p50_ns"]))
                        cand_emit_mean.append(float(kv["emit_mean_ns"]))
                        cand_comb.append(float(kv["combined_ns"]))

            b_med = statistics.median(base_emit_p50)
            c_med = statistics.median(cand_emit_p50)
            b_mn = statistics.median(base_emit_mean)
            c_mn = statistics.median(cand_emit_mean)
            b_cb = statistics.median(base_comb)
            c_cb = statistics.median(cand_comb)
            gm_sp, ci_lo, ci_hi = paired_geomean_and_ci95(base_emit_mean, cand_emit_mean)
            gm_cb, _, _ = paired_geomean_and_ci95(base_comb, cand_comb)
            d_val = 3 if w <= 128 else 5
            # Exact production fold share (pp.L - pp.scan_steps) / pp.L from r4_get_profile_params!
            prod_fold_shares = {64: 100.0 * 3.0 / 15.0, 128: 100.0 * 3.0 / 15.0,
                                1024: 100.0 * 9.0 / 85.0, 4096: 100.0 * 26.0 / 255.0, 16384: 100.0 * 26.0 / 255.0}
            k05_rows.append({
                "suite": "r4_encode",
                "isa": isa,
                "w": w,
                "d": d_val,
                "metric": "emit_mean_ns",
                "base_median": round(b_mn, 2),
                "cand_k05_median": round(c_mn, 2),
                "speedup_x": round(gm_sp, 4),
                "ci95_lo_x": round(ci_lo, 4),
                "ci95_hi_x": round(ci_hi, 4),
                "emit_mean_speedup_x": round(gm_sp, 4),
                "combined_speedup_x": round(gm_cb, 4),
                "fold_emit_ns": "",
                "nonfold_emit_ns": "",
                "fold_share_pct": round(prod_fold_shares.get(w, 100.0 / d_val), 2),
                "blocks": args.abba_blocks,
                "verified": 1,
                "git_sha": g_sha,
                "bin_sha256": f"{base_sha256}:{cand_sha256}",
            })
            print(f"  r4_encode   | {isa:11s} | W={w:5d} (d={d_val}) | emit_mean: {b_mn:7.1f} -> {c_mn:7.1f} ns (geomean {gm_sp:.3f}x [{ci_lo:.3f}, {ci_hi:.3f}]) | combined geomean: {gm_cb:.3f}x")

        for w in m2_ws:
            if isa == "scalar" and w >= 4096:
                continue
            reps = 3 if isa == "scalar" else 5
            common = ["--suite", "m2", "--isa", isa, "--w", str(w), "--s", "1408",
                      "--loss", "10", "--warmup", "1", "--reps", str(reps)]
            base_gbs, cand_gbs = [], []
            for blk in range(args.abba_blocks):
                order = (("B", args.base_bin), ("A", args.cand_bin)) if (blk % 2 == 0) else (("A", args.cand_bin), ("B", args.base_bin))
                for tag, bpath in order:
                    kv = run_cmd_pinned(args.abba_cpu, [bpath] + common)
                    if tag == "B":
                        base_gbs.append(float(kv["dec_gbs"]))
                    else:
                        cand_gbs.append(float(kv["dec_gbs"]))
            bg = statistics.median(base_gbs)
            cg = statistics.median(cand_gbs)
            gm_dec, ci_lo, ci_hi = paired_geomean_and_ci95(cand_gbs, base_gbs)
            d_val = 3 if w <= 128 else 5
            k05_rows.append({
                "suite": "m2_decode_loss10",
                "isa": isa,
                "w": w,
                "d": d_val,
                "metric": "dec_gbs",
                "base_median": round(bg, 4),
                "cand_k05_median": round(cg, 4),
                "speedup_x": round(gm_dec, 4),
                "ci95_lo_x": round(ci_lo, 4),
                "ci95_hi_x": round(ci_hi, 4),
                "emit_mean_speedup_x": round(gm_dec, 4),
                "combined_speedup_x": round(gm_dec, 4),
                "fold_emit_ns": "",
                "nonfold_emit_ns": "",
                "fold_share_pct": 0.0,
                "blocks": args.abba_blocks,
                "verified": 1,
                "git_sha": g_sha,
                "bin_sha256": f"{base_sha256}:{cand_sha256}",
            })
            print(f"  m2_decode   | {isa:11s} | W={w:5d} (d={d_val}) | dec_gbs:   {bg:7.3f} -> {cg:7.3f} GB/s (geomean {gm_dec:.3f}x [{ci_lo:.3f}, {ci_hi:.3f}])")

    with k05_csv.open("w", encoding="utf-8", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(k05_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(k05_rows)
    print(f"[OK] Wrote {k05_csv}")

    if not args.skip_sr_ab:
        end_cpu = args.base_cpu + 15
        print(f"[Stage-3A] Running Multi-ISA Interleaved Jeff Reid SR4/SR6 vs Cauchy/Tower A/B Sweep across cores {args.base_cpu}-{end_cpu}...")
        subprocess.run(
            [
                "taskset", "-c", f"{args.base_cpu}-{end_cpu}",
                args.sfu_bin,
                "--multi-isa-sr-ab", str(sr_csv),
                "--base-cpu", str(args.base_cpu),
                "--rounds", str(args.abba_blocks),
            ],
            check=True,
        )
        print(f"[OK] Wrote {sr_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
