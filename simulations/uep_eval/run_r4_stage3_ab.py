#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
"""Round-4 Stage-3A Compiled-Library Paired ABBA Benchmarks:
  1. R4-K05 (0-wire Winograd/Rader Reduced DFTs: d=3 4->1 mul, d=5 16->5 mul)
     15-round pinned paired ABBA (`base` vs `cand` binaries) across W={64,128,1024,4096,16384},
     both `r4` (encoder emit_p50_ns / emit_mean_ns / combined_ns) and `m2` (decoder dec_gbs),
     across all 6 x86-64 ISAs (`avx512_gfni`, `avx512`, `avx2_gfni`, `avx2`, `ssse3`, `scalar`).
  2. Multi-ISA Forced-ISA Paired ABBA Sweep of Jeff Reid Self-Reciprocal (`R4_SR` / `R6_SR`,
     Credit: Correspondence with Jeff Reid <jeffareid@jeffareid.net>) vs `M1_Schur`, `GF16_M3`,
     `GF32_M4`, and `STREAM_R4` across all 6 x86-64 ISAs (`1T` & `8T`, `L1_L2_warm` & `Cold_SFU_32x`).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def parse_kv_line(out: str) -> Dict[str, str]:
    kv: Dict[str, str] = {}
    for line in out.splitlines():
        if line.startswith("bench_serval_v2 "):
            for tok in line.strip().split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
    return kv


def ci95_hw(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    return 1.96 * statistics.stdev(vals) / math.sqrt(len(vals))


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
    ap = argparse.ArgumentParser(description="Run Stage-3A R4-K05 ABBA and Multi-ISA Jeff Reid SR4/SR6 A/B")
    ap.add_argument("--base-bin", default="/tmp/serval_r4_k05_base/bench_serval_v2")
    ap.add_argument("--cand-bin", default="/tmp/serval_r4_k05_cand/bench_serval_v2")
    ap.add_argument("--sfu-bin", default="/tmp/serval_r4_exp_on_prod/serval_uep_sfu_bench")
    ap.add_argument("--abba-cpu", type=int, default=46)
    ap.add_argument("--abba-blocks", type=int, default=9)
    ap.add_argument("--skip-sr-ab", action="store_true", help="Skip multi-ISA SR4/SR6 sweep if already up to date")
    args = ap.parse_args()

    results_dir = Path(__file__).resolve().parent / "results"
    k05_csv = results_dir / "r4_stage3_k05_abba.csv"
    sr_csv = results_dir / "r4_stage3_multi_isa_sr_ab.csv"

    isas = ("avx512_gfni", "avx512", "avx2_gfni", "avx2", "ssse3", "scalar")
    r4_ws = (64, 128, 1024, 4096, 16384)
    m2_ws = (128, 1024, 4096)

    k05_rows = []

    print(f"[Stage-3A] Running {args.abba_blocks}-block pinned ABBA for R4-K05 on CPU {args.abba_cpu}...")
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
            d_val = 3 if w <= 128 else 5
            k05_rows.append({
                "suite": "r4_encode",
                "isa": isa,
                "w": w,
                "d": d_val,
                "metric": "emit_p50_ns",
                "base_median": round(b_med, 2),
                "cand_k05_median": round(c_med, 2),
                "speedup_x": round(b_med / max(1e-6, c_med), 4),
                "emit_mean_speedup_x": round(b_mn / max(1e-6, c_mn), 4),
                "combined_speedup_x": round(b_cb / max(1e-6, c_cb), 4),
                "blocks": args.abba_blocks,
                "verified": 1,
            })
            print(f"  r4_encode | {isa:11s} | W={w:5d} (d={d_val}) | emit_p50: {b_med:7.1f} -> {c_med:7.1f} ns ({b_med/c_med:.3f}x) | emit_mean: {b_mn/c_mn:.3f}x | combined: {b_cb/c_cb:.3f}x")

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
            d_val = 3 if w <= 128 else 5
            k05_rows.append({
                "suite": "m2_decode_loss10",
                "isa": isa,
                "w": w,
                "d": d_val,
                "metric": "dec_gbs",
                "base_median": round(bg, 4),
                "cand_k05_median": round(cg, 4),
                "speedup_x": round(cg / max(1e-9, bg), 4),
                "emit_mean_speedup_x": round(cg / max(1e-9, bg), 4),
                "combined_speedup_x": round(cg / max(1e-9, bg), 4),
                "blocks": args.abba_blocks,
                "verified": 1,
            })
            print(f"  m2_decode | {isa:11s} | W={w:5d} (d={d_val}) | dec_gbs:  {bg:7.3f} -> {cg:7.3f} GB/s ({cg/bg:.3f}x)")

    with k05_csv.open("w", encoding="utf-8", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(k05_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(k05_rows)
    print(f"[OK] Wrote {k05_csv}")

    if not args.skip_sr_ab:
        print("[Stage-3A] Running Multi-ISA Jeff Reid SR4/SR6 vs Cauchy/Tower A/B Sweep across cores 32-47...")
        subprocess.run(
            [
                "taskset", "-c", "32-47",
                args.sfu_bin,
                "--multi-isa-sr-ab", str(sr_csv),
                "--base-cpu", "32",
                "--rounds", "15",
            ],
            check=True,
        )
        print(f"[OK] Wrote {sr_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
