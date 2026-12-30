#!/usr/bin/env python3
"""Report Serval output throughput alongside stream goodput from committed CSVs.

Surfaces three complementary throughput denominators without altering any
committed benchmark CSV or perf-gate floor:
  1. Stream Goodput (GB/s): total protected source stream processed per second.
  2. Emitted Repair Output (GB/s): newly generated repair bytes per second
     (both standalone `S / emit_p50_ns` and amortized `(S / cadence) / combined_ns`
     on encode, plus `emitted_repair_gbs` under symmetric channel loss).
  3. Reconstructed Lost-Byte Output (GB/s): newly solved erased source bytes per
     second (`dec_gbs * (lost / total_srcs)` from `bench_serval` deterministic
     SplitMix64 loss draws on `M2-DEC`, `recovered_media_GBps` on Priority/SFU,
     and `rebuilt_output_gbs` under symmetric channel loss).
"""

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import csv
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_SEED = 0x53455256414C3030
DEFAULT_WARMUP = 2
DEFAULT_REPS = 15
COLD_STREAMS_PER_THREAD = 32
MASK64 = 0xFFFFFFFFFFFFFFFF


def splitmix64_next(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return state, z


def exact_m2_loss_counts(
    w: int,
    loss_pct: int,
    threads: int = 1,
    cache_regime: str = "L1_L2_warm",
    warmup: int = DEFAULT_WARMUP,
    reps: int = DEFAULT_REPS,
    seed: int = DEFAULT_SEED,
) -> Tuple[int, int]:
    """Reproduce bench_serval M2-DEC deterministic (lost_srcs, total_srcs) counts."""
    is_cold = (cache_regime == "Cold_SFU_32x")
    if threads == 1 and not is_cold:
        per_pass_srcs = w * 4
        total_srcs = reps * per_pass_srcs
        if loss_pct == 0:
            return 0, total_srcs
        lost = 0
        limit = max(0, per_pass_srcs - 16)
        for pass_idx in range(warmup, warmup + reps):
            st = ((seed + pass_idx * 0x9E3779B97F4A7C15) & MASK64) ^ 0xCAFEBABE12345678
            for _ in range(limit):
                st, val = splitmix64_next(st)
                if (val % 100) < loss_pct:
                    lost += 1
        return lost, total_srcs

    spt = COLD_STREAMS_PER_THREAD if is_cold else 1
    per_pass_srcs = (w + 128) if is_cold else (w * 4)
    total_srcs = threads * spt * reps * per_pass_srcs
    if loss_pct == 0:
        return 0, total_srcs
    lost = 0
    limit = max(0, per_pass_srcs - 16)
    for tid in range(threads):
        tid_salt = (tid * 0xD1B54A32D192ED03) & MASK64
        base = seed ^ tid_salt
        for pass_idx in range(warmup, warmup + reps):
            for st_i in range(spt):
                ep_id = pass_idx * spt + st_i + 1
                ps = (base + ep_id * 0x9E3779B97F4A7C15) & MASK64
                st = ps ^ 0xCAFEBABE12345678
                for _ in range(limit):
                    st, val = splitmix64_next(st)
                    if (val % 100) < loss_pct:
                        lost += 1
    return lost, total_srcs


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def report_r4_encode(v2_rows: List[Dict[str, str]]) -> None:
    print("## 1. Rolling R4 Encode: Offered Stream Goodput vs. Emitted Repair Output (S = 1,408 B)")
    print()
    print("| ISA | W | Cadence | Threads | Regime | Offered Stream (`GB/s`) | Amortized Repair Out (`GB/s`) | Emit `p50` (`ns`) | Standalone Emit Out (`GB/s`) |")
    print("|:---|---:|---:|---:|:---|---:|---:|---:|---:|")
    for r in v2_rows:
        if r.get("suite") != "r4" or r.get("S") != "1408":
            continue
        isa = r["isa"]
        w = int(r["W"])
        cad = int(r["cadence"])
        th = int(r["threads"])
        reg = r["cache_regime"]
        if not (
            (isa == "avx512_gfni" and reg == "L1_L2_warm" and th == 1 and w in (128, 1024, 4096, 8192, 16384) and cad in (4, 10))
            or (isa == "avx512_gfni" and w == 1024 and cad == 4)
        ):
            continue
        s_bytes = float(r["S"])
        comb_ns = float(r["combined_ns"])
        emit_p50 = float(r["emit_p50_ns"])
        enc_gbs = float(r["enc_gbs"]) if r.get("enc_gbs") else (s_bytes * th / comb_ns)
        amort_rep_gbs = enc_gbs / float(cad)
        standalone_emit_gbs = s_bytes / emit_p50
        pct = 100.0 / float(cad)
        print(
            f"| `{isa}` | `{w:,}` | `{pct:.0f}%` (`1:{cad}`) | `{th}T` | `{reg}` | "
            f"**`{enc_gbs:.2f}`** | **`{amort_rep_gbs:.2f}`** | `{emit_p50:.0f}` | **`{standalone_emit_gbs:.2f}`** (/core) |"
        )
    print()


def report_m2_decode(v2_rows: List[Dict[str, str]]) -> None:
    print("## 2. Incremental M2-DEC Decode: Stream Goodput vs. Reconstructed Lost-Byte Output (S = 1,408 B)")
    print()
    print("| ISA | W | Loss | Threads | Regime | Realized Lost (`lost / srcs`) | Stream Goodput (`GB/s`) | Rebuilt Lost-Byte Out (`GB/s`) | Repair Ingest (`GB/s`/core) |")
    print("|:---|---:|---:|---:|:---|---:|---:|---:|---:|")
    for r in v2_rows:
        if r.get("suite") != "m2" or r.get("S") != "1408" or r.get("reorder") != "0":
            continue
        isa = r["isa"]
        if isa != "avx512_gfni":
            continue
        w = int(r["W"])
        loss = int(r["loss"])
        th = int(r["threads"])
        reg = r["cache_regime"]
        dec_gbs = float(r["dec_gbs"])
        rep_p50 = float(r["add_rep_p50_ns"]) if r.get("add_rep_p50_ns") else 0.0
        lost, total_srcs = exact_m2_loss_counts(w, loss, th, reg)
        frac = (float(lost) / float(total_srcs)) if total_srcs > 0 else 0.0
        rebuilt_gbs = dec_gbs * frac
        rep_ing = (1408.0 / rep_p50) if rep_p50 > 0.0 else 0.0
        rep_str = f"`{rep_ing:.2f}`" if rep_p50 > 0.0 else "—"
        print(
            f"| `{isa}` | `{w:,}` | `{loss}%` | `{th}T` | `{reg}` | "
            f"`{lost:,} / {total_srcs:,}` (`{frac * 100.0:.2f}%`) | "
            f"**`{dec_gbs:.2f}`** | **`{rebuilt_gbs:.2f}`** | {rep_str} |"
        )
    print()


def report_priority_sfu(sfu_rows: List[Dict[str, str]], sr_rows: List[Dict[str, str]]) -> None:
    print("## 3. 3-Tier Priority Media & Multi-Stream SFU: Stream Goodput vs. Wire & Rebuilt Output")
    print()
    print("| Engine | Operation | Regime | Threads | Streams | Stream Goodput (`GB/s`, med / mean) | Wire Output (`GB/s`) | Rebuilt Lost-Byte Out (`GB/s`) |")
    print("|:---|:---|:---|---:|---:|---:|---:|---:|")
    for r in sfu_rows:
        eng = r["engine"]
        if not eng.startswith("V2_UEP_"):
            continue
        th = int(r["threads"])
        if th not in (1, 8, 16):
            continue
        op = r["operation"]
        reg = r["cache_regime"]
        streams = int(r["total_concurrent_streams"])
        med = float(r["offered_media_GBps"])
        mean = float(r["mean_offered_GBps"])
        wire = float(r["wire_GBps"])
        rec = float(r["recovered_media_GBps"])
        wire_s = f"**`{wire:.2f}`**" if wire > 0.0 else "—"
        rec_s = f"**`{rec:.2f}`**" if rec > 0.0 else "—"
        print(f"| `{eng}` | `{op}` | `{reg}` | `{th}T` | `{streams}` | **`{med:.2f}`** / `{mean:.2f}` | {wire_s} | {rec_s} |")
    print()
    if sr_rows:
        print("### Multi-ISA Priority Decode & SFU Relay Output (`r4_stage3_multi_isa_sr_ab.csv`, `1T` & `8T` `Avx512Gfni`)")
        print()
        print("| Engine | Operation | Regime | Threads | Streams | Stream Goodput (`GB/s`, med / mean) | Wire Output (`GB/s`) | Rebuilt Lost-Byte Out (`GB/s`) |")
        print("|:---|:---|:---|---:|---:|---:|---:|---:|")
        for r in sr_rows:
            eng = r["engine"]
            if r.get("isa") != "Avx512Gfni" or not eng.startswith("V2_UEP_"):
                continue
            op = r["operation"]
            reg = r["cache_regime"]
            th = int(r["threads"])
            st = int(r["total_concurrent_streams"])
            med = float(r["offered_media_GBps"])
            mean = float(r["mean_offered_GBps"])
            wire = float(r["wire_GBps"])
            rec = float(r["recovered_media_GBps"])
            wire_s = f"**`{wire:.2f}`**" if wire > 0.0 else "—"
            rec_s = f"**`{rec:.2f}`**" if rec > 0.0 else "—"
            print(f"| `{eng}` | `{op}` | `{reg}` | `{th}T` | `{st}` | **`{med:.2f}`** / `{mean:.2f}` | {wire_s} | {rec_s} |")
        print()


def validate_and_report_sym(sym_rows: List[Dict[str, str]], label: str) -> None:
    print(f"## 4. Symmetric Channel Loss (Source + Repair Both Dropped — `{label}`)")
    print()
    print(
        "| W | Loss (Src / Rep) | Repair Rate | Threads | Enc Stream (`GB/s`) | Emitted Repair Out (`GB/s`) | "
        "Dec Stream Goodput (`GB/s`) | Rebuilt Lost-Byte Out (`GB/s`) | Src Dropped / Rec | Rep Drop / Recv / Dep | Collisions |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for idx, r in enumerate(sym_rows, 1):
        ver = int(r["verified"])
        s_drop = int(r["sources_dropped"])
        s_rec = int(r["sources_recovered"])
        r_drop = int(r["repairs_dropped"])
        r_emit = int(r["repairs_emitted"])
        r_recv = int(r["repairs_received"])
        dep = int(r["dependent_repairs"])
        coll = int(r["rank_collisions"])
        if ver != 1 or s_drop != s_rec or (r_drop + r_recv) != r_emit or coll != 0:
            raise ValueError(
                f"Symmetric-loss row {idx} failed invariant check: verified={ver} "
                f"src={s_rec}/{s_drop} rep={r_drop}+{r_recv}!={r_emit} collisions={coll}"
            )
        print(
            f"| `{int(r['W']):,}` | `{r['loss']}%` / `{r['repair_loss']}%` | `{r['repair_pct']}%` | `{r['threads']}T` | "
            f"`{float(r['enc_stream_gbs']):.2f}` | **`{float(r['emitted_repair_gbs']):.2f}`** | "
            f"**`{float(r['stream_goodput_gbs']):.2f}`** | **`{float(r['rebuilt_output_gbs']):.2f}`** | "
            f"`{s_drop:,} / {s_rec:,}` | `{r_drop:,} / {r_recv:,} / {dep:,}` | `{coll}` |"
        )
    print()


def run_self_test(repo_root: Path) -> int:
    expected = [
        ((128, 5, 1, "L1_L2_warm"), (371, 7680)),
        ((128, 10, 1, "L1_L2_warm"), (733, 7680)),
        ((128, 15, 1, "L1_L2_warm"), (1074, 7680)),
        ((128, 25, 1, "L1_L2_warm"), (1834, 7680)),
        ((128, 99, 1, "L1_L2_warm"), (7384, 7680)),
        ((128, 10, 8, "L1_L2_warm"), (5920, 61440)),
        ((128, 99, 8, "L1_L2_warm"), (58935, 61440)),
        ((128, 10, 1, "Cold_SFU_32x"), (11484, 122880)),
        ((1024, 5, 1, "L1_L2_warm"), (3090, 61440)),
        ((1024, 10, 1, "L1_L2_warm"), (6164, 61440)),
        ((1024, 99, 1, "L1_L2_warm"), (60626, 61440)),
        ((1024, 10, 8, "L1_L2_warm"), (48988, 491520)),
    ]
    for (w, loss, th, reg), exp in expected:
        got = exact_m2_loss_counts(w, loss, th, reg)
        if got != exp:
            raise AssertionError(f"SplitMix64 mismatch for {(w, loss, th, reg)}: got {got}, expected {exp}")

    v2_path = repo_root / "results" / "serval_v2_benchmarks.csv"
    sfu_path = repo_root / "simulations" / "uep_eval" / "results" / "r4_stage1_sfu_multistream.csv"
    sr_path = repo_root / "simulations" / "uep_eval" / "results" / "r4_stage3_multi_isa_sr_ab.csv"
    for p in (v2_path, sfu_path, sr_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing committed CSV: {p}")
    v2_rows = load_csv_rows(v2_path)
    sfu_rows = load_csv_rows(sfu_path)
    sr_rows = load_csv_rows(sr_path)
    assert len(v2_rows) >= 100 and len(sfu_rows) >= 20 and len(sr_rows) >= 40

    m2_w128_l5 = [
        r for r in v2_rows
        if r["suite"] == "m2" and r["isa"] == "avx512_gfni" and r["W"] == "128"
        and r["S"] == "1408" and r["loss"] == "5" and r["reorder"] == "0"
        and r["threads"] == "1" and r["cache_regime"] == "L1_L2_warm"
    ]
    assert len(m2_w128_l5) == 1
    gbs = float(m2_w128_l5[0]["dec_gbs"])
    rebuilt = gbs * (371.0 / 7680.0)
    assert abs(gbs - 10.0990) < 1e-4 and abs(rebuilt - 0.487856) < 1e-4

    bad_sym = [{
        "W": "128", "loss": "5", "repair_loss": "5", "repair_pct": "10", "threads": "1",
        "enc_stream_gbs": "5.0", "emitted_repair_gbs": "0.5", "stream_goodput_gbs": "6.0",
        "rebuilt_output_gbs": "0.3", "sources_dropped": "10", "sources_recovered": "9",
        "repairs_emitted": "20", "repairs_dropped": "1", "repairs_received": "19",
        "dependent_repairs": "10", "rank_collisions": "0", "verified": "1",
    }]
    caught = False
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report_r4_encode(v2_rows)
        report_m2_decode(v2_rows)
        report_priority_sfu(sfu_rows, sr_rows)
        try:
            validate_and_report_sym(bad_sym, "synthetic_bad")
        except ValueError:
            caught = True
    assert caught, "Failed to reject incomplete symmetric-loss recovery row"
    rendered = buf.getvalue()
    assert "209.25" in rendered and "261.42" in rendered and "8.40" in rendered and "6.23" in rendered

    print("PASS: report_output_throughput.py --self-test (12 SplitMix64 cells + 3 committed CSVs + sym invariant check)")
    return 0


def main() -> int:
    repo_default = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=repo_default, help="Path to serval repository root")
    ap.add_argument(
        "--sym-csv",
        type=Path,
        default=None,
        help="Optional symmetric-loss CSV path (defaults to results/serval_symmetric_loss.csv if present)",
    )
    ap.add_argument("--self-test", action="store_true", help="Run deterministic SplitMix64 & CSV self-tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.repo_root)

    v2_path = args.repo_root / "results" / "serval_v2_benchmarks.csv"
    sfu_path = args.repo_root / "simulations" / "uep_eval" / "results" / "r4_stage1_sfu_multistream.csv"
    sr_path = args.repo_root / "simulations" / "uep_eval" / "results" / "r4_stage3_multi_isa_sr_ab.csv"
    sym_path: Optional[Path] = args.sym_csv
    if sym_path is None:
        cand = args.repo_root / "results" / "serval_symmetric_loss.csv"
        if cand.is_file():
            sym_path = cand

    v2_rows = load_csv_rows(v2_path)
    sfu_rows = load_csv_rows(sfu_path)
    sr_rows = load_csv_rows(sr_path) if sr_path.is_file() else []

    report_r4_encode(v2_rows)
    report_m2_decode(v2_rows)
    report_priority_sfu(sfu_rows, sr_rows)
    if sym_path is not None and sym_path.is_file():
        validate_and_report_sym(load_csv_rows(sym_path), sym_path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
