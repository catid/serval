#!/usr/bin/env python3
"""Aggregate results/competitors/*.csv into a clean Markdown report (SUMMARY.md)."""

import csv
import os
import sys
from collections import defaultdict


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_env(path):
    env = {}
    if not os.path.exists(path):
        return env
    with open(path) as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                env[k] = v
    return env


def fmt_gbps(val):
    try:
        v = float(val)
        return f"{v:.3f}" if v < 10 else f"{v:.2f}"
    except Exception:
        return "-"


def fmt_us(val):
    try:
        v = float(val)
        if v >= 10000:
            return f"{v/1000:.2f} ms"
        return f"{v:.1f} us"
    except Exception:
        return "-"


def main():
    if len(sys.argv) < 2:
        print("Usage: summarize_results.py <results_dir> [out_md]", file=sys.stderr)
        sys.exit(1)

    results_dir = sys.argv[1]
    out_md = sys.argv[2] if len(sys.argv) >= 3 else os.path.join(results_dir, "SUMMARY.md")

    env = read_env(os.path.join(results_dir, "environment.txt"))
    m1 = read_csv(os.path.join(results_dir, "mode1_fountain.csv"))
    mc = read_csv(os.path.join(results_dir, "mode1_montecarlo.csv"))
    m2 = read_csv(os.path.join(results_dir, "mode2_streaming.csv"))
    fx = read_csv(os.path.join(results_dir, "fixed_rate_mds.csv"))

    lines = []
    lines.append("# Serval Competitor Benchmark Baseline Report")
    lines.append("")
    lines.append("Reproducible apples-to-apples competitor measurements captured before integrating `serval` (`cheetah-rateless`).")
    lines.append("All payload throughput numbers report effective payload GB/s (`K * S / elapsed_sec`, SI `10^9 B/s`) using median (`p50`) latency across pinned physical cores, with bit-exact `memcmp` verification on every timed run.")
    lines.append("")

    # Environment section
    lines.append("## 1. Environment & Provenance")
    lines.append("")
    if env:
        lines.append("| Key | Value |")
        lines.append("|---|---|")
        for k, v in env.items():
            lines.append(f"| `{k}` | `{v}` |")
        lines.append("")

    # Verification audit summary
    ok_m1 = [r for r in m1 if r.get("status") == "ok"]
    ok_m2 = [r for r in m2 if r.get("status") == "ok"]
    ok_fx = [r for r in fx if r.get("status") == "ok"]
    all_ok_verified = (
        all(r.get("verified") == "1" for r in ok_m1)
        and all(r.get("verified") == "1" for r in ok_m2)
        and all(r.get("verified") == "1" for r in ok_fx)
        and all(int(r.get("verified_trials", "0")) == int(r.get("trials", "0")) for r in mc)
    )
    lines.append(f"- **Correctness gate (`memcmp` bit-exact):** {'PASS (100% of executed rows & MC trials verified)' if all_ok_verified else 'CHECK FAILURES'}")
    lines.append(f"- **Row counts:** Mode 1 = `{len(m1)}` (`{len(ok_m1)}` ok), Monte Carlo = `{len(mc)}`, Mode 2 = `{len(m2)}` (`{len(ok_m2)}` ok), Fixed-Rate = `{len(fx)}` (`{len(ok_fx)}` ok)")
    lines.append("")

    # Mode 1: 1-Core Summary Tables
    lines.append("## 2. Mode 1 (Block Fountain) — 1-Core Throughput & Capability Limits")
    lines.append("")
    for S in ["1408", "65536"]:
        lines.append(f"### Payload Size S = {S} B (1 pinned physical core, amortized steady-state)")
        lines.append("")
        lines.append("| Codec | Variant | ISA | K | Loss % | Status | Setup p50 | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Overhead | Notes |")
        lines.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
        sub = [r for r in m1 if r["threads"] == "1" and r["horizon_start_id"] == "0" and r["S"] == S]
        sub.sort(key=lambda r: (int(r["K"]), float(r["loss_pct"]), r["codec"], r["variant"]))
        for r in sub:
            if r["status"] == "ok":
                lines.append(
                    f"| `{r['codec']}` | `{r['variant']}` | `{r['isa']}` | {r['K']} | {r['loss_pct']} | ok | "
                    f"{fmt_us(r['setup_us_p50'])} | {fmt_us(r['encode_us_p50'])} / {fmt_us(r['encode_us_p99'])} | **{fmt_gbps(r['encode_gbps'])}** | "
                    f"{fmt_us(r['decode_us_p50'])} / {fmt_us(r['decode_us_p99'])} | **{fmt_gbps(r['decode_gbps'])}** | +{r['overhead_pkts']} | {r['notes']} |"
                )
            else:
                lines.append(
                    f"| `{r['codec']}` | `{r['variant']}` | `{r['isa']}` | {r['K']} | {r['loss_pct']} | `{r['status']}` | - | - | - | - | - | - | {r['notes']} |"
                )
        lines.append("")

    # Horizon > 1,000,000 check
    hor = [r for r in m1 if r.get("horizon_start_id", "0") != "0"]
    if hor:
        lines.append("### Horizon-Free Check (`max_packet_id > 1,000,000`)")
        lines.append("")
        lines.append("| Codec | Variant | K | S | Start ID | Status | Enc GB/s | Dec GB/s | Overhead | Notes |")
        lines.append("|---|---|---:|---:|---:|---|---:|---:|---:|---|")
        for r in hor:
            enc_s = fmt_gbps(r["encode_gbps"]) if r["status"] == "ok" else "-"
            dec_s = fmt_gbps(r["decode_gbps"]) if r["status"] == "ok" else "-"
            ov = f"+{r['overhead_pkts']}" if r["status"] == "ok" else "-"
            lines.append(
                f"| `{r['codec']}` | `{r['variant']}` | {r['K']} | {r['S']} | {r['horizon_start_id']} | `{r['status']}` | {enc_s} | {dec_s} | {ov} | {r['notes']} |"
            )
        lines.append("")

    # Mode 1 Multi-Core Scaling
    m1_mt = [r for r in m1 if r["scale_mode"] == "multi_stream" and r["status"] == "ok"]
    if m1_mt:
        lines.append("### Mode 1 Multi-Core Scaling (Multi-Stream across Physical Cores)")
        lines.append("")
        lines.append("| Codec | Variant | Threads | K | S | Loss % | Aggregate Enc GB/s | Aggregate Dec GB/s |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        m1_mt.sort(key=lambda r: (r["codec"], r["variant"], int(r["K"]), int(r["S"]), int(r["threads"])))
        for r in m1_mt:
            lines.append(
                f"| `{r['codec']}` | `{r['variant']}` | {r['threads']} | {r['K']} | {r['S']} | {r['loss_pct']} | **{fmt_gbps(r['encode_gbps'])}** | **{fmt_gbps(r['decode_gbps'])}** |"
            )
        lines.append("")

    # Mode 1 Monte Carlo Failure Rates
    if mc:
        lines.append("## 3. Mode 1 — 10,000-Trial Monte Carlo Reception Overhead (vs Exact MDS `0.000%`)")
        lines.append("")
        lines.append("| Codec | Variant | K | S | Loss % | Trials | Fail @ K | Fail @ K+1 | Fail @ K+2 | Max Overhead | Mean Overhead | Verified |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in mc:
            lines.append(
                f"| `{r['codec']}` | `{r['variant']}` | {r['K']} | {r['S']} | {r['loss_pct']} | {r['trials']} | "
                f"{r['fail_at_K_count']} ({r['fail_at_K_pct']}%) | "
                f"{r['fail_at_K1_count']} ({r['fail_at_K1_pct']}%) | "
                f"{r['fail_at_K2_count']} ({r['fail_at_K2_pct']}%) | "
                f"+{r['max_overhead_pkts']} | +{r['mean_overhead_pkts']} | {r['verified_trials']}/{r['trials']} |"
            )
        lines.append("")

    # Mode 2 Streaming
    lines.append("## 4. Mode 2 (Causal Sliding-Window Streaming)")
    lines.append("")
    lines.append("### 1-Core Streaming Throughput, Repair-Emission Jitter & Burst Recovery")
    lines.append("")
    lines.append("| Codec | W | S | Repair % | Pattern | Param | Status | Enc Mpps | Enc GB/s | Repair p50 / p99 | Dec GB/s | Burst Recov p50 / p99 | Notes |")
    lines.append("|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|")
    m2_1t = [r for r in m2 if r["threads"] == "1"]
    m2_1t.sort(key=lambda r: (int(r["S"]), int(r["W"]), float(r["repair_rate_pct"]), r["loss_pattern"], int(r["loss_param"]), r["codec"]))
    for r in m2_1t:
        if r["status"] == "ok":
            burst_str = (
                f"{fmt_us(r['burst_recovery_p50_us'])} / {fmt_us(r['burst_recovery_p99_us'])}"
                if r["loss_pattern"] == "burst" else "-"
            )
            lines.append(
                f"| `{r['codec']}` | {r['W']} | {r['S']} | {r['repair_rate_pct']} | {r['loss_pattern']} | {r['loss_param']} | ok | "
                f"{float(r['encode_mpps']):.3f} | **{fmt_gbps(r['encode_gbps'])}** | "
                f"{fmt_us(r['repair_emit_p50_us'])} / {fmt_us(r['repair_emit_p99_us'])} | "
                f"**{fmt_gbps(r['decode_gbps'])}** | {burst_str} | {r['notes']} |"
            )
        else:
            lines.append(
                f"| `{r['codec']}` | {r['W']} | {r['S']} | {r['repair_rate_pct']} | {r['loss_pattern']} | {r['loss_param']} | `{r['status']}` | - | - | - | - | - | {r['notes']} |"
            )
    lines.append("")

    m2_mt = [r for r in m2 if int(r["threads"]) > 1 and r["status"] == "ok"]
    if m2_mt:
        lines.append("### Mode 2 Multi-Core Scaling (Multi-Stream across Physical Cores)")
        lines.append("")
        lines.append("| Codec | Threads | W | S | Repair % | Aggregate Enc Mpps | Aggregate Enc GB/s | Aggregate Dec GB/s |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        m2_mt.sort(key=lambda r: (r["codec"], int(r["W"]), int(r["S"]), int(r["threads"])))
        for r in m2_mt:
            lines.append(
                f"| `{r['codec']}` | {r['threads']} | {r['W']} | {r['S']} | {r['repair_rate_pct']} | "
                f"{float(r['encode_mpps']):.3f} | **{fmt_gbps(r['encode_gbps'])}** | **{fmt_gbps(r['decode_gbps'])}** |"
            )
        lines.append("")

    # Fixed-Rate MDS Ceiling
    lines.append("## 5. Fixed-Rate MDS Ceiling Baselines (\"Rateless Tax\" Sanity Check)")
    lines.append("")
    for S in ["1408", "65536"]:
        lines.append(f"### 1-Core Fixed-Rate MDS Ceiling — S = {S} B")
        lines.append("")
        lines.append("| Codec | Variant | ISA | K | R | Status | Setup | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Notes |")
        lines.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|")
        sub = [r for r in fx if r["threads"] == "1" and r["S"] == S]
        sub.sort(key=lambda r: (int(r["K"]), int(r["R"]), r["codec"], r["variant"]))
        for r in sub:
            if r["status"] == "ok":
                lines.append(
                    f"| `{r['codec']}` | `{r['variant']}` | `{r['isa']}` | {r['K']} | {r['R']} | ok | "
                    f"{fmt_us(r['plan_setup_us'])} | {fmt_us(r['encode_us_p50'])} / {fmt_us(r['encode_us_p99'])} | **{fmt_gbps(r['encode_gbps'])}** | "
                    f"{fmt_us(r['decode_us_p50'])} / {fmt_us(r['decode_us_p99'])} | **{fmt_gbps(r['decode_gbps'])}** | {r['notes']} |"
                )
            else:
                lines.append(
                    f"| `{r['codec']}` | `{r['variant']}` | `{r['isa']}` | {r['K']} | {r['R']} | `{r['status']}` | - | - | - | - | - | {r['notes']} |"
                )
        lines.append("")

    fx_mt = [r for r in fx if int(r["threads"]) > 1 and r["status"] == "ok"]
    if fx_mt:
        lines.append("### Fixed-Rate MDS Multi-Core Scaling (8 / 32 / 64 Physical Cores)")
        lines.append("")
        lines.append("| Codec | Variant | Scale Mode | Threads | K | R | S | Enc GB/s | Dec GB/s |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        fx_mt.sort(key=lambda r: (r["codec"], r["variant"], r["scale_mode"], int(r["S"]), int(r["K"]), int(r["R"]), int(r["threads"])))
        for r in fx_mt:
            lines.append(
                f"| `{r['codec']}` | `{r['variant']}` | `{r['scale_mode']}` | {r['threads']} | {r['K']} | {r['R']} | {r['S']} | "
                f"**{fmt_gbps(r['encode_gbps'])}** | **{fmt_gbps(r['decode_gbps'])}** |"
            )
        lines.append("")

    # Note on optional libisal
    isal_rows = [r for r in fx if r["codec"] in ("isal", "isa-l")]
    if isal_rows:
        lines.append("### Optional System `libisal` Status")
        lines.append("")
        for r in isal_rows:
            lines.append(f"- `{r['codec']}`: status=`{r['status']}` — {r['notes']}")
        lines.append("")

    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[summarize_results] Wrote {out_md}")


if __name__ == "__main__":
    main()
