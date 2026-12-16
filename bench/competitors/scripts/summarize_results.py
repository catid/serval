#!/usr/bin/env python3
"""Validate and aggregate Mode 2 streaming competitor CSVs into a certified Markdown report.

Strict certification gates:
  - Fails nonzero if `mode2_streaming.csv` is missing, empty, has duplicate headers,
    mismatched row widths, or lacks required columns.
  - Fails nonzero on any unverified `ok` row (`verified != 1`), non-positive `samples`,
    unapproved status, `verified == 1` on a non-`ok` row, `W <= 0`, or `status == "ok"`
    with `output_copy_mode == "encode_only"`.
  - Fails nonzero on duplicate configuration keys (after stripping categorical fields).
  - Fails nonzero on exact printed-precision arithmetic throughput inconsistencies
    (`payload_bytes / elapsed_us` and Mode 2 `encode_mpps <-> encode_gbps`).
  - With `--validate-serval`, requires and validates `serval_mode2.csv`
    (enforcing `codec == "serval"`).
  - Never writes a PASS report if any gate fails; exits with status 1.
"""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import math
import os
import re
import sys

REQUIRED_M2_COLS = {
    "codec", "variant", "isa", "threads", "W", "S", "repair_rate_pct",
    "loss_pattern", "loss_param", "status", "num_source_pkts", "num_repair_pkts",
    "recovered_pkts", "encode_mpps", "encode_gbps", "repair_emit_p50_us",
    "repair_emit_p99_us", "decode_total_us", "decode_gbps",
    "burst_recovery_p50_us", "burst_recovery_p99_us", "samples", "verified", "notes",
}

APPROVED_M2_STATUSES = {"ok", "unsupported_W", "unsupported_burst", "infeasible_window", "skipped_slow"}
APPROVED_LOSS_PATTERNS = {"uniform", "burst"}
APPROVED_PLACEMENTS = {"compact", "ccd_spread"}
APPROVED_COPY_MODES = {"copy_staged", "ptr_only", "encode_only"}
PER_WORKER_COLS = ("per_worker_source_pkts", "per_worker_repair_pkts", "per_worker_recovered_pkts")
WAVE_C4_M2_COLS = (
    "per_worker_source_pkts", "per_worker_repair_pkts", "per_worker_recovered_pkts",
    "placement", "output_copy_mode",
)


def read_required_csv(path, required_cols, errors):
    if not os.path.isfile(path):
        errors.append(f"Missing required CSV: {path}")
        return [], []
    rows = []
    bname = os.path.basename(path)
    try:
        with open(path, newline="") as f:
            reader = csv.reader(f, strict=True)
            try:
                raw_header = next(reader)
            except StopIteration:
                errors.append(f"Empty CSV file (no header): {path}")
                return [], []
            if any("\n" in cell or "\r" in cell for cell in raw_header):
                errors.append(f"{bname}: embedded newline in CSV header")
                return [], []
            header = [h.strip() for h in raw_header]
            if not header or any(not h for h in header):
                errors.append(f"{path}: empty or blank column name in header {raw_header!r}")
                return [], []
            if len(set(header)) != len(header):
                seen = set()
                dups = []
                for h in header:
                    if h in seen and h not in dups:
                        dups.append(h)
                    seen.add(h)
                errors.append(f"{path}: duplicate column header(s): {dups}")
                return [], []
            missing = sorted(required_cols - set(header))
            if missing:
                errors.append(f"{path}: missing required columns: {missing}")
                return [], []
            for idx, raw_row in enumerate(reader, start=2):
                if any("\n" in cell or "\r" in cell for cell in raw_row):
                    errors.append(f"{bname}:{idx}: embedded newline inside CSV field")
                    continue
                if len(raw_row) != len(header):
                    errors.append(
                        f"{bname}:{idx}: row has {len(raw_row)} column(s), "
                        f"expected {len(header)}"
                    )
                    continue
                rows.append(dict(zip(header, raw_row)))
    except csv.Error as exc:
        errors.append(f"{bname}: strict CSV parse error: {exc}")
        return [], []
    if not rows:
        errors.append(f"CSV has zero data rows: {path}")
    return header, rows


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


def parse_int(val, field, ctx, errors):
    try:
        s = str(val).strip()
        if not s or (s[0] == "-" and not s[1:].isdigit()) or (s[0] != "-" and not s.isdigit()):
            raise ValueError(s)
        return int(s)
    except Exception:
        errors.append(f"{ctx}: invalid integer for {field}={val!r}")
        return None


def parse_float(val, field, ctx, errors):
    try:
        s = str(val).strip()
        if not s:
            raise ValueError(val)
        v = float(s)
        if not math.isfinite(v):
            raise ValueError(val)
        return v
    except Exception:
        errors.append(f"{ctx}: invalid finite float for {field}={val!r}")
        return None


def parse_decimal_and_half_ulp(raw_val, min_decimals, field, ctx, errors):
    """Parse exact finite Decimal and compute half-ULP clamped to at least writer fixed precision (P0-2b)."""
    s = str(raw_val).strip()
    if not s or "e" in s.lower():
        errors.append(f"{ctx}: invalid fixed-point decimal for {field}={raw_val!r}")
        return None, None
    try:
        dec = Decimal(s)
    except InvalidOperation:
        errors.append(f"{ctx}: invalid fixed-point decimal for {field}={raw_val!r}")
        return None, None
    if not dec.is_finite():
        errors.append(f"{ctx}: non-finite decimal for {field}={raw_val!r}")
        return None, None
    decimals = len(s.split(".", 1)[1]) if "." in s else 0
    eff_decimals = max(decimals, min_decimals)
    half_ulp = Decimal(1) / (Decimal(2) * (Decimal(10) ** eff_decimals))
    return dec, half_ulp


def check_gbps_vs_us(payload_bytes, us_raw, us, gbps_raw, printed_gbps, label, ctx, errors):
    if us <= 0.0 or printed_gbps <= 0.0:
        errors.append(f"{ctx}: non-positive {label} (us={us}, gbps={printed_gbps})")
        return
    # Exact Decimal half-ULP interval cross-multiplication (P0-2b: fixed writer precision, ZERO float slack!)
    us_dec, us_eps = parse_decimal_and_half_ulp(us_raw, 3, f"{label}_us", ctx, errors)
    gbps_dec, gbps_eps = parse_decimal_and_half_ulp(gbps_raw, 4, label, ctx, errors)
    if us_dec is None or gbps_dec is None:
        return
    us_lo = max(Decimal(0), us_dec - us_eps)
    us_hi = us_dec + us_eps
    gbps_lo = max(Decimal(0), gbps_dec - gbps_eps)
    gbps_hi = gbps_dec + gbps_eps
    pb = Decimal(payload_bytes)
    thousand = Decimal(1000)
    ok_lo = (gbps_hi * us_hi * thousand) >= pb
    ok_hi = (us_lo == 0) or ((gbps_lo * us_lo * thousand) <= pb)
    if not (ok_lo and ok_hi):
        exp_mid = payload_bytes / (us * 1e3)
        true_lo = payload_bytes / (float(us_hi) * 1e3)
        true_hi = payload_bytes / (max(1e-12, float(us_lo)) * 1e3)
        errors.append(
            f"{ctx}: {label} arithmetic mismatch: printed={printed_gbps:.4f} GB/s "
            f"vs expected={exp_mid:.4f} GB/s (allowed=[{true_lo:.4f}, {true_hi:.4f}], "
            f"payload={payload_bytes} B, us={us_raw})"
        )


def check_m2_enc_mpps_vs_gbps(nsrc, nrep, S, mpps_raw, enc_mpps, gbps_raw, enc_gbps, ctx, errors, allow_zero_mpps=False):
    """Exact Decimal interval check for encode_gbps * (nsrc + nrep) * 1000 == encode_mpps * (nsrc * S)."""
    if enc_gbps <= 0.0 or (not allow_zero_mpps and enc_mpps <= 0.0) or enc_mpps < 0.0:
        errors.append(f"{ctx}: invalid encode throughput mpps={enc_mpps} gbps={enc_gbps}")
        return
    mpps_dec, mpps_eps = parse_decimal_and_half_ulp(mpps_raw, 4, "encode_mpps", ctx, errors)
    gbps_dec, gbps_eps = parse_decimal_and_half_ulp(gbps_raw, 4, "encode_gbps", ctx, errors)
    if mpps_dec is None or gbps_dec is None:
        return
    lhs_lo = max(Decimal(0), mpps_dec - mpps_eps) * Decimal(nsrc * S)
    lhs_hi = (mpps_dec + mpps_eps) * Decimal(nsrc * S)
    rhs_lo = max(Decimal(0), gbps_dec - gbps_eps) * Decimal((nsrc + nrep) * 1000)
    rhs_hi = (gbps_dec + gbps_eps) * Decimal((nsrc + nrep) * 1000)
    if lhs_lo > rhs_hi or rhs_lo > lhs_hi:
        ratio = (nsrc * S) / ((nsrc + nrep) * 1000.0)
        errors.append(
            f"{ctx}: encode_gbps/encode_mpps mismatch: gbps={enc_gbps:.4f} vs "
            f"expected={enc_mpps * ratio:.4f} (nsrc={nsrc}, nrep={nrep}, S={S}, mpps={mpps_raw})"
        )


def validate_mode2_rows(header, rows, path, errors, require_serval=False):
    seen_keys = set()
    ok_count = 0

    header_set = set(header)
    c4_present = [c for c in WAVE_C4_M2_COLS if c in header_set]
    if 0 < len(c4_present) < len(WAVE_C4_M2_COLS):
        errors.append(
            f"{os.path.basename(path)}: partial Wave C-4 Mode 2 columns present ({c4_present}); "
            f"expected all 5 of {list(WAVE_C4_M2_COLS)} or none"
        )
    has_c4_cols = (len(c4_present) == len(WAVE_C4_M2_COLS))

    for idx, r in enumerate(rows, start=2):
        ctx = f"{os.path.basename(path)}:{idx}"
        codec = r["codec"].strip()
        variant = r["variant"].strip()
        isa = r["isa"].strip()
        loss_pattern = r["loss_pattern"].strip()
        status = r["status"].strip()
        notes = r.get("notes") or ""
        if has_c4_cols:
            placement = r["placement"].strip()
            copy_mode = r["output_copy_mode"].strip()
        else:
            placement = "legacy"
            copy_mode = "encode_only" if (status == "skipped_slow" and "encode_only" in notes) else "legacy"
        r["codec"] = codec
        r["variant"] = variant
        r["isa"] = isa
        r["loss_pattern"] = loss_pattern
        r["status"] = status
        r["placement"] = placement
        r["output_copy_mode"] = copy_mode

        if require_serval and codec != "serval":
            errors.append(f"{ctx}: expected codec='serval' in Serval Mode 2 CSV, got {codec!r}")
        if status not in APPROVED_M2_STATUSES:
            errors.append(f"{ctx}: unapproved status={status!r}")
            continue
        if loss_pattern not in APPROVED_LOSS_PATTERNS:
            errors.append(f"{ctx}: unknown loss_pattern={loss_pattern!r}")
            continue
        if has_c4_cols and placement not in APPROVED_PLACEMENTS:
            errors.append(f"{ctx}: invalid placement={placement!r}")
            continue
        if has_c4_cols and copy_mode not in APPROVED_COPY_MODES:
            errors.append(f"{ctx}: invalid output_copy_mode={copy_mode!r}")
            continue

        threads = parse_int(r["threads"], "threads", ctx, errors)
        W = parse_int(r["W"], "W", ctx, errors)
        S = parse_int(r["S"], "S", ctx, errors)
        rate_pct = parse_float(r["repair_rate_pct"], "repair_rate_pct", ctx, errors)
        loss_param = parse_int(r["loss_param"], "loss_param", ctx, errors)
        ver = parse_int(r["verified"], "verified", ctx, errors)
        samples = parse_int(r["samples"], "samples", ctx, errors)
        nsrc = parse_int(r["num_source_pkts"], "num_source_pkts", ctx, errors)
        nrep = parse_int(r["num_repair_pkts"], "num_repair_pkts", ctx, errors)
        nrec = parse_int(r["recovered_pkts"], "recovered_pkts", ctx, errors)
        enc_mpps = parse_float(r["encode_mpps"], "encode_mpps", ctx, errors)
        enc_gbps = parse_float(r["encode_gbps"], "encode_gbps", ctx, errors)
        dec_us = parse_float(r["decode_total_us"], "decode_total_us", ctx, errors)
        dec_gbps = parse_float(r["decode_gbps"], "decode_gbps", ctx, errors)
        rep_p50 = parse_float(r["repair_emit_p50_us"], "repair_emit_p50_us", ctx, errors)
        rep_p99 = parse_float(r["repair_emit_p99_us"], "repair_emit_p99_us", ctx, errors)
        burst_p50 = parse_float(r["burst_recovery_p50_us"], "burst_recovery_p50_us", ctx, errors)
        burst_p99 = parse_float(r["burst_recovery_p99_us"], "burst_recovery_p99_us", ctx, errors)
        if None in (threads, W, S, rate_pct, loss_param, ver, samples,
                    nsrc, nrep, nrec, enc_mpps, enc_gbps, dec_us, dec_gbps,
                    rep_p50, rep_p99, burst_p50, burst_p99):
            continue

        if W <= 0:
            errors.append(f"{ctx}: non-positive window width W={W}")
            continue
        if nsrc < 0 or nrep < 0 or nrec < 0 or enc_mpps < 0.0 or enc_gbps < 0.0 or dec_us < 0.0 or dec_gbps < 0.0 or rep_p50 < 0.0 or rep_p99 < 0.0 or burst_p50 < 0.0 or burst_p99 < 0.0:
            errors.append(f"{ctx}: negative Mode 2 count/timing/throughput field")

        key = (
            codec, variant, isa, threads, W, S,
            round(rate_pct, 4), loss_pattern, loss_param, placement, copy_mode,
        )
        if key in seen_keys:
            errors.append(f"{ctx}: duplicate Mode 2 key {key}")
        seen_keys.add(key)

        if status != "ok":
            if ver != 0:
                errors.append(f"{ctx}: non-ok row status={status!r} claims verified={ver}")
            # P1-9: Validate encode_gbps <-> encode_mpps on skipped_slow encode_only probe rows!
            if status == "skipped_slow" and (enc_gbps > 0.0 or enc_mpps > 0.0 or copy_mode == "encode_only"):
                if nsrc <= 0 or S <= 0:
                    errors.append(f"{ctx}: encode_only probe has non-positive nsrc={nsrc} S={S}")
                else:
                    check_m2_enc_mpps_vs_gbps(
                        nsrc, nrep, S, r["encode_mpps"], enc_mpps, r["encode_gbps"], enc_gbps,
                        ctx, errors, allow_zero_mpps=True,
                    )
            continue

        ok_count += 1
        if copy_mode == "encode_only":
            errors.append(f"{ctx}: status='ok' row cannot have output_copy_mode='encode_only'")
        if ver != 1:
            errors.append(f"{ctx}: ok row is not verified (verified={ver})")
        if samples <= 0:
            errors.append(f"{ctx}: ok row has non-positive samples={samples}")

        if nsrc <= 0 or S <= 0 or threads <= 0:
            errors.append(f"{ctx}: invalid Mode 2 counts nsrc={nsrc} nrep={nrep} nrec={nrec}")
            continue
        if rep_p99 + 0.002 < rep_p50:
            errors.append(f"{ctx}: repair_emit_p99_us ({rep_p99}) < repair_emit_p50_us ({rep_p50})")
        if loss_pattern == "burst" and burst_p99 + 0.002 < burst_p50:
            errors.append(f"{ctx}: burst_recovery_p99_us ({burst_p99}) < burst_recovery_p50_us ({burst_p50})")

        # Recompute aggregate decode_gbps strictly from saved aggregate num_source_pkts * S / decode_total_us
        check_gbps_vs_us(nsrc * S, r["decode_total_us"], dec_us, r["decode_gbps"], dec_gbps, "decode_gbps", ctx, errors)

        # Cross-check encode_gbps <-> encode_mpps via exact Decimal half-ULP interval intersection
        check_m2_enc_mpps_vs_gbps(
            nsrc, nrep, S, r["encode_mpps"], enc_mpps, r["encode_gbps"], enc_gbps, ctx, errors,
        )

        # If Wave C-4 columns are present, validate ALL three per-worker counters strictly!
        if has_c4_cols:
            pw_src = parse_int(r["per_worker_source_pkts"], "per_worker_source_pkts", ctx, errors)
            pw_rep = parse_int(r["per_worker_repair_pkts"], "per_worker_repair_pkts", ctx, errors)
            pw_rec = parse_int(r["per_worker_recovered_pkts"], "per_worker_recovered_pkts", ctx, errors)
            if None not in (pw_src, pw_rep, pw_rec):
                if pw_src <= 0 or pw_rep < 0 or pw_rec < 0:
                    errors.append(
                        f"{ctx}: invalid per_worker counts src={pw_src} rep={pw_rep} rec={pw_rec}"
                    )
                if nsrc != threads * pw_src:
                    errors.append(
                        f"{ctx}: num_source_pkts={nsrc} != threads*per_worker_source_pkts ({threads}*{pw_src})"
                    )
                if nrec != threads * pw_rec:
                    errors.append(
                        f"{ctx}: recovered_pkts={nrec} != threads*per_worker_recovered_pkts ({threads}*{pw_rec})"
                    )
                m_extra = re.search(r"\bagg_extra_flush=(\d+)", r.get("notes") or "")
                agg_extra = int(m_extra.group(1)) if m_extra else 0
                if codec == "serval" and agg_extra == 0:
                    if nrep != threads * pw_rep:
                        errors.append(
                            f"{ctx}: Serval Mode 2 num_repair_pkts={nrep} != threads*per_worker_repair_pkts "
                            f"({threads}*{pw_rep}) with agg_extra_flush=0"
                        )
                else:
                    if not (threads * pw_rep <= nrep < threads * (pw_rep + 1)):
                        errors.append(
                            f"{ctx}: per_worker_repair_pkts={pw_rep} inconsistent with num_repair_pkts={nrep} "
                            f"for threads={threads} (expected {nrep // threads})"
                        )

    if ok_count == 0:
        errors.append(f"{os.path.basename(path)}: contains zero ok rows")


def fmt_gbps(val):
    v = float(val)
    return f"{v:.3f}" if v < 10 else f"{v:.2f}"


def fmt_us(val):
    v = float(val)
    if v >= 10000:
        return f"{v/1000:.2f} ms"
    return f"{v:.1f} us"


def main():
    parser = argparse.ArgumentParser(
        description="Validate and aggregate Mode 2 streaming competitor benchmark CSVs into SUMMARY.md."
    )
    parser.add_argument("results_dir", help="Directory containing streaming competitor benchmark CSVs")
    parser.add_argument("out_md", nargs="?", help="Output Markdown path (default: <results_dir>/SUMMARY.md)")
    parser.add_argument(
        "--validate-serval",
        action="store_true",
        help="Require and validate serval_mode2.csv in results_dir (enforcing codec='serval')",
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    out_md = args.out_md if args.out_md else os.path.join(results_dir, "SUMMARY.md")

    errors = []
    m2_path = os.path.join(results_dir, "mode2_streaming.csv")
    m2_hdr, m2 = read_required_csv(m2_path, REQUIRED_M2_COLS, errors)
    if m2:
        validate_mode2_rows(m2_hdr, m2, m2_path, errors, require_serval=False)

    sm2 = []
    if args.validate_serval:
        sm2_path = os.path.join(results_dir, "serval_mode2.csv")
        sm2_hdr, sm2 = read_required_csv(sm2_path, REQUIRED_M2_COLS, errors)
        if sm2:
            validate_mode2_rows(sm2_hdr, sm2, sm2_path, errors, require_serval=True)

    if errors:
        print(f"[summarize_results] CERTIFICATION FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for err in errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more violation(s)", file=sys.stderr)
        sys.exit(1)

    env = read_env(os.path.join(results_dir, "environment.txt"))
    ok_m2 = [r for r in m2 if r["status"] == "ok"]
    ok_sm2 = [r for r in sm2 if r["status"] == "ok"]

    has_legacy_m2 = any(r.get("output_copy_mode") == "legacy" for r in ok_m2)
    has_copy_staged = any(r.get("output_copy_mode") == "copy_staged" for r in ok_m2)
    has_ptr_only = any(r.get("output_copy_mode") == "ptr_only" for r in ok_m2)
    has_enc_only = any(r.get("output_copy_mode") == "encode_only" for r in m2)
    if has_legacy_m2 and not has_copy_staged:
        m2_ver_clause = "calibration + `memcmp` verification on legacy Mode 2 CSVs (copy mode not recorded)"
    else:
        m2_ver_clause = "calibration + post-timer `memcmp` on every timed `copy_staged` decode run for Mode 2"
        if has_legacy_m2:
            m2_ver_clause += " (`legacy` rows predate copy-mode columns)"
    if has_ptr_only:
        m2_ver_clause += " (`ptr_only` diagnostic rows verify bytes on untimed calibration/warmup only)"
    if has_enc_only:
        m2_ver_clause += " (`encode_only` rows are non-`ok` `skipped_slow` probes with `verified=0`)"

    lines = []
    lines.append("# Serval Streaming Competitor Benchmark Baseline Report")
    lines.append("")
    lines.append("Reproducible apples-to-apples streaming competitor measurements captured alongside `serval`.")
    lines.append(
        "All payload throughput numbers report effective payload GB/s (`payload_bytes / elapsed_sec`, SI `10^9 B/s`) "
        "using median (`p50`) latency across pinned physical cores. Bit-exact `memcmp` verification is enforced "
        f"per configuration ({m2_ver_clause})."
    )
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

    # Verification audit summary (certified above)
    serval_clause = f" + `{len(ok_sm2)}` Serval Mode 2 `ok` rows" if args.validate_serval else ""
    lines.append(
        f"- **Certification gate (`memcmp` + schema + arithmetic):** "
        f"PASS (`{len(ok_m2)}` competitor Mode 2 `ok` rows{serval_clause} verified; 0 duplicates; 0 arithmetic mismatches)"
    )
    lines.append(f"- **Row counts:** Mode 2 = `{len(m2)}` (`{len(ok_m2)}` ok)")
    lines.append("")

    # Mode 2 Streaming
    lines.append("## 2. Mode 2 (Causal Sliding-Window Streaming)")
    lines.append("")
    lines.append("### 1-Core Streaming Throughput, Repair-Emission Jitter & Burst Recovery")
    lines.append("")
    lines.append("| Codec | Copy Mode | W | S | Repair % | Pattern | Param | Status | Enc Mpps | Enc GB/s | Repair p50 / p99 | Dec GB/s | Burst Recov p50 / p99 | Notes |")
    lines.append("|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|")
    m2_1t = [r for r in m2 if int(r["threads"]) == 1]
    m2_1t.sort(key=lambda r: (int(r["S"]), int(r["W"]), float(r["repair_rate_pct"]), r["loss_pattern"], int(r["loss_param"]), r["codec"], r["output_copy_mode"]))
    for r in m2_1t:
        cm = r["output_copy_mode"]
        if r["status"] == "ok":
            burst_str = (
                f"{fmt_us(r['burst_recovery_p50_us'])} / {fmt_us(r['burst_recovery_p99_us'])}"
                if r["loss_pattern"] == "burst" else "-"
            )
            lines.append(
                f"| `{r['codec']}` | `{cm}` | {r['W']} | {r['S']} | {r['repair_rate_pct']} | {r['loss_pattern']} | {r['loss_param']} | ok | "
                f"{float(r['encode_mpps']):.3f} | **{fmt_gbps(r['encode_gbps'])}** | "
                f"{fmt_us(r['repair_emit_p50_us'])} / {fmt_us(r['repair_emit_p99_us'])} | "
                f"**{fmt_gbps(r['decode_gbps'])}** | {burst_str} | {r['notes']} |"
            )
        else:
            lines.append(
                f"| `{r['codec']}` | `{cm}` | {r['W']} | {r['S']} | {r['repair_rate_pct']} | {r['loss_pattern']} | {r['loss_param']} | `{r['status']}` | - | - | - | - | - | {r['notes']} |"
            )
    lines.append("")

    m2_mt = [r for r in m2 if int(r["threads"]) > 1 and r["status"] == "ok"]
    if m2_mt:
        lines.append("### Mode 2 Multi-Core Scaling (Multi-Stream across Physical Cores)")
        lines.append("")
        lines.append("| Codec | Threads | Placement | Copy Mode | W | S | Repair % | Aggregate Enc Mpps | Aggregate Enc GB/s | Aggregate Dec GB/s |")
        lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
        m2_mt.sort(key=lambda r: (r["codec"], int(r["W"]), int(r["S"]), int(r["threads"]), r["placement"], r["output_copy_mode"]))
        for r in m2_mt:
            lines.append(
                f"| `{r['codec']}` | {r['threads']} | `{r['placement']}` | `{r['output_copy_mode']}` | {r['W']} | {r['S']} | {r['repair_rate_pct']} | "
                f"{float(r['encode_mpps']):.3f} | **{fmt_gbps(r['encode_gbps'])}** | **{fmt_gbps(r['decode_gbps'])}** |"
            )
        lines.append("")

    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[summarize_results] CERTIFIED & wrote {out_md}")


if __name__ == "__main__":
    main()
