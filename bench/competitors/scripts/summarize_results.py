#!/usr/bin/env python3
"""Validate and aggregate results/competitors/*.csv into a certified Markdown report.

Strict certification gates (P0 B1 / Wave C-4):
  - Fails nonzero if any required CSV is missing, empty, has duplicate headers,
    mismatched row widths, or lacks required columns.
  - Fails nonzero on any unverified `ok` row (`verified != 1`), non-positive `samples`,
    unapproved status, `verified == 1` on a non-`ok` row, `W <= 0`, or `status == "ok"`
    with `output_copy_mode == "encode_only"`.
  - Fails nonzero on incomplete Monte Carlo trials (`verified_trials != trials` or
    `trials <= 0`) or inconsistent MC failure counts/percentages.
  - Fails nonzero on duplicate configuration keys (after stripping categorical fields).
  - Fails nonzero on exact printed-precision arithmetic throughput inconsistencies
    (payload_bytes / elapsed_us and Mode 2 encode_mpps <-> encode_gbps), with
    RFC 6330 65,528 B effective symbol size reconciliation restricted strictly to
    RaptorQ (`codec == "raptorq"` and `S > 65528`).
  - With `--validate-serval`, requires `serval_mode1.csv`, `serval_mode1_mc.csv`,
    and `serval_mode2.csv`, enforcing `codec == "serval"`, exact-MDS `overhead_pkts == 0`,
    and `0` Monte Carlo failures.
  - Never writes a PASS report if any gate fails; exits with status 1.
"""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import math
import os
import re
import sys

REQUIRED_M1_COLS = {
    "codec", "variant", "isa", "threads", "scale_mode", "K", "S", "loss_pct",
    "horizon_start_id", "status", "setup_us_p50", "encode_us_p50", "encode_us_p99",
    "encode_gbps", "decode_us_p50", "decode_us_p99", "decode_gbps",
    "overhead_pkts", "samples", "verified", "notes",
}
REQUIRED_MC_COLS = {
    "codec", "variant", "K", "S", "loss_pct", "trials",
    "fail_at_K_count", "fail_at_K_pct", "fail_at_K1_count", "fail_at_K1_pct",
    "fail_at_K2_count", "fail_at_K2_pct", "max_overhead_pkts", "mean_overhead_pkts",
    "verified_trials", "notes",
}
REQUIRED_M2_COLS = {
    "codec", "variant", "isa", "threads", "W", "S", "repair_rate_pct",
    "loss_pattern", "loss_param", "status", "num_source_pkts", "num_repair_pkts",
    "recovered_pkts", "encode_mpps", "encode_gbps", "repair_emit_p50_us",
    "repair_emit_p99_us", "decode_total_us", "decode_gbps",
    "burst_recovery_p50_us", "burst_recovery_p99_us", "samples", "verified", "notes",
}
REQUIRED_FX_COLS = {
    "codec", "variant", "isa", "threads", "scale_mode", "K", "R", "S",
    "erased_originals", "status", "plan_setup_us", "encode_us_p50", "encode_us_p99",
    "encode_gbps", "decode_us_p50", "decode_us_p99", "decode_gbps",
    "samples", "verified", "notes",
}

APPROVED_M1_STATUSES = {"ok", "unsupported_K", "unsupported_S", "unsupported_horizon", "skipped_slow"}
APPROVED_M2_STATUSES = {"ok", "unsupported_W", "unsupported_burst", "infeasible_window", "skipped_slow"}
APPROVED_FX_STATUSES = {
    "ok", "unsupported_KR", "unsupported_S", "unsupported_isa",
    "not_installed", "skipped_slow",
}
APPROVED_M1_SCALE_MODES = {"single_stream", "multi_stream"}
APPROVED_FX_SCALE_MODES = {"single_core", "native_mt", "multi_stream"}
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


def effective_symbol_size_for_row(codec, nominal_s):
    # RFC 6330 u16 alignment cap applies STRICTLY to cberner/raptorq at S > 65528!
    if codec == "raptorq" and nominal_s > 65528:
        return 65528
    return nominal_s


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


def validate_mode1_rows(rows, path, errors, require_serval=False):
    seen_keys = set()
    ok_count = 0
    for idx, r in enumerate(rows, start=2):
        ctx = f"{os.path.basename(path)}:{idx}"
        codec = r["codec"].strip()
        variant = r["variant"].strip()
        isa = r["isa"].strip()
        scale_mode = r["scale_mode"].strip()
        status = r["status"].strip()
        r["codec"] = codec
        r["variant"] = variant
        r["isa"] = isa
        r["scale_mode"] = scale_mode
        r["status"] = status

        if require_serval and codec != "serval":
            errors.append(f"{ctx}: expected codec='serval' in Serval CSV, got {codec!r}")
        if status not in APPROVED_M1_STATUSES:
            errors.append(f"{ctx}: unapproved status={status!r}")
            continue
        if scale_mode not in APPROVED_M1_SCALE_MODES:
            errors.append(f"{ctx}: unknown scale_mode={scale_mode!r}")
            continue

        threads = parse_int(r["threads"], "threads", ctx, errors)
        K = parse_int(r["K"], "K", ctx, errors)
        S = parse_int(r["S"], "S", ctx, errors)
        loss_pct = parse_float(r["loss_pct"], "loss_pct", ctx, errors)
        hor = parse_int(r["horizon_start_id"], "horizon_start_id", ctx, errors)
        ver = parse_int(r["verified"], "verified", ctx, errors)
        samples = parse_int(r["samples"], "samples", ctx, errors)
        setup_p50 = parse_float(r["setup_us_p50"], "setup_us_p50", ctx, errors)
        enc_p50 = parse_float(r["encode_us_p50"], "encode_us_p50", ctx, errors)
        enc_p99 = parse_float(r["encode_us_p99"], "encode_us_p99", ctx, errors)
        enc_gbps = parse_float(r["encode_gbps"], "encode_gbps", ctx, errors)
        dec_p50 = parse_float(r["decode_us_p50"], "decode_us_p50", ctx, errors)
        dec_p99 = parse_float(r["decode_us_p99"], "decode_us_p99", ctx, errors)
        dec_gbps = parse_float(r["decode_gbps"], "decode_gbps", ctx, errors)
        ov = parse_int(r["overhead_pkts"], "overhead_pkts", ctx, errors)
        if None in (threads, K, S, loss_pct, hor, ver, samples,
                    setup_p50, enc_p50, enc_p99, enc_gbps, dec_p50, dec_p99, dec_gbps, ov):
            continue

        if setup_p50 < 0.0 or enc_p50 < 0.0 or enc_p99 < 0.0 or enc_gbps < 0.0 or dec_p50 < 0.0 or dec_p99 < 0.0 or dec_gbps < 0.0:
            errors.append(f"{ctx}: negative Mode 1 timing/throughput field")
        if ov < 0:
            errors.append(f"{ctx}: negative overhead_pkts={ov}")
        if require_serval and ov != 0:
            errors.append(f"{ctx}: Serval exact-MDS violation: overhead_pkts={ov} != 0")

        key = (codec, variant, isa, threads, scale_mode, K, S, round(loss_pct, 4), hor)
        if key in seen_keys:
            errors.append(f"{ctx}: duplicate Mode 1 key {key}")
        seen_keys.add(key)

        if status != "ok":
            if ver != 0:
                errors.append(f"{ctx}: non-ok row status={status!r} claims verified={ver}")
            continue

        ok_count += 1
        if ver != 1:
            errors.append(f"{ctx}: ok row is not verified (verified={ver})")
        if samples <= 0:
            errors.append(f"{ctx}: ok row has non-positive samples={samples}")
        if threads <= 0 or K <= 0 or S <= 0:
            errors.append(f"{ctx}: invalid positive dimensions threads={threads} K={K} S={S}")
            continue
        if enc_p99 + 0.002 < enc_p50:
            errors.append(f"{ctx}: encode_us_p99 ({enc_p99}) < encode_us_p50 ({enc_p50})")
        if dec_p99 + 0.002 < dec_p50:
            errors.append(f"{ctx}: decode_us_p99 ({dec_p99}) < decode_us_p50 ({dec_p50})")

        eff_s = effective_symbol_size_for_row(codec, S)
        mult = threads if scale_mode == "multi_stream" else 1
        payload_bytes = K * eff_s * mult
        check_gbps_vs_us(payload_bytes, r["encode_us_p50"], enc_p50, r["encode_gbps"], enc_gbps, "encode_gbps", ctx, errors)
        check_gbps_vs_us(payload_bytes, r["decode_us_p50"], dec_p50, r["decode_gbps"], dec_gbps, "decode_gbps", ctx, errors)

    if ok_count == 0:
        errors.append(f"{os.path.basename(path)}: contains zero ok rows")


def validate_mc_rows(rows, path, errors, require_serval=False):
    seen_keys = set()
    for idx, r in enumerate(rows, start=2):
        ctx = f"{os.path.basename(path)}:{idx}"
        codec = r["codec"].strip()
        variant = r["variant"].strip()
        r["codec"] = codec
        r["variant"] = variant

        if require_serval and codec != "serval":
            errors.append(f"{ctx}: expected codec='serval' in Serval MC CSV, got {codec!r}")

        K = parse_int(r["K"], "K", ctx, errors)
        S = parse_int(r["S"], "S", ctx, errors)
        loss_pct = parse_float(r["loss_pct"], "loss_pct", ctx, errors)
        trials = parse_int(r["trials"], "trials", ctx, errors)
        ver_trials = parse_int(r["verified_trials"], "verified_trials", ctx, errors)
        fk0 = parse_int(r["fail_at_K_count"], "fail_at_K_count", ctx, errors)
        fk1 = parse_int(r["fail_at_K1_count"], "fail_at_K1_count", ctx, errors)
        fk2 = parse_int(r["fail_at_K2_count"], "fail_at_K2_count", ctx, errors)
        pk0 = parse_float(r["fail_at_K_pct"], "fail_at_K_pct", ctx, errors)
        pk1 = parse_float(r["fail_at_K1_pct"], "fail_at_K1_pct", ctx, errors)
        pk2 = parse_float(r["fail_at_K2_pct"], "fail_at_K2_pct", ctx, errors)
        max_ov = parse_int(r["max_overhead_pkts"], "max_overhead_pkts", ctx, errors)
        mean_ov = parse_float(r["mean_overhead_pkts"], "mean_overhead_pkts", ctx, errors)
        if None in (K, S, loss_pct, trials, ver_trials, fk0, fk1, fk2, pk0, pk1, pk2, max_ov, mean_ov):
            continue

        key = (codec, variant, K, S, round(loss_pct, 4))
        if key in seen_keys:
            errors.append(f"{ctx}: duplicate Monte Carlo key {key}")
        seen_keys.add(key)

        if K <= 0 or S <= 0:
            errors.append(f"{ctx}: invalid positive dimensions K={K} S={S}")
            continue
        if trials <= 0:
            errors.append(f"{ctx}: non-positive trials={trials}")
            continue
        if ver_trials != trials:
            errors.append(f"{ctx}: incomplete MC verification verified_trials={ver_trials} != trials={trials}")
        if not (0 <= fk2 <= fk1 <= fk0 <= trials):
            errors.append(f"{ctx}: invalid MC fail counts K={fk0}, K+1={fk1}, K+2={fk2}, trials={trials}")
        if max_ov < 0 or mean_ov < 0.0:
            errors.append(f"{ctx}: negative overhead stats max={max_ov} mean={mean_ov}")
        if require_serval and (fk0 != 0 or fk1 != 0 or fk2 != 0 or pk0 != 0.0 or pk1 != 0.0 or pk2 != 0.0 or max_ov != 0 or mean_ov != 0.0):
            errors.append(
                f"{ctx}: Serval exact-MDS MC failure: fail_at_K={fk0} ({pk0}%), K+1={fk1} ({pk1}%), "
                f"K+2={fk2} ({pk2}%), max_ov={max_ov}, mean_ov={mean_ov}"
            )
        for cnt, pct, label in [(fk0, pk0, "fail_at_K_pct"), (fk1, pk1, "fail_at_K1_pct"), (fk2, pk2, "fail_at_K2_pct")]:
            exp = 100.0 * cnt / trials
            if (cnt == 0 and pct != 0.0) or (cnt > 0 and abs(pct - exp) > 0.002):
                errors.append(f"{ctx}: {label}={pct:.4f}% != expected {exp:.4f}% ({cnt}/{trials})")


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


def validate_fixed_rows(rows, path, errors):
    seen_keys = set()
    ok_count = 0
    for idx, r in enumerate(rows, start=2):
        ctx = f"{os.path.basename(path)}:{idx}"
        codec = r["codec"].strip()
        variant = r["variant"].strip()
        isa = r["isa"].strip()
        scale_mode = r["scale_mode"].strip()
        status = r["status"].strip()
        r["codec"] = codec
        r["variant"] = variant
        r["isa"] = isa
        r["scale_mode"] = scale_mode
        r["status"] = status

        if status not in APPROVED_FX_STATUSES:
            errors.append(f"{ctx}: unapproved status={status!r}")
            continue
        if scale_mode not in APPROVED_FX_SCALE_MODES:
            errors.append(f"{ctx}: unknown scale_mode={scale_mode!r}")
            continue

        threads = parse_int(r["threads"], "threads", ctx, errors)
        K = parse_int(r["K"], "K", ctx, errors)
        R = parse_int(r["R"], "R", ctx, errors)
        S = parse_int(r["S"], "S", ctx, errors)
        erased = parse_int(r["erased_originals"], "erased_originals", ctx, errors)
        ver = parse_int(r["verified"], "verified", ctx, errors)
        samples = parse_int(r["samples"], "samples", ctx, errors)
        setup_us = parse_float(r["plan_setup_us"], "plan_setup_us", ctx, errors)
        enc_p50 = parse_float(r["encode_us_p50"], "encode_us_p50", ctx, errors)
        enc_p99 = parse_float(r["encode_us_p99"], "encode_us_p99", ctx, errors)
        enc_gbps = parse_float(r["encode_gbps"], "encode_gbps", ctx, errors)
        dec_p50 = parse_float(r["decode_us_p50"], "decode_us_p50", ctx, errors)
        dec_p99 = parse_float(r["decode_us_p99"], "decode_us_p99", ctx, errors)
        dec_gbps = parse_float(r["decode_gbps"], "decode_gbps", ctx, errors)
        if None in (threads, K, R, S, erased, ver, samples,
                    setup_us, enc_p50, enc_p99, enc_gbps, dec_p50, dec_p99, dec_gbps):
            continue

        if setup_us < 0.0 or enc_p50 < 0.0 or enc_p99 < 0.0 or enc_gbps < 0.0 or dec_p50 < 0.0 or dec_p99 < 0.0 or dec_gbps < 0.0:
            errors.append(f"{ctx}: negative Fixed-Rate timing/throughput field")
        if erased < 0:
            errors.append(f"{ctx}: negative erased_originals={erased}")

        key = (codec, variant, isa, threads, scale_mode, K, R, S, erased)
        if key in seen_keys:
            errors.append(f"{ctx}: duplicate Fixed-Rate key {key}")
        seen_keys.add(key)

        if status != "ok":
            if ver != 0:
                errors.append(f"{ctx}: non-ok row status={status!r} claims verified={ver}")
            continue

        ok_count += 1
        if ver != 1:
            errors.append(f"{ctx}: ok row is not verified (verified={ver})")
        if samples <= 0:
            errors.append(f"{ctx}: ok row has non-positive samples={samples}")
        if threads <= 0 or K <= 0 or R <= 0 or S <= 0:
            errors.append(f"{ctx}: invalid positive dimensions threads={threads} K={K} R={R} S={S}")
            continue
        if erased > K or erased > R:
            errors.append(f"{ctx}: invalid erased_originals={erased} for K={K}, R={R}")
        if enc_p99 + 0.002 < enc_p50:
            errors.append(f"{ctx}: encode_us_p99 ({enc_p99}) < encode_us_p50 ({enc_p50})")
        if dec_p99 + 0.002 < dec_p50:
            errors.append(f"{ctx}: decode_us_p99 ({dec_p99}) < decode_us_p50 ({dec_p50})")

        mult = threads if scale_mode == "multi_stream" else 1
        payload_bytes = K * S * mult
        check_gbps_vs_us(payload_bytes, r["encode_us_p50"], enc_p50, r["encode_gbps"], enc_gbps, "encode_gbps", ctx, errors)
        check_gbps_vs_us(payload_bytes, r["decode_us_p50"], dec_p50, r["decode_gbps"], dec_gbps, "decode_gbps", ctx, errors)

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
        description="Validate and aggregate competitor benchmark CSVs into SUMMARY.md."
    )
    parser.add_argument("results_dir", help="Directory containing competitor benchmark CSVs")
    parser.add_argument("out_md", nargs="?", help="Output Markdown path (default: <results_dir>/SUMMARY.md)")
    parser.add_argument(
        "--validate-serval",
        action="store_true",
        help=(
            "Require and validate serval_mode1.csv, serval_mode1_mc.csv, and serval_mode2.csv "
            "in results_dir (enforcing codec='serval', zero Mode 1 overhead, and zero MC failures)"
        ),
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    out_md = args.out_md if args.out_md else os.path.join(results_dir, "SUMMARY.md")

    errors = []
    m1_path = os.path.join(results_dir, "mode1_fountain.csv")
    mc_path = os.path.join(results_dir, "mode1_montecarlo.csv")
    m2_path = os.path.join(results_dir, "mode2_streaming.csv")
    fx_path = os.path.join(results_dir, "fixed_rate_mds.csv")

    _, m1 = read_required_csv(m1_path, REQUIRED_M1_COLS, errors)
    _, mc = read_required_csv(mc_path, REQUIRED_MC_COLS, errors)
    m2_hdr, m2 = read_required_csv(m2_path, REQUIRED_M2_COLS, errors)
    _, fx = read_required_csv(fx_path, REQUIRED_FX_COLS, errors)

    if m1:
        validate_mode1_rows(m1, m1_path, errors, require_serval=False)
    if mc:
        validate_mc_rows(mc, mc_path, errors, require_serval=False)
    if m2:
        validate_mode2_rows(m2_hdr, m2, m2_path, errors, require_serval=False)
    if fx:
        validate_fixed_rows(fx, fx_path, errors)

    if args.validate_serval:
        sm1_path = os.path.join(results_dir, "serval_mode1.csv")
        smc_path = os.path.join(results_dir, "serval_mode1_mc.csv")
        sm2_path = os.path.join(results_dir, "serval_mode2.csv")
        _, sm1 = read_required_csv(sm1_path, REQUIRED_M1_COLS, errors)
        _, smc = read_required_csv(smc_path, REQUIRED_MC_COLS, errors)
        sm2_hdr, sm2 = read_required_csv(sm2_path, REQUIRED_M2_COLS, errors)
        if sm1:
            validate_mode1_rows(sm1, sm1_path, errors, require_serval=True)
        if smc:
            validate_mc_rows(smc, smc_path, errors, require_serval=True)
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
    ok_m1 = [r for r in m1 if r["status"] == "ok"]
    ok_m2 = [r for r in m2 if r["status"] == "ok"]
    ok_fx = [r for r in fx if r["status"] == "ok"]
    total_mc_trials = sum(int(r["trials"]) for r in mc)
    total_mc_verified = sum(int(r["verified_trials"]) for r in mc)

    has_legacy_m2 = any(r.get("output_copy_mode") == "legacy" for r in ok_m2)
    has_copy_staged = any(r.get("output_copy_mode") == "copy_staged" for r in ok_m2)
    has_ptr_only = any(r.get("output_copy_mode") == "ptr_only" for r in ok_m2)
    has_enc_only = any(r.get("output_copy_mode") == "encode_only" for r in m2)
    if has_legacy_m2 and not has_copy_staged:
        m2_ver_clause = "calibration + `memcmp` verification on legacy pre-Wave-C4 Mode 2 CSVs (copy mode not recorded)"
    else:
        m2_ver_clause = "calibration + post-timer `memcmp` on every timed `copy_staged` decode run for Mode 2"
        if has_legacy_m2:
            m2_ver_clause += " (`legacy` rows predate Wave C-4 copy-mode columns)"
    if has_ptr_only:
        m2_ver_clause += " (`ptr_only` diagnostic rows verify bytes on untimed calibration/warmup only)"
    if has_enc_only:
        m2_ver_clause += " (`encode_only` rows are non-`ok` `skipped_slow` probes with `verified=0`)"

    lines = []
    lines.append("# Serval Competitor Benchmark Baseline Report")
    lines.append("")
    lines.append("Reproducible apples-to-apples competitor measurements captured alongside `serval` (`cheetah-rateless`).")
    lines.append(
        "All payload throughput numbers report effective payload GB/s (`payload_bytes / elapsed_sec`, SI `10^9 B/s`) "
        "using median (`p50`) latency across pinned physical cores. Bit-exact `memcmp` verification is enforced "
        "per configuration (calibration pass + every timed Mode 1 / Fixed-Rate decode sample on pre-poisoned output buffers; "
        f"{m2_ver_clause}; 100% `memcmp` on every decoded Monte Carlo trial)."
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
    lines.append(
        f"- **Certification gate (`memcmp` + schema + arithmetic):** "
        f"PASS (`{len(ok_m1)}` Mode 1 + `{len(ok_m2)}` Mode 2 + `{len(ok_fx)}` Fixed-Rate `ok` rows verified; "
        f"`{total_mc_verified}/{total_mc_trials}` MC trials verified; 0 duplicates; 0 arithmetic mismatches)"
    )
    lines.append(
        f"- **Row counts:** Mode 1 = `{len(m1)}` (`{len(ok_m1)}` ok), Monte Carlo = `{len(mc)}`, "
        f"Mode 2 = `{len(m2)}` (`{len(ok_m2)}` ok), Fixed-Rate = `{len(fx)}` (`{len(ok_fx)}` ok)"
    )
    lines.append("")

    # Mode 1: 1-Core Summary Tables
    lines.append("## 2. Mode 1 (Block Fountain) — 1-Core Throughput & Capability Limits")
    lines.append("")
    for S_target in (1408, 65536):
        lines.append(f"### Payload Size S = {S_target} B (1 pinned physical core, amortized steady-state)")
        lines.append("")
        lines.append("| Codec | Variant | ISA | K | Loss % | Status | Setup p50 | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Overhead | Notes |")
        lines.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
        sub = [
            r for r in m1
            if int(r["threads"]) == 1 and int(r["horizon_start_id"]) == 0 and int(r["S"]) == S_target
        ]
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
    hor = [r for r in m1 if int(r["horizon_start_id"]) != 0]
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

    # Mode 1 Monte Carlo Failure Rates (dynamic trial count from CSV, P2-6)
    trial_set = sorted({int(r["trials"]) for r in mc})
    trial_label = f"{trial_set[0]:,}-Trial" if len(trial_set) == 1 else f"Multi-Trial ({'/'.join(f'{t:,}' for t in trial_set)})"
    lines.append(f"## 3. Mode 1 — {trial_label} Monte Carlo Reception Overhead (vs Exact MDS `0.000%`)")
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

    # Mode 2 Streaming (includes Copy Mode column, P1-11)
    lines.append("## 4. Mode 2 (Causal Sliding-Window Streaming)")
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

    # Fixed-Rate MDS Ceiling
    lines.append("## 5. Fixed-Rate MDS Ceiling Baselines (\"Rateless Tax\" Sanity Check)")
    lines.append("")
    for S_target in (1408, 65536):
        lines.append(f"### 1-Core Fixed-Rate MDS Ceiling — S = {S_target} B")
        lines.append("")
        lines.append("| Codec | Variant | ISA | K | R | Status | Setup | Enc p50 / p99 | Enc GB/s | Dec p50 / p99 | Dec GB/s | Notes |")
        lines.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|")
        sub = [r for r in fx if int(r["threads"]) == 1 and int(r["S"]) == S_target]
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

    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[summarize_results] CERTIFIED & wrote {out_md}")


if __name__ == "__main__":
    main()
