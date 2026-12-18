#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Comprehensive end-to-end & adversarial test suite for Serval Python bindings."""

from __future__ import annotations

import array
import concurrent.futures
import copy
import ctypes
import gc
import hashlib
import io
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Optional
from unittest import mock
from weakref import ref as weakref_ref

# Avoid writing __pycache__/*.pyc into the repo even when invoked without `-B`.
sys.dont_write_bytecode = True

# Ensure examples/python is importable regardless of current working directory.
_PY_DIR = Path(__file__).resolve().parent
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import serval
from serval import _ffi


def _make_packets(count: int, size: int, seed: int = 0) -> list[bytes]:
    """Generate distinct deterministic packets keyed by (seed, full row index, byte position).

    SHAKE-256 output never repeats within a row, so swapped or shifted byte ranges
    inside any reconstructed row (e.g. [256:512] <-> [512:768]) are always detected.
    """
    out: list[bytes] = []
    seed64 = seed & 0xFFFFFFFFFFFFFFFF
    for i in range(count):
        out.append(hashlib.shake_256(struct.pack("<QQ", seed64, i)).digest(size))
    return out


def _run_shutdown_pass_for_test() -> None:
    """Run the interpreter-exit pass, then re-open registration for the remaining tests."""
    try:
        _ffi._shutdown_native_handles()
        with _ffi._live_lock:
            refused = _ffi._shutting_down
        assert_flag = refused  # The pass must close registration while it runs.
        if not assert_flag:
            raise AssertionError("shutdown pass did not set the registration-closed flag")
    finally:
        with _ffi._live_lock:
            _ffi._shutting_down = False


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create ``dst`` as a symlink, else a hard link, else a byte copy (Windows-safe fixture)."""
    for make in (os.symlink, os.link):
        try:
            make(src, dst)
            return
        except (OSError, NotImplementedError, AttributeError):
            continue
    dst.write_bytes(Path(src).read_bytes())


class TestIntrospectionAndHelpers(unittest.TestCase):
    def test_abi_version_and_isa_introspection(self) -> None:
        self.assertEqual(serval.abi_version(), serval.SERVAL_C_ABI_VERSION)
        ver = serval.version()
        self.assertTrue(len(ver) > 0)
        self.assertIn(".", ver)

        active = serval.active_isa()
        host_max = serval.host_max_isa()
        self.assertIsInstance(active, serval.IsaLevel)
        self.assertIsInstance(host_max, serval.IsaLevel)
        self.assertTrue(serval.isa_supported(serval.IsaLevel.SCALAR))
        self.assertTrue(serval.isa_supported(host_max))
        self.assertTrue(len(serval.active_isa_name()) > 0)
        self.assertTrue(len(serval.host_max_isa_name()) > 0)
        self.assertEqual(serval.isa_name(serval.IsaLevel.SCALAR), "Scalar")

        # Full uint32 enum validation (must NOT narrow 256 -> 0 == SCALAR).
        self.assertFalse(serval.isa_supported(256))
        self.assertFalse(serval.isa_supported(0xFFFFFFFF))
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.set_forced_isa(256)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.set_forced_isa(99)

        # Reject bool passed as ISA enum.
        with self.assertRaises(TypeError):
            serval.isa_supported(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            serval.set_forced_isa(False)  # type: ignore[arg-type]

    def test_scoped_isa_override_and_nested_restore(self) -> None:
        serval.clear_forced_isa()
        self.assertFalse(serval.has_forced_isa())
        orig = serval.active_isa()

        with serval.scoped_isa_override(serval.IsaLevel.SCALAR) as forced:
            self.assertEqual(forced, serval.IsaLevel.SCALAR)
            self.assertEqual(serval.active_isa(), serval.IsaLevel.SCALAR)
            self.assertTrue(serval.has_forced_isa())
            with serval.scoped_isa_override(orig) as inner:
                self.assertEqual(inner, orig)
                self.assertTrue(serval.has_forced_isa())
            # Must restore back to forced SCALAR (not unforced)!
            self.assertTrue(serval.has_forced_isa())
            self.assertEqual(serval.active_isa(), serval.IsaLevel.SCALAR)

        self.assertFalse(serval.has_forced_isa())
        self.assertEqual(serval.active_isa(), orig)

        for cand in serval.IsaLevel:
            if not serval.isa_supported(cand):
                with self.assertRaises(serval.ServalUnsupportedError):
                    with serval.scoped_isa_override(cand):
                        pass
                self.assertFalse(serval.has_forced_isa())
                break

    def test_cross_isa_bit_exact_parity(self) -> None:
        supported = [lvl for lvl in serval.IsaLevel if serval.isa_supported(lvl)]
        self.assertIn(serval.IsaLevel.SCALAR, supported)
        if len(supported) < 2:
            self.skipTest("cross-ISA parity needs >= 2 supported SIMD backends on this host")

        stream_cfg = serval.StreamConfig(window_size=64, packet_bytes=1409, key_seed=99)
        stream_pkts = _make_packets(48, 1409, seed=11)
        ref_stream_rep: Optional[bytes] = None
        compared = 0

        try:
            for isa in supported:
                with serval.scoped_isa_override(isa):
                    self.assertEqual(serval.active_isa(), isa)
                    with serval.StreamEncoder(stream_cfg) as senc:
                        for seq, p in enumerate(stream_pkts):
                            senc.add_source_packet(seq, p)
                        _, srep = senc.emit_repair()
                    if ref_stream_rep is None:
                        ref_stream_rep = srep
                    else:
                        self.assertEqual(srep, ref_stream_rep, f"Mode 2 mismatch on {isa.name}")
                        compared += 1
        finally:
            serval.clear_forced_isa()
        self.assertEqual(compared, len(supported) - 1)

    def test_library_discovery_precedence_resolution_and_fail_loudly(self) -> None:
        lib_name = _ffi._platform_lib_names()[0]
        clean_env = {
            k: v for k, v in os.environ.items() if k not in ("SERVAL_LIB_PATH", "SERVAL_LIB_DIR")
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            # 1. Synthetic repository tree: the REAL _default_repo_search_dirs() runs against it
            #    (so reversing build/ vs build-verify/ in production would fail this test).
            fake_ffi = root / "examples" / "python" / "serval" / "_ffi.py"
            fake_ffi.parent.mkdir(parents=True)
            fake_ffi.write_text("# synthetic\n")
            dir_verify = root / "build-verify"
            dir_build = root / "build"
            dir_py = root / "examples" / "python"
            dir_verify.mkdir()
            dir_build.mkdir()
            f_verify = dir_verify / lib_name
            f_build = dir_build / lib_name
            f_py = dir_py / lib_name
            for f in (f_verify, f_build, f_py):
                f.write_bytes(b"x")

            attempted: list[str] = []
            accept: list[Optional[str]] = [None]

            def fake_load(path_str: str) -> Any:
                attempted.append(path_str)
                if accept[0] is not None and path_str == accept[0]:
                    return mock.MagicMock(path=path_str)
                raise serval.ServalLibraryError(f"rejected {path_str}", operation="load_library")

            with mock.patch.dict(os.environ, clean_env, clear=True), mock.patch.object(
                _ffi, "__file__", str(fake_ffi)
            ), mock.patch.object(_ffi, "_try_load_cdll", side_effect=fake_load):
                self.assertEqual(_ffi._default_repo_search_dirs(), [dir_verify, dir_build, dir_py])

                accept[0] = str(f_build)
                self.assertEqual(_ffi._discover_and_load(None).path, str(f_build))
                # build-verify/ MUST be tried strictly before build/, with resolved absolute paths!
                self.assertEqual(attempted, [str(f_verify), str(f_build)])

                attempted.clear()
                accept[0] = str(f_py)
                self.assertEqual(_ffi._discover_and_load(None).path, str(f_py))
                self.assertEqual(attempted, [str(f_verify), str(f_build), str(f_py)])

                # 2. System stage: find_library() result first, then deduplicated platform SONAMEs.
                sonames = list(_ffi._system_sonames())
                attempted.clear()
                accept[0] = sonames[0]
                with mock.patch("ctypes.util.find_library", return_value=None):
                    for f in (f_verify, f_build, f_py):
                        f.unlink()
                    self.assertEqual(_ffi._discover_and_load(None).path, sonames[0])
                    self.assertEqual(attempted, [sonames[0]])
                attempted.clear()
                accept[0] = None
                with mock.patch("ctypes.util.find_library", return_value=sonames[1]):
                    with self.assertRaises(serval.ServalLibraryError):
                        _ffi._discover_and_load(None)
                    self.assertEqual(attempted, [sonames[1]] + [n for n in sonames if n != sonames[1]])
                for f in (f_verify, f_build, f_py):
                    f.write_bytes(b"x")

            # SERVAL_LIB_DIR="." must resolve to an absolute path before calling CDLL (no bare soname!).
            attempted.clear()
            accept[0] = str(f_build)
            old_cwd = os.getcwd()
            try:
                os.chdir(dir_build)
                with mock.patch.dict(
                    os.environ, {**clean_env, "SERVAL_LIB_DIR": "."}, clear=True
                ), mock.patch.object(_ffi, "_try_load_cdll", side_effect=fake_load):
                    loaded2 = _ffi._discover_and_load(None)
                    self.assertEqual(loaded2.path, str(f_build))
                    self.assertEqual(attempted, [str(f_build)])
                    self.assertTrue(Path(attempted[0]).is_absolute())
            finally:
                os.chdir(old_cwd)

            # Empty SERVAL_LIB_PATH="" and SERVAL_LIB_DIR="" MUST fail loudly (never silently fall through!).
            with mock.patch.dict(os.environ, {**clean_env, "SERVAL_LIB_PATH": ""}, clear=True):
                with self.assertRaises(serval.ServalLibraryError):
                    _ffi._discover_and_load(None)
            with mock.patch.dict(os.environ, {**clean_env, "SERVAL_LIB_DIR": ""}, clear=True):
                with self.assertRaises(serval.ServalLibraryError):
                    _ffi._discover_and_load(None)

            # 3. Path-resolution failures (e.g. unknown ~user) stay inside ServalLibraryError.
            bad_user_path = "~serval-nonexistent-user-zz9/libserval.so"
            with mock.patch.object(Path, "expanduser", side_effect=RuntimeError("no home")):
                with self.assertRaises(serval.ServalLibraryError) as ctx_path:
                    _ffi._discover_and_load(bad_user_path)
                self.assertIsInstance(ctx_path.exception.__cause__, RuntimeError)
                with mock.patch.dict(
                    os.environ, {**clean_env, "SERVAL_LIB_DIR": "~serval-nonexistent-user-zz9"}, clear=True
                ):
                    with self.assertRaises(serval.ServalLibraryError):
                        _ffi._discover_and_load(None)

        # 4. Real filesystem artifact checks (explicit resolved path, SERVAL_LIB_PATH, SERVAL_LIB_DIR).
        current_path = Path(_ffi.get_library().path)
        if current_path.is_absolute() and current_path.is_file():
            resolved = serval.load_library(current_path)
            self.assertEqual(resolved, str(current_path.resolve()))
            self.assertTrue(Path(resolved).is_absolute())

            env_base = {k: v for k, v in clean_env.items()}
            env_base["PYTHONPATH"] = str(_PY_DIR)
            with tempfile.TemporaryDirectory() as libdirs:
                canon_dir = Path(libdirs) / "canonical"
                custom_dir = Path(libdirs) / "custom"
                canon_dir.mkdir()
                custom_dir.mkdir()
                # Directory overrides only discover canonical filenames; a non-canonical name fails.
                _link_or_copy(current_path, canon_dir / lib_name)
                _link_or_copy(current_path, custom_dir / "custom-codec.so")
                for overrides, expect_ok in (
                    ({"SERVAL_LIB_PATH": str(current_path)}, True),
                    ({"SERVAL_LIB_PATH": str(custom_dir / "custom-codec.so")}, True),
                    ({"SERVAL_LIB_DIR": str(canon_dir)}, True),
                    ({"SERVAL_LIB_DIR": str(custom_dir)}, False),
                    ({"SERVAL_LIB_PATH": "/nonexistent/serval/libserval.so"}, False),
                    ({"SERVAL_LIB_PATH": ""}, False),
                    ({"SERVAL_LIB_DIR": ""}, False),
                ):
                    proc = subprocess.run(
                        [sys.executable, "-B", "-c", "import serval; print(serval.abi_version())"],
                        env={**env_base, "PYTHONDONTWRITEBYTECODE": "1", **overrides},
                        capture_output=True,
                        text=True,
                        timeout=20,
                        check=False,
                    )
                    if expect_ok:
                        self.assertEqual(proc.returncode, 0, f"{overrides}: {proc.stderr}")
                        self.assertEqual(proc.stdout.strip(), "1")
                    else:
                        self.assertNotEqual(proc.returncode, 0, f"{overrides} unexpectedly loaded")
                        self.assertIn("ServalLibraryError", proc.stderr)

        with self.assertRaises(serval.ServalLibraryError):
            serval.load_library("/nonexistent/path/to/libserval_missing.so")
        self.assertEqual(serval.abi_version(), serval.SERVAL_C_ABI_VERSION)

    def test_pure_helpers_and_wire_headers(self) -> None:
        self.assertEqual(serval.stream_repair_wire_bytes(19, serval.StreamParityField.GF16), 20)
        self.assertEqual(serval.stream_repair_wire_bytes(19, serval.StreamParityField.GF32), 20)
        self.assertEqual(serval.stream_repair_wire_bytes(17, serval.StreamParityField.GF16), 18)
        self.assertEqual(serval.stream_repair_wire_bytes(17, serval.StreamParityField.GF32), 20)

        # Mode 2 32B header roundtrip + struct LE parity + short & empty buffer rejection
        shdr = serval.RepairHeader(
            win_start=1000,
            win_end_exclusive=1256,
            repair_seq=77,
            repair_coord=0x8010,
            flags=serval.SERVAL_STREAM_REPAIR_FLAG_GF32,
            reserved=0,
        )
        self.assertEqual(shdr.parity_field, serval.StreamParityField.GF32)
        sraw = shdr.to_bytes()
        self.assertEqual(len(sraw), 32)
        self.assertEqual(
            sraw,
            struct.pack("<QQQIHH", 1000, 1256, 77, 0x8010, serval.SERVAL_STREAM_REPAIR_FLAG_GF32, 0),
        )
        self.assertEqual(serval.RepairHeader.from_bytes(sraw), shdr)
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.RepairHeader.from_bytes(sraw[:31])
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.RepairHeader.from_bytes(b"")

        self.assertEqual(serval.StreamConfig.default(), serval.StreamConfig())




class TestMode2Stream(unittest.TestCase):
    def test_gf16_and_gf32_schedules_odd_s_bursts_and_empty_pop_protection(self) -> None:
        for field in (serval.StreamParityField.GF16, serval.StreamParityField.GF32):
            for sched in (serval.StreamChunkSchedule.FLAT256, serval.StreamChunkSchedule.DYADIC_RAMP):
                for s in (1, 3, 17, 1409):
                    cfg = serval.StreamConfig(
                        window_size=64,
                        packet_bytes=s,
                        parity_field=field,
                        chunk_schedule=sched,
                        key_seed=1234,
                    )
                    pkts = _make_packets(96, s, seed=s + int(field))
                    lost = set(range(20, 28)) | set(range(60, 72))
                    recovered: dict[int, bytes] = {}
                    wire = serval.stream_repair_wire_bytes(s, field)

                    with serval.StreamEncoder(cfg) as enc, serval.StreamDecoder(cfg) as dec:
                        self.assertEqual(enc.repair_wire_bytes, wire)
                        self.assertEqual(dec.repair_wire_bytes, wire)
                        self.assertEqual(dec.recovered_count, 0)
                        self.assertEqual(dec.pending_recovered_count, 0)
                        self.assertIsNone(dec.pop_recovered())

                        for seq, pkt in enumerate(pkts):
                            enc.add_source_packet(seq, pkt)
                            if seq not in lost:
                                dec.add_source_packet(seq, pkt)
                            if seq == 30:
                                batch = enc.emit_repair_batch(8)
                                hdrs = [h for h, _ in batch]
                                flat_rep = b"".join(p for _, p in batch)
                                dec.add_repair_batch_flat(hdrs, flat_rep)
                                before_cnt = dec.recovered_count
                                self.assertEqual(before_cnt, dec.pending_recovered_count)
                                self.assertEqual(before_cnt, 8)  # Exactly the 8 lost seqs 20..27

                                # CRITICAL P1-1: empty bytearray() MUST raise ServalInvalidSizeError
                                # and MUST NOT pop/discard the queued packet (including when S == 1)!
                                with self.assertRaises(serval.ServalInvalidSizeError):
                                    dec.pop_recovered_into(bytearray())
                                self.assertEqual(dec.recovered_count, before_cnt)
                                if s > 1:
                                    with self.assertRaises(serval.ServalInvalidSizeError):
                                        dec.pop_recovered_into(bytearray(s - 1))
                                    self.assertEqual(dec.recovered_count, before_cnt)

                                # Next properly-sized pop gets the very first queued packet intact!
                                first_buf = bytearray(s)
                                first_seq = dec.pop_recovered_into(first_buf)
                                self.assertEqual(first_seq, 20)
                                self.assertEqual(bytes(first_buf), pkts[20])
                                recovered[20] = bytes(first_buf)
                                self.assertEqual(dec.recovered_count, 7)

                                for rec in dec.drain_recovered():
                                    recovered[rec.seq] = rec.data
                                self.assertEqual(dec.recovered_count, 0)
                                enc.advance_window(31)
                            if seq == 80:
                                out_bufs = [bytearray(wire) for _ in range(12)]
                                hdrs = enc.emit_repair_batch_into(out_bufs)
                                dec.add_repair_batch(hdrs, out_bufs)
                                for rec in dec.drain_recovered():
                                    recovered[rec.seq] = rec.data

                        self.assertEqual(set(recovered.keys()), lost)
                        for lseq in lost:
                            self.assertEqual(recovered[lseq], pkts[lseq])
                            self.assertTrue(dec.has_source_packet(lseq))
                            self.assertEqual(dec.copy_source_packet(lseq), pkts[lseq])
                            dst = bytearray(s)
                            self.assertEqual(dec.copy_source_packet_into(lseq, dst), s)
                            self.assertEqual(bytes(dst), pkts[lseq])
                        # Empty buffer passed to copy_source_packet_into raises ServalInvalidSizeError.
                        with self.assertRaises(serval.ServalInvalidSizeError):
                            dec.copy_source_packet_into(20, bytearray())
                        with self.assertRaises(serval.ServalNeedMorePacketsError):
                            dec.copy_source_packet(999_999)

    def test_rollover_past_32768_and_actual_fifo_eviction_without_polling(self) -> None:
        cfg = serval.StreamConfig(
            window_size=32,
            packet_bytes=37,
            parity_field=serval.StreamParityField.GF16,
            decoder_history_windows=1,
        )
        # Native history has a minimum ring capacity of 256 -> stream 400 packets across
        # seq = 32768 rollover WITHOUT polling FIFO so earlier recovered entries genuinely evict!
        start_seq = 32_750
        total = 400
        dropped_seqs: list[int] = []
        with serval.StreamEncoder(cfg) as enc, serval.StreamDecoder(cfg) as dec:
            for offset in range(total):
                seq = start_seq + offset
                pkt = bytes(((seq * 71) ^ ((seq >> 8) * 19) ^ (b * 13)) & 0xFF for b in range(37))
                enc.add_source_packet(seq, pkt)
                if offset % 16 == 4:
                    dropped_seqs.append(seq)
                    hdr, rep = enc.emit_repair()
                    dec.add_repair_packet(hdr, rep)
                else:
                    dec.add_source_packet(seq, pkt)

            # Independent oracle: ring = next_pow2(clamp(W * history, 256, 65536)) = 256, so after
            # the last seq (offset 399) only offsets 144..399 are retained. Dropped offsets are
            # 4, 20, ..., 388: offsets 148..388 must be retained, 4..132 must be evicted.
            exp_retained = [start_seq + off for off in range(148, total, 16)]
            exp_evicted = [start_seq + off for off in range(4, 144, 16)]
            self.assertEqual(sorted(exp_retained + exp_evicted), dropped_seqs)
            for seq in exp_retained:
                self.assertTrue(dec.has_source_packet(seq), f"seq {seq} should be retained")
            for seq in exp_evicted:
                self.assertFalse(dec.has_source_packet(seq), f"seq {seq} should be evicted")
            expected_retained = exp_retained

            live = dec.drain_recovered()
            self.assertEqual([r.seq for r in live], expected_retained)
            for rec in live:
                expected_data = bytes(
                    ((rec.seq * 71) ^ ((rec.seq >> 8) * 19) ^ (b * 13)) & 0xFF for b in range(37)
                )
                self.assertEqual(rec.data, expected_data)
            self.assertIsNone(dec.pop_recovered())

    def test_forged_repair_headers_exact_status_and_transactional_reset(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=64, num_threads=2)
        pkts = _make_packets(32, 64, seed=42)
        with serval.StreamEncoder(cfg) as enc, serval.StreamDecoder(cfg) as dec:
            for seq, p in enumerate(pkts):
                enc.add_source_packet(seq, p)
                if seq != 10:
                    dec.add_source_packet(seq, p)
            valid_hdr, valid_rep = enc.emit_repair()

            # Assert exact expected native status subclass for every forged header case!
            forged_cases = [
                serval.RepairHeader(10, 5, 0, valid_hdr.repair_coord, 0, 0),    # win_start > win_end
                serval.RepairHeader(10, 10, 0, valid_hdr.repair_coord, 0, 0),   # empty window
                serval.RepairHeader(0, 64, 0, valid_hdr.repair_coord, 0, 0),    # span > W
                serval.RepairHeader(0, 32, 0, 0x0005, 0, 0),                    # coord in V_15
                serval.RepairHeader(0, 32, 0, valid_hdr.repair_coord, 0, 1),    # reserved != 0
                serval.RepairHeader(
                    0, 32, 0, valid_hdr.repair_coord, serval.SERVAL_STREAM_REPAIR_FLAG_GF32, 0
                ),  # wrong field flag
            ]
            for bad_hdr in forged_cases:
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    dec.add_repair_packet(bad_hdr, valid_rep)

            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.add_repair_packet(valid_hdr, valid_rep[:-1])
            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.add_repair_packet(valid_hdr, b"")

            # Batch containing a valid 1st repair followed by an invalid 2nd header fails
            # with ServalInvalidArgumentError on native header preflight without corrupting
            # decoder state, so the valid repair below still recovers seq 10 cleanly.
            bad_hdr = serval.RepairHeader(10, 5, 0, valid_hdr.repair_coord, 0, 0)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                dec.add_repair_batch([valid_hdr, bad_hdr], [valid_rep, valid_rep])
            with self.assertRaises(serval.ServalInvalidArgumentError):
                dec.add_repair_batch_flat([valid_hdr, bad_hdr], valid_rep + valid_rep)
            self.assertEqual(dec.drain_recovered(), [])

            # GENUINE partial commit (late ingestion error, no resubmission): on FRESH decoders,
            # row 1 recovers seq 10 in window [0, 32); row 2 covers the fully-received window
            # [32, 64) with a corrupted payload, so it is rejected only during ingestion.
            # The batch raises, yet seq 10 is already committed and queued in the FIFO.
            pc_pkts = _make_packets(64, 64, seed=43)
            pc_cfg = serval.StreamConfig(window_size=32, packet_bytes=64)
            for api in ("ptr", "flat"):
                with serval.StreamEncoder(pc_cfg) as pc_enc, serval.StreamDecoder(pc_cfg) as pc_dec:
                    if not pc_dec.verify_wire_consistency:
                        pc_dec.verify_wire_consistency = True
                    for sq in range(32):
                        pc_enc.add_source_packet(sq, pc_pkts[sq])
                        if sq != 10:
                            pc_dec.add_source_packet(sq, pc_pkts[sq])
                    h_a, r_a = pc_enc.emit_repair()
                    for sq in range(32, 64):
                        pc_enc.add_source_packet(sq, pc_pkts[sq])
                        pc_dec.add_source_packet(sq, pc_pkts[sq])
                    h_b, r_b = pc_enc.emit_repair()
                    self.assertEqual((h_a.win_start, h_b.win_start), (0, 32))
                    corrupt_b = bytearray(r_b)
                    corrupt_b[0] ^= 0x01
                    self.assertEqual(pc_dec.recovered_count, 0)
                    with self.assertRaises(serval.ServalInvalidArgumentError):
                        if api == "ptr":
                            pc_dec.add_repair_batch([h_a, h_b], [r_a, bytes(corrupt_b)])
                        else:
                            pc_dec.add_repair_batch_flat([h_a, h_b], r_a + bytes(corrupt_b))
                    first = pc_dec.pop_recovered()
                    self.assertIsNotNone(first, f"{api}: partial commit must queue seq 10")
                    self.assertEqual((first.seq, first.data) if first else None, (10, pc_pkts[10]))
                    self.assertIsNone(pc_dec.pop_recovered())

            # Huge count into tiny flat destination rejected BEFORE allocating headers (trapped)!
            with mock.patch(
                "serval.stream.scratch_array",
                side_effect=AssertionError("must not acquire metadata"),
            ):
                with self.assertRaises(serval.ServalInvalidSizeError):
                    enc.emit_repair_batch_flat_into(100_000_000, bytearray(16))

            # Oversized allocating batch wraps MemoryError / overflow in ServalOutOfMemoryError
            # (subclasses BOTH ServalError and MemoryError) without touching huge real RAM.
            with mock.patch("builtins.bytearray", side_effect=MemoryError("oom")):
                with self.assertRaises(serval.ServalOutOfMemoryError) as oom_ctx:
                    enc.emit_repair_batch(16)
                self.assertIsInstance(oom_ctx.exception, MemoryError)
            with self.assertRaises(serval.ServalOutOfMemoryError):
                _ffi.alloc_bytearray(_ffi.SIZE_MAX + 1, "test_oom")
            with self.assertRaises(serval.ServalOutOfMemoryError):
                _ffi.alloc_ctypes_array(_ffi.CStreamRepairHeader, 1 << 60, "test_oom")

            # Valid repair still recovers seq 10 cleanly!
            dec.add_repair_packet(valid_hdr, valid_rep)
            rec = dec.pop_recovered()
            self.assertIsNotNone(rec)
            self.assertEqual((rec.seq, rec.data) if rec else None, (10, pkts[10]))

            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.reset(serval.StreamConfig(window_size=4, packet_bytes=64))
            self.assertEqual(enc.active_window_count, 32)
            self.assertEqual(enc.emit_repair_batch(0), [])
            self.assertEqual(enc.emit_repair_batch_into([]), [])
            self.assertEqual(enc.emit_repair_batch_flat_into(0, bytearray(64)), [])
            dec.add_repair_batch([], [])
            dec.add_repair_batch_flat([], b"")
            enc.reset(None)
            self.assertEqual(enc.active_window_count, 0)
            self.assertEqual(enc.num_threads, 2)
            dec.reset(None)
            self.assertEqual(dec.num_threads, 2)

    def test_fifo_python_allocation_failure_never_loses_popped_packets(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=48)
        pkts = _make_packets(32, 48, seed=61)
        lost = [5, 9, 17]

        def make_queued() -> tuple[serval.StreamEncoder, serval.StreamDecoder]:
            enc = serval.StreamEncoder(cfg)
            dec = serval.StreamDecoder(cfg)
            for sq, p in enumerate(pkts):
                enc.add_source_packet(sq, p)
                if sq not in lost:
                    dec.add_source_packet(sq, p)
            batch = enc.emit_repair_batch(len(lost))
            dec.add_repair_batch([h for h, _ in batch], [p for _, p in batch])
            self.assertEqual(dec.recovered_count, len(lost))
            return enc, dec

        real_rp = serval.stream.RecoveredPacket

        def flaky_factory(fail_on: set[int]) -> Any:
            calls = [0]

            def factory(**kw: Any) -> Any:
                calls[0] += 1
                if calls[0] in fail_on:
                    raise MemoryError("simulated RecoveredPacket allocation failure")
                return real_rp(**kw)

            return factory

        # 1. drain_recovered(): failure converting the 2nd popped packet loses nothing.
        enc, dec = make_queued()
        with enc, dec:
            with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=flaky_factory({2})):
                with self.assertRaises(MemoryError):
                    dec.drain_recovered()
            self.assertEqual(dec.recovered_count, len(lost))
            got = dec.drain_recovered()
            self.assertEqual([r.seq for r in got], lost)
            self.assertEqual([r.data for r in got], [pkts[i] for i in lost])
            self.assertEqual(dec.recovered_count, 0)

        # 2. pop_recovered(): a failed conversion is redelivered first, in order, by ANY pop API.
        enc, dec = make_queued()
        with enc, dec:
            with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=flaky_factory({1})):
                with self.assertRaises(MemoryError):
                    dec.pop_recovered()
            self.assertEqual(dec.recovered_count, len(lost))
            out = bytearray(48)
            self.assertEqual(dec.pop_recovered_into(out), lost[0])
            self.assertEqual(bytes(out), pkts[lost[0]])
            rec = dec.pop_recovered()
            self.assertEqual((rec.seq, rec.data) if rec else None, (lost[1], pkts[lost[1]]))
            # 3. reset() discards wrapper-held state belonging to the previous stream.
            with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=flaky_factory({1})):
                with self.assertRaises(MemoryError):
                    dec.pop_recovered()
            self.assertEqual(dec.recovered_count, 1)
            dec.reset()
            self.assertEqual(dec.recovered_count, 0)
            self.assertIsNone(dec.pop_recovered())


class TestAsymmetricThreadIndependence(unittest.TestCase):

    def test_mode2_asymmetric_threads_over_256kib(self) -> None:
        w, s = 256, 4096
        pkts = _make_packets(w, s, seed=88)
        self.assertEqual(len(set(pkts)), w)
        lost = set(range(100, 132))
        ref_wire: list[tuple[bytes, bytes]] | None = None

        for t_enc, t_dec in ((1, 4), (4, 1), (3, 7), (7, 3)):
            ecfg = serval.StreamConfig(window_size=w, packet_bytes=s, key_seed=555, num_threads=t_enc)
            dcfg = serval.StreamConfig(window_size=w, packet_bytes=s, key_seed=555, num_threads=t_dec)
            with serval.StreamEncoder(ecfg) as enc, serval.StreamDecoder(dcfg) as dec:
                self.assertEqual(enc.num_threads, t_enc)
                self.assertEqual(dec.num_threads, t_dec)
                for seq, p in enumerate(pkts):
                    enc.add_source_packet(seq, p)
                    if seq not in lost:
                        dec.add_source_packet(seq, p)
                batch = enc.emit_repair_batch(len(lost))
                hdrs = [h for h, _ in batch]
                reps = [p for _, p in batch]
                wire_pairs = [(h.to_bytes(), p) for h, p in batch]
                if ref_wire is None:
                    ref_wire = wire_pairs
                else:
                    self.assertEqual(
                        wire_pairs, ref_wire, f"Mode 2 header/payload divergence at T_enc={t_enc}"
                    )
                dec.add_repair_batch(hdrs, reps)
                got = {r.seq: r.data for r in dec.drain_recovered()}
                self.assertEqual(set(got.keys()), lost)
                for lseq in lost:
                    self.assertEqual(got[lseq], pkts[lseq])


class TestBufferProtocolSafetyAndLifecycle(unittest.TestCase):
    def test_zero_copy_buffers_generators_and_scalar_arrays(self) -> None:
        s = 16
        raw_slab = bytearray(b"".join(_make_packets(4, s, seed=5)))
        ro_bytes = bytes(raw_slab)
        ro_mv = memoryview(ro_bytes)
        w_mv = memoryview(raw_slab)

        cfg = serval.StreamConfig(window_size=16, packet_bytes=s)
        with serval.StreamEncoder(cfg) as enc, serval.StreamDecoder(cfg) as dec:
            for i in range(4):
                enc.add_source_packet(i, ro_mv[i * s : (i + 1) * s])
                if i >= 2:
                    dec.add_source_packet(i, w_mv[i * s : (i + 1) * s])
            out_arr = array.array("I", [0] * (s // 4))
            h0, written = enc.emit_repair_into(out_arr)
            self.assertEqual(written, s)

            with mmap.mmap(-1, s) as mm:
                h1, w2 = enc.emit_repair_into(mm)
                self.assertEqual(w2, s)
                dec.add_repair_batch((h for h in (h0, h1)), (p for p in (out_arr, mm)))
            recs = {r.seq: r.data for r in dec.drain_recovered()}
            self.assertEqual(recs[0], ro_bytes[0:s])
            self.assertEqual(recs[1], ro_bytes[s : 2 * s])

        # CPython fast path is genuinely zero-copy: a read-only slice over writable backing
        # pins at EXACTLY backing_address + slice_offset (no hidden copy).
        if _ffi._USE_CPYTHON_GETBUFFER:
            backing = bytearray(64)
            back_arr = (ctypes.c_uint8 * 64).from_buffer(backing)
            back_addr = ctypes.addressof(back_arr)
            del back_arr
            ro_slice = memoryview(backing).toreadonly()[8:40]
            try:
                pin = _ffi.pin_readonly_buffer(ro_slice)
                try:
                    self.assertEqual(pin.addr, back_addr + 8)
                    self.assertEqual(pin.nbytes, 32)
                    self.assertTrue(pin.disjoint_provable)
                finally:
                    pin.release()
            finally:
                ro_slice.release()
            backing.append(0)  # Proves every export was released.

        ro_mv.release()
        w_mv.release()
        raw_slab.append(0xAA)

    def test_writable_pointer_object_struct_exporters_rejected_pin_only(self) -> None:
        # Pin-only tests verifying direct, sliced, byte-cast, empty, and ctypes.from_buffer
        # aliases over pointer-, object-, and structure-backed storage are ALL rejected!
        class DummyStruct(ctypes.Structure):
            _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32)]

        class DummyUnion(ctypes.Union):
            _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint8 * 4)]

        obj_arr = (ctypes.py_object * 4)()
        vp_arr = (ctypes.c_void_p * 4)()
        st_obj = DummyStruct(1, 2)
        un_obj = DummyUnion(a=3)
        byte_alias_over_obj = (ctypes.c_uint8 * ctypes.sizeof(obj_arr)).from_buffer(obj_arr)

        views_to_release: list[memoryview] = []
        try:
            mv_obj_cast = memoryview(obj_arr).cast("B")
            mv_obj_slice = mv_obj_cast[4:12]
            mv_obj_empty = mv_obj_cast[:0]
            mv_vp_cast = memoryview(vp_arr).cast("B")
            mv_st_cast = memoryview(st_obj).cast("B")
            mv_un_cast = memoryview(un_obj).cast("B")
            views_to_release.extend(
                [mv_obj_slice, mv_obj_empty, mv_obj_cast, mv_vp_cast, mv_st_cast, mv_un_cast]
            )

            # ctypes subclasses cannot shadow _b_base_/_objects (read via C-level descriptors).
            class LyingCtypesArray(ctypes.c_uint8 * ctypes.sizeof(obj_arr)):  # type: ignore[misc]
                _b_base_ = None
                _objects = None

            lying_alias = LyingCtypesArray.from_buffer(obj_arr)
            with self.assertRaises(TypeError):
                _ffi.pin_writable_buffer(lying_alias, name="out")
            del lying_alias
            # Unrecognized native exporters (no verifiable provenance) are rejected fail-closed.
            bio_view = io.BytesIO(b"abcd").getbuffer()
            with self.assertRaises(TypeError):
                _ffi.pin_writable_buffer(bio_view, name="out")
            bio_view.release()
            for bad in (
                obj_arr,
                mv_obj_cast,
                mv_obj_slice,
                mv_obj_empty,
                vp_arr,
                mv_vp_cast,
                st_obj,
                mv_st_cast,
                un_obj,
                mv_un_cast,
                byte_alias_over_obj,
            ):
                with self.assertRaises(TypeError, msg=f"failed to reject {type(bad)}"):
                    _ffi.pin_writable_buffer(bad, name="out")

            # Wrapper exporters (numpy-style ndarray emulation via Python 3.12+ __buffer__):
            # an advertised byte format is NOT enough; backing provenance must be proven.
            if sys.version_info >= (3, 12):

                class WrapperExporter:
                    """Byte-format view whose `.base` chain names its real backing storage."""

                    def __init__(self, base: Any, view_factory: Any, owndata: Optional[bool] = None) -> None:
                        if base is not None:
                            self.base = base
                        if owndata is not None:
                            self.flags = type("Flags", (), {"owndata": owndata})()
                        self._factory = view_factory

                    def __buffer__(self, flags: int) -> memoryview:
                        return self._factory()

                    def __release_buffer__(self, view: memoryview) -> None:
                        view.release()

                py_store = (ctypes.py_object * 1)()
                good_store = bytearray(16)
                rejects = [
                    # Empty byte slice whose .base is py_object storage (numpy.frombuffer analogue).
                    WrapperExporter(py_store, lambda: memoryview(good_store)[:0]),
                    # Nonempty byte view whose .base chain reaches py_object storage.
                    WrapperExporter(WrapperExporter(py_store, lambda: memoryview(good_store)), lambda: memoryview(good_store)),
                    # No provenance at all (no .base, no flags.owndata).
                    WrapperExporter(None, lambda: memoryview(good_store)),
                    WrapperExporter(None, lambda: memoryview(good_store), owndata=False),
                ]
                for bad_wrap in rejects:
                    with self.assertRaises(TypeError):
                        _ffi.pin_writable_buffer(bad_wrap, name="out")
                accepts = [
                    WrapperExporter(good_store, lambda: memoryview(good_store)),
                    WrapperExporter(good_store, lambda: memoryview(good_store)[:0]),
                ]
                for ok_wrap in accepts:
                    pin_ok = _ffi.pin_writable_buffer(ok_wrap, name="out")
                    pin_ok.release()

                class PyObjExporter:
                    """__buffer__ returning a view over object-reference storage (format 'O')."""

                    def __init__(self) -> None:
                        self.base = good_store  # Lying provenance: the real export is py_object.
                        self._store = (ctypes.py_object * 1)(object())

                    def __buffer__(self, flags: int) -> memoryview:
                        return memoryview(self._store)

                    def __release_buffer__(self, view: memoryview) -> None:
                        view.release()

                class NotAnExporter:
                    pass

                class ValueErrorExporter:
                    """Mimics numpy dtype=object: exporting raises ValueError."""

                    def __buffer__(self, flags: int) -> memoryview:
                        raise ValueError("cannot include dtype 'O' in a buffer")

                # Views/slices/casts OVER __buffer__ exporters must still reach (and validate)
                # the exporter and the view it really returned.
                wrapped_bad = [
                    lambda: memoryview(WrapperExporter(py_store, lambda: memoryview(good_store))),
                    lambda: memoryview(WrapperExporter(py_store, lambda: memoryview(good_store)))[:0],
                    lambda: memoryview(PyObjExporter()).cast("B"),
                    lambda: memoryview(WrapperExporter(None, lambda: memoryview(good_store))),
                    lambda: WrapperExporter(None, lambda: memoryview(py_store).cast("B"), owndata=True),
                    lambda: memoryview(WrapperExporter(None, lambda: memoryview(py_store).cast("B"), owndata=True)),
                    lambda: WrapperExporter(NotAnExporter(), lambda: memoryview(good_store)),
                    lambda: WrapperExporter(ValueErrorExporter(), lambda: memoryview(good_store)),
                    lambda: PyObjExporter(),
                ]
                for i, make_bad in enumerate(wrapped_bad):
                    bad_obj = make_bad()
                    with self.assertRaises(TypeError, msg=f"wrapped_bad[{i}] accepted"):
                        _ffi.pin_writable_buffer(bad_obj, name="out")
                    if isinstance(bad_obj, memoryview):
                        bad_obj.release()
                wrapped_ok = [
                    lambda: memoryview(WrapperExporter(good_store, lambda: memoryview(good_store))),
                    lambda: memoryview(WrapperExporter(good_store, lambda: memoryview(good_store)))[:0],
                ]
                for i, make_ok in enumerate(wrapped_ok):
                    ok_obj = make_ok()
                    pin_ok2 = _ffi.pin_writable_buffer(ok_obj, name="out")
                    pin_ok2.release()
                    ok_obj.release()
                # Ownership metadata is trusted ONLY from a recognized owner type (numpy ndarray).
                class FakeNdarray:
                    """numpy.ndarray stand-in (recognized owner type) exporting `store`."""

                    def __init__(self, store: Any) -> None:
                        self.base = None
                        self.flags = type("Flags", (), {"owndata": True})()
                        self._store = store

                    def __buffer__(self, flags: int) -> memoryview:
                        return memoryview(self._store)

                    def __release_buffer__(self, view: memoryview) -> None:
                        view.release()

                FakeNdarray.__module__ = "numpy"
                FakeNdarray.__name__ = "ndarray"
                # Name-spoofing is NOT recognition: only a genuine numpy.ndarray (numpy already
                # imported) is trusted, so this Python exporter is ownerless -> rejected.
                self.assertFalse(_ffi._is_recognized_owner_type(FakeNdarray(good_store)))
                with self.assertRaises(TypeError):
                    _ffi.pin_writable_buffer(FakeNdarray(good_store), name="out")
                obj_owner = FakeNdarray((ctypes.py_object * 2)())
                for make_cast in (
                    lambda: memoryview(obj_owner).cast("B"),
                    lambda: memoryview(obj_owner).cast("B")[0:0],
                    lambda: memoryview(obj_owner).cast("B")[1:5],
                ):
                    cast_view = make_cast()
                    with self.assertRaises(TypeError):
                        _ffi.pin_writable_buffer(cast_view, name="out")
                    cast_view.release()
                # Non-recognized types claiming ownership are ownerless -> rejected.
                for fake_owner in (
                    WrapperExporter(None, lambda: memoryview(good_store), owndata=True),
                    memoryview(WrapperExporter(None, lambda: memoryview(good_store), owndata=True)).cast("B"),
                ):
                    with self.assertRaises(TypeError):
                        _ffi.pin_writable_buffer(fake_owner, name="out")
                    if isinstance(fake_owner, memoryview):
                        fake_owner.release()
                # `.base` cycles never establish a root -> rejected.
                cyc_a = WrapperExporter(None, lambda: memoryview(good_store))
                cyc_b = WrapperExporter(cyc_a, lambda: memoryview(good_store))
                cyc_a.base = cyc_b
                with self.assertRaisesRegex(TypeError, "cyclic"):
                    _ffi.pin_writable_buffer(cyc_a, name="out")
                good_store.append(0)  # Every export released (no validator retention).
        finally:
            del byte_alias_over_obj
            for mv in views_to_release:
                mv.release()

    def test_python312_buffer_exporter_reentrancy_no_deadlock(self) -> None:
        if sys.version_info < (3, 12):
            self.skipTest("Python 3.12+ __buffer__ protocol required")

        class ReentrantBuffer:
            """Exporter re-entering handle properties from its hooks (records outcomes)."""

            def __init__(self, getter: Any, init_byte: int = 0) -> None:
                self._getter = getter
                self._buf = bytearray([init_byte] * getter())
                self.base = self._buf  # Establishes byte-safe backing provenance.
                self.acquire_calls = 0
                self.release_calls = 0
                self.hook_errors: list[str] = []

            def __buffer__(self, flags: int) -> memoryview:
                self.acquire_calls += 1
                # Re-enter handle property on the SAME thread (would deadlock if handle lock held!).
                got = self._getter()  # Evaluated unconditionally (never inside `assert`).
                if got != len(self._buf):
                    self.hook_errors.append(f"acquire getter {got} != {len(self._buf)}")
                return memoryview(self._buf)

            def __release_buffer__(self, view: memoryview) -> None:
                self.release_calls += 1
                got = self._getter()
                if got != len(self._buf):
                    self.hook_errors.append(f"release getter {got} != {len(self._buf)}")
                view.release()

        outcome: dict[str, Any] = {}

        def scenario() -> None:
            try:
                scfg = serval.StreamConfig(window_size=16, packet_bytes=16)
                with serval.StreamEncoder(scfg) as senc, serval.StreamDecoder(scfg) as sdec:
                    _install_detect_lock(senc)
                    _install_detect_lock(sdec)
                    s_in = ReentrantBuffer(lambda: senc.packet_bytes, 0x55)
                    s_rep = ReentrantBuffer(lambda: senc.repair_wire_bytes, 0x00)
                    s_pop = ReentrantBuffer(lambda: sdec.packet_bytes, 0x00)
                    senc.add_source_packet(0, s_in)
                    hdr, w = senc.emit_repair_into(s_rep)
                    outcome["s_written"] = w
                    sdec.add_repair_packet(hdr, s_rep)
                    outcome["seq"] = sdec.pop_recovered_into(s_pop)
                    outcome["stream"] = (s_in, s_rep, s_pop)
            except BaseException as exc:  # Surface failures to the main thread.
                outcome["error"] = exc

        # Bounded: a re-entrancy deadlock regression fails in 30 s instead of hanging the suite.
        worker = threading.Thread(target=scenario, daemon=True)
        worker.start()
        worker.join(timeout=30.0)
        self.assertFalse(worker.is_alive(), "buffer-hook re-entrancy deadlocked")
        if "error" in outcome:
            raise outcome["error"]
        self.assertEqual(outcome["s_written"], 16)
        self.assertEqual(outcome["seq"], 0)
        s_pop_exp = outcome["stream"][2]
        self.assertEqual(bytes(s_pop_exp._buf), bytes([0x55] * 16))
        for exp in outcome["stream"]:
            self.assertGreaterEqual(exp.acquire_calls, 1)
            self.assertEqual(exp.acquire_calls, exp.release_calls)
            self.assertEqual(exp.hook_errors, [])

    def test_buffer_rejections_python_overlap_and_pin_append_oom(self) -> None:
        # 1. Direct BufferPinSet.check_disjoint() verification
        buf = bytearray(32)
        mv = memoryview(buf)
        try:
            with _ffi.BufferPinSet() as pins:
                pins.add_writable(mv[:16])
                pins.add_writable(mv[8:24])
                with self.assertRaises(ValueError):
                    pins.check_disjoint()
            with _ffi.BufferPinSet() as pins:
                pins.add_readonly(mv[:16])
                pins.add_writable(mv[8:24])
                with self.assertRaises(ValueError):
                    pins.check_disjoint()
            # Adjacent non-overlapping & read/read overlap succeed cleanly.
            with _ffi.BufferPinSet() as pins:
                pins.add_readonly(mv[:16])
                pins.add_readonly(mv[:16])
                pins.add_writable(mv[16:32])
                pins.check_disjoint()
        finally:
            mv.release()

        # 2. Verify Python overlap check blocks BEFORE native call is ever invoked!
        s = 16
        cfg = serval.StreamConfig(window_size=16, packet_bytes=s)
        pkts = _make_packets(4, s, seed=9)
        with serval.StreamEncoder(cfg) as enc, serval.StreamDecoder(cfg) as dec:
            for seq, p in enumerate(pkts):
                enc.add_source_packet(seq, p)

            with mock.patch.object(
                enc._state.lib,
                "serval_stream_encoder_emit_repair_batch",
                wraps=enc._state.lib.serval_stream_encoder_emit_repair_batch,
            ) as spy_emit:
                dup_buf = bytearray(s * 2)
                with self.assertRaises(ValueError) as ctx:
                    enc.emit_repair_batch_into([dup_buf, dup_buf])
                self.assertNotIsInstance(ctx.exception, serval.ServalError)
                self.assertEqual(spy_emit.call_count, 0)

            # str / bare buffer / strided / read-only rejections (match the intended diagnostic)
            with self.assertRaises(TypeError):
                enc.add_source_packet(0, "a" * s)
            with self.assertRaisesRegex(TypeError, "must be a sequence of packet buffers"):
                enc.emit_repair_batch_into(bytearray(2 * s))
            with self.assertRaisesRegex(TypeError, "must be a sequence of packet buffers"):
                dec.add_repair_batch([serval.RepairHeader(0, 1, 0, 0x8000)], b"x" * s)
            strided = memoryview(bytearray(s * 2))[::2]
            try:
                with self.assertRaises(BufferError):
                    enc.add_source_packet(0, strided)
                with self.assertRaises(BufferError):
                    enc.emit_repair_into(strided)
            finally:
                strided.release()

            with self.assertRaises(TypeError):
                enc.emit_repair_into(b"")
            with self.assertRaises(TypeError):
                enc.emit_repair_into(bytes(s))
            ro_view = memoryview(bytearray(s)).toreadonly()
            try:
                with self.assertRaises(TypeError):
                    enc.emit_repair_into(ro_view)
            finally:
                ro_view.release()

            # Partial pin failure releases all earlier pinned exports (0 leaked pins!).
            good_buf = bytearray(s)
            with self.assertRaises(TypeError):
                enc.emit_repair_batch_into([good_buf, "not_a_buffer"])
            good_buf.append(1)

        # 3. Failing BufferPinSet.pins.append (simulated MemoryError) releases acquired pin
        #    EXPLICITLY: the failing list retains the pin object, so ordinary refcount
        #    destruction cannot mask a missing release.
        class FailingList(list):  # type: ignore[type-arg]
            def __init__(self) -> None:
                super().__init__()
                self.retained: list[Any] = []

            def append(self, item: Any) -> None:
                self.retained.append(item)
                raise MemoryError("simulated list growth OOM")

        oom_ba = bytearray(16)
        pin_set = _ffi.BufferPinSet()
        failing = FailingList()
        pin_set.pins = failing  # type: ignore[assignment]
        with self.assertRaises(MemoryError):
            pin_set.add_writable(oom_ba)
        self.assertEqual(len(failing.retained), 1)
        oom_ba.append(0x7F)  # Would raise BufferError if the retained pin still held an export!
        with self.assertRaises(MemoryError):
            pin_set.add_readonly(oom_ba)
        self.assertEqual(len(failing.retained), 2)
        oom_ba.append(0x80)
        failing.retained.clear()

    def test_non_cpython_copy_fallback_disjointness_gate(self) -> None:
        orig_flag = _ffi._USE_CPYTHON_GETBUFFER
        ba = bytearray(16)
        ro_mv = memoryview(ba).toreadonly()
        c_arr = (ctypes.c_uint8 * 16)()
        ro_c_mv = memoryview(c_arr).toreadonly()
        ro_src = memoryview(bytearray(b"x")).toreadonly()
        try:
            _ffi._USE_CPYTHON_GETBUFFER = False
            # Unknown-provenance read-only copies are recorded (not rejected) at pin time...
            for ro in (ro_mv, ro_c_mv):
                pin = _ffi.pin_readonly_buffer(ro, need_provable_disjoint=True)
                self.assertFalse(pin.disjoint_provable)
                pin.release()
            # ... and check_disjoint() rejects them ONLY when a nonempty writer exists.
            with _ffi.BufferPinSet() as pins:
                pins.add_readonly(ro_mv, need_provable_disjoint=True)
                pins.add_writable(bytearray())  # Empty writer: no write span.
                pins.check_disjoint()
            with _ffi.BufferPinSet() as pins:
                pins.add_readonly(ro_mv, need_provable_disjoint=True)
                pins.add_writable(bytearray(16))
                with self.assertRaises(ValueError):
                    pins.check_disjoint()
            # Immutable exact bytes root IS provably disjoint.
            b_pin = _ffi.pin_readonly_buffer(b"0123456789abcdef", need_provable_disjoint=True)
            self.assertTrue(b_pin.disjoint_provable)
            b_pin.release()
            # Writable buffer passed as read-only input uses zero-copy from_buffer with exact address!
            with _ffi.BufferPinSet() as pins:
                pins.add_readonly(c_arr, need_provable_disjoint=True)
                pins.add_writable(c_arr)
                with self.assertRaises(ValueError):
                    pins.check_disjoint()
        finally:
            _ffi._USE_CPYTHON_GETBUFFER = orig_flag
            ro_src.release()
            ro_c_mv.release()
            ro_mv.release()

    def test_closed_handles_fail_before_args_iterators_and_copy_rejected(self) -> None:
        scfg = serval.StreamConfig(window_size=16, packet_bytes=16)
        senc = serval.StreamEncoder(scfg)
        # Copy / deepcopy must be rejected on exclusively owned handles!
        with self.assertRaises(TypeError):
            copy.copy(senc)
        with self.assertRaises(TypeError):
            copy.deepcopy(senc)

        senc.close()
        self.assertTrue(senc.closed)
        senc.close()  # Idempotent

        # Closed handle must raise ServalClosedError BEFORE validating bad args or consuming generators!
        consumed = 0

        def tracking_gen() -> Any:
            nonlocal consumed
            for _ in range(4):
                consumed += 1
                yield bytes(16)

        with self.assertRaises(serval.ServalClosedError):
            senc.reset("bad")  # type: ignore[arg-type]
        with self.assertRaises(serval.ServalClosedError):
            senc.add_source_packet(-1, "bad")
        with self.assertRaises(serval.ServalClosedError):
            with senc:
                pass

        sdec = serval.StreamDecoder(scfg)
        sdec.close()
        with self.assertRaises(serval.ServalClosedError):
            sdec.add_repair_batch(tracking_gen(), tracking_gen())
        self.assertEqual(consumed, 0)
        with self.assertRaises(serval.ServalClosedError):
            _ = sdec.recovered_count
        with self.assertRaises(serval.ServalClosedError):
            sdec.pop_recovered_into("bad")

        # Re-running __init__ on a live wrapper is rejected without touching its state/lock.
        with serval.StreamEncoder(scfg) as live_e:
            st_before = live_e._state
            with self.assertRaises(TypeError):
                live_e.__init__(scfg)  # type: ignore[misc]
            self.assertIs(live_e._state, st_before)
            self.assertEqual((live_e.window_size, live_e.packet_bytes), (16, 16))
        with serval.StreamDecoder(scfg) as live_s:
            with self.assertRaises(TypeError):
                live_s.__init__(scfg)  # type: ignore[misc]

    def test_reset_config_user_code_runs_outside_lock(self) -> None:
        holder: list[Any] = []

        class PeekStreamConfig(serval.StreamConfig):
            def to_c(self) -> Any:
                # Reads a handle property: deadlocks if reset() converts under the handle lock.
                holder.append(holder[0].packet_bytes)
                return super().to_c()

        outcome: dict[str, Any] = {}

        def scenario() -> None:
            try:
                cfg0 = serval.StreamConfig(window_size=16, packet_bytes=16)
                with serval.StreamEncoder(cfg0) as enc, serval.StreamDecoder(cfg0) as dec:
                    _install_detect_lock(enc)
                    _install_detect_lock(dec)
                    holder.append(enc)
                    enc.reset(PeekStreamConfig(window_size=32, packet_bytes=8, num_threads=2))
                    holder[0] = dec
                    dec.reset(PeekStreamConfig(window_size=32, packet_bytes=8, num_threads=3))
                    outcome["enc"] = (enc.window_size, enc.packet_bytes, enc.num_threads)
                    outcome["dec"] = (dec.window_size, dec.packet_bytes, dec.num_threads)
            except BaseException as exc:
                outcome["error"] = exc

        worker = threading.Thread(target=scenario, daemon=True)
        worker.start()
        worker.join(timeout=30.0)
        self.assertFalse(worker.is_alive(), "reset() deadlocked running user config code")
        if "error" in outcome:
            raise outcome["error"]
        self.assertEqual(outcome["enc"], (32, 8, 2))
        self.assertEqual(outcome["dec"], (32, 8, 3))
        self.assertEqual(holder[1:], [16, 16])

    def test_huge_int_diagnostics_and_py39_safe_annotations(self) -> None:
        # Oversized ints are reported by bit length, never via unbounded int->decimal
        # conversion (which raises ValueError under Python 3.11+ int_max_str_digits).
        huge = 10**5000
        for fn in (_ffi.check_uint16, _ffi.check_uint32, _ffi.check_uint64, _ffi.check_size):
            with self.assertRaises(OverflowError) as ctx_over:
                fn(huge, "field")
            self.assertIn("-bit integer", str(ctx_over.exception))
            with self.assertRaises(ValueError) as ctx_neg:
                fn(-huge, "field")
            self.assertNotIsInstance(ctx_neg.exception, OverflowError)
            self.assertIn("-bit integer", str(ctx_neg.exception))
        with self.assertRaises(OverflowError):
            serval.stream_repair_wire_bytes(huge, serval.StreamParityField.GF16)
        with self.assertRaises(serval.ServalOutOfMemoryError):
            _ffi.alloc_bytearray(huge, "test")

        # Public annotations must resolve on Python 3.9: no PEP 604 `X | Y` unions anywhere
        # in the package's annotations (checked structurally, independent of host version).
        import ast
        import typing

        pkg_dir = _PY_DIR / "serval"
        offenders: list[str] = []
        for src in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
            annots: list[ast.AST] = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = node.args
                    for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
                        if a is not None and a.annotation is not None:
                            annots.append(a.annotation)
                    if node.returns is not None:
                        annots.append(node.returns)
                elif isinstance(node, ast.AnnAssign):
                    annots.append(node.annotation)
            for ann in annots:
                for sub in ast.walk(ann):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                        offenders.append(f"{src.name}:{getattr(sub, 'lineno', '?')}")
        self.assertEqual(offenders, [])
        for obj in (
            serval.load_library,
            serval.isa_name,
            serval.StreamEncoder.__init__,
            serval.StreamEncoder.reset,
            serval.StreamDecoder.pop_recovered,
            serval.StreamDecoder.pop_recovered_into,
            serval.stream_repair_wire_bytes,
        ):
            typing.get_type_hints(obj)

    def test_fake_lib_routing_gc_finalizer_lock_and_interrupted_close(self) -> None:
        # Distinguishable fake libraries proving library pinning, GC destruction, lock sync,
        # retryable non-OK destroy, KeyboardInterrupt-safe close() and create().
        class FakeLib:
            def __init__(self, tag: str) -> None:
                self.tag = tag
                self.destroy_calls: list[int] = []
                self.ping_calls: list[int] = []
                self.next_status = int(serval.Status.OK)
                self.interrupt_once = False
                self.on_destroy_entered: Optional[threading.Event] = None
                self.in_emit = threading.Event()
                self.release_emit = threading.Event()

            def destroy(self, ptr: ctypes.c_void_p) -> int:
                self.destroy_calls.append(int(ptr.value or 0))
                if self.on_destroy_entered is not None:
                    self.on_destroy_entered.set()
                if self.interrupt_once:
                    self.interrupt_once = False
                    raise KeyboardInterrupt("simulated async interrupt on destroy return")
                return self.next_status

            def ping(self, ptr: ctypes.c_void_p) -> str:
                self.ping_calls.append(int(ptr.value or 0))
                return self.tag

            def slow_emit(self, ptr: ctypes.c_void_p) -> int:
                self.in_emit.set()
                self.release_emit.wait(timeout=10.0)
                return int(ptr.value or 0)

            def check(self, status_code: int, op: str) -> None:
                serval.errors.raise_for_status(status_code, op, f"fake({self.tag})")

        class InstrumentedLock:
            """Real lock that records every acquire attempt (observes genuine contention)."""

            def __init__(self) -> None:
                self._lock = threading.Lock()
                self.attempted = threading.Event()

            def acquire(self, *args: Any, **kwargs: Any) -> bool:
                self.attempted.set()
                return self._lock.acquire(*args, **kwargs)

            def release(self) -> None:
                self._lock.release()

            def __enter__(self) -> "InstrumentedLock":
                self.acquire()
                return self

            def __exit__(self, *exc: Any) -> None:
                self.release()

        class DummyHandle(_ffi.NativeHandle):
            def __init__(self, lib: Optional[FakeLib], ptr_val: int, fail: Optional[str] = None) -> None:
                self._begin_init()
                use_lib: Any = lib if lib is not None else _ffi.get_library()

                def create_fn(out_ptr: ctypes.c_void_p) -> int:
                    if fail == "before_fill":
                        raise KeyboardInterrupt("interrupt before slot fill")
                    out_ptr.value = ptr_val
                    if fail == "after_fill":
                        raise KeyboardInterrupt("interrupt on create return path")
                    return int(serval.Status.OK)

                self._create_handle(use_lib, use_lib.destroy, "DummyHandle", "DummyHandle.__init__", create_fn)

            def ping(self) -> str:
                with self._state.lock:
                    return self._state.lib.ping(self._require_ptr_locked("ping"))

            def slow_emit(self) -> int:
                with self._state.lock:
                    return self._state.lib.slow_emit(self._require_ptr_locked("slow_emit"))

        lib_a = FakeLib("A")
        lib_b = FakeLib("B")

        # 1. Routing: a handle created under default library A keeps using A after the
        #    default switches to B; a NEW handle resolves to B.
        with mock.patch.object(_ffi, "_default_lib", lib_a):
            h_a = DummyHandle(None, 0x1001)
        with mock.patch.object(_ffi, "_default_lib", lib_b):
            self.assertEqual(h_a.ping(), "A")
            h_b = DummyHandle(None, 0x1002)
            self.assertEqual(h_b.ping(), "B")
            del h_a
            gc.collect()
            h_b.close()
        self.assertEqual((lib_a.ping_calls, lib_a.destroy_calls), ([0x1001], [0x1001]))
        self.assertEqual((lib_b.ping_calls, lib_b.destroy_calls), ([0x1002], [0x1002]))

        # 2. Finalization while another thread holds state.lock: the finalizer is observed
        #    genuinely ATTEMPTING the lock, blocks, then destroys exactly once after release.
        lib_lock = FakeLib("LOCK")
        entered = threading.Event()
        lib_lock.on_destroy_entered = entered
        h_lock = DummyHandle(lib_lock, 0x2002)
        state_ref = h_lock._state
        ilock = InstrumentedLock()
        state_ref.lock = ilock  # type: ignore[assignment]
        fin = h_lock._finalizer
        with ilock:
            ilock.attempted.clear()
            t = threading.Thread(target=fin)
            t.start()
            self.assertTrue(ilock.attempted.wait(timeout=10.0), "finalizer never tried the lock")
            self.assertFalse(entered.wait(timeout=0.05))
            self.assertEqual(lib_lock.destroy_calls, [])
        t.join(timeout=10.0)
        self.assertFalse(t.is_alive())
        self.assertTrue(entered.is_set())
        self.assertEqual(lib_lock.destroy_calls, [0x2002])
        self.assertTrue(h_lock.closed)

        # 3. close() racing an in-flight native call: destroy happens only AFTER the call ends.
        lib_race = FakeLib("RACE")
        h_race = DummyHandle(lib_race, 0x2003)
        rlock = InstrumentedLock()
        h_race._state.lock = rlock  # type: ignore[assignment]
        emit_result: list[int] = []
        t_emit = threading.Thread(target=lambda: emit_result.append(h_race.slow_emit()))
        t_emit.start()
        self.assertTrue(lib_race.in_emit.wait(timeout=10.0))
        rlock.attempted.clear()
        t_close = threading.Thread(target=h_race.close)
        t_close.start()
        self.assertTrue(rlock.attempted.wait(timeout=10.0), "close() never tried the lock")
        self.assertEqual(lib_race.destroy_calls, [])  # Still blocked behind the native call.
        lib_race.release_emit.set()
        t_emit.join(timeout=10.0)
        t_close.join(timeout=10.0)
        self.assertFalse(t_emit.is_alive() or t_close.is_alive())
        self.assertEqual(emit_result, [0x2003])
        self.assertEqual(lib_race.destroy_calls, [0x2003])
        with self.assertRaises(serval.ServalClosedError):
            h_race.slow_emit()

        # 4. Retryable non-OK destroy restores ptr and keeps finalizer attached!
        lib_retry = FakeLib("RETRY")
        lib_retry.next_status = int(serval.Status.INVALID_ARGUMENT)
        h_retry = DummyHandle(lib_retry, 0x3003)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            h_retry.close()
        self.assertFalse(h_retry.closed)
        self.assertTrue(h_retry._finalizer.alive)
        lib_retry.next_status = int(serval.Status.OK)
        h_retry.close()
        self.assertTrue(h_retry.closed)
        self.assertFalse(h_retry._finalizer.alive)
        self.assertEqual(lib_retry.destroy_calls, [0x3003, 0x3003])

        # 5. A GC finalizer that receives a known non-freeing error keeps a retry owner.
        lib_gcfail = FakeLib("GCFAIL")
        lib_gcfail.next_status = int(serval.Status.INVALID_ARGUMENT)
        h_gcfail = DummyHandle(lib_gcfail, 0x3004)
        del h_gcfail
        gc.collect()
        self.assertEqual(lib_gcfail.destroy_calls, [0x3004])
        self.assertTrue(any(st.lib is lib_gcfail for st in _ffi._pending_destroy_snapshot()))
        lib_gcfail.next_status = int(serval.Status.OK)
        _ffi._retry_pending_destroys()
        self.assertEqual(lib_gcfail.destroy_calls, [0x3004, 0x3004])
        self.assertFalse(any(st.lib is lib_gcfail for st in _ffi._pending_destroy_snapshot()))

        # 6. Interrupted close() (KeyboardInterrupt) NEVER allows a second destroy on retry or GC!
        lib_int = FakeLib("INT")
        lib_int.interrupt_once = True
        h_int = DummyHandle(lib_int, 0x4004)
        with self.assertRaises(KeyboardInterrupt):
            h_int.close()
        self.assertTrue(h_int.closed)
        h_int.close()  # Idempotent, must NOT call destroy again!
        del h_int
        gc.collect()
        self.assertEqual(lib_int.destroy_calls, [0x4004])

        # 7. Interrupted create(): the out-slot is owned by the armed finalizer BEFORE C runs,
        #    so a handle filled just before the interrupt is still destroyed (NULL-safe otherwise).
        lib_create = FakeLib("CREATE")
        with self.assertRaises(KeyboardInterrupt):
            DummyHandle(lib_create, 0x5005, fail="after_fill")
        gc.collect()
        self.assertEqual(lib_create.destroy_calls, [0x5005])
        with self.assertRaises(KeyboardInterrupt):
            DummyHandle(lib_create, 0x5006, fail="before_fill")
        gc.collect()
        self.assertEqual(lib_create.destroy_calls, [0x5005, 0])

    def test_invalid_args_types_and_adversarial_int_subclass(self) -> None:
        # Adversarial int subclass overriding __lt__, __gt__, and __index__ MUST NOT bypass width checks!
        class EvilInt(int):
            def __lt__(self, other: Any) -> bool:
                return False

            def __gt__(self, other: Any) -> bool:
                return False

            def __index__(self) -> int:
                return 1

        with self.assertRaises(OverflowError):
            serval.StreamEncoder(serval.StreamConfig(window_size=EvilInt(1 << 40), packet_bytes=16))
        with self.assertRaises(ValueError):
            serval.StreamEncoder(serval.StreamConfig(window_size=EvilInt(-5), packet_bytes=16))

        with self.assertRaises(TypeError):
            serval.StreamEncoder(serval.StreamConfig(window_size=True, packet_bytes=16))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            serval.StreamEncoder(serval.StreamConfig(window_size=16, packet_bytes=False))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            serval.StreamEncoder(serval.StreamConfig(window_size=-1, packet_bytes=16))
        with self.assertRaises(OverflowError):
            serval.StreamEncoder(serval.StreamConfig(window_size=1 << 32, packet_bytes=16))
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.StreamEncoder(serval.StreamConfig(window_size=8, packet_bytes=16))
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.StreamEncoder(serval.StreamConfig(window_size=16, packet_bytes=0))
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.StreamEncoder(serval.StreamConfig(window_size=16, packet_bytes=16, num_threads=129))

        with serval.StreamEncoder(serval.StreamConfig(window_size=16, packet_bytes=16)) as senc:
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                senc.emit_repair()
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                senc.emit_repair_batch(2)
            with self.assertRaises(serval.ServalInvalidSizeError):
                senc.add_source_packet(0, bytes(15))
            with self.assertRaises(serval.ServalInvalidSizeError):
                senc.add_source_packet(0, b"")
            with self.assertRaises(ValueError):
                senc.add_source_packet(-1, bytes(16))
            with self.assertRaises(OverflowError):
                senc.add_source_packet(1 << 64, bytes(16))
            senc.add_source_packet(0, bytes(16))
            with self.assertRaises(serval.ServalInvalidSizeError):
                senc.emit_repair_into(bytearray(15))
            with self.assertRaises(serval.ServalInvalidSizeError):
                senc.emit_repair_into(bytearray())

    def test_multithreaded_parallel_handles_and_same_handle_close_race(self) -> None:
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                cfg = serval.StreamConfig(window_size=32, packet_bytes=1024, key_seed=tid + 1)
                pkts = _make_packets(24, 1024, seed=tid)
                with serval.StreamEncoder(cfg) as enc, serval.StreamDecoder(cfg) as dec:
                    for i, p in enumerate(pkts):
                        enc.add_source_packet(i, p)
                        if not (6 <= i < 12):
                            dec.add_source_packet(i, p)
                    batch = enc.emit_repair_batch(6)
                    dec.add_repair_batch([h for h, _ in batch], [r for _, r in batch])
                    recs = {r.seq: r.data for r in dec.drain_recovered()}
                    if recs != {i: pkts[i] for i in range(6, 12)}:
                        raise AssertionError(f"worker {tid}: stream decode mismatch")
                    results.append(tid)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        results: list[int] = []
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(sorted(results), [0, 1, 2, 3])

        for _ in range(8):
            enc = serval.StreamEncoder(serval.StreamConfig(window_size=16, packet_bytes=256))
            for i, p in enumerate(_make_packets(16, 256)):
                enc.add_source_packet(i, p)
            barrier = threading.Barrier(4)
            race_errors: list[BaseException] = []

            def racer(idx: int) -> None:
                try:
                    barrier.wait()
                    if idx == 0:
                        enc.close()
                    else:
                        for _j in range(16):
                            try:
                                enc.emit_repair()
                            except serval.ServalClosedError:
                                break
                except BaseException as exc:  # pragma: no cover
                    race_errors.append(exc)

            rthreads = [threading.Thread(target=racer, args=(i,)) for i in range(4)]
            for t in rthreads:
                t.start()
            for t in rthreads:
                t.join(timeout=60.0)
                self.assertFalse(t.is_alive())
            self.assertEqual(race_errors, [])
            self.assertTrue(enc.closed)

    def test_large_buffer_stress(self) -> None:
        w, s = 256, 8192
        slab = bytearray(os.urandom(w * s))
        mv = memoryview(slab)
        cfg_e = serval.StreamConfig(window_size=w, packet_bytes=s, num_threads=4, key_seed=0x777)
        cfg_d = serval.StreamConfig(window_size=w, packet_bytes=s, num_threads=2, key_seed=0x777)
        try:
            with serval.StreamEncoder(cfg_e) as enc, serval.StreamDecoder(cfg_d) as dec:
                for i in range(w):
                    enc.add_source_packet(i, mv[i * s : (i + 1) * s])
                    if not (64 <= i < 96):
                        dec.add_source_packet(i, mv[i * s : (i + 1) * s])
                wire = enc.repair_wire_bytes
                rep_slab = bytearray(32 * wire)
                hdrs = enc.emit_repair_batch_flat_into(32, rep_slab)
                dec.add_repair_batch_flat(hdrs, rep_slab)
                recs = {r.seq: r.data for r in dec.drain_recovered()}
                self.assertEqual(len(recs), 32)
                for i in range(64, 96):
                    self.assertEqual(recs[i], bytes(mv[i * s : (i + 1) * s]))
        finally:
            mv.release()


class _ReentryDetectingLock:
    """Real lock that RAISES (instead of deadlocking) on same-thread re-acquisition.

    Installed on handles in hook/re-entrancy tests so a regression that calls caller
    code under the handle lock fails fast rather than hanging the test process (and
    its interpreter-shutdown finalizers). Also records acquire attempts.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: Optional[int] = None
        self.attempted = threading.Event()
        self.violations: list[int] = []  # Recorded even if the raise is swallowed (e.g. __del__).

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        me = threading.get_ident()
        if self._owner == me:
            self.violations.append(me)
            raise RuntimeError("same-thread re-acquisition of a handle lock (would deadlock)")
        self.attempted.set()
        ok = self._lock.acquire(blocking, timeout)
        if ok:
            self._owner = me
        return ok

    def release(self) -> None:
        self._owner = None
        self._lock.release()

    def __enter__(self) -> "_ReentryDetectingLock":
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


def _install_detect_lock(handle: Any) -> _ReentryDetectingLock:
    lk = _ReentryDetectingLock()
    handle._state.lock = lk
    return lk


class TestRound3Hardening(unittest.TestCase):



    def test_reset_cfg_subclass_del_and_reentrant_init_and_interrupted_create(self) -> None:
        holder: list[Any] = []

        class DelCfg(_ffi.CStreamConfig):
            def __del__(self) -> None:
                if holder:
                    holder.append(holder[0].packet_bytes)  # Would deadlock under the handle lock.

        class DelConfig(serval.StreamConfig):
            def to_c(self) -> Any:
                base = super().to_c()
                out = DelCfg()
                ctypes.memmove(ctypes.byref(out), ctypes.byref(base), ctypes.sizeof(base))
                return out

        outcome: dict[str, Any] = {}

        def scenario() -> None:
            try:
                enc = serval.StreamEncoder(DelConfig(window_size=16, packet_bytes=16))
                lk_enc = _install_detect_lock(enc)
                outcome["lk"] = lk_enc
                holder.append(enc)
                enc.reset(DelConfig(window_size=16, packet_bytes=16, num_threads=2))
                enc.reset(DelConfig(window_size=32, packet_bytes=8, num_threads=2))
                gc.collect()
                outcome["nt"] = enc.num_threads
                enc.close()
            except BaseException as exc:
                outcome["error"] = exc

        worker = threading.Thread(target=scenario, daemon=True)
        worker.start()
        worker.join(timeout=30.0)
        self.assertFalse(worker.is_alive(), "reset() ran caller __del__ under the handle lock")
        if "error" in outcome:
            raise outcome["error"]
        self.assertEqual(outcome["lk"].violations, [])
        self.assertGreaterEqual(len(holder), 2)
        self.assertTrue(all(v == 16 or v == 8 for v in holder[1:]))
        holder.clear()

        # Re-entrant initialization from a caller hook during the FIRST __init__ is rejected.
        target: list[Any] = []

        class ReentrantConfig(serval.StreamConfig):
            def to_c(self) -> Any:
                target[0].__init__(serval.StreamConfig(window_size=16, packet_bytes=8))
                return super().to_c()

        obj = serval.StreamEncoder.__new__(serval.StreamEncoder)
        target.append(obj)
        with self.assertRaises(TypeError):
            obj.__init__(ReentrantConfig(window_size=16, packet_bytes=16))  # type: ignore[misc]
        self.assertNotIn("_state", obj.__dict__)

        # Interrupted create: the finalizer owns the filled slot, but the wrapper never looks open.
        destroyed: list[int] = []

        class FakeLib:
            def destroy(self, p: ctypes.c_void_p) -> int:
                destroyed.append(int(p.value or 0))
                return 0

            def check(self, st: int, op: str) -> None:
                serval.errors.raise_for_status(st, op, "fake")

        class H(_ffi.NativeHandle):
            def __init__(self) -> None:
                self._begin_init()
                lib = FakeLib()

                def create_fn(out_ptr: ctypes.c_void_p) -> int:
                    out_ptr.value = 0x6061
                    raise KeyboardInterrupt("interrupt after slot fill")

                self._create_handle(lib, lib.destroy, "H", "H.__init__", create_fn)  # type: ignore[arg-type]

        h = H.__new__(H)
        with self.assertRaises(KeyboardInterrupt):
            h.__init__()  # type: ignore[misc]
        self.assertTrue(h.closed)
        with self.assertRaises(serval.ServalClosedError):
            h._ensure_open("probe")
        del h
        gc.collect()
        self.assertEqual(destroyed, [0x6061])

    def test_retry_queue_ownership_shutdown_pass_and_candidate_resolution(self) -> None:
        class FakeLib:
            def __init__(self, mode: str) -> None:
                self.mode = mode
                self.calls: list[int] = []

            def destroy(self, p: ctypes.c_void_p) -> int:
                self.calls.append(int(p.value or 0))
                if self.mode == "fail":
                    return int(serval.Status.INVALID_ARGUMENT)
                if self.mode == "raise":
                    raise RuntimeError("destroy raised during retry")
                return 0

            def check(self, st: int, op: str) -> None:
                serval.errors.raise_for_status(st, op, "fake")

        class H(_ffi.NativeHandle):
            def __init__(self, lib: Any, val: int) -> None:
                self._begin_init()

                def create_fn(out_ptr: ctypes.c_void_p) -> int:
                    out_ptr.value = val
                    return 0

                self._create_handle(lib, lib.destroy, "H", "H.__init__", create_fn)

        _ffi._retry_pending_destroys()
        lib1, lib2 = FakeLib("fail"), FakeLib("fail")
        h1, h2 = H(lib1, 0x7001), H(lib2, 0x7002)
        del h1, h2
        gc.collect()
        pend = _ffi._pending_destroy_snapshot()
        self.assertEqual({st.lib for st in pend} >= {lib1, lib2}, True)
        # An exception while retrying one state never orphans the other.
        head_lib = pend[0].lib
        other_lib = lib2 if head_lib is lib1 else lib1
        head_lib.mode, other_lib.mode = "raise", "ok"
        with self.assertRaises(RuntimeError):
            _ffi._retry_pending_destroys()
        remaining = {st.lib for st in _ffi._pending_destroy_snapshot()}
        self.assertIn(other_lib, remaining)  # Unattempted state stays rooted in the queue.
        lib1.mode = lib2.mode = "ok"
        _ffi._retry_pending_destroys()
        self.assertEqual(lib2.calls[-1], 0x7002)
        self.assertEqual(lib1.calls[-1], 0x7001)
        self.assertNotIn(lib1, {st.lib for st in _ffi._pending_destroy_snapshot()})
        self.assertNotIn(lib2, {st.lib for st in _ffi._pending_destroy_snapshot()})

        # Ordered shutdown pass finalizes live handles, then retries failures.
        lib3 = FakeLib("ok")
        h3 = H(lib3, 0x7003)
        _run_shutdown_pass_for_test()
        self.assertEqual(lib3.calls, [0x7003])
        self.assertTrue(h3.closed)
        h3.close()  # Idempotent after the shutdown pass.
        self.assertEqual(lib3.calls, [0x7003])

        # A candidate symlink loop inside SERVAL_LIB_DIR stays inside ServalLibraryError.
        if hasattr(os, "symlink"):
            with tempfile.TemporaryDirectory() as td:
                loop = Path(td) / _ffi._platform_lib_names()[0]
                try:
                    os.symlink(loop, loop)
                except OSError:
                    self.skipTest("symlinks unavailable")
                env = {k2: v for k2, v in os.environ.items() if k2 not in ("SERVAL_LIB_PATH", "SERVAL_LIB_DIR")}
                env["SERVAL_LIB_DIR"] = td
                with mock.patch.dict(os.environ, env, clear=True):
                    with self.assertRaises(serval.ServalLibraryError):
                        _ffi._discover_and_load(None)

    def test_fifo_interrupts_reset_and_close_never_lose_or_duplicate(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=40)
        pkts = _make_packets(32, 40, seed=97)
        lost = [3, 7, 11, 19]

        def queued() -> tuple[serval.StreamEncoder, serval.StreamDecoder]:
            enc = serval.StreamEncoder(cfg)
            dec = serval.StreamDecoder(cfg)
            for sq, p in enumerate(pkts):
                enc.add_source_packet(sq, p)
                if sq not in lost:
                    dec.add_source_packet(sq, p)
            batch = enc.emit_repair_batch(len(lost))
            dec.add_repair_batch([h for h, _ in batch], [p for _, p in batch])
            return enc, dec

        def ki_after_native(lib: Any) -> Any:
            real = lib.serval_stream_decoder_pop_recovered
            fired = [False]

            def fake(*a: Any) -> int:
                st = real(*a)
                if not fired[0]:
                    fired[0] = True
                    raise KeyboardInterrupt("interrupt on native pop return")
                return int(st)

            return mock.patch.object(lib, "serval_stream_decoder_pop_recovered", side_effect=fake)

        for api in ("pop", "pop_into", "drain"):
            enc, dec = queued()
            with enc, dec:
                lib = dec._state.lib
                with ki_after_native(lib):
                    with self.assertRaises(KeyboardInterrupt):
                        if api == "pop":
                            dec.pop_recovered()
                        elif api == "pop_into":
                            dec.pop_recovered_into(bytearray(40))
                        else:
                            dec.drain_recovered()
                self.assertEqual(dec.recovered_count, len(lost))
                got: list[Any] = []
                out = bytearray(40)
                seq = dec.pop_recovered_into(out)
                got.append((seq, bytes(out)))
                got.extend((r.seq, r.data) for r in dec.drain_recovered())
                self.assertEqual(got, [(i, pkts[i]) for i in lost], f"{api}: loss or duplication")

        # Interrupt during drain AFTER some packets were converted: delivered exactly once.
        enc, dec = queued()
        with enc, dec:
            real_rp = serval.stream.RecoveredPacket
            n = [0]

            def flaky(**kw: Any) -> Any:
                n[0] += 1
                if n[0] == 3:
                    raise KeyboardInterrupt("interrupt mid-drain conversion")
                return real_rp(**kw)

            with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=flaky):
                with self.assertRaises(KeyboardInterrupt):
                    dec.drain_recovered()
            again = dec.drain_recovered()
            self.assertEqual([(r.seq, r.data) for r in again], [(i, pkts[i]) for i in lost])
            self.assertEqual(dec.drain_recovered(), [])

        # reset(): interrupted -> wrapper-held packets invalidated; known rejection -> preserved.
        for outcome in ("interrupt", "reject"):
            enc, dec = queued()
            with enc, dec:
                with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=MemoryError("x")):
                    with self.assertRaises(MemoryError):
                        dec.pop_recovered()
                self.assertEqual(len(dec._held), 1)
                lib = dec._state.lib
                real_reset = lib.serval_stream_decoder_reset
                if outcome == "interrupt":
                    def fake_reset(*a: Any) -> int:
                        real_reset(*a)
                        raise KeyboardInterrupt("interrupt on native reset return")
                    expect_exc: type = KeyboardInterrupt
                else:
                    def fake_reset(*a: Any) -> int:
                        return int(serval.Status.OUT_OF_MEMORY)
                    expect_exc = serval.ServalOutOfMemoryError
                with mock.patch.object(lib, "serval_stream_decoder_reset", side_effect=fake_reset):
                    with self.assertRaises(expect_exc):
                        dec.reset()
                if outcome == "interrupt":
                    self.assertEqual(len(dec._held), 0)
                    self.assertIsNone(dec.pop_recovered())
                else:
                    rec = dec.pop_recovered()
                    self.assertEqual((rec.seq, rec.data) if rec else None, (lost[0], pkts[lost[0]]))

        # close() releases wrapper-held, now-undeliverable payloads.
        enc, dec = queued()
        with enc:
            with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=MemoryError("x")):
                with self.assertRaises(MemoryError):
                    dec.drain_recovered()
            self.assertEqual(len(dec._held), len(lost))
            dec.close()
            self.assertEqual(len(dec._held), 0)
            self.assertIsNone(dec._spare)

    def test_real_encoder_close_race_and_library_routing(self) -> None:
        cfg = serval.StreamConfig(window_size=16, packet_bytes=16)
        pkts = _make_packets(4, 16, seed=99)
        enc = serval.StreamEncoder(cfg)
        for i, p in enumerate(pkts):
            enc.add_source_packet(i, p)
        lk = _install_detect_lock(enc)
        lib = enc._state.lib
        real_emit = lib.serval_stream_encoder_emit_repair
        in_native = threading.Event()
        release = threading.Event()
        destroy_saw_release: list[bool] = []
        real_destroy = enc._state.destroy_fn

        owner_ok: list[bool] = []

        def slow_emit(*a: Any) -> int:
            owner_ok.append(lk._owner == threading.get_ident())  # Emitter holds the handle lock.
            in_native.set()
            release.wait(timeout=10.0)
            return int(real_emit(*a))

        def spy_destroy(p: Any) -> int:
            destroy_saw_release.append(release.is_set())
            return int(real_destroy(p))

        enc._state.destroy_fn = spy_destroy
        results: list[bytes] = []
        t_emit = threading.Thread(target=lambda: results.append(enc.emit_repair()[1]))
        t_close = threading.Thread(target=enc.close)
        with mock.patch.object(lib, "serval_stream_encoder_emit_repair", side_effect=slow_emit):
            try:
                t_emit.start()
                self.assertTrue(in_native.wait(timeout=10.0))
                self.assertEqual(owner_ok, [True])
                lk.attempted.clear()
                t_close.start()
                self.assertTrue(lk.attempted.wait(timeout=10.0), "close() never tried the lock")
                self.assertEqual(destroy_saw_release, [])  # Blocked behind the in-flight native call.
            finally:
                release.set()
                if t_emit.is_alive() or t_emit.ident is not None:
                    t_emit.join(timeout=10.0)
                if t_close.ident is not None:
                    t_close.join(timeout=10.0)
        self.assertFalse(t_emit.is_alive() or t_close.is_alive())
        self.assertEqual(lk.violations, [])
        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0]), 16)
        self.assertEqual(destroy_saw_release, [True])
        self.assertTrue(enc.closed)

        # Production getters on REAL encoders route to the library each handle was created with.
        class FakeServalLib:
            def __init__(self, tag: str, pb: int) -> None:
                self.path = f"fake-{tag}"
                self.pb = pb
                self.destroyed: list[int] = []

            def serval_stream_encoder_create(self, cfg_ref: Any, out_ref: Any) -> int:
                out_ref._obj.value = 0x8000 + self.pb
                return 0

            def serval_stream_encoder_packet_bytes(self, ptr: Any) -> int:
                return self.pb

            def serval_stream_encoder_destroy(self, ptr: Any) -> int:
                self.destroyed.append(int(ptr.value or 0))
                return 0

            def check(self, st: int, op: str) -> None:
                serval.errors.raise_for_status(st, op, "fake")

        lib_a, lib_b = FakeServalLib("A", 111), FakeServalLib("B", 222)
        with mock.patch.object(_ffi, "_default_lib", lib_a):
            enc_a = serval.StreamEncoder(cfg)
        with mock.patch.object(_ffi, "_default_lib", lib_b):
            enc_b = serval.StreamEncoder(cfg)
            self.assertEqual(enc_a.packet_bytes, 111)
            self.assertEqual(enc_b.packet_bytes, 222)
            enc_a.close()
            enc_b.close()
        self.assertEqual(lib_a.destroyed, [0x8000 + 111])
        self.assertEqual(lib_b.destroyed, [0x8000 + 222])



def stat_mode(path: Path) -> int:
    return os.lstat(path).st_mode


class TestRound4Hardening(unittest.TestCase):
    def test_single_owning_slot_and_interrupted_create_close(self) -> None:
        destroyed: list[int] = []

        class FakeLib:
            def destroy(self, p: ctypes.c_void_p) -> int:
                destroyed.append(int(p.value or 0))
                return 0

            def check(self, st: int, op: str) -> None:
                serval.errors.raise_for_status(st, op, "fake")

        class H(_ffi.NativeHandle):
            def __init__(self) -> None:
                self._begin_init()
                lib = FakeLib()

                def create_fn(out_ptr: ctypes.c_void_p) -> int:
                    out_ptr.value = 0x9091
                    raise KeyboardInterrupt("interrupt after slot fill")

                self._create_handle(lib, lib.destroy, "H", "H.__init__", create_fn)  # type: ignore[arg-type]

        h = H.__new__(H)
        with self.assertRaises(KeyboardInterrupt):
            h.__init__()  # type: ignore[misc]
        self.assertTrue(h.closed)
        h.close()  # Claims the single owning slot: destroyed exactly once.
        self.assertEqual(destroyed, [0x9091])
        _run_shutdown_pass_for_test()
        h.close()
        del h
        gc.collect()
        self.assertEqual(destroyed, [0x9091])

        # Atomic init reservation: a pre-claimed token rejects initialization outright.
        obj = serval.StreamEncoder.__new__(serval.StreamEncoder)
        obj.__dict__["_init_reserved"] = object()
        with self.assertRaises(TypeError):
            obj.__init__(serval.StreamConfig(window_size=16, packet_bytes=16))  # type: ignore[misc]



    def test_stream_emit_preflight_and_flat_precedence(self) -> None:
        cfg = serval.StreamConfig(window_size=16, packet_bytes=32)
        with serval.StreamEncoder(cfg) as enc:
            lib = enc._state.lib

            class Unexportable:
                def __buffer__(self, flags: int) -> memoryview:
                    raise AssertionError("out must not be exported for count == 0")

            self.assertEqual(enc.emit_repair_batch_flat_into(0, Unexportable()), [])
            # Destination extent is validated BEFORE the empty-window status (native order).
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.emit_repair_batch_flat_into(1, bytearray())
            # Empty window, ordinary repair_seq: NEED_MORE_PACKETS without any native emit.
            with mock.patch.object(lib, "serval_stream_encoder_emit_repair", side_effect=AssertionError("probe")):
                with self.assertRaises(serval.ServalNeedMorePacketsError):
                    enc.emit_repair()
                with self.assertRaises(serval.ServalNeedMorePacketsError):
                    enc.emit_repair_batch(3)
            # Batch overflowing the 2^64 repair sequence: CAPACITY_EXCEEDED before allocating.
            with mock.patch.object(lib, "serval_stream_encoder_next_repair_seq", return_value=_ffi.UINT64_MAX), \
                    mock.patch("serval.stream.alloc_bytearray", side_effect=AssertionError("allocated")):
                with self.assertRaises(serval.ServalCapacityExceededError):
                    enc.emit_repair_batch(2)
            # Final sequence still available on an empty window: NEED_MORE_PACKETS; once a repair
            # with repair_seq == UINT64_MAX was emitted (exhausted): CAPACITY_EXCEEDED. Neither
            # path allocates nor calls a native emit.
            with mock.patch.object(lib, "serval_stream_encoder_next_repair_seq", return_value=_ffi.UINT64_MAX), \
                    mock.patch.object(lib, "serval_stream_encoder_emit_repair", side_effect=AssertionError("probe")), \
                    mock.patch("serval.stream.alloc_bytearray", side_effect=AssertionError("allocated")):
                with self.assertRaises(serval.ServalNeedMorePacketsError):
                    enc.emit_repair_batch(1)
                enc._seq_exhausted = True
                with self.assertRaises(serval.ServalCapacityExceededError):
                    enc.emit_repair_batch(1)
                with self.assertRaises(serval.ServalCapacityExceededError):
                    enc.emit_repair()
            enc.reset()
            self.assertFalse(enc._seq_exhausted)
            # The exhaustion flag is derived from emitted headers.
            enc.add_source_packet(0, bytes(32))
            hdr = serval.RepairHeader(0, 1, _ffi.UINT64_MAX, 0, 0, 0)
            enc._note_emitted_locked(hdr._to_c())
            self.assertTrue(enc._seq_exhausted)

    def test_stream_reset_marshalling_spare_close_and_isa_guard(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=40)
        pkts = _make_packets(32, 40, seed=131)

        def queued() -> tuple[serval.StreamEncoder, serval.StreamDecoder]:
            enc = serval.StreamEncoder(cfg)
            dec = serval.StreamDecoder(cfg)
            for sq, p in enumerate(pkts):
                enc.add_source_packet(sq, p)
                if sq not in (5, 9):
                    dec.add_source_packet(sq, p)
            batch = enc.emit_repair_batch(2)
            dec.add_repair_batch([h for h, _ in batch], [p for _, p in batch])
            return enc, dec

        enc, dec = queued()
        with enc, dec:
            with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=MemoryError("x")):
                with self.assertRaises(MemoryError):
                    dec.pop_recovered()
            self.assertEqual(len(dec._held), 1)

            class BadConfig(serval.StreamConfig):
                def to_c(self) -> Any:
                    return ctypes.c_uint32(7)

            with self.assertRaises(TypeError):
                dec.reset(BadConfig(window_size=32, packet_bytes=40))
            self.assertEqual(len(dec._held), 1)  # Rejected before any delivery state changed.
            lib = dec._state.lib
            with mock.patch.object(lib, "serval_stream_decoder_reset", side_effect=ctypes.ArgumentError("marshal")):
                with self.assertRaises(ctypes.ArgumentError):
                    dec.reset()
            self.assertEqual(len(dec._held), 1)  # C never entered -> state restored.
            rec = dec.pop_recovered()
            self.assertEqual((rec.seq, rec.data) if rec else None, (5, pkts[5]))

            # A spare sized for a previous config is discarded, never reused.
            dec._spare = [ctypes.c_uint64(0), bytearray(7), ctypes.c_size_t(0), None, None]
            new_rec = dec._new_record(40, "probe")
            self.assertEqual(len(new_rec[1]), 40)
            self.assertIsNone(dec._spare)

        # A committed close interrupted on return still releases wrapper-held payloads.
        enc, dec = queued()
        with enc:
            with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=MemoryError("x")):
                with self.assertRaises(MemoryError):
                    dec.drain_recovered()
            self.assertEqual(len(dec._held), 2)
            real_destroy = dec._state.destroy_fn

            def destroy_then_interrupt(p: Any) -> int:
                real_destroy(p)
                raise KeyboardInterrupt("interrupt on destroy return")

            dec._state.destroy_fn = destroy_then_interrupt
            with self.assertRaises(KeyboardInterrupt):
                dec.close()
            self.assertEqual(len(dec._held), 0)
            self.assertTrue(dec.closed)
            dec.close()  # Idempotent.

        # scoped_isa_override: an interrupt on the setter's successful return is restored.
        serval.clear_forced_isa()
        lib0 = _ffi.get_library()
        real_set = lib0.serval_set_forced_isa

        def set_then_interrupt(v: int) -> int:
            real_set(v)
            raise KeyboardInterrupt("interrupt on setter return")

        with mock.patch.object(lib0, "serval_set_forced_isa", side_effect=set_then_interrupt):
            with self.assertRaises(KeyboardInterrupt):
                with serval.scoped_isa_override(serval.IsaLevel.SCALAR):
                    pass
        self.assertFalse(serval.has_forced_isa())

    def test_numpy_exporters_when_available(self) -> None:
        try:
            import numpy as np  # Optional: never required by the bindings.
        except ImportError:
            self.skipTest("numpy not installed (optional)")
        good = np.zeros(16, dtype=np.uint8)
        _ffi.pin_writable_buffer(good, name="out").release()
        _ffi.pin_writable_buffer(good[2:6], name="out").release()
        struct_arr = np.zeros(1, dtype=[("x", "i4"), ("y", "i8")])
        obj_arr = np.empty(2, dtype=object)
        py_store = (ctypes.py_object * 2)()
        alias = np.frombuffer((ctypes.c_uint8 * ctypes.sizeof(py_store)).from_buffer(py_store), dtype=np.uint8)

        class LyingNd(np.ndarray):  # type: ignore[misc]
            base = bytearray(16)

        for bad in (
            struct_arr,
            memoryview(struct_arr).cast("B"),
            memoryview(struct_arr).cast("B")[0:0],
            alias,
            alias.view(LyingNd),
        ):
            with self.assertRaises(TypeError):
                _ffi.pin_writable_buffer(bad, name="out")
        with self.assertRaises((TypeError, ValueError)):
            _ffi.pin_writable_buffer(memoryview(obj_arr).cast("B"), name="out")



class TestRound5Hardening(unittest.TestCase):
    def test_config_copy_rejects_spoofed_class_and_validates_extent(self) -> None:
        class TinyStream(ctypes.Structure):
            _fields_ = [("a", ctypes.c_uint8)]

            @property  # type: ignore[misc]
            def __class__(self) -> Any:
                return _ffi.CStreamConfig

        tiny = TinyStream()
        self.assertIsInstance(tiny, _ffi.CStreamConfig)  # isinstance() IS fooled ...

        class SpoofStream(serval.StreamConfig):
            def to_c(self) -> Any:
                return tiny

        with self.assertRaises(TypeError):  # ... but type()-based ancestry is not.
            serval.StreamEncoder(SpoofStream(window_size=16, packet_bytes=16))

    def test_raw_memory_views_foreign_ctypes_spoofed_views_and_cycles(self) -> None:
        backing = (ctypes.c_uint8 * 32)()
        # Ownerless raw-memory memoryview (obj is None).
        from_mem = ctypes.pythonapi["PyMemoryView_FromMemory"]
        from_mem.restype = ctypes.py_object
        from_mem.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
        raw_view = from_mem(ctypes.addressof(backing), 32, 0x200)  # PyBUF_WRITE
        self.assertIsNone(raw_view.obj)
        for view in (raw_view, raw_view[:0], raw_view[4:8]):
            with self.assertRaisesRegex(TypeError, "ownerless"):
                _ffi.pin_writable_buffer(view, name="out")
        raw_view.release()
        # ctypes over foreign memory (from_address): no base, no from_buffer source, no allocation.
        foreign = (ctypes.c_uint8 * 32).from_address(ctypes.addressof(backing))
        with self.assertRaisesRegex(TypeError, "foreign memory"):
            _ffi.pin_writable_buffer(foreign, name="out")
        # ... while owning, from_buffer and sub-object ctypes arrays stay accepted.
        _ffi.pin_writable_buffer(backing, name="out").release()
        _ffi.pin_writable_buffer((ctypes.c_uint8 * 8).from_buffer(bytearray(8)), name="out").release()

        # An object spoofing __class__ = memoryview inside the chain is classified by type().
        class SpoofStruct(ctypes.Structure):
            _fields_ = [("p", ctypes.c_void_p), ("q", ctypes.c_void_p)]

            @property  # type: ignore[misc]
            def __class__(self) -> Any:
                return memoryview

        spoof = SpoofStruct()
        cast_spoof = memoryview(spoof).cast("B")
        with self.assertRaises(TypeError):
            _ffi.pin_writable_buffer(cast_spoof, name="out")
        cast_spoof.release()

        # Cyclic ctypes element-type chains raise instead of hanging.
        base_t = ctypes.c_uint8 * 2

        class SelfTyped(base_t):  # type: ignore[valid-type, misc]
            pass

        try:
            SelfTyped._type_ = SelfTyped  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            pass
        else:
            with self.assertRaises(TypeError):
                _ffi._is_byte_safe_ctypes_type(SelfTyped)

        # A Python exporter whose .base is a view of ITSELF is a cycle, not provenance.
        if sys.version_info >= (3, 12):
            store = bytearray(16)

            class SelfBased:
                def __init__(self) -> None:
                    self.base: Any = None

                def __buffer__(self, flags: int) -> memoryview:
                    return memoryview(store)

                def __release_buffer__(self, view: memoryview) -> None:
                    view.release()

            selfish = SelfBased()
            selfish.base = memoryview(selfish)
            with self.assertRaisesRegex(TypeError, "cyclic"):
                _ffi.pin_writable_buffer(selfish, name="out")
            selfish.base.release()
            store.append(0)  # Every export released.

    def test_uninitialized_wrapper_retry_continuation_and_flat_zero_stride(self) -> None:
        bare = serval.StreamEncoder.__new__(serval.StreamEncoder)
        self.assertTrue(bare.closed)
        bare.close()  # No AttributeError: nothing to release.
        with self.assertRaises(serval.ServalClosedError):
            bare.emit_repair()

        class FakeLib:
            def __init__(self, mode: str) -> None:
                self.mode = mode
                self.calls: list[int] = []

            def destroy(self, p: ctypes.c_void_p) -> int:
                self.calls.append(int(p.value or 0))
                if self.mode == "fail":
                    return int(serval.Status.INVALID_ARGUMENT)
                if self.mode == "raise":
                    raise RuntimeError("destroy raised")
                return 0

            def check(self, st: int, op: str) -> None:
                serval.errors.raise_for_status(st, op, "fake")

        class H(_ffi.NativeHandle):
            def __init__(self, lib: Any, val: int) -> None:
                self._begin_init()

                def create_fn(out_ptr: ctypes.c_void_p) -> int:
                    out_ptr.value = val
                    return 0

                self._create_handle(lib, lib.destroy, "H", "H.__init__", create_fn)

        _ffi._retry_pending_destroys()
        la, lb = FakeLib("fail"), FakeLib("fail")
        ha, hb = H(la, 0xA1), H(lb, 0xB1)
        del ha, hb
        gc.collect()
        pend = _ffi._pending_destroy_snapshot()
        head, tail = pend[0].lib, pend[1].lib
        head.mode, tail.mode = "raise", "ok"
        _ffi._retry_pending_destroys(continue_on_error=True)  # Shutdown mode: keep going.
        self.assertEqual(tail.calls[-1], {la: 0xA1, lb: 0xB1}[tail])
        self.assertNotIn(tail, {st.lib for st in _ffi._pending_destroy_snapshot()})
        head.mode = "ok"
        _ffi._retry_pending_destroys()
        self.assertEqual(_ffi._pending_destroy_snapshot(), [])

        # Registration is refused while the exit pass runs (cannot miss the pass).
        with _ffi._live_lock:
            _ffi._shutting_down = True
        try:
            with self.assertRaises(serval.ServalLibraryError):
                H(FakeLib("ok"), 0xC1)
        finally:
            with _ffi._live_lock:
                _ffi._shutting_down = False

        # Zero-count flat emit succeeds before inspecting row_stride or out.
        with serval.StreamEncoder(serval.StreamConfig(window_size=16, packet_bytes=16)) as enc:
            self.assertEqual(enc.emit_repair_batch_flat_into(0, None, row_stride=-1), [])


class TestRound6Hardening(unittest.TestCase):
    def test_foreign_ctypes_needs_covering_retained_source(self) -> None:
        backing = (ctypes.c_uint8 * 32)()
        foreign = (ctypes.c_uint8 * 16).from_address(ctypes.addressof(backing) + 8)
        unrelated = memoryview(bytearray(64))
        real_desc = _ffi._CDATA_OBJECTS

        class FakeObjectsDescriptor:
            """Injects a mutable ``_objects`` dict holding an UNRELATED source view."""

            def __get__(self, inst: Any, owner: Any) -> Any:
                if inst is foreign:
                    return {"x": unrelated}
                return real_desc.__get__(inst, owner)

        with mock.patch.object(_ffi, "_CDATA_OBJECTS", FakeObjectsDescriptor()):
            with self.assertRaisesRegex(TypeError, "foreign memory"):
                _ffi.pin_writable_buffer(foreign, name="out")
        unrelated.release()

        # A genuine from_buffer source that covers the object's range is accepted, and an
        # independent export of it is retained for the pin's lifetime.
        src = bytearray(32)
        alias = (ctypes.c_uint8 * 16).from_buffer(src, 8)
        pin = _ffi.pin_writable_buffer(alias, name="out")
        retained = list(pin._retain or [])
        self.assertTrue(retained)
        self.assertTrue(all(not r.readonly for r in retained))
        pin.release()
        self.assertIsNone(pin._retain)
        del alias
        src.append(0)  # All exports (incl. the retained one) released.

        # An exception from addressof() on the probe never leaves the source locked.
        src2 = bytearray(32)
        alias2 = (ctypes.c_uint8 * 16).from_buffer(src2, 8)
        real_addressof = ctypes.addressof
        calls = [0]

        def flaky_addressof(o: Any) -> int:
            if type(o) is ctypes.c_char:
                calls[0] += 1
                raise PermissionError("audit hook denied addressof")
            return real_addressof(o)

        with mock.patch.object(_ffi.ctypes, "addressof", side_effect=flaky_addressof):
            with self.assertRaises(PermissionError) as ctx_perm:
                _ffi.pin_writable_buffer(alias2, name="out")
        del ctx_perm  # Drop the saved traceback (which references the probe frame).
        self.assertGreaterEqual(calls[0], 1)
        del alias2
        gc.collect()
        src2.append(0)  # Probe export released despite the failure.

    def test_shutdown_snapshot_continues_past_base_exceptions(self) -> None:
        class FakeLib:
            def __init__(self, mode: str) -> None:
                self.mode = mode
                self.calls: list[int] = []

            def destroy(self, p_: ctypes.c_void_p) -> int:
                self.calls.append(int(p_.value or 0))
                if self.mode == "fail":
                    return int(serval.Status.INVALID_ARGUMENT)
                if self.mode == "interrupt":
                    raise KeyboardInterrupt("interrupt during shutdown destroy")
                return 0

            def check(self, st: int, op: str) -> None:
                serval.errors.raise_for_status(st, op, "fake")

        class H(_ffi.NativeHandle):
            def __init__(self, lib: Any, val: int) -> None:
                self._begin_init()

                def create_fn(out_ptr: ctypes.c_void_p) -> int:
                    out_ptr.value = val
                    return 0

                self._create_handle(lib, lib.destroy, "H", "H.__init__", create_fn)

        _ffi._retry_pending_destroys()
        la, lb = FakeLib("fail"), FakeLib("fail")
        ha, hb = H(la, 0xD1), H(lb, 0xD2)
        del ha, hb
        gc.collect()
        pend = _ffi._pending_destroy_snapshot()
        self.assertEqual(len(pend), 2)
        head, tail = pend[0].lib, pend[1].lib
        head.mode, tail.mode = "interrupt", "ok"
        _run_shutdown_pass_for_test()  # No exception escapes; the tail is still destroyed.
        self.assertEqual(len(tail.calls), 2)
        self.assertNotIn(tail, {st.lib for st in _ffi._pending_destroy_snapshot()})
        _ffi._retry_pending_destroys()

    def test_unwrap_root_uses_exact_memoryview_type(self) -> None:
        class SpoofView:
            @property  # type: ignore[misc]
            def __class__(self) -> Any:
                return memoryview

            @property
            def obj(self) -> Any:
                return self  # Would loop forever under an isinstance()-based guard.

        class Holder:
            def __init__(self) -> None:
                self.obj = SpoofView()

        spoof_root = _ffi._unwrap_memoryview_root(Holder())  # type: ignore[arg-type]
        self.assertIs(type(spoof_root), SpoofView)


class TestWaveB3CBufferReuse(unittest.TestCase):
    """Wave B-3C: reusable ctypes scratch arrays, native-only row validation, direct pop."""

    @staticmethod
    def _exc_type(fn: Any) -> Optional[type]:
        try:
            fn()
        except serval.ServalError as exc:
            return type(exc)
        return None

    def test_check_uint_tuple_fast_and_slow_paths_match_scalar_checks(self) -> None:
        import enum

        class Color(enum.IntEnum):
            RED = 7

        self.assertEqual(_ffi.check_uint32_tuple([], "ids"), ())
        self.assertEqual(_ffi.check_uint32_tuple(iter([0, 1, 0xFFFFFFFF]), "ids"), (0, 1, 0xFFFFFFFF))
        got = _ffi.check_uint32_tuple([1, Color.RED], "ids")
        self.assertEqual(got, (1, 7))
        self.assertIs(type(got[1]), int)  # int subclasses normalized to plain int
        for bad, exc in (
            ([1, True], TypeError),
            ([1, 2.0], TypeError),
            ([1, "x", -1], TypeError),  # first offending item wins
            ([1, -1, "x"], ValueError),
            ([0, 1 << 32], OverflowError),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(exc):
                    _ffi.check_uint32_tuple(bad, "ids")
                with self.assertRaises(exc):
                    for x in bad:
                        _ffi.check_uint32(x, "ids")
        with self.assertRaises(OverflowError):
            _ffi.check_size_tuple([0, _ffi.SIZE_MAX + 1], "lens")
        self.assertEqual(_ffi.check_size_tuple([_ffi.SIZE_MAX], "lens"), (_ffi.SIZE_MAX,))

    def test_scratch_arrays_reused_grown_and_dropped_on_close(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=33)
        pkts = _make_packets(8, 33, seed=0xB3C1)
        wire = serval.stream_repair_wire_bytes(33, serval.StreamParityField.GF16)
        with serval.StreamEncoder(cfg) as enc:
            for i, p in enumerate(pkts):
                enc.add_source_packet(i, p)
            state = enc._state
            outs = [bytearray(wire) for _ in range(3)]
            hdrs = enc.emit_repair_batch_into(outs)
            self.assertEqual(len(hdrs), 3)
            first = state.scratch["out_addrs"][0]
            self.assertGreaterEqual(len(first), 3)
            enc.emit_repair_batch_into(outs)
            self.assertIs(state.scratch["out_addrs"][0], first)  # reused, no new array
            many = [bytearray(wire) for _ in range(200)]
            hdrs_many = enc.emit_repair_batch_into(many)
            self.assertEqual(len(hdrs_many), 200)
            grown = state.scratch["out_addrs"][0]
            self.assertIsNot(grown, first)
            self.assertGreaterEqual(len(grown), 200)
            # Huge one-off counts are never retained on the handle.
            with mock.patch.object(_ffi, "_SCRATCH_MAX_CACHED_ITEMS", 4):
                big = [bytearray(wire) for _ in range(300)]
                enc.emit_repair_batch_into(big)
                self.assertIs(state.scratch["out_addrs"][0], grown)
            enc.close()
            self.assertIsNone(state.scratch)

    def test_scratch_address_tables_hold_no_buffer_references(self) -> None:
        cfg = serval.StreamConfig(window_size=16, packet_bytes=32)
        pkts = _make_packets(4, 32, seed=0xB3C2)
        with serval.StreamEncoder(cfg) as enc:
            for i, p in enumerate(pkts):
                enc.add_source_packet(i, p)
            outs = [array.array("B", bytes(32)) for _ in range(5)]
            refs = [weakref_ref(o) for o in outs]
            enc.emit_repair_batch_into(outs)
            del outs
            gc.collect()
            self.assertTrue(all(r() is None for r in refs), "scratch retained caller buffers")
            # Exports are released: a bytearray output can be resized right after the call.
            ba = bytearray(32)
            enc.emit_repair_batch_into([ba])
            ba.extend(b"x")




    def test_pop_recovered_into_direct_zero_copy_and_held_first(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=40)
        pkts = _make_packets(32, 40, seed=0xB3C6)
        lost = [2, 9, 17, 25]
        enc = serval.StreamEncoder(cfg)
        dec = serval.StreamDecoder(cfg)
        with enc, dec:
            for sq, p in enumerate(pkts):
                enc.add_source_packet(sq, p)
                if sq not in lost:
                    dec.add_source_packet(sq, p)
            batch = enc.emit_repair_batch(len(lost))
            dec.add_repair_batch([h for h, _ in batch], [p for _, p in batch])
            lib = dec._state.lib
            real = lib.serval_stream_decoder_pop_recovered
            seen_dst: list[int] = []

            def spy(h: Any, seq_ref: Any, dst: Any, cap: int, wr_ref: Any) -> int:
                seen_dst.append(ctypes.cast(dst, ctypes.c_void_p).value or 0)
                return int(real(h, seq_ref, dst, cap, wr_ref))

            # A failed pop_recovered() leaves lost[0] held by the wrapper.
            with mock.patch.object(serval.stream, "RecoveredPacket", side_effect=MemoryError("oom")):
                with self.assertRaises(MemoryError):
                    dec.pop_recovered()
            out = bytearray(48)
            out_c = (ctypes.c_uint8 * len(out)).from_buffer(out)
            out_addr = ctypes.addressof(out_c)
            del out_c
            with mock.patch.object(lib, "serval_stream_decoder_pop_recovered", side_effect=spy):
                self.assertEqual(dec.pop_recovered_into(out), lost[0])  # held: copied, no native pop
                self.assertEqual(bytes(out[:40]), pkts[lost[0]])
                self.assertEqual(seen_dst, [])
                for sq in lost[1:]:
                    self.assertEqual(dec.pop_recovered_into(out), sq)
                    self.assertEqual(bytes(out[:40]), pkts[sq])
                    self.assertEqual(seen_dst[-1], out_addr)  # popped straight into `out`
                self.assertIsNone(dec.pop_recovered_into(out))
            self.assertEqual(dec.recovered_count, 0)

    def test_pop_recovered_into_direct_interrupt_requeues_without_loss(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=40)
        pkts = _make_packets(32, 40, seed=0xB3C7)
        lost = [4, 5, 21]
        enc = serval.StreamEncoder(cfg)
        dec = serval.StreamDecoder(cfg)
        with enc, dec:
            for sq, p in enumerate(pkts):
                enc.add_source_packet(sq, p)
                if sq not in lost:
                    dec.add_source_packet(sq, p)
            batch = enc.emit_repair_batch(len(lost))
            dec.add_repair_batch([h for h, _ in batch], [p for _, p in batch])
            for exc_type in (KeyboardInterrupt, MemoryError):
                with self.subTest(exc=exc_type.__name__):
                    lib = dec._state.lib
                    real = lib.serval_stream_decoder_pop_recovered

                    def fake(*a: Any) -> int:
                        real(*a)
                        raise exc_type("interrupted on native return")

                    out = bytearray(40)
                    with mock.patch.object(lib, "serval_stream_decoder_pop_recovered", side_effect=fake):
                        with self.assertRaises(exc_type):
                            dec.pop_recovered_into(out)
                    out[:] = bytes(40)  # caller scribbles over its buffer: requeue already copied it
                    seq = dec.pop_recovered_into(out)
                    expect = lost.pop(0)
                    self.assertEqual((seq, bytes(out)), (expect, pkts[expect]))
            rest = [(r.seq, r.data) for r in dec.drain_recovered()]
            self.assertEqual(rest, [(i, pkts[i]) for i in lost])

    def test_check_uint_tuple_lazy_iterables_and_identity_type_checks(self) -> None:
        import itertools

        def gen_bad_then_raise() -> Any:
            yield -1
            raise RuntimeError("must not be pulled")

        with self.assertRaises(ValueError):
            _ffi.check_uint32_tuple(gen_bad_then_raise(), "ids")
        # An unbounded iterator after a bad item is not exhausted first.
        with self.assertRaises(ValueError):
            _ffi.check_uint32_tuple(itertools.chain([3, -1], itertools.count()), "ids")
        with self.assertRaises(TypeError):
            _ffi.check_uint32_tuple(itertools.chain(["x"], itertools.count()), "ids")

        class UnhashableMeta(type):
            def __hash__(cls) -> int:
                raise TypeError("unhashable metaclass")

        class SpoofMeta(type):
            def __hash__(cls) -> int:
                return hash(int)

            def __eq__(cls, other: Any) -> bool:
                return True

        class EvilA(int, metaclass=UnhashableMeta):
            pass

        class EvilB(int, metaclass=SpoofMeta):
            def __lt__(self, other: Any) -> bool:
                raise AssertionError("adversarial comparison must never run")

            __gt__ = __le__ = __ge__ = __lt__

        for vals in ([1, EvilA(5)], (EvilB(5), 1), [EvilB(0xFFFFFFFF)]):
            with self.subTest(vals=vals):
                got = _ffi.check_uint32_tuple(vals, "ids")
                self.assertEqual(got, tuple(int.__index__(v) for v in vals))
                self.assertTrue(all(type(x) is int for x in got))
        with self.assertRaises(OverflowError):
            _ffi.check_uint32_tuple([EvilB(1 << 32)], "ids")

    def test_pop_recovered_into_direct_requeue_is_allocation_free_with_large_seq(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=40)
        base = (1 << 62) + 12345  # Large seq: boxing it allocates a new Python int.
        pkts = _make_packets(32, 40, seed=0xB3C9)
        lost = [base + 3, base + 4, base + 20]
        enc = serval.StreamEncoder(cfg)
        dec = serval.StreamDecoder(cfg)
        with enc, dec:
            for i, p in enumerate(pkts):
                enc.add_source_packet(base + i, p)
                if base + i not in lost:
                    dec.add_source_packet(base + i, p)
            batch = enc.emit_repair_batch(len(lost))
            dec.add_repair_batch([h for h, _ in batch], [p for _, p in batch])
            out = bytearray(40)
            self.assertEqual(dec.pop_recovered_into(out), lost[0])  # primes the spare record
            self.assertEqual(bytes(out), pkts[3])
            spare = dec._spare
            self.assertIsNotNone(spare)
            lib = dec._state.lib
            real = lib.serval_stream_decoder_pop_recovered

            def fake(*a: Any) -> int:
                real(*a)
                raise MemoryError("boxing seq failed")

            with mock.patch.object(lib, "serval_stream_decoder_pop_recovered", side_effect=fake), \
                    mock.patch.object(serval.StreamDecoder, "_new_record", side_effect=AssertionError("alloc")), \
                    mock.patch("serval.stream.alloc_bytearray", side_effect=AssertionError("alloc")):
                with self.assertRaises(MemoryError):
                    dec.pop_recovered_into(out)
            self.assertIs(dec._held[0], spare)  # the pre-reserved record now owns the packet
            self.assertIsNone(dec._spare)
            out[:] = bytes(40)
            self.assertEqual(dec.pop_recovered_into(out), lost[1])
            self.assertEqual(bytes(out), pkts[4])
            self.assertEqual(dec.pop_recovered_into(out), lost[2])
            self.assertEqual(bytes(out), pkts[20])
            self.assertIsNone(dec.pop_recovered_into(out))

    def test_uncached_address_tables_stay_alive_through_native_calls(self) -> None:
        # With the cache cap lowered, every address table is a one-off owned only by the
        # caller's (array, pointer) entry: decoded bytes prove C read live tables.
        cfg = serval.StreamConfig(window_size=32, packet_bytes=40)
        pkts = _make_packets(24, 40, seed=0xB3CA)
        lost = [1, 5, 9, 13, 17, 21]
        deleted: list[int] = []
        real_alloc = _ffi.alloc_ctypes_array

        def tracking_alloc(elem: Any, count: int, op: str, values: Any = None) -> Any:
            base = real_alloc(elem, count, op, values)
            tracked = type("Tracked", (type(base),), {"__del__": lambda self: deleted.append(1)})
            arr = tracked()
            ctypes.memmove(arr, base, ctypes.sizeof(base))
            return arr

        def live_tables_spy(real_fn: Any) -> Any:
            def spy(*a: Any) -> int:
                self.assertEqual(deleted, [], "an address table was freed before the native call")
                return int(real_fn(*a))
            return spy

        with mock.patch.object(_ffi, "_SCRATCH_MAX_CACHED_ITEMS", 2), \
                mock.patch.object(_ffi, "_SCRATCH_MIN_ITEMS", 1), \
                mock.patch.object(_ffi, "alloc_ctypes_array", side_effect=tracking_alloc):
            with serval.StreamEncoder(cfg) as enc, serval.StreamDecoder(cfg) as dec:
                for i, p in enumerate(pkts):
                    enc.add_source_packet(i, p)
                    if i not in lost:
                        dec.add_source_packet(i, p)
                outs = [bytearray(40) for _ in range(6)]
                deleted.clear()
                hdrs = enc.emit_repair_batch_into(outs)
                dlib = dec._state.lib
                with mock.patch.object(
                    dlib, "serval_stream_decoder_add_repair_batch",
                    side_effect=live_tables_spy(dlib.serval_stream_decoder_add_repair_batch),
                ):
                    deleted.clear()
                    dec.add_repair_batch(hdrs, outs)
                recs = {r.seq: r.data for r in dec.drain_recovered()}
                self.assertEqual(recs, {i: pkts[i] for i in lost})
                self.assertFalse(
                    any(len(v[0]) > 2 for v in (dec._state.scratch or {}).values()),
                    "oversized tables must not be cached",
                )

    def test_direct_pop_recovery_uses_no_ctypes_calls(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=40)
        pkts = _make_packets(32, 40, seed=0xB3CB)
        lost = [6, 7]
        enc = serval.StreamEncoder(cfg)
        dec = serval.StreamDecoder(cfg)
        with enc, dec:
            for i, p in enumerate(pkts):
                enc.add_source_packet(i, p)
                if i not in lost:
                    dec.add_source_packet(i, p)
            batch = enc.emit_repair_batch(len(lost))
            dec.add_repair_batch([h for h, _ in batch], [p for _, p in batch])
            lib = dec._state.lib
            real = lib.serval_stream_decoder_pop_recovered

            def fake(*a: Any) -> int:
                real(*a)
                raise MemoryError("sustained")

            out = memoryview(bytearray(64)).cast("B", shape=[8, 8])  # 2-D writable output
            with mock.patch.object(lib, "serval_stream_decoder_pop_recovered", side_effect=fake), \
                    mock.patch.object(serval.stream.ctypes, "memmove", side_effect=AssertionError("ctypes")):
                with self.assertRaises(MemoryError):
                    dec.pop_recovered_into(out)
            flat = bytearray(64)
            self.assertEqual(dec.pop_recovered_into(flat), 6)
            self.assertEqual(bytes(flat[:40]), pkts[6])
            self.assertEqual(dec.pop_recovered_into(flat), 7)
            self.assertEqual(bytes(flat[:40]), pkts[7])
            out.release()

    def test_byte_view_normalizes_to_unit_stride_and_releases_temporaries(self) -> None:
        backing = bytearray(2)
        strided = memoryview(backing)[::2]  # 1 element, stride 2: still C-contiguous
        self.assertTrue(strided.c_contiguous)
        self.assertEqual(strided.strides, (2,))
        with _ffi.BufferPinSet() as pins:
            pin = pins.add_writable(strided, name="out")
            v = pin.byte_view(1)
            self.assertEqual((v.ndim, v.format, v.strides, v.nbytes), (1, "B", (1,), 1))
            v[0] = 0x5A
            v.release()
        self.assertEqual(backing[0], 0x5A)
        strided.release()
        backing.extend(b"x")  # every temporary export is gone
        grid = bytearray(64)
        g2 = memoryview(grid).cast("B", shape=[8, 8])
        with _ffi.BufferPinSet() as pins:
            pin = pins.add_writable(g2, name="out")
            v = pin.byte_view(40)
            self.assertEqual((v.ndim, v.strides, v.nbytes), (1, (1,), 40))
            v.release()
        g2.release()
        grid.extend(b"x")
        # Direct-pop recovery into a 1-byte strided output (packet_bytes == 1).
        try:
            cfg = serval.StreamConfig(window_size=32, packet_bytes=1)
            enc = serval.StreamEncoder(cfg)
        except serval.ServalError:
            return  # packet_bytes == 1 unsupported by this build
        dec = serval.StreamDecoder(cfg)
        pkts = [bytes([i * 7 + 1]) for i in range(32)]
        with enc, dec:
            for i, p in enumerate(pkts):
                enc.add_source_packet(i, p)
                if i != 5:
                    dec.add_source_packet(i, p)
            hdr, rep = enc.emit_repair()
            dec.add_repair_packet(hdr, rep)
            lib = dec._state.lib
            real = lib.serval_stream_decoder_pop_recovered

            def fake(*a: Any) -> int:
                real(*a)
                raise MemoryError("sustained")

            out_backing = bytearray(2)
            out = memoryview(out_backing)[::2]
            with mock.patch.object(lib, "serval_stream_decoder_pop_recovered", side_effect=fake):
                with self.assertRaises(MemoryError):
                    dec.pop_recovered_into(out)
            out.release()
            got = bytearray(1)
            self.assertEqual(dec.pop_recovered_into(got), 5)
            self.assertEqual(bytes(got), pkts[5])

    def test_forced_isa_docstrings_carry_quiescence_warning(self) -> None:
        for fn in (serval.set_forced_isa, serval.clear_forced_isa):
            doc = fn.__doc__ or ""
            self.assertIn("NOT THREAD-SAFE", doc)
            self.assertIn("quiescence", doc)


class TestWaveC4FullAbiCoverage(unittest.TestCase):
    """Pure-streaming C ABI v1 bindings, concurrency, framing, and lifecycle hardening."""

    def test_all_streaming_c_abi_symbols_bound_with_explicit_signatures(self) -> None:
        import re

        lib = _ffi.get_library()
        declared = {name for name in dir(lib) if name.startswith("serval_")}
        bound = {
            name: getattr(lib, name)
            for name in declared
            if callable(getattr(lib, name))
        }
        # Exact 82 v1 pure-streaming symbols (15 common + 67 Mode 2 streaming; serval_v2_* are separate C99 v2 exports).
        self.assertEqual(len(bound), 82)
        for name, fn in bound.items():
            self.assertIsNotNone(fn.argtypes, f"{name} missing explicit argtypes")
            self.assertTrue(
                fn.restype is None or isinstance(fn.restype, type),
                f"{name} missing explicit restype",
            )
        hdr = _PY_DIR.parent.parent / "include" / "serval" / "serval_c.h"
        if hdr.is_file():
            text = hdr.read_text(encoding="utf-8")
            exported = set(
                re.findall(r"SERVAL_C_API\s+.+?SERVAL_CALL\s+(serval_[a-z0-9_]+)\s*\(", text)
            )
            v2_or_compat = {
                s
                for s in exported
                if s.startswith("serval_stream_v2_")
                or s in ("serval_wire_profile_name", "serval_tier_name")
            }
            v1_exported = exported - v2_or_compat
            self.assertEqual(len(exported), 101)
            self.assertEqual(len(v1_exported), 82)
            self.assertEqual(v1_exported - declared, set())
            for sym in v1_exported:
                if hasattr(lib._cdll, sym):
                    self.assertIn(sym, bound, f"exported symbol {sym} not bound on ServalLib")
        # Exact signature check on the 2 optional verify_wire_consistency exports when present.
        set_v = lib.serval_stream_decoder_set_verify_wire_consistency
        get_v = lib.serval_stream_decoder_get_verify_wire_consistency
        self.assertEqual(set_v is None, get_v is None, "verify_wire_consistency pair must be atomic")
        if set_v is not None:
            self.assertEqual(list(set_v.argtypes), [ctypes.c_void_p, ctypes.c_uint8])
            self.assertIs(set_v.restype, ctypes.c_int32)
        if get_v is not None:
            self.assertEqual(list(get_v.argtypes), [ctypes.c_void_p])
            self.assertIs(get_v.restype, ctypes.c_int)

        # Verify all 4 streaming C ABI struct sizes AND key field offsets match include/serval/serval_c.h.
        sz_t = ctypes.sizeof(ctypes.c_size_t)
        self.assertEqual(ctypes.sizeof(_ffi.CStreamConfig), sz_t + 32)
        self.assertEqual(_ffi.CStreamConfig.window_size.offset, sz_t)
        self.assertEqual(_ffi.CStreamConfig.num_threads.offset, sz_t + 28)
        self.assertEqual(ctypes.sizeof(_ffi.CStreamRepairHeader), 32)
        self.assertEqual(_ffi.CStreamRepairHeader.repair_coord.offset, 24)
        self.assertEqual(_ffi.CStreamRepairHeader.reserved.offset, 30)
        self.assertEqual(ctypes.sizeof(_ffi.CStreamCompactFrame), 48)
        self.assertEqual(_ffi.CStreamCompactFrame.source_seq.offset, 8)
        self.assertEqual(_ffi.CStreamCompactFrame.repair.offset, 16)
        self.assertEqual(ctypes.sizeof(_ffi.CStreamDecoderStats), 72)
        self.assertEqual(_ffi.CStreamDecoderStats.singular_holds.offset, 64)

        expected_sigs = {
            "serval_abi_version": ([], ctypes.c_uint32),
            "serval_thread_pool_create": ([ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
            "serval_thread_pool_destroy": ([ctypes.c_void_p], ctypes.c_int32),
            "serval_thread_pool_num_threads": ([ctypes.c_void_p], ctypes.c_uint32),
            "serval_stream_decoder_copy_source_packet": (
                [
                    ctypes.c_void_p,
                    ctypes.c_uint64,
                    _ffi.U8_PTR,
                    ctypes.c_size_t,
                    _ffi.SIZE_PTR,
                ],
                ctypes.c_int32,
            ),
        }
        for sym, (exp_args, exp_res) in expected_sigs.items():
            fn = getattr(lib, sym)
            self.assertEqual(list(fn.argtypes), exp_args, f"{sym} argtypes mismatch")
            self.assertIs(fn.restype, exp_res, f"{sym} restype mismatch")

        for group_name, group_syms in _ffi._ATOMIC_EXTENSION_GROUPS:
            present_n = sum(1 for s in group_syms if getattr(lib, s) is not None)
            self.assertIn(
                present_n,
                (0, len(group_syms)),
                f"extension group {group_name} partially bound ({present_n}/{len(group_syms)})",
            )

    def test_thread_pool_lifecycle_attachment_and_outlives_pool_close(self) -> None:
        # Invalid counts and non-copyability.
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.ThreadPool(serval.SERVAL_MAX_THREADS + 1)
        with self.assertRaises(ValueError):
            serval.ThreadPool(-1)
        with self.assertRaises(TypeError):
            serval.ThreadPool(True)  # type: ignore[arg-type]

        with serval.ThreadPool(0) as p0, serval.ThreadPool(1) as p1:
            self.assertEqual(p0.num_threads, 1)
            self.assertEqual(p1.num_threads, 1)
            with self.assertRaises(TypeError):
                copy.copy(p0)
            with self.assertRaises(TypeError):
                copy.deepcopy(p0)
            with self.assertRaises(TypeError):
                p0.__init__(2)  # type: ignore[misc]

        scfg = serval.StreamConfig(window_size=32, packet_bytes=48, num_threads=1)
        uninit = serval.ThreadPool.__new__(serval.ThreadPool)
        self.assertTrue(uninit.closed)
        uninit.close()
        with self.assertRaises(serval.ServalClosedError):
            _ = uninit.num_threads
        with self.assertRaises(serval.ServalClosedError):
            serval.StreamEncoder(scfg, pool=uninit)
        with self.assertRaises(TypeError):
            serval.StreamEncoder(scfg, pool="bad")  # type: ignore[arg-type]

        # Attach one shared ThreadPool(4) across StreamEncoder & StreamDecoder, then close pool early!
        pool = serval.ThreadPool(4)
        self.assertEqual(pool.num_threads, 4)
        spkts = _make_packets(32, 48, seed=0xC402)
        senc = serval.StreamEncoder(scfg, pool=pool)
        sdec = serval.StreamDecoder(scfg, pool=pool)
        with senc, sdec:
            self.assertEqual(senc.num_threads, 4)
            self.assertEqual(sdec.num_threads, 4)

            # Closing the Python ThreadPool wrapper while attached handles live MUST be safe.
            pool.close()
            self.assertTrue(pool.closed)
            pool.close()  # Idempotent.
            with self.assertRaises(serval.ServalClosedError):
                _ = pool.num_threads
            with self.assertRaises(serval.ServalClosedError):
                serval.StreamDecoder(scfg, pool=pool)

            lost = {4, 11, 19}
            for seq, p in enumerate(spkts):
                senc.add_source_packet(seq, p)
                if seq not in lost:
                    sdec.add_source_packet(seq, p)
            batch = senc.emit_repair_batch(len(lost))
            sdec.add_repair_batch([h for h, _ in batch], [p for _, p in batch])
            recs = {r.seq: r.data for r in sdec.drain_recovered()}
            self.assertEqual(recs, {i: spkts[i] for i in lost})
            senc.reset()
            sdec.reset()
            self.assertEqual(senc.num_threads, 4)
            self.assertEqual(sdec.num_threads, 4)

        # Cross-library ThreadPool mismatch is rejected cleanly.
        with serval.ThreadPool(2) as p_real:
            other_lib = object()
            with mock.patch.object(p_real._state, "lib", other_lib):
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    serval.StreamEncoder(scfg, pool=p_real)
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    serval.StreamDecoder(scfg, pool=p_real)





    def test_mode2_compact_short_relative_headers_and_frames(self) -> None:
        # Produce real canonical RepairHeaders across (W=32 GF16), (W=512 GF16), (W=32 GF32).
        real_headers: list[tuple[str, serval.RepairHeader, bytes, serval.StreamConfig, list[bytes]]] = []
        for label, w, field in (
            ("gf16_w32", 32, serval.StreamParityField.GF16),
            ("gf16_w512", 512, serval.StreamParityField.GF16),
            ("gf32_w32", 32, serval.StreamParityField.GF32),
        ):
            cfg = serval.StreamConfig(window_size=w, packet_bytes=48, parity_field=field)
            pkts = _make_packets(w, 48, seed=w + int(field))
            with serval.StreamEncoder(cfg) as enc:
                for sq, p in enumerate(pkts):
                    enc.add_source_packet(sq, p)
                hdr, rep = enc.emit_repair()
            real_headers.append((label, hdr, rep, cfg, pkts))

        for label, hdr, rep, cfg, pkts in real_headers:
            with self.subTest(label=label):
                self.assertTrue(hdr.is_canonical_anchored())
                # 1. RepairHeader M2-Var compact (8..14 B).
                csz = hdr.compact_size()
                self.assertGreaterEqual(csz, serval.SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES)
                self.assertLessEqual(csz, serval.SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES)
                cwire = hdr.to_compact_bytes()
                self.assertEqual(len(cwire), csz)
                cout = bytearray(csz)
                self.assertEqual(hdr.to_compact_into(cout), csz)
                self.assertEqual(bytes(cout), cwire)
                chdr, ccons = serval.RepairHeader.from_compact_bytes(cwire + b"\xEE")
                self.assertEqual(ccons, csz)
                self.assertEqual(chdr.repair_seq, 0)
                self.assertEqual(
                    (chdr.win_start, chdr.win_end_exclusive, chdr.repair_coord, chdr.flags),
                    (hdr.win_start, hdr.win_end_exclusive, hdr.repair_coord, hdr.flags),
                )

                # 2. RepairHeader M2-R relative (6 B GF16 / 7 B GF32).
                rsz = hdr.relative_size()
                exp_rsz = (
                    serval.SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES
                    if cfg.parity_field == serval.StreamParityField.GF32
                    else serval.SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES
                )
                self.assertEqual(rsz, exp_rsz)
                rwire = hdr.to_relative_bytes()
                self.assertEqual(len(rwire), rsz)
                rout = bytearray(rsz)
                self.assertEqual(hdr.to_relative_into(rout), rsz)
                self.assertEqual(bytes(rout), rwire)
                rhdr, rcons = serval.RepairHeader.from_relative_bytes(
                    rwire + b"\xFF",
                    min_win_start=hdr.win_start,
                    max_win_start=hdr.win_start + 1000,
                )
                self.assertEqual((rhdr, rcons), (chdr, rsz))

                # 3. Multiplexed StreamCompactFrame (M2-Var), StreamShortFrame (F1), StreamRelativeFrame (F2).
                for cls_f, is_rel in (
                    (serval.StreamCompactFrame, False),
                    (serval.StreamShortFrame, False),
                    (serval.StreamRelativeFrame, True),
                ):
                    f_rsz = cls_f.repair_size(hdr)
                    fw = cls_f.serialize_repair(hdr)
                    self.assertEqual(len(fw), f_rsz)
                    self.assertEqual(cls_f.size_from_prefix(fw), f_rsz)
                    fout = bytearray(f_rsz)
                    self.assertEqual(cls_f.serialize_repair_into(hdr, fout), f_rsz)
                    self.assertEqual(bytes(fout), fw)
                    if is_rel:
                        frame, fcons = cls_f.deserialize(
                            fw + rep, min_seq=hdr.win_start, max_seq=hdr.win_start + 500
                        )
                    else:
                        frame, fcons = cls_f.deserialize(fw + rep)
                    self.assertEqual(fcons, f_rsz)
                    self.assertTrue(frame.is_repair)
                    self.assertFalse(frame.is_source)
                    self.assertEqual(frame.kind, serval.StreamCompactFrameKind.REPAIR)
                    self.assertEqual(frame.repair, chdr)

                    # Source frame round-trip across multiple sequence scales.
                    for seq in (0, 200, 32775, (1 << 32) + 9):
                        s_sz = cls_f.source_size(seq)
                        self.assertGreater(s_sz, 0)
                        sw = cls_f.serialize_source(seq)
                        self.assertEqual(len(sw), s_sz)
                        self.assertEqual(cls_f.size_from_prefix(sw), s_sz)
                        if is_rel:
                            lo = max(0, seq - 100)
                            sf, scons = cls_f.deserialize(sw + b"p", min_seq=lo, max_seq=lo + 200)
                        else:
                            sf, scons = cls_f.deserialize(sw + b"p")
                        self.assertEqual(scons, s_sz)
                        self.assertTrue(sf.is_source)
                        self.assertFalse(sf.is_repair)
                        self.assertEqual(sf.source_seq, seq)
                        self.assertIsNone(sf.repair)

        # Verify exact compact wire sizes for F1 (short 6 B GF16 W<=256) and F2 (5 B tiny GF16, 6 B full GF16, 7 B GF32).
        h_gf16_32 = real_headers[0][1]
        h_gf16_512 = real_headers[1][1]
        h_gf32_32 = real_headers[2][1]
        self.assertEqual(serval.StreamShortFrame.repair_size(h_gf16_32), 6)
        self.assertEqual(serval.StreamRelativeFrame.source_size(42), 2)
        self.assertEqual(serval.StreamRelativeFrame.repair_size(h_gf16_32), 5)
        self.assertEqual(serval.StreamRelativeFrame.repair_size(h_gf16_512), 6)
        self.assertEqual(serval.StreamRelativeFrame.repair_size(h_gf32_32), 7)

        # End-to-end Mode 2 recovery using multiplexed F1 (Short) & F2 (Relative) wire packets!
        cfg32 = real_headers[0][3]
        pkts32 = real_headers[0][4]
        for profile in ("short", "relative"):
            with serval.StreamEncoder(cfg32) as enc, serval.StreamDecoder(cfg32) as dec:
                wire_stream: list[bytes] = []
                for seq, p in enumerate(pkts32):
                    enc.add_source_packet(seq, p)
                    if seq != 7:
                        hdr_b = (
                            serval.StreamShortFrame.serialize_source(seq)
                            if profile == "short"
                            else serval.StreamRelativeFrame.serialize_source(seq)
                        )
                        wire_stream.append(hdr_b + p)
                rh, rp = enc.emit_repair()
                rh_b = (
                    serval.StreamShortFrame.serialize_repair(rh)
                    if profile == "short"
                    else serval.StreamRelativeFrame.serialize_repair(rh)
                )
                wire_stream.append(rh_b + rp)
                for pkt_wire in wire_stream:
                    if profile == "short":
                        frame, n = serval.StreamShortFrame.deserialize(pkt_wire)
                    else:
                        frame, n = serval.StreamRelativeFrame.deserialize(
                            pkt_wire, min_seq=0, max_seq=64
                        )
                    payload = pkt_wire[n:]
                    if frame.is_source:
                        dec.add_source_packet(frame.source_seq, payload)
                    else:
                        assert frame.repair is not None
                        dec.add_repair_packet(frame.repair, payload)
                rec = dec.pop_recovered()
                self.assertIsNotNone(rec)
                self.assertEqual((rec.seq, rec.data) if rec else None, (7, pkts32[7]))

        # Negative / boundary / type tests.
        self.assertEqual(serval.StreamCompactFrame.size_from_prefix(b""), 0)
        self.assertEqual(serval.StreamShortFrame.size_from_prefix(b""), 0)
        self.assertEqual(serval.StreamRelativeFrame.size_from_prefix(b""), 0)
        self.assertEqual(serval.StreamRelativeFrame.size_from_prefix(bytes([0x90])), 0)  # reserved
        self.assertEqual(serval.StreamRelativeFrame.size_from_prefix(bytes([0xB0])), 0)  # reserved
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.RepairHeader.from_relative_bytes(
                h_gf16_32.to_relative_bytes(),
                min_win_start=0,
                max_win_start=serval.SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN,  # span >= MAX_SPAN
            )
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.StreamRelativeFrame.deserialize(
                serval.StreamRelativeFrame.serialize_source(10),
                min_seq=0,
                max_seq=serval.SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN,  # span >= MAX_SPAN
            )
        with self.assertRaises(serval.ServalInvalidSizeError):
            h_gf16_32.to_compact_into(bytearray())
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.StreamShortFrame.serialize_source_into(0, bytearray(1))
        with self.assertRaises(TypeError):
            serval.StreamCompactFrame.serialize_repair("bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            serval.StreamCompactFrame.size_from_prefix("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            h_gf16_32.to_compact_into(b"0" * 16)  # read-only

    def test_bug35_pop_recovered_into_docstring_accuracy(self) -> None:
        doc = serval.StreamDecoder.pop_recovered_into.__doc__ or ""
        self.assertNotIn("allocation-free in steady state", doc.lower())
        self.assertIn("no intermediate payload", doc.lower())
        self.assertIn("buffer-pinning", doc.lower())

    def test_stream_decoder_verify_wire_consistency_toggle(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=48)
        # Uninitialized handle must raise ServalClosedError (not AttributeError/TypeError).
        uninit = serval.StreamDecoder.__new__(serval.StreamDecoder)
        with self.assertRaises(serval.ServalClosedError):
            _ = uninit.verify_wire_consistency
        with self.assertRaises(serval.ServalClosedError):
            uninit.set_verify_wire_consistency(1)  # type: ignore[arg-type]

        with serval.StreamDecoder(cfg) as dec:
            with self.assertRaises(TypeError):
                dec.set_verify_wire_consistency(1)  # type: ignore[arg-type]
            # Spoofed bool (e.g. MagicMock(spec=bool)) must raise TypeError outside lock without deadlock.
            bool_called = False

            def evil_bool(_self: Any) -> bool:
                nonlocal bool_called
                bool_called = True
                _ = dec.packet_bytes  # Would self-deadlock if evaluated under non-reentrant state.lock!
                return True

            fake_bool = mock.MagicMock(spec=bool)
            fake_bool.__bool__.side_effect = lambda: evil_bool(fake_bool)
            with self.assertRaises(TypeError):
                dec.set_verify_wire_consistency(fake_bool)
            self.assertFalse(bool_called)

            lib = dec._state.lib
            # Explicitly exercise legacy 166-export fallback regardless of loaded .so:
            # getter returns True (166-export always verifies) and setter raises ServalUnsupportedError.
            with (
                mock.patch.object(lib, "serval_stream_decoder_get_verify_wire_consistency", None),
                mock.patch.object(lib, "serval_stream_decoder_set_verify_wire_consistency", None),
            ):
                self.assertTrue(dec.verify_wire_consistency)
                with self.assertRaises(serval.ServalUnsupportedError):
                    dec.set_verify_wire_consistency(True)
                with self.assertRaises(serval.ServalUnsupportedError):
                    dec.set_verify_wire_consistency(False)

            if lib.serval_stream_decoder_set_verify_wire_consistency is not None:
                # Default is False (trust transport: O(1) drop/retire across all-known repairs,
                # retained duplicate sources (1A), and duplicate active repairs (3A)).
                self.assertFalse(dec.verify_wire_consistency)
                pkts = _make_packets(32, 48, seed=0xC4F1)
                with serval.StreamEncoder(cfg) as enc:
                    for sq, p in enumerate(pkts):
                        enc.add_source_packet(sq, p)
                        dec.add_source_packet(sq, p)
                    hdr, rep = enc.emit_repair()
                corrupt_rep = bytearray(rep)
                corrupt_rep[0] ^= 0x01
                corrupt_src = bytearray(pkts[0])
                corrupt_src[0] ^= 0xFF
                # Default False: all-known corrupted repair & conflicting duplicate source return OK in O(1),
                # leaving retained source payload untouched.
                dec.add_repair_packet(hdr, corrupt_rep)
                dec.add_source_packet(0, corrupt_src)
                self.assertEqual(dec.copy_source_packet(0), pkts[0])
                # Opt-in True: strictly rejects BOTH all-known corrupted repair AND conflicting duplicate source!
                dec.verify_wire_consistency = True
                self.assertTrue(dec.verify_wire_consistency)
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    dec.add_repair_packet(hdr, corrupt_rep)
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    dec.add_source_packet(0, corrupt_src)
                # Persists across both reset() and reset(cfg).
                dec.reset()
                self.assertTrue(dec.verify_wire_consistency)
                dec.reset(cfg)
                self.assertTrue(dec.verify_wire_consistency)
                # Duplicate active repair (3A): under True rejects corrupted dup; under False drops in O(1).
                for sq, p in enumerate(pkts):
                    if sq not in (4, 5):
                        dec.add_source_packet(sq, p)
                dec.add_repair_packet(hdr, rep)
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    dec.add_repair_packet(hdr, corrupt_rep)
                dec.set_verify_wire_consistency(False)
                self.assertFalse(dec.verify_wire_consistency)
                dec.add_repair_packet(hdr, corrupt_rep)
                self.assertEqual(dec.active_equation_count, 1)
                # Odd-S zero-padding check remains ALWAYS fail-closed even when verify_wire_consistency == False!
                odd_cfg = serval.StreamConfig(window_size=16, packet_bytes=49)
                with serval.StreamEncoder(odd_cfg) as oenc, serval.StreamDecoder(odd_cfg) as odec:
                    self.assertFalse(odec.verify_wire_consistency)
                    opkts = _make_packets(16, 49, seed=0xC4F2)
                    for sq, p in enumerate(opkts):
                        oenc.add_source_packet(sq, p)
                        if sq != 3:
                            odec.add_source_packet(sq, p)
                    ohdr, orep = oenc.emit_repair()
                    bad_pad = bytearray(orep)
                    bad_pad[-1] ^= 0x01  # Corrupts recovered source padding byte [S=49] in 50 B odd-S GF16 repair
                    with self.assertRaises(serval.ServalInvalidArgumentError):
                        odec.add_repair_packet(ohdr, bad_pad)
            else:
                # Real legacy 166-export .so: getter returns True, setter raises ServalUnsupportedError.
                self.assertTrue(dec.verify_wire_consistency)
                with self.assertRaises(serval.ServalUnsupportedError):
                    dec.set_verify_wire_consistency(False)
                state_flag = [0]

                def mock_get(_ptr: Any) -> int:
                    return state_flag[0]

                def mock_set(_ptr: Any, flag: int) -> int:
                    state_flag[0] = int(bool(flag))
                    return int(serval.Status.OK)

                with (
                    mock.patch.object(
                        lib, "serval_stream_decoder_get_verify_wire_consistency", side_effect=mock_get
                    ),
                    mock.patch.object(
                        lib, "serval_stream_decoder_set_verify_wire_consistency", side_effect=mock_set
                    ),
                ):
                    self.assertFalse(dec.verify_wire_consistency)
                    dec.verify_wire_consistency = True
                    self.assertTrue(dec.verify_wire_consistency)
                    dec.set_verify_wire_consistency(False)
                    self.assertFalse(dec.verify_wire_consistency)

        # Closed handle must raise ServalClosedError BEFORE TypeError on bad args.
        with self.assertRaises(serval.ServalClosedError):
            _ = dec.verify_wire_consistency
        with self.assertRaises(serval.ServalClosedError):
            dec.set_verify_wire_consistency(1)  # type: ignore[arg-type]

    def test_pass2_buffer_interrupt_cleanup_and_atomic_extension_pair(self) -> None:
        """Pass-2 audit regressions: P0-2, P0-3, P0-4 (Py_buffer/from_buffer cleanup) & P1-PY1 (atomic pair)."""
        # 1. P0-2: Async KeyboardInterrupt at EVERY line of pin_readonly_buffer (including
        #    between PyObject_GetBuffer returning 0 and PyBuffer_Release) MUST NOT leak the
        #    Py_buffer export, mask KeyboardInterrupt with BufferError, or lock caller's bytearray.
        ro_code = _ffi.pin_readonly_buffer.__code__
        ro_lines: list[int] = []
        rec_ba = bytearray(32)

        def rec_ro(frame: Any, event: str, arg: Any) -> Any:
            if frame.f_code is ro_code and event == "line":
                ro_lines.append(frame.f_lineno)
            return rec_ro

        sys.settrace(rec_ro)
        try:
            p_rec = _ffi.pin_readonly_buffer(rec_ba, name="rec")
        finally:
            sys.settrace(None)
        # Verify bytearray stays resize-locked while PinnedBuffer is alive (mv retains lock
        # even though the temporary Py_buffer export was released inside pin_readonly_buffer).
        with self.assertRaises(BufferError):
            rec_ba.append(1)
        p_rec.release()
        rec_ba.append(1)
        self.assertGreaterEqual(len(ro_lines), 10)

        kept_excs: list[BaseException] = []
        for idx, ln in enumerate(ro_lines):
            ba = bytearray(32)
            cur = [0]
            fired = [False]

            def ro_tracer(frame: Any, event: str, arg: Any, _idx: int = idx, _ln: int = ln) -> Any:
                if frame.f_code is ro_code and event == "line":
                    if cur[0] == _idx:
                        fired[0] = True
                        sys.settrace(None)
                        raise KeyboardInterrupt(f"pin_ro inject L{_ln}")
                    cur[0] += 1
                return ro_tracer

            pin_out: Any = None
            sys.settrace(ro_tracer)
            try:
                pin_out = _ffi.pin_readonly_buffer(ba, name="ro_int")
            except KeyboardInterrupt as exc:
                kept_excs.append(exc)  # Retain traceback frame while checking unlock!
            finally:
                sys.settrace(None)
            self.assertTrue(fired[0], f"failed to fire on pin_readonly_buffer L{ln}")
            self.assertIsNone(pin_out)
            ba.append(0xAA)  # Must succeed immediately with zero leaked Py_buffer/memoryview!

        # Also verify Python 3.12+ __buffer__ custom exporter stays locked until pin.release()
        # and invokes __release_buffer__ exactly once.
        if sys.version_info >= (3, 12):
            ev_log: list[str] = []

            class TrackedExporter:
                def __init__(self) -> None:
                    self._ba = bytearray(24)

                def __buffer__(self, flags: int) -> memoryview:
                    ev_log.append("get")
                    return memoryview(self._ba)

                def __release_buffer__(self, view: memoryview) -> None:
                    ev_log.append("rel")
                    view.release()

            te = TrackedExporter()
            p_te = _ffi.pin_readonly_buffer(te, name="tracked")
            self.assertEqual(ev_log, ["get"])
            with self.assertRaises(BufferError):
                te._ba.append(1)
            p_te.release()
            self.assertEqual(ev_log, ["get", "rel"])
            te._ba.append(1)

        # 2. P0-3: Cleanup failure (MemoryError / KeyboardInterrupt) during BufferPinSet.release_all()
        #    or PinnedBuffer.release() MUST still release ALL remaining pins and preserve first error.
        ba0, ba1, ba2 = bytearray(16), bytearray(20), bytearray(24)
        ps = _ffi.BufferPinSet()
        p0 = ps.add_readonly(ba0, name="b0")
        p1 = ps.add_writable(ba1, name="b1")
        p2 = ps.add_readonly(ba2, name="b2")
        orig_release = _ffi.PinnedBuffer.release
        boom_once = [True]

        def failing_release(self_pin: _ffi.PinnedBuffer) -> None:
            if self_pin is p2 and boom_once[0]:
                boom_once[0] = False
                raise MemoryError("simulated release OOM")
            orig_release(self_pin)

        with mock.patch.object(_ffi.PinnedBuffer, "release", failing_release):
            caught_oom: Optional[MemoryError] = None
            try:
                ps.release_all()
            except MemoryError as exc:
                caught_oom = exc
                self.assertIsNotNone(exc.__traceback__)
                kept_excs.append(exc)
            self.assertIsNotNone(caught_oom)
        # ALL 3 bytearrays must be unlocked immediately while caught_oom traceback stays alive!
        ba0.append(1)
        ba1.append(1)
        ba2.append(1)
        self.assertEqual(ps.pins, [])

        # Trace-inject KeyboardInterrupt at EVERY SINGLE LINE (zero skips!) across:
        #   - BufferPinSet.release_all inside `with BufferPinSet()` (exercises __exit__ retry)
        #   - _release_pins_body inside `ps.release_all()` (exercises release_all retry)
        #   - _release_pinned_body inside `pin.release()` (exercises PinnedBuffer.release retry)
        #   - PinnedBuffer.release inside `_safe_release_pin(pin)` (exercises _safe_release_pin retry)
        for mode_label, target_code in (
            ("with_exit_rel_all", _ffi.BufferPinSet.release_all.__code__),
            ("rel_pins_body", _ffi._release_pins_body.__code__),
        ):
            rec_lines: list[int] = []

            def rec_fn(frame: Any, event: str, arg: Any, _tc: Any = target_code) -> Any:
                if frame.f_code is _tc and event == "line":
                    rec_lines.append(frame.f_lineno)
                return rec_fn

            ps_rec = _ffi.BufferPinSet()
            ps_rec.add_readonly(bytearray(16))
            ps_rec.add_writable(bytearray(16))
            ps_rec.add_readonly(bytearray(16))
            sys.settrace(rec_fn)
            try:
                if mode_label == "with_exit_rel_all":
                    with ps_rec:
                        pass
                else:
                    ps_rec.release_all()
            finally:
                sys.settrace(None)
            self.assertGreaterEqual(len(rec_lines), 3, mode_label)
            for idx, ln in enumerate(rec_lines):
                b_a, b_b, b_c = bytearray(16), bytearray(16), bytearray(16)
                ps_i = _ffi.BufferPinSet()
                ps_i.add_readonly(b_a)
                ps_i.add_writable(b_b)
                ps_i.add_readonly(b_c)
                cur = [0]
                fired = [False]

                def rel_tracer(
                    frame: Any,
                    event: str,
                    arg: Any,
                    _tc: Any = target_code,
                    _idx: int = idx,
                    _ln: int = ln,
                ) -> Any:
                    if frame.f_code is _tc and event == "line":
                        if cur[0] == _idx:
                            fired[0] = True
                            sys.settrace(None)
                            raise KeyboardInterrupt(f"{mode_label} L{_ln}")
                        cur[0] += 1
                    return rel_tracer

                caught_rel: Optional[KeyboardInterrupt] = None
                sys.settrace(rel_tracer)
                try:
                    if mode_label == "with_exit_rel_all":
                        with ps_i:
                            pass
                    else:
                        ps_i.release_all()
                except KeyboardInterrupt as exc:
                    caught_rel = exc
                    self.assertIsNotNone(exc.__traceback__)
                    kept_excs.append(exc)
                finally:
                    sys.settrace(None)
                self.assertTrue(fired[0], f"failed to fire on {mode_label} L{ln}")
                self.assertIsNotNone(caught_rel, f"swallowed KeyboardInterrupt on {mode_label} L{ln}")
                self.assertEqual(ps_i.pins, [])
                b_a.append(1)
                b_b.append(1)
                b_c.append(1)

        for mode_label, target_code in (
            ("rel_pinned_body", _ffi._release_pinned_body.__code__),
            ("safe_rel_pin", _ffi.PinnedBuffer.release.__code__),
        ):
            rec_pb_lines: list[int] = []
            arr_rec = array.array("H", range(8))
            pin_rec = _ffi.pin_writable_buffer(arr_rec, name="arr_rec")

            def rec_pb(frame: Any, event: str, arg: Any, _tc: Any = target_code) -> Any:
                if frame.f_code is _tc and event == "line":
                    rec_pb_lines.append(frame.f_lineno)
                return rec_pb

            sys.settrace(rec_pb)
            try:
                if mode_label == "rel_pinned_body":
                    pin_rec.release()
                else:
                    _ffi._safe_release_pin(pin_rec)
            finally:
                sys.settrace(None)
            arr_rec.append(99)
            self.assertGreaterEqual(len(rec_pb_lines), 3, mode_label)
            for idx, ln in enumerate(rec_pb_lines):
                arr_i = array.array("H", range(8))
                pin_i = _ffi.pin_writable_buffer(arr_i, name="arr_i")
                cur = [0]
                fired = [False]

                def pb_tracer(
                    frame: Any,
                    event: str,
                    arg: Any,
                    _tc: Any = target_code,
                    _idx: int = idx,
                    _ln: int = ln,
                ) -> Any:
                    if frame.f_code is _tc and event == "line":
                        if cur[0] == _idx:
                            fired[0] = True
                            sys.settrace(None)
                            raise KeyboardInterrupt(f"{mode_label} L{_ln}")
                        cur[0] += 1
                    return pb_tracer

                caught_pb: Optional[KeyboardInterrupt] = None
                sys.settrace(pb_tracer)
                try:
                    if mode_label == "rel_pinned_body":
                        pin_i.release()
                    else:
                        exc_ret = _ffi._safe_release_pin(pin_i)
                        self.assertIsInstance(exc_ret, KeyboardInterrupt)
                        assert isinstance(exc_ret, KeyboardInterrupt)
                        caught_pb = exc_ret
                        kept_excs.append(exc_ret)
                except KeyboardInterrupt as exc:
                    caught_pb = exc
                    self.assertIsNotNone(exc.__traceback__)
                    kept_excs.append(exc)
                finally:
                    sys.settrace(None)
                self.assertTrue(fired[0], f"failed to fire on {mode_label} L{ln}")
                self.assertIsNotNone(caught_pb, f"swallowed KeyboardInterrupt on {mode_label} L{ln}")
                arr_i.append(99)

        # Trace-inject KeyboardInterrupt at EVERY line of pin_writable_buffer (zero skips).
        wr_code = _ffi.pin_writable_buffer.__code__
        wr_lines: list[int] = []
        arr_wr_rec = array.array("H", range(8))

        def rec_wr(frame: Any, event: str, arg: Any) -> Any:
            if frame.f_code is wr_code and event == "line":
                wr_lines.append(frame.f_lineno)
            return rec_wr

        sys.settrace(rec_wr)
        try:
            p_wr_rec = _ffi.pin_writable_buffer(arr_wr_rec, name="wr_rec")
        finally:
            sys.settrace(None)
        p_wr_rec.release()
        arr_wr_rec.append(7)
        self.assertGreaterEqual(len(wr_lines), 10)
        for idx, ln in enumerate(wr_lines):
            arr_w = array.array("H", range(8))
            cur = [0]
            fired = [False]

            def wr_tracer(frame: Any, event: str, arg: Any, _idx: int = idx, _ln: int = ln) -> Any:
                if frame.f_code is wr_code and event == "line":
                    if cur[0] == _idx:
                        fired[0] = True
                        sys.settrace(None)
                        raise KeyboardInterrupt(f"pin_wr L{_ln}")
                    cur[0] += 1
                return wr_tracer

            pin_w_out: Any = None
            sys.settrace(wr_tracer)
            try:
                pin_w_out = _ffi.pin_writable_buffer(arr_w, name="wr_int")
            except KeyboardInterrupt as exc:
                self.assertIsNotNone(exc.__traceback__)
                kept_excs.append(exc)
            finally:
                sys.settrace(None)
            self.assertTrue(fired[0], f"failed to fire on pin_writable_buffer L{ln}")
            self.assertIsNone(pin_w_out)
            arr_w.append(7)

        # P1-1: Trace-inject KeyboardInterrupt at EVERY line of covering_source_retained
        # (from_buffer ctypes view over bytearray) AND verify_export (Python 3.12+ __buffer__ wrapper).
        def make_foreign_ctypes_over(ba_src: bytearray) -> Any:
            return (ctypes.c_uint8 * 16).from_buffer(ba_src, 8)

        ba_cov_rec = bytearray(24)
        alias_rec = make_foreign_ctypes_over(ba_cov_rec)
        cov_lines: list[tuple[str, int]] = []

        def rec_cov(frame: Any, event: str, arg: Any) -> Any:
            if event == "line" and frame.f_code.co_name == "covering_source_retained":
                cov_lines.append((frame.f_code.co_name, frame.f_lineno))
            return rec_cov

        sys.settrace(rec_cov)
        try:
            p_cov = _ffi.pin_writable_buffer(alias_rec, name="cov_rec")
        finally:
            sys.settrace(None)
        p_cov.release()
        _ffi._release_cdata_buffer_exports(alias_rec)
        ba_cov_rec.append(1)
        self.assertGreaterEqual(len(cov_lines), 8)
        for idx, (_, ln) in enumerate(cov_lines):
            ba_cov = bytearray(24)
            alias_i = make_foreign_ctypes_over(ba_cov)
            cur = [0]
            fired = [False]

            def cov_tracer(frame: Any, event: str, arg: Any, _idx: int = idx, _ln: int = ln) -> Any:
                if event == "line" and frame.f_code.co_name == "covering_source_retained":
                    if cur[0] == _idx:
                        fired[0] = True
                        sys.settrace(None)
                        raise KeyboardInterrupt(f"covering L{_ln}")
                    cur[0] += 1
                return cov_tracer

            caught_cov: Optional[KeyboardInterrupt] = None
            sys.settrace(cov_tracer)
            try:
                _ffi.pin_writable_buffer(alias_i, name="cov_int")
            except KeyboardInterrupt as exc:
                caught_cov = exc
                self.assertIsNotNone(exc.__traceback__)
                kept_excs.append(exc)
            finally:
                sys.settrace(None)
            self.assertTrue(fired[0], f"failed to fire on covering_source_retained L{ln}")
            self.assertIsNotNone(caught_cov, f"swallowed KeyboardInterrupt on covering_source_retained L{ln}")
            _ffi._release_cdata_buffer_exports(alias_i)
            ba_cov.append(1)

        # R2-P1: Normal-path _safe_release_cdata exception in covering_source_retained MUST propagate
        # (never swallowed) while releasing `src` and leaving the backing bytearray unlocked!
        ba_cov_err = bytearray(24)
        alias_cov_err = make_foreign_ctypes_over(ba_cov_err)
        real_safe_rel_cdata = _ffi._safe_release_cdata
        cov_cdata_once = [True]

        def simulated_cdata_interrupt(a: Any) -> Optional[BaseException]:
            real_safe_rel_cdata(a)
            if cov_cdata_once[0]:
                cov_cdata_once[0] = False
                return RuntimeError("covering probe release interrupt")
            return None

        with mock.patch.object(_ffi, "_safe_release_cdata", simulated_cdata_interrupt):
            with self.assertRaisesRegex(RuntimeError, "covering probe release interrupt"):
                _ffi.pin_writable_buffer(alias_cov_err, name="cov_cdata_err")
        _ffi._release_cdata_buffer_exports(alias_cov_err)
        ba_cov_err.append(1)

        if sys.version_info >= (3, 12):
            class InnerBufExporter:
                def __init__(self, backing: bytearray) -> None:
                    self.base = backing

                def __buffer__(self, flags: int) -> memoryview:
                    return memoryview(self.base)

                def __release_buffer__(self, view: memoryview) -> None:
                    view.release()

            class OuterBufExporter:
                def __init__(self, inner: InnerBufExporter, backing: bytearray) -> None:
                    self.base = inner
                    self._backing = backing

                def __buffer__(self, flags: int) -> memoryview:
                    return memoryview(self._backing)

                def __release_buffer__(self, view: memoryview) -> None:
                    view.release()

            ba_ve_rec = bytearray(24)
            ve_rec = OuterBufExporter(InnerBufExporter(ba_ve_rec), ba_ve_rec)
            ve_lines: list[int] = []

            def rec_ve(frame: Any, event: str, arg: Any) -> Any:
                if event == "line" and frame.f_code.co_name == "verify_export":
                    ve_lines.append(frame.f_lineno)
                return rec_ve

            sys.settrace(rec_ve)
            try:
                p_ve = _ffi.pin_writable_buffer(ve_rec, name="ve_rec")
            finally:
                sys.settrace(None)
            p_ve.release()
            ba_ve_rec.append(1)
            self.assertGreaterEqual(len(ve_lines), 5)
            for idx, ln in enumerate(ve_lines):
                ba_ve = bytearray(24)
                ve_i = OuterBufExporter(InnerBufExporter(ba_ve), ba_ve)
                cur = [0]
                fired = [False]

                def ve_tracer(frame: Any, event: str, arg: Any, _idx: int = idx, _ln: int = ln) -> Any:
                    if event == "line" and frame.f_code.co_name == "verify_export":
                        if cur[0] == _idx:
                            fired[0] = True
                            sys.settrace(None)
                            raise KeyboardInterrupt(f"verify_export L{_ln}")
                        cur[0] += 1
                    return ve_tracer

                caught_ve: Optional[KeyboardInterrupt] = None
                sys.settrace(ve_tracer)
                try:
                    _ffi.pin_writable_buffer(ve_i, name="ve_int")
                except KeyboardInterrupt as exc:
                    caught_ve = exc
                    self.assertIsNotNone(exc.__traceback__)
                    kept_excs.append(exc)
                finally:
                    sys.settrace(None)
                self.assertTrue(fired[0], f"failed to fire on verify_export L{ln}")
                self.assertIsNotNone(caught_ve, f"swallowed KeyboardInterrupt on verify_export L{ln}")
                ba_ve.append(1)

            # R2-P1: Cleanup exception returned by _safe_release_view during normal-path
            # verify_export MUST propagate (never silently swallowed) while unlocking backing storage!
            ba_fr = bytearray(24)
            outer_fr = OuterBufExporter(InnerBufExporter(ba_fr), ba_fr)
            real_safe_rel_view = _ffi._safe_release_view
            fail_once_fr = [True]

            def simulated_view_interrupt(v: memoryview) -> Optional[BaseException]:
                real_safe_rel_view(v)
                if fail_once_fr[0]:
                    fail_once_fr[0] = False
                    return RuntimeError("verify_export release interrupt")
                return None

            with mock.patch.object(_ffi, "_safe_release_view", simulated_view_interrupt):
                with self.assertRaisesRegex(RuntimeError, "verify_export release interrupt"):
                    _ffi.pin_writable_buffer(outer_fr, name="fr_rel")
            ba_fr.append(1)

        # Interrupt BufferPinSet.add_readonly / add_writable handoff at EVERY line (zero skips),
        # AND P1-2: rollback when pin.release() raises once must retry and preserve original error!
        for add_method in (_ffi.BufferPinSet.add_readonly, _ffi.BufferPinSet.add_writable):
            add_code = add_method.__code__
            add_lines: list[int] = []
            ps_r = _ffi.BufferPinSet()

            def rec_add(frame: Any, event: str, arg: Any, _c: Any = add_code) -> Any:
                if frame.f_code is _c and event == "line":
                    add_lines.append(frame.f_lineno)
                return rec_add

            sys.settrace(rec_add)
            try:
                add_method(ps_r, bytearray(16))
            finally:
                sys.settrace(None)
            ps_r.release_all()
            for idx, ln in enumerate(add_lines):
                ba_h = bytearray(16)
                ps_h = _ffi.BufferPinSet()
                cur = [0]
                fired = [False]

                def add_tracer(
                    frame: Any, event: str, arg: Any, _c: Any = add_code, _idx: int = idx, _ln: int = ln
                ) -> Any:
                    if frame.f_code is _c and event == "line":
                        if cur[0] == _idx:
                            fired[0] = True
                            sys.settrace(None)
                            raise KeyboardInterrupt(f"add handoff L{_ln}")
                        cur[0] += 1
                    return add_tracer

                sys.settrace(add_tracer)
                try:
                    add_method(ps_h, ba_h)
                except KeyboardInterrupt as exc:
                    self.assertIsNotNone(exc.__traceback__)
                    kept_excs.append(exc)
                finally:
                    sys.settrace(None)
                self.assertTrue(fired[0])
                self.assertEqual(ps_h.pins, [])
                ba_h.append(1)

            # P1-2: append failure + first pin.release() failure still unlocks & preserves original error.
            class FailingAppendList(list):  # type: ignore[type-arg]
                def append(self, item: Any) -> None:
                    raise MemoryError("append boom")

            ba_rb = bytearray(16)
            ps_rb = _ffi.BufferPinSet()
            ps_rb.pins = FailingAppendList()
            rb_fail_once = [True]

            def rb_failing_release(self_pin: _ffi.PinnedBuffer) -> None:
                if rb_fail_once[0]:
                    rb_fail_once[0] = False
                    raise RuntimeError("release boom during rollback")
                orig_release(self_pin)

            with mock.patch.object(_ffi.PinnedBuffer, "release", rb_failing_release):
                caught_rb: Optional[MemoryError] = None
                try:
                    add_method(ps_rb, ba_rb)
                except MemoryError as exc:
                    caught_rb = exc
                    self.assertIsNotNone(exc.__traceback__)
                    kept_excs.append(exc)
                self.assertIsNotNone(caught_rb)
            self.assertEqual(ps_rb.pins, [])
            ba_rb.append(1)

        # P1-4: Defensive __del__ finalizers NEVER emit unraisable exceptions on partial __init__,
        # raw __new__ instances, or simulated interpreter-shutdown global teardown.
        unraisable_events: list[Any] = []
        orig_unraisable = sys.unraisablehook
        sys.unraisablehook = unraisable_events.append
        try:
            # Partially initialized PinnedBuffer (missing _keepalive/_mv_cast/_retain slots).
            ba_part = bytearray(16)
            partial_pin = _ffi.PinnedBuffer.__new__(_ffi.PinnedBuffer)
            partial_pin._mv = memoryview(ba_part)
            del partial_pin
            gc.collect()
            ba_part.append(1)

            # Completely uninitialized __new__ instances.
            raw_pin = _ffi.PinnedBuffer.__new__(_ffi.PinnedBuffer)
            raw_ps = _ffi.BufferPinSet.__new__(_ffi.BufferPinSet)
            del raw_pin, raw_ps
            gc.collect()

            # Interpreter-shutdown fallback when module globals are already None.
            arr_sd = array.array("H", range(8))
            pin_sd = _ffi.pin_writable_buffer(arr_sd, name="sd_arr")
            ba_sd1, ba_sd2 = bytearray(16), bytearray(16)
            ps_sd = _ffi.BufferPinSet()
            ps_sd.add_readonly(ba_sd1)
            ps_sd.add_writable(ba_sd2)
            with (
                mock.patch.object(_ffi, "_release_pinned_body", None),
                mock.patch.object(_ffi, "_release_pins_body", None),
                mock.patch.object(_ffi, "_safe_release_pin", None),
                mock.patch.object(_ffi, "_safe_release_view", None),
                mock.patch.object(_ffi, "_safe_release_cdata", None),
            ):
                del pin_sd, ps_sd
                gc.collect()
            arr_sd.append(42)
            ba_sd1.append(1)
            ba_sd2.append(1)
        finally:
            sys.unraisablehook = orig_unraisable
        self.assertEqual(unraisable_events, [])

        # 3. P0-4 (+ P2-1): Failed writable pin (AND non-CPython writable fallback in pin_readonly_buffer)
        #    MUST release from_buffer export EVEN WHILE a genuine live traceback frame keeps `arr` alive!
        for target_patch in ("addressof", "cast", "PinnedBuffer"):
            for use_ro_fallback in (False, True):
                ba_w = bytearray(24)
                orig_flag = _ffi._USE_CPYTHON_GETBUFFER
                try:
                    if use_ro_fallback:
                        _ffi._USE_CPYTHON_GETBUFFER = False
                    if target_patch == "PinnedBuffer":
                        cm = mock.patch.object(_ffi, "PinnedBuffer", side_effect=MemoryError("pin boom"))
                    else:
                        cm = mock.patch.object(ctypes, target_patch, side_effect=MemoryError("ctypes boom"))
                    with cm:
                        caught_w: Optional[MemoryError] = None
                        try:
                            if use_ro_fallback:
                                _ffi.pin_readonly_buffer(ba_w, name="ro_fb")
                            else:
                                _ffi.pin_writable_buffer(ba_w, name="wr_fail")
                        except MemoryError as exc:
                            caught_w = exc
                            # Verify the traceback is genuinely retained and still holds local `arr`!
                            self.assertIsNotNone(exc.__traceback__)
                            found_arr = False
                            tb_cur = exc.__traceback__
                            while tb_cur is not None:
                                if "arr" in tb_cur.tb_frame.f_locals and tb_cur.tb_frame.f_locals["arr"] is not None:
                                    found_arr = True
                                    break
                                tb_cur = tb_cur.tb_next
                            self.assertTrue(found_arr, f"expected live arr frame for {target_patch}/{use_ro_fallback}")
                            kept_excs.append(exc)
                        self.assertIsNotNone(caught_w)
                finally:
                    _ffi._USE_CPYTHON_GETBUFFER = orig_flag
                # Must be immediately resizable while `kept_excs` keeps the failing frame & `arr` alive!
                ba_w.append(0x55)

        kept_excs.clear()

        # P2-2: Defensive n_written > len(out) guard raises ServalInternalError.
        with serval.StreamDecoder(serval.StreamConfig(window_size=16, packet_bytes=32)) as sdec_w:
            sdec_w.add_source_packet(0, b"A" * 32)
            slib = sdec_w._state.lib

            def fake_copy_over(_ptr: Any, _seq: Any, _dst: Any, cap: Any, out_written: Any) -> int:
                ctypes.cast(out_written, _ffi.SIZE_PTR)[0] = int(cap) + 1
                return int(serval.Status.OK)

            with mock.patch.object(slib, "serval_stream_decoder_copy_source_packet", fake_copy_over):
                with self.assertRaises(serval.ServalInternalError):
                    sdec_w.copy_source_packet(0)

        # 4. P1-PY1 & Wave D: Every additive extension group MUST be atomic (all symbols or none).
        real_lib = _ffi.get_library()

        class PartialCdll:
            def __init__(self, real_cdll: Any, omit: str) -> None:
                self._real = real_cdll
                self._omit = omit

            def __getattr__(self, name: str) -> Any:
                if name == self._omit:
                    raise AttributeError(name)
                return getattr(self._real, name)

        for group_name, group_syms in _ffi._ATOMIC_EXTENSION_GROUPS:
            if _ffi.has_extension_group(real_lib, group_syms):
                for omit_sym in (group_syms[0], group_syms[-1]):
                    partial = PartialCdll(real_lib._cdll, omit_sym)
                    with self.assertRaisesRegex(
                        serval.ServalLibraryError, f"incomplete {group_name}"
                    ):
                        _ffi.ServalLib(partial, f"<partial-{group_name}>")  # type: ignore[arg-type]

        # Defensive runtime pair check on StreamDecoder if a mocked lib exposes only half the pair.
        with serval.StreamDecoder(serval.StreamConfig(window_size=16, packet_bytes=32)) as dec_half:
            dlib = dec_half._state.lib
            dummy_fn = lambda *a: 0
            for pair in ((dummy_fn, None), (None, dummy_fn)):
                with (
                    mock.patch.object(dlib, "serval_stream_decoder_set_verify_wire_consistency", pair[0]),
                    mock.patch.object(dlib, "serval_stream_decoder_get_verify_wire_consistency", pair[1]),
                ):
                    with self.assertRaises(serval.ServalLibraryError):
                        _ = dec_half.verify_wire_consistency
                    with self.assertRaises(serval.ServalLibraryError):
                        dec_half.set_verify_wire_consistency(True)

    def test_wave_c4_hardening_type_confusion_interrupts_precedence_discovery_and_boundaries(self) -> None:
        cfg = serval.StreamConfig(window_size=32, packet_bytes=48)

        # 1. P0-1 & P1-1: Handle type confusion (ALL 5 classes) & uninitialized __new__ instances.
        class HybridPool(serval.StreamEncoder, serval.ThreadPool):
            pass

        hybrid = HybridPool.__new__(HybridPool)
        serval.StreamEncoder.__init__(hybrid, cfg)
        try:
            self.assertIsInstance(hybrid, serval.ThreadPool)
            with self.assertRaises(TypeError):
                serval.StreamEncoder(cfg, pool=hybrid)
            with self.assertRaises(TypeError):
                serval.StreamDecoder(cfg, pool=hybrid)
            with self.assertRaises(TypeError):
                _ = serval.ThreadPool.num_threads.fget(hybrid)  # type: ignore[union-attr]
        finally:
            hybrid.close()

        uninit_hybrid = HybridPool.__new__(HybridPool)
        with self.assertRaises(serval.ServalClosedError):
            serval.StreamEncoder(cfg, pool=uninit_hybrid)

        # Every codec class rejects a handle backed by ThreadPool (ALL properties AND methods).
        def assert_all_class_props_raise(cls: type, obj: Any, exc_type: type) -> None:
            checked = 0
            for attr_name, desc in vars(cls).items():
                if isinstance(desc, property) and attr_name != "closed":
                    checked += 1
                    with self.assertRaises(exc_type, msg=f"{cls.__name__}.{attr_name}"):
                        desc.fget(obj)  # type: ignore[misc]
            self.assertGreater(checked, 0, f"no properties checked on {cls.__name__}")

        def assert_all_class_methods_raise(
            cls: type, calls: dict[str, Any], exc_type: type
        ) -> None:
            expected_meths = {
                k
                for k, v in vars(cls).items()
                if callable(v)
                and not isinstance(v, (staticmethod, classmethod))
                and not k.startswith("_")
            }
            self.assertEqual(
                set(calls.keys()),
                expected_meths,
                f"method coverage mismatch on {cls.__name__}",
            )
            for mname, fn in calls.items():
                with self.assertRaises(exc_type, msg=f"{cls.__name__}.{mname}"):
                    fn()

        def senc_method_calls(obj: Any) -> dict[str, Any]:
            b64 = bytearray(64)
            return {
                "reset": lambda: serval.StreamEncoder.reset(obj, cfg),
                "add_source_packet": lambda: serval.StreamEncoder.add_source_packet(obj, 0, b"\0" * 48),
                "advance_window": lambda: serval.StreamEncoder.advance_window(obj, 1),
                "emit_repair": lambda: serval.StreamEncoder.emit_repair(obj),
                "emit_repair_into": lambda: serval.StreamEncoder.emit_repair_into(obj, b64),
                "emit_repair_batch": lambda: serval.StreamEncoder.emit_repair_batch(obj, 1),
                "emit_repair_batch_into": lambda: serval.StreamEncoder.emit_repair_batch_into(obj, [b64]),
                "emit_repair_batch_flat_into": lambda: serval.StreamEncoder.emit_repair_batch_flat_into(obj, 1, b64),
            }

        def sdec_method_calls(obj: Any) -> dict[str, Any]:
            b64 = bytearray(64)
            hdr0 = serval.RepairHeader(0, 1, 0, 1)
            return {
                "reset": lambda: serval.StreamDecoder.reset(obj, cfg),
                "add_source_packet": lambda: serval.StreamDecoder.add_source_packet(obj, 0, b"\0" * 48),
                "add_repair_packet": lambda: serval.StreamDecoder.add_repair_packet(obj, hdr0, b"\0" * 48),
                "add_repair_batch": lambda: serval.StreamDecoder.add_repair_batch(obj, [hdr0], [b"\0" * 48]),
                "add_repair_batch_flat": lambda: serval.StreamDecoder.add_repair_batch_flat(obj, [hdr0], b"\0" * 48),
                "pop_recovered": lambda: serval.StreamDecoder.pop_recovered(obj),
                "pop_recovered_into": lambda: serval.StreamDecoder.pop_recovered_into(obj, b64),
                "drain_recovered": lambda: serval.StreamDecoder.drain_recovered(obj),
                "has_source_packet": lambda: serval.StreamDecoder.has_source_packet(obj, 0),
                "copy_source_packet": lambda: serval.StreamDecoder.copy_source_packet(obj, 0),
                "copy_source_packet_into": lambda: serval.StreamDecoder.copy_source_packet_into(obj, 0, b64),
                "set_verify_wire_consistency": lambda: serval.StreamDecoder.set_verify_wire_consistency(obj, True),
            }

        class HybridSEnc(serval.ThreadPool, serval.StreamEncoder):
            pass

        hsenc = HybridSEnc.__new__(HybridSEnc)
        serval.ThreadPool.__init__(hsenc, 1)
        try:
            assert_all_class_props_raise(serval.StreamEncoder, hsenc, TypeError)
            assert_all_class_methods_raise(serval.StreamEncoder, senc_method_calls(hsenc), TypeError)
        finally:
            hsenc.close()

        class HybridDecoder(serval.ThreadPool, serval.StreamDecoder):
            pass

        hdec = HybridDecoder.__new__(HybridDecoder)
        serval.ThreadPool.__init__(hdec, 1)
        try:
            assert_all_class_props_raise(serval.StreamDecoder, hdec, TypeError)
            assert_all_class_methods_raise(serval.StreamDecoder, sdec_method_calls(hdec), TypeError)
        finally:
            hdec.close()

        # Cross-codec multiple inheritance (StreamDecoder state accessed via StreamEncoder).
        class HybridCrossCodec(serval.StreamDecoder, serval.StreamEncoder):
            pass

        hcross = HybridCrossCodec.__new__(HybridCrossCodec)
        serval.StreamDecoder.__init__(hcross, cfg)
        try:
            assert_all_class_props_raise(serval.StreamEncoder, hcross, TypeError)
            assert_all_class_methods_raise(serval.StreamEncoder, senc_method_calls(hcross), TypeError)
        finally:
            hcross.close()

        # Uninitialized __new__ instances across ALL 3 handle classes MUST raise ServalClosedError
        # (never AttributeError) on EVERY property and EVERY public method,
        # while closed == True and close() is an idempotent no-op.
        for cls, make_calls in (
            (serval.ThreadPool, None),
            (serval.StreamEncoder, senc_method_calls),
            (serval.StreamDecoder, sdec_method_calls),
        ):
            uninit = cls.__new__(cls)
            self.assertTrue(uninit.closed)
            assert_all_class_props_raise(cls, uninit, serval.ServalClosedError)
            if make_calls is not None:
                assert_all_class_methods_raise(cls, make_calls(uninit), serval.ServalClosedError)
            with self.assertRaises(serval.ServalClosedError):
                with uninit:
                    pass
            uninit.close()

        # 2. P0-2: Deterministic KeyboardInterrupt during __enter__ AND __exit__/release
        # across EVERY single call/line/return trace event (ZERO skips!), never deadlocking
        # or stranding waiting threads.
        def assert_rlock_unowned(rlock: threading.RLock) -> None:
            acquired = [False]

            def probe() -> None:
                if rlock.acquire(blocking=False):
                    acquired[0] = True
                    rlock.release()

            t = threading.Thread(target=probe)
            t.start()
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive(), "RLock probe thread hung")
            self.assertTrue(acquired[0], "RLock remained held by main thread after interrupt")

        def probe_interrupt_events(
            target_code: Any,
            run_with: Any,
            check_unlocked: Any,
            events: tuple[str, ...],
        ) -> None:
            trace_log: list[tuple[str, int]] = []

            def logger(frame: Any, event: str, arg: Any) -> Any:
                if frame.f_code is target_code and event in events:
                    trace_log.append((event, frame.f_lineno))
                return logger

            sys.settrace(logger)
            try:
                run_with()
            finally:
                sys.settrace(None)
            check_unlocked()

            self.assertGreater(len(trace_log), 0, f"no trace events on {target_code.co_name}")

            for idx, (ev, ln) in enumerate(trace_log):
                cur = [0]
                fired = [False]

                def tracer(frame: Any, event: str, arg: Any) -> Any:
                    if frame.f_code is target_code and event in events:
                        if cur[0] == idx:
                            fired[0] = True
                            sys.settrace(None)
                            raise KeyboardInterrupt(f"inject {ev} L{ln}")
                        cur[0] += 1
                    return tracer

                sys.settrace(tracer)
                try:
                    run_with()
                except KeyboardInterrupt:
                    pass
                finally:
                    sys.settrace(None)
                self.assertTrue(fired[0], f"failed to fire {ev} L{ln} on {target_code.co_name}")
                check_unlocked()

        rw = _ffi._RWLock()

        def assert_rw_clean() -> None:
            assert_rlock_unowned(rw._lock)
            self.assertEqual(rw._readers, set())
            self.assertEqual(rw._reader_tids, {})
            self.assertIsNone(rw._writer)
            self.assertIsNone(rw._writer_tid)
            self.assertIsNone(rw._writer_guard_tid)
            self.assertEqual(rw._waiting_writers, set())
            self.assertFalse(rw.held_by_current_thread())
            with _ffi._ExclusiveLockGuard(rw):
                pass
            with _ffi._SharedLockGuard(rw):
                pass

        def with_shared() -> None:
            with _ffi._SharedLockGuard(rw):
                pass

        def with_exclusive() -> None:
            with _ffi._ExclusiveLockGuard(rw):
                pass

        def with_try_exclusive() -> None:
            with _ffi._TryExclusiveLockGuard(rw) as ok:
                self.assertTrue(ok)

        def with_rw_direct() -> None:
            with rw:
                pass

        def rw_acquire_release() -> None:
            rw.acquire()
            rw.release()

        probe_interrupt_events(
            _ffi._SharedLockGuard.__enter__.__code__,
            with_shared,
            assert_rw_clean,
            ("call", "line", "return"),
        )
        probe_interrupt_events(
            _ffi._ExclusiveLockGuard.__enter__.__code__,
            with_exclusive,
            assert_rw_clean,
            ("call", "line", "return"),
        )
        probe_interrupt_events(
            _ffi._TryExclusiveLockGuard.__enter__.__code__,
            with_try_exclusive,
            assert_rw_clean,
            ("call", "line", "return"),
        )
        probe_interrupt_events(
            _ffi._RWLock.__enter__.__code__,
            with_rw_direct,
            assert_rw_clean,
            ("call", "line"),
        )
        probe_interrupt_events(
            _ffi._RWLock.acquire.__code__,
            rw_acquire_release,
            assert_rw_clean,
            ("call", "line"),
        )

        # Re-entering any transient lock guard instance must fail loudly with RuntimeError.
        sg = _ffi._SharedLockGuard(rw)
        with sg:
            self.assertTrue(rw.held_by_current_thread())
            with self.assertRaises(RuntimeError):
                sg.__enter__()
        eg = _ffi._ExclusiveLockGuard(rw)
        with eg:
            self.assertTrue(rw.held_by_current_thread())
            with self.assertRaises(RuntimeError):
                eg.__enter__()
        tg = _ffi._TryExclusiveLockGuard(rw)
        with tg as ok:
            self.assertTrue(ok)
            self.assertTrue(rw.held_by_current_thread())
            with self.assertRaises(RuntimeError):
                tg.__enter__()
        assert_rw_clean()

        # Interrupting __exit__ / release at EVERY single line while a real waiter thread is
        # genuinely blocked on rw._cond MUST still clear state, wake the waiter, and drop rw._lock.
        def wait_for_cond_waiter(target_rw: _ffi._RWLock, thread: threading.Thread) -> None:
            deadline = time.monotonic() + 5.0
            waiters = getattr(target_rw._cond, "_waiters", None)
            while time.monotonic() < deadline:
                with target_rw._lock:
                    if target_rw._waiting_writers or (waiters is not None and len(waiters) > 0):
                        return
                if not thread.is_alive():
                    return
                time.sleep(0.001)
            self.fail("waiter thread never blocked on _RWLock._cond")

        def probe_interrupted_release(
            target_code: Any,
            acquire_holder: Any,
            release_holder: Any,
            waiter_fn: Any,
            *,
            allow_entry_nop: bool = False,
        ) -> None:
            # First record every line event executed during a normal release.
            release_lines: list[int] = []
            holder = acquire_holder()

            def rec(frame: Any, event: str, arg: Any) -> Any:
                if frame.f_code is target_code and event == "line":
                    release_lines.append(frame.f_lineno)
                return rec

            sys.settrace(rec)
            try:
                release_holder(holder)
            finally:
                sys.settrace(None)
            self.assertGreaterEqual(len(release_lines), 7, f"too few release lines on {target_code.co_name}")
            assert_rw_clean()

            for idx, ln in enumerate(release_lines):
                holder = acquire_holder()
                w_done = threading.Event()
                w_errs: list[BaseException] = []

                def run_waiter(_done: threading.Event = w_done, _errs: list[BaseException] = w_errs) -> None:
                    try:
                        waiter_fn()
                        _done.set()
                    except BaseException as exc:
                        _errs.append(exc)

                wt = threading.Thread(target=run_waiter)
                wt.start()
                wait_for_cond_waiter(rw, wt)
                self.assertTrue(wt.is_alive(), "waiter did not block while lock held")

                cur = [0]
                fired = [False]

                def tracer(frame: Any, event: str, arg: Any) -> Any:
                    if frame.f_code is target_code and event == "line":
                        if cur[0] == idx:
                            fired[0] = True
                            sys.settrace(None)
                            raise KeyboardInterrupt(f"release inject L{ln}")
                        cur[0] += 1
                    return tracer

                sys.settrace(tracer)
                try:
                    release_holder(holder)
                except KeyboardInterrupt:
                    pass
                finally:
                    sys.settrace(None)
                if allow_entry_nop and idx == 0 and rw._writer is not None:
                    # On CPython 3.12, the `try:` header itself emits a NOP outside the
                    # exception table before release() starts. For long-lived _RWLock (no
                    # transient guard __del__), _writer is still held (never cleared without
                    # notify_all()), rw._lock is free, and calling release() wakes the waiter.
                    assert_rlock_unowned(rw._lock)
                    release_holder(holder)
                del holder
                gc.collect()
                self.assertTrue(fired[0], f"failed to inject on {target_code.co_name} L{ln}")
                wt.join(timeout=5.0)
                self.assertFalse(
                    wt.is_alive(),
                    f"waiter thread stranded after interrupted {target_code.co_name} L{ln}",
                )
                self.assertEqual(w_errs, [])
                self.assertTrue(w_done.is_set())
                assert_rw_clean()

        def waiter_writer() -> None:
            with _ffi._ExclusiveLockGuard(rw):
                pass

        def waiter_reader() -> None:
            with _ffi._SharedLockGuard(rw):
                pass

        probe_interrupted_release(
            _ffi._SharedLockGuard.__exit__.__code__,
            lambda: _ffi._SharedLockGuard(rw).__enter__(),
            lambda g: g.__exit__(None, None, None),
            waiter_writer,
        )
        probe_interrupted_release(
            _ffi._ExclusiveLockGuard.__exit__.__code__,
            lambda: _ffi._ExclusiveLockGuard(rw).__enter__(),
            lambda g: g.__exit__(None, None, None),
            waiter_reader,
        )
        def acquire_try_guard() -> _ffi._TryExclusiveLockGuard:
            g = _ffi._TryExclusiveLockGuard(rw)
            self.assertTrue(g.__enter__())
            return g

        probe_interrupted_release(
            _ffi._TryExclusiveLockGuard.__exit__.__code__,
            acquire_try_guard,
            lambda g: g.__exit__(None, None, None),
            waiter_reader,
        )
        probe_interrupted_release(
            _ffi._RWLock.release.__code__,
            lambda: rw.__enter__(),
            lambda lk: lk.release(),
            waiter_reader,
            allow_entry_nop=True,
        )

        # Bare _RWLock.release() refuses un-acquired, guard-owned, or cross-thread stale releases.
        with self.assertRaises(RuntimeError):
            rw.release()
        with _ffi._ExclusiveLockGuard(rw):
            with self.assertRaises(RuntimeError):
                rw.release()
            self.assertIsNotNone(rw._writer)
        with _ffi._TryExclusiveLockGuard(rw) as try_ok:
            self.assertTrue(try_ok)
            with self.assertRaises(RuntimeError):
                rw.release()
            self.assertIsNotNone(rw._writer)
        rw.acquire()
        try:
            other_err: list[BaseException] = []

            def bad_rel() -> None:
                try:
                    rw.release()
                except BaseException as exc:
                    other_err.append(exc)

            tr = threading.Thread(target=bad_rel)
            tr.start()
            tr.join(timeout=5.0)
            self.assertFalse(tr.is_alive())
            self.assertEqual(len(other_err), 1)
            self.assertIsInstance(other_err[0], RuntimeError)
            self.assertIsNotNone(rw._writer)
        finally:
            rw.release()
        assert_rw_clean()

        # Interrupting a waiting writer inside cond.wait() must discard _waiting_writers & wake readers.
        with _ffi._SharedLockGuard(rw):
            with mock.patch.object(rw._cond, "wait", side_effect=KeyboardInterrupt("wait boom")):
                with self.assertRaises(KeyboardInterrupt):
                    with _ffi._ExclusiveLockGuard(rw):
                        pass
                with self.assertRaises(KeyboardInterrupt):
                    with rw:
                        pass
            self.assertEqual(rw._waiting_writers, set())
            self.assertIsNone(rw._writer)
            # Another reader must NOT stall behind the interrupted writer!
            with _ffi._SharedLockGuard(rw):
                pass
        assert_rw_clean()

        # Interrupt _PoolBorrow.__enter__ & _SharedLockGuard.__enter__ at EVERY call/line/return
        # (ZERO skips); pool.close() must NOT deadlock!
        lib = _ffi.get_library()
        pool_int = serval.ThreadPool(2)
        try:
            def with_pool_borrow() -> None:
                with _ffi.borrow_pool(pool_int, lib, "interrupt_test"):
                    pass

            def assert_pool_rw_clean() -> None:
                prw = pool_int._state.lock
                assert_rlock_unowned(prw._lock)
                self.assertEqual(prw._readers, set())
                self.assertIsNone(prw._writer)
                self.assertEqual(prw._waiting_writers, set())

            probe_interrupt_events(
                _ffi._PoolBorrow.__enter__.__code__,
                with_pool_borrow,
                assert_pool_rw_clean,
                ("call", "line", "return"),
            )
            probe_interrupt_events(
                _ffi._SharedLockGuard.__enter__.__code__,
                with_pool_borrow,
                assert_pool_rw_clean,
                ("call", "line", "return"),
            )
        finally:
            pool_int.close()
        self.assertTrue(pool_int.closed)

        # Interrupting _PoolBorrow.__exit__ at every body line while keeping the exception
        # (and its traceback frame referencing local `guard`) alive MUST still release the
        # shared lock synchronously so an enclosing `with ThreadPool(...) as p:` NEVER deadlocks!
        pb_exit_code = _ffi._PoolBorrow.__exit__.__code__
        pb_exit_lines: list[int] = []
        with serval.ThreadPool(2) as p_rec:
            def rec_pb_exit(frame: Any, event: str, arg: Any) -> Any:
                if frame.f_code is pb_exit_code and event == "line":
                    pb_exit_lines.append(frame.f_lineno)
                return rec_pb_exit

            sys.settrace(rec_pb_exit)
            try:
                with _ffi.borrow_pool(p_rec, lib, "pb_exit_record"):
                    pass
            finally:
                sys.settrace(None)
        body_targets = [
            (i, ln) for i, ln in enumerate(pb_exit_lines) if ln > pb_exit_code.co_firstlineno + 1
        ]
        self.assertGreaterEqual(len(body_targets), 5, f"unexpected _PoolBorrow.__exit__ lines: {pb_exit_lines}")
        kept_excs: list[BaseException] = []
        for idx, ln in body_targets:
            cur = [0]
            fired = [False]

            def pb_tracer(frame: Any, event: str, arg: Any, _idx: int = idx, _ln: int = ln) -> Any:
                if frame.f_code is pb_exit_code and event == "line":
                    if cur[0] == _idx:
                        fired[0] = True
                        sys.settrace(None)
                        raise KeyboardInterrupt(f"pb_exit inject L{_ln}")
                    cur[0] += 1
                return pb_tracer

            # (a) Same-thread enclosing `with ThreadPool(...) as p_enc:` + live exception traceback.
            caught_exc: Optional[BaseException] = None
            with serval.ThreadPool(2) as p_enc:
                try:
                    sys.settrace(pb_tracer)
                    with _ffi.borrow_pool(p_enc, lib, "pb_exit_enclosing"):
                        pass
                except KeyboardInterrupt as exc:
                    caught_exc = exc
                    kept_excs.append(exc)  # Deliberately keep traceback frame & local `guard` alive!
                finally:
                    sys.settrace(None)
                # Exits `with p_enc:` -> calls p_enc.close() while caught_exc is STILL alive!
            self.assertTrue(fired[0], f"failed to inject on _PoolBorrow.__exit__ L{ln}")
            self.assertIsNotNone(caught_exc)
            self.assertTrue(p_enc.closed)

            # (b) Concurrent thread blocked inside pool.close() wakes up even with traceback alive.
            p_wait = serval.ThreadPool(2)
            borrow = _ffi.borrow_pool(p_wait, lib, "pb_exit_waiter")
            borrow.__enter__()
            close_errs: list[BaseException] = []

            def run_pool_close(_p: Any = p_wait, _errs: list[BaseException] = close_errs) -> None:
                try:
                    _p.close()
                except BaseException as exc:
                    _errs.append(exc)

            tc_wait = threading.Thread(target=run_pool_close)
            tc_wait.start()
            wait_for_cond_waiter(p_wait._state.lock, tc_wait)
            self.assertTrue(tc_wait.is_alive())
            cur[0] = 0
            fired[0] = False
            sys.settrace(pb_tracer)
            try:
                borrow.__exit__(None, None, None)
            except KeyboardInterrupt as exc:
                kept_excs.append(exc)  # Keep traceback alive until AFTER tc_wait.join!
            finally:
                sys.settrace(None)
            self.assertTrue(fired[0])
            tc_wait.join(timeout=5.0)
            self.assertFalse(
                tc_wait.is_alive(),
                f"pool.close() waiter stranded after interrupted _PoolBorrow.__exit__ L{ln}",
            )
            self.assertEqual(close_errs, [])
            self.assertTrue(p_wait.closed)
        kept_excs.clear()

        # 5. P1-5: ctypes.util.find_library raising OSError must fall through to SONAMEs / ServalLibraryError.
        clean_env = {
            k: v for k, v in os.environ.items() if k not in ("SERVAL_LIB_PATH", "SERVAL_LIB_DIR")
        }
        cur_path = _ffi.get_library().path
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(_ffi, "_default_repo_search_dirs", return_value=[]),
            mock.patch("ctypes.util.find_library", side_effect=FileNotFoundError("no ldconfig")),
        ):
            with mock.patch.object(_ffi, "_system_sonames", return_value=[cur_path]):
                loaded = _ffi._discover_and_load(None)
                self.assertEqual(loaded.path, cur_path)
            with mock.patch.object(_ffi, "_system_sonames", return_value=["libserval_missing_999.so.1"]):
                with self.assertRaises(serval.ServalLibraryError) as cm_err:
                    _ffi._discover_and_load(None)
                self.assertIn("find_library", str(cm_err.exception))

        # 6. P2-3: Framing boundary transitions (width transitions, W=256/257, 0xC0 10B vs 11B prefix, reversed anchors).
        # F1 source width transitions: 1B (<2^8), 2B (<2^16), 3B (<2^24), 4B (<2^32), 6B (<2^48), 8B (>=2^48).
        f1_src_bounds = (
            (0, 2, 0xC4),
            (255, 2, 0xC4),
            (256, 3, 0xC5),
            (65535, 3, 0xC5),
            (65536, 4, 0xC6),
            ((1 << 24) - 1, 4, 0xC6),
            (1 << 24, 5, 0xC1),
            ((1 << 32) - 1, 5, 0xC1),
            (1 << 32, 7, 0xC2),
            ((1 << 48) - 1, 7, 0xC2),
            (1 << 48, 9, 0xC3),
        )
        for seq_b, exp_sz, exp_tag in f1_src_bounds:
            self.assertEqual(serval.StreamShortFrame.source_size(seq_b), exp_sz)
            w_b = serval.StreamShortFrame.serialize_source(seq_b)
            self.assertEqual((len(w_b), w_b[0]), (exp_sz, exp_tag))
            fr_b, cons_b = serval.StreamShortFrame.deserialize(w_b)
            self.assertEqual((fr_b.source_seq, cons_b), (seq_b, exp_sz))

        # Canonical anchored GF16 W=256 vs W=257 boundary in F1 (6/7/8 B short vs 8 B M2-Var) and F2 (5 B vs 6 B).
        h_w256 = serval.RepairHeader(
            win_start=0, win_end_exclusive=256, repair_seq=0, repair_coord=0x8000, flags=0
        )
        h_w256_m24 = serval.RepairHeader(
            win_start=65536, win_end_exclusive=65536 + 256, repair_seq=0, repair_coord=0x8000, flags=0
        )
        h_w256_m32 = serval.RepairHeader(
            win_start=(1 << 24),
            win_end_exclusive=(1 << 24) + 256,
            repair_seq=0,
            repair_coord=0x8000,
            flags=0,
        )
        h_w257 = serval.RepairHeader(
            win_start=0, win_end_exclusive=257, repair_seq=0, repair_coord=0x8000, flags=0
        )
        self.assertTrue(h_w256.is_canonical_anchored())
        self.assertTrue(h_w257.is_canonical_anchored())
        self.assertEqual(serval.StreamShortFrame.repair_size(h_w256), 6)
        self.assertEqual(serval.StreamShortFrame.serialize_repair(h_w256)[0], 0xC7)
        self.assertEqual(serval.StreamShortFrame.repair_size(h_w256_m24), 7)
        self.assertEqual(serval.StreamShortFrame.serialize_repair(h_w256_m24)[0], 0xC8)
        self.assertEqual(serval.StreamShortFrame.repair_size(h_w256_m32), 8)
        self.assertEqual(serval.StreamShortFrame.serialize_repair(h_w256_m32)[0], 0xC9)
        self.assertEqual(serval.StreamShortFrame.repair_size(h_w257), 8)
        self.assertEqual(serval.StreamRelativeFrame.repair_size(h_w256), 5)
        self.assertEqual(serval.StreamRelativeFrame.repair_size(h_w257), 6)

        # Non-anchored RepairHeader (0xC0 escape: 13 B GF16 / 14 B GF32): accepted by M2-Var & F1,
        # rejected by M2-R & F2; prefix length 10 B -> 0, 11 B -> exact size.
        h_non_anc_gf16 = serval.RepairHeader(
            win_start=0, win_end_exclusive=32, repair_seq=0, repair_coord=100, flags=0
        )
        h_non_anc_gf32 = serval.RepairHeader(
            win_start=0,
            win_end_exclusive=32,
            repair_seq=0,
            repair_coord=70_000,
            flags=serval.SERVAL_STREAM_REPAIR_FLAG_GF32,
        )
        self.assertFalse(h_non_anc_gf16.is_canonical_anchored())
        self.assertFalse(h_non_anc_gf32.is_canonical_anchored())
        self.assertEqual(h_non_anc_gf16.relative_size(), 0)
        self.assertEqual(serval.StreamRelativeFrame.repair_size(h_non_anc_gf16), 0)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            h_non_anc_gf16.to_relative_bytes()
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.StreamRelativeFrame.serialize_repair(h_non_anc_gf16)
        for nh, exp_esc_sz in ((h_non_anc_gf16, 13), (h_non_anc_gf32, 14)):
            c_w = nh.to_compact_bytes()
            self.assertEqual((len(c_w), c_w[0]), (exp_esc_sz, 0xC0))
            self.assertEqual(serval.StreamCompactFrame.size_from_prefix(c_w[:10]), 0)
            self.assertEqual(serval.StreamCompactFrame.size_from_prefix(c_w[:11]), exp_esc_sz)
            self.assertEqual(serval.StreamShortFrame.size_from_prefix(c_w[:10]), 0)
            self.assertEqual(serval.StreamShortFrame.size_from_prefix(c_w[:11]), exp_esc_sz)
            c_rt, c_n = serval.RepairHeader.from_compact_bytes(c_w)
            self.assertEqual((c_rt, c_n), (nh, exp_esc_sz))
            f1_w = serval.StreamShortFrame.serialize_repair(nh)
            self.assertEqual(len(f1_w), exp_esc_sz)
            f1_rt, f1_n = serval.StreamShortFrame.deserialize(f1_w)
            self.assertEqual((f1_rt.repair, f1_n), (nh, exp_esc_sz))

        # Reversed relative anchor windows (min > max) rejected cleanly.
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.RepairHeader.from_relative_bytes(
                h_w256.to_relative_bytes(), min_win_start=100, max_win_start=50
            )
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.StreamRelativeFrame.deserialize(
                serval.StreamRelativeFrame.serialize_source(10), min_seq=100, max_seq=50
            )

    def test_disjoint_slices_rwlock_cycle_free_and_public_exports(self) -> None:
        # 1. ThreadPool & StreamEncoder / StreamDecoder HandleState have zero reference cycles
        #    (die immediately via refcounting even with cyclic GC disabled).
        cfg = serval.StreamConfig(window_size=16, packet_bytes=32)
        gc_was = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            p = serval.ThreadPool(2)
            e = serval.StreamEncoder(cfg, pool=p)
            e.add_source_packet(0, bytes(32))
            _ = e.emit_repair()
            wp = weakref_ref(p)
            we = weakref_ref(e)
            wsp = weakref_ref(p._state)
            wse = weakref_ref(e._state)
            del e, p
            self.assertIsNone(we())
            self.assertIsNone(wp())
            self.assertIsNone(wse())
            self.assertIsNone(wsp())
        finally:
            if gc_was:
                gc.enable()

        # 2. Every name in serval.__all__ resolves cleanly on the top-level package.
        for name in serval.__all__:
            self.assertTrue(hasattr(serval, name), f"serval.__all__ entry {name!r} missing")
        for expected in (
            "ThreadPool",
            "StreamConfig",
            "StreamEncoder",
            "StreamDecoder",
            "RepairHeader",
            "StreamCompactFrameKind",
            "StreamCompactFrame",
            "StreamShortFrame",
            "StreamRelativeFrame",
            "stream_repair_wire_bytes",
        ):
            self.assertIn(expected, serval.__all__)




class TestExampleAppsSubprocess(unittest.TestCase):
    def _run_script(
        self,
        script: str,
        extra_args: Optional[list[str]] = None,
        *,
        expect_rc: int = 0,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-B", str(_PY_DIR / script)] + (extra_args or [])
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        lib_path = Path(_ffi.get_library().path)
        if lib_path.is_absolute() and lib_path.is_file():
            # Forward an explicit override ONLY for a known absolute library file.
            env["SERVAL_LIB_PATH"] = str(lib_path)
        else:
            # Loaded via a system linker name (SONAME): let the child repeat system discovery.
            env.pop("SERVAL_LIB_PATH", None)
            env.pop("SERVAL_LIB_DIR", None)
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            expect_rc,
            f"{script} unexpected rc={proc.returncode} (expected {expect_rc}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        return proc


    def test_stream_demo(self) -> None:
        proc = self._run_script("stream_demo.py")
        self.assertIn("stream_demo: PASS", proc.stdout)
        self.assertIn("100% bit-exact verified", proc.stdout)




if __name__ == "__main__":
    unittest.main(verbosity=2)
