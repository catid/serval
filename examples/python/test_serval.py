#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Comprehensive end-to-end & adversarial test suite for Serval Python bindings."""

from __future__ import annotations

import array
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
import unittest
from pathlib import Path
from typing import Any, Optional
from unittest import mock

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

        k, s = 40, 1409
        pkts = _make_packets(k, s, seed=7)
        indices = [0, 1, 200, 250, 70_000]
        ref_repairs: Optional[list[bytes]] = None

        stream_cfg = serval.StreamConfig(window_size=64, packet_bytes=1409, key_seed=99)
        stream_pkts = _make_packets(48, 1409, seed=11)
        ref_stream_rep: Optional[bytes] = None
        compared = 0

        try:
            for isa in supported:
                with serval.scoped_isa_override(isa):
                    self.assertEqual(serval.active_isa(), isa)
                    with serval.FountainEncoder(k, s) as enc:
                        enc.encode_block(pkts)
                        reps = enc.emit_repair_set(indices)
                    if ref_repairs is None:
                        ref_repairs = reps
                    else:
                        self.assertEqual(reps, ref_repairs, f"Mode 1 mismatch on {isa.name}")
                        compared += 1

                    self.assertEqual(serval.active_isa(), isa)
                    with serval.StreamEncoder(stream_cfg) as senc:
                        for seq, p in enumerate(stream_pkts):
                            senc.add_source_packet(seq, p)
                        _, srep = senc.emit_repair()
                    if ref_stream_rep is None:
                        ref_stream_rep = srep
                    else:
                        self.assertEqual(srep, ref_stream_rep, f"Mode 2 mismatch on {isa.name}")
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
                        [sys.executable, "-c", "import serval; print(serval.abi_version())"],
                        env={**env_base, **overrides},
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
        self.assertEqual(serval.fountain_domain_size(0), 0)
        self.assertEqual(serval.fountain_domain_size(1), 1)
        self.assertEqual(serval.fountain_domain_size(100), 128)
        self.assertEqual(serval.fountain_max_repair_count(0), 0)
        self.assertEqual(serval.fountain_max_repair_count(100), (1 << 32) - 128)

        self.assertTrue(serval.fountain_is_source_packet(10, 9))
        self.assertFalse(serval.fountain_is_source_packet(10, 10))
        self.assertTrue(serval.fountain_is_valid_packet_id(10, 10))
        self.assertFalse(serval.fountain_is_valid_packet_id(10, 0xFFFFFFFF))
        self.assertTrue(serval.fountain_is_valid_packet_id(16, 0xFFFFFFFF))
        self.assertEqual(serval.fountain_packet_id_to_coord(16, 0xFFFFFFFF), 0xFFFFFFFF)
        self.assertIsNone(serval.fountain_packet_id_to_coord(10, 0xFFFFFFFF))
        self.assertIsNone(serval.fountain_packet_tier(10, 0xFFFFFFFF))
        self.assertIsNone(serval.fountain_packet_tier(0, 0))

        self.assertEqual(serval.fountain_repair_packet_id(100, 0), 100)
        self.assertEqual(serval.fountain_repair_coord(100, 0), 128)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.fountain_repair_packet_id(0, 0)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.fountain_repair_coord(100, serval.fountain_max_repair_count(100))

        self.assertEqual(serval.fountain_max_repair_wire_bytes(1409), 1412)
        self.assertEqual(serval.fountain_packet_wire_bytes(1409, 100, 0), 1409)
        self.assertEqual(serval.fountain_packet_wire_bytes(1409, 100, 100), 1409)
        self.assertEqual(serval.fountain_packet_wire_bytes(1409, 100, 228), 1412)
        self.assertEqual(serval.fountain_repair_wire_bytes_for_index(5, 3, 251), 5)
        self.assertEqual(serval.fountain_repair_wire_bytes_for_index(5, 3, 252), 8)
        self.assertEqual(serval.stream_repair_wire_bytes(19, serval.StreamParityField.GF16), 20)
        self.assertEqual(serval.stream_repair_wire_bytes(19, serval.StreamParityField.GF32), 20)
        self.assertEqual(serval.stream_repair_wire_bytes(17, serval.StreamParityField.GF16), 18)
        self.assertEqual(serval.stream_repair_wire_bytes(17, serval.StreamParityField.GF32), 20)

        # Mode 1 16B header roundtrip + struct LE parity + short & empty buffer rejection
        fhdr = serval.FountainPacketHeader(block_id=42, packet_id=100128, k=100, payload_bytes=1409)
        fraw = fhdr.to_bytes()
        self.assertEqual(len(fraw), 16)
        self.assertEqual(fraw, struct.pack("<IIII", 42, 100128, 100, 1409))
        self.assertEqual(serval.FountainPacketHeader.from_bytes(fraw), fhdr)
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.FountainPacketHeader.from_bytes(fraw[:15])
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.FountainPacketHeader.from_bytes(b"")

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

        self.assertEqual(serval.FountainConfig.default(), serval.FountainConfig())
        self.assertEqual(serval.StreamConfig.default(), serval.StreamConfig())


class TestMode1Fountain(unittest.TestCase):
    def test_k_equals_1_zero_scratch_all_tiers_and_horizon(self) -> None:
        for s in (1, 5, 1409, 4096):
            pkt = _make_packets(1, s, seed=s)[0]
            max_rep = serval.fountain_max_repair_count(1)
            indices = [0, 254, 255, 65_535, max_rep - 1]
            with serval.FountainEncoder(1, s) as enc:
                enc.encode_block([pkt])
                repairs = enc.emit_repair_set(indices)
                self.assertEqual(enc.active_tier, serval.Tier.TIER32)
                self.assertEqual(len(repairs[0]), s)
                self.assertEqual(len(repairs[1]), s)
                self.assertEqual(len(repairs[2]), serval.fountain_max_repair_wire_bytes(s))
                self.assertEqual(len(repairs[4]), serval.fountain_max_repair_wire_bytes(s))

            for r_idx, rep in zip(indices, repairs):
                pid = serval.fountain_repair_packet_id(1, r_idx)
                with serval.FountainDecoder(1, s) as dec:
                    dec.add_packet(pid, rep)
                    self.assertTrue(dec.can_decode)
                    self.assertEqual(dec.decode(), [pkt])

    def test_k3_s5_cross_tier_set_and_consecutive_batch_exact_lengths(self) -> None:
        # K=3 (T=4), S=5:
        #   - sparse set {251, 252, 65531, 65532} -> [5, 8, 8, 8]
        #   - consecutive batch start=251, count=2 -> [5, 8] across ALL 3 batch methods + guard bytes!
        k, s = 3, 5
        pkts = _make_packets(k, s, seed=3)
        indices = [251, 252, 65_531, 65_532]
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            ref_251 = enc.emit_repair(251)
            ref_252 = enc.emit_repair(252)
            self.assertEqual(len(ref_251), 5)
            self.assertEqual(len(ref_252), 8)

            # 1. Sparse set
            repairs = enc.emit_repair_set(indices)
            self.assertEqual([len(r) for r in repairs], [5, 8, 8, 8])
            out_bufs = [bytearray([0xA5] * 10) for _ in indices]
            written = enc.emit_repair_set_into(indices, out_bufs)
            self.assertEqual(written, [5, 8, 8, 8])
            for r, b, w in zip(repairs, out_bufs, written):
                self.assertEqual(r, bytes(b[:w]))
                self.assertEqual(bytes(b[w:]), bytes([0xA5] * (10 - w)))

            # 2. Consecutive cross-tier batch: allocating, pointer-table, and flat!
            consec = enc.emit_repair_batch(251, 2)
            self.assertEqual([len(c) for c in consec], [5, 8])
            self.assertEqual(consec, [ref_251, ref_252])

            b0, b1 = bytearray([0xA5] * 9), bytearray([0xA5] * 9)
            w_into = enc.emit_repair_batch_into(251, [b0, b1])
            self.assertEqual(w_into, [5, 8])
            self.assertEqual(bytes(b0[:5]), ref_251)
            self.assertEqual(bytes(b0[5:]), bytes([0xA5] * 4))
            self.assertEqual(bytes(b1[:8]), ref_252)
            self.assertEqual(bytes(b1[8:]), bytes([0xA5] * 1))

            flat_buf = bytearray([0xA5] * 19)
            w_flat = enc.emit_repair_batch_flat_into(251, 2, flat_buf, row_stride=8)
            self.assertEqual(w_flat, [5, 8])
            self.assertEqual(bytes(flat_buf[0:5]), ref_251)
            self.assertEqual(bytes(flat_buf[5:8]), bytes([0xA5] * 3))
            self.assertEqual(bytes(flat_buf[8:16]), ref_252)
            self.assertEqual(bytes(flat_buf[16:]), bytes([0xA5] * 3))  # Tail canary past last row

        with serval.FountainDecoder(k, s) as dec:
            for r_idx, rep in zip(indices[:3], repairs[:3]):
                dec.add_packet(serval.fountain_repair_packet_id(k, r_idx), rep)
            self.assertEqual(dec.decode(), pkts)

        with serval.FountainDecoder(k, s) as dec:
            for r_idx, rep in ((indices[0], repairs[0]), (indices[2], repairs[2]), (indices[3], repairs[3])):
                dec.add_packet(serval.fountain_repair_packet_id(k, r_idx), rep)
            self.assertEqual(dec.decode(), pkts)

    def test_exact_k_across_tiers_odd_s_and_2p32_horizon(self) -> None:
        odd_sizes = [1, 2, 3, 5, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1407, 1408, 1409]
        for s in odd_sizes:
            k = 12
            pkts = _make_packets(k, s, seed=s)
            max_rep = serval.fountain_max_repair_count(k)
            r_indices = [0, 1, 240, 241, 65_520, max_rep - 1]
            with serval.FountainEncoder(k, s) as enc:
                for idx in reversed(range(k)):
                    enc.add_source_packet(idx, pkts[idx])
                self.assertEqual(enc.added_source_count, k)
                self.assertFalse(enc.finalized)
                enc.finalize_source()
                self.assertTrue(enc.finalized)
                reps = enc.emit_repair_set(r_indices)

            with serval.FountainDecoder(k, s) as dec:
                for i in range(0, k, 2):
                    dec.add_packet(i, pkts[i])
                for r_idx, rep in zip(r_indices, reps):
                    dec.add_packet(serval.fountain_repair_packet_id(k, r_idx), rep)
                self.assertTrue(dec.can_decode)
                self.assertEqual(dec.decode(), pkts)
                st = dec.last_stats
                self.assertEqual(st.max_coord, 0xFFFFFFFF)
                self.assertEqual(st.active_tier, serval.Tier.TIER32)

        k2, s2 = 300, 1409
        pkts2 = _make_packets(k2, s2, seed=99)
        with serval.FountainEncoder(k2, s2) as enc:
            enc.encode_block_flat(b"".join(pkts2))
            self.assertEqual(enc.base_tier, serval.Tier.TIER16)
            batch = enc.emit_repair_batch(0, 120)
            self.assertEqual(len(batch), 120)
            self.assertTrue(all(len(p) == 1412 for p in batch))

        with serval.FountainDecoder(k2, s2) as dec:
            for i in range(180):
                dec.add_packet(i, pkts2[i])
            for j, rep in enumerate(batch):
                dec.add_packet(serval.fountain_repair_packet_id(k2, j), rep)
            self.assertEqual(dec.decode(), pkts2)

    def test_padded_short_tier_inputs_and_duplicate_ergonomics(self) -> None:
        k, s = 10, 5
        pkts = _make_packets(k, s, seed=55)
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            t1_rep = enc.emit_repair(0)
            t2_rep = enc.emit_repair(240)
            t3_rep = enc.emit_repair(70_000)

        with serval.FountainDecoder(k, s) as dec:
            for i in range(7):
                self.assertTrue(dec.add_packet(i, pkts[i] + b"\xff\xff\xff"))
            with self.assertRaises(serval.ServalDuplicatePacketError):
                dec.add_packet(0, pkts[0])
            self.assertFalse(dec.add_packet(0, pkts[0], allow_duplicate=True))

            self.assertTrue(dec.add_packet(serval.fountain_repair_packet_id(k, 0), t1_rep + b"\xff\xff\xff"))
            self.assertTrue(dec.add_packet(serval.fountain_repair_packet_id(k, 240), t2_rep))
            self.assertTrue(dec.add_packet(serval.fountain_repair_packet_id(k, 70_000), t3_rep))
            self.assertEqual(dec.decode(), pkts)

    def test_encode_block_ge_s_rows_and_native_size_errors(self) -> None:
        k, s = 4, 17
        pkts = _make_packets(k, s, seed=13)
        # Bulk encode_block accepts rows >= S (ignoring trailing bytes > S), matching serval_c.h:306.
        padded_pkts = [p + b"\xEE\xDD\xCC" for p in pkts]
        with serval.FountainEncoder(k, s) as ref_enc:
            ref_enc.encode_block(pkts)
            ref = ref_enc.emit_repair(0)
            ref_set = ref_enc.emit_repair_set([1, 300, 70_000])
        other = _make_packets(k, s, seed=14)
        with serval.FountainEncoder(k, s) as enc:
            # Populate with a DIFFERENT block first so a silent no-op padded encode cannot pass.
            enc.encode_block(other)
            self.assertNotEqual(enc.emit_repair(0), ref)
            enc.encode_block(padded_pkts)
            self.assertEqual(enc.emit_repair(0), ref)
            self.assertEqual(enc.emit_repair_set([1, 300, 70_000]), ref_set)

            # Wrong packet count is reported BEFORE exporting any (possibly invalid) item.
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.encode_block([pkts[0], pkts[1], pkts[2], pkts[3], object()])
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.encode_block([object()])

            # Row shorter than S -> ServalInvalidSizeError.
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.encode_block([pkts[0][:-1], pkts[1], pkts[2], pkts[3]])
            # Source count != K -> ServalInvalidSizeError (matches C serval_c.cpp:1493!).
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.encode_block(pkts[:3])
            # Incremental add_source_packet STILL enforces exact S bytes!
            enc.reset(k, s)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.add_source_packet(0, padded_pkts[0])

        with serval.FountainDecoder(k, s) as dec:
            for i, p in enumerate(pkts):
                dec.add_packet(i, p)
            # Output count != K -> ServalInvalidSizeError (matches C serval_c.cpp:2167!).
            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.decode_into([bytearray(s) for _ in range(k - 1)])

    def test_decode_block_clean_state_on_all_failure_paths(self) -> None:
        k, s = 4, 16
        pkts = _make_packets(k, s, seed=21)
        ids = list(range(k))

        def assert_cleared(dec: serval.FountainDecoder) -> None:
            self.assertFalse(dec.can_decode)
            self.assertEqual(dec.received_count, 0)
            self.assertEqual(dec.last_regime, serval.FountainDecodeRegime.NONE)
            self.assertEqual(dec.num_threads, 2)

        def seed_populated(dec: serval.FountainDecoder) -> None:
            got = dec.decode_block(ids, pkts)
            self.assertEqual(got, pkts)
            self.assertTrue(dec.can_decode)
            self.assertEqual(dec.received_count, k)

        with serval.FountainDecoder(k, s, num_threads=2) as dec:
            # 1. decode_block: Python preflight errors + early C error + empty input
            seed_populated(dec)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                dec.decode_block([0, 1], [pkts[0]])
            assert_cleared(dec)

            seed_populated(dec)
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("must not allocate slab")):
                with self.assertRaises(serval.ServalInvalidSizeError):
                    dec.decode_block([0], [b"x"])  # Rejected BEFORE allocating K*S slab
            assert_cleared(dec)

            seed_populated(dec)
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("must not allocate slab")):
                with self.assertRaises(serval.ServalNeedMorePacketsError):
                    dec.decode_block([], [])
            assert_cleared(dec)

            seed_populated(dec)
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("must not allocate slab")):
                with self.assertRaises(serval.ServalNeedMorePacketsError):
                    dec.decode_block([0, 1], [pkts[0], pkts[1]])  # 0 < cnt < K: zero K*S alloc
            assert_cleared(dec)

            seed_populated(dec)
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("must not allocate slab")):
                with self.assertRaises(serval.ServalDuplicatePacketError):
                    dec.decode_block([0, 0], [pkts[0], pkts[0]])  # Duplicate beats NEED_MORE_PACKETS
            assert_cleared(dec)

            # Full-count (cnt == K) batch with a retained duplicate never reaches the K*S slab.
            seed_populated(dec)
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("must not allocate slab")):
                with self.assertRaises(serval.ServalDuplicatePacketError):
                    dec.decode_block([0, 0, 1, 2], [pkts[0], pkts[0], pkts[1], pkts[2]])
            assert_cleared(dec)

            # Non-power-of-two K=3 has invalid packet_id 0xFFFFFFFF -> ServalCapacityExceededError
            # rejected BEFORE allocating the K*S slab (and clears seeded live block state!).
            with serval.FountainDecoder(3, s) as dec3:
                dec3.add_packet(0, pkts[0])
                dec3.add_packet(1, pkts[1])
                with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("must not allocate slab")):
                    with self.assertRaises(serval.ServalCapacityExceededError):
                        dec3.decode_block([0xFFFFFFFF], [pkts[0]])
                self.assertEqual(dec3.received_count, 0)
                self.assertFalse(dec3.can_decode)

            # 2. decode_block_into: wrong output count, short output, read/write overlap
            seed_populated(dec)
            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.decode_block_into(ids, pkts, [bytearray(s) for _ in range(k - 1)])
            assert_cleared(dec)

            seed_populated(dec)
            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.decode_block_into(ids, pkts, [bytearray(s - 1)] + [bytearray(s) for _ in range(k - 1)])
            assert_cleared(dec)

            seed_populated(dec)
            shared = bytearray(pkts[0])
            with self.assertRaises(ValueError):
                dec.decode_block_into(ids, [shared, pkts[1], pkts[2], pkts[3]], [shared, bytearray(s), bytearray(s), bytearray(s)])
            assert_cleared(dec)

            # 3. decode_block_flat_into: mismatched packet_lens, read/write overlap
            flat_in = bytearray(b"".join(pkts))
            flat_out = bytearray(k * s)
            seed_populated(dec)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                dec.decode_block_flat_into(ids, flat_in, flat_out, packet_lens=[s, s])
            assert_cleared(dec)

            seed_populated(dec)
            with mock.patch.object(
                dec._state.lib,
                "serval_fountain_decoder_decode_block_contiguous",
                wraps=dec._state.lib.serval_fountain_decoder_decode_block_contiguous,
            ) as spy_flat:
                with self.assertRaises(ValueError) as ctx_flat:
                    dec.decode_block_flat_into(ids, flat_in, flat_in)
                self.assertNotIsInstance(ctx_flat.exception, serval.ServalError)
                self.assertEqual(spy_flat.call_count, 0)
            assert_cleared(dec)

            # Flat strides/extents are validated BEFORE any ctypes metadata allocation.
            seed_populated(dec)
            with mock.patch(
                "serval.fountain.alloc_ctypes_array",
                side_effect=AssertionError("must not allocate metadata"),
            ):
                with self.assertRaises(serval.ServalInvalidSizeError):
                    dec.decode_block_flat_into(list(range(k)) * 50_000, b"", bytearray())
                with self.assertRaises(serval.ServalInvalidSizeError):
                    dec.decode_block_flat_into(ids, flat_in, bytearray(k * s - 1))
                with self.assertRaises(serval.ServalInvalidSizeError):
                    dec.decode_block_flat_into(ids, flat_in[:-1], flat_out, in_row_stride=s)
                with self.assertRaises(serval.ServalCapacityExceededError):
                    with serval.FountainDecoder(3, s) as dec3b:
                        dec3b.decode_block_flat_into([0xFFFFFFFF], flat_in, flat_out)
            assert_cleared(dec)

            # Decoder remains 100% reusable via incremental add_packet + decode afterward!
            for pid, data in zip(ids, pkts):
                dec.add_packet(pid, data)
            self.assertEqual(dec.decode(), pkts)

            # Also verify surviving None slots vs lost None slot rejection.
            with serval.FountainEncoder(k, s) as enc:
                enc.encode_block(pkts)
                rep0 = enc.emit_repair(0)
            dec.reset(k, s)
            for i in range(k - 1):
                dec.add_packet(i, pkts[i])
            dec.add_packet(serval.fountain_repair_packet_id(k, 0), rep0)
            out_bufs: list[Optional[bytearray]] = [None, None, None, bytearray(s)]
            dec.decode_into(out_bufs)
            self.assertIsNotNone(out_bufs[3])
            self.assertEqual(bytes(out_bufs[3] or b""), pkts[3])
            with self.assertRaises(serval.ServalInvalidArgumentError):
                dec.decode_into([None, None, None, None])

    def test_one_shot_into_success_native_errors_and_single_clear_point(self) -> None:
        k, s = 4, 16
        pkts = _make_packets(k, s, seed=23)
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            rep0 = enc.emit_repair(0)
        rid0 = serval.fountain_repair_packet_id(k, 0)
        # Packet 2 is lost: received = sources {0, 1, 3} + repair 0.
        ids = [0, 1, 3, rid0]
        rows = [pkts[0], pkts[1], pkts[3], rep0]

        def seed(dec: serval.FountainDecoder) -> None:
            dec.reset(k, s)
            for i, p in enumerate(pkts):
                dec.add_packet(i, p)
            self.assertTrue(dec.can_decode)

        def assert_cleared(dec: serval.FountainDecoder) -> None:
            self.assertFalse(dec.can_decode)
            self.assertEqual(dec.received_count, 0)

        with serval.FountainDecoder(k, s, num_threads=2) as dec:
            # 1. Successful pointer-table one-shot decode with a known missing row.
            outs: list[Optional[bytearray]] = [None, None, bytearray(b"\xAA" * (s + 3)), None]
            dec.decode_block_into(ids, rows, outs)
            self.assertEqual(bytes(outs[2] or b"")[:s], pkts[2])
            self.assertEqual(bytes(outs[2] or b"")[s:], b"\xAA" * 3)
            self.assertTrue(dec.can_decode)

            # 2. Successful flat one-shot decode with independent strides + tail canary.
            in_stride, out_stride = 20, 24
            flat_in = bytearray(b"\x55" * (len(ids) * in_stride))
            lens = []
            for i, row in enumerate(rows):
                flat_in[i * in_stride : i * in_stride + len(row)] = row
                lens.append(len(row))
            flat_out = bytearray(b"\xCC" * ((k - 1) * out_stride + s + 5))
            dec.decode_block_flat_into(
                ids, flat_in, flat_out, in_row_stride=in_stride, out_row_stride=out_stride,
                packet_lens=lens,
            )
            for i in range(k):
                self.assertEqual(bytes(flat_out[i * out_stride : i * out_stride + s]), pkts[i])
                if i < k - 1:
                    self.assertEqual(
                        bytes(flat_out[i * out_stride + s : (i + 1) * out_stride]),
                        b"\xCC" * (out_stride - s),
                    )
            self.assertEqual(bytes(flat_out[(k - 1) * out_stride + s :]), b"\xCC" * 5)

            # 3. Native failures (reached past Python preflight) leave the decoder clean.
            seed(dec)
            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.decode_block_into(ids, [pkts[0], pkts[1], pkts[3][:-1], rep0], [None, None, bytearray(s), None])
            assert_cleared(dec)
            seed(dec)
            with self.assertRaises(serval.ServalDuplicatePacketError):
                dec.decode_block_into([0, 0, 1, 3], [pkts[0], pkts[0], pkts[1], pkts[3]], [None, None, bytearray(s), None])
            assert_cleared(dec)
            seed(dec)
            with self.assertRaises(serval.ServalDuplicatePacketError):
                dec.decode_block_flat_into([0, 0, 1, 3], b"".join([pkts[0], pkts[0], pkts[1], pkts[3]]), bytearray(k * s), in_row_stride=s)
            assert_cleared(dec)

            # 4. Zero packets: C clears and reports NEED_MORE_PACKETS before looking at outputs.
            seed(dec)
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                dec.decode_block_into([], [], [])
            assert_cleared(dec)
            seed(dec)
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                dec.decode_block_flat_into([], b"", bytearray())
            assert_cleared(dec)

            # 5. A caller iterator raising ServalClosedError from ANOTHER (closed) handle still
            #    clears this live decoder's block state.
            other = serval.FountainDecoder(k, s)
            other.close()
            for method in (
                lambda g: dec.decode_block(g, rows),
                lambda g: dec.decode_block_into(g, rows, [None] * k),
                lambda g: dec.decode_block_flat_into(g, b"", bytearray(k * s)),
            ):
                seed(dec)
                with self.assertRaises(serval.ServalClosedError):
                    method(other.source_count for _ in (0,))
                assert_cleared(dec)

            # 6. Clear path surfaces the fallback's ACTUAL status when it is not the expected
            #    NEED_MORE_PACKETS (chained from the primary validation error).
            seed(dec)
            real_db = dec._state.lib.serval_fountain_decoder_decode_block

            def fake_db(ptr: Any, ids_a: Any, p: Any, l: Any, cnt: int, o: Any, oc: int) -> int:
                if cnt == 0:
                    real_db(ptr, ids_a, p, l, cnt, o, oc)
                    return int(serval.Status.OUT_OF_MEMORY)
                return int(real_db(ptr, ids_a, p, l, cnt, o, oc))

            with mock.patch.object(dec._state.lib, "serval_fountain_decoder_decode_block", side_effect=fake_db):
                with self.assertRaises(serval.ServalOutOfMemoryError) as ctx_oom:
                    dec.decode_block([0, 1], [pkts[0]])
                self.assertIsInstance(ctx_oom.exception.__context__, serval.ServalInvalidArgumentError)
            assert_cleared(dec)

            # 7. Native one-shot errors are NOT cleared a second time by Python: a packet added by
            #    an output buffer's release hook (after C already emptied the decoder) survives.
            if sys.version_info >= (3, 12):
                hook_results: list[bool] = []
                _install_detect_lock(dec)  # A regression raises instead of deadlocking.

                class HookOut:
                    def __init__(self) -> None:
                        self.base = bytearray(s)

                    def __buffer__(self, flags: int) -> memoryview:
                        return memoryview(self.base)

                    def __release_buffer__(self, view: memoryview) -> None:
                        view.release()
                        hook_results.append(dec.add_packet(1, pkts[1]))

                seed(dec)
                with self.assertRaises(serval.ServalDuplicatePacketError):
                    dec.decode_block_into([0, 0, 3, rid0], [pkts[0], pkts[0], pkts[3], rep0], [None, None, HookOut(), None])
                self.assertEqual(hook_results, [True])
                self.assertEqual(dec.received_count, 1)

    def test_flat_into_and_transactional_reset(self) -> None:
        k, s = 8, 25
        pkts = _make_packets(k, s, seed=31)
        stride = 32
        src_flat = bytearray(k * stride)
        for i, p in enumerate(pkts):
            src_flat[i * stride : i * stride + s] = p

        with serval.FountainEncoder(k, s, num_threads=2) as enc:
            self.assertEqual(enc.num_threads, 2)
            enc.encode_block_flat(src_flat, row_stride=stride)

            self.assertEqual(enc.emit_repair_batch(0, 0), [])
            self.assertEqual(enc.emit_repair_batch_into(0, []), [])
            self.assertEqual(enc.emit_repair_batch_flat_into(0, 0, bytearray(32)), [])
            self.assertEqual(enc.emit_repair_set([]), [])
            self.assertEqual(enc.emit_repair_set_into([], []), [])
            self.assertEqual(enc.emit_repair_set_flat_into([], bytearray(32)), [])

            # Oversized count into tiny flat destination rejects immediately with ServalInvalidSizeError
            # BEFORE allocating huge metadata (allocator trapped)!
            with mock.patch(
                "serval.fountain.alloc_ctypes_array",
                side_effect=AssertionError("must not allocate metadata"),
            ):
                with self.assertRaises(serval.ServalInvalidSizeError):
                    enc.emit_repair_batch_flat_into(0, 100_000_000, bytearray(16))
                with self.assertRaises(serval.ServalInvalidSizeError):
                    enc.emit_repair_set_flat_into([0] * 100_000, bytearray(16))

            batch_flat = bytearray(b"\xA5" * (4 * 32 + 7))
            w_batch = enc.emit_repair_batch_flat_into(0, 4, batch_flat, row_stride=32)
            self.assertEqual(w_batch, [25, 25, 25, 25])
            for i in range(4):
                self.assertEqual(bytes(batch_flat[i * 32 : i * 32 + 25]), enc.emit_repair(i))
                self.assertEqual(bytes(batch_flat[i * 32 + 25 : (i + 1) * 32]), b"\xA5" * 7)
            self.assertEqual(bytes(batch_flat[4 * 32 :]), b"\xA5" * 7)

            set_idx = [0, 250, 70_000]
            set_flat = bytearray(b"\x5A" * (3 * 32 + 5))
            w_set = enc.emit_repair_set_flat_into(set_idx, set_flat, row_stride=32)
            self.assertEqual(w_set, [25, 28, 28])
            for i, (r_idx, w) in enumerate(zip(set_idx, w_set)):
                self.assertEqual(bytes(set_flat[i * 32 : i * 32 + w]), enc.emit_repair(r_idx))
                self.assertEqual(bytes(set_flat[i * 32 + w : (i + 1) * 32]), b"\x5A" * (32 - w))
            self.assertEqual(bytes(set_flat[3 * 32 :]), b"\x5A" * 5)

            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.reset(0, s)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.reset(k, s, num_threads=999)
            self.assertEqual(enc.source_count, k)
            self.assertEqual(enc.packet_bytes, s)
            self.assertEqual(enc.num_threads, 2)
            self.assertTrue(enc.finalized)

            enc.reset(6, 19)
            self.assertEqual(enc.source_count, 6)
            self.assertEqual(enc.packet_bytes, 19)
            self.assertEqual(enc.num_threads, 2)
            self.assertFalse(enc.finalized)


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
                "serval.stream.alloc_ctypes_array",
                side_effect=AssertionError("must not allocate metadata"),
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
    def test_mode1_asymmetric_threads_over_256kib(self) -> None:
        k, s = 512, 1409
        pkts = _make_packets(k, s, seed=77)
        # Verify all 512 source packets are pairwise distinct (no mod-256 repeat!).
        self.assertEqual(len(set(pkts)), k)
        flat = b"".join(pkts)
        r_indices = list(range(0, 200)) + [70_000 + i for i in range(56)]

        ref_repairs: list[bytes] | None = None
        for t_enc, t_dec in ((1, 4), (4, 1), (3, 7), (7, 3)):
            with serval.FountainEncoder(k, s, num_threads=t_enc) as enc:
                self.assertEqual(enc.num_threads, t_enc)
                enc.encode_block_flat(flat)
                reps = enc.emit_repair_set(r_indices)
            if ref_repairs is None:
                ref_repairs = reps
            else:
                self.assertEqual(reps, ref_repairs, f"Mode 1 wire divergence at T_enc={t_enc}")

            with serval.FountainDecoder(k, s, num_threads=t_dec) as dec:
                self.assertEqual(dec.num_threads, t_dec)
                for i in range(k - len(r_indices)):
                    dec.add_packet(i, pkts[i])
                for r_idx, rep in zip(r_indices, reps):
                    dec.add_packet(serval.fountain_repair_packet_id(k, r_idx), rep)
                self.assertEqual(bytes(dec.decode_flat()), flat)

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
        k, s = 4, 16
        raw_slab = bytearray(b"".join(_make_packets(k, s, seed=5)))
        ro_bytes = bytes(raw_slab)
        ro_mv = memoryview(ro_bytes)
        w_mv = memoryview(raw_slab)

        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block((ro_mv[i * s : (i + 1) * s] for i in range(k)))
            out_arr = array.array("I", [0] * (s // 4))
            written = enc.emit_repair_into(0, out_arr)
            self.assertEqual(written, s)
            self.assertEqual(out_arr.tobytes(), enc.emit_repair(0))

            with mmap.mmap(-1, s) as mm:
                w2 = enc.emit_repair_into(1, mm)
                self.assertEqual(w2, s)
                self.assertEqual(bytes(mm[:w2]), enc.emit_repair(1))

            enc.encode_block([w_mv[:s]] * k)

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
                with serval.FountainEncoder(2, 16) as enc:
                    _install_detect_lock(enc)
                    in_exp = ReentrantBuffer(lambda: enc.packet_bytes, 0x33)
                    out_exp = ReentrantBuffer(lambda: enc.packet_bytes, 0x00)
                    enc.add_source_packet(0, in_exp)
                    enc.add_source_packet(1, bytes([0x44] * 16))
                    enc.finalize_source()
                    outcome["written"] = enc.emit_repair_into(0, out_exp)
                    outcome["fountain"] = (in_exp, out_exp)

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
        self.assertEqual(outcome["written"], 16)
        self.assertEqual(outcome["s_written"], 16)
        self.assertEqual(outcome["seq"], 0)
        s_pop_exp = outcome["stream"][2]
        self.assertEqual(bytes(s_pop_exp._buf), bytes([0x55] * 16))
        for exp in (*outcome["fountain"], *outcome["stream"]):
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
        k, s = 4, 16
        pkts = _make_packets(k, s, seed=9)
        with serval.FountainEncoder(k, s) as enc, serval.FountainDecoder(k, s) as dec:
            enc.encode_block(pkts)
            reps = enc.emit_repair_batch(0, 2)

            with mock.patch.object(
                enc._state.lib,
                "serval_fountain_encoder_emit_repair_batch",
                wraps=enc._state.lib.serval_fountain_encoder_emit_repair_batch,
            ) as spy_emit:
                dup_buf = bytearray(s * 2)
                with self.assertRaises(ValueError) as ctx:
                    enc.emit_repair_batch_into(0, [dup_buf, dup_buf])
                self.assertNotIsInstance(ctx.exception, serval.ServalError)
                self.assertEqual(spy_emit.call_count, 0)

            with mock.patch.object(
                dec._state.lib,
                "serval_fountain_decoder_decode_block",
                wraps=dec._state.lib.serval_fountain_decoder_decode_block,
            ) as spy_dec:
                shared = bytearray(pkts[0])
                with self.assertRaises(ValueError) as ctx2:
                    dec.decode_block_into(
                        [0, 1, 4, 5],
                        [shared, pkts[1], reps[0], reps[1]],
                        [shared, bytearray(s), bytearray(s), bytearray(s)],
                    )
                self.assertNotIsInstance(ctx2.exception, serval.ServalError)
                # Only the zero-packet clean-state call may reach C; the real decode never does.
                self.assertEqual(
                    [c for c in spy_dec.call_args_list if c.args[4] != 0], []
                )

            # str / bare buffer / strided / read-only rejections (match the intended diagnostic)
            with self.assertRaises(TypeError):
                enc.add_source_packet(0, "a" * s)
            with self.assertRaisesRegex(TypeError, "must be a sequence of packet buffers"):
                enc.encode_block(b"x" * (k * s))
            with self.assertRaisesRegex(TypeError, "must be a sequence of packet buffers"):
                dec.decode_into(bytearray(k * s))
            strided = memoryview(bytearray(s * 2))[::2]
            try:
                with self.assertRaises(BufferError):
                    enc.add_source_packet(0, strided)
                with self.assertRaises(BufferError):
                    enc.emit_repair_into(0, strided)
            finally:
                strided.release()

            with self.assertRaises(TypeError):
                enc.emit_repair_into(0, b"")
            with self.assertRaises(TypeError):
                enc.emit_repair_into(0, bytes(s))
            ro_view = memoryview(bytearray(s)).toreadonly()
            try:
                with self.assertRaises(TypeError):
                    enc.emit_repair_into(0, ro_view)
            finally:
                ro_view.release()

            # Partial pin failure releases all earlier pinned exports (0 leaked pins!).
            good_buf = bytearray(s)
            with self.assertRaises(TypeError):
                enc.emit_repair_batch_into(0, [good_buf, "not_a_buffer"])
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
            # End-to-end: K=1 with the sole source surviving and a None output slot has NO
            # writable span, so a read-only fallback input is accepted.
            with serval.FountainDecoder(1, 1) as d1:
                d1.decode_block_into([0], [ro_src], [None])
                self.assertTrue(d1.can_decode)
                with self.assertRaises(ValueError):
                    d1.decode_block_into([0], [ro_src], [bytearray(1)])
        finally:
            _ffi._USE_CPYTHON_GETBUFFER = orig_flag
            ro_src.release()
            ro_c_mv.release()
            ro_mv.release()

    def test_closed_handles_fail_before_args_iterators_and_copy_rejected(self) -> None:
        enc = serval.FountainEncoder(4, 16)
        # Copy / deepcopy must be rejected on exclusively owned handles!
        with self.assertRaises(TypeError):
            copy.copy(enc)
        with self.assertRaises(TypeError):
            copy.deepcopy(enc)

        enc.close()
        self.assertTrue(enc.closed)
        enc.close()  # Idempotent

        # Closed handle must raise ServalClosedError BEFORE validating bad args or consuming generators!
        consumed = 0

        def tracking_gen() -> Any:
            nonlocal consumed
            for _ in range(4):
                consumed += 1
                yield bytes(16)

        with self.assertRaises(serval.ServalClosedError):
            enc.encode_block(tracking_gen())
        self.assertEqual(consumed, 0)
        with self.assertRaises(serval.ServalClosedError):
            enc.reset(0, 0)
        with self.assertRaises(serval.ServalClosedError):
            enc.emit_repair(-1)
        with self.assertRaises(serval.ServalClosedError):
            with enc:
                pass

        dec = serval.FountainDecoder(4, 16)
        dec.close()
        with self.assertRaises(serval.ServalClosedError):
            dec.decode_block([0], [])  # Must raise ServalClosedError, NOT ServalInvalidArgumentError!
        with self.assertRaises(serval.ServalClosedError):
            dec.decode_into(b"bad")  # Must raise ServalClosedError, NOT TypeError!
        with self.assertRaises(serval.ServalClosedError):
            dec.add_packet(-1, "bad")

        scfg = serval.StreamConfig(window_size=16, packet_bytes=16)
        senc = serval.StreamEncoder(scfg)
        senc.close()
        with self.assertRaises(serval.ServalClosedError):
            senc.reset("bad")  # type: ignore[arg-type]
        with self.assertRaises(serval.ServalClosedError):
            senc.add_source_packet(-1, "bad")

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
        with serval.FountainEncoder(2, 8) as live:
            st_before = live._state
            with self.assertRaises(TypeError):
                live.__init__(4, 16)  # type: ignore[misc]
            self.assertIs(live._state, st_before)
            self.assertEqual((live.source_count, live.packet_bytes), (2, 8))
        with serval.StreamDecoder(scfg) as live_s:
            with self.assertRaises(TypeError):
                live_s.__init__(scfg)  # type: ignore[misc]

    def test_reset_config_user_code_runs_outside_lock(self) -> None:
        holder: list[Any] = []

        class PeekConfig(serval.FountainConfig):
            def to_c(self) -> Any:
                # Reads a handle property: deadlocks if reset() converts under the handle lock.
                holder.append(holder[0].packet_bytes)
                return super().to_c()

        outcome: dict[str, Any] = {}

        def scenario() -> None:
            try:
                with serval.FountainEncoder(4, 16) as enc, serval.FountainDecoder(4, 16) as dec:
                    _install_detect_lock(enc)
                    _install_detect_lock(dec)
                    holder.append(enc)
                    enc.reset(2, 8, config=PeekConfig(num_threads=2))
                    holder[0] = dec
                    dec.reset(2, 8, config=PeekConfig(), num_threads=3)
                    outcome["enc"] = (enc.source_count, enc.packet_bytes, enc.num_threads)
                    outcome["dec"] = (dec.source_count, dec.packet_bytes, dec.num_threads)
            except BaseException as exc:
                outcome["error"] = exc

        worker = threading.Thread(target=scenario, daemon=True)
        worker.start()
        worker.join(timeout=30.0)
        self.assertFalse(worker.is_alive(), "reset() deadlocked running user config code")
        if "error" in outcome:
            raise outcome["error"]
        self.assertEqual(outcome["enc"], (2, 8, 2))
        self.assertEqual(outcome["dec"], (2, 8, 3))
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
            serval.fountain_domain_size(huge)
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
            serval.FountainEncoder.__init__,
            serval.FountainEncoder.reset,
            serval.FountainDecoder.decode_block_flat_into,
            serval.StreamDecoder.pop_recovered,
            serval.StreamDecoder.pop_recovered_into,
            serval.fountain_packet_tier,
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
            serval.FountainEncoder(EvilInt(1 << 40), 16)
        with self.assertRaises(ValueError):
            serval.FountainEncoder(EvilInt(-5), 16)

        with self.assertRaises(TypeError):
            serval.FountainEncoder(True, 16)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            serval.FountainEncoder(4, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            serval.FountainEncoder(-1, 16)
        with self.assertRaises(OverflowError):
            serval.FountainEncoder(1 << 32, 16)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.FountainEncoder(0, 16)
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.FountainEncoder(4, 0)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.FountainEncoder(4, 16, num_threads=129)

        with serval.FountainEncoder(4, 16) as enc:
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair(0)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_batch(0, 2)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.add_source_packet(0, bytes(15))
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.add_source_packet(0, b"")
            enc.encode_block(_make_packets(4, 16))
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc.emit_repair(serval.fountain_max_repair_count(4))
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc.emit_repair_batch(serval.fountain_max_repair_count(4) - 1, 2)
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc.emit_repair_set([0, serval.fountain_max_repair_count(4)])
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.emit_repair_into(0, bytearray(15))
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.emit_repair_into(0, bytearray())

        with serval.FountainDecoder(4, 16) as dec:
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                dec.decode()
            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.add_packet(0, bytes(15))
            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.add_packet(0, b"")

        with serval.StreamEncoder(serval.StreamConfig(window_size=16, packet_bytes=16)) as senc:
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                senc.emit_repair()
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                senc.emit_repair_batch(2)
            with self.assertRaises(ValueError):
                senc.add_source_packet(-1, bytes(16))
            with self.assertRaises(OverflowError):
                senc.add_source_packet(1 << 64, bytes(16))

    def test_multithreaded_parallel_handles_and_same_handle_close_race(self) -> None:
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                k, s = 32, 1024
                pkts = _make_packets(k, s, seed=tid)
                with serval.FountainEncoder(k, s) as enc, serval.FountainDecoder(k, s) as dec:
                    enc.encode_block(pkts)
                    reps = enc.emit_repair_batch(0, 16)
                    for i in range(16):
                        dec.add_packet(i, pkts[i])
                    for r, rep in enumerate(reps):
                        dec.add_packet(serval.fountain_repair_packet_id(k, r), rep)
                    got = dec.decode()  # Evaluated unconditionally (never inside `assert`).
                    if got != pkts:
                        raise AssertionError(f"worker {tid}: decode mismatch")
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
            enc = serval.FountainEncoder(16, 256)
            enc.encode_block(_make_packets(16, 256))
            barrier = threading.Barrier(4)
            race_errors: list[BaseException] = []

            def racer(idx: int) -> None:
                try:
                    barrier.wait()
                    if idx == 0:
                        enc.close()
                    else:
                        for j in range(16):
                            try:
                                enc.emit_repair(j)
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
        k, s = 1024, 8192
        slab = bytearray(os.urandom(k * s))
        mv = memoryview(slab)
        try:
            with serval.FountainEncoder(k, s, num_threads=4) as enc:
                enc.encode_block_flat(mv)
                rep_slab = bytearray(256 * s)
                written = enc.emit_repair_batch_flat_into(0, 256, rep_slab)
                self.assertEqual(written, [s] * 256)

            out_slab = bytearray(k * s)
            with serval.FountainDecoder(k, s, num_threads=2) as dec:
                for i in range(768):
                    dec.add_packet(i, mv[i * s : (i + 1) * s])
                rmv = memoryview(rep_slab)
                try:
                    for r in range(256):
                        dec.add_packet(
                            serval.fountain_repair_packet_id(k, r), rmv[r * s : (r + 1) * s]
                        )
                finally:
                    rmv.release()
                dec.decode_flat_into(out_slab)
            self.assertEqual(out_slab, slab)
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
    def test_retention_mirror_matches_native_duplicate_semantics(self) -> None:
        for k in (2, 4):
            s = 16
            pkts = _make_packets(k, s, seed=81 + k)
            with serval.FountainEncoder(k, s) as enc:
                enc.encode_block(pkts)
                reps = [enc.emit_repair(r) for r in range(6)]

            def row(pid: int) -> bytes:
                return pkts[pid] if pid < k else reps[pid - k]

            r = lambda i: k + i  # noqa: E731 - repair_idx -> packet_id
            cases = [
                list(range(k)) + [0],              # retained source dup after K distinct
                list(range(k)) + [r(0), r(0)],     # surplus repairs ignored: valid
                [0, 1, r(0), r(0)],                # valid at K=2 (surplus), dup at K=4 (retained)
                [r(1), r(0), r(1)],                # retained repair dup
                [r(1), r(2), r(0), r(2)] + list(range(k - 2)),  # evicted then ignored: valid
                [r(2), r(1), r(0)] + [r(2)],
            ]
            if k == 4:
                cases += [
                    [r(5), r(4), r(3), r(2), r(1), r(5)],        # 4 repairs, evict max, repeat evicted: valid
                    [r(5), r(4), r(3), r(2), r(1), r(5), r(1)],  # ... then retained dup
                    [r(5), r(4), r(3), r(2), 0, r(1), r(4)],     # source arrives after K repairs
                ]
            seen_cases = set()
            cases = [c for c in cases if not (tuple(c) in seen_cases or seen_cases.add(tuple(c)))]
            for ids in cases:
                rows = [row(p) for p in ids]
                # Native verdict via the flat API (Python does not pre-scan duplicates there).
                stride = serval.fountain_max_repair_wire_bytes(s)
                flat = bytearray(stride * len(ids))
                lens = []
                for i, b in enumerate(rows):
                    flat[i * stride : i * stride + len(b)] = b
                    lens.append(len(b))
                native_exc: Optional[type] = None
                with serval.FountainDecoder(k, s) as ndec:
                    try:
                        ndec.decode_block_flat_into(ids, flat, bytearray(k * s), packet_lens=lens)
                    except serval.ServalError as exc:
                        native_exc = type(exc)
                py_exc: Optional[type] = None
                with serval.FountainDecoder(k, s) as pdec:
                    with mock.patch("serval.fountain.alloc_bytearray", wraps=serval.fountain.alloc_bytearray) as spy_alloc:
                        try:
                            got = pdec.decode_block(ids, rows)
                            self.assertEqual(got, pkts)
                        except serval.ServalError as exc:
                            py_exc = type(exc)
                    if py_exc is serval.ServalDuplicatePacketError:
                        self.assertEqual(spy_alloc.call_count, 0, f"K={k} {ids}: slab allocated")
                self.assertEqual(py_exc, native_exc, f"K={k} ids={ids}")

    def test_one_shot_fault_injection_and_single_clear_per_api(self) -> None:
        k, s = 4, 16
        pkts = _make_packets(k, s, seed=91)
        ids = list(range(k))
        with serval.FountainDecoder(k, s, num_threads=2) as dec:
            lib = dec._state.lib

            def seed() -> None:
                dec.reset(k, s)
                for i, p in enumerate(pkts):
                    dec.add_packet(i, p)

            def cleared() -> bool:
                return dec.received_count == 0 and not dec.can_decode

            # 1. MemoryError constructing the output pin set (inside the locked region).
            real_bps = serval.fountain.BufferPinSet
            n_bps = [0]

            def flaky_bps() -> Any:
                n_bps[0] += 1
                if n_bps[0] == 2:
                    raise MemoryError("simulated BufferPinSet allocation failure")
                return real_bps()

            seed()
            with mock.patch("serval.fountain.BufferPinSet", side_effect=flaky_bps):
                with self.assertRaises(MemoryError):
                    dec.decode_block(ids, pkts)
            self.assertTrue(cleared())

            # 2. Interrupt on return from a SUCCESSFUL native call: cleared under the same lock.
            real_db = lib.serval_fountain_decoder_decode_block
            real_dbc = lib.serval_fountain_decoder_decode_block_contiguous

            def ki_after_db(*a: Any) -> int:
                real_db(*a)
                raise KeyboardInterrupt("interrupt on native return")

            def ki_after_dbc(*a: Any) -> int:
                real_dbc(*a)
                raise KeyboardInterrupt("interrupt on native return")

            for method, attr, fake in (
                (lambda: dec.decode_block(ids, pkts), "serval_fountain_decoder_decode_block", ki_after_db),
                (lambda: dec.decode_block_into(ids, pkts, [bytearray(s) for _ in range(k)]), "serval_fountain_decoder_decode_block", ki_after_db),
                (lambda: dec.decode_block_flat_into(ids, b"".join(pkts), bytearray(k * s), in_row_stride=s), "serval_fountain_decoder_decode_block_contiguous", ki_after_dbc),
            ):
                seed()
                with mock.patch.object(lib, attr, side_effect=fake):
                    with self.assertRaises(KeyboardInterrupt):
                        method()
                self.assertTrue(cleared())

            # 3. Native non-OK status: Python performs NO second (zero-count) clear, for all 3 APIs.
            for method, attr, real in (
                (lambda: dec.decode_block(ids, pkts), "serval_fountain_decoder_decode_block", real_db),
                (lambda: dec.decode_block_into(ids, pkts, [bytearray(s) for _ in range(k)]), "serval_fountain_decoder_decode_block", real_db),
                (lambda: dec.decode_block_flat_into(ids, b"".join(pkts), bytearray(k * s), in_row_stride=s), "serval_fountain_decoder_decode_block_contiguous", real_dbc),
            ):
                seed()
                zero_clears: list[int] = []

                native_counts: list[int] = []

                def failing_native(*a: Any, _real: Any = real) -> int:
                    count_arg = a[4] if attr == "serval_fountain_decoder_decode_block" else a[6]
                    native_counts.append(int(count_arg))
                    real_db(a[0], None, None, None, 0, None, 0)  # Emulate C's clean-on-error.
                    if count_arg == 0:
                        return int(serval.Status.NEED_MORE_PACKETS)
                    return int(serval.Status.INVALID_ARGUMENT)

                def counting_db(*a: Any) -> int:
                    if a[4] == 0:
                        zero_clears.append(1)
                    return int(real_db(*a))

                patches = [mock.patch.object(lib, attr, side_effect=failing_native)]
                if attr != "serval_fountain_decoder_decode_block":
                    patches.append(mock.patch.object(lib, "serval_fountain_decoder_decode_block", side_effect=counting_db))
                with patches[0]:
                    if len(patches) > 1:
                        with patches[1]:
                            with self.assertRaises(serval.ServalInvalidArgumentError):
                                method()
                    else:
                        with self.assertRaises(serval.ServalInvalidArgumentError):
                            method()
                self.assertEqual(zero_clears, [])
                self.assertEqual(native_counts, [k])  # Exactly one native call; no zero-count clear.
                self.assertTrue(cleared())

    def test_flat_used_span_overlap_zero_rows_and_early_out_check(self) -> None:
        with serval.FountainDecoder(1, 1) as dec:
            buf = bytearray(2)
            buf[0] = 0x5A
            mv = memoryview(buf)
            try:
                # Disjoint USED spans inside overlapping views: [0:1] read, [1:2] written.
                dec.decode_block_flat_into([0], mv[0:2], mv[1:2])
                self.assertEqual(buf[1], 0x5A)
                # Zero rows with overlapping nonempty views reports NEED_MORE_PACKETS.
                with self.assertRaises(serval.ServalNeedMorePacketsError):
                    dec.decode_block_flat_into([], mv, mv)
                # Overlapping USED spans are still rejected (Python-level ValueError).
                with self.assertRaises(ValueError):
                    dec.decode_block_flat_into([0], mv[0:2], mv[0:1])
            finally:
                mv.release()
        # The output extent is checked BEFORE pinning (and possibly copying) the input.
        with serval.FountainDecoder(4, 16) as dec4:
            with mock.patch.object(_ffi, "pin_readonly_buffer", side_effect=AssertionError("input pinned")):
                with self.assertRaises(serval.ServalInvalidSizeError):
                    dec4.decode_block_flat_into([0, 1, 2, 3], bytes(64), bytearray(10))

    def test_reset_cfg_subclass_del_and_reentrant_init_and_interrupted_create(self) -> None:
        holder: list[Any] = []

        class DelCfg(_ffi.CFountainConfig):
            def __del__(self) -> None:
                if holder:
                    holder.append(holder[0].packet_bytes)  # Would deadlock under the handle lock.

        class DelConfig(serval.FountainConfig):
            def to_c(self) -> Any:
                base = super().to_c()
                out = DelCfg()
                ctypes.memmove(ctypes.byref(out), ctypes.byref(base), ctypes.sizeof(base))
                return out

        outcome: dict[str, Any] = {}

        def scenario() -> None:
            try:
                enc = serval.FountainEncoder(4, 16, config=DelConfig())
                lk_enc = _install_detect_lock(enc)
                outcome["lk"] = lk_enc
                holder.append(enc)
                enc.reset(4, 16, num_threads=2)
                enc.reset(2, 8, config=DelConfig())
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
        self.assertGreaterEqual(len(holder), 2)  # The caller __del__ ran and its getter succeeded.
        self.assertTrue(all(v == 16 or v == 8 for v in holder[1:]))
        holder.clear()

        # Re-entrant initialization from a caller hook during the FIRST __init__ is rejected.
        target: list[Any] = []

        class ReentrantConfig(serval.FountainConfig):
            def to_c(self) -> Any:
                target[0].__init__(2, 8)  # Re-enter __init__ on the object under construction.
                return super().to_c()

        obj = serval.FountainEncoder.__new__(serval.FountainEncoder)
        target.append(obj)
        with self.assertRaises(TypeError):
            obj.__init__(4, 16, config=ReentrantConfig())  # type: ignore[misc]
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
        k, s = 4, 16
        pkts = _make_packets(k, s, seed=99)
        enc = serval.FountainEncoder(k, s)
        enc.encode_block(pkts)
        expected = enc.emit_repair(0)
        lk = _install_detect_lock(enc)
        lib = enc._state.lib
        real_emit = lib.serval_fountain_encoder_emit_repair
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
        t_emit = threading.Thread(target=lambda: results.append(enc.emit_repair(0)))
        t_close = threading.Thread(target=enc.close)
        with mock.patch.object(lib, "serval_fountain_encoder_emit_repair", side_effect=slow_emit):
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
        self.assertEqual(results, [expected])
        self.assertEqual(destroy_saw_release, [True])
        self.assertTrue(enc.closed)

        # Production getters on REAL encoders route to the library each handle was created with.
        class FakeServalLib:
            def __init__(self, tag: str, pb: int) -> None:
                self.path = f"fake-{tag}"
                self.pb = pb
                self.destroyed: list[int] = []

            def serval_fountain_config_default(self, ref: Any) -> None:
                return None

            def serval_fountain_encoder_create(self, k_: int, s_: int, cfg: Any, out_ref: Any) -> int:
                out_ref._obj.value = 0x8000 + self.pb
                return 0

            def serval_fountain_encoder_packet_bytes(self, ptr: Any) -> int:
                return self.pb

            def serval_fountain_encoder_destroy(self, ptr: Any) -> int:
                self.destroyed.append(int(ptr.value or 0))
                return 0

            def check(self, st: int, op: str) -> None:
                serval.errors.raise_for_status(st, op, "fake")

        lib_a, lib_b = FakeServalLib("A", 111), FakeServalLib("B", 222)
        with mock.patch.object(_ffi, "_default_lib", lib_a):
            enc_a = serval.FountainEncoder(4, 16)
        with mock.patch.object(_ffi, "_default_lib", lib_b):
            enc_b = serval.FountainEncoder(4, 16)
            self.assertEqual(enc_a.packet_bytes, 111)
            self.assertEqual(enc_b.packet_bytes, 222)
            enc_a.close()
            enc_b.close()
        self.assertEqual(lib_a.destroyed, [0x8000 + 111])
        self.assertEqual(lib_b.destroyed, [0x8000 + 222])

    def test_demo_regular_file_reader_fd_level_guards(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_ftd_fd", _PY_DIR / "file_transfer_demo.py")
        ftd = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(ftd)  # type: ignore[union-attr]
        real_fstat, real_read, real_open, real_close = os.fstat, os.read, os.open, os.close
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "in.bin"
            p.write_bytes(b"A" * 1000)
            opened: list[int] = []
            closed: list[int] = []

            def track_open(*a: Any, **kw: Any) -> int:
                fd = real_open(*a, **kw)
                opened.append(fd)
                return fd

            def track_close(fd: int) -> None:
                closed.append(fd)
                real_close(fd)

            # 1. Same-size mtime change between the two fstat calls is rejected (fd closed).
            calls = [0]

            def fstat_mtime_change(fd: int) -> Any:
                st = real_fstat(fd)
                calls[0] += 1
                if calls[0] == 2:
                    return type("St", (), {
                        "st_mode": st.st_mode, "st_size": st.st_size,
                        "st_mtime_ns": st.st_mtime_ns + 1, "st_dev": st.st_dev, "st_ino": st.st_ino,
                    })()
                return st

            with mock.patch.object(ftd.os, "open", side_effect=track_open), mock.patch.object(
                ftd.os, "close", side_effect=track_close
            ), mock.patch.object(ftd.os, "fstat", side_effect=fstat_mtime_change):
                with self.assertRaisesRegex(ValueError, "changed during read"):
                    ftd.read_regular_file(p)
            self.assertEqual(opened, closed)

            # 2. Growth past the fstat size is detected with a read ceiling of st_size + 1.
            requested: list[int] = []

            def fstat_small(fd: int) -> Any:
                st = real_fstat(fd)
                return type("St", (), {
                    "st_mode": st.st_mode, "st_size": 600, "st_mtime_ns": st.st_mtime_ns,
                    "st_dev": st.st_dev, "st_ino": st.st_ino,
                })()

            def spy_read(fd: int, n: int) -> bytes:
                requested.append(n)
                return real_read(fd, n)

            opened.clear()
            closed.clear()
            with mock.patch.object(ftd.os, "open", side_effect=track_open), mock.patch.object(
                ftd.os, "close", side_effect=track_close
            ), mock.patch.object(ftd.os, "fstat", side_effect=fstat_small), mock.patch.object(
                ftd.os, "read", side_effect=spy_read
            ):
                with self.assertRaisesRegex(ValueError, "changed during read"):
                    ftd.read_regular_file(p)
            self.assertEqual(sum(requested), 601)
            self.assertEqual(opened, closed)

            # 3. Atomic writer: no umask toggling, short staging names, set-ID bits never copied,
            #    and the anchored alias check rejects the input's own inode.
            data, ident = ftd.read_regular_file_with_identity(p)
            with mock.patch.object(ftd.os, "umask", side_effect=AssertionError("umask touched")):
                long_out = Path(td) / ("o" * (240 if sys.platform != "win32" else 64))
                ftd.write_file_atomic(long_out, data)
                self.assertEqual(long_out.read_bytes(), data)
                if hasattr(os, "chmod") and os.name == "posix":
                    os.chmod(long_out, 0o4755)
                    ftd.write_file_atomic(long_out, b"new")
                    self.assertEqual(stat_mode(long_out) & 0o7777, 0o755)
                with self.assertRaisesRegex(ValueError, "same file as --file"):
                    ftd.write_file_atomic(p, data, forbid_identity=ident)
            self.assertEqual(p.read_bytes(), data)
            self.assertEqual([x.name for x in Path(td).iterdir() if x.name.startswith(".srvtmp-")], [])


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
        obj = serval.FountainEncoder.__new__(serval.FountainEncoder)
        obj.__dict__["_init_reserved"] = object()
        with self.assertRaises(TypeError):
            obj.__init__(4, 16)  # type: ignore[misc]

    def test_fountain_reset_interrupt_marks_cfg_uncertain(self) -> None:
        with serval.FountainDecoder(4, 16) as dec:
            lib = dec._state.lib
            real = lib.serval_fountain_decoder_reset

            def ki_after(*a: Any) -> int:
                real(*a)
                raise KeyboardInterrupt("interrupt on native reset return")

            with mock.patch.object(lib, "serval_fountain_decoder_reset", side_effect=ki_after):
                with self.assertRaises(KeyboardInterrupt):
                    dec.reset(4, 16, config=serval.FountainConfig(num_threads=2))
            self.assertIsNone(dec._cfg)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                dec.reset(4, 16, num_threads=3)  # Partial merge refused: cache unknown.
            dec.reset(4, 16)  # NULL config (preserve native config) still works.
            dec.reset(4, 16, config=serval.FountainConfig(), num_threads=3)
            self.assertEqual(dec.num_threads, 3)
            self.assertIsNotNone(dec._cfg)
            # Known rejection restores the previous cache.
            before = dec._cfg
            with self.assertRaises(serval.ServalInvalidArgumentError):
                dec.reset(0, 16, config=serval.FountainConfig())
            self.assertIs(dec._cfg, before)

    def test_zero_row_decode_ignores_unused_arguments(self) -> None:
        def bad_iter() -> Any:
            raise RuntimeError("unused outputs iterator must not be consumed")
            yield  # pragma: no cover

        with serval.FountainDecoder(4, 16) as dec:
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                dec.decode_block_flat_into([], b"", bytearray(), packet_lens=(1,))
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                dec.decode_block_into([], [], bad_iter())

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

    def test_atomic_writer_private_stage_and_failed_replace(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_ftd_w", _PY_DIR / "file_transfer_demo.py")
        ftd = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(ftd)  # type: ignore[union-attr]
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "private.bin"
            dest.write_bytes(b"old-secret")
            if os.name == "posix":
                os.chmod(dest, 0o600)
            real_open = os.open
            stage_modes: list[int] = []

            def spy_open(path: Any, flags: int, mode: int = 0o777, *a: Any, **kw: Any) -> int:
                if str(path).startswith(ftd._STAGING_PREFIX) or ftd._STAGING_PREFIX in str(path):
                    stage_modes.append(mode)
                return real_open(path, flags, mode, *a, **kw)

            with mock.patch.object(ftd.os, "open", side_effect=spy_open):
                ftd.write_file_atomic(dest, b"new-secret")
            self.assertEqual(stage_modes, [0o600])  # Private stage when replacing an existing file.
            self.assertEqual(dest.read_bytes(), b"new-secret")
            if os.name == "posix":
                self.assertEqual(os.lstat(dest).st_mode & 0o7777, 0o600)

            # A failing os.replace after staging leaves the original intact and no stage behind.
            with mock.patch.object(ftd.os, "replace", side_effect=PermissionError(13, "denied")):
                with self.assertRaises(PermissionError):
                    ftd.write_file_atomic(dest, b"never-written")
            self.assertEqual(dest.read_bytes(), b"new-secret")
            self.assertEqual([x.name for x in Path(td).iterdir() if x.name.startswith(".srvtmp-")], [])


class TestRound5Hardening(unittest.TestCase):
    def test_config_copy_rejects_spoofed_class_and_validates_extent(self) -> None:
        class Tiny(ctypes.Structure):
            _fields_ = [("a", ctypes.c_uint8)]

            @property  # type: ignore[misc]
            def __class__(self) -> Any:  # noqa: D401 - spoofed for isinstance()
                return _ffi.CFountainConfig

        tiny = Tiny()
        self.assertIsInstance(tiny, _ffi.CFountainConfig)  # isinstance() IS fooled ...

        class SpoofFountain(serval.FountainConfig):
            def to_c(self) -> Any:
                return tiny

        with self.assertRaises(TypeError):  # ... but type()-based ancestry is not.
            serval.FountainEncoder(4, 16, config=SpoofFountain())

        class TinyStream(ctypes.Structure):
            _fields_ = [("a", ctypes.c_uint8)]

            @property  # type: ignore[misc]
            def __class__(self) -> Any:
                return _ffi.CStreamConfig

        class SpoofStream(serval.StreamConfig):
            def to_c(self) -> Any:
                return TinyStream()

        with self.assertRaises(TypeError):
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
        bare = serval.FountainEncoder.__new__(serval.FountainEncoder)
        self.assertTrue(bare.closed)
        bare.close()  # No AttributeError: nothing to release.
        with self.assertRaises(serval.ServalClosedError):
            bare.emit_repair(0)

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


class TestExampleAppsSubprocess(unittest.TestCase):
    def _run_script(
        self,
        script: str,
        extra_args: Optional[list[str]] = None,
        *,
        expect_rc: int = 0,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, str(_PY_DIR / script)] + (extra_args or [])
        env = os.environ.copy()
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

    def test_fountain_demo(self) -> None:
        proc = self._run_script("fountain_demo.py")
        self.assertIn("fountain_demo: PASS", proc.stdout)
        self.assertIn("100% bit-exact verified", proc.stdout)

    def test_stream_demo(self) -> None:
        proc = self._run_script("stream_demo.py")
        self.assertIn("stream_demo: PASS", proc.stdout)
        self.assertIn("100% bit-exact verified", proc.stdout)

    def test_file_transfer_demo_synthetic_real_files_and_cli_validation(self) -> None:
        proc = self._run_script("file_transfer_demo.py")
        self.assertIn("file_transfer_demo: PASS", proc.stdout)
        self.assertIn("SHA-256=", proc.stdout)

        # CLI validation: every invalid option exits 2 with a flag-specific diagnostic, BEFORE any
        # file I/O or payload generation (a bad flag wins over a nonexistent --file).
        cli_cases = [
            (["--size", "-5"], "--size must be >= 0"),
            (["--seed", "-1"], "--seed must be an integer in [0, 2^64 - 1]"),
            (["--loss-rate", "0.55", "--burst-len", "1"], "invalid channel parameters: --loss-rate"),
            (["--loss-rate", "nan"], "--loss-rate must be a finite number"),
            (["--loss-rate", "inf"], "--loss-rate must be a finite number"),
            (["--packet-bytes", "47", "--file", "/nonexistent/serval/in.bin"], "--packet-bytes must be an integer in [48, 16777216]"),
            (["--packet-bytes", str(2**64)], "--packet-bytes must be an integer in [48, 16777216]"),
            (["--window", "15"], "--window/--window-size must be an integer in [16, 16384]"),
            (["--window-size", "16385"], "--window/--window-size must be an integer in [16, 16384]"),
            (["--enc-threads", "129"], "--enc-threads must be an integer in [0, 128]"),
            (["--dec-threads", "-1"], "--dec-threads must be an integer in [0, 128]"),
            (["--burst-len", str(10**309)], "--burst-len must be an integer in [1, 1000000]"),
            (["--file", "/nonexistent/serval/in.bin"], "--file cannot be read:"),
            (["--file", os.devnull], "--file must be a regular file"),
        ]
        for argv, needle in cli_cases:
            proc_bad = self._run_script("file_transfer_demo.py", argv, expect_rc=2)
            self.assertIn(needle, proc_bad.stderr, f"{argv}: {proc_bad.stderr}")
            self.assertNotIn("Traceback", proc_bad.stderr)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # --out aliasing the input (incl. a hard link) is rejected and never truncates it.
            orig = os.urandom(5000)
            src = tmp / "src.bin"
            src.write_bytes(orig)
            hard = tmp / "hard.bin"
            os.link(src, hard)
            for alias in (src, hard):
                proc_alias = self._run_script(
                    "file_transfer_demo.py", ["--file", str(src), "--out", str(alias)], expect_rc=2
                )
                self.assertIn("--out must not refer to the same file as --file", proc_alias.stderr)
                self.assertEqual(src.read_bytes(), orig)
            proc_dir = self._run_script(
                "file_transfer_demo.py", ["--file", str(src), "--out", str(tmp)], expect_rc=2
            )
            self.assertIn("--out must be a regular file path", proc_dir.stderr)
            if hasattr(os, "symlink"):
                loop_out = tmp / "loop_out"
                try:
                    os.symlink(loop_out, loop_out)
                except OSError:
                    loop_out = None  # type: ignore[assignment]
                if loop_out is not None:
                    proc_loop = self._run_script(
                        "file_transfer_demo.py", ["--file", str(src), "--out", str(loop_out)], expect_rc=2
                    )
                    self.assertIn("--out", proc_loop.stderr)
                    self.assertNotIn("Traceback", proc_loop.stderr)
            # Unwritable --out directory: clean exit 2 with an --out diagnostic (no traceback).
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                ro_dir = tmp / "ro_dir"
                ro_dir.mkdir()
                os.chmod(ro_dir, 0o500)
                try:
                    proc_ro = self._run_script(
                        "file_transfer_demo.py",
                        ["--file", str(src), "--out", str(ro_dir / "out.bin")],
                        expect_rc=2,
                    )
                    self.assertIn("--out cannot be written:", proc_ro.stderr)
                    self.assertNotIn("Traceback", proc_ro.stderr)
                finally:
                    os.chmod(ro_dir, 0o700)
            if hasattr(os, "mkfifo"):
                fifo = tmp / "fifo"
                os.mkfifo(fifo)  # No writer: a blocking open would hang; must be rejected promptly.
                proc_fifo = self._run_script("file_transfer_demo.py", ["--file", str(fifo)], expect_rc=2)
                self.assertIn("--file must be a regular file", proc_fifo.stderr)

            for name, content in (("empty.bin", b""), ("sample.bin", os.urandom(73_421))):
                in_path = tmp / name
                out_path = tmp / f"out_{name}"
                in_path.write_bytes(content)
                proc2 = self._run_script(
                    "file_transfer_demo.py",
                    ["--file", str(in_path), "--out", str(out_path), "--window-size", "64"],
                )
                self.assertIn("file_transfer_demo: PASS", proc2.stdout)
                self.assertEqual(out_path.read_bytes(), content)
            leftovers = [p.name for p in tmp.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])  # Atomic writes leave no temp files behind.

    def test_file_transfer_demo_receiver_guards(self) -> None:
        # In-process checks of the demo's receiver-side guards (future / duplicate recoveries,
        # unrecoverable-before-window-exit) using the importable demo module.
        import importlib.util

        spec = importlib.util.spec_from_file_location("_ftd", _PY_DIR / "file_transfer_demo.py")
        self.assertIsNotNone(spec)
        ftd = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(ftd)  # type: ignore[union-attr]
        with self.assertRaises(ValueError):
            ftd.validate_transfer_config(
                packet_bytes=48, window_size=16, loss_rate=0.1, burst_len=10**400,
                seed=0, enc_threads=1, dec_threads=1,
            )
        payload = os.urandom(20_000)
        res = ftd.run_transfer(payload, packet_bytes=97, window_size=32, loss_rate=0.1, burst_len=4, seed=7)
        self.assertEqual(res["recovered_payload"], payload)

        # A recovery for a FUTURE sequence, or a duplicate of an already-delivered one, is
        # rejected (never silently overwritten).
        real_pop = serval.StreamDecoder.pop_recovered_into
        for fake_seq, pattern in ((5, r"recovered future sequence 5"), (0, r"duplicate recovery for sequence 0")):
            injected = [False]

            def fake_pop(self_dec: Any, out: Any, _seq: int = fake_seq, _inj: list[bool] = injected) -> Any:
                if not _inj[0]:
                    _inj[0] = True
                    return _seq
                return real_pop(self_dec, out)

            with mock.patch.object(serval.StreamDecoder, "pop_recovered_into", fake_pop):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    ftd.run_transfer(payload, packet_bytes=97, window_size=32, loss_rate=0.0, burst_len=4)
        # Total channel blackout (enter a burst once, never exit): the oldest missing packet becomes
        # unrecoverable and the demo fails immediately naming it, instead of streaming to the end.
        import itertools

        blackout = itertools.chain([0.0], itertools.repeat(0.9))
        with mock.patch.object(ftd.random.Random, "random", side_effect=lambda: next(blackout)):
            with self.assertRaisesRegex(RuntimeError, r"sequence 0 unrecoverable.*W=16.*at sequence 16"):
                ftd.run_transfer(os.urandom(40_000), packet_bytes=97, window_size=16, loss_rate=0.5, burst_len=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
