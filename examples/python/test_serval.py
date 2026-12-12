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

            # Full-count (cnt == K) batch with a retained duplicate: C reports it (the K*S
            # slab may be allocated first, since rows are validated natively, not in Python).
            seed_populated(dec)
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

            # Flat strides/output extents are validated BEFORE any ctypes metadata (cached or
            # not) is acquired; per-row ID/length/input-extent errors come from C itself.
            seed_populated(dec)
            with mock.patch(
                "serval.fountain.scratch_array",
                side_effect=AssertionError("must not acquire metadata"),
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
                "serval.fountain.scratch_array",
                side_effect=AssertionError("must not acquire metadata"),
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
                    if py_exc is not None and len(ids) < k:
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
        k, s = 8, 33
        pkts = _make_packets(k, s, seed=0xB3C1)
        wire = serval.fountain_max_repair_wire_bytes(s)
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            state = enc._state
            outs = [bytearray(wire) for _ in range(3)]
            self.assertEqual(enc.emit_repair_batch_into(0, outs), [s, s, s])
            first = state.scratch["out_addrs"][0]
            self.assertGreaterEqual(len(first), 3)
            enc.emit_repair_batch_into(5, outs)
            self.assertIs(state.scratch["out_addrs"][0], first)  # reused, no new array
            many = [bytearray(wire) for _ in range(200)]
            lens = enc.emit_repair_batch_into(0, many)
            grown = state.scratch["out_addrs"][0]
            self.assertIsNot(grown, first)
            self.assertGreaterEqual(len(grown), 200)
            for i in range(200):
                self.assertEqual(bytes(many[i][: lens[i]]), enc.emit_repair(i), i)
            # Shrinking count after growth: no stale entries leak into results.
            two = [bytearray(wire) for _ in range(2)]
            self.assertEqual(enc.emit_repair_batch_into(7, two), [s, s])
            self.assertEqual([bytes(b[:s]) for b in two], [enc.emit_repair(7), enc.emit_repair(8)])
            self.assertIs(state.scratch["out_addrs"][0], grown)
            # Huge one-off counts are never retained on the handle.
            with mock.patch.object(_ffi, "_SCRATCH_MAX_CACHED_ITEMS", 4):
                big = [bytearray(wire) for _ in range(300)]
                enc.emit_repair_batch_into(0, big)
                self.assertIs(state.scratch["out_addrs"][0], grown)
            enc.close()
            self.assertIsNone(state.scratch)
        with serval.FountainDecoder(k, s) as dec:
            ids = list(range(k))
            out = bytearray(k * s)
            dec.decode_block_flat_into(ids, b"".join(pkts), out, in_row_stride=s)
            ids_arr = dec._state.scratch["ids"][0]
            dec.decode_block_flat_into(ids, b"".join(pkts), out, in_row_stride=s)
            self.assertIs(dec._state.scratch["ids"][0], ids_arr)
            self.assertEqual(bytes(out), b"".join(pkts))

    def test_scratch_address_tables_hold_no_buffer_references(self) -> None:
        k, s = 4, 32
        pkts = _make_packets(k, s, seed=0xB3C2)
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            outs = [array.array("B", bytes(s)) for _ in range(5)]
            refs = [weakref_ref(o) for o in outs]
            enc.emit_repair_batch_into(0, outs)
            del outs
            gc.collect()
            self.assertTrue(all(r() is None for r in refs), "scratch retained caller buffers")
            # Exports are released: a bytearray output can be resized right after the call.
            ba = bytearray(s)
            enc.emit_repair_set_into([3], [ba])
            ba.extend(b"x")
            self.assertEqual(bytes(ba[:s]), enc.emit_repair(3))

    def test_decode_block_family_error_types_match_native(self) -> None:
        k, s = 3, 33
        wire = serval.fountain_max_repair_wire_bytes(s)
        pkts = _make_packets(k, s, seed=0xB3C3)
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            reps = [enc.emit_repair(r) for r in range(4)]
        row = lambda pid: pkts[pid] if pid < k else reps[pid - k]  # noqa: E731
        bad = 0xFFFFFFFF  # invalid for non-power-of-two K
        cases: list[tuple[list[int], list[bytes]]] = [
            ([0, 1, k + 0], [row(0), row(1), row(k)]),                  # valid
            ([0, 1, 2], [row(0) + b"\0" * (wire - s), row(1), row(2)]),  # padded source: valid
            ([0, 1], [row(0), row(1)]),                                   # NEED_MORE
            ([0, 0], [row(0), row(0)]),                                   # dup beats NEED_MORE
            ([0, 0, 1], [row(0), row(0), row(1)]),                        # dup at cnt == K
            ([k + 1, k + 0, k + 1], [row(k + 1), row(k), row(k + 1)]),    # retained repair dup
            ([0, 1, 2], [row(0)[:-1], row(1), row(2)]),                   # bad length
            ([0, bad], [row(0)[:-1], row(0)]),                            # row order: size first
            ([bad, 0], [row(0), row(0)[:-1]]),                            # row order: id first
            ([0, 1, 2, k + 0], [row(0), row(1), row(2), row(k)]),         # surplus repair: valid
        ]
        with serval.FountainDecoder(k, s) as raw, serval.FountainDecoder(k, s) as dec:
            lib = raw._state.lib
            for ids, rows in cases:
                with self.subTest(ids=ids, lens=[len(r) for r in rows]):
                    n = len(ids)
                    flat = bytearray(wire * n)
                    for i, r in enumerate(rows):
                        flat[i * wire : i * wire + len(r)] = r
                    lens = [len(r) for r in rows]
                    flat_c = (ctypes.c_uint8 * len(flat)).from_buffer(flat)
                    out_c = (ctypes.c_uint8 * (k * s))()
                    st = lib.serval_fountain_decoder_decode_block_contiguous(
                        raw._state.ptr, (ctypes.c_uint32 * n)(*ids),
                        ctypes.cast(flat_c, _ffi.U8_PTR), len(flat), wire,
                        (ctypes.c_size_t * n)(*lens), n,
                        ctypes.cast(out_c, _ffi.U8_PTR), k * s, s,
                    )
                    del flat_c
                    native = self._exc_type(lambda: lib.check(st, "raw"))
                    outs = [bytearray(s) for _ in range(k)]
                    got = {
                        "decode_block": self._exc_type(lambda: dec.decode_block(ids, rows)),
                        "decode_block_into": self._exc_type(lambda: dec.decode_block_into(ids, rows, outs)),
                        "decode_block_flat_into": self._exc_type(
                            lambda: dec.decode_block_flat_into(
                                ids, flat, bytearray(k * s), in_row_stride=wire, packet_lens=lens
                            )
                        ),
                    }
                    for api, exc in got.items():
                        self.assertIs(exc, native, f"{api}: {exc} != native {native}")
                    if native is None:
                        self.assertEqual([bytes(o) for o in outs], pkts)
                    else:
                        self.assertEqual(dec.received_count, 0)

    def test_decode_block_short_count_never_allocates_slab_and_overlap_precedence(self) -> None:
        k, s = 4, 32
        pkts = _make_packets(k, s, seed=0xB3C4)
        with serval.FountainDecoder(k, s) as dec:
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("slab")):
                for ids, rows, exc in (
                    ([0, 1, 2], pkts[:3], serval.ServalNeedMorePacketsError),
                    ([1, 1], [pkts[1], pkts[1]], serval.ServalDuplicatePacketError),
                    ([0], [pkts[0][:-1]], serval.ServalInvalidSizeError),
                ):
                    with self.assertRaises(exc):
                        dec.decode_block(ids, rows)
            # Overlapping in/out spans: an invalid row still reports its ServalError first,
            # a fully valid set raises the overlap ValueError without entering C.
            buf = bytearray(b"".join(pkts) + bytes(k * s))
            mv = memoryview(buf)
            with mock.patch.object(
                dec._state.lib, "serval_fountain_decoder_decode_block_contiguous",
                side_effect=AssertionError("must not enter C"),
            ):
                with self.assertRaises(serval.ServalInvalidSizeError):
                    dec.decode_block_flat_into(
                        list(range(k)), mv[: k * s], mv[s:], in_row_stride=s,
                        packet_lens=[s, s, s, s - 1],
                    )
                with self.assertRaises(ValueError) as ctx:
                    dec.decode_block_flat_into(list(range(k)), mv[: k * s], mv[s:], in_row_stride=s)
                self.assertNotIsInstance(ctx.exception, serval.ServalError)
            mv.release()
            # Non-overlapping, valid: decodes correctly after the rejected calls.
            out = bytearray(k * s)
            dec.decode_block_flat_into(list(range(k)), b"".join(pkts), out, in_row_stride=s)
            self.assertEqual(bytes(out), b"".join(pkts))

    def test_emit_repair_set_flat_into_parity_without_per_index_ffi(self) -> None:
        k, s = 3, 33
        wire = serval.fountain_max_repair_wire_bytes(s)
        pkts = _make_packets(k, s, seed=0xB3C5)
        t = serval.fountain_domain_size(k)
        hi = 256 - t + 44  # a Tier-16 index (wire = align_up(S, 4))
        max_rep = serval.fountain_max_repair_count(k)
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            lib = enc._state.lib
            self.assertEqual(serval.fountain_repair_wire_bytes_for_index(s, k, hi), wire)

            def native(idx: list[int], out_len: int, stride: int) -> Optional[type]:
                n = len(idx)
                out_c = (ctypes.c_uint8 * max(out_len, 1))()
                st = lib.serval_fountain_encoder_emit_repair_set_contiguous(
                    enc._state.ptr, (ctypes.c_uint32 * n)(*idx), n,
                    ctypes.cast(out_c, _ffi.U8_PTR), out_len, stride, (ctypes.c_size_t * n)(),
                )
                return self._exc_type(lambda: lib.check(st, "raw"))

            with mock.patch.object(
                lib, "serval_fountain_repair_wire_bytes_for_index",
                side_effect=AssertionError("per-index FFI"),
            ):
                for idx, out_len, stride in (
                    ([0, hi], 2 * s, s),           # Tier-16 row wider than stride
                    ([0, 1], 2 * s - 1, s),        # O(1) lower bound
                    ([0, hi], wire + wire - 1, wire),  # exact extent short by 1
                    ([0, max_rep], 4 * wire, 0),   # capacity
                    ([hi, max_rep], 2 * s, s),     # row 0 INVALID_SIZE before row 1 CAPACITY_EXCEEDED
                    ([0, max_rep], 2 * s, s),      # row 0 fits, row 1 CAPACITY_EXCEEDED
                    ([hi, 0], 2 * wire, 0),        # valid
                ):
                    with self.subTest(idx=idx, out_len=out_len, stride=stride):
                        exp = native(idx, out_len, stride)
                        got = self._exc_type(
                            lambda: enc.emit_repair_set_flat_into(idx, bytearray(out_len), row_stride=stride)
                        )
                        self.assertIs(got, exp)
                out = bytearray(2 * wire)
                lens = enc.emit_repair_set_flat_into([hi, 0], out)
            self.assertEqual(lens, [wire, s])
            self.assertEqual(bytes(out[:wire]), enc.emit_repair(hi))
            self.assertEqual(bytes(out[wire : wire + s]), enc.emit_repair(0))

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
        k, s = 4, 32
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(_make_packets(k, s, seed=0xB3C8))
            self.assertEqual(enc.emit_repair_set([EvilB(2), EvilA(3)]), [enc.emit_repair(2), enc.emit_repair(3)])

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
        k, s = 24, 40
        pkts = _make_packets(k, s, seed=0xB3CA)
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            reps = [enc.emit_repair(r) for r in range(6)]
            lost = [1, 5, 9, 13, 17, 21]
            ids = [i for i in range(k) if i not in lost] + [k + r for r in range(6)]
            rows = [pkts[i] for i in range(k) if i not in lost] + reps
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
                with serval.FountainDecoder(k, s) as dec:
                    dlib = dec._state.lib
                    with mock.patch.object(
                        dlib, "serval_fountain_decoder_decode_block",
                        side_effect=live_tables_spy(dlib.serval_fountain_decoder_decode_block),
                    ):
                        deleted.clear()
                        self.assertEqual(dec.decode_block(ids, rows), pkts)
                        deleted.clear()
                        outs0 = [bytearray(s) for _ in range(k)]
                        dec.decode_block_into(ids, rows, outs0)
                        self.assertEqual([bytes(o) for o in outs0], pkts)
                    for _ in range(3):
                        gc.collect()
                        self.assertEqual(dec.decode_block(ids, rows), pkts)
                        outs = [bytearray(s) for _ in range(k)]
                        dec.decode_block_into(ids, rows, outs)
                        self.assertEqual([bytes(o) for o in outs], pkts)
                        mid = [None if i not in lost else bytearray(s) for i in range(k)]
                        dec.decode_block_into(ids, rows, mid)
                        self.assertEqual([bytes(mid[i]) for i in lost], [pkts[i] for i in lost])
                    self.assertFalse(
                        any(len(v[0]) > 2 for v in (dec._state.scratch or {}).values()),
                        "oversized tables must not be cached",
                    )
                outs8 = [bytearray(s) for _ in range(8)]
                self.assertEqual(enc.emit_repair_batch_into(0, outs8), [s] * 8)
                self.assertEqual([bytes(o) for o in outs8], [enc.emit_repair(r) for r in range(8)])
                self.assertEqual(enc.emit_repair_set_into(list(range(8)), outs8), [s] * 8)
                enc2 = serval.FountainEncoder(k, s)
                with enc2:
                    enc2.encode_block(pkts)
                    self.assertEqual(enc2.emit_repair(3), enc.emit_repair(3))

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
    """Wave C-4 Track C4-6B: 168/168 C ABI v1 bindings, concurrency, framing, and BUG-35."""

    def test_all_168_c_abi_symbols_bound_with_explicit_signatures(self) -> None:
        import re

        lib = _ffi.get_library()
        declared = {name for name in dir(lib) if name.startswith("serval_")}
        bound = {
            name: getattr(lib, name)
            for name in declared
            if callable(getattr(lib, name))
        }
        self.assertGreaterEqual(len(bound), 166)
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
            self.assertGreaterEqual(len(exported), 166)
            self.assertEqual(exported - declared, set())
            for sym in exported:
                if hasattr(lib._cdll, sym):
                    self.assertIn(sym, bound, f"exported symbol {sym} not bound on ServalLib")
        # Exact signature check on the 2 optional Wave C-4.5 exports when present.
        set_v = lib.serval_stream_decoder_set_verify_wire_consistency
        get_v = lib.serval_stream_decoder_get_verify_wire_consistency
        self.assertEqual(set_v is None, get_v is None, "verify_wire_consistency pair must be atomic")
        if set_v is not None:
            self.assertEqual(list(set_v.argtypes), [ctypes.c_void_p, ctypes.c_uint8])
            self.assertIs(set_v.restype, ctypes.c_int32)
        if get_v is not None:
            self.assertEqual(list(get_v.argtypes), [ctypes.c_void_p])
            self.assertIs(get_v.restype, ctypes.c_int)

        # Verify all 7 C ABI struct sizes AND key field offsets match include/serval/serval_c.h.
        sz_t = ctypes.sizeof(ctypes.c_size_t)
        self.assertEqual(ctypes.sizeof(_ffi.CFountainConfig), 24)
        self.assertEqual(_ffi.CFountainConfig.num_threads.offset, 20)
        self.assertEqual(ctypes.sizeof(_ffi.CFountainDecodeStats), 40)
        self.assertEqual(_ffi.CFountainDecodeStats.max_coord.offset, 32)
        self.assertEqual(ctypes.sizeof(_ffi.CFountainPacketHeader), 16)
        self.assertEqual(_ffi.CFountainPacketHeader.payload_bytes.offset, 12)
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

        # Exact argtypes/restype spot-checks across core, Wave C-4/C-4.5, and Wave D exports.
        expected_sigs = {
            "serval_abi_version": ([], ctypes.c_uint32),
            "serval_thread_pool_create": ([ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
            "serval_thread_pool_destroy": ([ctypes.c_void_p], ctypes.c_int32),
            "serval_thread_pool_num_threads": ([ctypes.c_void_p], ctypes.c_uint32),
            "serval_fountain_encoder_cache_policy": ([ctypes.c_void_p, _ffi.U32_PTR], ctypes.c_int32),
            "serval_fountain_encoder_const_emit_scratch_bytes": (
                [ctypes.c_uint32, ctypes.c_size_t, ctypes.c_uint32],
                ctypes.c_size_t,
            ),
            "serval_fountain_decode_block_scratch_bytes": (
                [
                    ctypes.c_uint32,
                    ctypes.c_size_t,
                    ctypes.c_uint32,
                    ctypes.POINTER(_ffi.CFountainConfig),
                    ctypes.c_uint32,
                ],
                ctypes.c_size_t,
            ),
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

        # Wave D 32 additive exports: every group must be atomic (all-or-none), and every
        # symbol in each exported group has its exact argtypes/restype pinned independently.
        for group_name, group_syms in _ffi._ATOMIC_EXTENSION_GROUPS:
            present_n = sum(1 for s in group_syms if getattr(lib, s) is not None)
            self.assertIn(
                present_n,
                (0, len(group_syms)),
                f"extension group {group_name} partially bound ({present_n}/{len(group_syms)})",
            )

        c_void_p = ctypes.c_void_p
        c_void_pp = ctypes.POINTER(ctypes.c_void_p)
        c_int = ctypes.c_int
        c_int32 = ctypes.c_int32
        c_uint32 = ctypes.c_uint32
        c_size_t = ctypes.c_size_t
        c_char_p = ctypes.c_char_p
        c_cfg_p = ctypes.POINTER(_ffi.CFountainConfig)
        c_stats_p = ctypes.POINTER(_ffi.CFountainDecodeStats)

        wave_d_group_sigs: tuple[tuple[tuple[str, ...], dict[str, tuple[list[Any], Any]]], ...] = (
            (
                _ffi._EXT_FOUNTAIN_INCREMENTAL_REBASE,
                {
                    "serval_fountain_encoder_workspace_bytes_ex": (
                        [c_uint32, c_size_t, c_cfg_p, c_uint32, c_int],
                        c_size_t,
                    ),
                    "serval_fountain_encoder_create_ex": (
                        [c_uint32, c_size_t, c_cfg_p, c_uint32, c_int, c_void_p, c_void_pp],
                        c_int32,
                    ),
                    "serval_fountain_encoder_reset_ex": (
                        [c_void_p, c_uint32, c_size_t, c_cfg_p, c_uint32, c_int],
                        c_int32,
                    ),
                    "serval_fountain_encoder_incremental_epoch_rebase": ([c_void_p], c_int),
                },
            ),
            (
                _ffi._EXT_FOUNTAIN_RANDOM_REPAIR_INDEX,
                {
                    "serval_random_repair_index_mode_name": ([c_uint32], c_char_p),
                    "serval_fountain_random_repair_index_workspace_bytes": (
                        [c_uint32, c_size_t, c_uint32],
                        c_size_t,
                    ),
                    "serval_fountain_random_repair_index_init_scratch_bytes": (
                        [c_uint32, c_size_t, c_uint32, c_uint32],
                        c_size_t,
                    ),
                    "serval_fountain_random_repair_index_emit_scratch_bytes": (
                        [c_uint32, c_size_t, c_uint32, c_uint32],
                        c_size_t,
                    ),
                    "serval_fountain_random_repair_index_create": (
                        [c_void_p, c_uint32, c_void_p, c_void_p, c_size_t, c_void_pp],
                        c_int32,
                    ),
                    "serval_fountain_random_repair_index_destroy": ([c_void_p], c_int32),
                    "serval_fountain_random_repair_index_emit_repair": (
                        [
                            c_void_p,
                            c_uint32,
                            _ffi.U8_PTR,
                            c_size_t,
                            _ffi.SIZE_PTR,
                            c_void_p,
                            c_void_p,
                            c_size_t,
                        ],
                        c_int32,
                    ),
                    "serval_fountain_random_repair_index_source_count": ([c_void_p], c_uint32),
                    "serval_fountain_random_repair_index_domain_size": ([c_void_p], c_uint32),
                    "serval_fountain_random_repair_index_packet_bytes": ([c_void_p], c_size_t),
                    "serval_fountain_random_repair_index_mode": (
                        [c_void_p, _ffi.U32_PTR],
                        c_int32,
                    ),
                },
            ),
            (
                _ffi._EXT_FOUNTAIN_VERIFY_EXTRA,
                {
                    "serval_fountain_decoder_verify_extra_scratch_bytes": (
                        [c_uint32, c_size_t, c_cfg_p, c_uint32],
                        c_size_t,
                    ),
                    "serval_fountain_decoder_verify_extra_packet": (
                        [
                            c_void_p,
                            c_uint32,
                            _ffi.U8_PTR,
                            c_size_t,
                            _ffi.INT_PTR,
                            c_void_p,
                            c_void_p,
                            c_size_t,
                        ],
                        c_int32,
                    ),
                },
            ),
            (
                _ffi._EXT_FOUNTAIN_DECODE_PLAN,
                {
                    "serval_fountain_decode_plan_workspace_bytes": (
                        [c_uint32, _ffi.U32_PTR, c_uint32, c_cfg_p],
                        c_size_t,
                    ),
                    "serval_fountain_decode_plan_init_scratch_bytes": (
                        [c_uint32, _ffi.U32_PTR, c_uint32, c_cfg_p, c_uint32],
                        c_size_t,
                    ),
                    "serval_fountain_decode_plan_stripe_scratch_bytes": (
                        [c_uint32, c_size_t, c_uint32, c_cfg_p, c_uint32],
                        c_size_t,
                    ),
                    "serval_fountain_decode_plan_plan_stripe_scratch_bytes": (
                        [c_void_p, c_size_t, c_uint32],
                        c_size_t,
                    ),
                    "serval_fountain_decode_plan_create": (
                        [
                            c_uint32,
                            _ffi.U32_PTR,
                            c_uint32,
                            c_cfg_p,
                            c_void_p,
                            c_void_p,
                            c_size_t,
                            c_void_pp,
                        ],
                        c_int32,
                    ),
                    "serval_fountain_decode_plan_destroy": ([c_void_p], c_int32),
                    "serval_fountain_decode_plan_decode_stripe": (
                        [
                            c_void_p,
                            c_size_t,
                            _ffi.U8_PTR_PTR,
                            _ffi.SIZE_PTR,
                            c_uint32,
                            _ffi.U8_PTR_PTR,
                            c_uint32,
                            c_void_p,
                            c_void_p,
                            c_size_t,
                            c_stats_p,
                        ],
                        c_int32,
                    ),
                    "serval_fountain_decode_plan_decode_stripe_contiguous": (
                        [
                            c_void_p,
                            c_size_t,
                            _ffi.U8_PTR,
                            c_size_t,
                            c_size_t,
                            _ffi.SIZE_PTR,
                            c_uint32,
                            _ffi.U8_PTR,
                            c_size_t,
                            c_size_t,
                            c_void_p,
                            c_void_p,
                            c_size_t,
                            c_stats_p,
                        ],
                        c_int32,
                    ),
                    "serval_fountain_decode_plan_source_count": ([c_void_p], c_uint32),
                    "serval_fountain_decode_plan_domain_size": ([c_void_p], c_uint32),
                    "serval_fountain_decode_plan_input_packet_count": ([c_void_p], c_uint32),
                    "serval_fountain_decode_plan_lost_source_count": ([c_void_p], c_uint32),
                    "serval_fountain_decode_plan_dense_block_count": ([c_void_p], c_uint32),
                    "serval_fountain_decode_plan_sparse_repair_count": ([c_void_p], c_uint32),
                    "serval_fountain_decode_plan_active_tier": ([c_void_p], c_uint32),
                },
            ),
        )
        wave_d_present_total = 0
        for group_syms, group_sig_map in wave_d_group_sigs:
            self.assertEqual(set(group_sig_map.keys()), set(group_syms))
            if _ffi.has_extension_group(lib, group_syms):
                wave_d_present_total += len(group_syms)
                for sym, (exp_args, exp_res) in group_sig_map.items():
                    fn = getattr(lib, sym)
                    self.assertIsNotNone(fn, f"{sym} missing on Wave D library")
                    self.assertEqual(list(fn.argtypes), exp_args, f"{sym} argtypes mismatch")
                    self.assertIs(fn.restype, exp_res, f"{sym} restype mismatch")
        if wave_d_present_total == 32:
            self.assertEqual(len(bound), 200)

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

        uninit = serval.ThreadPool.__new__(serval.ThreadPool)
        self.assertTrue(uninit.closed)
        uninit.close()
        with self.assertRaises(serval.ServalClosedError):
            _ = uninit.num_threads
        with self.assertRaises(serval.ServalClosedError):
            serval.FountainEncoder(4, 32, pool=uninit)
        with self.assertRaises(TypeError):
            serval.FountainEncoder(4, 32, pool="bad")  # type: ignore[arg-type]

        # Attach one shared ThreadPool(4) across all 4 codec handles, then close pool early!
        pool = serval.ThreadPool(4)
        self.assertEqual(pool.num_threads, 4)
        k, s = 16, 65
        pkts = _make_packets(k, s, seed=0xC401)
        scfg = serval.StreamConfig(window_size=32, packet_bytes=48, num_threads=1)
        spkts = _make_packets(32, 48, seed=0xC402)
        enc = serval.FountainEncoder(k, s, num_threads=1, pool=pool)
        dec = serval.FountainDecoder(k, s, num_threads=1, pool=pool)
        senc = serval.StreamEncoder(scfg, pool=pool)
        sdec = serval.StreamDecoder(scfg, pool=pool)
        with enc, dec, senc, sdec:
            self.assertEqual(enc.num_threads, 4)
            self.assertEqual(dec.num_threads, 4)
            self.assertEqual(senc.num_threads, 4)
            self.assertEqual(sdec.num_threads, 4)

            # Closing the Python ThreadPool wrapper while attached handles live MUST be safe.
            pool.close()
            self.assertTrue(pool.closed)
            pool.close()  # Idempotent.
            with self.assertRaises(serval.ServalClosedError):
                _ = pool.num_threads
            with self.assertRaises(serval.ServalClosedError):
                serval.FountainDecoder(k, s, pool=pool)

            # All 4 attached handles continue operating bit-exact (including across reset()).
            enc.encode_block(pkts)
            reps = enc.emit_repair_batch(0, 6)
            ids = list(range(6, k)) + [serval.fountain_repair_packet_id(k, r) for r in range(6)]
            self.assertEqual(dec.decode_block(ids, pkts[6:] + reps), pkts)
            enc.reset(k, s)
            dec.reset(k, s)
            self.assertEqual(enc.num_threads, 4)
            self.assertEqual(dec.num_threads, 4)
            enc.encode_block(pkts)
            self.assertEqual(dec.decode_block(ids, pkts[6:] + enc.emit_repair_batch(0, 6)), pkts)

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
                    serval.FountainEncoder(4, 32, pool=p_real)
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    serval.fountain_decode_block(4, 32, [0, 1, 2, 3], _make_packets(4, 32), pool=p_real)

    def test_fountain_cache_policies_sizing_and_transactional_reset(self) -> None:
        ws_full = serval.fountain_encoder_workspace_bytes(
            1024, 1408, cache_policy=serval.FountainCachePolicy.FULL
        )
        ws_nodfs = serval.fountain_encoder_workspace_bytes(
            1024, 1408, cache_policy=serval.FountainCachePolicy.NO_DFS
        )
        ws_min = serval.fountain_encoder_workspace_bytes(
            1024, 1408, cache_policy=serval.FountainCachePolicy.MINIMAL
        )
        self.assertGreater(ws_full, ws_nodfs)
        self.assertGreater(ws_nodfs, ws_min)
        self.assertGreater(ws_min, 0)
        for pol in serval.FountainCachePolicy:
            sc = serval.fountain_encoder_emit_scratch_bytes(
                1024, 1408, max_threads=4, cache_policy=pol
            )
            self.assertGreater(sc, 0)
        self.assertEqual(serval.fountain_encoder_workspace_bytes(0, 1408), 0)
        self.assertEqual(serval.fountain_encoder_workspace_bytes(16, 1408, cache_policy=99), 0)
        self.assertEqual(
            serval.fountain_encoder_workspace_bytes(
                16, 1408, config=serval.FountainConfig(num_threads=999)
            ),
            0,
        )
        self.assertEqual(serval.fountain_encoder_emit_scratch_bytes(0, 1408), 0)
        self.assertEqual(serval.fountain_encoder_emit_scratch_bytes(16, 1408, cache_policy=99), 0)
        with self.assertRaises(TypeError):
            serval.fountain_encoder_workspace_bytes(16, 64, config="bad")  # type: ignore[arg-type]

        # Bit-exact repair parity across FULL / NO_DFS / MINIMAL and across Tier 1 / 2 / 3.
        k, s = 12, 33
        pkts = _make_packets(k, s, seed=0xC403)
        probe_indices = [0, 5, 240, 300, 70_000]
        ref_reps: Optional[list[bytes]] = None
        for pol in serval.FountainCachePolicy:
            with serval.FountainEncoder(k, s, cache_policy=pol) as enc:
                self.assertEqual(enc.cache_policy, pol)
                enc.encode_block(pkts)
                reps = [enc.emit_repair(r) for r in probe_indices]
                if ref_reps is None:
                    ref_reps = reps
                else:
                    self.assertEqual(reps, ref_reps, f"policy={pol}")

        # Transactional reset_with_policy + preserving policy when cache_policy=None.
        with serval.ThreadPool(2) as pool:
            with serval.FountainEncoder(
                k, s, cache_policy=serval.FountainCachePolicy.NO_DFS, pool=pool
            ) as enc:
                self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)
                self.assertEqual(enc.num_threads, 2)
                enc.encode_block(pkts)
                # Failed reset with invalid policy or invalid k keeps prior state & policy intact.
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    enc.reset(k, s, cache_policy=99)
                self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)
                self.assertTrue(enc.finalized)
                self.assertEqual([enc.emit_repair(r) for r in probe_indices], ref_reps)

                # Reset without cache_policy preserves NO_DFS.
                enc.reset(k, s)
                self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)

                # Reset switching policy NO_DFS -> MINIMAL -> FULL works bit-exact.
                enc.reset(k, s, cache_policy=serval.FountainCachePolicy.MINIMAL)
                self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.MINIMAL)
                enc.encode_block(pkts)
                self.assertEqual([enc.emit_repair(r) for r in probe_indices], ref_reps)

                enc.reset(k, s, cache_policy=serval.FountainCachePolicy.FULL)
                self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.FULL)
                enc.encode_block(pkts)
                self.assertEqual([enc.emit_repair(r) for r in probe_indices], ref_reps)

    def test_fountain_const_emit_all_variants_scratch_errors_and_concurrency(self) -> None:
        k, s = 12, 33  # odd S: Tier 1 = 33 B, Tier 2/3 = 36 B
        wire = serval.fountain_max_repair_wire_bytes(s)
        pkts = _make_packets(k, s, seed=0xC404)
        t = serval.fountain_domain_size(k)
        # Cross-tier indices: Tier 1 (0, 5) + Tier 2 (256 - t + 10) + Tier 3 (70_000)
        hi_t2 = 256 - t + 10
        sparse = [70_000, 0, hi_t2, 5, 0]  # unsorted, cross-tier, duplicate

        # Sizing helpers sanity + invalid returns 0.
        sc_one = serval.fountain_encoder_const_emit_scratch_bytes(k, s, max_threads=1)
        sc_batch = serval.fountain_encoder_const_emit_batch_scratch_bytes(k, s, 6, max_threads=4)
        sc_set = serval.fountain_encoder_const_emit_set_scratch_bytes(k, s, len(sparse), max_threads=4)
        self.assertGreaterEqual(sc_one, 64)
        self.assertGreaterEqual(sc_batch, 64)
        self.assertGreater(sc_set, 0)
        self.assertEqual(serval.fountain_encoder_const_emit_set_scratch_bytes(k, s, 0), 0)
        self.assertEqual(serval.fountain_encoder_const_emit_scratch_bytes(0, s), 0)

        with serval.FountainEncoder(k, s) as enc, serval.ThreadPool(4) as pool:
            # Unfinalized errors (including count == 0).
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_const(0)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_into_const(0, bytearray(wire))
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_batch_const(0, 0)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_batch_into_const(0, [])
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_batch_flat_into_const(0, 0, bytearray(wire))
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_set_const([])
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_set_into_const([], [])
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.emit_repair_set_flat_into_const([], bytearray(wire))

            enc.encode_block(pkts)
            # Zero-mutation baseline: capture emitted_repairs & active_tier before const calls.
            self.assertEqual(enc.emitted_repairs, 0)
            base_tier = enc.active_tier

            # Unaligned caller scratch slices + None scratch + pool/no-pool.
            sc1_raw = bytearray(sc_one + 13)
            sc1_unaligned = memoryview(sc1_raw)[5 : 5 + sc_one]
            scb_raw = bytearray(sc_batch + 17)
            scb_unaligned = memoryview(scb_raw)[3 : 3 + sc_batch]
            scs_raw = bytearray(sc_set + 19)
            scs_unaligned = memoryview(scs_raw)[7 : 7 + sc_set]

            # 1. Single const (alloc + into), across Tier 1 & Tier 3.
            r0_c = enc.emit_repair_const(0, scratch=sc1_unaligned)
            r3_c = enc.emit_repair_const(70_000, scratch=None)
            self.assertEqual(len(r0_c), s)
            self.assertEqual(len(r3_c), wire)
            out1 = bytearray(wire)
            self.assertEqual(enc.emit_repair_into_const(0, out1, scratch=sc1_unaligned), s)
            self.assertEqual(bytes(out1[:s]), r0_c)
            self.assertEqual(enc.emit_repair_into_const(70_000, out1, scratch=None), wire)
            self.assertEqual(bytes(out1[:wire]), r3_c)

            # 2. Batch const (alloc + into + flat_into), crossing Tier 1 -> Tier 2 boundary!
            b_start = 256 - t - 3
            b_cnt = 6
            b_alloc = enc.emit_repair_batch_const(b_start, b_cnt, pool=pool, scratch=scb_unaligned)
            self.assertEqual([len(x) for x in b_alloc], [s, s, s, wire, wire, wire])
            b_outs = [bytearray(wire) for _ in range(b_cnt)]
            b_lens = enc.emit_repair_batch_into_const(b_start, b_outs, pool=pool, scratch=scb_unaligned)
            self.assertEqual(b_lens, [len(x) for x in b_alloc])
            self.assertEqual([bytes(o[:n]) for o, n in zip(b_outs, b_lens)], b_alloc)
            b_flat = bytearray(b_cnt * 40)
            bf_lens = enc.emit_repair_batch_flat_into_const(
                b_start, b_cnt, b_flat, row_stride=40, pool=pool, scratch=scb_unaligned
            )
            self.assertEqual(bf_lens, b_lens)
            self.assertEqual([bytes(b_flat[i * 40 : i * 40 + bf_lens[i]]) for i in range(b_cnt)], b_alloc)

            # 3. Set const (alloc + into + flat_into).
            s_alloc = enc.emit_repair_set_const(sparse, pool=pool, scratch=scs_unaligned)
            s_outs = [bytearray(wire) for _ in sparse]
            s_lens = enc.emit_repair_set_into_const(sparse, s_outs, pool=pool, scratch=scs_unaligned)
            self.assertEqual([bytes(o[:n]) for o, n in zip(s_outs, s_lens)], s_alloc)
            s_flat = bytearray(len(sparse) * 44)
            sf_lens = enc.emit_repair_set_flat_into_const(
                sparse, s_flat, row_stride=44, pool=pool, scratch=scs_unaligned
            )
            self.assertEqual(sf_lens, s_lens)
            self.assertEqual(
                [bytes(s_flat[i * 44 : i * 44 + sf_lens[i]]) for i in range(len(sparse))],
                s_alloc,
            )

            # Count == 0 succeeds cleanly on finalized encoder.
            self.assertEqual(enc.emit_repair_batch_const(0, 0, pool=pool, scratch=scb_unaligned), [])
            self.assertEqual(enc.emit_repair_batch_into_const(0, [], pool=pool), [])
            self.assertEqual(enc.emit_repair_batch_flat_into_const(0, 0, bytearray(1), pool=pool), [])
            self.assertEqual(enc.emit_repair_set_const([], pool=pool), [])
            self.assertEqual(enc.emit_repair_set_into_const([], [], pool=pool), [])
            self.assertEqual(enc.emit_repair_set_flat_into_const([], bytearray(1), pool=pool), [])

            # ZERO encoder mutation across ALL const calls (even after Tier-3 emit!).
            self.assertEqual(enc.emitted_repairs, 0)
            self.assertEqual(enc.active_tier, base_tier)

            # Error cases: empty scratch, read-only scratch, scratch overlapping out, bad idx/size.
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                enc.emit_repair_into_const(0, bytearray(wire), scratch=bytearray())
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                enc.emit_repair_batch_const(0, 2, scratch=bytearray(8))
            with self.assertRaises(TypeError):
                enc.emit_repair_into_const(0, bytearray(wire), scratch=bytes(sc_one))
            shared_buf = bytearray(max(wire, sc_one))
            with self.assertRaises(ValueError):
                enc.emit_repair_into_const(0, shared_buf, scratch=shared_buf)
            with self.assertRaises(ValueError):
                enc.emit_repair_batch_flat_into_const(0, 2, shared_buf, scratch=shared_buf)
            with self.assertRaises(ValueError):
                enc.emit_repair_set_flat_into_const([0, 1], shared_buf, scratch=shared_buf)
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc.emit_repair_const(serval.fountain_max_repair_count(k))
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc.emit_repair_into_const(hi_t2, bytearray(s))  # Tier 2 needs align_up(33, 4)=36
            with mock.patch("serval.fountain.alloc_ctypes_array", side_effect=AssertionError("alloc")):
                with self.assertRaises(serval.ServalInvalidSizeError):
                    enc.emit_repair_batch_flat_into_const(0, 100_000_000, bytearray(16))
                with self.assertRaises(serval.ServalInvalidSizeError):
                    enc.emit_repair_set_flat_into_const([0] * 100_000, bytearray(16))

            # Compare bit-exact against mutable emit_repair* (after checking zero mutation!).
            self.assertEqual(enc.emit_repair(0), r0_c)
            self.assertEqual(enc.emit_repair(70_000), r3_c)
            self.assertEqual(enc.emit_repair_batch(b_start, b_cnt), b_alloc)
            self.assertEqual(enc.emit_repair_set(sparse), s_alloc)

            # Release views before closing.
            sc1_unaligned.release()
            scb_unaligned.release()
            scs_unaligned.release()

            # 4. True multi-threaded concurrency on ONE finalized encoder + shared ThreadPool!
            #    Also prove two threads enter shared_lock simultaneously (not serialized).
            entered = threading.Barrier(2, timeout=5.0)
            real_emit = enc._state.lib.serval_fountain_encoder_emit_repair_const

            def concurrent_probe(*a: Any) -> int:
                entered.wait()
                return int(real_emit(*a))

            errs_probe: list[BaseException] = []
            with mock.patch.object(
                enc._state.lib, "serval_fountain_encoder_emit_repair_const", side_effect=concurrent_probe
            ):
                def run_probe() -> None:
                    try:
                        self.assertEqual(enc.emit_repair_const(0), r0_c)
                    except BaseException as exc:
                        errs_probe.append(exc)

                t1 = threading.Thread(target=run_probe)
                t2 = threading.Thread(target=run_probe)
                t1.start()
                t2.start()
                t1.join(timeout=10.0)
                t2.join(timeout=10.0)
                self.assertFalse(t1.is_alive(), "concurrent_probe t1 hung")
                self.assertFalse(t2.is_alive(), "concurrent_probe t2 hung")
            self.assertEqual(errs_probe, [], "const emit serialized instead of running concurrently")

            # 8-thread stress across const single/batch/set + properties with shared pool.
            n_threads = 8
            start_bar = threading.Barrier(n_threads, timeout=10.0)
            stress_errs: list[BaseException] = []

            def stress_worker(tid: int) -> None:
                try:
                    sc_local = bytearray(max(sc_one, sc_batch, sc_set))
                    start_bar.wait()
                    for rnd in range(8):
                        if (tid + rnd) % 3 == 0:
                            self.assertEqual(enc.emit_repair_const(0, scratch=sc_local), r0_c)
                        elif (tid + rnd) % 3 == 1:
                            self.assertEqual(
                                enc.emit_repair_batch_const(b_start, b_cnt, pool=pool, scratch=sc_local),
                                b_alloc,
                            )
                        else:
                            self.assertEqual(
                                enc.emit_repair_set_const(sparse, pool=pool, scratch=sc_local),
                                s_alloc,
                            )
                        self.assertTrue(enc.finalized)
                        self.assertEqual(enc.source_count, k)
                        self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.FULL)
                except BaseException as exc:
                    stress_errs.append(exc)

            threads = [threading.Thread(target=stress_worker, args=(i,)) for i in range(n_threads)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=30.0)
                self.assertFalse(th.is_alive(), "stress_worker thread hung")
            self.assertEqual(stress_errs, [])

        # Deterministic active-borrow vs pool.close() overlap proof: close() MUST wait
        # until the in-flight borrowed C call returns, then complete and reject later borrows.
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            det_pool = serval.ThreadPool(2)
            in_call_ev = threading.Event()
            release_call_ev = threading.Event()
            det_errs: list[BaseException] = []
            det_res: list[list[bytes]] = []
            real_batch_const = enc._state.lib.serval_fountain_encoder_emit_repair_batch_contiguous_const

            def slow_borrowed_emit(*args: Any) -> int:
                in_call_ev.set()
                if not release_call_ev.wait(timeout=5.0):
                    raise TimeoutError("release_call_ev timed out")
                return int(real_batch_const(*args))

            with mock.patch.object(
                enc._state.lib,
                "serval_fountain_encoder_emit_repair_batch_contiguous_const",
                side_effect=slow_borrowed_emit,
            ):
                def run_borrow() -> None:
                    try:
                        det_res.append(enc.emit_repair_batch_const(0, 4, pool=det_pool))
                    except BaseException as exc:
                        det_errs.append(exc)

                def run_close() -> None:
                    try:
                        det_pool.close()
                    except BaseException as exc:
                        det_errs.append(exc)

                tb = threading.Thread(target=run_borrow)
                tc = threading.Thread(target=run_close)
                tb.start()
                self.assertTrue(in_call_ev.wait(timeout=5.0), "borrower never entered C call")
                tc.start()
                deadline = time.monotonic() + 5.0
                prw = det_pool._state.lock
                parked = False
                while time.monotonic() < deadline:
                    with prw._lock:
                        if prw._waiting_writers:
                            parked = True
                            break
                    if not tc.is_alive():
                        break
                    time.sleep(0.001)
                self.assertTrue(
                    parked and tc.is_alive(),
                    "pool.close() did not park in _waiting_writers while active borrow held shared lock",
                )
                release_call_ev.set()
                tb.join(timeout=10.0)
                tc.join(timeout=10.0)
                self.assertFalse(tb.is_alive(), "borrower thread hung")
                self.assertFalse(tc.is_alive(), "closer thread hung")
            self.assertEqual(det_errs, [])
            self.assertEqual(len(det_res), 1)
            self.assertEqual(len(det_res[0]), 4)
            self.assertTrue(det_pool.closed)
            with self.assertRaises(serval.ServalClosedError):
                enc.emit_repair_batch_const(0, 4, pool=det_pool)

            # Multi-worker pool.close() stress storm (wait for a real completed borrow first).
            race_pool = serval.ThreadPool(2)
            race_errs: list[BaseException] = []
            stop_ev = threading.Event()
            first_ok_ev = threading.Event()

            def borrower() -> None:
                while not stop_ev.is_set():
                    try:
                        got = enc.emit_repair_batch_const(0, 4, pool=race_pool)
                        self.assertEqual(len(got), 4)
                        first_ok_ev.set()
                    except serval.ServalClosedError:
                        return
                    except BaseException as exc:
                        race_errs.append(exc)
                        return

            workers = [threading.Thread(target=borrower) for _ in range(4)]
            for w in workers:
                w.start()
            self.assertTrue(first_ok_ev.wait(timeout=5.0), "no borrower completed before close")
            race_pool.close()
            stop_ev.set()
            for w in workers:
                w.join(timeout=10.0)
                self.assertFalse(w.is_alive(), "race borrower thread hung")
            self.assertEqual(race_errs, [])

    def test_stateless_fountain_decode_block_all_variants_errors_and_concurrency(self) -> None:
        k, s = 12, 33
        wire = serval.fountain_max_repair_wire_bytes(s)
        pkts = _make_packets(k, s, seed=0xC405)
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            t = serval.fountain_domain_size(k)
            r_idx = [0, 1, 256 - t + 4, 70_000, 70_001]  # Tier 1 + Tier 2 + Tier 3
            reps = enc.emit_repair_set(r_idx)
        lost = {1, 3, 6, 8, 11}
        surv_ids = [i for i in range(k) if i not in lost]
        ids = surv_ids + [serval.fountain_repair_packet_id(k, r) for r in r_idx]
        rows = [pkts[i] for i in surv_ids] + reps

        sc_need = serval.fountain_decode_block_scratch_bytes(k, s, packet_count=len(ids), max_threads=4)
        self.assertGreater(sc_need, 0)
        self.assertEqual(serval.fountain_decode_block_scratch_bytes(0, s), 0)
        sc_raw = bytearray(sc_need + 21)
        sc_view = memoryview(sc_raw)[5 : 5 + sc_need]

        with serval.ThreadPool(4) as pool:
            # 1. Allocating stateless decode (with scratch + pool, and with scratch=None).
            rec1, st1 = serval.fountain_decode_block(k, s, ids, rows, pool=pool, scratch=sc_view)
            self.assertEqual(rec1, pkts)
            self.assertEqual(st1.k, k)
            self.assertEqual(st1.lost_source_count, len(lost))
            self.assertEqual(st1.repair_used_count, len(lost))
            self.assertEqual(st1.active_tier, serval.Tier.TIER32)

            rec2, st2 = serval.fountain_decode_block(k, s, ids, rows)
            self.assertEqual(rec2, pkts)
            self.assertEqual(st2, st1)

            # 2. Pointer-table zero-copy decode_into with None surviving slots + all-None zero-loss.
            outs: list[Optional[bytearray]] = [
                bytearray(s) if i in lost else None for i in range(k)
            ]
            st_into = serval.fountain_decode_block_into(
                k, s, ids, rows, outs, pool=pool, scratch=sc_view
            )
            self.assertEqual(st_into.lost_source_count, len(lost))
            for i in lost:
                self.assertEqual(bytes(outs[i]), pkts[i])  # type: ignore[arg-type]

            st_zl = serval.fountain_decode_block_into(
                k, s, list(range(k)), pkts, [None] * k, pool=pool, scratch=sc_view
            )
            self.assertEqual(st_zl.regime, serval.FountainDecodeRegime.ZERO_LOSS)
            self.assertEqual(st_zl.lost_source_count, 0)

            # 3. Contiguous flat decode (default strides + custom strides + explicit packet_lens).
            in_stride = wire + 4
            out_stride = s + 7
            flat_in = bytearray(len(ids) * in_stride)
            for i, r in enumerate(rows):
                flat_in[i * in_stride : i * in_stride + len(r)] = r
            flat_out = bytearray(k * out_stride)
            st_flat = serval.fountain_decode_block_flat_into(
                k, s, ids, flat_in, flat_out,
                in_row_stride=in_stride, out_row_stride=out_stride,
                packet_lens=[len(r) for r in rows], pool=pool, scratch=sc_view,
            )
            self.assertEqual(st_flat, st1)
            self.assertEqual(
                [bytes(flat_out[i * out_stride : i * out_stride + s]) for i in range(k)],
                pkts,
            )
            # Default strides & packet_lens=None.
            flat_in_def = bytearray(len(ids) * wire)
            for i, r in enumerate(rows):
                flat_in_def[i * wire : i * wire + len(r)] = r
            flat_out_def = bytearray(k * s)
            st_def = serval.fountain_decode_block_flat_into(
                k, s, ids, flat_in_def, flat_out_def, scratch=sc_view
            )
            self.assertEqual(st_def.lost_source_count, len(lost))
            self.assertEqual(bytes(flat_out_def), b"".join(pkts))

            # 3b. Wave C-4.5 #3.1 reduced disjoint decode-block scratch works cleanly across ALL 3 stateless APIs,
            # respects exact/sc-1 boundaries, accounts for packet_count > k, and omits K*S pool_plane/overlap_stage.
            if _ffi.get_library().serval_stream_decoder_set_verify_wire_consistency is not None:
                if ctypes.sizeof(ctypes.c_size_t) >= 8:
                    sc_jumbo = serval.fountain_decode_block_scratch_bytes(
                        16384, 65536, packet_count=16384, max_threads=1
                    )
                    self.assertGreater(sc_jumbo, 0)
                    self.assertLess(sc_jumbo, (16384 * 65536) // 4)
                k_big, s_big = 64, 1408
                sc_disj = serval.fountain_decode_block_scratch_bytes(
                    k_big, s_big, packet_count=k_big, max_threads=1
                )
                sc_extra = serval.fountain_decode_block_scratch_bytes(
                    k_big, s_big, packet_count=k_big + 1, max_threads=1
                )
                self.assertGreater(sc_disj, 0)
                self.assertGreater(sc_extra, sc_disj)
                big_pkts = _make_packets(k_big, s_big, seed=0xC451)
                with serval.FountainEncoder(k_big, s_big) as big_enc:
                    big_enc.encode_block(big_pkts)
                    big_ridx = [0, 1, 250, 251, 70_000, 70_001, 70_002]
                    big_reps = big_enc.emit_repair_set(big_ridx)
                big_lost = {0, 7, 19, 31, 45, 63}
                big_surv = [i for i in range(k_big) if i not in big_lost]
                big_ids = big_surv + [serval.fountain_repair_packet_id(k_big, r) for r in big_ridx[:6]]
                big_rows = [big_pkts[i] for i in big_surv] + big_reps[:6]
                sc_big_raw = bytearray(sc_disj + 13)
                sc_big_view = memoryview(sc_big_raw)[3 : 3 + sc_disj]
                rec_big, st_big = serval.fountain_decode_block(
                    k_big, s_big, big_ids, big_rows, scratch=sc_big_view
                )
                self.assertEqual(rec_big, big_pkts)
                self.assertEqual(st_big.lost_source_count, len(big_lost))
                big_outs: list[Optional[bytearray]] = [
                    bytearray(s_big) if i in big_lost else None for i in range(k_big)
                ]
                st_big_into = serval.fountain_decode_block_into(
                    k_big, s_big, big_ids, big_rows, big_outs, scratch=sc_big_view
                )
                self.assertEqual(st_big_into.lost_source_count, len(big_lost))
                for i in big_lost:
                    self.assertEqual(bytes(big_outs[i]), big_pkts[i])  # type: ignore[arg-type]
                big_wire = serval.fountain_max_repair_wire_bytes(s_big)
                big_flat_in = bytearray(len(big_ids) * big_wire)
                for idx_r, row_r in enumerate(big_rows):
                    big_flat_in[idx_r * big_wire : idx_r * big_wire + len(row_r)] = row_r
                big_flat_out = bytearray(k_big * s_big)
                st_big_flat = serval.fountain_decode_block_flat_into(
                    k_big, s_big, big_ids, big_flat_in, big_flat_out,
                    packet_lens=[len(r) for r in big_rows], scratch=sc_big_view,
                )
                self.assertEqual(st_big_flat.lost_source_count, len(big_lost))
                self.assertEqual(bytes(big_flat_out), b"".join(big_pkts))
                # Exact one-byte-short boundary fails WorkspaceTooSmallError on ALL 3 stateless APIs.
                sc_short = memoryview(sc_big_raw)[3 : 3 + sc_disj - 1]
                with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                    serval.fountain_decode_block(
                        k_big, s_big, big_ids, big_rows, scratch=sc_short
                    )
                with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                    serval.fountain_decode_block_into(
                        k_big, s_big, big_ids, big_rows, big_outs, scratch=sc_short
                    )
                with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                    serval.fountain_decode_block_flat_into(
                        k_big, s_big, big_ids, big_flat_in, big_flat_out,
                        packet_lens=[len(r) for r in big_rows],
                        scratch=sc_short,
                    )
                # packet_count = k_big + 1 (overdetermined): sc_disj is too small, sc_extra succeeds
                # across ALL 3 stateless APIs.
                extra_ids = big_ids + [serval.fountain_repair_packet_id(k_big, big_ridx[6])]
                extra_rows = big_rows + [big_reps[6]]
                extra_flat_in = bytearray(len(extra_ids) * big_wire)
                for idx_r, row_r in enumerate(extra_rows):
                    extra_flat_in[idx_r * big_wire : idx_r * big_wire + len(row_r)] = row_r
                extra_lens = [len(r) for r in extra_rows]
                sc_extra_buf = bytearray(sc_extra)
                with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                    serval.fountain_decode_block(k_big, s_big, extra_ids, extra_rows, scratch=sc_big_view)
                with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                    serval.fountain_decode_block(
                        k_big, s_big, extra_ids, extra_rows, scratch=memoryview(sc_extra_buf)[: sc_extra - 1]
                    )
                with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                    serval.fountain_decode_block_into(
                        k_big, s_big, extra_ids, extra_rows, big_outs, scratch=sc_big_view
                    )
                with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                    serval.fountain_decode_block_flat_into(
                        k_big, s_big, extra_ids, extra_flat_in, big_flat_out,
                        packet_lens=extra_lens, scratch=sc_big_view,
                    )
                rec_extra, st_extra = serval.fountain_decode_block(
                    k_big, s_big, extra_ids, extra_rows, scratch=sc_extra_buf
                )
                self.assertEqual(rec_extra, big_pkts)
                self.assertEqual(st_extra.lost_source_count, len(big_lost))
                extra_outs: list[Optional[bytearray]] = [
                    bytearray(s_big) if i in big_lost else None for i in range(k_big)
                ]
                st_extra_into = serval.fountain_decode_block_into(
                    k_big, s_big, extra_ids, extra_rows, extra_outs, scratch=sc_extra_buf
                )
                self.assertEqual(st_extra_into.lost_source_count, len(big_lost))
                for i in big_lost:
                    self.assertEqual(bytes(extra_outs[i]), big_pkts[i])  # type: ignore[arg-type]
                extra_flat_out = bytearray(k_big * s_big)
                st_extra_flat = serval.fountain_decode_block_flat_into(
                    k_big, s_big, extra_ids, extra_flat_in, extra_flat_out,
                    packet_lens=extra_lens, scratch=sc_extra_buf,
                )
                self.assertEqual(st_extra_flat.lost_source_count, len(big_lost))
                self.assertEqual(bytes(extra_flat_out), b"".join(big_pkts))

            # 4. Error semantics & no K*S allocation when cnt < K.
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("slab")):
                with self.assertRaises(serval.ServalNeedMorePacketsError):
                    serval.fountain_decode_block(k, s, [], [])
                with self.assertRaises(serval.ServalNeedMorePacketsError):
                    serval.fountain_decode_block(k, s, ids[: k - 1], rows[: k - 1])
                with self.assertRaises(serval.ServalDuplicatePacketError):
                    serval.fountain_decode_block(k, s, [0, 0], [pkts[0], pkts[0]])
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    serval.fountain_decode_block(0, s, [0], [pkts[0]])
                with self.assertRaises(serval.ServalInvalidSizeError):
                    serval.fountain_decode_block(k, _ffi.SIZE_MAX, ids, rows)
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    serval.fountain_decode_block(
                        k, s, ids, rows, config=serval.FountainConfig(num_threads=999)
                    )
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                serval.fountain_decode_block(k, s, ids, rows, scratch=bytearray())
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                serval.fountain_decode_block_into(k, s, [], [], [None] * k)
            with self.assertRaises(serval.ServalInvalidSizeError):
                serval.fountain_decode_block_into(k, s, [], [], [None] * (k - 1))
            with self.assertRaises(serval.ServalInvalidSizeError):
                serval.fountain_decode_block_into(
                    k, s, ids, rows, [bytearray(s - 1)] + [bytearray(s) for _ in range(k - 1)]
                )
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                serval.fountain_decode_block_flat_into(k, s, [], b"", bytearray())
            with self.assertRaises(serval.ServalInvalidArgumentError):
                serval.fountain_decode_block_flat_into(
                    k, s, ids, flat_in_def, flat_out_def,
                    config=serval.FountainConfig(num_threads=999),
                )
            # Overlap detection (in/out, in/scratch, out/scratch) + row-error precedence.
            ov_buf = bytearray(max(len(flat_in_def), len(flat_out_def), sc_need))
            ov_buf[: len(flat_in_def)] = flat_in_def
            with self.assertRaises(ValueError):
                serval.fountain_decode_block_flat_into(k, s, ids, ov_buf, ov_buf)
            with self.assertRaises(ValueError):
                serval.fountain_decode_block_flat_into(k, s, ids, ov_buf, bytearray(k * s), scratch=ov_buf)
            with self.assertRaises(ValueError):
                serval.fountain_decode_block_flat_into(k, s, ids, flat_in_def, ov_buf, scratch=ov_buf)
            with self.assertRaises(serval.ServalInvalidSizeError):
                serval.fountain_decode_block_flat_into(
                    k, s, ids, ov_buf, ov_buf, packet_lens=[s - 1] + [len(r) for r in rows[1:]]
                )
            ov_view = memoryview(ov_buf)[:s]
            try:
                with self.assertRaises(ValueError):
                    serval.fountain_decode_block(k, s, ids, [ov_view] + rows[1:], scratch=ov_buf)
            finally:
                ov_view.release()

            # 5. Multi-threaded stateless decode concurrency sharing one ThreadPool.
            bar = threading.Barrier(6, timeout=10.0)
            t_errs: list[BaseException] = []

            def dec_worker(idx: int) -> None:
                try:
                    local_sc = bytearray(sc_need)
                    local_out = bytearray(k * s)
                    bar.wait()
                    for _ in range(6):
                        if idx % 2 == 0:
                            got, st = serval.fountain_decode_block(
                                k, s, ids, rows, pool=pool, scratch=local_sc
                            )
                            self.assertEqual(got, pkts)
                            self.assertEqual(st.lost_source_count, len(lost))
                        else:
                            st = serval.fountain_decode_block_flat_into(
                                k, s, ids, flat_in_def, local_out, pool=pool, scratch=local_sc
                            )
                            self.assertEqual(bytes(local_out), b"".join(pkts))
                            self.assertEqual(st.lost_source_count, len(lost))
                except BaseException as exc:
                    t_errs.append(exc)

            workers = [threading.Thread(target=dec_worker, args=(i,)) for i in range(6)]
            for w in workers:
                w.start()
            for w in workers:
                w.join(timeout=30.0)
                self.assertFalse(w.is_alive(), "stateless decode worker hung")
            self.assertEqual(t_errs, [])

        sc_view.release()

    def test_mode1_compact_and_session_headers(self) -> None:
        # validate()
        self.assertTrue(serval.FountainPacketHeader(0, 0, 1, 1).validate())
        self.assertTrue(serval.FountainPacketHeader(123, 0xFFFFFFFF, 16, 1408).validate())
        self.assertFalse(serval.FountainPacketHeader(0, 0, 0, 64).validate())
        self.assertFalse(serval.FountainPacketHeader(0, 0, 16, 0).validate())
        self.assertFalse(serval.FountainPacketHeader(0, 0xFFFFFFFF, 3, 64).validate())
        self.assertEqual(serval.FountainPacketHeader(0, 0, 0, 64).compact_size(), 0)

        # compact_size_from_tag across all 256 byte values.
        valid_tags = 0
        reserved_tags = 0
        for tag in range(256):
            sz = serval.FountainPacketHeader.compact_size_from_tag(tag)
            if sz == 0:
                reserved_tags += 1
            else:
                self.assertGreaterEqual(sz, serval.SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES)
                self.assertLessEqual(sz, serval.SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES)
                valid_tags += 1
        self.assertGreater(valid_tags, 0)
        self.assertGreater(reserved_tags, 0)
        with self.assertRaises(OverflowError):
            serval.FountainPacketHeader.compact_size_from_tag(256)
        with self.assertRaises(ValueError):
            serval.FountainPacketHeader.compact_size_from_tag(-1)
        with self.assertRaises(TypeError):
            serval.FountainPacketHeader.compact_size_from_tag(True)  # type: ignore[arg-type]

        # M1-Var compact round-trip across 4..16 B sizes + trailing payload bytes.
        headers = [
            serval.FountainPacketHeader(0, 0, 1, 1),                      # minimal 4 B
            serval.FountainPacketHeader(0, 7, 16, 64),                    # small
            serval.FountainPacketHeader(42, 500, 1024, 1408),             # medium
            serval.FountainPacketHeader(0x12345678, 0xFFFFFFFF, 16, 65536),  # wide 16 B
        ]
        sizes: set[int] = set()
        for h in headers:
            exp_sz = h.compact_size()
            self.assertGreaterEqual(exp_sz, 4)
            self.assertLessEqual(exp_sz, 16)
            wire = h.to_compact_bytes()
            self.assertEqual(len(wire), exp_sz)
            self.assertEqual(serval.FountainPacketHeader.compact_size_from_tag(wire[0]), exp_sz)
            sizes.add(exp_sz)
            out = bytearray(exp_sz + 4)
            self.assertEqual(h.to_compact_into(out), exp_sz)
            self.assertEqual(bytes(out[:exp_sz]), wire)
            rt, consumed = serval.FountainPacketHeader.from_compact_bytes(wire + b"\xAB\xCD")
            self.assertEqual((rt, consumed), (h, exp_sz))
            with self.assertRaises(serval.ServalInvalidSizeError):
                h.to_compact_into(bytearray(exp_sz - 1))
            with self.assertRaises(serval.ServalInvalidSizeError):
                serval.FountainPacketHeader.from_compact_bytes(wire[:-1])
        self.assertGreaterEqual(len(sizes), 3)

        # Reserved tag rejected by from_compact_bytes.
        bad_tag = next(t for t in range(256) if serval.FountainPacketHeader.compact_size_from_tag(t) == 0)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            serval.FountainPacketHeader.from_compact_bytes(bytes([bad_tag]) + bytes(15))

        # Session profiles: M1-S4 (4 B), M1-B6 (6 B), M1-B8 (8 B).
        h16 = serval.FountainPacketHeader(65535, 1_000_000, 1024, 1408)
        w4 = h16.to_session_id4_bytes()
        self.assertEqual(len(w4), 4)
        self.assertEqual(
            serval.FountainPacketHeader.from_session_id4_bytes(
                w4 + b"trail", block_id=65535, k=1024, payload_bytes=1408
            ),
            h16,
        )
        b4 = bytearray(4)
        self.assertEqual(h16.to_session_id4_into(b4), 4)
        self.assertEqual(bytes(b4), w4)

        w6 = h16.to_session_blk16_id4_bytes()
        self.assertEqual(len(w6), 6)
        self.assertEqual(
            serval.FountainPacketHeader.from_session_blk16_id4_bytes(
                w6, k=1024, payload_bytes=1408
            ),
            h16,
        )
        h32 = serval.FountainPacketHeader(65536, 1_000_000, 1024, 1408)
        with self.assertRaises(serval.ServalInvalidArgumentError):
            h32.to_session_blk16_id4_bytes()  # block_id > 65535

        w8 = h32.to_session_blk32_id4_bytes()
        self.assertEqual(len(w8), 8)
        self.assertEqual(
            serval.FountainPacketHeader.from_session_blk32_id4_bytes(
                w8, k=1024, payload_bytes=1408
            ),
            h32,
        )
        with self.assertRaises(serval.ServalInvalidSizeError):
            h32.to_session_blk32_id4_into(bytearray(7))
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.FountainPacketHeader.from_session_blk32_id4_bytes(w8[:-1], k=1024, payload_bytes=1408)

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
            with serval.FountainDecoder(2, 8) as fdec:
                with self.assertRaises(TypeError):
                    fdec.add_packet(0, b"\0" * 8, allow_duplicate=fake_bool)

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

        # P2-2: Defensive n_written > len(out) guard raises ServalInternalError on all 3 allocating APIs.
        with serval.FountainEncoder(4, 16) as fenc_w:
            fenc_w.encode_block(_make_packets(4, 16, seed=0x51))
            flib = fenc_w._state.lib

            def fake_emit_over(_ptr: Any, _r: Any, _dst: Any, cap: Any, out_written: Any, *_rest: Any) -> int:
                ctypes.cast(out_written, _ffi.SIZE_PTR)[0] = int(cap) + 1
                return int(serval.Status.OK)

            with mock.patch.object(flib, "serval_fountain_encoder_emit_repair", fake_emit_over):
                with self.assertRaises(serval.ServalInternalError):
                    fenc_w.emit_repair(0)
            with mock.patch.object(flib, "serval_fountain_encoder_emit_repair_const", fake_emit_over):
                with self.assertRaises(serval.ServalInternalError):
                    fenc_w.emit_repair_const(0)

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
                serval.FountainEncoder(4, 16, pool=hybrid)
            with self.assertRaises(TypeError):
                serval.FountainDecoder(4, 16, pool=hybrid)
            with self.assertRaises(TypeError):
                serval.StreamEncoder(cfg, pool=hybrid)
            with self.assertRaises(TypeError):
                serval.StreamDecoder(cfg, pool=hybrid)
            with serval.FountainEncoder(4, 16) as fenc:
                fenc.encode_block(_make_packets(4, 16, seed=0xC411))
                with self.assertRaises(TypeError):
                    fenc.emit_repair_batch_const(0, 1, pool=hybrid)
            with self.assertRaises(TypeError):
                serval.fountain_decode_block(4, 16, [0], [b"\0" * 16], pool=hybrid)
            with self.assertRaises(TypeError):
                _ = serval.ThreadPool.num_threads.fget(hybrid)  # type: ignore[union-attr]
        finally:
            hybrid.close()

        uninit_hybrid = HybridPool.__new__(HybridPool)
        with self.assertRaises(serval.ServalClosedError):
            serval.FountainEncoder(4, 16, pool=uninit_hybrid)

        # Every codec class rejects a handle backed by ThreadPool (ALL properties AND methods).
        def assert_all_class_props_raise(cls: type, obj: Any, exc_type: type) -> None:
            checked = 0
            for attr_name, desc in vars(cls).items():
                if isinstance(desc, property) and attr_name != "closed":
                    checked += 1
                    with self.assertRaises(exc_type, msg=f"{cls.__name__}.{attr_name}"):
                        desc.fget(obj)  # type: ignore[misc]
            self.assertGreater(checked, 0, f"no properties checked on {cls.__name__}")

        class HybridFEnc(serval.ThreadPool, serval.FountainEncoder):
            pass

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

        def fenc_method_calls(obj: Any) -> dict[str, Any]:
            b16 = bytearray(16)
            b32 = bytearray(32)
            return {
                "reset": lambda: serval.FountainEncoder.reset(obj, 2, 16),
                "add_source_packet": lambda: serval.FountainEncoder.add_source_packet(obj, 0, b16),
                "finalize_source": lambda: serval.FountainEncoder.finalize_source(obj),
                "encode_block": lambda: serval.FountainEncoder.encode_block(obj, [b16, b16]),
                "encode_block_flat": lambda: serval.FountainEncoder.encode_block_flat(obj, b32),
                "emit_repair": lambda: serval.FountainEncoder.emit_repair(obj, 0),
                "emit_repair_into": lambda: serval.FountainEncoder.emit_repair_into(obj, 0, b16),
                "emit_repair_batch": lambda: serval.FountainEncoder.emit_repair_batch(obj, 0, 1),
                "emit_repair_batch_into": lambda: serval.FountainEncoder.emit_repair_batch_into(obj, 0, [b16]),
                "emit_repair_batch_flat_into": lambda: serval.FountainEncoder.emit_repair_batch_flat_into(obj, 0, 1, b16),
                "emit_repair_set": lambda: serval.FountainEncoder.emit_repair_set(obj, [0]),
                "emit_repair_set_into": lambda: serval.FountainEncoder.emit_repair_set_into(obj, [0], [b16]),
                "emit_repair_set_flat_into": lambda: serval.FountainEncoder.emit_repair_set_flat_into(obj, [0], b16),
                "emit_repair_const": lambda: serval.FountainEncoder.emit_repair_const(obj, 0),
                "emit_repair_into_const": lambda: serval.FountainEncoder.emit_repair_into_const(obj, 0, b16),
                "emit_repair_batch_const": lambda: serval.FountainEncoder.emit_repair_batch_const(obj, 0, 1),
                "emit_repair_batch_into_const": lambda: serval.FountainEncoder.emit_repair_batch_into_const(obj, 0, [b16]),
                "emit_repair_batch_flat_into_const": lambda: serval.FountainEncoder.emit_repair_batch_flat_into_const(obj, 0, 1, b16),
                "emit_repair_set_const": lambda: serval.FountainEncoder.emit_repair_set_const(obj, [0]),
                "emit_repair_set_into_const": lambda: serval.FountainEncoder.emit_repair_set_into_const(obj, [0], [b16]),
                "emit_repair_set_flat_into_const": lambda: serval.FountainEncoder.emit_repair_set_flat_into_const(obj, [0], b16),
            }

        def fdec_method_calls(obj: Any) -> dict[str, Any]:
            b16 = bytearray(16)
            return {
                "reset": lambda: serval.FountainDecoder.reset(obj, 2, 16),
                "add_packet": lambda: serval.FountainDecoder.add_packet(obj, 0, b16),
                "verify_extra_packet": lambda: serval.FountainDecoder.verify_extra_packet(obj, 0, b16),
                "decode": lambda: serval.FountainDecoder.decode(obj),
                "decode_flat": lambda: serval.FountainDecoder.decode_flat(obj),
                "decode_flat_into": lambda: serval.FountainDecoder.decode_flat_into(obj, b16),
                "decode_into": lambda: serval.FountainDecoder.decode_into(obj, [b16]),
                "decode_block": lambda: serval.FountainDecoder.decode_block(obj, [0], [b16]),
                "decode_block_into": lambda: serval.FountainDecoder.decode_block_into(obj, [0], [b16], [bytearray(16)]),
                "decode_block_flat_into": lambda: serval.FountainDecoder.decode_block_flat_into(obj, [0], [b16], bytearray(16)),
            }

        def frri_method_calls(obj: Any) -> dict[str, Any]:
            b16 = bytearray(16)
            return {
                "emit_repair": lambda: serval.FountainRandomRepairIndex.emit_repair(obj, 0),
                "emit_repair_into": lambda: serval.FountainRandomRepairIndex.emit_repair_into(obj, 0, b16),
            }

        def fplan_method_calls(obj: Any) -> dict[str, Any]:
            b16 = bytearray(16)
            return {
                "plan_stripe_scratch_bytes": lambda: serval.FountainDecodePlan.plan_stripe_scratch_bytes(obj, 16),
                "decode_stripe": lambda: serval.FountainDecodePlan.decode_stripe(obj, 16, [b16]),
                "decode_stripe_into": lambda: serval.FountainDecodePlan.decode_stripe_into(obj, 16, [b16], [bytearray(16)]),
                "decode_stripe_contiguous": lambda: serval.FountainDecodePlan.decode_stripe_contiguous(obj, 16, b16, bytearray(16)),
                "decode_stripe_flat_into": lambda: serval.FountainDecodePlan.decode_stripe_flat_into(obj, 16, b16, bytearray(16)),
            }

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

        hfenc = HybridFEnc.__new__(HybridFEnc)
        serval.ThreadPool.__init__(hfenc, 1)
        try:
            assert_all_class_props_raise(serval.FountainEncoder, hfenc, TypeError)
            assert_all_class_methods_raise(serval.FountainEncoder, fenc_method_calls(hfenc), TypeError)
            with self.assertRaises(TypeError):
                serval.FountainRandomRepairIndex(hfenc)
        finally:
            hfenc.close()

        class HybridFRRI(serval.ThreadPool, serval.FountainRandomRepairIndex):
            pass

        hfrri = HybridFRRI.__new__(HybridFRRI)
        serval.ThreadPool.__init__(hfrri, 1)
        try:
            assert_all_class_props_raise(serval.FountainRandomRepairIndex, hfrri, TypeError)
            assert_all_class_methods_raise(
                serval.FountainRandomRepairIndex, frri_method_calls(hfrri), TypeError
            )
        finally:
            hfrri.close()

        class HybridFPlan(serval.ThreadPool, serval.FountainDecodePlan):
            pass

        hfplan = HybridFPlan.__new__(HybridFPlan)
        serval.ThreadPool.__init__(hfplan, 1)
        try:
            assert_all_class_props_raise(serval.FountainDecodePlan, hfplan, TypeError)
            assert_all_class_methods_raise(
                serval.FountainDecodePlan, fplan_method_calls(hfplan), TypeError
            )
        finally:
            hfplan.close()

        class HybridFDec(serval.ThreadPool, serval.FountainDecoder):
            pass

        hfdec = HybridFDec.__new__(HybridFDec)
        serval.ThreadPool.__init__(hfdec, 1)
        try:
            assert_all_class_props_raise(serval.FountainDecoder, hfdec, TypeError)
            assert_all_class_methods_raise(serval.FountainDecoder, fdec_method_calls(hfdec), TypeError)
        finally:
            hfdec.close()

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

        # Cross-codec multiple inheritance (FountainDecoder state accessed via FountainEncoder).
        class HybridCrossCodec(serval.FountainDecoder, serval.FountainEncoder):
            pass

        hcross = HybridCrossCodec.__new__(HybridCrossCodec)
        serval.FountainDecoder.__init__(hcross, 2, 16)
        try:
            assert_all_class_props_raise(serval.FountainEncoder, hcross, TypeError)
            assert_all_class_methods_raise(serval.FountainEncoder, fenc_method_calls(hcross), TypeError)
        finally:
            hcross.close()

        # Uninitialized __new__ instances across ALL 7 handle classes MUST raise ServalClosedError
        # (never AttributeError) on EVERY property and EVERY public method,
        # while closed == True and close() is an idempotent no-op.
        for cls, make_calls in (
            (serval.ThreadPool, None),
            (serval.FountainEncoder, fenc_method_calls),
            (serval.FountainRandomRepairIndex, frri_method_calls),
            (serval.FountainDecoder, fdec_method_calls),
            (serval.FountainDecodePlan, fplan_method_calls),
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

        # 3. P1-2 & P1-3: Stateless decode native error precedence & zero K*S slab alloc on bad len.
        tiny = bytearray(1)
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.fountain_decode_block(1, 4, [0], [tiny], scratch=tiny)
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.fountain_decode_block_into(1, 4, [0], [tiny], [bytearray(4)], scratch=tiny)
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.fountain_decode_block_into(1, 4, [0], [bytearray(4)], [tiny], scratch=tiny)
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.fountain_decode_block_into(3, 4, [0xFFFFFFFF], [tiny], [tiny], scratch=tiny)
        with self.assertRaises(serval.ServalCapacityExceededError):
            serval.fountain_decode_block_into(
                3, 4, [0xFFFFFFFF], [tiny], [tiny, None, None], scratch=tiny
            )
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.fountain_decode_block(1, 0, [0], [b""], config=serval.FountainConfig(num_threads=999))
        with self.assertRaises(serval.ServalInvalidSizeError):
            serval.fountain_decode_block_into(
                1, 0, [0], [b""], [bytearray(1)], config=serval.FountainConfig(num_threads=999)
            )
        huge_s = 1 << (ctypes.sizeof(ctypes.c_size_t) * 8 - 2)
        with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("slab")):
            with self.assertRaises(serval.ServalInvalidSizeError):
                serval.fountain_decode_block(1, huge_s, [0], [b"x"])

        # 4. P1-4 & R2 P1-1/P1-2: Const emission native error precedence over overlap ValueError
        # across ALL 5 emit_repair_*_into*_const methods, plus flat repair-set row-by-row order.
        with serval.FountainEncoder(2, 3) as enc23:
            ov = bytearray(16)
            # 4a. Unfinalized encoder with overlapping out & scratch MUST raise ServalInvalidArgumentError.
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc23.emit_repair_into_const(0, ov, scratch=ov)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc23.emit_repair_batch_into_const(0, [ov], scratch=ov)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc23.emit_repair_batch_flat_into_const(0, 1, ov, scratch=ov)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc23.emit_repair_set_into_const([0], [ov], scratch=ov)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc23.emit_repair_set_flat_into_const([0], ov, scratch=ov)

            enc23.encode_block([b"abc", b"def"])
            # 4b. Finalized encoder: invalid repair index MUST raise ServalCapacityExceededError
            # even when out/scratch or outputs[] overlap!
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc23.emit_repair_into_const(0xFFFFFFFF, ov, scratch=ov)
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc23.emit_repair_batch_into_const(0xFFFFFFFF, [ov, ov], scratch=ov)
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc23.emit_repair_batch_flat_into_const(0xFFFFFFFF, 1, ov, scratch=ov)
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc23.emit_repair_set_into_const([0xFFFFFFFF, 0], [ov, ov], scratch=ov)
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc23.emit_repair_set_flat_into_const([0xFFFFFFFF, 0], ov, scratch=ov)

            # 4c. Finalized encoder: undersized output/stride MUST raise ServalInvalidSizeError
            # even when out/scratch or outputs[] overlap!
            small2 = bytearray(2)
            small3 = bytearray(3)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_into_const(0, small2, scratch=small2)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_batch_into_const(0, [small2, small2], scratch=small2)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_batch_flat_into_const(0, 1, small2, scratch=small2)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_batch_flat_into_const(254, 1, ov, row_stride=3, scratch=ov)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_set_into_const([254, 0xFFFFFFFF], [small3, small3], scratch=small3)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_set_flat_into_const([254, 0xFFFFFFFF], ov, row_stride=3, scratch=ov)

            # 4d. Valid finalized + valid indices/sizes + overlap MUST raise ValueError on all 5.
            with self.assertRaises(ValueError):
                enc23.emit_repair_into_const(0, ov, scratch=ov)
            with self.assertRaises(ValueError):
                enc23.emit_repair_batch_into_const(0, [ov, ov])
            with self.assertRaises(ValueError):
                enc23.emit_repair_batch_flat_into_const(0, 1, ov, scratch=ov)
            with self.assertRaises(ValueError):
                enc23.emit_repair_set_into_const([0, 1], [ov, ov])
            with self.assertRaises(ValueError):
                enc23.emit_repair_set_flat_into_const([0], ov, scratch=ov)

            # 4e. Flat repair-set row-by-row error precedence (mutable AND const).
            # Row 0 (idx=254 -> Tier 2 wire=4 > stride=3) fails INVALID_SIZE before row 1 (0xFFFFFFFF).
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_set_flat_into([254, 0xFFFFFFFF], bytearray(16), row_stride=3)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_set_flat_into_const([254, 0xFFFFFFFF], bytearray(16), row_stride=3)
            # Row 0 (idx=0 -> Tier 1 wire=3 <= stride=3) passes; row 1 fails CAPACITY_EXCEEDED.
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc23.emit_repair_set_flat_into([0, 0xFFFFFFFF], bytearray(16), row_stride=3)
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc23.emit_repair_set_flat_into_const([0, 0xFFFFFFFF], bytearray(16), row_stride=3)
            # stride < S: row 0 invalid ID -> CAPACITY_EXCEEDED; row 0 valid ID -> INVALID_SIZE.
            with self.assertRaises(serval.ServalCapacityExceededError):
                enc23.emit_repair_set_flat_into([0xFFFFFFFF, 0], bytearray(16), row_stride=1)
            with self.assertRaises(serval.ServalInvalidSizeError):
                enc23.emit_repair_set_flat_into_const([0, 0xFFFFFFFF], bytearray(16), row_stride=1)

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
        # 1. Disjoint slices of ONE bytearray for (out, scratch) succeed in const emit & stateless decode.
        k, s = 8, 33
        wire = serval.fountain_max_repair_wire_bytes(s)
        pkts = _make_packets(k, s, seed=0xC406)
        sc_emit = serval.fountain_encoder_const_emit_batch_scratch_bytes(k, s, 4, max_threads=1)
        sc_dec = serval.fountain_decode_block_scratch_bytes(k, s, packet_count=k, max_threads=1)
        arena = bytearray(4 * wire + k * s + max(sc_emit, sc_dec))
        mv = memoryview(arena)
        slices: list[memoryview] = []
        try:
            with serval.FountainEncoder(k, s) as enc:
                enc.encode_block(pkts)
                out_slice = mv[: 4 * wire]
                sc_slice = mv[4 * wire : 4 * wire + sc_emit]
                slices.extend((out_slice, sc_slice))
                lens = enc.emit_repair_batch_flat_into_const(0, 4, out_slice, scratch=sc_slice)
                self.assertEqual(lens, [s, s, s, s])
                reps = [bytes(out_slice[i * wire : i * wire + lens[i]]) for i in range(4)]
                # Re-entrant __buffer__ hook (Python 3.12+) reading enc properties on const path.
                if sys.version_info >= (3, 12):
                    seen: list[tuple[int, serval.FountainCachePolicy]] = []

                    class ReadingBuf:
                        def __init__(self, b: bytearray) -> None:
                            self.base = b

                        def __buffer__(self, flags: int) -> memoryview:
                            seen.append((enc.source_count, enc.cache_policy))
                            return memoryview(self.base)

                    rb = ReadingBuf(bytearray(wire))
                    n = enc.emit_repair_into_const(0, rb)
                    self.assertEqual(n, s)
                    self.assertEqual(bytes(rb.base[:n]), reps[0])
                    self.assertEqual(seen, [(k, serval.FountainCachePolicy.FULL)])

            ids = list(range(4, k)) + [serval.fountain_repair_packet_id(k, r) for r in range(4)]
            in_flat = bytearray(b"".join(r.ljust(wire, b"\0") for r in (pkts[4:] + reps)))
            out_dec = mv[: k * s]
            sc_dec_slice = mv[k * s : k * s + sc_dec]
            slices.extend((out_dec, sc_dec_slice))
            st = serval.fountain_decode_block_flat_into(
                k, s, ids, in_flat, out_dec, scratch=sc_dec_slice
            )
            self.assertEqual(st.lost_source_count, 4)
            self.assertEqual(bytes(out_dec), b"".join(pkts))
        finally:
            for sl in slices:
                sl.release()
            mv.release()

        # 2. _RWLock & ThreadPool / FountainEncoder HandleState have zero reference cycles
        #    (die immediately via refcounting even with cyclic GC disabled).
        gc_was = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            p = serval.ThreadPool(2)
            e = serval.FountainEncoder(4, 32, pool=p)
            e.encode_block(_make_packets(4, 32, seed=0xC407))
            _ = e.emit_repair_const(0)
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

        # 3. Every name in serval.__all__ resolves cleanly on the top-level package.
        for name in serval.__all__:
            self.assertTrue(hasattr(serval, name), f"serval.__all__ entry {name!r} missing")
        for expected in (
            "ThreadPool",
            "FountainCachePolicy",
            "RandomRepairIndexMode",
            "FountainRandomRepairIndex",
            "FountainDecodePlan",
            "StreamCompactFrameKind",
            "StreamCompactFrame",
            "StreamShortFrame",
            "StreamRelativeFrame",
            "random_repair_index_mode_name",
            "fountain_random_repair_index_workspace_bytes",
            "fountain_random_repair_index_init_scratch_bytes",
            "fountain_random_repair_index_emit_scratch_bytes",
            "fountain_decoder_verify_extra_scratch_bytes",
            "fountain_decode_block",
            "fountain_decode_block_into",
            "fountain_decode_block_flat_into",
            "fountain_decode_block_scratch_bytes",
            "fountain_decode_plan_workspace_bytes",
            "fountain_decode_plan_init_scratch_bytes",
            "fountain_decode_plan_stripe_scratch_bytes",
            "fountain_encoder_workspace_bytes",
            "fountain_encoder_emit_scratch_bytes",
            "fountain_encoder_const_emit_scratch_bytes",
            "fountain_encoder_const_emit_batch_scratch_bytes",
            "fountain_encoder_const_emit_set_scratch_bytes",
        ):
            self.assertIn(expected, serval.__all__)


class TestWaveDParity(unittest.TestCase):
    """Wave D Track D-4: F3-Alt, F2-A FountainRandomRepairIndex, 7.4a verify_extra, 7.5a FountainDecodePlan."""

    def test_f3_alt_incremental_epoch_rebase_config_sizing_reset_and_parity(self) -> None:
        lib = _ffi.get_library()
        if not _ffi.has_extension_group(lib, _ffi._EXT_FOUNTAIN_INCREMENTAL_REBASE):
            self.skipTest("loaded libserval lacks Wave D F3-Alt exports")

        # 1. Unified FountainConfig preserves 24 B CFountainConfig ABI layout & enforces strict bool.
        self.assertEqual(ctypes.sizeof(_ffi.CFountainConfig), 24)
        self.assertFalse(serval.FountainConfig.default().incremental_epoch_rebase)
        self.assertFalse(serval.FountainConfig().incremental_epoch_rebase)
        self.assertTrue(serval.FountainConfig(incremental_epoch_rebase=True).incremental_epoch_rebase)

        for bad_bool in (1, 0, "true", None, [True]):
            with self.assertRaises(TypeError):
                serval.FountainConfig(incremental_epoch_rebase=bad_bool).to_c()  # type: ignore[arg-type]
        for bad_kwarg_bool in (1, 0, "true", [True]):
            with self.assertRaises(TypeError):
                serval.FountainEncoder(8, 32, incremental_epoch_rebase=bad_kwarg_bool)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                serval.fountain_encoder_workspace_bytes(
                    8, 32, incremental_epoch_rebase=bad_kwarg_bool  # type: ignore[arg-type]
                )
        with serval.FountainEncoder(8, 32) as enc_bad:
            with self.assertRaises(TypeError):
                enc_bad.reset(8, 32, incremental_epoch_rebase=1)  # type: ignore[arg-type]

        # 2. Workspace sizing: False matches legacy _with_policy; True > False on FULL/NO_DFS; +0 on MINIMAL.
        k_sz, s_sz = 300, 64
        for pol in (
            serval.FountainCachePolicy.FULL,
            serval.FountainCachePolicy.NO_DFS,
            serval.FountainCachePolicy.MINIMAL,
        ):
            ws_legacy = int(
                lib.serval_fountain_encoder_workspace_bytes_with_policy(k_sz, s_sz, None, int(pol))
            )
            ws_off = serval.fountain_encoder_workspace_bytes(
                k_sz, s_sz, cache_policy=pol, incremental_epoch_rebase=False
            )
            ws_on = serval.fountain_encoder_workspace_bytes(
                k_sz, s_sz, cache_policy=pol, incremental_epoch_rebase=True
            )
            ws_cfg_on = serval.fountain_encoder_workspace_bytes(
                k_sz,
                s_sz,
                config=serval.FountainConfig(incremental_epoch_rebase=True),
                cache_policy=pol,
            )
            ws_override_off = serval.fountain_encoder_workspace_bytes(
                k_sz,
                s_sz,
                config=serval.FountainConfig(incremental_epoch_rebase=True),
                cache_policy=pol,
                incremental_epoch_rebase=False,
            )
            self.assertEqual(ws_off, ws_legacy)
            self.assertEqual(ws_cfg_on, ws_on)
            self.assertEqual(ws_override_off, ws_off)
            if pol == serval.FountainCachePolicy.MINIMAL:
                self.assertEqual(ws_on, ws_off)
            else:
                self.assertGreater(ws_on, ws_off)

        # 3. Bit-exact multi-epoch Tier-3 emission parity across FULL, NO_DFS, MINIMAL (odd S=37).
        k, s = 20, 37
        pkts = _make_packets(k, s, seed=0xD401)
        # Span across GF(2^16) Tier-3 epoch boundaries (epoch size = 65536, T=32 -> Tier-3 starts at 65536-32).
        t = serval.fountain_domain_size(k)
        epoch_base = 65536 - t
        check_indices = (
            list(range(0, 6))
            + list(range(epoch_base, epoch_base + 48))
            + list(range(epoch_base + 65536, epoch_base + 65536 + 48))
            + list(range(epoch_base + 2 * 65536, epoch_base + 2 * 65536 + 32))
        )
        with serval.FountainEncoder(k, s, cache_policy=serval.FountainCachePolicy.FULL) as ref_enc:
            ref_enc.encode_block(pkts)
            self.assertFalse(ref_enc.incremental_epoch_rebase)
            ref_repairs = [ref_enc.emit_repair(i) for i in check_indices]

        # Verify exact recovery from repairs spanning ALL 3 GF(2^16) Tier-3 epochs emitted by incremental_epoch_rebase=True!
        inc_repairs_full: list[bytes] = []
        with serval.ThreadPool(2) as pool:
            for pol in (
                serval.FountainCachePolicy.FULL,
                serval.FountainCachePolicy.NO_DFS,
                serval.FountainCachePolicy.MINIMAL,
            ):
                cfg_on = serval.FountainConfig(incremental_epoch_rebase=True)
                with serval.FountainEncoder(k, s, config=cfg_on, cache_policy=pol, pool=pool) as enc:
                    self.assertTrue(enc.incremental_epoch_rebase)
                    self.assertEqual(enc.cache_policy, pol)
                    enc.encode_block(pkts)
                    got_repairs = [enc.emit_repair(i) for i in check_indices]
                    self.assertEqual(got_repairs, ref_repairs, f"F3-Alt mismatch on {pol}")
                    # Const emission agrees bit-for-bit too.
                    self.assertEqual(enc.emit_repair_const(check_indices[-1]), ref_repairs[-1])
                    if pol == serval.FountainCachePolicy.FULL:
                        inc_repairs_full = got_repairs

        # Select K=20 distinct repairs spanning epoch 1 (6..12), epoch 2 (54..60), and epoch 3 (102..107)
        # directly from the incremental_epoch_rebase=True encoder's output.
        multi_epoch_positions = list(range(6, 13)) + list(range(54, 61)) + list(range(102, 108))
        self.assertEqual(len(multi_epoch_positions), k)
        with serval.FountainDecoder(k, s) as dec:
            for pos in multi_epoch_positions:
                r_idx = check_indices[pos]
                dec.add_packet(serval.fountain_repair_packet_id(k, r_idx), inc_repairs_full[pos])
            self.assertEqual(dec.decode(), pkts)

        # 4. Transactional reset() preservation & toggling (preserving unspecified policy & num_threads).
        with serval.FountainEncoder(
            8,
            32,
            config=serval.FountainConfig(num_threads=2, incremental_epoch_rebase=True),
            cache_policy=serval.FountainCachePolicy.NO_DFS,
        ) as enc:
            self.assertTrue(enc.incremental_epoch_rebase)
            self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)
            self.assertEqual(enc.num_threads, 2)

            # Plain reset preserves policy, num_threads, and incremental_epoch_rebase.
            enc.reset(12, 40)
            self.assertTrue(enc.incremental_epoch_rebase)
            self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)
            self.assertEqual(enc.num_threads, 2)

            # Changing cache_policy alone preserves incremental_epoch_rebase.
            enc.reset(12, 40, cache_policy=serval.FountainCachePolicy.FULL)
            self.assertTrue(enc.incremental_epoch_rebase)
            self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.FULL)

            # Toggle rebase OFF via kwarg preserves cache_policy and num_threads.
            enc.reset(12, 40, cache_policy=serval.FountainCachePolicy.NO_DFS)
            enc.reset(12, 40, incremental_epoch_rebase=False)
            self.assertFalse(enc.incremental_epoch_rebase)
            self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)
            self.assertEqual(enc.num_threads, 2)

            # Toggle rebase ON via config= preserves NO_DFS cache_policy.
            enc.reset(12, 40, config=serval.FountainConfig(num_threads=3, incremental_epoch_rebase=True))
            self.assertTrue(enc.incremental_epoch_rebase)
            self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)
            self.assertEqual(enc.num_threads, 3)

            # Toggle rebase OFF via config=FountainConfig() default preserves NO_DFS.
            enc.reset(12, 40, config=serval.FountainConfig())
            self.assertFalse(enc.incremental_epoch_rebase)
            self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)

            # Failed transactional reset preserves prior state and rebase flag.
            enc.reset(12, 40, incremental_epoch_rebase=True)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc.reset(0, 40, incremental_epoch_rebase=False)
            self.assertTrue(enc.incremental_epoch_rebase)
            self.assertEqual(enc.source_count, 12)
            self.assertEqual(enc.cache_policy, serval.FountainCachePolicy.NO_DFS)

        # 5. Legacy-library graceful fallback (when F3-Alt symbols are absent).
        patches = [mock.patch.object(lib, sym, None) for sym in _ffi._EXT_FOUNTAIN_INCREMENTAL_REBASE]
        for p in patches:
            p.start()
        try:
            ws_fb = serval.fountain_encoder_workspace_bytes(16, 64)
            self.assertGreater(ws_fb, 0)
            with self.assertRaises(serval.ServalUnsupportedError):
                serval.fountain_encoder_workspace_bytes(16, 64, incremental_epoch_rebase=True)
            with self.assertRaises(serval.ServalUnsupportedError):
                serval.FountainEncoder(16, 64, incremental_epoch_rebase=True)
            with serval.FountainEncoder(16, 64) as leg_enc:
                self.assertFalse(leg_enc.incremental_epoch_rebase)
                leg_enc.reset(16, 64, incremental_epoch_rebase=False)
                with self.assertRaises(serval.ServalUnsupportedError):
                    leg_enc.reset(16, 64, incremental_epoch_rebase=True)
        finally:
            for p in reversed(patches):
                p.stop()

    def test_f2a_random_repair_index_modes_parity_borrow_guards_gc_and_concurrency(self) -> None:
        lib = _ffi.get_library()
        if not _ffi.has_extension_group(lib, _ffi._EXT_FOUNTAIN_RANDOM_REPAIR_INDEX):
            self.skipTest("loaded libserval lacks Wave D F2-A exports")

        # 1. Enum values, mode names, and sizing helpers across all 3 modes.
        self.assertEqual(int(serval.RandomRepairIndexMode.BALANCED), 0)
        self.assertEqual(int(serval.RandomRepairIndexMode.FAST), 1)
        self.assertEqual(int(serval.RandomRepairIndexMode.COMPACT), 2)
        for mode, exp_name in (
            (serval.RandomRepairIndexMode.BALANCED, "Balanced"),
            (serval.RandomRepairIndexMode.FAST, "Fast"),
            (serval.RandomRepairIndexMode.COMPACT, "Compact"),
        ):
            self.assertEqual(mode.name_c(), exp_name)
            self.assertEqual(serval.random_repair_index_mode_name(mode), exp_name)
        self.assertEqual(serval.random_repair_index_mode_name(999), "Unknown")
        with self.assertRaises(TypeError):
            serval.random_repair_index_mode_name(True)  # type: ignore[arg-type]

        # Monotonicity at large K (log_t >= 9 -> Compact <= Balanced <= Fast).
        ws_c = serval.FountainRandomRepairIndex.workspace_bytes(
            512, 64, mode=serval.RandomRepairIndexMode.COMPACT
        )
        ws_b = serval.FountainRandomRepairIndex.workspace_bytes(
            512, 64, mode=serval.RandomRepairIndexMode.BALANCED
        )
        ws_f = serval.FountainRandomRepairIndex.workspace_bytes(
            512, 64, mode=serval.RandomRepairIndexMode.FAST
        )
        self.assertGreater(ws_c, 0)
        self.assertLessEqual(ws_c, ws_b)
        self.assertLessEqual(ws_b, ws_f)
        self.assertEqual(ws_b, serval.fountain_random_repair_index_workspace_bytes(512, 64))
        self.assertEqual(serval.FountainRandomRepairIndex.workspace_bytes(0, 64), 0)
        self.assertEqual(serval.FountainRandomRepairIndex.workspace_bytes(16, 0), 0)
        self.assertEqual(serval.FountainRandomRepairIndex.workspace_bytes(16, 64, mode=99), 0)
        self.assertEqual(
            serval.FountainRandomRepairIndex.init_scratch_bytes(16, 64, max_threads=129), 0
        )
        self.assertEqual(
            serval.FountainRandomRepairIndex.emit_scratch_bytes(16, 64, max_threads=129), 0
        )

        # 2. Bit-exact parity across ALL 3 modes, odd S, Tier 1/2/3 & 2^32-1 horizon, external scratch & pool.
        k, s = 20, 37
        pkts = _make_packets(k, s, seed=0xD402)
        max_rep = serval.fountain_max_repair_count(k)
        wire_max = serval.fountain_max_repair_wire_bytes(s)
        sample_indices = [0, 7, 223, 224, 65503, 65504, 100_000, 1_000_007, 1 << 24, max_rep - 1]

        with serval.ThreadPool(4) as pool, serval.FountainEncoder(k, s, pool=pool) as enc:
            # Unfinalized encoder rejected cleanly AND borrow rolled back!
            with self.assertRaises(serval.ServalInvalidArgumentError):
                serval.FountainRandomRepairIndex(enc)
            self.assertEqual(enc._state.active_borrows, set())

            enc.encode_block(pkts)
            refs = {idx: enc.emit_repair_const(idx) for idx in sample_indices}

            # Invalid mode & undersized init_scratch fail cleanly AND roll back borrow!
            with self.assertRaises(serval.ServalInvalidArgumentError):
                serval.FountainRandomRepairIndex(enc, mode=99)
            self.assertEqual(enc._state.active_borrows, set())
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                serval.FountainRandomRepairIndex(enc, init_scratch=bytearray(0))
            self.assertEqual(enc._state.active_borrows, set())
            init_sz_1t = serval.FountainRandomRepairIndex.init_scratch_bytes(k, s, max_threads=1)
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                serval.FountainRandomRepairIndex(enc, init_scratch=bytearray(init_sz_1t - 1))
            self.assertEqual(enc._state.active_borrows, set())

            for mode in (
                serval.RandomRepairIndexMode.BALANCED,
                serval.RandomRepairIndexMode.FAST,
                serval.RandomRepairIndexMode.COMPACT,
            ):
                init_sc = bytearray(
                    serval.FountainRandomRepairIndex.init_scratch_bytes(
                        k, s, mode=mode, max_threads=pool.num_threads
                    )
                )
                emit_sc_sz = serval.FountainRandomRepairIndex.emit_scratch_bytes(
                    k, s, mode=mode, max_threads=pool.num_threads
                )
                emit_sc = bytearray(emit_sc_sz)
                with serval.FountainRandomRepairIndex(
                    enc, mode=mode, pool=pool, init_scratch=init_sc
                ) as ridx:
                    self.assertEqual(ridx.source_count, k)
                    self.assertEqual(ridx.domain_size, serval.fountain_domain_size(k))
                    self.assertEqual(ridx.packet_bytes, s)
                    self.assertEqual(ridx.mode, mode)
                    for r_i in sample_indices:
                        got = ridx.emit_repair(r_i, pool=pool, scratch=emit_sc)
                        self.assertEqual(got, refs[r_i], f"F2-A mismatch mode={mode} idx={r_i}")
                        out_buf = bytearray(wire_max)
                        n_w = ridx.emit_repair_into(r_i, out_buf, pool=pool, scratch=emit_sc)
                        self.assertEqual(n_w, len(refs[r_i]))
                        self.assertEqual(bytes(out_buf[:n_w]), refs[r_i])
                    # Auto-alloc scratch=None & memoryview slice output.
                    arena = bytearray(wire_max + 8)
                    with memoryview(arena)[4 : 4 + wire_max] as mv_out:
                        n_w = ridx.emit_repair_into(sample_indices[-1], mv_out)
                        self.assertEqual(bytes(mv_out[:n_w]), refs[sample_indices[-1]])
                    # Optional NumPy ndarray zero-copy output when numpy is available.
                    try:
                        import numpy as np  # type: ignore[import-not-found]
                    except ImportError:
                        np = None
                    if np is not None:
                        np_out = np.zeros(wire_max, dtype=np.uint8)
                        with _ffi.BufferPinSet() as np_pins:
                            np_pin = np_pins.add_writable(np_out, name="np_out")
                            self.assertEqual(np_pin.addr, int(np_out.ctypes.data))
                        n_np = ridx.emit_repair_into(sample_indices[5], np_out, scratch=emit_sc)
                        self.assertEqual(bytes(np_out[:n_np]), refs[sample_indices[5]])

                    # Error precedence: bad index & undersized out beat overlap ValueError; undersized scratch -> WorkspaceTooSmall.
                    ov = bytearray(max(wire_max, emit_sc_sz))
                    with self.assertRaises(serval.ServalCapacityExceededError):
                        ridx.emit_repair(max_rep)
                    with self.assertRaises(serval.ServalCapacityExceededError):
                        ridx.emit_repair_into(max_rep, ov, scratch=ov)
                    tiny_out = bytearray(1)
                    with self.assertRaises(serval.ServalInvalidSizeError):
                        ridx.emit_repair_into(0, tiny_out, scratch=tiny_out)
                    with self.assertRaises(ValueError):
                        ridx.emit_repair_into(0, ov, scratch=ov)
                    sentinel = bytearray(b"\xA5" * wire_max)
                    with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                        ridx.emit_repair_into(0, sentinel, scratch=bytearray(0))
                    self.assertEqual(sentinel, bytearray(b"\xA5" * wire_max))

        # 3. Exhaustive borrowed-encoder mutator guards, concurrent const reads, multi-borrow & close order.
        with serval.FountainEncoder(4, 16) as enc:
            pk4 = _make_packets(4, 16, seed=0xD403)
            enc.encode_block(pk4)
            with ExitStack() as stack:
                idx1 = stack.enter_context(
                    serval.FountainRandomRepairIndex(enc, mode=serval.RandomRepairIndexMode.BALANCED)
                )
                idx2 = stack.enter_context(
                    serval.FountainRandomRepairIndex(enc, mode=serval.RandomRepairIndexMode.COMPACT)
                )
                self.assertEqual(enc._state.active_borrow_count(), 2)
                b16 = bytearray(16)
                mutator_calls = [
                    ("close", lambda: enc.close()),
                    ("reset", lambda: enc.reset(4, 16)),
                    ("add_source_packet", lambda: enc.add_source_packet(0, b16)),
                    ("finalize_source", lambda: enc.finalize_source()),
                    ("encode_block", lambda: enc.encode_block(pk4)),
                    ("encode_block_flat", lambda: enc.encode_block_flat(b"".join(pk4))),
                    ("emit_repair", lambda: enc.emit_repair(0)),
                    ("emit_repair_into", lambda: enc.emit_repair_into(0, b16)),
                    ("emit_repair_batch", lambda: enc.emit_repair_batch(0, 1)),
                    ("emit_repair_batch_into", lambda: enc.emit_repair_batch_into(0, [b16])),
                    ("emit_repair_batch_flat_into", lambda: enc.emit_repair_batch_flat_into(0, 1, b16)),
                    ("emit_repair_set", lambda: enc.emit_repair_set([0])),
                    ("emit_repair_set_into", lambda: enc.emit_repair_set_into([0], [b16])),
                    ("emit_repair_set_flat_into", lambda: enc.emit_repair_set_flat_into([0], b16)),
                ]
                for mname, fn in mutator_calls:
                    with self.assertRaisesRegex(
                        serval.ServalInvalidArgumentError,
                        r"dependent (?:FountainRandomRepairIndex )?handle\(s\)",
                        msg=f"borrowed enc.{mname} allowed",
                    ):
                        fn()
                self.assertFalse(enc.closed)
                # Read-only properties & const emits remain 100% usable while borrowed!
                self.assertTrue(enc.finalized)
                self.assertEqual(enc.source_count, 4)
                c0 = enc.emit_repair_const(0)
                self.assertEqual(idx1.emit_repair(0), c0)
                self.assertEqual(idx2.emit_repair(0), c0)

                # Closing idx1 alone still keeps enc borrowed by idx2 (idempotent double close on idx1).
                idx1.close()
                idx1.close()
                self.assertTrue(idx1.closed)
                with self.assertRaises(serval.ServalClosedError):
                    idx1.emit_repair(0)
                with self.assertRaisesRegex(
                    serval.ServalInvalidArgumentError, r"dependent handle\(s\)"
                ):
                    enc.close()
            # Once all dependent indices close, enc mutators & close() succeed cleanly!
            self.assertEqual(enc._state.active_borrow_count(), 0)
            _ = enc.emit_repair(0)
            enc.reset(4, 16)
        self.assertTrue(enc.closed)
        with self.assertRaises(serval.ServalClosedError):
            serval.FountainRandomRepairIndex(enc)
        # Closed encoder takes precedence over closed pool (consistent receiver-first order).
        closed_pool = serval.ThreadPool(1)
        closed_pool.close()
        with self.assertRaisesRegex(serval.ServalClosedError, "FountainEncoder"):
            serval.FountainRandomRepairIndex(enc, pool=closed_pool)
        with self.assertRaises(TypeError):
            serval.FountainRandomRepairIndex("not_an_encoder")  # type: ignore[arg-type]

        # 3-thread lock-order freedom: concurrent emit_repair_batch_const + index create + pool.close() never deadlocks.
        # Verify returned bytes on every non-closed call AND prove live operations genuinely overlapped pool.close().
        const_ok_total = 0
        idx_ok_total = 0
        for it in range(16):
            with ExitStack() as stack:
                p_race = stack.enter_context(serval.ThreadPool(2))
                e_race = stack.enter_context(serval.FountainEncoder(8, 32))
                e_race.encode_block(_make_packets(8, 32, seed=0xD40A))
                exp_batch = e_race.emit_repair_batch_const(0, 4)
                barrier = threading.Barrier(3)
                errs_race: list[BaseException] = []
                counts = [0, 0]  # [const_ok, idx_ok]

                def t_const() -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        try:
                            got_b = e_race.emit_repair_batch_const(0, 4, pool=p_race)
                        except serval.ServalClosedError:
                            return
                        if got_b != exp_batch:
                            raise AssertionError("emit_repair_batch_const bytes mismatch")
                        counts[0] += 1
                    except BaseException as exc:
                        errs_race.append(exc)

                def t_idx() -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        try:
                            ri_r = serval.FountainRandomRepairIndex(e_race, pool=p_race)
                        except serval.ServalClosedError:
                            return
                        try:
                            # emit_repair(0) takes no pool -> must NEVER raise ServalClosedError!
                            got_r0 = ri_r.emit_repair(0)
                            if got_r0 != exp_batch[0]:
                                raise AssertionError("index emit_repair bytes mismatch")
                            counts[1] += 1
                        finally:
                            ri_r.close()
                    except BaseException as exc:
                        errs_race.append(exc)

                def t_close(_delay: bool = (it % 2 == 0)) -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        if _delay:
                            time.sleep(0.0005)  # Encourage overlap with live pool borrows on even rounds.
                        p_race.close()
                    except BaseException as exc:
                        errs_race.append(exc)

                threads = [
                    threading.Thread(target=fn) for fn in (t_const, t_idx, t_close)
                ]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=10.0)
                    self.assertFalse(th.is_alive(), "3-thread lock-order race deadlocked!")
                self.assertEqual(errs_race, [])
                self.assertTrue(p_race.closed)
                const_ok_total += counts[0]
                idx_ok_total += counts[1]
        self.assertGreater(const_ok_total, 0, "expected live const emit overlap before pool.close()")
        self.assertGreater(idx_ok_total, 0, "expected live index create overlap before pool.close()")

        # Concurrent idx.close() linearizability: whichever thread returns from idx.close()
        # immediately sees parent unborrowed and can call enc.reset() / enc.close() with zero races!
        for _ in range(16):
            with serval.FountainEncoder(4, 16) as e_lin:
                e_lin.encode_block(_make_packets(4, 16, seed=0xD40B))
                idx_lin = serval.FountainRandomRepairIndex(e_lin)
                try:
                    bar_lin = threading.Barrier(2)
                    lin_errs: list[BaseException] = []

                    def closer_and_reset() -> None:
                        try:
                            bar_lin.wait(timeout=5.0)
                            idx_lin.close()
                            # Immediately after idx_lin.close() returns, parent MUST NOT be borrowed!
                            e_lin.reset(4, 16)
                        except BaseException as exc:
                            lin_errs.append(exc)

                    t1 = threading.Thread(target=closer_and_reset)
                    t2 = threading.Thread(target=closer_and_reset)
                    t1.start()
                    t2.start()
                    t1.join(timeout=10.0)
                    t2.join(timeout=10.0)
                    self.assertFalse(t1.is_alive() or t2.is_alive())
                    self.assertEqual(lin_errs, [])
                    self.assertTrue(idx_lin.closed)
                    self.assertEqual(e_lin._state.active_borrow_count(), 0)
                finally:
                    idx_lin.close()

        # 4. Parent keepalive after dropping `enc`, cycle-free refcounting, and adversarial cyclic-GC order.
        enc_ka = serval.FountainEncoder(8, 33)
        pk8 = _make_packets(8, 33, seed=0xD404)
        enc_ka.encode_block(pk8)
        ref_r = enc_ka.emit_repair_const(70_000)
        idx_ka = serval.FountainRandomRepairIndex(enc_ka)
        w_enc = weakref_ref(enc_ka)
        w_idx = weakref_ref(idx_ka)
        del enc_ka
        gc.collect()
        self.assertIsNotNone(w_enc())  # Kept alive by idx_ka._parent_encoder!
        self.assertEqual(idx_ka.emit_repair(70_000), ref_r)
        idx_ka.close()
        del idx_ka
        gc.collect()
        self.assertIsNone(w_idx())
        self.assertIsNone(w_enc())

        # Cycle-free refcounting (with cyclic GC disabled).
        gc_was = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            e_cf = serval.FountainEncoder(4, 16)
            e_cf.encode_block(_make_packets(4, 16, seed=0xD405))
            i_cf = serval.FountainRandomRepairIndex(e_cf)
            we_cf, wi_cf = weakref_ref(e_cf), weakref_ref(i_cf)
            wse_cf, wsi_cf = weakref_ref(e_cf._state), weakref_ref(i_cf._state)
            del i_cf, e_cf
            self.assertIsNone(wi_cf())
            self.assertIsNone(we_cf())
            self.assertIsNone(wsi_cf())
            self.assertIsNone(wse_cf())
        finally:
            if gc_was:
                gc.enable()

        # Adversarial finalizer order: parent finalized BEFORE child -> safely deferred, then settled on child finalize!
        e_adv = serval.FountainEncoder(4, 16)
        e_adv.encode_block(_make_packets(4, 16, seed=0xD406))
        ref_adv = e_adv.emit_repair_const(5)
        i_adv = serval.FountainRandomRepairIndex(e_adv)
        e_st = e_adv._state
        i_st = i_adv._state
        _ffi._finalize_handle_state(e_st)  # Parent finalized first while borrowed!
        self.assertIsNotNone(e_st.slot)  # Must NOT have been destroyed prematurely!
        self.assertIn(e_st, _ffi._pending_destroy_snapshot())
        self.assertEqual(i_adv.emit_repair(5), ref_adv)  # Child remains 100% valid!
        _ffi._finalize_handle_state(i_st)  # Child finalizes -> releases parent -> settles deferred destroy!
        self.assertIsNone(i_st.slot)
        self.assertIsNone(e_st.slot)
        self.assertNotIn(e_st, _ffi._pending_destroy_snapshot())

        # Same-thread cyclic-GC deadlock freedom (P1-1 & P1-8):
        # 1) Finalizing an unreachable child while the SAME thread holds parent.exclusive_lock() OR shared_lock().
        with serval.FountainEncoder(4, 16) as e_gc:
            e_gc.encode_block(_make_packets(4, 16, seed=0xD40C))
            for use_excl in (True, False):
                c_idx = serval.FountainRandomRepairIndex(e_gc)
                # Break Python ref via a self-cycle so ONLY cyclic gc.collect() collects c_idx!
                c_cycle: list[Any] = [c_idx]
                c_cycle.append(c_cycle)
                c_st = c_idx._state
                del c_idx, c_cycle
                self.assertEqual(e_gc._state.active_borrow_count(), 1)
                lk_ctx = e_gc._state.exclusive_lock() if use_excl else e_gc._state.shared_lock()
                with lk_ctx:
                    gc.collect()  # Must NOT deadlock on same-thread parent lock!
                self.assertIsNone(c_st.slot)
                self.assertEqual(e_gc._state.active_borrow_count(), 0)

        # 2) Deferred parent on _retry_head + SAME thread holds that parent's shared/exclusive lock while
        #    cyclic GC finalizes an unreachable child and runs _retry_pending_destroys() -> zero deadlock!
        for use_excl in (True, False):
            e_def = serval.FountainEncoder(4, 16)
            e_def.encode_block(_make_packets(4, 16, seed=0xD40D))
            i_def = serval.FountainRandomRepairIndex(e_def)
            e_def_st = e_def._state
            _ffi._finalize_handle_state(e_def_st)  # Deferred onto _retry_head while borrowed.
            self.assertIn(e_def_st, _ffi._pending_destroy_snapshot())
            i_cycle: list[Any] = [i_def]
            i_cycle.append(i_cycle)
            i_def_st = i_def._state
            del i_def, i_cycle
            lk_ctx = e_def_st.exclusive_lock() if use_excl else e_def_st.shared_lock()
            with lk_ctx:
                gc.collect()  # Child finalizes & calls _retry_pending_destroys(non-blocking) -> zero deadlock!
                self.assertIsNone(i_def_st.slot)
                self.assertEqual(e_def_st.active_borrow_count(), 0)
                self.assertIsNotNone(e_def_st.slot)  # Deferred safely while lock is held!
            # Once lock is released, next retry settles e_def_st cleanly.
            _ffi._retry_pending_destroys()
            self.assertIsNone(e_def_st.slot)
            self.assertNotIn(e_def_st, _ffi._pending_destroy_snapshot())

        # Non-OK destroy rollback keeps parent borrow intact (P1-2).
        with serval.FountainEncoder(4, 16) as e_nfail:
            e_nfail.encode_block(_make_packets(4, 16, seed=0xD40E))
            i_nfail = serval.FountainRandomRepairIndex(e_nfail)
            real_dest = i_nfail._state.destroy_fn
            try:
                i_nfail._state.destroy_fn = lambda _p: int(serval.Status.INVALID_ARGUMENT)
                with self.assertRaises(serval.ServalInvalidArgumentError):
                    i_nfail.close()
                self.assertFalse(i_nfail.closed)
                self.assertEqual(e_nfail._state.active_borrow_count(), 1)
                self.assertIsNotNone(i_nfail._state.borrowed_parent)
            finally:
                i_nfail._state.destroy_fn = real_dest
                i_nfail.close()
            self.assertEqual(e_nfail._state.active_borrow_count(), 0)

        # Interrupted index creation BEFORE vs AFTER native fill (P1-3 & P1-7):
        #   - before fill (retaining __new__ instance!): parent borrow released immediately without GC;
        #   - after fill (retaining __new__ instance!): eager self.close() destroys filled child & unborrows immediately;
        #   - after fill with close() skipped (safety net): parent stays borrowed until GC finalizer destroys child!
        with serval.FountainEncoder(4, 16) as enc_ki:
            enc_ki.encode_block(_make_packets(4, 16, seed=0xD409))
            real_create = lib.serval_fountain_random_repair_index_create

            def ki_before(*args: Any) -> int:
                raise KeyboardInterrupt("before native fill")

            def ki_after(*args: Any) -> int:
                st_ok = int(real_create(*args))
                self.assertEqual(st_ok, 0)
                raise KeyboardInterrupt("after native fill")

            idx_ki_before = serval.FountainRandomRepairIndex.__new__(serval.FountainRandomRepairIndex)
            with mock.patch.object(lib, "serval_fountain_random_repair_index_create", side_effect=ki_before):
                with self.assertRaises(KeyboardInterrupt):
                    idx_ki_before.__init__(enc_ki)  # type: ignore[misc]
            self.assertTrue(idx_ki_before.closed)
            self.assertEqual(enc_ki._state.active_borrow_count(), 0)

            idx_ki_after = serval.FountainRandomRepairIndex.__new__(serval.FountainRandomRepairIndex)
            with mock.patch.object(lib, "serval_fountain_random_repair_index_create", side_effect=ki_after):
                with self.assertRaises(KeyboardInterrupt):
                    idx_ki_after.__init__(enc_ki)  # type: ignore[misc]
            self.assertTrue(idx_ki_after.closed)
            self.assertIsNone(idx_ki_after._state.slot)  # Eagerly destroyed -> zero traceback leak!
            self.assertEqual(enc_ki._state.active_borrow_count(), 0)

            # Safety-net GC cleanup if eager close() was itself skipped/interrupted:
            idx_ki_gc = serval.FountainRandomRepairIndex.__new__(serval.FountainRandomRepairIndex)
            with (
                mock.patch.object(lib, "serval_fountain_random_repair_index_create", side_effect=ki_after),
                mock.patch.object(idx_ki_gc, "close", side_effect=lambda: None),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    idx_ki_gc.__init__(enc_ki)  # type: ignore[misc]
            self.assertTrue(idx_ki_gc.closed)
            self.assertEqual(enc_ki._state.active_borrow_count(), 1)  # Parent stays protected!
            with self.assertRaises(serval.ServalInvalidArgumentError):
                enc_ki.close()
            del idx_ki_gc
            gc.collect()  # Armed GC finalizer destroys filled native child & unborrows parent!
            self.assertEqual(enc_ki._state.active_borrow_count(), 0)

        # 5. 8-thread concurrent emission on ONE shared (encoder, index) pair + shared ThreadPool.
        k_c, s_c = 16, 65
        pk_c = _make_packets(k_c, s_c, seed=0xD407)
        wire_c = serval.fountain_max_repair_wire_bytes(s_c)
        idxs_c = [0, 5, 250, 65536, 131_072 + 19, 1_048_576 + 3, 2_097_152 + 7, 10_000_003]
        with (
            serval.ThreadPool(4) as pool_c,
            serval.FountainEncoder(k_c, s_c) as enc_c,
        ):
            enc_c.encode_block(pk_c)
            expected_c = [enc_c.emit_repair_const(r) for r in idxs_c]
            sc_1t_sz = serval.FountainRandomRepairIndex.emit_scratch_bytes(k_c, s_c, max_threads=1)
            sc_4t_sz = serval.FountainRandomRepairIndex.emit_scratch_bytes(k_c, s_c, max_threads=4)
            with serval.FountainRandomRepairIndex(enc_c, pool=pool_c) as ridx_c:
                start_bar = threading.Barrier(8)

                def worker(tid: int) -> None:
                    use_pool = pool_c if (tid % 2 == 0) else None
                    sc_local = bytearray(sc_4t_sz if use_pool is not None else sc_1t_sz)
                    out_local = bytearray(wire_c)
                    start_bar.wait(timeout=10.0)
                    for step in range(len(idxs_c)):
                        pos = (tid + step) % len(idxs_c)
                        r_id = idxs_c[pos]
                        exp = expected_c[pos]
                        got_b = ridx_c.emit_repair(r_id, pool=use_pool, scratch=sc_local)
                        if got_b != exp:
                            raise AssertionError(f"thread {tid} emit_repair mismatch at {r_id}")
                        n_w = ridx_c.emit_repair_into(
                            r_id, out_local, pool=use_pool, scratch=sc_local
                        )
                        if bytes(out_local[:n_w]) != exp:
                            raise AssertionError(f"thread {tid} emit_repair_into mismatch at {r_id}")
                        if enc_c.emit_repair_const(r_id) != exp:
                            raise AssertionError(f"thread {tid} parent const emit mismatch at {r_id}")

                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                    futs = [ex.submit(worker, tid) for tid in range(8)]
                    for fut in futs:
                        fut.result()

        # 6. Legacy-library graceful ServalUnsupportedError when F2-A group absent.
        patches = [mock.patch.object(lib, sym, None) for sym in _ffi._EXT_FOUNTAIN_RANDOM_REPAIR_INDEX]
        for p in patches:
            p.start()
        try:
            with self.assertRaises(serval.ServalUnsupportedError):
                serval.RandomRepairIndexMode.BALANCED.name_c()
            with self.assertRaises(serval.ServalUnsupportedError):
                serval.random_repair_index_mode_name(0)
            with self.assertRaises(serval.ServalUnsupportedError):
                serval.FountainRandomRepairIndex.workspace_bytes(16, 64)
            with serval.FountainEncoder(4, 16) as enc_leg:
                enc_leg.encode_block(_make_packets(4, 16, seed=0xD408))
                with self.assertRaises(serval.ServalUnsupportedError):
                    serval.FountainRandomRepairIndex(enc_leg)
        finally:
            for p in reversed(patches):
                p.stop()

    def test_74a_decoder_verify_extra_packet_parity_displacement_errors_and_concurrency(self) -> None:
        lib = _ffi.get_library()
        if not _ffi.has_extension_group(lib, _ffi._EXT_FOUNTAIN_VERIFY_EXTRA):
            self.skipTest("loaded libserval lacks Wave D 7.4a exports")

        # 1. Scratch sizing helper (module & static) + invalid arguments.
        k, s = 12, 37
        sc_1t = serval.FountainDecoder.verify_extra_scratch_bytes(k, s, max_threads=1)
        sc_4t = serval.fountain_decoder_verify_extra_scratch_bytes(k, s, max_threads=4)
        self.assertGreater(sc_1t, 0)
        self.assertGreaterEqual(sc_4t, sc_1t)
        self.assertEqual(serval.FountainDecoder.verify_extra_scratch_bytes(0, s), 0)
        self.assertEqual(serval.FountainDecoder.verify_extra_scratch_bytes(k, 0), 0)
        self.assertEqual(serval.FountainDecoder.verify_extra_scratch_bytes(k, s, max_threads=129), 0)

        pkts = _make_packets(k, s, seed=0xD410)
        r_idxs = [0, 1, 2, 3, 4, 240, 245, 70_000, 131_072 + 5]
        with serval.FountainEncoder(k, s) as enc:
            enc.encode_block(pkts)
            reps = {ri: enc.emit_repair(ri) for ri in r_idxs}

        def flip_bit(buf: bytes, byte_pos: int = 0, bit_mask: int = 0x01) -> bytes:
            ba = bytearray(buf)
            ba[byte_pos] ^= bit_mask
            return bytes(ba)

        with serval.ThreadPool(4) as pool, serval.FountainDecoder(k, s) as dec:
            # Fewer than K packets -> ServalNeedMorePacketsError (even on retained duplicate ID & tiny scratch!).
            for i in range(k - 2):
                dec.add_packet(i, pkts[i])
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                dec.verify_extra_packet(k - 1, pkts[k - 1], scratch=bytearray(0))
            with self.assertRaises(serval.ServalNeedMorePacketsError):
                dec.verify_extra_packet(0, pkts[0], scratch=bytearray(0))

            # Add 2 repairs -> now exact K packets resident (sources 0..k-3 + repairs 0, 1).
            pid_r0 = serval.fountain_repair_packet_id(k, 0)
            pid_r1 = serval.fountain_repair_packet_id(k, 1)
            dec.add_packet(pid_r0, reps[0])
            dec.add_packet(pid_r1, reps[1])
            self.assertTrue(dec.can_decode)

            # Valid extra source (missing from canonical K) -> True; 1-bit flip -> False!
            sc_buf = bytearray(sc_4t)
            self.assertTrue(dec.verify_extra_packet(k - 2, pkts[k - 2], pool=pool, scratch=sc_buf))
            self.assertFalse(
                dec.verify_extra_packet(k - 2, flip_bit(pkts[k - 2], 13, 0x80), pool=pool, scratch=sc_buf)
            )
            # Valid extra repairs across Tier 1, Tier 2, Tier 3 -> True; 1-bit flip -> False!
            for ri in (2, 240, 70_000, 131_072 + 5):
                pid_ri = serval.fountain_repair_packet_id(k, ri)
                self.assertTrue(dec.verify_extra_packet(pid_ri, reps[ri]))
                self.assertFalse(dec.verify_extra_packet(pid_ri, flip_bit(reps[ri], s - 1, 0x04)))

            # Canonical duplicate (source or resident repair) -> ServalDuplicatePacketError (even with tiny scratch!).
            with self.assertRaises(serval.ServalDuplicatePacketError):
                dec.verify_extra_packet(0, pkts[0], scratch=bytearray(0))
            with self.assertRaises(serval.ServalDuplicatePacketError):
                dec.verify_extra_packet(pid_r1, reps[1], scratch=bytearray(0))

            # Out-of-horizon packet_id -> ServalCapacityExceededError.
            with self.assertRaises(serval.ServalCapacityExceededError):
                dec.verify_extra_packet(0xFFFFFFFF, reps[70_000], scratch=bytearray(0))

            # Invalid payload length -> ServalInvalidSizeError (before WorkspaceTooSmall).
            with self.assertRaises(serval.ServalInvalidSizeError):
                dec.verify_extra_packet(k - 1, pkts[k - 1][:-1], scratch=bytearray(0))

            # Undersized scratch -> ServalWorkspaceTooSmallError.
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                dec.verify_extra_packet(k - 1, pkts[k - 1], scratch=bytearray(0))
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                dec.verify_extra_packet(k - 1, pkts[k - 1], scratch=bytearray(sc_1t - 1))

            # Overlapping data & scratch -> ValueError.
            ov_pkt = bytearray(pkts[k - 1])
            with self.assertRaises(ValueError):
                dec.verify_extra_packet(k - 1, ov_pkt, scratch=ov_pkt)

            # Displaced surplus repair test: ingest missing source (k - 2), which evicts highest-coord
            # canonical repair pid_r1; then pid_r1 MUST be accepted as a distinct (K+1)-th check!
            dec.add_packet(k - 2, pkts[k - 2])
            self.assertTrue(dec.verify_extra_packet(pid_r1, reps[1], scratch=sc_buf))
            self.assertFalse(dec.verify_extra_packet(pid_r1, flip_bit(reps[1], 5, 0x10), scratch=sc_buf))
            # Meanwhile pid_r0 is still canonical -> still raises ServalDuplicatePacketError!
            with self.assertRaises(serval.ServalDuplicatePacketError):
                dec.verify_extra_packet(pid_r0, reps[0])

            # 8-thread concurrent quiescent verification on ONE shared FountainDecoder (barrier-synchronized)!
            checks = [
                (k - 1, pkts[k - 1], True),
                (k - 1, flip_bit(pkts[k - 1], 0, 0x01), False),
                (serval.fountain_repair_packet_id(k, 2), reps[2], True),
                (serval.fountain_repair_packet_id(k, 240), flip_bit(reps[240], 10, 0x20), False),
                (serval.fountain_repair_packet_id(k, 70_000), reps[70_000], True),
                (pid_r1, reps[1], True),
            ]
            v_bar = threading.Barrier(8)

            def v_worker(tid: int) -> None:
                use_pool = pool if (tid % 2 == 0) else None
                sc_loc = bytearray(sc_4t if use_pool is not None else sc_1t)
                v_bar.wait(timeout=10.0)
                for step in range(12):
                    pid_c, data_c, exp_ok = checks[(tid + step) % len(checks)]
                    got_ok = dec.verify_extra_packet(pid_c, data_c, pool=use_pool, scratch=sc_loc)
                    if got_ok is not exp_ok:
                        raise AssertionError(f"thread {tid} verify mismatch for pid={pid_c}")
                    # Concurrent property reads remain lock-free too.
                    if not dec.can_decode or dec.source_count != k:
                        raise AssertionError("decoder state corrupted")

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for fut in [ex.submit(v_worker, tid) for tid in range(8)]:
                    fut.result()

            # Works cleanly immediately after decode_block() on an independently seeded second block
            # with a DIFFERENT missing-source set (proving prior block state was replaced cleanly)!
            pkts2 = _make_packets(k, s, seed=0xD419)
            with serval.FountainEncoder(k, s) as enc2:
                enc2.encode_block(pkts2)
                reps2 = {ri: enc2.emit_repair(ri) for ri in (0, 1, 2)}
            blk_ids = list(range(k - 2)) + [serval.fountain_repair_packet_id(k, r) for r in (0, 1)]
            blk_pkts = pkts2[: k - 2] + [reps2[0], reps2[1]]
            self.assertEqual(dec.decode_block(blk_ids, blk_pkts), pkts2)
            # pid_r1 was displaced in block 1, but IS canonical in block 2 -> must raise DuplicatePacket!
            with self.assertRaises(serval.ServalDuplicatePacketError):
                dec.verify_extra_packet(pid_r1, reps2[1])
            # Both missing sources (k - 2, k - 1) and extra repair 2 verify against block 2 (NOT block 1!).
            self.assertTrue(dec.verify_extra_packet(k - 2, pkts2[k - 2]))
            self.assertFalse(dec.verify_extra_packet(k - 2, pkts[k - 2]))  # Block-1 payload rejected!
            self.assertTrue(dec.verify_extra_packet(k - 1, pkts2[k - 1]))
            self.assertFalse(dec.verify_extra_packet(k - 1, flip_bit(pkts2[k - 1], 7, 0x02)))
            self.assertTrue(dec.verify_extra_packet(serval.fountain_repair_packet_id(k, 2), reps2[2]))

            # Dual arrival-order invariance on displaced surplus repair:
            # Order A: (k - 1) repairs + highest repair -> late source 0 evicts highest repair.
            # Order B: source 0 -> (k - 1) repairs -> surplus highest repair ignored.
            with serval.FountainEncoder(k, s) as enc_ao:
                enc_ao.encode_block(pkts)
                r_all = [enc_ao.emit_repair(i) for i in range(k)]
            pid_last_r = serval.fountain_repair_packet_id(k, k - 1)
            for order_a in (True, False):
                dec.reset(k, s)
                if order_a:
                    for i in range(k):
                        dec.add_packet(serval.fountain_repair_packet_id(k, i), r_all[i])
                    dec.add_packet(0, pkts[0])
                else:
                    dec.add_packet(0, pkts[0])
                    for i in range(k):
                        dec.add_packet(serval.fountain_repair_packet_id(k, i), r_all[i])
                self.assertTrue(dec.verify_extra_packet(pid_last_r, r_all[k - 1]))
                self.assertFalse(dec.verify_extra_packet(pid_last_r, flip_bit(r_all[k - 1], 2, 0x40)))
                with self.assertRaises(serval.ServalDuplicatePacketError):
                    dec.verify_extra_packet(0, pkts[0])

        # K=1 edge case & legacy ServalUnsupportedError fallback.
        with serval.FountainEncoder(1, 19) as enc1, serval.FountainDecoder(1, 19) as dec1:
            p0 = _make_packets(1, 19, seed=0xD411)[0]
            enc1.encode_block([p0])
            r0 = enc1.emit_repair(0)
            dec1.add_packet(0, p0)
            self.assertTrue(dec1.verify_extra_packet(serval.fountain_repair_packet_id(1, 0), r0))
            self.assertFalse(
                dec1.verify_extra_packet(serval.fountain_repair_packet_id(1, 0), flip_bit(r0, 3, 0x08))
            )

        patches = [mock.patch.object(lib, sym, None) for sym in _ffi._EXT_FOUNTAIN_VERIFY_EXTRA]
        for p in patches:
            p.start()
        try:
            with self.assertRaises(serval.ServalUnsupportedError):
                serval.FountainDecoder.verify_extra_scratch_bytes(4, 16)
            with serval.FountainDecoder(4, 16) as dec_leg:
                with self.assertRaises(serval.ServalUnsupportedError):
                    dec_leg.verify_extra_packet(0, b"\0" * 16)
        finally:
            for p in reversed(patches):
                p.stop()

    def test_75a_decode_plan_multi_stripe_sizing_errors_numpy_and_concurrency(self) -> None:
        lib = _ffi.get_library()
        if not _ffi.has_extension_group(lib, _ffi._EXT_FOUNTAIN_DECODE_PLAN):
            self.skipTest("loaded libserval lacks Wave D 7.5a exports")

        k = 16
        # Hybrid geometry: 11 surviving sources + 5 repairs spanning Tier 1, Tier 2, Tier 3 (+ 1 surplus repair).
        surv_ids = [0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 15]
        lost_ids = [i for i in range(k) if i not in surv_ids]
        rep_idxs = [0, 1, 240, 70_000, 131_072 + 9, 262_144 + 3]
        pkt_ids = surv_ids + [serval.fountain_repair_packet_id(k, ri) for ri in rep_idxs]
        pkt_cnt = len(pkt_ids)  # K + 1 = 17 (surplus repair)

        # 1. Sizing helpers & invalid args.
        ws_plan = serval.FountainDecodePlan.workspace_bytes(k, pkt_ids)
        init_sc_sz_1t = serval.FountainDecodePlan.init_scratch_bytes(k, pkt_ids, max_threads=1)
        init_sc_sz = serval.FountainDecodePlan.init_scratch_bytes(k, pkt_ids, max_threads=4)
        self.assertGreater(ws_plan, 0)
        self.assertGreater(init_sc_sz_1t, 0)
        self.assertGreaterEqual(init_sc_sz, init_sc_sz_1t)
        self.assertEqual(ws_plan, serval.fountain_decode_plan_workspace_bytes(k, pkt_ids))
        self.assertEqual(
            init_sc_sz, serval.fountain_decode_plan_init_scratch_bytes(k, pkt_ids, max_threads=4)
        )
        self.assertEqual(serval.FountainDecodePlan.workspace_bytes(0, pkt_ids), 0)
        self.assertEqual(serval.FountainDecodePlan.workspace_bytes(k, []), 0)
        self.assertEqual(serval.FountainDecodePlan.init_scratch_bytes(k, pkt_ids, max_threads=129), 0)
        self.assertEqual(serval.FountainDecodePlan.stripe_scratch_bytes(0, 64), 0)
        self.assertEqual(serval.FountainDecodePlan.stripe_scratch_bytes(k, 0), 0)
        self.assertEqual(serval.FountainDecodePlan.stripe_scratch_bytes(k, 64, max_threads=129), 0)

        # Create error precedence: empty -> NeedMorePackets; out-of-horizon -> CapacityExceeded; dup -> DuplicatePacket.
        # Note: for power-of-two K=16 (T=16), 0xFFFFFFFF is the valid final Tier-3 repair; for K=15 (T=16), 0xFFFFFFFF is out-of-horizon.
        with self.assertRaises(serval.ServalNeedMorePacketsError):
            serval.FountainDecodePlan(k, [])
        with self.assertRaises(serval.ServalNeedMorePacketsError):
            serval.FountainDecodePlan(k, [0xFFFFFFFF], init_scratch=bytearray(0))
        with self.assertRaises(serval.ServalCapacityExceededError):
            serval.FountainDecodePlan(k - 1, [0xFFFFFFFF], init_scratch=bytearray(0))
        with self.assertRaises(serval.ServalDuplicatePacketError):
            serval.FountainDecodePlan(k, [0, 0], init_scratch=bytearray(0))
        with self.assertRaises(serval.ServalWorkspaceTooSmallError):
            serval.FountainDecodePlan(k, pkt_ids, init_scratch=bytearray(0))
        with self.assertRaises(serval.ServalWorkspaceTooSmallError):
            serval.FountainDecodePlan(k, pkt_ids, init_scratch=bytearray(init_sc_sz_1t - 1))

        # 2. Build ONE immutable plan and reuse it across MULTIPLE stripes of DIFFERENT payload sizes S!
        # Use dense_block_min_packets=4 & dense+sparse hybrid repairs so both dense_block_count and sparse_repair_count are non-zero & verified exact!
        hybrid_cfg = serval.FountainConfig(dense_block_min_packets=4, direct_cauchy_max_erasures=0)
        hyb_surv = list(range(10))
        hyb_rep_idxs = [0, 1, 2, 3, 70_000, 131_072 + 9]
        hyb_ids = hyb_surv + [serval.fountain_repair_packet_id(k, ri) for ri in hyb_rep_idxs]
        with serval.FountainDecodePlan(k, hyb_ids, config=hybrid_cfg) as hyb_plan:
            hyb_src = _make_packets(k, 37, seed=0xD421)
            with serval.FountainEncoder(k, 37) as hyb_enc:
                hyb_enc.encode_block(hyb_src)
                hyb_in = [hyb_src[i] for i in hyb_surv] + [hyb_enc.emit_repair(ri) for ri in hyb_rep_idxs]
            hyb_rows, hyb_st = hyb_plan.decode_stripe(37, hyb_in)
            self.assertEqual(hyb_rows, hyb_src)
            self.assertGreater(hyb_plan.dense_block_count, 0)
            self.assertGreater(hyb_plan.sparse_repair_count, 0)
            self.assertEqual(hyb_plan.dense_block_count, hyb_st.dense_block_count)
            self.assertEqual(hyb_plan.sparse_repair_count, hyb_st.sparse_repair_count)

        init_sc = bytearray(init_sc_sz)
        with (
            serval.ThreadPool(4) as pool,
            serval.FountainDecodePlan(k, pkt_ids, pool=pool, init_scratch=init_sc) as plan,
        ):
            self.assertEqual(plan.source_count, k)
            self.assertEqual(plan.domain_size, serval.fountain_domain_size(k))
            self.assertEqual(plan.input_packet_count, pkt_cnt)
            self.assertEqual(plan.lost_source_count, len(lost_ids))
            self.assertEqual(plan.active_tier, serval.Tier.TIER32)
            self.assertEqual(plan.packet_ids, tuple(pkt_ids))

            for s_stripe in (37, 64, 513):
                # Tight plan_stripe_scratch_bytes <= conservative stripe_scratch_bytes!
                for t_cnt in (1, 4):
                    tight = plan.plan_stripe_scratch_bytes(s_stripe, max_threads=t_cnt)
                    cons = serval.FountainDecodePlan.stripe_scratch_bytes(
                        k, s_stripe, packet_count=pkt_cnt, max_threads=t_cnt
                    )
                    self.assertGreater(tight, 0)
                    self.assertLessEqual(tight, cons)

                src_pkts = _make_packets(k, s_stripe, seed=0xD420 + s_stripe)
                with serval.FountainEncoder(k, s_stripe) as enc:
                    enc.encode_block(src_pkts)
                    in_pkts = [src_pkts[i] for i in surv_ids] + [enc.emit_repair(ri) for ri in rep_idxs]

                tight_4t = plan.plan_stripe_scratch_bytes(s_stripe, max_threads=4)
                sc_stripe = bytearray(tight_4t)

                # (a) Allocating decode_stripe (outputs=None) -> (list[bytes], stats)
                rows, st_alloc = plan.decode_stripe(
                    s_stripe, in_pkts, pool=pool, scratch=sc_stripe
                )
                self.assertEqual(rows, src_pkts)
                self.assertEqual(st_alloc.k, k)
                self.assertEqual(st_alloc.lost_source_count, len(lost_ids))
                self.assertEqual(st_alloc.dense_block_count, plan.dense_block_count)
                self.assertEqual(st_alloc.sparse_repair_count, plan.sparse_repair_count)
                self.assertEqual(st_alloc.active_tier, serval.Tier.TIER32)

                # (b) Zero-copy decode_stripe(outputs=...) with None for surviving source slots!
                outs: list[Optional[bytearray]] = [
                    None if i in surv_ids else bytearray(s_stripe) for i in range(k)
                ]
                st_into = plan.decode_stripe(
                    s_stripe, in_pkts, outputs=outs, pool=pool, scratch=sc_stripe
                )
                self.assertEqual(st_into.lost_source_count, len(lost_ids))
                for i in lost_ids:
                    self.assertEqual(bytes(outs[i]), src_pkts[i])  # type: ignore[arg-type]

                # (c) Contiguous decode_stripe_contiguous + decode_stripe_flat_into alias (custom strides & packet_lens).
                wire_max = serval.fountain_max_repair_wire_bytes(s_stripe)
                in_stride = wire_max + 7
                out_stride = s_stripe + 5
                flat_in = bytearray(pkt_cnt * in_stride)
                pkt_lens = [len(p) for p in in_pkts]
                for row_i, p in enumerate(in_pkts):
                    flat_in[row_i * in_stride : row_i * in_stride + len(p)] = p
                flat_out = bytearray(k * out_stride)
                st_flat = plan.decode_stripe_contiguous(
                    s_stripe,
                    flat_in,
                    flat_out,
                    in_row_stride=in_stride,
                    out_row_stride=out_stride,
                    packet_lens=pkt_lens,
                    pool=pool,
                    scratch=sc_stripe,
                )
                self.assertEqual(st_flat.lost_source_count, len(lost_ids))
                for i in range(k):
                    self.assertEqual(
                        bytes(flat_out[i * out_stride : i * out_stride + s_stripe]), src_pkts[i]
                    )

                flat_out2 = bytearray(k * s_stripe)
                st_alias = plan.decode_stripe_flat_into(
                    s_stripe,
                    flat_in,
                    flat_out2,
                    in_row_stride=in_stride,
                    packet_lens=pkt_lens,
                )
                self.assertEqual(st_alias.k, k)
                self.assertEqual(bytes(flat_out2), b"".join(src_pkts))

                # Optional NumPy ndarray buffers when numpy is available.
                try:
                    import numpy as np  # type: ignore[import-not-found]
                except ImportError:
                    np = None
                if np is not None and s_stripe == 37:
                    np_in = np.frombuffer(flat_in, dtype=np.uint8)
                    np_out = np.zeros(k * s_stripe, dtype=np.uint8)
                    with _ffi.BufferPinSet() as np_pins:
                        pin_in = np_pins.add_readonly(np_in, name="np_in")
                        pin_out = np_pins.add_writable(np_out, name="np_out")
                        self.assertEqual(pin_in.addr, int(np_in.ctypes.data))
                        self.assertEqual(pin_out.addr, int(np_out.ctypes.data))
                    st_np = plan.decode_stripe_contiguous(
                        s_stripe,
                        np_in,
                        np_out,
                        in_row_stride=in_stride,
                        packet_lens=pkt_lens,
                        scratch=sc_stripe,
                    )
                    self.assertEqual(st_np.lost_source_count, len(lost_ids))
                    self.assertEqual(bytes(np_out), b"".join(src_pkts))

            # Closed ThreadPool on decode_stripe fails with ServalClosedError and ZERO K*S slab allocation (P2-B).
            closed_p2 = serval.ThreadPool(1)
            closed_p2.close()
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("slab")):
                with self.assertRaises(serval.ServalClosedError):
                    plan.decode_stripe(37, in_pkts, pool=closed_p2)

            # 3. Validation, error precedence, and zero K*S allocation on huge S.
            s_err = 37
            src_err = _make_packets(k, s_err, seed=0xD425)
            with serval.FountainEncoder(k, s_err) as enc_e:
                enc_e.encode_block(src_err)
                in_err = [bytearray(src_err[i]) for i in surv_ids] + [
                    bytearray(enc_e.emit_repair(ri)) for ri in rep_idxs
                ]
            with self.assertRaises(serval.ServalInvalidSizeError):
                plan.decode_stripe(0, in_err)
            huge_s = 1 << (ctypes.sizeof(ctypes.c_size_t) * 8 - 2)
            with mock.patch("serval.fountain.alloc_bytearray", side_effect=AssertionError("slab")):
                with self.assertRaises(serval.ServalInvalidSizeError):
                    plan.decode_stripe(huge_s, in_err)
            with self.assertRaises(serval.ServalInvalidSizeError):
                plan.decode_stripe(s_err, in_err[:-1])
            with self.assertRaises(serval.ServalInvalidSizeError):
                plan.decode_stripe_into(s_err, in_err, [bytearray(s_err)] * (k - 1))
            # None for a LOST source slot raises ServalInvalidArgumentError (beats overlap AND WorkspaceTooSmall!).
            bad_lost_outs: list[Optional[bytearray]] = [bytearray(s_err) for _ in range(k)]
            bad_lost_outs[lost_ids[0]] = None
            bad_lost_outs[surv_ids[0]] = in_err[0]
            with self.assertRaises(serval.ServalInvalidArgumentError):
                plan.decode_stripe_into(s_err, in_err, bad_lost_outs, scratch=bytearray(0))
            # Undersized output raises ServalInvalidSizeError (beats overlap ValueError).
            small_outs = [bytearray(s_err) for _ in range(k)]
            small_outs[0] = bytearray(1)
            small_outs[1] = in_err[0]
            with self.assertRaises(serval.ServalInvalidSizeError):
                plan.decode_stripe_into(s_err, in_err, small_outs)
            # Overlap with valid sizes raises ValueError.
            ov_outs = [bytearray(s_err) for _ in range(k)]
            ov_outs[0] = in_err[0]
            with self.assertRaises(ValueError):
                plan.decode_stripe_into(s_err, in_err, ov_outs)
            # Undersized stripe scratch -> ServalWorkspaceTooSmallError.
            tight_1t = plan.plan_stripe_scratch_bytes(s_err, max_threads=1)
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                plan.decode_stripe(s_err, in_err, scratch=bytearray(0))
            with self.assertRaises(serval.ServalWorkspaceTooSmallError):
                plan.decode_stripe(s_err, in_err, scratch=bytearray(tight_1t - 1))
            # Contiguous wrong packet_count / wrong packet_lens / undersized out / overlap.
            wire_err = serval.fountain_max_repair_wire_bytes(s_err)
            flat_e_in = bytearray(b"".join(bytes(p).ljust(wire_err, b"\0") for p in in_err))
            flat_e_out = bytearray(k * s_err)
            with self.assertRaises(serval.ServalInvalidSizeError):
                plan.decode_stripe_contiguous(s_err, flat_e_in, flat_e_out, packet_count=pkt_cnt - 1)
            with self.assertRaises(serval.ServalInvalidArgumentError):
                plan.decode_stripe_contiguous(s_err, flat_e_in, flat_e_out, packet_lens=[s_err])
            with self.assertRaises(serval.ServalInvalidSizeError):
                plan.decode_stripe_contiguous(s_err, flat_e_in, bytearray(1))
            ov_slab = bytearray(max(len(flat_e_in), len(flat_e_out)))
            ov_slab[: len(flat_e_in)] = flat_e_in
            with self.assertRaises(ValueError):
                plan.decode_stripe_contiguous(s_err, ov_slab, ov_slab)

            # 4. 8-thread concurrent lockstep multi-stripe decode on ONE shared FountainDecodePlan!
            stripe_specs: list[tuple[int, list[bytes], list[bytes], bytearray]] = []
            for idx_s, s_val in enumerate((29, 37, 48, 65, 99, 128, 173, 256)):
                s_src = _make_packets(k, s_val, seed=0xD430 + idx_s)
                with serval.FountainEncoder(k, s_val) as enc_s:
                    enc_s.encode_block(s_src)
                    s_in = [s_src[i] for i in surv_ids] + [enc_s.emit_repair(ri) for ri in rep_idxs]
                w_s = serval.fountain_max_repair_wire_bytes(s_val)
                s_flat = bytearray(b"".join(p.ljust(w_s, b"\0") for p in s_in))
                stripe_specs.append((s_val, s_src, s_in, s_flat))

            p_bar = threading.Barrier(8)

            def p_worker(tid: int) -> None:
                use_pool = pool if (tid % 2 == 0) else None
                t_eff = pool.num_threads if use_pool is not None else 1
                p_bar.wait(timeout=10.0)
                for step in range(4):
                    s_val, s_src, s_in, s_flat = stripe_specs[(tid + step) % len(stripe_specs)]
                    sc_loc = bytearray(plan.plan_stripe_scratch_bytes(s_val, max_threads=t_eff))
                    got_rows, st1 = plan.decode_stripe(
                        s_val, s_in, pool=use_pool, scratch=sc_loc
                    )
                    if got_rows != s_src or st1.lost_source_count != len(lost_ids):
                        raise AssertionError(f"thread {tid} decode_stripe mismatch S={s_val}")
                    out_flat_loc = bytearray(k * s_val)
                    st2 = plan.decode_stripe_contiguous(
                        s_val, s_flat, out_flat_loc, pool=use_pool, scratch=sc_loc
                    )
                    if bytes(out_flat_loc) != b"".join(s_src) or st2.k != k:
                        raise AssertionError(f"thread {tid} decode_stripe_contiguous mismatch S={s_val}")

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for fut in [ex.submit(p_worker, tid) for tid in range(8)]:
                    fut.result()

        # Closed plan raises ServalClosedError.
        self.assertTrue(plan.closed)
        with self.assertRaises(serval.ServalClosedError):
            _ = plan.source_count
        with self.assertRaises(serval.ServalClosedError):
            plan.plan_stripe_scratch_bytes(32)
        with self.assertRaises(serval.ServalClosedError):
            plan.decode_stripe(32, [b"\0" * 32] * pkt_cnt)

        # Cycle-free refcounting with cyclic GC disabled.
        gc_was = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            pl_cf = serval.FountainDecodePlan(4, [0, 1, 2, 3])
            wp_cf, wsp_cf = weakref_ref(pl_cf), weakref_ref(pl_cf._state)
            del pl_cf
            self.assertIsNone(wp_cf())
            self.assertIsNone(wsp_cf())
        finally:
            if gc_was:
                gc.enable()

        # Legacy-library graceful ServalUnsupportedError when 7.5a group absent.
        patches = [mock.patch.object(lib, sym, None) for sym in _ffi._EXT_FOUNTAIN_DECODE_PLAN]
        for p in patches:
            p.start()
        try:
            with self.assertRaises(serval.ServalUnsupportedError):
                serval.FountainDecodePlan.workspace_bytes(4, [0, 1, 2, 3])
            with self.assertRaises(serval.ServalUnsupportedError):
                serval.FountainDecodePlan(4, [0, 1, 2, 3])
        finally:
            for p in reversed(patches):
                p.stop()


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
