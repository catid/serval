from __future__ import annotations

import contextlib
import io

import copy
import pickle
import struct
import subprocess
import sys
import threading
import unittest

import serval
from serval._ffi import _find_library_path


def make_packet(seq: int, length: int, tag: int) -> bytes:
    out = bytearray(length)
    x = (0xD1B54A32D192ED03 ^ ((seq * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) ^ tag) & 0xFFFFFFFFFFFFFFFF
    for off in range(0, length, 8):
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
        chunk = struct.pack("<Q", z)
        end = min(off + 8, length)
        out[off:end] = chunk[: end - off]
    return bytes(out)


class TestServal(unittest.TestCase):
    def test_common_introspection_and_pool(self) -> None:
        self.assertEqual(serval.abi_version(), serval.ABI_VERSION)
        self.assertTrue(serval.version_string())
        self.assertTrue(serval.status_string(serval.Status.OK))
        self.assertTrue(serval.tier_name(serval.Tier.TIER_16))
        self.assertTrue(serval.isa_name(serval.Isa.SCALAR))
        self.assertTrue(serval.active_isa_name())
        self.assertTrue(serval.host_max_isa_name())
        self.assertTrue(serval.isa_supported(serval.Isa.SCALAR))
        self.assertTrue(serval.isa_supported(serval.host_max_isa()))

        serval.set_forced_isa(serval.Isa.SCALAR)
        self.assertTrue(serval.has_forced_isa())
        self.assertEqual(serval.active_isa(), serval.Isa.SCALAR)
        serval.clear_forced_isa()
        self.assertFalse(serval.has_forced_isa())

        with serval.ThreadPool(4) as pool:
            self.assertEqual(pool.num_threads, 4)

        with self.assertRaises(serval.ServalError) as cm:
            serval.ThreadPool(129)
        self.assertEqual(cm.exception.status, serval.Status.INVALID_ARGUMENT)

    def test_v1_streaming_gf16_gf32_mt_batch_callback_and_framing(self) -> None:
        with serval.ThreadPool(4) as pool:
            for field, sched, mt in (
                (serval.ParityField.GF16, serval.ChunkSchedule.FLAT256, False),
                (serval.ParityField.GF32, serval.ChunkSchedule.DYADIC_RAMP, False),
                (serval.ParityField.GF16, serval.ChunkSchedule.FLAT256, True),
            ):
                cfg = serval.StreamConfig.default()
                cfg.packet_bytes = 257
                cfg.window_size = 64
                cfg.parity_field = field
                cfg.chunk_schedule = sched
                cfg.max_chunk_size = 32
                cfg.key_seed = 0x1234

                p_arg = pool if mt else None
                with (
                    serval.StreamEncoder(cfg, pool=p_arg) as enc,
                    serval.StreamDecoder(cfg, pool=p_arg) as dec,
                ):
                    self.assertEqual(enc.num_threads, 4 if mt else 1)
                    self.assertEqual(dec.num_threads, 4 if mt else 1)
                    self.assertEqual(enc.repair_wire_bytes, serval.repair_wire_bytes(257, field))
                    self.assertEqual(dec.window_size, 64)

                    dec.set_verify_wire_consistency(True)
                    self.assertTrue(dec.verify_wire_consistency)

                    cb_seqs: list[int] = []
                    dec.set_recover_callback(lambda seq, data: cb_seqs.append(seq) if len(data) == 257 else None)

                    total = 48
                    dropped = {4, 5, 17, 29, 30, 31}
                    pkts = [make_packet(s, 257, 77) for s in range(total)]
                    for seq in range(total):
                        enc.add_source_packet(seq, pkts[seq])
                        if seq not in dropped:
                            dec.add_source_packet(seq, pkts[seq])

                    self.assertEqual(enc.window_start, 0)
                    self.assertEqual(enc.window_end_exclusive, total)
                    self.assertEqual(enc.active_window_count, total)
                    self.assertTrue(dec.has_source_packet(0))
                    self.assertFalse(dec.has_source_packet(4))
                    self.assertEqual(dec.copy_source_packet(0), pkts[0])

                    h0, r0 = enc.emit_repair()
                    self.assertEqual(enc.next_repair_seq, 1)

                    # Verify all 4 wire framing profiles.
                    w32 = h0.serialize()
                    self.assertEqual(serval.RepairHeader.deserialize(w32), h0)
                    _ = h0.is_canonical_anchored()
                    if h0.compact_size() > 0:
                        cb = h0.serialize_compact()
                        hc, used = serval.RepairHeader.deserialize_compact(cb)
                        self.assertEqual(used, len(cb))
                        self.assertEqual(hc.win_start, h0.win_start)
                    if h0.relative_size() > 0:
                        rb = h0.serialize_relative()
                        hr, used = serval.RepairHeader.deserialize_relative(rb, 0, 100)
                        self.assertEqual(used, len(rb))
                        self.assertEqual(hr.win_start, h0.win_start)

                    b = serval.CompactFrame.serialize_compact_source(17)
                    self.assertEqual(serval.CompactFrame.compact_source_size(17), len(b))
                    self.assertEqual(serval.CompactFrame.compact_size_from_prefix(b), len(b))
                    f, _ = serval.CompactFrame.deserialize_compact(b)
                    self.assertEqual(f.source_seq, 17)
                    b2 = serval.CompactFrame.serialize_compact_repair(h0)
                    f2, _ = serval.CompactFrame.deserialize_compact(b2)
                    self.assertEqual(f2.kind, serval.CompactFrameKind.REPAIR)

                    sb = serval.CompactFrame.serialize_short_source(17)
                    self.assertEqual(serval.CompactFrame.short_source_size(17), len(sb))
                    self.assertEqual(serval.CompactFrame.short_size_from_prefix(sb), len(sb))
                    sf, _ = serval.CompactFrame.deserialize_short(sb)
                    self.assertEqual(sf.source_seq, 17)
                    sb2 = serval.CompactFrame.serialize_short_repair(h0)
                    self.assertEqual(serval.CompactFrame.short_repair_size(h0), len(sb2))
                    sf2, _ = serval.CompactFrame.deserialize_short(sb2)
                    self.assertEqual(sf2.kind, serval.CompactFrameKind.REPAIR)

                    rb1 = serval.CompactFrame.serialize_relative_source(17)
                    self.assertEqual(serval.CompactFrame.relative_source_size(17), len(rb1))
                    self.assertEqual(serval.CompactFrame.relative_size_from_prefix(rb1), len(rb1))
                    rf1, _ = serval.CompactFrame.deserialize_relative(rb1, 0, 100)
                    self.assertEqual(rf1.source_seq, 17)
                    rb2 = serval.CompactFrame.serialize_relative_repair(h0)
                    self.assertEqual(serval.CompactFrame.relative_repair_size(h0), len(rb2))
                    rf2, _ = serval.CompactFrame.deserialize_relative(rb2, 0, 100)
                    self.assertEqual(rf2.kind, serval.CompactFrameKind.REPAIR)

                    # Single + pointer batch (2) + contiguous batch (3) = 6 repairs.
                    dec.add_repair_packet(h0, r0)
                    self.assertGreaterEqual(dec.active_equation_count, 1)
                    self.assertGreaterEqual(dec.unresolved_erasure_count, 1)

                    hb, rb = enc.emit_repair_batch(2)
                    dec.add_repair_batch(hb, rb)

                    stride = enc.repair_wire_bytes
                    flat = bytearray(3 * stride)
                    hc = enc.emit_repair_batch_contiguous(3, flat, stride)
                    dec.add_repair_batch_contiguous(hc, flat, stride)

                    self.assertEqual(dec.recovered_count, len(dropped))
                    self.assertEqual(len(cb_seqs), len(dropped))
                    got: dict[int, bytes] = {}
                    while True:
                        item = dec.pop_recovered()
                        if item is None:
                            break
                        got[item[0]] = item[1]
                    for d in dropped:
                        self.assertEqual(got[d], pkts[d])

                    st = dec.stats()
                    self.assertEqual(st.packets_recovered, len(dropped))

                    enc.advance_window(20)
                    self.assertEqual(enc.window_start, 20)
                    enc.reset()
                    dec.set_recover_callback(None)
                    dec.reset()
                    self.assertEqual(dec.recovered_count, 0)

    def test_v2_streaming_r4_r6_and_lazy_horizon(self) -> None:
        self.assertTrue(serval.wire_profile_name(serval.WireProfile.V2_STREAM_R4))
        self.assertTrue(serval.wire_profile_name(serval.WireProfile.V2_STREAM_T32))

        seed = bytes(range(1, 33))
        for law, flags in (
            (serval.V2CodingLaw.DEFAULT, serval.V2Flags.NONE),
            (serval.V2CodingLaw.R4_D5, serval.V2Flags.NONE),
            (serval.V2CodingLaw.R6_ORTHO, serval.V2Flags.NONE),
            (serval.V2CodingLaw.DEFAULT, serval.V2Flags.M2_LAZY_HORIZON),
        ):
            opts = serval.V2Options(
                serval.WireProfile.V2_STREAM_R4,
                w=64,
                packet_bytes=192,
                u_cap=32,
                v_max=64,
                coding_law=law,
                flags=flags,
                session_epoch=1,
                code_seed=seed,
            )
            self.assertGreater(serval.StreamV2Encoder.workspace_bytes(opts), 0)
            self.assertGreater(serval.StreamV2Decoder.workspace_bytes(opts), 0)

            with serval.StreamV2Encoder(opts) as enc, serval.StreamV2Decoder(opts) as dec:
                n = 40
                dropped = {3, 4, 15, 22, 23}
                pkts = [make_packet(s, 192, 0xABCD) for s in range(n)]
                got: dict[int, bytes] = {}
                r_ord = 0

                def drain() -> None:
                    for rs, rtier, rd in dec.drain_recovered():
                        self.assertEqual(rtier, serval.UepTier.HIGH)
                        got[rs] = rd

                for seq in range(n):
                    enc.add_source(seq, pkts[seq])
                    if seq not in dropped:
                        while True:
                            try:
                                dec.add_source(seq, pkts[seq])
                                break
                            except serval.ServalError as e:
                                if e.status == serval.Status.NEED_DRAIN:
                                    drain()
                                    continue
                                raise
                    if seq in (6, 16, 25, 39):
                        for _ in range(2):
                            wire = enc.emit_repair(r_ord)
                            self.assertEqual(len(wire), 192)
                            while True:
                                try:
                                    dec.add_repair(r_ord, seq, wire)
                                    break
                                except serval.ServalError as e:
                                    if e.status == serval.Status.DEPENDENT_REPAIR:
                                        break
                                    if e.status == serval.Status.NEED_DRAIN:
                                        drain()
                                        continue
                                    raise
                            drain()
                            r_ord += 1

                if flags & serval.V2Flags.M2_LAZY_HORIZON:
                    wire = enc.emit_repair(r_ord)
                    while True:
                        try:
                            dec.add_repair(r_ord, n - 1, wire)
                            break
                        except serval.ServalError as e:
                            if e.status == serval.Status.DEPENDENT_REPAIR:
                                break
                            if e.status == serval.Status.NEED_DRAIN:
                                drain()
                                continue
                            raise
                    drain()

                for d in dropped:
                    self.assertEqual(got[d], pkts[d])

                enc.reset(2)
                dec.reset(2)
                enc.add_source(0, pkts[0])
                dec.add_source(0, pkts[0])

    def test_v2_streaming_t32_variable_length_67b(self) -> None:
        opts = serval.V2Options(serval.WireProfile.V2_STREAM_T32, reorder_capacity=32)
        with serval.StreamV2Encoder(opts) as enc, serval.StreamV2Decoder(opts) as dec:
            n = 36
            dropped = {0, 7, 8, 21}
            lengths = {0: 0, 7: 1, 8: 64, 21: 37}
            pkts = [make_packet(s, lengths.get(s, (s * 13) % 65), 0x732) for s in range(n)]
            got: dict[int, bytes] = {}
            r_ord = 0

            for seq in range(n):
                enc.add_source(seq, pkts[seq])
                if seq not in dropped:
                    dec.add_source(seq, pkts[seq])
                if seq in (2, 10, 24, n - 1):
                    for _ in range(2):
                        wire = enc.emit_repair(r_ord)
                        self.assertEqual(len(wire), 67)
                        try:
                            dec.add_repair(r_ord, seq, wire)
                        except serval.ServalError as e:
                            if e.status != serval.Status.DEPENDENT_REPAIR:
                                raise
                        for rs, rtier, rd in dec.drain_recovered():
                            self.assertEqual(rtier, serval.UepTier.HIGH)
                            got[rs] = rd
                        r_ord += 1

            for d in dropped:
                self.assertEqual(got[d], pkts[d])

        # S2-P2-1: Popping a 0-byte T32 recovery into a 0-capacity bytearray consumes it cleanly (not NULL probe).
        with serval.StreamV2Encoder(opts) as e0, serval.StreamV2Decoder(opts) as d0:
            e0.add_source(0, b"")
            w0 = e0.emit_repair(0)
            d0.add_repair(0, 0, w0)
            res = d0.pop_recovered_into(bytearray())
            self.assertEqual(res, (0, serval.UepTier.HIGH, 0))
            self.assertIsNone(d0.pop_recovered())

    def test_lifecycle_hardening_copy_callback_concurrency_and_symbols(self) -> None:
        # L3: copy / deepcopy / pickle forbidden on all native handle wrappers
        cfg = serval.StreamConfig.default()
        cfg.packet_bytes = 128
        cfg.window_size = 32
        opts = serval.V2Options(serval.WireProfile.V2_STREAM_T32)
        with (
            serval.ThreadPool(2) as pool,
            serval.StreamEncoder(cfg) as e1,
            serval.StreamDecoder(cfg) as d1,
            serval.StreamV2Encoder(opts) as e2,
            serval.StreamV2Decoder(opts) as d2,
        ):
            for obj in (pool, e1, d1, e2, d2):
                with self.assertRaises(TypeError):
                    copy.copy(obj)
                with self.assertRaises(TypeError):
                    copy.deepcopy(obj)
                with self.assertRaises(TypeError):
                    pickle.dumps(obj)

            # L1: In-callback close() is refused cleanly without dropping handle or freeing trampoline,
            # and in-callback set_recover_callback() safely retires the active trampoline!
            in_cb_close_errs: list[serval.Status] = []
            swapped_seqs: list[int] = []

            def cb_second(seq: int, data: bytes) -> None:
                swapped_seqs.append(seq)

            def cb_first(seq: int, data: bytes) -> None:
                try:
                    d1.close()
                except serval.ServalError as exc:
                    if exc.status is not None:
                        in_cb_close_errs.append(exc.status)
                d1.set_recover_callback(cb_second)

            d1.set_recover_callback(cb_first)
            p0 = make_packet(0, 128, 1)
            p1 = make_packet(1, 128, 1)
            p2 = make_packet(2, 128, 1)
            e1.add_source_packet(0, p0)
            e1.add_source_packet(1, p1)
            e1.add_source_packet(2, p2)
            d1.add_source_packet(0, p0)
            hb, rb = e1.emit_repair_batch(2)
            d1.add_repair_batch(hb, rb)
            self.assertEqual(in_cb_close_errs, [serval.Status.INVALID_ARGUMENT])
            self.assertEqual(swapped_seqs, [2])
            self.assertIsNotNone(d1._raw)

        # L2: Concurrent worker threads racing against close() must never crash or UAF
        for _ in range(8):
            v2e = serval.StreamV2Encoder(opts)
            payload = make_packet(0, 32, 9)
            stop = threading.Event()

            def spam() -> None:
                s = 0
                while not stop.is_set():
                    try:
                        v2e.add_source(s, payload)
                        _ = v2e.emit_repair(s)
                        s += 1
                    except serval.ServalError:
                        break

            t1 = threading.Thread(target=spam)
            t2 = threading.Thread(target=spam)
            t1.start()
            t2.start()
            v2e.close()
            stop.set()
            t1.join()
            t2.join()

        # L5: On Linux ELF, verify _libserval.so exports exact 103 global text symbols (101 SERVAL_1.0 + 2 py helpers)
        if sys.platform.startswith("linux"):
            so_path = _find_library_path()
            nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
            exported_t = [
                ln.split()[-1]
                for ln in nm_out.splitlines()
                if len(ln.split()) >= 3 and ln.split()[1] in ("T", "W")
            ]
            leaked_cpp = [s for s in exported_t if s.startswith("_Z")]
            self.assertEqual(leaked_cpp, [])
            self.assertEqual(len(exported_t), 103)
            ver_out = subprocess.check_output(["readelf", "-V", "-W", str(so_path)], text=True)
            self.assertIn(".gnu.version_d", ver_out)
            self.assertIn("Name: SERVAL_1.0", ver_out)
            dyn_out = subprocess.check_output(["readelf", "--dyn-syms", "-W", str(so_path)], text=True)
            ver_funcs = [
                ln.split()[7]
                for ln in dyn_out.splitlines()
                if len(ln.split()) >= 8 and ln.split()[6] != "UND" and ln.split()[3] == "FUNC"
            ]
            self.assertEqual(len(ver_funcs), 103)
            self.assertTrue(all(fn.endswith("@@SERVAL_1.0") for fn in ver_funcs))

    def test_l4_positive_statuses_and_l2_reentrant_arg_and_unraisable_callback(self) -> None:
        r4_enc_opts = serval.V2Options(serval.WireProfile.V2_STREAM_R4, w=64, packet_bytes=64)
        r4_dec_opts = serval.V2Options(
            serval.WireProfile.V2_STREAM_R4, w=64, packet_bytes=64, u_cap=2, v_max=4, reorder_capacity=16
        )
        with serval.StreamV2Encoder(r4_enc_opts) as r4e, serval.StreamV2Decoder(r4_dec_opts) as r4d:
            pkts = [make_packet(s, 64, 0x91) for s in range(8)]
            for s, p in enumerate(pkts):
                r4e.add_source(s, p)
            rep0 = r4e.emit_repair(0)
            rep1 = r4e.emit_repair(1)
            self.assertEqual(r4d.try_add_repair(0, 7, rep0), serval.Status.NEED_MORE_PACKETS)
            self.assertTrue(serval.Status.NEED_MORE_PACKETS.is_informational)
            for s in range(7):
                self.assertEqual(r4d.try_add_source(s, pkts[s]), serval.Status.OK)
            # Before draining recovered seq 7, M2-DEC returns Status.NEED_DRAIN (3) without raising!
            self.assertEqual(r4d.try_add_repair(1, 7, rep1), serval.Status.NEED_DRAIN)
            self.assertTrue(serval.Status.NEED_DRAIN.is_informational)
            rec = r4d.drain_recovered()
            self.assertEqual(rec, [(7, serval.UepTier.HIGH, pkts[7])])
            self.assertEqual(r4d.try_add_repair(1, 7, rep1), serval.Status.DEPENDENT_REPAIR)
            self.assertTrue(serval.Status.DEPENDENT_REPAIR.is_informational)

        t32_opts = serval.V2Options(serval.WireProfile.V2_STREAM_T32)

        d_reent = serval.StreamV2Decoder(t32_opts)

        class ReentrantClosingSeq:
            def __init__(self) -> None:
                self.closed_called = False

            def __index__(self) -> int:
                self.closed_called = True
                d_reent.close()
                return 0

        rseq = ReentrantClosingSeq()
        with self.assertRaises(serval.ServalError) as ctx:
            d_reent.add_source(rseq, b"abc")  # type: ignore[arg-type]
        self.assertEqual(ctx.exception.status, serval.Status.INVALID_ARGUMENT)
        self.assertTrue(rseq.closed_called)
        self.assertIsNone(d_reent._raw)

        cfg = serval.StreamConfig.default()
        cfg.packet_bytes = 64
        cfg.window_size = 32
        with serval.StreamEncoder(cfg) as e1, serval.StreamDecoder(cfg) as d1:
            p0 = make_packet(0, 64, 3)
            p1 = make_packet(1, 64, 3)
            e1.add_source_packet(0, p0)
            e1.add_source_packet(1, p1)
            d1.add_source_packet(0, p0)
            h0, r0 = e1.emit_repair()

            seen_unraisable: list[tuple[str, str]] = []
            orig_hook = sys.unraisablehook

            def checking_hook(args: object) -> None:
                seen_unraisable.append((type(args).__name__, getattr(args, "exc_type").__name__))
                buf = io.StringIO()
                with contextlib.redirect_stderr(buf):
                    sys.__unraisablehook__(args)

            def bad_cb(seq: int, payload: bytes) -> None:
                raise ValueError(f"cb-err-{seq}")

            d1.set_recover_callback(bad_cb)
            sys.unraisablehook = checking_hook
            try:
                self.assertEqual(d1.try_add_repair_packet(h0, r0), serval.Status.OK)
            finally:
                sys.unraisablehook = orig_hook

            self.assertEqual(seen_unraisable, [("UnraisableHookArgs", "ValueError")])
            self.assertIsInstance(d1.last_callback_error, ValueError)
            popped = d1.pop_callback_error()
            self.assertIsInstance(popped, ValueError)
            self.assertIsNone(d1.last_callback_error)

        # R42-P1-5: Stateful __index__ passed to emit_repair_batch() must be converted ONCE before self._ptr()!
        e_batch = serval.StreamEncoder(cfg)
        e_batch.add_source_packet(0, make_packet(0, 64, 5))

        class StatefulClosingCount:
            def __init__(self) -> None:
                self.calls = 0

            def __index__(self) -> int:
                self.calls += 1
                e_batch.close()
                return 2

        sc = StatefulClosingCount()
        with self.assertRaises(serval.ServalError) as bctx:
            e_batch.emit_repair_batch(sc)  # type: ignore[arg-type]
        self.assertEqual(bctx.exception.status, serval.Status.INVALID_ARGUMENT)
        self.assertEqual(sc.calls, 1)


    def test_v2_uep_prioritized_recovery_and_errors(self) -> None:
        self.assertEqual(serval.wire_profile_name(serval.WireProfile.V2_STREAM_UEP), "V2_STREAM_UEP")
        self.assertEqual(serval.repair_max_wire_bytes(serval.V2Options(serval.WireProfile.V2_STREAM_R4, packet_bytes=192)), 192)
        self.assertEqual(serval.repair_max_wire_bytes(serval.V2Options(serval.WireProfile.V2_STREAM_T32)), 67)
        for law in (
            serval.V2CodingLaw.DEFAULT,
            serval.V2CodingLaw.UEP_GF8_NORM_CAUCHY,
            serval.V2CodingLaw.UEP_3TIER_EGS,
            serval.V2CodingLaw.UEP_GF8_SR_COHORT,
        ):
            opts = serval.V2Options(
                serval.WireProfile.V2_STREAM_UEP,
                w=24,
                packet_bytes=200,
                u_cap=12,
                v_max=24,
                reorder_capacity=8,
                coding_law=law,
                session_epoch=9,
            )
            self.assertEqual(opts.profile, serval.WireProfile.V2_STREAM_UEP)
            self.assertEqual(opts.coding_law, law)
            self.assertGreater(serval.repair_max_wire_bytes(opts), 200)

            with serval.StreamV2Encoder(opts) as enc, serval.StreamV2Decoder(opts) as dec:
                tiers = [
                    serval.UepTier.HIGH,
                    serval.UepTier.HIGH,
                    serval.UepTier.MID,
                    serval.UepTier.LOW,
                    serval.UepTier.LOW,
                    serval.UepTier.LOW,
                ]
                pkts = [
                    b"",  # 0-byte empty HIGH payload!
                    make_packet(1, 200, 0x51),
                    make_packet(2, 137, 0x52),
                    make_packet(3, 64, 0x53),
                    make_packet(4, 19, 0x54),
                    make_packet(5, 200, 0x55),
                ]
                # Drop seq 0 (HIGH), seq 1 (HIGH), seq 3 (LOW), seq 4 (LOW)
                dropped = {0, 1, 3, 4}
                for s in range(6):
                    enc.add_source(s, pkts[s], tier=tiers[s])
                    if s not in dropped:
                        dec.add_source(s, pkts[s], tier=tiers[s])

                if law != serval.V2CodingLaw.UEP_GF8_SR_COHORT:
                    # 2 HIGH_ONLY repairs recover BOTH lost HIGH packets immediately while 2 LOW packets stay missing!
                    r0 = enc.emit_repair(0, directive=serval.UepDirective.HIGH_ONLY)
                    r1 = enc.emit_repair(1, directive=serval.UepDirective.HIGH_ONLY)
                    dec.add_repair(0, 5, r0)
                    dec.add_repair(1, 5, r1)
                    early = dict((sq, (tr, pl)) for sq, tr, pl in dec.drain_recovered())
                    self.assertEqual(set(early.keys()), {0, 1})
                    self.assertEqual(early[0], (serval.UepTier.HIGH, pkts[0]))
                    self.assertEqual(early[1], (serval.UepTier.HIGH, pkts[1]))
                    # Now 2 FULL repairs recover the remaining 2 LOW packets
                    r2 = enc.emit_repair(2, directive=serval.UepDirective.FULL)
                    r3 = enc.emit_repair(3, directive=serval.UepDirective.FULL)
                    dec.add_repair(2, 5, r2)
                    dec.add_repair(3, 5, r3)
                    late = dict((sq, (tr, pl)) for sq, tr, pl in dec.drain_recovered())
                    self.assertEqual(set(late.keys()), {3, 4})
                    self.assertEqual(late[3], (serval.UepTier.LOW, pkts[3]))
                    self.assertEqual(late[4], (serval.UepTier.LOW, pkts[4]))
                else:
                    # SR4 cohort (4 parity rows) recovers all 4 erasures cleanly
                    got = {}
                    for r in range(4):
                        wire = enc.emit_repair(r, directive=serval.UepDirective.FULL)
                        dec.add_repair(r, 5, wire)
                        for sq, tr, pl in dec.drain_recovered():
                            got[sq] = (tr, pl)
                    self.assertEqual(set(got.keys()), dropped)
                    for sq in dropped:
                        self.assertEqual(got[sq], (tiers[sq], pkts[sq]))

                st = dec.uep_stats()
                self.assertEqual(st.total_recoveries, 4)

                # Negative validation checks
                with self.assertRaises(serval.ServalError) as bad_tier:
                    enc.add_source(6, b"bad", tier=3)
                self.assertEqual(bad_tier.exception.status, serval.Status.INVALID_ARGUMENT)

                with self.assertRaises(serval.ServalError) as bad_sz:
                    enc.add_source(6, b"x" * 201, tier=serval.UepTier.HIGH)
                self.assertEqual(bad_sz.exception.status, serval.Status.INVALID_SIZE)

                with self.assertRaises(serval.ServalError) as bad_ord:
                    serval.pack_uep_repair_ord(1, serval.UepDirective.HIGH_ONLY, custom_span=5)
                self.assertEqual(bad_ord.exception.status, serval.Status.INVALID_ARGUMENT)

        # Interop: V2CodingLaw.DEFAULT on V2_STREAM_UEP is wire-identical to UEP_GF8_NORM_CAUCHY
        opts_def = serval.V2Options(
            serval.WireProfile.V2_STREAM_UEP, w=24, packet_bytes=160, coding_law=serval.V2CodingLaw.DEFAULT
        )
        opts_nc = serval.V2Options(
            serval.WireProfile.V2_STREAM_UEP, w=24, packet_bytes=160, coding_law=serval.V2CodingLaw.UEP_GF8_NORM_CAUCHY
        )
        with serval.StreamV2Encoder(opts_def) as e_def, serval.StreamV2Decoder(opts_nc) as d_nc:
            p0 = make_packet(0, 77, 0xA1)
            p1 = make_packet(1, 123, 0xA2)
            e_def.add_source(0, p0, tier=serval.UepTier.HIGH)
            e_def.add_source(1, p1, tier=serval.UepTier.LOW)
            d_nc.add_source(1, p1, tier=serval.UepTier.LOW)
            w0 = e_def.emit_repair(0, directive=serval.UepDirective.HIGH_ONLY)
            d_nc.add_repair(0, 1, w0)
            self.assertEqual(d_nc.drain_recovered(), [(0, serval.UepTier.HIGH, p0)])

        # Closed-handle check
        closed_enc = serval.StreamV2Encoder(serval.V2Options(serval.WireProfile.V2_STREAM_UEP))
        closed_enc.close()
        with self.assertRaises(serval.ServalError) as closed_err:
            closed_enc.add_source(0, b"abc", tier=serval.UepTier.HIGH)
        self.assertEqual(closed_err.exception.status, serval.Status.INVALID_ARGUMENT)

    def test_v2_uep_bounds_flags_and_sr6(self) -> None:
        # PUB-P2-6: No silent ctypes integer narrowing across native widths
        with self.assertRaises(serval.ServalError):
            serval.pack_uep_repair_ord(1 << 32, serval.UepDirective.HIGH_ONLY)
        with self.assertRaises(serval.ServalError):
            serval.pack_uep_repair_ord(-1, serval.UepDirective.HIGH_ONLY)
        with self.assertRaises(serval.ServalError):
            serval.pack_uep_repair_ord(0, serval.UepDirective.SCOPED_HIGH, custom_span=256)
        with self.assertRaises(serval.ServalError):
            serval.pack_uep_repair_ord(0, serval.UepDirective.SCOPED_HIGH, custom_span=-1)
        with self.assertRaises(serval.ServalError):
            serval.pack_uep_repair_ord(0, serval.UepDirective.SCOPED_HIGH, custom_span=8, qwire_cap=65536)
        with self.assertRaises(serval.ServalError):
            serval.V2Options(serval.WireProfile.V2_STREAM_UEP, packet_bytes=(1 << 32) + 1200)
        with self.assertRaises(serval.ServalError):
            serval.V2Options(serval.WireProfile.V2_STREAM_UEP, session_epoch=1 << 64)
        with self.assertRaises(serval.ServalError):
            serval.V2Options(serval.WireProfile.V2_STREAM_UEP, session_epoch=-1)
        # Max valid boundary values pass conversion cleanly
        packed_max = serval.pack_uep_repair_ord(
            0x7FFFFFFF, serval.UepDirective.SCOPED_HIGH, custom_span=255, qwire_cap=65535
        )
        self.assertGreater(packed_max, 0)

        # Option A + S2-P1-1: Non-UEP profiles fail closed when tier != HIGH (0) or UEP repair kwargs are passed,
        # leaving encoder state unchanged; bool/float kwargs cannot bypass integer validation.
        for prof in (serval.WireProfile.V2_STREAM_R4, serval.WireProfile.V2_STREAM_T32):
            p_opts = serval.V2Options(prof, packet_bytes=64) if prof == serval.WireProfile.V2_STREAM_R4 else serval.V2Options(prof)
            with serval.StreamV2Encoder(p_opts) as pe, serval.StreamV2Decoder(p_opts) as pd:
                with self.assertRaises(serval.ServalError) as e_err:
                    pe.add_source(0, b"a" * 64, tier=serval.UepTier.LOW)
                self.assertEqual(e_err.exception.status, serval.Status.INVALID_ARGUMENT)
                with self.assertRaises(serval.ServalError) as d_err:
                    pd.add_source(0, b"a" * 64, tier=serval.UepTier.MID)
                self.assertEqual(d_err.exception.status, serval.Status.INVALID_ARGUMENT)
                with self.assertRaises(serval.ServalError) as st_err:
                    pd.uep_stats()
                self.assertEqual(st_err.exception.status, serval.Status.INVALID_ARGUMENT)
                pkt0 = make_packet(0, 64, 0x33)
                pe.add_source(0, pkt0)
                for bad_kw in (
                    {"directive": serval.UepDirective.HIGH_ONLY},
                    {"directive": serval.UepDirective.DEFAULT},
                    {"custom_span": 4},
                    {"qwire_cap": 32},
                    {"custom_span": False},
                    {"custom_span": 0.0},
                    {"qwire_cap": False},
                    {"qwire_cap": 0.0},
                ):
                    with self.assertRaises(serval.ServalError) as kw_err:
                        pe.emit_repair(0, **bad_kw)  # type: ignore[arg-type]
                    self.assertEqual(kw_err.exception.status, serval.Status.INVALID_ARGUMENT)
                # Encoder frontier was NOT advanced by rejected UEP kwargs; ordinal 0 still emits and decodes!
                w_ok = pe.emit_repair(0)
                pd.add_repair(0, 0, w_ok)
                self.assertEqual(pd.drain_recovered(), [(0, serval.UepTier.HIGH, pkt0)])

        # Option A: Removed legacy UEP flags (1<<6, 1<<8) are rejected fail-closed; STRICT_KNOWN_CHECK works
        for removed_flag in (1 << 6, 1 << 8):
            bad_opts = serval.V2Options(
                serval.WireProfile.V2_STREAM_UEP,
                w=24,
                packet_bytes=160,
                coding_law=serval.V2CodingLaw.UEP_GF8_NORM_CAUCHY,
                flags=removed_flag,
            )
            with self.assertRaises(serval.ServalError):
                serval.StreamV2Encoder(bad_opts)
            with self.assertRaises(serval.ServalError):
                serval.StreamV2Decoder(bad_opts)

        strict_opts = serval.V2Options(
            serval.WireProfile.V2_STREAM_UEP,
            w=24,
            packet_bytes=160,
            coding_law=serval.V2CodingLaw.UEP_GF8_NORM_CAUCHY,
            flags=serval.V2Flags.UEP_STRICT_KNOWN_CHECK,
        )
        self.assertEqual(strict_opts.flags, serval.V2Flags.UEP_STRICT_KNOWN_CHECK)
        with serval.StreamV2Encoder(strict_opts) as enc, serval.StreamV2Decoder(strict_opts) as dec:
            with self.assertRaises(serval.ServalError):
                enc.add_source(1 << 64, b"x", tier=serval.UepTier.HIGH)
            with self.assertRaises(serval.ServalError):
                enc.add_source(-1, b"x", tier=serval.UepTier.HIGH)
            with self.assertRaises(serval.ServalError):
                dec.add_source(1 << 64, b"x", tier=serval.UepTier.HIGH)
            with self.assertRaises(serval.ServalError):
                dec.add_repair(1 << 32, 0, b"x")
            with self.assertRaises(serval.ServalError):
                dec.add_repair(0, 1 << 64, b"x")

        # PUB-P2-8: SR4 vs SR6 selection via sr_degree independent of u_cap
        with self.assertRaises(serval.ServalError):
            serval.V2Options(
                serval.WireProfile.V2_STREAM_UEP,
                coding_law=serval.V2CodingLaw.UEP_GF8_SR_COHORT,
                sr_degree=5,
            )
        with self.assertRaises(serval.ServalError):
            serval.V2Options(
                serval.WireProfile.V2_STREAM_UEP,
                coding_law=serval.V2CodingLaw.UEP_GF8_NORM_CAUCHY,
                sr_degree=6,
            )
        sr4_opts = serval.V2Options(
            serval.WireProfile.V2_STREAM_UEP,
            w=24,
            packet_bytes=160,
            u_cap=64,
            v_max=64,
            coding_law=serval.V2CodingLaw.UEP_GF8_SR_COHORT,
            sr_degree=4,
        )
        sr6_opts = serval.V2Options(
            serval.WireProfile.V2_STREAM_UEP,
            w=24,
            packet_bytes=160,
            u_cap=16,
            v_max=32,
            coding_law=serval.V2CodingLaw.UEP_GF8_SR_COHORT,
            sr_degree=6,
        )
        self.assertEqual(sr4_opts.attempt, 4)
        self.assertEqual(sr6_opts.attempt, 6)
        self.assertGreater(
            serval.StreamV2Encoder.workspace_bytes(sr6_opts),
            serval.StreamV2Encoder.workspace_bytes(sr4_opts),
        )
        with serval.StreamV2Encoder(sr6_opts) as enc6, serval.StreamV2Decoder(sr6_opts) as dec6:
            dropped = {0, 1, 3, 4, 6, 8}
            pkts = [make_packet(s, 100 + s * 5, 0x90 + s) for s in range(10)]
            for s in range(10):
                tr = serval.UepTier.HIGH if s < 3 else serval.UepTier.LOW
                enc6.add_source(s, pkts[s], tier=tr)
                if s not in dropped:
                    dec6.add_source(s, pkts[s], tier=tr)
            got = {}
            for r in range(6):
                wire = enc6.emit_repair(r, directive=serval.UepDirective.FULL)
                dec6.add_repair(r, 9, wire)
                for sq, tr, pl in dec6.drain_recovered():
                    got[sq] = pl
            self.assertEqual(set(got.keys()), dropped)
            for sq in dropped:
                self.assertEqual(got[sq], pkts[sq])


if __name__ == "__main__":
    unittest.main()
