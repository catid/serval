from __future__ import annotations

import struct
import unittest

import serval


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
                    for rs, rd in dec.drain_recovered():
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
                        for rs, rd in dec.drain_recovered():
                            got[rs] = rd
                        r_ord += 1

            for d in dropped:
                self.assertEqual(got[d], pkts[d])


if __name__ == "__main__":
    unittest.main()
