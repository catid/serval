"""Unit tests for unified Serval (SERVAL_1.0, 22 exports) Python bindings."""

from __future__ import annotations

import tracemalloc
import weakref

import pytest

import serval


def test_introspection() -> None:
    assert serval.version() == "1.0.0"
    assert serval.isa_supported(serval.ISA.SCALAR)
    assert serval.isa_supported(serval.active_isa())
    assert serval.status_string(serval.Status.OK) == "SERVAL_OK"


def test_general_varlen_batch_and_peek() -> None:
    opts = serval.Options(window_packets=64, max_packet_bytes=256, fixed_size=False)
    max_rep = opts.repair_max_bytes()
    assert max_rep == 268

    with serval.Encoder(opts) as enc, serval.Decoder(opts) as dec:
        expected: dict[int, bytes] = {}
        for s in range(12):
            plen = 0 if s == 4 else (13 + s * 11)
            payload = bytearray((s * 37 + i * 7) & 0xFF for i in range(plen))
            expected[s] = bytes(payload)
            enc.add_source(s, expected[s])
            if s not in (4, 8, 11):
                assert dec.add_source(s, memoryview(expected[s])) == serval.Outcome.ACCEPTED

        batch_buf = bytearray(3 * max_rep)
        frames = serval.make_frame_array(3)
        done = enc.emit_repair_batch_into(
            batch_buf, max_rep, frames, serval.Request(scope=serval.Scope.TAIL)
        )
        assert done == 3

        ddone, oc = dec.add_repair_batch(bytes(batch_buf), max_rep, frames)
        assert ddone == 3
        assert oc == serval.Outcome.ACCEPTED

        p4_peek = dec.peek_recovered()
        assert p4_peek is not None and p4_peek.seq == 4 and p4_peek.bytes == 0
        p4 = dec.pop_recovered_into(bytearray(0))
        assert p4 is not None and p4.seq == 4 and p4.bytes == 0

        with pytest.raises(serval.ServalError) as exc_info:
            dec.pop_recovered_into(bytearray(4))
        assert exc_info.value.code == serval.Status.SIZE
        assert exc_info.value.required_bytes == len(expected[8])

        out = bytearray(256)
        p8 = dec.pop_recovered_into(out)
        assert p8 is not None and p8.seq == 8 and bytes(out[: p8.bytes]) == expected[8]

        p11 = dec.pop_recovered_into(out)
        assert p11 is not None and p11.seq == 11 and bytes(out[: p11.bytes]) == expected[11]
        assert dec.pop_recovered_into(out) is None

        st = dec.stats()
        assert st.recovered == 3
        assert dec.flush() in (serval.Outcome.EMPTY, serval.Outcome.ACCEPTED)


def test_tiny_automatic_67b_framing() -> None:
    opts = serval.Options(window_packets=64, max_packet_bytes=64)
    assert opts.repair_max_bytes() == 67

    with serval.Encoder(opts) as enc, serval.Decoder(opts) as dec:
        msg = b"python\x00tiny\x0067-byte-framing"
        enc.add_source(0, msg)
        wire = bytearray(67)
        fr = enc.emit_repair_into(wire)
        assert fr.bytes == 67 and fr.end == 1
        assert dec.add_repair(fr.end, bytes(wire)) == serval.Outcome.ACCEPTED
        out = bytearray(64)
        pkt = dec.pop_recovered_into(out)
        assert pkt is not None and pkt.seq == 0 and bytes(out[: pkt.bytes]) == msg


def test_priority_uep_high_only_peek_tier_and_tail_promotion() -> None:
    opts = serval.Options(window_packets=64, max_packet_bytes=256, enable_priority=True)
    max_rep = opts.repair_max_bytes()

    with serval.Encoder(opts) as enc, serval.Decoder(opts) as dec:
        hi = b"\xAA" * 80
        med = b"\xCC" * 100
        lo = b"\x55" * 160
        enc.add_source(0, hi, serval.Priority.HIGH)
        enc.add_source(1, med, serval.Priority.MED)
        enc.add_source(2, lo, serval.Priority.LOW)
        assert dec.add_source(0, hi, serval.Priority.HIGH) == serval.Outcome.ACCEPTED

        wire = bytearray(max_rep)
        fr_hm = enc.emit_repair_into(wire, serval.Request(scope=serval.Scope.HIGH_MED))
        assert dec.add_repair(fr_hm.end, memoryview(bytes(wire))[: fr_hm.bytes]) == serval.Outcome.ACCEPTED

        # P1-04: Non-destructive peek MUST report MED (not hardcoded HIGH!)
        pk_med = dec.peek_recovered()
        assert pk_med is not None and pk_med.seq == 1 and pk_med.priority == serval.Priority.MED
        out = bytearray(256)
        p_med = dec.pop_recovered_into(out)
        assert p_med is not None and p_med.seq == 1 and p_med.priority == serval.Priority.MED
        assert bytes(out[: p_med.bytes]) == med

        fr_tail = enc.emit_repair_into(wire, serval.Request(scope=serval.Scope.TAIL))
        assert dec.add_repair(fr_tail.end, memoryview(bytes(wire))[: fr_tail.bytes]) == serval.Outcome.ACCEPTED
        pk_lo = dec.peek_recovered()
        assert pk_lo is not None and pk_lo.seq == 2 and pk_lo.priority == serval.Priority.LOW
        p_lo = dec.pop_recovered_into(out)
        assert p_lo is not None and p_lo.seq == 2 and p_lo.priority == serval.Priority.LOW
        assert bytes(out[: p_lo.bytes]) == lo


def test_zero_payload_copy_on_immutable_bytes_and_readonly_memoryview() -> None:
    """P0-12: Verify bytes and read-only memoryview slices allocate 0 payload-sized copies."""
    opts = serval.Options(window_packets=64, max_packet_bytes=16384, fixed_size=True)
    max_rep = opts.repair_max_bytes()
    payload_raw = b"\x00\x5A\xA5\xFF" * (16384 // 4 + 8)
    payload_bytes = payload_raw[16 : 16 + 16384]
    payload_ro_mv = memoryview(payload_raw)[16 : 16 + 16384]
    assert payload_ro_mv.readonly

    with serval.Encoder(opts) as enc, serval.Decoder(opts) as dec:
        wire = bytearray(max_rep)
        enc.add_source(0, payload_bytes)
        fr0 = enc.emit_repair_into(wire)
        wire_bytes = bytes(wire[: fr0.bytes])
        wire_ro_mv = memoryview(wire_bytes)
        dec.add_source(0, payload_ro_mv)

        tracemalloc.start()
        try:
            snap0 = tracemalloc.take_snapshot()
            peak_before = tracemalloc.get_traced_memory()[1]
            for s in range(1, 33):
                src = payload_bytes if (s & 1) == 0 else payload_ro_mv
                enc.add_source(s, src)
                dec.add_source(s, src)
                dec.add_repair(fr0.end, wire_ro_mv)
            peak_after = tracemalloc.get_traced_memory()[1]
            _ = snap0
        finally:
            tracemalloc.stop()
        # 32 x 16 KiB x 3 calls = 1.5 MiB of inputs; peak delta must stay << 4 KiB (0 payload copies!)
        assert (peak_after - peak_before) < 4096


def test_batch_bounds_partial_done_close_release_and_int_validation() -> None:
    """P1-01, P1-05, P1-07, P1-08 regression checks."""
    # P1-08: Reject bool, float, negative, and out-of-range integers
    with pytest.raises((TypeError, ValueError)):
        serval.Options(window_packets=True)._to_c()  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        serval.Options(window_packets=-1)._to_c()
    with pytest.raises((TypeError, ValueError)):
        serval.Options(window_packets=1 << 32)._to_c()
    with pytest.raises((TypeError, ValueError)):
        serval.Options(epoch=1 << 64)._to_c()
    with pytest.raises((TypeError, ValueError)):
        serval.Request(span=-5)._to_c()
    with pytest.raises((TypeError, ValueError)):
        serval.Request(max_source_bytes=1 << 32)._to_c()

    opts = serval.Options(window_packets=64, max_packet_bytes=128)
    max_rep = opts.repair_max_bytes()

    # P1-07: Deterministic workspace release on close() / context exit
    enc = serval.Encoder(opts)
    dec = serval.Decoder(opts)
    assert enc._ws_raw is not None and dec._ws_raw is not None
    ws_ref = weakref.ref(enc._ws_raw)
    enc.close()
    enc.close()  # idempotent
    dec.close()
    assert enc._ws_raw is None and dec._ws_raw is None
    assert ws_ref() is None

    with serval.Encoder(opts) as enc2, serval.Decoder(opts) as dec2:
        with pytest.raises(ValueError):
            enc2.add_source(1 << 64, b"abc")
        with pytest.raises(TypeError):
            enc2.add_source(True, b"abc")  # type: ignore[arg-type]

        enc2.add_source(0, b"pkt-0")
        enc2.add_source(1, b"pkt-1")

        # P1-05: emit_repair_batch_into preserves partial done when buffer fits only 1 of 2 frames
        frames2 = serval.make_frame_array(2)
        short_dst = bytearray(max_rep + 4)  # fits 1 frame at stride=max_rep, fails on 2nd
        with pytest.raises(serval.ServalError) as exc_emit:
            enc2.emit_repair_batch_into(short_dst, max_rep, frames2, serval.Request(scope=serval.Scope.TAIL))
        assert exc_emit.value.code == serval.Status.SIZE
        assert exc_emit.value.done == 1

        # Emit 2 valid frames, then corrupt 2nd frame end=0 so add_repair_batch fails after done==1!
        full_dst = bytearray(2 * max_rep)
        assert enc2.emit_repair_batch_into(full_dst, max_rep, frames2, serval.Request(scope=serval.Scope.TAIL)) == 2

        # P1-01: count > len(frames) rejected before entering C
        with pytest.raises(ValueError, match="exceeds len"):
            dec2.add_repair_batch(full_dst, max_rep, frames2, count=3)
        with pytest.raises(ValueError):
            dec2.add_repair_batch(full_dst, -1, frames2)

        frames2[1].end = 0  # invalid end on index 1 after index 0 succeeds!
        with pytest.raises(serval.ServalError) as exc_add:
            dec2.add_repair_batch(full_dst, max_rep, frames2)
        assert exc_add.value.code == serval.Status.INVALID
        assert exc_add.value.done == 1


def test_strict_enum_type_checking_and_concurrent_handle_safety() -> None:
    import threading

    # P2-R2-02: Fractional floats and booleans must raise TypeError on all enum-like parameters!
    with pytest.raises(TypeError):
        serval.isa_supported(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.isa_supported(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.Options(isa=True)._to_c()  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.Options(isa=0.75)._to_c()  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.Request(scope=1.25)._to_c()  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.Request(scope=False)._to_c()  # type: ignore[arg-type]

    opts = serval.Options(window_packets=64, max_packet_bytes=256, enable_priority=True)
    max_rep = opts.repair_max_bytes()
    enc = serval.Encoder(opts)
    dec = serval.Decoder(opts)

    with pytest.raises(TypeError):
        enc.add_source(0, b"hi", priority=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dec.add_source(0, b"hi", priority=1.5)  # type: ignore[arg-type]

    # P1-R2-05 & P2-R3-01: Concurrent threads sharing Encoder & Decoder + concurrent close()
    # with verified pre-close success count (> 0), zero masked pre-close errors, and bounded joins!
    for s in range(16):
        enc.add_source(s, bytes([s]) * 64, priority=serval.Priority.HIGH)

    start_barrier = threading.Barrier(8, timeout=10.0)
    close_barrier = threading.Barrier(8, timeout=10.0)
    closing = threading.Event()
    ok_counts = [0] * 8
    errs: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            wbuf = bytearray(max_rep)
            pbuf = bytearray(256)
            start_barrier.wait()
            # Phase 1: strictly open handles -> ZERO ServalError suppression allowed!
            for _ in range(15):
                fr = enc.emit_repair_into(wbuf)
                dec.add_repair(fr.end, memoryview(wbuf)[:fr.bytes])
                dec.peek_recovered()
                while dec.pop_recovered_into(pbuf) is not None:
                    pass
                dec.stats()
                ok_counts[tid] += 1

            close_barrier.wait()
            # Phase 2: concurrent close() race -> only closed-handle Status.INVALID permitted after closing.set()!
            for it in range(15):
                if tid == 0 and it == 3:
                    closing.set()
                    enc.close()
                    dec.close()
                try:
                    fr = enc.emit_repair_into(wbuf)
                    dec.add_repair(fr.end, memoryview(wbuf)[:fr.bytes])
                    dec.peek_recovered()
                    dec.pop_recovered_into(pbuf)
                    dec.stats()
                    ok_counts[tid] += 1
                except serval.ServalError as exc:
                    if not (closing.is_set() and exc.status == serval.Status.INVALID):
                        raise
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [threading.Thread(target=worker, args=(t,), daemon=True) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive(), "Concurrent worker thread hung during handle lock/close test"
    enc.close()
    dec.close()
    assert errs == []
    assert all(c >= 15 for c in ok_counts), f"Expected >= 15 successful ops/thread, got {ok_counts}"
    assert sum(ok_counts) >= 120
