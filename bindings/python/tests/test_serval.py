"""Unit tests for unified Serval (SERVAL_1.0, 21 exports) Python bindings."""

from __future__ import annotations

import gc
import itertools
import weakref

import pytest

import serval
from serval.stream import _USE_FAST_CPYTHON_PYBUF, _PinnedBuffer


def test_introspection() -> None:
    assert serval.version() == "3.0.0"
    assert serval.isa_supported(serval.ISA.AUTO)
    assert serval.isa_supported(serval.ISA.SCALAR)
    assert serval.isa_supported(serval.active_isa())
    assert serval.status_string(serval.Status.OK) == "SERVAL_OK"
    assert serval.status_string(serval.Status.DRAIN) == "SERVAL_DRAIN"


def test_general_varlen_batch_and_peek() -> None:
    params = serval.StreamParams(
        window_packets=64,
        max_packet_bytes=256,
        framing=serval.Framing.VARLEN,
    )
    pl = params.plan()
    assert pl.max_repair_bytes == 268
    assert pl.resolved_mode == serval.Mode.GENERAL

    with serval.Encoder(params) as enc, serval.Decoder(params) as dec:
        expected: dict[int, bytes] = {}
        for s in range(12):
            plen = 0 if s == 4 else (13 + s * 11)
            payload = bytearray((s * 37 + i * 7) & 0xFF for i in range(plen))
            expected[s] = bytes(payload)
            assert enc.add_source(expected[s]) == s
            if s not in (4, 8, 11):
                assert dec.add_source(s, memoryview(expected[s])) == serval.Outcome.ACCEPTED

        dsts = [bytearray(pl.max_repair_bytes) for _ in range(3)]
        frames = enc.emit_repair_batch_into(dsts, serval.Request(scope=serval.Scope.TAIL))
        assert len(frames) == 3

        repairs = [bytes(dsts[i][: frames[i].bytes]) for i in range(3)]
        outcomes = dec.add_repair_batch(repairs)
        assert outcomes == [serval.Outcome.ACCEPTED] * 3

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
        dec.flush()


def test_tiny_automatic_67b_framing() -> None:
    params = serval.StreamParams(window_packets=64, max_packet_bytes=64)
    pl = params.plan()
    assert pl.max_repair_bytes == 67
    assert pl.resolved_mode == serval.Mode.TINY

    with serval.Encoder(params) as enc, serval.Decoder(params) as dec:
        msg = b"python\x00tiny\x0067-byte-framing"
        assert enc.add_source(msg) == 0
        wire = bytearray(67)
        fr = enc.emit_repair_into(wire)
        assert fr.bytes == 67 and fr.end == 1
        assert dec.add_repair(bytes(wire)) == serval.Outcome.ACCEPTED
        out = bytearray(128)
        pkt = dec.pop_recovered_into(out)
        assert pkt is not None and pkt.seq == 0 and bytes(out[: pkt.bytes]) == msg


def test_priority_uep_high_only_peek_tier_and_tail_promotion() -> None:
    params = serval.StreamParams(
        window_packets=64,
        max_packet_bytes=256,
        mode=serval.Mode.PRIORITY,
    )
    max_rep = params.max_repair_bytes()

    with serval.Encoder(params) as enc, serval.Decoder(params) as dec:
        hi = b"\xAA" * 80
        med = b"\xCC" * 100
        lo = b"\x55" * 160
        assert enc.add_source(hi, serval.Priority.HIGH) == 0
        assert enc.add_source(med, serval.Priority.MED) == 1
        assert enc.add_source(lo, serval.Priority.LOW) == 2
        assert dec.add_source(0, hi, serval.Priority.HIGH) == serval.Outcome.ACCEPTED

        wire = bytearray(max_rep)
        fr_hm = enc.emit_repair_into(wire, serval.Request(scope=serval.Scope.HIGH_MED))
        assert dec.add_repair(memoryview(bytes(wire))[: fr_hm.bytes]) == serval.Outcome.ACCEPTED

        pk_med = dec.peek_recovered()
        assert pk_med is not None and pk_med.seq == 1 and pk_med.priority == serval.Priority.MED
        out = bytearray(256)
        p_med = dec.pop_recovered_into(out)
        assert p_med is not None and p_med.seq == 1 and p_med.priority == serval.Priority.MED
        assert bytes(out[: p_med.bytes]) == med

        fr_tail = enc.emit_repair_into(wire, serval.Request(scope=serval.Scope.TAIL))
        assert dec.add_repair(memoryview(bytes(wire))[: fr_tail.bytes]) == serval.Outcome.ACCEPTED
        pk_lo = dec.peek_recovered()
        assert pk_lo is not None and pk_lo.seq == 2 and pk_lo.priority == serval.Priority.LOW
        p_lo = dec.pop_recovered_into(out)
        assert p_lo is not None and p_lo.seq == 2 and p_lo.priority == serval.Priority.LOW
        assert bytes(out[: p_lo.bytes]) == lo


def test_s10_code_seed_byte_length_and_buffer_fallback() -> None:
    # S-10: 32-byte uint16 memoryview (len==16 elements, 32 bytes) MUST succeed!
    mv32_u16 = memoryview(b"\x21" * 32).cast("H")
    assert len(mv32_u16) == 16 and mv32_u16.nbytes == 32
    p_u16 = serval.StreamParams(window_packets=64, max_packet_bytes=128, code_seed=mv32_u16)
    assert p_u16.code_seed == b"\x21" * 32
    assert p_u16.max_repair_bytes() == 140

    # S-10: 64-byte uint16 memoryview (len==32 elements, 64 bytes) MUST fail!
    mv64_u16 = memoryview(b"\x21" * 64).cast("H")
    assert len(mv64_u16) == 32 and mv64_u16.nbytes == 64
    with pytest.raises(ValueError, match="32 bytes"):
        serval.StreamParams(code_seed=mv64_u16)

    # S-10: One-shot generator works repeatedly across plan / Encoder / Decoder
    p_gen = serval.StreamParams(
        window_packets=64,
        max_packet_bytes=128,
        code_seed=(i for i in range(32)),
    )
    assert p_gen.plan().max_repair_bytes == 140
    with serval.Encoder(p_gen) as enc, serval.Decoder(p_gen) as dec:
        enc.add_source(b"seed-check")
        wire = bytearray(140)
        fr = enc.emit_repair_into(wire)
        assert dec.add_repair(wire[: fr.bytes]) == serval.Outcome.ACCEPTED
        out = bytearray(128)
        pkt = dec.pop_recovered_into(out)
        assert pkt is not None and bytes(out[: pkt.bytes]) == b"seed-check"

    # Reject int (bytes(32) trap!), str, and infinite iterator
    with pytest.raises(TypeError):
        serval.StreamParams(code_seed=32)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.StreamParams(code_seed="a" * 32)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        serval.StreamParams(code_seed=itertools.count())

    # S-10: Exercise portable memoryview fallback path explicitly (writable + read-only + 0-byte)
    rw = bytearray(b"hello-fallback")
    with _PinnedBuffer(rw, writable=True, force_fallback=True) as pin_rw:
        assert pin_rw.nbytes == len(rw) and pin_rw.ptr != 0
    with _PinnedBuffer(b"readonly-fallback", writable=False, force_fallback=True) as pin_ro:
        assert pin_ro.nbytes == 17 and pin_ro.ptr != 0
    with _PinnedBuffer(bytearray(0), writable=True, force_fallback=True) as pin_z:
        assert pin_z.nbytes == 0 and pin_z.ptr == 0
    with pytest.raises(ValueError, match="writable"):
        _PinnedBuffer(b"immutable", writable=True, force_fallback=True)


@pytest.mark.skipif(
    not _USE_FAST_CPYTHON_PYBUF,
    reason="CPython PyObject_GetBuffer zero-copy fastpath inactive on fallback runtimes",
)
def test_zero_payload_copy_on_immutable_bytes_and_readonly_memoryview() -> None:
    import tracemalloc

    params = serval.StreamParams(
        window_packets=64,
        max_packet_bytes=16384,
        framing=serval.Framing.FIXED_SIZE,
    )
    max_rep = params.max_repair_bytes()
    payload_raw = b"\x00\x5A\xA5\xFF" * (16384 // 4 + 8)
    payload_bytes = payload_raw[16 : 16 + 16384]
    payload_ro_mv = memoryview(payload_raw)[16 : 16 + 16384]
    assert payload_ro_mv.readonly

    with serval.Encoder(params) as enc, serval.Decoder(params) as dec:
        wire = bytearray(max_rep)
        enc.add_source(payload_bytes)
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
                enc.add_source(src)
                dec.add_source(s, src)
                dec.add_repair(wire_ro_mv)
            peak_after = tracemalloc.get_traced_memory()[1]
            _ = snap0
        finally:
            tracemalloc.stop()
        assert (peak_after - peak_before) < 4096


def test_batch_partial_done_close_release_and_int_validation() -> None:
    with pytest.raises((TypeError, ValueError)):
        serval.StreamParams(window_packets=True)._to_c()  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        serval.StreamParams(window_packets=-1)._to_c()
    with pytest.raises((TypeError, ValueError)):
        serval.StreamParams(window_packets=1 << 32)._to_c()
    with pytest.raises((TypeError, ValueError)):
        serval.StreamParams(epoch=1 << 64)._to_c()
    with pytest.raises((TypeError, ValueError)):
        serval.Request(span=-5)._to_c()
    with pytest.raises((TypeError, ValueError)):
        serval.Request(max_source_bytes=1 << 32)._to_c()

    params = serval.StreamParams(window_packets=64, max_packet_bytes=128)
    max_rep = params.max_repair_bytes()

    enc = serval.Encoder(params)
    dec = serval.Decoder(params)
    assert enc._ws_raw is not None and dec._ws_raw is not None
    ws_ref = weakref.ref(enc._ws_raw)
    enc.close()
    enc.close()
    dec.close()
    assert enc._ws_raw is None and dec._ws_raw is None
    gc.collect()
    assert ws_ref() is None

    with serval.Encoder(params) as enc2, serval.Decoder(params) as dec2:
        with pytest.raises(ValueError):
            dec2.add_source(1 << 64, b"abc")
        with pytest.raises(TypeError):
            dec2.add_source(True, b"abc")  # type: ignore[arg-type]

        enc2.add_source(b"pkt-0")
        enc2.add_source(b"pkt-1")

        # Partial done==1 when 2nd destination span is undersized
        with pytest.raises(serval.ServalError) as exc_emit:
            enc2.emit_repair_batch_into(
                [bytearray(max_rep), bytearray(4)],
                serval.Request(scope=serval.Scope.TAIL),
            )
        assert exc_emit.value.code == serval.Status.SIZE
        assert exc_emit.value.done == 1
        assert exc_emit.value.required_bytes == max_rep
        assert len(exc_emit.value.frames) == 1
        assert exc_emit.value.frames[0].bytes == max_rep

        # Partial done==1 when 2nd repair wire buffer is corrupt/truncated
        good_dsts = [bytearray(max_rep), bytearray(max_rep)]
        frs = enc2.emit_repair_batch_into(good_dsts, serval.Request(scope=serval.Scope.TAIL))
        assert len(frs) == 2
        with pytest.raises(serval.ServalError) as exc_add_sz:
            dec2.add_repair_batch([good_dsts[0][: frs[0].bytes], b"bad"])
        assert exc_add_sz.value.code == serval.Status.SIZE
        assert exc_add_sz.value.done == 1
        assert exc_add_sz.value.outcomes == (serval.Outcome.ACCEPTED,)

        bad_wire = bytearray(good_dsts[1][: frs[1].bytes])
        bad_wire[0] |= 0xC0
        with pytest.raises(serval.ServalError) as exc_add_inc:
            dec2.add_repair_batch([good_dsts[1][: frs[1].bytes], bad_wire])
        assert exc_add_inc.value.code == serval.Status.INCONSISTENT
        assert exc_add_inc.value.done == 1


def test_strict_enum_type_checking_and_concurrent_handle_safety() -> None:
    import threading

    with pytest.raises(TypeError):
        serval.isa_supported(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.isa_supported(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.DecoderLimits(isa=True)._to_c()  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.StreamParams(mode=0.75)._to_c()  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.Request(scope=1.25)._to_c()  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        serval.Request(scope=False)._to_c()  # type: ignore[arg-type]

    params = serval.StreamParams(
        window_packets=64,
        max_packet_bytes=256,
        mode=serval.Mode.PRIORITY,
    )
    max_rep = params.max_repair_bytes()
    enc = serval.Encoder(params)
    dec = serval.Decoder(params)

    with pytest.raises(TypeError):
        enc.add_source(b"hi", priority=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dec.add_source(0, b"hi", priority=1.5)  # type: ignore[arg-type]

    for s in range(16):
        enc.add_source(bytes([s]) * 64, priority=serval.Priority.HIGH)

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
            for _ in range(15):
                fr = enc.emit_repair_into(wbuf)
                dec.add_repair(memoryview(wbuf)[: fr.bytes])
                dec.peek_recovered()
                while dec.pop_recovered_into(pbuf) is not None:
                    pass
                dec.stats()
                ok_counts[tid] += 1

            close_barrier.wait()
            for it in range(15):
                if tid == 0 and it == 3:
                    closing.set()
                    enc.close()
                    dec.close()
                try:
                    fr = enc.emit_repair_into(wbuf)
                    dec.add_repair(memoryview(wbuf)[: fr.bytes])
                    dec.peek_recovered()
                    dec.pop_recovered_into(pbuf)
                    dec.stats()
                    ok_counts[tid] += 1
                except serval.ServalError as exc:
                    if not (
                        closing.is_set()
                        and exc.status in (serval.Status.INVALID, serval.Status.DRAIN)
                    ):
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


def test_priority_varlen_size_required_and_partial_drain_outcomes() -> None:
    pparams = serval.StreamParams(
        window_packets=64,
        max_packet_bytes=512,
        mode=serval.Mode.PRIORITY,
    )
    pmax = pparams.max_repair_bytes()
    with serval.Encoder(pparams) as penc:
        penc.add_source(b"H" * 120, serval.Priority.HIGH)
        penc.add_source(b"L" * 300, serval.Priority.LOW)
        with pytest.raises(serval.ServalError) as exc_p:
            penc.emit_repair_batch_into(
                [bytearray(pmax), bytearray(12)],
                serval.Request(scope=serval.Scope.HIGH_ONLY),
            )
        assert exc_p.value.status == serval.Status.SIZE
        assert exc_p.value.done == 1
        assert len(exc_p.value.frames) == 1
        assert exc_p.value.frames[0].bytes > 20
        assert exc_p.value.required_bytes == exc_p.value.frames[0].bytes

    tparams = serval.StreamParams(window_packets=64, max_packet_bytes=128)
    tlim = serval.DecoderLimits(max_active_erasures=8)
    tmax = tparams.plan(tlim).max_repair_bytes
    with serval.Encoder(tparams) as tenc, serval.Decoder(tparams, tlim) as tdec:
        repairs: list[bytes] = []
        for s in range(24):
            tenc.add_source(bytes([s, 0x42, 0x99]))
            w = bytearray(tmax)
            fr = tenc.emit_repair_into(w, serval.Request(scope=serval.Scope.TAIL))
            repairs.append(bytes(w[: fr.bytes]))

        out = bytearray(128)
        toff = 0
        drained = 0
        drain_hits = 0
        while toff < len(repairs):
            try:
                step_out = tdec.add_repair_batch(repairs[toff:])
                toff += len(step_out)
                assert all(o == serval.Outcome.ACCEPTED for o in step_out)
            except serval.ServalError as exc_d:
                assert exc_d.status == serval.Status.DRAIN
                assert exc_d.done is not None and exc_d.done > 0
                assert len(exc_d.outcomes) == exc_d.done
                assert all(o == serval.Outcome.ACCEPTED for o in exc_d.outcomes)
                drain_hits += 1
                toff += exc_d.done
                while tdec.pop_recovered_into(out) is not None:
                    drained += 1
        while tdec.pop_recovered_into(out) is not None:
            drained += 1
        assert drain_hits >= 2 and drained == 24


def test_header_enum_status_and_abi_parity() -> None:
    import re
    from pathlib import Path

    hdr_path = (Path(__file__).resolve().parents[1] / "_csrc/include/serval/serval.h" if (Path(__file__).resolve().parents[1] / "_csrc/include/serval/serval.h").is_file() else Path(__file__).resolve().parents[3] / "include/serval/serval.h")
    hdr = hdr_path.read_text(encoding="utf-8")
    vals = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"\b(SERVAL_[A-Z0-9_]+)\s*=\s*(-?\d+)", hdr)
    }

    for st in serval.Status:
        assert int(st) == vals[f"SERVAL_{st.name}"]
        assert len(serval.status_string(st)) > 0

    for isa in serval.ISA:
        assert int(isa) == vals[f"SERVAL_{isa.name}"]
    assert serval.ISA.WASM_SIMD128 == 9
    assert not serval.isa_supported(serval.ISA.WASM_SIMD128)
    try:
        serval.StreamParams().plan(serval.DecoderLimits(isa=serval.ISA.WASM_SIMD128))
        raise AssertionError("expected UNSUPPORTED for WASM_SIMD128 on native host")
    except serval.ServalError as exc:
        assert exc.status == serval.Status.UNSUPPORTED

    for md in serval.Mode:
        assert int(md) == vals[f"SERVAL_MODE_{md.name}"]
    for fr in serval.Framing:
        assert int(fr) == vals[f"SERVAL_{fr.name}"]
    for pr in serval.Priority:
        assert int(pr) == vals[f"SERVAL_{pr.name}"]
    for sc in serval.Scope:
        assert int(sc) == vals[f"SERVAL_{sc.name}"]



def test_sv_bug_11_non_buffer_raises_type_error() -> None:
    from serval.stream import _PinnedBuffer

    for force_fb in (False, True):
        try:
            _PinnedBuffer(123, writable=False, force_fallback=force_fb)
            raise AssertionError(f"expected TypeError for force_fallback={force_fb}")
        except TypeError:
            pass

    params = serval.StreamParams(window_packets=16, max_packet_bytes=64)
    with serval.Encoder(params) as enc:
        try:
            enc.add_source(123)  # type: ignore[arg-type]
            raise AssertionError("expected TypeError for enc.add_source(123)")
        except TypeError:
            pass



def test_r6_zero_byte_varlen_cauchy_batch_and_concurrent_streams() -> None:
    import threading

    # 1. 0-byte varlen packet recovery into empty bytearray(0) across General, Tiny, and Priority
    for mode, w, s in (
        (serval.Mode.GENERAL, 32, 64),
        (serval.Mode.TINY, 32, 64),
        (serval.Mode.PRIORITY_8, 32, 64),
    ):
        params = serval.StreamParams(
            window_packets=w,
            max_packet_bytes=s,
            mode=mode,
            framing=serval.Framing.VARLEN,
        )
        pl = params.plan()
        with serval.Encoder(params) as enc, serval.Decoder(params) as dec:
            assert enc.add_source(b"") == 0
            assert enc.add_source(b"non-empty-1") == 1
            assert dec.add_source(1, b"non-empty-1") == serval.Outcome.ACCEPTED
            wire = bytearray(pl.max_repair_bytes)
            fr = enc.emit_repair_into(wire, serval.Request(scope=serval.Scope.TAIL))
            assert dec.add_repair(memoryview(wire)[: fr.bytes]) == serval.Outcome.ACCEPTED
            peek = dec.peek_recovered()
            assert peek is not None and peek.seq == 0 and peek.bytes == 0
            pkt = dec.pop_recovered_into(bytearray(0))
            assert pkt is not None and pkt.seq == 0 and pkt.bytes == 0

    # 2. 32-repair Schechter Cauchy batch + mid-batch corrupt wire partial outcomes + closed-handle safety
    cparams = serval.StreamParams(window_packets=64, max_packet_bytes=64, mode=serval.Mode.GENERAL)
    cpl = cparams.plan()
    with serval.Encoder(cparams) as enc, serval.Decoder(cparams) as dec:
        payloads = [bytes([(i + j) & 0xFF for j in range(i % 41)]) for i in range(36)]
        for p in payloads:
            enc.add_source(p)
        for i in range(32, 36):
            dec.add_source(i, payloads[i])
        dsts = [bytearray(cpl.max_repair_bytes) for _ in range(32)]
        frames = enc.emit_repair_batch_into(dsts, serval.Request(scope=serval.Scope.TAIL))
        wires = [bytes(dsts[i][: frames[i].bytes]) for i in range(32)]

        # Corrupt final repair in a separate decoder to verify partial outcomes reporting
        with serval.Decoder(cparams) as dec_bad:
            for i in range(32, 36):
                dec_bad.add_source(i, payloads[i])
            bad_wires = list(wires)
            bad_wires[31] = bad_wires[31][:3]  # truncated
            try:
                dec_bad.add_repair_batch(bad_wires)
                raise AssertionError("expected SIZE error on truncated 32nd repair")
            except serval.ServalError as exc:
                assert exc.status == serval.Status.SIZE
                assert exc.done == 31
                assert len(exc.outcomes) == 31

        outcomes = dec.add_repair_batch(wires)
        assert len(outcomes) == 32
        out = bytearray(64)
        for i in range(32):
            pkt = dec.pop_recovered_into(out)
            assert pkt is not None and pkt.seq == i and bytes(out[: pkt.bytes]) == payloads[i]

    # Closed handles reject subsequent calls cleanly without crash
    try:
        enc.add_source(b"after-close")
        raise AssertionError("expected ServalError on closed encoder")
    except serval.ServalError as exc:
        assert exc.status == serval.Status.INVALID

    # 3. Multi-threaded independent Python stream isolation
    errs: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            wp = serval.StreamParams(
                epoch=100 + tid,
                window_packets=64,
                max_packet_bytes=96,
                mode=serval.Mode.PRIORITY_16 if (tid & 1) else serval.Mode.GENERAL,
            )
            wpl = wp.plan()
            with serval.Encoder(wp) as wenc, serval.Decoder(wp) as wdec:
                msg = bytes([(tid * 17 + k) & 0xFF for k in range(37)])
                wenc.add_source(msg)
                buf = bytearray(wpl.max_repair_bytes)
                fr = wenc.emit_repair_into(buf, serval.Request(scope=serval.Scope.TAIL))
                wdec.add_repair(memoryview(buf)[: fr.bytes])
                rbuf = bytearray(96)
                rp = wdec.pop_recovered_into(rbuf)
                assert rp is not None and bytes(rbuf[: rp.bytes]) == msg
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs, f"worker errors: {errs}"
