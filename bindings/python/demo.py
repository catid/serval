#!/usr/bin/env python3
"""End-to-end Serval Python demo covering v1 causal streaming (1T/4T) and v2 R4, R6, and T32."""

from __future__ import annotations

import serval


def make_payload(seq: int, length: int) -> bytes:
    return bytes(((seq * 131) ^ (i * 17)) & 0xFF for i in range(length))


def demo_v1(threads: int) -> None:
    cfg = serval.StreamConfig.default()
    cfg.packet_bytes = 1408
    cfg.window_size = 128

    pool = serval.ThreadPool(threads) if threads > 1 else None
    try:
        with (
            serval.StreamEncoder(cfg, pool=pool) as enc,
            serval.StreamDecoder(cfg, pool=pool) as dec,
        ):
            dropped = {10, 11, 12, 42, 43}
            truth: dict[int, bytes] = {}
            for seq in range(64):
                p = make_payload(seq, cfg.packet_bytes)
                enc.add_source_packet(seq, p)
                if seq in dropped:
                    truth[seq] = p
                else:
                    dec.add_source_packet(seq, p)

            hdrs, reps = enc.emit_repair_batch(len(dropped))
            dec.add_repair_batch(hdrs, reps)

            recovered = 0
            while True:
                item = dec.pop_recovered()
                if item is None:
                    break
                seq, data = item
                assert truth[seq] == data
                recovered += 1
            assert recovered == len(dropped)
            print(
                f"[Py   v1 {threads}T] W=128 S=1408B  dropped={len(dropped)} "
                f"repairs={len(reps)}  OK ({recovered} packets recovered)"
            )
    finally:
        if pool is not None:
            pool.close()


def demo_v2_r(label: str, law: serval.V2CodingLaw) -> None:
    opts = serval.V2Options(
        serval.WireProfile.V2_STREAM_R4,
        w=64,
        packet_bytes=1408,
        coding_law=law,
        code_seed=bytes([0x2A] * 32),
    )
    with serval.StreamV2Encoder(opts) as enc, serval.StreamV2Decoder(opts) as dec:
        dropped = {5, 6, 18, 19}
        truth: dict[int, bytes] = {}
        got: dict[int, bytes] = {}
        r_ord = 0
        for seq in range(32):
            p = make_payload(seq, 1408)
            enc.add_source(seq, p)
            if seq in dropped:
                truth[seq] = p
            else:
                dec.add_source(seq, p)
            if seq in (8, 22, 31):
                for _ in range(2):
                    wire = enc.emit_repair(r_ord)
                    try:
                        dec.add_repair(r_ord, seq, wire)
                    except serval.ServalError as e:
                        if e.status != serval.Status.DEPENDENT_REPAIR:
                            raise
                    for rs, _tier, rd in dec.drain_recovered():
                        got[rs] = rd
                    r_ord += 1
        for d in dropped:
            assert got[d] == truth[d]
        print(
            f"[Py   v2 {label:<3}] W=64  S=1408B  dropped={len(dropped)} "
            f"repairs={r_ord}  OK ({len(dropped)} packets recovered)"
        )


def demo_v2_t32() -> None:
    opts = serval.V2Options(serval.WireProfile.V2_STREAM_T32)
    with serval.StreamV2Encoder(opts) as enc, serval.StreamV2Decoder(opts) as dec:
        dropped = {2, 9, 10}
        truth: dict[int, bytes] = {}
        got: dict[int, bytes] = {}
        r_ord = 0
        for seq in range(20):
            p = make_payload(seq, (seq * 11) % 65)
            enc.add_source(seq, p)
            if seq in dropped:
                truth[seq] = p
            else:
                dec.add_source(seq, p)
            if seq in (4, 12, 19):
                wire = enc.emit_repair(r_ord)
                assert len(wire) == 67
                try:
                    dec.add_repair(r_ord, seq, wire)
                except serval.ServalError as e:
                    if e.status != serval.Status.DEPENDENT_REPAIR:
                        raise
                for rs, _tier, rd in dec.drain_recovered():
                    got[rs] = rd
                r_ord += 1
        for d in dropped:
            assert got[d] == truth[d]
        print(
            f"[Py   v2 T32] W=64  S=0..64B dropped={len(dropped)} "
            f"repairs={r_ord} (67B wire) OK ({len(dropped)} packets recovered)"
        )


def main() -> None:
    print(f"Serval Python demo (active ISA: {serval.active_isa_name()})")
    demo_v1(1)
    demo_v1(4)
    demo_v2_r("R4", serval.V2CodingLaw.DEFAULT)
    demo_v2_r("R6", serval.V2CodingLaw.R6_ORTHO)
    demo_v2_t32()


if __name__ == "__main__":
    main()
