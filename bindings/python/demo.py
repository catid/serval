"""Minimal demonstration of Serval (SERVAL_1.0) unified Python bindings."""

import serval


def main() -> None:
    print(f"Serval {serval.version()} (active ISA: {serval.active_isa().name})")
    opts = serval.Options(window_packets=64, max_packet_bytes=256)
    max_wire = opts.repair_max_bytes()

    with serval.Encoder(opts) as enc, serval.Decoder(opts) as dec:
        for seq in range(6):
            msg = bytearray(f"python-packet-{seq}".encode("ascii"))
            enc.add_source(seq, msg)
            if seq not in (1, 4):
                dec.add_source(seq, msg)

        wire = bytearray(max_wire)
        for _ in range(2):
            fr = enc.emit_repair_into(wire, serval.Request(scope=serval.Scope.TAIL))
            dec.add_repair(fr.end, memoryview(wire)[: fr.bytes])

        out = bytearray(256)
        while (pkt := dec.pop_recovered_into(out)) is not None:
            print(f"Recovered seq={pkt.seq} ({pkt.bytes} B): {bytes(out[:pkt.bytes]).decode('ascii')}")


if __name__ == "__main__":
    main()
