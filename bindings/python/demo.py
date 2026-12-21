"""Minimal demonstration of Serval (SERVAL_1.0, 21 exports) unified Python bindings."""

import serval


def main() -> None:
    print(f"Serval {serval.version()} (active ISA: {serval.active_isa().name})")
    params = serval.StreamParams(window_packets=64, max_packet_bytes=256)
    max_wire = params.max_repair_bytes()

    with serval.Encoder(params) as enc, serval.Decoder(params) as dec:
        for i in range(6):
            msg = bytearray(f"python-packet-{i}".encode("ascii"))
            seq = enc.add_source(msg)
            if seq not in (1, 4):
                dec.add_source(seq, msg)

        wire = bytearray(max_wire)
        for _ in range(2):
            fr = enc.emit_repair_into(wire, serval.Request(scope=serval.Scope.TAIL))
            dec.add_repair(memoryview(wire)[: fr.bytes])

        out = bytearray(256)
        while (pkt := dec.pop_recovered_into(out)) is not None:
            print(f"Recovered seq={pkt.seq} ({pkt.bytes} B): {bytes(out[:pkt.bytes]).decode('ascii')}")


if __name__ == "__main__":
    main()
