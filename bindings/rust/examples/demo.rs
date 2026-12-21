use serval::{active_isa, version, Decoder, Encoder, Options, Priority, Request, Scope};

fn main() {
    println!("Serval {} (active ISA: {:?})", version(), active_isa());

    let opts = Options {
        window_packets: 64,
        max_packet_bytes: 256,
        ..Options::default()
    };
    let max_wire = opts.repair_max_bytes().expect("repair_max_bytes");
    let mut enc = Encoder::new(&opts).expect("encoder");
    let mut dec = Decoder::new(&opts).expect("decoder");

    for seq in 0..8u64 {
        let payload = format!("packet-{seq}-variable-payload");
        enc.add_source(seq, payload.as_bytes(), Priority::High)
            .expect("enc add_source");
        if seq != 2 && seq != 5 {
            dec.add_source(seq, payload.as_bytes(), Priority::High)
                .expect("dec add_source");
        }
    }

    let mut wire = vec![0u8; max_wire];
    for _ in 0..2 {
        let frame = enc
            .emit_repair_into(
                &mut wire,
                Request {
                    scope: Scope::Tail,
                    ..Request::default()
                },
            )
            .expect("emit_repair");
        dec.add_repair(frame.end, &wire[..frame.bytes])
            .expect("add_repair");
    }

    let mut out = [0u8; 256];
    while let Some(pkt) = dec.pop_recovered_into(&mut out).expect("pop") {
        println!(
            "Recovered seq={} ({} bytes): {}",
            pkt.seq,
            pkt.bytes,
            String::from_utf8_lossy(&out[..pkt.bytes])
        );
    }
}
