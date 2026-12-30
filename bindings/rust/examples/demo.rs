use purrfec_serval::{active_isa, version, Decoder, Encoder, Priority, Request, Scope, StreamParams};

fn main() {
    println!("Serval {} (active ISA: {:?})", version(), active_isa());

    let params = StreamParams {
        window_packets: 64,
        max_packet_bytes: 256,
        ..StreamParams::default()
    };
    let plan = params.plan().expect("plan");
    let mut enc = Encoder::new(&params).expect("encoder");
    let mut dec = Decoder::new(&params).expect("decoder");

    for i in 0..8u64 {
        let payload = format!("packet-{i}-variable-payload");
        let seq = enc
            .add_source(payload.as_bytes(), Priority::High)
            .expect("enc add_source");
        if seq != 2 && seq != 5 {
            dec.add_source(seq, payload.as_bytes(), Priority::High)
                .expect("dec add_source");
        }
    }

    let mut wire = vec![0u8; plan.max_repair_bytes];
    for _ in 0..2 {
        let frame = enc
            .emit_repair_into(
                &mut wire,
                Request {
                    scope: Scope::Tail,
                    ..Request::default()
                },
            )
            .expect("emit_repair")
            .expect("non-empty window");
        dec.add_repair(&wire[..frame.bytes as usize])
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
