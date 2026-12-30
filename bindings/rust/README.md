# Serval for Rust

The `purrfec-serval` crate requires Rust 1.77 or newer and a C++20 compiler. It owns the encoder and decoder workspaces. You supply slices for sources, repairs and recovered packets. The [native crate](serval-sys/README.md) builds the C++20 implementation through `cc`.

## Recover a packet with a trailing zero

To use this checkout, run the following from your application's Cargo directory. This assumes the application and `serval` are siblings.

```bash
cargo add --path ../serval/bindings/rust
```

The Rust import uses underscores. Save the example in `src/main.rs` and run `cargo run --release`. Setting the window and maximum payload to 64 selects Tiny.

```rust
use purrfec_serval::{Decoder, Encoder, Priority, Request, Result, StreamParams};

fn main() -> Result<()> {
    let params = StreamParams {
        window_packets: 64,
        max_packet_bytes: 64,
        ..StreamParams::default()
    };
    let plan = params.plan()?;
    let mut enc = Encoder::new(&params)?;
    let mut dec = Decoder::new(&params)?;
    let mut wire = vec![0; plan.max_repair_bytes];
    let mut out = vec![0; plan.max_packet_bytes as usize];

    let seq = enc.add_source(b"A\x00", Priority::High)?;
    let frame = enc.emit_repair_into(&mut wire, Request::default())?
        .expect("one source in the window");
    assert_eq!(frame.bytes, 67);
    dec.add_repair(&wire[..frame.bytes as usize])?;
    let pkt = dec.pop_recovered_into(&mut out)?.expect("one loss");
    assert_eq!(pkt.seq, seq);
    assert_eq!(&out[..pkt.bytes], b"A\x00");
    Ok(())
}
```

In a real stream, send the original immediately with its sequence number and tier. Pass surviving originals to `dec.add_source(seq, data, priority)`. Pop after either kind of input until you receive `Ok(None)`. A recovered empty payload is `Ok(Some(packet))` with `packet.bytes == 0`.

## What should I keep between calls?

- Reuse both handles and the buffers. Handles are `Send` and require exclusive access for mutation. `reset(epoch)` reuses the workspace and restarts the stream.
- For local limits use `params.plan_with_limits(&limits)` and `Decoder::with_limits(&params, Some(&limits))`. Use `None` for defaults. `Some(0)` explicitly disables reordering or deferred storage and is invalid for `max_active_erasures`.
- A successful ingest returns an `Outcome`, including for duplicates and deferred repairs. On `ErrorKind::Drain`, pop pending packets before retrying the unconsumed input.

<details>
<summary>How do batches report progress?</summary>

`emit_repair_batch` stages descriptors for 64 repairs at a time on the stack. `add_repair_batch` uses chunks of 256. Both accept an optional metadata slice. If supplied, give it room for every item. On error, `err.batch_done()` reports the completed prefix when available.

Keep that prefix. On a drain resume at the first unconsumed item. For `ErrorKind::Inconsistent`, see the [deferred replay exception](../../docs/USAGE.md#when-should-i-retry).

</details>

## Run the repository examples

From `bindings/rust` run the following commands. The [demo](examples/demo.rs) drops sources 2 and 5, then recovers them with two General tail repairs.

```bash
cargo test --workspace --all-targets --release
cargo run --example demo --release
```

[Wrapper source](src/stream.rs) · [Stream configuration](../../docs/USAGE.md) · [How Serval works](../../codec_details.md)
