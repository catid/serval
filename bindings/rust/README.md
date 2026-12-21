# Serval Rust Bindings

Safe, zero-allocation Rust bindings (`serval` and `serval-sys`) for the unified Serval streaming erasure codec — routing in strict precedence across 3-tier priority media (`enable_priority == 1`), automatic `67`-byte tiny framing (`enable_priority == 0`, `1 <= max_packet_bytes <= 64`, `1 <= window_packets <= 128`), and general sliding-window streaming (`W = 1..16,384`, `max_packet_bytes = 1..65,536`).

```bash
cargo test --workspace --release
cargo run --example demo
```
