# Serval Rust Bindings (`serval` + `serval-sys`)

Safe, zero-allocation hot-path Rust bindings for the `SERVAL_1.0` 21-symbol C99 streaming FEC library:
- `StreamParams` + `DecoderLimits` + `make_plan` configuration and 64-byte-aligned workspace planning
- Self-describing repair frames (`Encoder::emit_repair_into` -> `Decoder::add_repair`)
- Stack-staged zero-allocation scatter-gather batch encode/decode (`emit_repair_batch`, `add_repair_batch`)
- Separate `peek_recovered(&self)` and `0`-byte-safe `pop_recovered_into(&mut self, dst)`

```bash
cargo test --all-targets
cargo run --example demo
```
