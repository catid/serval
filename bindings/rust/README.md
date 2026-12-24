# Serval Rust Bindings (`purrfec-serval` + `purrfec-serval-sys`)

Safe, zero-allocation hot-path Rust bindings for the `SERVAL_1.0` 21-symbol C99 unified streaming FEC library:
- `StreamParams` + `DecoderLimits` + `make_plan` configuration and 64-byte-aligned workspace planning
- Self-describing repair frames (`Encoder::emit_repair_into` -> `Decoder::add_repair`)
- Built-in 3-tier Priority UEP (`Priority::High`, `Priority::Med`, `Priority::Low`) and automatic `T32` tiny-packet framing
- Stack-staged zero-allocation scatter-gather batch encode/decode (`emit_repair_batch`, `add_repair_batch`)
- Separate `peek_recovered(&self)` and `0`-byte-safe `pop_recovered_into(&mut self, dst)`

```toml
[dependencies]
purrfec-serval = "2.0"
```

```bash
cargo test --workspace --all-targets --release
cargo run --example demo --release
```
