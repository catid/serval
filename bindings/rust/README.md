# Serval Rust Bindings (`serval` + `serval-sys`)

Zero-CMake, safe, idiomatic Rust bindings for **Serval (`SERVAL_1.0`, 107 C99 exports)** pure streaming FEC:

- **`serval-sys`**: Compiles Serval's C++20 core and per-TU SIMD leaf kernels directly via `cc` with strict per-TU baseline ISA isolation (`-std=c++20 -fno-exceptions -fno-rtti -fno-lto`) and exposes all 107 `SERVAL_1.0` symbols.
- **`serval`**: Zero-`unsafe` public API covering **v1 causal sliding-window streaming** (`StreamEncoder`, `StreamDecoder`, `ThreadPool`, 32B / M2-Var / F1 Short / F2 Relative wire framing) and **v2 streaming** (`StreamV2Encoder`, `StreamV2Decoder`, `StreamUepEncoder`, `StreamUepDecoder` for `R4`, `R4_D5`, `R6_ORTHO`, `M2-DEC`, `T32`, and `STREAM_UEP`).

## Build, Test & Run

From the repository root:

```bash
cd bindings/rust
cargo test --release
cargo clippy --all-targets -- -D warnings
cargo run --release --example demo
```

To point at an out-of-tree Serval checkout, set `SERVAL_SRC_DIR=/path/to/serval`.
