# Changelog

All notable changes to **Serval (`catid/serval`)** are documented in this file.

## [1.0.0] - 2026-12-20

### Added
- **Unified Single-Codec Streaming API (`include/serval/serval.h`, `include/serval/serval.hpp`):**
  - Clean 22-function C99 ABI and zero-exception/zero-RTTI C++20 RAII wrapper (`serval::Options`, `serval::Encoder`, `serval::Decoder`) with 64-byte-aligned caller workspaces and zero native hot-path heap allocations.
  - **Hybrid Rolling `R4` + Top-Bit `GF(2^32)` Cauchy Overflow + `M2-DEC`:** Sub-microsecond odd-DFT + 4-moment rolling repair emission at `W = 128` (`361–371 ns`) and `W = 1,024` (`640–651 ns`) plus `1.06–1.08 us` at `W = 4,096` across the six rolling profile windows (`64, 128, 1024, 4096, 8192, 16384`), paired with deterministic top-bit-separated `GF(2^32)` Cauchy overflow, sticky `SERVAL_TAIL` frozen-window recovery (configurable `max_active_erasures <= 16,384`), and incremental `M2-DEC` rectangular Gauss–Jordan RREF decoding (`8.30 GB/s` `1T` at `5%` in-order loss, `45.52 GB/s` `8T` at `10%` loss).
  - **Built-In 3-Tier Variable-Length Priority Media (`enable_priority = 1`):** Unpadded `0..16,383 B` planar slots (`SERVAL_HIGH`, `SERVAL_MED`, `SERVAL_LOW`), `15`-row Row-0-XOR `GF(2^8)` normalized Cauchy (`W <= 240` and `W + 2 * effective_pending_repairs <= 240`), `GF(2^16)` Cauchy (`W > 240` or `W + 2 * effective_pending_repairs > 240`, up to `W = 256`), automatic lossless `GF(2^8) -> GF(2^32)` tail/overflow promotion, two-stage H-first Schur RREF decoding, and `20`-byte `CRC-16/CCITT`-protected support headers (`198.9 GB/s` mean encode and `34.6 GB/s` SFU relay across `16` warm streams on `16` cores; `32.8` / `17.5 GB/s` across `512` cold concurrent streams; `8.55 s/min` simulated reference-chain freeze / `9.91 s/min` display-tick freeze on `24` held-out `1080p60` `TL3_0B` traces under `<= 1.25x` wire cap).
  - **Automatic `67`-Byte Tiny-Packet Framing (`T32`):** Automatic `0..64 B` variable-length shifted-Cauchy framing when `enable_priority == 0`, `1 <= max_packet_bytes <= 64`, and `1 <= window_packets <= 128` (`110 ns` emit `p50`, `160–270 ns` per-repair burst ingest `p50` at `W = 64` inside `30.56 KiB` caller workspace; layout-calculated `42.06 KiB` at `W = 128`, with `0..max_packet_bytes` variable lengths when `fixed_size == 0`) with continuous per-endpoint label renewal.
- **Multi-ISA Runtime Dispatch:** Bit-identical wire output across `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `AVX-128`, `SSSE3`, `ARM64 NEON` (`-march=armv8-a` baseline NEON + `-march=armv8-a+sha3` runtime-dispatched `EOR3`), and portable `Scalar` C++20.
- **First-Party Language Bindings:** Self-contained Rust (`bindings/rust/`), Go (`bindings/go/`), and Python (`bindings/python/`) bindings with zero native codec allocations after handle creation (Python wrappers construct small PEP 3118 descriptor and immutable return objects without copying packet payloads).
- **31 Machine-Checked Lean 4 Theorems (`proofs/serval_v2_bounds/`):** Added `HybridRollingCauchy.lean` (`4` theorems) and `AxiomAudit.lean` compile-time verification alongside `RatelessMdsBound.lean` (`8`), `MatrixPencil.lean` (`11`), and `ShiftedCauchy.lean` (`8`).

### Changed
- Consolidated pre-unification dual-API headers (`archive/serval-v1`) into the unified `include/serval/serval.h` and `include/serval/serval.hpp` surface; rateless block-fountain modes live in [`catid/wirehair`](https://github.com/catid/wirehair) (`archive/mode1-fountain` historical only).
