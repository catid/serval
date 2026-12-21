# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 1.0.x | Yes |

## Reporting a Vulnerability

If you discover a memory safety issue, out-of-bounds read/write, integer overflow, undefined behavior, denial-of-service crash on untrusted wire input, or silent data-corruption bug in Serval (`catid/serval`) — including the C++20 core library, C99 ABI (`libserval`), wire framing parsers, or Rust/Go/Python bindings — please report it privately via GitHub Security Advisories at `https://github.com/catid/serval/security/advisories` rather than opening a public issue.

Please include:
- Exact `serval_options_t` parameters (`window_packets`, `max_packet_bytes`, `max_active_erasures`, `reorder_packets`, `pending_repairs`, `isa` override, `enable_priority`, `fixed_size`, `epoch`, and a non-sensitive `code_seed[32]`) plus the packet sequence/repair trace.
- Minimal reproduction code, fuzz input (Base64 or hex), or test command.
- Active ISA backend (`serval_active_isa()`), thread count, compiler, OS, and CPU architecture.

## Security & Robustness Notes for Integrators

- **Erasure coding is not a cryptographic MAC:** Serval protects against packet erasures (drops and reordering), not adversarial packet forgery or tampering. Priority `20`-byte `CRC-16/CCITT`-protected headers, `T32` `0x01` padding markers, and RREF consistency checks detect accidental corruption and framing mismatches (`SERVAL_INCONSISTENT`), not malicious collision crafting. Over untrusted networks, always run Serval inside an authenticated encrypted transport (QUIC, DTLS, SRTP, Noise, or WireGuard) so forged or bit-corrupted datagrams are rejected before `serval_decoder_add_source` / `serval_decoder_add_repair`.
- **Caller-sized memory & aliasing contracts:** The core library compiles with `-fno-exceptions -fno-rtti -fno-lto` and performs zero native heap allocations on encode, emit, and decode paths once 64-byte-aligned caller workspaces (`SERVAL_ALIGNMENT_BYTES`) are created. All C99 entry points fail closed (`SERVAL_INVALID` / `SERVAL_ALIGNMENT` / `SERVAL_SIZE`) on misaligned workspaces or overlapping workspace/output spans. Distinct handles are thread-safe (`Send`); concurrent calls on the same handle require external synchronization (`!Sync`).
- **Strict per-TU SIMD isolation (`0` `SIGILL` leaks):** Baseline translation units compile cleanly for baseline x86-64 SSE2 (`0` `tzcnt`/BMI/VEX/EVEX leaks) or baseline `ARMv8.0-A` NEON (`-march=armv8-a`), while `SSSE3`, `AVX-128`, `AVX2`, `AVX2+GFNI`, `AVX-512`, `AVX-512+GFNI`, and `ARMv8.2-A+SHA3` (`-march=armv8-a+sha3` `EOR3`) kernels live in isolated leaf translation units verified by `tests/audit_isa.py` and gated behind runtime CPUID/`XGETBV` and Linux `AT_HWCAP` checks.
- **Fuzzing & verification harnesses:** The repository includes three Clang `libFuzzer + ASan + UBSan` targets wired via `cmake/fuzz.cmake` under [`fuzz/`](fuzz/README.md) (`fuzz_stream`, `fuzz_headers`, `fuzz_c_api`), differential CTest verification binaries (`tests/test_fuzz_differential.cpp`, `tests/test_adversarial_api.cpp`), `tests/audit_isa.py` ELF/ISA/ABI auditing, and Rust, Go (`-race`), and Python test suites.
