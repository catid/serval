# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 1.0.x (upcoming release) | Yes |
| 0.1.x-beta | Security fixes only |

## Reporting a Vulnerability

If you discover a memory safety issue, out-of-bounds read/write, integer overflow,
undefined behavior, denial-of-service crash on untrusted wire input, or silent data
corruption bug in Serval (`cheetah-rateless`) — including the C++20 core library,
C99 ABI (`libserval`), wire framing parsers, or Python/Rust/Go bindings — please
report it privately via GitHub Security Advisories on
`https://github.com/catid/serval/security/advisories` rather than opening a public
issue.

Please include:
- Exact codec mode and parameters:
  - **Mode 1:** `(K, packet_bytes)`, cache policy, packet IDs, and loss/arrival order.
  - **Mode 2:** `(window_size, packet_bytes)`, field (`GF16`/`GF32`), policy, framing format, `verify_wire_consistency` setting, and sequence/repair trace.
- Minimal reproduction code, fuzz input (Base64 or hex), or test command.
- Active ISA backend (`serval_active_isa_name()`), thread count, compiler, OS, and CPU architecture.

## Security & Robustness Notes for Integrators

- **Erasure coding is not a cryptographic MAC:** Serval protects against packet
  erasures (drops and reordering), not adversarial packet forgery or tampering.
  In Mode 2 `StreamDecoder`, `verify_wire_consistency` defaults to `false` under
  a trust-transport model (assuming an authenticated transport such as DTLS,
  QUIC, WireGuard, or SRTP rejects forged or bit-corrupted packets before FEC
  ingestion). If your application ingests unauthenticated or untrusted raw UDP
  datagrams:
  1. Pair Serval with authenticated encryption or a cryptographic MAC (e.g.,
     ChaCha20-Poly1305, AES-GCM, or HMAC-SHA256) before feeding packets into the
     decoder.
  2. When defending against accidental corruption or untrusted repair metadata on
     unauthenticated links, enable `set_verify_wire_consistency(true)` on Mode 2
     `StreamDecoder` so contradictory wire packets are rejected with
     component-scoped transactional rollback (zero partial-state corruption of
     the rejected component).
- **External-context wire headers (`M2-R` / `F2` & Mode 1 session headers):**
  Stateless headers (`M2-Var` `StreamCompactFrame`, `M2-Short` `StreamShortFrame`,
  and fixed/compact Mode 1 `FountainPacketHeader`) are self-describing on the
  wire. By contrast:
  - Mode 2 anchor-relative headers (`M2-R` with `< 262,144` sequence span and
    `F2` `StreamRelativeFrame` with `< 32,768` span) compress sequence offsets
    against an external anchor and therefore require an authenticated,
    replay-protected transport context spanning strictly within those intervals
    to prevent sequence-number aliasing.
  - Mode 1 session headers (4/6/8 B) omit `(K, packet_bytes)` from the packet
    header — and the 4-byte variant additionally omits the block ID — so
    callers must bind them to externally agreed, authenticated session and
    block parameters.
- **Caller-sized memory & aliasing contracts:** The core library compiles with
  `-fno-exceptions -fno-rtti` and performs zero heap allocations on hot encode,
  emit, and decode paths once workspaces and scratch arenas are allocated. C/C++
  callers must provide valid, non-overlapping writable output buffers and obey
  the `Send`/`!Sync` handle concurrency contract documented in
  [include/serval/serval_c.h](include/serval/serval_c.h) (distinct handles and
  finalized `const` Mode 1 emit calls are thread-safe; concurrent mutations on
  the same handle require external synchronization).
- **Zero-`SIGILL` ISA isolation:** All baseline x86-64 translation units are
  strictly compiled for baseline SSE2 (literal `0 tzcnt`, `0` VEX/EVEX/BMI/SIMD
  leakage), while `SSSE3`, `AVX-128`, `AVX2`, `AVX2+GFNI`, `AVX-512`, and
  `AVX-512+GFNI` kernels are isolated inside pure leaf translation units gated
  behind runtime CPUID/XCR0 checks and audited automatically on x86-64 ELF
  builds by `tests/audit_isa.py` (ARM64 NEON isolation is verified via native
  ARM64 builds, using Linux `HWCAP` checks on Linux and mandatory ARMv8-A NEON
  on non-Linux ARM64 targets).
- **Fuzzing & sanitizer hardening:** Continuous verification covers Clang
  `libFuzzer` harnesses under [fuzz/](fuzz/) (`fuzz_headers`, `fuzz_fountain`,
  `fuzz_stream`, `fuzz_c_api`) alongside GCC `_GLIBCXX_DEBUG` + ASan/UBSan/LSan,
  Clang ASan/UBSan/LSan, Clang TSan, and Go `-race` / `cgocheck2` suites.
