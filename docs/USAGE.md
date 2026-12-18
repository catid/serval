# Serval Usage & Technical Reference

Complete integration guide, C++20 examples, C99 ABI (`101` exports) and language bindings, compact wire framing, memory sizing, practical deployment tips, real-UDP simulation results, and codec-selection tradeoffs for **Serval** (`#include <serval.hpp>`, `namespace serval` and `namespace serval::v2`, plus `#include <serval/serval_c.h>` for the `101`-symbol C99 ABI). For the overview and headline benchmarks, see [README.md](../README.md); for full multi-ISA and 1–64-core benchmark data, see [BENCHMARKS.md](../BENCHMARKS.md).

## Contents

- [Streaming Profiles at a Glance](#streaming-profiles-at-a-glance)
- [Building & CMake Integration](#building--cmake-integration)
- [Example: Causal Sliding-Window Streaming](#example-causal-sliding-window-streaming)
- [Serval v2 Streaming (`R4` / `M2-DEC` / `STREAM_UEP` / `T32` / `T64`)](#serval-v2-streaming-r4--m2-dec--stream_uep--t32--t64)
- [API Notes: Memory, Errors, Threads & Namespace](#api-notes-memory-errors-threads--namespace)
- [C99 ABI & Language Bindings (Python, Rust, Go)](#c99-abi--language-bindings-python-rust-go)
- [Wire Packet Headers](#wire-packet-headers)
- [Memory Sizing & Footprint](#memory-sizing--footprint)
- [Practical Tips, Security & Fuzzing](#practical-tips-security--fuzzing)
- [Real-Network Simulations (UDP)](#real-network-simulations-udp)
- [When to Consider Alternatives](#when-to-consider-alternatives)
- [Related Documentation](#related-documentation)

---

## Streaming Profiles at a Glance

Serval provides two complementary zero-delay sliding-window streaming FEC engines behind `#include <serval.hpp>` (C++20) and `#include <serval/serval_c.h>` (C99 ABI):

| | **Serval v1 (`StreamEncoder` / `StreamDecoder`)** | **v2 `R4` / `R6` + `M2-DEC`** | **v2 `STREAM_UEP` (Unequal Error Prot.)** | **v2 `T32` / Experimental `T64`** |
|---|---|---|---|---|
| **Use it for** | General live video, large bursts/blackouts (`E > 255`), late-join streams, arbitrary `S >= 1` | Sub-microsecond steady-state repair emission (`380 ns..2.94 us`) & high-throughput `M2-DEC` decoding | Multi-tier live video (`HIGH`/`MID`/`LOW`), variable-length media packets & SFU decode-to-re-encode relays | Tiny `0..64 B` VoIP, game-state, telemetry & interactive RPC packets |
| **How it works** | Origin-translated subspace-Cauchy chunk transforms (`GF16` default or `GF32`) + 3-stage causal decoder | Odd-order multiplicative DFT (`L = 15, 85, 255`) + `4`/`6` moving-origin polynomial moments + rectangular `GF(2^32)` RREF | Unpadded variable-length planar slots + `GF(2^8)` `SR4`/`SR6` & Norm-Cauchy or `GF(2^16)`/`GF(2^32)` Cauchy + 2-stage H-first Schur RREF (`16 B` `CRC-16` header) | Shifted-Cauchy weights over `GF(2^32)` (`T32`) or opt-in experimental exact-MDS `GF(2^64)` (`T64`) + 1-byte `GF(2^8)` variable-length marker (`67 B` repair) |
| **Limits** | Window `W` from `16` to `16,384`; arbitrary bursts up to `W`; 64-bit sequence numbers | Windows `W in {64, 128, 1024, 4096, 8192, 16384}`; fixed 4-byte-aligned `4 <= S <= 65,536` (`S % 4 == 0`) | `W <= 240` (`GF(2^8)`) or `W <= 256` (`GF(2^16)`/`GF(2^32)`); always-tiered variable `0..16,383 B` (pass `HIGH` for uniform protection) | `W = 64` (and `128` for `T32`); variable `0..64 B` payloads; `< 38 KiB` total RAM at `W = 64` (`T64` requires `-DSERVAL_ENABLE_EXPERIMENTAL_V2=ON`, `OFF` by default) |

One binary picks the best backend for the host CPU at runtime: `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `AVX-128`, `SSSE3`, `ARM64 NEON`, or portable C++ `Scalar`. Tests confirm that every x86 SIMD backend and the portable `Scalar` backend produce bit-identical bytes on the wire across arbitrary sender and receiver thread counts. (The ARM64 NEON backend is cross-compiled and ISA-audited across portable `ARMv8.0-A`, `neoverse-v2`, and `apple-m3`.)

---

## Building & CMake Integration

You need CMake 3.22+ and a C++20 compiler (tested with GCC 13.3 and Clang 20.1.8). The core library has no third-party dependencies. Some of the default tests are written in C, so a default build also needs a C compiler. Pass `-DCHEETAH_RATELESS_BUILD_TESTS=OFF` to build with only a C++ compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/stream_example
```

From your own CMake project, after `cmake --install build`:

```cmake
find_package(serval CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE serval::serval)
```

`pkg-config` manifests (`serval.pc` and `serval_c.pc`) are installed alongside the CMake package config.

---

## Example: Causal Sliding-Window Streaming

Stream packets continuously, lose a contiguous burst, and recover lost packets on the fly without waiting for a block boundary (see also [`examples/stream_example.cpp`](../examples/stream_example.cpp)):

```cpp
#include <serval.hpp>
#include <cstring>
#include <vector>
using namespace serval;

int main() {
    StreamConfig cfg{};
    cfg.window_size  = 1024;  // each repair protects up to the last 1024 packets (16 .. 16384)
    cfg.packet_bytes = 1200;  // bytes per packet
    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_scratch(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_scratch(StreamDecoder::required_scratch_bytes(cfg));
    StreamEncoder enc;
    StreamDecoder dec;
    if (enc.reset(cfg, enc_ws) != Status::Ok || dec.reset(cfg, dec_ws) != Status::Ok) return 1;

    std::vector<uint8_t> pkt(cfg.packet_bytes);
    constexpr size_t kHdr = RepairHeader::kEncodedBytes;      // 32-byte little-endian header
    std::vector<uint8_t> datagram(kHdr + enc.repair_wire_bytes());

    for (uint64_t seq = 0; seq < 64; ++seq) {
        std::memset(pkt.data(), int(seq), pkt.size());        // your application data
        if (enc.add_source_packet(seq, ConstByteSpan(pkt)) != Status::Ok) return 1;
        if (seq < 20 || seq >= 24)                            // network drops packets 20..23
            if (dec.add_source_packet(seq, ConstByteSpan(pkt), dec_scratch) != Status::Ok) return 1;
        if (seq % 8 == 7) {                                   // one repair per 8 packets
            RepairHeader hdr{}, rx{};
            if (enc.emit_repair(ByteSpan(datagram).subspan(kHdr), hdr, enc_scratch) != Status::Ok ||
                hdr.serialize(ByteSpan(datagram)) != Status::Ok) return 1;          // sender
            if (RepairHeader::deserialize(ConstByteSpan(datagram), rx) != Status::Ok ||
                dec.add_repair_packet(rx, ConstByteSpan(datagram).subspan(kHdr), dec_scratch) != Status::Ok)
                return 1;                                                           // receiver
        }
    }
    // Recovered packets wait in a FIFO (or pass a StreamRecoverCallback to dec.reset()).
    uint64_t seq = 0;
    int recovered = 0;
    while (dec.pop_recovered(&seq, pkt.data())) {
        if (seq < 20 || seq >= 24 || pkt[0] != uint8_t(seq) || pkt.back() != uint8_t(seq)) return 1;
        ++recovered;
    }
    return recovered == 4 ? 0 : 1;
}
```

---

## Serval v2 Streaming (`R4` / `M2-DEC` / `STREAM_UEP` / `T32` / `T64`)

For sub-microsecond steady-state repair emission (`R4`/`R6` + `M2-DEC`), variable-length multi-tier Unequal Error Protection (`STREAM_UEP`), or tiny `0..64 B` packets (`T32`, or opt-in experimental exact-MDS `T64` with `-DSERVAL_ENABLE_EXPERIMENTAL_V2=ON`), include `#include <serval.hpp>` (`namespace serval::v2`) in C++20 or `#include <serval/serval_c.h>` in C99:

- `SERVAL_WIRE_V2_STREAM_R4` (`1`): Rolling odd-DFT + 4/6-moment encoder (`W in {64, 128, 1024, 4096, 8192, 16384}`, fixed 4-byte-aligned `4 <= S <= 65,536`, `S % 4 == 0`) decoded by `M2-DEC` (`U x V` rectangular `GF(2^32)` RREF).
- `SERVAL_WIRE_V2_STREAM_T32` (`2`): 67-byte shifted-Cauchy `GF(2^32)` codec for `0..64 B` variable-length packets (`W in {64, 128}`).
- `SERVAL_WIRE_V2_STREAM_UEP` (`101`, default-ON): Always-tiered, unpadded variable-length (`0..16,383 B` + `tier in {0, 1, 2}`) UEP codec supporting `SERVAL_V2_LAW_DEFAULT` (alias of `SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY` `12`), `SERVAL_V2_LAW_UEP_GF8_SR_COHORT` (`14`, `SR4`/`SR6`), `SERVAL_V2_LAW_UEP_GF16_CAUCHY` (`13`), and `SERVAL_V2_LAW_UEP_{2,3}TIER_EGS` (`10`, `11`). Uses the same unified `serval_stream_v2_*` API as `R4`/`T32` (with `tier` folded directly into `add_source`/`pop_recovered`, plus `serval_stream_v2_pack_uep_repair_ord`, `serval_stream_v2_repair_max_wire_bytes`, and `serval_stream_v2_uep_decoder_stats`; non-UEP profiles fail closed if `tier != SERVAL_UEP_TIER_HIGH`).
- `SERVAL_WIRE_V2_STREAM_T64` (`100`, experimental — `OFF` by default, requires `-DSERVAL_ENABLE_EXPERIMENTAL_V2=ON`): 67-byte shifted-Cauchy tower `GF(2^64)` codec for `0..64 B` variable-length packets (`W = 64`).

See [`tests/test_serval_v2_stream.cpp`](../tests/test_serval_v2_stream.cpp) and [`tests/test_serval_v2_abi_c99.c`](../tests/test_serval_v2_abi_c99.c) for end-to-end C++20 and C99 usage, plus unified `StreamV2Encoder` / `StreamV2Decoder` in [`bindings/python/`](../bindings/python/README.md), [`bindings/rust/`](../bindings/rust/README.md), and [`bindings/go/`](../bindings/go/README.md).

---

## API Notes: Memory, Errors, Threads & Namespace

- **Memory:** All codec state and working buffers come from `Workspace` objects sized with the `required_*_bytes` helpers. The hot path never allocates.
- **Errors & `noexcept`:**
  - The library is built without exceptions or RTTI (`-fno-exceptions -fno-rtti`).
  - Codec operations that can fail return a `serval::Status` (`reset`, `add_*`, `emit_*`, and `RepairHeader`'s span `serialize` / `deserialize` overloads).
  - Accessors return values or const references, callback setters return `void`, and `pop_recovered` returns `bool`. All of these are `noexcept`.
  - The `Workspace` constructor is `noexcept`. If its allocation fails, `capacity()` stays `0` and codec `reset` calls return `Status::WorkspaceTooSmall`.
  - Constructing a `serval::ThreadPool` starts OS threads, so it can throw the standard thread-creation exceptions.
- **Threads:**
  - Pass a `serval::ThreadPool`'s `parallel_for_fn()` to `StreamEncoder::emit_repair` / `StreamDecoder::add_*`, or run independent `StreamEncoder` / `StreamDecoder` instances per stream in parallel across cores.
  - Sender and receiver thread counts are completely independent, and the wire bytes are identical across all ISAs and thread counts.
- **Using Serval and Cheetah in one program:** Serval also defines the alias `namespace cheetah`. If you include `<cheetah.hpp>` after Serval's headers, define `SERVAL_NO_CHEETAH_ALIAS` first. In the opposite include order, the alias is skipped automatically.

---

## C99 ABI & Language Bindings (Python, Rust, Go)

Self-contained zero-CMake bindings in [`bindings/python/`](../bindings/python/README.md), [`bindings/rust/`](../bindings/rust/README.md), and [`bindings/go/`](../bindings/go/README.md) wrap both v1 streaming and v2 (`R4`/`R6`/`T32`/`STREAM_UEP`), while optional standalone example wrappers live under `examples/{python,rust,go}/` and C99/C++20 callers directly access all **101** streaming-only ABI v1 exports (`SERVAL_C_ABI_VERSION == 1`: 16 common/ISA/thread-pool + 67 v1 streaming + 18 unified v2 streaming symbols). None of the bindings is required to build the core C++ library.

| Language | Location | Requirements | Try it |
|---|---|---|---|
| C99 / C11 | [`include/serval/serval_c.h`](../include/serval/serval_c.h) | any C compiler | link `serval_c` (static) or `serval_shared` |
| Python | [`examples/python/`](../examples/python/) | Python 3.9+, standard library only | `python3 examples/python/stream_demo.py` |
| Rust | [`examples/rust/`](../examples/rust/) | Rust 1.75+, no third-party crates | `cd examples/rust && SERVAL_LIB_DIR=../../build cargo run --release --example stream_demo` |
| Go | [`examples/go/`](../examples/go/) | Go 1.21+ with cgo | `cd examples/go && go run -tags serval_build ./cmd/stream_demo` |

Each folder's README explains how to build and run that binding.

---

## Wire Packet Headers

Serval leaves packet framing up to your application. You can use your own wire format or any of the built-in v1 streaming framing helpers below. All helpers are little-endian except `StreamRelativeFrame`, which packs big-endian bit fields so its first byte alone gives the frame length.

| Helper | Size | Use it when |
|---|---|---|
| `RepairHeader::serialize` | 32 B | You want a fixed layout |
| `RepairHeader::serialize_compact` | 8–14 B | You want small repair headers that need no shared state, because they carry the absolute window start. Encoder repairs take 8, 10 or 12 B with GF16 parity and 9, 11 or 13 B with GF32, depending on whether `win_start` is below `2^32`, below `2^48`, or larger. Other valid headers take 13 or 14 B |
| `StreamCompactFrame` | 5–9 B (source), 8–14 B (repair) | You want one self-delimiting tag for both source and repair packets |
| `StreamShortFrame` | 2–9 B (source), 6–8 B (short repair), 8–14 B (other repairs) | Your packets are small (VoIP, game state) and the link may be unauthenticated. Needs no shared state. The short repair form requires GF16 parity, an active repair window span of at most 256 packets, and `win_start < 2^32`; other repairs fall back to the 8–14 B compact form |
| `RepairHeader::serialize_relative` | 6 B (GF16), 7 B (GF32) | Your transport authenticates every datagram (see below) |
| `StreamRelativeFrame` | 2 B (source), 5–7 B (repair) | Your transport authenticates every datagram and you want one tag for both packet kinds (see below) |

The compact v1 streaming formats omit `repair_seq`, which the decoder never reads.

**Relative headers require an authenticated transport.** Relative formats store only the low bits of the window position, so the receiver must already know roughly where the stream is. Use them only when your transport (such as SRTP, DTLS 1.3, or an AEAD-protected QUIC session) authenticates a narrow sequence range for each datagram:

- `RepairHeader::serialize_relative`: the authenticated sequence range must be narrower than 262,144 packets (passed to `deserialize_relative`).
- `StreamRelativeFrame`: the authenticated sequence range must be narrower than 32,768 packets.

After a longer outage on an unauthenticated link, a relative header can silently decode against the wrong window. On unauthenticated or one-way links, use `serialize_compact`, `StreamCompactFrame`, or `StreamShortFrame`.

---

## Memory Sizing & Footprint

- **Serval v1 decoder virtual reservation vs. resident RSS:** Virtual workspaces (`StreamDecoder::required_workspace_bytes` + scratch) reserve full-window blackout headroom — for 1,200-byte `GF16` packets, 1.7 MiB at `W = 128`, 11.65 MiB at `W = 1,024`, and 29.05 MiB at `W = 4,096`. Hot/cold workspace splitting leaves the blackout tail untouched and demand-paged during normal streaming, keeping steady-state resident RSS to **2.79 MiB** (`4.17x` virtual-to-resident ratio) at `W = 1,024` (`2.82 MiB` resident vs. `17.10 MiB` virtual = `6.07x` with `GF32`) and **10.63 MiB** (`2.73x` ratio) at `W = 4,096`.
- **v2 `R4` + `M2-DEC` fixed workspace (`1,408 B` packets):** Encoder + decoder fit in deterministic caller-allocated workspaces — `0.23 MiB` enc / `1.46 MiB` dec at `W = 128`, `1.64 MiB` enc / `2.77 MiB` dec at `W = 1,024`, `6.24 MiB` enc / `7.17 MiB` dec at `W = 4,096`.
- **v2 `STREAM_UEP` fixed workspace (`W = 128`, `U = 32, V = 128, R = 16`, `1,200 B` max payload):** Requires **`158.1–165.2 KiB`** encoder / **`382.9 KiB`** decoder workspace for `GF(2^8)` laws (`GF8_NORM_CAUCHY`, `GF8_SR_COHORT`) and **`166.1 KiB`** encoder / **`401.0 KiB`** decoder workspace for `GF(2^16)` / `GF(2^32)` Cauchy laws.
- **v2 `T32` / `T64` tiny-packet workspace (`W = 64`, `S = 64 B`):** Total encoder + decoder footprint is **`29.4 KiB`** (`5.3 + 24.1 KiB`) for `T32` and **`37.7 KiB`** (`5.3 + 32.4 KiB`) for `T64`.

---

## Practical Tips, Security & Fuzzing

- **Choose a packet size `S` that is a multiple of 4 (or even for `GF16`).** Serval v1 `GF32` pads repairs up to the next multiple of 4 bytes; default `GF16` parity requires only an even `S` for zero padding. Originals are never padded.
- **v1 streaming repairs repeat if the window stops moving.** With the default `GF16` parity, a window whose start and end both stay fixed gets at most 32,768 distinct repairs before repeating. If you may send more than that (for example more than `2W` repairs on a stalled `W = 16,384` window), set `cfg.parity_field = StreamParityField::GF32`, which allows 8,388,608 distinct repairs.
- **v1 wire consistency verification.** `StreamConfig::verify_wire_consistency` defaults to `false` (trusting authenticated transports and skipping redundant payload re-verification for known and duplicate packets while keeping header and bounds checks fail-closed). Set it to `true` on unauthenticated links to enable redundant payload re-verification against already-known packets.
- **Occasional extra repair on overlapping bursts.** Recovery needs enough linearly independent repairs covering the lost packets. In an overlapping-burst stress test, about 2 in 100,000 trials waited for one additional covering repair (57 of 2,700,000; `0 / 2,700,000` with `+1` covering repair).
- **Fuzzing & sanitizer verification.** Four Clang-20 `libFuzzer` targets (`fuzz_headers`, `fuzz_stream`, `fuzz_v2_stream`, `fuzz_c_api`) cover the header parsers, v1 streaming, v2 streaming (`R4`/`M2-DEC`/`STREAM_UEP`/`T32`/`T64`), and the `101`-symbol C99 ABI. Build them with Clang and `-DSERVAL_BUILD_FUZZERS=ON` (see [`fuzz/README.md`](../fuzz/README.md)). For vulnerability reporting, see [`SECURITY.md`](../SECURITY.md).

---

## Real-Network Simulations (UDP)

In addition to in-memory benchmarks, [`simulations/README.md`](../simulations/README.md) replays Serval alongside Siamese and CauchyCaterpillar over real Linux `AF_INET` loopback UDP sockets across 9 live-video, blackout, late-join, VoIP, and competitive gaming scenarios, verifying `0` kernel drops and 100% byte-exact recovery:

| Scenario | Serval | Best alternative |
|---|---|---|
| 120 fps video, `W = 128`: wire bytes / repair time (median / p99) | **4,810,373 B**; 1.31 / 2.54 us (short headers; decode p99 6.94 us) | Siamese: 4,812,781 B; **1.18 / 1.44 us** (decode p99 10.98 us). CauchyCaterpillar: 4,810,438 B; 2.49 / 6.41 us (decode p99 **3.89 us**) |
| Video with a 512-packet or 2,048-datagram blackout, `W = 4,096` | **100% recovered** (1,280 / 1,280 lost sources on `e2048`; emit **0.47 / 10.41 us**) | Siamese: 0% recovered (255-packet burst limit); emit 10.38 / 12.89 us |
| Viewer joins 1 second late | **frame loss 54.17% -> 0%** | Siamese: stays at 54.17% |
| VoIP, 64-byte packets, `W = 64`: total bytes on the wire / median repair time | **119,244 B / 0.281 us** (short headers; p99 **0.396 us**) | CauchyCaterpillar: 119,325 B / 0.511 us (p99 2.825 us). Siamese: 119,575 B / 0.461 us (p99 0.576 us) |

**Where Serval v1 does not win in these UDP runs:**

- **Decode tail latency on tiny packets and `W = 128` video:** CauchyCaterpillar had lower 99th-percentile decode time in the 64-byte game test (0.83 vs. 1.41 us; Siamese 1.20 us) and in the `W = 128` video test (3.89 vs. 6.74–6.97 us across Serval's framing modes, where Serval still beat Siamese's 10.98 us).
- **Repair `p99` tail on `W = 128` and `W = 1,024` video (Serval v1):** Siamese had lower `p99` repair time at `W = 128` (1.44 vs. 2.54 us) and `W = 1,024` Wi-Fi (3.81 vs. 4.81 us — though Serval beat Siamese on median repair time 1.41 vs. 3.16 us and decode `p99` 7.01 vs. 12.39 us). Serval v2 `R4` closes this gap substantially (`380 ns` `p50` / `440 ns` `p99` at `W = 128`; `691 ns` / `792 ns` at `W = 1,024`).

---

## When to Consider Alternatives

Serval does not beat every library in every regime (see [BENCHMARKS.md §7](../BENCHMARKS.md#7-candid-engineering-tradeoffs-when-to-choose-another-library) for full evidence):

- **Fixed-rate block codes (`catid/cheetah` or `catid/leopard`):** If your workload is block-oriented with fixed `(K, R)` redundancy known up front, [`catid/cheetah`](https://github.com/catid/cheetah) or [`catid/leopard`](https://github.com/catid/leopard) is purpose-built for block storage stripes.
- **Rateless block fountains (`catid/wirehair`):** If you need a block fountain rather than a sliding-window stream, use [`catid/wirehair`](https://github.com/catid/wirehair).
- **Small-window uniform-loss decode or `W = 1,024` 64-stream compact decode (`catid/siamese` or `catid/CauchyCaterpillar`):** Provided bursts never exceed `E = 255` (Siamese) or windows `W = 192` (CauchyCaterpillar), they lead Serval v1 uniform-loss decode at `W = 128` (9.57 / 9.09 vs. 7.98 GB/s at 10% repair) and Siamese leads `64 KiB` `W = 1,024` uniform decode/p99 (3.21 vs. 2.62 GB/s), non-GFNI AVX2 `W = 1,024` Serval v1 (4.10 / 5.70 vs. 2.43 / 2.83 GB/s), and 64-stream compact `W = 1,024` decode (132.9 vs. 86.1 GB/s canonical; 235.9 vs. 176.5 GB/s paired — while Serval leads 64-stream encode, 8-core CCD-spread, 64-stream `W = 4,096` by 3.7x–5.0x encode and 2.1x–3.4x decode, and `R4` emit `p50`/`p99` across all `W`).
- **Strict IETF RFC 8681 wire interoperability:** Use `irtf-nwcrg/swif-codec` when RFC 8681 wire compatibility is mandatory.

---

## Related Documentation

| Document | What is inside |
|---|---|
| [README.md](../README.md) | Overview, headline streaming performance, and quick start |
| [BENCHMARKS.md](../BENCHMARKS.md) | Full streaming benchmark report: all 6 x86 ISAs + Scalar, 1–64 cores, v1 & v2 streaming, methodology, and reproduction |
| [simulations/README.md](../simulations/README.md) | Real-UDP socket simulations of live video, blackouts, VoIP, and gaming, and how to rerun them |
| [math.md](../math.md) | 5-minute mathematical overview of v1 & v2 streaming and the finite-field tower |
| [math_details.md](../math_details.md) | Chapter Index & Notation Hub for the streaming proof chapters (`docs/math/`) |
| [code_math.md](../code_math.md) | Where each theorem lives in the code: wire formats, memory sizing, and thresholds |
| [FUNDAMENTAL_ALGORITHMS.md](FUNDAMENTAL_ALGORITHMS.md) | Research notes on the core streaming algorithms |
| [ALGORITHMIC_OPTIMIZATIONS.md](ALGORITHMIC_OPTIMIZATIONS.md) | Profiling notes and streaming optimization roadmap |
| [fuzz/README.md](../fuzz/README.md) | The 4 streaming `libFuzzer` targets and how to run them |
| [CHANGELOG.md](../CHANGELOG.md) | Release history, ABI additions, and upgrade notes |
| [SECURITY.md](../SECURITY.md) | Vulnerability disclosure and integrator security policy |
| [License.md](../License.md) | BSD-3-Clause License |
