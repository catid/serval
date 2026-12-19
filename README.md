# <img src="docs/logo.svg" alt="Serval logo" width="64" height="64" align="absmiddle">&nbsp; Serval

**Zero-dependency sliding-window streaming erasure coding for lossy networks — sub-microsecond repair emission, microsecond burst recovery, and up to 221 GB/s streaming throughput.**

Serval rebuilds lost packets on the fly without block-buffering delay, retransmissions, or backchannels behind `#include <serval.hpp>` and `#include <serval/serval_c.h>`. It delivers two complementary streaming FEC engines sharing a primitive Reed–Solomon binary tower (`0x11D`): **Serval v1 Causal Sliding-Window Streaming** (`StreamEncoder` / `StreamDecoder`, `W = 16..16,384`, exact subspace-Cauchy recovery across bursts far beyond `255` packets) and **Serval v2 Low-Latency & UEP Streaming** (`R4`/`R6` rolling DFT+moment encoders paired with the `M2-DEC` rectangular RREF decoder, `STREAM_UEP` variable-length multi-tier Unequal Error Protection for live video and SFU relays, plus `64 B` tiny-packet `T32` and exact-MDS `GF(2^64)` `T64` burst profiles for VoIP, gaming, telemetry, and QUIC/UDP). A single binary auto-dispatches at runtime across **6 x86-64 SIMD ISAs** (`AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `AVX-128`, `SSSE3`), `ARM64 NEON` *(cross-compiled)*, and portable `Scalar` C++20 (`-fno-exceptions -fno-rtti`, `0` hot-path allocations) with **C99 (`101` ABI exports)**, **Python**, **Rust**, and **Go** bindings.

---

## Benchmarks at a Glance

Measured on an idle **64-core AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, `1,408 B` packets unless noted, every decoded byte `memcmp`-verified; Serval v2 `R4`/`M2-DEC`/`T32`/`T64` rows measured on primitive RS `0x11D`, v1 streaming rows archived from the pre-migration `0x11B` sweep — see [BENCHMARKS.md](BENCHMARKS.md) for full provenance):

| Workload | Serval (`1T` / `64T`) | Headline |
| :--- | :--- | :--- |
| **Sliding-Window Stream (`W = 1,024`, `10%` rep, `5%` loss)** | **`5.65 / 221 GB/s` enc · `6.14 / 177 GB/s` dec** | **`3.8 us` `p99` repair emit** (`1T`), **`2.8 MiB`** resident decoder RAM (`1,200 B`); **`3.7x–5.0x`** faster encode (**`2.1x–3.4x`** decode) than Siamese at `W = 4,096` (`64T`) |
| **Sliding-Window Stream (`W = 1,024..16,384`, `25%` rep, `15%` loss)** | **`3.52 -> 0.81 GB/s` enc · `3.12 -> 0.82 GB/s` dec (`1T`)** | **`27.6x`** faster encode than direct SIMD Cauchy at `W = 16,384`; operates smoothly past CauchyCaterpillar (`W <= 192`) and Siamese (`W <= 16,000`) limits |
| **Sub-us `R4` Repair Emission (`W = 128..16,384`, `10%–25%` rep)** | **`380 ns` (`W = 128`) · `691 ns` (`W = 1K`) · `1.15 us` (`W = 4K`) (`1T`)** | **`2.71x–11.19x` faster** `p50` repair emit (**`37.7x` tighter `p99`** at `W = 4K`: `1.30 us` vs `49.1 us`) than `AVX2` Siamese (**`2.41x`** on matched `AVX2` at `W = 1K`); **`941 ns`** on non-GFNI `AVX-512` (`W = 1K`) |
| **`M2-DEC` Streaming Decode (`W = 128..8,192`, `5%–25%` loss)** | **`6.97 GB/s` (`W = 128`) · `5.75 GB/s` (`W = 1K`) (`1T`)** | **`6.44 GB/s`** on non-GFNI `AVX-512` (`W = 128`); handles `R = 16` packet reordering at **`4.25 GB/s`** (`W = 128`) in **`1.46–2.77 MiB`** fixed workspace |
| **Tiny-Packet `T32` & Exact-MDS `T64` (`W = 64`, `S = 64 B`)** | **`120–160 ns` emit · `170–461 ns` burst dec (`1T`)** | Recovers `1–3` (`T32`) or `1–4` (`T64`) packet bursts on `64 B` VoIP/game frames in **`29.4–37.7 KiB`** total encoder + decoder RAM |
| **Multi-Tier UEP Video & SFU (`W = 128`, `1,200 B` 3-layer)** | **`12.38 / 189.1 GB/s` enc (`1T` / `16T`) · `30.3 GB/s` SFU (`16T`)** | **`STREAM_UEP`** (`SR4` / H-first Schur) cuts interactive video freeze duration by **up to `37%`** vs equal-protection `R4` (`13.5 -> 8.5 s/min`) under a `1.25x` wire cap |
| **Burst & Blackout Recovery (`E = 32..1,024`)** | **`31 us` (`E = 32`) · `331 us` (`E = 256`) `1T` p50** | **`1.8x` faster** than Siamese (`55 us` at `E = 32`; Siamese caps at `E <= 255`); **`100%`** recovery across `2,048`-datagram blackouts (`1,280` source erasures) |


| Serval v2 Low-Latency Streaming (`M2-DEC`, `R4`, `T32` & `T64`) | Serval v1 Causal Sliding Window Across 6 ISAs & vs Competitors |
| :---: | :---: |
| ![Serval v2 Low-Latency Streaming](docs/charts/v2_streaming_m2_r4_tiny.png) | ![Serval v1 Causal Sliding Window vs Competitors](docs/charts/mode2_isa_and_competitors.png) |

| Serval v2 UEP Live Video Protection (`1.25x` Wire Cap) | Serval v2 UEP Multi-ISA & 1–16 Core SFU Throughput |
| :---: | :---: |
| ![Serval v2 UEP Live Video Protection](docs/charts/serval_uep_video_protection.png) | ![Serval v2 UEP Streaming Throughput](docs/charts/serval_uep_throughput.png) |

Full methodology, 6-ISA + `Scalar` sweeps, burst/blackout tables, and workloads where Siamese or CauchyCaterpillar leads: **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## How Serval Works

- **Causal Subspace-Cauchy Streaming (`Serval v1`):** Maps sequence numbers into $`V_{15} \subset \mathbb{F}_{2^{16}}`$ over the primitive Reed–Solomon byte field **`GF(2^8)` polynomial `0x11D`** ($`x^8 + x^4 + x^3 + x^2 + 1`$, stacked to `GF(2^16)` and `GF(2^32)`). Aligned chunks precompute unshifted $`\mathbb{F}_{2^8}`$-twiddle additive transforms and fold into 16-repair micro-cosets via a single-read weighted fold ($`O(W / 16)`$ ops/repair), while the three-stage causal decoder combines progressive chunk cancellation, degree-1 peeling, coset-compressed burst inversion, and demand-paged hot/cold Gauss–Jordan elimination across `W = 16..16,384` with compact `2–9 B` VoIP/gaming headers.
- **Sub-Microsecond Rolling Windows (`Serval v2` `R4`/`R6` + `M2-DEC`):** Replaces Cauchy chunking on steady-state windows (`W = 64..16,384`, fixed `4 <= S <= 65,536`, `S % 4 == 0`) with odd-order multiplicative DFTs (`L = 15, 85, 255`) plus `4` or `6` PRF-keyed $`\mathbb{F}_{2^{32}}`$ polynomial moments, moving-origin Horner shifts, 2-bank physical cursors, and a rectangular $`U \times V`$ Gauss–Jordan RREF decoder (`M2-DEC`) with lazy replay horizon and zero-allocation fixed workspaces.
- **Multi-Tier Unequal Error Protection (`Serval v2` `STREAM_UEP`):** Protects unpadded, always-tiered variable-length datagrams (`0..16,383 B` with zero-copy `HIGH`/`MID`/`LOW` priority tiers; pass `HIGH` for uniform protection) behind a 16-byte `CRC-16/CCITT` repair header. Combines `GF(2^8)` self-reciprocal Reed–Solomon cohorts (`SR4`/`SR6`) and Row-0-XOR normalized Cauchy (`W <= 240`) with `GF(2^16)`/`GF(2^32)` dyadic-paired shifted Cauchy (`W <= 256`) and a two-stage H-first Schur RREF decoder that recovers base-layer keyframes early even when leaf packets remain underdetermined.
- **Tiny-Packet Shifted-Cauchy Burst Codecs (`Serval v2` `T32` & Experimental `T64`):** Protects variable-length `0..64 B` packets over `W = 64` (and `W = 128` for `T32`) using shifted Cauchy weights over tower $`\mathbb{F}_{2^{32}}`$ (`T32`) or opt-in experimental exact-MDS tower $`\mathbb{F}_{2^{64}}`$ (`T64`, requires `-DSERVAL_ENABLE_EXPERIMENTAL_V2=ON`, `OFF` by default) plus a 1-byte $`\mathbb{F}_{2^8}`$-inv flag marker (`67 B` repair payload), with `T32` ($`e \le 3`$) and critical `T64` ($`e = 4`$) staircase trace-mismatch nonsingularity verified in Lean 4.
- **Runtime Multi-ISA Dispatch & Zero Allocations:** Caller-sized `Workspace` slabs keep every hot path free of heap allocations, exceptions, and RTTI, using zero-overhead `VGF2P8AFFINEQB` planar GFNI dispatch with self-inverse Pascal involution conjugation ($`T = \mathtt{0xFFAACC88F0A0C080}`$) and 2-step `0x1D` `PMULL.P8` ARM64 NEON kernels (audited across portable `ARMv8.0-A`, NVIDIA GB300 `neoverse-v2`, and Apple Silicon `apple-m3`) to produce bit-identical wire packets across every SIMD backend, `Scalar`, and thread count.

5-minute mathematical overview, proof chapters (Chapter Index & Notation Hub), and wire/threshold architecture: **[math.md](math.md)** · **[math_details.md](math_details.md)** (`docs/math/`) · **[code_math.md](code_math.md)**.

---

## Quick Start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

```cmake
find_package(serval CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE serval::serval)
```

### Causal Sliding-Window Streaming (`StreamEncoder` / `StreamDecoder`)

```cpp
#include <serval.hpp>
#include <cstdint>
#include <vector>

int main() {
    using namespace serval;
    StreamConfig cfg{};
    cfg.window_size = 1024;
    cfg.packet_bytes = 1200;

    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_scratch(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_scratch(StreamDecoder::required_scratch_bytes(cfg));

    StreamEncoder enc; if (enc.reset(cfg, enc_ws) != Status::Ok) return 1;
    StreamDecoder dec; if (dec.reset(cfg, dec_ws) != Status::Ok) return 1;

    std::vector<uint8_t> pkt(cfg.packet_bytes), repair(cfg.packet_bytes), out(cfg.packet_bytes);
    uint64_t seq = 0, lost_seq = 0;
    RepairHeader hdr{};

    if (enc.add_source_packet(seq, ConstByteSpan(pkt)) != Status::Ok) return 1; // 0 block delay
    if (enc.emit_repair(repair, hdr, enc_scratch) != Status::Ok) return 1;

    if (dec.add_source_packet(seq, ConstByteSpan(pkt), dec_scratch) != Status::Ok) return 1;
    if (dec.add_repair_packet(hdr, ConstByteSpan(repair), dec_scratch) != Status::Ok) return 1;
    while (dec.pop_recovered(&lost_seq, out.data())) { /* deliver rebuilt packet */ }
    return 0;
}
```

### `Serval v2` Low-Latency & Multi-Tier UEP Streaming (`R4` / `M2-DEC` / `STREAM_UEP` / `T32`)

Available via `#include <serval.hpp>` (`namespace serval::v2`) and `#include <serval/serval_c.h>` (unified `serval_stream_v2_*` API). `STREAM_UEP` protects variable-length packets (`0..16,383 B`) across `HIGH` (keyframes/headers), `MID`, and `LOW` (leaf) priority tiers without alignment padding (non-UEP profiles `R4`/`T32` pass `SERVAL_UEP_TIER_HIGH`):

```cpp
serval_v2_options_t opts{};
if (serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_UEP) != SERVAL_STATUS_OK) return 1;
opts.w = 128; opts.packet_bytes = 1200; // default law: SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY
// Allocate workspaces via serval_stream_v2_{encoder,decoder}_workspace_bytes(&opts, &ws)...
serval_stream_v2_encoder_add_source(enc, seq, SERVAL_UEP_TIER_HIGH, idr_pkt, idr_len);
uint64_t repair_ord = 0;
serval_stream_v2_pack_uep_repair_ord(ord, SERVAL_UEP_DIRECTIVE_HIGH_ONLY, 0, 0, &repair_ord);
serval_stream_v2_encoder_emit_repair(enc, repair_ord, wire, cap, &wire_len);
serval_stream_v2_decoder_add_repair(dec, ord, newest_seq, wire, wire_len);
while (serval_stream_v2_decoder_pop_recovered(dec, &rx_seq, &rx_tier, out, out_cap, &out_len) == SERVAL_STATUS_OK) {}
```

`R4`/`R6` + `M2-DEC` support `W in {64, 128, 1024, 4096, 8192, 16384}` (`4 <= S <= 65,536`, `S % 4 == 0`); `T32` supports variable `0..64 B` payloads; experimental `T64` is `OFF` by default (`-DSERVAL_ENABLE_EXPERIMENTAL_V2=ON`).

> **Continuous Streams vs. Fixed-Window / Heterogeneous Multicast:** Keep rolling `v2` (`R4` / `R6` / `STREAM_UEP` + `M2-DEC`) as the default for continuous low-latency streams where `newest_seq` advances with live traffic within `reorder_capacity` (default `64` packets). When emitting a multi-packet repair burst anchored to a *frozen* window endpoint — such as end-of-segment flushing, reorder lag beyond `64` packets, or heterogeneous multicast where receivers sample arbitrary subsets of one shared repair burst — use **`v1` causal sliding-window streaming** (`StreamEncoder::emit_repair_batch_contiguous` / `serval_stream_encoder_emit_repair_batch_contiguous`), whose shifted-Cauchy evaluation over $`\mathbb{F}_{2^{16}}`$ guarantees full MDS rank across every repair subset on a frozen window.

Complete runnable programs, **C99 ABI (`include/serval/serval_c.h`, `101` exports)**, compact packet-framing helpers, and real-UDP socket simulations: **[docs/USAGE.md](docs/USAGE.md)** · **[examples/](examples/)** · **[simulations/README.md](simulations/README.md)**.

---

## Language Bindings (Rust, Go, Python)

Zero-CMake, self-contained bindings for the full **`SERVAL_1.0`** C99 ABI (`101` exports: v1 causal sliding-window streaming + v2 `R4`/`R6`/`T32`/`STREAM_UEP`) live strictly under `bindings/{rust,go,python}/` (zero non-C/C++ manifests in the repository root):

- **Rust ([bindings/rust/](bindings/rust/README.md))** — `serval-sys` (`cc`-built directly from C++20 sources with per-TU SIMD isolation) + safe `serval` crate:
  ```bash
  cd bindings/rust
  cargo test --release
  cargo run --release --example demo
  ```
- **Go ([bindings/go/](bindings/go/README.md))** — zero-dependency cgo module with `//go:generate` native static build:
  ```bash
  cd bindings/go
  go generate ./...
  go test -race ./...
  go run ./cmd/demo
  ```
- **Python ([bindings/python/](bindings/python/README.md))** — zero-runtime-dependency `ctypes` package (`pyproject.toml` strictly inside `bindings/python/`):
  ```bash
  cd bindings/python
  python3 setup.py build_ext --inplace
  python3 -B -m pytest -v
  python3 -B demo.py
  ```

---

## Documentation

- **[docs/USAGE.md](docs/USAGE.md)** — Complete C++20 & C99 guide, Python/Rust/Go bindings, compact packet headers, memory sizing, and practical tips.
- **[BENCHMARKS.md](BENCHMARKS.md)** — Full 1–64-core & 6-ISA + `Scalar` streaming benchmark report against Siamese, CauchyCaterpillar, and SWiF-Codec, plus reproduction commands.
- **[simulations/README.md](simulations/README.md)** — Real-network AF_INET UDP socket simulations across 9 live-video, blackout, VoIP, and competitive gaming scenarios.
- **[math.md](math.md)**, **[math_details.md](math_details.md)** (`docs/math/`) & **[code_math.md](code_math.md)** — 5-minute math overview, finite-field proofs, wire layouts, and Code-to-Math map.
- **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/)** — Machine-checked 27-theorem Lean 4 + Mathlib formalization (`Lean` + `nanoda` + `con-ron`), comprising 8 shifted-Cauchy trace-mismatch nonsingularity theorems for `T32` ($`e \le 3`$) and critical `T64` ($`e = 4`$) staircase masks plus 19 retained combinatorial/matrix-pencil bounds.

## Credits

Serval builds on the finite-field tower transforms of [`catid/cheetah`](https://github.com/catid/cheetah) and foundational work in coding theory:
- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, et al.** (`2014–2026`) — Novel polynomial basis LCH-FFT and fast binary-field transforms.
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), **Bostan, Lecerf & Schost** (`2003`), **Didier** (`2009`), and **Gao & Mateer** (`2010`) — Artin–Schreier towers, additive FFTs, and subproduct-tree algorithms.
- **Reed & Solomon** (`1960`) and **Roca & Teibi** ([RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681) Sliding-Window FEC / `irtf-nwcrg/swif-codec`, `2020`).
- **Jeff Reid (`jeffareid@jeffareid.net`)** — Correspondence on self-reciprocal Reed–Solomon generator polynomials and paired-vector SIMD recurrence scheduling (`SR4`/`SR6` in `STREAM_UEP`).
- **Christopher A. Taylor (`catid`)** — [Cheetah](https://github.com/catid/cheetah), [Siamese](https://github.com/catid/siamese), and [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar).

Full bibliographic citations live in **[math.md](math.md)** and **[Ch 8 §7](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)** (indexed via **[math_details.md](math_details.md)**).

## License

BSD-3-Clause — see **[License.md](License.md)**.
