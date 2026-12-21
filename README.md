# <img src="docs/logo.svg" alt="Serval logo" width="64" height="64" align="absmiddle">&nbsp; Serval — Real-Time Packet Recovery for Live Streams

**Serval is a C99/C++20 sliding-window streaming erasure-coding library (with Rust, Go, and Python bindings and zero native hot-path allocations) that rebuilds lost live packets in flight without block-buffering delay or retransmission round-trip wait.** Across a moving window of `1` to `16,384` packets (configured `max_packet_bytes` `1` to `65,536` B, individual payloads `0` to `max_packet_bytes`) behind `#include <serval/serval.h>` and `#include <serval/serval.hpp>`, Serval combines sub-microsecond rolling repair emission at `W = 128` (`361–371 ns`) and `W = 1,024` (`640–651 ns`) plus `1.06–1.08 us` at `W = 4,096` (`11.96x–12.13x` faster than [`catid/siamese`](https://github.com/catid/siamese)), incremental `8.30 GB/s` decoding at `5%` uniform in-order loss, built-in 3-tier priority media protection (`198.9 GB/s` across `16` warm streams on `16` cores), and automatic `67`-byte tiny-packet framing (`30.625 KiB` caller workspace at `W = 64`).

![Serval streaming FEC animation: priority and standard packets flow through a sliding window with inline rolling repairs recovering burst losses in-flight](docs/charts/serval_stream_demo.gif)

## How It Works

Traditional block codes pause to gather a batch of packets before sending parity, while naive sliding-window codes re-scan thousands of old packets for every repair. Serval eliminates both bottlenecks behind one unified `serval_*` / `serval::` API, routing regimes in strict precedence (**Priority** $`\to`$ **Tiny** $`\to`$ **General**):

- **Hybrid rolling summaries + sticky Cauchy overflow:** Across all nine power-of-two rolling profile windows (`W in {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}`), the sender maintains compact odd-order DFT bins and four moving-origin polynomial moments over `GF(2^8)` (`0x11D`) stacked to `GF(2^32)` inside self-describing `8 + S`-byte wire frames. Emitting more than `min(4, E, W)` repairs on a stationary window, configuring a non-profile window width, or explicitly requesting `SERVAL_TAIL` for a frozen-window tail or blackout burst emits top-bit-separated `GF(2^32)` Cauchy equations (persistent ordinal cursor wrapping modulo `2^31`, multi-row GEMM batch emission, and closed-form Schechter batch burst decoding up to `max_active_erasures <= 16,384`).
- **Built-in 3-tier priority media & automatic tiny-packet framing:** Setting `mode = SERVAL_MODE_PRIORITY` (`16 <= W <= 256`, `1 <= max_packet_bytes <= 16,383`) tags variable-length media packets (`0..max_packet_bytes`) as `SERVAL_HIGH`, `SERVAL_MED`, or `SERVAL_LOW` without padding (`20 B` self-describing `CRC-16/CCITT`-protected support header) and recovers `SERVAL_HIGH` keyframes first via an incremental H-first Schur solver — selecting `GF(2^8)` normalized Cauchy (`SERVAL_MODE_PRIORITY_8`) for `16 <= W <= 176` (explicit up to `W <= 224`, validated against receiver capacity `W + 2Q <= 240`, with a `64 x 192` split for `16 <= W <= 128` and a `15 x 240` split for `129 <= W <= 224` plus automatic lossless `GF(2^8) -> GF(2^32)` promotion up to `65,536` promoted ordinals/endpoint on `SERVAL_TAIL` or `GF(2^8)` endpoint row exhaustion) and `GF(2^16)` Cauchy (`SERVAL_MODE_PRIORITY_16`, `32,768` ordinals/endpoint) for `177 <= W <= 256`. Under default `SERVAL_MODE_AUTO` with `1 <= max_packet_bytes <= 64` and `1 <= window_packets <= 128`, streams switch automatically to self-describing `67`-byte shifted-Cauchy framing (`SERVAL_MODE_TINY`) with continuous label renewal.
- **Incremental receiver caching & multi-ISA parity:** The receiver caches known-source contributions (`30 ns` median in-order source ingest) and maintains a rectangular Gauss–Jordan RREF tableau inside a caller-owned workspace with zero steady-state native heap allocations, auto-dispatching bit-identically across x86-64 (`AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `AVX-128`, `SSSE3`), `ARM64 NEON` (`ARMv8.0-A` + `ARMv8.2-A+SHA3`), and portable `Scalar`.

Mathematical derivations, wire layouts, and `31` machine-checked Lean 4 theorems live in **[math.md](math.md)**, **[math_details.md](math_details.md)** ([`docs/math/`](docs/math/01-paradigms-and-tower.md)), **[code_math.md](code_math.md)**, and **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)**.

## Where It's Useful

Measurements below come from the pinned `AMD Ryzen Threadripper 9980X` suite (`AVX-512+GFNI`, `1` physical core unless noted; deterministic `1080p60` trace-driven video simulations were recorded at `483d87d95b01` on a Threadripper PRO 9985WX) in **[BENCHMARKS.md](BENCHMARKS.md)**:
- **Throughput (`GB/s` = `10^9 B/s`):** Original payload bytes per second (`1,408 B / combined_ns` for `R4`; `total_timed_source_packets * 1,408 B / decoder_ns` for `M2-DEC`; `24` variable-length media packets averaging `857.08 B` up to `1,200 B` in priority/SFU suites, with decode and SFU-relay cells `memcmp`-verified against ground truth).
- **Latency (`ns` / `us`, `p50` & `p99`):** Median (`p50`) and 99th-percentile (`p99`) time per repair emission, per-repair decoder ingestion, or multi-packet cohort.
- **Memory (`KiB` / `MiB`) & Wire Cap:** Fixed workspace footprint in binary `KiB`/`MiB`, and strict chronological wire budget (`<= 1.25x`, charging every header, repair, feedback packet, and resend).

**Live video calls, WebRTC & cloud gaming**

Losing a keyframe freezes playback until a decodable reference arrives. Across `24` held-out `1080p60` `TL3_0B` H.264/HEVC/AV1 traces (`8` held-out clips $`\times`$ `3` encoders from the `81`-trace suite, `100 ms` deadline, `60 ms` RTT, `768` runs/arm under a strict `<= 1.25x` chronological wire cap), Serval Priority `GF(2^8)` Schur (with paid RTCP NACK permitting `HIGH`/`MED` resends inside the `1.25x` budget) reduced **simulated reference-chain freeze to `8.55 s/min` (`9.91 s/min` display-tick freeze, `87.75%` playable `L0`)** — and `8.65 / 10.01 s/min` with Priority `GF(2^32)` Cauchy — beating pure-FEC time-paced expanding-window Reed–Solomon (`9.34 / 10.14 s/min`; `9.73 / 10.72 s/min` with paid NACK), pure-FEC equal protection (`13.52 / 14.14 s/min`), and a historical `v1` equal-protection + NACK baseline (`12.67 / 13.41 s/min`).

**High-density SFU video relays & media routers**

Selective Forwarding Units terminate and re-protect hundreds of rooms on one host. Priority caller workspaces measured `159.0 KiB` (`162,816 B`) encoder + `401.2 KiB` (`410,816 B`) decoder RAM per stream in the recorded SFU benchmark (`W = 128`, `1,200 B` max payload, `U = 32, J = 16, Q = 0`; current LP64 `serval_plan()` sizing is `165.31 KiB` / `169,280 B` encoder + `401.25 KiB` / `410,880 B` decoder), reaching **`12.65–13.52 GB/s` mean (`12.69–13.61 GB/s` median)** on `1` core. Across `16` cores, **`16` warm streams (`1`/core)** reach **`198.9 GB/s` mean (`199.4 GB/s` median) offered media encode** (`249.1 GB/s` wire, `1.66 us` `p50`) and **`34.6 GB/s`** full `Decode -> Re-Encode` SFU relay, while **`512` concurrent streams (`32`/core cold)** sustain **`32.8 GB/s` encode** and **`17.5 GB/s` SFU relay**.

**Low-latency streaming, wide windows & heavy loss**

On fixed-size `1,408`-byte packets (`1` core), rolling repair emission runs in **`361–371 ns`** (`W = 128`, `5.27–6.30 GB/s`), **`640–651 ns`** (`W = 1,024`, **`4.99–6.83 GB/s`**, **`4.82x–5.43x` faster** than [`catid/siamese`](https://github.com/catid/siamese)), and **`1.06–1.08 us`** (`W = 4,096`, **`12.13x` faster `p50` and `41.9x` tighter `p99` at `10%` cadence; `11.96x` faster `p50` at `25%` cadence** than `Siamese`), while decoding at **`8.30 GB/s`** (`W = 128, 5%` uniform in-order loss; **`4.99 GB/s`** under `16`-packet reordering in `1.42 MiB` caller workspace; **`45.52 GB/s`** across `8` cores at `10%` loss) and scaling to `W = 16,384` (`2.80–2.94 us` emit) past `CauchyCaterpillar` (`W <= 192`) and `Siamese` (`W <= 16,000` / `255`-packet burst ceiling).

**Voice calls (VoIP), multiplayer games & robotics**

At `W = 64` with variable-length `0` to `64`-byte packets (`SERVAL_VARLEN`; `W <= 128` supported), automatic `67`-byte shifted-Cauchy framing emits repairs in **`110 ns` `p50`** (`120–121 ns` `p99`) and ingests repairs across `1`–`3` packet loss bursts in **`160–270 ns` median per-repair latency** (`140 ns` emit / `190–291 ns` per-repair ingest on `AVX2+GFNI`) inside **`30.625 KiB`** current LP64 `serval_plan()` caller workspace (`5,568 + 25,792 = 31,360 B`, recorded at `30.56 KiB` / `31,296 B` in the `f57a6a784314` benchmark CSV; layout-calculated **`42.125 KiB`** / `43,136 B` at `W = 128`).

## Streaming Multi-ISA Portability & External Competitor Comparison

![Serval Causal Sliding-Window Streaming Multi-ISA Portability & External Competitors](docs/charts/mode2_isa_and_competitors.png)

Full `9980X` multi-ISA tables, external competitor comparisons (`Siamese`, `CauchyCaterpillar`, `SWiF-Codec`), `67`-byte tiny-framing charts, `16`-core SFU scaling, `1080p60` live-video charts, and candid guidance on short-window or tight-deadline regimes where `Siamese`, `CauchyCaterpillar`, or expanding-window Reed–Solomon leads live in **[BENCHMARKS.md](BENCHMARKS.md)**.

## Quick Start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel && ctest --test-dir build --output-on-failure
```

Send two live variable-length packets in C++20 (`#include <serval/serval.hpp>`), drop packet `1` in transit, and rebuild it immediately from one rolling repair frame:

```cpp
#include <serval/serval.hpp>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    serval::StreamParams params = serval::default_stream_params();
    params.window_packets = 128u;
    params.max_packet_bytes = 1200u;

    serval::Plan plan{};
    if (serval::make_plan(params, plan) != SERVAL_OK) return 1;

    serval::Encoder enc(params);
    serval::Decoder dec(params);
    if (!enc || !dec) return 1;

    const std::vector<uint8_t> p0(900u, 0xA5u), p1(1137u, 0x5Au);
    std::vector<uint8_t> wire(plan.max_repair_bytes), out(params.max_packet_bytes);
    uint64_t s0 = 0u, s1 = 0u;

    if (enc.add_source(p0, SERVAL_HIGH, &s0) != SERVAL_OK ||
        enc.add_source(p1, SERVAL_HIGH, &s1) != SERVAL_OK) return 1;
    auto frame = enc.try_emit_repair(wire);
    if (!frame) return 1;

    if (dec.add_source(s0, p0) < 0) return 1;
    /* Packet 1 is dropped on the network — feed the self-describing rolling repair frame: */
    if (dec.add_repair({wire.data(), frame->bytes}) < 0) return 1;
    auto rebuilt = dec.pop(out);
    if (!rebuilt || rebuilt->seq != s1 || rebuilt->bytes != p1.size() ||
        std::memcmp(out.data(), p1.data(), p1.size()) != 0) return 1;

    std::printf("Recovered packet #%llu (%u bytes)\n",
                static_cast<unsigned long long>(rebuilt->seq), rebuilt->bytes);
    return 0;
}
```

Pure C99 applications (`#include <serval/serval.h>`, `21` exports) query resolved workspace sizes via `serval_plan(&params, &limits, &plan)` and reuse 64-byte-aligned caller workspaces directly (`serval_encoder_create`, `serval_decoder_create` — see [`examples/stream_c_example.c`](examples/stream_c_example.c)).

> **Production tips:**
> - **Preallocate a dedicated 64-byte-aligned workspace per encoder or decoder handle:** Native encode/decode paths perform zero heap allocations after handle creation (each `serval_encoder_t` and `serval_decoder_t` owns its separate 64-byte-aligned workspace, while wire repair buffers use exact byte lengths such as `67 B` in Tiny mode; Python wrappers construct only tiny descriptor/result objects), and `framing = SERVAL_FIXED_SIZE` skips length-framing copies on 4-byte-aligned General payloads.
> - **Request `SERVAL_TAIL` for stationary bursts and authenticate UDP transport:** Pass `SERVAL_TAIL` from the first repair of any frozen-window burst, and run Serval inside QUIC, DTLS, SRTP, or WireGuard (`CRC-16` is not a cryptographic MAC; see [`serval.h`](include/serval/serval.h) / [`serval.hpp`](include/serval/serval.hpp)).

- **[docs/USAGE.md](docs/USAGE.md)** & **[examples/](examples/)** — C99, C++20, priority scopes, **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, **[Python](bindings/python/README.md)**, and CMake (`serval::serval`).
- **[BENCHMARKS.md](BENCHMARKS.md)** & **[simulations/README.md](simulations/README.md)** — `9980X` multi-ISA tables, competitor shootouts, `1080p60` priority video, `16`-core SFU relays, and real-UDP loopback simulations.
- **[math.md](math.md)**, **[math_details.md](math_details.md)**, **[code_math.md](code_math.md)** & **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)** — 5-minute overview, [`docs/math/`](docs/math/01-paradigms-and-tower.md) derivations, wire/kernel layouts, and `31` Lean 4 theorems.
- **[Whitepaper / Defensive Prior Art](docs/papers/02_streaming_uep_fec.pdf)** ([Zenodo DOI 10.5281/zenodo.25472227](https://doi.org/10.5281/zenodo.25472227), [Markdown](docs/papers/02_streaming_uep_fec.md), [LaTeX](docs/papers/02_streaming_uep_fec.tex)) — `37`-page causal sliding-window, rolling-moment, multi-tier UEP, and tiny-packet streaming FEC technical whitepaper and open defensive publication (`INV-S1..S5`).

## Credits, Prior Art & References

Serval builds on the finite-field tower transforms of [`catid/cheetah`](https://github.com/catid/cheetah) and foundational work in erasure coding and finite-field algebra:

- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, et al.** (`2014–2026`) — Novel polynomial basis LCH-FFT and fast binary-field transforms over Cantor towers.
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), **Bostan, Lecerf & Schost** (`2003`), **Didier** (`2009`), and **Gao & Mateer** (`2010`) — Artin–Schreier quadratic towers, additive binary-field transforms, and subproduct-tree evaluation algorithms.
- **Reed & Solomon** (`1960`), **Blömer, Kalfane, Karp, Karpinski, Luby & Zuckerman** (`1995`, XOR-based Cauchy Reed–Solomon erasure codes), and **Roca & Teibi** ([IETF RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681) Sliding-Window Random Linear Code FEC / [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec), `2020`).
- **Jeff Reid (`<jeffareid@jeffareid.net>`)** — Correspondence on self-reciprocal Reed–Solomon generator polynomials and paired-vector SIMD recurrence scheduling (historical `SR4`/`SR6` in `STREAM_UEP`).
- **Christopher A. Taylor (`catid`, `<mrcatid@gmail.com>`)** — [Cheetah](https://github.com/catid/cheetah), [Wirehair](https://github.com/catid/wirehair), [Siamese](https://github.com/catid/siamese), and [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar) (earlier multi-profile Serval generation preserved on branch `archive/serval-v1`).

Full bibliographic citations live in **[Ch. 5 §7](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)** (indexed via **[math_details.md](math_details.md)**), alongside **[math.md](math.md)**.

## License

BSD-3-Clause — see **[License.md](License.md)**.
