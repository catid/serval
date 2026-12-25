# <img src="docs/logo.svg" alt="Serval logo" width="64" height="64" align="absmiddle">&nbsp; Serval — Packet Recovery for Live Streams

When packets drop during a voice call, live video broadcast, or multiplayer match, waiting on a retransmission round trip causes a visible stutter — while classical block erasure codes add their own buffering delay by waiting to collect a full batch of packets before sending parity.

**Serval** is a sliding-window streaming erasure-coding library that protects and rebuilds live packets in flight with **zero block-buffering delay**. It is written in zero-allocation C99/C++20 (`SIMD`-accelerated across x86-64, Edge ARM64 for iOS/Android/Raspberry Pi, and freestanding WebAssembly `SIMD128`) with Rust, Go, Python, SwiftPM, and WebAssembly/TypeScript bindings.

![Serval streaming FEC animation: priority and standard packets flow through a sliding window with inline rolling repairs recovering burst losses in-flight](docs/charts/serval_stream_demo.gif)

## How the Core Trick Works

Naive sliding-window codes avoid block delay, but re-scan hundreds or thousands of buffered packets every time they emit a repair. Serval eliminates that rescan behind one unified API (`<serval/serval.h>` / `<serval/serval.hpp>`), automatically choosing the right engine from your window size, packet size, and priority settings (**Priority → Tiny → General**):

- **General streaming (Tiered pure-XOR CRT + odd moments + Cauchy overflow):** Maintains three pairwise-coprime pure-XOR rolling residue banks (`(7, 8, 9)`, `(15, 16, 17)`, `(63, 64, 65)`, or `(127, 128, 129)`) paired with four global odd-power moments (`{y¹, y³, y⁵, y⁷}`, pure `GF(2⁸)` for `W <= 255` and `GF(2¹⁶)` for `W >= 256`) across sliding windows up to `16,384` packets (`0..65,536 B` payloads). Routine repair emission combines a small strided slice of pre-XORed buckets and moments in under a microsecond (`0` background bank warmups), while stationary loss bursts or `SERVAL_TAIL` flushes seamlessly switch to deterministic `GF(2³²)` Cauchy equations.
- **3-tier priority video (`SERVAL_MODE_PRIORITY`):** Lets live media senders tag variable-length packets (`0..16,383 B`) as `SERVAL_HIGH`, `SERVAL_MED`, or `SERVAL_LOW` with zero padding. Under heavy congestion, the decoder solves `SERVAL_HIGH` keyframes before lower-tier traffic so video keeps playing instead of freezing on a broken reference frame.
- **Tiny real-time packets (`SERVAL_MODE_TINY`):** Auto-selected for small VoIP, control, and game streams (`1..64 B` payloads, `W <= 128`). Packs variable-length recovery into self-describing `67`-byte frames inside a **`30.56 KiB`** (`31,296 B`) total encoder + decoder workspace at `W = 64`.

## Performance at a Glance

Measured on an `AMD Ryzen Threadripper 9980X` (`AVX-512+GFNI`; single core unless noted). **Stream goodput** counts the full protected media stream per second; **output throughput** counts newly emitted repair bytes or reconstructed lost bytes per second:

| Workload | Stream Goodput & Latency | Output Throughput & Impact |
| :--- | :--- | :--- |
| **Rolling Repair Emit** (`1,408 B`, `1T`) | **`351 ns`** (`W = 128`) · **`631 ns`** (`W = 1,024`) · **`1.05 µs`** (`W = 4,096`) | **`4.01 GB/s`** (`W = 128`) · **`2.23 GB/s`** (`W = 1,024`) repair emit · **`2.9×–12.1×` faster** than [`Siamese`](https://github.com/catid/siamese) (`W = 128..4,096`) |
| **Incremental Decode** (`1,408 B`, `W = 128`) | **`10.10 GB/s`** (`1T`, `5%`) · **`48.63 GB/s`** (`8T`, `10%`) | **`0.49 GB/s`** (`1T`, `5%`) · **`4.69 GB/s`** (`8T`, `10%`) rebuilt · **`18.73 GB/s`** (`8T`, `99%` loss) |
| **3-Tier Priority Media & SFU** (`16T`) | **`209.3 GB/s`** encode · **`41.1 GB/s`** SFU relay (`16` warm streams) | **`261.4 GB/s`** warm wire · **`6.23 GB/s`** warm rebuilt · **`35.6` / `17.9 GB/s`** across `512` cold streams |
| **`1080p60` Live Video Traces** (`<= 1.25×` wire) | **`8.55 s/min`** freeze vs. `13.52 s/min` equal FEC | **`37%` fewer freeze seconds** across `24` H.264/HEVC/AV1 traces with paid RTCP NACK |
| **Tiny `67`-Byte Framing** (`W = 64`, `1T`) | **`100–110 ns`** emit · **`160–221 ns`** repair ingest | **`0.61–0.67 GB/s`** `67 B` emit · `1`–`3` packet bursts in **`30.56 KiB`** workspace |

![Serval Causal Sliding-Window Streaming Multi-ISA Portability & External Competitors](docs/charts/mode2_isa_and_competitors.png)

Full stream-goodput vs. output-throughput breakdowns, symmetric channel-loss results, `16`-core SFU scaling charts, and candid guidance on when to pick [`Cheetah`](https://github.com/catid/cheetah) or [`Wirehair`](https://github.com/catid/wirehair) instead live in **[BENCHMARKS.md](BENCHMARKS.md)**.

## Quick Start

Build and run the test suite with CMake (`C99` + `C++20`, zero external dependencies):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel && ctest --test-dir build --output-on-failure
```

Send two variable-length packets in C++20, drop packet `1` in transit, and rebuild it immediately from one rolling repair frame:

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

For pure C99 zero-allocation caller workspaces (`serval_plan`, `serval_encoder_create`, `serval_decoder_create`), priority scopes, `SERVAL_TAIL` blackout bursts, mobile/Edge ARM64 packaging (SwiftPM, iOS XCFramework, Android NDK), and Rust/Go/Python/WebAssembly setup, see **[docs/USAGE.md](docs/USAGE.md)** and **[examples/stream_c_example.c](examples/stream_c_example.c)**.

## Documentation, Proofs & Whitepaper

- **[docs/USAGE.md](docs/USAGE.md)** & **[examples/](examples/)** — C99, C++20, caller workspaces, priority tiers, CMake (`serval::serval`), iOS/Android/Raspberry Pi Edge ARM64 (`Package.swift`, `scripts/build_android.sh`, `scripts/build_ios_xcframework.sh`), **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, **[Python](bindings/python/README.md)**, and freestanding WebAssembly `SIMD128` (**[bindings/wasm/](bindings/wasm/serval.mjs)**).
- **[BENCHMARKS.md](BENCHMARKS.md)** & **[simulations/README.md](simulations/README.md)** — Full `9980X` multi-ISA tables, competitor shootouts, `1080p60` priority video, `16`-core SFU relays, and UDP loopback simulations.
- **[math.md](math.md)**, **[math_details.md](math_details.md)**, **[code_math.md](code_math.md)** & **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)** — 5-minute math overview, split chapter derivations ([`docs/math/`](docs/math/01-paradigms-and-tower.md)), wire/kernel layouts, and `29` machine-checked Lean 4 theorems.
- **[Whitepaper / Defensive Prior Art](docs/papers/02_streaming_uep_fec.pdf)** ([TDCommons #14146](https://www.tdcommons.org/dpubs_series/14146), [Zenodo DOI 10.5281/zenodo.25472227](https://doi.org/10.5281/zenodo.25472227), [LaTeX](docs/papers/02_streaming_uep_fec.tex)) — Causal sliding-window, rolling-moment, multi-tier priority UEP, and tiny-packet streaming FEC technical whitepaper.

## Credits, Prior Art & References

Serval builds on the finite-field tower transforms of [`catid/cheetah`](https://github.com/catid/cheetah) and foundational work in erasure coding and finite-field algebra:

- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, et al.** (`2014–2026`) — Novel polynomial basis LCH-FFT and fast binary-field transforms over Cantor towers.
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), **Bostan, Lecerf & Schost** (`2003`), **Didier** (`2009`), and **Gao & Mateer** (`2010`) — Artin–Schreier quadratic towers, additive binary-field transforms, and subproduct-tree evaluation algorithms.
- **Reed & Solomon** (`1960`), **Blömer, Kalfane, Karp, Karpinski, Luby & Zuckerman** (`1995`, XOR-based Cauchy Reed–Solomon erasure codes), and **Roca & Teibi** ([IETF RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681) Sliding-Window Random Linear Code FEC / [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec), `2020`).
- **Jeff Reid** — Correspondence on self-reciprocal Reed–Solomon generator polynomials and paired-vector SIMD recurrence scheduling.
- **Christopher A. Taylor (`catid`, `<mrcatid@gmail.com>`)** — [Cheetah](https://github.com/catid/cheetah), [Wirehair](https://github.com/catid/wirehair), [Siamese](https://github.com/catid/siamese), and [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar) (earlier multi-profile Serval generation preserved on branch `archive/serval-v1`).

Full bibliographic citations live in **[Ch. 5 §7](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)** (indexed via **[math_details.md](math_details.md)**), alongside **[math.md](math.md)**.

*Note: AI research tools (including Google Gemini and OpenAI models) assisted with algorithm exploration, proof search, and benchmarking; all formal theorems are machine-checked in Lean 4 and all implementations are independently tested and verified.*

## License

BSD-3-Clause — see **[License.md](License.md)** and **[PATENTS.md](PATENTS.md)** (irrevocable patent grant & non-assertion pledge).
