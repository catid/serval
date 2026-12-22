# <img src="docs/logo.svg" alt="Serval logo" width="64" height="64" align="absmiddle">&nbsp; Serval — Real-Time Packet Recovery for Live Streams

**Serval is a C99/C++20 sliding-window streaming erasure-coding library (with Rust, Go, and Python bindings) that rebuilds lost live packets in flight — without block-buffering delay or retransmission round-trip wait.** Native hot paths do zero heap allocations inside fixed, caller-owned workspaces and dispatch bit-identically across `8` CPU backends (`AVX-512+GFNI` down to `ARM64 NEON` and portable `Scalar`).

![Serval streaming FEC animation: priority and standard packets flow through a sliding window with inline rolling repairs recovering burst losses in-flight](docs/charts/serval_stream_demo.gif)

## Why Streaming FEC?

Traditional block codes wait to gather a full batch of packets before sending parity, adding latency that hurts voice calls, live video, and multiplayer games. Naive sliding-window codes avoid block delay, but re-scan thousands of buffered packets every time they emit a repair.

Serval removes both bottlenecks behind one unified API (`#include <serval/serval.h>` / `#include <serval/serval.hpp>`). You pick your window size, maximum packet size, and optional priority tier, and Serval automatically selects the best engine in strict precedence (**Priority** $`\to`$ **Tiny** $`\to`$ **General**):

- **General streaming (Rolling `R4` + Cauchy overflow):** Maintains compact moving-origin polynomial summaries over $`\mathbb{F}_{2^8}`$ stacked to $`\mathbb{F}_{2^{32}}`$ across sliding windows up to `16,384` packets (`0..65,536 B` payloads). Emitting routine repairs stays sub-microsecond, while deeper bursts or `SERVAL_TAIL` flushes seamlessly switch to $`\mathbb{F}_{2^{32}}`$ Cauchy equations and closed-form Schechter batch decoding.
- **3-tier priority video (`SERVAL_MODE_PRIORITY`):** Lets live media senders tag packets `SERVAL_HIGH`, `SERVAL_MED`, or `SERVAL_LOW` without zero-padding variable-length frames (`0..16,383 B`). The receiver uses an incremental H-first Schur solver to recover `SERVAL_HIGH` keyframes before lower-tier traffic, dramatically cutting video freezes under tight bandwidth caps.
- **Tiny real-time packets (`SERVAL_MODE_TINY`):** Auto-selected for small control, VoIP, and game streams (`1..64 B` payloads, `W <= 128`). Packs variable-length recovery into self-describing `67`-byte frames inside a `30.56 KiB` encoder + decoder workspace at `W = 64`.

## Headline Performance

Measured on an idle `AMD Ryzen Threadripper 9980X` (`AVX-512+GFNI`, `1` physical core unless noted; full `7`-backend tables, competitor curves, and methodology in **[BENCHMARKS.md](BENCHMARKS.md)**):

| Workload | Measured Performance | Highlights & Workspace |
|:---|:---|:---|
| **Rolling `R4` Repair Emit** (`1,408 B`, `1T`) | **`351–360 ns`** (`W = 128`) · **`631–651 ns`** (`W = 1,024`) · **`1.05–1.08 us`** (`W = 4,096`) | **`4.99–6.87 GB/s`** offered throughput at `W = 1,024`; **`4.89x–12.1x` faster** emit `p50` than [`Siamese`](https://github.com/catid/siamese); scales to `W = 16,384` |
| **Incremental `M2-DEC` Decode** (`1,408 B`) | **`10.10 GB/s`** (`W = 128, 5%`) · **`6.56 GB/s`** (`W = 1,024, 5%`) `1T` · **`48.63 GB/s`** (`8T, 10%`) | `30 ns` in-order source ingest; `1.27 MiB` (`W = 128`) / `2.78 MiB` (`W = 1,024`) workspace; **`2.28 GB/s` `1T` / `19.53 GB/s` `8T`** under `99%` source loss |
| **3-Tier Priority Media & SFU** (`W = 128`, `16T`) | **`209.3 GB/s`** median (`203.4` mean) encode · **`41.1 GB/s`** median (`39.4` mean) SFU relay | `16` warm streams (`261.4 GB/s` wire, `1.52 us` `p50`); **`36.4 GB/s` encode & `18.0 GB/s` relay** across `512` cold concurrent streams (`165.5 + 401.2 KiB`/stream) |
| **`1080p60` Live Video Sim** (`<= 1.25x` wire cap) | **`8.55 s/min`** ref-chain freeze (`9.91 s/min` display-tick, `87.75%` playable `L0`) | Priority FEC + paid RTCP NACK across `24` held-out H.264/HEVC/AV1 traces (`100 ms` / `60 ms` RTT), beating expanding-window RS (`9.34 s/min`) and equal protection (`13.52 s/min`) |
| **Tiny `67`-Byte Framing** (`W = 64, 0..64 B`, `1T`) | **`100–110 ns`** emit `p50` · **`160–221 ns`** per-repair ingest `p50` | Recovers `1`–`3` packet bursts inside **`30.56 KiB`** total caller workspace (`5.44 KiB` enc + `25.13 KiB` dec) |

![Serval Causal Sliding-Window Streaming Multi-ISA Portability & External Competitors](docs/charts/mode2_isa_and_competitors.png)

Looking for full multi-ISA breakdowns, `16`-core SFU scaling charts, `67`-byte tiny-packet latency graphs, or candid guidance on when to pick [`Cheetah`](https://github.com/catid/cheetah), [`Wirehair`](https://github.com/catid/wirehair), or [`Siamese`](https://github.com/catid/siamese) instead? See **[BENCHMARKS.md](BENCHMARKS.md)**.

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

For pure C99 zero-allocation caller workspaces (`serval_plan`, `serval_encoder_create`, `serval_decoder_create`), priority scopes, `SERVAL_TAIL` blackout bursts, and Rust/Go/Python setup, see **[docs/USAGE.md](docs/USAGE.md)** and **[examples/stream_c_example.c](examples/stream_c_example.c)**.

> **Two quick production tips:**
> - **Preallocate one 64-byte-aligned workspace per handle** to stay completely heap-free on the hot path, and set `framing = SERVAL_FIXED_SIZE` on 4-byte-aligned General streams to skip length-framing copies.
> - **Pass `SERVAL_TAIL` during frozen-window bursts** and run Serval inside an authenticated transport such as QUIC, DTLS, SRTP, or WireGuard (`CRC-16` checks framing integrity, not cryptographic authentication).

## Documentation, Proofs & Whitepaper

- **[docs/USAGE.md](docs/USAGE.md)** & **[examples/](examples/)** — C99, C++20, caller workspaces, priority tiers, CMake (`serval::serval`), **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, and **[Python](bindings/python/README.md)**.
- **[BENCHMARKS.md](BENCHMARKS.md)** & **[simulations/README.md](simulations/README.md)** — Full `9980X` multi-ISA tables, competitor shootouts, `1080p60` priority video, `16`-core SFU relays, and UDP loopback simulations.
- **[math.md](math.md)**, **[math_details.md](math_details.md)**, **[code_math.md](code_math.md)** & **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/README.md)** — 5-minute math overview, split chapter derivations ([`docs/math/`](docs/math/01-paradigms-and-tower.md)), wire/kernel layouts, and `31` machine-checked Lean 4 theorems.
- **[Whitepaper / Defensive Prior Art](docs/papers/02_streaming_uep_fec.pdf)** ([Zenodo DOI 10.5281/zenodo.25472227](https://doi.org/10.5281/zenodo.25472227), [Markdown](docs/papers/02_streaming_uep_fec.md), [LaTeX](docs/papers/02_streaming_uep_fec.tex)) — `37`-page causal sliding-window, rolling-moment, multi-tier UEP, and tiny-packet streaming FEC technical whitepaper and open defensive publication (`INV-S1..S5`).

## Credits, Prior Art & References

Serval builds on the finite-field tower transforms of [`catid/cheetah`](https://github.com/catid/cheetah) and foundational work in erasure coding and finite-field algebra:

- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, et al.** (`2014–2026`) — Novel polynomial basis LCH-FFT and fast binary-field transforms over Cantor towers.
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), **Bostan, Lecerf & Schost** (`2003`), **Didier** (`2009`), and **Gao & Mateer** (`2010`) — Artin–Schreier quadratic towers, additive binary-field transforms, and subproduct-tree evaluation algorithms.
- **Reed & Solomon** (`1960`), **Blömer, Kalfane, Karp, Karpinski, Luby & Zuckerman** (`1995`, XOR-based Cauchy Reed–Solomon erasure codes), and **Roca & Teibi** ([IETF RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681) Sliding-Window Random Linear Code FEC / [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec), `2020`).
- **Jeff Reid** — Correspondence on self-reciprocal Reed–Solomon generator polynomials and paired-vector SIMD recurrence scheduling (historical `SR4`/`SR6` in `STREAM_UEP`).
- **Christopher A. Taylor (`catid`, `<mrcatid@gmail.com>`)** — [Cheetah](https://github.com/catid/cheetah), [Wirehair](https://github.com/catid/wirehair), [Siamese](https://github.com/catid/siamese), and [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar) (earlier multi-profile Serval generation preserved on branch `archive/serval-v1`).

Full bibliographic citations live in **[Ch. 5 §7](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)** (indexed via **[math_details.md](math_details.md)**), alongside **[math.md](math.md)**.

## License

BSD-3-Clause — see **[License.md](License.md)**.
