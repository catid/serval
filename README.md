# <img src="docs/logo.svg" alt="Serval logo" width="64" height="64" align="absmiddle">&nbsp; Serval — Packet Recovery for Live Streams

When packets drop during a voice call, live video broadcast, or multiplayer game, waiting on a retransmission round trip causes an audible pop or a frozen screen. Classical block erasure codes avoid retransmissions, but add their own delay by waiting to collect a full batch of packets before sending parity.

**Serval** is a zero-allocation sliding-window erasure-coding library in C99 and C++20 (`21`-function `SERVAL_1.0` ABI) that rebuilds live packets in flight with **zero block-buffering delay**. Source packets go on the wire immediately, while runtime-dispatched SIMD repairs (`x86-64`, Edge `ARM64`, and freestanding WebAssembly `SIMD128`, with Rust, Go, Python, SwiftPM, and TypeScript bindings) protect a trailing window of up to `16,384` packets.

![Serval streaming FEC animation: priority and standard packets flow through a sliding window with inline rolling repairs recovering burst losses in-flight](docs/charts/serval_stream_demo.gif)

## How Serval Works

**Start with a rolling XOR.** Keep a running XOR of the last `W` packets: when packet `s` arrives, XOR `s` in and XOR evicted packet `s - W` out. Zero rescan of the window, and any single drop recovers immediately.

**Generalize to small maintained summaries (`General` mode).** One XOR cannot separate two losses, while rescanning `W = 1,024` packets on every repair wastes cache bandwidth. Serval maintains three coprime pure-XOR residue banks (`(7,8,9)` up to `(127,128,129)`) plus four global odd moments (`{y¹, y³, y⁵, y⁷}`), updating them in one `SlideExact` pass per packet so routine repairs read just `10..28` summary slots in `351–631 ns`.

**Why rolling isn't MDS — and Cauchy fallback.** Any fixed-size summary spans finite algebraic rank, so a long stationary burst can eventually exceed what summaries alone separate. After up to four rolling repairs at one endpoint — or on `SERVAL_TAIL` for a blackout or stream tail — Serval switches automatically to full-window `GF(2³²)` Cauchy equations with exact MDS rank.

**Tiny packets without header bloat (`Tiny` mode, `67 B`).** On `0..64 B` VoIP or game ticks (`W <= 128`), multi-byte length headers waste bandwidth and inline repairs see a causal staircase where ordinary `GF(2⁸)` Cauchy can turn singular. Serval packs variable-length recovery into a `67`-byte frame (`3 B` overhead in `29.56 KiB` RAM at `W = 64`), shifting 7-bit labels by `T = 0x80000000` in `GF(2³²)` so trace mismatch keeps all `30` `1..3`-packet causal staircases nonsingular.

**Keyframes before disposable leaves (`Priority` mode).** In live `H.264`/`HEVC`/`AV1` video, losing a keyframe freezes playback while losing a leaf frame barely registers. Serval weaves nested `HIGH`, `HIGH + MED`, and `ALL` repairs over unpadded packets — placing `W <= 128` coordinates in the `128`-element subgroup `{0..127}` of `GF(2⁸)` against coset poles `>= 128` so mixed-scope `3 × 3` systems never lose rank — and runs an `H`-first Schur solver that recovers keyframes before lower tiers are solvable.

**One `[p0, p2, p1, p3]` tower & candid tradeoffs.** All three engines share one 32-bit binary tower (`GF(2⁸) ⊂ GF(2¹⁶) ⊂ GF(2³²)`) in four planar quarter-slices so byte, 16-bit, and 32-bit SIMD kernels run with zero byte transposes. Rolling summaries do not win everywhere: for narrow windows (`W < 64`, where Serval uses direct Cauchy automatically), fixed storage stripes ([`Cheetah`](https://github.com/catid/cheetah)), or finite file transfers ([`Wirehair`](https://github.com/catid/wirehair)), direct block or fountain coding does less total work.

| Engine | Selection (`serval_stream_params_t`) | Bounds | Wire Frame | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Priority** | `SERVAL_MODE_PRIORITY` (`_8` / `_16`) | `W = 16..256`, `0..16,383 B` | `20 B` `CRC-16` + unpadded data | Live video & SFU relays (`HIGH` recovers first) |
| **Tiny (`T32`)** | `SERVAL_MODE_TINY`, or `AUTO` (`S<=64, W<=128`) | `W = 1..128`, `0..64 B` | Exact `67 B` (`3 B` overhead) | VoIP, game ticks & control (`29.56 KiB` RAM @ `W=64`) |
| **General** | `SERVAL_MODE_GENERAL`, or `AUTO` (`S>64` or `W>128`) | `W = 1..16,384`, `0..65,536 B` | `8 B` + coded slot | UDP/QUIC tunnels, robotics & wide-window streams |

## Performance at a Glance

Measured on an `AMD Ryzen Threadripper 9980X` (`AVX-512+GFNI`, 1 core unless noted). **Stream goodput** counts protected source traffic/s; **output throughput** counts emitted repair bytes/s or rebuilt lost bytes/s:

| Workload | Stream Goodput & Latency | Output Throughput & Impact |
| :--- | :--- | :--- |
| **Rolling Emit** (`1,408 B`, `1T`) | **`351 ns`** (`W = 128`) · **`631 ns`** (`W = 1,024`) · **`1.05 µs`** (`W = 4,096`) | **`4.01 GB/s`** (`W = 128`) · **`2.23 GB/s`** (`W = 1,024`) · **`2.9×–12.1×` faster** than [`Siamese`](https://github.com/catid/siamese) |
| **Incremental Decode** (`1,408 B`, `W = 128`) | **`10.10 GB/s`** (`1T`, `5%`) · **`48.63 GB/s`** (`8T`, `10%`) | **`0.49 GB/s`** (`1T`, `5%`) · **`4.69 GB/s`** (`8T`, `10%`) rebuilt · **`18.73 GB/s`** (`8T`, `99%` loss) |
| **Priority Media & SFU** (`16T`, `W = 128`) | **`209.3 GB/s`** encode · **`41.1 GB/s`** SFU relay (`16` warm) | **`261.4 GB/s`** wire · **`6.23 GB/s`** rebuilt · **`35.6` / `17.9 GB/s`** across `512` cold streams |
| **`1080p60` Live Video** (`<= 1.25×` wire) | **`8.55 s/min`** freeze vs. `13.52 s/min` equal protection | **`37%` fewer freeze seconds** across `24` H.264/HEVC/AV1 traces with paid RTCP NACK |
| **Tiny `67`-Byte Framing** (`W = 64`, `1T`) | **`100–110 ns`** emit · **`160–221 ns`** repair ingest | **`0.61–0.67 GB/s`** `67 B` emit · `1`–`3` packet bursts in **`29.56 KiB`** workspace |

![Serval Causal Sliding-Window Streaming Multi-ISA Portability & External Competitors](docs/charts/mode2_isa_and_competitors.png)

## Quick Start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel && ctest --test-dir build --output-on-failure
```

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
    if (dec.add_repair({wire.data(), frame->bytes}) < 0) return 1; // Packet 1 dropped in transit
    auto rebuilt = dec.pop(out);
    if (!rebuilt || rebuilt->seq != s1 || rebuilt->bytes != p1.size() ||
        std::memcmp(out.data(), p1.data(), p1.size()) != 0) return 1;

    std::printf("Recovered packet #%llu (%u bytes)\n",
                static_cast<unsigned long long>(rebuilt->seq), rebuilt->bytes);
    return 0;
}
```

## Documentation Map

- **[code_details.md](code_details.md)** — **Visual & numerical walkthrough:** SVG diagrams, worked finite-field hex traces, pseudocode, and crossover guide (verified by `python3 -B scripts/verify_doc_examples.py`).
- **[math.md](math.md)** & **[math_details.md](math_details.md)** — Progressive mathematical tour, 11-row recovery-guarantee matrix, split derivations ([`docs/math/`](docs/math/01-paradigms-and-tower.md)), and **`29` machine-checked Lean 4 theorems** ([`proofs/serval_v2_bounds/`](proofs/serval_v2_bounds/README.md)).
- **[code_math.md](code_math.md)** — C99/C++20 ABI struct byte offsets, wire headers, workspace formulas, and SIMD dispatch tables.
- **[docs/USAGE.md](docs/USAGE.md)** & **[examples/](examples/)** — C99 caller workspaces, priority scopes, mobile ARM64, **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, **[Python](bindings/python/README.md)**, and **[WebAssembly](bindings/wasm/serval.mjs)**.
- **[BENCHMARKS.md](BENCHMARKS.md)**, **[simulations/README.md](simulations/README.md)** & **[Whitepaper](docs/papers/02_streaming_uep_fec.pdf)** ([TDCommons #14146](https://www.tdcommons.org/dpubs_series/14146), [Zenodo](https://doi.org/10.5281/zenodo.25472227)).

## Credits & License

Built on [`catid/cheetah`](https://github.com/catid/cheetah)'s finite-field tower and work by **Artin & Schreier** (`1927`), **Schechter** (`1959`), **Reed & Solomon** (`1960`), **Cantor** (`1989`), **Blömer et al.** (`1995`), **Lin, Chung & Han** (`2014–2026`), **Roca & Teibi** ([RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681)), **Jeff Reid**, and **Christopher A. Taylor (`catid`, `<mrcatid@gmail.com>`)** ([Cheetah](https://github.com/catid/cheetah), [Wirehair](https://github.com/catid/wirehair), [Siamese](https://github.com/catid/siamese), [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar)); bibliography in **[Ch. 5 §7](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)**. *AI tools (Google Gemini, OpenAI) assisted with exploration, proof search, and benchmarking; all theorems are machine-checked in Lean 4 and all code is independently tested.*

BSD-3-Clause — **[License.md](License.md)** & **[PATENTS.md](PATENTS.md)**.
