# <img src="docs/logo.svg" alt="Serval logo" width="64" height="64" align="absmiddle">&nbsp; Serval — Real-Time Packet Recovery for Live Streams

Imagine sending `1,000` live video, voice, or game packets per second over lossy UDP: waiting to fill a block delays every frame, and waiting for a retransmission costs a full network round-trip. **Serval** weaves lightweight recovery packets directly into a moving window of live traffic (`16` to `16,384` packets in flight) so receivers rebuild dropped packets and sudden blackouts on the fly in microseconds — with zero block-buffering delay and zero backchannel wait.

---

## How It Works

Block codes buffer `K` packets before computing parity, while naive sliding-window codes re-multiply all `W` recent packets from scratch (`O(W)` work) every time they send a repair. Serval removes both bottlenecks with three simple tricks:

- **Update rolling summaries as packets slide by:** Instead of re-scanning thousands of old packets for every repair, Serval updates compact rolling state in sub-microsecond steps as new packets enter the window and old ones age out — or folds wide windows into pre-combined chunks so even a `16,384`-packet window runs dozens of times faster than direct `O(W)` matrix math.
- **Solve VIP packets first inside the same bandwidth budget:** Losing a video keyframe freezes playback for a second, while losing a leaf frame barely shows. Serval tags variable-length packets (`0..16,383 B`) as `HIGH`, `MID`, or `LOW` priority with zero padding and solves the high-priority subset first, recovering keyframes early even when heavy loss leaves leaf packets underdetermined.
- **Heal everyday drops in cache and big blackouts on demand:** Single-packet and short-burst drops resolve in nanoseconds to microseconds inside compact cache-resident workspaces, while thousand-packet blackouts touch cold backup pages only when an actual outage hits.

For exact equations, theorem proofs, wire formats, and the 27 machine-checked Lean 4 theorems, see **[math.md](math.md)** (~5-minute overview), **[math_details.md](math_details.md)** (`docs/math/`), **[code_math.md](code_math.md)**, and **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/)**.

---

## Where It's Useful

Every comparison below is verified in **[BENCHMARKS.md](BENCHMARKS.md)** and **[simulations/README.md](simulations/README.md)** (`1` pinned AMD Threadripper 9980X core unless noted):
- **Speed (`GB/s`):** How fast a CPU (`10^9 B/s`) protects or rebuilds live payload bytes.
- **Latency (`ns` / `us`, `p50` & `p99`):** Sender time to emit one repair or receiver time to heal a burst (`p50` typical, `p99` worst 1-in-100 spike).
- **Window (`W`) & Burst (`E`):** Active live packets in the rolling window (`W`), and consecutive lost packets healed in one dropout (`E`).
- **Overhead / Wire Cap:** Extra repair bandwidth spent (`10%`, `25%`, or a strict `1.25x` total wire budget).

### 1. Live Video Calls, WebRTC & Cloud Gaming
Dropping a `1080p60` reference frame stalls playback until a resend arrives. Compared to equal-protection sliding-window FEC ([`catid/siamese`](https://github.com/catid/siamese), WebRTC FlexFEC / RFC 8627-style uniform parity) and Expanding-Window Reed–Solomon (`EW-RS`), priority-tiered **`STREAM_UEP`** cuts interactive freeze time by **`28%–37%`** vs. equal-protection `R4` under a strict `1.25x` wire cap (**`13.52 -> 8.55 s/min`** at `100 ms` playout / `60 ms` RTT, beating `Time-Paced EW-RS` at `9.34 s/min`), while rolling `v2` `R4` emits `1,408 B` repairs in **`380–1,152 ns` `p50`** across `W = 128..4,096` (**`2.71x–11.19x` faster** than `AVX2` `Siamese`, and **`2.41x` faster** on matched `AVX2` at `W = 1,024`).

### 2. High-Density Video Relays (SFUs) & Media Routers
Media servers forward hundreds of rooms per box, so per-stream memory and CPU cost set room density. Compared to multi-stream [`catid/siamese`](https://github.com/catid/siamese), each `W = 128` tiered `STREAM_UEP` stream uses just **`158–166 KiB` encoder / `383–401 KiB` decoder** RAM (`0` hot-path allocations), scaling `SR4` encoding to **`12.38 GB/s` (`1` core) / `189.08 GB/s` (`16` cores)** and decode-to-re-encode SFU relaying to **`30.32 GB/s`** (`16` cores), while `64`-core `v1` streaming beats `Siamese` at `W = 4,096` (`1,408 B`) by **`3.74x–4.97x` encode** and **`2.07x–3.35x` decode**.

### 3. Voice Calls (VoIP), Multiplayer Games & Robotics
High-rate Opus audio, `128 Hz` FPS ticks, and control loops send tiny `32–128 B` packets under tight `20 ms` deadlines. Compared to [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) (`W <= 192` cap) and [`catid/siamese`](https://github.com/catid/siamese), Serval's `T32` profile (`0..64 B`, `W = 64`) emits repairs in **`120 ns` `p50`** and rebuilds `1–3`-packet bursts in **`170–260 ns`** inside **`29.4 KiB` total RAM**, while over real Linux UDP sockets (`64 B` VoIP/FPS, `128 B` game state) stateless `short` framing beats **both** competitors on total UDP wire bytes and repair emit `p50`/`p99`.

### 4. Drones, Satellites & One-Way Data Diodes
Moving antennas hit tunnels or beam handovers that erase hundreds of packets in a row with no return channel. Compared to `Siamese` (`E <= 255` burst limit, `W <= 16,000`), `CauchyCaterpillar` (`W <= 192`), and RFC 8681 [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec), Serval heals `32`-packet bursts (`1,408 B`) in **`31 us` `p50`** at `W = 128` (**`1.75x–1.94x` faster** than `Siamese` across `W = 128..4,096` and **`87x` faster** than scalar `SWiF-Codec`), and survives deep outages far past `E = 255` — healing `256`-packet bursts in **`331 us`**, `1,024`-packet bursts in **`2.81 ms`**, and full `16,384`-packet (`23.1 MB`) blackouts in **`89.58 ms`**.

### 5. Segment Tail Flushes & Heterogeneous Multicast
When multicasting a shared burst of repair packets over a *frozen* window so receivers with different loss rates can each use whichever subset arrives, every repair subset must remain independent. Compared to fixed-block byte-field Reed–Solomon / Cauchy FEC (`<= 255` data packets per block), Serval's **`v1` causal sliding-window engine** (`emit_repair_batch_contiguous`) guarantees full independence across every repair subset up to **`W = 16,384` packets**, streaming `1,408 B` packets at **`8.12 / 7.98 GB/s`** (`W = 128`) and **`5.65 / 6.14 GB/s`** (`W = 1,024`, `3.83 us` `p99` emit).

---

## Serval vs. External Streaming Codecs

![Serval Sliding-Window Streaming Across 6 CPU ISAs and vs External Competitors](docs/charts/mode2_isa_and_competitors.png)

Across sliding windows from `W = 128` to `W = 16,384` (`1,408 B` packets, `25%` repair, `15%` loss on `1` pinned Threadripper 9980X core), Serval scales smoothly across six x86-64 SIMD generations (`27.62x` faster encode than direct `O(W)` SIMD Cauchy at `W = 16,384`) and continues past `CauchyCaterpillar`'s `192`-packet cap and `Siamese`'s `16,000`-packet / `255`-burst ceilings. See **[BENCHMARKS.md](BENCHMARKS.md)** for full `v1` & `v2` tables, UEP video & SFU charts, multi-core scaling, and candid guidance on small-window or non-GFNI points where `Siamese`, `CauchyCaterpillar`, or `Time-Paced EW-RS` leads.

---

## Why Developers Pick It

- **Permissive BSD-3-Clause license:** Clean open-source license ([License.md](License.md)) with zero external runtime dependencies.
- **Fast out of the box on x86-64 & ARM64:** Automatic runtime CPU dispatch on Intel/AMD hosts, Apple Silicon, and Linux ARM64 servers — emitting bit-identical wire packets everywhere.
- **Zero runtime allocations & compact framing:** Runs strictly inside caller-owned `Workspace` buffers (`0` hot-path heap allocations) with `2–9 B` compact VoIP/game headers and unpadded `0..16,383 B` tiered media packets.
- **Continuous streams and frozen-window bursts in one library:** Rolling sub-microsecond `v2` profiles for live media & SFUs alongside causal `v1` sliding-window streaming for frozen-window multicast and `16,384`-packet blackouts.
- **First-party language bindings:** Native C++20 (`<serval.hpp>`) and C99 (`<serval/serval_c.h>`) APIs plus self-contained **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, and **[Python](bindings/python/README.md)** packages.

---

## Quick Start

Build and run the test suite (requires CMake 3.22+ and a C++20 compiler):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
```

Minimal C++20 example (`<serval.hpp>`) sending two live packets with zero buffering delay, dropping packet `1` in transit, and rebuilding it immediately from one rolling repair packet:

```cpp
#include <serval.hpp>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    using namespace serval;
    StreamConfig cfg{};
    cfg.window_size = 1024;
    cfg.packet_bytes = 1200;

    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_sc(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_sc(StreamDecoder::required_scratch_bytes(cfg));

    StreamEncoder enc;
    StreamDecoder dec;
    if (enc.reset(cfg, enc_ws) != Status::Ok || dec.reset(cfg, dec_ws) != Status::Ok) return 1;

    std::vector<uint8_t> p0(cfg.packet_bytes, 0xA5), p1(cfg.packet_bytes, 0x5A);
    std::vector<uint8_t> repair(cfg.packet_bytes), rebuilt(cfg.packet_bytes);
    RepairHeader hdr{};

    if (enc.add_source_packet(0, ConstByteSpan(p0)) != Status::Ok) return 1;
    if (enc.add_source_packet(1, ConstByteSpan(p1)) != Status::Ok) return 1;
    if (enc.emit_repair(repair, hdr, enc_sc) != Status::Ok) return 1;

    if (dec.add_source_packet(0, ConstByteSpan(p0), dec_sc) != Status::Ok) return 1;
    /* Packet 1 is lost on the network — feed the rolling repair packet instead: */
    if (dec.add_repair_packet(hdr, ConstByteSpan(repair), dec_sc) != Status::Ok) return 1;

    uint64_t lost_seq = 0;
    if (!dec.pop_recovered(&lost_seq, rebuilt.data()) || lost_seq != 1 ||
        std::memcmp(rebuilt.data(), p1.data(), p1.size()) != 0) return 1;
    std::printf("Recovered live packet #%llu (%zu bytes)\n",
                static_cast<unsigned long long>(lost_seq), rebuilt.size());
    return 0;
}
```

> **Continuous Streams (`v2`) vs. Frozen-Window Bursts (`v1`):** Use rolling **`v2`** (`serval_stream_v2_*` / `serval::v2`: `STREAM_UEP` for tiered variable-length video, `STREAM_R4` for fixed-size low-latency streams, `STREAM_T32` for `0..64 B` packets) when live traffic advances continuously within the `64`-packet reorder horizon. For multi-packet repair bursts on a *frozen* window endpoint (segment tail flushes, reorder lag `> 64`, or heterogeneous multicast), use **`v1` causal sliding-window streaming** (`StreamEncoder::emit_repair_batch_contiguous`) for full independence across every repair subset.

### Bindings & Documentation

- **Bindings:** **[Rust](bindings/rust/README.md)** (`cd bindings/rust && cargo test --release`) · **[Go](bindings/go/README.md)** (`cd bindings/go && go generate ./... && go test -race ./...`) · **[Python](bindings/python/README.md)** (`cd bindings/python && python3 setup.py build_ext --inplace && python3 -B -m pytest -v`) · CMake `serval::serval`.
- **Guides & Proofs:** **[BENCHMARKS.md](BENCHMARKS.md)** · **[docs/USAGE.md](docs/USAGE.md)** · **[examples/](examples/)** · **[simulations/README.md](simulations/README.md)** · **[math.md](math.md)** · **[math_details.md](math_details.md)** · **[code_math.md](code_math.md)** · **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/)**.

---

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
