# <img src="docs/logo.svg" alt="Serval logo" width="64" height="64" align="absmiddle">&nbsp; Serval — Real-Time Packet Recovery for Live Streams

Live video, voice, and multiplayer games cannot wait to fill a block of packets before sending them, and waiting for a resend costs a full round-trip network delay. For example, across a live stream of `1,000` UDP packets per second, **Serval** weaves lightweight recovery packets directly into a moving window of traffic (`16` to `16,384` packets in flight) so receivers rebuild everyday packet drops in microseconds — and thousand-packet outages in milliseconds — with zero block-buffering delay and zero backchannel wait.

---

![Serval streaming FEC animation: priority and standard packets flow through a sliding window with inline rolling repairs recovering burst losses in-flight](docs/charts/serval_stream_demo.gif)

## How It Works

Traditional block codes pause to gather a batch of packets first, while naive sliding-window codes re-combine every recent packet from scratch whenever they build a recovery packet. Serval avoids both bottlenecks with three plain ideas:

- **Update rolling summaries on the sender:** Instead of re-scanning thousands of old packets for every repair, Serval updates compact rolling state in sub-microsecond steps as new packets enter the moving window and old ones age out — or folds wide windows into pre-combined chunks so even a `16,384`-packet window stays fast.
- **Protect key packets first inside the same bandwidth budget:** Losing a video keyframe can freeze the picture, while losing a disposable enhancement frame barely shows. Serval tags variable-length packets (`0` to `16,383` bytes) as `HIGH`, `MID`, or `LOW` priority without padding and solves the important packets first, resuming playback even when heavy loss leaves some low-priority packets unrecovered.
- **Remember earlier work on the receiver:** As recovery packets arrive, the receiver caches the decoding progress it has already made instead of starting over from scratch — finishing everyday drops in nanoseconds to microseconds inside a small active memory footprint, while touching larger backup buffers only during major outages.

For the underlying equations, proofs, wire layouts, and 27 machine-checked Lean 4 theorems, see the short overview in **[math.md](math.md)**, the chapter index in **[math_details.md](math_details.md)** (`docs/math/`), **[code_math.md](code_math.md)**, and **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/)**.

---

## Where It's Useful

Every measurement below is verified in **[BENCHMARKS.md](BENCHMARKS.md)** and **[simulations/README.md](simulations/README.md)** (CPU benchmarks run on one pinned AMD Threadripper 9980X core unless noted; hardware-independent video channel simulations run on a Threadripper PRO 9985WX, and UDP tests use real Linux loopback sockets on an idle host):
- **Throughput (`GB/s`):** Gigabytes of live payload protected or rebuilt per second (billions of bytes per second).
- **Latency (`ns` / `us` / `ms`, `p50` & `p99`):** Time to emit a recovery packet or heal a dropout — `p50` is the median time, and `p99` is the time that `99%` of measurements meet or beat.
- **Memory (`KiB` / `MiB`) & Wire Budget:** Per-stream memory in binary kilobytes (`KiB`) or megabytes (`MiB`), and total bandwidth cap (such as `1.25x`, meaning `25%` extra budget for recovery and feedback).

### 1. Live Video Calls, WebRTC & Cloud Gaming
Losing a keyframe can freeze the picture across a round-trip network delay until a replacement arrives. Serval's **`STREAM_UEP`** protects important video packets first within the same `1.25x` bandwidth budget. In our `1080p60` simulation, playback suffered **`8.55` seconds of frozen video per minute**, beating time-paced expanding-window Reed–Solomon (`9.34`) and equal protection (`13.52`).

### 2. High-Density Video Relays & Media Routers
Selective Forwarding Units and media routers forward many live rooms on one server, so per-stream CPU and memory limit capacity. Serval keeps everyday decoding inside a compact active memory footprint with no allocations while streaming. Across `64` cores on `4,096`-packet streams (`1,408`-byte packets), Serval encodes **`3.74x` faster** and decodes **`2.07x` faster** than [`catid/siamese`](https://github.com/catid/siamese).

### 3. Voice Calls (VoIP), Multiplayer Games & Robotics
Voice calls, multiplayer games, and control loops send tiny `64` to `128`-byte packets under deadlines as short as `20 ms`. Serval shrinks source headers to `2` to `9` bytes and heals drops immediately. Over real Linux UDP sockets, compact `short` framing beats both [`catid/siamese`](https://github.com/catid/siamese) and [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) on total wire bytes and `p50`/`p99` repair emission latency.

### 4. Drones, Satellites & One-Way Data Diodes
Moving antennas and one-way links hit beam handovers that erase long bursts of packets with no return channel. Serval heals `32`-packet dropouts (`1,408`-byte packets, `128`-packet window) in **`31 us` `p50`** — **`1.78x` faster** than [`catid/siamese`](https://github.com/catid/siamese) and **`88x` faster** than [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec) — and recovers `1,024`-packet blackouts in **`2.81 ms`**, past `Siamese`'s `255`-packet burst limit.

### 5. Segment Tail Flushes & Heterogeneous Multicast
Multicasting extra recovery packets across a frozen window requires every arriving subset to work independently across diverse receivers. Unlike conventional byte-field Reed–Solomon blocks capped at `255` total encoding symbols (data plus repair), **`StreamEncoder::emit_repair_batch`** spans up to `16,384` packets — generating stationary `1,024`-packet-window repairs at **`1.19 GB/s`** versus **`0.57 GB/s`** for [`catid/siamese`](https://github.com/catid/siamese).

---

## Serval vs. External Streaming Codecs

![Serval Sliding-Window Streaming Across 6 CPU ISAs and vs External Competitors](docs/charts/mode2_isa_and_competitors.png)

Across moving windows from `128` to `16,384` packets (`1,408`-byte packets, `25%` repair overhead, `15%` packet loss on one pinned Threadripper 9980X core), Serval scales smoothly across six x86-64 SIMD instruction sets (`27.62x` faster encode than direct full-window SIMD Cauchy math at `16,384` packets) and continues past `CauchyCaterpillar`'s `192`-packet window limit and `Siamese`'s `16,000`-packet window / `255`-packet burst ceilings. See **[BENCHMARKS.md](BENCHMARKS.md)** for full `v1` and `v2` tables, priority-video and relay charts, `64`-core scaling, and candid guidance on small-window or non-GFNI workloads where `Siamese`, `CauchyCaterpillar`, or time-paced expanding-window Reed–Solomon leads.

---

## Why Developers Pick It

- **Permissive BSD-3-Clause license:** Clean open-source license ([License.md](License.md)) with zero external runtime dependencies.
- **Fast out of the box on x86-64 & ARM64:** Automatic runtime CPU detection on Intel and AMD hosts, Apple Silicon, and Linux ARM64 servers — producing identical wire packets everywhere.
- **No allocations while streaming:** Once caller-owned `Workspace` buffers are set up, steady-state encoding and decoding perform zero heap allocations, with compact `2` to `9`-byte source headers (`5` to `14`-byte repair headers) and unpadded `0` to `16,383`-byte tiered media packets.
- **Continuous streams and frozen-window bursts in one library:** Rolling sub-microsecond `v2` profiles (`380` to `1,172 ns` `R4` repair emit across `128` to `4,096`-packet windows, `2.71x` to `11.19x` faster than `Siamese`) alongside causal `v1` sliding-window streaming for frozen-window multicast and `16,384`-packet blackouts.
- **First-party language bindings:** Native C++20 (`<serval.hpp>`) and C99 (`<serval/serval_c.h>`) APIs plus self-contained **[Rust](bindings/rust/README.md)**, **[Go](bindings/go/README.md)**, and **[Python](bindings/python/README.md)** packages.

---

## Quick Start

Build and run the test suite (requires CMake 3.22+, a C++20 compiler, and a C compiler):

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

> **Continuous Streams (`v2`) vs. Frozen-Window Bursts (`v1`):** Use rolling **`v2`** (`serval_stream_v2_*` / `serval::v2`: `STREAM_UEP` for tiered variable-length video, `STREAM_R4` for fixed-size low-latency streams, `STREAM_T32` for `0` to `64`-byte packets) when live traffic advances continuously with up to `64` packets of reordering (default reorder capacity is `64` for `STREAM_R4`, `32` for `STREAM_UEP`, and `16` for `STREAM_T32`). For multi-packet repair bursts on a *frozen* window endpoint (segment tail flushes, wider reordering, or heterogeneous multicast), use **`v1` causal sliding-window streaming** (`StreamEncoder::emit_repair_batch` in C++, `serval_stream_encoder_emit_repair_batch_contiguous` in C99) so every repair subset stays independent.

### Bindings & Documentation

- **Bindings:** **[Rust](bindings/rust/README.md)** (`cd bindings/rust && cargo test --release`) · **[Go](bindings/go/README.md)** (`cd bindings/go && go generate ./... && go test -race ./...`) · **[Python](bindings/python/README.md)** (`cd bindings/python && python3 setup.py build_ext --inplace && python3 -B -m pytest -v`) · CMake `serval::serval`.
- **Guides & Proofs:** **[BENCHMARKS.md](BENCHMARKS.md)** · **[docs/USAGE.md](docs/USAGE.md)** · **[examples/](examples/)** · **[simulations/README.md](simulations/README.md)** · **[math.md](math.md)** (short math overview) · **[math_details.md](math_details.md)** · **[Full Bibliography (Ch 8 §7)](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)** · **[code_math.md](code_math.md)** · **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/)**.

---

## Credits

Serval builds on the finite-field tower transforms of [`catid/cheetah`](https://github.com/catid/cheetah) and foundational work in coding theory:
- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, et al.** (`2014–2026`) — Novel polynomial basis LCH-FFT and fast binary-field transforms.
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), **Bostan, Lecerf & Schost** (`2003`), **Didier** (`2009`), and **Gao & Mateer** (`2010`) — Artin–Schreier towers, additive FFTs, and subproduct-tree algorithms.
- **Reed & Solomon** (`1960`) and **Roca & Teibi** ([RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681) Sliding-Window FEC / `irtf-nwcrg/swif-codec`, `2020`).
- **Jeff Reid (`jeffareid@jeffareid.net`)** — Correspondence on self-reciprocal Reed–Solomon generator polynomials and paired-vector SIMD recurrence scheduling (`SR4`/`SR6` in `STREAM_UEP`).
- **Christopher A. Taylor (`catid`)** — [Cheetah](https://github.com/catid/cheetah), [Siamese](https://github.com/catid/siamese), and [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar).

Full bibliographic citations live in **[Ch 8 §7](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)** (indexed via **[math_details.md](math_details.md)**), alongside the short math overview in **[math.md](math.md)**.

## License

BSD-3-Clause — see **[License.md](License.md)**.
