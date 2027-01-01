# <img src="docs/logo.svg" alt="" width="64" height="64" align="absmiddle"> Serval

*Part of the [PurrFEC](https://purrfec.com) collection of public-domain coding theory releases.*

**Recover missing packets while the stream is still moving.** Serval is a forward error correction library for live video, voice, games and other datagram streams. Send each original right away. Add repair packets when you have bandwidth, even if the window is only partly full.

Your transport carries the packets. Serval makes the repairs and rebuilds missing originals at the receiver, without waiting for a round trip.

[Quick Start](#quick-start) · [Usage](docs/USAGE.md) · [How the codec works](codec_details.md) · [How SIMD helps](simd_details.md) · [Benchmarks](BENCHMARKS.md)

![Originals and repairs move through a sliding window as the receiver rebuilds missing packets](docs/charts/serval_stream_demo.gif)

## How can one packet repair another?

Send one byte per packet. The receiver sees `0x11`, `0x22`, a gap and `0x44`. Send the XOR of all four bytes as a repair. The receiver cancels the three bytes it knows.

```text
repair byte  = 0x11 ⊕ 0x22 ⊕ 0x33 ⊕ 0x44 = 0x44
missing byte = 0x44 ⊕ 0x11 ⊕ 0x22 ⊕ 0x44 = 0x33
```

Lose **two** packets and that same trick leaves two unknowns. Serval gives packets different weights so that another repair can supply a second independent equation. [Try the two-loss calculation by hand](codec_details.md#1-recover-two-packets-by-hand) or [run it below](#quick-start).

What makes this practical on a long stream? At a window of 1,024 packets, General mode keeps running sums as packets enter and leave. A routine repair reads just **22 packet-sized summaries**. The encoder still keeps the originals so it can make a different kind of repair when you need stronger guarantees.

## Which mode fits my stream?

| Mode | Window and payload limits | Repair size |
| --- | --- | --- |
| [General](codec_details.md#2-general-mode) for tunnels and wide windows | 1–16,384 packets, up to 65,536 B each | 8 B plus a fixed coded body |
| [Tiny](codec_details.md#4-tiny-mode) for voice and games | 1–128 packets, up to 64 B each | Always 67 B |
| [Priority](codec_details.md#5-priority-mode) for video and relays | 16–256 packets, up to 16,383 B each | 20 B plus a body sized to the selected packets |

`SERVAL_MODE_AUTO` picks Tiny when both its window and configured maximum fit. Otherwise it picks General. Choose Priority explicitly to label packets HIGH, MED or LOW. A receiver can recover a keyframe packet while disposable frames are still missing.

<details>
<summary>Will two repairs always recover two losses?</summary>

**For two distinct General Cauchy repairs on the same window, yes**, if the receiver knows all the other packets and has space for the equations. Request `SERVAL_TAIL` from the first repair of such a burst. Each of these repairs reads the active window.

Rolling repairs can be dependent. General sends at most four per endpoint. A new source renews that allowance until the encoder has sent 2³¹ rolling repairs in one epoch. From then on General uses Cauchy until the encoder resets. Windows below 64 use Cauchy from the start.

For a moving window, check which repairs could have seen each loss. A repair made before a packet existed can't help with that packet. [The five-minute math guide](math.md) gives the exact conditions for each mode.

</details>

## Quick Start

From the repository root on Linux or macOS, build with CMake 3.22 or newer and a C++20 compiler. The [C99 example](examples/stream_c_example.c) works out of the box.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/stream_c_example
```

Now lose packets 1 and 2. Save this as `quick.cpp`. Each packet holds one example byte and three zeros. We select General explicitly because AUTO would pick Tiny.

```cpp
#include <serval/serval.hpp>
#include <array>
#include <cstdint>
#include <cstdio>

int main() {
    serval::StreamParams p{};
    p.mode = SERVAL_MODE_GENERAL;
    p.window_packets = 64;
    p.max_packet_bytes = 4;
    p.framing = SERVAL_FIXED_SIZE;

    serval::Encoder enc(p);
    serval::Decoder dec(p);
    if (!enc || !dec) return 1;

    using Packet = std::array<std::uint8_t, 4>;
    const Packet src[] = {{0x11}, {0x22}, {0x33}, {0x44}};
    for (unsigned i = 0; i < 4; ++i) {
        if (enc.add_source(src[i]) != SERVAL_OK) return 1;
        if (i == 1 || i == 2) continue;  // Lost in transit
        if (dec.add_source(i, src[i]) < 0) return 1;
    }

    std::array<std::uint8_t, 12> wire{};  // 8 header bytes + 4 coded bytes
    for (int i = 0; i < 2; ++i) {
        auto frame = enc.try_emit_repair(wire);
        if (!frame || dec.add_repair({wire.data(), frame->bytes}) < 0) return 1;
    }

    Packet out{};
    for (unsigned i = 1; i <= 2; ++i) {
        auto pkt = dec.pop(out);
        if (!pkt || pkt->seq != i || pkt->bytes != out.size() || out != src[i])
            return 1;
        std::printf("Recovered packet %u starting with %02x\n",
                    i, unsigned(out[0]));
    }
}
```

```bash
c++ -std=c++20 -Iinclude quick.cpp build/libserval.a -pthread -o build/quick
./build/quick
```

```text
Recovered packet 1 starting with 22
Recovered packet 2 starting with 33
```

The two default requests produce **rolling repairs** with bodies `7d 00 0a 00` and `85 00 fa 00`. For this zero seed, epoch 0 and losses 1 and 2, [their equations are independent](codec_details.md#the-same-loss-on-the-wire).

For guaranteed recovery of any two losses on this fixed window, request two distinct Cauchy repairs. Define `serval::Request tail{SERVAL_TAIL, 0, 0};` before the loop and use `enc.try_emit_repair(wire, &tail)` in both iterations.

For a live stream, use `serval_plan` to size buffers and [drain recovered packets as you go](docs/USAGE.md#when-should-i-retry). The C API takes caller-owned workspaces. The C++ wrapper can allocate them at construction. The native codec makes no heap allocations while processing packets.

## How fast is it?

Here are four measurements on an AMD Ryzen Threadripper 9980X with AVX-512+GFNI. General uses fixed 1,408-byte packets. Each worker handles one warm stream.

| Workload | Measured result |
| --- | --- |
| General, one repair per four sources, window 1,024 | 7.90 GB/s estimated source rate, 240 ns median repair call |
| General, 5% nominal source loss, window 128 | 10.10 GB/s through the decoder, 0.49 GB/s rebuilt |
| Tiny, window 64 | 110 ns median repair call, 29.56 KiB for both workspaces |
| Priority relay, 16 workers, window 128 | 43.47 GB/s median media rate, 6.58 GB/s rebuilt |

![General encode and decode rates across x86 backends and streaming library comparisons](docs/charts/mode2_isa_and_competitors.png)

The left panels show what changes when one CPU runs different SIMD kernels. The libraries on the right use different repair schedules. [See how the runs compare](BENCHMARKS.md#what-changes-with-the-cpu) or check [how many pictures make their deadline](BENCHMARKS.md#can-the-viewer-keep-watching).

## Where should I start?

- **Build an application** with the [C99 API](include/serval/serval.h), [C++20 wrapper](include/serval/serval.hpp), [Rust](bindings/rust/README.md), [Go](bindings/go/README.md) or [Python](bindings/python/README.md). [Usage](docs/USAGE.md) also covers [SwiftPM](Package.swift) and [WebAssembly](bindings/wasm/serval.mjs) with [TypeScript declarations](bindings/wasm/serval.d.ts).
- **Understand the codec** with [worked packet examples](codec_details.md), the [wire and memory reference](code_math.md) and the [SIMD guide](simd_details.md). Serval has a portable scalar path and eight vector backends across x86, Arm and WebAssembly.
- **Check the guarantees** in the [short math guide](math.md), [five detailed chapters](math_details.md) and [29 Lean theorems](proofs/serval_v2_bounds/README.md).
- **Run an experiment** with the [UDP tools](simulations/README.md) or [video and relay simulations](simulations/uep_eval/README.md). Read the [paper](docs/papers/02_streaming_uep_fec.pdf) on [TDCommons](https://www.tdcommons.org/dpubs_series/14146/) or [Zenodo](https://doi.org/10.5281/zenodo.25472227), plus the [December 2026 addendum](https://doi.org/10.5281/zenodo.25765389) ([TDCommons #14576](https://www.tdcommons.org/dpubs_series/14576)).

## Credits and license

Serval is by [Christopher A. Taylor](https://github.com/catid). It builds on [Siamese](https://github.com/catid/siamese), his earlier streaming FEC codec, and the work cited in [the references](docs/math/05-measurements-and-references.md#54-where-do-the-ideas-come-from). Google Gemini and OpenAI tools assisted with exploration, proof search and benchmarking.

The codec uses [BSD-3-Clause](License.md). The Lean proof project has its own [Apache-2.0 license](proofs/serval_v2_bounds/LICENSE).

[Patent information](PATENTS.md) · [Security policy](SECURITY.md)
