# <img src="docs/logo.svg" alt="" width="64" height="64" align="absmiddle"> Serval

**Recover missing packets without waiting for a round trip.** Serval adds repair packets to a live stream. Send each original immediately and generate repairs even while the window is filling.

![Originals and repairs move through a sliding window as the receiver rebuilds missing packets](docs/charts/serval_stream_demo.gif)

## Why Serval?

- **General** keeps running sums for windows of 64 to 16,384 packets. With 1,024 packets and one repair per four sources, the median repair call took **240 ns** on a Threadripper 9980X with AVX-512+GFNI.
- **Tiny** protects voice and game updates of up to 64 bytes with **67-byte repairs**.
- **Priority** lets you protect video reference frames first. A 16-worker relay rebuilt **6.58 GB/s** of missing media while forwarding a median 43.47 GB/s of media.
- **Control memory.** Provide workspaces once. The native codec processes packets without heap allocations.
- **Use it commercially.** The BSD-3-Clause codec comes with the author’s [royalty-free patent grant](PATENTS.md).

![General encode and decode rates across x86 backends and streaming library comparisons](docs/charts/mode2_isa_and_competitors.png)

At 1,024 packets per window and 1,408 bytes per source, Serval encoded at an estimated **7.90 GB/s** and Siamese at **2.08 GB/s**. The decode runs use different repair schedules.

[Quick start](#quick-start) · [Integration guides](#integrate-and-learn-more) · [PurrFEC](https://purrfec.com)

## Quick start

[Try it in your browser](https://purrfec.com/demo/) or build the native example below. The CPU codec needs no third-party libraries.

From the repository root on Linux or macOS, build with CMake 3.22 or newer, a C99 compiler and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/stream_c_example
```

Send four packets and drop packets 1 and 2. Save this as `quick.cpp`. Each packet holds one example byte and three zeros. We select General explicitly because AUTO would pick Tiny.

<details>
<summary>Show the complete C++20 example</summary>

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

</details>

```bash
c++ -std=c++20 -Iinclude quick.cpp build/libserval.a -pthread -o build/quick
./build/quick
```

```text
Recovered packet 1 starting with 22
Recovered packet 2 starting with 33
```

The two default requests produce **rolling repairs** with bodies `7d 00 0a 00` and `85 00 fa 00`. For this zero seed, epoch 0 and losses 1 and 2, the two equations are independent.

For guaranteed recovery of any two losses on this fixed window, request two distinct Cauchy repairs. Define `serval::Request tail{SERVAL_TAIL, 0, 0};` before the loop and use `enc.try_emit_repair(wire, &tail)` in both iterations.

For a live stream, use `serval_plan` to size buffers and [drain recovered packets as you go](docs/USAGE.md#when-should-i-retry). The C API takes caller-owned workspaces. The C++ wrapper can allocate them at construction. The native codec makes no heap allocations while processing packets.

## Integrate and learn more

| Guide | What it covers |
| --- | --- |
| [Usage](docs/USAGE.md) | C99 and C++20, packet framing, SwiftPM and WebAssembly |
| [Python](bindings/python/README.md) · [Rust](bindings/rust/README.md) · [Go](bindings/go/README.md) | Binding examples and installation |
| [Benchmarks](BENCHMARKS.md) | Throughput, memory and test conditions |
| [SIMD](simd_details.md) | x86-64 SIMD, Arm NEON, optional Linux SVE2 and WebAssembly Relaxed SIMD |
| [Math](math.md) | 29 Lean 4 theorems on recovery and bounds |

## Credits and license

Christopher A. Taylor created Serval. The design builds on his work on Siamese. Google Gemini and OpenAI tools assisted with exploration, proof search and benchmarking.

The codec uses [BSD-3-Clause](License.md). The Lean proof project has its own [Apache-2.0 license](proofs/serval_v2_bounds/LICENSE) · [Security policy](SECURITY.md)
