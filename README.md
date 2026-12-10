# Serval

**Fast erasure coding for lossy networks, in C++20 with no dependencies.** Serval is the rateless and streaming sibling of [`catid/cheetah`](https://github.com/catid/cheetah).

Serval adds redundancy so a receiver can rebuild lost packets without asking for them again. It provides two codecs behind one API (`#include <serval.hpp>`, `namespace serval`):

| | **Mode 1: Block Fountain** | **Mode 2: Streaming Window** |
|---|---|---|
| **Use it for** | Files, objects, multicast, one-way links | Live video and audio, games, QUIC/UDP datagrams |
| **How it works** | Cut data into `K` packets. Send repair packets as needed, up to `max_repair_count(K)` (about 4.29 billion) per block. | Repairs protect the most recent `W` packets and go out as you send. You never wait for a block to fill. |
| **Guarantee** | Any `K` distinct packets rebuild the block exactly: zero extra packets, every time | Lost packets are rebuilt as soon as enough repairs covering them arrive |
| **Limits** | `K` up to 16,777,215 packets; packet IDs up to about 4.29 billion (`2^32`) | Window `W` from 16 to 16,384 packets; 64-bit sequence numbers |
| **Classes** | `FountainEncoder` / `FountainDecoder` | `StreamEncoder` / `StreamDecoder` |

**Why Serval:**

- **Exact, not probabilistic.** RaptorQ and Wirehair sometimes need one or more extra packets. Serval needs none. In 10,000 trials each at `K = 64` and `K = 1,024`, it never once needed more than `K` packets.
- **Fast.** One AVX-512+GFNI core encodes and decodes a 1,024-packet block at 50% loss at 9.6 / 5.4 GB/s. That is 2.7× / 3.5× faster than Wirehair V1 and 3.1× / 6.3× faster than RaptorQ.
- **Long-running links.** Each block has about 4.29 billion distinct repair IDs. With 1,408-byte packets, that is about 13 hours of fresh repairs on a 1 Gbit/s link. The sender does not slow down as IDs grow: at `K = 1,024`, one AVX-512+GFNI core keeps 15.3 GB/s at packet ID 4,000,000,333.
- **Portable.** One binary picks the best backend for the CPU at runtime: AVX-512+GFNI, AVX-512, AVX2+GFNI, AVX2, AVX-128, SSSE3, ARM64 NEON, or portable C++.
  - Tests confirm that every x86 backend produces identical bytes on the wire.
  - The ARM64 NEON backend is so far only cross-compiled: it has not been run or timed on ARM hardware.
- **Easy to deploy.**
  - Codec calls never throw.
  - The library is built without exceptions or RTTI.
  - Codec state and scratch come from buffers that you size up front, so the hot path never allocates.
  - Sender and receiver can use different thread counts and still get identical bytes.
  - C99, Python, Rust and Go bindings are available.

> [!IMPORTANT]
> **Generate repair packets in order (`0, 1, 2, ...`). Both `emit_repair_batch` and sequential `emit_repair` calls are fast. Only isolated random repair IDs, requested one at a time, are slow.**
>
> - **Neighbouring repairs share almost all their math.** The encoder computes up to 256 neighbouring repairs together and keeps them in a cache.
> - **Single calls work too.** If you call `emit_repair(0)`, `emit_repair(1)`, ... one packet at a time, the encoder notices the sequence and fills the next block automatically. With the default settings, sustained sequential single calls reach essentially the same overall throughput as `emit_repair_batch`. One call fills each 256-repair block and the next 255 read from the cache, so the cost is spread across all 256 calls.
>   - For `K` above 128, this holds from the start.
>   - For `K` from 17 to 128, it holds after the first 256 − P repairs, where P is `K` rounded up to a power of two.
> - **When to prefer `emit_repair_batch`:**
>   - You want several threads to share the work.
>   - You want to avoid per-call overhead.
>   - The block is small:
>     - For `K` from 17 to 128, those first 256 − P repairs are faster in a batch (1.6–1.9× in our `K = 64` measurement).
>     - For `K` from 2 to 16, single calls never use the 256-repair block cache. They can still reuse a separate cache for repair IDs above about 2.1 million.
>     - For `K = 1`, every repair is a direct copy of the one source packet.
> - **A lone random ID gets no reuse,** and its cost grows with the block size `K`.
>
> Measured with 1,408-byte packets on one AVX-512+GFNI core. The batch and sequential figures are medians over repeated timed runs. Each run covers 4,096 fresh consecutive repairs early in the block's repair range and excludes the cache refresh that happens once every 65,536 repairs. For the random column, 64 calls on IDs scattered across different blocks were timed together. The figure is the median run time divided by 64.
>
> | Block size | `emit_repair_batch` (256 per call) | Sequential `emit_repair` (1 per call) | Random `emit_repair` (1 per call) |
> |---|---:|---:|---:|
> | `K = 1,024` | 0.098 µs per packet (14.4 GB/s) | 0.103 µs per packet (13.7 GB/s) | 17.8 µs per packet (0.08 GB/s) |
> | `K = 16,384` | 0.227 µs per packet (6.21 GB/s) | 0.223 µs per packet (6.31 GB/s) | 389 µs per packet (0.004 GB/s) |
>
> - If you must resend a specific list of packets (for example, after a NACK), pass the whole list to `emit_repair_set`. It groups the work for you.
> - **Decoding does not have this problem.** Decode speed is set mainly by how many packets were lost and how scattered they are. Large packet IDs cost little: at `K = 1,024` and 50% loss, decoding runs at 5.2 GB/s with IDs near 2,000 and 3.7 GB/s with IDs near 4 billion.

All numbers below come from one AMD Ryzen Threadripper 9980X (64 Zen 5 cores). Every decoding benchmark checked the recovered data byte for byte.

GB/s means 10^9 bytes per second:

- For block and streaming encode and decode, it counts source bytes: every source packet in the timed run times the packet size. Mode 1 encode time includes generating the repairs that the receiver uses.
- For repair-generation rates (the box above, and the senders in Use Case 2), it counts the repair bytes produced.

[BENCHMARKS.md](BENCHMARKS.md) has the full report: all 6 x86 instruction sets, 1–64 cores, 8 other libraries, the methodology and the reproduction commands.

---

## Use Case 1: Reliable File and Object Delivery (Mode 1)

Split a file into `K` packets and send them, followed by as many repair packets as the link needs. Every receiver finishes as soon as it holds any `K` distinct packets. It does not matter which packets were lost or when the receiver joined. There is no back-channel and no retransmission scheduling.

![Mode 1 block fountain vs. Wirehair, RaptorQ and Fecal](docs/charts/mode1_vs_competitors.png)

**Encode / decode speed in GB/s** (`K = 1,024` packets of 1,408 bytes, 1 core):

| Packet loss | **Serval** (AVX-512+GFNI) | Wirehair V1 | Wirehair V2 | RaptorQ | Fecal |
|---|---:|---:|---:|---:|---:|
| 5% | **15.58 / 11.22** | 4.26 / 1.70 | 2.60 / 2.35 | 4.28 / 0.99 | 9.63 / 5.59 |
| 50% | **9.59 / 5.43** | 3.60 / 1.57 | 2.32 / 2.28 | 3.11 / 0.86 | 1.52 / 0.17 |
| 99% (scattered) | 0.57 / 0.57 | **3.15** / 1.55 | 2.08 / **2.23** | 2.45 / 0.81 | 0.75 / 0.05 |
| 50%, 64 cores (64 independent streams) | 62.91 / **69.22** | **100.13** / 34.58 | 65.69 / 30.58 | 49.41 / 16.40 | 34.49 / 3.63 |

**How often do you need more than `K` packets?** (10,000 trials per library at each `K`, 50% loss)

| Library | Failed at exactly `K` (`K = 64`) | Failed at exactly `K` (`K = 1,024`) | Worst case extra packets |
|---|---:|---:|---:|
| **Serval** | **0 (0.00%)** | **0 (0.00%)** | **0** |
| Wirehair V1 | 156 (1.56%) | 194 (1.94%) | 109 |
| Wirehair V2 | 40 (0.40%) | 36 (0.36%) | 1 |
| RaptorQ | 43 (0.43%) | 51 (0.51%) | 1 |

**Advantages:**

- **Exact recovery** from any `K` packets. This matters most for small blocks and hard deadlines, where one extra round trip costs more than the data itself.
- **Big blocks.** Wirehair stops at 64,000 packets per block and RaptorQ at 56,403. Serval handles up to 16,777,215. On one core, a 16 GiB block (`K = 262,144` packets of 64 KiB) encodes at 2.00 GB/s and decodes at 0.93 GB/s.
- **Fast at everyday loss (1%–50%).**
- **The first repair is ready sooner.** The encoder can do most of its work while the file is still being read in (`add_source_packet`). With 1,408-byte packets, this gets the first repair out 2.1–5.6× sooner after the last packet is read in (`K` from 256 to 16,384).

**Limitations:**

- **Very heavy scattered loss (around 99%) is slower than Wirehair.** If most of your traffic sees that pattern and the occasional extra packet is acceptable, use [`catid/wirehair`](https://github.com/catid/wirehair).
- **Wirehair V1 encodes faster across 64 parallel streams** at this block size (100.1 vs. 62.9 GB/s), though Serval decodes 2.0× faster.
- **Repairs can be up to 3 bytes larger than `S`.** If `S` is not a multiple of 4, repairs are rounded up to the next multiple of 4 bytes. This applies to every repair once `K > 128`. Originals are never padded. Choose `S` as a multiple of 4 to avoid it.
- **Standards compliance.** If you need the IETF RFC 6330 wire format, use [`cberner/raptorq`](https://github.com/cberner/raptorq).

---

## Use Case 2: One-Way Optical Links and Data Diodes

Satellite carousels, broadcast and one-way security links (data diodes) share a pattern. The sender streams one block's repairs for a long time, and receivers tune in at random moments. Serval has room for about 4.29 billion distinct repair IDs per block, so it does not have to repeat a packet until all of them are used. At 1 Gbit/s with 1,408-byte packets, that takes about 13 hours. RaptorQ's 24-bit IDs allow 16,777,216 IDs (0 to 16,777,215).

![Optical-diode sender and receiver throughput across all 6 CPU instruction sets](docs/charts/diode_isa_throughput.png)

**The sender does not slow down as packet IDs grow** (`K = 1,024`, 1,408 bytes, 1 core, AVX-512+GFNI, repairs sent in batches of 256):

| Starting packet ID | 1,024 | 1,000,000 | 4,000,000,333 |
|---|---:|---:|---:|
| Sustained sender speed (GB/s) | 14.91 | 15.22 | 15.25 |

Each run sends 256 batches of 256 repairs (252 batches from ID 1,024). The runs from 1,000,000 and 4,000,000,333 each cross one of the cache refreshes that happen every 65,536 repairs, and the time for that refresh is included.

**Speed on every CPU type** (GB/s, `K = 1,024`, 1,408 bytes):

| CPU backend | Sender at ID ≈ 4 billion | Receiver: joined late, 50% loss | Receiver: packets span two cache epochs | 64 cores: sender / late-join receiver |
|---|---:|---:|---:|---:|
| AVX-512 + GFNI | **15.25** | **3.85** | **2.86** | **339.37 / 44.84** |
| AVX-512 | 12.05 | 2.81 | 2.21 | 350.41 / 42.56 |
| AVX2 + GFNI | 9.79 | 2.79 | 2.20 | 338.19 / 43.17 |
| AVX2 | 7.17 | 1.84 | 1.52 | short run omitted / 30.45 |
| AVX-128 | 4.15 | 1.10 | 0.94 | not measured |
| SSSE3 | 3.66 | 0.97 | 0.84 | short run omitted / 20.77 |

The 64-core sender runs for AVX2 and SSSE3 used a shorter test (2,048 repairs). It does not spread the 65,536-repair cache refresh evenly, so those runs are left out.

Smaller blocks run faster. At `K = 128`, one core sends at 24.39 GB/s and 64 cores at 751.25 GB/s. [BENCHMARKS.md §2](BENCHMARKS.md#2-headline-optical-diode-steady-state-symbol_id--216--4b) covers 13 receiver scenarios: late joins, tier boundaries, epoch boundaries, and a non-power-of-two `K = 1,000`.

**Advantages:**

- **No repeated packet IDs** until a block's roughly 4.29 billion repairs are used up. The exact limit is `FountainEncoder::max_repair_count(K)`, which equals `2^32` minus `K` rounded up to a power of two.
- **Late joiners are fine.** A receiver that tunes in mid-stream decodes from any `K` packets, with no extra overhead.

**Limitations:**

- **Large blocks pay for a periodic cache refresh.** The sender's fast path refreshes its cache once every 65,536 repairs. At `K = 16,384`, the median 256-repair batch in a 65,536-repair run is 19.52 GB/s. The one refresh in that run pulls the sustained average down to 4.79 GB/s.
- **Send repairs in order.** See the performance note at the top.

---

## Use Case 3: Low-Latency Streaming (Mode 2)

For live media and real-time datagrams, waiting to fill a block adds delay you cannot afford. Mode 2 has no blocks:

1. Hand each packet to the encoder as you send it.
2. Emit a repair whenever you like. Each repair protects the last `W` packets.
3. The receiver rebuilds lost packets as soon as enough repairs covering them arrive, even in the middle of a burst.

![Mode 2 streaming across CPU types and vs. Siamese, CauchyCaterpillar and SWiF-Codec](docs/charts/mode2_isa_and_competitors.png)

**Encode / decode speed in GB/s, and 99th-percentile repair time** (1,408-byte packets, 10% repairs, 5% random loss, 1 core):

| Window `W` | **Serval** (AVX-512+GFNI) | Siamese | CauchyCaterpillar | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|
| 128 | 7.16 / 5.59 (5.1 µs) | **7.54 / 9.64** (1.7 µs) | 5.25 / 9.36 (2.4 µs) | 0.45 / 0.04 (39.5 µs) |
| 1,024 | 3.76 / 2.97 (15.2 µs) | **4.15 / 5.51** (3.9 µs) | max window 192 | 0.07 / 0.01 (289 µs) |
| 4,096 | **2.79** / 1.85 (19.4 µs) | 1.24 / **1.90** (15.4 µs) | max window 192 | 0.01 / 0.002 (4,324 µs) |
| 16,384 | **1.04 / 0.63** (34.7 µs) | max window 16,000 | max window 192 | 0.0021 / decode skipped (7,760 µs) |

SWiF-Codec is a portable reference implementation without SIMD, and its run time was kept bounded:

- For `W = 128` to 4,096, its runs used shorter traces: 512 to 4,608 source packets, against 2,048 to 8,192 for Serval.
- At `W = 16,384`, only its encoder was timed: 250 source packets and 25 repairs after filling the window, against 32,768 source packets for Serval. Its decoder was skipped because of the estimated run time.

**Decoder time to recover a burst of `E` lost packets in a row** (median, 1 core):

Repairs go out at a 25% rate. After the burst, the sender stops sending new packets and sends `E` repairs that cover it. The clock starts when the first of those repairs arrives.

| Burst | **Serval** | Siamese | CauchyCaterpillar | SWiF-Codec |
|---|---:|---:|---:|---:|
| `E = 32`, `W = 128` | **28 µs** | 54 µs | 82 µs | 2,734 µs |
| `E = 256`, `W = 1,024` | **284 µs** | max burst 255 | max window 192 | 292,139 µs |
| `E = 1,024`, `W = 4,096` | **4.29 ms** | max burst 255 | max window 192 | skipped (too slow) |

Across 64 cores (64 independent streams, `W = 1,024`), Serval encodes at 84.79 GB/s and decodes at 27.36 GB/s.

**Advantages:**

- **Wide windows and long bursts.** Up to 16,384 packets of window, and bursts beyond Siamese's 255-packet limit. CauchyCaterpillar stops at a 192-packet window.
- **Predictable cost.**
  - Adding a packet to the encoder takes about 0.03 µs at the median.
  - Repair time grows slowly with the window. The 99th percentile is 15.2 µs at `W = 1,024` and 34.7 µs at `W = 16,384`, a 16× larger window.

**Limitations:**

- **Small windows are not where Serval shines.** At `W = 1,024` or smaller, Siamese decodes faster and has lower 99th-percentile repair time. At `W = 128`, CauchyCaterpillar also decodes faster. If your window stays small and bursts stay short, use [`catid/siamese`](https://github.com/catid/siamese) or [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar).
- **Occasionally one more repair is needed.** Recovery needs enough distinct repairs covering the lost packets. In a test with overlapping bursts, about 2 in 100,000 trials stalled until one more covering repair arrived (57 of 2,700,000). Details are in [bench/experiments/RESULTS.md](bench/experiments/RESULTS.md) (Exp 1).
- **Repairs may be 1 byte larger.** With the default settings, a packet size `S` that is odd makes repair packets 1 byte longer than `S`. Choose an even `S` to avoid it.

---

## Use Case 4: Rateless vs. Fixed-Rate Codes

If you know the redundancy up front ("always add `R` repair packets"), a fixed-rate Reed–Solomon library can plan for that exact shape. Here is how Serval compares on similar workloads, in GB/s, encode / decode:

| Setup | **Serval** (rateless) | [Cheetah](https://github.com/catid/cheetah) (fixed rate) | [Leopard](https://github.com/catid/leopard) (fixed rate) |
|---|---:|---:|---:|
| `K = 1,024`, heavy loss, 1 core | 9.59 / 5.43 | 9.54 / **9.85** | 7.81 / 6.03 |
| `K = 1,024`, light loss, 1 core | 15.58 / 11.22 | **25.89 / 14.38** | 18.22 / 7.30 |
| `K = 1,024`, heavy loss, 64 independent streams | 62.91 / 69.22 | **283.24 / 264.79** | 209.37 / 135.18 |
| `K = 262,144` × 64 KiB (16 GiB), heavy loss, 1 core | **2.00** / 0.93 | 1.61 / **1.47** | not supported (`K + R` up to 65,536) |

All rows use 1,408-byte packets except the last, which uses 64 KiB packets.

The workloads are similar but not identical:

- **Serval** loses a random 5% (light) or 50% (heavy) of all packets and decodes from the surviving originals plus repairs. At `K = 1,024`, that is 57 or 507 lost originals. In the last row, it is 130,896.
- **The fixed-rate libraries** create `R` parity packets and lose exactly `R` originals. `R` is 102 (light) or 1,024 (heavy) at `K = 1,024`, and 262,144 in the last row.

Read the ratios as throughput on these workloads, not as a pure cost of being rateless.

**Verdict:** On one core under heavy loss, Serval's encoder roughly matches Cheetah's, and its decoder runs at about half Cheetah's speed. Under light loss, Cheetah is 1.3–1.7× faster on one core. Across 64 streams, it is 3.8–4.5× faster. **If your redundancy is fixed and known ahead of time, use [`catid/cheetah`](https://github.com/catid/cheetah) or [`catid/leopard`](https://github.com/catid/leopard).** Choose Serval when you need:

- to decide the repair count as you go, up to `max_repair_count(K)` per block;
- late joiners;
- different redundancy for different receivers;
- streaming.

---

## Use Case 5: Quick Start (C++20, C, Python, Rust, Go)

You need CMake 3.22+ and a C++20 compiler (tested with GCC 13.3 and Clang 20.1.8). The core library has no third-party dependencies. Some of the default tests are written in C, so a default build also needs a C compiler. Add `-DCHEETAH_RATELESS_BUILD_TESTS=OFF` to build with only a C++ compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/fountain_example && ./build/stream_example && ./build/multithreaded_example
```

From your own CMake project, after `cmake --install build`:

```cmake
find_package(serval CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE serval::serval)
```

### Mode 1: Send a block, lose 30%, rebuild it exactly

```cpp
#include <serval.hpp>
#include <cstring>
#include <vector>
using namespace serval;

int main() {
    const uint32_t K = 1000;  // packets per block (1 .. 16,777,215)
    const size_t   S = 1200;  // bytes per packet
    std::vector<uint8_t> file(K * S), out(K * S);
    for (size_t i = 0; i < file.size(); ++i) file[i] = uint8_t(i * 7 + i / S);
    std::vector<const uint8_t*> src(K);
    std::vector<uint8_t*> dst(K);
    for (uint32_t i = 0; i < K; ++i) { src[i] = &file[i * S]; dst[i] = &out[i * S]; }

    // Sender: encode once, then emit repairs 0, 1, 2, ... in one batch (the fast path).
    Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
    Workspace enc_scratch(FountainEncoder::required_emit_scratch_bytes(K, S));
    FountainEncoder enc;
    if (enc.reset(K, S, enc_ws) != Status::Ok || enc.encode_block(src.data()) != Status::Ok) return 1;
    const uint32_t lost = 300;  // originals 0..299 never arrive
    std::vector<std::vector<uint8_t>> repair(lost, std::vector<uint8_t>(FountainEncoder::max_repair_wire_bytes(S)));
    std::vector<uint8_t*> rep(lost);
    for (uint32_t r = 0; r < lost; ++r) rep[r] = repair[r].data();
    if (enc.emit_repair_batch(0, lost, rep.data(), enc_scratch) != Status::Ok) return 1;

    // Receiver: ANY K distinct packets (originals and/or repairs) rebuild the block.
    Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
    FountainDecoder dec;
    if (dec.reset(K, S, dec_ws) != Status::Ok) return 1;
    for (uint32_t i = lost; i < K; ++i)
        if (dec.add_packet(i, src[i], S) != Status::Ok) return 1;
    for (uint32_t r = 0; r < lost; ++r)  // repair r is packet ID K + r; its size is S or S rounded up to 4 bytes
        if (dec.add_packet(FountainEncoder::repair_packet_id(K, r), rep[r],
                           FountainEncoder::repair_wire_bytes_for_index(S, K, r)) != Status::Ok) return 1;
    if (dec.decode(dst.data()) != Status::Ok) return 1;
    return std::memcmp(out.data(), file.data(), file.size()) == 0 ? 0 : 1;
}
```

### Mode 2: Stream packets, lose a burst, recover it on the fly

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

**Good to know:**

- **Memory.** All codec state and working buffers come from `Workspace` objects that you size with the `required_*_bytes` helpers. The hot path never allocates.
- **Errors.**
  - Codec operations that can fail return a `serval::Status`. These include `reset`, `add_*`, `encode_block`, `emit_*`, `decode`, and `RepairHeader`'s span `serialize` / `deserialize` overloads.
  - Accessors return values or const references, and callback setters return `void`. `pop_recovered` returns `bool`.
  - All of these are `noexcept`.
  - The `Workspace` constructor is `noexcept`. If its allocation fails, `capacity()` stays 0 and codec `reset` calls return `Status::WorkspaceTooSmall`.
  - Constructing a `serval::ThreadPool` starts threads, so it can throw the standard thread-creation exceptions.
- **Threads.**
  - Pass a `serval::ThreadPool`'s `parallel_for_fn()` to `encode_block`, `emit_repair_batch` or `decode`, and size the workspaces for that thread count.
  - Sender and receiver thread counts are independent, and the output bytes are identical either way.
  - See [`examples/multithreaded_example.cpp`](examples/multithreaded_example.cpp).
- **Using Serval and Cheetah in one program.** Serval also defines the alias `namespace cheetah`. If you include `<cheetah.hpp>` after Serval's headers, define `SERVAL_NO_CHEETAH_ALIAS` first. In the other order, the alias is skipped automatically.
- **Headers.** Serval leaves packet framing to you. Use your own format, or the header helpers below.

### Packet headers

All helpers are little-endian. The compact formats were added without changing the original 16-byte and 32-byte formats.

| Mode | Helper | Size | Use it when |
|---|---|---|---|
| 1 | `FountainPacketHeader::serialize` | 16 B | You want a fixed layout (block ID, packet ID, `K`, `S`) |
| 1 | `FountainPacketHeader::serialize_compact` | 4–16 B | Each packet should describe itself. With `K = 1,024`, `S = 1,408` and block IDs up to 65,535: 6–9 B for packet IDs below 65,536, and 9–11 B at packet ID 4 billion. Above block ID 65,535, those sizes are 10–11 B and 13 B |
| 1 | `serialize_session_id4`, `serialize_session_blk16_id4`, `serialize_session_blk32_id4` | 4, 6 or 8 B | Both sides already know `K` and `S`. The 4-byte form carries only the packet ID, so the receiver must also know the block ID. The 6- and 8-byte forms add a 16- or 32-bit block ID |
| 2 | `RepairHeader::serialize` | 32 B | You want a fixed layout |
| 2 | `RepairHeader::serialize_compact` | 8–14 B | You want small repair headers that need no shared state, because they carry the absolute window start. Encoder repairs take 8, 10 or 12 B with GF16 parity and 9, 11 or 13 B with GF32, depending on whether `win_start` is below 2^32, below 2^48, or larger. Other valid headers take 13 or 14 B |
| 2 | `StreamCompactFrame` | 5–9 B (source), 8–14 B (repair) | You want one self-delimiting tag for both source and repair packets |
| 2 | `RepairHeader::serialize_relative` | 6 B (GF16), 7 B (GF32) | Your transport authenticates every datagram (see below) |

The compact Mode 2 formats leave out `repair_seq`, which the decoder never reads.

**Relative headers need an authenticated transport.** Use `serialize_relative` only if your transport, such as an AEAD-protected session, authenticates a narrow window-start range for each datagram. That range must be narrower than 262,144 packets, and you pass it to `deserialize_relative`. After a longer outage on an unauthenticated link, a relative header can silently decode against the wrong window. On data diodes and other one-way or unauthenticated links, use `serialize_compact`.

### Memory use

- **Decoder (automatic).** The decoder's heavy-loss path now works on 256-byte column strips, which cuts its worst-case working memory. This required no API or wire change. The new code path's speed has not been re-benchmarked; [BENCHMARKS.md](BENCHMARKS.md) predates it. One-thread examples:
  - 1 GiB block (`K = 16,384` × 64 KiB): 8.05 GiB → 4.11 GiB (−48.9%).
  - `K = 1,024` × 64 KiB: 515 MiB → 266 MiB.
- **Encoder (opt-in).** Pass a `FountainCachePolicy` to `required_workspace_bytes(K, S, policy)`, `reset(K, S, ws, policy)` and `required_emit_scratch_bytes(K, S, threads, policy)`:

| Policy | Persistent encoder workspace, 1 GiB block (`K = 16,384` × 64 KiB) | What it drops |
|---|---:|---|
| `Full` (default) | 3.01 GiB (3.01× the block) | Nothing |
| `NoDfs` | 2.01 GiB (−33.3%) | The 256-repair block cache used by sequential emission |
| `Minimal` | 1.00 GiB (−66.6%) | Also the high-ID epoch cache and the small single-repair cache |

Emission scratch (`required_emit_scratch_bytes`) is separate. It adds about 1.0 GiB at one thread for this block, under every policy. All three policies produce identical repair bytes. `NoDfs` and `Minimal` can make repair generation slower, mostly for long sequential runs and high packet IDs. They are not covered by the benchmarks.

### Tips

- **Choose a packet size `S` that is a multiple of 4.** Repairs then carry no padding. Mode 1 pads repairs at coordinate 256 and above, which is every repair when `K > 128`, to a multiple of 4 bytes. Mode 2 does the same with GF32 parity. With Mode 2's default GF16 parity, an even `S` is enough.
- **Mode 2 repairs repeat if the window stops moving.** With the default GF16 parity, a window whose start and end both stay fixed gets at most 32,768 distinct repairs, and further ones repeat. If you may send more than that, for example more than `2W` repairs on a stalled `W = 16,384` window, set `cfg.parity_field = StreamParityField::GF32`, which allows 8,388,608.
- **Fuzzing.** Four `libFuzzer` targets cover the header parsers, Mode 1, Mode 2 and the C API. Build them with Clang and `-DSERVAL_BUILD_FUZZERS=ON`; see [fuzz/README.md](fuzz/README.md). A pre-release local campaign ran over 146 million executions under ASan, UBSan and LSan and found no crashes. Its logs are not stored in this repository.

### Other languages (optional)

The bindings wrap the C99 interface [`include/serval/serval_c.h`](include/serval/serval_c.h), which has 136 functions. The compact headers and cache policies were added to it without breaking ABI version 1. None of the bindings is needed to build the core library.

| Language | Location | Requirements | Try it |
|---|---|---|---|
| C99 / C11 | [`include/serval/serval_c.h`](include/serval/serval_c.h) | any C compiler | link `serval_c` (static) or `serval_shared` |
| Python | [`examples/python/`](examples/python/) | Python 3.9+, standard library only | `python3 examples/python/fountain_demo.py` |
| Rust | [`examples/rust/`](examples/rust/) | Rust 1.75+, no third-party crates | `cd examples/rust && cargo run --release --example fountain_demo` |
| Go | [`examples/go/`](examples/go/) | Go 1.21+ with cgo | `cd examples/go && go run -tags serval_build ./cmd/fountain_demo` |

Each folder's README explains how to build each binding and find the library.

---

## Documentation

| Document | What is inside |
|---|---|
| [BENCHMARKS.md](BENCHMARKS.md) | The full benchmark report: every CPU type, 1–64 cores, all compared libraries, methodology and reproduction |
| [math.md](math.md) | The mathematics from first principles, with proofs that both codecs work |
| [code_math.md](code_math.md) | Where each theorem lives in the code: wire formats, memory sizing, thresholds |
| [docs/ALGORITHMIC_OPTIMIZATIONS.md](docs/ALGORITHMIC_OPTIMIZATIONS.md) | Profiling notes and the optimization roadmap |
| [bench/experiments/RESULTS.md](bench/experiments/RESULTS.md) | Experiments used to choose internal thresholds |
| [fuzz/README.md](fuzz/README.md) | The `libFuzzer` targets and how to run them |

---

## References and Credits

Serval builds on the finite-field tower and fast transforms of [`catid/cheetah`](https://github.com/catid/cheetah) and on the work of:

- Reed and Solomon (1960)
- Artin and Schreier (1927, Artin–Schreier field extensions)
- Bentley and Saxe (1980)
- Cantor (1989)
- Bostan, Lecerf and Schost (2003)
- Didier (2009)
- Gao and Mateer (2010)
- Luby, Shokrollahi et al. ([RFC 6330](https://datatracker.ietf.org/doc/html/rfc6330), RaptorQ, 2011)
- Lin, Chung and Han (2014), and Lin, Al-Naffouri, Han and Chung (2016)
- Roca and Teibi ([RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681), 2020)
- Chen, Lin, Tang, Han et al. (2026)
- Tang, Han and Chen (2026)

Full citations are in [math.md §7](math.md#7-primary-literature-and-references).

The benchmarks compare against:

- [`catid/cheetah`](https://github.com/catid/cheetah)
- [`catid/leopard`](https://github.com/catid/leopard)
- [`catid/wirehair`](https://github.com/catid/wirehair)
- [`catid/fecal`](https://github.com/catid/fecal)
- [`catid/siamese`](https://github.com/catid/siamese)
- [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar)
- [`cberner/raptorq`](https://github.com/cberner/raptorq)
- [`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec)

Licensed under the **BSD-3-Clause License**. See [License.md](License.md).
