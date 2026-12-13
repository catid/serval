# Serval Usage & Technical Reference

Complete integration guide, C++20 examples, C99 ABI and language bindings, wire framing, memory sizing, practical deployment tips, real-UDP simulation results, and codec-selection tradeoffs for **Serval** (`#include <serval.hpp>`, `namespace serval`). For the overview and headline benchmarks, see [README.md](../README.md); for full multi-ISA and 1–64-core benchmark data, see [BENCHMARKS.md](../BENCHMARKS.md).

## Contents

- [Modes at a Glance](#modes-at-a-glance)
- [Building & CMake Integration](#building--cmake-integration)
- [Mode 1 Example: Block Fountain](#mode-1-example-block-fountain)
- [Mode 2 Example: Sliding-Window Streaming](#mode-2-example-sliding-window-streaming)
- [Mode 1 Repair-Order & Random-ID Guidance](#mode-1-repair-order--random-id-guidance)
- [API Notes: Memory, Errors, Threads & Namespace](#api-notes-memory-errors-threads--namespace)
- [C99 ABI & Language Bindings (Python, Rust, Go)](#c99-abi--language-bindings-python-rust-go)
- [Wire Packet Headers](#wire-packet-headers)
- [Memory Sizing & Footprint](#memory-sizing--footprint)
- [Practical Tips, Security & Fuzzing](#practical-tips-security--fuzzing)
- [Real-Network Simulations (UDP)](#real-network-simulations-udp)
- [When to Consider Alternatives](#when-to-consider-alternatives)
- [Related Documentation](#related-documentation)

---

## Modes at a Glance

Serval provides two erasure codecs behind one zero-dependency C++20 header (`#include <serval.hpp>`, `namespace serval`):

| | **Mode 1: Block Fountain** | **Mode 2: Streaming Window** |
|---|---|---|
| **Use it for** | Files, objects, multicast, one-way links (data diodes) | Live video and audio, games, QUIC/UDP datagrams |
| **How it works** | Cut data into `K` packets. Send repair packets as needed, up to `max_repair_count(K)` (about 4.29 billion) per block. | Repairs protect the most recent `W` packets and go out as you send. You never wait for a block to fill. |
| **Guarantee** | Any `K` distinct packets rebuild the block exactly: zero extra packets, every time | Lost packets are rebuilt as soon as enough linearly independent repairs covering them arrive |
| **Limits** | `K` up to 16,777,215 packets; packet IDs up to about 4.29 billion (`2^32`) | Window `W` from 16 to 16,384 packets; 64-bit sequence numbers |
| **Classes** | `FountainEncoder` / `FountainDecoder` | `StreamEncoder` / `StreamDecoder` |

One binary picks the best backend for the host CPU at runtime: AVX-512+GFNI, AVX-512, AVX2+GFNI, AVX2, AVX-128, SSSE3, ARM64 NEON, or portable C++ `scalar`. Tests confirm that every x86 SIMD backend and the portable `scalar` backend produce bit-identical bytes on the wire across arbitrary sender and receiver thread counts. (The ARM64 NEON backend is currently cross-compiled only and has not yet been timed on ARM hardware.)

---

## Building & CMake Integration

You need CMake 3.22+ and a C++20 compiler (tested with GCC 13.3 and Clang 20.1.8). The core library has no third-party dependencies. Some of the default tests are written in C, so a default build also needs a C compiler. Pass `-DCHEETAH_RATELESS_BUILD_TESTS=OFF` to build with only a C++ compiler.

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

`pkg-config` manifests (`serval.pc` and `serval_c.pc`) are installed alongside the CMake package config.

---

## Mode 1 Example: Block Fountain

Send a block of `K = 1,000` packets, lose 30%, and rebuild it bit-for-bit from any `K` distinct packets (see also [`examples/fountain_example.cpp`](../examples/fountain_example.cpp)):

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

### Online Setup, Integrity Checks & Multi-Stripe Plans

- **Streaming source ingestion (`add_source_packet` + `finalize_source`):** Overlaps transform work while the file arrives, getting the first repair out 2.2–6.4× sooner after the last source packet at `1,408 B` (`K = 256..16,384`).
- **Smooth long-horizon pacing (`FountainConfig::incremental_epoch_rebase = true`):** Spreads each 65,536-repair cache refresh across batches, cutting worst-batch epoch-crossing stalls by 33×–166× (`K = 16,384, 1,408 B`: 5.54 ms → 167 µs at a −27.1% sustained throughput tradeoff, 6.16 → 4.49 GB/s; `K = 262,144, 64 KiB`: 4.72 s → 28.5 ms while raising sustained throughput from 0.80 to 0.88 GB/s). With the default single-shot refresh, a 65,536-repair epoch at `K = 16,384` (`1,408 B`) averages 5.86 GB/s overall with a 5.0 µs median batch and a 5.29 ms spike on the refresh batch.
- **Optional corruption check (`FountainDecoder::verify_extra_packet`):** Checks a `(K + 1)`-th packet against the decoded block in 5.5–132 µs (`K = 64..4,096`), rejecting 100% of single-bit flips.
- **Shared multi-stripe decode plans (`FountainDecodePlan`):** Shares scalar loss geometry across identical-loss stripes, cutting per-stripe scratch 4.1×–5.8× (`K = 256..4,096`) while allowing lock-free concurrent stripe decoding.

---

## Mode 2 Example: Sliding-Window Streaming

Stream packets continuously, lose a contiguous burst, and recover lost packets on the fly without waiting for a block boundary (see also [`examples/stream_example.cpp`](../examples/stream_example.cpp)):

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

---

## Mode 1 Repair-Order & Random-ID Guidance

> [!IMPORTANT]
> **Generate Mode 1 repair packets in order (`0, 1, 2, ...`). Both `emit_repair_batch` and sequential `emit_repair` calls are fast. Isolated random repair IDs, requested one at a time, are slow unless indexed.**

- **Neighbouring repairs share almost all their math.** The encoder computes up to 256 neighbouring repairs together and keeps them in a cache.
- **Sequential single calls match batch speed.** If you call `emit_repair(0)`, `emit_repair(1)`, ... one packet at a time, the encoder detects the sequence and fills the next block automatically. With the default settings, sustained sequential single calls match `emit_repair_batch` across every Tier 2 and Tier 3 block size and horizon (including 64 KiB at `K = 16,384` and ID 1 billion: 7.78 GB/s single vs. 7.83 GB/s batch; Tier 2: 9.09 vs. 8.77 GB/s). One call fills each block of up to 256 repairs (256, or `K` rounded up to a power of two if smaller), and the rest of the block is served from cache:
  - For `K` above 128, this holds from the start.
  - For `K` from 17 to 128, it holds after the first `256 − P` repairs, where `P` is `K` rounded up to a power of two.
- **When to prefer `emit_repair_batch`:**
  - You want several threads to share the work.
  - You want to avoid per-call overhead.
  - The block is small:
    - For `K` from 17 to 128, the first `256 − P` repairs are faster in a batch (about 1.9× at `K = 64`: 25.4 vs. 13.1 GB/s).
    - For `K` from 2 to 16, single calls do not use the 256-repair block cache (they can still reuse a separate cache for repair IDs above about 2.1 million).
    - For `K = 1`, every repair is a direct copy of the one source packet.
- **A lone random ID gets no reuse,** and its cost grows with `K`.

Measured with 1,408-byte packets on one AVX-512+GFNI core (medians over repeated timed runs covering 4,096 fresh consecutive repairs early in the block's repair range, excluding the once-per-65,536-repair epoch refresh; for the random column, 64 calls on IDs scattered across different blocks were timed together and divided by 64):

| Block size | `emit_repair_batch` (256 per call) | Sequential `emit_repair` (1 per call) | Random `emit_repair` (1 per call) |
|---|---:|---:|---:|
| `K = 1,024` | 0.102 µs per packet (13.8 GB/s) | 0.105 µs per packet (13.5 GB/s) | 17.5 µs per packet (0.08 GB/s) |
| `K = 16,384` | 0.125 µs per packet (11.3 GB/s) | 0.119 µs per packet (11.8 GB/s) | 386 µs per packet (0.004 GB/s) |

- **If you must serve isolated random IDs,** three opt-in paths help:
  - **`FountainRandomRepairIndex`** (`Balanced`, `Fast`, or `Compact` mode) precomputes an immutable index over a finalized encoder and cuts single-core isolated random-ID latency by **5.2×–46.8× cold** (**4.4×–49.8× warm**) across `K = 4,096..65,536` (`Fast` mode, 1,408 B: 49.0 / 112.2 / 259.5 µs cold and 35.7 / 80.2 / 222.2 µs warm, breaking even after 8–31 whole queries on 1 core or 4–15 whole queries on 8-core init).
  - A `const` `emit_repair` overload that any number of threads can call concurrently on one finalized encoder with caller-owned scratch (`required_const_emit_scratch_bytes`), plus `ParallelForFn` overloads that split a single repair across threads.
  - For arbitrary NACK lists, pass the whole list to `emit_repair_set` so the encoder groups shared work automatically.
- **Decoding does not have this problem.** Decode speed depends mainly on how many packets were lost and how scattered they are. Large packet IDs cost little: on the dense horizon sweep at `K = 1,024` and 50% loss, decoding runs at 5.2 GB/s with IDs near 2,000 and 4.7 GB/s with IDs near 4 billion.

---

## API Notes: Memory, Errors, Threads & Namespace

- **Memory:** All codec state and working buffers come from `Workspace` objects sized with the `required_*_bytes` helpers. The hot path never allocates.
- **Errors & `noexcept`:**
  - The library is built without exceptions or RTTI.
  - Codec operations that can fail return a `serval::Status` (`reset`, `add_*`, `encode_block`, `emit_*`, `decode`, and `RepairHeader`'s span `serialize` / `deserialize` overloads).
  - Accessors return values or const references, and callback setters return `void`. `pop_recovered`, `FountainPacketHeader::make`, and `FountainPacketHeader`'s span `deserialize` return `bool`.
  - All of these are `noexcept`.
  - The `Workspace` constructor is `noexcept`. If its allocation fails, `capacity()` stays `0` and codec `reset` calls return `Status::WorkspaceTooSmall`.
  - Constructing a `serval::ThreadPool` starts OS threads, so it can throw the standard thread-creation exceptions.
- **Threads:**
  - Pass a `serval::ThreadPool`'s `parallel_for_fn()` to `encode_block`, `emit_repair_batch`, or `decode`, and size the workspaces for that thread count.
  - Single `emit_repair` calls also provide opt-in overloads taking a `ParallelForFn`, plus `const` overloads that several threads may invoke concurrently on one finalized encoder.
  - Sender and receiver thread counts are completely independent, and the wire bytes are identical either way.
  - See [`examples/multithreaded_example.cpp`](../examples/multithreaded_example.cpp).
- **Using Serval and Cheetah in one program:** Serval also defines the alias `namespace cheetah`. If you include `<cheetah.hpp>` after Serval's headers, define `SERVAL_NO_CHEETAH_ALIAS` first. In the opposite include order, the alias is skipped automatically.

---

## C99 ABI & Language Bindings (Python, Rust, Go)

The language bindings wrap the C99/C11 interface [`include/serval/serval_c.h`](../include/serval/serval_c.h), which exports **200** additive ABI v1 functions (`SERVAL_C_ABI_VERSION == 1`). Thread pools, `const` repair emission, cache policies, compact/short/relative headers, `incremental_epoch_rebase`, `FountainRandomRepairIndex`, `verify_extra_packet`, `FountainDecodePlan`, and `verify_wire_consistency` are all exposed without breaking ABI v1. None of the bindings is required to build the core C++ library.

| Language | Location | Requirements | Try it |
|---|---|---|---|
| C99 / C11 | [`include/serval/serval_c.h`](../include/serval/serval_c.h) | any C compiler | link `serval_c` (static) or `serval_shared` |
| Python | [`examples/python/`](../examples/python/) | Python 3.9+, standard library only | `python3 examples/python/fountain_demo.py` |
| Rust | [`examples/rust/`](../examples/rust/) | Rust 1.75+, no third-party crates | `cd examples/rust && SERVAL_LIB_DIR=../../build cargo run --release --example fountain_demo` |
| Go | [`examples/go/`](../examples/go/) | Go 1.21+ with cgo | `cd examples/go && go run -tags serval_build ./cmd/fountain_demo` |

Each folder's README explains how to build and run that binding.

---

## Wire Packet Headers

Serval leaves packet framing up to your application. You can use your own wire format or any of the built-in helpers below. All helpers are little-endian except `StreamRelativeFrame`, which packs big-endian bit fields so its first byte alone gives the frame length. The compact formats are additive alongside the original 16-byte and 32-byte fixed headers.

| Mode | Helper | Size | Use it when |
|---|---|---|---|
| 1 | `FountainPacketHeader::serialize` | 16 B | You want a fixed layout (block ID, packet ID, `K`, `S`) |
| 1 | `FountainPacketHeader::serialize_compact` | 4–16 B | Each packet should describe itself. With `K = 1,024`, `S = 1,408` and block IDs up to 65,535: 6–9 B for packet IDs below 65,536, and 9–11 B at packet ID 4 billion. Above block ID 65,535, those sizes are 10–11 B and 13 B |
| 1 | `serialize_session_id4`, `serialize_session_blk16_id4`, `serialize_session_blk32_id4` | 4, 6 or 8 B | Both sides already know `K` and `S`. The 4-byte form carries only the packet ID (the receiver must know the block ID); the 6- and 8-byte forms add a 16- or 32-bit block ID |
| 2 | `RepairHeader::serialize` | 32 B | You want a fixed layout |
| 2 | `RepairHeader::serialize_compact` | 8–14 B | You want small repair headers that need no shared state, because they carry the absolute window start. Encoder repairs take 8, 10 or 12 B with GF16 parity and 9, 11 or 13 B with GF32, depending on whether `win_start` is below `2^32`, below `2^48`, or larger. Other valid headers take 13 or 14 B |
| 2 | `StreamCompactFrame` | 5–9 B (source), 8–14 B (repair) | You want one self-delimiting tag for both source and repair packets |
| 2 | `StreamShortFrame` | 2–9 B (source), 6–8 B (short repair), 8–14 B (other repairs) | Your packets are small (VoIP, game state) and the link may be unauthenticated. Needs no shared state. The short repair form requires GF16 parity, an active repair window span of at most 256 packets, and `win_start < 2^32`; other repairs fall back to the 8–14 B compact form |
| 2 | `RepairHeader::serialize_relative` | 6 B (GF16), 7 B (GF32) | Your transport authenticates every datagram (see below) |
| 2 | `StreamRelativeFrame` | 2 B (source), 5–7 B (repair) | Your transport authenticates every datagram and you want one tag for both packet kinds (see below) |

The compact Mode 2 formats omit `repair_seq`, which the decoder never reads.

**Relative headers require an authenticated transport.** Relative formats store only the low bits of the window position, so the receiver must already know roughly where the stream is. Use them only when your transport (such as SRTP, DTLS 1.3, or an AEAD-protected QUIC session) authenticates a narrow sequence range for each datagram:

- `RepairHeader::serialize_relative`: the authenticated sequence range must be narrower than 262,144 packets (passed to `deserialize_relative`).
- `StreamRelativeFrame`: the authenticated sequence range must be narrower than 32,768 packets.

After a longer outage on an unauthenticated link, a relative header can silently decode against the wrong window. On data diodes and other one-way or unauthenticated links, use `serialize_compact`, `StreamCompactFrame`, or `StreamShortFrame`.

---

## Memory Sizing & Footprint

- **Mode 2 decoder virtual reservation vs. resident RSS:** Virtual workspaces (`StreamDecoder::required_workspace_bytes` + scratch) reserve full-window blackout headroom — for 1,200-byte `GF16` packets, 1.7 MiB at `W = 128`, 11.65 MiB at `W = 1,024`, and 29.05 MiB at `W = 4,096`. Hot/cold workspace splitting leaves the blackout tail untouched and demand-paged during normal streaming, keeping steady-state resident RSS to **2.79 MiB** (`4.17×` virtual-to-resident ratio) at `W = 1,024` (`2.82 MiB` resident vs. `17.10 MiB` virtual = `6.07×` virtual-to-resident ratio with `GF32`) and **10.63 MiB** (`2.73×` ratio) at `W = 4,096`.
- **Mode 1 decoder:** Size stateful decoders with `FountainDecoder::required_workspace_bytes(K, S, cfg, threads)`. On one thread, a 1 GiB block (`K = 16,384 × 64 KiB`) needs 1.11 GiB. With 1,408-byte packets, stateful `FountainDecoder::reset` needs about 6× the block on representative power-of-two blocks (8.8 MiB at `K = 1,024`; measured shortened blocks reach 9.57× / 420.99 MiB at `K = 32,769`, [BENCHMARKS.md §7.4](../BENCHMARKS.md)), whereas one-shot `decode_block` / `decode_block_stateless` with disjoint scratch (`required_disjoint_decode_block_workspace_bytes`) needs 7.3 MiB at `K = 1,024`. For striped blocks sharing one loss pattern, `FountainDecodePlan` cuts per-stripe scratch by 4.1×–5.8× (`K = 256..4,096`).
- **Mode 1 encoder cache policies (opt-in):** Pass a `FountainCachePolicy` to `required_workspace_bytes(K, S, policy)`, `reset(K, S, ws, policy)`, and `required_emit_scratch_bytes(K, S, threads, policy)`:

| Policy | Encoder workspace, 1 GiB block (`K = 16,384 × 64 KiB`) | Emission scratch, 1 thread | What it drops |
|---|---:|---:|---|
| `Full` (default) | 3.01 GiB (3.01× the block) | 1.00 GiB | Nothing |
| `NoDfs` | 2.01 GiB (−33%) | 1.00 GiB | The persistent 256-repair block cache (borrows `epoch_dual_` on epoch 0 for `512 <= T <= 32,768` so early sequential emission stays full speed) |
| `Minimal` | 1.00 GiB (−67%) | 16 MiB | Also the high-ID epoch cache and the small single-repair cache |

- All three policies produce bit-identical repair bytes.
- With 1,408-byte packets at power-of-two `K = 1,024..65,536`, `NoDfs` saves about 32% of persistent encoder workspace (`K = 4,096`: 17.0 → 11.5 MiB) while keeping full sequential speed in epoch 0 for `512 <= T <= 32,768`. Because the epoch cache caps at 65,536 rows, larger blocks take smaller multiples (`K = 262,144`: 1.592× `Full`, 1.342× `NoDfs` at 1,408 B, or 1.505× `Full`, 1.254× `NoDfs` at 64 KiB; `K = 1,048,576`: 1.217× `Full` at 1,408 B, or 1.129× `Full` at 64 KiB; tiny `K = 16` takes 2.13×). Non-power-of-two `K` and very small payloads need larger multiples because the encoder rounds `K` up to a power of two and pads each row to 64 bytes (`K = 1,025, 1,408 B`: about 6.2× / 4.2× / 2.2×; `K = 1,024, 64 B`: about 8× / 6× / 4×).
- `Minimal` keeps about 1.0–1.1× the block (for power-of-two `K` with 1,408 B or 64 KiB packets), but recomputes every repair from scratch; use it only when RAM matters more than emission throughput.

---

## Practical Tips, Security & Fuzzing

- **Choose a packet size `S` that is a multiple of 4.** Repairs then carry zero padding. Mode 1 pads repairs at coordinate 256 and above (every repair once `K > 128`) up to the next multiple of 4 bytes; originals are never padded. Mode 2 does the same with `GF32` parity, while its default `GF16` parity requires only an even `S` for zero padding.
- **Mode 2 repairs repeat if the window stops moving.** With the default `GF16` parity, a window whose start and end both stay fixed gets at most 32,768 distinct repairs before repeating. If you may send more than that (for example more than `2W` repairs on a stalled `W = 16,384` window), set `cfg.parity_field = StreamParityField::GF32`, which allows 8,388,608 distinct repairs.
- **Mode 2 wire consistency verification.** `StreamConfig::verify_wire_consistency` defaults to `false` (trusting authenticated transports and skipping redundant payload re-verification for known and duplicate packets while keeping header and bounds checks fail-closed). Set it to `true` on unauthenticated links to enable redundant payload re-verification against already-known packets.
- **Mode 2 occasional extra repair on overlapping bursts.** Recovery needs enough linearly independent repairs covering the lost packets. In an overlapping-burst stress test, about 2 in 100,000 trials waited for one additional covering repair (57 of 2,700,000); see [`bench/experiments/RESULTS.md`](../bench/experiments/RESULTS.md) (Exp 1).
- **Fuzzing & sanitizer verification.** Four Clang-20 `libFuzzer` targets cover the header parsers, Mode 1, Mode 2, and all 200 C API exports. Build them with Clang and `-DSERVAL_BUILD_FUZZERS=ON` (see [`fuzz/README.md`](../fuzz/README.md)). Pre-release fuzzing completed **1.14 billion** `libFuzzer` executions under ASan, UBSan, and LSan, plus **27,000** TSan corpus replays and **12.75 million** Go fuzz executions, with **0 crashes, 0 data races, and 0 leaks**. For vulnerability reporting, see [`SECURITY.md`](../SECURITY.md).

---

## Real-Network Simulations (UDP)

In addition to in-memory benchmarks, [`simulations/README.md`](../simulations/README.md) replays Serval and five reference libraries (Wirehair V1 and V2, RaptorQ, Siamese, and CauchyCaterpillar) over real Linux loopback UDP sockets with scripted loss, reordering, bursts, bit-flips, and late joins. Every recovered byte is verified. The final run executed 84 cases across 17 scenarios: 79 passed, 5 were skipped because a library does not support the setting, 0 failed, and the kernel dropped 0 packets.

| Scenario | Serval | Best alternative |
|---|---|---|
| File transfer over a WAN, `K = 1,024`, 5% loss plus reordering: decode time (median) | **251.7 µs** | Wirehair V1: 577.0 µs (Wirehair V2: 1,092.7 µs; RaptorQ: 1,462.6 µs) |
| File transfer, `K = 4,096`, 30% loss: decode time (median) | **2,651 µs** | Wirehair V1: 3,382 µs (Wirehair V2: 4,044 µs; RaptorQ: 7,721 µs) |
| File integrity check (`verify_extra_packet`), `K = 1,024` | **30.2 µs** verify median; **4 / 4 bit-flips caught** (decode 139.6 µs) | Not built into Wirehair or RaptorQ |
| Data diode, receivers joining at packet ID 4 billion: decode time (median) | **516 µs** | Wirehair V1: 797 µs (V2: 1,208 µs). RaptorQ cannot use IDs this large. |
| Data diode epoch crossing (`incremental_epoch_rebase`), `K = 16,384` | **20.6 µs** epoch-crossing emit max (vs. 5,333.1 µs default — **259.5×** lower; overall run max 2,577 µs, 2.07×) | Wirehair V1/V2: 0.36–0.39 µs crossing, 10.9–24.9 µs run max; RaptorQ: 0.63 / 278.8 µs (decode median 23.0–46.5 ms vs. Serval 10.3 ms) |
| 120 fps video, `W = 128`: wire bytes / repair time (median / p99) | **4,810,373 B**; 1.31 / 2.54 µs (short headers; decode p99 6.94 µs) | Siamese: 4,812,781 B; **1.18 / 1.44 µs** (decode p99 10.98 µs). CauchyCaterpillar: 4,810,438 B; 2.49 / 6.41 µs (decode p99 **3.89 µs**) |
| Video with a 512-packet or 2,048-datagram blackout, `W = 4,096` | **100% recovered** (1,280 / 1,280 lost sources on `e2048`; emit **0.47 / 10.41 µs**) | Siamese: 0% recovered (255-packet burst limit); emit 10.38 / 12.89 µs |
| Viewer joins 1 second late | **frame loss 54.17% → 0%** | Siamese: stays at 54.17% |
| VoIP, 64-byte packets, `W = 64`: total bytes on the wire / median repair time | **119,244 B / 0.281 µs** (short headers; p99 **0.396 µs**) | CauchyCaterpillar: 119,325 B / 0.511 µs (p99 2.825 µs). Siamese: 119,575 B / 0.461 µs (p99 0.576 µs) |

**Where Serval does not win in these UDP runs:**

- **Decode tail latency on tiny packets and `W = 128` video:** CauchyCaterpillar had lower 99th-percentile decode time in the 64-byte game test (0.83 vs. 1.41 µs; Siamese 1.20 µs) and in the `W = 128` video test (3.89 vs. 6.74–6.97 µs across Serval's framing modes, where Serval still beat Siamese's 10.98 µs).
- **Repair `p99` tail on `W = 128` and `W = 1,024` video:** Siamese had lower 99th-percentile repair time at `W = 128` (1.44 vs. 2.54 µs), at `W = 1,024` Wi-Fi (3.81 vs. 4.81 µs — though Serval beat Siamese on median repair time 1.41 vs. 3.16 µs and decode `p99` 7.01 vs. 12.39 µs), and in the late-join test (3.18 vs. 8.01 µs, although Siamese did not recover the frames that Serval did).
- **Unpaced file-transfer wall-clock goodput:** Loopback sockets and per-run payload generation and verification dominate total wall time; every codec landed between 72 and 82 MB/s wall goodput (excluding payload generation and verification, Serval transfer-only goodput across all four file scenarios reached 377–554 MB/s vs. 257–369 MB/s for Wirehair and RaptorQ).

---

## When to Consider Alternatives

Serval does not beat every library in every regime (see [BENCHMARKS.md §8](../BENCHMARKS.md#8-candid-engineering-tradeoffs-when-to-choose-another-library) for the full evidence):

- **Fixed redundancy known up front (`catid/cheetah` or `catid/leopard`):** If `(K, R)` is fixed ahead of time, [`catid/cheetah`](https://github.com/catid/cheetah) is 1.4–1.9× faster under light loss on 1 core and 4.2–4.7× faster across 64 streams at `K = 1,024`.
- **Isolated random repair IDs, single-threaded 99% scattered MTU loss, or 64-stream `K = 1,024` encode ceiling (`catid/wirehair`):** Consider [`catid/wirehair`](https://github.com/catid/wirehair) if you emit lone unbatched random IDs (0.085–0.153 µs vs. 16.3–386 µs canonical or 35.7–112 µs `Fast`-indexed at `K = 4,096..16,384`), run single-threaded 99% scattered loss on MTU packets at `1,024 <= K <= 64,000` (where 8-thread Serval overtakes Wirehair 1T, and 1T Serval still leads at `K = 64` and `64 KiB` `K = 1,024..4,096`), need Wirehair V1's 64-stream small-block encode ceiling (132.2 GB/s vs. Serval AVX-512+GFNI 80.3 GB/s / AVX2+GFNI 90.2 GB/s, though Serval decodes 2.5×–2.7× faster), or need unpadded repairs for non-4-byte-aligned `S`.
- **Small-window uniform-loss decode or `W = 1,024` 64-stream compact decode (`catid/siamese` or `catid/CauchyCaterpillar`):** Provided bursts never exceed `E = 255` (Siamese) or windows `W = 192` (CauchyCaterpillar), they lead uniform-loss decode at `W = 128` (9.57 / 9.09 vs. 7.98 GB/s at 10% repair) and Siamese leads `64 KiB` `W = 1,024` uniform decode/p99 (3.21 vs. 2.62 GB/s, 328 vs. 596 µs), non-GFNI AVX2 `W = 1,024` (4.10 / 5.70 vs. 2.43 / 2.83 GB/s), `W = 128, E = 32` emit `p99` (1.032 vs. 1.272 µs at 25% repair; 1.280 vs. 4.274 µs at 10% repair), and 64-stream compact `W = 1,024` decode (132.9 vs. 86.1 GB/s canonical; 235.9 vs. 176.5 GB/s paired — while Serval leads 64-stream encode, 8-core CCD-spread, and 64-stream `W = 4,096` by 3.7×–5.0× encode and 2.1×–3.4× decode).
- **Strict IETF RFC 6330 wire format or pure Rust (`cberner/raptorq`):** Use [`cberner/raptorq`](https://github.com/cberner/raptorq) when RFC 6330 wire interoperability is mandatory.

---

## Related Documentation

| Document | What is inside |
|---|---|
| [README.md](../README.md) | Overview, headline performance, and quick start |
| [BENCHMARKS.md](../BENCHMARKS.md) | Full benchmark report: all 6 x86 ISAs, 1–64 cores, 8 reference libraries, methodology, and reproduction |
| [simulations/README.md](../simulations/README.md) | Real-UDP socket simulations of every use case and how to rerun them |
| [math.md](../math.md) | 5-minute mathematical overview of both codecs and the finite-field tower |
| [math_details.md](../math_details.md) | Chapter Index & Notation Hub for the 8-chapter first-principles proof suite (`docs/math/01..08`) |
| [code_math.md](../code_math.md) | Where each theorem lives in the code: wire formats, memory sizing, and thresholds |
| [FUNDAMENTAL_ALGORITHMS.md](FUNDAMENTAL_ALGORITHMS.md) | Research notes on the core algorithms |
| [ALGORITHMIC_OPTIMIZATIONS.md](ALGORITHMIC_OPTIMIZATIONS.md) | Profiling notes and the optimization roadmap |
| [bench/experiments/RESULTS.md](../bench/experiments/RESULTS.md) | Experiments used to select internal thresholds |
| [fuzz/README.md](../fuzz/README.md) | The `libFuzzer` targets and how to run them |
| [CHANGELOG.md](../CHANGELOG.md) | Release history, ABI additions, and upgrade notes |
| [SECURITY.md](../SECURITY.md) | Vulnerability disclosure and integrator security policy |
| [License.md](../License.md) | BSD-3-Clause License |
