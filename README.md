# Serval

**Zero-dependency rateless & sliding-window erasure coding for lossy networks — exact zero-overhead recovery and up to 757 GB/s repair emission.**

Serval rebuilds lost packets without retransmissions or backchannels, offering two core codec families behind `#include <serval.hpp>` and `#include <serval/serval_c.h>`: **Block Fountain** (exact-MDS **Mode 1** up to `16.7M` packets/block and `4.29 billion` unique **one-way optical diode** repairs, plus compact **`1.09x–1.11x`-RAM Serval v2 `BLOCK_PC` / `BLOCK_P32`** profiles that beat Wirehair even at `99%` loss) and **Sliding-Window Streaming** (**Mode 2** up to `W = 16,384` packets plus sub-microsecond **Serval v2 `R4` / `M2-DEC`** and `64 B` tiny-packet **`T32` / `T64`** profiles for VoIP, video, gaming, telemetry, and QUIC/UDP). A single binary auto-dispatches at runtime across **6 x86-64 SIMD ISAs** (`AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `AVX-128`, `SSSE3`), `ARM64 NEON` *(cross-compiled)*, and portable `Scalar` C++20 (`-fno-exceptions -fno-rtti`, `0` hot-path allocations) with **C99 (`219` ABI exports, or `102` in `-DSERVAL_STREAM_ONLY=ON` streaming-only builds)**, **Python**, **Rust**, and **Go** bindings.

---

## Benchmarks at a Glance

Measured on an idle **64-core AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, `1,408 B` packets unless noted, every decoded byte `memcmp`-verified):

| Mode / Workload | Serval (`1T` / `64T`) | Headline |
| :--- | :--- | :--- |
| **Block Fountain (`K = 1,024`, `5%` loss)** | **`15.1 GB/s` enc · `10.8 GB/s` dec (`1T`)** | **`3.5x / 6.3x` faster** than Wirehair V1 (**`3.5x / 8.2x`** vs RaptorQ); **`0` extra packets** |
| **Block Fountain (`K = 1,024`, `50%` loss)** | **`9.3 / 80.3 GB/s` enc · `5.3 / 72.2 GB/s` dec** | **`2.5x / 3.2x` faster** (`1T`) than Wirehair V1 (**`2.9x / 4.2x`** vs RaptorQ); **`2.5x–2.7x`** faster `64T` decode; **`0 / 10,000`** exact-`K` failures |
| **Compact Fountain (`BLOCK_PC` / `P32`, `5%–99%` loss)** | **`5.17–6.19 GB/s` enc · `4.03–4.61 GB/s` dec (`1T`)** | **`1.09x–1.11x` RAM** (`1.05x` `B32_HEAVY`); **`1.96x–2.20x` faster** `99%`-loss decode than Wirehair V2 (**`2.79x–3.34x`** vs V1 across `K = 1K..16K`); non-GFNI `AVX2` (`2.22–2.34 GB/s`) beats `AVX-512+GFNI` Wirehair |
| **One-Way Optical Diode (`K = 128..1,024`)** | **`16.7–22.9 GB/s` (`1T`) · `447–757 GB/s` (`64T`)** | Sustained unique repair stream past **`4 billion` packet IDs** (`60.1 GB/s` `64T` late-join decode at `K = 1,024`) |
| **Sliding-Window Stream (`W = 1,024`, `10%` rep)** | **`5.6 / 221 GB/s` enc · `6.1 / 177 GB/s` dec** | **`3.8 us` `p99` repair time** (`1T`), **`2.8 MiB`** resident decoder RAM (`1,200 B`); **`3.7x–5.0x`** faster encode (**`2.1x–3.4x`** decode) than Siamese at `W = 4,096` (`64T`) |
| **Sub-us Stream (`R4` / `M2-DEC` / `T32` / `T64`)** | **`380–691 ns` `R4` emit · `6.97 GB/s` `M2-DEC` (`1T`)** | **`2.71x–11.19x` faster** `p50` repair emit (**`37.7x` tighter `p99`** at `W = 4K`) than Siamese; plain `AVX-512` `6.44 GB/s` / `941 ns` emit; **`120–160 ns`** emit & **`170–461 ns`** burst decode on `64 B` packets (`29.4–37.7 KiB` RAM) |
| **Burst & Blackout Recovery (`E = 32..1,024`)** | **`31 us` (`E = 32`) · `331 us` (`E = 256`) `1T` p50** | **`1.8x` faster** than Siamese (`55 us` at `E = 32`; Siamese caps at `E <= 255`); up to **`20.9 GB/s`** (`8T`) on aligned Mode 1 bursts |

| Serval v2 Compact Fountain (`BLOCK_PC` & `BLOCK_P32`) vs Wirehair | Serval v2 Sub-Microsecond Streaming (`M2-DEC`, `R4`, `T32` & `T64`) |
| :---: | :---: |
| ![Serval v2 Compact Fountain vs Wirehair](docs/charts/v2_fountain_pc_p32_vs_wirehair.png) | ![Serval v2 Low-Latency Streaming](docs/charts/v2_streaming_m2_r4_tiny.png) |

| Mode 1 Block Fountain vs Wirehair, RaptorQ & Fecal | Mode 2 Sliding Window Across ISAs & vs Siamese |
| :---: | :---: |
| ![Mode 1 Block Fountain vs Competitors](docs/charts/mode1_vs_competitors.png) | ![Mode 2 Sliding Window vs Competitors](docs/charts/mode2_isa_and_competitors.png) |

![One-Way Optical Diode Sender & Receiver Throughput Across CPU ISAs](docs/charts/diode_isa_throughput.png)

Full methodology, all 8 charts, 6-ISA + `Scalar` sweeps, fixed-rate comparisons with [`catid/cheetah`](https://github.com/catid/cheetah), and workloads where Wirehair or Siamese leads: **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## How Serval Works

- **Exact Algebraic Fountain (`0%` Decoding Overhead):** Evaluates systematic polynomials over primitive Reed–Solomon binary additive-FFT tower domains (default **`GF(2^8)` polynomial `0x11D`**, $`x^8 + x^4 + x^3 + x^2 + 1`$, generator `0x02`, stacked to `GF(2^16)` and `GF(2^32)`) instead of random sparse graphs — **any `K` distinct packets** reconstruct the block deterministically up to `K = 16,777,215` (vs `64,000` in Wirehair and `56,403` in RaptorQ), with unsplit narrow-`q` single-run and closed-form equal-2-run aligned repair-grid fastpaths for contiguous and partial-run erasures (`+0 B` workspace).
- **Microsecond Sliding-Window Streaming (Mode 2):** Protects a rolling window of `W = 16..16,384` packets with compact `2–9 B` VoIP/gaming headers, demand-paged hot/cold decoder workspaces (**`2.4x–6.1x` lower resident RAM**), and instant on-the-fly recovery across bursts far beyond `255` packets.
- **4.29-Billion-Packet Optical Diode Horizon:** Streams unique repairs across `2^32` coordinates (up to coordinate `2^32 - 1`, ~`13 hours` continuous at `1 Gbit/s`) with flat steady-state speed and smooth incremental cache refreshes (`33x–166x` lower refresh latency spikes).
- **Compact-RAM Fountain & Sub-Microsecond Streaming (`Serval v2` Profiles):** Adds borrowed-slot **`1.09x–1.11x`-RAM** structured `PC6/PC5` block fountain profiles (`BLOCK_PC` up to `4.91 / 4.61 GB/s` and `4.20 / 4.03 GB/s` at `99%` loss, using standalone `GF(2^64)` `0x1B` in `BLOCK_PC` / `BLOCK_P32`; `BLOCK_P32` up to `6.19 GB/s` encode; `1.05x`-RAM `B32_HEAVY`), rolling **`R4` / `M2-DEC`** sliding-window profiles (`380 ns` emit at `W = 128`, `691 ns` at `W = 1,024`, `1.60 us` at `W = 8,192`, `2.94 us` at `W = 16,384`, up to `6.97 GB/s` decode and `6.44 GB/s` on non-GFNI `AVX-512`), and `64 B` **`T32` / exact-MDS `GF(2^64)` `T64`** tiny-packet profiles (`120–160 ns` emit and `170–461 ns` burst decode in `< 38 KiB` RAM).
- **Runtime Multi-ISA Dispatch & Zero Allocations:** Caller-sized `Workspace` slabs keep every hot path free of heap allocations and exceptions, using zero-overhead `VGF2P8AFFINEQB` planar GFNI dispatch with self-inverse Pascal involution conjugation ($`T = \mathtt{0xFFAACC88F0A0C080}`$) and 2-step `0x1D` `PMULL.P8` ARM64 NEON kernels (audited across portable `ARMv8.0-A`, NVIDIA GB300 `neoverse-v2`, and Apple Silicon `apple-m3`) to produce bit-identical wire packets across every SIMD backend, `Scalar`, and thread count.

5-minute mathematical overview, 10-chapter proof suite (Chapter Index & Notation Hub), and wire/threshold architecture: **[math.md](math.md)** · **[math_details.md](math_details.md)** (`docs/math/`) · **[code_math.md](code_math.md)**.

---

## Quick Start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
# Optional streaming-only build (omits fountain TUs, exports 102 C99 symbols instead of 219):
# cmake -S . -B build-stream -DCMAKE_BUILD_TYPE=Release -DSERVAL_STREAM_ONLY=ON
```

```cmake
find_package(serval CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE serval::serval)
```

### Mode 1 — Block Fountain (`FountainEncoder` / `FountainDecoder`)

```cpp
#include <serval.hpp>
using namespace serval;

Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
Workspace scratch(FountainEncoder::required_emit_scratch_bytes(K, S));
FountainEncoder enc;
enc.reset(K, S, enc_ws);
enc.encode_block(src_ptrs);                         // K source packets of S bytes
enc.emit_repair_batch(0, lost, repair_ptrs, scratch); // emit sequential repairs 0, 1, ...

Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
FountainDecoder dec;
dec.reset(K, S, dec_ws);
for (uint32_t id : surviving_ids) dec.add_packet(id, pkt_for(id), len_for(id)); // any K packets!
dec.decode(dst_ptrs);                               // exact 0-overhead reconstruction
```

### Mode 2 — Low-Latency Streaming (`StreamEncoder` / `StreamDecoder`)

```cpp
#include <serval.hpp>
using namespace serval;

StreamConfig cfg{};
cfg.window_size = 1024;
cfg.packet_bytes = 1200;
StreamEncoder enc; enc.reset(cfg, enc_ws);
StreamDecoder dec; dec.reset(cfg, dec_ws);

enc.add_source_packet(seq, ConstByteSpan(pkt));     // send source immediately (0 block delay)
enc.emit_repair(repair_payload, hdr, enc_scratch);  // emit sliding-window repair whenever needed

dec.add_source_packet(rx_seq, rx_pkt, dec_scratch);
dec.add_repair_packet(rx_hdr, rx_repair, dec_scratch);
while (dec.pop_recovered(&lost_seq, recovered_pkt.data())) { /* deliver rebuilt packet */ }
```

Complete runnable programs, **C99 ABI (`include/serval/serval_c.h`)**, **Python / Rust / Go** bindings, compact packet-framing helpers, memory-policy tuning, and real-UDP socket simulations: **[docs/USAGE.md](docs/USAGE.md)** · **[examples/](examples/)** · **[simulations/README.md](simulations/README.md)**.

---

## Documentation

- **[docs/USAGE.md](docs/USAGE.md)** — Complete C++20 & C99 guide, Python/Rust/Go bindings, packet headers, memory sizing, and practical tips.
- **[BENCHMARKS.md](BENCHMARKS.md)** — Full 1–64-core & 6-ISA benchmark report against 8 competitor libraries and reproduction commands.
- **[simulations/README.md](simulations/README.md)** — Real-network UDP socket simulations across 17 loss, burst, reordering, VoIP, and diode scenarios.
- **[math.md](math.md)**, **[math_details.md](math_details.md)** (`docs/math/01..10` Chapter Index & Notation Hub) & **[code_math.md](code_math.md)** — 5-minute math overview, full finite-field proofs across ten chapters, wire layouts, and Code-to-Math map.
- **[proofs/serval_v2_bounds/](proofs/serval_v2_bounds/)** — Machine-checked 27-theorem Lean 4 + Mathlib formalization (`Lean` + `nanoda` + `con-ron`), also published at root on orphan branch [`palomar/serval-v2-bounds`](https://github.com/catid/serval/tree/palomar/serval-v2-bounds) for Palomar Registry submission.

## Credits

Serval builds on the finite-field tower transforms of [`catid/cheetah`](https://github.com/catid/cheetah) and foundational work in coding theory:
- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, et al.** (`2014–2026`) — Novel polynomial basis LCH-FFT and fast binary-field transforms.
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), **Bostan, Lecerf & Schost** (`2003`), **Didier** (`2009`), and **Gao & Mateer** (`2010`) — Artin–Schreier towers, additive FFTs, and subproduct-tree algorithms.
- **Reed & Solomon** (`1960`), **Luby, Shokrollahi, et al.** ([RFC 6330](https://datatracker.ietf.org/doc/html/rfc6330) RaptorQ, `2011`), and **Roca & Teibi** ([RFC 8681](https://datatracker.ietf.org/doc/html/rfc8681) Sliding-Window FEC / `irtf-nwcrg/swif-codec`, `2020`).
- **Christopher A. Taylor (`catid`)** — [Cheetah](https://github.com/catid/cheetah), [Leopard](https://github.com/catid/leopard), [Wirehair](https://github.com/catid/wirehair), [Siamese](https://github.com/catid/siamese), [CauchyCaterpillar](https://github.com/catid/CauchyCaterpillar), and [Fecal](https://github.com/catid/fecal).

Full bibliographic citations live in **[math.md](math.md)** and **[Ch 8 §7](docs/math/08-calibration-references-and-map.md#7-primary-literature-and-references)** (indexed via **[math_details.md](math_details.md)**).

## License

BSD-3-Clause — see **[License.md](License.md)**.
