# Serval

**Fast erasure coding for lossy networks, in C++20 with no dependencies.** Serval is the rateless and streaming sibling of [`catid/cheetah`](https://github.com/catid/cheetah).

Serval adds redundancy so a receiver can rebuild lost packets without asking for them again. It provides two codecs behind one API (`#include <serval.hpp>`, `namespace serval`):

| | **Mode 1: Block Fountain** | **Mode 2: Streaming Window** |
|---|---|---|
| **Use it for** | Files, objects, multicast, one-way links | Live video and audio, games, QUIC/UDP datagrams |
| **How it works** | Cut data into `K` packets. Send repair packets as needed, up to `max_repair_count(K)` (about 4.29 billion) per block. | Repairs protect the most recent `W` packets and go out as you send. You never wait for a block to fill. |
| **Guarantee** | Any `K` distinct packets rebuild the block exactly: zero extra packets, every time | Lost packets are rebuilt as soon as enough linearly independent repairs covering them arrive |
| **Limits** | `K` up to 16,777,215 packets; packet IDs up to about 4.29 billion (`2^32`) | Window `W` from 16 to 16,384 packets; 64-bit sequence numbers |
| **Classes** | `FountainEncoder` / `FountainDecoder` | `StreamEncoder` / `StreamDecoder` |

**Why Serval:**

- **Exact, not probabilistic.** RaptorQ and Wirehair sometimes need one or more extra packets. Serval needs none. In 10,000 trials each at `K = 64` and `K = 1,024`, it never once needed more than `K` packets.
- **Fast.** One AVX-512+GFNI core encodes and decodes a 1,024-packet block at 50% loss at 9.35 / 5.25 GB/s. That is 2.5× / 3.2× faster than Wirehair V1 and 2.9× / 4.2× faster than RaptorQ.
- **Long-running links.** Each block has about 4.29 billion distinct repair IDs. With 1,408-byte packets, that is about 13 hours of fresh repairs on a 1 Gbit/s link. The sender does not slow down as IDs grow: at `K = 1,024`, one AVX-512+GFNI core keeps 16.68 GB/s full-epoch sustained throughput at packet ID 4,000,000,333 (446.6 GB/s across 64 cores; AVX-512 reaches 456.3 GB/s), and opt-in incremental epoch rebase (`incremental_epoch_rebase`) cuts worst-batch epoch-crossing stalls by 33×–166×.
- **Small packets, small headers.** For VoIP and game traffic, the optional `StreamShortFrame` tags cost 2–9 bytes per source packet and 6–8 bytes per repair when each repair uses the default GF16 parity, covers at most 256 packets and starts below sequence number 2^32. In our real-UDP simulations with 64- and 128-byte packets, Serval sent fewer bytes in total and emitted repairs faster than both Siamese and CauchyCaterpillar.
- **Portable.** One binary picks the best backend for the CPU at runtime: AVX-512+GFNI, AVX-512, AVX2+GFNI, AVX2, AVX-128, SSSE3, ARM64 NEON, or portable C++ `scalar`.
  - Tests confirm that every x86 SIMD backend and the portable C++ `scalar` backend produce identical bytes on the wire.
  - The ARM64 NEON backend is so far only cross-compiled: it has not been run or timed on ARM hardware.
- **Easy to deploy.**
  - Codec calls never throw.
  - The library is built without exceptions or RTTI.
  - Codec state and scratch come from buffers that you size up front, so the hot path never allocates.
  - Sender and receiver can use different thread counts and still get identical bytes.
  - C99 (200 ABI v1 functions), Python, Rust and Go bindings are available.

**When to consider alternatives:** Serval is competitive with [`catid/wirehair`](https://github.com/catid/wirehair) and [`catid/siamese`](https://github.com/catid/siamese), but it does not beat them in every workload:

- **[`catid/wirehair`](https://github.com/catid/wirehair) (block fountain alternative).** Consider Wirehair if:
  - you generate isolated random repair IDs one at a time on one core. Serval is built for sequential or batched emission; its opt-in `FountainRandomRepairIndex` (5×–47× faster cold at `K = 4,096..65,536`) and parallel/`const` calls narrow the gap significantly, but Wirehair's O(1) sparse XOR combiner remains much faster (0.085–0.153 µs vs. 16.3–386 µs canonical at `K = 1,024..16,384`; `Fast`-indexed 35.7–112 µs at `K = 4,096..16,384` and 222–260 µs vs. 11.1–12.2 ms canonical at `K = 65,536`);
  - you face extreme scattered loss (around 99%) on a single core with MTU-size packets at medium-to-large blocks. At `K = 1,024` with 1,408-byte packets, Wirehair V1 encodes 3.5× faster and Wirehair V2 decodes 1.6× faster (at `K = 64`, Serval's decoder still leads Wirehair V1/V2, 2.48 vs. 1.67 / 2.03 GB/s). With 64 KiB packets, Serval's decoder is faster at `K = 1,024..4,096` (1.54 / 1.05 vs. 1.13 / 1.01 GB/s for Wirehair V1 and 1.08 / 1.03 GB/s for V2). If you can give one block 8 threads, Serval's decoder (3.84 GB/s one-shot or 4.59 GB/s with `FountainDecodePlan` at `K = 1,024`) overtakes Wirehair's single-threaded decoders;
  - you need maximum 64-stream small-block (`K = 1,024`) fountain encode throughput (Wirehair V1 reaches 132.2 GB/s and V2 88.3 GB/s vs. Serval AVX-512+GFNI 80.3 GB/s, while Serval AVX2+GFNI reaches 90.2 GB/s and Serval decodes 2.5×–2.7× faster) or a smaller memory footprint. With the default `Full` cache policy, a power-of-two `K = 1,024..65,536` and packets of 1,408 bytes or 64 KiB, Serval's encoder holds about 3× the block. That drops to about 2× with `NoDfs` and about 1.0–1.1× with `Minimal` (above `K = 65,536`, the epoch cache caps at 65,536 rows, so larger blocks take smaller multiples: at 64 KiB, 1.505× `Full` / 1.254× `NoDfs` at `K = 262,144` and 1.129× `Full` at `K = 1,048,576`; at 1,408 bytes, 1.592× `Full` / 1.342× `NoDfs` at `K = 262,144` and 1.217× `Full` at `K = 1,048,576`, while tiny `K = 16` takes 2.13×). Other shapes need more, because the encoder rounds `K` up to a power of two and pads each row to a 64-byte boundary. At `K = 1,025` with 1,408-byte packets, the three policies need about 6.2×, 4.2× and 2.2×; with 64-byte packets at `K = 1,024`, about 8×, 6× and 4×. Its stateful decoder workspace (`FountainDecoder::reset`) is about 6× the block on representative power-of-two blocks with 1,408-byte packets (8.8 MiB at `K = 1,024`, reaching 9.57× / 420.99 MiB on measured shortened `K = 32,769`, `BENCHMARKS.md §7.4`) and about 1.1× with 64 KiB packets;
  - you need exact, unpadded repair sizes for packet lengths that are not a multiple of 4.
- **[`catid/siamese`](https://github.com/catid/siamese) and [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) (sliding-window alternatives).** On AVX-512+GFNI with 1,408-byte packets, Serval leads Siamese on single-core encode, decode and 99th-percentile repair time at the shared tested windows `W = 1,024` and `W = 4,096`, and on encode, stream decode and median burst recovery for `E = 32` bursts (Siamese retains an emit `p99` edge at `W = 128, E = 32`: 1.032 vs. 1.272 µs [1.23×] at 25% repair and 1.280 vs. 4.274 µs [3.34×] at 10% repair, plus 1.13 vs. 1.15 µs at `W = 128` 25% uniform). Still consider Siamese (bursts `E <= 255`) or CauchyCaterpillar (windows `W <= 192`, 64-row cap) if:
  - you want faster uniform-loss decode at small windows (`W = 128` at 10% repair / 5% loss: Siamese 9.57 GB/s and CauchyCaterpillar 9.09 GB/s vs. Serval 7.98 GB/s; at 25% repair / 15% loss Serval 3.98 GB/s beats CauchyCaterpillar 3.64 GB/s while Siamese reaches 6.04 GB/s), at `64 KiB` with `W = 1,024` (Siamese 3.21 vs. 2.62 GB/s decode and 328 vs. 596 µs emit `p99` at 10% repair), or on non-GFNI AVX2 CPUs at `W = 1,024` (Siamese 4.10 / 5.70 vs. Serval AVX2 2.43 / 2.83 GB/s);
  - you need maximum 64-stream compact decode throughput at `W = 1,024` (Siamese 132.9 vs. Serval 86.1 GB/s, 1.54× in the canonical sweep, or 235.9 vs. 176.5 GB/s in the dedicated paired Next-Wave sweep — though Serval leads 64-stream encode 162.9 vs. 127.8 GB/s canonical / 221.0 vs. 135.1 GB/s paired, 8-core CCD-spread on both encode and decode 44.8 / 45.5 vs. 30.1 / 41.0 GB/s, and 64-stream `W = 4,096` by 3.7×–5.0× encode and 2.1×–3.4× decode);
  - you need a smaller Mode 2 decoder virtual reservation. With 1,200-byte packets (`GF16`), Serval reserves 1.7 MiB at `W = 128`, 11.65 MiB at `W = 1,024` and 29.05 MiB at `W = 4,096` for worst-case full-window blackouts — though Next-Wave `NW-1` hot/cold demand paging keeps steady-state resident RSS to just **2.79 MiB** (`4.17×` virtual-to-resident ratio) at `W = 1,024` and **10.63 MiB** (`2.73×` ratio) at `W = 4,096`.

> [!IMPORTANT]
> **Generate repair packets in order (`0, 1, 2, ...`). Both `emit_repair_batch` and sequential `emit_repair` calls are fast. Isolated random repair IDs, requested one at a time, are slow unless indexed.**
>
> - **Neighbouring repairs share almost all their math.** The encoder computes up to 256 neighbouring repairs together and keeps them in a cache.
> - **Single calls work too.** If you call `emit_repair(0)`, `emit_repair(1)`, ... one packet at a time, the encoder notices the sequence and fills the next block automatically. With the default settings, sustained sequential single calls match `emit_repair_batch` across every Tier 2 and Tier 3 block size and horizon (including 64 KiB at `K = 16,384` and ID 1 billion: 7.78 GB/s single vs. 7.83 GB/s batch; Tier 2: 9.09 vs. 8.77 GB/s). One call fills each block of up to 256 repairs (256, or `K` rounded up to a power of two if that is smaller), and the rest of the block is read from cache.
>   - For `K` above 128, this holds from the start.
>   - For `K` from 17 to 128, it holds after the first 256 − P repairs, where P is `K` rounded up to a power of two.
> - **When to prefer `emit_repair_batch`:**
>   - You want several threads to share the work.
>   - You want to avoid per-call overhead.
>   - The block is small:
>     - For `K` from 17 to 128, those first 256 − P repairs are faster in a batch (about 1.9× in our `K = 64` measurement: 25.4 vs. 13.1 GB/s).
>     - For `K` from 2 to 16, single calls never use the 256-repair block cache. They can still reuse a separate cache for repair IDs above about 2.1 million.
>     - For `K = 1`, every repair is a direct copy of the one source packet.
> - **A lone random ID gets no reuse,** and its cost grows with the block size `K`.
>
> Measured with 1,408-byte packets on one AVX-512+GFNI core. The batch and sequential figures are medians over repeated timed runs covering 4,096 fresh consecutive repairs early in the block's repair range (excluding the once-per-65,536-repair epoch refresh). For the random column, 64 calls on IDs scattered across different blocks were timed together (median run time divided by 64).
>
> | Block size | `emit_repair_batch` (256 per call) | Sequential `emit_repair` (1 per call) | Random `emit_repair` (1 per call) |
> |---|---:|---:|---:|
> | `K = 1,024` | 0.102 µs per packet (13.8 GB/s) | 0.105 µs per packet (13.5 GB/s) | 17.5 µs per packet (0.08 GB/s) |
> | `K = 16,384` | 0.125 µs per packet (11.3 GB/s) | 0.119 µs per packet (11.8 GB/s) | 386 µs per packet (0.004 GB/s) |
>
> - **If you must serve isolated random IDs,** three opt-in paths help:
>   - **`FountainRandomRepairIndex`** (`Balanced`, `Fast` or `Compact` mode) precomputes an immutable index over a finalized encoder and cuts single-core isolated random-ID latency by **5.2×–46.8× cold** (**4.4×–49.8× warm**) across `K = 4,096..65,536` (`Fast` mode, 1,408 B: 49.0 / 112.2 / 259.5 µs cold and 35.7 / 80.2 / 222.2 µs warm, breaking even after 8–31 whole queries on 1 core or 4–15 whole queries on 8-core init).
>   - A `const` `emit_repair` overload that any number of threads can call concurrently on one finalized encoder with caller-owned scratch (`required_const_emit_scratch_bytes`), plus `ParallelForFn` overloads that split a single repair across threads.
> - If you must resend a specific list of packets (for example, after a NACK), pass the whole list to `emit_repair_set`. It groups the work for you.
> - **Decoding does not have this problem.** Decode speed is set mainly by how many packets were lost and how scattered they are. Large packet IDs cost little: on the dense horizon sweep at `K = 1,024` and 50% loss, decoding runs at 5.2 GB/s with IDs near 2,000 and 4.7 GB/s with IDs near 4 billion.

All numbers below come from one AMD Ryzen Threadripper 9980X (64 Zen 5 cores), built with GCC 13.3 (and `rustc 1.93` for RaptorQ) in Release mode. Every decoding benchmark checked the recovered data byte for byte.

GB/s means 10^9 bytes per second:

- For block and streaming encode and decode, it counts source bytes: every source packet in the timed run times the packet size. Mode 1 encode time includes generating the repairs that the receiver uses.
- For repair-generation rates (the box above, and the senders in Use Case 2), it counts the repair bytes produced.

[BENCHMARKS.md](BENCHMARKS.md) has the full report: all 6 x86 instruction sets, 1–64 cores, 8 other libraries, the methodology and the reproduction commands. [simulations/README.md](simulations/README.md) replays the same codecs over real UDP sockets.

---

## Use Case 1: Reliable File and Object Delivery (Mode 1)

Split a file into `K` packets and send them, followed by as many repair packets as the link needs. Every receiver finishes as soon as it holds any `K` distinct packets. It does not matter which packets were lost or when the receiver joined. There is no back-channel and no retransmission scheduling.

![Mode 1 block fountain vs. Wirehair, RaptorQ and Fecal](docs/charts/mode1_vs_competitors.png)

**Encode / decode speed in GB/s** (`K = 1,024` packets of 1,408 bytes, 1 core):

| Packet loss | **Serval** (AVX-512+GFNI) | Wirehair V1 | Wirehair V2 | RaptorQ | Fecal |
|---|---:|---:|---:|---:|---:|
| 5% | **15.13 / 10.85** | 4.35 / 1.71 | 2.66 / 2.42 | 4.29 / 1.33 | 10.12 / 5.69 |
| 50% | **9.35 / 5.25** | 3.72 / 1.62 | 2.37 / 2.27 | 3.22 / 1.24 | 1.56 / 0.17 |
| 99% (scattered) | 0.94 / 1.39 | **3.27** / 1.56 | 2.10 / **2.20** | 2.43 / 1.19 | 0.80 / 0.05 |
| 50%, 64 cores (64 independent streams) | 80.34 / **72.15** | **132.18** / 28.87 | 88.30 / 27.18 | 56.14 / 14.89 | 53.57 / 7.10 |

At 99% loss, one block can also use several threads ([BENCHMARKS.md §7.5](BENCHMARKS.md#75-next-wave-v1-feature-benchmarks-nw-1--nw-4)). With 1,408-byte packets and Next-Wave `NW-4` on-grid squared-adjoint weights, going from 1 to 8 threads raises Serval's one-shot 99% decode speed from 1.41 to 3.84 GB/s (4.59 GB/s with `FountainDecodePlan`) at `K = 1,024`, from 0.96 to 2.88 GB/s at `K = 4,096`, and from 0.46 to 1.13 GB/s at non-power-of-two `K = 50,000`. When erasures arrive in aligned `V_j`-coset bursts (`b = 4..256`), Next-Wave `NW-4` Subspace-Fiber Quotient decoding accelerates `K = 4,096, b = 256` to **3.75 / 16.48 GB/s** (1 / 8 cores) at 100% loss and **5.48 / 20.88 GB/s** at 50% loss.

**How often do you need more than `K` packets?** (10,000 trials per library at each `K`, 50% loss)

| Library | Failed at exactly `K` (`K = 64`) | Failed at exactly `K` (`K = 1,024`) | Worst case extra packets |
|---|---:|---:|---:|
| **Serval** | **0 (0.00%)** | **0 (0.00%)** | **0** |
| Wirehair V1 | 156 (1.56%) | 194 (1.94%) | 109 |
| Wirehair V2 | 40 (0.40%) | 36 (0.36%) | 1 |
| RaptorQ | 43 (0.43%) | 51 (0.51%) | 1 |

**Advantages:**

- **Exact recovery** from any `K` packets. This matters most for small blocks and hard deadlines, where one extra round trip costs more than the data itself.
- **Big blocks.** Wirehair stops at 64,000 packets per block and RaptorQ at 56,403. Serval handles up to 16,777,215. On one core, a 16 GiB block (`K = 262,144` packets of 64 KiB) encodes at 2.09 GB/s and decodes at 1.00 GB/s.
- **Fast at everyday loss (1%–50%).**
- **The first repair is ready sooner.** The encoder can do most of its work while the file is still being read in (`add_source_packet`). With 1,408-byte packets, this gets the first repair out 2.2–6.4× sooner after the last packet is read in (`K` from 256 to 16,384).
- **Optional corruption check and shared multi-stripe plans.** `FountainDecoder::verify_extra_packet` checks a `(K + 1)`-th packet against the decoded block in 5.5–132 µs (`K = 64..4,096`, rejecting 100% of single-bit flips). `FountainDecodePlan` shares scalar loss geometry across identical-loss stripes, cutting per-stripe scratch 4.1×–5.8× while allowing lock-free concurrent stripe decoding.

**Limitations:**

- **Very heavy scattered loss (around 99%) with MTU-size packets is slower than Wirehair on one core at medium-to-large blocks.** At `K = 64`, Serval's decoder still beats Wirehair V1/V2 (2.48 vs. 1.67 / 2.03 GB/s), and with 64 KiB packets Serval decodes faster at `K = 1,024..4,096`. If most of your traffic sees 99% scattered loss on MTU packets at `1,024 <= K <= 64,000`, you run single-threaded, and the occasional extra packet is acceptable, use [`catid/wirehair`](https://github.com/catid/wirehair).
- **Wirehair V1 encodes faster across 64 parallel streams** at this block size (Wirehair V1 132.2 GB/s and V2 88.3 GB/s vs. Serval AVX-512+GFNI 80.3 GB/s, while Serval AVX2+GFNI reaches 90.2 GB/s — beating Wirehair V2 — and Serval decodes 2.5×–2.7× faster: 72.2 vs. 28.9 / 27.2 GB/s).
- **Repairs can be up to 3 bytes larger than `S`.** If `S` is not a multiple of 4, repairs are rounded up to the next multiple of 4 bytes. This applies to every repair once `K > 128`. Originals are never padded. Choose `S` as a multiple of 4 to avoid it.
- **Standards compliance.** If you need the IETF RFC 6330 wire format, use [`cberner/raptorq`](https://github.com/cberner/raptorq).

---

## Use Case 2: One-Way Optical Links and Data Diodes

Satellite carousels, broadcast and one-way security links (data diodes) share a pattern. The sender streams one block's repairs for a long time, and receivers tune in at random moments. Serval has room for about 4.29 billion distinct repair IDs per block, so it does not have to repeat a packet until all of them are used. At 1 Gbit/s with 1,408-byte packets, that takes about 13 hours. RaptorQ's 24-bit IDs allow 16,777,216 IDs (0 to 16,777,215).

![Optical-diode sender and receiver throughput across all 6 CPU instruction sets](docs/charts/diode_isa_throughput.png)

**The sender does not slow down as packet IDs grow** (`K = 1,024`, 1,408 bytes, 1 core, AVX-512+GFNI, repairs sent in batches of 256):

| Starting packet ID | 1,024 | 1,000,000 | 4,000,000,333 |
|---|---:|---:|---:|
| Sustained sender speed (GB/s) | 14.06 | 16.69 | 16.68 |

Each run sends 256 batches of 256 repairs (252 batches from ID 1,024). The runs from 1,000,000 and 4,000,000,333 each cross one of the cache refreshes that happen every 65,536 repairs, and the time for that refresh is included.

**Speed across all 6 measured x86 SIMD backends** (GB/s, `K = 1,024`, 1,408 bytes, complete 65,536-repair epochs):

| CPU backend | Sender at ID ≈ 4 billion | Receiver: joined late, 50% loss | Receiver: packets span two cache epochs | 64 cores: sender / late-join receiver |
|---|---:|---:|---:|---:|
| AVX-512 + GFNI | **16.68** | **4.32** | **3.19** | 446.61 / **60.11** |
| AVX-512 | 12.80 | 2.87 | 2.26 | **456.28** / 54.78 |
| AVX2 + GFNI | 11.90 | 2.97 | 2.35 | 397.56 / 55.29 |
| AVX2 | 7.64 | 1.79 | 1.51 | 304.18 / 38.40 |
| AVX-128 | 3.97 | 1.04 | 0.91 | 192.98 / 36.23 |
| SSSE3 | 3.56 | 0.92 | 0.80 | 164.35 / 34.55 |

Smaller blocks run faster. At `K = 128`, one core sends at 22.85 GB/s and 64 cores at 756.61 GB/s (`K = 256`: 680.14 GB/s on AVX-512+GFNI and 702.24 GB/s on AVX-512). [BENCHMARKS.md §2](BENCHMARKS.md#2-headline-optical-diode-steady-state-symbol_id--216--4b) covers 13 receiver scenarios: late joins, tier boundaries, epoch boundaries, and a non-power-of-two `K = 1,000`.

**Advantages:**

- **No repeated packet IDs** until a block's roughly 4.29 billion repairs are used up. The exact limit is `FountainEncoder::max_repair_count(K)`, which equals `2^32` minus `K` rounded up to a power of two.
- **Late joiners are fine.** A receiver that tunes in mid-stream decodes from any `K` packets, with no extra overhead.
- **Smooth pacing across epoch boundaries.** Setting `FountainConfig::incremental_epoch_rebase = true` spreads each 65,536-repair cache refresh across batches, cutting worst-batch epoch spikes by 33×–166× (`K = 16,384`, 1,408 B: 5.54 ms → 167 µs at a −27.1% sustained throughput tradeoff, 6.16 → 4.49 GB/s; `K = 262,144`, 64 KiB: 4.72 s → 28.5 ms while raising sustained throughput from 0.80 to 0.88 GB/s).

**Limitations:**

- **Default epoch refreshes spike latency on large blocks.** With the default single-shot refresh, a 65,536-repair epoch at `K = 16,384` (1,408 B) averages 5.86 GB/s overall, with a 5.0 µs median batch and a 5.29 ms spike on the refresh batch. Enable `incremental_epoch_rebase = true` when steady packet pacing matters.
- **Send repairs in order.** See the performance note at the top.

---

## Use Case 3: Low-Latency Streaming (Mode 2)

For live media and real-time datagrams, waiting to fill a block adds delay you cannot afford. Mode 2 has no blocks:

1. Hand each packet to the encoder as you send it.
2. Emit a repair whenever you like. Each repair protects the last `W` packets.
3. The receiver rebuilds lost packets as soon as enough linearly independent repairs covering them arrive, even in the middle of a burst.

![Mode 2 streaming across CPU types and vs. Siamese, CauchyCaterpillar and SWiF-Codec](docs/charts/mode2_isa_and_competitors.png)

**Encode / decode speed in GB/s, and 99th-percentile repair time** (1,408-byte packets, 10% repairs, 5% random loss, 1 core):

| Window `W` | **Serval** (AVX-512+GFNI) | Siamese | CauchyCaterpillar | SWiF-Codec (RFC 8681) |
|---:|---:|---:|---:|---:|
| 128 | **8.12** / 7.98 (**1.60 µs**) | 6.64 / **9.57** (1.86 µs) | 5.29 / 9.09 (2.38 µs) | 0.43 / 0.036 (37.3 µs) |
| 1,024 | **5.65 / 6.14** (**3.83 µs**) | 4.10 / 5.70 (3.94 µs) | max window 192 | 0.074 / 0.009 (287 µs) |
| 4,096 | **3.88 / 4.71** (**10.10 µs**) | 1.44 / 2.44 (13.66 µs) | max window 192 | 0.022 / 0.002 (1,144 µs) |
| 16,384 | **1.72 / 1.65** (**19.33 µs**) | max window 16,000 | max window 192 | 0.0030 / decode skipped (5,283 µs) |

SWiF-Codec is a portable reference implementation without SIMD, and its run time was kept bounded:

- For `W = 128` to 4,096, its runs used shorter traces: 512 to 4,608 source packets, against 2,048 to 8,192 for Serval.
- At `W = 16,384`, only its encoder was timed: 250 source packets and 25 repairs after filling the window, against 32,768 source packets for Serval. Its decoder was skipped because of the estimated run time.

**Decoder time to recover a burst of `E` lost packets in a row** (median, 1 core):

Repairs go out at a 25% rate. After the burst, the sender stops sending new packets and sends `E` repairs that cover it. The clock starts when the first of those repairs arrives.

| Burst | **Serval** | Siamese | CauchyCaterpillar | SWiF-Codec |
|---|---:|---:|---:|---:|
| `E = 32`, `W = 128` | **31 µs** | 55 µs | 81 µs | 2,710 µs |
| `E = 256`, `W = 1,024` | **331 µs** | max burst 255 | max window 192 | 294,814 µs |
| `E = 1,024`, `W = 4,096` | **2.81 ms** | max burst 255 | max window 192 | skipped (too slow) |

On full-window blackouts (`BENCHMARKS.md §7.4`), Serval also recovers `W = 16,384, E = 16,384` (23.1 MB lost consecutively) bit-exact in 89.6 ms.

Across 64 cores (64 independent streams, `W = 1,024`, `compact`), Serval encodes at **162.93 GB/s** and decodes at 86.11 GB/s (85.77 GB/s zero-copy `ptr_only`), against Siamese's 127.83 GB/s encode and **132.87 GB/s** decode. Spread across all 8 CCDs (`8` cores, `ccd_spread`), Serval reaches **44.84 / 45.53 GB/s**, beating Siamese (30.14 / 40.98 GB/s) on both encode and decode. In the dedicated Next-Wave `NW-1` paired multi-core sweep ([BENCHMARKS.md §7.5](BENCHMARKS.md#75-next-wave-v1-feature-benchmarks-nw-1--nw-4)), Serval scales to **220.98 / 176.52 GB/s** (`ptr_only`: **246.52 / 206.41 GB/s**) at `W = 1,024` and sweeps Siamese across every thread count at `W = 4,096` (64 cores: **45.32 / 40.25** vs. 12.11 / 19.40 GB/s at 10% repair, and **28.74 / 27.30** vs. 5.79 / 8.14 GB/s — **4.97× / 3.35×** — at 25% repair).

**Small packets.** With 64-byte packets and `W = 64` (10% or 25% repairs), one core emits a repair in 0.10 µs at the median and 0.11 µs at the 99th percentile (0.88–1.15 GB/s encode). For packets this small, the header matters as much as the codec. The optional `StreamShortFrame` tags (see [Packet headers](#packet-headers)) took 2.74–2.87 bytes per source packet and 6.0 bytes per repair in our VoIP and game simulations.

**Advantages:**

- **Wide windows and long bursts.** Up to 16,384 packets of window, and bursts well beyond Siamese's 255-packet limit. CauchyCaterpillar stops at a 192-packet window.
- **Fast on both encode and decode at medium-to-wide windows, with low hot resident RSS.** On AVX-512+GFNI with 1,408-byte packets, Serval beats Siamese on encode, decode and 99th-percentile repair time at the shared tested windows `W = 1,024` and `W = 4,096`, and on encode, stream decode and median burst recovery for `E = 32` bursts (Siamese keeps emit `p99` at `W = 128, E = 32`: 1.032 vs. 1.272 µs [1.23×] at 25% repair and 1.280 vs. 4.274 µs [3.34×] at 10% repair, plus `W = 128` 25% uniform: 1.13 vs. 1.15 µs). Next-Wave `NW-1` hot/cold demand paging also achieves a **2.37×–6.07×** virtual-to-resident RSS ratio (2.79 MiB resident out of 11.65 MiB virtual at `W = 1,024, 1,200 B` `GF16`).
- **Predictable cost.**
  - Adding a packet to the encoder takes about 0.03–0.04 µs at the median for windows up to 4,096.
  - Repair time grows slowly with the window. The 99th percentile is 3.83 µs at `W = 1,024` and 19.33 µs at `W = 16,384`, a 16× larger window.

**Limitations:**

- **Siamese and CauchyCaterpillar still lead uniform-loss decode at `W = 128` (10% repair / 5% loss) and on some `64 KiB`, non-GFNI, or 64-stream setups.** At `W = 128` (1,408 B, 10% repair / 5% loss), Siamese (9.57 GB/s) and CauchyCaterpillar (9.09 GB/s) decode faster than Serval (7.98 GB/s, 8.05 zero-copy); at 25% repair / 15% loss Serval (3.98 GB/s) beats CauchyCaterpillar (3.64 GB/s) while Siamese reaches 6.04 GB/s. Siamese also leads `64 KiB` uniform loss at `W = 1,024` on decode (3.21 vs. 2.62 GB/s at 10%, 1.75 vs. 1.56 GB/s at 25%) and emit `p99` (328 vs. 596 µs at 10%, 298 vs. 487 µs at 25%), non-GFNI AVX2 at `W = 1,024` (4.10 / 5.70 vs. 2.43 / 2.83 GB/s), and 64-stream compact decode at `W = 1,024` (132.9 vs. 86.1 GB/s, 1.54× canonical; 235.9 vs. 176.5 GB/s paired). If your window stays small, bursts stay short and decode throughput matters most, consider [`catid/siamese`](https://github.com/catid/siamese) or [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar).
- **Occasionally one more repair is needed.** Recovery needs enough distinct repairs covering the lost packets. In a test with overlapping bursts, about 2 in 100,000 trials stalled until one more covering repair arrived (57 of 2,700,000). Details are in [bench/experiments/RESULTS.md](bench/experiments/RESULTS.md) (Exp 1).
- **Repairs may be 1 byte larger.** With the default settings, a packet size `S` that is odd makes repair packets 1 byte longer than `S`. Choose an even `S` to avoid it.

---

## Use Case 4: Rateless vs. Fixed-Rate Codes

If you know the redundancy up front ("always add `R` repair packets"), a fixed-rate Reed–Solomon library can plan for that exact shape. Here is how Serval compares on similar workloads, in GB/s, encode / decode:

| Setup | **Serval** (rateless) | [Cheetah](https://github.com/catid/cheetah) (fixed rate) | [Leopard](https://github.com/catid/leopard) (fixed rate) |
|---|---:|---:|---:|
| `K = 1,024`, heavy loss, 1 core | 9.35 / 5.25 | **11.08 / 10.82** | 8.04 / 6.08 |
| `K = 1,024`, light loss, 1 core | 15.13 / 10.85 | **28.00 / 14.74** | 18.12 / 7.23 |
| `K = 1,024`, heavy loss, 64 independent streams | 80.34 / 72.15 | **374.09 / 302.86** | 303.33 / 92.41 |
| `K = 262,144` × 64 KiB (16 GiB), heavy loss, 1 core | **2.09** / 1.00 | 1.86 / **1.83** | not supported (`K + R` up to 65,536) |

All rows use 1,408-byte packets except the last, which uses 64 KiB packets.

The workloads are similar but not identical:

- **Serval** loses a random 5% (light) or 50% (heavy) of all packets and decodes from the surviving originals plus repairs. At `K = 1,024`, that is 57 or 507 lost originals. In the last row, it is 130,896.
- **The fixed-rate libraries** create `R` parity packets and lose exactly `R` originals. `R` is 102 (light) or 1,024 (heavy) at `K = 1,024`, and 262,144 in the last row.

Read the ratios as throughput on these workloads, not as a pure cost of being rateless.

**Verdict:** On one core under heavy loss (`K = 1,024`), Serval encodes at about 84% and decodes at about 49% of Cheetah's speed. Under light loss, Cheetah is 1.4–1.9× faster on one core. Across 64 streams, Cheetah is 4.2–4.7× faster. **If your redundancy is fixed and known ahead of time, use [`catid/cheetah`](https://github.com/catid/cheetah) or [`catid/leopard`](https://github.com/catid/leopard).** Choose Serval when you need:

- to decide the repair count as you go, up to `max_repair_count(K)` per block;
- late joiners;
- different redundancy for different receivers;
- streaming.

---

## Next-Wave `v1` Highlights

Two drop-in algorithmic tracks (`+0 B` Mode 1 persistent/scratch workspace, `+0 B` Mode 2 `required_scratch_bytes` HWM, `0` ABI or wire changes; `NW-1a` adds `~16–32 KiB` of `hot_prref` in Mode 2 `dec_ws` while cutting steady-state resident RSS `2.37×–6.07×`; full `244`-row archive — `212` verified Serval `AVX-512+GFNI` + `24` verified Siamese `AVX2` + `8` `unsupported_W` Siamese `AVX2` rows — in [BENCHMARKS.md §7.5](BENCHMARKS.md#75-next-wave-v1-feature-benchmarks-nw-1--nw-4) and `results/next_wave_highlights.{json,csv}` under [`results/`](results/)):

| Track | Feature | Headline Measured Result (Serval AVX-512+GFNI vs. Siamese AVX2, 100% `memcmp`-verified) |
|---|---|---|
| **`NW-1`** | Mode 2 `StreamDecoder` hot/cold working-set & scratch compaction (`mmap` + `mincore()`) | **2.79 / 11.65 MiB** resident RSS vs. virtual reservation (**4.17×** ratio) at `W = 1,024, 1,200 B` `GF16`; **2.82 / 17.10 MiB** (**6.07×** ratio) `GF32`; **10.63 / 29.05 MiB** (**2.73×** ratio) at `W = 4,096` |
| **`NW-1`** | Paired Mode 2 multi-core scaling (`1T / 8T / 64T` vs. Siamese) | **220.98 / 176.52 GB/s** (`ptr_only`: **246.52 / 206.41 GB/s**) at `W = 1,024, 10% repair, 64T`; **45.32 / 40.25 GB/s** (**3.74× / 2.07×** Siamese) at `W = 4,096, 10%` and **28.74 / 27.30 GB/s** (**4.97× / 3.35×**) at `25%`; **19.05 / 18.27 GB/s** (`8T spread`) & **10.95 / 29.82 GB/s** (`64T`) at `W = 16,384, 10% repair` |
| **`NW-4`** | `EXP-7` blocked in-place Taylor / Lucas-Zeta basis (`c2m` / `m2c`) | Cuts element XORs **34.8%–50.8%** across measured `N = 256..65,536` (`36.8%` at `256`, `50.8%` at `65,536`), reaching **2,254 M elems/s** (`GF(2^8)`), **1,711 → 1,252 M elems/s** (`GF(2^16)`), and **1,432 → 962 M elems/s** (`GF(2^32)`) |
| **`NW-4`** | `R2-1A` 2A on-grid squared-adjoint `99%` decode & 2B Subspace-Fiber Quotient aligned bursts | 8-core `99%` scattered decode hits **3.84 / 4.59 GB/s** (`oneshot` / `plan_stripe`, `K = 1,024`); aligned `V_j`-coset bursts (`K = 4,096, b = 256, 1,408 B`) reach **3.75 / 16.48 GB/s** (1T/8T, `100%` loss) and **5.48 / 20.88 GB/s** (`50%` loss), and **1.49 / 7.10 GB/s** at `K = 16,384, b = 256` (`100%` aligned loss) |

---

## Real-Network Simulations (UDP)

The benchmarks above time the codecs in memory. [simulations/README.md](simulations/README.md) also sends the packets of Serval and five of the other libraries (Wirehair V1 and V2, RaptorQ, Siamese and CauchyCaterpillar) through real UDP sockets on one machine, with scripted loss, reordering, bursts, bit-flips and late joins. Every recovered byte is checked. The final run had 84 cases across 17 scenarios: 79 passed, 5 were skipped because a library does not support the setting, and none failed. The kernel dropped no packets.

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

Where Serval does not win in these runs:

- **Decode tail latency on tiny packets and `W = 128` video.** CauchyCaterpillar's 99th-percentile decode time was lower in the 64-byte game test (0.83 vs. 1.41 µs; Siamese 1.20 µs) and in the `W = 128` video test (3.89 vs. 6.74–6.97 µs across Serval's framing modes, where Serval still beat Siamese's 10.98 µs).
- **Repair `p99` tail on `W = 128` and `W = 1,024` video.** Siamese had lower 99th-percentile repair time at `W = 128` (1.44 vs. 2.54 µs), at `W = 1,024` Wi-Fi (3.81 vs. 4.81 µs — though Serval beat Siamese on median repair time 1.41 vs. 3.16 µs and decode `p99` 7.01 vs. 12.39 µs), and in the late-join test (3.18 vs. 8.01 µs, although Siamese never recovered the frames that Serval did).
- **Unpaced file-transfer wall-clock goodput.** Loopback sockets and per-run payload generation and verification dominate total wall time; every codec landed between 72 and 82 MB/s wall goodput (excluding payload generation and verification, Serval transfer-only goodput across all four file scenarios reached 377–554 MB/s vs. 257–369 MB/s for Wirehair and RaptorQ).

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
  - Accessors return values or const references, and callback setters return `void`. `pop_recovered`, `FountainPacketHeader::make` and `FountainPacketHeader`'s span `deserialize` return `bool`.
  - All of these are `noexcept`.
  - The `Workspace` constructor is `noexcept`. If its allocation fails, `capacity()` stays 0 and codec `reset` calls return `Status::WorkspaceTooSmall`.
  - Constructing a `serval::ThreadPool` starts threads, so it can throw the standard thread-creation exceptions.
- **Threads.**
  - Pass a `serval::ThreadPool`'s `parallel_for_fn()` to `encode_block`, `emit_repair_batch` or `decode`, and size the workspaces for that thread count.
  - Single `emit_repair` calls also have opt-in overloads that take a `ParallelForFn`, plus `const` overloads that several threads may call on one encoder at once. They help when you must serve isolated random repair IDs quickly.
  - Sender and receiver thread counts are independent, and the output bytes are identical either way.
  - See [`examples/multithreaded_example.cpp`](examples/multithreaded_example.cpp).
- **Using Serval and Cheetah in one program.** Serval also defines the alias `namespace cheetah`. If you include `<cheetah.hpp>` after Serval's headers, define `SERVAL_NO_CHEETAH_ALIAS` first. In the other order, the alias is skipped automatically.
- **Headers.** Serval leaves packet framing to you. Use your own format, or the header helpers below.

### Packet headers

All helpers are little-endian, except `StreamRelativeFrame`, which packs big-endian bit fields so that its first byte alone gives the frame length. The compact formats were added without changing the original 16-byte and 32-byte formats.

| Mode | Helper | Size | Use it when |
|---|---|---|---|
| 1 | `FountainPacketHeader::serialize` | 16 B | You want a fixed layout (block ID, packet ID, `K`, `S`) |
| 1 | `FountainPacketHeader::serialize_compact` | 4–16 B | Each packet should describe itself. With `K = 1,024`, `S = 1,408` and block IDs up to 65,535: 6–9 B for packet IDs below 65,536, and 9–11 B at packet ID 4 billion. Above block ID 65,535, those sizes are 10–11 B and 13 B |
| 1 | `serialize_session_id4`, `serialize_session_blk16_id4`, `serialize_session_blk32_id4` | 4, 6 or 8 B | Both sides already know `K` and `S`. The 4-byte form carries only the packet ID, so the receiver must also know the block ID. The 6- and 8-byte forms add a 16- or 32-bit block ID |
| 2 | `RepairHeader::serialize` | 32 B | You want a fixed layout |
| 2 | `RepairHeader::serialize_compact` | 8–14 B | You want small repair headers that need no shared state, because they carry the absolute window start. Encoder repairs take 8, 10 or 12 B with GF16 parity and 9, 11 or 13 B with GF32, depending on whether `win_start` is below 2^32, below 2^48, or larger. Other valid headers take 13 or 14 B |
| 2 | `StreamCompactFrame` | 5–9 B (source), 8–14 B (repair) | You want one self-delimiting tag for both source and repair packets |
| 2 | `StreamShortFrame` | 2–9 B (source), 6–8 B (short repair), 8–14 B (other repairs) | Your packets are small (VoIP, game state) and the link may be unauthenticated. Like `StreamCompactFrame`, it needs no shared state. The short repair form needs GF16 parity, a repair window that spans at most 256 packets and a window start below 2^32; other repairs fall back to the 8–14 B compact form |
| 2 | `RepairHeader::serialize_relative` | 6 B (GF16), 7 B (GF32) | Your transport authenticates every datagram (see below) |
| 2 | `StreamRelativeFrame` | 2 B (source), 5–7 B (repair) | Your transport authenticates every datagram and you want one tag for both packet kinds (see below) |

The compact Mode 2 formats leave out `repair_seq`, which the decoder never reads.

**Relative headers need an authenticated transport.** Relative formats store only the low bits of the window position, so the receiver must already know roughly where the stream is. Use them only if your transport, such as SRTP, DTLS 1.3 or an AEAD-protected QUIC session, authenticates a narrow sequence range for each datagram:

- `RepairHeader::serialize_relative`: the range must be narrower than 262,144 packets, and you pass it to `deserialize_relative`.
- `StreamRelativeFrame`: the range must be narrower than 32,768 packets.

After a longer outage on an unauthenticated link, a relative header can silently decode against the wrong window. On data diodes and other one-way or unauthenticated links, use `serialize_compact`, `StreamCompactFrame` or `StreamShortFrame`.

### Memory use

- **Mode 2 decoder hot resident RSS.** Virtual workspaces (`StreamDecoder::required_workspace_bytes` + scratch) reserve worst-case blackout headroom (11.65 MiB at `W = 1,024` and 29.05 MiB at `W = 4,096` for 1,200-byte `GF16` packets), while `NW-1` hot/cold demand paging keeps steady-state resident RSS to **2.79 MiB** (`4.17×` virtual-to-resident ratio) and **10.63 MiB** (`2.73×` ratio).
- **Mode 1 decoder.** Size stateful decoders with `FountainDecoder::required_workspace_bytes(K, S, cfg, threads)`. On one thread, a 1 GiB block (`K = 16,384` × 64 KiB) needs 1.11 GiB. With 1,408-byte packets, stateful `FountainDecoder::reset` needs about 6× the block on representative power-of-two blocks (8.8 MiB at `K = 1,024`; measured shortened blocks reach 9.57× / 420.99 MiB at `K = 32,769`, `BENCHMARKS.md §7.4`), whereas one-shot `decode_block` / `decode_block_stateless` with disjoint scratch (`required_disjoint_decode_block_workspace_bytes`) needs 7.3 MiB at `K = 1,024`. For striped blocks sharing one loss pattern, `FountainDecodePlan` cuts per-stripe scratch by 4.1×–5.8× (`K = 256..4,096`).
- **Encoder (opt-in).** Pass a `FountainCachePolicy` to `required_workspace_bytes(K, S, policy)`, `reset(K, S, ws, policy)` and `required_emit_scratch_bytes(K, S, threads, policy)`:

| Policy | Encoder workspace, 1 GiB block (`K = 16,384` × 64 KiB) | Emission scratch, 1 thread | What it drops |
|---|---:|---:|---|
| `Full` (default) | 3.01 GiB (3.01× the block) | 1.00 GiB | Nothing |
| `NoDfs` | 2.01 GiB (−33%) | 1.00 GiB | The persistent 256-repair block cache (borrows `epoch_dual_` on epoch 0 for `512 <= T <= 32,768` so early sequential emission stays full speed) |
| `Minimal` | 1.00 GiB (−67%) | 16 MiB | Also the high-ID epoch cache and the small single-repair cache |

- All three policies produce identical repair bytes.
- With 1,408-byte packets at power-of-two `K = 1,024..65,536`, `NoDfs` saves about 32% of the persistent encoder workspace (`K = 4,096`: 17.0 → 11.5 MiB), and keeps full sequential speed in epoch 0 for `512 <= T <= 32,768` by borrowing `epoch_dual_`. Because the epoch cache caps at 65,536 rows, larger blocks take smaller multiples (`K = 262,144`: 1.592× `Full`, 1.342× `NoDfs` at 1,408 B, or 1.505× `Full`, 1.254× `NoDfs` at 64 KiB; `K = 1,048,576`: 1.217× `Full` at 1,408 B, or 1.129× `Full` at 64 KiB).
- `Minimal` keeps only about 1.0–1.1× the block (for a power-of-two `K` with 1,408-byte or 64 KiB packets), but it recomputes every repair from scratch. Use it only when memory matters more than repair speed.

### Tips

- **Choose a packet size `S` that is a multiple of 4.** Repairs then carry no padding. Mode 1 pads repairs at coordinate 256 and above, which is every repair when `K > 128`, to a multiple of 4 bytes. Mode 2 does the same with GF32 parity. With Mode 2's default GF16 parity, an even `S` is enough.
- **Mode 2 repairs repeat if the window stops moving.** With the default GF16 parity, a window whose start and end both stay fixed gets at most 32,768 distinct repairs, and further ones repeat. If you may send more than that, for example more than `2W` repairs on a stalled `W = 16,384` window, set `cfg.parity_field = StreamParityField::GF32`, which allows 8,388,608.
- **Mode 2 wire consistency verification.** `StreamConfig::verify_wire_consistency` defaults to `false` (trusting authenticated transports and skipping redundant payload re-verification for known and duplicate packets while keeping header and bounds checks fail-closed). Set it to `true` on unauthenticated links if you want redundant payload re-verification against already-known packets.
- **Fuzzing.** Four Clang-20 `libFuzzer` targets cover the header parsers, Mode 1, Mode 2 and all 200 C API exports. Build them with Clang and `-DSERVAL_BUILD_FUZZERS=ON`; see [fuzz/README.md](fuzz/README.md). Our pre-release campaign ran **1.14 billion** `libFuzzer` executions under ASan, UBSan and LSan, plus **27,000** TSan corpus replays and **12.75 million** Go fuzz executions, with **0 crashes, 0 data races and 0 leaks**.

### Other languages (optional)

The bindings wrap the C99 interface [`include/serval/serval_c.h`](include/serval/serval_c.h), which has **200** functions. Thread pools, `const` repair emission, cache policies, compact/short/relative headers, `incremental_epoch_rebase`, `FountainRandomRepairIndex`, `verify_extra_packet`, `FountainDecodePlan` and `verify_wire_consistency` were all added without breaking ABI version 1. None of the bindings is needed to build the core library.

| Language | Location | Requirements | Try it |
|---|---|---|---|
| C99 / C11 | [`include/serval/serval_c.h`](include/serval/serval_c.h) | any C compiler | link `serval_c` (static) or `serval_shared` |
| Python | [`examples/python/`](examples/python/) | Python 3.9+, standard library only | `python3 examples/python/fountain_demo.py` |
| Rust | [`examples/rust/`](examples/rust/) | Rust 1.75+, no third-party crates | `cd examples/rust && SERVAL_LIB_DIR=../../build cargo run --release --example fountain_demo` |
| Go | [`examples/go/`](examples/go/) | Go 1.21+ with cgo | `cd examples/go && go run -tags serval_build ./cmd/fountain_demo` |

Each folder's README explains how to build each binding and find the library.

---

## Documentation

| Document | What is inside |
|---|---|
| [BENCHMARKS.md](BENCHMARKS.md) | The full benchmark report: every CPU type, 1–64 cores, all compared libraries, methodology and reproduction |
| [simulations/README.md](simulations/README.md) | Real-UDP simulations of every use case, with all result tables and how to rerun them |
| [math.md](math.md) | The mathematics from first principles, with proofs that both codecs work |
| [code_math.md](code_math.md) | Where each theorem lives in the code: wire formats, memory sizing, thresholds |
| [docs/FUNDAMENTAL_ALGORITHMS.md](docs/FUNDAMENTAL_ALGORITHMS.md) | Research notes on the core algorithms and the latest optimizations |
| [docs/ALGORITHMIC_OPTIMIZATIONS.md](docs/ALGORITHMIC_OPTIMIZATIONS.md) | Profiling notes and the optimization roadmap |
| [bench/experiments/RESULTS.md](bench/experiments/RESULTS.md) | Experiments used to choose internal thresholds |
| [fuzz/README.md](fuzz/README.md) | The `libFuzzer` targets and how to run them |
| [CHANGELOG.md](CHANGELOG.md) | Release history, ABI changes and upgrade notes |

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
