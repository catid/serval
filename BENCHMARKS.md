# How fast is Serval?

At a window of 128 packets and 5% nominal source loss, one decoder processed **10.10 GB/s**. It rebuilt **0.49 GB/s** of missing data. Why are both numbers useful?

The first tells you how much traffic you can send through the decoder. The second counts just the bytes the decoder had to recover. A third number matters to a player waiting for a frame. **Did it arrive in time?**

| I need to budget… | Start with… |
| --- | --- |
| One repair call | [Rolling repair latency](#how-long-does-a-repair-take) · [Tiny packets](#what-does-a-67-byte-repair-cost) |
| An entire stream | [Decoder cost](#what-does-the-decoder-time) · [Loss on both paths](#what-if-repairs-get-lost-too) |
| A video server | [Relay throughput](#how-many-streams-can-share-a-worker) · [Playout](#can-the-viewer-keep-watching) |
| A different machine | [CPU backends](#what-changes-with-the-cpu) · [Run the experiments](#how-do-i-repeat-a-measurement) |

CPU results are for an AMD Ryzen Threadripper 9980X. Unless specified, the General measurements use **one worker, one stream, AVX-512+GFNI and fixed 1,408-byte originals**. Rates are decimal GB/s, so one byte per nanosecond equals one GB/s. Memory sizes use powers of two.

## How long does a repair take?

Take the 1,024-packet window. After every four sources, ask for one normal repair. The median repair call takes **240 ns** and the 99th percentile takes **261 ns**. The sender also updates its summaries whenever a source arrives.

[The CSV](results/serval_v2_benchmarks.csv) gives `combined_ns = 178.16` for this case. That is the mean cost of adding one source plus a quarter of the **mean** repair cost. Here are three ways to use those numbers.

| Question | Calculation | Result |
| --- | --- | ---: |
| How fast can this schedule accept sources? | 1,408 ÷ 178.16 | **7.90 GB/s** |
| How much repair payload does it generate? | 1,408 ÷ (4 × 178.16) | **1.98 GB/s** |
| How fast is the median emit call in isolation? | 1,408 ÷ 240 | **5.87 GB/s** |

A General repair for this test has 1,408 coded bytes and an eight-byte header. The rates above count payload. The last calculation is a latency conversion. It does not include the work of maintaining the window.

<details>
<summary>How does the cost change from 128 to 16,384 packets?</summary>

`W` is the window in packets. `c` is the number of sources per repair. A cadence of four adds 25% repair payload and ten adds 10%.

| W | c | Combined ns/source | Emit p50 ns | Emit p99 ns | Source GB/s | Repair GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 120.12 | 130 | 150 | 11.72 | 2.93 |
| 128 | 10 | 96.66 | 130 | 150 | 14.57 | 1.46 |
| 1,024 | 4 | 178.16 | 240 | 261 | 7.90 | 1.98 |
| 1,024 | 10 | 142.49 | 241 | 270 | 9.88 | 0.99 |
| 4,096 | 4 | 197.05 | 310 | 341 | 7.15 | 1.79 |
| 4,096 | 10 | 161.89 | 331 | 390 | 8.70 | 0.87 |
| 8,192 | 4 | 198.36 | 310 | 341 | 7.10 | 1.77 |
| 8,192 | 10 | 152.03 | 311 | 351 | 9.26 | 0.93 |
| 16,384 | 4 | 215.76 | 301 | 340 | 6.53 | 1.63 |
| 16,384 | 10 | 157.44 | 311 | 351 | 8.94 | 0.89 |

The [rolling encoder](codec_details.md#2-general-mode) reads summaries. Their number depends on the window range. Direct Cauchy repairs read the source packets. Budget separately for `SERVAL_TAIL`, narrow windows and repeated repairs at a fixed endpoint.

</details>

<details>
<summary>What changes with eight workers or 32 streams per worker?</summary>

At `W = 1,024` and `c = 4`, the rate estimate is `workers × 1,408 / combined_ns`. This uses the average operation costs in the CSV. The benchmark's separate `agg_gbs` timer includes wall-clock loop overhead.

| Workers | Streams each | Combined ns/source | Emit p50 ns | Emit p99 ns | Source GB/s | Repair GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 178.16 | 240 | 261 | 7.90 | 1.98 |
| 1 | 32 | 412.02 | 330 | 411 | 3.42 | 0.85 |
| 8 | 1 | 182.53 | 240 | 270 | 61.71 | 15.43 |
| 8 | 32 | 2,355.36 | 3,545 | 5,638 | 4.78 | 1.20 |

Rotating 32 workspaces per worker increases the working set substantially. In the eight-worker case the median emit call takes 3.545 µs. Use this row if your server switches between hundreds of streams.

</details>

### How does a full window compare with Siamese?

For `W = 1,024` and `c = 4`, the [separate Siamese run](results/competitors/siamese_progressive_fresh.csv) records 3.085 µs for the median call. Dividing by 0.240 µs gives **12.85×**. This ratio compares the cost of emitting a repair after the window fills. It says nothing about a whole application's speedup.

| W | c | Serval p50 µs | Siamese p50 µs | p50 ratio | Serval p99 µs | Siamese p99 µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 0.130 | 1.031 | 7.93× | 0.150 | 1.291 |
| 128 | 10 | 0.130 | 1.412 | 10.86× | 0.150 | 2.680 |
| 1,024 | 4 | 0.240 | 3.085 | 12.85× | 0.261 | 3.763 |
| 1,024 | 10 | 0.241 | 3.535 | 14.67× | 0.270 | 11.843 |
| 4,096 | 4 | 0.310 | 12.689 | 40.93× | 0.341 | 15.781 |
| 4,096 | 10 | 0.331 | 13.120 | 39.64× | 0.390 | 49.053 |

Only shared windows appear here. Siamese uses the AVX2 path recorded in its CSV. The two libraries have different update costs, repair laws and recovery limits. See the [comparison runs](results/competitors/SUMMARY.md) for burst timings and why you may see different numbers for Siamese in another file.

## What changes with the CPU?

![Rolling encode and incremental decode across six x86 SIMD paths and scalar, with external streaming comparisons](docs/charts/mode2_isa_and_competitors.png)

The left panels compare Serval backends on the same processor. The right panels use the [external streaming matrix](results/competitors/mode2_streaming.csv). Its 25% repair runs pair with 15% nominal source loss. Each encoder takes a different approach to maintaining its window.

At 1,024 packets the right panels show 7.90 GB/s encode and 4.78 GB/s decode for Serval, alongside 2.08 and 2.58 for Siamese. **The decode schedules differ.** Serval adapts its repair cadence to simulated losses. The external runs have their own trace lengths, cadence and timing boundaries. The SWiF-Codec 16,384-packet probe has no verified decode measurement.

<details>
<summary>Show the seven measured General backends</summary>

Encode and emit use `W = 1,024` and one repair per four sources. The next three columns show in-order decode at 5% nominal loss. The last two show 10% nominal loss with a reorder bound of 16. All rates are GB/s.

| Backend | Encode | Emit p50 ns | 128 | 1,024 | 4,096 | 1,024 reordered | 4,096 reordered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512+GFNI | 7.90 | 240 | 10.10 | 7.05 | 6.48 | 3.67 | 3.39 |
| AVX-512 | 5.40 | 351 | 8.78 | 5.57 | 5.06 | 3.06 | 2.78 |
| AVX2+GFNI | 5.81 | 310 | 8.44 | 5.60 | 5.11 | 3.11 | 2.85 |
| AVX2 | 3.29 | 511 | 6.72 | 3.87 | 3.49 | 2.30 | 2.13 |
| AVX-128 | 1.82 | 871 | 4.38 | 2.48 | 2.30 | 1.58 | 1.46 |
| SSSE3 | 1.60 | 1,002 | 3.55 | 2.25 | 2.12 | 1.44 | 1.33 |
| Scalar | 0.26 | 5,368 | 0.77 | 0.41 | 0.39 | 0.30 | 0.28 |

The AVX2+GFNI encoder is faster here than AVX-512 without GFNI. Vector width alone is a poor guide to cost. See [how the kernels work](simd_details.md) for the instruction and layout choices, including ARMv8.0-A NEON and WebAssembly SIMD128. This x86 run cannot tell you their speed.

</details>

## What does the decoder time?

The [benchmark](bench/bench_serval.cpp) times decoder calls, including feeding surviving originals, adding repairs and popping output. The 5% example processes 15 passes of 512 sources. Exactly 371 of 7,680 sources are lost. The same decoder time appears in both rates.

```math
\begin{aligned}
G_{\rm stream}&=\frac{7{,}680\cdot1{,}408}{t_{\rm dec}},\\
G_{\rm rebuilt}&=G_{\rm stream}\frac{371}{7{,}680}\\
&=10.0997\frac{371}{7{,}680}\\
&\approx 0.488\ {\rm GB/s}.
\end{aligned}
```

Here $`t_{\rm dec}`$ is in nanoseconds. For multiple workers the benchmark sums the longest worker time in each synchronized pass. Byte comparisons, sender work and network delay are outside this decoder timer.

![Measured loss and reorder costs, repair-call latency versus Siamese, and Tiny burst timings](docs/charts/v2_streaming_m2_r4_tiny.png)

A delayed packet can look missing until it arrives. At `W = 128` and 5% loss, allowing a lag of up to 16 source positions changes throughput from 10.10 to **5.92 GB/s**, even with the same loss draws. A repair may reconstruct an original before its delayed copy arrives.

<details>
<summary>Show in-order and reordered results for every tested loss rate through 25%</summary>

The stream and rebuilt columns use in-order delivery. The reordered column gives stream throughput. The last two columns time **one** repair ingestion call at the median, with and without jitter.

| W | Nominal loss | Actual loss | Stream GB/s | Rebuilt GB/s | Reordered GB/s | In order ns | Reordered ns |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 5% | 4.83% | 10.10 | 0.49 | 5.92 | 1062 | 1793 |
| 128 | 10% | 9.54% | 8.31 | 0.79 | 4.51 | 801 | 1412 |
| 128 | 15% | 13.98% | 6.95 | 0.97 | 3.75 | 701 | 1222 |
| 128 | 25% | 23.88% | 5.34 | 1.28 | 2.83 | 571 | 1012 |
| 1,024 | 5% | 5.03% | 7.05 | 0.35 | 4.82 | 1282 | 1783 |
| 1,024 | 10% | 10.03% | 5.71 | 0.57 | 3.67 | 1222 | 1553 |
| 1,024 | 15% | 15.02% | 4.78 | 0.72 | 3.03 | 1202 | 1543 |
| 1,024 | 25% | 25.07% | 3.81 | 0.95 | 2.34 | 941 | 1292 |
| 4,096 | 5% | 5.05% | 6.48 | 0.33 | 4.51 | 1512 | 2053 |
| 4,096 | 10% | 10.09% | 5.10 | 0.51 | 3.39 | 1492 | 1833 |
| 4,096 | 15% | 15.05% | 4.23 | 0.64 | 2.78 | 1392 | 1772 |
| 4,096 | 25% | 25.05% | 3.17 | 0.79 | 2.02 | 1151 | 1572 |
| 8,192 | 5% | 5.02% | 5.98 | 0.30 | 4.13 | 1763 | 2343 |
| 8,192 | 10% | 10.02% | 4.68 | 0.47 | 3.00 | 1682 | 2203 |
| 8,192 | 15% | 15.02% | 3.89 | 0.58 | 2.57 | 1523 | 1943 |
| 8,192 | 25% | 25.05% | 2.90 | 0.73 | 1.89 | 1262 | 1703 |

The in-order run uses default decoder limits. With jitter 16 the benchmark sets the decoder reorder allowance to 32. At `W = 128` the workspaces are 1,209,280 and 1,128,896 bytes respectively. At `W = 1,024` they are 2,925,888 and 2,880,320. The smaller second values come from explicitly setting that allowance.

</details>

<details>
<summary>What exactly does 99% loss mean here?</summary>

The source-loss test leaves the last 16 packets of each pass intact. A warm pass has `4W` sources. A cold pass has `W + 128` per stream with 32 streams per worker. At `W = 128` a 99% setting therefore loses **96.15%** in the one-worker warm run. All repair packets arrive.

For 5%, 10%, 15% and 25% loss the regular cadence is one repair per 12, 7, 5 and 3 sources, respectively. Four losses since the last emission can trigger two repairs early. Above 25% the test sends catch-up repairs when it observes loss, with an extra repair on a sixteenth-source boundary when emitting. It can also send final repairs.

This exercises the solver under abundant repair traffic. A blind sender with a 25% repair budget could never reconstruct 99% lost sources from that budget alone.

| W | Nominal loss | Workers | Streams each | Actual loss | Stream GB/s | Rebuilt GB/s | Decoder MiB each |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 99% | 1 | 1 | 96.15% | 3.61 | 3.47 | 0.79 |
| 1,024 | 99% | 1 | 1 | 98.68% | 2.35 | 2.32 | 8.44 |
| 4,096 | 99% | 1 | 1 | 98.93% | 1.75 | 1.73 | 83.54 |
| 8,192 | 99% | 1 | 1 | 98.95% | 1.52 | 1.50 | 302.33 |
| 128 | 10% | 1 | 32 | 9.35% | 7.48 | 0.70 | 1.15 |
| 128 | 99% | 1 | 32 | 92.81% | 2.10 | 1.95 | 0.79 |
| 1,024 | 10% | 1 | 32 | 9.86% | 3.33 | 0.33 | 2.79 |
| 128 | 10% | 8 | 1 | 9.64% | 57.71 | 5.56 | 1.15 |
| 128 | 99% | 8 | 1 | 95.92% | 29.17 | 27.98 | 0.79 |
| 1,024 | 10% | 8 | 1 | 9.97% | 21.60 | 2.15 | 2.79 |
| 128 | 10% | 8 | 32 | 9.37% | 14.16 | 1.33 | 1.15 |
| 128 | 99% | 8 | 32 | 92.81% | 9.00 | 8.35 | 0.79 |
| 1,024 | 10% | 8 | 32 | 9.86% | 6.22 | 0.61 | 2.79 |

For the 99% rows the benchmark sets `max_active_erasures = W`. This is why a large-window blackout test can use much more memory than typical in-order streaming. Use [`serval_plan`](code_math.md#where-do-the-bytes-go) with the limits you actually need.

</details>

## What if repairs get lost too?

The [symmetric-loss test](results/serval_symmetric_loss.csv) drops originals and repairs independently, including at the end of the stream. The sender follows a fixed schedule. At 5% loss it emits 10% inline repairs plus eight tail repairs per pass. At 10% it emits 20% plus twelve. All eight runs are warm and all 92,922 lost originals were recovered and checked.

The two drop columns count packets. The last four columns give **GB/s**. Encode counts source traffic, repair counts emitted coded payload, decode counts the whole source stream and rebuilt counts recovered source payload. Like the rolling table, this excludes the eight-byte repair header.

| W | Workers | Loss | Sources lost | Repairs lost | Encode | Repair | Decode | Rebuilt |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 5% | 370 | 47 | 9.68 | 1.12 | 6.89 | 0.33 |
| 128 | 1 | 10% | 769 | 175 | 7.84 | 1.75 | 5.25 | 0.53 |
| 1,024 | 1 | 5% | 2,962 | 344 | 7.19 | 0.73 | 4.89 | 0.24 |
| 1,024 | 1 | 10% | 6,045 | 1,241 | 5.75 | 1.17 | 3.84 | 0.38 |
| 128 | 8 | 5% | 3,031 | 335 | 75.15 | 8.66 | 51.22 | 2.53 |
| 128 | 8 | 10% | 6,133 | 1,322 | 60.54 | 13.48 | 38.87 | 3.88 |
| 1,024 | 8 | 5% | 24,473 | 2,527 | 21.94 | 2.23 | 18.36 | 0.91 |
| 1,024 | 8 | 10% | 49,139 | 9,948 | 18.74 | 3.80 | 15.05 | 1.50 |

<details>
<summary>How can every packet come back if a row lost rank?</summary>

Look at the eight-worker, 128-packet, 10% case. Of 13,680 emitted repairs, 1,322 were lost and 12,358 arrived. The decoder reported 6,225 dependent repairs. A dependent repair often arrives when every source it covers is already known.

The harness increments `rank_collisions` when a dependent repair arrives while a dropped source in its window remains unpopped. It counted **one** here. Later equations still recovered all 6,133 losses. Recovery in these trials is an observation. See the [guarantees](math.md) for what holds over every loss pattern meeting the stated conditions.

The [throughput reporting helper](bench/scripts/report_output_throughput.py) requires zero collisions and stops on this row. Its self-test also expects a different stored decoder rate. Use the symmetric CSV directly. The source-only tables above use the helper's `exact_m2_loss_counts` with seed `0x53455256414C3030`, two warm-up passes and 15 timed passes.

</details>

## What does a 67-byte repair cost?

The Tiny benchmark repeats the payload lengths 0, 17, 32, 63 and 64 at `W = 64`. After ten intact packets it drops a burst of one, two or three sources and sends as many repairs as losses. A repair always occupies 67 bytes. At a 110 ns median, that is 0.61 GB/s of frame bytes during the emit call.

Each cell reads left to right for **one / two / three losses**. Ingestion measures a single repair, so 221 ns is not the elapsed time to recover a three-packet burst.

| Backend | Emit p50 ns | Emit p99 ns | Ingest p50 ns |
| --- | ---: | ---: | ---: |
| AVX-512+GFNI | 110 / 110 / 110 | 130 / 150 / 160 | 160 / 210 / 221 |
| AVX-512 | 240 / 240 / 240 | 251 / 261 / 280 | 300 / 351 / 390 |
| AVX2+GFNI | 140 / 140 / 140 | 151 / 170 / 181 | 190 / 230 / 251 |
| AVX2 | 231 / 231 / 240 | 251 / 260 / 281 | 300 / 341 / 371 |
| SSSE3 | 311 / 311 / 310 | 330 / 341 / 360 | 370 / 430 / 441 |
| Scalar | 1,262 / 1,262 / 1,262 | 1,362 / 1,312 / 1,302 | 1,342 / 1,382 / 1,402 |

The [Tiny rows](results/serval_v2_benchmarks.csv) give 4,544 bytes of encoder workspace plus 25,728 for the decoder, **29.56 KiB** together. This is one configured pair. For transport overhead on a 64-byte update, see [the UDP example](simulations/README.md#which-bytes-cross-the-socket).

## How many streams can share a worker?

A relay here rebuilds missing packets, puts them back in order and generates new repairs for the outbound stream. Every group contains 24 sources, 20,570 media bytes and four repairs. The test drops three packets on input. With a window of 128, Priority requests a span of 24 and starts with one HIGH-only repair.

![Single-worker backend means and multi-worker encode and relay throughput with 95% intervals](docs/charts/serval_uep_throughput.png)

The [scaling run](simulations/uep_eval/results/r4_stage1_sfu_multistream.csv) gives these **mean media rates in GB/s** for the byte-field Priority schedule. Warm uses one stream per worker. Cold rotates 32. At 16 workers those columns represent 16 and 512 concurrent streams.

| Workers | Encode warm | Encode cold | Relay warm | Relay cold |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16.92 | 15.84 | 3.27 | 3.70 |
| 2 | 34.88 | 20.52 | 6.63 | 5.36 |
| 4 | 70.61 | 26.39 | 13.08 | 8.18 |
| 8 | 139.56 | 27.36 | 23.34 | 11.35 |
| 16 | 236.66 | 41.62 | 43.27 | 18.70 |

<details>
<summary>How do mean, median, wire rate and latency fit together?</summary>

With 16 workers and one stream each, mean encode throughput is **236.66 GB/s**. The median is **247.70 GB/s**. The chart plots means and 95% confidence intervals. The table below uses medians for the three rates. Latency covers a **group of 24 packets** in a separate timing pass.

| Streams total | Operation | Media GB/s | Rebuilt GB/s | Wire GB/s | p50 µs | p99 µs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Encode | 247.70 | 0.00 | 309.42 | 1.282 | 1.432 |
| 16 | Decode | 58.45 | 8.84 | 64.09 | 5.619 | 6.490 |
| 16 | Relay | 43.47 | 6.58 | 54.30 | 7.260 | 8.613 |
| 128 | Encode | 73.19 | 0.00 | 91.42 | 1.372 | 1.542 |
| 128 | Decode | 45.29 | 6.85 | 49.66 | 5.949 | 6.911 |
| 128 | Relay | 22.83 | 3.45 | 28.51 | 8.322 | 10.135 |
| 512 | Encode | 40.34 | 0.00 | 50.39 | 3.165 | 5.087 |
| 512 | Decode | 37.78 | 5.72 | 41.42 | 10.065 | 12.518 |
| 512 | Relay | 19.13 | 2.89 | 23.89 | 19.339 | 30.546 |

Wire counts simulated outbound bytes for encode and relay, inbound bytes for decode. A relay row includes outgoing sources and repairs. The recovered rate uses the lost fraction by **bytes**. Three missing packets out of 24 represent an average of 3,112.5 of the 20,570 media bytes.

For this schedule the driver uses `max_active_erasures = 32` and `reorder_packets = 16`. One encoder needs 168,768 bytes and one decoder 410,880. The [relay driver](simulations/uep_eval/serval_uep_sfu_bench.cpp) also allocates a second encoder and application buffers.

</details>

<details>
<summary>How do field width and repair scope change encode speed?</summary>

These **one-worker means** come from the separate [backend run](simulations/uep_eval/results/r4_stage3_multi_isa_sr_ab.csv). It includes AVX-128 in addition to the six backends plotted above. The first two columns compare one HIGH-only then three unrestricted repairs against four unrestricted repairs. The 16-bit case starts with HIGH too.

| Backend | Priority 8 HIGH first | Priority 8 full | Priority 16 | General media | General padded |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512+GFNI | 18.21 | 19.47 | 16.25 | 6.50 | 8.99 |
| AVX-512 | 13.43 | 14.36 | 12.27 | 6.43 | 9.01 |
| AVX2+GFNI | 15.70 | 17.39 | 12.22 | 5.51 | 7.70 |
| AVX2 | 11.38 | 12.19 | 7.57 | 2.64 | 3.73 |
| AVX-128 | 7.34 | 8.28 | 4.56 | 2.26 | 3.14 |
| SSSE3 | 6.80 | 7.09 | 3.99 | 1.85 | 2.61 |
| Scalar | 2.00 | 1.92 | 0.78 | 0.45 | 0.63 |

Both General columns process 24 fixed 1,204-byte sources. The first credits only media, the second credits all 28,896 padded bytes. The two rows are timed separately. The field labels in the chart identify benchmark configurations. The [Priority chapter](docs/math/03-priority.md) gives the actual row formulas, including the special 128-packet construction.

</details>

## Can the viewer keep watching?

A 60 fps video can freeze even after the network starts delivering every new packet. The decoder still needs the picture those packets reference. Here a **reference-chain freeze** lasts until a playable reference restores the chain. **Display freeze** counts every unplayable display tick, including a missing disposable picture.

![Playable base-layer frames and reference-chain freeze across feedback timings, under the recorded 1.25× budget](docs/charts/serval_uep_video_protection.png)

The [video results](simulations/uep_eval/results/r4_stage2_full_shootout_summary.csv) use 24 held-out three-layer traces, 25% extra wire budget and modeled playout. At **100 ms deadline and 60 ms RTT**, the Priority schedule below can spend part of that budget on feedback and resends. The R4 row sends no resends. Each row covers 768 trials. Freeze is in seconds per minute and resends are totals.

| Schedule | Playable base | Playable all | Reference freeze | Display freeze | Resends |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal protection (R4) | 79.53% | 76.43% | 13.52 | 14.14 | 0 |
| Tuned expanding-window RS | 86.61% | 82.85% | 9.52 | 10.29 | 0 |
| Time-paced expanding-window RS | 87.04% | 83.10% | 9.34 | 10.14 | 0 |
| Time-paced RS with NACK | 87.29% | 82.13% | 9.73 | 10.72 | 112,412 |
| Priority, wider field experiment | 87.59% | 83.32% | 8.65 | 10.01 | 110,369 |
| Priority, byte field with Schur elimination | 87.75% | 83.48% | 8.55 | 9.91 | 110,396 |

**These are measurements of particular schedules and framing assumptions.** The saved comparison budgets a 16-byte Priority header. The library's [Priority header](code_math.md#priority) is 20 bytes. The [trace guide](simulations/uep_eval/README.md) shows how to measure the current build and how the simulation charges source framing, repairs, NACKs, picture loss indications and resends.

<details>
<summary>What if a round trip takes longer than the deadline?</summary>

The byte-field Priority schedule disables resends when the remaining time after RTT and a 5.5 ms margin is nonpositive. Here are its five closed-loop cases.

| Deadline ms | RTT ms | Playable base | Reference s/min | Display s/min | Resends |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 33.3 | 60 | 89.93% | 7.71 | 8.87 | 0 |
| 50 | 20 | 90.68% | 7.10 | 8.69 | 93,853 |
| 50 | 60 | 85.91% | 9.85 | 11.02 | 0 |
| 50 | 120 | 85.52% | 10.09 | 11.24 | 0 |
| 100 | 60 | 87.75% | 8.55 | 9.91 | 110,396 |

There is no universal winner. At a 50 ms deadline and 60 ms RTT, time-paced expanding-window Reed–Solomon records **10.87 s/min** of display freeze against **11.02** for Priority. The chart's right panel uses reference freeze, where the same rows give 9.86 and 9.85 s/min.

The open-loop 50 ms case uses six channels and 1,152 trials per bar. Closed loop uses four channels. Comparing those bars changes both the controller and the channel mix.

</details>

## How do I repeat a measurement?

Start at the root of a Linux checkout. Use an idle machine and choose an allowed physical CPU. Replace CPU 2 below if your affinity mask excludes it. `--isa auto` selects the host path. For the x86 numbers above use `--isa avx512_gfni` on a supporting host.

```bash
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
  -DSERVAL_BUILD_TESTS=OFF -DSERVAL_BUILD_BENCHMARKS=ON
cmake --build build-bench --parallel

taskset -c 2 ./build-bench/bench_serval --suite r4 --isa auto \
  --w 1024 --s 1408 --cadence 4 --warmup 2 --reps 15
taskset -c 2 ./build-bench/bench_serval --suite m2 --isa auto \
  --w 128 --s 1408 --loss 5 --reorder 0 --warmup 2 --reps 15
taskset -c 2 ./build-bench/bench_serval --suite t32 --isa auto \
  --w 64 --s 64 --burst 3 --warmup 2 --reps 15
```

These suites print one result line per case. Check `verified=1`. Specify `--warmup` and `--reps` explicitly for M2-DEC. Omitting them gives zero warm-up passes and one timed pass for that suite. For a cold run add `--cold`. To run eight workers use `--threads 8` and a CPU mask with eight available cores.

<details>
<summary>How do I write a symmetric-loss CSV or redraw the four charts?</summary>

Leaving both `--w` and `--loss` unspecified in the symmetric suite selects the two window sizes and both loss rates. These commands write to the build directory. The chart scripts read the **committed** measurements by default and need Python, NumPy and Matplotlib.

```bash
taskset -c 2 ./build-bench/bench_serval --suite sym --isa auto \
  --threads 1 --csv-out build-bench/sym.csv
taskset -c 0-7 ./build-bench/bench_serval --suite sym --isa auto \
  --threads 8 --csv-append build-bench/sym.csv

python3 -B -W error::UserWarning bench/scripts/plot_benchmarks.py \
  --out-dir build-bench/charts
python3 -B -W error::UserWarning bench/scripts/plot_uep_benchmarks.py \
  --out-dir build-bench/charts
```

</details>

For CPU and compiler provenance, see the [comparison environment](results/competitors/environment.txt) and [relay host](simulations/uep_eval/results/uep_throughput_host.txt). The [video and relay instructions](simulations/uep_eval/README.md) and [external harness](bench/competitors/README.md) use different binaries. Compare like workloads before choosing a [window, mode and repair schedule](docs/USAGE.md).
