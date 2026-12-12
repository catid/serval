# Serval Real-UDP Simulation Scenario Report

- **Host:** `x86_64` / `Linux 6.8.0-151-generic`
- **Suite:** `all` (`17` scenarios, base seed `20260401`, order `fixed`, repeats `1`)
- **Transport:** Real Linux `AF_INET` / `SOCK_DGRAM` loopback UDP (`127.0.0.1` ephemeral ports, `kernel_udp_drops == 0` verified)
- **Note on `M2-R` / `relative_f2 (F2) + 24 B auth*`:** `relative` (`M2-R`, 5/7 B) and `relative_f2` (`StreamRelativeFrame` F2, 2 B source / 5–7 B repair, span < 32,768) wrap each UDP datagram in an explicit 24 B authenticated transport envelope (`8 B dseq + 8 B anchor + 8 B HMAC-SHA256` with an OS CSPRNG key and sliding replay window, charged to `total_udp_wire_bytes`); `compact` (`M2-Var`) and `short` (`M2-Short`) are 100% stateless over bare UDP.

### Use Case 1a: WAN File Transfer (K=1024, S=1408 B, 5% random loss + 5% reorder)

4 blocks (~5.5 MiB) over lossy, reordered WAN UDP.

| Codec / Variant | Status | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (compact M1-Var) | ok | 0.00 | 8.13% | 76.7 MB/s | 511.2 MB/s | 251.7 / 381.3 us | YES |
| Serval (legacy16) | ok | 0.00 | 8.76% | 81.9 MB/s | 513.5 MB/s | 287.2 / 491.7 us | YES |
| Serval (session6) | ok | 0.00 | 8.02% | 79.1 MB/s | 513.3 MB/s | 269.8 / 425.7 us | YES |
| Wirehair V1 | ok | 0.00 | 8.13% | 77.3 MB/s | 354.3 MB/s | 577.0 / 792.3 us | YES |
| Wirehair V2 | ok | 0.00 | 8.13% | 72.2 MB/s | 307.5 MB/s | 1092.7 / 1205.8 us | YES |
| RaptorQ (RFC 6330) | ok | 0.00 | 8.13% | 72.4 MB/s | 313.9 MB/s | 1462.6 / 1755.8 us | YES |

### Use Case 1b: Bursty Wi-Fi File Transfer (K=1024, S=1408 B, Gilbert 10% loss, burst=6)

4 blocks over correlated Wi-Fi burst loss + jitter.

| Codec / Variant | Status | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (compact M1-Var) | ok | 0.00 | 17.49% | 80.5 MB/s | 470.1 MB/s | 337.0 / 599.8 us | YES |
| Wirehair V1 | ok | 0.00 | 17.49% | 74.4 MB/s | 352.8 MB/s | 450.2 / 931.4 us | YES |
| Wirehair V2 | ok | 0.00 | 17.49% | 72.7 MB/s | 315.2 MB/s | 1005.6 / 1324.2 us | YES |
| RaptorQ (RFC 6330) | ok | 0.00 | 17.49% | 72.8 MB/s | 296.4 MB/s | 1719.2 / 1960.8 us | YES |

### Use Case 1c: Large-Block Heavy Loss (K=4096, S=1408 B, 30% random loss)

2 large 5.5 MiB blocks under severe 30% packet loss.

| Codec / Variant | Status | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (compact M1-Var) | ok | 0.00 | 46.82% | 77.0 MB/s | 377.3 MB/s | 2651.1 / 2898.8 us | YES |
| Wirehair V1 | ok | 0.00 | 46.82% | 73.1 MB/s | 289.4 MB/s | 3381.6 / 3973.8 us | YES |
| Wirehair V2 | ok | 0.00 | 46.82% | 75.7 MB/s | 317.9 MB/s | 4044.0 / 4374.3 us | YES |
| RaptorQ (RFC 6330) | ok | 0.00 | 46.82% | 72.5 MB/s | 257.4 MB/s | 7721.1 / 8190.3 us | YES |

### Use Case 1d (Wave D 7.4a): Single-Packet Corruption Catch via K+1 Syndrome Check (K=1024, S=1408 B)

4 blocks over 5% loss + 5% reordered WAN UDP; Serval verifies the (K+1)-th UDP packet via FountainDecoder::verify_extra_packet() and catches an injected 1-bit payload flip per block with zero wire-format changes, benchmarked alongside fair baselines without K+1 syndrome verification.

| Codec / Variant | Status | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | 7.4a Verify / Flips Caught | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Serval (Wave D 7.4a K+1 verify + bitflip catch) | ok | 0.00 | 8.08% | 80.4 MB/s | 552.9 MB/s | 139.6 / 265.6 us | 4/4 (30.2 us; flips 4/4) | YES |
| Serval (compact M1-Var baseline) | ok | 0.00 | 7.98% | 80.3 MB/s | 553.8 MB/s | 139.1 / 361.1 us | — | YES |
| Wirehair V1 | ok | 0.00 | 7.98% | 75.3 MB/s | 368.6 MB/s | 434.4 / 679.3 us | — | YES |
| Wirehair V2 | ok | 0.00 | 7.98% | 75.7 MB/s | 331.3 MB/s | 935.8 / 1149.4 us | — | YES |
| RaptorQ (RFC 6330) | ok | 0.00 | 7.98% | 72.2 MB/s | 308.8 MB/s | 1629.0 / 1896.8 us | — | YES |

### Use Case 2a: Optical Data Diode Staggered Joins (K=1024, S=1408 B, joins 0/200/500 ms)

3 asynchronous receivers joining a 100 Mbps one-way UDP carousel at 0, 200, and 500 ms with 5% loss.

| Codec / Variant | Status | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Avg Extra Pkts | RX Wire Ovh | Emit p50 / p999 / max (us) | Solve p50 (us) | Exact |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (compact M1-Var) | ok | 3/3 | 1024..6480 | 118.3 / 123.3 / 124.7 | 0.00 | 2.49% | 0.15 / 46.7 / 243.8 | 393.0 | YES |
| Wirehair V1 | ok | 3/3 | 1024..6480 | 118.3 / 123.3 / 124.7 | 0.00 | 2.49% | 0.26 / 1.5 / 3.7 | 799.6 | YES |
| Wirehair V2 | ok | 3/3 | 1024..6480 | 118.3 / 123.3 / 124.7 | 0.00 | 2.49% | 0.29 / 1.4 / 2.0 | 1206.1 | YES |
| RaptorQ (RFC 6330) | ok | 3/3 | 1024..6480 | 118.3 / 123.3 / 124.7 | 0.00 | 2.49% | 0.46 / 1.7 / 4.9 | 1715.9 | YES |

### Use Case 2b: Mid-Carousel High-Offset Sample (start_repair_id=1,000,000, joins 0/200 ms)

Short sample from a fresh encoder starting at repair offset 1,000,000 (first packet ID 1,001,024; ~116 s offset at 100 Mbps, 5% loss).

| Codec / Variant | Status | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Avg Extra Pkts | RX Wire Ovh | Emit p50 / p999 / max (us) | Solve p50 (us) | Exact |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (compact M1-Var) | ok | 2/2 | 1001024..1003881 | 118.4 / 124.9 | 0.00 | 2.56% | 0.17 / 34.1 / 556.7 | 471.4 | YES |
| Wirehair V1 | ok | 2/2 | 1001024..1003881 | 118.4 / 124.9 | 0.00 | 2.56% | 0.25 / 1.4 / 2.1 | 750.1 | YES |
| Wirehair V2 | ok | 2/2 | 1001024..1003881 | 118.4 / 124.9 | 0.00 | 2.56% | 0.29 / 1.4 / 1.9 | 1212.2 | YES |
| RaptorQ (RFC 6330) | ok | 2/2 | 1001024..1003881 | 118.4 / 124.9 | 0.00 | 2.56% | 0.65 / 6.3 / 262.6 | 2375.2 | YES |

### Use Case 2c: Deep-Offset Horizon Sample (start_repair_id=4,000,000,000 — beyond RaptorQ 2^24)

Short high-offset sample starting at repair offset 4,000,000,000 (first packet ID 4,000,001,024; 5% loss), past RaptorQ's RFC 6330 24-bit ESI cap; Serval's full 2^32 exact-MDS horizon follows from its GF(2^32) domain.

| Codec / Variant | Status | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Avg Extra Pkts | RX Wire Ovh | Emit p50 / p999 / max (us) | Solve p50 (us) | Exact |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (compact M1-Var) | ok | 2/2 | 4000001024..4000003877 | 118.9 / 124.7 | 0.00 | 2.63% | 0.18 / 37.5 / 446.6 | 516.0 | YES |
| Wirehair V1 | ok | 2/2 | 4000001024..4000003877 | 118.9 / 124.7 | 0.00 | 2.63% | 0.24 / 1.4 / 2.5 | 797.4 | YES |
| Wirehair V2 | ok | 2/2 | 4000001024..4000003877 | 118.9 / 124.7 | 0.00 | 2.63% | 0.28 / 1.9 / 3.4 | 1208.3 | YES |
| RaptorQ (RFC 6330) | `unsupported_horizon` (RaptorQ RFC 6330 24-bit ESI wall exceeded (re...) | — | — | — | — | — | — | — | — |

### Use Case 2d (Wave D F3-Alt): Epoch-Boundary Carousel Emit Tail Latency (K=16384, S=1408 B, crosses 65,536)

2 staggered receivers (0 / 400 ms) on a 1 Gbps one-way carousel starting at repair offset 0 (packet ID 16,384 -> crosses Epoch 0/1 boundary at 65,536 with rx1 epoch-straddling under 5% loss), comparing Serval opt-in F3-Alt incremental epoch rebase vs. default rebase and Wirehair V1/V2 + RaptorQ.

| Codec / Variant | Status | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Avg Extra Pkts | RX Wire Ovh | Emit p50 / p999 / max (us) | Epoch-Xing Max (us) | Solve p50 (us) | Exact |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (Wave D F3-Alt inc_rebase) | ok | 2/2 | 16384..68342 | 197.9 / 199.3 | 0.00 | 2.49% | 0.19 / 48.0 / 2577.4 | 20.6 | 10313.9 | YES |
| Serval (default rebase) | ok | 2/2 | 16384..68342 | 197.9 / 199.3 | 0.00 | 2.49% | 0.16 / 14.3 / 5333.1 | 5333.1 | 9933.4 | YES |
| Wirehair V1 | ok | 2/2 | 16384..68342 | 197.9 / 199.3 | 0.00 | 2.49% | 0.35 / 5.6 / 24.9 | 0.4 | 27567.4 | YES |
| Wirehair V2 | ok | 2/2 | 16384..68342 | 197.9 / 199.3 | 0.00 | 2.49% | 0.35 / 4.8 / 10.9 | 0.4 | 23040.6 | YES |
| RaptorQ (RFC 6330) | ok | 2/2 | 16384..68342 | 197.9 / 199.3 | 0.00 | 2.49% | 0.75 / 4.2 / 278.8 | 0.6 | 46497.3 | YES |

### Use Case 3a: 60 fps 25 Mbps Live Video over Bursty Wi-Fi (W=1024, r=0.25, Gilbert 5% burst=5)

3 s (180 frames, S=1200 B) over Gilbert-Elliott Wi-Fi loss + 3 ms jitter + 5% reorder.

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recov | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Uncond. CDF <=50/200/500ms | Emit Repair p99 | Header (src/rep) | Total Wire Ovh | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (compact M2-Var) | ok | 41.67% -> 0.00% | — | 64.56 ms (180/180) | 64.56 ms | 98.3 / 100.0 / 100.0% | 4.81 us | 5.0 / 8.0 B | 28.50% | YES |
| Serval GF16 (legacy32) | ok | 41.67% -> 0.00% | — | 64.56 ms (180/180) | 64.56 ms | 98.3 / 100.0 / 100.0% | 4.93 us | 9.0 / 33.0 B | 29.35% | YES |
| Serval GF16 (relative M2-R + 24 B auth*) | ok | 41.67% -> 0.00% | — | 64.56 ms (180/180) | 64.56 ms | 98.3 / 100.0 / 100.0% | 8.28 us | 5.0 / 7.0 B | 30.98% | YES |
| Serval GF16 (relative_f2 F2 + 24 B auth*) | ok | 41.67% -> 0.00% | — | 64.56 ms (180/180) | 64.56 ms | 98.3 / 100.0 / 100.0% | 7.86 us | 2.0 / 6.0 B | 30.71% | YES |
| Serval GF32 (compact M2-Var) | ok | 41.67% -> 0.00% | — | 64.57 ms (180/180) | 64.57 ms | 98.3 / 100.0 / 100.0% | 5.60 us | 5.0 / 9.0 B | 28.52% | YES |
| Siamese (native compact varint) | ok | 41.67% -> 0.00% | — | 64.74 ms (180/180) | 64.74 ms | 98.3 / 100.0 / 100.0% | 3.81 us | 3.0 / 9.0 B | 28.35% | YES |
| CauchyCaterpillar (native compact LEB128) | `unsupported_w` (CauchyCaterpillar (ccat) supports W in [1, 192]) | — | — | — | — | — | — | — | — | — |

### Use Case 3b: 120 fps Low-Latency Video (W=128, r=0.25, Gilbert 4% burst=3 — all 3 codecs)

2 s (240 frames, 15 Mbps, S=1200 B) at W=128 where Serval, Siamese, and CCat all compete head-to-head.

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recov | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Uncond. CDF <=50/200/500ms | Emit Repair p99 | Header (src/rep) | Total Wire Ovh | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (compact M2-Var) | ok | 16.25% -> 0.00% | — | 32.08 ms (240/240) | 32.08 ms | 100.0 / 100.0 / 100.0% | 4.86 us | 5.0 / 8.0 B | 28.49% | YES |
| Serval GF16 (short M2-Short) | ok | 16.25% -> 0.00% | — | 32.07 ms (240/240) | 32.07 ms | 100.0 / 100.0 / 100.0% | 2.54 us | 2.9 / 6.0 B | 28.28% | YES |
| Serval GF16 (relative M2-R + 24 B auth*) | ok | 16.25% -> 0.00% | — | 32.07 ms (240/240) | 32.07 ms | 100.0 / 100.0 / 100.0% | 2.42 us | 5.0 / 7.0 B | 30.97% | YES |
| Serval GF16 (relative_f2 F2 + 24 B auth*) | ok | 16.25% -> 0.00% | — | 32.07 ms (240/240) | 32.07 ms | 100.0 / 100.0 / 100.0% | 4.81 us | 2.0 / 5.0 B | 30.68% | YES |
| Siamese (native compact varint) | ok | 16.25% -> 0.00% | — | 32.09 ms (240/240) | 32.09 ms | 100.0 / 100.0 / 100.0% | 1.44 us | 3.0 / 8.9 B | 28.34% | YES |
| CauchyCaterpillar (native compact LEB128) | ok | 16.25% -> 0.00% | — | 32.10 ms (240/240) | 32.10 ms | 100.0 / 100.0 / 100.0% | 6.41 us | 3.0 / 5.9 B | 28.28% | YES |

### Use Case 3c: 60 fps Video + Deterministic E=128 Blackout (W=1024, r=0.25)

2.5 s (150 frames, 25 Mbps) with a 128-datagram RF fade blackout at TX packet 500 (within Siamese E<=255).

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recov | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Uncond. CDF <=50/200/500ms | Emit Repair p99 | Header (src/rep) | Total Wire Ovh | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (compact M2-Var) | ok | 2.00% -> 0.00% | 100.0% | 179.91 ms (150/150) | 179.91 ms | 98.0 / 99.3 / 100.0% | 4.95 us | 5.0 / 8.0 B | 28.49% | YES |
| Siamese (native compact varint) | ok | 2.00% -> 0.00% | 100.0% | 180.41 ms (150/150) | 180.41 ms | 98.0 / 99.3 / 100.0% | 3.56 us | 3.0 / 9.0 B | 28.34% | YES |
| CauchyCaterpillar (native compact LEB128) | `unsupported_w` (CauchyCaterpillar (ccat) supports W in [1, 192]) | — | — | — | — | — | — | — | — | — |

### Use Case 3d: 60 fps Video + Severe E=512 Blackout (W=4096, r=0.25 — past Siamese E<=255)

5 s (300 frames, 25 Mbps) with a 512-datagram (~410 source pkts) blackout at TX packet 500.

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recov | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Uncond. CDF <=50/200/500ms | Emit Repair p99 | Header (src/rep) | Total Wire Ovh | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (compact M2-Var) | ok | 3.33% -> 0.00% | 100.0% | 754.97 ms (300/300) | 754.97 ms | 96.7 / 96.7 / 96.7% | 13.47 us | 5.0 / 8.0 B | 28.50% | YES |
| Serval GF32 (compact M2-Var) | ok | 3.33% -> 0.00% | 100.0% | 755.03 ms (300/300) | 755.03 ms | 96.7 / 96.7 / 96.7% | 20.35 us | 5.0 / 9.0 B | 28.52% | YES |
| Siamese (native compact varint) | ok | 3.33% -> 3.33% | 0.0% | 13.18 ms (290/300) | inf | 96.7 / 96.7 / 96.7% | 12.74 us | 3.0 / 9.0 B | 28.35% | YES |
| CauchyCaterpillar (native compact LEB128) | `unsupported_w` (CauchyCaterpillar (ccat) supports W in [1, 192]) | — | — | — | — | — | — | — | — | — |

### Use Case 3e: Live Video Viewer Late-Join (+1000 ms join delay, Gilbert 5% loss, W=1024)

Viewer tunes into an in-progress 60 fps live stream 1 second late over bursty Wi-Fi.

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recov | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Uncond. CDF <=50/200/500ms | Emit Repair p99 | Header (src/rep) | Total Wire Ovh | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (compact M2-Var) | ok | 54.17% -> 0.00% | — | 479.71 ms (120/120) | 479.71 ms | 85.8 / 91.7 / 99.2% | 8.01 us | 5.0 / 8.0 B | 28.50% | YES |
| Serval GF16 (relative M2-R + 24 B auth*) | ok | 54.17% -> 0.00% | — | 479.67 ms (120/120) | 479.67 ms | 85.8 / 91.7 / 99.2% | 8.03 us | 5.0 / 7.0 B | 30.98% | YES |
| Siamese (native compact varint) | ok | 54.17% -> 54.17% | — | 13.02 ms (55/120) | inf | 45.8 / 45.8 / 45.8% | 3.18 us | 3.0 / 9.0 B | 28.35% | YES |

### Use Case 3f (Wave D 4B.1/4B.2/4B.4): Extreme 2,048-Datagram Blackout (1,280 source erasures, ~5x Siamese E<=255 limit)

4 s (240 frames, 60 fps, 25 Mbps, S=1200 B, W=4096, r=0.60) with a 2,048-datagram blackout (1,280 source erasures, ~5x Siamese's E<=255 simultaneous source-erasure cap) exercising Wave D Mode 2 big-burst batched elimination (4B.1/4B.2/4B.4) with default trust-transport (verify_wire_consistency=false).

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recov | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Uncond. CDF <=50/200/500ms | Emit Repair p99 | Header (src/rep) | Total Wire Ovh | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (compact M2-Var) | ok | 12.92% -> 0.00% | 100.0% | 1281.91 ms (240/240) | 1281.91 ms | 87.1 / 87.1 / 87.1% | 10.41 us | 5.0 / 8.0 B | 64.54% | YES |
| Serval GF32 (compact M2-Var) | ok | 12.92% -> 0.00% | 100.0% | 1282.29 ms (240/240) | 1282.29 ms | 87.1 / 87.1 / 87.1% | 11.69 us | 5.0 / 9.0 B | 64.59% | YES |
| Siamese (native compact varint) | ok | 12.92% -> 12.92% | 0.0% | 13.18 ms (209/240) | inf | 87.1 / 87.1 / 87.1% | 12.89 us | 3.0 / 9.0 B | 64.43% | YES |
| CauchyCaterpillar (native compact LEB128) | `unsupported_w` (CauchyCaterpillar (ccat) supports W in [1, 192]) | — | — | — | — | — | — | — | — | — |

### Use Case 4a: 50 Hz Opus VoIP (S=64 B, W=64, r=0.25, 50 ms deadline, Gilbert 5% burst=2.5)

1000 voice frames (20 s virtual) over lossy mobile/Wi-Fi link (5 ms base delay + 3 ms jitter).

| Codec / Variant | Status | Raw -> Post-FEC Loss | Raw -> Post-FEC Deadline Hit | FEC Recov p99 | Header (src/rep) | Codec Hdr Ovh | Total Wire Ovh | Wire kbps | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (legacy32) | ok | 5.70% -> 0.00% | 94.30% -> 94.70% | 447.36 ms | 9.0 / 33.0 B | 26.95% | 106.64% | 53.0 | YES |
| Serval GF16 (compact M2-Var) | ok | 5.70% -> 0.00% | 94.30% -> 94.70% | 447.36 ms | 5.0 / 8.0 B | 10.94% | 90.62% | 48.8 | YES |
| Serval GF16 (short M2-Short) | ok | 5.70% -> 0.00% | 94.30% -> 94.70% | 447.36 ms | 2.7 / 6.0 B | 6.63% | 86.32% | 47.7 | YES |
| Serval GF16 (relative M2-R + 24 B auth*) | ok | 5.70% -> 0.00% | 94.30% -> 94.70% | 447.36 ms | 5.0 / 7.0 B | 10.55% | 137.11% | 60.8 | YES |
| Serval GF16 (relative_f2 F2 + 24 B auth*) | ok | 5.70% -> 0.00% | 94.30% -> 94.70% | 447.36 ms | 2.0 / 5.0 B | 5.08% | 131.64% | 59.4 | YES |
| Siamese (native compact varint) | ok | 5.70% -> 0.00% | 94.30% -> 94.70% | 447.36 ms | 2.9 / 6.8 B | 7.15% | 86.84% | 47.9 | YES |
| CauchyCaterpillar (native compact LEB128) | ok | 5.70% -> 0.00% | 94.30% -> 94.70% | 447.36 ms | 2.9 / 5.8 B | 6.76% | 86.45% | 47.8 | YES |

### Use Case 4b: 128 Hz Competitive FPS Game State (S=64 B, W=64, r=0.25, 20 ms deadline)

2000 tiny 64 B ticks over 3% Gilbert loss (burst=2) + 4 ms delay + 2 ms jitter.

| Codec / Variant | Status | Raw -> Post-FEC Loss | Raw -> Post-FEC Deadline Hit | FEC Recov p99 | Header (src/rep) | Codec Hdr Ovh | Total Wire Ovh | Wire kbps | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (legacy32) | ok | 2.55% -> 0.00% | 97.45% -> 98.10% | 273.91 ms | 9.0 / 33.0 B | 26.95% | 106.64% | 135.5 | YES |
| Serval GF16 (compact M2-Var) | ok | 2.55% -> 0.00% | 97.45% -> 98.10% | 273.91 ms | 5.0 / 8.0 B | 10.94% | 90.62% | 125.0 | YES |
| Serval GF16 (short M2-Short) | ok | 2.55% -> 0.00% | 97.45% -> 98.10% | 273.91 ms | 2.9 / 6.0 B | 6.83% | 86.52% | 122.3 | YES |
| Serval GF16 (relative M2-R + 24 B auth*) | ok | 2.55% -> 0.00% | 97.45% -> 98.10% | 273.91 ms | 5.0 / 7.0 B | 10.55% | 137.11% | 155.5 | YES |
| Serval GF16 (relative_f2 F2 + 24 B auth*) | ok | 2.55% -> 0.00% | 97.45% -> 98.10% | 273.92 ms | 2.0 / 5.0 B | 5.08% | 131.64% | 151.9 | YES |
| Siamese (native compact varint) | ok | 2.55% -> 0.00% | 97.45% -> 98.10% | 273.91 ms | 2.9 / 6.9 B | 7.29% | 86.97% | 122.6 | YES |
| CauchyCaterpillar (native compact LEB128) | ok | 2.55% -> 0.00% | 97.45% -> 98.10% | 273.91 ms | 2.9 / 5.9 B | 6.89% | 86.58% | 122.3 | YES |

### Use Case 4c: 128 Hz 128 B Game State + Bursty 8% Loss & Reorder (W=128, r=0.25, 40 ms deadline)

2000 128 B state snapshots over Gilbert 8% loss (burst=4) + 3% reorder + 2 ms jitter.

| Codec / Variant | Status | Raw -> Post-FEC Loss | Raw -> Post-FEC Deadline Hit | FEC Recov p99 | Header (src/rep) | Codec Hdr Ovh | Total Wire Ovh | Wire kbps | Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (legacy32) | ok | 4.95% -> 0.05% | 95.05% -> 95.70% | 319.79 ms | 9.0 / 33.0 B | 13.48% | 65.82% | 217.5 | YES |
| Serval GF16 (compact M2-Var) | ok | 4.95% -> 0.05% | 95.05% -> 95.70% | 319.79 ms | 5.0 / 8.0 B | 5.47% | 57.81% | 207.0 | YES |
| Serval GF16 (short M2-Short) | ok | 4.95% -> 0.05% | 95.05% -> 95.70% | 319.79 ms | 2.9 / 6.0 B | 3.42% | 55.76% | 204.3 | YES |
| Serval GF16 (relative M2-R + 24 B auth*) | ok | 4.95% -> 0.05% | 95.05% -> 95.70% | 319.79 ms | 5.0 / 7.0 B | 5.27% | 81.05% | 237.4 | YES |
| Serval GF16 (relative_f2 F2 + 24 B auth*) | ok | 4.95% -> 0.05% | 95.05% -> 95.70% | 319.79 ms | 2.0 / 5.0 B | 2.54% | 78.32% | 233.8 | YES |
| Siamese (native compact varint) | ok | 4.95% -> 0.05% | 95.05% -> 95.70% | 319.80 ms | 2.9 / 8.9 B | 4.03% | 56.37% | 205.1 | YES |
| CauchyCaterpillar (native compact LEB128) | ok | 4.95% -> 0.05% | 95.05% -> 95.70% | 319.80 ms | 2.9 / 5.9 B | 3.44% | 55.78% | 204.3 | YES |

**Summary:** `79` passed (0 kernel drops, 100% byte-exact), `5` expected protocol-limit skips, `0` unbuilt optional competitor skips, `0` errors out of `84` runs.
