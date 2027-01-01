# What do the comparison runs measure?

At a window of 1,024 packets, the Siamese results include **2.804 µs**, **2.8695 µs** and **3.085 µs** for a median repair call. All three use 1,408-byte packets and one repair per four sources. Which number belongs in a comparison?

| File | What was timed? | Median emit |
| --- | --- | ---: |
| [Streaming matrix](mode2_streaming.csv) | Emission during the uniform 15% loss case | 2.804 µs |
| [Progressive matrix](competitor_progressive_m2.csv) | Steady-state calls with a full window | 2.8695 µs |
| [Separate Siamese run](siamese_progressive_fresh.csv) | Another full-window run, used in the [Serval timing chart](../../BENCHMARKS.md#how-long-does-a-repair-take) | 3.085 µs |

Pick the file before comparing numbers. The two progressive files also record time to the first recovery in a burst. The main matrix times recovery of the whole burst.

The [environment record](environment.txt) identifies a Threadripper 9980X, Linux 6.8 and GCC 13.3. The [comparison driver](../../bench/competitors/scripts/run_all.sh) selects the Siamese, CauchyCaterpillar and SWiF-Codec sources. See the [harness guide](../../bench/competitors/README.md) for build commands and packet schedules.

## How much source traffic passes through one worker?

All rates are **decimal GB/s of source payload**. The first pair of columns uses one repair per ten sources with 5% nominal source loss. The second uses one per four with 15% loss. Each decoder copies the recovered packets and the harness checks their bytes.

**1,408-byte sources**

| Library | Window | Encode 10% | Decode 5% | Encode 25% | Decode 15% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Siamese | 128 | 6.6406 | 9.5676 | 5.2311 | 6.0418 |
| Siamese | 1,024 | 4.0961 | 5.6968 | 2.0752 | 2.5817 |
| Siamese | 4,096 | 1.4375 | 2.4394 | 0.6100 | 0.9170 |
| CauchyCaterpillar | 128 | 5.2932 | 9.0947 | 2.3222 | 3.6425 |
| SWiF-Codec | 128 | 0.4344 | 0.0360 | 0.1808 | 0.0291 |
| SWiF-Codec | 1,024 | 0.0741 | 0.0088 | 0.0295 | 0.0057 |
| SWiF-Codec | 4,096 | 0.0222 | 0.0020 | 0.0087 | 0.0012 |

<details>
<summary>What changes with 65,536-byte sources?</summary>

| Library | Window | Encode 10% | Decode 5% | Encode 25% | Decode 15% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Siamese | 128 | 5.3269 | 7.0406 | 4.2857 | 4.7622 |
| Siamese | 1,024 | 2.3074 | 3.2119 | 1.1929 | 1.7517 |
| Siamese | 4,096 | 0.7770 | 1.3202 | 0.3514 | 0.5826 |
| CauchyCaterpillar | 128 | 4.4236 | 6.3253 | 2.1403 | 2.8427 |
| SWiF-Codec | 128 | 0.5502 | 0.1529 | 0.2169 | 0.1026 |

</details>

## What happens during a blackout?

A burst of 32 sources at a window of 128 and 25% repairs illustrates why the schedule matters. A moving window would allow only 96 more sources before the first loss leaves the window. At one repair per four sources that's just 24 repairs. This test pauses the source and sends repairs at a **fixed** endpoint.

The tables give decoder time in microseconds. A moving endpoint continues to admit sources. The experiment drops the repairs sent during the blackout in either case. There is no network pacing in these timings.

<details>
<summary>1,408-byte burst results</summary>

| Library | Window | Repairs | Lost | Endpoint | p50 µs | p99 µs |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Siamese | 128 | 10% | 32 | Fixed | 54.601 | 56.894 |
| Siamese | 128 | 25% | 16 | Moving | 31.046 | 32.629 |
| Siamese | 128 | 25% | 32 | Fixed | 54.621 | 56.574 |
| Siamese | 1,024 | 10% | 32 | Moving | 220.970 | 225.526 |
| Siamese | 1,024 | 25% | 32 | Moving | 197.685 | 202.642 |
| Siamese | 4,096 | 10% | 32 | Moving | 785.673 | 803.840 |
| Siamese | 4,096 | 25% | 32 | Moving | 783.199 | 833.594 |
| CauchyCaterpillar | 128 | 10% | 32 | Fixed | 80.721 | 83.785 |
| CauchyCaterpillar | 128 | 25% | 16 | Moving | 42.323 | 44.106 |
| CauchyCaterpillar | 128 | 25% | 32 | Fixed | 80.530 | 82.494 |
| SWiF-Codec | 128 | 10% | 32 | Fixed | 2674.112 | 2704.253 |
| SWiF-Codec | 128 | 25% | 16 | Moving | 2825.968 | 2840.484 |
| SWiF-Codec | 128 | 25% | 32 | Fixed | 2709.705 | 2736.048 |
| SWiF-Codec | 1,024 | 10% | 32 | Moving | 89526.637 | 89539.562 |
| SWiF-Codec | 1,024 | 10% | 256 | Fixed | 293361.448 | 294277.509 |
| SWiF-Codec | 1,024 | 25% | 32 | Moving | 53829.035 | 54079.485 |
| SWiF-Codec | 1,024 | 25% | 256 | Fixed | 294813.956 | 295099.151 |

</details>

<details>
<summary>65,536-byte burst results</summary>

| Library | Window | Repairs | Lost | Endpoint | p50 µs | p99 µs |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Siamese | 128 | 10% | 32 | Fixed | 3011.335 | 3164.499 |
| Siamese | 128 | 25% | 16 | Moving | 2518.394 | 2570.574 |
| Siamese | 128 | 25% | 32 | Fixed | 2990.604 | 3062.907 |
| Siamese | 1,024 | 10% | 32 | Moving | 19512.043 | 22615.429 |
| Siamese | 1,024 | 25% | 32 | Moving | 16694.949 | 18267.550 |
| Siamese | 4,096 | 10% | 32 | Moving | 71800.449 | 73303.009 |
| Siamese | 4,096 | 25% | 32 | Moving | 68706.470 | 73516.804 |
| CauchyCaterpillar | 128 | 10% | 32 | Fixed | 3919.560 | 7045.865 |
| CauchyCaterpillar | 128 | 25% | 16 | Moving | 2736.014 | 5785.188 |
| CauchyCaterpillar | 128 | 25% | 32 | Fixed | 3888.174 | 6937.013 |
| SWiF-Codec | 128 | 10% | 32 | Fixed | 67972.184 | 68230.110 |
| SWiF-Codec | 128 | 25% | 16 | Moving | 58183.714 | 60954.648 |
| SWiF-Codec | 128 | 25% | 32 | Fixed | 70965.612 | 71575.270 |

</details>

## How do independent streams scale?

Each worker handles its own stream of 1,408-byte sources with 10% repairs and 5% loss. Placement matters. For example, at eight workers Siamese decodes 31.32 GB/s with compact placement and 40.98 GB/s with `ccd_spread`. The windows differ by library.

<details>
<summary>Aggregate throughput by worker count and placement</summary>

| Library | Window | Workers | Placement | Encode GB/s | Decode GB/s |
| --- | ---: | ---: | --- | ---: | ---: |
| Siamese | 1,024 | 8 | Compact | 23.41 | 31.32 |
| Siamese | 1,024 | 8 | Spread | 30.14 | 40.98 |
| Siamese | 1,024 | 32 | Compact | 78.90 | 101.59 |
| Siamese | 1,024 | 32 | Spread | 90.58 | 126.16 |
| Siamese | 1,024 | 64 | Compact | 127.83 | 132.87 |
| CauchyCaterpillar | 128 | 8 | Compact | 33.01 | 65.74 |
| CauchyCaterpillar | 128 | 8 | Spread | 37.44 | 72.58 |
| CauchyCaterpillar | 128 | 32 | Compact | 130.65 | 246.02 |
| CauchyCaterpillar | 128 | 32 | Spread | 71.96 | 145.92 |
| CauchyCaterpillar | 128 | 64 | Compact | 91.62 | 179.32 |
| SWiF-Codec | 128 | 8 | Compact | 3.42 | 0.19 |
| SWiF-Codec | 128 | 8 | Spread | 3.22 | 0.18 |
| SWiF-Codec | 128 | 32 | Compact | 11.86 | 0.66 |
| SWiF-Codec | 128 | 32 | Spread | 11.89 | 0.66 |
| SWiF-Codec | 128 | 64 | Compact | 22.11 | 1.25 |

</details>

## Why are some cases missing?

The main matrix contains 157 rows. **69** report `status=ok` and `verified=1`. The other 88 record a test boundary. Treating them as zero throughput would change the meaning of the experiment.

| Status | Rows | Why the harness stopped |
| --- | ---: | --- |
| `infeasible_window` | 32 | The burst is at least as long as the window. |
| `unsupported_W` | 8 | The requested width exceeds the library's limit. |
| `unsupported_burst` | 12 | The Siamese harness caps recovery at 255 losses. |
| `skipped_slow` | 36 | The SWiF-Codec probe omits a full decode. A positive encode estimate can still appear. |

The progressive matrix has 20 verified rows out of 30 and the separate Siamese file has 16 out of 18. All remaining progressive rows are `unsupported_W`. For exact sample counts, tail latencies, loss counts and flags, follow the CSV links at the top.
