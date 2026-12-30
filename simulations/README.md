# Did the packet arrive in time?

A game sends 128 updates per second. Each update is useful for 20 ms. If you send a repair after every fourth update, the first update in the group already has to wait **23.44 ms** for that repair. Even instantaneous decoding would miss its deadline.

The examples here let you move the repair earlier, drop a burst or add jitter and see which packets still help.

| Question | Experiment |
| --- | --- |
| How many updates beat a capture deadline? | [Voice and gaming over loopback UDP](udp_voip_gaming.cpp) |
| How many complete frames survive a blackout? | [Synthetic live video over loopback UDP](udp_live_video.cpp) |
| Can a 1080p60 viewer play a picture when its parent is missing? | [Priority video traces](uep_eval/README.md) |
| How much media can one worker decode and re-encode? | [Multi-stream relay](uep_eval/README.md#how-much-work-does-a-relay-do) |

[Library overview](../README.md) · [Measurements](../BENCHMARKS.md) · [Repair formats](../code_math.md)

## How do I try it?

From the repository root, build the two UDP programs as a separate CMake project. Use Linux with permission to open IPv4 datagram sockets on `127.0.0.1`. No external codecs are needed for these examples.

```bash
cmake -S simulations -B build-udp -DCMAKE_BUILD_TYPE=Release \
  -DSIM_ENABLE_COMPETITORS=OFF
cmake --build build-udp --parallel
```

### Send 64-byte updates

```bash
./build-udp/udp_voip_gaming --codec serval --framing compact \
  --window 64 --packet-bytes 64 --pps 128 --packets 1000 \
  --repair-rate 0.25 --loss-model gilbert --loss-rate 0.05 \
  --deadline-ms 20 --json
```

Compare `raw_deadline_hit_pct` with `deadline_hit_rate_pct` after recovery. A repair can even beat an original delayed by the channel. Look for those saves in `preemptive_fec_deadline_saves`. A late recovery can still help solve another packet.

Try `--repair-rate 0.50` with the same seed and compare `udp_tx_wire_bytes` as well as deadlines. Changing the send schedule changes which datagrams encounter the loss process.

### Lose 512 datagrams during live video

```bash
./build-udp/udp_live_video --codec serval --window 4096 \
  --repair-rate 0.25 --fps 60 --bitrate-mbps 25 --frames 240 \
  --loss-model blackout --blackout-start 120 --blackout-len 512 \
  --max-playout-delay-ms 100 --json
```

The blackout counts **transmitted datagrams**, including repairs. Read `blackout_source_dropped` to find how many originals went missing and `blackout_source_recovered` to see how many came back. Compare `frames_post_fec_complete` with `frames_completed_on_time`. A frame can be complete and late.

For a longer interruption, try 300 frames, `--blackout-start 100 --blackout-len 2048` and `--repair-rate 0.60`. The window, pacing, active erasure limit and time left to send repairs all matter. The [trace experiment](uep_eval/README.md) adds frame dependencies, scoped repairs and feedback to the playout model.

## Which bytes cross the socket?

The [Serval adapter](adapters/mode2_adapters.cpp) sets `SERVAL_MODE_AUTO` and `SERVAL_FIXED_SIZE`. The first example selects Tiny. The video example uses General. The adapter puts a sequence number on originals and an endpoint on repairs, then passes each intact repair frame to the decoder.

For compact framing and a sequence or endpoint below 2³², the adapter adds five bytes. With the default bare transport, the 64-byte example costs the following amounts.

| Datagram | Inner bytes | Adapter | IPv4 + UDP | Total |
| --- | ---: | ---: | ---: | ---: |
| Original | 64 | 5 | 28 | **97** |
| Tiny repair | 67 | 5 | 28 | **100** |

Every four sources plus a repair cost 488 bytes for 256 bytes of media. A repair rate of 25% describes a **packet count**. It says little about wire overhead on a short packet.

<details>
<summary>Do the command-line field and framing names change the codec?</summary>

The simulator's `--framing` selects the outer sequence representation. `short` uses 2, 3, 4, 5 or 9 bytes. `compact` and `relative` use 5 or 9. `relative_f2` uses 2. Both relative formats require the simulator's 24-byte authenticated transport envelope. You can request that envelope independently with `--transport authenticated24`.

The adapter uses `--key-seed` as the stream epoch. It leaves `code_seed` zero. The application uses `--field` for labels and some size checks, but the adapter does not pass that option to the codec. Treat rows labeled `gf16` and `gf32` accordingly. The [library's selection rules](../code_math.md#which-configuration-did-i-get) determine the arithmetic.

`--tail-flush-repairs` adds calls to the adapter's normal repair emitter at the end. To explicitly request Cauchy rows from General in your own application, see the [tail example](../docs/USAGE.md#how-do-i-repair-a-final-burst).

</details>

## How do I separate simulated loss from a failed test?

The [channel](common/udp_channel.hpp) accounts for sender bytes first. It applies loss, blackout, delay, jitter, reordering, duplication and join rules as configured. It delivers each surviving copy in arrival order through `sendto` and `recvmsg` on real loopback sockets. By default time advances in the simulation. `--realtime` adds wall-clock pacing.

* Check `kernel_udp_drops`. The channel reconciles sent and received datagrams with the expected deliveries. An unexpected kernel drop is a test error.
* Check `byte_exact_verified` and `verified_packets`. A correct recovered payload can still be late, and other packets can remain missing.
* Check the eligible population. For example, a late join changes which packets the receiver could have used.

## How do I run the scenario matrix?

```bash
python3 -B simulations/run_scenarios.py --build-dir build-udp \
  --suite quick --seed 20260401 --fail-fast --out-dir build-udp/results
```

The [driver](run_scenarios.py) writes `scenarios_results.json`, `scenarios_results.csv` and `scenarios_report.md`. Select `video`, `voip` or `all` for more cases. `--order counterbalanced` alternates the variant order across repeats.

<details>
<summary>How do I include Siamese and CauchyCaterpillar?</summary>

```bash
bash bench/competitors/scripts/fetch_deps.sh
cmake -S simulations -B build-udp-all -DCMAKE_BUILD_TYPE=Release \
  -DSIM_REQUIRE_COMPETITORS=ON
cmake --build build-udp-all --parallel
python3 -B simulations/run_scenarios.py --build-dir build-udp-all \
  --suite all --require-competitors --fail-fast --out-dir build-udp-all/results
```

The [adapters](adapters/sim_codecs.hpp) use separate shared libraries and each codec's own framing. The Siamese adapter reserves 128 positions for compaction, leaving a continuous window of 15,872 with the 16,000-packet limit. CauchyCaterpillar uses a virtual clock and supports at most 192 packets in the window.

A build without an optional codec can report `unsupported_codec`. A codec with a smaller supported window can report `unsupported_w`. Neither measures packet loss. See the [comparison harness](../bench/competitors/README.md) for CPU timings without sockets.

</details>
