# Can I still show the next frame?

Imagine a 60 fps stream. Frame 0 is a keyframe. Frame 1 is a disposable picture. Both arrive in pieces. Which missing piece should you spend your last repair on?

The video experiment gives that question a deadline and a byte budget. The relay benchmark asks a separate question about CPU cost. Both use the compiled library.

| To measure… | Start here |
| --- | --- |
| Playable pictures, missing references and freezes | [Run a trace](#how-do-i-run-one-trace) · [Read the video results](../../BENCHMARKS.md#can-the-viewer-keep-watching) |
| Encode, decode and relay speed for independent streams | [Run the relay benchmark](#how-much-work-does-a-relay-do) · [Read the CPU results](../../BENCHMARKS.md#how-many-streams-can-share-a-worker) |
| Packets sent through real UDP sockets | [Loopback applications](../README.md) |

## How do I run one trace?

Start at the root of a Git checkout on Linux. Build the runners with the shared library so they can record the source revision and a digest of the executable and linked library. The relay benchmark also needs permission to pin worker threads.

```bash
cmake -S . -B build-eval -DCMAKE_BUILD_TYPE=Release \
  -DSERVAL_BUILD_UEP_EVAL=ON -DSERVAL_BUILD_SHARED=ON
cmake --build build-eval --parallel
```

Export the [trace bundle](traces/video_traces_suite.json) and choose the first held-out three-layer stream. This example asks for eight channel seeds, a 100 ms deadline and 60 ms round-trip time (RTT).

```bash
python3 -B - <<'PY'
from pathlib import Path
from simulations.uep_eval.run_uep_eval import export_traces_tsv

out = Path("build-eval")
traces = export_traces_tsv(
    Path("simulations/uep_eval/traces/video_traces_suite.json"), out / "traces.tsv"
)
trace = next(key for key, t in traces.items()
             if t["split"] == "eval" and t["gop_mode"] == "TL3_0B")
engine = "E11_R4_GF8_M1_Schur_Champion"
(out / "jobs.tsv").write_text(
    f"example {engine} 0.250 1.00 100 1 60 ge_10pct_b6 {trace} 8 900001\n",
    encoding="utf-8",
)
PY

./build-eval/serval_uep_eval_runner \
  --trace-tsv build-eval/traces.tsv --jobs-tsv build-eval/jobs.tsv \
  --out-csv build-eval/one.csv --threads 1
```

Look in `build-eval/one.csv`. Expect one row, `seeds=8`, `verified=1` and zero decoder errors. Check `max_seed_wire_ratio`, `chrono_overshoot_trials`, `backdated_events` and `capacity_exceeded` before comparing the playout columns.

<details>
<summary>How do I change the job or repeat a whole set of traces?</summary>

Each line of `jobs.tsv` has eleven whitespace-separated values, in this order.

| Positions | Values in the example |
| --- | --- |
| 1–2 | A result label and the exact engine name from [the scheduler](serval_uep_scheduler.hpp) |
| 3–4 | Extra wire fraction `0.250` and rate-split parameter `1.00` |
| 5–7 | Deadline in ms, closed-loop switch (`1` enables picture-loss feedback), RTT in ms |
| 8–9 | Channel name and trace ID |
| 10–11 | Number of seeds and base seed |

The [runner](serval_uep_eval_runner.cpp) offsets the seed by trace index. Preserve the bundle order. Check the job count too. An unknown trace ID can drop a job, an unknown channel defaults to the first channel and an unrecognized engine can fall through to equal protection.

For a larger run, loop over the [saved jobs](results/r4_stage2_only_raw.csv), filtering `engine` as above and `gop_mode` to `TL3_0B`. Write the first ten fields using the corresponding CSV columns, with `arm_id` as the label. Choose the base seed explicitly. Six open-loop channels and five closed-loop timing pairs on four channels give 624 jobs across the 24 traces.

The standalone [Python driver](run_uep_eval.py) writes `m1_tune_grid.csv`, `m1_baselines_raw.csv`, `m1_baselines_summary.csv` and a report under `results/`. Its job list covers a separate baseline experiment. The command above uses just its trace exporter and puts fresh measurements in the build directory.

</details>

## What does a trace contain?

The [trace generator](encode_video_traces.py) uses encoded frame sizes and models frame dependencies. It divides each frame into packets of at most 1,200 bytes. The runner generates deterministic bytes of those lengths and checks recovered bytes against them. It scores frame availability without decoding pictures or judging visual quality.

The bundle contains **81 traces**. Nine clips × three encoders (x264, x265 and SVT-AV1) × three frame structures. Each trace covers 180 frames at 60 fps. One clip, `tune_01_moonwalk`, is for tuning. The other eight supply 24 held-out traces per structure.

| Structure | What the model assumes |
| --- | --- |
| `TL3_0B` | Each group of four display positions goes HIGH, LOW, MED, LOW. HIGH follows the previous base reference unless it starts a new chain. MED looks back two frames and LOW looks back one. No lookahead. |
| `IPPP` | Each predicted picture depends on its predecessor. The packet tiers can differ within a frame. |
| `IBBP` | Two frames of lookahead cost about 33.3 ms. Where present, B pictures use anchor references. The AV1 traces in this group retain the lookahead charge. |

In the first example, losing frame 1 costs one display tick. Losing frame 0 can make frames 1, 2, 3 and the next base frame unplayable even when all of their packets arrive.

The runner spreads a frame's packet releases across the first 65% of a frame interval, starting at the send index plus lookahead. Its deadline is the **display** index times the frame interval plus the playout allowance. A playable frame needs every packet by that deadline and all required parents playable.

<details>
<summary>Why are there two freeze columns?</summary>

* `freeze_ms_per_min` follows the reference chain. Each reference picture sets the healthy or frozen state. Non-reference ticks inherit it.
* `dag_freeze_ms_per_min` counts every unplayable display tick, including a lost disposable picture while the reference chain is healthy.

Both are normalized to one minute. Divide by 1,000 for seconds per minute. `playable_l0_pct` counts playable base pictures. `playable_all_pct` includes all layers. Packet delivery and picture playability answer different questions.

</details>

## Can feedback spend tomorrow's bytes?

After 4,000 media bytes, a 25% allowance permits 5,000 total wire bytes. If 4,800 are already spent, a 16-byte negative acknowledgement (NACK) fits. A 600-byte resend has to wait for more budget and may miss its deadline.

The [channel model](serval_uep_channel.hpp) keeps a chronological ledger. Let `M(t)` count original media bytes released by time `t`. Let `B(t)` include source framing, repairs, retransmissions and feedback. An optional send must fit the available budget after any reserve.

```text
B(t) + bytes to send + reserve ≤ floor(5 × M(t) / 4)
```

Mandatory sources enter the ledger as they are released. The chronological excess counter starts at the first optional spend. The runner checks the final total separately and rejects backdated events. All 197 rows in the [saved comparison](results/r4_stage2_full_shootout_summary.csv) report zero final and chronological overshoots.

For the Priority job above, source framing adds 9 bytes and repair framing adds 8 bytes to the complete Serval repair. Each NACK or picture loss indication (PLI) costs 16 bytes. The default excludes IP and UDP. Add `--udp-ip-overhead 28` to charge those bytes per datagram. See the separate [28-byte sensitivity results](results/r4_stage2_udpip28_sensitivity.csv).

**Check the header size before comparing runs.** The saved video experiment (`git_sha` `483d87d95b01`) accounts for a 16-byte Priority header inside the repair. The [wire format](../../code_math.md#priority) uses **20 bytes**. The command above charges the actual frame returned by the library. A four-byte difference can change which repair fits.

<details>
<summary>When can a resend help?</summary>

The selected scheduler computes slack as deadline allowance minus RTT minus 5.5 ms. In closed loop, positive slack enables NACKs for HIGH packets. At 16 ms or more, MED packets also qualify. The example leaves 34.5 ms. A 50 ms deadline with the same 60 ms RTT leaves no slack.

A PLI can make a later base picture behave like a fresh reference after feedback arrives. This is a dependency reset in the model. The trace retains its recorded packet sizes. Feedback and resends may themselves be lost.

Open loop uses three Gilbert–Elliott channels and three outage channels. Closed loop uses `ge_10pct_b6` plus 25, 60 and 150 ms outages. With eight seeds per trace/channel pair, each plotted open-loop result covers 1,152 trials and each closed-loop timing pair covers 768. The [outage study](results/r4_stage2_heldout_outage_generalization.csv) varies additional channel settings.

</details>

## How much work does a relay do?

A selective forwarding unit (SFU) in this benchmark receives a partially lost stream, rebuilds the missing media, restores packet order and feeds all 24 packets to a separate outbound encoder. It generates **four new repairs**. A forwarding-only relay would have a different cost.

```bash
./build-eval/serval_uep_sfu_bench --quick-1t --rounds 3 \
  --out-csv build-eval/sfu-check.csv
./build-eval/serval_uep_sfu_bench --out-csv build-eval/scaling.csv
./build-eval/serval_uep_sfu_bench --multi-isa-sr-ab build-eval/backends.csv
```

The [benchmark](serval_uep_sfu_bench.cpp) uses a window of 128. Each group has six HIGH, six MED and twelve LOW packets totaling **20,570 media bytes**. Priority requests a span of 24. The first repair covers HIGH and the other three cover everyone, except in the full-scope case where all four cover everyone.

Decode and relay drop three packets, rotate among four loss patterns and swap two survivors on alternating groups. They check length, tier and recovered bytes during the run. Encode alone has zero verified recoveries.

<details>
<summary>What exactly is a GB/s in these files?</summary>

The [scaling CSV](results/r4_stage1_sfu_multistream.csv) uses one, eight or 32 streams per worker for selected worker counts up to 16. The [backend CSV](results/r4_stage3_multi_isa_sr_ab.csv) uses one or eight workers with one or 32 streams each. These labels describe the working sets. They do not measure which cache supplied each byte.

| Column | Numerator or statistic |
| --- | --- |
| `offered_media_GBps` | Median source rate. General feeds 24 fixed 1,204-byte packets. Its `FullSlot1204` row credits all 28,896 bytes. The other rows credit 20,570. |
| `mean_offered_GBps`, `ci95_offered_GBps` | Arithmetic mean and Student's t 95% interval half-width across rounds |
| `recovered_media_GBps` | Median offered rate × erased fraction. The four patterns average 3,112.5 missing media bytes per group, or 3 × 1,204 in the fully padded accounting. |
| `wire_GBps` | Median modeled transmit rate for encode and relay, received rate for decode. Priority adds 9 bytes per source and 4 per repair, General adds 10 and 8. |
| `p50_us` through `p999_us` | Latency of one entire group, sampled separately from throughput |

The test allocates an upstream encoder, a decoder and an outbound encoder, plus buffers. The workspace columns describe one encoder and one decoder. Budget another encoder and the application buffers when sizing a process.

</details>

[Compare the results](../../BENCHMARKS.md) · [Choose Priority scopes](../../docs/USAGE.md#how-do-i-protect-a-keyframe) · [See the equations](../../docs/math/03-priority.md)
