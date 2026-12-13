# Real-UDP Application Simulations (`simulations/`)

This folder contains four standalone, realistic Linux UDP applications and a reproducible scenario runner comparing **Serval** against the strongest open-source competitor in each domain under identical random seeds, real Linux loopback UDP sockets, and strict byte-exact payload verification.

| # | Application | FEC Mode | Use Case | Competitors Included |
| :---: | :--- | :--- | :--- | :--- |
| 1 | [`udp_file_transfer.cpp`](udp_file_transfer.cpp) | Mode 1 (Fountain) | Multi-block reliable file / object delivery over lossy, reordered WAN & Wi-Fi UDP (plus opt-in `--verify-extra-packet` / `--inject-bitflip` single-packet corruption catch) | Wirehair V1, Wirehair V2, RaptorQ (RFC 6330) |
| 2 | [`udp_data_diode.cpp`](udp_data_diode.cpp) | Mode 1 (Fountain) | One-way optical data diode / satellite broadcast carousel with staggered multi-receiver joins, epoch-boundary rebase (`--incremental-epoch-rebase`), and high-offset repair samples (`0`, `1M`, `4B`) | Wirehair V1, Wirehair V2, RaptorQ (RFC 6330) |
| 3 | [`udp_live_video.cpp`](udp_live_video.cpp) | Mode 2 (Streaming) | Real-time 60 / 120 fps VBR live video over bursty Gilbert-Elliott Wi-Fi/5G loss, RF blackouts (`E = 32..2048`), and late-joining viewers | Siamese, CauchyCaterpillar (`ccat`) |
| 4 | [`udp_voip_gaming.cpp`](udp_voip_gaming.cpp) | Mode 2 (Streaming) | 50–1000 Hz tiny-packet VoIP (64 B Opus) and multiplayer game state (64–128 B ticks) with strict capture-anchored playout deadlines (`20–50 ms`) | Siamese, CauchyCaterpillar (`ccat`) |

See [`../README.md`](../README.md) for library overview, [`../BENCHMARKS.md`](../BENCHMARKS.md) for isolated microbenchmarks, [`../math.md`](../math.md) (5-minute overview) and [`../math_details.md`](../math_details.md) (Chapter Index & Notation Hub for the 8-chapter proof suite in `docs/math/`) for algebraic foundations, and [`../code_math.md`](../code_math.md) for wire framing and mathematical invariants.

---

## Architecture & Fairness Guarantees

All four applications share two clean building blocks:

- **[`common/udp_channel.hpp`](common/udp_channel.hpp) — Real Linux UDP Transport & Deterministic Channel Engine:**
  - Every surviving post-impairment, post-join datagram copy traverses real Linux `AF_INET` / `SOCK_DGRAM` loopback sockets (`127.0.0.1` ephemeral ports) via `::sendto()` and `::recvmsg(..., MSG_TRUNC)` under a single unified monotonic deadline.
  - **Submitted-Stream vs. Socket Wire Accounting:** Sender counters (`tx_submitted`, `tx_wire_bytes` / `total_udp_wire_bytes` / `udp_tx_wire_bytes`) account for every datagram emitted by the sender (including packets dropped by simulated loss or blackouts before hitting the loopback socket), adding the full `28 B` IPv4 + UDP header to every datagram. Actual socket counters (`udp_sent_datagrams`, `udp_recv_datagrams`, `rx_wire_bytes`) track every surviving copy that crosses loopback. Datagrams carry **only** authentic codec wire bytes (plus the explicit authenticated transport envelope when `--framing relative`, `--framing relative_f2`, or `--transport authenticated24` is requested; zero hidden simulator side-channel metadata).
  - Supports deterministic, seedable **random**, **Gilbert-Elliott** 2-state bursty loss (with loss RNG strictly isolated from survivor jitter/reorder/dup RNG and explicit-transition validation including absorbing states), single or periodic **blackouts**, **reordering**, **duplication**, **propagation delay + jitter**, fractional-precision **token-bucket bitrate pacing** (preserving sub-microsecond debt across the full virtual clock horizon), optional wall-clock **`--realtime`** pacing (including across terminal blackouts and late-join gates), and multi-receiver **arrival-time late-join gates** (`arrival_time_us >= join_delay_ms * 1000` applied consistently across originals, duplicates, and counterfactual dropped packets).
  - Every run reconciles expected post-impairment/post-join deliveries against verified `::recvmsg()` receives (`kernel_udp_drops == 0`) and fails closed if any silent loopback buffer drop occurs.
- **[`adapters/sim_codecs.hpp`](adapters/sim_codecs.hpp), [`adapters/mode1_adapters.cpp`](adapters/mode1_adapters.cpp), [`adapters/mode2_adapters.cpp`](adapters/mode2_adapters.cpp):**
  - Wraps Serval and every competitor behind uniform `IMode1Encoder`/`IMode1Decoder` and `IMode2Encoder`/`IMode2Decoder` interfaces.
  - Gives the Mode 2 competitors their **steelman native compact framing**: Siamese uses its native `1..3 B` `SerializeHeader_PacketNum` varint (`0x00` + `1..3 B` source, `0x01` + native recovery footer); CauchyCaterpillar uses canonical LEB128 sequence numbers (`0x00` + LEB128 source, `0x80 | row` + `count` + LEB128 `SequenceStart` repair) plus a scoped virtual-clock interposition (`libsim_ccat.so`) so accelerated and realtime runs select identical repair windows. For Mode 1, Wirehair V1 and V2 have no native wire header, and the self-contained RaptorQ adapter (`raptorq_sim_ffi`) strips RFC 6330's 4 B FEC Payload ID; all three Mode 1 competitors therefore serialize a simulator-defined `GenericMode1Header` (`serialize_competitor_mode1_header` in `adapters/mode1_adapters.cpp`) whose byte widths match the Serval framing selected with `--framing` (e.g. `16 B` for `legacy16`, the same variable widths for `compact`).
  - Builds Siamese and CauchyCaterpillar as isolated shared libraries (`libsim_siamese.so`, `libsim_ccat.so`) with linker version scripts exporting only `siamese_*` and `ccat_*` so their internal `gf256.cpp` and `PacketAllocator.cpp` symbols never collide in the same binary.
  - Surfaces real protocol ceilings cleanly as structured status codes (`unsupported_w`, `unsupported_horizon`, `unsupported_k`, `unsupported_s`, `unsupported_framing`) instead of crashing or silently clamping; decoder `InternalError` is strictly fatal for every codec.
  - Every decoded block, frame, or packet is verified byte-for-byte (`memcmp == 0`, plus per-block and whole-object SHA-256 on Mode 1). Mode 2 media timelines anchor at packet/frame capture time, serialize single-decoder service (`max(arrival, decoder_free) + decode_cpu_us`), keep the raw uncoded baseline free of FEC CPU time and independent of anti-replay admission, aggregate observed repair window coverage (`observed_repair_window_min/max/samples`), report both `actual_tx_span_s` (`first_departure_us..last_departure_us`) and `nominal_duration_s`, and emit `null` (with `*_samples: 0`) for empty latency histograms, zero-span achieved bitrates, and opaque competitor `*_workspace_bytes`.

> [!NOTE]
> **Mode 2 Framings (`--framing compact|short|legacy32|relative|relative_f2`) & Transport (`--transport auto|bare|authenticated24`):**
> On bare UDP, `udp_live_video` and `udp_voip_gaming` default to stateless `compact` (`M2-Var`). Its header width scales with sequence magnitude ([`../code_math.md`](../code_math.md)):
> `5 B` source / `8 B` GF16 (`9 B` GF32) repair for sequences `< 2^32`, `7 B` / `10 B` (`11 B`) for `< 2^48`, and `9 B` / `12 B` (`13 B`) for `>= 2^48`.
> The opt-in stateless `short` framing (`M2-Short`, `StreamShortFrame` in [`../include/cheetah_rateless/stream.hpp`](../include/cheetah_rateless/stream.hpp)) is also safe on bare UDP: it uses canonical minimal-width `2..9 B` source headers (`2 B` for `seq < 2^8`, `3 B` for `< 2^16`, `4 B` for `< 2^24`, then `5 / 7 / 9 B`) and `6 / 7 / 8 B` short anchored GF16 repair headers whenever a repair packet's active window span (`win_end_exclusive - win_start`, checked per packet by `StreamShortFrame::is_short_repair`) is at most `256` and `win_start < 2^32`. Otherwise (active span `> 256`, `win_start >= 2^32`, or GF32) it falls back canonically to `8..14 B` `M2-Var` repair headers. A configured `W` above `256` therefore still yields short repair headers for any canonical anchored GF16 repair whose active span is `256` or less and whose `win_start < 2^32`. `legacy32` is the fixed-width `9 B` source / `33 B` repair baseline.
> The transport-anchored `relative` (`M2-R`, serialized via `RepairHeader::serialize_relative`) and `relative_f2` (`StreamRelativeFrame` F2 in [`../include/cheetah_rateless/stream.hpp`](../include/cheetah_rateless/stream.hpp)) framings are for **authenticated transports only**. `M2-R` (`5 B` source / `6 B` GF16 or `7 B` GF32 repair, plus `1 B` mux) reduces `win_start` modulo $`2^{18}`$, requiring an enclosing authenticated transport (such as SRTP, QUIC Datagram, DTLS, or WireGuard) to authenticate a per-datagram `win_start` interval of width `< 262,144` with anti-replay protection. `StreamRelativeFrame` F2 (`2 B` source; `5 B` tiny GF16 repair for active span `<= 256`, `6 B` full GF16 repair, or `7 B` GF32 repair, big-endian bit-packed) reduces sequences modulo $`2^{15}`$, requiring an authenticated `[min_seq, max_seq]` interval of width `< 32,768`. When `--framing relative`, `--framing relative_f2`, or `--transport authenticated24` is selected (`--transport auto` enables `authenticated24` for both relative framings and `bare` otherwise; `--transport bare` rejects relative framings fail-closed), both Mode 2 apps prepend an explicit **`24 B`** per-datagram authenticated transport envelope (`8 B` unique monotonic `auth_dgram_seq` + `8 B` `auth_anchor_seq` + `8 B` truncated RFC 2104 `HMAC-SHA256` keyed from Linux `getrandom(2)` OS CSPRNG) **on the real UDP wire** and enforce a `16,384`-bit sliding anti-replay window before decoding. JSON output reports incremental `codec_header_bytes_total` (relevant inside an existing SRTP/QUIC session), `transport_auth_header_bytes_total`, and full bare-UDP `total_udp_wire_bytes` (also emitted as `udp_tx_wire_bytes` on both Mode 2 apps).

---

## Building

`simulations/` has its own standalone [`CMakeLists.txt`](CMakeLists.txt) and never modifies the parent repository. Always build out-of-tree (for example under `/tmp/build_sims`):

### Full Build (Serval + All Competitors)

If competitor sources live in `../build-competitors/deps` (or any custom root passed via `-DSIM_DEPS_DIR=<path>`, which is authoritative for Wirehair, Siamese, CauchyCaterpillar, and the self-contained [`adapters/raptorq_sim_ffi`](adapters/raptorq_sim_ffi) Rust FFI crate via a build-tree Cargo manifest; optional local Rust toolchains can be pointed via `-DSIM_TOOLS_DIR=<path>`):

```bash
cmake -S simulations -B /tmp/build_sims -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/build_sims -j"$(nproc)"
```

`Debug` and `Release` builds match optimization profiles across all codecs (including Cargo `dev` vs. `--release`) and stamp `build_type` into every JSON output.

### Serval-Only Build (Zero Third-Party Dependencies)

Any competitor whose source tree is missing is skipped automatically, or you can disable all competitors explicitly:

```bash
cmake -S simulations -B /tmp/build_sims -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSIM_ENABLE_COMPETITORS=OFF
cmake --build /tmp/build_sims -j"$(nproc)"
```

---

## Running Individual Applications

Every application prints a clean human-readable summary table by default, or a single strict RFC 8259 JSON line when `--json` is passed (including full effective channel parameters, `build_type`, and per-app thresholds such as `max_playout_delay_ms`, `effective_window_packets`, and `deadline_ms`). All four accept the shared channel impairment flags (`--loss-model`, `--loss-rate`, `--mean-burst`, `--burst-len`, `--p-gb`, `--p-bg`, `--blackout-start`, `--blackout-len`, `--blackout-period`, `--reorder-prob`, `--reorder-max-delay-ms`, `--dup-prob`, `--base-delay-ms`, `--jitter-ms`, `--rate-mbps`, `--unicast-pacing`, `--realtime`, `--join-delay-ms`, `--join-after-packets`, `--seed`). In `udp_data_diode`, multi-receiver join times are specified with `--join-times` (which rejects conflicting `--join-delay-ms` explicitly with exit code `2`), while `--join-after-packets` applies across all receivers. Run any binary with `--help` for its complete flag list.

### 1. Reliable UDP File Transfer (`udp_file_transfer`)

```bash
# Serval (compact M1-Var framing) over bursty 10% Gilbert-Elliott Wi-Fi loss
/tmp/build_sims/udp_file_transfer \
  --codec serval --framing compact --policy full \
  --k 1024 --packet-bytes 1408 --blocks 4 \
  --loss-model gilbert --loss-rate 0.10 --mean-burst 6 --jitter-ms 4 --seed 42

# Opt-in Serval K+1 syndrome check (verify_extra_packet) + deterministic 1-bit payload-flip catch self-test (unchanged wire format; 1 extra distinct packet per block)
/tmp/build_sims/udp_file_transfer \
  --codec serval --framing compact --policy full \
  --verify-extra-packet --inject-bitflip \
  --k 1024 --packet-bytes 1408 --blocks 4 \
  --loss-model random --loss-rate 0.05 --reorder-prob 0.05 --reorder-max-delay-ms 8 --seed 42

# Compare directly against Wirehair V1, Wirehair V2, or RaptorQ on the identical trace
/tmp/build_sims/udp_file_transfer --codec wirehair    --k 1024 --packet-bytes 1408 --blocks 4 --loss-model gilbert --loss-rate 0.10 --mean-burst 6 --jitter-ms 4 --seed 42
/tmp/build_sims/udp_file_transfer --codec wirehair_v2 --k 1024 --packet-bytes 1408 --blocks 4 --loss-model gilbert --loss-rate 0.10 --mean-burst 6 --jitter-ms 4 --seed 42
/tmp/build_sims/udp_file_transfer --codec raptorq     --k 1024 --packet-bytes 1408 --blocks 4 --loss-model gilbert --loss-rate 0.10 --mean-burst 6 --jitter-ms 4 --seed 42
```

### 2. One-Way Optical Data Diode / Carousel (`udp_data_diode`)

```bash
# Three asynchronous receivers joining at 0 ms, 200 ms, and 500 ms with 5% loss
/tmp/build_sims/udp_data_diode \
  --codec serval --framing compact --k 1024 --packet-bytes 1408 \
  --start-repair-id 0 --rate-mbps 100 --join-times 0,200,500 \
  --loss-model random --loss-rate 0.05 --seed 42

# Opt-in Serval incremental epoch rebase across the 65,536-coordinate Epoch 0 -> Epoch 1 boundary
/tmp/build_sims/udp_data_diode \
  --codec serval --framing compact --incremental-epoch-rebase \
  --k 16384 --packet-bytes 1408 --start-repair-id 0 --rate-mbps 1000 --join-times 0,400 \
  --loss-model random --loss-rate 0.05 --seed 42

# High-offset sample starting at repair offset 4,000,000,000 (first packet ID 4,000,001,024; past RaptorQ's 2^24 ESI cap)
/tmp/build_sims/udp_data_diode --codec serval  --start-repair-id 4B --join-times 0,200 --loss-model random --loss-rate 0.05 --seed 42
/tmp/build_sims/udp_data_diode --codec raptorq --start-repair-id 4B --join-times 0,200 --loss-model random --loss-rate 0.05 --seed 42
```

### 3. Real-Time Live Video (`udp_live_video`)

```bash
# 60 fps 25 Mbps live stream with a severe E=512 RF blackout (W=4096, r=0.25)
/tmp/build_sims/udp_live_video \
  --codec serval --framing compact --field gf16 \
  --fps 60 --bitrate-mbps 25 --packet-bytes 1200 --frames 300 \
  --window 4096 --repair-rate 0.25 \
  --loss-model blackout --blackout-start 500 --blackout-len 512 --seed 42

# Extreme E=2048 datagram blackout (1,280 source erasures, ~5x Siamese's E <= 255 cap; Wave D 4B.1/4B.2/4B.4)
/tmp/build_sims/udp_live_video --codec serval --framing compact --field gf16 --fps 60 --bitrate-mbps 25 --packet-bytes 1200 --frames 240 --window 4096 --repair-rate 0.60 --loss-model blackout --blackout-start 500 --blackout-len 2048 --seed 42

# Compare Siamese (hits E <= 255 burst ceiling) and CauchyCaterpillar (hits W <= 192 window ceiling)
/tmp/build_sims/udp_live_video --codec siamese --fps 60 --bitrate-mbps 25 --packet-bytes 1200 --frames 300 --window 4096 --repair-rate 0.25 --loss-model blackout --blackout-start 500 --blackout-len 512 --seed 42
/tmp/build_sims/udp_live_video --codec ccat    --fps 60 --bitrate-mbps 25 --packet-bytes 1200 --frames 300 --window 4096 --repair-rate 0.25 --loss-model blackout --blackout-start 500 --blackout-len 512 --seed 42
```

### 4. Tiny-Packet VoIP & Multiplayer Game State (`udp_voip_gaming`)

```bash
# 128 Hz 64 B multiplayer game ticks with a 20 ms capture-anchored playout deadline
/tmp/build_sims/udp_voip_gaming \
  --codec serval --framing compact --packet-bytes 64 --pps 128 --packets 2000 \
  --deadline-ms 20 --window 64 --repair-rate 0.25 \
  --loss-model gilbert --loss-rate 0.03 --mean-burst 2.0 --base-delay-ms 4 --jitter-ms 2 --seed 42

# Compare framing overhead directly (legacy32 vs compact M2-Var vs short M2-Short vs relative M2-R / relative_f2 F2 + 24 B auth vs native compact Siamese & CCat)
/tmp/build_sims/udp_voip_gaming --codec serval  --framing short       --packet-bytes 64 --pps 128 --packets 2000 --deadline-ms 20 --window 64 --repair-rate 0.25 --loss-model gilbert --loss-rate 0.03 --mean-burst 2.0 --base-delay-ms 4 --jitter-ms 2 --seed 42
/tmp/build_sims/udp_voip_gaming --codec serval  --framing relative_f2 --packet-bytes 64 --pps 128 --packets 2000 --deadline-ms 20 --window 64 --repair-rate 0.25 --loss-model gilbert --loss-rate 0.03 --mean-burst 2.0 --base-delay-ms 4 --jitter-ms 2 --seed 42
/tmp/build_sims/udp_voip_gaming --codec serval  --framing legacy32 --packet-bytes 64 --pps 128 --packets 2000 --deadline-ms 20 --window 64 --repair-rate 0.25 --loss-model gilbert --loss-rate 0.03 --mean-burst 2.0 --base-delay-ms 4 --jitter-ms 2 --seed 42
/tmp/build_sims/udp_voip_gaming --codec siamese                    --packet-bytes 64 --pps 128 --packets 2000 --deadline-ms 20 --window 64 --repair-rate 0.25 --loss-model gilbert --loss-rate 0.03 --mean-burst 2.0 --base-delay-ms 4 --jitter-ms 2 --seed 42
/tmp/build_sims/udp_voip_gaming --codec ccat                       --packet-bytes 64 --pps 128 --packets 2000 --deadline-ms 20 --window 64 --repair-rate 0.25 --loss-model gilbert --loss-rate 0.03 --mean-burst 2.0 --base-delay-ms 4 --jitter-ms 2 --seed 42
```

---

## Scenario Matrix Runner (`run_scenarios.py`)

[`run_scenarios.py`](run_scenarios.py) runs all 17 curated scenarios (`84` runs per repeat; `--suite quick` runs `11` scenarios / `59` runs per repeat including the opt-in `file_verify_extra_74a`, `diode_epoch_rebase_f3alt`, and `video_blackout_e2048` showcases) across all four applications under identical seeds (with optional `--order fixed|reversed|counterbalanced|shuffled` and `--repeats N` order-bias controls), parses stdout with strict RFC 8259 JSON validation (rejecting duplicate keys at any nesting level and non-standard `NaN`/`Infinity` literals), binds every row to its invoked variant and scenario parameters (including framing, field, policy, seed, receiver count/identities/join times, and `first_tx_packet_id..final_tx_packet_id`), verifies `kernel_udp_drops == 0`, boolean `byte_exact_verified == true`, count-matched optional percentiles, and strict allow-listing of expected protocol-limit skips (any missing binary or unexpected status counts as an error). It prints Markdown comparison tables and optionally exports JSON, CSV, and Markdown reports:

```bash
# Build into a temporary directory (auto-cleaned) and run the full 17-scenario matrix
python3 simulations/run_scenarios.py --auto-build --suite all --fail-fast --out-dir /tmp/sim_results

# Or reuse an existing build directory and run the full matrix or a targeted subset
python3 simulations/run_scenarios.py --build-dir /tmp/build_sims --suite all --seed 20260401 --require-competitors --fail-fast
python3 simulations/run_scenarios.py --build-dir /tmp/build_sims --suite quick --fail-fast
python3 simulations/run_scenarios.py --build-dir /tmp/build_sims --suite mode1 --fail-fast
python3 simulations/run_scenarios.py --build-dir /tmp/build_sims --suite mode2 --fail-fast
```

Available `--suite` filters: `all`, `quick`, `mode1`, `mode2`, `file`, `diode`, `video`, `voip`.

`--fail-fast` and `--require-competitors` are opt-in. Without `--fail-fast`, the runner records each error as a `runner_error` row, keeps going, and exits non-zero at the end. With it, the runner stops at the first error. Without `--require-competitors`, a competitor that was not built is counted as an unbuilt skip. With it, that competitor counts as an error.

---

## Measured Sample Results (`x86_64`, Linux Loopback UDP, Base Seed `20260401`)

All numbers below come directly from the locked Phase-IV idle-host run of the full 17-scenario matrix (`84` runs), archived in `results/simulations_final/scenarios_report.md`, `results/simulations_final/scenarios_results.csv`, and `results/simulations_final/scenarios_results.json`:

```bash
python3 simulations/run_scenarios.py --build-dir /tmp/build_sims --suite all --seed 20260401 --require-competitors --fail-fast --out-dir results/simulations_final
```

- **Build:** GCC 13.3 `Release` production build with test hooks OFF (`-DSIM_REQUIRE_COMPETITORS=ON -DSIM_WARNINGS_AS_ERRORS=ON -DCHEETAH_RATELESS_BUILD_TESTS=OFF -DBUILD_TESTING=OFF`; zero test-hook symbols in `libcheetah_rateless.a`), running over real Linux `AF_INET` / `SOCK_DGRAM` loopback sockets (`--order fixed --repeats 1`) on an idle host.
- **Outcome:** `84` runs = `79` verified passes + `5` expected protocol-limit skips (`2c` RaptorQ `unsupported_horizon`; `3a`, `3c`, `3d`, `3f` CauchyCaterpillar `unsupported_w`), `0` unbuilt-competitor skips, `0` errors, `0` kernel UDP drops, and `100%` byte-exact verification on every passing run.
- **Seeds:** each scenario uses a fixed seed derived from base seed `20260401` (recorded per row in the CSV/JSON `seed` column), so every codec in a scenario sees the identical impairment trace. Bold highlights the best raw JSON value in each column (where values differ; in Use Case 3, `Cond. G2G p99` is only bolded when every passing variant delivers 100% of eligible frames so partial-delivery survivor bias is never bolded).

### Use Case 1: WAN, Bursty Wi-Fi, Heavy-Loss & `K+1` Verified File Transfer (`udp_file_transfer`)

`Wall Goodput` includes setup and whole-object SHA-256 / byte-exact verification (`~30 ms` on 4 blocks); `Transfer-Only Goodput` isolates `phase_codec_encode_ms + phase_channel_io_ms + phase_codec_decode_ms`.

**1a — WAN (`K = 1024`, `S = 1408 B`, 4 blocks, 5% random loss + 5% reorder):**

| Codec / Variant | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | Byte-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (`compact` M1-Var) | `0.00` | `8.13%` | `76.7 MB/s` | `511.2 MB/s` | **`251.7 / 381.3 us`** | YES |
| Serval (`legacy16`) | `0.00` | `8.76%` | **`81.9 MB/s`** | **`513.5 MB/s`** | `287.2 / 491.7 us` | YES |
| Serval (`session6`) | `0.00` | **`8.02%`** | `79.1 MB/s` | `513.3 MB/s` | `269.8 / 425.7 us` | YES |
| Wirehair V1 | `0.00` | `8.13%` | `77.3 MB/s` | `354.3 MB/s` | `577.0 / 792.3 us` | YES |
| Wirehair V2 | `0.00` | `8.13%` | `72.2 MB/s` | `307.5 MB/s` | `1092.7 / 1205.8 us` | YES |
| RaptorQ (RFC 6330) | `0.00` | `8.13%` | `72.4 MB/s` | `313.9 MB/s` | `1462.6 / 1755.8 us` | YES |

*(Candidly: on total wall time, which includes loopback and ~30 ms verification overhead, default `compact` M1-Var (`76.7 MB/s`) trails Wirehair V1 (`77.3 MB/s`) slightly, while `legacy16` (`81.9 MB/s`) and `session6` (`79.1 MB/s`) lead. On `Transfer-Only Goodput`, Serval leads Wirehair V1/V2 and RaptorQ by `1.44x–1.66x` (`511.2` vs `354.3 / 307.5 / 313.9 MB/s`) and solves `2.29x–5.81x` faster at p50.)*

**1b — Bursty Wi-Fi (`K = 1024`, `S = 1408 B`, 4 blocks, Gilbert 10% loss, `mean_burst = 6`, 4 ms jitter):**

| Codec / Variant | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | Byte-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (`compact` M1-Var) | `0.00` | `17.49%` | **`80.5 MB/s`** | **`470.1 MB/s`** | **`337.0 / 599.8 us`** | YES |
| Wirehair V1 | `0.00` | `17.49%` | `74.4 MB/s` | `352.8 MB/s` | `450.2 / 931.4 us` | YES |
| Wirehair V2 | `0.00` | `17.49%` | `72.7 MB/s` | `315.2 MB/s` | `1005.6 / 1324.2 us` | YES |
| RaptorQ (RFC 6330) | `0.00` | `17.49%` | `72.8 MB/s` | `296.4 MB/s` | `1719.2 / 1960.8 us` | YES |

**1c — Large-Block Heavy Loss (`K = 4096`, `S = 1408 B`, 2 blocks, 30% random loss):**

| Codec / Variant | Extra Pkts > K | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | Byte-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (`compact` M1-Var) | `0.00` | `46.82%` | **`77.0 MB/s`** | **`377.3 MB/s`** | **`2651.1 / 2898.8 us`** | YES |
| Wirehair V1 | `0.00` | `46.82%` | `73.1 MB/s` | `289.4 MB/s` | `3381.6 / 3973.8 us` | YES |
| Wirehair V2 | `0.00` | `46.82%` | `75.7 MB/s` | `317.9 MB/s` | `4044.0 / 4374.3 us` | YES |
| RaptorQ (RFC 6330) | `0.00` | `46.82%` | `72.5 MB/s` | `257.4 MB/s` | `7721.1 / 8190.3 us` | YES |

**1d (Wave D `7.4a`) — Single-Packet Corruption Catch via `K+1` Syndrome Check (`K = 1024`, `S = 1408 B`, 4 blocks, 5% random loss + 5% reorder):**

| Codec / Variant | Decode Extras > K (excl. verify) | Wire Overhead | Wall Goodput | Transfer-Only Goodput | Decode Solve p50 / p99 | `7.4a` Verify / Flips Caught | Byte-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Serval (Wave D `7.4a` K+1 verify + bitflip catch)** | `0.00` | `8.08%` | **`80.4 MB/s`** | `552.9 MB/s` | `139.6 /` **`265.6 us`** | **`4/4`** (`30.2 us` p50; flips **`4/4`**) | YES |
| Serval (`compact` M1-Var baseline) | `0.00` | **`7.98%`** | `80.3 MB/s` | **`553.8 MB/s`** | **`139.1`** `/ 361.1 us` | — | YES |
| Wirehair V1 | `0.00` | **`7.98%`** | `75.3 MB/s` | `368.6 MB/s` | `434.4 / 679.3 us` | — | YES |
| Wirehair V2 | `0.00` | **`7.98%`** | `75.7 MB/s` | `331.3 MB/s` | `935.8 / 1149.4 us` | — | YES |
| RaptorQ (RFC 6330) | `0.00` | **`7.98%`** | `72.2 MB/s` | `308.8 MB/s` | `1629.0 / 1896.8 us` | — | YES |

*(With `--verify-extra-packet --inject-bitflip`, Serval checks the `(K+1)`-th distinct UDP packet per block via `FountainDecoder::verify_extra_packet()` with zero wire-format changes (`+0.10` percentage points wire overhead: `8.08%` vs `7.98%`), verifying `4/4` authentic blocks (`30.2 us` p50 / `278.0 us` p99) and deterministically catching `4/4` injected 1-bit payload flips at nearly identical transfer-only goodput (`552.9` vs `553.8 MB/s`). Wire overhead across `1a–1d` reflects `UdpChannel` wire bytes including `28 B` IPv4+UDP headers; Wirehair V2's out-of-band `32 B/block` canonical profile descriptor is tracked separately in `session_descriptor_bytes_total` and `wire_overhead_incl_descriptor_pct`.)*

### Use Case 2: Optical Data Diode Carousel (`udp_data_diode`)

**2a — Staggered Multi-Receiver Joins (`K = 1024`, `S = 1408 B`, 100 Mbps, 5% loss, joins at `0 / 200 / 500 ms`):**

| Codec / Variant | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Extra Pkts > K | RX Wire Ovh (to Done) | Emit p50 / p999 / max (us) | Decode Solve p50 / p99 | Byte-Exact |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (`compact` M1-Var) | `3/3` | `1024..6480` | `118.3 / 123.3 / 124.7` | `0.00` | `2.49%` | **`0.15`** / `46.7` / `243.8` | **`393.0 / 441.0 us`** | YES |
| Wirehair V1 | `3/3` | `1024..6480` | `118.3 / 123.3 / 124.7` | `0.00` | `2.49%` | `0.26` / `1.5` / `3.7` | `799.6 / 1058.9 us` | YES |
| Wirehair V2 | `3/3` | `1024..6480` | `118.3 / 123.3 / 124.7` | `0.00` | `2.49%` | `0.29` / **`1.4`** / **`2.0`** | `1206.1 / 1247.6 us` | YES |
| RaptorQ (RFC 6330) | `3/3` | `1024..6480` | `118.3 / 123.3 / 124.7` | `0.00` | `2.49%` | `0.46` / `1.7` / `4.9` | `1715.9 / 1933.2 us` | YES |

**2b — Mid-Carousel High-Offset Sample (`start_repair_id = 1,000,000`, first packet ID `1,001,024`, ~116 s offset at 100 Mbps, joins at `0 / 200 ms`, 5% loss):**

| Codec / Variant | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Extra Pkts > K | RX Wire Ovh (to Done) | Emit p50 / p999 / max (us) | Decode Solve p50 / p99 | Byte-Exact |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (`compact` M1-Var) | `2/2` | `1001024..1003881` | `118.4 / 124.9` | `0.00` | `2.56%` | **`0.17`** / `34.1` / `556.7` | **`471.4 / 505.8 us`** | YES |
| Wirehair V1 | `2/2` | `1001024..1003881` | `118.4 / 124.9` | `0.00` | `2.56%` | `0.25` / `1.4` / `2.1` | `750.1 / 789.8 us` | YES |
| Wirehair V2 | `2/2` | `1001024..1003881` | `118.4 / 124.9` | `0.00` | `2.56%` | `0.29` / **`1.4`** / **`1.9`** | `1212.2 / 1258.8 us` | YES |
| RaptorQ (RFC 6330) | `2/2` | `1001024..1003881` | `118.4 / 124.9` | `0.00` | `2.56%` | `0.65` / `6.3` / `262.6` | `2375.2 / 2901.8 us` | YES |

**2c — Deep-Offset Horizon Sample (`start_repair_id = 4,000,000,000`, first packet ID `4,000,001,024`, joins at `0 / 200 ms`, 5% loss):**

| Codec / Variant | Status | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Extra Pkts > K | RX Wire Ovh (to Done) | Emit p50 / p999 / max (us) | Decode Solve p50 / p99 | Byte-Exact |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval (`compact` M1-Var) | `ok` | `2/2` | `4000001024..4000003877` | `118.9 / 124.7` | `0.00` | `2.63%` | **`0.18`** / `37.5` / `446.6` | **`516.0 / 528.5 us`** | YES |
| Wirehair V1 | `ok` | `2/2` | `4000001024..4000003877` | `118.9 / 124.7` | `0.00` | `2.63%` | `0.24` / **`1.4`** / **`2.5`** | `797.4 / 826.0 us` | YES |
| Wirehair V2 | `ok` | `2/2` | `4000001024..4000003877` | `118.9 / 124.7` | `0.00` | `2.63%` | `0.28` / `1.9` / `3.4` | `1208.3 / 1230.1 us` | YES |
| RaptorQ (RFC 6330) | `unsupported_horizon` (24-bit ESI wall) | — | — | — | — | — | — | — | — |

**2d (Wave D `F3-Alt`) — Epoch-Boundary Carousel Emit Tail (`K = 16384`, `S = 1408 B`, 1 Gbps, 5% loss, joins at `0 / 400 ms`, crosses Epoch 0 -> Epoch 1 at coordinate `65,536` with `rx1` epoch-straddling):**

| Codec / Variant | Receivers Done | Packet IDs Tested | Join-to-Complete (ms) | Extra Pkts > K | RX Wire Ovh (to Done) | Emit p50 / p999 / max (us) | Epoch-Xing Max (us) | Decode Solve p50 / p99 | Byte-Exact |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Serval (Wave D `F3-Alt` `inc_rebase`)** | `2/2` | `16384..68342` | `197.9 / 199.3` | `0.00` | `2.49%` | `0.19` / `48.0` / `2577.4` | `20.6` | `10313.9 / 11708.1 us` | YES |
| Serval (`default` rebase) | `2/2` | `16384..68342` | `197.9 / 199.3` | `0.00` | `2.49%` | **`0.16`** / `14.3` / `5333.1` | `5333.1` | **`9933.4 / 11215.3 us`** | YES |
| Wirehair V1 | `2/2` | `16384..68342` | `197.9 / 199.3` | `0.00` | `2.49%` | `0.35` / `5.6` / `24.9` | **`0.4`** | `27567.4 / 27825.5 us` | YES |
| Wirehair V2 | `2/2` | `16384..68342` | `197.9 / 199.3` | `0.00` | `2.49%` | `0.35` / `4.8` / **`10.9`** | `0.4` | `23040.6 / 23337.2 us` | YES |
| RaptorQ (RFC 6330) | `2/2` | `16384..68342` | `197.9 / 199.3` | `0.00` | `2.49%` | `0.75` / **`4.2`** / `278.8` | `0.6` | `46497.3 / 47153.2 us` | YES |

*(Tradeoffs in Use Case 2: `RX Wire Ovh (to Done)` reports `mean_rx_wire_needed_overhead_pct` — received wire overhead through each receiver's completion, excluding post-completion carousel traffic (`mean_rx_wire_overhead_pct` across the full simulation window is `225.3%` in `2a`, `87.8%` in `2b`, `87.3%` in `2c`, and `105.7%` in `2d`). Serval leads all competitors on median per-packet emit (`0.15–0.19 us`) and receiver decode solve (`1.55x–5.04x` faster p50 across `2a–2d`: `1.55x–2.78x` vs Wirehair V1, `2.23x–3.07x` vs Wirehair V2, and `4.37x–5.04x` vs RaptorQ), and reaches repair offset `4,000,000,000` past RaptorQ's RFC 6330 24-bit ESI cap of `16,777,215` (Serval's full $`2^{32}`$ exact-MDS horizon follows from [Theorem 4.2 (Ch 3 §4.3, Horizon-Free Swap-Ratio Decoding)](../docs/math/03-mode1-core-and-swap-ratio.md#43-theorem-42-horizon-free-swap-ratio-decoding)). Candidly, Wirehair V1/V2 maintain much tighter per-packet emit tails (`p999 = 1.4–5.6 us`, `max = 1.9–24.9 us`) than Serval's periodic DFS leaf-fill and block-transition spikes. In `2d`, opt-in `--incremental-epoch-rebase` (`F3-Alt`) cuts the Epoch 0 -> Epoch 1 cliff by **`259.5x`** (`5,333.05 -> 20.55 us`; `5,333.1 -> 20.6 us` rounded) and cuts overall `emit_max` by `2.07x` (`5,333.1 -> 2,577.4 us`), trading a higher `emit_p999` (`14.3 -> 48.0 us`) from amortized pacing work while keeping `2.23x–4.51x` faster receiver decode (`10.3 ms` vs `23.0–46.5 ms`).)*

### Use Case 3: Real-Time Live Video (`udp_live_video`)

All Use Case 3 runs use `S = 1200 B` (`r = 0.25` in `3a–3e`, `r = 0.60` in `3f`) with Serval's Wave-D default `verify_wire_consistency = false` (trust-transport mode). `Cond. G2G p99` is computed over delivered frames only (`ok/elig`), whereas `Uncond. G2G p99` treats permanently lost frames as `inf` (eliminating survivor bias when a codec drops frames). `Emit Repair` is sender-side per-repair encode time; `Decode-Feed` is receiver-side per-datagram decode time; `Total Wire Ovh` includes `28 B` IPv4+UDP headers with total sender UDP wire bytes in parentheses. **Configured vs. observed repair windows:** Serval and CauchyCaterpillar stay strictly within configured `W` (`observed_repair_window_max <= W`), whereas Siamese's un-ACKed encoder window grows past configured `W` on these one-way streams (`observed_repair_window_max` reaches `3,124` at `3b` configured `W = 128` [`24.4x`], `6,528–7,812` at `3a`/`3c`/`3e` configured `W = 1,024`, and `10,415–13,020` at `3d`/`3f` configured `W = 4,096`).

**3a — 60 fps, 25 Mbps over Bursty Wi-Fi (configured `W = 1024`, 180 frames, Gilbert 5% loss, `mean_burst = 5`, 3 ms jitter, 5% reorder):**

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Emit Repair p50 / p99 | Decode-Feed p99 | Header (src / rep) | Total Wire Ovh (bytes) | Byte-Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (`compact` M2-Var) | `ok` | `41.67% -> 0.00%` | `64.56 ms` (`180/180`) | `64.56 ms` | **`1.412`** `/ 4.807 us` | **`7.008 us`** | `5.00 / 8.00 B` | `28.50%` (`12,046,104`) | YES |
| Serval GF16 (`legacy32`) | `ok` | `41.67% -> 0.00%` | `64.56 ms` (`180/180`) | `64.56 ms` | **`1.412`** `/ 4.932 us` | `7.034 us` | `9.00 / 33.00 B` | `29.35%` (`12,126,177`) | YES |
| Serval GF16 (`relative` M2-R + 24 B auth) | `ok` | `41.67% -> 0.00%` | **`64.56 ms`** (`180/180`) | **`64.56 ms`** | **`1.412`** `/ 8.277 us` | `8.685 us` | `5.00 / 7.00 B` | `30.98%` (`12,278,511`) | YES |
| Serval GF16 (`relative_f2` F2 + 24 B auth) | `ok` | `41.67% -> 0.00%` | `64.56 ms` (`180/180`) | `64.56 ms` | `1.452 / 7.862 us` | `8.228 us` | **`2.00 / 5.97 B`** | `30.71%` (`12,253,058`) | YES |
| Serval GF32 (`compact` M2-Var) | `ok` | `41.67% -> 0.00%` | `64.57 ms` (`180/180`) | `64.57 ms` | `1.762 / 5.597 us` | `9.192 us` | `5.00 / 9.00 B` | `28.52%` (`12,048,057`) | YES |
| Siamese (native compact varint) | `ok` | `41.67% -> 0.00%` | `64.74 ms` (`180/180`) | `64.74 ms` | `3.164 /` **`3.811 us`** | `12.386 us` | `2.98 / 8.97 B` | **`28.35%`** (**`12,032,242`**) | YES |
| CauchyCaterpillar (native compact LEB128) | `unsupported_w` (`W <= 192` cap) | — | — | — | — | — | — | — | — |

*(At `W = 1024`, Serval `M2-Var` beats Siamese on emit p50 (`1.412` vs `3.164 us`), decode-feed p99 (`7.008` vs `12.386 us`), and frame G2G p99 (`64.56` vs `64.74 ms`), while Siamese keeps the lower emit p99 (`3.811` vs `4.807 us`) and bare-UDP wire overhead (`28.35%` vs `28.50%`). Inside an authenticated transport, `relative_f2` F2 drops incremental codec framing to `0.291%` (`2.00 / 5.97 B`, `27,278 B` vs Siamese `40,822 B`).)*

**3b — 120 fps Low-Latency Video (configured `W = 128`, 240 frames, 15 Mbps, Gilbert 4% loss, `mean_burst = 3`, 2 ms jitter; all three codecs head-to-head):**

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Emit Repair p50 / p99 | Decode-Feed p99 | Header (src / rep) | Total Wire Ovh (bytes) | Byte-Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (`compact` M2-Var) | `ok` | `16.25% -> 0.00%` | `32.08 ms` (`240/240`) | `32.08 ms` | `1.242 / 4.863 us` | `6.735 us` | `5.00 / 8.00 B` | `28.49%` (`4,818,441`) | YES |
| **Serval GF16 (`short` M2-Short)** | `ok` | `16.25% -> 0.00%` | **`32.07 ms`** (`240/240`) | **`32.07 ms`** | `1.312 / 2.541 us` | `6.944 us` | `2.92 / 6.00 B` | **`28.28%`** (**`4,810,373`**) | YES |
| Serval GF16 (`relative` M2-R + 24 B auth) | `ok` | `16.25% -> 0.00%` | `32.07 ms` (`240/240`) | `32.07 ms` | `1.292 / 2.420 us` | `6.914 us` | `5.00 / 7.00 B` | `30.97%` (`4,911,404`) | YES |
| Serval GF16 (`relative_f2` F2 + 24 B auth) | `ok` | `16.25% -> 0.00%` | `32.07 ms` (`240/240`) | `32.07 ms` | `1.372 / 4.808 us` | `6.974 us` | **`2.00 / 5.00 B`** | `30.68%` (`4,900,467`) | YES |
| Siamese (native compact varint) | `ok` | `16.25% -> 0.00%` | `32.09 ms` (`240/240`) | `32.09 ms` | **`1.182 / 1.438 us`** | `10.979 us` | `2.96 / 8.92 B` | `28.34%` (`4,812,781`) | YES |
| CauchyCaterpillar (native compact LEB128) | `ok` | `16.25% -> 0.00%` | `32.10 ms` (`240/240`) | `32.10 ms` | `2.494 / 6.414 us` | **`3.890 us`** | `2.96 / 5.92 B` | `28.28%` (`4,810,438`) | YES |

*(At `W = 128`, Serval `M2-Short` beats both Siamese and CauchyCaterpillar on bare-UDP wire bytes (`4,810,373` vs `4,812,781 / 4,810,438`) and frame G2G p99 (`32.07` vs `32.09 / 32.10 ms`), and beats CCat on emit p50/p99 and Siamese on decode-feed p99. Candidly, Siamese wins emit p50/p99 (`1.182 / 1.438 us` vs `1.312 / 2.541 us`), and CCat wins decode-feed p99 (`3.890` vs `6.944 us`).)*

**3c — 60 fps Video + Deterministic `E = 128` Blackout (configured `W = 1024`, 150 frames, 25 Mbps, 128-datagram blackout at TX packet 500 dropping `103` source packets; within Siamese's `E <= 255`):**

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recovery | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Emit Repair p50 / p99 | Decode-Feed p99 | Header (src / rep) | Total Wire Ovh (bytes) | Byte-Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (`compact` M2-Var) | `ok` | `2.00% -> 0.00%` | `100.0%` (`103/103`) | **`179.91 ms`** (`150/150`) | **`179.91 ms`** | **`1.282`** `/ 4.948 us` | **`1.058 us`** | `5.00 /` **`8.00 B`** | `28.49%` (`10,069,875`) | YES |
| Siamese (native compact varint) | `ok` | `2.00% -> 0.00%` | `100.0%` (`103/103`) | `180.41 ms` (`150/150`) | `180.41 ms` | `2.925 /` **`3.556 us`** | `11.073 us` | **`2.98`** `/ 8.96 B` | **`28.34%`** (**`10,058,254`**) | YES |
| CauchyCaterpillar (native compact LEB128) | `unsupported_w` (`W <= 192` cap) | — | — | — | — | — | — | — | — | — |

*(Both Serval and Siamese recover `103/103` blackout packets; Serval beats Siamese on emit p50 (`1.282` vs `2.925 us`), decode-feed p99 (`1.058` vs `11.073 us`, `10.5x`), and G2G p99 (`179.91` vs `180.41 ms`), while Siamese leads on emit p99 (`3.556` vs `4.948 us`) and bare-UDP wire bytes (`28.34%` vs `28.49%`).)*

**3d — 60 fps Video + Severe `E = 512` RF Blackout (configured `W = 4096`, 300 frames, 25 Mbps, 512-datagram blackout at TX packet 500 dropping `410` consecutive source packets; past Siamese's `E <= 255`):**

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recovery | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Emit Repair p50 / p99 | Decode-Feed p99 | Header (src / rep) | Total Wire Ovh (bytes) | Byte-Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Serval GF16 (`compact` M2-Var)** | `ok` | **`3.33% -> 0.00%`** | **`100.0%`** (`410/410`) | `754.97 ms` (`300/300`) | **`754.97 ms`** | **`2.093`** `/ 13.468 us` | **`1.842 us`** | `5.00 /` **`8.00 B`** | `28.50%` (`20,076,840`) | YES |
| Serval GF32 (`compact` M2-Var) | `ok` | **`3.33% -> 0.00%`** | **`100.0%`** (`410/410`) | `755.03 ms` (`300/300`) | `755.03 ms` | `2.634 / 20.347 us` | `3.363 us` | `5.00 / 9.00 B` | `28.52%` (`20,080,095`) | YES |
| Siamese (native compact varint) | `ok` | `3.33% -> 3.33%` | `0.0%` (`0/410`, `E <= 255` cap) | `13.18 ms` (`290/300`) | `inf` | `10.867 /` **`12.744 us`** | `11.458 us` | **`2.99`** `/ 8.98 B` | **`28.35%`** (**`20,053,864`**) | YES |
| CauchyCaterpillar (native compact LEB128) | `unsupported_w` (`W <= 192` cap) | — | — | — | — | — | — | — | — | — |

*(Serval GF16 recovers all `410/410` blacked-out source packets (`300/300` frames, finite unconditional G2G p99 `754.97 ms`) and beats Siamese on emit p50 (`2.093` vs `10.867 us`, `5.19x`) and decode-feed p99 (`1.842` vs `11.458 us`, `6.22x`). Siamese recovers `0/410` (`E <= 255` cap, unconditional G2G p99 `inf`, conditional `13.18 ms` over only `290/300` delivered frames), while edging Serval GF16 on emit p99 (`12.744` vs `13.468 us`) and bare-UDP wire overhead (`28.35%` vs `28.50%`).)*

**3e — Late-Joining Live Viewer (`+1000 ms` join delay, 60 fps, 25 Mbps, configured `W = 1024`, 180 frames, Gilbert 5% loss, `mean_burst = 4`):**

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Emit Repair p50 / p99 | Decode-Feed p99 | Header (src / rep) | Total Wire Ovh (bytes) | Byte-Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Serval GF16 (`compact` M2-Var)** | `ok` | **`54.17% -> 0.00%`** | `479.71 ms` (`120/120`) | `479.71 ms` | **`1.322`** `/ 8.010 us` | `57.923 us` | `5.00 / 8.00 B` | `28.50%` (`12,046,104`) | YES |
| Serval GF16 (`relative` M2-R + 24 B auth) | `ok` | **`54.17% -> 0.00%`** | `479.67 ms` (`120/120`) | **`479.67 ms`** | `1.462 / 8.031 us` | `58.773 us` | `5.00 /` **`7.00 B`** | `30.98%` (`12,278,511`) | YES |
| Siamese (native compact varint) | `ok` | `54.17% -> 54.17%` (un-ACKed `ColumnStart`) | `13.02 ms` (`55/120`) | `inf` | `2.644 /` **`3.179 us`** | **`11.251 us`** | **`2.98`** `/ 8.97 B` | **`28.35%`** (**`12,032,242`**) | YES |

*(The late viewer recovers every eligible frame with Serval (`120/120`, unconditional G2G p99 `479.71 ms`, `99.2%` delivered within `500 ms`) versus `55/120` with Siamese (`inf` unconditional G2G p99, `45.8%` within `500 ms`). Serval beats Siamese on emit p50 (`1.322` vs `2.644 us`), while Siamese has lower emit p99 (`3.179` vs `8.010 us`), decode-feed p99 (`11.251` vs `57.923 us`), and bare-UDP wire bytes (`28.35%` vs `28.50%`).)*

**3f (Wave D `4B.1/4B.2/4B.4`) — Extreme `E = 2,048` Datagram Blackout (configured `W = 4096`, `r = 0.60`, 240 frames, 60 fps, 25 Mbps, 2,048-datagram blackout at TX packet 500 dropping `1,280` consecutive source packets, ~5x Siamese's `E <= 255` cap):**

| Codec / Variant | Status | Raw -> Post-FEC Frame Loss | Blackout Recovery | Cond. G2G p99 (ok/elig) | Uncond. G2G p99 | Emit Repair p50 / p99 | Decode-Feed p99 | Header (src / rep) | Total Wire Ovh (bytes) | Byte-Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Serval GF16 (`compact` M2-Var)** | `ok` | **`12.92% -> 0.00%`** | **`100.0%`** (`1280/1280`) | `1281.91 ms` (`240/240`) | **`1281.91 ms`** | **`0.470 / 10.411 us`** | `3.325 us` | `5.00 /` **`8.00 B`** | `64.54%` (`20,566,692`) | YES |
| Serval GF32 (`compact` M2-Var) | `ok` | **`12.92% -> 0.00%`** | **`100.0%`** (`1280/1280`) | `1282.29 ms` (`240/240`) | `1282.29 ms` | `0.531 / 11.687 us` | **`2.013 us`** | `5.00 / 9.00 B` | `64.59%` (`20,572,941`) | YES |
| Siamese (native compact varint) | `ok` | `12.92% -> 12.92%` | `0.0%` (`0/1280`, `E <= 255` cap) | `13.18 ms` (`209/240`) | `inf` | `10.375 / 12.894 us` | `11.631 us` | **`2.99`** `/ 8.98 B` | **`64.43%`** (**`20,551,829`**) | YES |
| CauchyCaterpillar (native compact LEB128) | `unsupported_w` (`W <= 192` cap) | — | — | — | — | — | — | — | — | — |

*(Serval GF16 and GF32 both recover `100.0%` (`1,280/1,280` source packets, `240/240` frames, finite unconditional G2G p99 `1,281.91 / 1,282.29 ms`) in a single Stage-3b batched solve (`4B.1/4B.2/4B.4`), beating Siamese on blackout recovery (`100%` vs `0%`), emit p50 (`0.470` vs `10.375 us`, `22.1x`), emit p99 (`10.411` vs `12.894 us`), and decode-feed p99 (`3.325` / `2.013` vs `11.631 us`). Siamese drops `31/240` frames (`unconditional G2G p99 = inf`) while keeping `0.12` percentage points lower bare-UDP wire overhead (`64.43%` vs `64.54%`).)*

### Use Case 4: Tiny-Packet VoIP & Multiplayer Game State (`udp_voip_gaming`)

All Use Case 4 runs use `r = 0.25`. `Codec Hdr Ovh` is incremental FEC header bytes over raw payload bytes (relevant inside an already-authenticated transport for `relative`/`relative_f2`); `Total Wire Ovh` includes `28 B` IPv4+UDP headers (and the `24 B` authenticated envelope for `relative`/`relative_f2`), with total sender UDP wire bytes in parentheses. **Configured vs. observed repair windows:** all three codecs stay within configured `W = 64` in `4a` and `4b` (`observed_repair_window_max = 64`), whereas in `4c` (configured `W = 128`) Siamese's un-ACKed encoder window grows to `observed_repair_window_max = 2,000` (`15.6x` configured `W`) while Serval and CauchyCaterpillar stay at `128`.

**4a — 50 Hz Opus VoIP (`S = 64 B`, configured `W = 64`, `1,000` source packets over `19.98 s` actual TX span / `20.00 s` nominal, `50 ms` deadline, Gilbert 5% loss, `mean_burst = 2.5`, 5 ms delay + 3 ms jitter):**

| Codec / Variant | Raw -> Post-FEC Loss | Raw -> Post-FEC Deadline Hit | Header (src / rep) | Codec Hdr Ovh | Total Wire Ovh (bytes) | Wire kbps | Emit Repair p50 / p99 | Decode-Feed p99 | Byte-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (`legacy32`) | `5.70% -> 0.00%` | `94.30% -> 94.70%` | `9.00 / 33.00 B` | `26.95%` | `106.64%` (`132,250`) | `53.0` | **`0.251 / 0.310 us`** | **`1.628 us`** | YES |
| Serval GF16 (`compact` M2-Var) | `5.70% -> 0.00%` | `94.30% -> 94.70%` | `5.00 / 8.00 B` | `10.94%` | `90.62%` (`122,000`) | `48.8` | `0.281 / 0.356 us` | `1.792 us` | YES |
| **Serval GF16 (`short` M2-Short)** | `5.70% -> 0.00%` | `94.30% -> 94.70%` | `2.74 / 6.00 B` | `6.63%` | **`86.32%`** (**`119,244`**) | **`47.7`** | `0.281 / 0.396 us` | `1.809 us` | YES |
| Serval GF16 (`relative` M2-R + 24 B auth) | `5.70% -> 0.00%` | `94.30% -> 94.70%` | `5.00 / 7.00 B` | `10.55%` | `137.11%` (`151,750`) | `60.8` | `0.290 / 0.457 us` | `1.775 us` | YES |
| Serval GF16 (`relative_f2` F2 + 24 B auth) | `5.70% -> 0.00%` | `94.30% -> 94.70%` | **`2.00 / 5.00 B`** | **`5.08%`** | `131.64%` (`148,250`) | `59.4` | `0.261 / 0.392 us` | `2.197 us` | YES |
| Siamese (native compact varint) | `5.70% -> 0.00%` | `94.30% -> 94.70%` | `2.87 / 6.81 B` | `7.15%` | `86.84%` (`119,575`) | `47.9` | `0.461 / 0.576 us` | `2.019 us` | YES |
| CauchyCaterpillar (native compact LEB128) | `5.70% -> 0.00%` | `94.30% -> 94.70%` | `2.87 / 5.81 B` | `6.76%` | `86.45%` (`119,325`) | `47.8` | `0.511 / 2.825 us` | `1.932 us` | YES |

**4b — 128 Hz Competitive FPS Game State (`S = 64 B`, configured `W = 64`, `2,000` ticks over `15.62 s` actual TX span / `15.625 s` nominal, `20 ms` deadline, Gilbert 3% loss, `mean_burst = 2`, 4 ms delay + 2 ms jitter):**

| Codec / Variant | Raw -> Post-FEC Loss | Raw -> Post-FEC Deadline Hit | Header (src / rep) | Codec Hdr Ovh | Total Wire Ovh (bytes) | Wire kbps | Emit Repair p50 / p99 | Decode-Feed p99 | Byte-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (`legacy32`) | `2.55% -> 0.00%` | `97.45% -> 98.10%` | `9.00 / 33.00 B` | `26.95%` | `106.64%` (`264,500`) | `135.5` | `0.290 /` **`0.360 us`** | `1.445 us` | YES |
| Serval GF16 (`compact` M2-Var) | `2.55% -> 0.00%` | `97.45% -> 98.10%` | `5.00 / 8.00 B` | `10.94%` | `90.62%` (`244,000`) | `125.0` | **`0.281`** `/ 0.361 us` | `1.409 us` | YES |
| **Serval GF16 (`short` M2-Short)** | `2.55% -> 0.00%` | `97.45% -> 98.10%` | `2.87 / 6.00 B` | `6.83%` | **`86.52%`** (**`238,744`**) | **`122.3`** | `0.300 / 0.380 us` | `1.411 us` | YES |
| Serval GF16 (`relative` M2-R + 24 B auth) | `2.55% -> 0.00%` | `97.45% -> 98.10%` | `5.00 / 7.00 B` | `10.55%` | `137.11%` (`303,500`) | `155.5` | `0.290 / 0.380 us` | `1.398 us` | YES |
| Serval GF16 (`relative_f2` F2 + 24 B auth) | `2.55% -> 0.00%` | `97.45% -> 98.10%` | **`2.00 / 5.00 B`** | **`5.08%`** | `131.64%` (`296,500`) | `151.9` | `0.290 / 0.681 us` | `1.719 us` | YES |
| Siamese (native compact varint) | `2.55% -> 0.00%` | `97.45% -> 98.10%` | `2.94 / 6.91 B` | `7.29%` | `86.97%` (`239,325`) | `122.6` | `0.471 / 0.561 us` | `1.198 us` | YES |
| CauchyCaterpillar (native compact LEB128) | `2.55% -> 0.00%` | `97.45% -> 98.10%` | `2.94 / 5.91 B` | `6.89%` | `86.58%` (`238,825`) | `122.3` | `0.501 / 0.570 us` | **`0.827 us`** | YES |

**4c — 128 Hz 128 B Game State + Bursty Loss & Reorder (`S = 128 B`, configured `W = 128`, `2,000` snapshots over `15.62 s` actual TX span / `15.625 s` nominal, `40 ms` deadline, Gilbert 8% loss, `mean_burst = 4`, 3% reorder, 5 ms delay + 2 ms jitter):**

| Codec / Variant | Raw -> Post-FEC Loss | Raw -> Post-FEC Deadline Hit | Header (src / rep) | Codec Hdr Ovh | Total Wire Ovh (bytes) | Wire kbps | Emit Repair p50 / p99 | Decode-Feed p99 | Byte-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Serval GF16 (`legacy32`) | `4.95% -> 0.05%` | `95.05% -> 95.70%` | `9.00 / 33.00 B` | `13.48%` | `65.82%` (`424,500`) | `217.5` | `0.360 / 0.431 us` | `1.590 us` | YES |
| Serval GF16 (`compact` M2-Var) | `4.95% -> 0.05%` | `95.05% -> 95.70%` | `5.00 / 8.00 B` | `5.47%` | `57.81%` (`404,000`) | `207.0` | `0.361 / 0.452 us` | `1.630 us` | YES |
| **Serval GF16 (`short` M2-Short)** | `4.95% -> 0.05%` | `95.05% -> 95.70%` | `2.87 / 6.00 B` | `3.42%` | **`55.76%`** (**`398,744`**) | **`204.3`** | **`0.331 / 0.391 us`** | **`1.455 us`** | YES |
| Serval GF16 (`relative` M2-R + 24 B auth) | `4.95% -> 0.05%` | `95.05% -> 95.70%` | `5.00 / 7.00 B` | `5.27%` | `81.05%` (`463,500`) | `237.4` | `0.370 / 0.431 us` | `1.579 us` | YES |
| Serval GF16 (`relative_f2` F2 + 24 B auth) | `4.95% -> 0.05%` | `95.05% -> 95.70%` | **`2.00 / 5.00 B`** | **`2.54%`** | `78.32%` (`456,500`) | `233.8` | `0.370 / 0.431 us` | `1.538 us` | YES |
| Siamese (native compact varint) | `4.95% -> 0.05%` | `95.05% -> 95.70%` | `2.94 / 8.87 B` | `4.03%` | `56.37%` (`400,309`) | `205.1` | `0.531 / 0.721 us` | `1.718 us` | YES |
| CauchyCaterpillar (native compact LEB128) | `4.95% -> 0.05%` | `95.05% -> 95.70%` | `2.94 / 5.87 B` | `3.44%` | `55.78%` (`398,809`) | `204.3` | `0.891 / 5.452 us` | `2.057 us` | YES |

### Serval `M2-Short` vs. Siamese & CauchyCaterpillar (Scenarios 3b, 4a, 4b, 4c)

In every scenario where all three Mode 2 codecs run head-to-head on bare UDP, post-FEC loss is identical across codecs. Deadline-hit rate is also identical across `4a–4c`, while `3b` runs without a playout deadline and its frame G2G p99 differs by under `0.03 ms`. The comparison therefore comes down to header bytes and CPU latency. Each cell lists Serval `M2-Short` vs. Siamese / CauchyCaterpillar:

| Metric | 3b Video (cfg `W = 128`) | 4a VoIP (`64 B`, cfg `W = 64`) | 4b FPS (`64 B`, cfg `W = 64`) | 4c Game (`128 B`, cfg `W = 128`) | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Emit repair p50 | `1.312` vs `1.182 / 2.494 us` | `0.281` vs `0.461 / 0.511 us` | `0.300` vs `0.471 / 0.501 us` | `0.331` vs `0.531 / 0.891 us` | **Beats both in 4a, 4b, 4c**; loses to Siamese in 3b |
| Emit repair p99 | `2.541` vs `1.438 / 6.414 us` | `0.396` vs `0.576 / 2.825 us` | `0.380` vs `0.561 / 0.570 us` | `0.391` vs `0.721 / 5.452 us` | **Beats both in 4a, 4b, 4c**; loses to Siamese in 3b |
| Total UDP wire bytes | `4,810,373` vs `4,812,781 / 4,810,438` | `119,244` vs `119,575 / 119,325` | `238,744` vs `239,325 / 238,825` | `398,744` vs `400,309 / 398,809` | **Beats both in all 4** (by `65–81 B` vs CCat) |
| Codec header overhead | `0.368%` vs `0.432% / 0.370%` | `6.63%` vs `7.15% / 6.76%` | `6.83%` vs `7.29% / 6.89%` | `3.42%` vs `4.03% / 3.44%` | **Beats both in all 4** |
| Avg source header | `2.92` vs `2.96 / 2.96 B` | `2.74` vs `2.87 / 2.87 B` | `2.87` vs `2.94 / 2.94 B` | `2.87` vs `2.94 / 2.94 B` | **Beats both in all 4** |
| Avg repair header | `6.00` vs `8.92 / 5.92 B` | `6.00` vs `6.81 / 5.81 B` | `6.00` vs `6.91 / 5.91 B` | `6.00` vs `8.87 / 5.87 B` | Beats Siamese; **loses to CCat** in all 4 |
| Decode-feed p99 | `6.944` vs `10.979 / 3.890 us` | `1.809` vs `2.019 / 1.932 us` | `1.411` vs `1.198 / 0.827 us` | `1.455` vs `1.718 / 2.057 us` | Mixed: **beats both in 4a, 4c**; beats Siamese in 3b; loses to CCat in 3b, 4b and Siamese in 4b |

*(3b codec header overhead uses the video app's `codec_framing_overhead_pct`, i.e. `13,805` vs `16,213 / 13,870` codec header bytes. As noted above, Serval and CCat stay within configured `W`, while Siamese's un-ACKed `observed_repair_window_max` reaches `3,124` in `3b` and `2,000` in `4c`.)*

**Key Takeaway on Tiny Packets (Scoped to Measured Wire Profiles):** Moving from `legacy32` (`9 B` source / `33 B` repair) to stateless `compact` `M2-Var` (`5 B` source / `8 B` repair for `< 2^32` seqs) cuts Serval's codec header overhead on `64 B` VoIP packets from `26.95%` to `10.94%` (`132,250` -> `122,000` total wire bytes). The stateless `short` `M2-Short` framing cuts it further to `6.63%` (`119,244` bytes, `47.7 kbps`), beating both Siamese's native varint (`7.15%`, `119,575` bytes, `47.9 kbps`) and CauchyCaterpillar's LEB128 (`6.76%`, `119,325` bytes, `47.8 kbps`) on bare UDP while also beating both on emit p50/p99 across all three tiny-packet scenarios (`4a–4c`: `0.281–0.331 us` p50 / `0.380–0.396 us` p99 vs Siamese `0.461–0.531 / 0.561–0.721 us` and CCat `0.501–0.891 / 0.570–5.452 us`). Candidly, CauchyCaterpillar keeps the smaller average repair header (`5.81–5.92 B` vs `M2-Short` `6.00 B`), Siamese wins emit p50/p99 on `3b` (configured `W = 128` video), and decode-feed p99 is mixed across `3b` and `4a–4c` (see table above). `M2-Short` retains full-width sequence numbers (`2..9 B` source headers, with `6–8 B` short canonical anchored GF16 repair headers whenever a packet's active repair span is at most `256` and `win_start < 2^32`, and `8–14 B` `M2-Var` repair headers otherwise, including for GF32), avoiding Siamese's `2^22` wrap / `E <= 255` caps and CauchyCaterpillar's hard `W <= 192` ceiling. Inside an already-authenticated transport (SRTP/QUIC/DTLS), `relative_f2` (`StreamRelativeFrame` F2: `2.00 B` source; `5.00 B` tiny GF16 repair for active span `<= 256`, `6.00 B` full GF16 repair for active span `> 256` [averaging `5.97 B` in `3a`], or `7.00 B` GF32 repair, span `< 32,768`) achieves the lowest incremental codec framing of any variant (`5.08%` on `64 B` VoIP/FPS, `2.54%` on `128 B` game state), ahead of `relative` `M2-R` (`10.55%` / `5.27%`); adding the standalone `24 B` HMAC-SHA256 + anti-replay envelope on bare UDP raises total bare-UDP wire overhead to `131.64%` (`F2`) and `137.11%` (`M2-R`) on `64 B` streams.
