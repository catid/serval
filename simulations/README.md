# Real-UDP & Live-Video Application Simulations (`simulations/`)

This directory contains two complementary, reproducible application simulation suites exercising compiled `libserval` on realistic network channels with byte-exact (`memcmp == 0`) recovery verification:

| Suite | Location | Transport & Channel Model | Workloads & Competitors |
| :--- | :--- | :--- | :--- |
| **1. `1080p60` 3-Layer Priority Video & `16`-Core SFU Relays** | [`simulations/uep_eval/`](uep_eval/README.md) | `81` real `x264`/`x265`/`SVT-AV1` `1080p60` bitstreams (`24` held-out `TL3_0B` traces in §5.1) under strict `<= 1.25x` chronological wire budget ($`B_{\mathrm{src}}(t) + B_{\mathrm{rep}}(t) + B_{\mathrm{rtcp\_nack}}(t) + B_{\mathrm{rtcp\_pli}}(t) + B_{\mathrm{retx}}(t) \le 1.25 \sum_{i \le t} L_{\mathrm{media}}(i)`$ across `20..120 ms` RTTs) + `1–16` core SFU relay bench | Serval Priority (`SERVAL_MODE_PRIORITY`), Serval General Rolling `R4`, Tuned & Time-Paced Expanding-Window Reed–Solomon |
| **2. Real Linux Loopback UDP Applications** | [`udp_live_video.cpp`](udp_live_video.cpp), [`udp_voip_gaming.cpp`](udp_voip_gaming.cpp), [`run_scenarios.py`](run_scenarios.py) | Real Linux `AF_INET` / `SOCK_DGRAM` loopback sockets (`::sendto` / `::recvmsg`) with deterministic Gilbert–Elliott bursty loss, RF blackouts (`32..2,048` dropped datagrams), jitter, reordering, duplication, and late-join gating | Unified Serval (`serval::Encoder` / `serval::Decoder`), [`catid/siamese`](https://github.com/catid/siamese), [`catid/CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar) |

See [`../README.md`](../README.md) for library overview, [`../BENCHMARKS.md`](../BENCHMARKS.md) for pinned `9980X` multi-ISA and `1080p60` benchmark tables, [`../math.md`](../math.md) and [`../math_details.md`](../math_details.md) (`29` Lean 4 theorems in [`../proofs/serval_v2_bounds/`](../proofs/serval_v2_bounds/README.md)) for mathematical foundations, and [`../code_math.md`](../code_math.md) for wire framing layouts.

---

## 1. Real Linux Loopback UDP Architecture & Fairness Guarantees

Both UDP socket applications share two building blocks:

- **[`common/udp_channel.hpp`](common/udp_channel.hpp) — Real Linux UDP Transport & Deterministic Channel Engine:**
  - Every surviving post-impairment, post-join datagram copy traverses real Linux `AF_INET` / `SOCK_DGRAM` loopback sockets (`127.0.0.1` ephemeral ports) via `::sendto()` and `::recvmsg(..., MSG_TRUNC)`.
  - **Submitted-Stream vs. Socket Wire Accounting:** Sender counters account for every datagram emitted by the sender (including packets dropped by simulated loss or blackouts before hitting the loopback socket), charging the full `28 B` IPv4 + UDP header on every datagram. Datagrams carry **only** authentic codec wire bytes (plus an explicit `24 B` RFC 2104 `HMAC-SHA256` + anti-replay authenticated transport envelope when `--framing relative`, `--framing relative_f2`, or `--transport authenticated24` is requested; zero hidden simulator side-channel metadata).
  - Supports deterministic, seedable **random** and **Gilbert–Elliott** 2-state bursty loss (with loss RNG isolated from survivor jitter/reorder/duplication RNG), single or periodic **blackouts**, **reordering**, **duplication**, **propagation delay + jitter**, fractional **token-bucket bitrate pacing**, optional wall-clock **`--realtime`** pacing, and multi-receiver **late-join gating**.
  - Reconciles expected post-impairment deliveries against verified `::recvmsg()` receives (`kernel_udp_drops == 0`) and fails closed on any silent socket drop.
- **[`adapters/sim_codecs.hpp`](adapters/sim_codecs.hpp), [`adapters/mode2_adapters.cpp`](adapters/mode2_adapters.cpp):**
  - Wraps unified Serval (`#include "serval/serval.hpp"`, `serval::Encoder` / `serval::Decoder`) alongside `Siamese` and `CauchyCaterpillar` behind uniform streaming adapter interfaces.
  - Gives external competitors their native compact framing (`Siamese` `1..3 B` `SerializeHeader_PacketNum` varint; `CauchyCaterpillar` canonical LEB128 sequence numbers + virtual-clock shim `libsim_ccat.so`) built as symbol-isolated shared libraries (`libsim_siamese.so`, `libsim_ccat.so`) so internal symbols never collide.
  - Surfaces architectural protocol limits cleanly via `CodecStatus` (`unsupported_w` for `CauchyCaterpillar` at `W > 192`, `unsupported_codec`, `invalid_argument`, `internal_error`; note that `bench_siamese.cpp` in the competitor benchmark harness separately classifies `E > 255` bursts as `unsupported_burst` due to `Siamese`'s 255-packet `GF(2^8)` recovery ceiling) and verifies every recovered payload byte via `memcmp == 0`.

---

## 2. Building & Running the Loopback UDP Applications

### Serval-Only Build (Zero Third-Party Dependencies)

```bash
cmake -S simulations -B /tmp/build_sims -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/build_sims --parallel
```

### Full Build (Serval + External Streaming Competitors)

```bash
bash bench/competitors/scripts/fetch_deps.sh
cmake -S simulations -B /tmp/build_sims -DCMAKE_BUILD_TYPE=Release \
  -DSIM_REQUIRE_COMPETITORS=ON -DSIM_WARNINGS_AS_ERRORS=ON
cmake --build /tmp/build_sims --parallel
```

### Running Individual UDP Scenarios

```bash
# 1. 60 fps 25 Mbps live video stream with a 512-datagram RF blackout (W = 4096, 25% repair):
/tmp/build_sims/udp_live_video --codec serval --window 4096 --repair-rate 0.25 \
  --fps 60 --bitrate-mbps 25 --frames 240 --loss-model blackout --blackout-start 120 --blackout-len 512

# 2. Deep blackout of 2,048 dropped datagrams (~1,280 source erasures at 60% repair,
#    ~5x Siamese's 255-packet recovery limit) across W = 4096:
/tmp/build_sims/udp_live_video --codec serval --window 4096 --repair-rate 0.60 \
  --fps 60 --bitrate-mbps 25 --frames 300 --loss-model blackout --blackout-start 100 --blackout-len 2048

# 3. 128 Hz 64 B multiplayer game ticks with a 20 ms capture-anchored playout deadline:
/tmp/build_sims/udp_voip_gaming --codec serval --framing compact --window 64 --packet-bytes 64 \
  --pps 128 --packets 1000 --repair-rate 0.25 --loss-model gilbert --loss-rate 0.05 --deadline-ms 20
```

### Running the Scenario Matrix (`run_scenarios.py`)

```bash
python3 -B simulations/run_scenarios.py --build-dir /tmp/build_sims --suite quick --fail-fast --out-dir /tmp/serval_sim_out
python3 -B simulations/run_scenarios.py --build-dir /tmp/build_sims --suite all --seed 20260401 --fail-fast --out-dir /tmp/serval_sim_out
```

---

## 3. `1080p60` 3-Layer Priority Video & Multi-Stream SFU Evaluation (`simulations/uep_eval/`)

Full details on the `1080p60` `TL3_0B` priority video trace evaluation (`24` held-out traces from the `81`-trace `x264`/`x265`/`SVT-AV1` suite: `8.55 s/min` simulated reference-chain freeze / `9.91 s/min` display-tick freeze vs. `9.34 / 10.14 s/min` time-paced EW-RS and `13.52 / 14.14 s/min` equal protection under `<= 1.25x` wire cap) and the `1–16` core multi-stream SFU relay benchmark (`203.4 GB/s` mean / `209.3 GB/s` median `GF(2^16)` encode, `198.7` / `204.1 GB/s` `GF(2^8)` encode, and `39.4` / `41.1 GB/s` SFU relay across `16` warm streams on `16` cores; `36.4` / `18.0 GB/s` mean [`35.6` / `17.9` median] across `512` cold concurrent streams) live in **[`simulations/uep_eval/README.md`](uep_eval/README.md)** and **[`BENCHMARKS.md` §5](../BENCHMARKS.md#5-built-in-3-tier-priority-media-streaming--116-core-sfu-relays)**.
