# Serval

**Zero-dependency C++20 exact-MDS rateless fountain & zero-delay causal sliding-window erasure coding library — the rateless and streaming counterpart to [`catid/cheetah`](https://github.com/catid/cheetah).**

Serval unites two complementary algebraic erasure codecs behind one clean C++20 API (`#include <serval.hpp>`, `namespace serval`, with zero-overhead `cheetah_rateless` compatibility aliases), `-fno-exceptions`, `-fno-rtti`, zero third-party dependencies, and zero hot-path heap allocations:

1. **Mode 1 — Exact-MDS Horizon-Free Block Fountain (`serval::FountainEncoder` / `serval::FountainDecoder`):**
   - **Exact-MDS 0.000% extra-packet overhead ($`\epsilon = 0`$) across the full $`2^{32}`$ horizon:** For any source block size **$`1 \le K \le 16{,}777{,}215`$ ($`2^{24} - 1`$)** with dyadic domain $`T = \operatorname{next\_pow2}(K)`$ and positive odd or aligned payload sizes $`S`$ within the codec's size and workspace limits, sources occupy `[0, K)`, shortened zeros occupy `[K, T)`, and repairs span **`[T, 2^32)`** (`2^32 - T` repairs — at least `4,278,190,080` distinct repairs even at $`K = 2^{24} - 1`$). Any $`K`$ distinct valid packets algebraically determine the source block bit-for-bit (`0 / 10,000` failures in each recorded $`K \in \{64, 1024\}, S = 1408\,\mathrm{B}, 50\%`$ trial cohort).
   - **Zero-shuffle lazy tier escalation ([math.md §4.1](math.md#41-quarter-plane-layout-theorem-41-lazy-tier-escalation-and-odd-length-framing)):** Setup uses the tier of $`T - 1`$ (`GF(2^8)` for $`T \le 256`$, `GF(2^16)` for $`256 < T \le 65{,}536`$, `GF(2^32)` for $`T > 65{,}536`$). Repair index `r` has wire ID `K + r` and coordinate `T + r`, and uses the wider of the setup tier and the coordinate tier (`GF(2^16)` from coordinate `256`, `GF(2^32)` from coordinate `65,536` out to `0xFFFFFFFF`) — with **zero** byte shuffling and **zero** `IFFT_0` recomputation.
   - **Online streaming setup & selective-NACK emission:** Incremental `ctz` tournament `IFFT_0` reduces *post-last-source* latency. At `K = 4096, S = 1408 B`, archived median time through the first repair was `294.941 us` from the last streaming source, `954.596 us` for the whole streaming path, and `640.207 us` for bulk encoding ([`results/baseline_pre_opt/serval_ttfr.csv`](results/baseline_pre_opt/serval_ttfr.csv)). `emit_repair_batch` packs aligned `w^1` micro-cosets via scratch, and `emit_repair_set` can evaluate arbitrary NACK target lists directly into caller buffers using cache-blocked scratch (cost-selecting transposed sparse evaluation for scattered Tier-2/3 groups).
   - **6-diagnostic horizon-free decoding (`FountainDecodeRegime`):** Dispatches across `ZeroLoss`, `RegimeA_Direct` (Direct Tiled Cauchy), `RegimeA_Residual` (Forward Residual Subtraction, with a small direct $`\mathbb{Z}_{255}/\mathbb{Z}_{65535}`$ log-domain inversion optimization for `GF8`/`GF16` at $`e_0 \le 256`$), `RegimeB_Dense` (Fast Full-Coset Shortcut & guarded compact slab-fused Swap-Ratio with shifted-$`\mathbb{F}_{2^{16}}`$ FWHT Tier-3 locators), `RegimeC_Sparse` (direct Cauchy for $`\min(k_s, e_0) \le`$ the configurable `sparse_direct_max_count`, default `32`, else frequency-cached `max_leaf = 8` binary subproduct tree), and `RegimeBC_Hybrid`. Decoding never allocates or iterates up to `max_packet_id` (max valid `packet_id = 0xFFFFFFFF - (T - K)`); workspace depends only on $`(K, S, \mathrm{cfg}, \text{threads})`$ — including packet slabs, worker scratch, a $`K(\lceil\log_2 K\rceil + 2) + (2K + 1)`$-element scalar subproduct-tree pool, and a $`4T(\log_2 T + 2)`$-element sparse frequency pool (see `FountainDecoder::required_workspace_bytes`).

2. **Mode 2 — Zero-Delay Causal Sliding-Window FEC (`serval::StreamEncoder` / `serval::StreamDecoder`):**
   - **Zero block-buffering emission delay:** Protects continuous sessions (consecutive sequence numbers up to `kStreamMaxSequence = UINT64_MAX - 32`) over a causal sliding window $`16 \le W \le 16{,}384`$ (positive odd or aligned payload sizes within the codec's size and workspace limits), ingesting source packets and emitting causal repairs immediately on demand without waiting for block boundaries (recovery latency depends on the rank of covering equations).
   - **Origin-Translated Subspace-Cauchy transforms ([math.md §5.2](math.md#52-theorem-51-origin-translated-subspace-cauchy-chunk-factorization)):** Groups sources into aligned `Flat256` chunks of size up to 256 packets (`16`-packet leaves for $`W \le 128`$, smaller cap for $`W < 512`$) and computes their coefficients on demand using unshifted pure-`GF(2^8)` twiddles (`IFFT_{V_g}`), folding each chunk via a single-read weighted pass into keyed-bijection parity micro-cosets ($`B_p = 16`$ in `GF(2^16)` default across ALL $`16 \le W \le 16{,}384`$, `GF(2^32)` explicit opt-in). Encoder-generated repair coordinates are disjoint from source coordinates and unique within one keyed permutation period (`32,768` `GF16` / `8,388,608` `GF32` repair sequences).
   - **3-stage causal staircase decoder:** Combines Stage 1/2 aligned chunk cancellation with Stage 3a degree-one peeling (`O(S)` to solve one row, plus an active-equation scan and `O(dS)` payload work to update `d` covering equations), Stage 3b guarded two-sided $`V_4`$-coset compressed Cauchy burst solving (with full cosets on both sides, the Stage 3b middle matrix multiply uses 1/16 as many payload MACs and 1/256 as many reciprocal denominator entries as the direct matrix multiply), and Stage 3c 0-masked pivoted RREF (`min(W, 1024)` cap) + interior Hall scans + dynamic multi-block Schur-complement wide staircase reduction, CSR spanning-forest cycle checks, recovery delivery via `StreamRecoverCallback` or pull FIFO `pop_recovered(&seq, buf)`, and scoped transactional rollback (`ComponentTx` reversible log + `EvictionTx` slot/equation backups).

> **Deep dive:**
> - **[math.md](math.md):** Textbook first-principles derivations, complete proofs of the 32-dimensional Artin–Schreier tower (`0x11B` / `u^2+u+0x20` / `v^2+v+0x2000`), `PhiLCH16`/`PhiLCH32`, Theorems 2.1–5.3, byte-level wire tables, worked hex decode traces, memory estimators, SIMD register-pressure analysis, and empirical calibration ledger.
> - **Benchmark Reports:** Full reproducible head-to-head benchmark report (`BENCHMARKS.md`, landing after the post-optimization idle sweep; current pre-sweep competitor baseline & methodology in [`results/competitors/SUMMARY.md`](results/competitors/SUMMARY.md)) against `wirehair` (V1 & V2), `raptorq`, `fecal`, `siamese`, `CauchyCaterpillar`, `swif-codec`, `cheetah`, and `leopard`.
> - **[bench/experiments/RESULTS.md](bench/experiments/RESULTS.md):** Isolated microarchitecture experiments (`exp1`–`exp6`, 13.8M Monte Carlo trials, Zen 5 1 KB stride-aliasing discovery, and 64-core Threadripper 9980X CCD scaling).

---

## Features & Engineering Guarantees

- **Strict Encoder/Decoder Thread-Count Independence (`T_enc != T_dec`):** Threading is strictly local to each encoder or decoder call via `serval::ParallelForFn` (`serval::ThreadPool` or caller executor). The codec selects a partition and worker cap by footprint, and `PhysicalFirst` requests physical-core affinity for helper threads where supported. For fixed inputs and repair IDs, sender worker count preserves wire bytes and receiver worker count preserves recovered source bytes (e.g., a 64-thread encoder and a 1-thread decoder, or 7 vs. 13), with zero shared thread configuration.
- **Bit-Exact Cross-ISA Wire Compatibility (Eight implemented backends, selected per target architecture):** Runtime CPUID/auxval dispatch selects among the backends compiled for the target architecture (`AVX-512+GFNI`, pure `AVX-512`, `AVX2+GFNI`, pure `AVX2`, `AVX-128`, `SSSE3`+`PCLMULQDQ`, `ARM64 NEON`, and portable `Scalar` C++20). In the audited GCC 13.3 and Clang 20.1.8 x86-64 Release builds, baseline TUs contained `0` disallowed SIMD, the six specialized SIMD objects had zero COMDAT groups, and the audited hot loops had zero vector spills under GCC 13.3 `-O3` (Clang 20.1.8 `-O3` records spills in the AVX-512 plain GF32 radix-4 loops and the AVX-512+GFNI GF16 out-of-place quarter kernel).
- **Zero Hot-Path Heap Allocations (`serval::Workspace`):** Persistent codec state, locator trees, FWHT buffers, and transform scratch carve deterministically from reusable 64-byte-aligned bump arenas (owned or `Workspace::from_external`) with scoped RAII rewinds and Zen 5 1 KB alias-free row strides (`alias_free_row_stride`).
- **Explicit Per-Mode Input Validation Contracts:**
  - *Mode 1 (`FountainDecoder`):* Mode 1 validates packet IDs and wire lengths. It reports `DuplicatePacket` for currently retained IDs and ignores trailing slack on padded source and Tier-1 packets. After `K` packets it can still retain lower-coordinate repairs. Surplus handling provides no payload-consistency or authentication guarantee.
  - *Mode 2 (`StreamDecoder`):* Mode 2 checks repair length, flags, field, window bounds, and repair-coordinate validity. It compares duplicate source payloads while retained and ignores already-evicted sources. It checks recovered-source padding and applicable cycle and degree-zero residuals. These checks provide no replay protection or payload authentication. On non-evicting calls, independently validated components may commit and invoke callbacks before an error is returned for a separate invalid component; applications must not infer that an error implies zero packets were delivered.
- **Zero-Dependency C++20 Core:** Core CMake builds require **zero** third-party libraries and **zero** Python, Rust, or Go toolchains. The working tree contains a C99-compatible ABI implemented in C++ (built by default in this checkout) and Python, Rust and Go example sources; runnable documentation, parity claims and wrapper timings await Phase-3 review (see [Use Case 5](#use-case-5--multi-language-bindings-c99-python-rust-go)). `BENCHMARKS.md` awaits the final idle sweep.
- **Permissive BSD-3-Clause License** — see [License.md](License.md).

---

## How Serval Works

1. **Full 32-Dimensional Iterated Artin–Schreier Tower (`GF(2^8) ⊂ GF(2^16) ⊂ GF(2^32)`):** Extending Cheetah-RS's `0x11B` $`\to`$ `u^2+u+0x20` $`\to`$ `v^2+v+0x2000` tower to all 32 Cantor basis dimensions $`W_{32}`$ (`kMaxTowerDim = 32`, enclosing the $`W_{24}`$ transform subspace `kMaxTransformDim = 24`) preserves unit vanishing constants ($`\rho_j = \kappa_j = s'_j \equiv 1`$) across all 32 stages ([math.md §2](math.md#2-the-32-dimensional-iterated-artinschreier-tower)). Upper stages of the unshifted transform collapse into subfields — pure `GF(2^8)` (`0.50` generic radix-2 muls/B/stage) and `GF(2^16)` (`0.75` muls/B/stage) — while shifted stages use the tier of their actual twiddles, and formal differentiation in the novel basis costs **zero field multiplications** (single-pass ascending register-blocked XORs: 16-row on AVX-512, 8-row on AVX2).
2. **Quarter-Plane Zero-Shuffle Escalation (Mode 1):** Every packet is stored as 4 contiguous quarter-planes of length $`L = \lceil S / 4 \rceil`$. Because zero-shift `IFFT_0` uses strictly subfield twiddles for $`T \le 256`$ and $`T \le 65{,}536`$, escalating repairs past `coord 255` or `coord 65,535` out to `4,294,967,295` reuses the exact same coefficient array with zero reshuffling. On the decoder side, Swap-Ratio interpolation ([math.md §4](math.md#4-mode-1-exact-mds-horizon-free-block-fountain)) eliminates $`O(\max\text{packet\_id})`$ memory and iteration (runtime still depends on active tier, density, and occupied block count), accelerated by shifted-`GF(2^16)` FWHT Tier-3 locators.
3. **Origin-Translated Subspace-Cauchy Sliding-Window Coding (Mode 2):** Aligning committed source chunks of size up to $`G = 256`$ inside $`V_{15}`$ translates each chunk to the origin so its `IFFT` uses pure-`GF(2^8)` twiddles ([math.md §5](math.md#5-mode-2-zero-delay-causal-sliding-window-coding)). A single-read weighted fold projects each chunk into keyed-bijection `V_4` parity micro-cosets, while Stage 3b applies two-sided `V_4`-coset compression: with full cosets on both sides, the Stage 3b middle matrix multiply uses 1/16 as many payload MACs and 1/256 as many reciprocal denominator entries as the direct matrix multiply.

---

## Common Use Cases & Head-to-Head Benchmarks

> **Measurement Methodology:** Rates use SI GB/s. Whole-block encode/decode goodput uses source-block bytes. Mode 2 trace goodput uses source payload bytes in the timed trace or slice. Repair-emission-only goodput uses emitted payload bytes. Each suite reports its timing statistic, and `multi_stream` aggregates streams. Native steady-state Mode 1 verifies produced output after each sample, reset-only timing checks status, and Wirehair V1 verifies after the repetition loop. SWIF encode-only probes use elapsed wall time. See each campaign for affinity and idle conditions (host: **AMD Ryzen Threadripper 9980X, 64C/128T, Zen 5, 8 CCDs × 32 MiB L3**; see [`results/competitors/environment.txt`](results/competitors/environment.txt)). Single-block multi-core (`1/8/32/64` workers on one block) and aggregate `multi_stream` runs are labeled separately, with all skipped, unsupported, and encode-only rows and RaptorQ's `65,528`-byte (`Al = 8`) symbol-size exception preserved verbatim. Full methodology and CSV artifacts live in [`results/`](results/) (and `BENCHMARKS.md` once the final post-optimization idle sweep finishes).

---

### Use Case 1 — Low-Latency Streaming / UDP / QUIC / Real-Time Media (Mode 2 Causal Sliding Window)

**Architecture:** When protecting interactive video/audio, game telemetry, or QUIC datagram streams, buffering $`K`$ packets into a block adds unacceptable delay. `serval::StreamEncoder` ingests source packets with **zero block-buffering emission delay** and emits causal Cauchy repair packets on demand over a sliding window of up to **`W = 16,384` packets** (compared to `W <= 192` in `CauchyCaterpillar` and `W <= 16,000` in `siamese`, where `siamese` caps per-window loss recovery at `255` packets). `serval::StreamDecoder` delivers committed recoveries as they become available via `StreamRecoverCallback` (ordered within each flush, not global sequence reassembly) or poll-based FIFO `dec.pop_recovered(&seq, buffer)`.

```cpp
#include <serval.hpp>
#include <cstring>
#include <vector>

struct RecoverCheck {
    size_t packet_bytes = 0;
    uint64_t expected_next = 40;
    uint32_t verified = 0;
    bool ok = true;
};

void on_recover(void* ctx, uint64_t seq, const uint8_t* data, size_t len) noexcept {
    auto* st = static_cast<RecoverCheck*>(ctx);
    if (!st || len != st->packet_bytes || seq != st->expected_next) {
        if (st) st->ok = false;
        return;
    }
    for (size_t b = 0; b < len; ++b) {
        if (data[b] != static_cast<uint8_t>((seq * 131u) ^ (b * 17u))) {
            st->ok = false;
            return;
        }
    }
    ++st->expected_next;
    ++st->verified;
}

int main() {
    serval::StreamConfig cfg{};
    cfg.window_size  = 1024;                             // Causal window W in [16, 16384]
    cfg.packet_bytes = 1408;                             // Payload size S (positive, within codec limits)
    cfg.parity_field = serval::StreamParityField::GF16;  // 2 half-planes, keyed bijection

    serval::Workspace enc_ws(serval::StreamEncoder::required_workspace_bytes(cfg));
    serval::Workspace enc_scr(serval::StreamEncoder::required_scratch_bytes(cfg));
    serval::Workspace dec_ws(serval::StreamDecoder::required_workspace_bytes(cfg));
    serval::Workspace dec_scr(serval::StreamDecoder::required_scratch_bytes(cfg));

    RecoverCheck check{cfg.packet_bytes};
    serval::StreamEncoder enc;
    serval::StreamDecoder dec;
    if (enc.reset(cfg, enc_ws) != serval::Status::Ok) return 1;
    if (dec.reset(cfg, dec_ws, {&on_recover, &check}) != serval::Status::Ok) return 1;

    std::vector<uint8_t> pkt(cfg.packet_bytes);
    std::vector<uint8_t> rep(enc.repair_wire_bytes());
    serval::RepairHeader hdr{};

    for (uint64_t seq = 0; seq < 128; ++seq) {
        for (size_t b = 0; b < cfg.packet_bytes; ++b) {
            pkt[b] = static_cast<uint8_t>((seq * 131u) ^ (b * 17u));
        }
        if (enc.add_source_packet(seq, pkt.data()) != serval::Status::Ok) return 1;
        if (seq < 40 || seq >= 48) {                     // Drop an 8-packet burst [40..47]
            if (dec.add_source_packet(seq, pkt.data(), dec_scr) != serval::Status::Ok) return 1;
        }
        if (seq >= 48 && seq < 56) {                     // 8 repairs recover [40..47] after this burst
            if (enc.emit_repair(rep.data(), &hdr, enc_scr) != serval::Status::Ok) return 1;
            if (dec.add_repair_packet(hdr, rep.data(), rep.size(), dec_scr) != serval::Status::Ok) {
                return 1;
            }
        }
    }
    // Optional: advance sender window early upon receiver ACK
    if (enc.advance_window(64) != serval::Status::Ok) return 1;
    return (check.ok && check.verified == 8u) ? 0 : 1;
}
```

*(Note: Explicit `Workspace&` arenas above guarantee zero heap allocations on hot paths; `ByteSpan` and `ConstByteSpan` types already exist in `include/cheetah_rateless/types.hpp`. Planned ergonomic additions include self-owned workspace-free Mode 2 overloads and portable little-endian `RepairHeader::serialize()`/`deserialize()` helpers.)*

#### Head-to-Head Benchmark — Mode 2 vs. `siamese`, `CauchyCaterpillar`, `swif-codec` (Full-Density `GF(256)` Sliding-Window RLC) & Direct SIMD Cauchy

<!-- FINAL_BENCH_TABLE_UC1 -->
*(Pending final post-optimization idle benchmark sweep — exact verified tables comparing `serval` Mode 2 vs. `catid/siamese`, `catid/CauchyCaterpillar`, `irtf-nwcrg/swif-codec`, and Direct SIMD Cauchy on encode GB/s and p99 repair-emission latency where measured, plus decoder GB/s and p50/p99 time to complete burst recovery for the decoder runs (Direct SIMD Cauchy supplies encode throughput and repair timings only), across burst sizes `E = 32..1024`, will be inserted here from `BENCHMARKS.md`.)*

#### Advantages vs. Limitations / When to Choose Another Library (Use Case 1)

- **Where Serval Mode 2 excels:**
  - **Wide sliding-window reach (`W` up to `16,384`) & deep burst recovery (`E = 32..1024+`):** At 1,408 payload bytes per packet and 20 ms RTT, a 5 Gbps payload rate gives a BDP of about 8,878 packets, within both Serval's and Siamese's window limits. At 10 Gbps it gives about 17,756 packets, above Serval's 16,384. A 1,024-loss burst exceeds Siamese's 255-loss cap and CCat's entire window. The SWIF reference decoder exceeded the harness budget for this cell (`skipped_slow`, encode-only row).
  - **Predictable `Flat256Ring` tail latency & compressed burst solving:** `Flat256` records completed raw chunks without an IFFT on source arrival; repair generation computes the unshifted `GF(2^8)`-twiddle IFFT as needed and applies the single-read weighted upper fold, avoiding Bentley–Saxe merge stalls. Stage 3b's two-sided $`V_4`$-coset compression cuts the full-coset middle multiply by `16×` in payload MACs and `256×` in reciprocal entries, while Stage 3c emits determined interior/prefix unknowns mid-burst. In the archived one-core `W=4096, E=1024` replay, the harness appended 1,024 covering tail repairs after the nominal 10% cadence. Median decoder processing time from the first surviving tail repair through complete burst recovery was `63.195 ms` at 1,408 B and `2.277 s` at 65,536 B ([`results/baseline_pre_opt/serval_mode2_vs_cauchy.csv`](results/baseline_pre_opt/serval_mode2_vs_cauchy.csv)).
  - **Transactional wire validation & degree-0 consistency check:** Rejects malformed headers, invalid coordinates, conflicting duplicate source packets while retained, and contradictory same-coordinate cycles cleanly, and checks a repair's degree-zero residual (`residual == 0` by default) when its window is retained and fully known. A nonempty repair starting before the retention floor is ignored after header validation. These checks provide no replay protection or payload authentication.
- **Real limitations & when to choose another library:**
  - **Small fixed windows (`W = 128`, light uniform loss):** At `W=128, S=1408`, 10% repair and 5% uniform loss, archived one-core encode/decode rates were `7.54/9.64 GB/s` for Siamese (`AVX2`) and `5.25/9.36` for CCat (`AVX2`) ([`results/competitors/mode2_streaming.csv`](results/competitors/mode2_streaming.csv)); the separate Serval `AVX2+GFNI` baseline recorded `4.47/3.40`. Choose `catid/siamese` or `catid/CauchyCaterpillar` when your window stays small and bursts stay well below Siamese's 255-packet limit.
  - **Staggered staircase `+0` rank stalls (Exp 1 trace-model observations):** An unmasked burst retained in the window is recoverable from enough distinct equations covering the same missing sources; under Exp 1's staggered multi-burst trace model at $`B_p = 16`$, default `GF16` observed `57 / 2,700,000` (`2.11 × 10^-5`) stalls at `+0`, `41 / 2,700,000` with `+1` ordinary tail-causal repair, and **`0 / 2,700,000`** with `+1` *covering* repair. Opt-in `StreamParityField::GF32` observed **`0 / 2,700,000`** at `+0` for $`B_p = 16`$ (`1 / 2,700,000` each at $`B_p \in \{4, 8\}`$ from an $`8 \times 8`$ $`V_2 = \mathbb{F}_4`$ field-independent syzygy), using four quarter-planes vs. two half-planes with field-dependent padding and scratch (`1,536 B` vs. `1,408 B` aligned rows at `S = 1408 B`).
  - **Odd-$`S`$ repair wire padding:** In `GF16` mode, odd $`S`$ adds `+1 B` to repair packets (`2 * ceil(S/2)`); in `GF32` mode, non-multiple-of-4 $`S`$ adds `1–3 B` (`4 * ceil(S/4)`). Source packets always remain exact $`S`$ bytes.

---

### Use Case 2 — File-Over-Time & Multicast Delivery (Mode 1 Exact-MDS Block Fountain, `S = 1408 B`)

**Architecture:** For object/file delivery over lossy UDP, satellite multicast, or asynchronous multi-receiver distribution, `serval::FountainEncoder` streams source packets online via a `ctz` tournament tree and emits an effectively unbounded sequence of distinct repair packets across **`[T, 2^32)`** (`T = next_pow2(K)`). Setup uses the tier of `T−1`. Repair index `r` has wire ID `K+r` and coordinate `T+r`, and uses the wider of the setup tier and coordinate tier (with zero re-encoding at either tier boundary). Any receiver — including late joiners catching repairs at `repair_idx = 1,000,000,000` — reconstructs the block bit-for-bit upon receiving **exact $`K`$ distinct valid packets (`0.000%` extra-packet overhead)**.

```cpp
#include <serval.hpp>
#include <cstdint>
#include <cstring>
#include <vector>

int main() {
    const uint32_t K = 1024;           // Any 1 <= K <= 16,777,215 (2^24 - 1)
    const size_t   S = 1408;           // MTU-sized payload (positive odd or aligned sizes within codec limits)
    const uint32_t missing = K / 2u;   // Drop all odd source indices below K

    // Guard slab arithmetic before allocating (size_t may be 32-bit).
    if (S == 0 || K > SIZE_MAX / S) return 1;
    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(S);
    if (max_wire == 0 || missing > SIZE_MAX / max_wire) return 1;

    std::vector<uint8_t> src(static_cast<size_t>(K) * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* row = src.data() + static_cast<size_t>(i) * S;
        // First 3 bytes distinguish every 24-bit row index (catches row swaps).
        for (size_t b = 0; b < S; ++b) row[b] = static_cast<uint8_t>((i >> (8u * (b % 3u))) ^ (17u * b));
        src_ptrs[i] = row;
    }

    // 1. Streaming online source encoding (zero hot-path heap allocations).
    serval::Workspace enc_ws(serval::FountainEncoder::required_workspace_bytes(K, S));
    serval::Workspace enc_scr(serval::FountainEncoder::required_emit_scratch_bytes(K, S));
    serval::FountainEncoder encoder;
    if (encoder.reset(K, S, enc_ws) != serval::Status::Ok) return 1;
    for (uint32_t i = 0; i < K; ++i) {
        if (encoder.add_source_packet(i, src_ptrs[i]) != serval::Status::Ok) return 1;
    }
    if (encoder.finalize_source() != serval::Status::Ok) return 1;

    // 2. Receive (K - missing) source packets + missing repairs (exact K total, 0% extra packets).
    serval::Workspace dec_ws(serval::FountainDecoder::required_workspace_bytes(K, S));
    serval::FountainDecoder decoder;
    if (decoder.reset(K, S, dec_ws) != serval::Status::Ok) return 1;

    for (uint32_t i = 0; i < K; i += 2) {
        if (decoder.add_packet(i, src_ptrs[i], S) != serval::Status::Ok) return 1;
    }
    std::vector<uint8_t> rep_slab(static_cast<size_t>(missing) * max_wire);
    std::vector<uint8_t*> rep_ptrs(missing);
    for (uint32_t r = 0; r < missing; ++r) rep_ptrs[r] = rep_slab.data() + static_cast<size_t>(r) * max_wire;

    // Valid nonempty batch range: count <= max_repair_count(K), start <= max_repair_count(K) - count.
    const uint32_t start_repair_idx = 1000000u;
    if (encoder.emit_repair_batch(start_repair_idx, missing, rep_ptrs.data(), enc_scr) != serval::Status::Ok) {
        return 1;
    }
    for (uint32_t r = 0; r < missing; ++r) {
        const uint32_t pid  = serval::FountainEncoder::repair_packet_id(K, start_repair_idx + r);
        const size_t   wlen = serval::FountainEncoder::repair_wire_bytes_for_index(S, K, start_repair_idx + r);
        if (decoder.add_packet(pid, rep_ptrs[r], wlen) != serval::Status::Ok) return 1;
    }

    // 3. Reconstruct all K source packets bit-for-bit.
    std::vector<uint8_t> out(static_cast<size_t>(K) * S);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
    if (decoder.decode(out_ptrs.data()) != serval::Status::Ok) return 1;
    return (std::memcmp(src.data(), out.data(), src.size()) == 0) ? 0 : 1;
}
```

#### Head-to-Head Benchmark — Mode 1 (`S = 1408 B`) vs. `wirehair` (V1 & V2), `raptorq`, `fecal` & Exact-$`K`$ Monte Carlo

<!-- FINAL_BENCH_TABLE_UC2 -->
*(Pending final post-optimization idle benchmark sweep — exact verified tables comparing `serval` Mode 1 vs. `catid/wirehair` (V1 & V2), `cberner/raptorq`, and `catid/fecal` on setup time, per-symbol repair emission latency/ceiling, recovery across `1%/5%/20%-burst/50%/99%/late-join@1B`, **Serval's 10,000-trial exact-`K` failure count**, and `2^32` horizon will be inserted here from `BENCHMARKS.md`.)*

#### Advantages vs. Limitations / When to Choose Another Library (Use Case 2)

- **Where Serval Mode 1 excels:**
  - **Exact MDS (0.000% extra-packet overhead):** Proven algebraically for all valid distinct packets. In the recorded 2026-12-09 comparison, separate drivers used the shared trial generator: Serval recorded **`0 / 10,000` failures** at `K = 64` and **`0 / 10,000`** at `K = 1024` (`S = 1408 B`, `50%` loss; [`results/baseline_pre_opt/serval_montecarlo.csv`](results/baseline_pre_opt/serval_montecarlo.csv)), while ([`results/competitors/mode1_montecarlo.csv`](results/competitors/mode1_montecarlo.csv)) `raptorq` had `43 / 10,000` (`K = 64`) and `51 / 10,000` (`K = 1024`) `+0` failures, Wirehair V2 needed at most `+1` overhead symbol, and Wirehair V1 reached maximum overheads of `+6` (`K = 64`) and `+109` (`K = 1024`).
  - **Massive block sizes (`K` up to `16,777,215`) & full `2^32` repair horizon:** Exceeds RFC 6330 RaptorQ (`K <= 56,403`, max ESI `16,777,215` inclusive / `< 2^24`) and Wirehair (`2 <= K <= 64,000`) by over **$`260\times`$ in max $`K`$**, without allocating or iterating up to `max_packet_id`.
  - **Low post-last-source setup latency & selective NACKs (`emit_repair_set`):** Incremental `ctz` streaming setup reduces post-last-source delay, and `emit_repair_set` evaluates arbitrary NACK subsets directly into caller buffers using cache-blocked scratch.
- **Real limitations & when to choose another library:**
  - **Extreme `99%` independent scattered loss:** These 99%-loss rows measure generation of the selected surviving repair IDs and decode of the received set. The repair span is approximately `99K/T` blocks (about `76` at `K = 50,000`), at $`\sim 1\%`$ density each. Here, binary $`O(N)`$ codes like **`catid/wirehair` (V1/V2)** (sparse binary XOR rows + small dense `GF(2^8)` core) generate and decode isolated random symbols substantially faster than algebraic LCH transforms — e.g., in the `2026-12-09` 1-core `AVX-512+GFNI` recorded comparison at `K = 4096, S = 1408 B, 99%` loss, Serval encodes/decodes at `0.1072 / 0.1757 GB/s` ([`results/competitors/serval_mode1.csv`](results/competitors/serval_mode1.csv)) vs. Wirehair V1 reuse at `2.2221 / 1.2300 GB/s` ([`results/competitors/mode1_fountain.csv`](results/competitors/mode1_fountain.csv); archived pre-opt `AVX2+GFNI` Serval was `0.0630 / 0.0560 GB/s`, [`results/baseline_pre_opt/competitors/serval_mode1.csv`](results/baseline_pre_opt/competitors/serval_mode1.csv)). At `K = 50,000`, Wirehair V1's encode ratio grows from `~20.7×` to `~29.4×` while its decode ratio moves from `~7.0×` to `~6.5×` (`K = 65,536` is `unsupported_K` for Wirehair). Choose `wirehair` if $`99\%`$ scattered loss is your primary operating point and probabilistic extra overhead is acceptable. Wirehair supports `2≤K≤64,000`.
  - **Non-power-of-two $`K`$ shortened padding:** Mode 1 pads $`[K, T)`$ ($`T = \operatorname{next\_pow2}(K)`$) with shortened zeros, so e.g. $`K = 50{,}000`$ executes on a $`T = 65{,}536`$ domain (mitigated by prefix pruning, with workload-dependent goodput impact vs. power-of-two $`K`$).
  - **Tier 2/3 odd-$`S`$ wire padding:** When $`S \not\equiv 0 \pmod{4}`$, Tier 2/3 repair packets carry `align_up(S, 4)` bytes (`+1` to `+3 B`) on the wire (`FountainEncoder::repair_wire_bytes_for_index(S, K, r)`). Source packets and Tier 1 repairs remain exact $`S`$ bytes.
  - **RFC 6330 wire-standard interoperability:** If you must interoperate over the standardized IETF RFC 6330 wire format, use **`cberner/raptorq`**.

---

### Use Case 3 — Bulk Storage / Object Sync / AI Checkpoints (`S = 64 KiB` & 64-Core Scaling)

**Architecture:** For large object sync, peer-to-peer dataset replication, and distributed AI model checkpoints (`S = 16 KiB..64 KiB`, multi-gigabyte blocks), `serval::ThreadPool` (with `AffinityPolicy::PhysicalFirst`, which requests physical-core affinity for helper threads where supported) dispatches zero-barrier 256 B / 512 B column slabs. The codec selects a partition and worker cap by footprint (`< 256 KiB -> 1T`, `< 16 MiB -> 1 CCD <= 8T`, `< 20 MiB -> 2 CCDs <= 16T`, `< 48 MiB -> 4 CCDs <= 32T`, `>= 48 MiB -> up to 64T`); actual scaling depends on footprint and partition (e.g., at `K = 4096, S = 65536` the 256 B-slab experiment recorded `26.12 GB/s` at 32T and `23.22 GB/s` at 64T, [`bench/experiments/RESULTS.md`](bench/experiments/RESULTS.md) Exp 6). Because threading is strictly local (**`T_enc != T_dec`**), for fixed inputs and repair IDs, sender worker count preserves wire bytes and receiver worker count preserves recovered source bytes — so a 64-core storage server and a 1-core or 4-core edge node interoperate bit-identically.

```cpp
#include <serval.hpp>
#include <cstdint>
#include <cstring>
#include <vector>

int main() {
    const uint32_t K = 256;    // 64 KiB packets, 16 MiB source block
    const size_t   S = 65536;
    const uint32_t lost = 64;

    // Guard slab arithmetic before allocating (size_t may be 32-bit).
    if (lost > K) return 1;
    if (S == 0 || K > SIZE_MAX / S) return 1;
    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(S);
    if (max_wire == 0 || lost > SIZE_MAX / max_wire) return 1;

    // Asymmetric thread counts: 8-thread sender, 4-thread receiver (100% bit-exact!).
    serval::ThreadPool enc_pool(8, serval::AffinityPolicy::PhysicalFirst);
    serval::ThreadPool dec_pool(4, serval::AffinityPolicy::PhysicalFirst);

    serval::Workspace enc_ws(serval::FountainEncoder::required_workspace_bytes(K, S));
    serval::Workspace enc_scr(serval::FountainEncoder::required_emit_scratch_bytes(K, S, 8));
    serval::Workspace dec_ws(serval::FountainDecoder::required_workspace_bytes(K, S, {}, 4));

    std::vector<uint8_t> src(static_cast<size_t>(K) * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* row = src.data() + static_cast<size_t>(i) * S;
        // First 3 bytes distinguish every 24-bit row index (catches row swaps).
        for (size_t b = 0; b < S; ++b) row[b] = static_cast<uint8_t>((i >> (8u * (b % 3u))) ^ (17u * b));
        src_ptrs[i] = row;
    }

    serval::FountainEncoder enc;
    if (enc.reset(K, S, enc_ws) != serval::Status::Ok) return 1;
    if (enc.encode_block(src_ptrs.data(), enc_pool.parallel_for_fn()) != serval::Status::Ok) return 1;

    std::vector<uint8_t> rep(static_cast<size_t>(lost) * max_wire);
    std::vector<uint8_t*> rep_ptrs(lost);
    for (uint32_t r = 0; r < lost; ++r) rep_ptrs[r] = rep.data() + static_cast<size_t>(r) * max_wire;
    if (enc.emit_repair_batch(0, lost, rep_ptrs.data(), enc_scr, enc_pool.parallel_for_fn()) !=
        serval::Status::Ok) {
        return 1;
    }

    // Receive K - lost survivors + lost repairs and decode in one parallel pass:
    std::vector<uint32_t> ids;
    std::vector<const uint8_t*> rx_ptrs;
    std::vector<size_t> rx_lens;
    for (uint32_t i = lost; i < K; ++i) {
        ids.push_back(i); rx_ptrs.push_back(src_ptrs[i]); rx_lens.push_back(S);
    }
    for (uint32_t r = 0; r < lost; ++r) {
        ids.push_back(serval::FountainEncoder::repair_packet_id(K, r));
        rx_ptrs.push_back(rep_ptrs[r]);
        rx_lens.push_back(serval::FountainEncoder::repair_wire_bytes_for_index(S, K, r));
    }
    std::vector<uint8_t> out(static_cast<size_t>(K) * S);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

    serval::FountainDecoder dec;
    if (dec.decode_block(K, S, ids.data(), rx_ptrs.data(), rx_lens.data(), K,
                         out_ptrs.data(), dec_ws, dec_pool.parallel_for_fn()) !=
        serval::Status::Ok) {
        return 1;
    }
    return (std::memcmp(src.data(), out.data(), src.size()) == 0) ? 0 : 1;
}
```

*(See [`examples/multithreaded_example.cpp`](examples/multithreaded_example.cpp) for the complete runnable 1–64 core benchmark demo.)*

#### Head-to-Head Benchmark — Bulk `S = 64 KiB` & 1/8/32/64-Core Scaling vs. `wirehair`, `raptorq`, `cheetah`, `leopard`

<!-- FINAL_BENCH_TABLE_UC3 -->
*(Pending final post-optimization idle benchmark sweep — exact verified tables comparing `serval` Mode 1 vs. `wirehair` (V1/V2), `raptorq`, and fixed-rate `catid/cheetah` & `catid/leopard` across `S = 64 KiB` and `1/8/32/64` cores — labeling single-block vs. `multi_stream` separately and quantifying the exact "Rateless Tax" — will be inserted here from `BENCHMARKS.md`.)*

#### Advantages vs. Limitations / When to Choose Another Library (Use Case 3)

- **Where Serval excels:**
  - **Rateless flexibility at multi-core storage speeds:** Scales across physical cores using zero-barrier column slabs (avoiding Zen 5 CCD barrier convoying) and supports arbitrary late-joining or variable-rate replication without re-encoding. The sender can add redundancy later and choose a different worker count from the receiver.
  - **No RFC 6330 64 KiB symbol-size cap:** RFC 6330 `raptorq` caps symbol size at `uint16_t` (`T <= 65,528` for `Al = 8`), whereas Serval supports positive odd or aligned payload sizes within the codec's size and workspace limits (including `64 KiB`, `256 KiB`, `1 MiB+`).
  - **Strict `T_enc != T_dec` interoperability:** Encoders and decoders never share thread-count metadata.
- **Real limitations & when to choose another library:**
  - **Fixed-Rate "Rateless Tax" when $`R`$ is known up front:** With fixed `R`, compare fixed-rate engines at your stripe shape. Cheetah uses Direct at `10+4` and HighRate transforms on eligible larger shapes. In Cheetah's cold multithreaded `10+4`, 64 KiB comparison, Leopard 2 GFNI reached `55.98/33.52 GB/s` and Cheetah reached `37.58/30.69` ([`catid/cheetah` README](https://github.com/catid/cheetah)). Cheetah also offers shard-level errors-and-erasures correction when `2e+s≤R`. The final matched Serval fixed-rate comparison awaits the idle sweep.

---

### Use Case 4 — Multi-ISA Portability (Eight implemented backends, selected per target architecture: `AVX-512+GFNI` to `ARM64 NEON` & `Scalar`)

**Architecture:** Serval detects CPU and OS `XCR0` feature support at runtime inside baseline-compiled `src/cheetah_rateless_cpu.cpp` and dispatches via a pure function-pointer `KernelTable` to the backends compiled for the target architecture:

| ISA Backend | `serval::IsaLevel` | Arithmetic Kernel & `include/cheetah_rateless/dispatch.hpp` Feature Gate | Audited Build Hygiene (GCC 13.3 / Clang 20.1.8 x86-64 Release; spill counts are GCC 13.3 `-O3`, see note) | Target Hardware |
| :--- | :--- | :--- | :--- | :--- |
| **AVX-512 + GFNI** | `Avx512Gfni` | 512-bit ZMM `vgf2p8mulb` / `vgf2p8affineqb` (`Avx512 + GFNI + VPCLMULQDQ`) | 0 COMDATs, 0 audited leaf spills (GCC; Clang: GF16 OOP quarter kernel spills) | AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+ |
| **AVX-512 (No GFNI)** | `Avx512` | 512-bit ZMM `vpshufb` split-nibble LUT (`Avx2 + F16C + XCR0[ZMM/opmask] + AVX512{F,CD,BW,VL,DQ}`) | 0 GFNI/VPCLMUL, 0 COMDATs, 0 audited leaf spills (GCC; Clang: GF32 radix-4 loops spill) | Intel Skylake-X / Cascade Lake, VMs without GFNI |
| **AVX2 + GFNI** | `Avx2Gfni` | 256-bit VEX `vgf2p8mulb` / `vgf2p8affineqb` (`Avx2 + GFNI + VPCLMULQDQ`) | **0 EVEX/ZMM**, 0 COMDATs, 0 audited leaf spills | Intel Alder Lake / Raptor Lake, Zen 4/5 VMs |
| **AVX2 (No GFNI)** | `Avx2` | 256-bit `vpshufb` split-nibble LUT (`Avx128 + AVX2 + FMA + BMI1 + BMI2`) | 0 GFNI/EVEX/ZMM, 0 COMDATs, 0 audited leaf spills | Intel Haswell–Coffee Lake, AMD Zen 1/2/3 |
| **AVX-128** | `Avx128` | 128-bit VEX `vpshufb` split-nibble LUT (`Ssse3 + SSE4.1/4.2 + POPCNT + OSXSAVE + XCR0[YMM] + AVX`) | **0 YMM/`vzeroupper`/GFNI**, 0 COMDATs, 0 audited leaf spills | Intel Sandy/Ivy Bridge, AMD Bulldozer–Excavator |
| **SSSE3** | `Ssse3` | Legacy 128-bit XMM `pshufb` split-nibble LUT (`SSSE3 + PCLMULQDQ`) | **0 VEX/AVX/GFNI**, 0 COMDATs, 0 audited leaf spills | Intel Westmere+, AMD Bulldozer+ |
| **ARM64 NEON** | `Neon` | 128-bit `vqtbl1q_u8` split-nibble LUT (`ARM64 ASIMD / NEON`, 32 Q-regs) | Cross-compile verified (see caveat below) | Apple Silicon (M1–M4), AWS Graviton, Raspberry Pi 4/5 |
| **Scalar C++20** | `Scalar` | 64-bit XOR + `gf8_nibble_tables()` split-nibble table lookups (always supported) | Portable baseline C++ (x86 baseline permits SSE2; `0` SSSE3/AVX/GFNI) | RISC-V, PowerPC, s390x, LoongArch, WebAssembly |

```cpp
#include <serval.hpp>
#include <cstdio>

int main() {
    // Production code relies on automatic runtime dispatch (read-only introspection):
    std::printf("Host max ISA: %s | Active ISA: %s\n",
                serval::isa_level_name(serval::supported_isa()),
                serval::isa_level_name(serval::active_isa()));

    // For single-threaded quiescent differential testing ONLY (never call while
    // codecs are active on any thread), serval::ScopedIsaOverride can temporarily
    // select a lower supported ISA (e.g., IsaLevel::Avx2 or IsaLevel::Scalar).
    return 0;
}
```

#### Head-to-Head Multi-ISA Comparison (512-bit vs. 256-bit vs. 128-bit vs. Scalar)

<!-- FINAL_BENCH_TABLE_UC4 -->
*(Pending final post-optimization idle benchmark sweep — exact verified 512-bit `AVX-512+GFNI` / `AVX-512`, 256-bit `AVX2+GFNI` / `AVX2`, and 128-bit `AVX-128` / `SSSE3` side-by-side throughput tables across Mode 1 and Mode 2 will be inserted here from `BENCHMARKS.md`.)*

#### Advantages vs. Limitations / When to Choose Another Library (Use Case 4)

- **Where Serval excels:**
  - **Zero-`SIGILL` single-binary distribution per architecture:** All orchestration TUs compile strictly at baseline ISA (`-mno-ssse3 -mno-avx ...` on x86-64, verified via `objdump`), so **one binary per target architecture** deploys safely across heterogeneous server fleets, selecting at runtime among the backends compiled for that target.
  - **Bit-exact cross-ISA wire parity on x86-64:** Verified across all 7 x86-64 host ISAs (`Scalar == SSSE3 == AVX-128 == AVX2 == AVX2+GFNI == AVX-512 == AVX-512+GFNI`) in `test_kernels`, `test_algebraic_theorems`, and `test_fuzz_differential`.
- **Real limitations & candid hardware notes:**
  - **Non-GFNI `vpshufb` LUT arithmetic:** General vector GF8 products use two nibble-table shuffles on the non-GFNI backends (`AVX-512` without GFNI, `AVX2`, `AVX-128`, `SSSE3`), while `0`/`1` coefficients take explicit fast paths and the `Scalar` backend uses `gf8_nibble_tables()` lookups. The throughput effect depends on the workload (exact paired numbers will appear in the table above from `BENCHMARKS.md`).
  - **ARM64 NEON campaign caveat:** In this campaign, the `ARM64 NEON` backend is **cross-compile-only** (no native Apple Silicon/Graviton or emulated runtime `Scalar == Neon` execution record exists on this x86-64 host); native ARM64 execution and throughput numbers remain pending hardware access.
  - **Pure XOR workloads on ultra-constrained MCUs:** On tiny embedded microcontrollers with kilobytes of RAM where only simple binary XOR parity is needed, a minimal XOR-only code avoids finite-field table storage altogether.

---

### Use Case 5 — Multi-Language Bindings (`C99`, `Python`, `Rust`, `Go`)

**Architecture & Current Checkout Status:** The zero-dependency **C++20** core library (`#include <serval.hpp>`) is the documented, supported API today. The working tree contains a C99-compatible ABI implemented in C++ (`include/serval/serval_c.h`, `src/serval_c.cpp`, built by default through `cmake/c_api.cmake` as static and shared libraries) and Python (`ctypes`), Rust (`std` FFI), and Go (`cgo`) example sources under `examples/{python,rust,go}/` (their test options default `OFF`). Runnable documentation, parity claims and wrapper timings await Phase-3 review. `BENCHMARKS.md` awaits the final idle sweep. The core C++20 CMake build stays free of foreign-language toolchains.

#### Wrapper Overhead & Cross-Language Parity (C++20 vs. C99 / Python / Rust / Go)

<!-- FINAL_BENCH_TABLE_UC5 -->
*(Pending Phase-3 C99/Python/Rust/Go binding sign-off — verified runnable snippets, language-version support, cross-language bit-exact wire parity, and measured per-call vs. batched FFI wrapper-overhead numbers will be inserted here once the bindings pass review.)*

#### Advantages vs. Limitations / When to Choose Another Library (Use Case 5)

- **Intended strengths (pending Phase-3 sign-off):** A C ABI and contiguous calls let callers reuse the native codec and keep encoder and decoder thread settings independent (`T_enc != T_dec`).
- **Real limitations & when to choose another library:**
  - **Need an immediately packaged non-C++20 binding today (or zero-CGO / pure-Rust constraints):** Foreign bindings link a native C/C++ library. If you need an immediately published crates.io or Go module, `wasm32-unknown-unknown`, or `CGO_ENABLED=0` static Go deployment, choose a pure-language library such as `cberner/raptorq` (Rust) or `klauspost/reedsolomon` (Go, fixed-rate).
  - **FFI call overhead vs. latency budget:** Batch packets already available together to amortize FFI transitions. Use a single-packet call when waiting to fill a batch would exceed the latency budget. Direct C++ avoids the FFI transition. Comparative wrapper timings await measurement.

---

## Building, Testing & Installing

Requires CMake 3.22+, C++20, and platform threads. The recorded x86-64 Linux builds used GCC 13.3 and Clang 20.1.8. Native MSVC support remains unverified. Core builds have **zero** external dependencies. The default test build also requires a C compiler. Configure with `-DCHEETAH_RATELESS_BUILD_TESTS=OFF` for a core build using only the C++ compiler.

```bash
# Configure and build the core library, registered CTest targets, C++20 examples, and native benchmark
# (Commands below show Unix single-config paths; for multi-config generators add
# `--config Release` / `ctest -C Release` and run binaries from `build/Release/`.)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run the registered suites for this configuration:
ctest --test-dir build -N                      # list them
ctest --test-dir build --output-on-failure     # run them

# Run C++20 examples
./build/fountain_example
./build/stream_example
./build/multithreaded_example

# Native Serval benchmark smoke run, or a full sweep written to an example unused directory
# (the CSV writer truncates matching files on repeat runs; avoid writing into tracked results/).
# Plain --full runs the default suites; add --suite all,streaming_file to include the optional streaming-file suite.
./build/bench_rateless --quick
cmake -E make_directory build/results
./build/bench_rateless --full --csv-dir build/results
```

### Installing & Consuming via CMake or `pkg-config`

```bash
cmake --install build --prefix /usr/local
```

```cmake
# Downstream CMakeLists.txt (zero special SIMD compiler flags required!)
find_package(serval CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE serval::serval)
# (Compatibility alias `find_package(cheetah_rateless CONFIG)` / `cheetah_rateless::cheetah_rateless` also supported.)
```

```bash
# Or via pkg-config (use --static because serval ships a static archive with platform thread libs in Libs.private)
c++ -std=c++20 my_app.cpp $(pkg-config --static --cflags --libs serval)
```

### Reproducible Competitor Benchmark Harness (Strictly Opt-In)

Third-party competitor libraries (`wirehair`, `raptorq`, `fecal`, `siamese`, `CauchyCaterpillar`, `swif-codec`) are strictly opt-in and isolated under `bench/competitors/` (fetched into gitignored `build-competitors/deps/` — note `raptorq_ffi/Cargo.toml` references `build-competitors/deps/raptorq`, and exact recorded campaign commits are logged in [`results/competitors/environment.txt`](results/competitors/environment.txt)):

```bash
./bench/competitors/scripts/fetch_deps.sh "$PWD/build-competitors"
# To reproduce the archived campaign, fetch and check out the revisions in
# results/competitors/environment.txt in the corresponding dependency checkouts before configuring
# (fetch_deps.sh shallow-clones current heads or reuses existing checkouts).
# For the six fetched codecs, leave SERVAL_COMPETITORS_FIXED=OFF. To include Cheetah and Leopard, replace it with
# -DSERVAL_COMPETITORS_FIXED=ON -DCHEETAH_SOURCE_DIR=/path/to/cheetah -DLEOPARD_SOURCE_DIR=/path/to/leopard
# Use a fresh binary directory: build-competitors/ is the fetch root (kept for Cargo's deps path) and
# scripts/run_all.sh configures it with -S bench/competitors; the root build discovers the fetched deps/tools.
cmake -S . -B build-competitors-root -DCMAKE_BUILD_TYPE=Release \
      -DSERVAL_BUILD_COMPETITORS=ON -DSERVAL_COMPETITORS_FIXED=OFF
cmake --build build-competitors-root -j
```

---

## C++20 API Summary (`#include <serval.hpp>`)

| Codec / Subsystem | C++20 Primary Types & Entrypoints | Key Properties |
| :--- | :--- | :--- |
| **Mode 1 Encoder** | `serval::FountainEncoder` (`reset`, `add_source_packet`, `finalize_source`, `encode_block`, `emit_repair`, `emit_repair_batch`, `emit_repair_set`) | $`1 \le K \le 16{,}777{,}215`$, `[T, 2^32)` repair horizon; setup uses the tier of `T−1`, repair `r` (wire ID `K+r`, coordinate `T+r`) uses the wider of the setup and coordinate tiers |
| **Mode 1 Decoder** | `serval::FountainDecoder` (`reset`, `add_packet`, `can_decode`, `decode`, `decode_block`, `last_stats`) | Exact-MDS (`0.000%` extra packets), 6 `FountainDecodeRegime` diagnostics, horizon-independent workspace |
| **Mode 2 Encoder** | `serval::StreamEncoder` (`reset`, `add_source_packet`, `advance_window`, `emit_repair`, `emit_repair_batch`) | Zero block emission delay, $`16 \le W \le 16{,}384`$, `Flat256` chunks up to 256 packets |
| **Mode 2 Decoder** | `serval::StreamDecoder` (`reset`, `add_source_packet`, `add_repair_packet`, `add_repair_batch`, `pop_recovered`, `stats`) | 3-stage causal peeler, $`V_4`$-coset burst solver, scoped transactional rollback |
| **Memory & Threads** | `serval::Workspace`, `serval::ThreadPool`, `serval::ParallelForFn` | 64B-aligned zero-heap hot path, strict `T_enc != T_dec` independence |
| **ISA Introspection** | `supported_isa`, `active_isa`, `isa_supported`, `ScopedIsaOverride` (test-only) | Runtime selection among compiled backends, baseline-compiled host TUs |

---

## Repository Layout

```text
include/
  serval.hpp                 # Primary Serval C++20 umbrella header (namespace serval)
  serval/
    serval.hpp, types.hpp, dispatch.hpp, workspace.hpp, thread_pool.hpp, tower.hpp, fountain.hpp, stream.hpp
  cheetah_rateless.hpp       # Compatibility alias umbrella header (namespace cheetah / cheetah_rateless)
  cheetah_rateless/*.hpp     # Core C++20 public headers
src/
  workspace.cpp              # 64B-aligned bump arena (strict baseline ISA)
  cheetah_rateless_cpu.cpp   # Runtime CPUID / auxval ISA detection & override
  internal/core/             # 32-dim Artin-Schreier tower tables, FWHT (Scalar/AVX2/AVX-512), thresholds.hpp
  internal/kernels/          # 8 ISA compute backends (Scalar, NEON, SSSE3, AVX-128, AVX2, AVX2+GFNI, AVX-512, AVX-512+GFNI)
  internal/poly/             # Novel-basis subproduct trees, Swap-Ratio locators (2^32 horizon), Regime C merge, Cauchy weights
  internal/fountain/         # Mode 1 FountainEncoder & FountainDecoder
  internal/stream/           # Mode 2 StreamEncoder & StreamDecoder
tests/                       # Registered CTest suites (list with `ctest --test-dir build -N`)
examples/
  fountain_example.cpp       # Mode 1 C++20 streaming & mixed-tier example
  stream_example.cpp         # Mode 2 C++20 causal sliding-window burst recovery example
  multithreaded_example.cpp  # 1..64 core ThreadPool scaling example
bench/
  bench_rateless.cpp         # Native Serval benchmark suite (1/8/32/64-core, MC, streaming file, Cauchy baseline)
  experiments/               # Exp 1-6 empirical threshold calibration & RESULTS.md
  competitors/               # Opt-in isolated competitor reproducibility harnesses
docs/
  ALGORITHMIC_OPTIMIZATIONS.md # Subproblem profiling & optimization roadmap
math.md                      # Textbook mathematical foundations, proofs, worked hex examples & SIMD register analysis
```

*(The working tree contains a C99-compatible ABI implemented in C++ and Python, Rust and Go example sources (`include/serval/serval_c.h`, `src/serval_c.cpp`, `cmake/c_api.cmake`, `examples/{python,rust,go}/`). Runnable documentation, parity claims and wrapper timings await Phase-3 review. `BENCHMARKS.md` awaits the final idle sweep.)*

---

## Credits & License

Serval builds directly on the finite-field tower and subfield-collapsed additive FFT architecture of [`catid/cheetah`](https://github.com/catid/cheetah) and foundational work by Reed & Solomon (1960), Bentley & Saxe (1980), Cantor (1989), Bostan–Lecerf–Schost (2003), Gao & Mateer (2010), Lin–Chung–Han (2014) and Lin–Al-Naffouri–Han–Chung (2016), Chen et al. (2026), and Tang–Han–Chen (2026).

Licensed under the **BSD-3-Clause License** — see [License.md](License.md).
