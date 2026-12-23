# Serval Streaming Algorithmic & SIMD Optimizations

This technical note documents the production algorithmic and microarchitectural optimizations active in **Serval** ([`README.md`](../README.md), [`BENCHMARKS.md`](../BENCHMARKS.md), [`code_math.md`](../code_math.md)). Empirical crossover and throughput numbers below were calibrated on an x86-64 AMD Ryzen Threadripper 9980X (Zen 5), while per-TU SIMD kernel dispatch covers all x86-64 tiers (`AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `AVX-128`, `SSSE3`), `ARM64 NEON` (`ARMv8.0-A` baseline + runtime `PMULL` & `ARMv8.2-A+SHA3` `EOR3`), freestanding `WebAssembly SIMD128`, and portable `Scalar` C++20.

---

## 1. Cache-Line-0 Handle Layout & Table-Pointer Hoisting

1. **General-Fastpath Cache-Line-0 Wrapper Prefix (`src/serval_c.cpp`, `src/internal/v2_stream/r4_stream.cpp`):**
   - `serval_encoder` (`192 B` on LP64) and `serval_decoder` (`192 B` on LP64) are `alignas(64)`, placing `serval_decoder`'s General-regime fastpath prefix (`magic`, `M2Decoder*`, `coded_bytes`, workspace bounds, `high_end_seen`, `max_packet_bytes`, `fast_general_fixed`, `m2_fast_empty` at byte `57 < 64`) inside **Cache Line 0** (`serval_encoder`'s hot General prefix spans bytes `0..81`).
   - `R4Encoder` occupies a fixed `1,024 B` LP64 (`x86-64`/`AArch64`) or `960 B` ILP32 (`i386`/`ARMv7`/`Win32`) footprint.
2. **Creation-Time `Gf16LogExpTables` Pointer Caching (`m2_dec.cpp`, `r4_stream.cpp`, `tower_tables.cpp`):**
   - `gf16_log_exp_tables()` initializes the immutable 384 KiB `GF(2^16)` log/exp table once via atomic 3-state synchronization (`g_gf16_tables_state`, `0` `.init_array` static constructors). `M2Decoder` and `R4Encoder` cache `const Gf16LogExpTables* gf16_tbl` **once at handle creation** and pass `*gf16_tbl` directly into inline `gf16_*_with_tables` / `gf32_*_with_tables` helpers (`0` guard checks in hot per-packet loops).

---

## 2. Rolling `R4` Sender Optimizations (`r4_stream.cpp`)

1. **Folded Odd-Order DFTs ($`L = A \cdot d \mid 255`$):**
   - Across all nine power-of-two rolling profile windows $`W \in \{64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384\}`$, factoring $`L \in \{15, 85, 255\}`$ into $`A \in \{5, 17, 51\}`$ classes of byte-field order $`d \in \{3, 5\}`$ collapses the folded-bin DFT term from $`W`$ `GF(2^16)` operations to $`A`$ pure-`GF(2^8)` scales (combined with pending delay/FIFO terms, a batched `GF(2^16)` dot, 4 shifted moments, and bounded background next-bank scan/fold steps: `351–360 ns` `p50` at $`W = 128`$, `631–651 ns` at $`W = 1,024`$, `1.05–1.08 us` at $`W = 4,096`$).
2. **Single-Pass `r_delay = 0` Source Ingest (`stream_r4_add_src_r0_fused`):**
   - Whenever $`W \bmod L \ne 4`$ ($`W \in \{128, 256, 512, 2048, 4096, 8192, 16384\}`$), arriving packet $`s`$ and evicted packet $`s - W`$ do not collide with a 4-packet delay ring, allowing raw parity, four moving-origin moments, and active bank frequency bins to update in a single streaming sweep (`SERVAL_FIXED_SIZE` with $`S_{\max} \bmod 4 = 0`$ skips length framing, and `SERVAL_VARLEN` frames directly into the ring slot in lazy `Mode 2B` or via internal scratch slot `7` on incremental `Mode 2A`; Cauchy burst emissions batch across L1D-strip-mined 32-source panels via `stream_dot_gf32_1dst`).
3. **Moving-Origin Lucas-Horner Moment Transport:**
   - Anchoring $`h = y_s \mathbin{\&} \mathtt{0xFF00}`$ keeps $`z_s = y_s \oplus h \in \mathbb{F}_{2^8}`$ across 256-packet stripes so per-packet moment updates use byte multipliers $`z_s, z_s^2, z_s^3`$, paying only four `GF(2^16)` Horner shifts once every 256 packets ([Ch. 2 §2.1](math/09-serval-v2-streaming.md#21-rolling-r4-folded-odd-dft--horner-shifted-moments)).

---

## 3. Incremental `M2-DEC` Receiver Optimizations (`m2_dec.cpp`)

1. **Fast In-Order Source Ingest (`30 ns` `p50`) & `m2_fast_empty` Pop Bypass:**
   - When `active_pivots == 0` and `deferred_count == 0`, in-order `add_source` writes the ring slot and advances `known_contig_end` in $`O(1)`$ without touching RREF state; separately, `m2_fast_empty` short-circuits `pop_recovered -> SERVAL_EMPTY` whenever pending deliveries and replay queues are empty. After $`O(K S)`$ known-source cancellation, isolated single erasures (`total_unknowns == 1 && active_pivots == 0`) solve the residual in $`O(1 + S)`$ (writing directly into the ring slot on unpadded fixed-size destinations and validating varlen/padded framing via scratch before commit), multi-row RREF elimination batches payload updates in `B = 8` right-looking panels over active high-water bitmask bounds, and admissible pure-Cauchy `add_repair_batch` bursts ($`e \ge 32`$ rows at a common endpoint with distinct Cauchy ordinals, `total_unknowns == e <= u_cap`, and empty conflicting solver state) solve in $`O(e^2 + e(e + K)S)`$ via Schechter's closed-form Cauchy inverse ($`O(e^2)`$ scalar weights + $`O(e K S)`$ known-source cancellation + $`O(e^2 S)`$ inverse payload multiplication).
2. **Paired $`(s, s + W)`$ Moment Delta Patching & $`d = 5`$ Folding Hysteresis:**
   - Evicted known packet $`s`$ and newly arrived known packet $`s + W`$ share residue $`y_s = s \bmod W`$, combining their four moment updates into one XOR-delta sweep $`\Delta M_i(h) = (y_s \oplus h)^i (D_s \oplus D_{s + W})`$ across all SIMD backends.
   - On $`d = 5`$ rolling profiles ($`A = 17`$ at $`W \in \{256, 512, 1024, 2048\}`$ and $`A = 51`$ at $`W \in \{4096, 8192, 16384\}`$, while $`W \in \{64, 128\}`$ stays unfolded), EWMA patch density $`\bar{\Delta}`$ switches dynamically between unfolded ($`L`$ bins) and folded ($`A \times d`$) known-source caches (`10.10 GB/s` at $`W = 128, 5\%`$ loss, `6.56 GB/s` at $`W = 1,024, 5\%`$ loss, `48.63 GB/s` `8T` at $`W = 128, 10\%`$ loss).

---

## 4. Per-ISA Vector Kernel Optimizations (`0` Hot-Loop Register Spills)

1. **Hardware GFNI Column-Basis Descriptors (`AVX-512+GFNI`, `AVX2+GFNI`):**
   - `gf8_affine_matrix(c)` generates column $`k`$ as `gf8_mul(c, 1 << k)` and packs output row $`i`$ into descriptor byte $`7 - i`$, executing exact `0x11D` `GF(2^8)` multiplication in `1` `VGF2P8AFFINEQB` instruction, `GF(2^16)` planar Karatsuba in `3` affine multiplies, and `GF(2^32)` two-level planar Karatsuba in `9` affine multiplies, with `.text` entry alignment (`aligned(64)`) stabilizing Zen 4/5 64-byte op-cache windows.
2. **In-Bounds Overlapped 32-Byte `YMM` Masked/Blended Tails (`v2_stream_tiny_avx2_gfni.cpp`):**
   - Coded payloads whose planar half-length is not a multiple of 32 bytes (such as `1,204 B` frames where `half = 602 B`, `602 % 32 = 26 B`) process the trailing `1..31` bytes in **one overlapped 32-byte `YMM` vector at `off = len - 32`** (`vpblendvb` for alias-safe overwrites, `vpand + vpxor` for accumulations), eliminating thousands of scalar tail multiplies per repair (`+33%..+75%` `AVX2+GFNI` decode and `2.1x..2.2x` encode throughput).
   - `stream_dot_gf16_1dst_avx2_gfni` tiles 64 bytes of low plane + 64 bytes of high plane across 4 `YMM` accumulators in a single destination store pass (`0` inner-loop `YMM` spills across GCC-13, Clang-18, and Clang-20).
3. **Hoisted-LUT Non-GFNI `AVX-512` & `PMULL.P8` + Split-Nibble `ARM64 NEON`:**
   - Non-GFNI `AVX-512` hoists `VPSHUFB` split-nibble tables into 32 `ZMM` registers with hardware `__mmask64` tails (`8.07 GB/s` `M2-DEC` at $`W = 128`$, `901 ns` `R4` emit at $`W = 1,024`$).
   - Portable `ARMv8.0-A` NEON performs carry-less `vmull_p8` (`PMULL.P8`) accumulation followed by high-byte split-nibble lookup-table (`vtbl`) reduction modulo `0x11D` (`0` SVE/Crypto/PMULL64 dependencies), upgrading 3-input XORs automatically via `AT_HWCAP` to `veor3q_u8` (`ARMv8.2-A+SHA3`) when available.

---

## 5. Priority Media & Tiny-Packet Fastpaths (`uep_stream.cpp`, `t32_stream.cpp`)

- **Lean-Proven `PriorityWidth128` (`W <= 128`) & `15 x 240` (`129 <= W <= 224`) Row-0-XOR `GF(2^8)` + `0xAC` Subfield / `GF(2^32)` Promotion (`uep_stream.cpp`):** Using `PriorityWidth128Table` (`10,496 B` `.rodata`, `74` `GF(2^8)` rows `0..73`) for $`16 \le W \le 128`$ combines a 64-row Row-0-XOR projective Cauchy MDS basis (`0..63`) with subgroup-coset `{1, z, z^2}` priority banks (`B0 = {0, 1, 64}` and shifted `B1..B3 = 65..73`, `0` singular $`3 \times 3`$ minors across all $`2^{128}`$ masks) and an $`O(1)`$ `MRU-1..3` `gf8_lru` scheduler, while encoding the 4th 2-scope `ALL` row in the 2-plane subfield $`\mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ (`0xAC..0xAF`, `2x` byte multiplies instead of `9x` Karatsuba, hoisted split-nibble/GFNI SIMD fastpaths with `0` scalar tail multiplies) and using `NormCauchy15x240Table` (`0..14`) for $`129 \le W \le 224`$. Row `0` executes pure `VPXORQ`/`VEORQ` sweeps over `max_qwire`, Stage-1 Schur isolation (`piv_nnz == 1`) recovers `SERVAL_HIGH` keyframes early, and `SERVAL_TAIL` / overflow bursts fuse 1-plane `GF(2^8)` source deinterleave directly into 4-plane `GF(2^32)` accumulation via single-pass `stream_uep_gf8_to_gf32_dot_1dst_*` across all 10 ISA leaves (`0` workspace staging, `65,536` promoted ordinals/endpoint).
- **Zero-Inversion Factored `T32` Single-Hole Solve (`t32_stream.cpp`):** Exploits $`(\mathtt{0x80000000} \oplus z)^{-1} \mapsto \mathtt{0x80000000} \oplus z`$ ($`z \in \mathbb{F}_{2^8}`$) to evaluate the 1-hole inverse scale in `3` `VGF2P8AFFINEQB` instructions on `AVX-512+GFNI` (`5` on `AVX2+GFNI`), delivering `160 ns` median per-repair 1-hole ingestion (`110 ns` emit) at $`W = 64`$ inside **`30.625 KiB`** (`31,360 B`) caller workspace (`42.125 KiB` / `43,136 B` layout-calculated at $`W = 128`$), backed by Lean-proved $`\mathbb{F}_{2^{32}}`$ body-matrix trace-mismatch nonsingularity (under separately injective selected row and source labels) across all `30` causal $`e \le 3`$ staircases ([Ch. 4 §4.2](math/10-serval-v2-formal-proofs.md#42-pillar-2--masked-shifted-cauchy-trace-mismatch-nonsingularity-8-theorems)).
