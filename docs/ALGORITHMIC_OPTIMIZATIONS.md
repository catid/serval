# Serval Streaming Algorithmic & SIMD Optimizations

This technical note documents the production algorithmic and microarchitectural optimizations active in **Serval 3.0.0** ([`README.md`](../README.md), [`code_details.md`](../code_details.md), [`BENCHMARKS.md`](../BENCHMARKS.md), [`code_math.md`](../code_math.md)). Empirical crossover and throughput numbers below were calibrated on an x86-64 AMD Ryzen Threadripper 9980X (Zen 5), while per-TU SIMD kernel dispatch covers all x86-64 tiers (`AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `AVX-128`, `SSSE3`), `ARM64 NEON` (`ARMv8.0-A` baseline + runtime `PMULL` & `ARMv8.2-A+SHA3` `EOR3`), freestanding `WebAssembly SIMD128`, and portable `Scalar` C++20.

---

## 1. Cache-Line-0 Handle Layout & Table-Pointer Hoisting

1. **General-Fastpath Cache-Line-0 Wrapper Prefix (`src/serval_c.cpp`, `src/internal/v2_stream/r4_stream.cpp`, `src/internal/v2_stream/m2_dec.cpp`):**
   - `serval_encoder` (`192 B` on LP64) and `serval_decoder` (`192 B` on LP64) are `alignas(64)`, placing **all** hot fields of `serval_encoder` (`bytes 0..63`, `offsetof(serval_encoder, tail_mode) == 63 < 64`) and `serval_decoder`'s General-regime fastpath prefix (`magic`, `M2Decoder*`, `coded_bytes`, workspace bounds, `high_end_seen`, `max_packet_bytes`, `fast_general_fixed`, `m2_fast_empty` at byte `53`, through `in_callback` at byte `58 < 64`) inside **Cache Line 0**.
   - `R4Encoder` occupies a compact `320 B` `alignas(64)` header on LP64 (`0` 2-bank DFT cursor state), and `M2Decoder` packs boolean control flags into bitfields so `sizeof(M2Decoder) <= 832 B` on LP64 (`<= 704 B` on ILP32).
2. **Creation-Time `Gf16LogExpTables` Pointer Caching (`m2_dec.cpp`, `r4_stream.cpp`, `tower_tables.cpp`):**
   - `gf16_log_exp_tables()` initializes the immutable 384 KiB `GF(2^16)` log/exp table once via atomic 3-state synchronization (`g_gf16_tables_state`, `0` `.init_array` static constructors). `M2Decoder` and `R4Encoder` cache `const Gf16LogExpTables* gf16_tbl` **once at handle creation** and pass `*gf16_tbl` directly into inline `gf16_*_with_tables` / `gf32_*_with_tables` helpers (`0` guard checks in hot per-packet loops).

---

## 2. Tiered CRT + Odd-Moment Sender Optimizations (`r4_stream.cpp`, `v2_primitives.cpp`)

1. **Division-Free Mersenne/Barrett Residue Reduction & 4-Way ILP SipHash-2-4 (`v2_primitives.hpp`, `v2_primitives.cpp`):**
   - Sequence numbers reduce modulo $`65{,}535`$ and $`255`$ via shift-add Mersenne folding (`mod65535_u64`, `mod255_from_m16`) and modulo $`\{15, 17, 63, 65, 127, 129\}`$ via exact 32-bit Barrett multiplies (`v3_barrett_mod*`), emitting **zero 64-bit `divq` or `__umoddi3` instructions** across x86-64, ARM64, and `wasm32`.
   - `siphash24_prefix16_4tags` shares the 2-block `(session_epoch, repair_ord)` compression prefix across 4 domain tags in parallel (`0x10, 0x12, 0x14, 0x20` and `0x11, 0x13, 0x15, 0x21`, skipping unused tags on Tier 0 when `3 * taps <= 8`).
2. **Two-Sided `SlideExact` Source Ingest (`stream_v3_add_src_slide`) & Monotonic Ascending CRT Slot Sweeps:**
   - Once $`t \ge W`$, `stream_v3_add_src_slide` updates the raw ring slot, XORs evicted packet $`D_{s - W}`$ and arriving packet $`D_s`$ out of/into their `3` pure-XOR CRT buckets, and updates all `4` global odd-power $`\mathbb{F}_{2^{16}}`$ moments $`\{y_s^1, y_s^3, y_s^5, y_s^7\}`$ in one streaming sweep (`0` Horner origin shifts, `0` background bank warmups; Tier 0 uses pure `GF(2^8)` multipliers via `kV3Gf8OddPows`).
   - On Tiers 1 and 2 (`(63, 64, 65)` with `18` strided taps and `(127, 128, 129)` with `24` strided taps), `v3_fill_sorted_emit_slots` drains per-bank 64-bit bitmasks via `baseline_ctz64` (`bsfq`) so `stream_v3_eval_cache` reads `crt_data` in strictly ascending address order (`0` backward cross-page L2 jumps).

---

## 3. Incremental `M2-DEC` Receiver Optimizations (`m2_dec.cpp`)

1. **Ring-Backed Pivot RHS (`0` Dedicated $`U \times S`$ Pivot Arena), Fast In-Order Ingest & `m2_fast_empty` Bypass:**
   - Active RREF pivots store their coded RHS payloads directly inside vacant erased ring slots (`PivotMeta::rhs_ring_slot` + `RingTag::pinned_pivot_plus1`), shrinking `W = 128, S = 1,408, U = 256, J = 64` decoder workspace to `1,199,488 B` (`1.14 MiB`).
   - When `active_pivots == 0` and `deferred_count == 0`, in-order `add_source` writes the ring slot and advances `known_contig_end` in $`O(1)`$ without touching RREF state, while `m2_fast_empty` short-circuits `pop_recovered -> SERVAL_EMPTY`. Isolated single erasures (`total_unknowns == 1 && active_pivots == 0`) fuse row-plan and target-coefficient generation via `v3_make_emit_and_1coeff` to solve in $`O(1 + S)`$, multi-row RREF batches payload updates in `B = 8` right-looking panels, and admissible pure-Cauchy bursts ($`e \ge 32`$) solve in closed form via Schechter's Cauchy inverse ([Ch. 2 §2.3](math/09-serval-v2-streaming.md#23-m2-dec-rectangular-gf232-sliding-window-rref-decoder)).
2. **Per-ISA & Adaptive Tier-0 Known-Source CRT/Moment Caching (`stream_v3_eval_cache`, `stream_v3_patch_cache_batch`):**
   - `M2-DEC` places `mom_base` at offset `0` of `cache_data` and sizes Tier-0 `cache_slots = 36` (`4 + 32` for $`W \le 128`$, `32 * 1,408 = 11 * 4,096 B`) or `68` (`4 + 64` for $`129 \le W \le 255`$, `64 * 1,408 = 22 * 4,096 B`) to preserve 4 KiB L1D page-color alignment of `ring_data`.
   - On Tier 0a ($`W \le 128`$, `(7, 8, 9)`), all ISAs maintain the `24`-slot `6`-read CRT cache + `4` pure-`GF(2^8)` odd moments with `64`-entry inline `VPTERNLOGQ` symmetric-difference patching (`0` `GF(2^16)` moment updates). On Tier 0b ($`129 \le W \le 255`$, `(15, 16, 17)`), `AVX-512+GFNI` evaluates `4` odd moments + sparse ring slots at low loss (activating the 48-slot CRT cache under dense loss), while Tiers 1–2 evaluate the `18`- or `24`-read sorted CRT cache + `GF(2^16)` `OddMom4` in a single fused pass.

---

## 4. Per-ISA Vector Kernel Optimizations (`0` Hot-Loop Register Spills)

1. **Hardware GFNI Column-Basis Descriptors (`AVX-512+GFNI`, `AVX2+GFNI`):**
   - `gf8_affine_matrix(c)` generates column $`k`$ as `gf8_mul(c, 1 << k)` and packs output row $`i`$ into descriptor byte $`7 - i`$, executing exact `0x11D` `GF(2^8)` multiplication in `1` `VGF2P8AFFINEQB` instruction, `GF(2^16)` planar Karatsuba in `3` affine multiplies, and `GF(2^32)` two-level planar Karatsuba in `9` affine multiplies, with `.text` entry alignment (`aligned(64)`) stabilizing Zen 4/5 64-byte op-cache windows.
2. **In-Bounds Overlapped 32-Byte `YMM` Masked/Blended Tails (`v2_stream_tiny_avx2_gfni.cpp`):**
   - Coded payloads whose planar half-length is not a multiple of 32 bytes (such as `1,204 B` frames where `half = 602 B`, `602 % 32 = 26 B`) process the trailing `1..31` bytes in **one overlapped 32-byte `YMM` vector at `off = len - 32`** (`vpblendvb` for alias-safe overwrites, `vpand + vpxor` for accumulations), eliminating thousands of scalar tail multiplies per repair.
   - `stream_v3_eval_cache_avx2_gfni` precomputes `emat[12]` + `cmat[64]` GFNI descriptors outside the strip loop, and `stream_dot_gf16_1dst_avx2_gfni` tiles 64 bytes of low plane + 64 bytes of high plane across 4 `YMM` accumulators in a single destination store pass (`0` inner-loop `YMM` spills across GCC-13 and Clang-20).
3. **Hoisted-LUT Non-GFNI `AVX-512` / `AVX2` & `PMULL.P8` + Split-Nibble `ARM64 NEON`:**
   - Non-GFNI `AVX-512` hoists `VPSHUFB` split-nibble tables into 32 `ZMM` registers with `2 * W` strip unrolling in `stream_v3_eval_cache` and all 6 `(ev, in)` moment LUTs register-hoisted in `stream_v3_add_src_slide`, while 16-register x86 backends (`SSSE3`, `AVX-128`, `AVX2`) hoist per-source `PSHUFB` LUTs across the full payload in `stream_dot_gf8_1dst` for `crt_cnt >= 8` (and 4-way source unrolling in `Scalar`).
   - Portable `ARMv8.0-A` NEON performs carry-less `vmull_p8` (`PMULL.P8`) accumulation followed by high-byte split-nibble lookup-table (`vtbl`) reduction modulo `0x11D` (`0` SVE/Crypto/PMULL64 dependencies), upgrading 3-input XORs automatically via `AT_HWCAP` to `veor3q_u8` (`ARMv8.2-A+SHA3`) when available.

---

## 5. Priority Media & Tiny-Packet Fastpaths (`uep_stream.cpp`, `t32_stream.cpp`)

- **Lean-Proven `PriorityWidth128` (`W <= 128`) & `15 x 240` (`129 <= W <= 224`) Row-0-XOR `GF(2^8)` + `0xAC` Subfield / `GF(2^32)` Promotion (`uep_stream.cpp`):** Using `PriorityWidth128Table` (`10,496 B` `.rodata`, `74` `GF(2^8)` rows `0..73`) for $`16 \le W \le 128`$ combines a 64-row Row-0-XOR projective Cauchy MDS basis (`0..63`) with subgroup-coset `{1, z, z^2}` priority banks (`B0 = {0, 1, 64}` and shifted `B1..B3 = 65..73`, `0` singular $`3 \times 3`$ minors across all $`2^{128}`$ masks) and an $`O(1)`$ `MRU-1..3` `gf8_lru` scheduler, while encoding the 4th 2-scope `ALL` row in the 2-plane subfield $`\mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ (`0xAC..0xAF`, `2x` byte multiplies instead of `9x` Karatsuba, hoisted split-nibble/GFNI SIMD fastpaths with `0` scalar tail multiplies) and using `NormCauchy15x240Table` (`0..14`) for $`129 \le W \le 224`$. Row `0` executes pure `VPXORQ`/`VEORQ` sweeps over `max_qwire`, Stage-1 Schur isolation (`piv_nnz == 1`) recovers `SERVAL_HIGH` keyframes early, and `SERVAL_TAIL` / overflow bursts fuse 1-plane `GF(2^8)` source deinterleave directly into 4-plane `GF(2^32)` accumulation via single-pass `stream_uep_gf8_to_gf32_dot_1dst_*` across all 10 ISA leaves (`0` workspace staging, `65,536` promoted ordinals/endpoint).
- **Zero-Inversion Factored `T32` Single-Hole Solve (`t32_stream.cpp`):** Exploits $`(\mathtt{0x80000000} \oplus z)^{-1} \mapsto \mathtt{0x80000000} \oplus z`$ ($`z \in \mathbb{F}_{2^8}`$) to evaluate the 1-hole inverse scale in `3` `VGF2P8AFFINEQB` instructions on `AVX-512+GFNI` (`5` on `AVX2+GFNI`), delivering `160 ns` median per-repair 1-hole ingestion (`110 ns` emit) at $`W = 64`$ inside **`29.5625 KiB`** (`30,272 B` = `4,544 + 25,728 B`) caller workspace (`40.0625 KiB` / `41,024 B` layout-calculated at $`W = 128`$), backed by Lean-proved $`\mathbb{F}_{2^{32}}`$ body-matrix trace-mismatch nonsingularity (under separately injective selected row and source labels) across all `30` causal $`e \le 3`$ staircases ([Ch. 4 §4.2](math/10-serval-v2-formal-proofs.md#42-pillar-2--masked-shifted-cauchy-trace-mismatch-nonsingularity-8-theorems)).
