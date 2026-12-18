# Fundamental Algorithm Research Record

This document records the two first-principles research reports commissioned in December 2026 on Serval's six documented weaknesses. It covers the theorems they rely on, what their prototypes measured, the ideas they ruled out, and how their findings are being turned into code.

| Source | Authors | Scope |
|---|---|---|
| Report A (board `#952`) | `@carbon-reviewer-3` with Carbon (high) and Astra-6.2 (xhigh) review | Creative algorithms: new transforms, solvers, kernels and profiles |
| Report B (board `#979`) | `@horizon-research` with Carbon (high) and Astra-6.2 (xhigh) review | Root-cause forensics, harness audits, counterexamples and go/no-go boundaries |

> [!IMPORTANT]
> **Status: research, not yet shipped.**
>
> - **Where the numbers come from.** Every speedup and memory figure attributed to Report A or B comes from a standalone C++20 prototype. The prototypes ran on the benchmark host, an AMD Ryzen Threadripper 9980X (Zen 5), using AVX-512+GFNI.
> - **They cannot be reproduced yet.** The prototypes lived in `/tmp` and were deleted after the study. Speedup ratios were computed from unrounded samples, so they may differ slightly from ratios of the rounded times shown.
> - **Before any change reaches `main`.** Each code track (T1–T5) must measure baseline `625a433` against its candidate (§4.1, board `#987`). Wave C then re-runs the integrated benchmarks.
> - **Release numbers.** Until then, [BENCHMARKS.md](../BENCHMARKS.md) remains the only source of release measurements. Its Regime C throughput rows predate the 256-byte sparse-merge tiling.
> - **Baselines differ.** Report B's 99%-loss baseline at `K = 1,024` is 0.463 GB/s, against 0.57 GB/s in BENCHMARKS.md, because the harnesses differ.
> - **Memory figures.** Workspace means bytes the caller provides through `Workspace`. Resident memory also includes caller-owned packets. Figures quoted for the current code (`625a433`) are its own `required_workspace_bytes` estimates.

> [!NOTE]
> The status box above describes §1–§5. §6 records the landed Wave C-2.5 algorithms (after commit `c1c04e1`), §7 records the shipped Wave D tracks, honest `#987` No-Go verdicts, and the locked Phase-IV idle-host verification (including `R2-2A-Enc-Surgical`), and §8 summarizes the deferred Tier-B `v2` research frontier and hard impossibility bounds from Rounds 1 and 2. Concrete hexadecimal examples and counterexamples in this historical research record reflect the original AES `0x11B` base polynomial used during the study; the production tower subsequently migrated to primitive Reed–Solomon `0x11D` (see [`../math.md`](../math.md) and [`../math_details.md`](../math_details.md)). **Repository scope note:** Legacy Mode 1 block-fountain code discussed in this historical archive was subsequently removed from this pure-streaming repository and archived separately; the causal streaming, wire-framing, and SIMD-kernel derivations remain directly applicable to the current tree.

**Contents**

1. [Executive Summary](#1-executive-summary)
2. [Theory and Prototype Measurements by Frontier](#2-theory-and-prototype-measurements-by-frontier)
3. [Falsified Ideas and Counterexamples](#3-falsified-ideas-and-counterexamples)
4. [Implementation Plan](#4-implementation-plan)
5. [Independent Checks in This Record](#5-independent-checks-in-this-record)
6. [Wave C-2.5: Landed Algorithms](#6-wave-c-25-landed-algorithms)
7. [Wave D: Shipped Algorithms and Honest No-Go Verdicts](#7-wave-d-shipped-algorithms-and-honest-no-go-verdicts)
8. [Tier-B v2 Research Frontier and Hard Impossibility Bounds](#8-tier-b-v2-research-frontier-and-hard-impossibility-bounds)

---

## 1. Executive Summary

**Verdicts.**

- **GO** means the change can drop in without altering the wire format or the public ABI.
- **GO (additive)** means it needs a new API entry point.
- **Opt-in** means a separate profile that users must choose explicitly.
- **No-go** means the idea is ruled out.

The "Track" column refers to the implementation plan in §4.

### 1.1 Drop-In Upgrades

| # | Upgrade | Prototype result | Verdict | Track |
|---:|---|---|---|---|
| U1 | Mode 1 Regime C 64-byte ceiling strips | 99% scattered loss, `S = 1,408 B`: 1 → 6 parallel tasks; 3.85× merge speedup on 8 threads | GO | T5 |
| U2 | Packet-midpoint shortened Lagrange with root-spectrum bypass (Regime C) | 99% loss, `K = 1,024..50,000`: +19% to +33% on 1 thread, 2.67× to 3.59× on 8 threads, bit-exact | GO | T5 |
| U3 | Zero-copy vertical 256-byte column slabs in `decode_block` | Report B, `K = 4,096`, `S = 64 KiB`, 50% loss: tile scratch 5.20 MiB against a 1,051.8 MiB workspace estimate (1 thread), and 2.66 → 2.81 GB/s; on 8 threads, 8.64 → 12.26 GB/s. Report A: about 84 MiB on a 1 GiB block (0.082×) | GO | T5 |
| U4 | Stateful `K`-slot payload pool for `FountainDecoder` | Stateful workspace 4.11× → about 1.13× the block (Report B); 1.09× owned workspace (Report A). Neither report gave the workload, thread count or included allocations | GO | T5 |
| U5 | Reversible in-place `GF(2^8)` wavefront DFS (encoder) | Report A: deleting `dfs_dual_` cuts persistent workspace 3.01× → 2.01× at `K = 16,384`, `S = 64 KiB`; 64-stream `K = 1,024` encode prototype 160.7 → 423.8 GB/s. Wave A plan (T4): `NoDfs` gains wavefront traversal at its existing 2.01×, while `Full` keeps its third buffer, so `NoDfs` < `Full` still holds (§2.2) | GO | T4 |
| U6 | Incremental tensor-split epoch rebase, plus tiled parallel rebase and ping-pong pacing | `K = 16,384`: rebase 5,581 → 3,543 µs (1.58×, 1 thread); real-weight 8-thread tiled rebase 5.19 → 2.47 ms (2.10×); pacing spreads the remaining rebase across 256 leaves instead of one 5.6 ms stall | GO | T4 |
| U7 | Wire-exact dyadic quotient for `K = 2^p + 2^q` | Prototype at `K = 65,537`, `S = 1,408 B`: RAM 201.3 → 100.7 MiB (−50%), setup 55.56 → 29.33 ms (1.89×), identical wire bytes. Wave A keeps the canonical `T`-row planes (option 3B); the compact −50% layout (3A) is deferred to Wave B (§2.7) | GO | T4 |
| U8 | 256-byte column-tiled batch scratch for `FountainCachePolicy::Minimal` | `K = 16,384`, `S = 64 KiB`: `Minimal` persistent workspace (1.004×) plus about 32 MiB of tiled batch scratch ≈ 1.035× the block, at full batch speed | GO | T4 |
| U9 | GFNI 64-way tower inverter and vectorized 1D `GF(2^16)` LCH-FFT in `KernelTable` | 65,536 `GF(2^16)` inverses: 93.65 → 1.28 µs (73.4×); `GF(2^32)`: 1,082.8 → 4.69 µs (231×); 1D LCH-FFT 1.56× | GO | T1 |
| U10 | Streaming power-of-two `GF(2^16)` chunk cap (§2.5) | `W = 256` at the default cap of 256 (encoder 128 → 64, decoder 256 → 64): encode +41%, decode +62%, 99.9th-percentile repair time 16.80 → 10.53 µs | GO | T2, T3 |
| U11 | Streaming online `ctz` chunk IFFT in the encoder | 256-chunk IFFT tail spike 10.38 → 4.03 µs (2.58×) | GO | T2 |
| U12 | Streaming two-window staggered-staircase Hankel reduction (decoder Stage 3c) | `E = 256`: 10,509 → 663 µs (15.86×); `E = 512`: 79,789 → 4,761 µs (16.76×); exact singularity test for two-window components | GO | T3 |
| U13 | Fused `encode_and_emit` on 64-byte L2-resident vertical stripes | 64 streams, `K = 1,024`: two-block 50% trace 90.3 → 120.4 GB/s (151.6 GB/s on Astra's rerun); one-block 50% batch 107.1 → 196.9 GB/s; Tier 3 with rebase 29.5 → 109.1 GB/s | GO (additive) | Not yet scheduled |
| U14 | Epoch-shifted subfield merge and degree-skipped radix-4 merge (Regime C, Report A Theorems 1.1–1.2) | Regime C merge 1.35× to 1.41× within an epoch, 1.07× across 7 to 26 epochs | GO | Not yet scheduled |

### 1.2 Opt-In Profiles and Deferred Items

| Item | Prototype result | Why it is not a default | Status |
|---|---|---|---|
| `Serval-Turbo`: systematic sparse plus 16-row LCH-HDPC precode | Isolated `emit_repair(random_id)` at `K = 16,384`: 389.40 → 0.10 µs per packet (3,848×); Report A also claims peeling plus inactivation decoding in `O(K)` at 99% loss | Gives up exact MDS. Report A estimates about `2.3e-10` failure probability with one extra packet. That estimate and the `O(K)` claim are unverified: the report states neither the ensemble nor whether `O(K)` is expected or worst case | Opt-in profile |
| Pure-`GF(2^8)` small-window streaming | Ring Cauchy (`128 + 128`, `W = 128`): decode 4.97 GB/s (1.91×). `192 + 64`: 3× fewer Cauchy multiplies and no odd-`S` padding | Ring Cauchy: `W = 128`. `192 + 64`: `W` of 96–128 or less and `E` of 64 or less. Staggered `GF(2^8)` Cauchy is not superregular (§3) | Opt-in profile |
| `GF(2^16)` → `GF(2^32)` lifting via `[P0 \| P2]`, `[P1 \| P3]` pairing | Half-planes are not permuted, but a lifted view with virtual zero lanes is required (§2.5) | Does not raise the rank of already-received singular rows. It needs its own field-admission rule, and repair size differs by 2 B when `S mod 4` is 1 or 2 | Opt-in profile |
| Sparse near-MDS profile for 99% loss at `K = 50,000` | Target: close the single-thread gap to Wirehair V2 (no comparable end-to-end measurement yet) | Gives up exact MDS | Opt-in profile |
| `GF(2^32)` parities with each chunk coefficient in `V_5` minus `V_4` | 1.25× faster `GF(2^32)` fold (prototype) | Only 3 of the 4 fold stages collapse, and full rank is not guaranteed (§2.5, §3). Valid on the 32-byte and `0xC0` wire forms, but canonical M2-Var and M2-R both require bit 23 | Deferred |
| Online arrival decode | About 2× lower time to decode after the last packet, on the diode late-join trace `lj0` | Final-packet dependence gives a lower bound proportional to `e_0 S` on work after the last packet | Not yet scheduled |

### 1.3 Ruled Out

| Idea | Reason |
|---|---|
| `GF(2^40)`, `GF(2^48)` or `GF(2^56)` tails inside Serval's tower to remove odd-`S` padding | Subfield obstruction with the tower and tier chain (§2.6); the saving is at most 0.21% for payloads near 1,408 B |
| Heavier single-point kernels for cold, isolated random repair IDs | The current kernel already runs at 83% of raw XOR bandwidth (`K = 16,384`, `Minimal`, Tier 2; §2.3) |
| RFC 6330 or RFC 8681 interoperation through header changes | Both standards fix the payload equations themselves, not just the headers |

---

## 2. Theory and Prototype Measurements by Frontier

Notation follows [math.md](../math.md):

- `s_j` are the subspace vanishing polynomials, `V_j` the `j`-dimensional Cantor subspaces, and `ω_i` the evaluation points.
- `T = next_pow2(K)` is the transform size, `e_0` the number of erasures, and `L_0` the set of missing source indices.
- `n` denotes a power-of-two merge or FFT grid size, and `S` always means packet bytes.

### 2.1 Extreme Scattered Loss (Mode 1, Regime C)

**Root cause of poor scaling (Report B).** At `S = 1,408 B`, each quarter-plane is `L = 352 B`.

- With `parallel_min_slab_bytes = 256`, the merge gets $`\lfloor 352 / 256 \rfloor = 1`$ slab.
- Tier 3 has a single plane group, so the merge uses 1 worker no matter how many cores are available.
- Ceiling-splitting into 64-byte strips (5 × 64 B + 1 × 32 B = 6 strips) gives 6 tasks and a 3.85× merge speedup on 8 threads. This is upgrade U1; it needs a matching workspace planner and masked-tail handling.

**The merge already avoids most `GF(2^32)` work.** Every node transform inside the sparse merge runs at shift 0.

- For grids of size $`n \le 2^{16}`$, all butterfly twiddles lie in $`\mathbb{F}_{2^{16}}`$.
- On those grids, stages 8 and above lie in $`\mathbb{F}_{2^8}`$, because $`s_8(V_{16}) = V_8`$. On larger grids this fails: for example $`s_8(v_{16}) = \mathtt{0x0100}`$.
- On those same grids ($`n \le 2^{16}`$), only two kinds of product multiply in $`\mathbb{F}_{2^{32}}`$: the leaf products (degree 8 or less) and two pointwise products per frequency per internal node. At $`n = 131{,}072`$, the stage-0 butterfly at base 65,536 already has twiddle $`\mathtt{0x10000}`$, outside $`\mathbb{F}_{2^{16}}`$.

**Shortened Lagrange with root-spectrum bypass (Report B, upgrade U2).** Serval treats the shortened positions as zeros: $`P(\omega_j) = 0`$ for $`j \in [K, T)`$, with $`G = T - K \le K - 1`$. Then $`P = D_G \cdot Q`$, with $`\deg Q \lt K`$, where

```math
D_G(x) = \prod_{j=K}^{T-1} (x \oplus \omega_j).
```

- $`D_G`$ also factors into $`\mathrm{popcount}(T - K)`$ closed-form dyadic coset terms of the form $`s_j(x) \oplus s_j(b_j)`$, so no size-$`G`$ tree is needed. Over the supported range, $`K \le 16{,}777{,}215`$, that is at most 23 terms; $`K = 8{,}388{,}609`$ needs all 23.
- Interpolate $`Q`$ over all $`K`$ sorted received points $`a_i`$, with received values $`Y_i`$ and weights $`v_i = Y_i / \big(D_G(a_i)\,A'(a_i)\big)`$. Here $`A(x) = \prod_{i=0}^{K-1} (x \oplus a_i)`$ is the received-point locator. The packet-midpoint split gives it two children, $`A = A_L A_R`$.
- The root numerator then has degree below $`K \le T`$, so nothing aliases modulo $`s_t`$.
- Each root child $`J \in \{L, R\}`$ has a weighted numerator $`N_J(x) = \sum_{i \in J} v_i \prod_{k \in J,\, k \ne i} (x \oplus a_k)`$.
- For $`K \ge 2`$, every missing output $`l \in L_0`$ follows directly from the two root children. For $`K = 1`$, the result is the constant. In the formula below:
  - $`\widehat{N}_L`$ and $`\widehat{N}_R`$ are the size-$`T`$ origin-grid transform spectra of the zero-padded child numerators;
  - $`\widehat{A}_L`$ and $`\widehat{A}_R`$ are the spectra of the full monic child locators, including their leading coefficients.

```math
D_l = P(\omega_l) = D_G(\omega_l) \left( \widehat{N}_L[l]\,\widehat{A}_R[l] \oplus \widehat{N}_R[l]\,\widehat{A}_L[l] \right).
```

Compared with the current Swap-Ratio path, this removes five steps:

- synthesizing the missing-point locator;
- the inverse transform and derivative over the block-0 survivors;
- the size-$`T`$ inverse transform at the root;
- the per-output derivative scaling;
- the final size-$`T`$ target evaluation.

It still needs the received-point locator, its derivative values, and both monic child locators. The current tree keeps 2–8 points in a single leaf, so the root needs an explicit two-child split, or a direct-leaf fallback, even for $`K = 2`$.

Splitting at packet midpoints keeps 92% to 96% of subtrees of size 1,024 or less inside a single epoch. That avoids epoch-bucket padding, though the spectra still need zero extension.

| `K` (epochs touched) | Baseline, 1 / 8 threads (GB/s) | Upgraded, 1 / 8 threads (GB/s) |
|---:|---:|---:|
| 1,024 (2) | 0.463 / 0.358 | 0.616 (+33%) / 0.990 (2.77×) |
| 4,096 (7) | 0.307 / 0.293 | 0.403 (+31%) / 0.781 (2.67×) |
| 16,384 (25) | 0.223 / 0.227 | 0.289 (+30%) / 0.815 (3.59×) |
| 50,000 (77, shortened) | 0.118 / 0.117 | 0.140–0.148 (+19% to +25%) / 0.383 (3.27×) |

All rows use `S = 1,408 B` and 99% uniform random loss, and every result was bit-exact.

**Epoch-shifted subfield merge (Report A, Theorems 1.1 and 1.2).**

- **Epoch shift.** Repairs in epoch $`E`$ have the form $`\omega_r = b_E \oplus z_r`$ with $`z_r \in \mathbb{F}_{2^{16}}`$. Substituting $`Y = x \oplus b_E`$ gives $`\tilde{A}_E(Y) = \prod_r (Y \oplus z_r) \in \mathbb{F}_{2^{16}}[Y]`$. This splits the four-plane $`\mathbb{F}_{2^{32}}`$ numerators into two $`\Phi_{16}`$ half-plane pairs: 1.50 instead of 2.25 multiplies per byte per factor.
- **Degree-skipped radix-4 merge.** Merging four degree-bounded payload numerators (each of degree below $`n/4`$) on a grid of size $`n`$ skips the top two zero-high-half stages. That is $`5 \log_2 n - 8`$ stages instead of $`6 \log_2 n - 3`$, or 23.5% fewer at $`n = 16{,}384`$. A monic child locator can have degree exactly $`n/4`$, so the count applies to numerators only.
- **Measured.** Within an epoch, the Regime C merge ran 1.35× to 1.41× faster (1.074 → 1.512 GB/s at `K = 1,024`), and 1.07× faster across 7 to 26 epochs. This is upgrade U14, not yet scheduled; it is separate from the inverter in U9.

**GFNI tower inverter (Report A, Theorem 1.3, upgrade U9).**

- The maps $`a_1 \mapsto \alpha a_1^2`$ on $`\mathbb{F}_{2^8}`$ and $`A_1 \mapsto \beta A_1^2`$ on $`\mathbb{F}_{2^{16}}`$ are $`\mathbb{F}_2`$-linear.
- Forming the norm therefore compiles to constant `vgf2p8affineqb` and `vgf2p8mulb` instructions.
- `vgf2p8affineinvqb(x, 0x0102040810204080, 0)` then inverts 64 lanes at once and maps 0 to 0. Under Intel's row ordering, that constant is the identity affine matrix.
- An $`\mathbb{F}_{2^{16}}`$ inverse takes 7 vector operations per 64 lanes, and an $`\mathbb{F}_{2^{32}}`$ inverse takes 22. The $`\mathbb{F}_{2^{16}}`$ case was checked exhaustively over all 65,536 inputs.

**Boundary against Wirehair V2 (Report B).** Regime dispatch must stay driven by geometry, not a fixed $`e_0 / K`$ cutoff such as 70%.

- A dense repair coset favours Regime B even at 100% loss.
- Dedicated guards remain for `K = 1`, $`e_0 = 0`$, and the shortened `GF(2^32)` positions above `K = 65,536`.
- At `K = 50,000` on one thread, an exact-MDS balanced-tree decode still makes about 270 passes over the block, a ceiling of about 0.20 GB/s.
- Wirehair V2 peels in $`O(K)`$ at 0.56 to 2.23 GB/s, but it is not exact MDS. The archived cohort in [BENCHMARKS.md](../BENCHMARKS.md) shows a mean of 0.00400 extra packets at `K = 64` and 0.00360 at `K = 1,024`. Closing the gap at `K = 50,000` is a target for the opt-in near-MDS profile, not a measured result.

### 2.2 Large-Block Memory (Mode 1)

**Zero-copy vertical column slabs (upgrade U3).** Source and repair packets already store their four quarter-planes contiguously ($`P_0 \Vert P_1 \Vert P_2 \Vert P_3`$). A decoder can therefore process 256-byte vertical tiles straight out of the caller's packets. That removes the deinterleaving copies and the 16 KiB-stride access to staging planes, although access across many caller-owned packets can still miss the TLB.

| Measurement (`K = 4,096`, `S = 64 KiB`, 50% loss) | Before | After |
|---|---:|---:|
| Workspace, 1 thread | 1,051.8 MiB (current estimate) | 5.20 MiB of tile scratch (4.00 MiB tile + 1.20 MiB locators), 202× less |
| Decode, 1 thread | 2.66 GB/s | 2.81 GB/s (+5.6%) |
| Workspace, 8 threads | 1,163.9 MiB (current estimate) | 33.42 MiB of tile scratch, 34.8× less |
| Decode, 8 threads | 8.64 GB/s | 12.26 GB/s (+41.9%) |

Report A measured 2.59 → 5.20 GB/s (2.00×) at `S = 64 KiB`, with 67× less slab scratch. On a 1 GiB block it reported about 84 MiB of zero-copy workspace (0.082×). Its crossover rule: use 256-byte vertical tiles when `S` is at least 8 KiB, and full-row in-place processing when `S` is 4 KiB or less.

**Sizing contract.** Today `decode_block` calls the stateful `reset`, whose public estimate includes eight `K`-row planes, and the overlap fallback stages survivors through those planes. The planned rule comes from the T5 design gate (boards `#1006` and `#1012`):

- **Published bound.** `required_workspace_bytes` stays the maximum of the stateful estimate and a one-shot estimate.
- **One-shot estimate.** It covers metadata, tree spectra, the per-worker tile scratch, and a checked `need_copy * S` staging reserve for survivor overlap, reserved before the first output write.
- **Disjoint-input peak.** When no survivor buffers overlap, the peak is metadata, tree spectra and tile scratch.
- **The 202× and 34.8× figures** compare the tile scratch with the current estimate, as listed in the table. Total caller workspace is measured in T5's experiment gate.

Two public-contract safeguards are mandatory (Astra, Report B):

1. **Survivor swaps and rotations.** Missing outputs never overlap the received inputs, but surviving output buffers may swap, rotate or partly overlap other surviving inputs. Examples: `[A, B]` becoming `[B, A]`, or two `S + 1`-byte buffers mapping `{A, B}` to `{B + 1, A + 1}`.
   - Every fallible allocation and the survivor copy plan must be prepared before the first output byte is written. Only then may the decoder reconstruct every missing output across all tiles.
   - After that, it copies survivors with simultaneous-copy (cycle-safe) semantics.
   - The workspace estimate must include the $`O(K \log K)`$ tree spectra.
2. **Odd or tiny `S`.**
   - Test `base = q * L + cb < ell` before forming any pointer. Here `ell` is `S` for sources and Tier-1 repairs, and `4 * L` for Tier-2/3 repairs.
   - Clamp each load by the tile width, by `L - cb` and by `ell - base`, and synthesize zeros for lanes that are absent.
   - Clamp source writes to `S`.

**Stateful `K`-slot payload pool (upgrade U4).** The streaming decoder keeps only `K` physical payload slots: every arrived source plus the payloads of the lowest-coordinate retained repairs. It adds 256-byte vertical working slabs, cutting stateful workspace from 4.11× to about 1.13× the block size.

Logical and physical retention must stay separate:

- **Logical table unchanged.** The logical repair table stays exactly as it is today: up to `K` repair keys, kept independently of source arrivals, with the same counters, admission maximum, duplicate table and tier reporting.
- **Reclaimed payload slot.** When a source reclaims a repair's payload slot, that repair stays logically retained. Replaying it still returns `DuplicatePacket`, as today. Because `e_0` only shrinks, a reclaimed payload can never be among the repairs a later decode needs.
- **Logical eviction.** Only a repair evicted from the logical table, by a lower-coordinate repair, leaves the duplicate table. Replaying it returns `Ok`, as ignored surplus.

**Reversible wavefront DFS (Report A, Theorem 2.2, upgrade U5).** Take an exposed outer $`\mathbb{F}_{2^8}`$ butterfly:

```math
(X', Y') = \big(X \oplus w_1 Y,\; X \oplus (w_1 \oplus 1)\,Y\big).
```

Moving it to twiddle $`w_2`$ in place takes one differential butterfly:

1. Recover $`Y = X' \oplus Y'`$.
2. Add $`\Delta w \cdot Y`$ to both halves, where $`\Delta w = w_1 \oplus w_2`$. This gives $`\big(X \oplus w_2 Y,\; X \oplus (w_2 \oplus 1) Y\big)`$.

- **Astra's counterexample.** Once the child stages have expanded ($`\log_2 M \ge 10`$), retwiddling only the root is wrong:
  - Setup: $`M = 1{,}024`$, local block 0 → 1, raw outer input $`(0, 0, 0, 1)`$. Block 0 expands this to $`(0, 0, 188, 189)`$.
  - Block 1's root, left-child and right-child twiddles are $`(188, 92, 224)`$.
  - A fresh transform under block 1 gives the correct $`(176, 12, 237, 80)`$. Applying the root differential to the expanded state and then changing the child twiddles gives the wrong $`(13, 177, 237, 80)`$.
- **The exact rule.** Restore the expanded non-root outer levels bottom-up, then retwiddle the root.
  - With $`d = \log_2 M - 8`$ for $`M \gt 256`$, a block wrap costs at most $`(2d - 1) M / 2`$ outer pairs: restoring $`d - 1`$ levels, one root change, and re-expanding $`d - 1`$ levels.
  - It costs nothing within a block, and at $`M = 65{,}536`$ there are no block wraps. The ordinary traversal and epoch-rebase work remain in both cases.
- **Report A's result.** Deleting `dfs_dual_` cuts persistent workspace by 1.00 GiB at `K = 16,384`, `S = 64 KiB` (3.01× → 2.01×). About 1 GiB of emission scratch is budgeted separately.
- **Wave A plan (T4).** The current tests require three things:
  - `NoDfs` < `Full`;
  - leaf-boundary advances, and a hit that returns to the resident leaf after a random miss, must both succeed with zero caller scratch (the random miss itself may use caller scratch);
  - a non-sequential seek must fit an 8 MiB scratch bound where the four-plane path would need 16 MiB.

  So:
  - The wavefront runs in place on `epoch_dual_`, which holds the traversal state and the resident output leaf.
  - `NoDfs` gains wavefront throughput at its existing 2.01×.
  - `Full` keeps its third buffer, now used for the next epoch's ping-pong pacing (U6), and stays at 3.01×.
  - The −33.3% for `Full` therefore does not apply in Wave A.
  - The hot set at `K = 1,024`, `S = 1,408 B` shrinks from 4.68 to 1.76 MiB per core. That is below Zen 5's equal-share L3 budget of 4 MiB per core (32 MiB shared per eight-core CCD).
- **Random repairs.** While the wavefront has expanded `epoch_dual_` in place, that buffer no longer holds the clean epoch-rebased coefficients. A non-sequential miss that would normally read `epoch_dual_` must therefore do one of two things:
  - evaluate from the canonical polynomial planes;
  - restore the affected levels first.

  Either way, the miss must leave the resident leaf intact, so that the next sequential hit still needs zero scratch, and it must stay within the 8 MiB tight-scratch bound. T4's design must specify which path it takes, and when.

**Encoder `Minimal` policy (upgrade U8).** For batch emission at `K = 16,384`, `S = 64 KiB`, `Minimal`'s persistent workspace is 1.004× the block. Tiling the batch scratch to 256-byte columns (about 32 MiB) brings the total to about 1.035× while running batches at full speed.

### 2.3 Isolated Random Repair IDs

**Input dependency.** In any systematic exact-MDS code, linear or not, fix $`K - 1`$ sources. The map from the remaining source to any repair is then injective, so every repair depends on all $`K`$ sources ($`8KS`$ raw bits). This is an input-dependency statement. It does not bound per-query work after preprocessing: an encoder that precomputes and stores repair values can answer a cached ID in $`O(S)`$, and the current encoder already serves cache hits.

**Speed-of-light audit (Report B, `S = 1,408 B`).**

| `K` | One-pass XOR reference | Current `emit_repair` |
|---:|---:|---:|
| 1,024 (in L3) | 18.29 µs (78.8 GB/s) | Tier 2: 17.19 µs (83.8 GB/s); Tier 3: 31.45–36.57 µs |
| 16,384 | 434.55 µs (53.1 GB/s) | `Minimal`, Tier 2: 523.55 µs (44.1 GB/s, 83% of raw XOR) |

The existing two-stage paired kernel already matches or beats standalone radix-8 and Kronecker variants: 36.6 against 54.4 µs at Tier 3, `K = 1,024`. For cold, uncached single repairs, little is left to gain from kernel work. Sublinear cost per repair needs either precomputation and storage or a different code, such as the opt-in `Serval-Turbo` profile.

### 2.4 Epoch Rebase Stall and 64-Core Scaling

**Non-sparsity of the translation (Report B).** Take two different epochs $`E \ne F`$ and the shift $`\Delta b = \omega_{32}\big((E \oplus F) \ll 16\big)`$.

- $`\Delta b`$ does not lie in $`V_{16}`$, whereas $`\ker s_j = V_j \subseteq V_{16}`$ for every $`j \lt 16`$.
- So none of the 16 translation multipliers $`s_j(\Delta b)`$ vanish, even under Gray-code epoch order.
- When $`E \oplus F = 1`$, stages 9 to 15 do fall in $`\mathbb{F}_{2^8}`$.
- More generally, for a step $`E \to E + 1`$ with $`c = \mathrm{ctz}(E + 1)`$, stages $`i \gt c`$ lie in $`\mathbb{F}_{2^{16}}`$ and stages $`i \gt c + 8`$ lie in $`\mathbb{F}_{2^8}`$. For example, $`E = 1 \to 2`$ has $`E \oplus F = 3`$, which leaves only stages 10 to 15 in $`\mathbb{F}_{2^8}`$.

**Incremental tensor-split rebase (Report A, Theorem 3.1, upgrade U6).** Let $`T \le 65{,}536`$, $`\Delta_E = b_E \oplus b_{E+1}`$ and $`c = \mathrm{ctz}(E + 1)`$.

- For every $`i \gt c`$, $`s_{16}(s_i(\Delta_E)) = s_{16+i}(\Delta_E) = 0`$.
- So $`U_{\Delta_E} = U^{(0..c)}_{\mathrm{lo}} \circ \big(D_{\mathrm{hi}}^{-1} Z_{\mathrm{hi}} D_{\mathrm{hi}}\big)`$, with $`D_{\mathrm{hi}}^{\pm 1}`$ running entirely in $`\mathbb{F}_{2^{16}}`$.
- At $`c = 0`$, which covers half of all transitions, this costs 3.25 instead of 4.50 multiplies per byte.
- With $`t = \log_2 T`$, only stages $`0 \le i \lt t`$ exist, so the number of full-width stages is $`\min(t, c + 1)`$. The low set is $`i \le \min(c, t - 1)`$ and the high set is $`c \lt i \lt t`$.
- Averaged over all 65,535 transitions, that count is 1.99976 at $`T = 65{,}536`$ (where it equals $`c + 1`$) and 1.99969 at $`T = 16{,}384`$.

Measurements:

| Change | Result |
|---|---|
| Incremental rebase, `K = 16,384`, epoch 61,034 → 61,035 (Report A) | 5,581 → 3,543 µs (1.58×), with no reads of the source planes |
| Real-weight tiled rebase, `K = 16,384`, `S = 1,408 B` (Report B) | 1 thread in place, no scratch: 5,086 µs (epoch 1) and 5,187 µs (epoch 12,345). 8 threads with 64-byte tiles and +24.0 MiB transient scratch: 2,397 µs (2.12×) and 2,473 µs (2.10×) |
| Ping-pong pacing | Each of the 256 leaves of epoch `E` prepares 1/256 of epoch `E + 1` in the freed third buffer, respecting the stage barriers (pre-scale, zeta, post-scale). This spreads the rebase work rather than removing it. The single 5.6 ms stall affects one batch in 256 (0.39% of batches) or one packet in 65,536 (0.00153%). A paced wall-clock rate was not reported |

As a hypothetical upper limit, removing the 5.61 ms rebase entirely would cut the time per 65,536 repairs at `K = 16,384` from 19.26 ms to 13.65 ms (6.76 GB/s). Pacing alone does not establish that rate.

**64-core small-block encode (Report B).** The gap at `K = 1,024`, `S = 1,408 B` is 62.91 GB/s for Serval against 100.13 GB/s for Wirehair V1. It is partly a harness asymmetry:

- **Serval harness.** It poisons the repair buffer before the encode start barrier and compares it with an expected buffer after the end barrier. The release trace has 507 repairs (0.68 MiB per buffer); Report B's prototype trace had 546 (0.73 MiB).
- **Footprint.** Report B estimates 5.88 MiB per core for its trace. That is above the equal-share L3 budget of 4 MiB per core (376 MiB against 256 MiB in total; the host has a 1 MiB private L2 per core and 32 MiB of shared L3 per eight-core CCD).
- **Wirehair harness.** Its timed loop skips the poison and verify steps, and Report B estimates its footprint at 3.60 MiB per core.

The algorithmic fix is upgrade U13: a fused `encode_and_emit` working on 64-byte vertical stripes that stay in each core's 1 MiB private L2 (256–512 KiB per core). The prototype matched `FountainEncoder` bit for bit:

| Workload (64 streams) | Before | After |
|---|---:|---:|
| Two-block 50% trace (546 repairs) | 90.33 GB/s (91.55 on rerun) | 120.35 GB/s (151.61 on Astra's rerun) |
| One-block 50% batch (512 repairs) | 107.07 GB/s | 196.91 GB/s |
| One-block 100% batch (1,024 repairs) | 51.57 GB/s | 168.63 GB/s (3.27×) |
| Tier 3 with real-weight rebase, epoch 12,345 | 29.51 GB/s | 109.06 GB/s (3.70×) |

### 2.5 Causal Streaming Small Windows and Staggered Bursts

**Power-of-two chunk cap (Report B, upgrade U10).**

- **Today (`625a433`).** `max_chunk_size` must be a power of two in `[16, 256]`, and its default is 256, so an explicit 256 cannot be told apart from the default.
  - The encoder uses 16-packet chunks when `W` is 128 or less, and $`\min(\text{cap}, \mathrm{floor\_pow2}(W/2))`$ when $`128 \lt W \lt 512`$ (128 at `W = 256`).
  - The decoder uses $`\min(\text{cap}, \mathrm{floor\_pow2}(W))`$, which is 256 at `W = 256`.
- **Proposal.** On every valid `GF(2^16)` configuration, additionally cap chunks at $`\max(64, \mathrm{floor\_pow2}(W/4))`$, keeping the existing clamps. At `W = 256` and the default cap of 256, this moves the encoder from 128 to 64 and the decoder from 256 to 64. For `W` of 1,024 or more, nothing changes.
- **Rationale.** Under independent 10% loss at `W = 256`, an intact 256-packet chunk has probability $`0.9^{256} \approx 1.9 \times 10^{-12}`$. That motivates smaller chunks but is not a performance guarantee.
- **Measured (Report B).** Encode 2.71 → 3.81 GB/s, decode 1.89 → 3.06 GB/s, and 99.9th-percentile repair time 16.80 → 10.53 µs. The wire format does not change.

**Online `ctz` chunk IFFT (Report A, Theorem 4.1, upgrade U11).** The encoder folds each 256-packet chunk's inverse transform in incrementally as packets arrive, as Mode 1 already does. This cut the chunk-completion spike from 10.38 to 4.03 µs (2.58×).

**Hankel reduction of two-window staircases (Report A, Theorem 4.3, upgrade U12).** Consider a square unresolved component with two window supports: $`L \cup C`$ with $`m_1`$ repairs and $`C \cup R`$ with $`m_2`$ repairs. The notation is:

- $`l`$, $`c`$ and $`r`$ are the numbers of erasures in the three disjoint support sets, with $`E = l + c + r = m_1 + m_2`$.
- $`L(z)`$, $`C(z)`$ and $`R(z)`$ are the monic erasure-locator polynomials of those sets.
- $`X_1(z)`$ and $`X_2(z)`$ are the repair-anchor polynomials of the two windows.
- $`W_1 = L C`$ and $`W_2 = C R`$ are the erasure locators of the two windows. At each anchor $`a`$ of window $`i`$, let $`\rho_i(a)`$ be the repair value after subtracting the known sources. The unknown numerator then satisfies $`N_i(a) = W_i(a)\,\rho_i(a)`$.
- $`I_i`$ interpolates the values $`W_i(a)\,\rho_i(a)`$, not the raw repair values, over window $`i`$'s anchors. Since $`X_i(a) = 0`$, the term $`X_i H_i`$ cannot correct a wrong anchor value.
- $`H_i`$ is the unknown correction. With $`h_1 = l + c - m_1`$ and $`h_2 = c + r - m_2`$, $`H_i`$ has $`h_i`$ coefficients.
- Squareness gives $`h_1 + h_2 = c`$.

Then:

1. Writing $`N_i = I_i \oplus X_i H_i`$ turns the condition $`R N_1 \equiv L N_2 \pmod{C}`$ into $`H_1 \oplus G H_2 \equiv B \pmod{C}`$. Here $`G = L X_2 / (R X_1) \bmod C`$ and $`B = (L I_2 \oplus R I_1) / (R X_1) \bmod C`$.
2. Label the windows so that $`h_2 \le h_1`$, exchanging all window labels if necessary. Equivalently, when $`h_1 \lt h_2`$, solve the same system with $`(G^{-1},\, G^{-1} B,\, H_1,\, h_1)`$ in place of $`(G,\, B,\, H_2,\, h_2)`$.
3. Take degree-below-$`c`$ representatives of $`G`$ and $`B`$, and define $`g_k = [z^{-k-1}]\,(G / C)`$ and $`b_k = [z^{-k-1}]\,(B / C)`$, the Laurent coefficients at infinity. With $`(H_2)_j`$ the ascending monomial coefficients of $`H_2`$, they form a scalar Hankel system of order $`h = h_2`$ with the same nullity, for $`0 \le i \lt h`$:

```math
\sum_{j=0}^{h-1} g_{i+j}\,(H_2)_j = b_i .
```

- **Speed.** At $`E = 256`$ this replaced 10,509 µs of Gauss–Jordan elimination with 663 µs (15.86×). At $`E = 512`$: 79,789 → 4,761 µs (16.76×).
- **Exact singularity test.** The Hankel nullity also gives an exact singularity test, with no Monte Carlo involved.
- **Planned gates.** Use the reduction only when all of the following hold, and otherwise fall back to the existing Stage 3c:
  - $`E \ge 16`$;
  - $`h_1, h_2 \ge 0`$, which by squareness gives $`h \le c/2 \le (E - 2)/2`$ when both flanks are nonempty;
  - the anchors within each interpolation are distinct, and the denominators are invertible.

  On a singular system, keep the existing residual consistency check.

**`GF(2^32)` parities from `V_5` minus `V_4` (Report A, Theorem 4.2; deferred).** Choose every chunk coefficient $`c_m`$ in $`V_5 \setminus V_4`$. Its Cantor index then satisfies $`16 \le \mathrm{index}(c_m) \lt 32`$: bit 4 is set and all higher bits are clear, since bit 4 alone would also admit, for example, `0x30`. Equivalently, bit 20 of the coordinate index of $`c_m v \oplus z`$ is set and all higher bits are clear. The parity points then lie in $`(V_5 \setminus V_4)\,v \oplus V_{16}`$.

- **Stage collapse.** Report A described seven of eight fold stages collapsing to $`\mathbb{F}_{2^{16}}`$. Astra's check found fewer. For $`c = \omega_{16} = \mathtt{0xae}`$ and $`x = c v`$, the upper 16-bit limbs of $`s_0(x), \dots, s_7(x)`$ are `ae, 0c, 5c, bc, 01, 00, 00, 00`. Only stages 5–7 lie in $`\mathbb{F}_{2^{16}}`$: three of the four stages (4–7) used by the 256-to-16 fold.
- **Measured speedup.** The prototype reported a 1.25× faster $`\mathbb{F}_{2^{32}}`$ fold. The exact operation measured still needs to be identified.
- **Rank.** Report A observed full rank on the $`4 \times 4`$, $`8 \times 8`$ and $`16 \times 16`$ syzygy schedules it tested, but did not record their masks, anchors or sampling rule. Rank is not guaranteed in general: Astra found a $`4 \times 4`$ rank-3 counterexample (§3).
- **Wire impact.** It is deferred because canonical M2-Var and M2-R both require bit 23 of the coordinate (§1.2).

**State-space bound (Report A, Theorem 4.0).** Any linear sliding accumulator with $`R`$ rows has state-space rank at most $`R`$ across a time cut. Rank here means one of two things: scalar state over the chosen field, or the coefficient rank per payload lane when the state is $`R`$ packet rows with no auxiliary retained input. One raw `S`-byte row can carry up to $`8S`$ binary dimensions.

**Pure-`GF(2^8)` small windows (opt-in).** Report B's ring-Cauchy prototype ran at `W = 128`, `S = 1,408 B`, with 20% parity and 10% loss, and recovered 963 of 963 losses.

- **Encode:** 3.22–4.55 GB/s, with 1.76 µs at the 99th percentile and 2.20 µs at the 99.9th.
- **Decode:** 4.97 GB/s, which is 1.91× the `GF(2^16)` path's 2.61 GB/s.
- **Anchor updates are rolling:** $`A_x \leftarrow A_x \oplus (D_{\mathrm{old}} \oplus D_{\mathrm{new}}) / (x \oplus y)`$.
  - This holds only when the outgoing and incoming packets share the same slot coordinate $`y`$.
  - It costs $`O(1)`$ per anchor per field lane, that is $`\Theta(S)`$ byte work per anchor.
  - Ring maps and periods for each design:
    - **Ring Cauchy (`128 + 128`), `W = 128`:** source slot `seq mod 128`, cycling through 128 disjoint anchor indices.
    - **`192 + 64`:** source period 192 and anchor period 64. Report A scopes it to `W` of 96–128 or less and `E` of 64 or less.
    - **Choosing the formula.** Use the single-denominator shortcut only when $`y_{\mathrm{old}} = y_{\mathrm{new}}`$. Otherwise use the two-denominator update $`D_{\mathrm{old}} / (x \oplus y_{\mathrm{old}}) \oplus D_{\mathrm{new}} / (x \oplus y_{\mathrm{new}})`$. For example, `192 + 64` at `W = 128` slides slot 0 out and slot 128 in, so it needs the two-denominator form.
  - Keeping the ordinal repair span below the anchor period (128 or 64) is a sufficient check that anchors stay distinct across overlapping windows.

Two proven caveats keep it opt-in (§3).

**Staggered `GF(2^16)` stall and lifting.** Pairing the planes as `[P0 | P2]` and `[P1 | P3]` lifts `GF(2^16)` equations into the subfield of `GF(2^32)`. Three caveats apply:

- **Byte embedding.** The embedding differs from native `GF(2^32)`. At `S = 4`, multiplying wire bytes `(1, 0, 0, 0)` by $`u`$ gives `(0, 0, 1, 0)` in native `GF(2^16)` half-plane order, which is `(0, 1, 0, 0)` in the lifted wire order below. At `S = 5`, the split is at byte 3 instead of 4.
- **The lifted view.** Let $`H = \lceil S/2 \rceil`$ and $`Q = \lceil S/4 \rceil`$.
  - Extend each `GF(2^16)` half-plane $`A`$ and $`B`$ from $`H`$ to $`2Q`$ bytes with virtual zero lanes, and split each at $`Q`$.
  - Both endpoints order the `GF(2^32)` planes as `A_lo, B_lo, A_hi, B_hi` (the lifted wire order). The repair wire length is $`4Q`$.
  - The decoder currently rejects a field mismatch on admission, so this profile needs its own admission rule.
- **Rank.** Extending the field does not raise the rank of rows already received.
- **Remedy.** For a one-dimensional deficiency with null vector $`v`$, any admissible row $`a`$ with $`a \cdot v \ne 0`$ clears it. One timely covering repair, plus the faster Stage 3c solver above, is the tested drop-in remedy for the rare staggered stall.

### 2.6 Odd-S Padding and Standards Interoperation

**Nonlinear Singleton-type bound (Reports A and B).** Take any exact-MDS code with $`K \ge 2`$ and alphabet $`q = 256^S`$, linear or not, and shorten it on $`K - 2`$ coordinates:

```math
(N - K + 2)(q - 1) \le q^2 - 1 \quad\Longrightarrow\quad N \le q + K - 1 = 256^S + K - 1 .
```

For $`S \le 3`$, at most $`2^{24} - 1`$ repairs are possible. So for $`K \ge 2`$, unpadded repairs across the full $`2^{32}`$ horizon are impossible for $`S \in \{1, 2, 3\}`$, whatever the construction. ($`K = 1`$ allows plain repetition.)

**Tail extensions for `S` of 5 or more.**

- Report B verified three tail polynomials as irreducible over the AES field `GF(2^8)` with polynomial `0x11B`:
  - $`y^5 + y + \mathtt{0x03}`$, giving $`\mathbb{F}_{2^{40}}`$;
  - $`y^6 + y^2 + y + \mathtt{0x31}`$, giving $`\mathbb{F}_{2^{48}}`$;
  - $`y^7 + y + 1`$, giving $`\mathbb{F}_{2^{56}}`$.
- But Serval's Cantor chain $`s_{i+1} = s_i^2 + s_i`$ needs the tower, and $`\mathbb{F}_{2^{32}} \cap \mathbb{F}_{2^{8d}} = \mathbb{F}_{2^{\gcd(32, 8d)}}`$. That intersection is $`\mathbb{F}_{2^8}`$ for $`d = 5`$ and $`d = 7`$, and $`\mathbb{F}_{2^{16}}`$ for $`d = 6`$. None of these spans $`W_{32}`$.
- Report A notes that $`\mathbb{F}_{2^{48}}`$ alone keeps the Tier-2 decoupling.
- This rules out reusing Serval's tower and tier chain for the tail. It does not rule out every unpadded tail code. An independent Reed–Solomon lane over $`\mathbb{F}_{2^{40}}`$, for example, has enough points for the 32-bit horizon, but it changes the tail arithmetic and the wire equations.
- The saving is 1–3 bytes: 0.07%–0.21% for payloads near 1,408 B, and nothing when `S` is a multiple of 4 (including `S = 1,408`). So the current padding rules stay the default. At `S = 5`, for example:
  - Mode 1 Tier-1 repairs carry 5 B and Tier-2/3 repairs 8 B;
  - Serval v1 streaming carries 6 B with GF16 parity and 8 B with GF32.

  Choosing `S` as a multiple of 4 avoids padding entirely.

**RFC 6330 and RFC 8681.** Both standards prescribe the payload equations themselves. RaptorQ fixes its intermediate symbols and tuples over the `0x11D` octet field. RLC fixes PRNG-driven coefficients, with both a `GF(2^8)` (`0x11D`) scheme and a binary `GF(2)` scheme. Header reframing cannot produce wire interoperation, so this is a hard no-go for the core.

### 2.7 Non-Power-of-Two Quotient Factoring and Online Arrival Decode

**Wire-exact dyadic quotient factoring (Report A, Theorem 6.1, upgrade U7).** The theorem covers $`K = 2^p + 2^q`$ with $`q \lt p`$. A general $`K`$ decomposes into $`\mathrm{popcount}(K)`$ dyadic cosets (for example $`7 = 4 + 2 + 1`$) and needs either that general decomposition or the existing path. For the two-coset case, write the occupied prefix as $`U = V_p \sqcup (v_p \oplus V_q)`$, with vanishing polynomial $`W(x) = s_p(x)\, s_q(x \oplus v_p)`$ and $`W' = s_p \oplus s_q(\cdot \oplus v_p)`$. Factor the codeword polynomial as $`P(x) = D_{[\lvert U \rvert, T)}(x)\, F_0(x)`$. Report A's two-coset Swap-Ratio decode then recovers $`F_0`$ from unchanged V1 packets, where $`F_0(a) = P(a) / D_{[K, T)}(a)`$. The sets involved are:

- $`D \subset U`$, the field points of the erased sources;
- $`M = U \setminus D`$, the surviving source points;
- $`J`$, the field points of $`\lvert D \rvert`$ distinct received repairs outside $`V_t`$.

Let $`L`$ and $`R`$ be the locator polynomials of $`D`$ and $`J`$. Then, for each $`\ell \in D`$:

```math
F_0(\ell) = \frac{W'(\ell)\, R(\ell)}{L'(\ell)} \left[ \bigoplus_m \frac{F_0(m)\, L(m)}{W'(m)\, R(m)\, (\ell \oplus m)} \oplus \bigoplus_r \frac{F_0(r)\, L(r)}{W(r)\, R'(r)\, (\ell \oplus r)} \right].
```

Here $`m`$ runs over $`M`$ and $`r`$ over $`J`$. Repairs lie outside $`U`$, so $`W(r) \ne 0`$. Astra verified this form exactly for $`K = 3, 6, 9, 12, 18`$. The full derivation goes into [math.md](../math.md) when U7 ships.

**Status in Wave A.**

- T4 owns only the encoder setup.
- Following the coordinator's ruling (board `#1018`, option 3B), Wave A keeps `polynomial_planes()`'s canonical `T`-row planes. Those planes alone occupy 192 MiB (201.33 MB) at `K = 65,537`, `S = 1,408 B`. This record does not establish which allocations make up Report A's 201.3 MiB baseline.
- So Wave A can gain setup speed, but not the −50% RAM. The compact layout (option 3A) is evaluated in Wave B.
- The quotient decoder is not scheduled. V1 wire bytes are unchanged, so the existing decoder still decodes these packets.

At $`K = 65{,}537 = 2^{16} + 1`$, with $`v = \omega_{32}(65{,}536)`$, the factoring takes a closed form that needs no input prescaling:

```math
P(x) = \big(1 \oplus s_{16}(x)\big)\, H(x) \oplus d \cdot \frac{s_{16}(x)\,\big(s_{16}(x) \oplus 1\big)}{x \oplus v} .
```

Here $`H`$ is the interpolant on $`V_{16}`$ and $`d = P(v)`$. At $`x = v`$, the fraction must be cancelled as a polynomial before it is evaluated; evaluated raw, it is 0/0. Setup then uses exactly two 65,536-row $`\Phi_{16}`$ inverse transforms instead of one 131,072-row transform. The prototype measured −50% RAM (201.3 → 100.7 MiB) and 1.89× faster setup (55.56 → 29.33 ms), with identical wire bytes.

**Online arrival decode (Report A, Theorem 6.3; not yet scheduled).**

- During packet arrival, the decoder can run the existing online inverse-transform hooks (`ifft_online_step_gf8`, `_gf16`, `_gf32` in `kernels.hpp`) on every complete, unweighted dyadic subtree that is aligned and correctly shifted.
- On the diode late-join trace with contiguous arrivals (`lj0`), Report A measured roughly 2× lower time from the last packet to decoded data.
- Every missing output has a nonzero Lagrange dependence on the `K`-th packet. With explicit recovered outputs, this gives a lower bound of $`\Omega(e_0 S)`$ on the work after the last packet. It is a lower bound only, not a matching latency law.

---

## 3. Falsified Ideas and Counterexamples

| Idea | What went wrong | Source |
|---|---|---|
| Galois-conjugate `GF(2^16)` trees across epochs | Pairing $`r`$ with $`\phi_{16}(r)`$ keeps denominators in $`\mathbb{F}_{2^{16}}[x]`$. But at 99% loss Report A found only 19 conjugate matches among 4,096 repairs; it did not say whether that counts pairs or roots, nor how many roots were fixed. With $`n`$ roots, $`f`$ fixed roots and $`p`$ complete pairs, the closure has $`2n - f - 2p`$ roots; Report A reports that the degree grew 1.84×, pushing the FFT grid from 4,096 to 8,192. Speed fell to 0.46× (0.338 against 0.739 GB/s), and unbalanced per-epoch buckets reached 0.60×. Any disjoint partition gives an exact-MDS merge ($`N = N_L A_R \oplus N_R A_L`$). Among the algorithms evaluated on this trace, degree-balanced radix-4 splits did best (1.03× to 1.07×). The gap of about 235 tree stages against 28 in Regime B describes these algorithms on this trace; it is not a proven lower bound | A |
| Uneven splits at 65,536-repair epoch boundaries | At about 655 packets per epoch, uneven counts round up to the next power of two (13 × 660 = 8,580 > 8,192), inflating rows 1.3× to 1.58× and adding 1,024-row rebase padding. Splitting at packet midpoints won | B |
| LT-style sparse repairs over the LCH codeword without inverting a precode | A generic sparse XOR of degree 2 or more over $`C = \mathrm{FFT}_\gamma(\mathrm{IFFT}_0(D))`$ has no guaranteed evaluation coordinate. There are exceptions: at $`K = T = 2`$, $`P`$ is affine, so $`P(\omega_4) \oplus P(\omega_5) \oplus P(\omega_6) = P(\omega_7)`$. In the construction and trace Report A evaluated, peeling stalled at 50% mixed loss between $`K/2`$ dense systematic equations and $`K/2`$ sparse ones. `Serval-Turbo` must therefore invert a sparse plus 16-row HDPC systematic precode at setup | A |
| Streaming parity coefficients in $`V_4`$ minus zero | Since $`\phi_{16}(c_m v \oplus z) = c_m v \oplus (z \oplus c_m)`$, every $`V_4`$ micro-coset is closed under conjugation. Report A observed rank-deficient $`4 \times 4`$, $`8 \times 8`$ and $`16 \times 16`$ staircases with identically zero Hankel matrices. It did not record the masks, anchors or sampling rule, so this remains a qualitative observation. Moving to $`V_5`$ minus $`V_4`$ did not reproduce the deficiency on Report A's schedules, but it is not a general fix (next row) | A |
| Streaming parity coefficients in $`V_5`$ minus $`V_4`$ as a general full-rank fix | Not guaranteed. Take tower anchors `0xae0000`, `0xae00ae`, `0xae0001`, `0xae00af` (all with $`c = \mathtt{0xae}`$) and sources `0`, `1`, `0xbc`, `0x5c4b` (sequences 0, 1, 2, 1147). Let the first two repairs cover the first three erasures and the last two cover the last three. The masked Cauchy matrix then has rank 3, with null vector `(0x7ad0, 0x64d8, 0xbff3, 1)` | Astra review |
| Cyclic-power anchors $`\beta A_\beta`$ in `GF(2^8)` | Non-contiguous minors become singular because $`255 = 3 \cdot 5 \cdot 17`$. With primitive $`g = 3`$, row exponents $`\{0, 3\}`$ and column exponents $`\{0, 85\}`$ give an all-ones $`2 \times 2`$ matrix, since $`g^{255} = 1`$ | B |
| Staggered (masked) `GF(2^8)` Cauchy | Not superregular. Take anchors $`x \in \{128, 129, 161\}`$ and sources $`y \in \{0, 1, 2\}`$ as raw AES field bytes (`0x11B`; with Serval's coordinate map the determinant is `0xa4` instead), and windows $`[0,2)`$, $`[0,3)`$, $`[1,3)`$. The $`3 \times 3`$ minor has determinant $`\mathtt{0xf5} \oplus \mathtt{0x0e} \oplus \mathtt{0xfb} = 0`$. Frozen-window `GF(2^8)` Cauchy is still MDS. For staggered use, a rank-revealing solver is required, and keeping ordinal repair spans below the anchor period (128 for ring Cauchy, 64 for `192 + 64`) is sufficient to keep anchors distinct | B |
| Heavier single-point kernels for cold random IDs | Radix-8 and Kronecker wrappers were slower than the existing paired kernel (54.4 against 36.6 µs), and that kernel already reaches 83% of raw XOR bandwidth (`K = 16,384`, `Minimal`, Tier 2). One prototype radix-8 test had a double-XOR bug at bit 11 (`rep_idx = 2048`); Astra caught it before conclusions were drawn | B |
| A fixed 70% erasure cutoff for Regime C | A dense repair coset favours Regime B even at 100% loss, so dispatch must stay driven by geometry | B |
| `GF(2^16)` → `GF(2^32)` lifting as a stall fix | Extending the field does not change the rank of singular rows already received. What clears a one-dimensional deficiency with null vector $`v`$ is any admissible new row $`a`$ with $`a \cdot v \ne 0`$; a timely covering repair is the tested remedy | B |

---

## 4. Implementation Plan

### 4.1 Wave A: Parallel Drop-In Tracks

Each track owns disjoint files and builds in its own `/tmp` directory. No track changes public headers or the wire format. Every code track (T1–T5) follows the same three-step gate before any change reaches `main` (board `#987`). T0 covers only this record (board `#981`).

1. **Design gate.** A short design note that Carbon and Astra-6.2 must sign off before any code is written.
2. **Experiment gate.**
   - Measure the baseline (`625a433`) against the branch, apples to apples, on realistic workloads: small and large `K` or `W`, `S` of 64 B, 1,408 B and 64 KiB, one thread and many, throughput, 50th/99th/99.9th-percentile latency, and RAM.
   - Keep only sub-changes with a clear, repeatable end-to-end win and no material regression elsewhere.
   - Revert anything neutral or regressing, or gate it behind a measured threshold, and report the numbers honestly.
3. **Code review and verification.** Dual Carbon and Astra-6.2 approval (0 P0, 0 P1), plus the five-stage verification matrix.

| Track | Owner | Upgrades | Files | Reviewers |
|---|---|---|---|---|
| T0 | `@docs-architect` | This record | `docs/FUNDAMENTAL_ALGORITHMS.md` | `@horizon-research`, `@astra-reviewer-5`, `@md-render-verifier` |
| T1 | `@simd-avx512` | U9: `batch_inv_gf16`, `batch_inv_gf32`, `lch_fft_1d_gf16`, `lch_ifft_1d_gf16` in `KernelTable` (U14 merge integration not yet scheduled) | `src/internal/kernels/{kernels.hpp, kernels_scalar.cpp, kernels_avx512_gfni.cpp, kernels_avx2_gfni.cpp, kernels_dispatch.cpp}`, `tests/test_kernels.cpp` | `@carbon-reviewer-3`, `@astra-reviewer` |
| T2 | `@mode2-encoder` | U11, plus U10 on the encoder side | `src/internal/stream/stream_encoder.cpp`, new `tests/test_stream_algo_upgrades.cpp` | `@carbon-api-architect`, `@astra-reviewer-3` |
| T3 | `@mode2-decoder` | U12, plus U10 on the decoder side | `src/internal/stream/stream_decoder.cpp`, `tests/test_stream.cpp` | `@carbon-reviewer-3`, `@astra-reviewer-3` |
| T4 | `@mode1-encoder` | U5, U6, U7, U8 | `src/internal/fountain/fountain_encoder.cpp`, `tests/test_fountain.cpp` | `@carbon-api-architect`, `@astra-reviewer-2` |
| T5 | `@mode1-decoder` | U1, U2, U3, U4 | `src/internal/fountain/fountain_decoder.cpp`, `tests/test_fountain_decoder_ram.cpp` | `@horizon-research`, `@astra-reviewer-4` |

Two Wave A constraints:

- **T4** must preserve the workspace ordering that `tests/test_c_api.cpp` checks: `Minimal` < `NoDfs` < `Full`, and twice `Minimal` < `Full`.
- **T5** must preserve the decoder's overflow guards (`K = 9` with `S = 2^58` on LP64, and `S = 2^26` on ILP32) and keep `required_workspace_bytes` monotonic in the thread count.

### 4.2 Wave B: Integration

- Register the new tests in the CMake test lists. For example, `tests/test_stream_algo_upgrades.cpp` goes into `cmake/stream.cmake`.
- Route existing decoder and locator paths through the new `KernelTable` inverter and 1D transform where they help.
- Decide on the additive and wire-affecting items: U13 (`encode_and_emit`) and the collapsed `GF(2^32)` parities.

### 4.3 Wave C: Verification and Documentation

- Wave C is the integrated rerun. It comes after each track's own baseline-versus-candidate gate (§4.1), not in place of it.
- Measure end-to-end application impact with the real-UDP applications being built under `simulations/` (boards `#988` and `#989`). They are in progress and not part of `625a433`. Planned coverage: file transfer, a data diode with late joiners, live video, and VoIP or gaming, with configurable loss patterns, join times and competitor options (Wirehair, RaptorQ, Siamese, CauchyCaterpillar).
- Run the full verification matrix: GCC and Clang Release builds, ASan, UBSan, TSan, baseline ELF and ISA purity, and the C ABI and bindings.
- Re-run `bench_rateless` on the same host.
- Then refresh [README.md](../README.md), [BENCHMARKS.md](../BENCHMARKS.md), [code_math.md](../code_math.md) and, where a theorem becomes part of the shipped algorithm, [math.md](../math.md).

### 4.4 Not Yet Scheduled

- U13, fused `encode_and_emit` (additive API).
- U14, the epoch-shifted and degree-skipped Regime C merge.
- `GF(2^32)` parities from `V_5` minus `V_4` (affects M2-Var and M2-R; rank not guaranteed).
- Online arrival decode (Report A, Theorem 6.3).
- The opt-in profiles in §1.2.

---

## 5. Independent Checks in This Record

While writing this record I re-checked the following claims with standalone Python arithmetic, independent of the reports' prototypes:

| Claim | Result |
|---|---|
| Mean of $`\mathrm{ctz}(E + 1) + 1`$ over the 65,535 epoch transitions | 1.99976 unclipped (equal to the stage count at $`T = 65{,}536`$); 1.99969 when clipped to $`\min(t, c + 1)`$ at $`T = 16{,}384`$ |
| Irreducibility over `GF(2^8)` (`0x11B`) of $`y^5 + y + \mathtt{0x03}`$, $`y^6 + y^2 + y + \mathtt{0x31}`$ and $`y^7 + y + 1`$ | All three irreducible (Rabin test) |
| $`\gcd(32, 8d)`$ for $`d = 5, 6, 7`$ | 8, 16, 8 |
| Stage counts at $`n = 16{,}384`$ | 62 against 81, which is 23.5% fewer |
| Staggered `GF(2^8)` Cauchy minor in §3, with anchors and sources taken as raw field elements | The three nonzero Leibniz terms are `0xf5`, `0x0e` and `0xfb`; their sum is 0, so the minor is singular |
| Singleton-type bound arithmetic | $`(N - K + 2) \le q + 1`$ gives $`N \le q + K - 1`$ |

Astra-6.2's review of this record reproduced every check above. It also contributed the corrected DFS witness, the `V_5` minus `V_4` rank counterexample and the stage-collapse limbs, and confirmed that `0x0102040810204080` is the identity matrix for `vgf2p8affineinvqb`.

All other figures are as reported by the research agents. They await each track's baseline-versus-candidate gate and then the Wave C integrated rerun.

---

## 6. Wave C-2.5: Landed Algorithms

This section records the five Wave C-2.5 tracks as they landed after commit `c1c04e1` (prior to the Wave D upgrades in §7; note that the `A1_fast_GO` chunk transform cache in §6.4 was later superseded on `W >= 1,024`, `plane_stride <= 8,192 B` by Wave D `4B.4`'s global rolling $`Q_\gamma`$ polynomial). The active streaming file, function, and line mapping is in [code_math.md §7](../code_math.md#7-super-block-folding-tiny-windows--shortrelative-frames); this section gives the identities each track relies on, why they are exact, and what the integrated benchmarks measured.

- **Where the numbers come from.** Unless explicitly noted as Phase-IV, every figure below comes from the Wave C-3 Step 2A sweep (board `#1520`): GCC 13.3 Release, test hooks off, AVX-512+GFNI on the Threadripper 9980X unless stated, every decode verified with `memcmp`. "Before" is the same-ISA CSV sweep committed at `c1c04e1` (`results/*.csv` in that commit), so before-and-after ratios include every change made since those CSVs were recorded (Waves A through C-2.5), not Wave C-2.5 alone. Tables marked "hooks-off probe" come from a separate probe run alongside the CSV sweep, with a different harness and no archived logs; those historical Wave C-2.5 probe tables are preserved in §6.1–§6.4 below, while the locked streaming release measurements that supersede them live in [BENCHMARKS.md](../BENCHMARKS.md) (including [BENCHMARKS.md §4.4](../BENCHMARKS.md#44-wide-blackout-per-op-latency--hot-working-set-benchmarks)).
- **Names.** The source comments use two overlapping schemes. "W1" and "W5+" in `poly_trees.cpp` are Wave B-3A changes: the 1D $`\mathbb{F}_{2^{32}}`$ transform split into two $`\mathbb{F}_{2^{16}}`$ halves when every twiddle lies in $`\mathbb{F}_{2^{16}}`$, and the adjoint-evaluator cancellation. "Track W-1" to "Track W-5" are the Wave C-2.5 tracks below. In particular, Track W-1 is encoder emission, not the decoupled decode transform.
- **Notation.** As in [math.md](../math.md) and the [math_details.md](../math_details.md) chapter suite (`docs/math/`), $`\bar{X}_k(x) = \prod_{j : k_j = 1} s_j(x)`$ with the Cantor normalization $`s_j(v_j) = 1`$, and the subspace polynomials compose: $`s_{i+j} = s_i \circ s_j`$. At an evaluation point $`x`$, write $`w_s = s_s(x)`$; then $`w_0 = x`$ and $`w_{s+1} = w_s^2 \oplus w_s`$.

### 6.1 Zero-Scratch Single-Point Emission (Track W-1)

Track W-1 replaces the cold single-repair path of the Mode 1 encoder with kernels that read the immutable polynomial planes once and write only the output. The scratch-admission check of the old path is kept, so the public scratch contract does not depend on the instruction set.

**Cand 1b, the single-point fold.** Splitting $`P = P_{\mathrm{lo}} \oplus s_{n-1} P_{\mathrm{hi}}`$ at the top stage and recursing gives $`P(x)`$ from $`2^n - 1`$ steps of the form $`a \oplus w_s b`$. That is the same multiply count as one aligned coset of size 1 in [Ch 2 §3.4](math/02-additive-fft-calculus.md#34-subtree-skipping-evaluation-and-dense-subtree-promotion), but the intermediate values live in a carry stack of at most 22 strips in L1 instead of $`T/2`$ scratch rows.

**Cand 2, row splitting.** Write a coefficient index as $`k = a 2^m + j`$ with $`j \lt 2^m`$. The low and high bits select disjoint factors of $`\bar{X}_k`$, and $`s_{m+b} = s_b \circ s_m`$, so

```math
\bar{X}_{a 2^m + j}(x) = \bar{X}_j(x)\, \bar{X}_a\big(s_m(x)\big), \qquad P(x) = \bigoplus_{a} \bar{X}_a\big(s_m(x)\big)\, P_a(x),
```

where $`P_a`$ is the polynomial formed by rows $`[a 2^m, (a+1) 2^m)`$. Each chunk is an independent single-point evaluation, scaled by $`\prod_{b : a_b = 1} w_{m+b}`$. With a thread pool, the encoder splits wide planes into column slabs and uses at most 16 row chunks when a plane is at most 384 bytes. The same identity blocks large polynomials into L2-sized row groups on one thread.

**Cand 1d, the shortened contraction.** For $`K \lt T`$ the encoder's polynomial interpolates the source packets with zeros at the shortened positions $`[K, T)`$. Let $`p = n - 1`$, $`h = 2^p`$, and let $`Q = 2^q`$ be the smallest power of two with $`K \le h + Q`$. When $`Q \le T/4`$,

```math
P(x) = (1 \oplus w_p)\, P_{\mathrm{lo}}(x) \oplus \gamma\, R_{\mathrm{tail}}(x), \qquad \gamma = w_p \prod_{s=q}^{p-1} \big(1 \oplus s_s(v_p) \oplus w_s\big),
```

where $`P_{\mathrm{lo}}`$ has the coefficients $`c_0, \dots, c_{h-1}`$ and $`R_{\mathrm{tail}}`$ has the $`Q`$ coefficients $`c_{h-Q+k} \oplus c_{2h-Q+k}`$. Only $`h + Q`$ rows are read; rows $`[h, 2h - Q)`$ are never touched.

*Proof.* Let $`R = P_{\mathrm{lo}} \oplus P_{\mathrm{hi}}`$, of degree below $`h`$. On the upper half $`v_p \oplus V_p`$ we have $`s_p = 1`$, so $`P = R`$ there. The shortened positions $`h + Q \le i \lt 2h`$ give $`P(v_p \oplus \omega_j) = 0`$ for $`Q \le j \lt h`$, so $`R`$ vanishes on $`v_p \oplus (V_p \setminus V_q)`$. That set is the disjoint union of the cosets $`v_p \oplus v_s \oplus V_s`$ for $`q \le s \lt p`$, each of which is the zero set of $`s_s(x \oplus v_p \oplus v_s) = w_s \oplus s_s(v_p) \oplus 1`$ (linearity and $`s_s(v_s) = 1`$). Hence $`R = L \tilde{R}`$, where $`L = \prod_{s=q}^{p-1} (w_s \oplus s_s(v_p) \oplus 1)`$ and $`\deg \tilde{R} \lt Q`$. Expanding $`L`$ gives $`\bar{X}_{h-Q}`$ plus terms $`\bar{X}_m`$ whose index $`m`$ uses only bits $`q, \dots, p - 1`$. Multiplying by $`\bar{X}_k`$, $`k \lt Q`$, uses disjoint bits, so the top $`Q`$ coefficients of $`R`$ are exactly those of $`\tilde{R}`$, which is $`R_{\mathrm{tail}}`$. Finally, $`P = P_{\mathrm{lo}} \oplus w_p (P_{\mathrm{lo}} \oplus R) = (1 \oplus w_p) P_{\mathrm{lo}} \oplus w_p L R_{\mathrm{tail}}`$. ■

The contraction needs the unrebased polynomial; rebased `epoch_dual_` slabs and row-split chunks evaluate all rows. For the sub-coset kernel (Cand P5, at most 16 outputs) the contraction applies when the sub-coset has at most $`Q`$ points.

**Low in-epoch offsets.** If $`u = \mathrm{coord} \bmod 2^{16}`$ satisfies $`u \lt 2^d`$, then $`\omega_u \in V_d`$ and $`s_j(\omega_u) = s_{j-d}(s_d(\omega_u)) = 0`$ for $`j \ge d`$, so every $`\bar{X}_k`$ with $`k \ge 2^d`$ vanishes at $`\omega_u`$. A single repair at in-epoch offset $`u \gt 0`$ therefore reads only $`\min(M, 2^{\lfloor \log_2 u \rfloor + 1})`$ rows of the epoch-rebased planes, where $`M = \min(T, 65{,}536)`$; at $`u = 0`$ it copies row 0.

**Measured: isolated random `emit_repair`** (hooks-off probe, Tier 3, coordinate near $`10^9`$, `S = 1,408 B`, µs per repair). The `const` overloads read only the immutable planes; "8T single call" is the `ParallelForFn` overload; "8T shared `const`" is eight threads each making single-thread `const` calls on one encoder, reported as the effective time per repair across all eight.

| `K` | 1T mutable | 1T `const` | 8T single call | 8T shared `const` |
|---:|---:|---:|---:|---:|
| 1,024 | 39.16 | 19.21 | 2.31 | 2.63 |
| 4,096 | 207.28 | 80.10 | 7.33 | 11.10 |
| 16,384 | 1,610.15 | 300.74 | 49.58 | 42.99 |

Isolated random repair IDs remain the slow case relative to sequential emission (§2.3); these figures narrow the gap but do not change that guidance.

### 6.2 Regime C Midpoint Bypass Kernels (Track W-2)

Track W-2 speeds up the packet-midpoint shortened-Lagrange decode with root-spectrum bypass (upgrade U2, §2.1). It changes how the quantities of that formula are computed, not the formula, so decoded bytes are unchanged.

**2D Cantor planar transform.** With $`C = 2^{\ell}`$ and $`k = rC + c`$, the composition rule gives $`\bar{X}_k(x) = \bar{X}_c(x)\, \bar{X}_r(s_{\ell}(x))`$. A size-$`2^q`$ transform at shift $`\sigma`$ is therefore an $`M = 2^{q-\ell}`$-point transform in $`y = s_{\ell}(x)`$ at shift $`s_{\ell}(\sigma)`$ applied to every column, followed by a $`C`$-point transform of each row $`r`$ at shift $`\sigma \oplus \omega_{rC}`$. The code uses $`\ell = 8`$ for $`11 \le q \le 14`$ and $`\ell = 12`$ (recursing into $`16 \times 256`$) for $`q \in \{15, 16\}`$, so every pass works on column tiles of at least 64 bytes in 8 or 16 KiB of stack.

**Simultaneous derivative and cross evaluation.** For received point $`a_i`$ in the left half, the weight $`v_i = Y_i / (D_G(a_i) A'(a_i))`$ needs $`A'(a_i) = A_L'(a_i)\, A_R(a_i)`$. Both $`A_L'`$ and $`A_R \bmod A_L`$ are polynomials of degree below $`\deg A_L`$ evaluated at the roots of $`A_L`$, so one transposed descent of the left tree, on a coset $`\sigma \oplus V`$ that contains no root, evaluates both at once: one root transform, one batched inversion and one shared descent instead of two. When no root-free coset exists, a Bostan–Lecerf–Schost evaluator is the fallback.

**Fused tree build and radix-4 merge.** The $`\mathbb{F}_{2^{32}}`$ tree builder computes child spectra and leaf matrices in one bottom-up pass. A radix-4 supernode absorbs its two children, whose coefficient polynomials are never formed; they are tagged so that consumers reconstruct them from cached spectra or the two materialized grandchildren, depending on the evaluator. The radix-4 merge forms

```math
N_u = \bigoplus_{i=0}^{3} B_i\, N_{c_i}, \qquad B_i = \prod_{j \ne i} A_{c_j},
```

on each quarter coset $`\omega_{iQ} \oplus V_{\log_2 Q}`$ of the size-$`S`$ grid with four size-$`Q`$ child transforms and one fused four-term multiply-accumulate, then runs one size-$`S`$ inverse transform. When a node grid has at most $`2^{16}`$ points, its shifts (0 or $`\omega_{iQ}`$) lie in $`\mathbb{F}_{2^{16}}`$ and so does every twiddle; multiplication by an $`\mathbb{F}_{2^{16}}`$ constant acts separately on the two $`\mathbb{F}_{2^{16}}`$ limbs of an $`\mathbb{F}_{2^{32}}`$ element, so each four-plane transform runs as two independent $`\mathbb{F}_{2^{16}}`$ plane pairs (the Wave B-3A decoupling). Larger grids use the full $`\mathbb{F}_{2^{32}}`$ transform.

**Dual-packed merge.** The merge is lane-wise linear. When $`\lvert U_L \rvert = \lvert U_R \rvert`$ the two trees have the same shape, so for planes of at most 32 bytes the left and right payloads are packed side by side in one row (offset 16 or 32 bytes) and share every transform; only the pointwise spectra differ. Small-`S` merges then run half as many transforms, each on rows of at least 64 bytes.

**1-CCD scheduling.** Sparse decode work grows as $`O(K \log^2 K)`$ per byte lane rather than with the payload $`KS`$. The automatic thread cap therefore uses $`\max(KS, \min(4 K L \lceil \log_2 K \rceil^2, 15\,\mathrm{MiB}))`$ as its footprint, which unlocks eight threads for small packets while staying below the 16 MiB point at which the Exp 6 rule spreads work over a second CCD.

**Measured: 99% scattered loss, 1T → 8T decode** (GB/s, hooks-off probe; encode in parentheses for `S = 1,408 B`).

| `K` | `S = 64 B` | `S = 1,408 B` |
|---:|---:|---:|
| 1,024 | 0.142 → 0.545 | 1.171 → 3.604 (0.958 → 1.428) |
| 4,096 | 0.107 → 0.513 | 0.750 → 2.363 (0.638 → 1.042) |
| 16,384 | 0.089 → 0.442 | 0.505 → 1.408 (0.463 → 0.792) |
| 50,000 | 0.059 → 0.246 | 0.293 → 0.707 (0.285 → 0.469) |

Against the CSVs committed at `c1c04e1`, Wave C-3 one-thread 99% decode at `S = 1,408 B` rose on AVX-512+GFNI from 0.57 to 1.22 GB/s at `K = 1,024`, from 0.31 to 0.82 at `K = 4,096`, and from 0.10 to 0.27 at `K = 262,144` (rising further in the locked Phase-IV release sweep to 1.38, 0.93, and 0.29 GB/s, with `K = 50,000` reaching 0.45 GB/s after Wave D `F1-A1/A2`). On AVX-128 and SSSE3 it temporarily fell in Wave C-3 from 0.13–0.14 to 0.03 GB/s at `K = 4,096` because the 128-bit `KernelTable` initializers omitted the new `GF(2^32)` row-MAC slots (`scale_rows_gf32`, `mul_add_rows_gf32`, `mac4_rows_gf32`, `mac4_dual_rows_gf32`), silently defaulting `merge_sparse_rec_gf32` to scalar (separately, only AVX2+GFNI and AVX-512+GFNI carry native 1D `GF(2^16)` transform kernels; plain AVX2, plain AVX-512, AVX-128, SSSE3, and NEON use the 2D planar path for $`2^{11}`$ to $`2^{16}`$ points and scalar below that). Wave C-4 implemented native 128-bit `GF(2^32)` row-MAC kernels across AVX-128, SSSE3, and NEON with compile-time table-completeness guards, lifting Phase-IV 99% decode at `K = 4,096, S = 1,408 B` to 0.22 GB/s on AVX-128 and 0.20 GB/s on SSSE3 (`1.57×–1.60×` above `c1c04e1`).

### 6.3 Streaming Encoder Fold (Track W-3)

**Shifted-origin fold ("Theorem 4A").** [Theorem 5.2 (Ch 7 §5.3)](math/07-mode2-causal-streaming.md#53-theorem-52-the-single-read-weighted-fold) folds one chunk at a time. Place a chunk of $`G = 2^g`$ sources at offset $`\delta`$ (a multiple of $`G`$) inside an aligned super-block of $`B`$ sources with origin $`o_B`$, and take its inverse transform $`\hat{D}`$ at shift $`\omega_{\delta}`$, so that $`\hat{D}(\omega_{\delta} \oplus \omega_t) = D_t`$. For a repair coset with $`h_B = \gamma_m \oplus o_B`$ and $`h_c = h_B \oplus \omega_{\delta}`$, Lagrange interpolation over $`\omega_{\delta} \oplus V_g`$ (vanishing polynomial $`s_g(x \oplus \omega_{\delta})`$, derivative 1) and $`s_i(h_B \oplus \omega_u) = s_i(h_B)`$ for $`i \ge 4`$, $`u \lt 16`$ give

```math
\bigoplus_{i=0}^{2^g - 1} \frac{D_i}{Z_u \oplus \omega_{\delta} \oplus \omega_i} = \bigoplus_{j=0}^{15} p_j\, \bar{X}_j(Z_u), \qquad p_j = \bigoplus_{t=0}^{2^{g-4}-1} \lambda_t\, \hat{d}_{16t+j}, \qquad \lambda_t = s_g(h_c)^{-1} \prod_{r=0}^{g-5} s_{4+r}(h_B)^{t_r},
```

with $`4 \le g \le 8`$, $`0 \le i \lt 2^g`$, $`0 \le t \lt 2^{g-4}`$ ($`t_r`$ its bits), $`0 \le u \lt 16`$ and $`Z_u = h_B \oplus \omega_u`$. The final 16-point transform is at shift $`h_B`$ for every chunk of the super-block. That is what lets the encoder fuse them.

- **`W3-E`, fused super-block fold.** The $`p_j`$ of all chunks in a contiguous run inside one super-block add up before the transform, so a run costs one matrix product of (anchors × 16-row groups) and one 16-point transform per anchor.
- **`W3-ZM`, zero merge.** Taking $`g = 4`$ for every leaf removes all merge butterflies: each 16-row leaf $`u`$ is transformed alone at shift $`\omega_{16u}`$, and its weight is $`1 / s_4(h_B \oplus \omega_{16u}) = 1 / (s_4(h_B) \oplus s_4(\omega_{16u}))`$ by linearity. Since $`s_4(\omega_{16u})`$ is a byte, the same 16-entry offset table serves $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$, and all weights of a run come from one batched inversion. The encoder uses this on one thread and merges to full chunk size when it has a thread pool.
- **`W3-A+`, pending-front reconstruction.** When the window start moves into a transformed pending chunk, only the merge stages above each surviving dyadic piece are undone, in one pass; under `W3-ZM` there are none, and at most two 16-row leaves (the straddling leaf and the front survivor) are transformed back.
- **`W3-C`, deadline pacing.** The next bank starts once fewer than $`F + 2`$ (for $`F \le 6`$ super-blocks) or $`F + 4`$ repairs remain in the active bank's interval, with window-dependent clamps, and its folds are spread over the remaining repairs.
- **`W3-F`.** An AVX-512+GFNI $`\mathbb{F}_{2^{16}}`$ matrix-product tile of 4 rows × 128 bytes serves the four-anchor banks used above $`W = 1024`$.

**Measured: v1 streaming encode, one thread, `S = 1,408 B`** (throughput in GB/s and 99th-percentile repair emission time). The percentage is the repair rate; 10% repair runs with 5% uniform loss and 25% repair with 15%.

| Operating point | Encode | Repair emission p99 |
|---|---:|---:|
| `W = 256`, 25% repair | 4.11 → 5.90 | 13.96 → 1.84 µs |
| `W = 1,024`, 10% repair | 3.76 → 6.17 | 15.23 → 6.28 µs |
| `W = 1,024`, 25% repair | 2.30 → 3.81 | 14.03 → 3.89 µs |
| `W = 4,096`, 25% repair | 1.62 → 2.48 | 16.74 → 6.74 µs |
| `W = 16,384`, 25% repair | 0.54 → 0.94 | 30.00 → 15.55 µs |

At `W = 1,024` with 25% repair (15% loss), encode improved by 1.56× to 1.81× on all six measured instruction sets.

### 6.4 Cache Policy and Decoder Reciprocals (Track W-4)

**`NoDfs` epoch-0 role sharing ("1C+").** Epoch 0 needs no additive rebase, so under `FountainCachePolicy::NoDfs` the `epoch_dual_` buffer is idle while emission stays in epoch 0. For $`512 \le T \le 32{,}768`$ the encoder lends it to the persistent DFS traversal. The two roles never overlap: borrowing invalidates the epoch cache, and the first call that needs an epoch of 1 or more invalidates the traversal and rebuilds the epoch cache from the canonical planes. `NoDfs` thus gets sequential DFS emission in epoch 0 with no extra memory and an unchanged encoder object size. The policy figures below (hooks-off probe) were measured at a coordinate near $`10^9`$ (Tier 3), where the borrow does not apply; they show the memory ordering the policies keep.

| Block | `Full` | `NoDfs` | `Minimal` |
|---|---:|---:|---:|
| `K = 4,096`, `S = 1,408 B` | 17.03 MiB, 67.65 GB/s | 11.53 MiB, 18.48 GB/s | 6.00 MiB, 2.05 GB/s |
| `K = 16,384`, `S = 64 KiB` | 3,081 MiB, 9.99 GB/s | 2,055 MiB, 10.79 GB/s | 1,028 MiB, 0.264 GB/s |

Throughput is sequential 256-repair batches on one thread. The workspace column is persistent workspace; emission scratch is separate.

**Exact transform-cache slots (`A1_fast_GO`, retired Wave C-2.5 history).** In Wave C-2.5, the v1 streaming decoder cached the transformed $`\tilde{d}`$ of whole $`g_{\max}`$-row chunks and sized the cache to the window, $`\lfloor W / g_{\max} \rfloor + 2`$ slots (6 at $`W = 1024`$, 18 at $`W = 4096`$, against 4 and 16 before). That cache sizing was subsequently superseded in Wave D `4B.4` (§7.1) by the zero-slot global rolling survivor polynomial $`Q_\gamma(X)`$ for `W >= 1,024` with `plane_stride <= 8,192 B` (`chunk_cache_slots = 0`, as do tiny-direct configs with `W <= 128` and `stream_plane_bytes <= 64`; remaining smaller-window / jumbo configs use `8`, `12`, or `clamp(W / g_max + 12, 16, 80)` slots). Indexing modulo a non-power-of-two slot count $`d`$ used $`r = \lfloor (2^{64} - 1)/d \rfloor`$ to compute $`q = \lfloor i r / 2^{64} \rfloor`$ with one 64 × 64 → 128-bit multiply and then $`i - qd`$, corrected by at most one subtraction of $`d`$.

*Proof that one correction suffices.* Write $`2^{64} - 1 = rd + e`$ with $`0 \le e \lt d`$. Then $`i r / 2^{64} = i/d - i(1 + e)/(d\, 2^{64})`$, and for $`i \lt 2^{64}`$ the subtracted term lies in $`[0, 1)`$. So $`q \in \{\lfloor i/d \rfloor - 1, \lfloor i/d \rfloor\}`$ and $`0 \le i - qd \lt 2d`$ for every 64-bit index. ■

### 6.5 Tiny Windows, Frames and the C ABI (Track W-5)

**E1 direct Cauchy.** For $`W \le 128`$ and $`S \le 128`$, the encoder skips the chunk and coset-bank machinery and evaluates $`P_r = \bigoplus_c D_c / (x_r \oplus y_c)`$ ([Ch 7 §5.1](math/07-mode2-causal-streaming.md#51-the-causal-cauchy-parity-model)) directly, four repairs at a time: one batched inversion of the $`4 \times n`$ matrix of $`x_r \oplus y_c`$ and one $`4 \times n`$ matrix product, with source coordinates cached on arrival. A single remaining row uses a register-resident one-row kernel on AVX-512+GFNI and AVX2+GFNI ($`\mathbb{F}_{2^{16}}`$ only, rows of 32 or 64 bytes). At `W = 64` and `W = 128` with `S = 64 B` (25% repair, 15% uniform loss, one thread), repair emission measured 0.12 / 0.18 µs and 0.18 / 0.24 µs (p50 / p99).

**F1 and F2 frames.** Two additive v1 streaming framings shorten per-packet headers further:

- **`StreamShortFrame` (F1)** is stateless. Sources take 2–9 bytes with new 1-byte-prefix forms for sequence numbers below $`2^{24}`$. Anchored GF16 repairs with windows of at most 256 packets and `win_start` below $`2^{32}`$ take 6–8 bytes; other repairs fall back to M2-Var.
- **`StreamRelativeFrame` (F2)** carries 15-bit relative sequence numbers: 2-byte sources and 5-, 6- or 7-byte canonical anchored repairs, decoded against an interval `[min_seq, max_seq]` of span below 32,768. Because $`2^{15}`$ equals the source-coordinate domain, a longer unauthenticated outage would alias both the sequence number and the coordinate, so F2 is only for transports that authenticate that interval.

Both are exposed through 12 additive C ABI v1 functions, bringing the Wave C-2.5 total to 166 exported `serval_*` functions (expanded to 168 in Wave C-4.5 and 200 in Wave D, §7).

---

## 7. Wave D: Shipped Algorithms and Honest No-Go Verdicts

Wave D landed nine verified v1-wire-compatible upgrades across Mode 1 (subsequently archived outside this pure-streaming repository), Serval v1 streaming, the additive C99 ABI, and automated ELF/CI governance (`tests/audit_isa.py`, `.github/workflows/ci.yml`), while rejecting two candidates (`6.1` on its `#987` pinned 1T A/B regression gate and `F1-C` on algebraic/workspace grounds). Pure-theory derivations for the active v1 streaming tracks live in [Ch 7 §5.5.1](math/07-mode2-causal-streaming.md#551-quotiented-log-domain-burst-weights-three-route-burst-solving-and-global-rolling-survivor-polynomials), and exact live `file:line` mappings live in [code_math.md §8](../code_math.md#8-large-burst-v1-streaming-upgrades-101-export-c99-abi--governance).

> [!NOTE]
> **Measurement provenance:** The ratios in §7.1 come from each track's single-CCD pinned `#987` A/B admission gate on Zen 5 (`AVX-512+GFNI`, GCC 13.3 Release, Hooks-OFF, bit-exact verified). The locked Phase-IV post-freeze idle-host release sweep (`results/wave_d_r2_highlights.json`, `results/serval_*.csv`, and [BENCHMARKS.md](../BENCHMARKS.md)) has since completed and supersedes those track gates for release reporting (§7.3).

### 7.1 Shipped Wave-D Upgrades

| Track / ID | Mechanism | Pinned `#987` A/B Verification Result | Wire / ABI Contract |
| :--- | :--- | :--- | :--- |
| **`D-1` / `F3-Alt`** | Opt-in double-buffered piecewise-linear incremental Tier-3 epoch rebase (`incremental_epoch_rebase`, default `false`) | 8-epoch 1T `batch = 256`: peak epoch cliff cut **30.6×–96.0×** at `S = 1,408 B` (`K = 16K..256K`, `max <= 2.34× p50`) and **34.5×–131.4×** at `S = 64 KiB` (`105%–111%` sustained GB/s at `64K–256K`) | v1 wire-exact; `+0 B` workspace when off or `Minimal`; C99 `_ex` additive |
| **`D-1` / `F2-A`** | Bivariate rational Hermite jet index (`FountainRandomRepairIndex`: `Balanced`, `Fast`, `Compact`) with subfield compression, `P_b(u)` pole chart, zero-mul Hasse DP, and hybrid residual split | Cold-L3 random Tier-3 IDs (`S = 1,408 B`): `K = 16,384` **4.14×** (`Balanced`) / **5.56×** (`Fast`); `K = 65,536` **34.55×** (`Balanced`) / **50.76×** (`Fast`) / **4.18×** (`Compact`, `60.1%` of `Balanced` RAM); strict `Compact < Balanced < Fast` RAM monotonicity across `log_t = 9..16` | v1 wire-exact; borrowed-encoder lifetime contract; 11 additive C99 symbols |
| **`D-2` / `F1-A2`** | Radix-4 spectral supernodes returning length-`Q` `V_{log_q}` child spectra directly to parent | Pow2 99% scattered (`K = 1K..16K`, `S = 1,408 B`, 1T & 8T): **+5.3% to +10.4%** end-to-end; **+3.4% to +4.3%** at `K = 60,000` | v1 wire-exact drop-in; `+0 B` workspace |
| **`D-2` / `F1-A1`** | Ragged dyadic top partition for non-pow2 `K in (T/2, 7T/8]` (`m in {3, 4}` blocks of size `<= T/4`, top-level Radix-4 adjoint split) | 99% scattered (`K = 32,769 / 49,153 / 50,000`, `S = 1,408 B`): **+41.6% to +46.7%** (1T) and **+35.3% to +44.0%** (8T); jumbo `K = 50,000, S = 64 KiB` 8T **+39.3%**; 0 regressions at 50% dense | v1 wire-exact drop-in; `+0 B` disjoint workspace |
| **`D-2` / `7.4a`** | Opt-in exact `(K+1)` barycentric syndrome verification (`verify_extra_packet const`, canonical physical-`K` arrival-order invariance) | Deterministic `0` false negatives across exhaustive single-bit flip sweeps (`d_min = 2`, all 3 tiers); `13.9%–30.6%` incremental 1T latency (`0.02 ms` at `e_0 = 0`, `0.14 ms` at `K = 4,096` 50%) | v1 wire-exact; 2 additive C99 symbols |
| **`D-2` / `7.5a`** | Immutable `S`-independent `FountainDecodePlan` + zero-heap logical-pool Monotonic-`M` admission scanner (`<= 15 KiB` stack) with `<= 32`-step binary search for the `e_0`-th physical repair | Lockstep 8-stripe recovery: **−45% to −83%** per-stripe RAM and **1.04×–1.79×** throughput (`4.763 GB/s` 8T `K = 1,024` 99% scattered; `111.74 GB/s` 8T direct `e_0 = 8`) | v1 wire-exact; 15 additive C99 symbols |
| **`D-3` / `4B.2`** | $`s_4`$-quotiented 4,096-point log-domain FWHT burst weights (`GF16`, `E > 1,024`) + 2-pass 65,536-pt fallback | `E = 2,048..16,384`: **2.5×–19.6×** faster weight setup (aligned, shifted `+7`, and scattered); `E <= 1,024` and `GF32` untouched | v1 wire-exact drop-in; `+0 B` workspace |
| **`D-3` / `4B.1`** | 3-route Stage-3b burst solver: adaptive $`V_b`$ (`b in [4, 14]` GF16, `[4, 13]` GF32) + pure-XOR shared-coset derivative $`F'_u(y)`$, $`s_4`$-quotient `SparsePayloadTree`, and `GF16` factored $`V_8(\mathbb{F}_{2^{16}}) \times V_7(\mathbb{F}_{2^8})`$ transform | `E = 2,048 / 4,096 / 16,384` (`S = 1,408 B`): **2.0× / 3.16× / 9.2×–10.8×** (`GF16`) and **2.82× / 4.0×–4.3× / 7.2×–8.0×** (`GF32`); `0%` regression at `E <= 256` | v1 wire-exact drop-in; `+0 B` scratch |
| **`D-3` / `4B.4`** | Global rolling 16-row survivor polynomial $`Q_\gamma(X)`$ (`W >= 1,024`, `plane_stride <= 8,192 B`, `chunk_cache_slots = 0`) | `W = 1,024..16,384` (`5% / 10%` loss, `verify_wire_consistency = false`): **+11.8% to +29.0%** (1T) and **+13.7% to +87.0%** (8T), while saving **75–272 KiB** net workspace RAM | v1 wire-exact drop-in; `EvictionTx`-safe |

### 7.2 Honest Wave-D No-Go Verdicts (Zero Dead Code Landed)

- **`D-1` / `6.1` (SMT L2-Slab Halving, `384 B -> 192 B` — `#987` A/B Regression Gate):** Halving `w_slab` improved 8T/16T throughput by `+12.5%` to `+30.3%`, but regressed single-thread `K = 1,024, S = 1,408 B` by `−2.0%` to `−4.5%`, violating the strict `0%` 1T regression gate. Kept dynamic `kEmitL2Target = 768 KiB` slab sizing unchanged (whose operating point on that workload is `w_slab = 384 B`).
- **`D-2` / `F1-C` (Decoder-Only Exact-`K` Reversible Truncated LCH — Algebraic & Workspace Rejection):** An isolated prototype verified bit-exact across `K = 9..50,000`, but truncated forward transforms are algebraically inapplicable to Swap-Ratio `RegimeB_Dense`, redundant with `F1-A1` in `RegimeC_Sparse`, and unable to reduce the disjoint workspace high-water mark. Rejected on algebraic/workspace grounds with zero dead code.

### 7.3 Locked Phase-IV Idle-Host Verification & `R2-2A-Enc-Surgical`

The sequential idle-host Phase-IV release sweep (GCC 13.3 `-O3 -DNDEBUG`, Hooks-OFF, `AVX-512+GFNI`, `results/wave_d_r2_highlights.json`, `87/87` verified rows) confirmed all shipped Wave-D tracks and the post-Wave-D **`R2-2A-Enc-Surgical`** v1 streaming encoder pacing/hot-path upgrade (`+0 B` workspace, v1 wire-exact):

| Feature | Locked Phase-IV Idle-Host Measurement (`results/wave_d_r2_highlights.json`) |
| :--- | :--- |
| **`F3-Alt`** | 8 epochs, `batch = 256`: max epoch cliff cut **33.1×–108.7×** at `S = 1,408 B` (`167.4 / 273.9 / 459.3 µs` max at `K = 16K / 64K / 256K`) and **37.9×–165.7×** at `S = 64 KiB` (`11.6 / 29.5 / 28.5 ms` max; `256K` sustained `0.80 -> 0.88 GB/s`) |
| **`F2-A`** | `S = 1,408 B`, `K = 4K / 16K / 64K`: `Fast` cold `49.0 / 112.2 / 259.5 µs` (**5.21× / 15.48× / 46.83×** cold; **49.83×** warm at `64K`, 8T init break-even `14.3 / 7.1 / 3.2` queries); `Balanced` **4.08× / 11.82× / 33.30×** cold (`43.7 / 131.6 / 440.7 MiB`); `Compact` **1.79× / 2.66× / 4.01×** cold (`32.6 / 88.3 / 265.0 MiB`) |
| **`F1-A1/A2`** | `S = 1,408 B`, 99% scattered (`1T / 8T`): `K = 1,024` `1.36 / 3.53 GB/s`, `K = 4,096` `0.92 / 2.85 GB/s`, `K = 32,769` `0.44 / 0.98 GB/s`, `K = 49,152` `0.46 / 1.03 GB/s`, `K = 50,000` `0.42 / 0.99 GB/s` |
| **`7.4a`** | `S = 1,408 B`, 50% loss (`K = 64 / 1,024 / 4,096`): `verify_extra_packet` p50 `5.5 / 49.4 / 131.7 µs` (`36.2% / 17.9% / 14.0%` of decode), `100%` 1-bit flip rejection |
| **`7.5a`** | `S = 1,408 B`, 50% loss (`K = 256 / 1,024 / 4,096`): per-stripe scratch `0.24× / 0.20× / 0.17×` (**4.1×–5.8×** reduction vs stateless workspace), 8T lockstep `22.25 / 31.82 / 8.34 GB/s` (`1.01×–1.06×`) |
| **`4B.1/4B.2/4B.4`** | `S = 1,408 B`, default `verify_wire_consistency = false`: `W = 1,024, E = 32` `63.5 µs` (`16.33 GB/s` stream); `W = 4,096, E = 2,048` `4.46 ms`; `W = 16,384, E = 16,384` `89.58 ms` bit-exact |
| **`R2-2A-Enc-Surgical`** | `S = 1,408 B`, 1T (`10% / 25%` repair): `W = 128` `add_src = 38.96 / 38.75 GB/s`, `emit p50/p99 = 1.33/1.39` & `0.89/1.07 µs`; `W = 1,024` `add_src = 33.91 / 34.93 GB/s`, `emit p50/p99 = 1.93/3.62` & `0.99/3.04 µs`; `W = 4,096` `emit p50/p99 = 3.18/11.69` & `1.93/9.35 µs`; `S = 64 B` (`W = 64 / 128`, `10%–25%` repair): `0.10/0.11` & `0.15/0.16–0.17 µs` |

---

## 8. Tier-B `v2` Research Frontier and Hard Impossibility Bounds

The Round-1 and Round-2 first-principles research reports also explored **non-v1-wire (`v2` / opt-in profile)** coding-theory designs and established sharp negative and impossibility theorems. None of the `v2` profiles below are shipped in Serval v1 (zero v1 wire or ABI changes); they are recorded here to guide future `v2` work honestly and prevent re-exploring falsified avenues.

### 8.1 Promising Tier-B `v2` Profile Candidates (Deferred Past v1)

| ID | Candidate `v2` Profile | Verified Algebraic Properties & Honest Tradeoffs |
| :--- | :--- | :--- |
| **`4A.6`** | **Certified Sidon-Slot & Gray-Cycle Micro-Coset Anchors (+ optional $`\mathbb{F}_{2^{64}}`$ lift)** | Five-consecutive-slot Sidon spacing paired with an invertible binary Gray-transition basis certifies **86 / 86** transition patterns against the 8-hole $`V_2`$-coset syzygy; an optional degree-4 extension lift $`\mathbb{F}_{2^{64}} / \mathbb{F}_{2^{16}}`$ (8-byte field lanes, ~27 GF8 muls per general product) proves every matched staggered interval system of order $`\le 3`$ is nonsingular (1,200/1,200 checks), though general staggered singularities of order $`\ge 4`$ can still occur. |
| **`4B.6` / `R2-2B`** | **Rank-Lifted Rolling Fourier Streaming (`GF32` / `GF64` / `GF128`)** | Maintains residue-class Fourier rolling moments plus an independent low-rank extension correction. A `GF32` rank-1 lift eliminates the tested two-hole mod-51 aliases through `W = 1,024`; a `GF64` rank-2 lift extends through `W = 16,384`, preserving full contiguous-burst Vandermonde determinants across all 134,209,536 determinant pairs (6,400 pair tests + 120 burst checks). A `GF128` degree-8 lift additionally protects common-covered 3-hole patterns (a 4-hole rank-3 witness remains). Requires a new wire schedule, explicit wrap semantics, and scattered-rank fallback. |
| **`6.5`** | **One-Ring Relaxed-Verifiability Streaming Storage** | Proves algebraically that one retained-history payload ring suffices: independent equation RHS payloads are stored inside erased source slots and surviving bases are preserved across expiry via Steinitz basis exchange (4,398 unit-vector recoveries verified). Deferred because preserving v1's transactional batch rollback, duplicate/inconsistent rejection, and callback semantics requires reversible journals or an explicitly relaxed `v2` admission contract. |
| **`7.3`** | **Reclaimed Shortened ("Ghost") Mode 1 Coordinates** | Evaluates the shortened quotient $`Q(g) = P'(g) / D'_G(g)`$ at the $`T - K`$ unused shortened coordinates $`g \in [K, T)`$ with nonzero GRS multipliers (15,536 reclaimed repairs at `K = 50,000`, 32,767 at `K = 32,769`), reaching the exact $`2^{32} - K`$ horizon while preserving every legacy v1 repair byte verbatim. Requires versioned `v2` packet-ID admission. |
| **`7.4b`** | **RLNC Homomorphic Packet Authentication** | Binds coding coordinates and payloads with 4 independent secret linear tags over $`\mathbb{F}_{2^{32}}`$ (16 bytes overhead, `1.136%` at `1,408 B`), yielding $`2^{-128}`$ single out-of-span forgery probability under the ideal independent-key model ([Agrawal &amp; Boneh, ACNS 2009](https://doi.org/10.1007/978-3-642-01957-9_18)). Requires independent cryptographic review, key separation, and context/replay binding; the algebraic `(K+1)` syndrome of `7.4a` provides error detection only, not Byzantine authentication. |
| **`R2-1B`** | **Entropy-Matched Sparse LT + 40-Dimensional Toeplitz `GF32` Rank-Lift Fountain** | Combines an entropy-majorizing even-degree LT matrix $`A`$ with a `GF32` Toeplitz rank lift $`A + U C V`$ over a $`2^{32} - K`$ repair horizon, achieving a verified **fixed-subset** conditional singularity bound of $`9.12 \times 10^{-8}`$ at `K = 50,000` and $`1.20 \times 10^{-7}`$ at `K = 65,536`. **Honest caveats:** the probability proof assumes a fixed, independently chosen received subset (not universal MDS or adversarial subsets); observed inactivation cores remained large (**1,916 columns** at `50K`, **2,407 columns** at `65,536`, costing `1.83M`–`2.89M` core XORs), so neither $`O(K)`$ decoding nor Wirehair-beating throughput is established. Remains experimental. |

### 8.2 Key Round-1 and Round-2 Negative & Impossibility Results

In addition to the fundamental algebraic bounds and performance barriers summarized in [Ch 8 §6.3](math/08-calibration-references-and-map.md#63-fundamental-algebraic-limits) (full-weight systematic support, sharp deterministic $`h`$-packet overhead $`K(1 - h/R)`$, Gray-code $`3^m`$ translation non-sparsity, Kloosterman 3-hole staggered permutation limit, short-payload $`n \le 2^{8S} + K - 1`$ bound, online $`\Omega(E S)`$ write floor, and $`K`$-packet integrity impossibility), Round 2 falsified four concrete implementation ideas that should not be retried blindly:

1. **Radix-8 and Radix-16 Spectral Supernodes on Unstructured Scattered Loss (`R2-1A`):** At `K = 50,000`, replacing Radix-4 with Radix-8 or Radix-16 increases butterfly pairs (`5.512M -> 6.503M -> 8.486M`) and total byte products per lane (`38.25M -> 47.16M -> 64.60M`, **+23.3% / +68.9%**).
2. **Large Direct-Lagrange Leaves in Regime C (`R2-1A`):** At `K = 50,000`, growing leaf stopping size from `4` (`191.34` byte products/payload byte) to `16 / 32 / 64 / 128 / 256 / 512` monotonically worsens arithmetic (`206.14 / 234.71 / 298.40 / 433.37 / 711.84 / 1,277.70`) as quadratic leaf work swamps saved transform levels.
3. **Generic Cluster/Fiber Collapse on Uniform 99% Scattered Traces (`R2-1A`):** Auditing the seeded 50K 99%-loss trace (`49,498` missing systematic indices) shows `240` aligned pairs across all `50,000` received coordinates (`3` systematic, `237` among the `49,498` received repair coordinates) and **zero** complete aligned 4-point fibers—quotient compression only helps when real reception bursts align to subspace cosets.
4. **Naive Coprime Fourier Summation (`R2-2B`) & Unbounded DRAM Projections (`R2-4`):** Coprime 15/17-channel summation admits an explicit rank-1 two-hole witness at `(1, 256)` (and the rank-1 lift admits a three-hole rank-2 witness at `(0, 51, 102)`), proving coprimality alone gives no determinant guarantee. On the hardware side, the 9980X benchmark host's 4-channel DDR5-6400 memory bus has a hard **204.8 GB/s** theoretical DRAM ceiling—so `>= 150 GB/s` 64-core streaming targets critically depend on L3 ring residency rather than DRAM streaming.
