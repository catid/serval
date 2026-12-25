# How Serval 3.0.0 Works — An Intuitive Visual & Numerical Walkthrough

This guide builds the **complete mental model** of Serval 3.0.0 from first principles before introducing any SIMD or cache optimizations. Every matrix, byte offset, and hexadecimal value below matches the shipped C99/C++20 implementation (`include/serval/serval.h`, `src/internal/v2_stream/`) and is verified automatically by [`scripts/verify_doc_examples.py`](scripts/verify_doc_examples.py):

```bash
python3 -B scripts/verify_doc_examples.py
```

For compact equation reference and the 11-row formal recovery-guarantee matrix, see **[math.md](math.md)**. For exact ABI struct byte offsets and SIMD jump tables, see **[code_math.md](code_math.md)**.

## Contents
1. [The Problem & Three-Engine Overview](#1-the-problem--three-engine-overview)
2. [General Mode from First Principles (`SERVAL_MODE_GENERAL`)](#2-general-mode-from-first-principles-serval_mode_general)
3. [General Incremental Decoder (`M2-DEC`)](#3-general-incremental-decoder-m2-dec)
4. [Tiny Mode (`T32`, 67-Byte Self-Describing Frames)](#4-tiny-mode-t32-67-byte-self-describing-frames)
5. [Priority Mode (`UEP` & `PriorityWidth128`)](#5-priority-mode-uep--prioritywidth128)
6. [Shared Finite-Field Tower & `[p0, p2, p1, p3]` Planar Layout](#6-shared-finite-field-tower--p0-p2-p1-p3-planar-layout)
7. [Per-Operation Complexity, Crossovers & Library Selection Guide](#7-per-operation-complexity-crossovers--library-selection-guide)

---

## 1. The Problem & Three-Engine Overview

### 1.1 Why Live Streams Cannot Wait for Blocks — or Rescan the Window

Suppose your application sends `1,408`-byte packets at `60..1,000` packets/s over UDP or QUIC:
- **Block erasure codes** wait until `K` source packets accumulate before emitting parity. At `K = 128`, packet `0` sits behind `127` future packets of queuing delay before parity can protect it.
- **Causal sliding-window codes** transmit every source packet `D[0], D[1], D[2], ...` immediately (`0` buffering delay) and weave inline repair packets that combine the most recent `W` packets `I_r = [max(0, E_r - W), E_r)`.
- **The rescan bottleneck:** If `W = 1,024` and packets are `1,408 B`, the active window occupies `1.44 MiB` (`22.5 MiB` at `W = 16,384`). A naive sliding-window encoder that multiplies and XORs all `W` packets from scratch on every repair blows L1/L2 cache and spends microseconds per repair.

Serval solves this by maintaining **compact linear summaries** incrementally as the window slides, while keeping **exact-MDS Cauchy overflow** ready whenever a burst freezes the window — and routing automatically across three specialized engines behind one unified API:

![Serval 3.0.0 End-to-End Architecture & Mode Routing](docs/diagrams/serval_architecture_end_to_end.svg)

### 1.2 Coordinate & Index Dictionary

Keeping six distinct integers straight makes every file in `src/internal/` transparent:

| Quantity | Type & Range | Exact Meaning in Shipped Serval 3.0.0 |
| :--- | :--- | :--- |
| **Source sequence `s`** | `uint64_t` (`0, 1, 2, ...`) | Monotonic 0-based packet counter assigned by `add_source`. Never wraps during a session. |
| **Exclusive endpoint `E_r`** | `uint64_t` (`newest_seq + 1`) | Repair frame `r` covers `I_r = [max(0, E_r - w_r), E_r)` (`w_r = min(E_r, W)` unless narrowed by `request.span`). Sent modulo `2³²` (General `8 B`), `2¹⁶` (Priority `20 B`), or `2⁸` (Tiny `2 B`) and unwrapped against the receiver's 64-bit frontier. |
| **Physical ring slot** | `uint32_t` | `s % W` in `R4Encoder` and `s % R` (`R = W + J + 128`) in `M2Decoder` (extra `ring_alloc_slots - R` slots hold overflow pivot RHS payloads); `s % P_phys` (`64` or `128`) in `T32Encoder` and `s % (W + J)` in `T32Decoder`; `s & (next_pow2(W) - 1)` in `UepEncoder` and `s & (next_pow2(W + J + 64) - 1)` in `UepDecoder`. |
| **Rolling ordinal `r` vs. Cauchy cursor `k`** | `31`-bit (`0 .. 2³¹ - 1`) | In General mode, `bit 63 == 0` carries rolling ordinal `r` (`rolling_next++`); `bit 63 == 1` carries persistent Cauchy cursor `k` (`cauchy_cursor`, which persists modulo `2³¹` across advancing endpoints!). |
| **General odd-moment coordinate `y(s)`** | `GF(2⁸)×` or `GF(2¹⁶)×` | Fixed to global sequence `s` (`0` moving-origin shifts!): `y_8(s) = (s % 255) + 1` (`1..255`) on Tier 0 (`W = 64..255`); `y_16(s) = (s % 65535) + 1` (`1..65535`) on Tiers 1–2 (`W = 256..16,384`). |
| **General Cauchy labels `(x_k, y_s)`** | `GF(2³²)` | `x_k = 0x80000000 \| (k & 0x7FFFFFFF)` (`MSB = 1`) and `y_s = s & 0x7FFFFFFF` (`MSB = 0`). Disjoint hyperplanes guarantee `x_k ⊕ y_s != 0`. |
| **Tiny `T32` labels `(x_r, y_s)`** | `7`-bit `W_128 = {0..127}` | `x_r = r & 0x7F` and `y_s = s % P_phys` (`P_phys = 64` for `W <= 64`, `128` for `65 <= W <= 128`), shifted by `T = 0x80000000` in `GF(2³²)` (`0x80` in `GF(2⁸)` for byte `[66]`). |
| **Priority `PriorityWidth128` coordinate** | `7`-bit `H = {0..127}` | `y_s = s & 0x7F` inside the 7-bit additive subgroup `H ⊂ GF(2⁸)` (`0x11D`), paired with coset poles `{192..255, 128, 129}` strictly outside `H`. |

---

## 2. General Mode from First Principles (`SERVAL_MODE_GENERAL`)

`SERVAL_MODE_GENERAL` accepts **every integer window `1 <= W <= 16,384`** (not just powers of two!) and payloads `0..65,536 B`:
- **Narrow windows (`1 <= W <= 63`):** Maintaining multi-slot rolling summaries costs more than scanning a few dozen buffered packets directly. Serval sets `has_rolling = false`, performs **`0` finite-field multiplies on `add_source`**, and emits 100% pure top-bit `GF(2³²)` Cauchy frames (`bit 63 = 1`).
- **Standard & wide windows (`64 <= W <= 16,384`):** Serval maintains incremental rolling summaries updated once per packet via `SlideExact`, paired with automatic `GF(2³²)` Cauchy overflow:

![General Mode Naive Rescan vs Incrementally Maintained Summaries](docs/diagrams/sliding_window_summaries.svg)

### 2.1 Step 1: Rolling XOR -> Polynomial Moments -> Moving Origin vs. Fixed Global Odd Powers

In characteristic-2 finite fields (`GF(2⁸)`, `GF(2¹⁶)`, `GF(2³²)`), addition and subtraction are both **bitwise XOR (`⊕`)**.

1. **One rolling XOR recovers 1 drop:** Maintain `S_xor = D[s-W+1] ⊕ ... ⊕ D[s]`. When `D[s+1]` arrives, evict `D[s+1-W]` and insert `D[s+1]` in two XORs: `S_xor ^= D[s+1-W] ⊕ D[s+1]`. If one packet drops, XORing the survivors against `S_xor` recovers it. If **two** packets drop, two rolling XORs at the same endpoint give the **same** equation (`A ⊕ B`) — rank `1 < 2`.
2. **Polynomial moments separate multiple drops:** Assign each packet a distinct nonzero field coordinate `x_s` and maintain weighted sums `M_m = ⊕_{s in I} (x_s)^m · D[s]`.
   - *Worked 4-packet byte trace (`GF(2⁸)` modulo `0x11D`):* Take 1-byte packets `D = [0x11, 0x22, 0x33, 0x44]` at coordinates `X = [0x01, 0x02, 0x03, 0x04]`. Their consecutive moments `(M_0, M_1, M_2, M_3)` equal **`[0x44, 0x0d, 0x52, 0xd0]`**.
   - *Why moving-origin coordinates can be translated in `0` or `4` multiplies:* Suppose coordinates were measured relative to a moving window origin (`x_new = x_old ⊕ Δ`). Because `(a ⊕ b)² = a² ⊕ b²` in characteristic 2, binomial expansion gives:
     - Unit shift `Δ = 1`: `M'_0 = M_0`, `M'_1 = M_1 ⊕ M_0`, `M'_2 = M_2 ⊕ M_0`, `M'_3 = M_3 ⊕ M_2 ⊕ M_1 ⊕ M_0` (**`0` field multiplies**, pure XORs -> **`[0x44, 0x49, 0x16, 0xcb]`**!).
     - Arbitrary jump `Δ`: `M'_1 = M_1 ⊕ Δ·M_0`, `M'_2 = M_2 ⊕ Δ²·M_0`, `M'_3 = M_3 ⊕ Δ·(M_2 ⊕ M'_2) ⊕ Δ³·M_0` (**`4` field multiplies**; for `Δ = 0x05`, **`[0x44, 0x44, 0x22, 0xa7]`**, matching direct evaluation bit-for-bit!).
3. **Why Serval 3.0.0 eliminates moving-origin shifts completely:** Instead of shifting a moving origin and accumulating round-trip translation work on encoder and decoder caches, Serval 3.0.0 anchors `y(s)` to **fixed global sequence coordinates** (`y_8(s) = (s % 255) + 1` for `W <= 255`; `y_16(s) = (s % 65535) + 1` for `W >= 256`) and stores **four odd-power moments**:

```text
O_0 = Sum_{s in I} y(s)^1 * D[s]
O_1 = Sum_{s in I} y(s)^3 * D[s]
O_2 = Sum_{s in I} y(s)^5 * D[s]
O_3 = Sum_{s in I} y(s)^7 * D[s]
```

   - On `D = [0x11, 0x22, 0x33, 0x44]` (`s = 0..3`, `y = 0x01..0x04`), `(O_0, O_1, O_2, O_3) = [0x0d, 0xd0, 0xc8, 0xf8]`. Sliding to `[1, 5)` by evicting `s = 0` (`D[0] = 0x11, y = 0x01`) and inserting `s = 4` (`D[4] = 0x55, y = 0x05`) updates each `O_j` in one `SlideExact` pass to **`[0x00, 0x00, 0x94, 0x00]`** with **`0` Horner origin shifts**!
   - **Why Tier 0 (`W = 64..255`) uses a Galois non-cube `wm16`:** On Tier 0, all `y_8(s)` powers live in `GF(2⁸)` (`1` byte-mul/B per moment on `add_source` instead of `1.5` for `GF(2¹⁶)`). At emit time, SipHash-2-4 picks `β ∈ GF(2⁸)×`, `γ ∈ GF(2⁸)`, and a **non-cube** `δ ∈ GF(2⁸)× \ (GF(2⁸)×)³` (`g_8^(3q + 1)` or `g_8^(3q + 2)`, since `3` divides `255`), setting the `u`-plane of `(a_0, a_1, a_2, a_3)` to `β · (γ³ ⊕ δ, γ², γ, 1)`. Then the `u`-component of the odd-moment combination equals `β · y · ((y² ⊕ γ)³ ⊕ δ)`, which **never vanishes** for any `y ∈ GF(2⁸)×` (`0 / 255` roots — `100%` deterministic single-loss recovery!).

### 2.2 Step 2: Residue Bins & Folding — From Toy Period-5 to 3-Bank Coprime Pure-XOR CRT

Four odd moments alone only span dimension `4`. How do we separate larger burst losses without paying `O(W)` multiplies per repair? **Fold the window into pure-XOR residue bins!**

1. **Toy period-5 folded bins (`W = 10, L = 5`):** Keep `5` pure-XOR buckets `B[u] = ⊕_{s in I, s mod 5 == u} D[s]`. With `10` packets `D[s] = 0x10 ^ (3*s + 1)` (`s = 0..9`), each bucket folds `2` packets (`B = [0x75, 0x57, 0xb5, 0xdb, 0xfd]`). Combining `3` tapped buckets with weights `(0x03, 0x05, 0x09)` at bins `(0, 2, 4)` yields **`0x82`** in `3` bucket reads — bit-identical to scanning all `10` packets directly (`0x82`)! Sliding to `[1, 11)` XORs `D[0] ⊕ D[10]` into `B[0]` (`0` multiplies!) and emits **`0x61`**.
2. **Shipped 3-Bank Centered Coprime Pure-XOR CRT (`V3CrtTier`):** A single period-`L` bank gives identical coefficients to two packets `L` apart (`s` and `s + L`). Serval 3.0.0 runs **three pairwise-coprime pure-XOR banks `(m_0, m_1, m_2) = (2k - 1, 2k, 2k + 1)`** simultaneously (`gcd = 1`, so `(s mod m_0, s mod m_1, s mod m_2)` never repeats across `M(k) = m_0 · m_1 · m_2` packets!):

| Tier & Window Range | Moduli `(m_0, m_1, m_2)` | CRT Period `M(k)` | Stored CRT Slots | Taps / Bank (`3 * taps` CRT Reads) | Strides `(s_0, s_1, s_2)` & Step | Moment Field & Total Emit Reads |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Narrow** (`1 <= W <= 63`) | *None (`has_rolling = false`)* | — | `0` | `0` (direct `GF(2³²)` Cauchy) | — | Direct `W`-slot Cauchy (`0` `add_source` muls) |
| **Tier 0a** (`64 <= W <= 128`, `k = 4`) | `(7, 8, 9)` | `504` | `24` | `2` (`6` CRT reads) | `(2, 3, 5)`, `step = 5` | `GF(2⁸)` `y_8(s)` · **`10` summary reads** |
| **Tier 0b** (`129 <= W <= 255`, `k = 8`) | `(15, 16, 17)` | `4,080` | `48` | `2` (`6` CRT reads) | `(2, 3, 5)`, `step = 7` | `GF(2⁸)` `y_8(s)` · **`10` summary reads** |
| **Tier 1** (`256 <= W <= 2,048`, `k = 32`) | `(63, 64, 65)` | `262,080` | `192` | `6` (`18` sorted CRT reads) | `(11, 13, 17)`, `step = 17` | `GF(2¹⁶)` `y_16(s)` · **`22` summary reads** |
| **Tier 2** (`2,049 <= W <= 16,384`, `k = 64`) | `(127, 128, 129)` | `2,097,024` | `384` | `8` (`24` sorted CRT reads) | `(11, 13, 17)`, `step = 17` | `GF(2¹⁶)` `y_16(s)` · **`28` summary reads** |

   *(Why does Tier 0b end at `W = 255` instead of `256`? Because `|GF(2⁸)×| = 255`, so `y_8(s) = (s % 255) + 1` is injective across every active window up to `W = 255`, and would collide at `s` and `s + 255` if `W` were `256`!)*
   - *Worked Tier 0a (`W = 64`, `(7, 8, 9)`) trace:* At `epoch = 1, ord = 0`, active CRT slots are **`[0, 2, 7, 10, 15, 20]`** with byte weights **`[0x17, 0x7d, 0xdf, 0x5f, 0x9b, 0x43]`**. Evaluating those `6` pure-XOR buckets plus `4` `GF(2⁸)` moments yields **`0x2fc8`** on `[0, 64)` and **`0xf406`** after one `SlideExact` step to `[1, 65)`, matching the `64`-packet direct dot product bit-for-bit.

#### Conceptual vs. Implementation-Faithful Pseudocode (`r4_stream.cpp`, `v2_primitives.hpp`)

```python
# 1. CONCEPTUAL MODEL (what General rolling parity computes mathematically):
def conceptual_rolling_repair(window_packets, epoch, r, tier):
    out = zeros(S)
    w_b, wm16 = prf_weights(epoch, r, tier)       # 3 strided byte-tap banks + 4 GF(2^16) moment weights
    for s, D_s in window_packets:                 # s in [max(0, E_r - W), E_r)
        c_crt = w_b[0][s % m0] ^ w_b[1][s % m1] ^ w_b[2][s % m2]          # in GF(2^8)
        c_mom = gf16_sum(wm16[j] * (y(s) ** (2*j + 1)) for j in range(4)) # in GF(2^16)
        out ^= gf16_scale_planar(c_crt ^ c_mom, D_s)
    return pack_be64((0 << 63) | ((E_r & 0xFFFFFFFF) << 31) | r) + out

# 2. IMPLEMENTATION-FAITHFUL MODEL (what shipped Serval 3.0.0 actually executes):
def add_source_slide_exact(enc, D_new):
    s = enc.next_seq
    slot = s % enc.W
    if s < enc.W:                                 # Initial fill (t < W):
        for b, m_b in enumerate((m0, m1, m2)):
            enc.crt[bank_off[b] + (s % m_b)] ^= D_new
        for j in range(4):
            enc.mom[j] ^= scale_moment(y(s) ** (2*j + 1), D_new)
    else:                                         # Steady-state two-sided SlideExact (t >= W):
        D_ev = enc.ring[slot]                     # Evicted packet s_ev = s - W
        s_ev = s - enc.W
        for b, m_b in enumerate((m0, m1, m2)):
            u_in, u_ev = s % m_b, s_ev % m_b
            if u_in == u_ev:                      # Shared bucket when W % m_b == 0 (e.g. W=64, m1=8)!
                enc.crt[bank_off[b] + u_in] ^= D_ev ^ D_new
            else:
                enc.crt[bank_off[b] + u_ev] ^= D_ev
                enc.crt[bank_off[b] + u_in] ^= D_new
        for j in range(4):                        # 1 fused SIMD pass (GF(2^8) Tier 0, GF(2^16) Tier 1/2)
            enc.mom[j] ^= scale_moment(y(s_ev)**(2*j+1), D_ev) ^ scale_moment(y(s)**(2*j+1), D_new)
    enc.ring[slot] = D_new
    enc.next_seq = s + 1
    enc.endpoint_rolling_emits = 0
    enc.tail_mode = False                         # Resets sticky SERVAL_TAIL; cauchy_cursor persists!

def emit_rolling_from_summaries(enc, r):
    # Tap selection: base_b = ((r % m_b) * step) % m_b; slot_i = ((base_b + i) * stride_b) % m_b
    # Every active CRT byte weight ORs rotating bit guard (1 << (r & 7)) so 3-bank hits never cancel.
    # Tiers 1 & 2 sort the 18 or 24 CRT slot indices in ascending order via 64-bit bitmask ctz scans.
    slots, crt_w8, mom_w16 = v3_fill_sorted_emit_slots(enc.epoch, r, enc.tier)
    return stream_v3_eval_cache(enc.crt, slots, crt_w8, enc.mom, mom_w16)  # 10, 22, or 28 reads total!
```

### 2.3 Step 3: Honest Structural Rank Ceilings (`C = A · B`) & Why Odd Powers Cure the Frobenius Trap

Because every rolling repair combines a fixed `M_sum`-slot summary state (`M_sum = m_0 + m_1 + m_2 + 4`), any `R × e` rolling submatrix over `e` missing packets factors through the summary state:

```text
C_(R x e)  =  A_(R x M_sum)  *  B_(M_sum x e)     =>     rank(C) <= min(rank(A), rank(B))
```

No choice of PRF weights in `A` can exceed `rank(B)`. Three concrete algebraic consequences follow (all machine-checked in Lean 4 `CrtBucketBounds.lean` and `RatelessMdsBound.lean`):

1. **Bare 3-Bank CRT `4`-Packet Stopping Set `T_4(2k)`:** Each packet hits one bucket in each of the `3` banks, so two cross-bank parity relations (`sum(bank 0) == sum(bank 1) == sum(bank 2)`) cap bare-CRT rank at `m_0 + m_1 + m_2 - 2`. Worse, the `4`-packet tuple `T_4(2k) = {0, k(2k - 1), k(2k + 1), 4k²}` (`{0, 28, 36, 64}` on Tier 0a `(7, 8, 9)`; `{0, 120, 136, 256}` on Tier 0b `(15, 16, 17)`) hits every touched CRT bucket an **even** number of times (`0` or `2`), so `(1, 1, 1, 1)` lies in the kernel of **every** bare-CRT matrix (`bare rank = 3 < 4`)!
2. **Why Even Moments Collapse (`Frobenius Trap`) & Odd Moments Cure `T_4(2k)`:** If we paired CRT buckets with consecutive moments `{1, y, y², y³}`, any `4` distinct coordinates with `y_0 ⊕ y_1 ⊕ y_2 ⊕ y_3 = 0` (for example `Y4 = [0x01, 0x02, 0x04, 0x07]`) satisfy:
   - `y_0² ⊕ y_1² ⊕ y_2² ⊕ y_3² = (y_0 ⊕ y_1 ⊕ y_2 ⊕ y_3)² = 0x00` (and `sum(y⁴) = 0x00` too!).
   - By contrast, the **cubic** sum factors in characteristic `2` as `y_0³ ⊕ y_1³ ⊕ y_2³ ⊕ y_3³ = (y_0 ⊕ y_1)(y_0 ⊕ y_2)(y_1 ⊕ y_2) = 0x22 != 0`!
   Pairing 3-bank CRT with `{y¹, y³, y⁵, y⁷}` restores full `4 × 4` rank on `T_4(8) = {0, 28, 36, 64}` (`det = 0x307a != 0`).
3. **Stride-`L` `6`-Loss Rank Ceiling & Frozen-Window Subspace Ceilings:**
   - Suppose `6` missing packets share the **same** residue modulo a period `L` (in the toy period-`5` example: `s = [0, 5, 10, 15, 20, 25]`; in 3-bank CRT: `6` packets spaced by `M(k)`, e.g., `504` on Tier 0a or `4,080` on Tier 0b). All `6` packets land in the **exact same CRT bucket** in every bank, collapsing the CRT part of `B` to rank `<= 1`. Adding `4` odd moments gives **`rank(B) <= 1 + 4 = 5 < 6`**, forcing `det(C_6x6) = 0x00000000` for **every** PRF seed (explicit right nullvector on `[0, 5, 10, 15, 20, 25]`: `[0x0015, 0x00bb, 0x00f2, 0x0062, 0x003f, 0x0001]`)!
   - Across an entire frozen window, total pure-rolling rank cannot exceed `(m_0 + m_1 + m_2 - 2) + 4 = 6k + 2`: **`26`** on Tier 0a (`W <= 128`), **`50`** on Tier 0b (`W <= 255`), **`194`** on Tier 1 (`W <= 2,048`), and **`386`** on Tier 2 (`W <= 16,384`).
   - **No `2⁻³²` overclaiming:** Rolling coefficients live in **`GF(2¹⁶)`** (`bit 63 == 0`). Under random losses within the `<= 4`/endpoint rolling budget, linear dependence comes from `GF(2⁸)`/`GF(2¹⁶)` PRF tap collisions (`~2⁻⁸..2⁻¹⁶`), NOT `2⁻³²`. Whenever unbounded MDS burst rank is needed, Serval switches to **top-bit `GF(2³²)` Cauchy overflow**!

### 2.4 Step 4: Top-Bit `GF(2³²)` Cauchy Overflow & Sticky `SERVAL_TAIL`

Every General repair header is an `8`-byte big-endian word `(is_cauchy << 63) | ((E_r & 0xFFFFFFFF) << 31) | (ord & 0x7FFFFFFF)`. When `is_cauchy == 1`, packet `s` in `I_r` receives the deterministic **`GF(2³²)` Cauchy** coefficient:

```text
c_cauchy(k, s) = 1 / (x_k ^ y_s)   in GF(2^32),
where  x_k = 0x80000000 | (k & 0x7FFFFFFF),   y_s = s & 0x7FFFFFFF.
```

Because every row label `x_k` has bit `31` set (`1`) and every column label `y_s` has bit `31` clear (`0`), `x_k != y_s` holds unconditionally, and within any window `W <= 16,384 << 2³¹` all `y_s` are distinct. By Cauchy's determinant theorem (`det(C) = Prod_{i<j}(x_i ⊕ x_j)(y_i ⊕ y_j) / Prod_{i,j}(x_i ⊕ y_j) != 0`), **every square `e × e` pure-Cauchy submatrix on a frozen window is 100% deterministic MDS (`0` failure probability)**!
- *Worked `3 × 3` frozen-window Cauchy recovery:* Dropping `s = [0, 5, 10]` (`[0xdeadbeef, 0xcafebabe, 0x01234567]`) and emitting Cauchy ordinals `k = 0, 1, 2` gives `det(C_3x3) = 0x91878c4e != 0` (`det(C_6x6) = 0xfb1a94fc != 0` on the stride-5 `6`-loss pattern!) and recovers all three `32`-bit words bit-for-bit.

#### Exact State Machine (`SERVAL_NORMAL` Auto-Overflow vs. Sticky `SERVAL_TAIL`)

| Condition at `emit_repair(request)` | Emitted Equation (`bit 63`) | Cursor & Latch Update |
| :--- | :--- | :--- |
| `W < 64` (any request) | Top-bit `GF(2³²)` Cauchy (`1`) | `k = cauchy_cursor++ mod 2³¹` (`has_rolling == false`) |
| `W >= 64`, `SERVAL_NORMAL`, `!tail_mode`, `endpoint_rolling_emits < min(4, E_r, W)` | Tiered CRT + `OddMom4` (`0`) | `r = rolling_next++ mod 2³¹`; `endpoint_rolling_emits++` |
| `W >= 64`, `SERVAL_NORMAL`, `!tail_mode`, `endpoint_rolling_emits >= min(4, E_r, W)` | Top-bit `GF(2³²)` Cauchy (`1`) | Auto-overflows stationary `5th+` repair (`k = cauchy_cursor++`); **`tail_mode` stays `false`** so next `add_source` resumes rolling |
| `SERVAL_TAIL` (or `tail_mode == true` already latched) | Top-bit `GF(2³²)` Cauchy (`1`) | **`tail_mode = true` latched stickily** (`rolling_next` frozen) until next `add_source`; `cauchy_cursor` persists across `add_source` |

> **Important Mixed Rolling + Cauchy Caveat (Möbius Pole):** Combining `1` rolling `GF(2¹⁶)` row `(a, b)` with `1` `GF(2³²)` Cauchy row `((x_k ⊕ y_0)⁻¹, (x_k ⊕ y_1)⁻¹)` vanishes iff `(a ⊕ b) · x_k = a·y_1 ⊕ b·y_0`. Within any single `65,536`-packet aligned epoch (`floor(s_0 / 65536) == floor(s_1 / 65536)`), `y_0 ⊕ y_1` lies in `GF(2¹⁶)` while `x_k` has nonzero `v`-component (`MSB = 1`), so **`0` collisions can occur**! However, if an active window **straddles a multiple of `65,536`** (`s_0 < 65536·m <= s_1`), bit `16` (`v`) differs between `y_0` and `y_1` and a unique Cauchy cursor `k` hits the Möbius pole (verified `W = 64` witness: `s_0 = 196,586`, `s_1 = 196,617`, rolling `r = 0` `(a, b) = (0xdd04, 0xefc2)`, Cauchy `k = 47,853` -> `det = 0x00000000`, whereas `2` pure `SERVAL_TAIL` rows give `det = 0xbd97f8f4 != 0`). **Rule of thumb:** When flushing a stream tail or stationary blackout burst where strict deterministic MDS is desired from packet `1`, request **`SERVAL_TAIL` on the first repair of that burst**.

---

## 3. General Incremental Decoder (`M2-DEC`)

![General Incremental Decoder M2-DEC Pipeline](docs/diagrams/m2_dec_incremental_rref.svg)

`M2-DEC` (`src/internal/v2_stream/m2_dec.cpp`) decodes mixed rolling and Cauchy repairs incrementally in preallocated caller memory (`0` hot-path allocations, stack frames `<= 1,824 B`):

1. **Fast In-Order Systematic Ingest (`30 ns` `p50`):** When `active_pivots == 0` and `deferred_count == 0`, arriving in-order source packets write directly into the circular source ring (`R = W + J + 128`) and bump `known_contig_end` in `O(1)` without touching solver memory.
2. **4-Mode Adaptive Known-Source Cancellation:** When a rolling repair arrives covering `I_r`, `M2-DEC` cancels known packets `K_I` to isolate missing packets `X_I` by picking the cheapest of four exact paths:
   - *Direct sparse ring scan* when `|K_I|` is small (`<= 22` on Tier 0 or `<= 44` on Tiers 1–2 when cold, or `<= 10` when `diff_ops >= |K_I|` on a warm cache);
   - *Non-mutating shadow frozen-diff* during dense bursts so a stationary cached summary is reused without thrashing;
   - *Paired symmetric-difference cache patch* (`stream_v3_patch_cache_batch`) updating only `K_prev △ K_I`;
   - *Full CRT + odd-moment cache rebuild* after large jumps.
   If `|X_I| == 1` and `active_pivots == 0`, the **1-erasure fastpath** evaluates the single missing packet's coefficient (`v3_make_emit_and_1coeff`), scales the residual once, and delivers the rebuilt packet in `O(1 + S)`!
3. **Ring-Backed Rectangular `U × V` Gauss–Jordan RREF & Singleton Harvesting:** Multi-loss equations enter a rectangular `U × V` tableau over `GF(2³²)` (default `U = 256` pivots, horizon-bounded `V = min(2U, max(U, W + J + 128), 32768)` unknowns). Instead of allocating a separate `U × S` payload matrix, each active pivot pins and stores its coded RHS payload **directly inside a vacant erased slot of the source ring** (`1.14 MiB` total decoder workspace at `W = 128, S = 1,408, J = 64`). Full above-and-below elimination (`B = 8` right-looking payload panels) immediately harvests any row whose nonzero count drops to `1` (`nnz == 1`).
4. **Expired-Variable Algebraic Projection (`project_expired_below`):** What happens if an old missing packet `A` slides behind the decoder's live retention horizon (`high_end - R`) before enough repairs arrive to solve `A`, while newer in-window packets `B` and `C` are coupled with `A`?
   - **Naive drop (broken):** Throwing away every equation mentioning `A` discards `R_1 = A ⊕ B` and `R_2 = A ⊕ C`, stranding `B` and `C`!
   - **Serval algebraic projection:** `project_expired_below` picks one pivot row containing `A` (`Row 0: A ⊕ B = R_1`), **eliminates `A` out of every other row** (`Row 1' = Row 1 ⊕ Row 0 => B ⊕ C = R_1 ⊕ R_2`), and then retires `Row 0` and column `A` (`stats.expired++`, `stats.projected++`).
   - *Worked hex trace (`verify_doc_examples.py` Example `(e)`):* Let `A = 0x10203040` (`seq = 10`), `B = 0x55667788` (`seq = 100`), `C = 0x99aabbcc` (`seq = 101`) with `R_1 = A ⊕ B = 0x454647c8` and `R_2 = A ⊕ C = 0x898a8b8c`. When `seq = 140` advances the expiration floor to `12`, `A` expires: `M2-DEC` projects `A` out, leaving **`B ⊕ C = 0xcccccc44`** alive in the tableau. When one new equation `B ⊕ 0x02·C = 0x7a2f1c0d` arrives, `M2-DEC` solves **`B = 0x55667788`** and **`C = 0x99aabbcc`** cleanly!
5. **Schechter `O(e²)` Pure-Cauchy Burst Fastpath (`m2_decoder_try_cauchy_batch`):** On a stationary batch of `e >= 32` pure-Cauchy repairs matching `e` unresolved unknowns (`active_pivots == 0`), `M2-DEC` bypasses `O(e³)` Gaussian elimination and evaluates **Schechter's closed-form Cauchy inverse** (`(C⁻¹)_{j,i} = A(x_i)·B(y_j) / ((x_i ⊕ y_j)·A'(y_j)·B'(x_i))`) in `O(e²)` scalar field ops followed by `1-dst` batched SIMD GEMM (`stream_dot_gf32_1dst`).

---

## 4. Tiny Mode (`T32`, 67-Byte Self-Describing Frames)

When `max_packet_bytes <= 64` and `window_packets <= 128`, `SERVAL_MODE_AUTO` (or explicit `SERVAL_MODE_TINY`) routes to **`T32`** (`src/internal/v2_stream/t32_stream.cpp`). An `8 B` General header + `4 B` length prefix would add `12 B` (`18.8%`) of framing overhead to a `64 B` VoIP/game packet; `T32` cuts total framing overhead to **3 bytes** (`67 B` fixed wire frame) inside a **`29.56 KiB`** (`4,544 + 25,728 B` = `30,272 B`) total encoder + decoder workspace at `W = 64` (`40.06 KiB` = `8,640 + 32,384 B` at `W = 128`).

![Tiny Mode T32 Causal Staircase & 67-Byte Wire Frame](docs/diagrams/t32_staircase_and_frame.svg)

### 4.1 Causal Staircase Masks, Hall Feasibility & Why Ordinary Cauchy Collapses

In live low-latency streaming, repairs are emitted **inline between source packets** rather than all at the end of a block. Each repair `r_i` only covers packets emitted before `r_i`, multiplying the generator matrix entrywise by a **causal staircase mask `M`** (`(M ⊙ C)_{i,j} = C_{i,j}` if `s_j` was in `r_i`'s window, else `0`):

1. **Hall-infeasible vs. Hall-feasible causal masks:**
   - *Impossible (`Hall-violating`) pattern:* Packets `s_0, s_1` drop, repairs `r_0, r_1` are emitted (both seeing `{s_0, s_1}`), and then `s_2` drops **after** `r_0, r_1` without a repair at `>= s_2`. Column `s_2` is all-zero (`[1,1,0; 1,1,0]`) — **no code can recover `s_2` from repairs sent before `s_2` existed!** In general, **Hall's Marriage Condition** requires every subset of `k` repairs/unknowns to cover at least `k` causal counterparts.
   - *Hall-feasible `3 × 3` tridiagonal staircase `M_tridiag` (`L = [0, 0, 1], R = [1, 2, 2]`):*
     - `r_0` covers `{s_0, s_1}` (`s_2` not sent yet -> `M_{0,2} = 0`);
     - `r_1` covers `{s_0, s_1, s_2}`;
     - `r_2` covers `{s_1, s_2}` (`s_0` slid out of the window -> `M_{2,0} = 0`).
     Across `1 <= e <= 3` lost packets, there are exactly **`1 + 4 + 25 = 30`** monotone Hall-feasible causal staircase masks.
2. **Concrete `GF(2⁸)` Cauchy collapse vs. `T32` shifted-Cauchy nonsingularity (`verify_doc_examples.py` Part B Test 2):**
   Take `7`-bit repair labels `x = [111, 1, 2]` and source labels `y = [0, 1, 2]` in `W_128 = {0..127}`:
   - Standard `GF(2⁸)` disjoint-MSB Cauchy (`x_disj = 0x80 ^ x = [0xef, 0x81, 0x82]`): the *unmasked* `3 × 3` Cauchy determinant is `0x70 != 0`, **but applying `M_tridiag` collapses the determinant to `0x00` (SINGULAR!)**:

```text
Masked GF(2^8) Cauchy (SINGULAR, det = 0x00):        Masked T32 GF(2^32) Shifted Cauchy (det = 0x69fa69bc != 0):
  [ 0x6a   0xb2   0x00 ]                               [ 0x6ff16684   0xbdd24e06   0x00000000 ]
  [ 0x54   0x1b   0x1d ]                               [ 0x2204cb9c   0xf3f8f3f8   0x7c97e264 ]
  [ 0x00   0x1d   0x1b ]                               [ 0x00000000   0x7c97e264   0xf3f8f3f8 ]
```

### 4.2 Why `T = 0x80000000` Guarantees Nonsingularity Across All `30` `e <= 3` Staircases

`T32` evaluates `C_{i,j} = (T ⊕ x_i ⊕ y_j)⁻¹` in `GF(2³²)` where `x_i, y_j ∈ W_128 = {0x00 .. 0x7F} ⊂ GF(2⁸)` and `T = 0x80000000 = (0x80 · u) · v`. Here is the entire proof in four short steps (formalized in Lean 4 `ShiftedCauchy.lean`, Theorem `t32_causal_staircase_nonsingular`):

1. **Clear denominators:** Multiplying `det(M ⊙ C(T))` by the `|E|` nonzero edge denominators `Prod_{(i,j) in E} (T ⊕ x_i ⊕ y_j)` produces a polynomial `P_M(T)` with coefficients in `GF(2⁸)`. Thus `det != 0` iff `P_M(T) != 0` in `GF(2³²)`.
2. **Degree-4 minimal polynomial of `T` over `GF(2⁸)`:** Over `GF(2⁸)` (`0x11D`), `T = 0x80000000` generates all of `GF(2³²)` (`[GF(2³²) : GF(2⁸)] = 4`) with irreducible minimal polynomial:

```text
m_T(X) = X^4 + 0x80 * X^3 + 0x8F * X^2 + 0xC0 * X + 0x28    (over GF(2^8) / 0x11D).
```

   Therefore, **no nonzero polynomial over `GF(2⁸)` of degree `< 4` can vanish at `T`**, and a monic degree-`4` polynomial `P_M(X)` can vanish at `T` **only if `P_M(X) == m_T(X)`** — which requires their `X³` coefficients (traces!) to match!
3. **`29` of the `30` `e <= 3` staircases have `0 <= deg(P_M) <= 3 < 4`:** Under distinct row labels `x_i` and distinct column labels `y_j`, `P_M` is nonzero of degree `< 4`, so `P_M(T) != 0` immediately.
4. **The unique degree-`4` staircase (`M_tridiag`, `7` edges - `3` entries = degree `4`) fails to match the trace:** Direct expansion in characteristic `2` gives `P_M(X) = X⁴ + (x_0 ⊕ x_2 ⊕ y_0 ⊕ y_2)·X³ + ...`. Because `x_0, x_2, y_0, y_2 ∈ W_128 = {0x00 .. 0x7F}` (bit `7 = 0`), their XOR sum **still has bit `7 = 0` (`∈ W_128`)**. Meanwhile, `[X³] m_T(X) = 0x80` has **bit `7 = 1` (`∉ W_128`)**! Since `0x80 != (x_0 ⊕ x_2 ⊕ y_0 ⊕ y_2)` for **every** label choice in `W_128`, `P_M(T) != 0` is **100% guaranteed**!
   *(Honesty boundary: For `e >= 4` simultaneous erasures, cleared degrees can reach `>= 4` without trace protection, so `e >= 4` in `T32` is high-probability over `GF(2³²)`, not unconditional deterministic MDS.)*

### 4.3 Exact `67`-Byte Framing (`0 / 12 / 63 / 64 B`), Zero-Inversion `1`-Hole Solve & Separate `1 B` Flag System

Every variable-length payload `D_s[0 .. L_s - 1]` (`0 <= L_s <= 64`) maps bijectively into a `64 B` body `B_s` plus a `1`-bit flag `f_s ∈ {0, 1}`:

| Source Packet Length `L_s` | `64`-Byte Coded Body `B_s` (before planar quarter-slice packing) | `1`-Bit Flag `f_s` | How `T32Decoder` Unframes `B_s` + `f_s` |
| :--- | :--- | :---: | :--- |
| **`0 B` (empty keepalive)** | `[0x01, 0x00, 0x00, ..., 0x00]` (`0x01` at byte `0` + `63` zero bytes) | `0` | Scans backward from byte `63` to highest nonzero byte (`idx = 0`); requires `B_s[0] == 0x01` -> `L_s = 0 B` |
| **`12 B` (short control)** | `[D_s[0..11], 0x01, 0x00 x 51]` (`0x01` at byte `12` + `51` zero bytes) | `0` | Highest nonzero byte at `idx = 12`; requires `B_s[12] == 0x01` -> returns `D_s[0..11]` (`12 B`) |
| **`63 B`** | `[D_s[0..62], 0x01]` (`0x01` at byte `63`, `0` zero pad bytes) | `0` | Highest nonzero byte at `idx = 63`; requires `B_s[63] == 0x01` -> returns `D_s[0..62]` (`63 B`) |
| **`64 B` (full payload)** | `[D_s[0..63]]` (**all `256⁶⁴` arbitrary byte strings allowed!**) | `1` | `f_s == 1` bypasses sentinel strip and returns all `64` bytes untouched |

*(If `f_s == 0` and the recovered `64 B` body is all-zero or its highest nonzero byte is `!= 0x01`, `T32Decoder` rejects the corrupt equation with `SERVAL_INCONSISTENT`!)*

Each emitted `67 B` wire frame contains:
- **Bytes `[0..1]` (`2 B` BE header):** `0x8000 | ((r & 0x7F) << 8) | (E_r & 0xFF)` (`bit 15 = 1`; `t32_encoder_emit_next_repair` advances `r` modulo `128` and resets `endpoint_emits = 0` on every `add_source` for continuous label renewal).
- **Bytes `[2..65]` (`64 B` `GF(2³²)` body):** `⊕_{s in I_r} (0x80000000 ⊕ x_r ⊕ y_s)⁻¹ · B_s` in `[p0(16B) | p2(16B) | p1(16B) | p3(16B)]` layout.
  - *Zero-inversion `1`-hole fastpath (`160 ns` `p50`):* When a repair isolates `1` missing packet (`z = x_r ⊕ y_s ∈ GF(2⁸)`), the inverse of `(T ⊕ z)⁻¹` is simply **`T ⊕ z`** (`0` field inversions!). Thus `B_s = (T · R') ⊕ (z · R')`, where `z · R'` is `1` broadcast `GF(2⁸)` multiply across `64 B` and `T · R'` is a fixed linear plane mix requiring only **`3` `VGF2P8AFFINEQB` instructions** on `AVX-512+GFNI`!
- **Byte `[66]` (`1 B` `0x11D` `GF(2⁸)` flag marker):** `m_r = ⊕_{s in I_r} f_s · (0x80 ⊕ x_r ⊕ y_s)⁻¹`.
  - **Crucial Body vs. Flag Separation:** When `SERVAL_FIXED_SIZE` is configured or `max_packet_bytes <= 63`, `f_s` is known statically (`1` or `0`), so byte `[66]` is never needed to solve lengths! Only when **`SERVAL_VARLEN` AND `max_packet_bytes == 64`** are `f_s ∈ {0, 1}` genuine unknowns. Viewing each `GF(2⁸)` byte `(0x80 ⊕ z)⁻¹` as an `8`-bit column vector over `F₂`, one repair supplies **`8` binary `F₂` equations** on the missing `1`-bit flags. Because `F₂`-linear independence of `(0x80 ⊕ z)⁻¹` is a **separate algebraic system** from `GF(2³²)` body rank (for example, `1` repair over `3` unknowns at `z = (0, 1, 19)` has `0x1b ⊕ 0x54 ⊕ 0x4f = 0x00` in `F₂⁸`, which resolves to full `3/3` `F₂` rank once `3` repairs arrive!), `T32Decoder` runs a joint `GF(2³²)` body + persistent `F₂` flag RREF (with a `16`-slot `WaitFlag` pending-body buffer if a body solves one repair before its `1`-bit flag isolates).

---

## 5. Priority Mode (`UEP` & `PriorityWidth128`)

In live `H.264`/`HEVC`/`AV1` video, losing an `IDR`/`L0` keyframe (`SERVAL_HIGH`) stalls the entire reference chain until the next keyframe or PLI round trip, whereas losing a disposable `L2`/`B` leaf frame (`SERVAL_LOW`) drops a single display tick without breaking future frames. Equal-protection FEC couples missing keyframes with missing leaf frames inside the same equations, forcing the receiver to wait until *every* dropped leaf packet is also solved.

![Priority Mode Subgroup-Coset PriorityWidth128 & Two-Stage H-First Schur RREF](docs/diagrams/priority_uep_schur.svg)

### 5.1 Unpadded Planar Slots, `20 B` `CRC-16/CCITT` Support Header & Nested Scopes

1. **Zero MTU Padding on Variable-Length Media (`0..16,383 B`):** Each packet `s` of length `L_pkt` and priority `tier ∈ {0 (HIGH), 1 (MED), 2 (LOW)}` is stored as `[L_lo, L_hi, tier, payload]` (`L = 1 + L_pkt`, `3 + L_pkt` bytes total) across `u ∈ {1, 2, 4}` field planes. When a repair encodes subset `S_r ⊆ I_r`, it transmits **only up to the longest packet actually included in `S_r`**: `q_wire = ceil((2 + max_{s in S_r} L_s) / u)`, total wire size **`20 + u · q_wire` bytes** (`0` wasted MTU padding when protecting short audio or `P`/`B` slices!).
2. **`20`-Byte `CRC-16/CCITT` Self-Describing Header:** Encodes wire field (`0xB0` `GF(2⁸)`, `0xC0` `GF(2¹⁶)`, `0xA0` `GF(2³²)` / `0xAC..0xAF` `GF(2¹⁶)` subfield), `epoch_lo8`, `wire_qwire`, `avail_span`, a `64`-bit active-support descriptor (`All`, `Mask64`, `<= 4`-run `Runs4`, or `<= 48`-span `AnchorMask48`; auto-escalating `SERVAL_NORMAL` to `All` via `FallbackNonH` if a wide `> 4`-run, `> 48`-span mask would otherwise truncate older `HIGH` packets), `ord16`, `end_lo16`, and `CRC-16/CCITT` (`0x1021`) over the full `34`-byte unwrapped transcript.
3. **3-Turn Nested Scope Cycle:** Under default `SERVAL_NORMAL`, emissions cycle across **`HIGH_ONLY` -> `HIGH_MED` -> `ALL`** (skipping empty tiers automatically; callers can also request explicit `SERVAL_HIGH_ONLY`, `SERVAL_HIGH_MED`, `SERVAL_ALL`, or `SERVAL_TAIL`).

### 5.2 Complete Step-by-Step `PriorityWidth128` Subgroup-Coset Derivation (`W <= 128`)

Suppose `3` packets drop in a `W <= 128` window — say `2` `HIGH` packets and `1` `LOW` packet — and the receiver gets `2` `ALL` repairs plus `1` `HIGH_ONLY` (`SCOPED`) repair (`0` coefficient on the `LOW` column!). Can we keep **all three repairs in fast `1`-plane `GF(2⁸)` (`0x11D`)** and guarantee **`0` singular `3 × 3` matrices across all `2¹²⁸` priority masks**?

Yes — via Serval's **`PriorityWidth128` subgroup-coset construction** (`uep_stream.cpp`, Lean 4 `PriorityWidth128.lean`):

1. **Restrict source labels to the `7`-bit additive subgroup `H = {0, 1, ..., 127} ⊂ GF(2⁸)`:** Put `y_s = s & 127 ∈ H`. Notice `H` is closed under XOR (`y_0 ⊕ y_1 ⊕ y_2 ∈ H`, bit `7` is always `0`).
2. **Pick coset pole `τ_0 = 192 = 0xC0 ∉ H` (bit `7 = 1`) and define `z_y = (192 ⊕ y)⁻¹ ∈ GF(2⁸)×`:** Because `192 ∉ H` and `y ∈ H`, `192 ⊕ y` is never `0`, and `z_y` is injective across all `128` positions.
3. **Exact Row-to-Scope Assignment (and why swapping rows FAILS!):** In Bank `B0 = {row 0: 1, row 1: z_y, row 64: z_y²}`, `try_emit_in_bank` assigns:
   - Wide **`ALL`** repairs to **`{1, z_y}`** (`l_all0 = 0`, `l_mid = 1`);
   - Narrow **`SCOPED`** (`HIGH_ONLY` / `HIGH_MED`) repairs to **`z_y²`** (`l_top = 64`, which is masked to `0` on `LOW` columns!).
   Now inspect every Hall-admissible `3 × 3` minor on distinct `y_0, y_1, y_2 ∈ H`:
   - `3 ALL` or `1 ALL (row 0 or 1) + 2 SCOPED` or `3 SCOPED` (same bank not repeated; `2 ALL + 1 SCOPED` is the critical mixed case):
   - **`2 ALL + 1 SCOPED`** (`s_0, s_1` `HIGH`, `s_2` `LOW`, so column `s_2` has `0` in the `z²` row):

```text
det [ 1      1      1   ]
    [ z_0    z_1    z_2 ]   =  z_0^2 * (z_1 ^ z_2)  ^  z_1^2 * (z_0 ^ z_2)
    [ z_0^2  z_1^2   0  ]   =  (z_0 ^ z_1) * (z_0*z_1 ^ z_0*z_2 ^ z_1*z_2)
                            =  (z_0 ^ z_1) * z_0 * z_1 * z_2 * (z_0^-1 ^ z_1^-1 ^ z_2^-1).
```

   Look at the last factor `z_0⁻¹ ⊕ z_1⁻¹ ⊕ z_2⁻¹`: because `z_i⁻¹ = 192 ⊕ y_i` and `192 ⊕ 192 ⊕ 192 = 192` (**odd count of `192`s!**),

```text
z_0^-1 ^ z_1^-1 ^ z_2^-1  =  192 ^ (y_0 ^ y_1 ^ y_2).
```

   Since `y_0 ⊕ y_1 ⊕ y_2 ∈ H` (`bit 7 = 0`) and `192 ∉ H` (`bit 7 = 1`), **`192 ⊕ y_0 ⊕ y_1 ⊕ y_2` can NEVER equal `0`**! Exhaustive verification across all `C(128, 3) = 341,376` triples and all maskings confirms **`0 / 341,376` singular Hall-admissible minors**!
   - *Why the row assignment `SCOPED -> z²` is mandatory:*
     - If `SCOPED` used `z` instead of `z²` (leaving `{1, z²}` for `ALL`), the determinant would vanish whenever `z_0 ⊕ z_1 == 0` or `(z_0 ⊕ z_2) == 0`? Worse: `[1,1,1; z_0,z_1,0; z_0²,z_1²,z_2²]` has determinant `(z_0 ⊕ z_1)(z_0 ⊕ z_1 ⊕ z_2)...` which **vanishes on `H` at `y = (0, 1, 84)` (`det = 0x00`)**!
     - If `SCOPED` used `1` (leaving `{z, z²}` for `ALL`), `[z_0,z_1,z_2; z_0²,z_1²,z_2²; 1,1,0]` **vanishes on `H` at `y = (0, 2, 111)` (`det = 0x00`)**!
4. **Why Width `128` Is Unconditionally Optimal Over `GF(2⁸)` (Lean Theorem `priority_two_all_one_scoped_width_le_half_card`):**
   For any `3`-row (`2 ALL + 1 SCOPED`) code over `GF(2⁸)`, avoiding `2 ALL + 1 SCOPED` singularities across dynamic priority masks requires the inverse coordinate set `U = {z_j⁻¹}` to satisfy `u_0 ⊕ u_1 ⊕ u_2 != 0` for all distinct triples: fixing any `u_0 ∈ U`, every remaining `u ∈ U \ {u_0}` forces its translate `u_0 ⊕ u` out of `U \ {u_0}`! Lean formalizes this for arbitrary `3`-row matrices via a fixed-point-free projective-line involution on `P¹(GF(2^m))`, proving **`|S| <= 2^(m-1) = 128`** over `GF(2⁸)`. Indeed, adding just one extra column outside `H` (`|S| = 129`, e.g. `y = 193`) creates the immediate singular `3 × 3` witness **`y = (2, 3, 193)` (`det = 0x00`)** because `(192⊕2) ⊕ (192⊕3) ⊕ (192⊕193) = 192 ⊕ 192 = 0`!
5. **Complete `74`-Row `PriorityWidth128Table` (`0..73`), `4th` `0xAC` `GF(2¹⁶)` Row & `5th+` `GF(2³²)` Promotion:**

| Row Ordinals & Wire Mode | Formula over `y = s & 127 ∈ H` | Exact Role in `UepEncoder` (`W <= 128`) |
| :--- | :--- | :--- |
| **Row `0`** (`0xB0` `GF(2⁸)`) | `c_0(y) = 1` (pure `VPXORQ` / `VEORQ`) | Both `ALL` row `0` AND Bank `B0` `l_all0` (`0` byte-multiplies!) |
| **Rows `1 .. 63`** (`0xB0` `GF(2⁸)`) | `c_r(y) = ((191 + r) ⊕ y)⁻¹` (poles `192..254 ∉ H`) | `64`-row projective Cauchy MDS basis for full-scope `ALL` bursts (Row `1` is also Bank `B0` `l_mid = z_0`) |
| **Row `64`** (`0xB0` `GF(2⁸)`) | `c_64(y) = (192 ⊕ y)⁻² = z_0²` | Completes Primary Priority Bank **`B0 = {0: 1, 1: z_0, 64: z_0²}`** (`l_top = 64`) |
| **Rows `65 .. 67`** (`0xB0` `GF(2⁸)`) | `{z_1, z_1², z_1³}`, `z_1 = (255 ⊕ y)⁻¹` (pole `255 ∉ H`) | Shifted Priority Bank **`B1`** (used when an earlier overlapping window already holds `B0`; scaling column `j` by `z_{1,j} != 0` preserves `{1, z_1, z_1²}` nonsingularity!) |
| **Rows `68 .. 70`** (`0xB0` `GF(2⁸)`) | `{z_2, z_2², z_2³}`, `z_2 = (128 ⊕ y)⁻¹` (pole `128 ∉ H`) | Shifted Priority Bank **`B2`** for 3rd overlapping causal sub-window |
| **Rows `71 .. 73`** (`0xB0` `GF(2⁸)`) | `{z_3, z_3², z_3³}`, `z_3 = (129 ⊕ y)⁻¹` (pole `129 ∉ H`) | Shifted Priority Bank **`B3`** for 4th overlapping causal sub-window |
| **`4th` Mixed Row** (`0xAC..0xAF`, `ord16 = 0..3`, `2`-plane `GF(2¹⁶)`) | `z_0² + u · z_0³` (`b = 0`), or `z_b³ + u · z_b⁴` (`b = 1..3`) | **Why `z² + u·z³` works:** Over `GF(2⁸)` source bytes `w_j`, `Sum (z_j² + u·z_j³) w_j = (Sum z_j² w_j) + u·(Sum z_j³ w_j) = 0` in `GF(2¹⁶)` forces **BOTH** `GF(2⁸)` sums to vanish (`A + u·B = 0 => A = 0` and `B = 0`!). That single `2`-plane repair (`2` byte-muls/B instead of `9`!) cures `100%` of `4 × 4` 2-scope rank drops (such as `y = (0, 1, 2, 78)`, where a pure-`GF(2⁸)` `z³` row drops to rank `3`!) |
| **`5th+` / 3-Tier / `SERVAL_TAIL`** (`0xA4..0xAB`, `ord16 = 0..65535`, `4`-plane `GF(2³²)`) | `(x_r(epoch, ord16) ⊕ (s & 0x7FFFFFFF))⁻¹` in `GF(2³²)` (`x_r = 0x80000000 \| (perm30(epoch, ord16>>1) << 1) \| (ord16 & 1)`) | Lossless single-pass `GF(2⁸) -> GF(2³²)` Cauchy promotion (`stream_uep_gf8_to_gf32_dot_1dst_*`, Lean Thm 23 proves strict `+1` rank on any `<= 4`-support `GF(2⁸)` nullvector) |

### 5.3 Priority Profile Selection Table (`16 <= W <= 256`)

| Configured Mode & Window `W` | Resolved Profile & Base Field | Base Table & Per-Endpoint Capacity | Mixed-Scope & `SERVAL_TAIL` Overflow Behavior |
| :--- | :--- | :--- | :--- |
| `SERVAL_MODE_PRIORITY` (or `PRIORITY_8`), **`16 <= W <= 128`** (`W + 2Q <= 240`) | `SERVAL_MODE_PRIORITY_8` (`GF(2⁸)`) | `PriorityWidth128Table` (`74` `GF(2⁸)` rows: `64` `ALL` Cauchy + `4` priority banks `B0..B3`) | `4th` 2-scope row uses `2`-plane `0xAC` `GF(2¹⁶)` subfield; `5th+` / 3-tier / `>64` `ALL` / `SERVAL_TAIL` promotes to `4`-plane `GF(2³²)` Cauchy (`65,536` ordinals/endpoint) |
| `SERVAL_MODE_PRIORITY` **`129 <= W <= 176`** (or explicit `PRIORITY_8` **`129 <= W <= 224`**, `W + 2Q <= 240`) | `SERVAL_MODE_PRIORITY_8` (`GF(2⁸)`) | `NormCauchy15x240Table` (`15` Row-0-XOR `GF(2⁸)` normalized Cauchy rows `0..14` for `ALL`) | Because `W > 128` exceeds the `2^(8-1) = 128` 3-row byte bound, scoped repairs (`HIGH_ONLY` / `HIGH_MED`), `16th+` `ALL` rows, and `SERVAL_TAIL` promote directly to `4`-plane `GF(2³²)` Cauchy |
| `SERVAL_MODE_PRIORITY` **`177 <= W <= 256`** (or explicit `PRIORITY_16` **`16 <= W <= 256`**) | `SERVAL_MODE_PRIORITY_16` (`GF(2¹⁶)`) | Disjoint-MSB `GF(2¹⁶)` Cauchy (`bit 15 = 1` vs `bit 15 = 0`, `32,768` ordinals/endpoint) | All scopes (`HIGH_ONLY`, `HIGH_MED`, `ALL`, `SERVAL_TAIL`) run directly in `2`-plane `GF(2¹⁶)` Cauchy |

### 5.4 Two-Stage `H`-First Schur RREF Decoder (`UepDecoder`)

Partition missing packets into `HIGH`-classified unknowns `x_H` and `MED`/`LOW` unknowns `x_ML`. `UepDecoder` maintains:
- **Stage 1 (`piv_stage == 1`):** Rows supported **solely** on `x_H` (`[A | 0]`).
- **Stage 2 (`piv_stage == 2`):** Mixed rows with nonzero `x_ML` entries (`[B | C]`), which **always pivot on `x_ML` (`C`) columns first** so `x_ML` unknowns never contaminate Stage 1! Whenever eliminating `C` cancels a Stage-2 row's entire `x_ML` tail, that Schur-complement row **promotes into Stage 1**, potentially solving `x_H` singletons immediately even while `x_ML` remains underdetermined!

- *Worked `3 × 4` Schur trace (`verify_doc_examples.py` Part B Test 5):* `4` packets are lost: `2` `LOW` (`s = 0, 1` with bytes `x_L0 = 0x41, x_L1 = 0x7F`) and `2` `HIGH` (`s = 2, 3` with bytes `x_H2 = 0x9C, x_H3 = 0xE2`). Only **`3` repairs** arrive (`3 < 4`, so the full `4`-packet system is unsolvable!):
  1. `HIGH_ONLY` (`B0` row `64`, `z_2² = 0x76, z_3² = 0x78`): `0x76·x_H2 ⊕ 0x78·x_H3 = 0x12` (enters **Stage 1**).
  2. `ALL #1` (covering `{0, 1, 2}`, row `0` pure XOR): `x_H2 ⊕ x_L0 ⊕ x_L1 = 0xA2` (enters **Stage 2**, pivots on `x_L0`).
  3. `ALL #2` (covering `{0, 1, 2, 3}`, row `0` pure XOR): `x_H2 ⊕ x_H3 ⊕ x_L0 ⊕ x_L1 = 0x40` (enters **Stage 2**; eliminating pivot `x_L0` via `ALL #2 ⊕ ALL #1` cancels **both** `x_L0` and `x_L1`, leaving `x_H3 = 0xA2 ⊕ 0x40 = 0xE2` -> promotes to **Stage 1**!).
  Stage 1 immediately harvests **`x_H3 = 0xE2`**, back-substitutes **`x_H2 = 0x76⁻¹ · (0x12 ⊕ 0x78·0xE2) = 0x9C`**, and delivers **100% of the lost `HIGH` keyframes** while `x_L0 ⊕ x_L1 = 0x3E` remains underdetermined!
- **Guaranteed vs. Preferential vs. Opportunistic Early Recovery:**
  - *Guaranteed:* `x_H` is algebraically uniquely determined iff `rank([G_H | G_ML]) - rank(G_ML) == |x_H|` (e.g., `|x_H|` independent `HIGH_ONLY` equations, or `HIGH_ONLY` + Schur-cancelled rows spanning `x_H`).
  - *Preferential:* Default `SERVAL_NORMAL` dedicates `2` of every `3` turns to `HIGH_ONLY` and `HIGH_MED` so higher tiers cross their rank threshold first under burst loss.
  - *Opportunistic (Not Guaranteed):* If only `ALL` repairs arrive (`0` `HIGH_ONLY` repairs), `x_H` isolates early **only** if `C` loses column rank (as above or as `LOW` packets arrive systematically); if `C` has full row rank and total rank `< |x_H| + |x_ML|`, `ALL` rows alone cannot decouple `x_H` from `x_ML`.

---

## 6. Shared Finite-Field Tower & `[p0, p2, p1, p3]` Planar Layout

![Shared 32-Bit Artin-Schreier Tower & Zero-Transpose Planar Layout](docs/diagrams/tower_planar_layout.svg)

All three engines share one characteristic-2 quadratic **Artin–Schreier field tower** (`src/internal/core/tower.hpp`, bit-compatible with [`catid/cheetah`](https://github.com/catid/cheetah)):

1. **Rung 1 — Byte field `GF(2⁸)` (`0x11D`):** `F_2[x] / (x⁸ + x⁴ + x³ + x² + 1)`, primitive generator `g_8 = 0x02` (order `255`). Because `Tr_{GF(2⁸)/F_2}(0x20) = 1`, `u² + u + 0x20` has no roots in `GF(2⁸)`.
2. **Rung 2 — Word field `GF(2¹⁶)`:** `GF(2⁸)[u] / (u² + u + 0x20)`, elements `a = a_0 + a_1·u` (`a_0, a_1 ∈ GF(2⁸)`), primitive generator `g_16 = 0x0104` (order `65,535`). Multiplying `(a_0 + a_1·u)(w_0 + w_1·u)` via Karatsuba uses **`3` byte-multiplies** (`p_0 = a_0·w_0`, `p_1 = a_1·(0x20·w_1)`, `p_2 = (a_0 ⊕ a_1)(w_0 ⊕ w_1)` -> `(p_0 ⊕ p_1) + (p_0 ⊕ p_2)·u`) instead of `4`!
3. **Rung 3 — 32-bit field `GF(2³²)`:** `GF(2¹⁶)[v] / (v² + v + 0x2000)` (`0x2000 = 0x20·u`, `Tr_{GF(2¹⁶)/F_2}(0x2000) = 1`), elements `A = A_0 + A_1·v = (b_0 + b_1·u) + (b_2 + b_3·u)·v`. Applying 3-way Karatsuba at both tower levels multiplies two `GF(2³²)` elements in **`3 × 3 = 9` byte-multiplies per `4 B`** instead of `16` (`2.25` byte-muls/B vs `4.0`)!
4. **Why `[p0, p2, p1, p3]` Planar Quarter-Slices Require Zero Byte Transposes:**
   Notice what happens when you scale a `GF(2³²)` symbol `A = A_0 + A_1·v` by a subfield multiplier `k ∈ GF(2¹⁶)` (such as every General rolling coefficient!):

```text
k * (A_0 + A_1 * v)  =  (k * A_0)  +  (k * A_1) * v     (no v^2 reduction needed!).
```

   Both `A_0 = b_0 + b_1·u` and `A_1 = b_2 + b_3·u` undergo the **exact same `GF(2¹⁶)` multiply by `k = w_0 + w_1·u`**. By storing a `4P`-byte coded buffer in quarter-slice order **`[p0 (b_0) | p2 (b_2) | p1 (b_1) | p3 (b_3)]`** (`p2` *before* `p1`!):
   - **`GF(2⁸)` scale (`4` byte-muls / `4 B`; `0` for pure XOR):** `1` contiguous `4P`-byte SIMD sweep across `[p0..p3]`.
   - **`GF(2¹⁶)` scale (`6` byte-muls / `4 B`):** `lo = [p0 | p2]` (`2P` contiguous `u`-low bytes) and `hi = [p1 | p3]` (`2P` contiguous `u`-high bytes) run in **`1` contiguous `2P`-byte Karatsuba call** with zero byte shuffling!
   - **`GF(2³²)` scale (`9` byte-muls / `4 B`):** 2-level Karatsuba across the four `P`-byte slices `p0, p2, p1, p3`.
   - *Worked `8 B` planar hex trace (`P = 2`, `verify_doc_examples.py` Example `(f)`):* Planar buffer `[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0]` represents the two `GF(2³²)` symbols `0xde569a12` and `0xf078bc34`. Scaling in place by `0x53 ∈ GF(2⁸)`, `0x7b53 ∈ GF(2¹⁶)`, and `0xc398e5b6 ∈ GF(2³²)` yields `[0xff, 0xba, 0xd7, 0x30, 0xaf, 0xea, 0x87, 0x60]`, `[0x66, 0xa1, 0xc1, 0x32, 0x1b, 0x5e, 0x33, 0xd4]`, and `[0x08, 0x5a, 0x7b, 0x58, 0xb5, 0x47, 0x79, 0xc4]`, matching scalar tower multiplication bit-for-bit.
5. **Single-Instruction x86 GFNI & Per-TU ARM64/WASM SIMD Isolation:**
   - On `AVX-512+GFNI` and `AVX2+GFNI`, `gf8_affine_matrix(c)` packs `gf8_mul(c, 1 << k)` into column `k` (row `i` in byte `7 - i`), executing `64` or `32` exact `0x11D` byte multiplies in **one `VGF2P8AFFINEQB(x, M, 0)` instruction** (`65,536 / 65,536` byte pairs verified).
   - Non-GFNI x86 (`AVX-512`, `AVX2`, `AVX-128`, `SSSE3`) and `WASM SIMD128` use hoisted 16-entry low/high split-nibble `PSHUFB` / `i8x16.swizzle` tables; baseline `ARMv8.0-A` NEON accumulates carry-less `vmull_p8` products reduced via split-nibble `vtbl` (`0` `+crypto` leaks in baseline TUs, upgrading 3-way XORs to `veor3q_u8` on `ARMv8.2-A+SHA3`).

---

## 7. Per-Operation Complexity, Crossovers & Library Selection Guide

### 7.1 Honest Per-Operation Complexity & Memory Traffic (`S`-Byte Coded Slot, Window `W`, Active Erasures `e`)

| Operation | General Rolling (`64 <= W <= 16,384`) | General Cauchy (`SERVAL_TAIL` or `W < 64`) | Tiny `T32` (`S <= 64 B, W <= 128`) | Priority `UEP` (`W <= 256, q_wire`) |
| :--- | :--- | :--- | :--- | :--- |
| **`add_source` & eviction** | `O(S)`: `SlideExact` updates `1` ring slot + `3` XOR buckets + `4` odd moments (`4` byte-muls/B on Tier 0, `6` on Tiers 1–2; **`0` background bank scans**) | `O(S)` ring copy (`0` field muls when `W < 64`) | `O(64 B)` sentinel pack + ring write (`0` field muls) | `O(3 + L_pkt)` planar write + tail zero (`0` field muls) |
| **`emit_repair`** | **`O(T_tier · S)`** (`10` summary slots on Tier 0, `22` on Tier 1, `28` on Tier 2 — **independent of `W`!**) | `O(w_r · S)` (`2.25` byte-muls/B across `w_r <= W` slots; L1D strip-mined in batch) | `O(w_r · 64 B)` (`100–110 ns` `p50` at `W = 64`) | `O(\|S_r\| · u · q_wire)` (`0` muls on Row `0`; `1` mul/B in `GF(2⁸)`) |
| **Decoder known cancellation** | **Amortized:** `O((1 + \|K_prev △ K_I\| + T_tier) · S)` via sym-diff cache; **Worst-case jump:** `O(\|K_I\| · S)` cache rebuild | `O(\|K_I\| · S)` (`2.25` byte-muls/B) | `O(\|K_I\| · 64 B)` (`160 ns` 1-hole ingest `p50`) | `O(\|S_r ∩ K\| · u · q_wire)` |
| **Decoder matrix solve (`e` losses)** | `1`-hole: `O(S)`; Incremental RREF: `O(e²)` scalar + `O(e · S)`/row (`B = 8` panels); Pure-Cauchy burst (`e >= 32`): **Schechter `O(e² + e² · S)`** | Same `M2-DEC` solver + Schechter `O(e²)` burst fastpath | Joint `GF(2³²)` (`64 B`) + `F₂` flag (`8` bits/rep) RREF (`e <= U <= 128`) | 2-Stage `H`-First Schur RREF in `GF(2⁸)` / `GF(2¹⁶)` / promoted `GF(2³²)` |
| **Preallocated RAM (`serval_plan`)** | Enc: `(W + crt_slots + 5)·S`; Dec: `O(4·U·V + (W + J + U + Q + C_cache)·S)` (`0.21 + 1.14 MiB` at `W=128, S=1408`) | Same (`crt_slots = 0` when `W < 64`) | **`29.56 KiB`** total (`4.44 + 25.13 KiB`) at `W = 64`; `40.06 KiB` at `W = 128` | **`164.8 + 401.3 KiB`** (`U=32, J=16`) or `459.8 KiB` (`U=64, J=32`) at `W=128, S=1200` |

### 7.2 Honest Crossovers — When Rolling Summaries Do NOT Beat Direct Coding

Rolling CRT + odd-moment summaries are a deliberate engineering tradeoff, **not** a free lunch in every regime:
1. **Small windows (`W < 64`):** Updating `3` CRT buckets and `4` moments on every source packet costs more memory traffic than scanning a small window on repair emission — which is why Serval 3.0.0 automatically disables rolling summaries for `1 <= W <= 63` and uses direct `GF(2³²)` Cauchy!
2. **Ultra-low repair cadences on modest windows (e.g., `< 1–2%` repair rate at `W = 64..128`):** `SlideExact` pays a small fixed per-source maintenance tax (`4` byte-muls/B on Tier 0, `6` on Tiers 1–2) on *every* `add_source` so that `emit_repair` stays sub-microsecond (`351–631 ns`). If a link emits only `1` repair every `200` source packets at `W = 64`, direct on-demand Cauchy encoding does less total work across those `200` packets than maintaining rolling summaries. Rolling summaries win decisively as `W` grows (`W = 128..16,384`) or repair cadence is `>= 5%` (`1:20` to `1:4`), where `emit_repair` drops from `3–13 µs` (`Siamese`) down to `0.35–1.05 µs`.
3. **Matched-`AVX2` (non-GFNI) short-window uniform decode (`W <= 192`, bursts `<= 255`):** Because `M2-DEC` solves in `GF(2³²)` (`2.25` byte-muls/B) to support `W <= 16,384` and unlimited `SERVAL_TAIL` Cauchy bursts without field promotion stalls, pure `1`-byte `GF(2⁸)` decoders (`Siamese` `9.57 GB/s`, `CauchyCaterpillar` `9.09 GB/s`) outpace `AVX2`-only `M2-DEC` (`6.33 GB/s`) at `W = 128, 5%` loss on older CPUs lacking `GFNI`, whereas Serval leads across all `AVX-512+GFNI` benchmarks (`10.10 GB/s`) and matched-`AVX2` wide windows (`W = 4,096`: `3.10` vs `2.44 GB/s`).

### 7.3 Candid Library Selection Guide

| Workload & Constraints | Recommended Library | Why |
| :--- | :--- | :--- |
| **Live streaming packets (`VoIP`, `1080p60` video, SFU relays, gaming, QUIC/UDP tunnels, `W = 1..16,384`)** | **Serval 3.0.0 (this library)** | Zero block-buffering delay, sub-µs rolling emit (`W >= 64`), exact-MDS `SERVAL_TAIL` Cauchy overflow, `67 B` `T32` tiny framing, and unpadded 3-tier Priority video with `H`-first Schur recovery. |
| **Rateless delivery of a finite file, firmware image, or large keyframe blob (`K = 2..64,000` packets)** | **[`catid/wirehair`](https://github.com/catid/wirehair)** | Purpose-built `O(N)` fountain code recovering a fixed `K`-packet object from any `~K` packets (`+0.014` packets average overhead) with minimal memory. |
| **Fixed-rate `(K, R)` storage stripes, RAID/erasure blobs, or silent byte-corruption healing** | **[`catid/cheetah`](https://github.com/catid/cheetah)** | Exact MDS Reed–Solomon block transforms (`LCH-FFT` over the same `0x11D` tower, `25–100 GB/s`/core) plus bounded-distance unknown-corruption location. |
| **Legacy non-GFNI `AVX2`-only short-window (`W <= 192` or burst `<= 255`) equal-priority decode** | **[`catid/siamese`](https://github.com/catid/siamese)** / **[`CauchyCaterpillar`](https://github.com/catid/CauchyCaterpillar)** | `1`-byte `GF(2⁸)` row ops give higher `AVX2`-only short-window uniform decode goodput when `W <= 192..1,024`, bursts never exceed `255`, and 3-tier UEP / `67 B` tiny framing are unneeded. |
| **Standards-mandated IETF RFC 8681 wire interoperability** | **[`irtf-nwcrg/swif-codec`](https://github.com/irtf-nwcrg/swif-codec)** | Reference implementation of the IETF RFC 8681 sliding-window RLC wire header format. |
