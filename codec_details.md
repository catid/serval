# How Serval recovers missing packets

[Architecture](#architecture-and-core-innovations) · [Try it by hand](#1-recover-two-packets-by-hand) · [General](#2-general-mode) · [Decoder](#3-how-the-decoder-uses-a-repair) · [Tiny](#4-tiny-mode) · [Priority](#5-priority-mode) · [Byte layout](#6-how-the-bytes-fit-together) · [Costs](#7-what-each-operation-costs)

## Architecture and core innovations

Serval is a zero-allocation causal sliding-window forward error correction (FEC) engine built over the Artin–Schreier field tower `GF(2⁸) ⊂ GF(2¹⁶) ⊂ GF(2³²)` (`GF(2⁸) = F₂[x] / (x⁸ + x⁴ + x³ + x² + 1)` with modulus `0x11D`, `GF(2¹⁶) = GF(2⁸)[u] / (u² + u + 0x20)`, and `GF(2³²) = GF(2¹⁶)[v] / (v² + v + 0x2000)` in [tower.hpp](src/internal/core/tower.hpp)). Payloads are stored in `[0, 2, 1, 3]` four-quarter planar byte order so a single resting buffer supports `GF(2⁸)`, `GF(2¹⁶)` (`3`-multiply Karatsuba over low/high halves), and `GF(2³²)` (`9`-multiply nested Karatsuba across four planes) without repacking. Stream configuration selects one of three wire-specialized modes at initialization ([serval_c.cpp](src/serval_c.cpp)):

![General sends rolling R4 or direct Cauchy repairs to M2-DEC. Tiny uses T32 to protect lengths as well as data. Priority gives important packets more chances to recover.](docs/diagrams/serval_architecture_end_to_end.svg)

| Mode & Wire Header | Window `W` & Max Payload | Encoder Construction | Incremental Solver | Per-Source & Per-Repair Payload Complexity (`S` = body bytes, `w ≤ W` = active window, `e` = active erasures) | Primary Implementation |
| --- | --- | --- | --- | --- | --- |
| **General** (`8 B`: `1b` type + `32b` `E` + `31b` row ID) | `1–16,384` pkts, `≤ 65,536 B` | **Hybrid Rolling `R4`** (`W ≥ 64`, `≤ 4` rows/endpoint over `GF(2¹⁶)`) + **`GF(2³²)` Cauchy** overflow/tail (`W < 64` or `SERVAL_TAIL`) | **`M2-DEC`** incremental RREF over `GF(2³²)` with known-summary reuse, subfield narrowing, and expired-column projection | Source ingest: `O(S)` (`3` bucket XORs + `4` `GF(2¹⁶)` moment updates); Rolling emit: **`10 / 22 / 28 × S`** reads (independent of `W`); Cauchy emit: `O(w · S)`; Decode row: `O(e² + e · S)` | [r4_stream.cpp](src/internal/v2_stream/r4_stream.cpp), [m2_dec.cpp](src/internal/v2_stream/m2_dec.cpp) |
| **Tiny (`T32`)** (`2 B` hdr + `64 B` body + `1 B` flag = **`67 B`**) | `1–128` pkts, `≤ 64 B` | `0x01`-delimited `64 B` body weighted by `1 / (0x80000000 ⊕ z)` in `GF(2³²)` + `1b` full-length flag weighted by `1 / (0x80 ⊕ z)` in `GF(2⁸)` | Decoupled `GF(2³²)` body RREF + `GF(2⁸)` binary-flag solver (`1 / (0x80000000 ⊕ z)` closed-form `e = 1` fastpath) | Emit: `O(w)` `64 B` SIMD body MACs + `1 B` flag dot product; guaranteed full body rank on all `30` matchable `1..3`-loss sliding-window staircases | [t32_stream.cpp](src/internal/v2_stream/t32_stream.cpp) |
| **Priority (`UEP`)** (`20 B` CRC-16 support hdr + length-trimmed body) | `16–256` pkts, `≤ 16,383 B` | 3-tier (`HIGH`, `MED`, `LOW`) rotating nested scopes (`HIGH_ONLY`, `HIGH_MED`, `ALL`) using width-`128` `GF(2⁸)` projective banks (`PRIORITY_8`) + `GF(2¹⁶)`/`GF(2³²)` promotion or `GF(2¹⁶)` Cauchy (`PRIORITY_16`) | Tier-ordered **Schur-complement** RREF pivoting `MED`/`LOW` columns first so `HIGH` rows isolate early | Emit: `O(support_size · L_max)` trimmed to longest included packet; recovers `h` missing `HIGH` packets whenever `rank(G) − rank(G_other) = h` | [uep_stream.cpp](src/internal/v2_stream/uep_stream.cpp) |

- **Sub-linear `O(1)`-summary rolling encoding (`R4`, [r4_stream.cpp](src/internal/v2_stream/r4_stream.cpp)).** Scanning a full `W = 16,384` window for every repair would cost `O(W · S)` memory bandwidth. For `W ≥ 64`, `R4` maintains three pairwise-coprime Chinese Remainder Theorem (CRT) XOR bucket banks (`{7,8,9}` for `W ≤ 128`, `{15,16,17}` for `W ≤ 255`, `{63,64,65}` for `W ≤ 2,048`, `{127,128,129}` for `W ≤ 16,384`) plus four `GF(2¹⁶)` odd-power moment accumulators `M_j = ∑ y_s^(2j+1) · D_s` for `j ∈ {0,1,2,3}` (`y_s = 1 + (s mod M)`). In characteristic `2`, Frobenius squaring collapses even moments (`y²` depends linearly on `y` modulo polynomial relations in multi-bucket kernels), whereas odd powers `{1, 3, 5, 7}` factor as `y · [1, y², y⁴, y⁶]`—a scaled Vandermonde system over distinct nonzero squares `y_s²` that breaks 4-cycle parity traps annihilating all three CRT bucket banks simultaneously. Sliding the window cancels the expiring packet `s − W` using the exact entry weight `y_(s−W)^(2j+1)` without rescaling surviving packets, and each rolling repair mixes only `2`, `6`, or `8` buckets per bank plus the `4` moments (`10`, `22`, or `28` packet-sized summaries total).
- **Rank-ceiling escape via deterministic `GF(2³²)` Cauchy overflow/tail ([r4_stream.cpp](src/internal/v2_stream/r4_stream.cpp)).** At a static endpoint `E`, `B` total buckets across three CRT groups satisfy two group-sum parity dependencies, capping the span of all possible rolling rows at `B + 4 − 2` independent equations (`26` at `W = 128`). General mode therefore bounds rolling emissions to `min(4, E, W)` per endpoint and switches seamlessly to direct `GF(2³²)` Cauchy rows with disjoint row/column poles `C_(k,s) = 1 / ((0x80000000 | k) ⊕ (s & 0x7fffffff))` on overflow, on `W < 64`, or immediately upon `SERVAL_TAIL`, providing a strict fixed-window MDS guarantee (`any e` distinct Cauchy rows recover `e` losses).
- **Incremental tower RREF, expired-column projection, and summary-cached cancellation (`M2-DEC`, [m2_dec.cpp](src/internal/v2_stream/m2_dec.cpp)).** Because `GF(2¹⁶)` embeds canonically as a subfield of `GF(2³²)` under the `[0, 2, 1, 3]` planar layout, `M2-DEC` ingests both `GF(2¹⁶)` rolling rows and `GF(2³²)` Cauchy rows into one incremental reduced row echelon form (RREF) matrix without re-inverting from scratch as repairs or late originals arrive. Known-packet cancellation reuses cached bucket/moment summaries across consecutive rolling rows at the same receiver state, while pivot reduction and back-substitution narrow vector arithmetic dynamically to `GF(2)`, `GF(2⁸)`, or `GF(2¹⁶)` whenever the bitwise OR of active `GF(2³²)` multipliers clears upper bit planes (`batch_matmul_gf32_1dst` / `batch_matmul_gf32_1src`). When an unsolved sequence expires below the reorder horizon, `project_expired_below` eliminates its column via a surviving pivot rather than zeroing or dropping coupled rows—preserving exact affine constraints among remaining in-window unknowns. For idle fixed-window bursts of `e ≥ 32` Cauchy losses, `M2-DEC` switches to Schechter's `O(e²)` closed-form Cauchy inverse.
- **Causal-staircase `GF(2³²)` shifted Cauchy & length-flag separation (`T32`, [t32_stream.cpp](src/internal/v2_stream/t32_stream.cpp)).** Over `GF(2⁸)`, sliding-window zeroing of a Cauchy matrix creates singular `2 × 2` and `3 × 3` staircase minors. `T32` lifts the `7`-bit index `z = r ⊕ (s mod P)` (`P ∈ {64, 128}`) into `GF(2³²)` via the degree-4 extension shift `1 / (0x80000000 ⊕ z)`, whose trace mismatch keeps every one of the `1 + 4 + 25 = 30` matchable causal-staircase minors of `1..3` missing bodies nonsingular. Short payloads append `0x0100…` inside the `64 B` body while a separate `1 B` `GF(2⁸)` Cauchy equation (`1 / (0x80 ⊕ z)`) carries `1`-bit full-length flags, distinguishing arbitrary `64 B` binary payloads from `0x01`-padded short frames in a fixed `67 B` packet.
- **Sharp width-`128` byte-field UEP banks & Schur-complement early `HIGH` recovery ([uep_stream.cpp](src/internal/v2_stream/uep_stream.cpp)).** In `PRIORITY_8` (`W ≤ 128`), nested tier scopes draw from 3-row byte banks `[1, z, z²]` (two broad rows, one masked `HIGH` row) with `z_s = 1 / (0xC0 ⊕ (s mod 128))`. Keeping source labels `< 128` forces bit `7` of every `z_s⁻¹` to `1`, so the critical `3 × 3` mixed minor factor `z_A⁻¹ ⊕ z_B⁻¹ ⊕ z_C⁻¹` has bit `7` set (`1 ⊕ 1 ⊕ 1 = 1`) and never vanishes; `W = 128` is the exact projective-line `P¹(GF(256))` ceiling for two all-one/broad rows plus an arbitrary masked row over `GF(2⁸)`. On mixed-scope rows, the solver pivots `MED`/`LOW` columns before `HIGH` columns to form the Schur complement in place, delivering all `h` missing `HIGH` packets as soon as `rank(G) − rank(G_other) = h` even while `MED`/`LOW` unknowns remain underdetermined, and trimming wire repairs to `20 B` plus the longest included packet.

*The sections below walk through the same mechanics step by step with small numerical examples; skip them if the summary above is already clear.*

---

## 1. Recover two packets by hand

Look at one byte from each packet. We’ll write bytes in hexadecimal and count packets and lengths in decimal.

| Sequence | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Packet | A | B | C | D |
| Sender has | `11` | `22` | `33` | `44` |
| Receiver has | `11` | **?** | **?** | `44` |

We’ll choose simple weights for this calculation. Later we’ll run [the same loss on the wire](#the-same-loss-on-the-wire) with Serval’s own weights.

**Repair 1** is the XOR of all four bytes, `11 ⊕ 22 ⊕ 33 ⊕ 44 = 44`. XORing a value with itself gives zero. The receiver can remove A and D by XORing them in again.

```text
B ⊕ C  =  44 ⊕ 11 ⊕ 44  =  11
```

If C arrived now, we’d have `B = 11 ⊕ 33 = 22`. While both are missing, `22 ⊕ 33` and `00 ⊕ 11` fit equally well.

**Repair 2** multiplies A, B, C and D by `1`, `2`, `3` and `4` before XORing. In Serval’s byte field, addition is XOR and `3·C` means `2·C ⊕ C`. The weighted sum is `0d`.

```text
                   Remove A and D             What remains
Repair 1           44 ⊕ 11 ⊕ 44 = 11             B ⊕   C = 11
Repair 2           0d ⊕ 11 ⊕ 0d = 11           2·B ⊕ 3·C = 11
```

Both right sides happen to be `11`. **The weights make the equations independent.** Double the first equation and XOR it into the second.

```text
Twice the first      2·B ⊕ 2·C = 22
The second           2·B ⊕ 3·C = 11
                     ──────────────
XOR the two                  C = 33
Substitute back              B = 11 ⊕ 33 = 22
```

Both copies of `2·B` cancel, and `2·C ⊕ 3·C` leaves one C. Serval repeats the same operations across the packet, working with field elements of one, two or four bytes.

<details>
<summary>Why is four times 44 equal to 0d?</summary>

The byte field `GF(2⁸)` has 256 values. Addition and subtraction are both XOR. You can divide by any nonzero weight.

To double a byte, shift it left one bit. If the high bit spills out, XOR the result with `0x11d` to bring it back to eight bits. Doubling `44` gives `88`, then doubling again gives `110 ⊕ 11d = 0d`.

```text
1·11 ⊕ 2·22 ⊕ 3·33 ⊕ 4·44 = 11 ⊕ 44 ⊕ 55 ⊕ 0d = 0d
```

The [field arithmetic](src/internal/core/tower.hpp) extends these same cancellation rules to 16-bit and 32-bit values.

</details>

### Which packets can a repair cover?

A **window** holds up to `W` recent originals, also called source packets. The **endpoint** `E` is the next sequence number the sender will assign. A full-window repair covers `max(0, E − W)` through `E − 1`.

```text
W = 64     Packets inside the brackets can contribute
E =  4     [ 0   1   2   3 ]                         starting up
E = 64     [ 0   1   2   3   ···   62   63 ]         full
E = 65       0 [ 1   2   3   ···   62   63   64 ]    slides by one
             ↑
           leaves
```

At `E = 4`, the encoder can already protect packets 0–3. At `E = 65`, new repairs can no longer include packet 0. The decoder can still use [earlier equations](#what-survives-when-a-packet-expires) it kept.

### Which mode runs?

Both peers agree on the window, maximum payload, mode, framing, epoch and seed. [Mode selection](src/serval_c.cpp) with `SERVAL_MODE_AUTO` uses the **configured limits**. A short packet in a large-packet stream leaves the mode unchanged.

| Mode | How to select it | Window | Maximum payload |
| --- | --- | ---: | ---: |
| [General](#2-general-mode) | Explicitly, or AUTO above either Tiny limit | 1–16,384 | 65,536 B |
| [Tiny](#4-tiny-mode) | Explicitly, or AUTO within both Tiny limits | 1–128 | 64 B |
| [Priority](#5-priority-mode) | Request Priority and supply each original’s tier | 16–256 | 16,383 B |

Zero-initialized settings give you General with a 128-packet window, a 1,408-byte maximum and variable lengths. A variable-length payload may be empty. Fixed-size originals must fill the configured maximum.

## 2. General mode

How much data does the sender read for one repair? At `W = 1,024` with fixed 1,408-byte packets, scanning a full window means reading **1,441,792 bytes**. A rolling repair reads **22 packet-sized summaries**, or **30,976 bytes**.

The **R4** encoder does part of the work as packets arrive. For `W ≥ 64` it maintains two kinds of running sums, **buckets** and **moments**. A ring buffer holds the originals for [direct Cauchy repairs](#when-does-general-switch-to-cauchy-repairs).

### What happens when the window slides?

A **bucket** holds the XOR of every packet assigned to it. There are three groups of buckets. In a group of size `m`, sequence `s` goes to bucket `s % m`, the remainder after division by `m`.

Keep `W = 1,024` and slide the window by one. In the diagram, `⊕=` means “XOR into the running sum.” That same operation both adds a new contribution and cancels an old one.

![Packet 0 cancels out of buckets 0, 0, 0 and four moments. Packet 1,024 enters buckets 16, 0, 49 and those same moments. A rolling repair selects six buckets per group plus all four moments.](docs/diagrams/sliding_window_summaries.svg)

In the middle group, packet 0 (`X`) and packet 1,024 (`Y`) both land in bucket 0. Let `K` be the XOR of packets 64, 128, …, 960 that stay there.

```text
                         Bucket 0          One byte with X = 11, K = 22, Y = 44
Before                   X ⊕ K             11 ⊕ 22 = 33
Packet 0 leaves          X ⊕ K ⊕ X = K     33 ⊕ 11 = 22
Packet 1,024 enters      K ⊕ Y             22 ⊕ 44 = 66
```

Packets 0 and 64 share a bucket in the middle group. The other two groups separate them.

How long before two packets share **all three** buckets? The sizes are pairwise coprime, so by the Chinese remainder theorem (CRT) the address repeats after `63 × 64 × 65 = 262,080` packets.

### Why keep four more sums?

Even distinct bucket addresses can hide a change to several packets at once. A **moment** gives each packet its own weight before XORing. The four moments use the same label `y` raised to powers `1, 3, 5, 7`.

The label belongs to the **sequence number**. For `64 ≤ W ≤ 255` use `1 + (s % 255)`, and for larger windows use `1 + (s % 65535)`. In the diagram the labels of X and Y are therefore 1 and 1,025.

For packets 0–3 the labels are 1, 2, 3 and 4. The first moment is exactly the weighted sum from section 1, `0d`. The other three are `d0`, `c8` and `f8`.

```text
For a packet X at sequence s with label y
    For each group of size m     bucket[m][s % m]  ⊕= X
    For p in {1, 3, 5, 7}        moment[p]         ⊕= yᵖ · X
```

At startup update only the incoming packet, then update both edges on each slide. The outgoing packet gets exactly the weight it had on entry, so its contribution cancels in every moment. No surviving packet needs a new weight.

<details>
<summary>See four losses that fool all three groups</summary>

Take a smaller window, `W = 128`, with groups of 7, 8 and 9. Look at packets 0, 28, 36 and 64.

| Bucket index | Packet 0 | Packet 28 | Packet 36 | Packet 64 |
| --- | ---: | ---: | ---: | ---: |
| Sequence modulo 7 | 0 | 0 | 1 | 1 |
| Sequence modulo 8 | 0 | 4 | 4 | 0 |
| Sequence modulo 9 | 0 | 1 | 0 | 1 |

Every occupied bucket sees exactly two of these packets. XOR the same change into all four packets and it cancels in every bucket.

The four moment weights are `y · [1, y², (y²)², (y²)³]`. The labels are nonzero and their squares are distinct, giving a [scaled Vandermonde matrix](docs/math/02-general-and-tiny.md#23-why-four-odd-powers). The four **stored** moments distinguish these packets, but each **transmitted** repair gives just one combination.

</details>

### How does a repair use the summaries?

The encoder selects a few buckets per group and all four moments. It weights them and XORs the results into a single packet-sized body. This gives one equation, also called a **row**.

| Configured window | Group sizes | Picks per group | Inputs to one rolling row |
| --- | --- | ---: | ---: |
| 1–63 | No buckets | — | Direct Cauchy only |
| 64–128 | 7, 8, 9 | 2 | 6 + 4 = **10** |
| 129–255 | 15, 16, 17 | 2 | 6 + 4 = **10** |
| 256–2,048 | 63, 64, 65 | 6 | 18 + 4 = **22** |
| 2,049–16,384 | 127, 128, 129 | 8 | 24 + 4 = **28** |

How can the decoder use this row without seeing the buckets? Multiplication distributes over XOR. If a bucket holds `A ⊕ B`, multiplying it by `a` puts both `a·A` and `a·B` into the repair.

The packet’s **coefficient** is the XOR of its selected bucket weights and the four products `moment weight × yᵖ`. Both peers can reproduce it from the window size, seed, epoch, row number and packet sequence. Only the header and result travel over the wire.

<details>
<summary>Check the rolling row against a direct scan</summary>

Use General with `W = 64`, fixed four-byte packets, epoch 1 and seed bytes `00` through `1f` in order. For packet `s`, put the low byte of `0x37 × s + 0xa5` at offset 0 and the low byte of `0x5d × s + 0x19` at offset 2. Set the other two bytes to zero.

Row 0 picks buckets 0 and 2 in the group of seven, 0 and 3 in the group of eight, and 0 and 5 in the group of nine. Packet 0 belongs to all three selected zero buckets. Since its label is 1, each power is also 1.

```text
Three bucket weights       Four moment weights          Packet 0 coefficient
17 ⊕ df ⊕ 9b          ⊕    c6e8 ⊕ c03f ⊕ 897e ⊕ ed9d   = 6267
```

Apply the [coefficient rule](docs/math/02-general-and-tiny.md#how-do-we-reproduce-a-row) to every packet and compare the result with the encoder’s summaries. Then add packet 64 and try again.

| Packet range | Rolling row | Body from summaries | Body from a direct scan |
| --- | ---: | --- | --- |
| 0–63 | 0 | `c8 00 2f 00` | `c8 00 2f 00` |
| 1–64 | 1 | `06 00 f4 00` | `06 00 f4 00` |

Example (b) in the [verification script](scripts/verify_doc_examples.py) prints the corresponding 16-bit values `0x2fc8` and `0xf406`.

</details>

### When does General switch to Cauchy repairs?

Hold the window still and every rolling row draws from the same summaries. At `W = 128` there are 24 buckets and four moments. Why can those 28 summaries give at most **26 independent equations**?

XOR all the buckets in any group and you get every packet exactly once. The three group totals are identical, so two are redundant.

General switches well before that ceiling. A **Cauchy repair** reads the originals directly with deterministic weights in `GF(2³²)`. The sender can make the switch without any loss reports from the receiver.

- **Normal requests** share up to `min(4, E, W)` rolling rows per endpoint for `W ≥ 64`. Both `SERVAL_NORMAL` and `SERVAL_ALL` count. Overflow requests use Cauchy.
- **Small windows** (`W < 64`) use Cauchy from the first repair.
- **A successful `SERVAL_TAIL` request** starts Cauchy immediately and keeps it active until the sender adds another source.

![A fresh General stream at W = 64 sends two rolling rows at endpoint 2, four at endpoint 4, and goes directly to Cauchy on a tail request. New sources renew the allowance while row numbers continue.](docs/diagrams/general_repair_schedule.svg)

Adding a source renews the rolling allowance as long as rolling row numbers remain. The two row counters advance independently. That’s why the diagram resumes with `R7` at endpoint 6.

**Why choose the tail early?** On one fixed window with `e` losses and all other packets known, **any e distinct Cauchy rows** determine the missing packets. This is the maximum distance separable (MDS) guarantee.

For two losses, one rolling row and one Cauchy row [can be dependent](docs/FUNDAMENTAL_ALGORITHMS.md#3-do-a-rolling-row-and-a-cauchy-row-make-a-good-pair). If you need the guarantee for a final burst, [start with the tail](docs/USAGE.md#how-do-i-repair-a-final-burst) and allow enough decoder space for the losses.

<details>
<summary>How does the header identify the row, and why does the guarantee hold?</summary>

Read the [eight-byte header](code_math.md#general) as a big-endian integer. From the high bit down it holds a type bit (0 rolling, 1 Cauchy), the low 32 bits of `E` and a 31-bit row number.

Rolling row numbers run out after 2³¹ emissions. The separate Cauchy counter advances modulo 2³¹ across endpoints. A single endpoint allows at most 2³¹ Cauchy emissions.

For Cauchy row `k`, set `x = 0x80000000 OR k`. For packet `s`, let `y` be its low 31 bits. The weight is `1 / (x ⊕ y)` in `GF(2³²)`.

The high bits differ, so the denominator is nonzero. The row labels are distinct, and so are the packet labels within one window. The [Cauchy determinant](docs/math/02-general-and-tiny.md#24-when-do-e-repairs-guarantee-recovery-of-e-losses) then makes every square selection of rows and columns invertible.

For `64 ≤ W ≤ 255`, each rolling row gives every covered packet a nonzero coefficient, enough for one loss. For larger windows a coefficient [can be zero](docs/math/02-general-and-tiny.md#a-packet-with-zero-weight). The four-row allowance does not guarantee four independent equations.

</details>

## 3. How the decoder uses a repair

The General decoder, **M2-DEC**, gives each missing packet a column. Each useful repair adds a row. A late original can finish the solve just as a new repair can.

### Watch one row unlock another

Take the four bytes from section 1. D is already here when A arrives, followed by our two hand-picked repairs. Each line below shows four weights and a result, with a zero wherever a packet drops out.

![With A and D known, the first row leaves B XOR C equal to 11. The second isolates C as 33. Clearing C from the first gives B as 22. If A never arrives, eliminating its column preserves a relation between B and C.](docs/diagrams/m2_dec_incremental_rref.svg)

Choose B as the **pivot** in the first repair. Its weight is 1, so we can use this row to clear B from the second repair. That isolates C, and substituting C back gives B.

M2-DEC can choose a different pivot order. The rule for **reduced row echelon form** (RREF) stays the same. Reduce each incoming equation against saved pivots, scale any new pivot to 1 and clear its column from the other rows.

| After reduction | What the decoder learns |
| --- | --- |
| No unknowns, zero result | The equation was redundant. |
| No unknowns, nonzero result | The equation contradicts what’s known. |
| One nonzero coefficient | Divide by it to recover that packet. |
| Several nonzero coefficients | Keep the relation. An original or another row can unlock it. |

The number of independent rows is the **rank**. A new row helps only if it increases the rank of the equations about the missing packets.

Rolling and Cauchy rows can share a solver because the rolling field `GF(2¹⁶)` sits inside the Cauchy field `GF(2³²)`. For rolling repairs, the decoder can [reuse summaries of known packets](docs/ALGORITHMIC_OPTIMIZATIONS.md) to cancel their contributions.

### What survives when a packet expires?

The decoder retains equations beyond the sender’s window to allow for reordering. Now follow the bottom of the diagram with **only D known**. When A gets too old to keep, XOR the two equations to make its column zero.

```text
   A ⊕   B ⊕   C = 00
   A ⊕ 2·B ⊕ 3·C = 00
   ──────────────────
       3·B ⊕ 2·C = 00
```

The zero on the right still tells us something. We know `3·B = 2·C`. If `C = 33` arrives later, `2·33 = 66`, so `B = 66 / 3 = 22`.

Erasing the A column would silently assume `A = 00`. Throwing away both rows would lose the relation. **Projection** keeps exactly the pairs of B and C that work for some value of A.

The decoder’s `project_expired_below` uses one row to clear the expiring column from all the others, then releases that row. If A is already a pivot, its column is clear everywhere else and the decoder can release its row immediately.

### The same loss on the wire

Run the [Quick Start](README.md#quick-start) with `SERVAL_MODE_GENERAL`, `W = 64`, `SERVAL_FIXED_SIZE`, `max_packet_bytes = 4`, epoch 0 and a zero seed. AUTO would choose Tiny here.

Give each example byte three trailing zeros. Deliver only packets 0 and 3 to the decoder. Request two normal repairs at endpoint 4.

| Repair | Eight-byte header | Four-byte body | Decoder state after ingest |
| --- | --- | --- | --- |
| First | `00 00 00 02 00 00 00 00` | `7d 00 0a 00` | 2 variables, 1 pivot |
| Second | `00 00 00 02 00 00 00 01` | `85 00 fa 00` | 0 variables, 2 packets queued |

The receiver pops packet 1, `22 00 00 00`, then packet 2, `33 00 00 00`. If packet 2 arrives on its own after the first repair, the decoder can recover packet 1 immediately.

<details>
<summary>Follow the actual coefficients</summary>

In the [four-byte layout](#6-how-the-bytes-fit-together), offsets 0 and 2 form one 16-bit field element. In the first repair that gives `0x0a7d`. The other element is zero.

Cancel the contributions from A and D in each row. These are the same operations as in section 1, now with 16-bit weights.

```text
Repair 1    0a7d ⊕ bca6 ⊕ 3227 = 84fc      e079·B ⊕ 6dd2·C = 84fc
Repair 2    fa85 ⊕ d7fc ⊕ 0b4b = 2632      1eae·B ⊕ 5910·C = 2632
```

Elimination gives `B = 0x0022` and `C = 0x0033`.

</details>

<details>
<summary>Try retiring packet 0 with the same two wire repairs</summary>

Start a fresh decoder with the same settings and default limits. Deliver only packet 3 and both repairs. With three missing packets the decoder holds two pivots.

Feed it originals 4 through 128, then call `serval_decoder_flush()`. The receive frontier is 129. With a window of 64 and a reorder allowance of 64, flushing retires sequences below `129 − 64 − 64 = 1`.

| Check with `serval_decoder_stats()` | Variables | Pivots | Projected | Queued |
| --- | ---: | ---: | ---: | ---: |
| Before flush | 3 | 2 | 0 | 0 |
| After flush | 2 | 1 | 1 | 0 |
| After original 2 arrives | 0 | 0 | 1 | 1 |

Pop the queued packet. It’s packet 1, `22 00 00 00`. Packet 0 never arrived, yet the surviving row was enough.

</details>

## 4. Tiny mode

Tiny’s **T32** encoder always emits **67 bytes**. Two identify the repair, 64 carry a weighted combination of packet bodies and the last byte helps recover their lengths.

### How can the receiver tell where a packet ends?

Try a two-byte payload `41 00`. Trimming zeros would destroy its last byte. Tiny appends a `01` marker and fills the remaining space with zeros.

A full 64-byte payload has no room for the marker. It could even contain exactly the bytes of the padded short packet. A **full-length flag** distinguishes the two cases.

Use a fresh Tiny stream with `W = 15`, variable lengths and a 64-byte maximum. Send the short packet as sequence 0 and the full packet as sequence 1.

![A short source and a full one share the same 64 body bytes. Their flags differ. The 67-byte wire repair has header 80 02, a coded body starting with 5c and a final flag equation of 54.](docs/diagrams/t32_staircase_and_frame.svg)

The [two-byte header](code_math.md#tiny) is `80 02` for the first repair. It carries a tag, a 7-bit row label and the low byte of the endpoint. **Length information travels in the equations.**

### Cancel a real mixed-length repair

The encoder **multiplies before XORing**. At wire offset 2, the first byte of the short packet’s weighted body is `14` and the full packet contributes `48`. The repair carries `14 ⊕ 48 = 5c`.

**Lost the short packet?** Cancel the full packet’s contribution. The first body byte becomes `5c ⊕ 48 = 14` and the flag equation becomes `54 ⊕ 54 = 00`.

Undo the short packet’s weight across the body to get `41 00 01` followed by 61 zeros. The flag is zero, so scan backward to the last nonzero byte, the marker at index 2. Keep the two bytes before it, **including the trailing `00`**.

**Lost the full packet?** After cancelling the short one, the remaining flag byte `54` equals packet 1’s flag weight, so its flag is 1. Undo the body weight and keep **all 64 bytes**, including the `01` and the 61 zeros.

For fixed lengths or a maximum below 64, the decoder knows the flags in advance. With variable lengths and a maximum of 64, each repair’s last byte supplies eight binary equations. These can be dependent, so a [solved body can wait for its flag](docs/FUNDAMENTAL_ALGORITHMS.md#4-can-the-decoder-know-all-the-bytes-and-still-wait).

### What if the window moves between repairs?

Start fresh with the same settings and lose packets 0, 13 and 14. Send a repair after each of packets 13, 14 and 15. A `+` marks a covered loss and a dot means zero weight.

```text
                         Missing packet
Endpoint    Window        0    13    14
   14        0–13       [ +     +     · ]    14 hasn’t been sent yet
   15        0–14       [ +     +     + ]
   16        1–15       [ ·     +     + ]     0 has left the window
```

As the window advances, the covered columns form a **staircase**. Follow the diagonal to pair each loss with a different covering repair. Three repairs at endpoint 14 would all miss packet 14.

For **one to three missing bodies**, a matching guarantees full rank if the chosen row labels are distinct and the missing source labels are distinct. There are 1, 4 and 25 matchable patterns respectively. The length flags still need their own solve.

Give packet 0 an empty payload (marker at index 0), packet 13 the short payload and packet 14 the full payload. Give every other packet the single byte `11`.

The three repairs begin with `80 0e`, `81 0f` and `82 10` and end with `00`, `f5` and `53`, respectively. With the other originals present, the third repair recovers lengths **0, 2 and 64**.

<details>
<summary>Where do the weights come from?</summary>

Set `z = r ⊕ (s % P)` for repair label `r` and source sequence `s`. Use `P = 64` for windows up to 64 and `P = 128` otherwise. The label counter wraps modulo 128 with at most 128 repairs at one endpoint.

| Part | Weight | Row 0, packet 0 | Row 0, packet 1 |
| --- | --- | --- | --- |
| Body in `GF(2³²)` | `1 / (0x80000000 ⊕ z)` | `f3f8f3f8` | `2204cb9c` |
| Flag in `GF(2⁸)` | `1 / (0x80 ⊕ z)` | `1b` | `54` |

In the mixed-length example the first [32-bit element](#6-how-the-bytes-fit-together) of both sources is `00000041`. The two products are `e514e514` and `4a197b48`, giving low bytes `14` and `48`. To undo a single remaining body weight, multiply the residual by `0x80000000 ⊕ z`.

A fixed window with distinct labels has the Cauchy property. Cutting corners out of a byte-field Cauchy matrix can make it singular even with a valid pairing.

The [staircase proof](docs/math/02-general-and-tiny.md#26-how-does-tiny-protect-a-moving-window) shows why the 32-bit shift avoids this failure in all 30 small patterns. It gives no general guarantee for four losses across moving windows.

</details>

## 5. Priority mode

Lose part of a video reference frame and many later frames may suffer. Lose part of a disposable frame and the damage might last one frame. **Unequal error protection (UEP)** gives the reference packets more chances to recover.

Mark each original `HIGH`, `MED` or `LOW`. By default, successful normal requests rotate through three **scopes**. Each scope specifies which tiers are eligible.

```text
                        HIGH     MED     LOW
1   HIGH_ONLY         [  +        ·       ·  ]
2   HIGH_MED          [  +        +       ·  ]
3   ALL               [  +        +       +  ]
                         ─        ─       ─
Eligible in              3        2       1     of these repairs
```

Each `+` stands for a block of eligible packet columns. Look at the two zeros in the first row, shown as dots. If just one HIGH packet is missing, that row can solve it even if every MED and LOW packet is missing.

The header describes the **support**, the positions actually included. A normal request can widen an empty or fragmented selection. An explicit tier filter stays within its tiers, but only part of a fragmented set may fit the [header](code_math.md#priority).

### Recover two important packets while two others are missing

Start a fresh Priority stream with `W = 128`, a one-byte maximum, variable lengths and epoch 0. Packets 0–9 each carry `11`, are LOW and arrive safely. Lose the next four packets.

| Sequence | 10 | 11 | 12 | 13 |
| --- | --- | --- | --- | --- |
| Tier | HIGH | MED | LOW | LOW |
| Payload | `a5` | `5a` | `33` | `cc` |

Keep the endpoint at 14 and ask for three normal repairs, then an explicit `SERVAL_ALL` repair. Each has a [20-byte header](code_math.md#read-an-actual-header) and four coded bytes.

| Request and scope | First header byte | Coded body | Newly recovered |
| --- | --- | --- | --- |
| 1 · Normal, HIGH only | `b5` | `67 00 00 b5` | **10** (HIGH) |
| 2 · Normal, HIGH and MED | `b9` | `00 00 01 ff` | **11** (MED) |
| 3 · Normal, all tiers | `a8` | `4a f2 fa a8` | None |
| 4 · Explicitly all tiers | `a8` | `19 a1 31 09` | **12 and 13** (LOW) |

Only packet 10 contributes to the **first repair**. Divide the last byte `b5` by its weight `bd` in the byte field to get **`a5`**. HIGH is ready while all three other packets are missing.

Both weights in the **second repair** are 1. Cancel packet 10 to recover packet 11, `ff ⊕ a5 = 5a`.

The **third repair** uses 32-bit weights. After cancelling the known packets, the decoder has one equation for two LOW packets.

Why ask for all tiers again? The next normal request would return to HIGH only. The **fourth repair** gives us a second independent equation for LOW and recovers both packets.

### What if the useful information is in mixed rows?

A HIGH-only repair is the easy case. Sometimes two mixed repairs contain the **same combination of other packets**. XOR those rows and the other packets disappear, even though we still don’t know their values.

Try a pencil-and-paper example with two HIGH and two LOW losses. We’ve cancelled all known packets and chosen unit weights in the mixed rows to make the cancellation visible. The encoder can assign different weights to overlapping windows.

![In a four-column matrix the mixed rows have identical LOW terms. XORing a2 with 40 isolates HIGH packet 3 as e2. Substitution gives HIGH packet 2 as 9c. Only the XOR of the LOW packets is known.](docs/diagrams/priority_uep_schur.svg)

The mixed rows agree everywhere except the H3 column. That gives `H3 = a2 ⊕ 40 = e2`. Now the HIGH-only equation gives `H2 = (12 ⊕ 78·e2) / 76 = 9c`.

Cancel H2 from the second row to get `L0 ⊕ L1 = a2 ⊕ 9c = 3e`. Both `41, 7f` and `00, 3e` fit. The HIGH answers are the same for either pair.

This is the **Schur complement** idea. Eliminate the MED and LOW columns and solve what remains for HIGH. With unequal weights, scale a row before cancelling, just as in the [first example](#1-recover-two-packets-by-hand).

The decoder learns which missing positions are HIGH from explicitly HIGH-only support. In mixed rows it prefers to pivot on other positions. As those terms clear, the decoder can collect HIGH-only equations and check them for solutions first.

<details>
<summary>When are all HIGH packets uniquely determined?</summary>

Let `G` contain all the missing columns. Let `G_other` contain just the MED and LOW columns. For consistent equations and a known partition, the [exact test](docs/math/03-priority.md#what-is-the-exact-rank-test) is

```text
rank(G) − rank(G_other) = number of missing HIGH packets
```

In the diagram the three rows are independent, but the LOW block has rank one. That leaves `3 − 1 = 2` independent constraints for two HIGH packets. The order of recovery depends on which rows actually arrive.

</details>

### Why does the number 128 matter?

The byte profile has a three-row guarantee for **windows of up to 128 packets**. Take two broad rows covering the same packets and one narrow row covering a subset. Use weights from one matching set, called a **bank**.

If you can pair each of three missing packets with a different covering row, all three are recoverable once the other packets are known. The [three distinct scopes above](#recover-two-important-packets-while-two-others-are-missing) use a different pattern.

<details>
<summary>See how one bit protects the three-row solve</summary>

Suppose two HIGH packets A and B and one LOW packet C are missing. The narrow row has to put zero in the LOW column. In the first bank, packet `s` gets label `y = s % 128` and byte weight `z = 1 / (0xc0 ⊕ y)`.

| Repair | HIGH packet A | HIGH packet B | LOW packet C |
| --- | --- | --- | --- |
| Broad | 1 | 1 | 1 |
| Broad | `zA` | `zB` | `zC` |
| HIGH only | `zA²` | `zB²` | 0 |

Eliminate C by XORing the second row with `zC` times the first. The remaining two-by-two determinant factors as

```text
(zA ⊕ zC)·zB² ⊕ (zB ⊕ zC)·zA²
  = (zA ⊕ zB) · zA · zB · zC · (1/zA ⊕ 1/zB ⊕ 1/zC)
```

Distinct nonzero weights make all factors before the final parentheses nonzero. In the final sum, each inverse `0xc0 ⊕ y` has its high bit set because every label is below 128. **XOR three set bits and the result is still set.**

The [other cases](docs/math/03-priority.md#which-minor-is-difficult) depend on the same row assignment. Masking the middle row instead can fail even for labels 0, 1 and 84.

A [separate upper bound](docs/math/04-proofs-and-bounds.md) shows why 129 changes the problem. No fixed byte matrix with two broad rows and one masked row can keep every matchable square submatrix invertible for every mask on 129 positions.

</details>

<details>
<summary>Which rows and field sizes does the encoder use?</summary>

`SERVAL_MODE_PRIORITY` chooses the 8-bit profile through 176 packets and the 16-bit profile above that. You can request either profile explicitly within its supported range.

| Profile | Window | Available rows |
| --- | ---: | --- |
| `PRIORITY_8` | 16–128 | 64 full-support byte rows and four banks for nested scopes. The first bank shares rows 0 and 1. |
| `PRIORITY_8` | 129–224 | 15 normalized byte Cauchy rows. |
| `PRIORITY_16` | 16–256 | 16-bit Cauchy rows for every scope, including tail repairs. |

The first bank uses rows 0 and 1 for the broad set and row 64 for the narrow set. The other banks use rows 65–73.

One narrow and two broad rows at the same endpoint, span and bank can qualify for a [fourth broad row](docs/math/03-priority.md#35-what-can-a-fourth-row-add). It uses 16-bit coefficients in a four-plane body.

The byte profile can switch to 32-bit Cauchy rows as scopes mix or labels run out. A successful `SERVAL_TAIL` request switches it immediately. Subsequent normal requests at that endpoint cover all tiers, subject to any span and length filters.

</details>

### How large is a Priority repair?

The 20-byte header records the row, endpoint and covered positions. Its CRC-16 checks header information and stream context. The body falls outside that check.

Each included packet contributes a two-byte little-endian length, a tier byte and its payload. The length counts the tier byte plus the payload. For packet 10 above, those bytes are `02 00 00 a5`.

Take the longest included payload, add three bytes and round up to the wire unit of 1, 2 or 4 bytes. Shorter packets contribute zeros beyond their ends.

Suppose a 100-byte HIGH packet shares a window with a 1,200-byte LOW packet. A byte-field HIGH-only repair covering just the first takes `20 + 3 + 100 = 123` bytes. A byte-field repair covering both takes `20 + 3 + 1,200 = 1,223` bytes.

## 6. How the bytes fit together

Why did the decoder read offsets 0 and 2 together in the [four-byte example](#the-same-loss-on-the-wire)? General uses the same buffer for 16-bit rolling repairs and 32-bit Cauchy repairs. Here’s how both readings work.

Split a 32-bit field element into bytes `b0` through `b3`, least significant first. A **plane** collects the same byte from every element. Serval stores the four planes in the order **0, 2, 1, 3**.

```text
Memory order      plane 0     plane 2     plane 1     plane 3
                 ┌─────────┬───────────┬───────────┬─────────┐
Eight bytes      │ 12   34 │  56   78  │  9a   bc  │ de   f0 │
                 └─────────┴───────────┴───────────┴─────────┘
First element      12         56          9a         de
Second element          34         78          bc         f0
```

To write the first element as a hexadecimal number, read its bytes in order 3, 2, 1, 0. That gives `0xde569a12`. The second element is `0xf078bc34`.

Now split the same eight bytes in **half**. Pair each byte in the first half with the byte directly across from it in the second.

```text
Low bytes         12    34    56    78
High bytes        9a    bc    de    f0
16-bit values   9a12  bc34  de56  f078
```

In a four-byte buffer the halves are just two bytes apart. That’s why `7d 00 0a 00` holds `0x0a7d` and `0x0000`. The [field derivation](docs/math/01-fields-and-layout.md) explains why multiplying by a 16-bit weight works the same under either reading.

Tiny also uses the 32-bit layout. Its 64-byte body has four planes of 16 bytes each, so the first element uses body offsets 0, 16, 32 and 48. In the [mixed-length example](#cancel-a-real-mixed-length-repair) those bytes are `41 00 00 00` for both sources.

## 7. What each operation costs

Let `S` be the size of one coded body, `w` the number of packets in the current window and `e` the number of active unknowns. These costs cover arithmetic and packet data. They exclude bookkeeping and any further work that a solved packet triggers.

| Operation | Work |
| --- | --- |
| Add a General source | `O(S)` to store it and, for rolling windows, update the summaries |
| Emit a rolling repair | Read 10, 22 or 28 summaries of size `S` |
| Emit a General Cauchy repair | Read all `w` coded packets, or `O(w × S)` |
| Emit a Tiny repair | Combine `w` bodies of 64 bytes and their flags |
| Emit a Priority repair | Select packets and combine them up to the longest included length plus framing and padding |
| Solve one General loss after cancelling known packets | `O(S)` for a nonzero weight |
| Reduce a dense General equation | Up to `O(e²)` coefficient work and `O(e × S)` payload work per row |

At one rolling repair per 200 sources, you pay for **200 summary updates to save one scan**. Larger windows or more frequent repairs make those saved reads more valuable. Compare [the measurements](BENCHMARKS.md#how-long-does-a-repair-take) at your window and repair rate.

<details>
<summary>What changes for a batch of Cauchy repairs?</summary>

An idle General decoder can use [Schechter’s inverse](docs/math/02-general-and-tiny.md#when-does-the-decoder-use-a-closed-form-inverse) for certain batches. It needs at least 32 distinct Cauchy repairs for one fixed window with exactly as many losses.

Computing the inverse factors takes `O(e²)` field operations. Cancelling known packets can cost `O(e × (w − e) × S)`. Applying the inverse to the remaining bodies still costs `O(e² × S)`.

</details>

### Size the stream before sending

In **General**, a variable-length source contributes its four-byte little-endian length, the payload and zero padding. With a four-byte maximum, `41 00` contributes `02 00 00 00 41 00 00 00`. Fixed-size sources omit the length.

| Mode | Repair bytes | Example |
| --- | --- | --- |
| General, fixed | 8 + maximum rounded up to a multiple of 4 | 1,408 B → 1,416 B |
| General, variable | 8 + (4 + maximum) rounded up to a multiple of 4 | 1,408 B → 1,420 B |
| Tiny | 2 + 64 + 1 | Always 67 B |
| Priority | 20 + [body sized to the selection](#how-large-is-a-priority-repair) | 100 B in a byte-field row → 123 B |

**Window size and solver capacity are separate.** Raising `max_active_erasures` can grow the General decoder’s [coefficient storage](code_math.md#where-do-the-bytes-go) quadratically. Use `serval_plan()` to get the maximum repair size and both workspace sizes before allocating buffers.

### Reproduce the arithmetic

Run the [example checker](scripts/verify_doc_examples.py) from the repository root.

```bash
python3 -B scripts/verify_doc_examples.py
```

It checks selected examples including the four moments, the rolling scan comparison, projection, Tiny framing and the Priority elimination. Run the [Quick Start](README.md#quick-start) for the two-repair General trace.

[Integrate Serval](docs/USAGE.md) · [Public API](include/serval/serval.h) · [Wire formats](code_math.md) · [Source map](code_math.md#where-should-i-look-in-the-code) · [Recovery guarantees](math.md)
