# Where does Serval save work?

A decoder has 127 packets and a repair for a 128-packet window. Recovering the last packet takes one division per field position. **How much work does it take to get to that division?**

The answer depends on what the decoder already knows, how far the window moved and which summaries it kept. This guide follows those choices in the native code. For the equations, start with [the codec](../codec_details.md). For the vector instructions, see [the SIMD guide](../simd_details.md).

## 1. What can we prepare before the first packet?

[`serval_plan()`](../include/serval/serval.h) accounts for the stream's writable storage. The C caller supplies the two workspaces. The implementation aligns the handle headers to 64 bytes and places frequently read fields together. For example, the General decoder can check its type and `m2_fast_empty` flag in the first 64 bytes.

The [C wrapper](../src/serval_c.cpp) has compile-time offset checks for the encoder's `tail_mode` and the decoder's `m2_cold_pf`. It also checks that the decoder wrapper is 192 bytes on 64-bit targets. The header is a small part of the total.

| General, 1,408 B fixed, default limits, 64-bit build | Encoder workspace | Decoder workspace |
| --- | ---: | ---: |
| 128 packets | 221,568 B | 1,209,280 B |
| 1,024 packets | 1,719,680 B | 2,925,888 B |

Why does the decoder need so much more? Besides recent packets, it keeps coefficients, membership masks, pending repairs and delivery state. See the [workspace examples](../code_math.md) for other configurations. Call the planner again if you change the callback, framing or limits.

<details>
<summary>Does each stream need its own multiplication tables?</summary>

The [field tables](../src/internal/core/tower_tables.cpp) are shared. For instance, `Gf16LogExpTables` has 65,536 logarithm entries and 131,072 exponent entries of two bytes each. That is 384 KiB. Doubling the exponent table lets the product of two nonzero values use a sum of logarithms as an index without reducing that sum modulo 65,535.

An atomic initialization guard publishes the tables once. `R4Encoder` and `M2Decoder` hold a pointer obtained at creation. Code using `gf32_mul_log_with_tables` can go straight to the tables.

</details>

## 2. Can the encoder touch each arriving packet just once?

Take fixed-size General packets whose size is a multiple of four. No length prefix or padding is needed. With a rolling window, [`r4_encoder_add_source`](../src/internal/v2_stream/r4_stream.cpp) has two cases.

- **While filling**, keep the incoming packet and apply a one-source patch to three buckets and four moments.
- **Once full**, load the outgoing bytes before overwriting them. `dispatch_stream_v3_add_src_slide` uses the outgoing and incoming strips to update the raw ring, the affected buckets and all four moments together.

Variable lengths and fixed lengths that need padding require framing. During startup the encoder can frame directly into the ring. Once the rolling window is full, it frames into scratch so the outgoing bytes survive until the slide reads them. Windows below 64 need only the raw ring for General coding.

### How much calculation is there per source?

Each sequence number identifies three buckets and four powers. For example, with `W = 128` the bucket indices are the remainders modulo 7, 8 and 9. The [residue helpers](../src/internal/v2_common/v2_primitives.hpp) fold the sequence down to smaller integers and use masks or multiplication by fixed reciprocals. No position of a packet still in the window needs updating.

For `64 ≤ W ≤ 255` the four powers of the source label fit in bytes. This makes **updating** the moments cheap. **Combining** those moments into a repair still uses 16-bit weights. The higher byte is what guarantees a nonzero coefficient for each source in this range.

### How much calculation is there per rolling repair?

[`derive_v3_raw8_and_wm16`](../src/internal/v2_common/v2_primitives.cpp) reuses the common epoch and row-number prefix of the SipHash inputs. A six-bucket row needs the first eight-byte output for the bucket weights. Rows with 18 or 24 buckets use three eight-byte outputs. Two other outputs supply the moment weights.

The code turns the chosen buckets into a list of addresses and coefficients. The larger groups use bit masks to enumerate the chosen indices in order within each group. The evaluation routine can traverse payload strips in either direction. The [SIMD guide](../simd_details.md#4-how-does-r4-emit-a-repair) follows one strip.

## 3. When is a cached equation worth keeping?

The receiver caches **summaries of known sources**. It can evaluate those summaries with the weights of any rolling row for the corresponding window. It still has to reconstruct the coefficients for the holes.

Suppose a full window moves from packets 0–127 to 1–128. Packet 50 was missing and has just arrived. The other packets in both windows are known. Three contributions change.

| Change | Why? |
| --- | --- |
| Remove 0 | It left the window |
| Add 128 | It joined the window |
| Add 50 | A hole inside the window was filled |

The 126 shared, previously known packets need no change. Because addition and subtraction are XOR, a patch can process all three contributions the same way.

[`compute_known_window_sum`](../src/internal/v2_stream/m2_dec.cpp) and its callers choose among these operations.

| Operation | When it helps |
| --- | --- |
| Direct sum | Few known packets, or nearly as many changes as known packets |
| Reuse | Cached membership already matches the current known set |
| Evaluate the difference | Include a small set of changes in this repair and leave the cache untouched |
| Patch and evaluate | Bring the summaries up to date and use them for this repair |
| Rebuild | The cache is unusable or the changes cost too much to apply |

<details>
<summary>Which thresholds does the code actually use?</summary>

The normal rolling path counts known packets and computes `diff_ops` as removals plus additions. If it cannot use the difference, a direct sum is eligible through 22 known packets for `W ≤ 255` and 44 above that. The same cutoffs apply to an empty cache with deferred bucket updates. With a usable, nonempty cache, a direct sum can also win for at most ten known packets if there are at least that many changes.

For a usable difference, the patch budget is `known_in_win + floor(cache_slots / 8) + 4`. Within that budget the decoder may evaluate a difference without writing the summaries. This depends on the ISA, window, available membership information and recent reuse. If that fails it can try a patch, then a rebuild.

The first four cached bodies hold moments. The two smaller ranges reserve extra space beyond the actual bucket count.

| Window | Logical buckets | Reserved packet-sized cache entries, including moments |
| --- | ---: | ---: |
| 1–63 | 0 | 0 |
| 64–128 | 24 | 36 |
| 129–255 | 48 | 68 |
| 256–2,048 | 192 | 196 |
| 2,049–16,384 | 384 | 388 |

At 1,408 bytes the smaller reservations after the moments are exactly 11 or 22 pages of 4 KiB. These counts describe in-memory layout. They have no effect on the number of summaries in a repair.

Native builds also count live decoders. For example, above 36 decoders in the 256–2,048 range, an eligible decoder can defer maintaining all three bucket groups (`lazy_all3_crt`). The smaller rolling ranges can enable prefetch of the next ring position on an empty pop when more than 16 such decoders are live at initialization. WebAssembly disables those counters.

</details>

## 4. What happens after cancellation?

**One hole.** When the decoder needs a single rolling coefficient and the cache path is suitable, `v3_make_emit_and_1coeff` produces the summary weights and the requested coefficient together. If no other equations intervene and that coefficient is nonzero, one inverse and a payload scale suffice. This is linear in the packet size after cancellation.

**Several holes.** M2-DEC tracks which pivot rows mention each variable. It combines the indicated rows into the incoming one, then applies the new pivot to the rows it changes. Payloads live in reserved positions of the packet ring. A pin prevents a live pivot's bytes from being overwritten.

**A large system.** Once there are at least 96 active pivots and more than one free term in the relevant row, the decoder can start collecting payload updates into a panel. It can group up to eight pivot contributions and apply them together. It flushes pending work before a dependent read. This changes memory traffic without changing the reduced equations.

**A batch of Cauchy rows.** An idle decoder with enough room can take a different route when at least 32 distinct Cauchy repairs describe exactly as many holes at one endpoint. It can use [Schechter's inverse](math/02-general-and-tiny.md) directly. The batch still has to cancel the known sources and apply the inverse to every payload position.

<details>
<summary>What if nothing was lost?</summary>

An eligible in-order packet can go straight into the ring and advance the contiguous frontier. Storing the bytes costs time proportional to the packet length. With no delivery or replay work pending, `m2_fast_empty` lets `serval_decoder_pop_recovered` return `SERVAL_EMPTY` without walking the equation system.

</details>

## 5. What changes for Tiny and Priority?

### Tiny knows all 128 possible body weights

[The Tiny encoder](../src/internal/v2_stream/t32_stream.cpp) passes the 7-bit index `z` for each source to an indexed dot product. For example, the AVX-512 GFNI implementation looks up prepared multipliers, combines up to four bodies at a time and writes one 64-byte result. To undo a single weight it can multiply by `0x80000000 ⊕ z` directly. Length flags still have their own equations.

### Priority can spend fewer bytes on a short repair

[The Priority encoder](../src/internal/v2_stream/uep_stream.cpp) first determines which packets a repair can cover. Only the longest **included** packet determines the coded length. A byte row with all weights one can use the XOR kernel. Other byte rows look up the appropriate 128-position or 240-position coefficient table.

If a byte stream needs a four-plane repair, `fused_dot_1dst_gf8_slots_to_gf32` can split the bytes into planes while accumulating the products. It avoids converting every source into a separate full-size temporary packet. The special fourth row uses a **16-bit coefficient in a four-plane body**. The separate `PRIORITY_16` profile uses a two-plane body.

See [Priority row selection](math/03-priority.md) for the exact conditions. A faster multiplication does nothing for a missing packet outside the selected scope.

---

[Measure total cost](../BENCHMARKS.md) · [Inspect the bounds](FUNDAMENTAL_ALGORITHMS.md) · [Run the native examples](USAGE.md)
