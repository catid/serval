# How Serval turns a repair into vector instructions

[SIMD architecture](#simd-architecture-and-kernel-design) · [Layout](#1-where-do-the-bytes-go) · [Multiplication](#2-how-many-multiplies-does-it-take) · [Instructions](#3-what-do-the-instructions-actually-compute) · [Encoder](#4-how-does-r4-emit-a-repair) · [Decoder](#5-what-can-the-decoder-reuse) · [Dispatch](#6-which-code-runs-on-my-machine)

## SIMD architecture and kernel design

Serval vectorizes finite-field linear combinations across `GF(2⁸)`, `GF(2¹⁶)`, and `GF(2³²)` on 8 runtime-dispatched SIMD targets plus portable scalar C++, using caller-owned `64 B`-aligned workspaces with zero hot-path heap allocations, zero `%zmm` or AArch64 `Q`-register stack spills, and per-translation-unit ISA flag isolation (`-fno-exceptions -fno-rtti -fno-lto`). Every ISA produces bit-identical wire packets over the canonical `0x11D` byte polynomial ([kernels_dispatch.cpp](src/internal/kernels/kernels_dispatch.cpp), [v2_stream_kernels_dispatch.hpp](src/internal/v2_stream/v2_stream_kernels_dispatch.hpp)):

| Kernel Family | Core Entrypoints & Files | Register Blocking & Algebraic Reduction | Memory Traffic & Cache Strategy |
| --- | --- | --- | --- |
| **Tower-compatible planar layout** | [tower.hpp](src/internal/core/tower.hpp), [code_math.md](code_math.md) | Quarter-buffer byte planes in `[0, 2, 1, 3]` significance order: low/high buffer halves form `GF(2¹⁶)` (`u² = u + 0x20`) via `3` byte products (`p = a·c`, `q = b·(0x20·d)`, `r = (a⊕b)·(c⊕d)`), and four quarters form `GF(2³²)` (`v² = v + 0x2000`) via `3 × 3 = 9` byte products | Zero payload transpose when transitioning a stream buffer between `GF(2⁸)`, `GF(2¹⁶)` rolling `R4`, and `GF(2³²)` Cauchy rows |
| **Constant-weight SIMD `GF(2⁸)` engines** | [kernels_avx512_gfni.cpp](src/internal/kernels/kernels_avx512_gfni.cpp), [v2_stream_nibble_impl.hpp](src/internal/v2_stream/v2_stream_nibble_impl.hpp), [v2_stream_arm64_impl.hpp](src/internal/v2_stream/v2_stream_arm64_impl.hpp), [wasm_nibble_ops.hpp](src/internal/kernels/wasm/wasm_nibble_ops.hpp) | **GFNI:** `1` `VGF2P8AFFINEQB(..., 0)` (`8 × 8` `0x11D` linear bit matrix packed in `uint64_t`) + `VPTERNLOGD` (`0x96` 3-way XOR); **Shuffle/Swizzle:** `2` 16-byte split-nibble lookups (`VPSHUFB` / `PSHUFB` / `i8x16.swizzle`) + XOR; **ARMv8.0-A NEON:** `vmull_p8` / `vmull_high_p8` unreduced `16b` accumulation with deferred `0x11D` reduction (`EOR3` on `NEON+SHA3`) | Branchless lane execution; overlapped backwards-masked `32 B` tail loads on AVX2 and hardware byte-mask (`__mmask64`) loads/stores on AVX-512 |
| **Per-lane dynamic-weight `T32` 4-source MAC** | [v2_stream_tiny_avx512_gfni.cpp](src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp), [v2_stream_tiny_avx2_gfni.cpp](src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp) | Maps `0x11D → 0x11B` once per source via affine basis isomorphism `kPascalIso11B11D` (`0xFFAACC88F0A0C080`), packs `4` distinct `16 B` packet planes into `4 × 128b` ZMM lanes (`2` on AVX2), runs `9` `VGF2P8MULB` Karatsuba products against pre-mapped per-lane weights, accumulates in `0x11B`, and maps the final sum back to `0x11D` once | Entire `64 B` `T32` body fits in one `512b` ZMM register; `e = 1` single-loss solve multiplies directly by `0x80000000 ⊕ z` using `3` `512b` affine maps |
| **`R4` strip-fused summary slide & emit** | [r4_stream.cpp](src/internal/v2_stream/r4_stream.cpp), [v2_stream_tiny_avx512_gfni.cpp](src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp) | `SlideExact` fuses expiring (`s − W`) and arriving (`s`) bucket/moment updates (collapsing colliding CRT buckets into a single RMW); rolling emit loops strip-outer (`64 B` low + `64 B` high = `128 B/strip` on AVX-512) keeping `low, high` accumulators in registers across `4` moments + `6 / 18 / 24` buckets | Cuts `W = 1,024, S = 1,408 B` read traffic from `1.44 MiB` to `30.98 KiB` (`22` summaries) with `_MM_HINT_T0` bucket prefetches and `_MM_HINT_T1` L2 group prefetches (`≥ 33` inputs, `≥ 512 B`) |
| **`M2-DEC` many-to-1 & 1-to-many RREF kernels** | [m2_dec.cpp](src/internal/v2_stream/m2_dec.cpp), [kernels.hpp](src/internal/kernels/kernels.hpp) | Bitmask-driven pivot scheduling feeds `batch_matmul_gf32_1dst` (reduce incoming row against up to `64` pivots) and `batch_matmul_gf32_1src` (eliminate new pivot across saved rows in one source read pass), dynamically downgrading `GF(2³²) → GF(2¹⁶) → GF(2⁸) → XOR` via bitwise OR of batch multipliers | Reuses decoder-side known-packet bucket/moment summaries across repairs and amortizes each pivot payload load across multiple target rows |

*The sections below walk through the same mechanics step by step with an eight-byte numerical trace; skip them if the summary above is already clear.*

---

## 1. Where do the bytes go?

Here are the eight bytes from [the scalar example](codec_details.md#6-how-the-bytes-fit-together). Divide the buffer into four equal parts, called **planes**.

```text
offset      0  1    2  3    4  5    6  7
memory     12 34   56 78   9a bc   de f0
plane        0       2       1       3
```

Read down the first position of each plane. In significance order, low byte first, the bytes are `12 9a 56 de`. That's the 32-bit field element `de569a12`. Repeat at the next position to get `f078bc34`.

What happens if the weight fits in 16 bits? Each 32-bit element has two 16-bit parts. The low bytes of **all four parts** are already in the first half of the buffer. The high bytes are in the second half.

| Read the buffer as | Field elements in processing order, in hex |
| --- | --- |
| Eight bytes | `12 34 56 78 9a bc de f0` |
| Four pairs | `9a12 bc34 de56 f078` |
| Two groups of four | `de569a12 f078bc34` |

This is why the order is **0, 2, 1, 3**. A General repair can use 16-bit weights and a later repair can use 32-bit weights on the very same stored bytes. A byte weight works on every plane independently.

![Two field extensions, three products per extension and the four byte planes](docs/diagrams/tower_planar_layout.svg)

<details>
<summary>Do I need to rearrange my application's packets?</summary>

Pass the original bytes. General frames the packet and treats the resulting buffer as four quarters. Tiny uses four quarters of its 64-byte body. Both can choose the interpretation just by choosing offsets.

Priority keeps the length, tier and payload together. Its byte rows can work on consecutive bytes. The wider kernels split interleaved groups into the planes they need and put the result back in wire order. See the [wire reference](code_math.md) before writing an interoperable implementation.

</details>

## 2. How many multiplies does it take?

Call a 16-bit value `a + b·u`, where `a` and `b` are bytes and `u² = u + 0x20`. Multiplying by a fixed `c + d·u` looks like four products. We can do it with three.

```text
p = a · c
q = b · (0x20 · d)
r = (a ⊕ b) · (c ⊕ d)

low  = p ⊕ q
high = p ⊕ r
```

Try expanding `p ⊕ r`. The two copies of `a·c` disappear, leaving `a·d ⊕ b·c ⊕ b·d`. That last term comes from the `u` in `u²`. We can prepare all three multipliers once per weight and reuse them for the entire packet. This is **Karatsuba multiplication**.

For a 32-bit weight, repeat the trick with 16-bit parts and `v² = v + 0x2000`. Each of the three products now takes three byte products.

| Weight | Byte products per four input bytes | Output for our eight bytes |
| --- | ---: | --- |
| `0x53` | 4 | `ff ba d7 30 af ea 87 60` |
| `0x7b53` | 2 × 3 = 6 | `66 a1 c1 32 1b 5e 33 d4` |
| `0xc398e5b6` | 3 × 3 = 9 | `08 5a 7b 58 b5 47 79 c4` |

These are counts for the arithmetic with prepared weights. One vector instruction can do many byte products, and the kernel also needs loads, XORs and stores. Weights of zero and one are simpler still.

[Reproduce the table in example (f)](scripts/verify_doc_examples.py) · [Derive the field tower](docs/math/01-fields-and-layout.md) · [Read the scalar operations](src/internal/core/tower.hpp)

## 3. What do the instructions actually compute?

### Can a shuffle multiply a byte?

Take the byte `9a`. It is `90 ⊕ 0a`. To multiply by `02`, double the two pieces separately.

```text
02 · 90 = 120 ⊕ 11d = 3d
02 · 0a = 14
02 · 9a = 3d ⊕ 14 = 29
```

There are only 16 choices for each half of a byte. Make a table of 16 low-half products and a table of 16 high-half products. A byte shuffle looks up many entries at once. XOR the two results and you're done.

The [x86 shuffle kernels](src/internal/v2_stream/v2_stream_nibble_impl.hpp) use this idea with `PSHUFB` or `VPSHUFB`. A wider register repeats the tables within its 128-bit lanes. [WebAssembly SIMD128](src/internal/kernels/wasm/wasm_nibble_ops.hpp) uses `i8x16.swizzle`.

### What does GFNI save?

For a fixed weight, the eight bits of a product are XORs of selected input bits. Write those eight selections as the rows of an 8-by-8 binary matrix. Intel's Galois Field New Instructions (GFNI) can apply that matrix directly with `VGF2P8AFFINEQB` and an immediate of zero.

To build it, multiply the weight by each of `01 02 04 08 10 20 40 80`. Those eight answers are the columns. Store output row `i` in byte `7 − i` of the matrix word.

| Multiply by | Packed matrix | What happens to `9a`? |
| --- | --- | --- |
| `01` | `0x0102040810204080` | `9a` |
| `02` | `0x8001828488102040` | `29` |

Serval prepares these matrices for the `0x11d` field. The AVX-512 kernels can also combine a running sum and two products with one three-input XOR, `VPTERNLOG` with truth table `0x96`.

<details>
<summary>Why do the Tiny kernels also use the hardware byte multiplier?</summary>

A Tiny body occupies exactly one 512-bit register. When [the AVX-512 GFNI kernel](src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp) processes four sources together, it gathers the same plane from each into a register. The four sources can have four different weights.

`VGF2P8MULB` multiplies pairs of bytes in the field represented by `0x11b`. Serval uses an affine change of basis (`kPascalIso11B11D`) to map data into that representation. The indexed kernel looks up weights already in that basis using the 7-bit Tiny index.

Try our doubling example again. Apply the affine matrix `0xffaacc88f0a0c080` with zero offset. It sends `02` to `03` and `9a` to `e2`.

```text
Serval bytes       02 · 9a = 29
                    ↓    ↓    ↑
Multiplier bytes   03 · e2 = 3d
```

The same matrix maps `3d` back to `29`. Since the map preserves XOR, we can accumulate all the products in the multiplier's basis and convert only the final sum back. The wire still uses `0x11d`.

In `avx512_gfni_gf32_mac_4lanes_shuf`, each 128-bit lane holds 16 bytes from one packet. A shuffle broadcasts that packet's multiplier within its lane. Nine packed byte multiplies do the three groups of Karatsuba products. Three-input XORs combine the products with running sums. The [AVX2 GFNI path](src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp) does the same arithmetic two lanes at a time.

Solving one missing body is cheaper. The inverse of its weight is just `0x80000000 ⊕ z`. The specialized AVX-512 path shuffles the planes, applies three 512-bit affine operations and XORs their results. That shortcut relies on this particular coefficient.

</details>

### What can a baseline Arm CPU do?

Armv8.0-A NEON can multiply two byte polynomials to produce a 16-bit polynomial. The [Arm streaming kernels](src/internal/v2_stream/v2_stream_arm64_impl.hpp) use `vmull_p8` and `vmull_high_p8` for the two halves of a vector.

Reduction distributes over XOR. So the kernel can XOR several wide products first and reduce the sum once, using table lookups for the high bits. The baseline path needs neither 64-bit polynomial multiplication nor SVE. On supported CPUs a separate SHA3 implementation can use `EOR3` for three-input XOR.

## 4. How does R4 emit a repair?

Put 1,024 fixed packets of 1,408 bytes in a General window. A direct repair has **1,441,792 bytes** of source data to combine. A rolling repair uses six buckets from each of three groups plus four moments. That's **30,976 bytes** in 22 summaries.

Where did the rest of the work go? Into [the source update](src/internal/v2_stream/r4_stream.cpp). For each arrival the encoder updates three XOR buckets and four weighted sums. Once the ring is full, `SlideExact` handles the leaving and entering packets together. If they touch the same bucket, one load and store can apply both changes.

### What does one strip of a rolling repair look like?

The encoder computes the selected addresses and coefficients before processing the payload. In the AVX-512 GFNI path, a strip can hold 64 low bytes and the corresponding 64 high bytes. A fixed 1,408-byte packet gives exactly 11 such strips.

```text
for each strip:
    low, high = zero, zero
    for each of the four moments:
        XOR its weighted pair of vectors into low, high
    for each selected bucket:
        XOR the same byte multiplier applied to each half into low, high
    store low, high
```

There is no test at each byte for whether a source should contribute. The selected pointers already answer that question. The multiply and XOR steps are **branchless across the lanes**. The code still chooses kernels, iterates over inputs, handles short tails and checks sizes.

In [the shared evaluation kernel](src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp), passing a received repair as the initial sum makes the same operation cancel known data at the decoder. It can also update cached summaries and evaluate them while the affected vectors are in registers.

<details>
<summary>What if the last strip is short?</summary>

A variable 1,200-byte maximum gives General a 1,204-byte body including the length. Each half is 602 bytes. That is 18 full AVX2 vectors and 26 bytes left over.

One [AVX2 GFNI path](src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp) loads the last 32 bytes starting at offset `602 − 32 = 570`. Offsets 570–575 have already been handled. A mask preserves those six bytes and updates only offsets 576–601. Without the mask, a second XOR would undo the first update. AVX-512 also has masked byte loads and stores for partial vectors.

</details>

### Will those bytes be in cache?

A 1,408-byte body spans 22 aligned 64-byte cache lines. At this window size the raw ring alone takes 1.375 MiB. The 192 buckets and four moments take another 269.5 KiB. Reading 22 summaries is a much smaller job than reading the entire ring, but even those summaries compete with other streams for cache space.

Serval uses several hints to get data moving early.

- When a full rolling window has at least 256 positions, the encoder prefetches the start and midpoint of the next raw packet on GCC and Clang.
- The AVX-512 GFNI bucket loop can prefetch both halves of an upcoming bucket with `_MM_HINT_T0`.
- For a 16-bit dot product of at least 33 inputs and at least 512 bytes per input, `stream_dot_gf16_1dst_avx512_gfni` divides the work into groups. It issues `_MM_HINT_T1` prefetches for the next group while processing the current one, aiming for L2.

A hint can't guarantee a cache hit. The byte counts above describe the inputs to one operation. They exclude writes, coefficient preparation, cache effects and the cost of maintaining the summaries.

## 5. What can the decoder reuse?

Suppose the receiver knows 120 of 128 packets. Two repairs arrive before anything else changes. The rows use different weights, but **the same 120 packets are known**. The decoder can evaluate the second row on the same summaries with different multipliers.

If packet 17 then arrives, the decoder has a choice. It can include the extra term in the current sum without changing the cache, patch the summaries for future use, or rebuild after a large change. When few packets are known it can simply combine them directly. The [selection rules](docs/ALGORITHMIC_OPTIMIZATIONS.md) count what changed and take the processor into account.

### How does one equation help several others?

Say the receiver has isolated `B`. One row contains `02·B` and another contains `53·B`. Both rows can use the same load of `B`.

```text
row 1 payload  ⊕=  02 · B
row 2 payload  ⊕=  53 · B
```

[M2-DEC](src/internal/v2_stream/m2_dec.cpp) handles the coefficient matrix separately. It tracks nonzero entries with bit masks, selects the rows that need work and collects their pointers and factors. Two operations move most of the payload bytes.

| Operation | Where it helps |
| --- | --- |
| Many sources → one destination, `batch_matmul_gf32_1dst` | Reduce an incoming row against existing pivots |
| One source → many destinations, `batch_matmul_gf32_1src` | Eliminate a new pivot from saved rows |

For groups of up to 64, the helpers OR the factors together. If the upper 16 bits stay clear, the group fits in the 16-bit field. If the upper 24 bits stay clear, byte arithmetic works. The many-to-one helper can even filter zeros and XOR the rest when all factors are zero or one.

Once the helper has selected the operation, the vector arithmetic runs without per-byte branches. Choosing pivots and deciding which rows to touch still depends on the equations.

### Who allocates the storage?

The native C caller asks `serval_plan()` for two workspace sizes and supplies 64-byte-aligned memory. Creation lays out rings, coefficient storage, scratch and queues. The native codec makes **no heap allocations while adding sources, emitting repairs or decoding**. Owning wrappers may allocate when constructing handles, and language bindings or application callbacks can allocate their own buffers.

The workspace also excludes shared read-mostly data such as the [16-bit logarithm tables](src/internal/core/tower_tables.cpp). A stream can share those tables with other streams. It needs its own writable state.

## 6. Which code runs on my machine?

`serval_active_isa()` reports the automatic choice. `serval_isa_supported()` checks a specific request. Use `SERVAL_AUTO` unless you need to compare implementations. The selected instruction set is local to each peer.

| Public choice | Vector bytes | Typical byte multiply |
| --- | ---: | --- |
| `SERVAL_AVX512_GFNI` | 64 | GFNI affine maps or packed multiplies |
| `SERVAL_AVX512` | 64 | Two nibble shuffles and XOR |
| `SERVAL_AVX2_GFNI` | 32 | GFNI affine maps or packed multiplies |
| `SERVAL_AVX2` | 32 | Two nibble shuffles and XOR |
| `SERVAL_AVX128` | 16 | VEX-encoded 128-bit shuffles |
| `SERVAL_SSSE3` | 16 | 128-bit byte shuffles |
| `SERVAL_NEON` | 16 | Armv8.0-A polynomial products or table lookups |
| `SERVAL_WASM_SIMD128` | 16 | WebAssembly byte swizzles |
| `SERVAL_SCALAR` | — | Portable field operations |

The first six rows give the automatic x86 preference order. The vector sizes describe the main kernels. A short operation can use smaller registers. The [native source list](cmake/native_sources.manifest) shows exactly which files belong to each target.

<details>
<summary>How does one binary run on several generations of CPU?</summary>

The build compiles the dispatcher and control logic separately from each set of instruction-specific kernels. A translation unit is a source file with the headers it includes. Giving only the relevant units their extra compiler flags keeps the baseline path executable before feature detection.

[CPU detection](src/serval_cpuid.cpp) checks both hardware features and operating system support. Each x86 row below builds on the previous one.

| Path | Additional requirements |
| --- | --- |
| SSSE3 | The SSSE3 feature bit |
| AVX-128 | SSE4.1, SSE4.2, POPCNT, OSXSAVE, AVX and enabled XMM and YMM state |
| AVX2 | AVX2, FMA, BMI1 and BMI2 |
| AVX-512 | F16C, AVX-512F, CD, BW, VL and DQ, plus mask and ZMM state |

GFNI has a separate feature bit. Serval checks it at both AVX2 and AVX-512 widths.

On Arm, optional SHA3 and PMULL implementations live in separate files behind the same public NEON choice. The [core dispatcher](src/internal/kernels/kernels_dispatch.cpp) and [stream dispatcher](src/internal/v2_stream/v2_stream_kernels_dispatch.hpp) select the implementations they have for each operation. In WebAssembly, choose a compatible [scalar or SIMD module](scripts/build_wasm.sh) before instantiation.

The native GCC and Clang builds disable exceptions, RTTI and link-time optimization for the library. Profile-guided optimization is off by default. The [ISA audit](tests/audit_isa.py) checks the built objects and can inspect linked binaries. Avoid global `-march=native` flags when building a portable library.

</details>

**Does a wider vector double throughput?** Only the measurements can tell you. A short packet can leave lanes idle. A long scan can spend much of its time waiting for memory. Compare the same window, payload, repair rate and thread count in the [benchmarks](BENCHMARKS.md).

[Recover packets by hand](codec_details.md) · [Check the mathematical guarantees](math.md) · [Choose a workspace](docs/USAGE.md)
