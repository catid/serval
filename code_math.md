# From a Serval call to the bytes on the wire

A General repair begins with `00 00 00 02 00 00 00 01`. Which packets does it protect? The first bit says *rolling*. The next 32 bits say **4**, so the newest packet is 3. The last 31 bits select row 1. At `W = 64` this row covers packets 0 through 3.

This is the byte and memory reference for the [worked recovery](codec_details.md#the-same-loss-on-the-wire). For the receive loop, see [Usage](docs/USAGE.md). For the rank conditions, see [Recovery guarantees](math.md).

[ABI](#what-crosses-the-c-boundary) · [Selection](#which-configuration-did-i-get) · [Endpoints](#how-do-i-reconstruct-the-endpoint) · [General](#general) · [Tiny](#tiny) · [Priority](#priority) · [Workspace](#where-do-the-bytes-go) · [Source map](#where-should-i-look-in-the-code)

## What crosses the C boundary?

The [public C99 header](include/serval/serval.h) declares 21 exported functions. The [ELF version script](src/serval.map) groups them under `SERVAL_1.0`. The [C++20 wrapper](include/serval/serval.hpp) owns or borrows the same workspaces and calls that API.

| Add this prefix | Functions |
| --- | --- |
| `serval_` | `version`, `status_string`, `active_isa`, `isa_supported`, `plan` |
| `serval_encoder_` | `create`, `destroy`, `reset`, `add_source`, `emit_repair`, `emit_repair_batch` |
| `serval_decoder_` | `create`, `destroy`, `reset`, `add_source`, `add_repair`, `add_repair_batch`, `peek_recovered`, `pop_recovered`, `flush`, `stats` |

`serval_stream_params_default` and `serval_decoder_limits_default` are inline helpers. Handles are opaque. Pass `serval_status_t` as signed 32 bits and the ISA, mode, framing, priority and scope types as unsigned 32 bits. A nonnegative ingest result consumes that input. See [what to retry](docs/USAGE.md#when-should-i-retry) for the deferred replay exception.

<details>
<summary>Implementing a binding? Check offsets and widths here.</summary>

Offsets below are in bytes, for ordinary C layout. Let `P` be the size of a pointer and `size_t` on the target (8 on LP64 and LLP64, 4 on ILP32). Do not pack these structs. Only the explicit repair buffer is a wire representation.

| C type | Bytes, 64-bit / 32-bit | Fields in memory |
| --- | ---: | --- |
| `serval_stream_params_t` | 56 / 56 | `epoch` at 0 (u64), `window_packets` at 8, `max_packet_bytes` at 12, `mode` at 16, `framing` at 20, `code_seed[32]` at 24 |
| `serval_decoder_limits_t` | 32 / 24 | `max_active_erasures` at 0, `reorder_packets` at 4, `pending_repairs` at 8, `isa` at 12, callback pointer at 16, context pointer at `16 + P` |
| `serval_plan_t` | 56 / 44 | Three `size_t` byte counts, then eight u32 fields listed below |
| `serval_span_t`, `serval_mut_span_t` | 16 / 8 | `data` pointer at 0 and `bytes` at `P` (`size_t`) |
| `serval_request_t` | 12 / 12 | `scope` at 0, `span` at 4, `max_source_bytes` at 8 |
| `serval_frame_t` | 16 / 16 | `end` at 0 (u64), `bytes` at 8, `flags` at 12 |
| `serval_packet_t` | 16 / 16 | `seq` at 0 (u64), `bytes` at 8, `priority` at 12 |
| `serval_stats_t` | 56 / 56 | Five u64 counters, then four u32 occupancy values |

Plan byte counts are `encoder_workspace_bytes`, `decoder_workspace_bytes` and `max_repair_bytes`, in order. Starting at `3P` come `window_packets`, `max_packet_bytes`, `resolved_mode`, `framing`, `max_active_erasures`, `reorder_packets`, `pending_repairs` and `resolved_isa`.

The counters are `recovered`, `dependent`, `inconsistent`, `expired` and `projected`. At offset 40 come `pivots`, `variables`, `deferred` and `queued`. Tiny reports body pivots here. Priority always reports zero deferred repairs.

Check the declarations against the [C99 ABI test](tests/test_abi_c99.c) and [WebAssembly adapter](bindings/wasm/serval.mjs). Keep 64-bit sequence numbers and epochs intact when calling through another language.

</details>

## Which configuration did I get?

`resolve_config` in [serval_c.cpp](src/serval_c.cpp) substitutes 128 for a zero window and 1,408 for a zero maximum. Let `W` and `M` be the resulting window in packets and maximum payload in bytes. `SERVAL_MODE_AUTO` chooses Tiny if `W ≤ 128` **and** `M ≤ 64`, otherwise General. Priority is opt-in.

| Resolved mode | W | M | Maximum repair bytes |
| --- | ---: | ---: | --- |
| `SERVAL_MODE_GENERAL` | 1–16,384 | 1–65,536 | `8 + round4(M + h)` |
| `SERVAL_MODE_TINY` | 1–128 | 1–64 | 67 |
| `SERVAL_MODE_PRIORITY_8` | 16–224 | 1–16,383 | `20 + round4(M + 3)` |
| `SERVAL_MODE_PRIORITY_16` | 16–256 | 1–16,383 | `20 + round2(M + 3)` |

`round4` and `round2` round **up** to the next multiple, leaving aligned sizes unchanged. General uses `h = 4` for `SERVAL_VARLEN` and `h = 0` for `SERVAL_FIXED_SIZE`. Variable-length packets can be empty. Fixed-size originals must be exactly `M` bytes in every mode.

`SERVAL_MODE_PRIORITY` resolves to `_8` through 176 and `_16` from 177 through 256. The additional boundary at 128 changes the **byte coefficient table** within `_8`. A 200-packet window therefore uses `_16` under Priority selection, but can use `_8` if both peers request it explicitly.

### Which limits affect the receiver?

`U` bounds active pivots, `J` allows for reordering and `Q` reserves space for deferred repairs. Zero selects the defaults below. `SERVAL_NONE` requests an actual zero for `J` or `Q` and is invalid for `U`. The implementation also reserves `V` columns so a row can mention more unknowns than there are pivots.

| Mode | U default / maximum | J default | Q default | V |
| --- | ---: | ---: | ---: | --- |
| General | 256 / 16,384 | 64 | 64 | `min(2U, max(U, W + J + 128), 32768)` |
| Tiny | 32 / 128 | 16 | 16 | `min(max(2U, 64), 128)` |
| Priority | 64 / 256 | 32 | 0 | `min(max(2U, 128), 512)` |

Both `J` and `Q` accept values up to 64. Priority validates the request for `Q` and resolves it to zero because it processes rows synchronously. The receiver can choose its own ISA, callback and limits. Both peers must use the same stream parameters.

## How do I reconstruct the endpoint?

Sources have 64-bit sequence numbers starting at zero. An endpoint `E` is one past the newest source. A repair transmits only its low bits. Unwrap those bits relative to the receive frontier, then interpret the full window as `[max(0, E − W), E)`. Priority may describe a shorter span and a subset.

| Mode | Bits | First repair on a fresh decoder | Later signed distance from frontier |
| --- | ---: | --- | --- |
| General | 32 | 1 through 2³², with zero encoding 2³² | −2³¹ through 2³¹ − 1 |
| Tiny | 8 | 1 through 128 | −127 through **+128** |
| Priority | 16 | 1 through 32,768 | **−32,768** through +32,767 |

For Tiny, a frontier of 253 and endpoint byte `02` mean endpoint 258. A source with sequence 257 gives the receiver that same frontier directly. On a late join or after a long silence, deliver a recent original with its full sequence number before interpreting ambiguous repairs.

**The application identifies the stream, epoch and packet kind.** A set high bit can mean either a General Cauchy row or the Tiny tag. Keep delayed packets from a prior epoch out of a reset stream. Check transport integrity before ingesting data.

## General

Read the first eight bytes as one **big-endian** unsigned integer. The endpoint crosses a byte boundary.

```text
bit 63       62                              31 30                         0
  type                 low 32 bits of E                31-bit row number
```

Type 0 selects a rolling row. Type 1 selects a Cauchy row and sets `SERVAL_FRAME_FLAG_CAUCHY` in the returned metadata. The flag applies only to General. It adds no bytes to the frame.

The next `S = round4(M + h)` bytes are the equation. For variable lengths each source contributes its **little-endian** u32 payload length, payload, then zeros to `S`. For fixed lengths it contributes the payload and any zeros needed for alignment. For example, a two-byte source `41 00` at `M = 4` contributes `02 00 00 00 41 00 00 00` with variable lengths. The length itself participates in coding.

### Which row number advances?

- Below `W = 64` every row is Cauchy. At larger windows a new endpoint admits at most `min(4, E, W)` rolling rows. `SERVAL_NORMAL` and `SERVAL_ALL` follow this rule.
- Each rolling repair consumes one ordinal from 0 through 2³¹ − 1. Exhausting the endpoint allowance selects Cauchy for the rest of that endpoint. After 2³¹ rolling repairs in one epoch, General uses Cauchy even across new endpoints until `serval_encoder_reset` resets the ordinal to zero.
- `SERVAL_TAIL` starts Cauchy immediately and keeps it active through that endpoint. Adding a source clears the tail setting and endpoint counts. The separate Cauchy cursor continues modulo 2³¹. An endpoint allows at most 2³¹ Cauchy rows.

Rolling weights are 16-bit values. Cauchy row `k` uses the inverse of `(0x80000000 OR k) XOR (s mod 2³¹)` in GF(2³²) for source `s`. Both read the same buffer in [plane order 0, 2, 1, 3](docs/math/01-fields-and-layout.md). The [row derivation](docs/math/02-general-and-tiny.md) gives the bucket schedule, seed expansion and rank limits.

## Tiny

Every repair has **67 bytes**, even at a configured maximum of one byte. `SERVAL_NORMAL`, `SERVAL_ALL` and `SERVAL_TAIL` use the same Tiny encoder.

| Offset | Meaning |
| --- | --- |
| 0 | `0x80` OR the 7-bit repair label `r` |
| 1 | Low byte of `E` |
| 2–65 | Coded body, four planes of 16 bytes |
| 66 | Weighted sum of full-length flags |

For a payload shorter than 64 bytes, append `01`, zero-fill to 64 and set the flag to 0. A full payload occupies all 64 bytes and has flag 1. The body treats these bytes as four consecutive planes. For `P = 64` through `W = 64` and `P = 128` above it, set `z = r XOR (s mod P)`.

| Part | Weight before summation |
| --- | --- |
| Body | Inverse of `0x80000000 XOR z` in GF(2³²) |
| Flag | Inverse of `0x80 XOR z` in GF(2⁸) |

The label cursor wraps modulo 128. Each label can appear once per endpoint. A variable-length stream at `M = 64` can need a [separate binary solve](codec_details.md#4-tiny-mode) before delivering a known body. Other configurations determine the flag in advance.

## Priority

Start by reading the **20-byte header**. Multibyte integers are little-endian. A source of length `n` contributes `LE16(n + 1)`, one tier byte (`0` HIGH, `1` MED, `2` LOW) and the payload. The two length bytes count neither themselves nor any padding.

| Offset | Field | How to read it |
| --- | --- | --- |
| 0 | `hdr_mode` | Field family, scope bits and support format |
| 1 | `epoch_lo8` | Low byte of the stream epoch |
| 2–3 | `wire_qwire` | Number of field units, also the length of each wire plane |
| 4–5 | `avail_span` | Number of positions immediately before `E`, from 1 through `W` |
| 6–13 | `mask_or_runs` | Which of those positions actually contribute |
| 14–15 | `crc16_le` | Header and context check |
| 16–17 | `ord16` | Row number or bank index |
| 18–19 | `end_lo16` | Low 16 bits of `E` |

### Read an actual header

The [first Priority repair](codec_details.md#recover-two-important-packets-while-two-others-are-missing) at epoch zero is as follows. Bytes after the gap are the body.

```text
b5 00 04 00 0e 00 00 04 00 00 00 00 00 00 58 9e 40 00 0e 00   67 00 00 b5
```

`b5` means byte arithmetic, HIGH only and a bitmap. The span and endpoint are both 14, so the oldest position is sequence 0. The mask is `0x0400`, selecting only sequence 10. Row `0x40` multiplies `02 00 00 a5` by `bd`. That explains both the coded length `67 00` and the last byte `b5`.

<details>
<summary>How do the mode bits select the row and body layout?</summary>

Let `L` be three plus the longest included payload. The frame length is `20 + u × wire_qwire`, where `wire_qwire = ceil(L / u)`. Shorter contributors act as if zero-extended. The header never transmits the workspace stride.

| High nibble and scope bits | u | Row number | Body |
| --- | ---: | --- | --- |
| `0xB0` family | 1 | 0–73 through `W = 128`, otherwise 0–14 | Byte equation in logical order |
| `0xC0` family | 2 | 0–32,767 | `PRIORITY_16`, even logical offsets followed by odd offsets |
| `0xA0` family, ordinary scope | 4 | 0–65,535 | Promoted `PRIORITY_8` Cauchy equation in four planes |
| `0xAC` through `0xAF` | 4 | Bank 0–3 | Special fourth row, 16-bit weight in the **four-plane** format |

Ordinary scope bits are `0x04` for explicitly HIGH-only support and `0x08` for broader or fallback support. The special fourth row sets both bits, requires `W ≤ 128` and uses the [bank construction](docs/math/03-priority.md). For the four-plane format, consecutive logical bytes in each group of four become the entries of planes 0, 2, 1 and 3, respectively. The wire concatenates the four resulting planes.

The low two bits describe support. Position 0 always means `E − avail_span`.

| Bits | Representation of bytes 6–13 |
| ---: | --- |
| 0 | All positions, descriptor zero |
| 1 | 64-bit bitmap, least significant bit first |
| 2 | Up to four pairs of one-byte start and length, unused pairs zero |
| 3 | One-byte start, one-byte width, then a 48-bit bitmap relative to that start |

When a filtered set is too fragmented, a normal request can widen to the whole span if every length is eligible. Otherwise the encoder can use the last four runs or a suffix bitmap ending at the newest eligible position, choosing the one that covers more packets and preferring the bitmap on a tie. Use the actual descriptor to reconstruct the equation.

</details>

<details>
<summary>What exactly does the CRC cover?</summary>

`compute_uep_hdr_crc16` uses polynomial `0x1021`, initial value `0xffff`, high bit first, with no final XOR. Feed it exactly 34 bytes in this order.

```text
header bytes 0–13  ||  LE32(ord16)  ||  LE64(epoch)  ||  LE64(E − 1)
```

The row number expands to four bytes and the last term is the **newest source sequence**. The body is outside this check. For the header above the result is `0x9e58`, stored as `58 9e`.

</details>

## Where do the bytes go?

Call `serval_plan` with the same parameters and limits you will use for creation. Allocate two independent buffers aligned to `SERVAL_ALIGNMENT_BYTES` (64). A callback adds `round64(max(64, M))` scratch bytes to the decoder. The plan already includes the handle, scratch, backend and alignment.

These are **public workspace bytes** on a 64-bit Linux Release build with default limits and no callback. The last column is a separate output buffer.

| Configuration | Encoder | Decoder | Maximum repair |
| --- | ---: | ---: | ---: |
| General, `W = 128`, 1,408 B variable | 222,336 | 1,211,648 | 1,420 |
| General, `W = 128`, 1,408 B fixed | 221,568 | 1,209,280 | 1,416 |
| General, `W = 1,024`, 1,408 B fixed | 1,719,680 | 2,925,888 | 1,416 |
| Tiny, `W = 64`, 64 B variable | 4,544 | 25,728 | 67 |
| Tiny, `W = 128`, 64 B variable | 8,640 | 32,384 | 67 |
| Priority, `W = 128`, 1,200 B variable | 168,768 | 470,784 | 1,224 |

<details>
<summary>Why can a decoder with a short window still use a lot of memory?</summary>

General has a `U × V` matrix of four-byte coefficients. At `W = 128` and default limits, `V = 320` and the matrix alone uses `4 × 256 × 320 = 327,680` bytes. Raising `U` to 16,384 forces `V` to at least 16,384. That matrix alone takes 1 GiB.

The encoder retains `W` coded packets. Rolling adds 24, 48, 192 or 384 buckets, four moments and a scratch packet. The decoder's logical ring has `R = W + J + 128` positions. It allocates `max(R + 32, W + J + U + 16)` positions, uses available ring space for pivot payloads and reserves `Q` deferred bodies. The rolling cache reserves 0, 36, 68, 196 or 388 coded packets by window range. The allocation also includes masks, indices, packet scratch and a delivery queue.

Tiny uses 64 or 128 physical source positions at the encoder and `W + J` at the decoder. Its delivery array has `V + 1` entries. Priority rounds the encoder ring up to a power of two and does the same for `W + J + 64` at the decoder. Logical coverage still obeys `W`.

</details>

## Where should I look in the code?

| Question | Start here |
| --- | --- |
| How are lengths, pointers, batch progress and endpoints checked? | [C entry points](src/serval_c.cpp) |
| Where do coefficients come from? | [Tier and field helpers](src/internal/v2_common/v2_primitives.hpp) and [row generator](src/internal/v2_common/v2_primitives.cpp) |
| Where does a row touch packets? | [R4](src/internal/v2_stream/r4_stream.cpp), [M2-DEC](src/internal/v2_stream/m2_dec.cpp), [Tiny](src/internal/v2_stream/t32_stream.cpp), [Priority](src/internal/v2_stream/uep_stream.cpp) |
| How are the fields implemented? | [Tower arithmetic](src/internal/core/tower.hpp), [lookup tables](src/internal/core/tower_tables.cpp), [SIMD guide](simd_details.md) |
| Which CPU path runs? | [Detection](src/serval_cpuid.cpp), [kernel table](src/internal/kernels/kernels_dispatch.cpp), [stream dispatch](src/internal/v2_stream/v2_stream_kernels_dispatch.hpp) |
| What is proved and what is tested? | [Proof map](docs/math/04-proofs-and-bounds.md), [Lean project](proofs/serval_v2_bounds/README.md), [native tests](tests/), [streaming test coverage](fuzz/README.md), [arithmetic examples](scripts/verify_doc_examples.py) |
