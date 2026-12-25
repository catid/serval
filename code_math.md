# Serval: Code <-> Math Cross-Reference

This document maps the streaming algorithms and mathematical structures in **[code_details.md](code_details.md)**, **[math.md](math.md)**, and **[math_details.md](math_details.md)** ([`docs/math/`](docs/math/01-paradigms-and-tower.md)) directly to their C99/C++20 realization: public ABI structs and exports, unified routing rules, wire frame formats, finite-field tower tables, multi-ISA SIMD dispatch tables, workspace layouts, and machine-checked Lean 4 theorems.

## Table of Contents
1. [Public C99 / C++20 Surface & ABI Struct Layouts](#1-public-c99--c20-surface--abi-struct-layouts)
2. [Unified Regime Routing & Wire Frame Layouts](#2-unified-regime-routing--wire-frame-layouts)
3. [32-Bit Artin–Schreier Tower, Tiered CRT & Cryptographic PRF Primitives](#3-32-bit-artinschreier-tower-tiered-crt--cryptographic-prf-primitives)
4. [Streaming Engines (`R4` Tiered CRT + Cauchy Overflow, `M2-DEC`, `T32`, Priority `UEP`)](#4-streaming-engines-r4-tiered-crt--cauchy-overflow-m2-dec-t32-priority-uep)
5. [Multi-ISA SIMD Kernel Tables (`9` Core Slots + `17` Stream Leaves)](#5-multi-isa-simd-kernel-tables-9-core-slots--17-stream-leaves)
6. [Source Layout, Verification Tests & `29`-Theorem Lean 4 Map](#6-source-layout-verification-tests--29-theorem-lean-4-map)

---

## 1. Public C99 / C++20 Surface & ABI Struct Layouts

### 1.1 Headers, Enum Values & Exported Functions (`21` C99 Exports)

- **C99 Header:** [`include/serval/serval.h`](include/serval/serval.h) (symbol version script [`src/serval.map`](src/serval.map), `SERVAL_1.0` ABI with `serval_version() -> "3.0.0"`, CMake manifest [`cmake/c_api.cmake`](cmake/c_api.cmake), entry points in [`src/serval_c.cpp`](src/serval_c.cpp)):
  - **Introspection (`4`):** `serval_version`, `serval_status_string`, `serval_active_isa`, `serval_isa_supported`.
  - **Configuration & Sizing (`1`):** `serval_plan`.
  - **Encoder (`6`):** `serval_encoder_create`, `serval_encoder_destroy`, `serval_encoder_reset`, `serval_encoder_add_source`, `serval_encoder_emit_repair`, `serval_encoder_emit_repair_batch`.
  - **Decoder (`10`):** `serval_decoder_create`, `serval_decoder_destroy`, `serval_decoder_reset`, `serval_decoder_add_source`, `serval_decoder_add_repair`, `serval_decoder_add_repair_batch`, `serval_decoder_peek_recovered`, `serval_decoder_pop_recovered`, `serval_decoder_flush`, `serval_decoder_stats`.
- **Fixed-Width Enum Constants (`sizeof == 4 B`):**
  - `serval_status_t` (`int32_t`): consumed outcomes (`>= 0`, do not retry) `SERVAL_OK = 0`, `SERVAL_DEFERRED = 1`, `SERVAL_DUPLICATE = 2`, `SERVAL_DEPENDENT = 3`, `SERVAL_EXPIRED = 4`; non-consumed / error statuses (`< 0`) `SERVAL_INVALID = -1`, `SERVAL_SIZE = -2`, `SERVAL_ALIGNMENT = -3`, `SERVAL_CAPACITY = -4`, `SERVAL_INCONSISTENT = -5`, `SERVAL_UNSUPPORTED = -6`, `SERVAL_EXHAUSTED = -7`, `SERVAL_NO_MEMORY = -8`, `SERVAL_EMPTY = -9`, `SERVAL_DRAIN = -10`.
  - `serval_isa_t` (`uint32_t`): `SERVAL_AUTO = 0`, `SERVAL_SCALAR = 1`, `SERVAL_NEON = 2`, `SERVAL_SSSE3 = 3`, `SERVAL_AVX128 = 4`, `SERVAL_AVX2 = 5`, `SERVAL_AVX2_GFNI = 6`, `SERVAL_AVX512 = 7`, `SERVAL_AVX512_GFNI = 8`, `SERVAL_WASM_SIMD128 = 9` (`SERVAL_NONE = UINT32_MAX`, `SERVAL_ALIGNMENT_BYTES = 64`).
  - `serval_mode_t` (`uint32_t`): `SERVAL_MODE_AUTO = 0`, `SERVAL_MODE_GENERAL = 1`, `SERVAL_MODE_TINY = 2`, `SERVAL_MODE_PRIORITY = 3`, `SERVAL_MODE_PRIORITY_8 = 4`, `SERVAL_MODE_PRIORITY_16 = 5`.
  - `serval_framing_t` (`uint32_t`): `SERVAL_VARLEN = 0`, `SERVAL_FIXED_SIZE = 1`.
- **C++20 RAII Wrapper:** [`include/serval/serval.hpp`](include/serval/serval.hpp) (`-fno-exceptions -fno-rtti` clean; `serval::StreamParams`, `serval::DecoderLimits`, `serval::Plan`, `serval::Encoder`, `serval::Decoder`, supporting both 64-byte-aligned owned RAII workspaces and caller-supplied `std::span<std::byte>` arenas).

### 1.2 Exact ABI Struct Byte Offsets (LP64 & ILP32)

Compile-time size assertions in [`include/serval/serval.h`](include/serval/serval.h) lock the fixed-width ABI structs across C99 and C++20:

| Struct | Total Size | Byte Offsets & Fields |
| :--- | :---: | :--- |
| `serval_stream_params_t` | `56 B` (LP64 & ILP32) | `0..7` `epoch` (`u64`); `8..11` `window_packets` (`u32`, `0` -> `128`); `12..15` `max_packet_bytes` (`u32`, `0` -> `1408`); `16..19` `mode` (`u32`, `0` = `SERVAL_MODE_AUTO`); `20..23` `framing` (`u32`, `0` = `SERVAL_VARLEN`); `24..55` `code_seed[32]` (`u8[32]`). |
| `serval_decoder_limits_t` | `32 B` (LP64); `24 B` (ILP32) | `0..3` `max_active_erasures` (`u32`, `0` = mode default); `4..7` `reorder_packets` (`u32`, `0` = mode default, `SERVAL_NONE` = explicit `0`); `8..11` `pending_repairs` (`u32`, `0` = mode default, `SERVAL_NONE` = explicit `0`); `12..15` `isa` (`u32`, `0` = `SERVAL_AUTO`); LP64 `16..23` / ILP32 `16..19` `on_recovered` (`serval_recovered_fn`); LP64 `24..31` / ILP32 `20..23` `user_context` (`void*`). |
| `serval_plan_t` | `56 B` (LP64); `44 B` (ILP32) | `encoder_workspace_bytes` (`size_t`), `decoder_workspace_bytes` (`size_t`), `max_repair_bytes` (`size_t`), plus resolved `window_packets`, `max_packet_bytes`, `resolved_mode`, `framing`, `max_active_erasures`, `reorder_packets`, `pending_repairs`, and `resolved_isa` (`u32` each). |
| `serval_request_t` | `12 B` (LP64 & ILP32) | `0..3` `scope` (`u32`: `SERVAL_NORMAL=0`, `SERVAL_HIGH_ONLY=1`, `SERVAL_HIGH_MED=2`, `SERVAL_ALL=3`, `SERVAL_TAIL=4`); `4..7` `span` (`u32`); `8..11` `max_source_bytes` (`u32`). |
| `serval_frame_t` | `16 B` (LP64 & ILP32) | `0..7` `end` (`u64`: exclusive window endpoint $`E_r = \mathrm{newest\_seq} + 1`$); `8..11` `bytes` (`u32`: wire bytes written); `12..15` `flags` (`u32`). |
| `serval_packet_t` | `16 B` (LP64 & ILP32) | `0..7` `seq` (`u64`); `8..11` `bytes` (`u32`); `12..15` `priority` (`u32`: `SERVAL_HIGH=0`, `SERVAL_MED=1`, `SERVAL_LOW=2`). |
| `serval_stats_t` | `56 B` (LP64 & ILP32) | `0..7` `recovered`; `8..15` `dependent`; `16..23` `inconsistent`; `24..31` `expired`; `32..39` `projected` (all `u64`); `40..43` `pivots`; `44..47` `variables`; `48..51` `deferred`; `52..55` `queued` (all `u32`). |

---

## 2. Unified Regime Routing & Wire Frame Layouts

### 2.1 `resolve_config` Selection Precedence (`src/serval_c.cpp`)

`resolve_config` evaluates regimes in strict top-to-bottom precedence (**Priority** $`\to`$ **Tiny** $`\to`$ **General**):

| Internal Backend | Trigger (`serval_stream_params_t`) | Parameter Bounds & Auto Defaults (`0` / `SERVAL_NONE`) | Max Repair Wire Bytes (`plan.max_repair_bytes`) |
| :--- | :--- | :--- | :--- |
| **Priority (`BackendKind::Priority`)** | `SERVAL_MODE_PRIORITY` (`PRIORITY_8` for $`16 \le W \le 176`$, `PRIORITY_16` for $`177 \le W \le 256`$), or explicit `PRIORITY_8` ($`16 \le W \le 224`$) / `PRIORITY_16` ($`16 \le W \le 256`$) | $`1 \le S_{\max} \le 16{,}383`$; `u_cap` def `64` ($`\le 256`$), `v_max = min(max(2*u_cap, 128), 512)`; `J` def `32` ($`\le 64`$), `Q` def `0` ($`\le 64`$); `PRIORITY_8` validates $`W + 2Q \le 240`$ and selects `PriorityWidth128` ($`16 \le W \le 128`$: `74` `GF(2^8)` rows `0..73` + `0xAC` `GF(2^16)`-subfield 4th row) or `15 x 240` ($`129 \le W \le 224`$) `GF(2^8)` normalized Cauchy solely from $`W`$ + `GF(2^32)` promotion (`65,536` promoted ordinals/endpoint); `PRIORITY_16` uses `GF(2^16)` Cauchy. | `20 + u_max * ceil((3 + S_max) / u_max)` where `u_max = 4` for `PRIORITY_8` (accommodates `GF(2^32)` promotion; `1,224 B` at `S_max = 1,200`) and `u_max = 2` for `PRIORITY_16`. |
| **Tiny (`BackendKind::Tiny`)** | `SERVAL_MODE_TINY`, or `SERVAL_MODE_AUTO` with $`1 \le S_{\max} \le 64`$ and $`1 \le W \le 128`$ | `u_cap` def `32` ($`\le 128`$), `v_max = min(max(2*u_cap, 64), 128)`; `J` def `16` ($`\le 64`$), `Q` def `16` ($`\le 64`$). (`SERVAL_VARLEN` accepts `0..S_max` B; `SERVAL_FIXED_SIZE` requires `bytes == S_max`.) | Exact **`67 B`** (`kT32WireBytes`). |
| **General (`BackendKind::General`)** | `SERVAL_MODE_GENERAL`, or `SERVAL_MODE_AUTO` with $`S_{\max} \gt 64`$ or $`W \gt 128`$ | $`1 \le W \le 16{,}384`$, $`1 \le S_{\max} \le 65{,}536`$; `u_cap` def `256` ($`\le 16{,}384`$), horizon-bounded `v_max = min(2*u_cap, max(u_cap, W + J + 128), 32768)`; `J` def `64` ($`\le 64`$), `Q` def `64` ($`\le 64`$). Coded slot $`S = \lceil(S_{\max}+4)/4\rceil \cdot 4`$ (`SERVAL_VARLEN`) or $`\lceil S_{\max}/4\rceil \cdot 4`$ (`SERVAL_FIXED_SIZE`). | Exact **`8 + S`** B. |

### 2.2 Self-Describing Repair Wire Frame Formats

1. **General Streaming (`8 + S` bytes, [Ch. 2 §2.1–§2.2](docs/math/09-serval-v2-streaming.md#21-tiered-coprime-pure-xor-crt--4-odd-gf216-moments)):**
   - Bytes `0..7`: Big-endian 64-bit self-describing header `(is_cauchy << 63) | ((win_end & 0xFFFFFFFF) << 31) | (ord31 & 0x7FFFFFFF)`:
     - `bit 63 == 0`: Tiered pure-XOR CRT + 4 odd-moment rolling ordinal $`r \in [0, 2^{31})`$ (valid across all windows $`64 \le W \le 16{,}384`$; rejected as `SERVAL_INCONSISTENT` on narrow windows $`W \lt 64`$).
     - `bit 63 == 1`: Top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy overflow ordinal $`k \in [0, 2^{31})`$ emitted from a persistent Cauchy cursor wrapping modulo $`2^{31}`$ across endpoints.
     - `bits 62..31`: `end_lo32` ($`E_r \bmod 2^{32}`$, unwrapped via signed-32 delta against the decoder's 64-bit causal frontier).
   - Bytes `8..(8 + S - 1)`: Planar `[p0, p2, p1, p3]` coded combination. When `framing == SERVAL_VARLEN`, each source packet is framed as `[len32_le (4 B) || payload (bytes B) || 0x00*]` and unframed/validated (`recovered_len <= max_packet_bytes` and trailing pad bytes `== 0`) before delivery; `SERVAL_FIXED_SIZE` with $`S_{\max} \bmod 4 = 0`$ skips length framing (`fast_general_fixed`).
2. **Tiny `T32` Framing (`67` bytes, [Ch. 2 §2.4](docs/math/09-serval-v2-streaming.md#24-automatic-67-byte-shifted-cauchy-tiny-framing-t32)):**
   - Bytes `0..1`: Big-endian `0x8000 | ((r & 0x7F) << 8) | (E_r & 0xFF)`.
   - Bytes `2..65`: 64-byte planar $`\mathbb{F}_{2^{32}}`$ shifted-Cauchy body $`\bigoplus_{s \in I_r} (\mathtt{0x80000000} \oplus x_r \oplus y_s)^{-1} B_s`$ ($`x_r = r \bmod 128`$, $`y_s = s \bmod P_{\mathrm{phys}}`$ with $`P_{\mathrm{phys}} = 64`$ if $`W \le 64`$ else $`128`$).
   - Byte `66`: 1-byte `0x11D` $`\mathbb{F}_{2^8}`$ length-flag marker $`\bigoplus_{s \in I_r} f_s (\mathtt{0x80} \oplus x_r \oplus y_s)^{-1}`$.
3. **Priority Media Framing (`20 + u * wire_qwire` bytes, `kUepWireHeaderBytes = 20`, [Ch. 3 §3.4](docs/math/11-serval-v2-uep-streaming.md#34-20-byte-crc-16ccitt-protected-support-header)):**
   - Byte `0`: `hdr_mode` — high nibble wire field (`0xA0` = `GF(2^32)` / `0xAC` subfield, `0xB0` = `GF(2^8)` `PriorityWidth128`/NormCauchy, `0xC0` = `GF(2^16)`); low nibble support format (`0` = `All`, `1` = `Mask64`, `2` = `Runs4`, `3` = `AnchorMask48`) plus scope bits (`0x04` = `ExplicitHOnly`, `0x08` = `FallbackNonH`; `0x0C` selects the 2-plane `GF(2^16)`-subfield promoted 4th row `0xAC..0xAF` exclusively when `wire_family == 0xA0, W <= 128, ord16 < 4`, failing closed otherwise).
   - Byte `1`: `epoch_lo8` (`session_epoch & 0xFF`).
   - Bytes `2..3`: `wire_qwire` (`LE16`, active per-plane payload length).
   - Bytes `4..5`: `avail_span` (`LE16`, covered causal window span $`w_r \in [1, 256]`$).
   - Bytes `6..13`: `support_desc` (`LE64`, active-support bitmask/run descriptor encoding $`S_r \subseteq I_r`$).
   - Bytes `14..15`: `crc16_le` (`LE16`, `CRC-16/CCITT` `poly = 0x1021, init = 0xFFFF` computed over `header[0..13] || LE32(ord16) || LE64(session_epoch) || LE64(end - 1)`).
   - Bytes `16..17`: `ord16` (`LE16`: `0..73` for `PriorityWidth128` `GF(2^8)` at $`W \le 128`$, `0..3` bank index for `0xAC..0xAF` `GF(2^16)`-subfield 4th row at $`W \le 128`$, `0..14` for `15 x 240` `GF(2^8)` NormCauchy at $`129 \le W \le 224`$, `0..32767` for `GF(2^16)`, `0..65535` for promoted `GF(2^32)`).
   - Bytes `18..19`: `end_lo16` (`LE16`: low 16 bits of $`E_r = \mathrm{newest\_seq} + 1`$, unwrapped against the decoder's 64-bit causal frontier and checked by CRC-16 inside `crc16_le`).
   - Bytes `20..end`: Unpadded $`u \cdot q_{\mathrm{wire}}`$ planar payload covering `[L_lo, L_hi, tier, payload]`. Buffer length mismatches return `SERVAL_SIZE`; CRC, epoch, mode, or ordinal mismatches return `SERVAL_INCONSISTENT`.

---

## 3. 32-Bit Artin–Schreier Tower, Tiered CRT & Cryptographic PRF Primitives

| Mathematical Object ([Ch. 1 §2](docs/math/01-paradigms-and-tower.md#2-the-32-bit-iterated-artinschreier-tower), [Ch. 2 §2.1](docs/math/09-serval-v2-streaming.md#21-tiered-coprime-pure-xor-crt--4-odd-gf216-moments)) | Implementation (`src/internal/core/`, `src/internal/v2_common/`) |
| :--- | :--- |
| $`\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(\mathtt{0x11D})`$, $`g_8 = \mathtt{0x02}`$ | `kGf8Poly = 0x11D`, `kGf8Generator = 0x02`, `constexpr kGf8Tables` (log/exp/inv) & column-basis `gf8_affine_matrix(c)` in [`tower.hpp`](src/internal/core/tower.hpp). |
| $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20})`$, $`g_{16} = \mathtt{0x0104}`$ | `Gf16LogExpTables` (`log_table[65536]`, `exp_table[131072]`) lazily initialized once via atomic 3-state `g_gf16_tables_state` in [`tower_tables.cpp`](src/internal/core/tower_tables.cpp) (`0` `.init_array` constructors; pointer cached at handle creation in `R4Encoder::gf16_tbl` and `M2Decoder::gf16_tbl`). |
| $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \mathtt{0x2000})`$ | `gf32_mul`, `gf32_inv`, `gf32_mul_log_with_tables`, `gf32_inv_log_with_tables` (`log_g16(0x2000) = 52470`) in [`tower.hpp`](src/internal/core/tower.hpp). |
| Tiered CRT descriptors & division-free Barrett/Mersenne reduction | `V3CrtTier` (`sizeof == 20 B`), `v3_crt_tier_for_w(W)` (`Tier 0a` `W<=128`: `(7,8,9), taps=2, strides=(2,3,5), inv=(4,3,2), step=5, crt_slots=24`; `Tier 0b` `129<=W<=255`: `(15,16,17), taps=2, strides=(2,3,5), inv=(8,11,7), step=7, crt_slots=48`; `Tier 1` `256<=W<=2048`: `(63,64,65), taps=6, strides=(11,13,17), inv=(23,5,23), step=17, crt_slots=192`; `Tier 2` `W>=2049`: `(127,128,129), taps=8, strides=(11,13,17), inv=(104,69,38), step=17, crt_slots=384`), `mod65535_u64`, `mod255_from_m16`, `v3_barrett_mod{7,9,15,17,63,65,127,129}` (`0` 64-bit `divq`/`__umoddi3`), and `constexpr kV3Gf8OddPows` in [`v2_primitives.hpp`](src/internal/v2_common/v2_primitives.hpp). |
| SipHash-2-4 CRT/odd-moment schedule, Cauchy & `T32` tables | `v3_make_emit_coeffs`, `v3_make_emit_and_1coeff`, `v3_make_row_coeffs`, and `v3_fill_sorted_emit_slots` (4-way ILP `siphash24_prefix16_4tags` over `LE64(epoch) || LE64(ord) || tag` with tags `0x10..0x15` + rotating guard `0x0101010101010101 << (r & 7)` for CRT taps and tags `0x20..0x21` for `wm16[0..3]` — using Galois non-cube `GF(2^16)` weights on Tier 0 so `0` single-erasure zeros occur across all `255` `GF(2^8)` coordinates — while using compact 2-tag SipHash when `taps <= 5`), `cauchy_coeff_gf32`, and `constexpr kTinyTables` in [`v2_primitives.{hpp,cpp}`](src/internal/v2_common/v2_primitives.hpp). |
| Baseline-ISA trailing-zero scan (`0` BMI1 `tzcnt` leaks) | `baseline_ctz32` / `baseline_ctz64` (`bsfl`/`bsfq` inline assembly on x86/x86-64, `std::countr_zero` on ARM64) in [`tower.hpp`](src/internal/core/tower.hpp). |

---

## 4. Streaming Engines (`R4` Tiered CRT + Cauchy Overflow, `M2-DEC`, `T32`, Priority `UEP`)

- **Wrapper Handle Layout & Total Public Workspace Formula (`src/serval_c.cpp`):**
  - `serval_encoder` (`192 B` on LP64) and `serval_decoder` (`192 B` on LP64) are `alignas(64)`, placing **all** hot pointer/counter fields of `serval_encoder` (`bytes 0..63`, `offsetof(serval_encoder, tail_mode) == 63 < 64`) and `serval_decoder`'s General fastpath prefix (`bytes 0..58`, `offsetof(serval_decoder, m2_fast_empty) == 53`, `offsetof(serval_decoder, in_callback) == 58 < 64`) inside **Cache Line 0**.
  - `serval_plan` computes `align_up_64(sizeof(serval_encoder)) + backend_ws` for encoders and `align_up_64(sizeof(serval_decoder)) + cb_scratch_aligned + backend_ws` for decoders (`cb_scratch_aligned == align_up_64(max(64, S_max))` only when `limits->on_recovered != NULL`).
- **Tiered CRT + Odd-Moment Sender & Cauchy Overflow (`src/internal/v2_stream/r4_stream.{hpp,cpp}`):**
  - `R4Encoder` (`alignas(64)`, `320 B` on LP64, magic `"SV3R4ENC"`) allocates `W` raw ring slots + `crt_slots` (`24, 48, 192, 384`) pure-XOR CRT bucket slots + `4` odd-moment slots + `1` scratch slot (`221,568 B` = `0.21 MiB` public `enc_ws` at `W = 128, S = 1,408`; `1,719,680 B` = `1.64 MiB` at `W = 1,024`; `6,315,392 B` = `6.02 MiB` at `W = 4,096`).
  - `r4_encoder_add_source`: During initial window fill ($`t \lt W`$), XORs incoming source into its `3` CRT buckets (`dispatch_stream_xor_1dst` / `packet_xor`) and accumulates `4` odd moments (`dispatch_stream_mul_add_gf8_1src` on Tier 0, `dispatch_stream_mul_add_gf16_1src` on Tiers 1–2); once $`t \ge W`$, runs two-sided `SlideExact` (`dispatch_stream_v3_add_src_slide`) updating the ring slot, evicted/arriving CRT buckets, and `4` odd moments in one streaming sweep (`0` Horner origin shifts, `0` background bank warmups).
  - `r4_encoder_emit_repair` & `r4_encoder_emit_cauchy_overflow`: Evaluates `3 * taps` (`6` on Tier 0, `18` on Tier 1, `24` monotonically sorted on Tier 2) CRT buckets + `4` odd moments via single-pass `dispatch_stream_v3_eval_cache` (or direct Cauchy ring scan for narrow windows $`W \lt 64`$), or 64-packet batched top-bit $`\mathbb{F}_{2^{32}}`$ Cauchy chunks via `dispatch_stream_dot_gf32_1dst`.
- **`M2-DEC` Ring-Backed Rectangular RREF (`src/internal/v2_stream/m2_dec.{hpp,cpp}`):**
  - `sizeof(M2Decoder) <= 832 B` on LP64 / `<= 704 B` on ILP32 (`static_assert`); stack frames bounded to `<= 1,824 B` (`-fstack-usage`-enforced across GCC-13/Clang-20/ARM64).
  - **Ring-Backed Pivot RHS & Public Caller Workspace (`plan.decoder_workspace_bytes` on LP64, callbacks disabled):** Active pivot rows store their coded RHS payloads directly in vacant erased ring slots (`PivotMeta::rhs_ring_slot` + `RingTag::pinned_pivot_plus1`, `ring_alloc_slots = max(R + 32, W + J + U + 16)` with $`R = W + J + 128`$), eliminating a separate $`U \times S`$ pivot arena. With horizon-bounded $`V = \min(2U,\, \max(U,\, W + J + 128),\, 32{,}768)`$, `M2-DEC` workspace scales as $`O(4 U V + (R_{\mathrm{alloc}} + Q + C_{\mathrm{cache}} + 8) S)`$ bytes (`cache_slots = 36` for `W <= 128` and `68` for `129 <= W <= 255` to preserve 4 KiB L1D page-color alignment, `196` on Tier 1, `388` on Tier 2). At `S = 1,408, SERVAL_FIXED_SIZE, U = 256, Q = 64`: **`1,199,488 B` (`1.14 MiB`)** at `W = 128, J = 64` ($`V = 320`$; `1,119,104 B = 1.07 MiB` at `J = 32`), and **`2,916,096 B` (`2.78 MiB`)** at `W = 1,024, J = 64` ($`V = 512`$; `2,870,528 B = 2.74 MiB` at `J = 32`). At extreme `U = 16,384`, $`V`$ is bounded to `16,384` (`W = 128`) or `16,576` (`W = 16,384`), requiring **`1.086–1.121 GiB`** (`1,166,562,624–1,203,656,064 B`, saving `~1.05 GiB` over unbounded $`V = 2U = 32{,}768`$).
  - Known-source CRT + odd-moment cache evaluation (`dispatch_stream_v3_eval_cache`), batched symmetric-difference cache patching (`dispatch_stream_v3_patch_cache_batch`, with adaptive Tier-0 CRT cache activation on `AVX-512+GFNI` and unconditional `6`-read CRT cache on all other ISAs), 1-erasure fused solve (`v3_make_emit_and_1coeff`), `B = 8` right-looking panel RREF (`flush_m2_panel`), closed-form Schechter pure-Cauchy burst solve (`m2_decoder_try_cauchy_batch`), and existential expiration projection (`m2_decoder_project_expired`).
- **Tiny `T32` (`src/internal/v2_stream/t32_stream.{hpp,cpp}`):**
  - `t32_encode_body` / `t32_decode_body`, `dispatch_tiny_dot_gf32_64b_indexed` (emit & multi-source cancel), `dispatch_tiny_scale_gf32_64b` (`3` `VGF2P8AFFINEQB` on `AVX-512+GFNI` or `5` on `AVX2+GFNI` for the factored shifted-inverse 1-hole scale $`\mathtt{0x80000000} \oplus z`$, plus generic `GF(2^32)` Karatsuba scaling for arbitrary RREF elimination coefficients), joint body + persistent $`V`$-column `GF(2)` flag preflight (8 incoming flag equations per repair), and continuous per-endpoint label renewal. LP64 public caller workspace (default `U = 32, V = 64, J = 16, Q = 16`): `4,544 B` (`4.4375 KiB`) encoder + `25,728 B` (`25.125 KiB`) decoder = **`30,272 B` (`29.5625 KiB`)** at `W = 64` (backend: `4,352 B` + `25,536 B`), and layout-calculated `8,640 B` (`8.4375 KiB`) encoder + `32,384 B` (`31.625 KiB`) decoder = **`41,024 B` (`40.0625 KiB`)** at `W = 128` (backend: `8,448 B` + `32,192 B`).
- **Priority `UEP` (`src/internal/v2_stream/uep_stream.{hpp,cpp}`):**
  - Stack frames bounded to `< 4,096 B`; LP64 `GF(2^8)` public caller workspace at `W = 128, S_max = 1,200 B, Q = 0` (including the 2-level dirty-tracked `8,192 B` distinct-ordinal bitmap): `168,768 B` (`164.8125 KiB`) encoder and `410,880 B` (`401.25 KiB`) decoder under SFU benchmark capacities (`U = 32, J = 16`; backend: `168,576 B` + `410,688 B`), or `168,768 B` (`164.8125 KiB`) encoder and `470,784 B` (`459.75 KiB`) decoder under public API auto defaults (`U = 64, V = 128, J = 32`; backend: `168,576 B` + `470,592 B`).
  - Lean-proven `PriorityWidth128` ($`16 \le W \le 128`$, `PriorityWidth128Table` `10,496 B` `.rodata`: `64`-row Row-0-XOR projective Cauchy `0..63` + subgroup-coset priority banks `B0 = {0, 1, 64}` & `B1..B3 = 65..73` + `O(1)` `MRU-1..3` `gf8_lru` scheduler + `0xAC..0xAF` 2-plane `GF(2^16)`-subfield promoted 4th mixed-scope row via fused `stream_uep_dot_gf32_1dst` `sub16` fastpaths) and `15 x 240` ($`129 \le W \le 224`$) Row-0-XOR `GF(2^8)` normalized Cauchy (`NormCauchy15x240Table`, `KernelTable::matmul_gf8` / `xor_buf`), `GF(2^16)` Cauchy (`KernelTable::matmul_gf16`), 2-stage H-first Schur RREF (`var_is_h`, `piv_nnz == 1` singleton harvest), and lossless `GF(2^8) -> GF(2^32)` Cauchy promotion (`emit_promoted_gf32_striped` -> hoisted `UepGf32CauchyInvHoist` + `fused_dot_1dst_gf8_slots_to_gf32`, dispatching single-pass `stream_uep_gf8_to_gf32_dot_1dst_*` across all 10 ISA leaves with `0` workspace staging across up to `65,536` ordinals/endpoint on encode; pivot-only `promote_uep_decoder_gf8_to_gf32` via `convert_gf8_bytes_to_gf32_planes` + `fused_dot_1dst_gf8_slots_to_gf32` known-source cancellation + `O(1)` idle auto-demotion on decode).

---

## 5. Multi-ISA SIMD Kernel Tables (`9` Core Slots + `17` Stream Leaves)

Every SIMD translation unit is compiled in strict per-TU isolation ([`cmake/native_sources.manifest`](cmake/native_sources.manifest), [`CMakeLists.txt`](CMakeLists.txt)) with `-fno-exceptions -fno-rtti -fno-lto`, zero baseline SIMD leakage, zero `.init_array` constructors, and zero hot-loop vector register spills (`tests/audit_isa.py`), gated at runtime by CPUID + `XGETBV` (`src/serval_cpuid.cpp`) on x86-64, `getauxval`/`sysctlbyname`/`IsProcessorFeaturePresent`/`elf_aux_info` (`PMULL` & `SHA3` `EOR3`) on ARM64, and `SERVAL_HAS_WASM_SIMD128_KERNELS` on WebAssembly:

1. **9-Slot `serval::KernelTable` ([`src/internal/kernels/kernels.hpp`](src/internal/kernels/kernels.hpp)):**
   - Slots (`9`): `xor_buf`, `scale_gf8`, `mul_add_gf8`, `scale_gf16`, `mul_add_gf16`, `scale_gf32`, `mul_add_gf32`, `matmul_gf8`, `matmul_gf16`.
   - Backends (`11` tables across `9` public `serval_isa_t` values): `kernels_scalar.cpp`, `kernels_neon.cpp` (`kNeonKernelTable` strict baseline `ARMv8.0-A` with `0` `+crypto` instructions), `arm64_pmull/kernels_neon_pmull.cpp` (`kNeonPmullKernelTable` isolated `ARMv8.0-A+Crypto`), `kernels_neon_sha3.cpp` (`ARMv8.2-A+sha3` `EOR3`), `kernels_ssse3.cpp`, `kernels_avx128.cpp`, `kernels_avx2.cpp`, `kernels_avx2_gfni.cpp`, `kernels_avx512.cpp`, `kernels_avx512_gfni.cpp`, and `wasm/kernels_wasm_simd128.cpp` (`SERVAL_WASM_SIMD128`).
2. **17-Leaf `v2_stream` Jump Tables ([`src/internal/v2_stream/v2_stream_kernels_dispatch.hpp`](src/internal/v2_stream/v2_stream_kernels_dispatch.hpp)):**
   - `tiny_dot_gf32_64b`, `tiny_dot_gf32_64b_indexed`, `tiny_scale_gf32_64b`
   - `stream_dot_gf16_1dst`
   - `stream_v3_eval_cache`, `stream_v3_add_src_slide`, `stream_v3_patch_cache_batch`
   - `stream_dot_gf8_1dst`, `stream_xor_1dst`, `stream_xor3_buf`
   - `stream_scale_gf8_1src`, `stream_mul_add_gf8_1src`, `stream_scale_gf16_1src`, `stream_mul_add_gf16_1src`
   - `stream_dot_gf32_1dst`, `stream_mul_add_gf32_1src`, `stream_uep_dot_gf32_1dst`
   - Implemented across `v2_stream_scalar.cpp`, `v2_stream_neon.cpp`, `v2_stream_neon_sha3.cpp`, `v2_stream_ssse3.cpp`, `v2_stream_avx128.cpp` (pure 128-bit VEX 3-operand), `v2_stream_avx2.cpp`, `v2_stream_tiny_avx2_gfni.cpp` + `v2_stream_uep_avx2_gfni.cpp`, `v2_stream_avx512.cpp`, `v2_stream_tiny_avx512_gfni.cpp` + `v2_stream_uep_avx512_gfni.cpp`, and `v2_stream_wasm_simd128.cpp`.

---

## 6. Source Layout, Verification Tests & `29`-Theorem Lean 4 Map

| Directory / File | Contents & Verification Role |
| :--- | :--- |
| `include/serval/{serval.h,serval.hpp}` | Unified 21-function C99 ABI (`SERVAL_1.0`, `serval_version() == "3.0.0"`) and zero-exception/zero-RTTI C++20 RAII header. |
| `src/serval_c.cpp`, `src/serval_cpuid.cpp`, `src/serval.map` | Unified handle routing, overlap/aliasing guards, wire framing, CPUID/HWCAP dispatch, and ELF symbol version script. |
| `src/internal/core/`, `src/internal/kernels/` | `0x11D`/`0x20`/`0x2000` tower arithmetic, `Gf16LogExpTables`, and 9-slot `KernelTable` across all SIMD TUs. |
| `src/internal/v2_common/`, `src/internal/v2_stream/` | PRFs, `V3CrtTier` + Cauchy overflow, ring-backed `M2-DEC`, `T32`, Priority `UEP`, and 17-leaf SIMD streaming kernels. |
| `tests/test_*.cpp`, `tests/test_abi_c99.c`, `tests/audit_isa.py` | Configuration-dependent CTest suite (`10` C++ verification binaries + `1..3` C99 ABI targets = `13` default CTests covering tower algebra, cross-ISA kernel parity, headers, C99/C++20 ABI, adversarial inputs, frozen-window Cauchy/tail recovery, differential fuzzing, and namespace coexistence; `+3` `fuzz_*_smoke` targets when `SERVAL_BUILD_FUZZERS=ON`) + ELF/ISA/spill/ABI auditor. |
| `fuzz/fuzz_{stream,headers,c_api}.cpp` | 3 Clang `libFuzzer + ASan + UBSan` targets (`cmake/fuzz.cmake`) covering stateful streaming, malformed wire headers/CRC-16, and C99/C++20 batch & option contracts. |
| `bindings/{rust,go,python,wasm}/` | Self-contained Rust (`purrfec-serval` / `purrfec-serval-sys`), Go (`cgo`), Python (`purrfec-serval`, `ctypes` PEP 3118 buffer-protocol), and zero-import freestanding WebAssembly `SIMD128` bindings with zero native codec allocations after handle creation. |
| `docs/diagrams/*.svg`, `scripts/verify_doc_examples.py` | 6 light/dark-safe architectural & algebraic SVG diagrams embedded in [`code_details.md`](code_details.md) plus the standalone executable Python finite-field verifier checking every worked numerical example and `PriorityWidth128` / `T32` / GFNI identity. |
| `proofs/serval_v2_bounds/` | **`29` machine-checked Lean 4 theorems** (`RatelessMdsBound.lean` `8`, `ShiftedCauchy.lean` `8`, `R4RollingBounds.lean` `4`, `PriorityWidth128.lean` `3`, `CrtBucketBounds.lean` `6`) + `AxiomAudit.lean` ([Ch. 4](docs/math/10-serval-v2-formal-proofs.md)). |
