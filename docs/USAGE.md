# Serval Integration & Usage Guide

Serval provides one unified, zero-dependency causal sliding-window erasure-coding API in **C99** ([`include/serval/serval.h`](../include/serval/serval.h), exact `21` exports) and **C++20** ([`include/serval/serval.hpp`](../include/serval/serval.hpp)), with Edge ARM64 packaging (iOS SwiftPM/XCFramework, Android NDK 16 KiB pages, Raspberry Pi) and first-party **[Rust](../bindings/rust/README.md)**, **[Go](../bindings/go/README.md)**, **[Python](../bindings/python/README.md)**, and freestanding WebAssembly `SIMD128` (**[`bindings/wasm/`](../bindings/wasm/serval.mjs)**) bindings.

---

## 1. Building & Linking (`CMake` / `pkg-config`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix /usr/local
```

Link from CMake (enable `cxx_std_20` when including `<serval/serval.hpp>`):

```cmake
find_package(serval CONFIG REQUIRED)
target_compile_features(my_app PRIVATE cxx_std_20)
target_link_libraries(my_app PRIVATE serval::serval)
```

### Mobile, Edge ARM64 & WebAssembly

- **iOS / macOS / Apple Silicon (SwiftPM & XCFramework):** Add this repository as a SwiftPM package ([`Package.swift`](../Package.swift), `CServal` library target) or build a multi-slice XCFramework with `./scripts/build_ios_xcframework.sh`. Runtime dispatch selects `NEON_V80`, `NEON_PMULL`, or `NEON_SHA3` automatically.
- **Android NDK (16 KiB pages) & Raspberry Pi:** Cross-compile `arm64-v8a`, `armeabi-v7a`, and `x86_64` with `ANDROID_NDK_HOME=/path/to/ndk ./scripts/build_android.sh` (`-DSERVAL_ANDROID_16K_PAGES=ON` is enabled automatically on Android for Android 15+ 16 KiB page alignment). Native Linux ARM64 targets (Raspberry Pi 3/4/5, Neoverse) build with standard CMake using automatic runtime sub-tier dispatch and OS page-size detection (`4 KiB` / `16 KiB` / `64 KiB`).
- **WebAssembly `SIMD128` (`bindings/wasm/`):** Build freestanding zero-import reactor modules (`serval_simd128.wasm` and `serval_scalar.wasm`, `--stack-first` 256 KiB stack guard) with `WASI_SYSROOT=/path/to/wasi-sysroot ./scripts/build_wasm.sh`, then verify bit-exact parity and benchmarks in Node.js with `node bindings/wasm/test_node.mjs`.

---

## 2. Wire Contract (`serval_stream_params_t`) vs. Receiver Caps (`serval_decoder_limits_t`)

Serval separates peer-shared wire parameters (`serval_stream_params_t` / `serval::StreamParams`) from local receiver memory limits and SIMD overrides (`serval_decoder_limits_t` / `serval::DecoderLimits`):

- **Zero-initialization defaults (`0 = auto`):** Zero-initializing `serval_stream_params_t` (or calling `serval_stream_params_default(&params)`) selects `window_packets = 128`, `max_packet_bytes = 1408`, `mode = SERVAL_MODE_AUTO`, and `framing = SERVAL_VARLEN`. Zero-initializing `serval_decoder_limits_t` selects mode-appropriate `max_active_erasures`, `reorder_packets`, `pending_repairs`, and `isa = SERVAL_AUTO` (pass `SERVAL_NONE` to request an explicit `0` for `reorder_packets` or `pending_repairs`).
- **Single sizing & validation call:** `serval_plan(&params, &limits, &plan)` validates configuration and returns resolved limits, exact 64-byte-aligned `encoder_workspace_bytes` and `decoder_workspace_bytes` (allocate separate 64-byte-aligned workspaces for each encoder and decoder handle), and exact wire buffer capacity `max_repair_bytes` (unpadded wire length, e.g., `67 B` in `SERVAL_MODE_TINY`).
- **Status sign, batch-prefix resumption & backpressure rule:** For single-packet calls, every `serval_status_t >= 0` (`SERVAL_OK`, `SERVAL_DEFERRED`, `SERVAL_DUPLICATE`, `SERVAL_DEPENDENT`, `SERVAL_EXPIRED`) means the input packet **was consumed** (do not retry). `SERVAL_DRAIN` (`-10`) and `SERVAL_EMPTY` (`-9`) strictly guarantee that no packet was consumed/emitted/popped; other negative error codes (`SERVAL_SIZE = -2`, `SERVAL_INVALID = -1`, etc.) likewise leave the input unconsumed **except** `SERVAL_INCONSISTENT` returned during `General`-mode deferred-repair replay triggered by `add_source` or `add_repair`, which can occur either **before** (pre-commit) or **after** (post-commit) committing the newly arrived source or repair when an earlier deferred repair fails consistency/framing validation on replay — the triggering item **may already have been committed** (retrying it may return `SERVAL_DUPLICATE`, `SERVAL_INCONSISTENT`, `SERVAL_DRAIN`, or ingest it if pre-commit). For batch calls (`serval_encoder_emit_repair_batch`, `serval_decoder_add_repair_batch`), given valid, non-aliasing progress counters (`out_emitted` / `out_consumed` disjoint from the handle workspace and all descriptors/payloads — aliasing or descriptor-size overflow returns `SERVAL_INVALID` without writing the counter), after successful batch-level validation a negative return status stops at the first failing item **after** a possibly non-empty successfully completed nonnegative-status (`>= 0`) prefix (`*out_emitted > 0` or `*out_consumed > 0`): advance by `*out_emitted` / `*out_consumed` so completed prefix items are not replayed. The failing item at index `*out_emitted` / `*out_consumed` is excluded from the progress counter and remains unemitted/unconsumed **except** when `General`-mode `add_repair_batch` stops on deferred-repair replay `SERVAL_INCONSISTENT`, which can occur either pre-commit or post-commit (both leave `repairs[*out_consumed]` outside `*out_consumed`, and that triggering repair may already have been committed; retrying it may return `SERVAL_DUPLICATE`, `SERVAL_INCONSISTENT`, `SERVAL_DRAIN`, or ingest it if pre-commit). When `limits.on_recovered == NULL`, `add_source` / `add_repair` / `add_repair_batch` returns `SERVAL_DRAIN` (`-10`) before consuming the input whenever pending deliveries must be drained first — in `Tiny`/`Priority` modes when the delivery queue is full or an incoming step could overflow the delivery queue or collide with a pinned undelivered ring slot, and in `General` mode whenever **any** recovered deliveries are pending — prompting the caller to drain `serval_decoder_pop_recovered()` before retrying the unconsumed suffix (or set `limits.on_recovered` for synchronous callback delivery via an internal borrowed callback-scratch buffer valid for the duration of the callback).

| Mode & Workload | Selection Rule (`serval_stream_params_t`) | Behavior |
| :--- | :--- | :--- |
| **1. Tiered live video & SFU media relays (`0..16,383 B`, `W = 16..256`)** | `mode = SERVAL_MODE_PRIORITY` (auto `PRIORITY_8` when `W <= 176` and `W + 2 * pending_repairs <= 240`, else `PRIORITY_16` up to `W = 256`), or explicit `SERVAL_MODE_PRIORITY_8` (`W <= 224`) / `SERVAL_MODE_PRIORITY_16` (`W <= 256`) | Tags packets `SERVAL_HIGH`, `SERVAL_MED`, or `SERVAL_LOW` without padding (`20 B` self-describing `CRC-16/CCITT`-protected header + active wire watermark), solves `SERVAL_HIGH` first via H-first Schur RREF, uses Lean-proven `PriorityWidth128` (`W <= 128`: Row-0-XOR `64`-row projective Cauchy + `{1, z, z^2}` subgroup-coset priority banks + `0xAC` `GF(2^16)`-subfield 4th mixed-scope row) or `15 x 240` (`129 <= W <= 224`) Row-0-XOR `GF(2^8)` normalized Cauchy with lossless `GF(2^8) -> GF(2^32)` Cauchy promotion on `SERVAL_TAIL` or mixed-scope/endpoint overflow, and uses `GF(2^16)` Cauchy (`32,768` ordinals/endpoint) in `PRIORITY_16`. |
| **2. Tiny real-time packets (`0..64 B` VoIP / games / control, `W <= 128`)** | `mode = SERVAL_MODE_TINY`, or `SERVAL_MODE_AUTO` with `max_packet_bytes = 1..64` and `window_packets = 1..128` | Selects self-describing `67`-byte shifted-Cauchy framing (`100–110 ns` emit, `160–221 ns` per-repair ingest `p50` at `W = 64` in `30.56 KiB` caller workspace). Keep `framing = SERVAL_VARLEN` for `0..max_packet_bytes` lengths (`SERVAL_FIXED_SIZE` requires exact `max_packet_bytes` inputs). |
| **3a. Variable-length general streams (`0..65,536 B`, `W = 1..16,384`)** | `mode = SERVAL_MODE_GENERAL` (or `SERVAL_MODE_AUTO` with `S_max > 64` or `W > 128`), `framing = SERVAL_VARLEN` | Prepends a 4-byte length frame internally (`8 + coded_bytes` self-describing wire B), emits tiered coprime pure-XOR CRT + 4 odd-moment rolling repairs across all windows `64..16,384`, and overflows seamlessly to `GF(2^32)` Cauchy equations (`SERVAL_TAIL` for stationary bursts, or direct Cauchy for `W < 64`). |
| **3b. Fixed-size 4-byte-aligned general streams (`S % 4 == 0`)** | `mode = SERVAL_MODE_GENERAL` (or `SERVAL_MODE_AUTO` when `S > 64` or `W > 128`), `framing = SERVAL_FIXED_SIZE`, `max_packet_bytes = S` | Fast fixed-size path (`fast_general_fixed`, when `limits.on_recovered == NULL`): skips the internal length-framing copy (`8 + S` self-describing wire B; for `S <= 64` and `W <= 128`, `SERVAL_MODE_AUTO` selects `SERVAL_MODE_TINY` unless `SERVAL_MODE_GENERAL` is set explicitly). |

---

## 3. C++20 Zero-Allocation & Priority Streaming Examples

### 3.1 Caller-Owned Workspace & Frozen-Window `SERVAL_TAIL` Batch Recovery

```cpp
#include <serval/serval.hpp>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

struct AlignedDeleter {
    void operator()(std::byte* p) const noexcept {
        ::operator delete(p, std::align_val_t{SERVAL_ALIGNMENT_BYTES});
    }
};
using AlignedArena = std::unique_ptr<std::byte[], AlignedDeleter>;

static AlignedArena make_arena(size_t bytes) {
    return AlignedArena(static_cast<std::byte*>(
        ::operator new(bytes, std::align_val_t{SERVAL_ALIGNMENT_BYTES})));
}

int main() {
    serval::StreamParams params = serval::default_stream_params();
    params.window_packets = 1024u;
    params.max_packet_bytes = 1408u;
    params.framing = SERVAL_FIXED_SIZE;

    serval::Plan plan{};
    if (serval::make_plan(params, plan) != SERVAL_OK) return 1;

    AlignedArena enc_mem = make_arena(plan.encoder_workspace_bytes);
    AlignedArena dec_mem = make_arena(plan.decoder_workspace_bytes);

    serval::Encoder enc(params, {enc_mem.get(), plan.encoder_workspace_bytes});
    serval::Decoder dec(params, {dec_mem.get(), plan.decoder_workspace_bytes});
    if (!enc || !dec) return 1;

    std::vector<uint8_t> pkt(1408u, 0x42u), rx(1408u);
    for (uint64_t i = 0u; i < 32u; ++i) {
        pkt[0] = static_cast<uint8_t>(i);
        uint64_t seq = 0u;
        if (enc.add_source(pkt, SERVAL_HIGH, &seq) != SERVAL_OK) return 1;
        if (seq < 10u || seq >= 16u) { // Drop a 6-packet burst [10..15]
            if (dec.add_source(seq, pkt) < 0) return 1;
        }
    }

    // Emit and ingest 6 self-describing SERVAL_TAIL repairs via scatter-gather spans:
    std::vector<std::vector<uint8_t>> bufs(6u, std::vector<uint8_t>(plan.max_repair_bytes));
    serval::MutSpan dst_spans[6]{};
    serval::Frame frames[6]{};
    for (size_t r = 0u; r < 6u; ++r) {
        dst_spans[r] = {bufs[r].data(), bufs[r].size()};
    }
    size_t emitted = 0u, consumed = 0u;
    const serval::Request tail_req{SERVAL_TAIL, 0u, 0u};
    if (enc.emit_repair_batch(dst_spans, frames, emitted, &tail_req) != SERVAL_OK || emitted != 6u) return 1;

    serval::Span rx_spans[6]{};
    for (size_t r = 0u; r < 6u; ++r) {
        rx_spans[r] = {bufs[r].data(), frames[r].bytes};
    }
    if (dec.add_repair_batch(rx_spans, consumed) != SERVAL_OK || consumed != 6u) return 1;

    unsigned recovered = 0u;
    while (auto out_pkt = dec.pop(rx)) {
        if (rx[0] != static_cast<uint8_t>(out_pkt->seq)) return 1;
        ++recovered;
    }
    return (recovered == 6u) ? 0 : 1;
}
```

### 3.2 3-Tier Priority Video (`SERVAL_MODE_PRIORITY`)

```cpp
#include <serval/serval.hpp>
#include <cstring>
#include <vector>

int main() {
    serval::StreamParams params = serval::default_stream_params();
    params.window_packets = 128u;
    params.max_packet_bytes = 1200u;
    params.mode = SERVAL_MODE_PRIORITY;

    serval::Plan plan{};
    if (serval::make_plan(params, plan) != SERVAL_OK) return 1;

    serval::Encoder enc(params);
    serval::Decoder dec(params);
    if (!enc || !dec) return 1;

    const std::vector<uint8_t> idr_slice(1100u, 0x11u);
    const std::vector<uint8_t> mid_p_slice(640u, 0x22u);
    const std::vector<uint8_t> leaf_slice(280u, 0x33u);
    std::vector<uint8_t> wire(plan.max_repair_bytes), rx(params.max_packet_bytes);

    if (enc.add_source(idr_slice, SERVAL_HIGH) != SERVAL_OK ||
        enc.add_source(mid_p_slice, SERVAL_MED) != SERVAL_OK ||
        enc.add_source(leaf_slice, SERVAL_LOW) != SERVAL_OK) return 1;

    const serval::Request hi_req{SERVAL_HIGH_ONLY, 0u, 0u};
    auto fr = enc.try_emit_repair(wire, &hi_req);
    if (!fr) return 1;

    // Even when packet 0 (HIGH) and packet 2 (LOW) are both dropped, one HIGH_ONLY
    // repair recovers the SERVAL_HIGH keyframe immediately while LOW remains missing:
    if (dec.add_source(1u, mid_p_slice, SERVAL_MED) < 0) return 1;
    if (dec.add_repair({wire.data(), fr->bytes}) < 0) return 1;

    auto peek = dec.peek();
    if (!peek || peek->seq != 0u || peek->priority != SERVAL_HIGH) return 1;

    auto out_pkt = dec.pop(rx);
    if (!out_pkt || out_pkt->seq != 0u || out_pkt->bytes != idr_slice.size() ||
        std::memcmp(rx.data(), idr_slice.data(), idr_slice.size()) != 0) return 1;
    return 0;
}
```

---

## 4. Pure C99 Usage (`include/serval/serval.h`)

See [`examples/stream_c_example.c`](../examples/stream_c_example.c) for a complete runnable C99 program:
1. Initialize `serval_stream_params_default(&params)` (and optional `serval_decoder_limits_default(&limits)`).
2. Resolve configuration and workspace sizes in one call via `serval_plan(&params, &limits, &plan)`.
3. Pass `64`-byte-aligned (`SERVAL_ALIGNMENT_BYTES`) caller memory to `serval_encoder_create` and `serval_decoder_create`.
4. Append source payloads via `serval_encoder_add_source(enc, data, bytes, priority, &seq)`, transmit self-describing repair wire bytes `wire[0..frame.bytes)` emitted by `serval_encoder_emit_repair`, ingest surviving sources and repairs via `serval_decoder_add_source` / `serval_decoder_add_repair` (draining via `serval_decoder_pop_recovered` and retrying if `SERVAL_DRAIN` is returned), and inspect/pop recovered packets via `serval_decoder_peek_recovered` and `serval_decoder_pop_recovered` until `SERVAL_EMPTY`.
5. Reuse handles across stream resets with `serval_encoder_reset(enc, new_epoch)` and `serval_decoder_reset(dec, new_epoch)` (`0` allocations).

---

## 5. Thread Safety, Transport Integrity & Language Bindings

- **Concurrency (`Send` / `!Sync` per handle):** Distinct `serval_encoder_t` and `serval_decoder_t` instances share only immutable read-only lookup tables and run concurrently across any number of threads with zero lock contention. Concurrent calls on the *same* handle require external synchronization.
- **Authenticated Transport:** Linear erasure codes and priority `CRC-16/CCITT` headers protect against packet drops and accidental framing mismatches, not adversarial forgery. Over untrusted networks, run Serval inside an authenticated encrypted transport (QUIC, DTLS, SRTP, or WireGuard).
- **Bindings:**
  - **Rust ([`bindings/rust/`](../bindings/rust/README.md)):** `cd bindings/rust && cargo test --workspace --release && cargo run --example demo`
  - **Go ([`bindings/go/`](../bindings/go/README.md)):** `cd bindings/go && ./build_native.sh && go test -race -count=1 ./... && GOEXPERIMENT=cgocheck2 go test -race -count=1 ./... && go run ./cmd/demo`
  - **Python ([`bindings/python/`](../bindings/python/README.md)):** `cd bindings/python && python3 -m pip install -e . --no-build-isolation && python3 -B -m pytest && python3 -B demo.py`
  - **WebAssembly / TypeScript ([`bindings/wasm/`](../bindings/wasm/serval.mjs)):** Zero-import ESM wrapper ([`serval.mjs`](../bindings/wasm/serval.mjs)) and TypeScript declarations ([`serval.d.ts`](../bindings/wasm/serval.d.ts)) — `WASI_SYSROOT=/path/to/wasi-sysroot ./scripts/build_wasm.sh && node bindings/wasm/test_node.mjs`
