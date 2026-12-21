# Serval Integration & Usage Guide

Serval provides one unified, zero-dependency causal sliding-window erasure-coding API in **C99** ([`include/serval/serval.h`](../include/serval/serval.h)) and **C++20** ([`include/serval/serval.hpp`](../include/serval/serval.hpp)), with first-party **[Rust](../bindings/rust/README.md)**, **[Go](../bindings/go/README.md)**, and **[Python](../bindings/python/README.md)** bindings.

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

---

## 2. Choosing `serval_options_t` / `serval::Options`

`serval_options_default(&opts)` (or `serval::Options opts{}`) initializes sensible defaults (`window_packets = 128`, `max_packet_bytes = 1408`, `reorder_packets = SERVAL_AUTO`, `pending_repairs = SERVAL_AUTO`, `isa = SERVAL_AUTO`, `enable_priority = 0`, `fixed_size = 0`). `max_packet_bytes` must be at least `1`; individual packet payloads may be `0..max_packet_bytes` bytes when `fixed_size = 0` (setting `fixed_size = 1` requires every input packet to have exact length `max_packet_bytes`). Serval selects the internal wire and solver regime in strict top-to-bottom precedence (**Priority** $`\to`$ **Tiny** $`\to`$ **General**):

| Precedence & Workload | Selection Rule (`serval_options_t`) | Behavior |
| :--- | :--- | :--- |
| **1. Tiered live video & SFU media relays (`0..16,383 B`, `W = 16..256`)** | `enable_priority = 1`, `window_packets = 16..256`, `max_packet_bytes = 1..16383` | Tags packets `SERVAL_HIGH`, `SERVAL_MED`, or `SERVAL_LOW` without padding (`20 B` `CRC-16/CCITT`-protected header + active wire watermark), solves `SERVAL_HIGH` first via H-first Schur RREF, uses `15`-row `GF(2^8)` normalized Cauchy when `W <= 240` and `W + 2 * effective_pending_repairs <= 240` with lossless `GF(2^8) -> GF(2^32)` promotion on `SERVAL_TAIL` or 15-row endpoint exhaustion, and uses `GF(2^16)` Cauchy (`32,768` ordinals/endpoint) when `W > 240` or `W + 2 * effective_pending_repairs > 240`. |
| **2. Tiny real-time packets (`0..64 B` VoIP / games / control, `W <= 128`)** | `enable_priority = 0`, `max_packet_bytes = 1..64`, `window_packets = 1..128` | Automatically selects `67`-byte shifted-Cauchy framing (`110 ns` emit, `160–270 ns` per-repair ingest `p50` at `W = 64` in `30.56 KiB` caller workspace; layout-calculated `42.06 KiB` at `W = 128`). Keep `fixed_size = 0` to accept variable `0..max_packet_bytes` lengths (`fixed_size = 1` requires exact `max_packet_bytes` inputs). |
| **3a. Variable-length general streams (`0..65,536 B`, `S_max > 64` or `W > 128`)** | `enable_priority = 0`, `fixed_size = 0`, and (`max_packet_bytes > 64` or `window_packets > 128`) | Prepends a 4-byte length frame internally (`8 + coded_bytes` wire B), emits rolling `R4` repairs on the six profile windows (`64, 128, 1024, 4096, 8192, 16384`), and overflows seamlessly to `GF(2^32)` Cauchy equations (`SERVAL_TAIL` for stationary bursts). |
| **3b. Fixed-size 4-byte-aligned general streams (`S % 4 == 0`, `S > 64` or `W > 128`)** | `enable_priority = 0`, `fixed_size = 1`, `max_packet_bytes = S` | Fast fixed-size path (`fast_general_fixed`): skips the internal length-framing copy (`8 + S` wire B; at `S = 1,408 B`: `361–371 ns` emit at `W = 128`, `640–651 ns` at `W = 1,024`, `30 ns` median in-order source ingest, `8.30 GB/s` decode at `W = 128, 5%` loss). |

---

## 3. C++20 Zero-Allocation & Priority Streaming Examples

### 3.1 Caller-Owned Workspace & Frozen-Window `SERVAL_TAIL` Recovery

```cpp
#include <serval/serval.hpp>
#include <cstdlib>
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
    serval::Options opts{};
    opts.window_packets = 1024u;
    opts.max_packet_bytes = 1408u;
    opts.fixed_size = 1u; // Exact 1,408 B packets -> skips length-framing copy

    size_t enc_bytes = 0u, dec_bytes = 0u, max_rep = 0u;
    if (opts.encoder_workspace_bytes(enc_bytes) != SERVAL_OK ||
        opts.decoder_workspace_bytes(dec_bytes) != SERVAL_OK ||
        opts.repair_max_bytes(max_rep) != SERVAL_OK) return 1;

    // Pre-allocate 64-byte-aligned caller arenas once per stream (exception/leak-safe):
    AlignedArena enc_mem = make_arena(enc_bytes);
    AlignedArena dec_mem = make_arena(dec_bytes);

    serval::Encoder enc(opts, {enc_mem.get(), enc_bytes});
    serval::Decoder dec(opts, {dec_mem.get(), dec_bytes});
    if (!enc || !dec) return 1;

    std::vector<uint8_t> pkt(1408u, 0x42u), wire(max_rep), rx(1408u);
    for (uint64_t seq = 0u; seq < 32u; ++seq) {
        pkt[0] = static_cast<uint8_t>(seq);
        if (enc.add_source(seq, pkt) != SERVAL_OK) return 1;
        if (seq < 10u || seq >= 16u) { // Drop a 6-packet burst [10..15]
            if (dec.add_source(seq, pkt) != SERVAL_OK) return 1;
        }
    }

    // Request SERVAL_TAIL from the first repair of a frozen-window burst:
    for (unsigned r = 0u; r < 6u; ++r) {
        serval::Frame fr{};
        if (enc.emit_repair(wire, fr, {SERVAL_TAIL, 0u, 0u}) != SERVAL_OK) return 1;
        if (dec.add_repair(fr.end, {wire.data(), fr.bytes}) < 0) return 1;
    }

    unsigned recovered = 0u;
    for (;;) {
        serval::Packet out_pkt{};
        const serval::Status st = dec.pop_recovered(rx, out_pkt);
        if (st == SERVAL_EMPTY) break;
        if (st != SERVAL_OK || rx[0] != static_cast<uint8_t>(out_pkt.seq)) return 1;
        ++recovered;
    }
    return (recovered == 6u) ? 0 : 1;
}
```

### 3.2 3-Tier Priority Video (`enable_priority = 1`)

When `opts.enable_priority = 1u`, construct a priority `Encoder`/`Decoder` and tag keyframes/headers with `SERVAL_HIGH`, temporal references with `SERVAL_MED`, and leaf frames with `SERVAL_LOW`:

```cpp
#include <serval/serval.hpp>
#include <cstring>
#include <vector>

int main() {
    serval::Options opts{};
    opts.window_packets = 128u;
    opts.max_packet_bytes = 1200u;
    opts.enable_priority = 1u;

    size_t max_rep = 0u;
    if (opts.repair_max_bytes(max_rep) != SERVAL_OK) return 1;

    serval::Encoder enc(opts);
    serval::Decoder dec(opts);
    if (!enc || !dec) return 1;

    const std::vector<uint8_t> idr_slice(1100u, 0x11u);
    const std::vector<uint8_t> mid_p_slice(640u, 0x22u);
    const std::vector<uint8_t> leaf_slice(280u, 0x33u);
    std::vector<uint8_t> wire(max_rep), rx(opts.max_packet_bytes);

    // Tag each variable-length packet with its importance tier (no MTU padding):
    if (enc.add_source(0u, idr_slice, SERVAL_HIGH) != SERVAL_OK ||
        enc.add_source(1u, mid_p_slice, SERVAL_MED) != SERVAL_OK ||
        enc.add_source(2u, leaf_slice, SERVAL_LOW) != SERVAL_OK) return 1;

    // SERVAL_NORMAL cycles HIGH -> HIGH+MED -> ALL across emissions (with empty-tier fallback),
    // or request SERVAL_HIGH_ONLY / SERVAL_HIGH_MED / SERVAL_ALL / SERVAL_TAIL explicitly
    // (explicit HIGH_ONLY / HIGH_MED return SERVAL_EMPTY if that tier subset is empty):
    serval::Frame fr{};
    if (enc.emit_repair(wire, fr, {SERVAL_HIGH_ONLY, 0u, 0u}) != SERVAL_OK) return 1;

    // Even if BOTH packet 0 (HIGH) and packet 2 (LOW) are dropped, a single HIGH_ONLY
    // repair recovers the SERVAL_HIGH keyframe immediately while LOW remains missing:
    if (dec.add_source(1u, mid_p_slice, SERVAL_MED) != SERVAL_OK) return 1;
    if (dec.add_repair(fr.end, {wire.data(), fr.bytes}) < 0) return 1;

    serval::Packet out_pkt{};
    if (dec.pop_recovered(rx, out_pkt) != SERVAL_OK || out_pkt.seq != 0u ||
        out_pkt.priority != SERVAL_HIGH || out_pkt.bytes != idr_slice.size() ||
        std::memcmp(rx.data(), idr_slice.data(), idr_slice.size()) != 0) return 1;
    return 0;
}
```

---

## 4. Pure C99 Usage (`include/serval/serval.h`)

See [`examples/stream_c_example.c`](../examples/stream_c_example.c) for a complete runnable C99 program:
1. Initialize options with `serval_options_default(&opts)`.
2. Query sizes via `serval_encoder_workspace_bytes`, `serval_decoder_workspace_bytes`, and `serval_repair_max_bytes`.
3. Pass `64`-byte-aligned (`SERVAL_ALIGNMENT_BYTES`) caller memory to `serval_encoder_create` and `serval_decoder_create`.
4. Feed contiguous 0-based source sequence numbers to `serval_encoder_add_source`, transmit `(frame.end, wire[0..frame.bytes))` alongside your transport datagram header, feed surviving sources and repairs to `serval_decoder_add_source` / `serval_decoder_add_repair`, and drain `serval_decoder_pop_recovered` until it returns `SERVAL_EMPTY`.
5. Reuse handles across stream resets with `serval_encoder_reset(enc, new_epoch)` and `serval_decoder_reset(dec, new_epoch)` (`0` allocations).

---

## 5. Thread Safety, Transport Integrity & Language Bindings

- **Concurrency (`Send` / `!Sync` per handle):** Distinct `serval_encoder_t` and `serval_decoder_t` instances share only immutable read-only lookup tables and run concurrently across any number of threads with zero lock contention. Concurrent calls on the *same* handle require external synchronization.
- **Authenticated Transport:** Linear erasure codes and priority `CRC-16/CCITT` headers protect against packet drops and accidental framing mismatches, not adversarial forgery. Over untrusted networks, run Serval inside an authenticated encrypted transport (QUIC, DTLS, SRTP, or WireGuard).
- **Bindings:**
  - **Rust ([`bindings/rust/`](../bindings/rust/README.md)):** `cd bindings/rust && cargo test --workspace --release && cargo run --example demo`
  - **Go ([`bindings/go/`](../bindings/go/README.md)):** `cd bindings/go && ./build_native.sh && go test -race -count=1 ./... && go run ./cmd/demo`
  - **Python ([`bindings/python/`](../bindings/python/README.md)):** `cd bindings/python && python3 -m pip install -e . --no-build-isolation && python3 -B -m pytest && python3 -B demo.py`
