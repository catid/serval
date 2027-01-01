# How to put Serval on a stream

Suppose your transport already sends datagrams with sequence numbers. Call the encoder once per original, send that original immediately and ask for repairs when your bandwidth budget allows. At the receiver, feed surviving originals **and** repairs into one decoder per stream. A late original can unlock more packets.

[Build](#build-and-link) · [Settings](#what-must-the-peers-agree-on) · [Send](#what-should-i-send) · [Receive](#when-should-i-retry) · [Batch example](#how-do-i-repair-a-final-burst) · [Priority example](#how-do-i-protect-a-keyframe) · [Bindings](#which-platforms-can-i-use)

## Build and link

Use CMake 3.22 or newer and a C++20 compiler to build the library. Applications can call it from [C99](../include/serval/serval.h) or use the [C++20 wrapper](../include/serval/serval.hpp). From the repository root on Linux or macOS with a single-configuration generator, run the two examples.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/stream_c_example
./build/stream_example
```

The [C program](../examples/stream_c_example.c) drops packets 20 through 25 and asks for six repairs. It checks all 64 payloads, including zero-length packets. The [C++ program](../examples/stream_example.cpp) interleaves repairs with 320 variable-length sources.

CTest includes a [cyclic burst test](../tests/test_cyclic_burst.cpp). It sends 200 originals followed by 312 tail repairs with a 256-packet General window. Erasing 312 consecutive packets at each of the 512 circular starting positions leaves 200 packets. All starts recover with at most 200 live variables. This bound describes that test pattern.

<details>
<summary>How do I link a separate application?</summary>

To install without test hooks, use a separate build directory. This example installs under a local prefix.

```bash
cmake -S . -B build-lib -DCMAKE_BUILD_TYPE=Release \
  -DSERVAL_BUILD_TESTS=OFF -DSERVAL_BUILD_BENCHMARKS=OFF \
  -DSERVAL_BUILD_EXAMPLES=OFF
cmake --build build-lib --parallel
cmake --install build-lib --prefix /tmp/serval-lib
```

Add the following to your application's CMake project after defining `my_app`. When configuring it, pass `-DCMAKE_PREFIX_PATH=/tmp/serval-lib`.

```cmake
find_package(serval CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE serval::serval)
target_compile_features(my_app PRIVATE cxx_std_20)
```

`serval::serval` is static. Use `serval::serval_shared` if you built the shared library and want dynamic linking. For a C99 caller, omit the C++ compile feature and enable C++ in the project for the static link. With a manual build, compile the C file as C and link the static archive with the C++ driver. The install also provides `serval.pc` under the library directory’s `pkgconfig` folder.

The default configuration uses `-DSERVAL_PGO_MODE=OFF` and `-DSERVAL_SVE2=OFF`. See the [dispatch guide](../simd_details.md) for the optional Linux Arm kernels.

For multi-configuration generators, add `--config Release` to build and install commands and `-C Release` to CTest. The executable may live under `build/Release/`.

</details>

## What must the peers agree on?

Share all of `serval_stream_params_t`. This includes `epoch`, `window_packets`, `max_packet_bytes`, `mode`, `framing` and the 32 bytes of `code_seed`. A mismatch can change the equation even when the repair length looks right.

Zero-initializing the struct gives a window of 128, a maximum of 1,408 bytes, `SERVAL_MODE_AUTO` and `SERVAL_VARLEN`. With those settings a 12-byte packet still uses General.

`SERVAL_VARLEN` accepts lengths from 0 through the resolved `max_packet_bytes`, inclusive. An empty packet has length 0. Every embedded or trailing `0x00` counts toward the length, so `41 00` is two bytes. `SERVAL_FIXED_SIZE` requires every original to have exactly the configured maximum length.

| If you need… | Choose | What to expect |
| --- | --- | --- |
| Voice or control packets up to 64 B in a window up to 128 | `SERVAL_MODE_AUTO` or `SERVAL_MODE_TINY` | 67 B per repair, including the flag byte |
| Other ordinary streams, up to 65,536 B and 16,384 packets | `SERVAL_MODE_AUTO` or `SERVAL_MODE_GENERAL` | 8 B plus a fixed coded length. Force General to use it within Tiny’s range. |
| Three importance tiers, up to 16,383 B and 16–256 packets | `SERVAL_MODE_PRIORITY` | 20 B plus a body sized for the longest included payload, its three framing bytes and field alignment |

Priority selects `SERVAL_MODE_PRIORITY_8` through 176 packets and `SERVAL_MODE_PRIORITY_16` above that. The explicit profiles accept 16–224 and 16–256 respectively. The [wire reference](../code_math.md#which-configuration-did-i-get) explains the other thresholds.

### Plan for the network and the receiver

At 50 packets per second, a full window of 64 spans about 1.28 seconds of sends. You can repair packet 0 as soon as you add it. Once packet 64 enters, new full-window repairs can no longer cover packet 0.

Budget for both kinds of datagram. A General stream with a 1,200-byte maximum needs **1,212 bytes** for a variable-length repair or **1,208 bytes** for a fixed-size repair. To fit a 1,200-byte repair budget with variable lengths, use at most 1,188 payload bytes. Account separately for your transport’s headers and authentication overhead.

1. Call `serval_plan(&params, &limits, &plan)` or `serval::make_plan(params, plan, &limits)`. Use null limits for defaults. Check the status before reading the plan.
2. In C, supply distinct buffers of at least `plan.encoder_workspace_bytes` and `plan.decoder_workspace_bytes`, each aligned to `SERVAL_ALIGNMENT_BYTES` (64). Keep them at stable addresses until after the respective destroy calls. Those calls leave the storage for you to free.
3. In C++, `Encoder(params)` and `Decoder(params)` allocate at construction. Check both objects before use. The [batch example](#how-do-i-repair-a-final-burst) shows how to lend them memory instead.
4. Reserve `plan.max_repair_bytes` for each outgoing repair and `plan.max_packet_bytes` for a recovered packet. Keep data, metadata, workspaces and progress counters disjoint. Reuse your packet buffers after synchronous calls return.

`serval_decoder_limits_t` is local. Size `max_active_erasures` for simultaneous losses, `reorder_packets` for late arrivals and `pending_repairs` for deferred equations. Raising the first can grow memory quadratically. Zero requests defaults. For the last two, use `SERVAL_NONE` to request no allowance. Priority always resolves pending repairs to zero. Check the [limits and sample plans](../code_math.md#which-limits-affect-the-receiver) before allocating.

## What should I send?

- **Original.** `serval_encoder_add_source` assigns consecutive sequence numbers starting at 0. Send the payload with its assigned number and the original tier. General and Tiny require `SERVAL_HIGH`. The receiver calls `serval_decoder_add_source` with the sender’s number, even if packets arrive out of order.
- **Repair.** Call `serval_encoder_emit_repair` and send exactly `frame.bytes` from the output buffer. The receiver passes those bytes to `serval_decoder_add_repair`. The row and endpoint travel in the repair. Keep `serval_frame_t` local.
- **Envelope.** Your transport identifies original or repair, stream and epoch. Verify integrity before decoding. The Priority CRC checks header information and context only. See [security guidance](../SECURITY.md).

Pass a null request for normal scheduling. A `serval_request_t` has fields `scope`, `span` and `max_source_bytes` in that order.

| Request | General | Tiny | Priority |
| --- | --- | --- | --- |
| `SERVAL_NORMAL` | Rolling when eligible, then Cauchy | Next Tiny row | Request HIGH, HIGH + MED, then all, repeating |
| `SERVAL_ALL` | Same as normal | Next Tiny row | Allow all tiers |
| `SERVAL_HIGH_ONLY`, `SERVAL_HIGH_MED` | Unsupported | Unsupported | Limit eligibility to the requested tiers |
| `SERVAL_TAIL` | Cauchy immediately | Next Tiny row | All tiers, 32-bit Cauchy for `_8` or 16-bit Cauchy for `_16` |

Leave the last two fields zero outside Priority. In Priority, `span` limits the most recent positions examined and `max_source_bytes` filters by raw payload length. Zero removes the corresponding restriction. A normal request can widen an empty or unrepresentable tier selection. Explicit filters can return `SERVAL_EMPTY` or cover only a representable subset. The header describes the actual selection.

After a successful tail request, further normal requests at the same endpoint stay in tail mode in General and Priority. Adding a source ends that setting. Only successful normal Priority requests advance the three-turn schedule.

General uses Cauchy from the start for windows below 64. Larger windows allow up to four rolling repairs per endpoint. Adding a source renews the endpoint allowance but leaves the rolling ordinal unchanged. After 2³¹ rolling repairs in one epoch, General uses Cauchy until `serval_encoder_reset` starts a new epoch.

## When should I retry?

**On ingest, advance past every nonnegative status.** Process original payloads in your application as they arrive. The delivery queue contains recovered originals only. Drain it after adding either kind of packet and use each recovered sequence number to place it in your receive buffer.

| Result | Meaning and action |
| --- | --- |
| `SERVAL_OK` (0) | Operation succeeded. An accepted repair may solve zero, one or several packets. |
| `SERVAL_DEFERRED` (1) | The decoder saved the repair to try later. Continue with the next input. |
| `SERVAL_DUPLICATE` (2), `SERVAL_DEPENDENT` (3), `SERVAL_EXPIRED` (4) | The decoder has handled this input. Do not resubmit it. |
| `SERVAL_DRAIN` (−10) | The input was not consumed. Pop queued packets and retry the same input. |
| `SERVAL_EMPTY` (−9) | Nothing to pop, or no eligible source for an emission. |
| `SERVAL_SIZE` (−2) | Check lengths. On short output buffers, emit reports required frame bytes and pop reports packet metadata without removing the packet. |
| `SERVAL_CAPACITY` (−4) | The solver cannot admit the work within its limits. Revisit the loss budget and plan. |
| `SERVAL_INCONSISTENT` (−5) | Check the stream, epoch, header, framing and equations. Stop automatic retries. |
| `SERVAL_EXHAUSTED` (−7) | The encoder cannot issue another label in the current context. At a repair limit, advance the stream. |
| `SERVAL_INVALID` (−1), `SERVAL_ALIGNMENT` (−3), `SERVAL_UNSUPPORTED` (−6), `SERVAL_NO_MEMORY` (−8) | Check pointers, parameters, alignment, ISA, request and workspace allocation. |

General can discover an inconsistency **while replaying an earlier deferred repair**. This can happen before or after the triggering source or repair was committed. A negative `SERVAL_INCONSISTENT` alone cannot tell you which happened. Check the stream state and coordinate a reset if needed.

<details>
<summary>A C99 loop for one repair, including backpressure</summary>

Give this function a buffer at least `plan.max_packet_bytes` long. The application’s `deliver` function must use or copy the bytes before the next pop. An empty packet is a successful pop with `packet.bytes == 0`.

```c
#include <serval/serval.h>

typedef void (*deliver_fn)(serval_packet_t, const uint8_t *);

serval_status_t receive_repair(serval_decoder_t *dec,
                               const uint8_t *wire, size_t bytes,
                               uint8_t *out, size_t capacity,
                               deliver_fn deliver) {
    for (;;) {
        serval_status_t input = serval_decoder_add_repair(dec, wire, bytes);
        if (input < 0 && input != SERVAL_DRAIN) return input;
        for (;;) {
            serval_packet_t packet;
            serval_status_t s =
                serval_decoder_pop_recovered(dec, out, capacity, &packet);
            if (s == SERVAL_EMPTY) break;
            if (s != SERVAL_OK) return s;
            deliver(packet, out);
        }
        if (input != SERVAL_DRAIN) return input;
    }
}
```

For sources, apply the same loop with `serval_decoder_add_source`. If you allocate a different output size per packet, call `serval_decoder_peek_recovered` first. You can pop a zero-length packet with a null destination and capacity zero.

</details>

<details>
<summary>Can I receive a callback instead?</summary>

Set `limits.on_recovered` and `limits.user_context` before planning and creating the decoder. Serval drains into callback scratch synchronously, so the application does not have to handle queue backpressure. Copy any data you need to keep. The payload expires when the callback returns.

In C++ use a named, nonthrowing callable that outlives the decoder. Here a four-byte original goes missing. By the time `add_repair` returns, the callback has counted all four bytes.

```cpp
#include <serval/serval.hpp>

int main() {
    uint64_t bytes = 0;
    auto count = [&](serval::Packet p, std::span<const uint8_t>) noexcept {
        bytes += p.bytes;
    };
    serval::DecoderLimits limits{};
    serval::bind_recovered_callback(limits, count);
    serval::StreamParams params{};
    params.max_packet_bytes = 4;  // AUTO selects Tiny
    serval::Encoder encoder(params);
    serval::Decoder decoder(params, limits);
    if (!encoder || !decoder) return 1;

    const uint8_t original[] = {0x11, 0x22, 0x33, 0x44};
    if (encoder.add_source(original) != SERVAL_OK) return 1;
    uint8_t wire[67];
    auto frame = encoder.try_emit_repair(wire);
    if (!frame || decoder.add_repair({wire, frame->bytes}) < 0) return 1;
    return bytes == sizeof(original) ? 0 : 1;
}
```

Do not mutate, reset, move or destroy the active decoder from its callback. Serialize access to each handle. Independent handles can run concurrently.

</details>

### How do I resume a batch?

Use disjoint output spans and provide valid, separate progress counters. After batch validation, `out_emitted` and `out_consumed` count the completed prefix. The first negative item is excluded. A failing General replay still has the ambiguity above.

If a batch of six returns `SERVAL_DRAIN` with `out_consumed = 4`, keep the effects of entries 0–3. Drain the queue, then submit entries 4 and 5. Optional per-item statuses distinguish a useful equation from a duplicate even when the batch succeeds.

## How do I repair a final burst?

Suppose packets 10–15 of 32 never arrived. Hold the endpoint at 32 and request six **distinct Cauchy repairs**. General delivers the fixed-window guarantee from the first repair when you ask for `SERVAL_TAIL` immediately. With normal scheduling, as many as four rows could be rolling.

<details>
<summary>Run the six-loss example with caller-owned memory in C++20</summary>

This is a complete program. Its two aligned allocations and packet buffers are all set up before the packet loop. It fails on an unexpected status so you can use it as a smoke test.

```cpp
#include <serval/serval.hpp>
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
    std::vector<std::vector<uint8_t>> bufs(
        6, std::vector<uint8_t>(plan.max_repair_bytes));
    for (uint64_t i = 0u; i < 32u; ++i) {
        pkt[0] = static_cast<uint8_t>(i);
        uint64_t seq = 0u;
        if (enc.add_source(pkt, SERVAL_HIGH, &seq) != SERVAL_OK) return 1;
        if (seq < 10u || seq >= 16u) { // Drop a 6-packet burst [10..15]
            if (dec.add_source(seq, pkt) < 0) return 1;
        }
    }

    // Use one buffer per repair and pass only the bytes written.
    serval::MutSpan dst_spans[6]{};
    serval::Frame frames[6]{};
    for (size_t r = 0u; r < 6u; ++r) {
        dst_spans[r] = {bufs[r].data(), bufs[r].size()};
    }
    size_t emitted = 0u, consumed = 0u;
    const serval::Request tail_req{SERVAL_TAIL, 0u, 0u};
    const auto sent = enc.emit_repair_batch(
        dst_spans, frames, emitted, &tail_req);
    if (sent != SERVAL_OK || emitted != 6u) return 1;

    serval::Span rx_spans[6]{};
    for (size_t r = 0u; r < 6u; ++r) {
        rx_spans[r] = {bufs[r].data(), frames[r].bytes};
    }
    const auto received = dec.add_repair_batch(rx_spans, consumed);
    if (received != SERVAL_OK || consumed != 6u) return 1;

    unsigned seen = 0;
    serval::Status status{};
    while (auto p = dec.pop(rx, &status)) {
        if (p->seq < 10 || p->seq > 15 || p->bytes != pkt.size()) return 1;
        pkt[0] = static_cast<uint8_t>(p->seq);
        if (rx != pkt) return 1;
        seen |= 1u << (p->seq - 10);
    }
    return status == SERVAL_EMPTY && seen == 0x3f ? 0 : 1;
}
```

The six rows use incremental elimination. The [large-batch inverse](../docs/math/02-general-and-tiny.md) requires at least 32 rows and additional conditions.

</details>

## How do I protect a keyframe?

Set `mode = SERVAL_MODE_PRIORITY` and classify each source. For example, mark a keyframe slice HIGH, a reference slice MED and a disposable slice LOW. When the first and third go missing, one HIGH-only repair can recover the first while leaving the third unresolved.

<details>
<summary>Run the three-packet Priority example in C++20</summary>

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
    std::vector<uint8_t> wire(plan.max_repair_bytes);
    std::vector<uint8_t> rx(plan.max_packet_bytes);

    if (enc.add_source(idr_slice, SERVAL_HIGH) != SERVAL_OK ||
        enc.add_source(mid_p_slice, SERVAL_MED) != SERVAL_OK ||
        enc.add_source(leaf_slice, SERVAL_LOW) != SERVAL_OK) return 1;

    const serval::Request hi_req{SERVAL_HIGH_ONLY, 0u, 0u};
    auto fr = enc.try_emit_repair(wire, &hi_req);
    if (!fr) return 1;

    // Only the MED original and the HIGH-only repair arrive.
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

The receiver knows packet 1’s tier from the application. It recovers packet 0’s tier from the equation. See the [worked Priority rows](../codec_details.md#5-priority-mode) for a byte-by-byte trace.

</details>

## What happens at a pause or restart?

- Drain output, call `serval_decoder_flush` and check for more recovered packets. Handle `SERVAL_DRAIN` by popping and retrying. Flush lets the decoder revisit pending work and retire old unknowns. It cannot invent missing equations.
- Use `serval_decoder_stats` to distinguish queued packets, deferred repairs, active variables and pivots. A full-rank calculation still needs enough receiver capacity and time before your playout deadline.
- To reuse a configuration, reset both handles with a new shared epoch. Sequence numbers restart at 0. Separate older traffic at the transport layer. To change stream parameters or limits, plan and create new handles.
- For a late join or after a long outage, ingest a recent original first. Repairs carry truncated endpoints. See the [exact distances and wrap rules](../code_math.md#how-do-i-reconstruct-the-endpoint).

## Which platforms can I use?

| Platform | Entry point |
| --- | --- |
| Rust | [Safe wrapper and native crate](../bindings/rust/README.md) |
| Go | [Build the native library for cgo](../bindings/go/README.md) |
| Python | [Install and reuse packet buffers](../bindings/python/README.md) |
| Apple | [SwiftPM](../Package.swift) exposes `CServal`. On macOS with Xcode, `./scripts/build_ios_xcframework.sh` builds iOS device and simulator slices. |
| Android | Set `ANDROID_NDK_HOME` and run [build_android.sh](../scripts/build_android.sh) for `arm64-v8a`, `armeabi-v7a` and `x86_64`. The script enables 16 KiB ELF alignment. |
| Linux ARM64 | Use the native CMake build. [Runtime dispatch](../simd_details.md) selects a supported NEON implementation; pass `-DSERVAL_SVE2=ON` on ARMv9 hosts to build optional runtime-dispatched SVE2 kernels. |
| WebAssembly | [JavaScript module](../bindings/wasm/serval.mjs) and [TypeScript declarations](../bindings/wasm/serval.d.ts) |

<details>
<summary>How do I build and use the WebAssembly modules?</summary>

From the repository root, set `WASI_SDK_PATH` to your WASI SDK or provide a compatible Clang toolchain and `WASI_SYSROOT`. Run the builder and Node checks.

```bash
./scripts/build_wasm.sh
node bindings/wasm/test_node.mjs
```

The build option `SERVAL_WASM_RELAXED_SIMD` defaults to `OFF`. For TypeScript with NodeNext resolution, see [serval.d.mts](../bindings/wasm/serval.d.mts).

The default outputs are `build-wasm/dist/serval_simd128.wasm` and `build-wasm/dist/serval_scalar.wasm` (set `WASM_RELAXED_SIMD=ON` to also build `serval_relaxed_simd128.wasm`). Pass module bytes, a browser URL or a Node file path to `loadServalWasm`. To probe Relaxed SIMD, SIMD128 and scalar in order, call `loadServalWasmAuto(readBytes)`. The callback takes a filename and returns bytes or `null` for a missing file. It may be asynchronous. The loader resolves to `{ tier, codec }`. The wrapper exposes `plan`, `createEncoder` and `createDecoder`. Use `bigint` for sequence numbers.

The `View` methods borrow linear memory. Reusing scratch, growing memory or destroying a handle can invalidate a view. Use `emitRepairCopy` or copy a view before keeping it for asynchronous I/O. Release each handle with `destroy()`.

</details>

[How recovery works](../codec_details.md) · [Wire formats and memory](../code_math.md) · [Performance](../BENCHMARKS.md)
