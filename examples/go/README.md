# Serval Go (`cgo`) Bindings & Examples

Optional, zero-third-party-dependency Go (`cgo`) bindings and runnable example application wrapping Serval's pure-streaming C99/C11 FFI (`include/serval/serval_c.h`, ABI v1, `107` exports).

- **Zero external Go modules:** `go.mod` uses pure Go standard library + `cgo` (zero `require` entries).
- **Strictly optional:** The core CMake build never depends on Go unless you explicitly enable `-DSERVAL_BUILD_GO_EXAMPLES=ON`.
- **Full streaming FEC coverage across the `cgo`-safe contiguous and poll-based subset of C ABI v1** *(intentional Go FFI exclusion: C `on_recover` callbacks)*:
  - **Causal Sliding-Window Streaming FEC (`StreamEncoder` / `StreamDecoder`):** Zero-delay causal sliding-window erasure coding using clean poll-based recovery (`PopRecovered` / `PopRecoveredTo` / `DrainRecovered`, zero `cgo` callbacks), plus opt-in `StreamDecoder.SetVerifyWireConsistency` / `VerifyWireConsistency` (default `false`: trust-transport fast-path dropping redundant all-known repairs, retained duplicate sources, duplicate active repairs, and overdetermined newly-deg-0/dependent equations; set `true` for opt-in strict algebraic verification on unauthenticated links/diagnostics; odd-`S` zero-padding, empty-window zero payload, and header/bounds checks remain always fail-closed; persists across `Reset`).
  - **Shared `ThreadPool`:** Reusable, thread-safe (`Sync`), intrusively refcounted C worker pool (`NewThreadPool`, `NewStreamEncoderWithPool`, `NewStreamDecoderWithPool`).
  - **Compact, Short & Relative Wire Framing:** `M2-Var` (`8..14 B`), stateless `StreamShortFrame` (`F1`, `2..14 B`), plus opt-in transport-authenticated relative profiles `M2-R` (`6/7 B`, span `< 262,144`) and big-endian bit-packed `StreamRelativeFrame` (`F2`, `2/5/6/7 B`, span `< 32,768`; authentication must be provided by an enclosing AEAD transport).

---

## Prerequisites

1. Build the Serval C99 library (`libserval.so` / `libserval.dylib` / `serval.dll` and/or static archives) from the repository root:

```bash
# Default checkout build-verify/ (searched by default with no Go build tags)
cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=Release
cmake --build build-verify --target serval_shared serval_c -j

# Or standard build/ (use -tags serval_build below)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target serval_shared serval_c -j
```

2. Go `>= 1.21` with `CGO_ENABLED=1` and a C compiler (`gcc` / `clang`).

---

## Build & Link Modes

Each mutually exclusive Go build-tag mode injects flags for **one** repository directory (covering Linux, Darwin, and MinGW-w64 Windows; other platforms or installed prefixes use `-tags serval_custom_cgo`, which always takes precedence over `serval_build` and `serval_static`):

| Mode | Command | Link Behavior |
|---|---|---|
| **Default (shared, `build-verify/`)** | `go test -v -count=1 ./...` | Prefers `../../../build-verify` (`-L ... -lserval`, matching `-Wl,-rpath` on Linux/Darwin) |
| **Shared (`build/`)** | `go test -v -count=1 -tags serval_build ./...` | Prefers `../../../build` (`-L ... -lserval`, matching `-Wl,-rpath` on Linux/Darwin) |
| **Static (`build-verify/`)** | `go test -v -count=1 -tags serval_static ./...` | Explicit archive paths `../../../build-verify/{libserval.a,libcheetah_rateless.a}` (`libserval_static.a` on Windows) + C++ runtime |
| **Static (`build/`)** | `go test -v -count=1 -tags "serval_static serval_build" ./...` | Explicit archive paths `../../../build/{libserval.a,libcheetah_rateless.a}` (`libserval_static.a` on Windows) + C++ runtime |
| **Custom / Installed (`pkg-config`)** | `CGO_CFLAGS="..." CGO_LDFLAGS="..." go test -v -count=1 -tags serval_custom_cgo ./...` | Injects zero repo flags (wins over `serval_build`/`serval_static`); relies solely on `CGO_CFLAGS`/`CGO_LDFLAGS` |

Example against an installed prefix (`/usr/local` or custom `PKG_CONFIG_PATH`):

```bash
cd examples/go
CGO_CFLAGS="$(pkg-config --cflags serval_c)" \
CGO_LDFLAGS="$(pkg-config --libs serval_c) -Wl,-rpath,$(pkg-config --variable=libdir serval_c)" \
  go test -v -count=1 -tags serval_custom_cgo ./...
```

---

## Running Tests & Verification

Because Go's build and test cache does not track out-of-module C headers or libraries, always pass `-count=1` when verifying (and `-a` after rebuilding `libserval` or editing `include/serval/serval_c.h` to force a clean cgo recompile and relink):

```bash
cd examples/go

# Static analysis
go vet ./...

# Unit, adversarial, odd-S, burst, rollover & copied-handle race tests
go test -v -count=1 -race ./...

# Force rebuild/relink after modifying C headers or rebuilding libserval.{so,a}
go test -a -v -count=1 -race ./...

# Go 1.21+ strict cgo pointer checking (build-time GOEXPERIMENT=cgocheck2)
GOEXPERIMENT=cgocheck2 go test -v -count=1 -race ./...

# Opt-in ABI layout-bridge counter verification (compiled out as a no-op in production builds)
go test -a -v -count=1 -race -tags serval_test_hooks ./...

# Static archive verification
go test -a -v -count=1 -tags serval_static ./...
```

---

## Running the Example App

```bash
cd examples/go

# Causal Sliding-Window Streaming FEC (W=256, odd S=1409, 3 bursts, poll recovery, 2T->1T)
go run ./cmd/stream_demo
```

---

## Safety, Allocation & Ergonomics Notes

- **Always initialize configs from `DefaultStreamConfig()` or `NewStreamConfig(W, S)`** (using chainable `.WithNumThreads(n)`, `.WithParityField(...)`, etc.).
- **Encoder/decoder thread-count independence (`T_enc != T_dec`):** Each handle owns an independent local thread count (`NumThreads`, default `1`). Wire packets are bit-identical regardless of thread count.
- **Per-method copy & allocation costs:**
  - **Zero Go heap allocations in steady state (when the required staging/table buffer is `<= MaxRetainedScratchBytes`):** `StreamEncoder.EmitRepairTo`, `StreamDecoder.AddSourcePacket`, `AddRepairPacket`, `AddRepairBatch`, `AddRepairBatchFlat`, `PopRecoveredTo`, `CopySourcePacket`, `SetVerifyWireConsistency`, `VerifyWireConsistency`.
  - **Reusable handle-owned scratch:** Packed `[][]byte` rows (`AddRepairBatch`) and C header tables (`StreamEncoder.EmitRepairBatch*`, `StreamDecoder.AddRepairBatch*`) live on the handle under its exclusive lock and are reused across calls. Each buffer is kept only up to `MaxRetainedScratchBytes` (64 MiB); larger one-off requests still work but are not retained. `Close()` (and the finalizer) zeroes and releases all retained scratch.
  - **Bounded batch allocation ceiling:** Convenience batch methods preflight all payload + metadata bytes against `MaxBatchAllocBytes` (`1 GiB` on 64-bit, `512 MiB` on 32-bit), returning `ErrInvalidSize` rather than panicking on huge counts. `StreamDecoder.DrainRecovered` preflights the aggregate (descriptors + all pending payloads) before popping anything, so an oversized drain leaves the recovery FIFO intact (fall back to `PopRecoveredTo`).
  - **Stream batch partial commit:** `AddRepairBatch` / `AddRepairBatchFlat` may leave earlier repairs committed (and their recovered packets queued) when a later item fails during ingestion. Drain recovered packets after an error rather than retrying the whole batch.
- **Slice capacity clamping:** Slab-backed `[][]byte` slices returned by `StreamEncoder.EmitRepairBatch` use 3-index slicing (`cap == len`) so `append()` on one packet can never corrupt a neighbor.
- **Header interfaces & semantic validation:** `RepairHeader` provides zero-alloc fixed-array `Encode()`, `Validate()`, semantically checked `UnmarshalRepairHeader` / `MarshalBinary` / `UnmarshalBinary` (`encoding.BinaryMarshaler` / `BinaryUnmarshaler`), raw unchecked `UnmarshalRepairHeaderRaw`, and compact/short/relative wire framing helpers.
- **Zero-overhead production instrumentation:** ABI layout-bridge and GC finalizer test hooks are strictly opt-in behind `-tags serval_test_hooks`; production builds compile both hooks to inline no-ops with zero global atomic operations or test-hook symbols.
- **Lifecycle:** Always close handles deterministically and check the error returned by `handle.Close()`, including for `*ThreadPool` (attached codec handles hold their own intrusive C pool reference and keep working safely if the pool is closed first). Handles also attach a `runtime.SetFinalizer` safety net to a private lock-guarded heap state so accidental value copies (`enc2 := *enc`) or concurrent `Close()` calls cannot double-free or use-after-free.
- **Process-global ISA hooks:** `SetForcedISA` / `ClearForcedISA` are strictly quiescent single-threaded test/benchmark hooks.
