# Serval Go (`cgo`) Bindings & Examples

Optional, zero-third-party-dependency Go (`cgo`) bindings and runnable example applications wrapping Serval's C99/C11 FFI (`include/serval/serval_c.h`, ABI v1).

- **Zero external Go modules:** `go.mod` uses pure Go standard library + `cgo` (zero `require` entries).
- **Strictly optional:** The core CMake build never depends on Go unless you explicitly enable `-DSERVAL_BUILD_GO_EXAMPLES=ON`.
- **Both codec modes:**
  - **Mode 1 (`FountainEncoder` / `FountainDecoder`):** Horizon-free exact-MDS block fountain coding across a `2^32` coordinate horizon with `0.000%` reception overhead.
  - **Mode 2 (`StreamEncoder` / `StreamDecoder`):** Zero-delay causal sliding-window streaming FEC using clean poll-based recovery (`PopRecovered` / `PopRecoveredTo` / `DrainRecovered`, zero `cgo` callbacks).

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

> **Linker & loader note:** Shared presets use `-L<dir> -lserval` (so if `<dir>` is missing, the linker may fall back to a system-installed `libserval`, and runtime loader overrides such as `LD_LIBRARY_PATH` or `DYLD_LIBRARY_PATH` can still redirect dynamic loading). On Windows shared mode (`serval.dll`), `-L<dir>` locates the import library at link time only — add the selected build directory (`build-verify` or `build`) to `PATH` before running `go test` or `go run` directly (the optional CMake/CTest hook configures `PATH` automatically). For strict isolated verification of a specific checkout or installed prefix, use `-tags serval_static` (explicit archive paths) or `-tags serval_custom_cgo` with explicit paths.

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

# Unit, adversarial, odd-S, 2^32 horizon, Mode 2 burst & copied-handle race tests
go test -v -count=1 -race ./...

# Force rebuild/relink after modifying C headers or rebuilding libserval.{so,a}
go test -a -v -count=1 -race ./...

# Go 1.21+ strict cgo pointer checking (build-time GOEXPERIMENT=cgocheck2)
GOEXPERIMENT=cgocheck2 go test -v -count=1 ./...

# Static archive verification
go test -a -v -count=1 -tags serval_static ./...
```

---

## Running the 3 Example Apps

```bash
cd examples/go

# 1. Mode 1 Exact-MDS Block Fountain (K=100, odd S=1409, Tier 1/2/3 + 2^32-1 horizon, 4T->1T)
go run ./cmd/fountain_demo

# 2. Mode 2 Causal Sliding-Window Streaming FEC (W=256, odd S=1409, 3 bursts, poll recovery, 2T->1T)
go run ./cmd/stream_demo

# 3. End-to-end streaming file transfer with 8B wire length framing, burst loss & SHA-256 (2T->1T)
go run ./cmd/file_transfer_demo
go run ./cmd/file_transfer_demo -file ../../README.md -loss-rate 0.12 -burst-len 10
```

---

## Safety, Allocation & Ergonomics Notes

- **Always initialize configs from `DefaultFountainConfig()` or `NewStreamConfig(W, S)`** (using chainable `.WithNumThreads(n)`, `.WithParityField(...)`, etc.). Partial struct literals like `&FountainConfig{NumThreads: 4}` zero out auto-threshold fields instead of keeping `FountainAutoThreshold`.
- **Encoder/decoder thread-count independence (`T_enc != T_dec`):** Each handle owns an independent local thread count (`NumThreads`, default `1`). Wire packets are bit-identical regardless of thread count.
- **Per-method copy & allocation costs:**
  - **Zero Go heap allocations on preallocated happy path:** `FountainEncoder.EmitRepairTo`, `FountainEncoder.EmitRepairBatchTo` (`writtenLens == nil` or `count <= 64`), `FountainEncoder.EmitRepairSetTo` (`writtenLens == nil` or `len(repairIndices) <= 64`), `StreamEncoder.EmitRepairTo`, `StreamDecoder.PopRecoveredTo`, `StreamDecoder.CopySourcePacket`, `AddSourcePacket`, `FountainDecoder.AddPacket`, `StreamDecoder.AddRepairPacket`, `EncodeBlockFlat`, `DecodeFlat`.
  - **Zero payload copy (metadata-only temporary allocations):** `EmitRepairBatchTo` / `EmitRepairSetTo` use a mutex-protected reusable `[64]C.size_t` buffer inside the encoder state when `writtenLens != nil && count <= 64` (0 Go heap allocations) and allocate `[]C.size_t` only when `count > 64`; `DecodeBlockContiguous` allocates `[]C.size_t` only when `packetLens != nil`; `StreamEncoder.EmitRepairBatchFlat` allocates C + Go header slices; `StreamDecoder.AddRepairBatchFlat` allocates a temporary C header slice for fieldwise conversion.
  - **Convenience `[][]byte` wrappers (payload packed for strict `cgocheck2` safety):** `EncodeBlock`, `DecodeBlockFlat` (packs input rows; writes output directly to `dst`), `DecodeBlock`, `AddRepairBatch`.
  - **Bounded batch allocation ceiling:** Convenience batch methods preflight all payload + metadata bytes against `MaxBatchAllocBytes` (`1 GiB` on 64-bit, `512 MiB` on 32-bit), returning `ErrInvalidSize` rather than panicking on huge counts. `StreamDecoder.DrainRecovered` preflights the aggregate (descriptors + all pending payloads) before popping anything, so an oversized drain leaves the recovery FIFO intact (fall back to `PopRecoveredTo`).
  - **One-shot decode precedence:** `DecodeBlock` / `DecodeBlockFlat` validate every packet ID and row length first, then reject `len(packets) < K` with `ErrNeedMorePackets` before allocating the `K * S` output or packing buffers. Every error leaves the decoder in C's guaranteed clean-empty state; if that cleanup itself fails, the cleanup status is returned instead.
  - **Stream batch partial commit:** `AddRepairBatch` / `AddRepairBatchFlat` may leave earlier repairs committed (and their recovered packets queued) when a later item fails during ingestion. Drain recovered packets after an error rather than retrying the whole batch.
- **Slice capacity clamping:** Slab-backed `[][]byte` slices returned by `EmitRepairBatch`, `EmitRepairSet`, `Decode`, `DecodeBlock`, and `StreamEncoder.EmitRepairBatch` use 3-index slicing (`cap == len`) so `append()` on one packet can never corrupt a neighbor.
- **Header interfaces:** `FountainPacketHeader` and `RepairHeader` provide zero-alloc fixed-array `Encode()` plus stdlib `encoding.BinaryMarshaler` (`MarshalBinary`) and `encoding.BinaryUnmarshaler` (`UnmarshalBinary`).
- **Lifecycle:** Always `defer handle.Close()` deterministically (checking its returned error). Handles also attach a `runtime.SetFinalizer` safety net to a private mutex-guarded heap state so accidental value copies (`enc2 := *enc`) or concurrent `Close()` calls cannot double-free or use-after-free.
- **Process-global ISA hooks:** `SetForcedISA` / `ClearForcedISA` are strictly quiescent single-threaded test/benchmark hooks (`go test -race` cannot detect races in uninstrumented C++ dispatch).
