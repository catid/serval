# Serval Go (`cgo`) Bindings & Examples

Optional, zero-third-party-dependency Go (`cgo`) bindings and runnable example applications wrapping Serval's finalized 200-export C99/C11 FFI (`include/serval/serval_c.h`, ABI v1).

- **Zero external Go modules:** `go.mod` uses pure Go standard library + `cgo` (zero `require` entries).
- **Strictly optional:** The core CMake build never depends on Go unless you explicitly enable `-DSERVAL_BUILD_GO_EXAMPLES=ON`.
- **Both codec modes across the `cgo`-safe contiguous, pinned-stripe, and poll-based subset of C ABI v1 (200 exports)** *(intentional Go FFI exclusions: C `on_recover` callbacks and nullable per-row surviving-source pointers on stateful/stateless `DecodeBlock`)*:
  - **Mode 1 (`FountainEncoder` / `FountainDecoder` / `FountainRandomRepairIndex` / `FountainDecodePlan`):** Horizon-free exact-MDS block fountain coding across a `2^32` coordinate horizon with `0.000%` reception overhead, persistent cache policies (`FountainCacheFull` / `FountainCacheNoDFS` / `FountainCacheMinimal`), opt-in `FountainConfig.IncrementalEpochRebase` for double-buffered incremental GF(2^16) Tier-3 epoch rebasing, borrow-checked concurrent `FountainRandomRepairIndex` (`Balanced` / `Fast` / `Compact`), concurrent read-locked const repair emission (`EmitRepair*Const*`), quiescent concurrent `K+1` integrity checking (`FountainDecoder.VerifyExtraPacket`), stateless block decode (`FountainDecodeBlock*`, zero-copy on `FountainDecodeBlockContiguous`), and reusable concurrent multi-stripe `FountainDecodePlan` (`DecodeStripe` supporting `nil` surviving source slots via `runtime.Pinner`, plus `DecodeStripeContiguous`, which is zero-alloc when `packetLens == nil` with preallocated `stripeScratch`).
  - **Mode 2 (`StreamEncoder` / `StreamDecoder`):** Zero-delay causal sliding-window streaming FEC using clean poll-based recovery (`PopRecovered` / `PopRecoveredTo` / `DrainRecovered`, zero `cgo` callbacks), plus opt-in `StreamDecoder.SetVerifyWireConsistency` / `VerifyWireConsistency` (default `false`: trust-transport fast-path dropping redundant all-known repairs, retained duplicate sources, duplicate active repairs, and overdetermined newly-deg-0/dependent equations; set `true` for opt-in strict algebraic verification on unauthenticated links/diagnostics; odd-`S` zero-padding, empty-window zero payload, and header/bounds checks remain always fail-closed; persists across `Reset`).
  - **Shared `ThreadPool`:** Reusable, thread-safe (`Sync`), intrusively refcounted C worker pool (`NewThreadPool`, `New*WithPool`, plus direct borrowing in `Emit*Const*` and `FountainDecodeBlock*`).
  - **Compact & Session Wire Framing:** Mode 1 `M1-Var` (`4..16 B`) & session (`M1-S4`/`M1-B6`/`M1-B8`), Mode 2 `M2-Var` (`8..14 B`), stateless `StreamShortFrame` (`F1`, `2..14 B`), plus opt-in transport-authenticated relative profiles `M2-R` (`6/7 B`, span `< 262,144`) and big-endian bit-packed `StreamRelativeFrame` (`F2`, `2/5/6/7 B`, span `< 32,768`; authentication must be provided by an enclosing AEAD transport).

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
GOEXPERIMENT=cgocheck2 go test -v -count=1 -race ./...

# Opt-in ABI layout-bridge counter verification (compiled out as a no-op in production builds)
go test -a -v -count=1 -race -tags serval_test_hooks ./...

# Static archive verification
go test -a -v -count=1 -tags serval_static ./...

# Native Go fuzz targets (write cache strictly outside the repository)
go test -fuzz='^FuzzFountainWaveD$' -fuzztime=10s ./serval -test.fuzzcachedir=/tmp/serval_fuzzcache
go test -fuzz='^FuzzStreamRoundTrip$' -fuzztime=10s ./serval -test.fuzzcachedir=/tmp/serval_fuzzcache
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
  - **Zero Go heap allocations in steady state (for handle-scratch methods, when the required staging/table buffer is `<= MaxRetainedScratchBytes`):** `FountainEncoder.EmitRepairTo`, `EmitRepairBatchTo`, `EmitRepairSetTo`, `EmitRepairConstTo`, `EmitRepairBatchConstTo` (with `writtenLens == nil`), `EmitRepairSetConstTo` (with `writtenLens == nil`), `EncodeBlock`, `EncodeBlockFlat`, `FountainRandomRepairIndex.EmitRepairTo`, `FountainDecoder.AddPacket`, `DecodeFlat`, `DecodeBlockFlat`, `DecodeBlockContiguous`, `VerifyExtraPacket`, `FountainDecodeBlockContiguous` (with `packetLens == nil`, both `cfg == nil` and `cfg != nil`), `FountainDecodePlan.DecodeStripeContiguous` (with `packetLens == nil` and preallocated `stripeScratch`), `StreamEncoder.EmitRepairTo`, `StreamDecoder.AddSourcePacket`, `AddRepairPacket`, `AddRepairBatch`, `AddRepairBatchFlat`, `PopRecoveredTo`, `CopySourcePacket`, `SetVerifyWireConsistency`, `VerifyWireConsistency`.
  - **Reusable handle-owned scratch:** Packed `[][]byte` rows (`EncodeBlock`, `DecodeBlock`, `DecodeBlockFlat`, `AddRepairBatch`), C length tables (mutable `EmitRepairBatch*`/`EmitRepairSet*` above 64 entries, `DecodeBlockContiguous` with `packetLens`) and C header tables (`StreamEncoder.EmitRepairBatch*`, `StreamDecoder.AddRepairBatch*`) live on the handle under its exclusive lock and are reused across calls. Each buffer is kept only up to `MaxRetainedScratchBytes` (64 MiB); larger one-off requests still work but are not retained. `Close()` (and the finalizer) zeroes and releases all retained scratch. Methods that return owned results (`EmitRepair`, `EmitRepairBatch`, `EmitRepairSet`, `EmitRepairConst`, `Decode`, `DecodeBlock`, `StreamEncoder.EmitRepair*`, `PopRecovered`, `DrainRecovered`, `SourcePacket`) allocate only what they return; concurrent `EmitRepairBatchConst*` / `EmitRepairSetConst*` (for `writtenLens != nil` or owned return batches) and stateless `FountainDecodeBlock` also allocate call-local staging slices (lengths / packed rows) to remain race-free without mutating shared state.
  - **Concurrent const emit, jet index, extra-packet verification, stateless & planned decode:** `FountainEncoder.EmitRepair*Const*`, `FountainRandomRepairIndex.EmitRepair*`, `FountainDecoder.VerifyExtraPacket`, and `FountainDecodePlan.DecodeStripe*` acquire shared read locks (`sync.RWMutex.RLock`) and never mutate handle-owned scratch, allowing multiple goroutines to run in parallel with disjoint output and caller-supplied scratch buffers (empty `scratch` — either `nil` or `len == 0` — selects automatic native allocation). While any `FountainRandomRepairIndex` is open on a `FountainEncoder`, the index holds a keepalive reference and active-borrow count preventing premature GC or parent mutation/close (`ErrInvalidArgument` until every open index is closed). `FountainDecodeBlock*` decodes blocks concurrently without creating a `FountainDecoder` handle.
  - **Convenience `[][]byte` wrappers (payload packed for strict `cgocheck2` safety):** `EncodeBlock`, `DecodeBlockFlat` (packs input rows; writes output directly to `dst`), `DecodeBlock`, `AddRepairBatch`, `FountainDecodeBlock`, and `FountainDecodeBlockFlat` copy input rows into a contiguous buffer; use `EncodeBlockFlat`, `DecodeBlockContiguous`, `FountainDecodeBlockContiguous`, or `AddRepairBatchFlat` for zero-copy input.
  - **Bounded batch allocation ceiling:** Convenience batch methods preflight all payload + metadata bytes against `MaxBatchAllocBytes` (`1 GiB` on 64-bit, `512 MiB` on 32-bit), returning `ErrInvalidSize` rather than panicking on huge counts. `StreamDecoder.DrainRecovered` preflights the aggregate (descriptors + all pending payloads) before popping anything, so an oversized drain leaves the recovery FIFO intact (fall back to `PopRecoveredTo`).
  - **One-shot decode precedence:** `DecodeBlock` / `DecodeBlockFlat` validate every packet ID and row length first, report duplicate packet IDs as `ErrDuplicatePacket` before `ErrNeedMorePackets` on underfilled (`< K`) blocks, and reject `< K` distinct packets with `ErrNeedMorePackets` before allocating the `K * S` output or packing buffers. Every error leaves the decoder in C's guaranteed clean-empty state; if that cleanup itself fails, the cleanup status is returned instead. For nonempty short blocks (`0 < len(packets) < K`), stateless `FountainDecodeBlock` / `FountainDecodeBlockFlat` additionally validate non-empty caller `scratch` (size and disjointness) before the `< K` short-circuit to match `FountainDecodeBlockContiguous` and native C precedence (0 packets returns `ErrNeedMorePackets`).
  - **Stream batch partial commit:** `AddRepairBatch` / `AddRepairBatchFlat` may leave earlier repairs committed (and their recovered packets queued) when a later item fails during ingestion. Drain recovered packets after an error rather than retrying the whole batch.
- **Slice capacity clamping:** Slab-backed `[][]byte` slices returned by `EmitRepairBatch`, `EmitRepairSet`, `EmitRepairBatchConst`, `EmitRepairSetConst`, `Decode`, `DecodeBlock`, `FountainDecodeBlock`, and `StreamEncoder.EmitRepairBatch` use 3-index slicing (`cap == len`) so `append()` on one packet can never corrupt a neighbor.
- **Header interfaces & semantic validation:** `FountainPacketHeader` and `RepairHeader` provide zero-alloc fixed-array `Encode()`, `Validate()`, semantically checked `Unmarshal*` / `MarshalBinary` / `UnmarshalBinary` (`encoding.BinaryMarshaler` / `BinaryUnmarshaler`), raw unchecked `Unmarshal*Raw` escape hatches, and compact/session/short/relative wire framing helpers.
- **Zero-overhead production instrumentation:** ABI layout-bridge and GC finalizer test hooks are strictly opt-in behind `-tags serval_test_hooks`; production builds compile both hooks to inline no-ops with zero global atomic operations or test-hook symbols.
- **Lifecycle:** Always close handles deterministically and check the error returned by `handle.Close()` (e.g., via `defer func() { if err := handle.Close(); err != nil { ... } }()` or explicit cleanup), including for `*ThreadPool` (attached codec handles hold their own intrusive C pool reference and keep working safely if the pool is closed first). Handles also attach a `runtime.SetFinalizer` safety net to a private lock-guarded heap state so accidental value copies (`enc2 := *enc`) or concurrent `Close()` calls cannot double-free or use-after-free.
- **Process-global ISA hooks:** `SetForcedISA` / `ClearForcedISA` are strictly quiescent single-threaded test/benchmark hooks (`go test -race` cannot detect races in uninstrumented C++ dispatch).
