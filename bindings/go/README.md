# Serval Go Bindings

Safe, zero-allocation Go `cgo` bindings for the unified Serval streaming erasure codec (`SERVAL_1.0`, exact 21 C99 exports).

- **Self-describing wire frames:** `Encoder.AddSource(data, priority)` assigns monotonic `seq` automatically, and `Decoder.AddRepair(wire)` decodes directly from the repair wire slice without out-of-band endpoint fields.
- **Zero-allocation packet path:** `Encoder` and `Decoder` preallocate 64-byte-aligned native workspaces via `MakePlan(params, limits)` (`0` Go heap allocations per packet on `AddSource`, `EmitRepair`, `AddRepair`, `PeekRecovered`, and `PopRecovered`).
- **`cgocheck2`-clean scatter-gather batching:** `EmitRepairBatch` and `AddRepairBatch` stage spans in C scratch memory, passing strict `GOEXPERIMENT=cgocheck2` pointer audits while driving Serval's multi-row GEMM and Schechter batch solvers.

```bash
./build_native.sh
go test -race -count=1 ./...
GOEXPERIMENT=cgocheck2 go test -race -count=1 ./...
go run ./cmd/demo
```
