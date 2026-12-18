# Serval Go Bindings (`bindings/go`)

Idiomatic cgo bindings for **Serval (`SERVAL_1.0`, 101 C99 exports)** covering v1 causal sliding-window streaming FEC (`GF16`/`GF32`, `1T`/shared `ThreadPool` `MT`, compact framing) and v2 streaming FEC (`R4`, `R4_D5`, `R6_ORTHO`, `M2-DEC`, `T32`, and `STREAM_UEP` Unequal Error Protection).

- Zero external Go dependencies; zero CMake required (`//go:generate ./build_native.sh` compiles `native/libserval.a` with strict per-TU baseline ISA isolation).
- `GOEXPERIMENT=cgocheck2` and `-race` compliant (uses C-heap 64B-aligned workspaces for v2 and `cgo.Handle` for v1 recovery callbacks).

## Build, Test & Run

From the repository root:

```bash
cd bindings/go
go generate ./...
go test -v -race ./...
go run ./cmd/demo
```

To build against an out-of-tree Serval checkout, set `SERVAL_SRC_DIR=/path/to/serval` before `go generate ./...`.
