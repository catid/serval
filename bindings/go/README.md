# Serval for Go

The [demo](cmd/demo/main.go) sends six messages and drops numbers 1 and 4. It asks for two tail repairs at the same endpoint. The decoder prints `go-packet-1` and `go-packet-4`.

## Run it from this directory

Use Go 1.22 or newer with cgo enabled, a C++20 compiler and `ar`. The [build script](build_native.sh) reads the [native source list](../../cmake/native_sources.manifest) and creates `native/libserval.a` and a local header. The package supplies cgo link flags for Linux and macOS.

```bash
./build_native.sh
go run ./cmd/demo
go test -race -count=1 ./...
GOEXPERIMENT=cgocheck2 go test -race -count=1 ./...
```

Import `github.com/catid/serval/bindings/go` as `serval`. Rebuild the archive when the C++ sources change. If you build the binding outside this checkout, point `SERVAL_SRC_DIR` at the repository root. The archive must exist in the package directory used by the Go build.

## How do I use a local checkout from another module?

Build the archive in `serval/bindings/go` first. Add the import above to your application. If your application and `serval` are sibling directories, run these commands beside your application's `go.mod`. Adjust the relative path for other layouts.

```bash
go mod edit -replace github.com/catid/serval/bindings/go=../serval/bindings/go
go mod tidy
```

## Does a trailing zero survive?

The [Rust](../rust/README.md) and [Python](../python/README.md) examples drop `41 00` and recover it with one Tiny repair. Try the same experiment in Go. The output is `67 repair bytes recovered 41 00`.

<details>
<summary>Run the two-byte example</summary>

Save this outside the package as `/tmp/serval-tiny.go`. After building the native archive, run `go run /tmp/serval-tiny.go` from `bindings/go`.

```go
package main

import (
	"fmt"

	"github.com/catid/serval/bindings/go"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	params := serval.DefaultStreamParams()
	params.WindowPackets = 64
	params.MaxPacketBytes = 64
	plan, err := params.Plan(nil)
	check(err)
	enc, err := serval.NewEncoder(params)
	check(err)
	defer enc.Close()
	dec, err := serval.NewDecoder(params, nil)
	check(err)
	defer dec.Close()

	seq, err := enc.AddSource([]byte{0x41, 0x00}, serval.PriorityHigh)
	check(err)
	wire := make([]byte, plan.MaxRepairBytes)
	frame, err := enc.EmitRepair(wire, serval.Request{})
	check(err)
	_, err = dec.AddRepair(wire[:frame.Bytes])
	check(err)

	out := make([]byte, plan.MaxPacketBytes)
	pkt, ok, err := dec.PopRecovered(out)
	check(err)
	if !ok || pkt.Seq != seq || pkt.Bytes != 2 {
		panic("expected one two-byte recovery")
	}
	fmt.Printf("%d repair bytes recovered % x\n", frame.Bytes, out[:pkt.Bytes])
}
```

</details>

## Which slice goes on the wire?

Use `params := serval.DefaultStreamParams()`, set the window and maximum, then call `params.Plan(nil)`. Create `serval.NewEncoder(params)` and `serval.NewDecoder(params, nil)`, checking both errors. Defer `Close()` on each successful handle.

| Operation | What to keep |
| --- | --- |
| `enc.AddSource(data, serval.PriorityHigh)` | The returned `uint64` sequence number. Send it with the original and its tier. |
| `enc.EmitRepair(wire, serval.Request{})` | On success send `wire[:frame.Bytes]`. Allocate `wire` with length `plan.MaxRepairBytes`. |
| `dec.AddSource(seq, data, tier)` or `dec.AddRepair(wire)` | Every successful `Outcome` consumes the input, including `OutcomeDeferred`. |
| `pkt, ok, err := dec.PopRecovered(out)` | Check `err` first. With `ok` true use `out[:pkt.Bytes]`, even if empty. With `ok` false and no error the queue is empty. |

For Priority, use `serval.ModePriority` and classify originals with `PriorityHigh`, `PriorityMedium` or `PriorityLow`. For a final General burst use `serval.Request{Scope: serval.ScopeTail}` from the first repair.

<details>
<summary>What if a batch stops halfway through?</summary>

`EmitRepairBatch` and `AddRepairBatch` return a completed count alongside any error. Output slices must be disjoint. Supply enough metadata entries or pass `nil`. If ingest returns `serval.ErrDrain` after four entries, pop pending packets and resume at `repairs[4:]`. Check the [replay exception](../../docs/USAGE.md#when-should-i-retry) before retrying an inconsistency.

The [wrapper](stream.go) preallocates native workspaces and separate batch scratch. It copies batch payloads through C memory so the C span arrays hold no Go pointers. It stages up to 64 outputs or 256 inputs per call, reducing the input chunk to 64 when the maximum repair exceeds 2,048 bytes. The [tests](serval_test.go) check allocations with reusable buffers.

</details>

[Stream settings](../../docs/USAGE.md) · [How recovery works](../../codec_details.md)
