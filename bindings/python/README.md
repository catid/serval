# Serval for Python

The distribution is `purrfec-serval`. Import it as `serval`. The wrapper uses `ctypes` and has no Python runtime dependencies.

To install this checkout, use a virtual environment with Python 3.9 or newer and a C++20 compiler. Run this from the repository root.

```bash
python3 -m pip install ./bindings/python
```

## Does a trailing zero survive recovery?

Drop the entire original and deliver a single Tiny repair. The last byte of `b"A\x00"` is part of the payload. The recovered length is two.

```python
import serval

params = serval.StreamParams(window_packets=64, max_packet_bytes=64)
plan = params.plan()
wire = bytearray(plan.max_repair_bytes)
out = bytearray(plan.max_packet_bytes)

with serval.Encoder(params) as enc, serval.Decoder(params) as dec:
    seq = enc.add_source(b"A\x00")
    frame = enc.emit_repair_into(wire)
    assert frame.bytes == 67
    dec.add_repair(memoryview(wire)[:frame.bytes])
    packet = dec.pop_recovered_into(out)
    assert packet is not None and packet.seq == seq
    assert out[:packet.bytes] == b"A\x00"
    assert dec.pop_recovered_into(out) is None
```

In a live stream, send each original with its sequence number and tier. Pass surviving originals to `dec.add_source(seq, data, priority)`. After either kind of input, pop until you get `None`. A packet with `bytes == 0` is a valid recovery.

For three tiers choose `serval.Mode.PRIORITY` and use `serval.Priority.HIGH`, `MED` or `LOW`. The [demo](demo.py) shows how to recover two losses with General and `serval.Scope.TAIL`.

## Which buffers can I reuse?

Give the wrapper C-contiguous inputs and writable, C-contiguous outputs. The usual CPython path borrows the buffer for the duration of the call, including read-only inputs. The portable fallback can copy read-only buffers. Reuse `bytearray` outputs and slice a `memoryview` to send only the written bytes.

The native codec uses workspace allocated at construction. Python still creates metadata and objects, including lists for batches. Use context managers or call `close()` on each handle.

<details>
<summary>How do I handle short buffers and partial batches?</summary>

An accepted ingest returns a `serval.Outcome`. An empty peek or pop returns `None`. Native errors raise `serval.ServalError`. Check `exc.status`, and use `exc.required_bytes` when available for a short output buffer.

`emit_repair_batch_into` takes disjoint writable buffers. `add_repair_batch` takes the actual repair slices. On a native batch error, `exc.done` counts completed entries and `exc.frames` or `exc.outcomes` preserves their metadata. On `serval.Status.DRAIN`, pop and resume at the first unconsumed input. See [the exception for inconsistent deferred repairs](../../docs/USAGE.md#when-should-i-retry).

</details>

## Build from a checkout

For an editable install and the tests, start in `bindings/python`. The build uses setuptools and the [native source list](../../cmake/native_sources.manifest).

```bash
python3 -m pip install -e . pytest
python3 -B -m pytest
python3 -B demo.py
```

If you already built a shared library, set `SERVAL_LIB_PATH` to its full path before importing `serval`. See the [loader](serval/_ffi.py), [wrapper](serval/stream.py) and [stream settings](../../docs/USAGE.md).
