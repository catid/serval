# Serval Python Bindings

Zero-runtime-dependency Python bindings for the unified Serval streaming erasure codec (`include/serval/serval.h`).

## Allocation & Buffer-Protocol Guarantee

- **Zero native packet-path allocations:** `Encoder` and `Decoder` preallocate one 64-byte-aligned native workspace at construction time and release both the native handle and workspace deterministically on `close()` or context-manager exit (`0` `libserval` heap allocations on `add_source`, `emit_repair`, `add_repair`, or `pop_recovered`).
- **Zero payload-sized buffer copies:** `bytes`, `bytearray`, and C-contiguous `memoryview` slices (writable and read-only, including embedded NUL bytes) are pinned directly in place via CPython's `PyObject_GetBuffer` / `PyBuffer_Release` C-API using small per-call `Py_buffer` descriptors.
- **Interpreter object overhead:** While native `libserval` performs zero steady-state allocations, each Python call constructs small `_PyBuffer` context helpers and immutable Python return values (`Frame`, `Packet`, and `Stats` frozen dataclasses; `Outcome` is an `IntEnum`) without copying packet payloads.

```bash
python3 -m pip install -e . --no-build-isolation
python3 -B -m pytest
python3 -B demo.py
```
