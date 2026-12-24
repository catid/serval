# Serval Python Bindings (`purrfec-serval`)

Zero-runtime-dependency Python bindings for the unified [Serval](https://github.com/catid/serval) streaming erasure codec (`include/serval/serval.h`, `SERVAL_1.0`, exact 21 C99 exports).

```bash
pip install purrfec-serval
```

## Allocation & Buffer-Protocol Guarantee

- **Zero native packet-path allocations:** `Encoder` and `Decoder` preallocate one 64-byte-aligned native workspace via `serval_plan()` at construction time and release both the native handle and workspace deterministically on `close()` or context-manager exit (`0` `libserval` heap allocations on `add_source`, `emit_repair_into`, `add_repair`, `peek_recovered`, or `pop_recovered_into`).
- **Self-describing wire frames:** `Encoder.add_source(data, priority)` assigns monotonic `seq` automatically, and `Decoder.add_repair(wire)` decodes directly from the self-describing repair wire buffer.
- **Zero payload-sized buffer copies on CPython + portable fallback:** `bytes`, `bytearray`, and C-contiguous `memoryview` slices (writable and read-only, including embedded NUL bytes) are pinned directly in place via CPython's `PyObject_GetBuffer` / `PyBuffer_Release` C-API, with an automatic safe `memoryview` fallback on non-CPython or `Py_TRACE_REFS` debug builds.

## Local Development

```bash
python3 -m pip install -e . --no-build-isolation
python3 -B -m pytest
python3 -B demo.py
```
