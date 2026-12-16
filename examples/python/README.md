# Serval Python Bindings (`examples/python/`)

Strictly optional, **zero-dependency** Python 3 (`>= 3.9`, stdlib `ctypes` only) bindings and runnable example application for **Serval** (`cheetah-rateless`) built on top of the pure-streaming C99/C11 FFI (`include/serval/serval_c.h`).

- **Zero pip installs required** (pure Python standard library: `ctypes`, `dataclasses`, `enum`, `hashlib`, `struct`, `threading`, `weakref`, `unittest`).
- **Core CMake never depends on Python** (optional CTest integration is gated behind `-DSERVAL_BUILD_PYTHON_EXAMPLES=ON`, defaulting to `OFF`).
- **Zero-copy buffer support** on CPython for `bytes`, `bytearray`, `memoryview` (including sliced views), `array.array`, and `mmap` with `O(n log n)` read/write overlap detection. Writable buffers are zero-copy on all Python runtimes.
  - Every buffer must be **C-contiguous**; non-contiguous views (e.g. `memoryview(...)[::2]`) are rejected.
  - **Writable outputs must have provably byte-safe storage.** `bytearray`, `mmap`, byte-safe `array.array`, value-only ctypes arrays, and `memoryview`s over them are accepted. Views over `py_object`, pointer, `Structure`, or `Union` storage are rejected, including empty and byte-cast slices.
- **Strict encoder/decoder thread-count independence (`T_enc != T_dec`)**: every handle configures its own local `num_threads` (`1` default, `2..128` private native pool) or attaches to a reusable shared `serval.ThreadPool` (`pool=...`) while producing bit-identical wire packets.
- **Full Streaming C99 ABI v1 coverage**: shared `ThreadPool`, `StreamEncoder`, `StreamDecoder`, compact/short/relative framing (`RepairHeader` M2-Var & M2-R, `StreamCompactFrame`, `StreamShortFrame` F1, `StreamRelativeFrame` F2), and `StreamDecoder.verify_wire_consistency`.
- **Process-global ISA override is NOT thread-safe**: `set_forced_isa()`, `clear_forced_isa()`, and `scoped_isa_override()` change native SIMD dispatch for the whole process; call them only while no encode/decode/emit call is running concurrently on any handle or thread.
- **Safe lifecycle & GIL release**: `with ... as ...:` context managers, idempotent `.close()`, cycle-free `weakref.finalize` GC cleanup, per-handle lock preventing concurrent-`close()` races, and GIL-released native calls for true multi-core parallelism.

---

## 1. Build `libserval.so` (or `.dylib` / `.dll`)

From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target serval_shared -j
```

*(Optional: pass `-DSERVAL_BUILD_PYTHON_EXAMPLES=ON` to register `test_python_bindings` in `ctest`.)*

### Library Discovery Order

`serval` automatically locates `libserval` in this order (first match wins):
1. Explicit `serval.load_library(path)` argument.
2. `SERVAL_LIB_PATH` environment variable (path to a shared-library file).
3. `SERVAL_LIB_DIR` environment variable (directory searched for canonical platform filenames).
4. Local repository build directories relative to `examples/python/`: `../../build-verify/`, `../../build/`, then `examples/python/`.
5. System dynamic linker search (`ctypes.util.find_library("serval")` and platform SONAMEs).

At load time, `serval` verifies `serval_abi_version() == SERVAL_C_ABI_VERSION (1)` before binding symbols.

---

## 2. Run the Demo & Test Suite

No `pip install` is needed — run directly with Python 3:

```bash
# Zero-delay causal sliding-window streaming FEC (early burst recovery, ACK window advance, batched repairs)
python3 examples/python/stream_demo.py

# Full unit & adversarial test suite
python3 -B examples/python/test_serval.py
```

Optional PEP 660 editable install:

```bash
pip install --no-build-isolation --no-deps -e examples/python
```

---

## 3. Quick API Overview

```python
import serval

cfg = serval.StreamConfig(window_size=256, packet_bytes=1409, parity_field=serval.StreamParityField.GF16)
with serval.StreamEncoder(cfg) as enc, serval.StreamDecoder(cfg) as dec:
    for seq in range(64):
        pkt = bytes((seq ^ b) & 0xFF for b in range(cfg.packet_bytes))
        enc.add_source_packet(seq, pkt)
        if not (20 <= seq < 28):  # 8-packet burst loss
            dec.add_source_packet(seq, pkt)
    for hdr, rep in enc.emit_repair_batch(8):
        dec.add_repair_packet(hdr, rep)
    recovered = dec.drain_recovered()  # Poll-based FIFO (zero callback hazards)
```

Recovered-packet FIFO semantics:
- **`recovered_count` is an upper bound.** Entries whose sequence has already expired from retained history are skipped at pop time, so poll until `None` (or use `drain_recovered()`).
- **Drain after batch errors.** `add_repair_batch()` and `add_repair_batch_flat()` ingest rows in order; earlier rows may already have committed and queued recoveries before a later error.
- **No loss on failure.** Every natively popped packet stays owned by the wrapper until a pop API hands it over (`pop_recovered()`, `pop_recovered_into()`, `drain_recovered()`).
- **Compact, short, and relative framing:** `RepairHeader` (fixed 32 B, stateless M2-Var 8..14 B, transport-anchored M2-R 6/7 B), `StreamCompactFrame`, `StreamShortFrame` (F1, bare-UDP safe), and `StreamRelativeFrame` (F2, 2/5/6/7 B under an enclosing AEAD transport).
- **Wire-consistency verification:** default `dec.verify_wire_consistency == False` (trust transport); set `True` on unauthenticated links or diagnostics. Odd-`S` zero-padding, empty-window zero payload, and header/bounds checks remain always fail-closed.

> **Performance tip:** For high packet rates or small payloads (`S <= 1408 B`), prefer the flat/batched methods (`emit_repair_batch`, `emit_repair_batch_flat_into`, `add_repair_batch_flat`) to amortize Python `ctypes` call overhead across batches.
