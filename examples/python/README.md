# Serval Python Bindings (`examples/python/`)

Strictly optional, **zero-dependency** Python 3 (`>= 3.9`, stdlib `ctypes` only) bindings and runnable example applications for **Serval** (`cheetah-rateless`) built on top of the C99/C11 FFI (`include/serval/serval_c.h`).

- **Zero pip installs required** (pure Python standard library: `ctypes`, `dataclasses`, `enum`, `hashlib`, `struct`, `threading`, `weakref`, `unittest`).
- **Core CMake never depends on Python** (optional CTest integration is gated behind `-DSERVAL_BUILD_PYTHON_EXAMPLES=ON`, defaulting to `OFF`).
- **Zero-copy buffer support** on CPython for `bytes`, `bytearray`, `memoryview` (including sliced views), `array.array`, and `mmap` with `O(n log n)` read/write overlap detection. Writable buffers are zero-copy on all Python runtimes. The zero-copy fast path for read-only views is gated to **CPython 3.9–3.14**; elsewhere read-only inputs take a safe-copy fallback.
  - Every buffer (zero-copy or fallback) must be **C-contiguous**; non-contiguous views (e.g. `memoryview(...)[::2]`) are rejected.
  - On the fallback copy path, a read-only input can be proved disjoint from writable outputs only when its root object is an exact `bytes` instance. If any other read-only input (e.g. a non-empty `memoryview(bytearray(...)).toreadonly()`) is combined with a **non-empty writable output** in the same `*_into` call (such as `decode_block_into`), the call raises `ValueError`, even when the destination is a separate buffer. Calls with no writable output span (e.g. all `None` output slots) accept it. Pass `bytes`, or a writable buffer, in that case.
  - **Writable outputs must have provably byte-safe storage.** `bytearray`, `mmap`, byte-safe `array.array`, value-only ctypes arrays, and `memoryview`s over them are accepted. Views over `py_object`, pointer, `Structure` or `Union` storage are rejected, including empty and byte-cast slices. Every exporter's own uncast export format is checked, so a byte-cast or empty slice over object storage is rejected. A genuine `numpy.ndarray` (inspected through its C-level descriptors, and only if numpy is already imported) must have a plain byte-safe scalar dtype and either a `.base` chain to accepted storage or `flags.owndata is True`. A custom Python `__buffer__` class must expose a non-`None` `.base` chain that reaches accepted storage; its `flags.owndata` is not trusted. Any other native exporter (e.g. `io.BytesIO.getbuffer()`) is rejected with `TypeError`, because its storage provenance cannot be established. ctypes and `array.array` provenance is read through C-level descriptors, so subclasses cannot spoof it.
- **Strict encoder/decoder thread-count independence (`T_enc != T_dec`)**: every handle configures its own local `num_threads` (`1` default, `2..128` private native pool) while producing bit-identical wire packets.
- **Safe lifecycle & GIL release**: `with ... as ...:` context managers, idempotent `.close()`, cycle-free `weakref.finalize` GC cleanup, per-handle lock preventing concurrent-`close()` races, and GIL-released native calls for true multi-core parallelism. Calling `__init__` again on a live handle raises `TypeError`. Caller buffer hooks and `FountainConfig.to_c()` overrides run outside the handle lock, so they may read handle properties.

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
1. Explicit `serval.load_library(path)` argument. This takes precedence over both environment variables and fails immediately if `path` is not a loadable file.
2. `SERVAL_LIB_PATH` environment variable: a path to a shared-library **file**. It fails immediately if set but empty or invalid.
3. `SERVAL_LIB_DIR` environment variable: a directory searched for the canonical platform filenames (`libserval.so`, `libserval.so.1`, `libserval.dylib`, `libserval.1.dylib`, `serval.dll`, `libserval.dll`). It fails immediately if set and no loadable library is found inside.
4. Local repository build directories relative to `examples/python/`, in order: `../../build-verify/`, `../../build/`, then `examples/python/`.
5. System dynamic linker search. It tries `ctypes.util.find_library("serval")` first, then platform SONAMEs such as `libserval.so.1` / `libserval.so` (Linux), `libserval.1.dylib` (macOS), or `serval.dll` (Windows).

`serval.load_library(path=None) -> str` loads (or reloads) the library and returns a `str`:
- For explicit, `SERVAL_LIB_PATH`, `SERVAL_LIB_DIR`, and repository-build loads, it returns the **resolved absolute filesystem path**.
- When step 5 finds the library, it returns the exact argument that loaded successfully. This is usually a **system linker name / SONAME** (e.g. `libserval.so.1`), but `ctypes.util.find_library()` can also return an actual filesystem path (e.g. an absolute DLL path found on Windows `PATH`).

Do **not** feed a bare SONAME returned by step 5 back as `SERVAL_LIB_PATH`; that variable must name an existing file, so a child process would fail. Leave both variables unset so the child repeats system discovery, or forward only an absolute file path.

Handles that already exist keep the library instance they were created with. Only handles created after a `load_library()` call use the newly loaded library.

At load time, `serval` verifies `serval_abi_version() == SERVAL_C_ABI_VERSION (1)` before binding symbols.

---

## 2. Run the Demos & Test Suite

No `pip install` is needed — run directly with Python 3:

```bash
# Mode 1: Horizon-free exact-MDS block fountain (Tier 1 -> 2 -> 3 out to 2^32-1, odd S=1409, T_enc=4 -> T_dec=1)
python3 examples/python/fountain_demo.py

# Mode 2: Zero-delay causal sliding-window streaming FEC (early burst recovery, ACK window advance, batched repairs)
python3 examples/python/stream_demo.py

# Mode 2 App: File-over-time streaming transfer with Gilbert-Elliott burst loss + SHA-256 verification
python3 examples/python/file_transfer_demo.py
python3 examples/python/file_transfer_demo.py --file README.md --loss-rate 0.15 --burst-len 12
python3 examples/python/file_transfer_demo.py --file in.bin --out out.bin --window-size 64
```

`file_transfer_demo.py` validates every option before reading input or generating a payload. Each invalid option exits with code 2 and a message naming its flag:
- `--packet-bytes` must be in `48..16777216`.
- `--window` / `--window-size` must be in `16..16384`.
- `--enc-threads` / `--dec-threads` must be in `0..128`.
- `--burst-len` must be in `1..1000000`.
- `--loss-rate` must be finite and in `[0, 0.6)`.
- `--seed` must be in `[0, 2^64-1]`.

`--file` must name a regular file. FIFOs and devices are rejected after a non-blocking open, and a file that changes size or mtime during the read is rejected. `--out` must not name the same file as `--file` (hard links included). The output is written atomically. Where the platform supports directory descriptors, every step is anchored to one opened destination directory: the alias check against the input's device/inode, the exclusive staging file (short fixed `.srvtmp-` prefix, created with mode `0o666` minus the process umask), and the final `os.replace`. Only the ordinary `0o777` permission bits of an existing regular destination are preserved. When replacing an existing file, the stage is created private (`0600`) on POSIX and the final mode is applied through the open descriptor. On Windows, staged files inherit the destination directory's ACLs; the demo does not construct custom security descriptors.

```bash
# Full unit & adversarial test suite
python3 examples/python/test_serval.py
```

Optional PEP 660 editable install, if you want `import serval` outside `examples/python/`. Prerequisites:
- A PEP 660-capable `pip` (**>= 21.3**).
- With `--no-build-isolation`: `setuptools>=64` already installed in the environment, plus the `wheel` package when using older setuptools releases that still rely on it to build the editable wheel. Either `pip install wheel`, or drop `--no-build-isolation` so pip provisions the build backend itself.

The runtime dependency list stays empty.

```bash
pip install --no-build-isolation --no-deps -e examples/python
```

---

## 3. Quick API Overview

### Mode 1 — Exact-MDS Block Fountain

```python
import serval

K, S = 100, 1409
sources = [bytes(((i * 31) ^ b) & 0xFF for b in range(S)) for i in range(K)]

with serval.FountainEncoder(K, S, num_threads=4) as enc:
    enc.encode_block(sources)
    repairs = enc.emit_repair_batch(0, 60)  # Exact wire lengths trimmed per tier

with serval.FountainDecoder(K, S, num_threads=1) as dec:
    for i in range(40):
        dec.add_packet(i, sources[i])
    for r_idx, rep in enumerate(repairs):
        dec.add_packet(serval.fountain_repair_packet_id(K, r_idx), rep)
    recovered = dec.decode()
assert recovered == sources
```

One-shot block decode (`decode_block`, `decode_block_into`, `decode_block_flat_into`):
- On **any** failure the decoder is left cleanly empty, with its configuration and `num_threads` kept. This covers Python validation, allocation and marshalling errors, and interrupts on return from C; each is cleared under the same lock hold. A non-OK status returned by C is not cleared a second time by Python, because C already cleaned up. Packets added concurrently afterwards are therefore kept.
- `decode_block()` validates IDs, wire lengths, and retained duplicates before it allocates the `K * S` output. Retained duplicates are found by replaying native source retention and repair admission/eviction over every row, so ignored surplus repairs stay valid. It also checks `len(packets) < K` before allocating.
- `decode_block_flat_into()` checks the output extent before pinning the input. It validates strides and every input row before allocating any ctypes metadata. Only the input and output spans actually used must be disjoint.

### Mode 2 — Zero-Delay Causal Sliding-Window Streaming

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
- **`recovered_count` is an upper bound.** Its alias is `pending_recovered_count`. Entries whose sequence has already expired from retained history are skipped at pop time, so `pop_recovered()` / `pop_recovered_into()` can return `None` before `recovered_count` pops have happened. Poll until `None` (or use `drain_recovered()`) instead of looping exactly `recovered_count` times.
- **Drain after batch errors.** `add_repair_batch()` and `add_repair_batch_flat()` ingest rows in order. If one raises, earlier rows may already have committed and queued recoveries. Call `drain_recovered()` (or pop until `None`) after the exception so those deliveries are not lost.
- **No loss on failure.** Every natively popped packet stays owned by the wrapper until a pop API actually hands it over. That holds for `pop_recovered()`, `pop_recovered_into()` and `drain_recovered()`, and covers a `MemoryError`, a too-small `out` buffer, or a `KeyboardInterrupt` at any point. Such a packet is returned first, in order, by the next pop or drain call. It is never duplicated. Held packets are included in `recovered_count`. They are discarded by a successful `reset()` (or an interrupted one) and by `close()`, and are kept if the native reset is rejected.
- `pop_recovered_into()` is **not** zero-copy. In steady state it reuses one packet-sized internal scratch buffer (no new payload allocation) and makes one copy into `out` per packet. In exchange, no packet is consumed before its bytes and sequence number are delivered.
- **Exact commit boundary.** Each pop API commits by dequeuing the delivered packet as its very last step before returning (`drain_recovered()` commits the whole batch at once). An asynchronous exception before that point leaves the packet queued for redelivery. Python cannot make the return itself atomic, so an exception raised exactly at the return boundary, after the dequeue, is the only window this guarantee cannot cover.

```python
try:
    dec.add_repair_batch(hdrs, payloads)
finally:
    for rec in dec.drain_recovered():
        deliver(rec.seq, rec.data)
```

> **Performance tip:** For high packet rates or small payloads (`S <= 1408 B`), prefer the flat/batched methods (`encode_block_flat`, `emit_repair_batch`, `emit_repair_set`, `decode_flat_into`, `add_repair_batch_flat`) to amortize Python `ctypes` call overhead across whole blocks or batches.
