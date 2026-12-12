# Serval Python Bindings (`examples/python/`)

Strictly optional, **zero-dependency** Python 3 (`>= 3.9`, stdlib `ctypes` only) bindings and runnable example applications for **Serval** (`cheetah-rateless`) built on top of the C99/C11 FFI (`include/serval/serval_c.h`).

- **Zero pip installs required** (pure Python standard library: `ctypes`, `dataclasses`, `enum`, `hashlib`, `struct`, `threading`, `weakref`, `unittest`).
- **Core CMake never depends on Python** (optional CTest integration is gated behind `-DSERVAL_BUILD_PYTHON_EXAMPLES=ON`, defaulting to `OFF`).
- **Zero-copy buffer support** on CPython for `bytes`, `bytearray`, `memoryview` (including sliced views), `array.array`, and `mmap` with `O(n log n)` read/write overlap detection. Writable buffers are zero-copy on all Python runtimes. The zero-copy fast path for read-only views is gated to **CPython 3.9–3.14**; elsewhere read-only inputs take a safe-copy fallback.
  - Every buffer (zero-copy or fallback) must be **C-contiguous**; non-contiguous views (e.g. `memoryview(...)[::2]`) are rejected.
  - On the fallback copy path, a read-only input can be proved disjoint from writable outputs only when its root object is an exact `bytes` instance. If any other read-only input (e.g. a non-empty `memoryview(bytearray(...)).toreadonly()`) is combined with a **non-empty writable output** in the same `*_into` call (such as `decode_block_into`), the call raises `ValueError`, even when the destination is a separate buffer. Calls with no writable output span (e.g. all `None` output slots) accept it. Pass `bytes`, or a writable buffer, in that case.
  - **Writable outputs must have provably byte-safe storage.** `bytearray`, `mmap`, byte-safe `array.array`, value-only ctypes arrays, and `memoryview`s over them are accepted. Views over `py_object`, pointer, `Structure` or `Union` storage are rejected, including empty and byte-cast slices. Every exporter's own uncast export format is checked, so a byte-cast or empty slice over object storage is rejected. A genuine `numpy.ndarray` (inspected through its C-level descriptors, and only if numpy is already imported) must have a plain byte-safe scalar dtype and either a `.base` chain to accepted storage or `flags.owndata is True`. A custom Python `__buffer__` class must expose a non-`None` `.base` chain that reaches accepted storage; its `flags.owndata` is not trusted. Any other native exporter (e.g. `io.BytesIO.getbuffer()`) is rejected with `TypeError`, because its storage provenance cannot be established. ctypes and `array.array` provenance is read through C-level descriptors, so subclasses cannot spoof it.
- **Strict encoder/decoder thread-count independence (`T_enc != T_dec`)**: every handle configures its own local `num_threads` (`1` default, `2..128` private native pool) or attaches to a reusable shared `serval.ThreadPool` (`pool=...`) while producing bit-identical wire packets.
- **Full C99 ABI v1 coverage (200/200 exports: 166 required Wave C-2.5 + 2 atomic Wave C-4.5 wire-consistency + 32 atomic Wave D exports)**: shared `ThreadPool`, Mode 1 cache policies (`FountainCachePolicy`: `FULL` / `NO_DFS` / `MINIMAL`), opt-in incremental Tier-3 epoch rebase (`FountainConfig.incremental_epoch_rebase`), opt-in random-repair jet index (`FountainRandomRepairIndex` + `RandomRepairIndexMode`), concurrent read-only `emit_repair*_const` (shared reader-writer lock on `FountainEncoder` with optional caller-owned `scratch`), `K+1` deterministic syndrome check (`FountainDecoder.verify_extra_packet`), immutable shared multi-stripe decode plans (`FountainDecodePlan`), stateless thread-safe `fountain_decode_block*`, Mode 1 compact/session framing (`M1-Var`, `M1-S4`, `M1-B6`, `M1-B8`), Mode 2 compact/short/relative framing (`RepairHeader` M2-Var & M2-R, `StreamCompactFrame`, `StreamShortFrame` F1, `StreamRelativeFrame` F2), and `StreamDecoder.verify_wire_consistency`. All 5 additive extension groups are validated atomically at library load time (rejecting partially migrated shared libraries with `ServalLibraryError` while retaining compatibility with legacy 166/168-export builds).
- **Process-global ISA override is NOT thread-safe**: `set_forced_isa()`, `clear_forced_isa()` and `scoped_isa_override()` change native SIMD dispatch for the whole process; per `serval_c.h`, call them only while no encode/decode/emit call is running concurrently on any handle or thread (test/benchmark hooks, same contract as the Go and Rust bindings).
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
- `--loss-rate` and `--burst-len` must also satisfy `(loss_rate / (1 - loss_rate)) / burst_len <= 1` so the Gilbert–Elliott burst-entry probability stays in `[0, 1]` (in particular, `--burst-len 1` requires `--loss-rate <= 0.5`).
- `--seed` must be in `[0, 2^64-1]`.

`--file` must name a regular file. FIFOs and devices are rejected after a non-blocking open, and a file that changes size or mtime during the read is rejected. `--out` must not name the same file as `--file` (hard links included). The output is written atomically. Where the platform supports directory descriptors, every step is anchored to one opened destination directory: the alias check against the input's device/inode, the exclusive staging file (short fixed `.srvtmp-` prefix, created with mode `0o666` minus the process umask), and the final `os.replace`. Only the ordinary `0o777` permission bits of an existing regular destination are preserved. When replacing an existing file, the stage is created private (`0600`) on POSIX and the final mode is applied through the open descriptor. On Windows, staged files inherit the destination directory's ACLs; the demo does not construct custom security descriptors.

```bash
# Full unit & adversarial test suite (test_serval.py also disables .pyc generation internally)
python3 -B examples/python/test_serval.py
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
- On any failure before the native decode commits (including Python validation, allocation and marshalling errors, and interrupts before or during the native call), the decoder is left cleanly empty, with its configuration and `num_threads` kept; a non-OK status returned by C is not cleared a second time by Python because C already cleaned up. Once a successful native decode has committed, an asynchronous exception arriving during subsequent unlocking, caller-buffer release, or return propagates without clearing the committed state, and packets added concurrently after the handle lock is released are kept.
- For disjoint caller buffers, packet IDs, wire lengths, retained duplicates and `len(packets) < K` are validated by the C ABI itself (IDs, lengths and extents in row order before anything is ingested; retained duplicates and `len(packets) < K` during its staged ingestion, which is rolled back on error), not re-scanned row by row in Python, so every error raises the same `ServalError` subclass as the native call. In `decode_block_into()`, overlapping input/output buffers are rejected with `ValueError` before calling into C; with fewer than `K` packets, `decode_block()` lets C report the error without ever allocating the `K * S` output (with `K` or more it allocates the output first).
- `decode_block_flat_into()` checks the output extent before pinning the input, and strides/extents in O(1) before acquiring any ctypes metadata. Only the input and output spans actually used must be disjoint; an overlap `ValueError` is raised only after every row is confirmed valid, so an invalid row's `ServalError` keeps precedence.
- Pointer / length / ID / header tables passed to C are reusable per-handle ctypes arrays (grown geometrically, guarded by the handle lock, dropped on `close()`). They hold plain integer addresses only, never references to caller buffers; tables above 65,536 entries are allocated per call and not retained.

Cache policies, shared thread pools, concurrent `const` emission & stateless decode:
- Pass `cache_policy=serval.FountainCachePolicy.{FULL,NO_DFS,MINIMAL}` to `FountainEncoder(...)` or `enc.reset(...)` (query via `enc.cache_policy`, size with `fountain_encoder_workspace_bytes` / `fountain_encoder_emit_scratch_bytes`).
- Share a `serval.ThreadPool(num_threads)` across multiple handles (`pool=pool` on `FountainEncoder`, `FountainDecoder`, `StreamEncoder`, `StreamDecoder`) or pass it to batch/set const emitters (`emit_repair_batch*_const(..., pool=pool)`, `emit_repair_set*_const(..., pool=pool)`) and stateless decoders (`fountain_decode_block*(..., pool=pool)`). Single-repair `emit_repair_const` and `emit_repair_into_const` run serial 1T and accept only `scratch=`. Attached handles retain an intrusive native reference, so closing the `ThreadPool` wrapper while attached handles remain open is memory-safe; in-flight borrowed calls hold a shared lock so concurrent `pool.close()` waits for them.
- Once a `FountainEncoder` is finalized, any number of Python threads may call `emit_repair_const`, `emit_repair_into_const`, `emit_repair_batch*_const`, `emit_repair_set*_const`, and read-only properties concurrently on the same encoder (GIL released in C) with disjoint output buffers and optional caller-owned `scratch=` buffers (sized via `fountain_encoder_const_emit*_scratch_bytes`).
- Stateless Mode 1 decode without a `FountainDecoder` handle: `fountain_decode_block` returns `(list[bytes], FountainDecodeStats)`, while `fountain_decode_block_into` and `fountain_decode_block_flat_into` decode zero-copy directly into caller-provided disjoint output buffers and return `FountainDecodeStats` (each accepts optional `config=`, `pool=`, and `scratch=` sized via `fountain_decode_block_scratch_bytes(k, packet_bytes, packet_count=len(packet_ids), config=config, max_threads=pool.num_threads if pool is not None else 1)`; all writable output and `scratch=` buffers must be pairwise disjoint and disjoint from input packet buffers, and concurrent callers must pass disjoint `scratch=` buffers or `scratch=None`).
- `FountainPacketHeader` supports fixed 16 B (`to_bytes`/`from_bytes`), self-describing M1-Var 4..16 B (`compact_size*`, `to_compact_*`, `from_compact_bytes`), and session-known 4/6/8 B (`to_session_{id4,blk16_id4,blk32_id4}_*`, `from_session_*_bytes`) profiles, plus `validate()`.

Wave D Mode 1 extensions (opt-in incremental rebase, random-repair jet index, `K+1` syndrome verification & multi-stripe decode plans):
- **Incremental Tier-3 epoch rebase (`F3-Alt`):** Set `FountainConfig(incremental_epoch_rebase=True)` (strictly `bool`, keeping the 24-byte `serval_fountain_config_t` ABI struct unchanged) or pass `incremental_epoch_rebase=True` to `FountainEncoder(...)`, `enc.reset(...)`, or `fountain_encoder_workspace_bytes(...)`. Query the active mode via `enc.incremental_epoch_rebase`. Calling `enc.reset(k, S)` with both `config=None` and `incremental_epoch_rebase=None` preserves the existing rebase flag and cache policy.
- **Random-repair jet index (`F2-A`):** Build `FountainRandomRepairIndex(enc, mode=serval.RandomRepairIndexMode.{BALANCED,FAST,COMPACT}, pool=..., init_scratch=...)` over a finalized `FountainEncoder` (size via `FountainRandomRepairIndex.{workspace_bytes,init_scratch_bytes,emit_scratch_bytes}` and inspect modes via `mode.name_c()` / `random_repair_index_mode_name`). Call `idx.emit_repair(repair_idx, pool=..., scratch=...)` or zero-copy `idx.emit_repair_into(repair_idx, out, pool=..., scratch=...)` concurrently across threads with disjoint outputs and scratch buffers.
  - **Borrowed-encoder lifetime contract:** Each live `FountainRandomRepairIndex` holds a strong Python keepalive reference to its parent `FountainEncoder` and registers an active borrow token on the encoder's handle state. While any index borrows `enc`, `enc.close()` and all mutators (`reset`, `add_source_packet`, `finalize_source`, `encode_block*`, mutable `emit_repair*`) raise `ServalInvalidArgumentError`, whereas read-only properties, `enc.emit_repair*_const()`, and `idx.emit_repair*()` run concurrently without external locks. Close dependent indices before closing `enc` (e.g., nested `with FountainEncoder(...) as enc: with FountainRandomRepairIndex(enc) as idx:`).
- **`K+1` deterministic syndrome check (`7.4a`):** Once a `FountainDecoder` has received at least `K` distinct packets (including after `decode_block*`), call `dec.verify_extra_packet(packet_id, data, pool=..., scratch=...) -> bool` (sized via `FountainDecoder.verify_extra_scratch_bytes` / `fountain_decoder_verify_extra_scratch_bytes`). Returns `True` when `(packet_id, data)` is algebraically consistent with the canonical `K` physically resident packets, `False` on a non-zero syndrome (corrupted payload), and raises typed `ServalError` subclasses on preflight errors (`ServalNeedMorePacketsError`, `ServalCapacityExceededError`, `ServalDuplicatePacketError`, `ServalInvalidSizeError`, `ServalWorkspaceTooSmallError`). Displaced/ignored surplus repairs are accepted as distinct `(K+1)`-th verification points. Acquires a shared read lock so multiple threads may verify concurrently on a quiescent `FountainDecoder` (each concurrent call's writable `scratch` must be disjoint from peer writable `scratch` buffers and active `data` inputs).
- **Immutable shared multi-stripe decode plan (`7.5a`):** Build `FountainDecodePlan(k, packet_ids, config=..., pool=..., init_scratch=...)` once for a shared erasure geometry (size via `FountainDecodePlan.{workspace_bytes,init_scratch_bytes,stripe_scratch_bytes}` — passing `packet_count >= len(packet_ids)` when `len(packet_ids) > k` — and tight per-plan `plan.plan_stripe_scratch_bytes(packet_bytes, max_threads=...)`), then decode arbitrary lockstep stripes concurrently across threads via `plan.decode_stripe(packet_bytes, packets, outputs=..., pool=..., scratch=...)` (returns `(list[bytes], FountainDecodeStats)` when `outputs=None` or `FountainDecodeStats` when `outputs` is given, allowing `None` for surviving source slots), `plan.decode_stripe_into(...)`, or `plan.decode_stripe_contiguous(...)` (aliased as `plan.decode_stripe_flat_into(...)`), keeping each concurrent call's writable output and `scratch` buffers disjoint from peer writable buffers and active inputs. Inspect plan geometry via `source_count`, `domain_size`, `input_packet_count`, `lost_source_count`, `dense_block_count`, `sparse_repair_count`, `active_tier`, and `packet_ids`.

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
- **No loss on failure.** Every natively popped packet stays owned by the wrapper until a pop API actually hands it over. That holds for `pop_recovered()`, `pop_recovered_into()` and `drain_recovered()`, and covers a `MemoryError`, a too-small `out` buffer, or a `KeyboardInterrupt` before commit (see exact commit boundary below). Such a packet is returned first, in order, by the next pop or drain call. It is never duplicated. Held packets are included in `recovered_count`. They are discarded by a successful `reset()` (or an interrupted one) and by `close()`, and are kept if the native reset is rejected.
- `pop_recovered_into()` provides **direct payload delivery with reusable recovery storage (no intermediate payload buffer allocation)**: while the wrapper holds no packets, the native FIFO entry is popped directly into `out` (the call still creates small transient Python buffer-pinning wrappers). Packets the wrapper already holds (left by an earlier failed or interrupted pop) are delivered first, in order, by one copy each. C writes the packet's `seq`/length into a pre-reserved spare record's own storage, so if any exception (including `MemoryError` while boxing `seq`) interrupts a committed direct pop while the handle lock is held, the packet is copied back out of the still-pinned `out` into that spare (without allocating or boxing integers) and redelivered first by the next pop or drain call.
- **Exact commit boundary.** Each pop API commits as its very last step under the handle lock: by dequeuing the delivered packet (`drain_recovered()` commits the whole batch at once), or, for a direct `pop_recovered_into()`, by the native pop itself. An exception before that point leaves the packet queued for redelivery. Caller buffer exports are deliberately released after the handle lock (so buffer release hooks may call handle methods without deadlocking), and Python cannot make that release or the return itself atomic, so an asynchronous exception (e.g. `KeyboardInterrupt`) raised after the commit, while unlocking, releasing the `out` export, or returning, is the only window this guarantee cannot cover.

```python
try:
    dec.add_repair_batch(hdrs, payloads)
finally:
    for rec in dec.drain_recovered():
        deliver(rec.seq, rec.data)
```

Mode 2 compact, short, and relative framing:
- `RepairHeader` supports fixed 32 B (`to_bytes`/`from_bytes`), stateless little-endian M2-Var 8..14 B (`compact_size`, `to_compact_*`, `from_compact_bytes`), `is_canonical_anchored()`, and transport-anchored M2-R 6/7 B (`relative_size`, `to_relative_*`, `from_relative_bytes`). Compact, short, and relative repair deserializers elide `repair_seq` on the wire and reconstruct `repair_seq == 0` (unused by `StreamDecoder`). Canonical anchoring is required by `M2-R` and `F2`; `M2-Var` and `F1` also accept valid non-anchored headers via the `0xC0` escape.
- Multiplexed source+repair profiles: `StreamCompactFrame` (M2-Var, little-endian: 5/7/9 B source, 8..14 B repair), `StreamShortFrame` (F1, little-endian: 2..9 B source, 6..14 B repair; stateless bare-UDP safe), and `StreamRelativeFrame` (F2, big-endian bit-packed 15-bit relative sequence: 2 B source, 5/6/7 B repair; `b = 15`).
- Wire-consistency verification: by default when the `verify_wire_consistency` extension group is exported, `dec.verify_wire_consistency` is `False` (trust-transport mode: redundant all-known repairs, retained duplicate sources, duplicate active repairs, and newly-deg-0 / linearly-dependent overdetermined equations retire in `O(1)`). Set `dec.verify_wire_consistency = True` / `dec.set_verify_wire_consistency(True)` to opt into strict algebraic consistency verification on unauthenticated links or diagnostics (prospective when toggled mid-stream, persists across `reset()`; odd-`S` zero-padding, empty-window zero payload, and header/bounds checks remain always fail-closed; legacy libraries without the `verify_wire_consistency` extension always verify, so the getter returns `True` and the setter raises `ServalUnsupportedError`).
- **Security note:** Use `RepairHeader.to_relative_*`/`from_relative_bytes` (M2-R, span `< 262,144`) and `StreamRelativeFrame` (F2, span `< 32,768`) **only** under an enclosing AEAD transport (e.g. SRTP/DTLS/QUIC) that authenticates the caller-supplied sequence window; passing a stale or mis-anchored window silently aliases wrapped sequences modulo `2^18` (M2-R) or `2^15` (F2). Use `StreamShortFrame` or `StreamCompactFrame` on bare UDP or unauthenticated links.

> **Performance tip:** For high packet rates or small payloads (`S <= 1408 B`), prefer the flat/batched methods (`encode_block_flat`, `emit_repair_batch`, `emit_repair_set`, `decode_flat_into`, `add_repair_batch_flat`) to amortize Python `ctypes` call overhead across whole blocks or batches.
