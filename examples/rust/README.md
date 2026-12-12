# Serval Rust Bindings (`examples/rust/`)

Safe, idiomatic, **zero-dependency** Rust bindings (pure `std`, MSRV `1.75.0`, zero crates.io network access required) wrapping the Serval C99/C11 FFI (`include/serval/serval_c.h`).

## Safety & Concurrency Guarantees

- **100% C ABI v1 Coverage (`200/200` exports):** Wraps all Mode 1 & Mode 2 stateful codecs, reusable shared [`ThreadPool`](src/lib.rs) (`with_pool` constructors), opt-in `FountainCachePolicy` (`Full` / `NoDfs` / `Minimal`), opt-in incremental Tier-3 epoch rebasing (`FountainConfig::incremental_epoch_rebase` / `with_incremental_epoch_rebase`), lock-free concurrent `const` repair emission (`SharedFountainEncoder`), borrowed-lifetime random-access repair indices (`FountainRandomRepairIndex<'a>` with `RandomRepairIndexMode::{Balanced, Fast, Compact}`), non-mutating `(K+1)`-th packet algebraic verification (`FountainDecoder::verify_extra_packet`), immutable packet-size-independent multi-stripe decode plans (`FountainDecodePlan`), stateless borrowed zero-copy Mode 1 decoding (`FountainDecoder::decode_block_stateless*`), opt-in `StreamDecoder::set_verify_wire_consistency` (default `false` = trust transport, skipping redundant algebraic re-verification of all-known repairs, retained duplicate sources, duplicate active repairs, and overdetermined equations; set `true` for strict algebraic verification on unauthenticated links/diagnostics — odd-`S` zero-padding, empty-window zero payload, and header/bounds checks remain always fail-closed), Mode 1 compact & session headers (`M1-Var`, `M1-S4`, `M1-B6`, `M1-B8`), and Mode 2 compact (`M2-Var`), short (`F1`), and transport-authenticated relative (`M2-R` `< 262,144` span / `F2` `< 32,768` span) wire framing (`StreamCompactFrame`, `StreamShortFrame`, `StreamRelativeFrame` — stale or unauthenticated relative anchors can silently alias wrapped sequence numbers, so use `M2-Var` / `F1` on bare UDP or data diodes).
- **Zero `unsafe` codec API:** All raw FFI declarations live in private `mod sys`. Safe wrappers project `AsRef<[u8]>` strictly once per input slice, validate row counts, output slice capacities, strided output bounds, and allocation layouts (`try_reserve_exact`) in Rust before FFI, and delegate wire-ID / packet-length admission (`add_packet`), alignment-aware external scratch validation, and flat input-extent bounds (`decode_block_flat_into`, `decode_stripe_flat_into`) to the native C layer.
- **`NonNull` + `Drop` ownership & compile-time borrow safety:** `FountainEncoder`, `SharedFountainEncoder`, `FountainRandomRepairIndex<'a>`, `FountainDecoder`, `FountainDecodePlan`, `StreamEncoder`, `StreamDecoder`, and `ThreadPool` own their opaque C handles (with intrusive atomic reference counting for shared `ThreadPool` attachment) and release them deterministically on `Drop`. `FountainRandomRepairIndex<'a>` carries `PhantomData<&'a RawFountainEncoder>`, so the Rust borrow checker statically prevents mutating, resetting, or dropping the parent encoder while any index borrowing it is alive (verified by `compile_fail` doc-tests).
- **`Send` / `Sync` / `!Sync` precision:** Mutable stateful codec handles (`FountainEncoder`, `FountainDecoder`, `StreamEncoder`, `StreamDecoder`) are `Send` and intentionally **`!Sync`** (statically refusing concurrent `&T` sharing). Truly thread-safe handles — `ThreadPool`, finalized `SharedFountainEncoder` (constructed via `FountainEncoder::into_shared` and reclaimable via `SharedFountainEncoder::into_encoder`), borrowed `FountainRandomRepairIndex<'a>`, and immutable `FountainDecodePlan` — implement **`Send + Sync`** (all traits verified at compile time in `tests/adversarial.rs`).
- **Zero cross-FFI Rust callbacks:** `StreamDecoder` exposes the native bounded recovery FIFO (`pop_recovered`, `pop_recovered_into`, `pop_recovered_seq`, `drain_recovered`) rather than registering Rust closures across `extern "C"`, eliminating panic-unwinding and re-entrancy UB.
- **Runtime ABI gate:** A `OnceLock` bootstrap check verifies `serval_abi_version() == 1` before every ABI-dependent free function, framing helper, sizing helper, and handle constructor (`RUSTFLAGS="--cfg serval_abi_mismatch_test" cargo test --test abi_mismatch` injects a mismatching bootstrap version into the production gate in an isolated process and asserts every directly reachable entrypoint is blocked, including `ThreadPool::new`, which also guards reachability of the 4 `check_abi()`-gated `with_pool` constructors; it is a test-only rustc cfg, never a Cargo feature, so `--all-features` is unaffected).
- **Strict `T_enc != T_dec` independence:** Each encoder and decoder carries its own local `num_threads` setting (or attaches to a shared `ThreadPool`); wire packets are bit-identical regardless of thread count.
- **Allocation discipline:**
  - **Mutable scatter APIs:** all `*_into` / batch calls take `&mut self`. Above the 64-entry on-stack fast path they reuse per-handle pointer, length, and header scratch tables (with panic-safe RAII cleanup guards), so after warm-up they make zero Rust heap allocations (verified in `tests/oom.rs`).
  - **Const emit, index emit, verify, plan decode & framing:** `emit_repair_const_into`, `emit_repair_{batch,set}_flat_const_into`, `FountainRandomRepairIndex::{new, from_shared, emit_repair_into}`, `FountainDecoder::verify_extra_packet`, `FountainDecodePlan::decode_stripe_flat_into`, `decode_block_stateless_flat_into`, and all Mode 1/2 framing helpers make **zero Rust heap allocations** at every size (and `FountainDecodePlan::new` makes zero Rust heap allocations for uniform-tier plans or `<= 1,024` mixed input packets; verified via `#[global_allocator]` in `tests/oom.rs`); per the native `serval_c.h` contract, passing a caller-supplied external `scratch` slice sized via the corresponding `*_scratch_bytes` helper also avoids native C workspace heap allocations (native C allocations use `malloc` outside Rust's `GlobalAlloc`).
  - **Owned results** (`emit_repair*`, `FountainRandomRepairIndex::emit_repair`, `decode`, `decode_flat`, `decode_block`, `decode_block_stateless`, `FountainDecodePlan::decode_stripe`, `pop_recovered`): these allocate uninitialized capacity before the native call, which writes into it directly. There is no zero fill and no second copy, and `set_len` runs only after a successful status, with the written length checked against capacity. Uninitialized bytes are never exposed, and no `&mut [u8]` is ever formed over uninitialized memory.
- **Explicitly `unsafe` test hooks:** Process-global ISA override hooks (`set_forced_isa`, `clear_forced_isa`) are marked `pub unsafe fn` and require process-wide quiescence.

## Prerequisites

Build `libserval` once from the repository root (the core CMake build has zero Rust dependencies). If an older `build-verify/` directory coexists in the checkout, pass `SERVAL_LIB_DIR=../../build` so `build.rs` selects your fresh build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target serval_shared serval_c
```

## Library Discovery & Build Options

`build.rs` is a **thin, filename-based locator** (coordinator ruling `#611`). All discovery and link planning lives in [`build_support.rs`](build_support.rs), which is pure logic covered by synthetic regression fixtures in [`tests/build_support.rs`](tests/build_support.rs). It looks for CMake's artifact **file names** in a single directory, in this precedence order:

1. `SERVAL_LIB_DIR`: an explicit override. Only this one directory is checked, and the path is used verbatim (relative paths resolve against `CARGO_MANIFEST_DIR`, i.e. `examples/rust/`). Blank, non-UTF-8, or incomplete values fail loudly and never fall back.
2. Target-qualified checkout directories: `../../build-verify-<TARGET>`, then `../../build-<TARGET>`.
3. **Native builds only:** `../../build-verify`, then `../../build`. A cross build (`TARGET != HOST`) never considers these unqualified host directories.

Checkout discovery (options 2 and 3) applies only when `../../include/serval/serval_c.h` exists. Each base also checks the `Release`, `RelWithDebInfo`, `MinSizeRel`, and `Debug` subdirectories. In each directory, the shared link library (`libserval.so` / `libserval.dylib` / `serval.lib` / `libserval.dll.a`) wins; otherwise the complete static pair is used.

**Non-goals (explicit).** `build.rs` performs **no binary parsing**: no object-format, architecture, ABI, `ar`-integrity, SONAME, install-name, or DLL checks. It also does not fall back to static archives when a shared library's runtime is missing. The native linker and the OS loader are the authority on binaries, and a bad artifact fails loudly with the toolchain's own error at link or load time. `SERVAL_LINK_ONLY` is still accepted (as a validated boolean) for compatibility with existing CTest wiring, but has no effect.

| Environment Variable | Purpose |
|---|---|
| `SERVAL_LIB_DIR` | Explicit directory containing the Serval artifacts (used verbatim; relative paths are crate-relative). |
| `SERVAL_STATIC` | `1`/`true`/`yes`/`on` forces static linkage (wrapper archive, core archive, then runtime deps). `0`/`false`/`no`/`off`/empty selects dynamic-first with static fallback. Invalid values panic. |
| `SERVAL_LINK_ONLY` | Accepted for compatibility (validated boolean); no effect. |
| `SERVAL_CXX_STDLIB` | Static mode only. Literal C++ runtime library name (e.g. `c++`). It replaces the metadata's primary C++ runtime once, in place: `stdc++`/`c++`; Android `c++_shared`/`c++_static`; MSVC `msvcprt[d]`/`libcpmt[d]`; including path-valued entries. |
| `SERVAL_EXTRA_LIBS` | Static mode only. Extra literal library names, comma- or whitespace-separated (e.g. `atomic`). |
| `SERVAL_SHARED_LIB_NAME` / `SERVAL_STATIC_LIB_NAME` / `SERVAL_CORE_LIB_NAME` | Artifact base names (CMake `$<TARGET_LINKER_FILE_BASE_NAME:...>`, e.g. a `Debug` postfix). Defaults: `serval` / `serval` (Windows: `serval_static`) / `cheetah_rateless`. CTest sets all three. An invalid static name only matters when static archives are considered. |
| `SERVAL_STATIC_DEPS_FILE` | Static mode only. Explicit static dependency sidecar. CTest points it at the config-specific generated sidecar. |

Library names must be literal ASCII: `[A-Za-z0-9_][A-Za-z0-9_.+-]*`, with no surrounding whitespace, rustc `kind=` / `:modifier` syntax, or paths. On MSVC a trailing `.lib` (any case) is stripped.

**Static runtime dependencies** come from the first source that applies:

1. `SERVAL_STATIC_DEPS_FILE`
2. CMake's link-ordered `<static-base>_static_deps.txt` (or `serval_c_static_deps.txt`) beside the archives. Its first two entries must name the selected wrapper and core archives.
3. A target-aware fallback:
   - Linux: `stdc++ pthread m`
   - BSDs: `c++ pthread m`
   - Apple: `c++`
   - MinGW: `stdc++ m`
   - MSVC: nothing

   Other targets, such as Android, require the sidecar or `SERVAL_CXX_STDLIB`.

The sidecar is consumed in order and is **producer-compatible**. It accepts:

- `-l<name>` and bare names
- `-L<dir>` and `-F<dir>` (relative paths resolve against the sidecar)
- `-framework <name>`, either as one entry or as two
- `-pthread`, which is dropped on Apple, MSVC, and Android
- exact library files: `.a`, `.so[.N]`, `.dylib`, `.tbd` (including Apple versioned names like `libc++.1.tbd`), `.dll.a`, and `.lib` on MSVC/MinGW

Repetitions are preserved, including wrapper/core rescans. Any other linker flag fails loudly. Every entry reaches downstream crates that consume this rlib through *transitive* Cargo directives:

- **GNU ld / ELF lld** (ELF Unix, BSD, Android) **and GNU-ld MinGW** (single-pass archive resolution): the whole dependency tail goes into **one generated GNU linker script**, `INPUT(...)`, which also includes `SERVAL_EXTRA_LIBS`. The script is named `libservaldeps_<content-hash>.a` and linked with an *unspecified* kind, so rustc keeps its own static or dynamic lookup mode (static for `+crt-static` / static-PIE). It preserves exact order, repetitions (cyclic archive rescans), and the *original* exact file paths, with no staging or renaming. Wrapper/core rescans are emitted as the exact selected archives, so they never bind a sibling `libserval.so`. A downstream crate linking cyclic archives `-lA /path/libB.a -lA` through it is verified.
- **Apple ld64, MSVC link.exe, LLVM MinGW (`*-gnullvm`), `wasm-ld`, and other non-ELF targets** (LLD-style or order-independent archive resolution): ordered `rustc-link-search` / `rustc-link-lib` / `framework=` directives. Repeated library names keep their **first** occurrence; Rust would otherwise move a repeat to its last position. Wrapper/core rescans are dropped. Exact files are copied under unique `servaldep<N>_<hash>` names. On Windows the copy is made writable so it can be replaced later.
- Generated or staged files live in `OUT_DIR/serval-native-deps`. This directory is cleaned on every run and **searched first**, so nothing can shadow it.

**Out of scope (documented non-goals, ruling `#674`):** non-default linkers (e.g. LLD/COFF forced onto `*-windows-gnu`; use `*-gnullvm` instead), and thin archives or Wasm `.imports` side files listed as exact files on staged (non-GNU-script) targets. Staged targets support regular archives only.

**Incremental rebuilds.** Cargo re-runs `build.rs` when any of these change:

- the environment variables above
- `include/serval/serval_c.h`
- the selected artifact files, plus their symlink targets
- the dependency sidecar and the exact files it lists

Directories and missing paths are never watched. **After adding or removing artifacts**, run `touch build.rs` (or `cargo clean -p serval`).

> **Runtime Path & Windows `PATH` Note:**
> - **Unix/macOS dynamic builds:** `build.rs` passes the rpath as separate `-Xlinker -rpath -Xlinker <lib_dir>` operands, so commas are safe. This assumes a cc-style linker driver, which is rustc's default. The rpath applies to this crate's tests and examples.
>   - An ELF rpath is a `:`-separated list, and the loader expands `$ORIGIN`-style tokens. Paths containing `:` or `$` therefore cannot be encoded: the rpath is omitted with a warning. Point `SERVAL_LIB_DIR` at a symlink/alias path without those characters (it is used verbatim, never canonicalized), or install `libserval` into a system library directory.
>   - Cargo does not propagate `rustc-link-arg` to downstream binary crates. Downstream consumers should configure their own rpath or install `libserval` (macOS sets `INSTALL_NAME_DIR "@rpath"`).
> - **Directive encoding:** Cargo trims trailing whitespace from directive values, so a library directory whose name ends in whitespace is emitted as `<dir>/.`. Paths containing control characters are rejected.
> - **Windows installs:** CMake places the import library (`serval.lib` / `libserval.dll.a`) in `lib/` and `serval.dll` in `bin/`. Add the `bin/` directory to `PATH` before running `cargo test` or `cargo run` directly.
> - **Environment fingerprints:** On Cargo 1.75, switching an environment variable between unset and a non-UTF-8 value may not re-run `build.rs` by itself. Run `touch build.rs` after such a change.

## Running Tests & Examples

From `examples/rust/`:

```bash
# Formatting, debug, release, static, and rustdoc gates (zero warnings)
cargo fmt --check
RUSTFLAGS="-D warnings" cargo test          # unit + adversarial + cross-ISA + OOM + build_support
RUSTFLAGS="-D warnings" cargo test --release
SERVAL_STATIC=1 RUSTFLAGS="-D warnings" cargo test --release
# Isolated production ABI-gate fault injection (test-only rustc cfg, never a Cargo feature):
RUSTFLAGS="-D warnings --cfg serval_abi_mismatch_test" cargo test --test abi_mismatch
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# Run the 3 end-to-end example apps
cargo run --release --example fountain_demo
cargo run --release --example stream_demo
cargo run --release --example file_transfer_demo
# Optionally pass a regular file path to file_transfer_demo (stable-length input required:
# non-regular files exit 2; a file that shrinks or grows mid-transfer exits 1):
cargo run --release --example file_transfer_demo -- ../../README.md
```

## Optional CTest Integration

The core CMake build never requires Rust. To run Rust tests via CTest alongside C/C++ tests:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSERVAL_BUILD_RUST_EXAMPLES=ON
cmake --build build
ctest --test-dir build -R test_rust_bindings --output-on-failure
```

## License

BSD-3-Clause. See [License.md](License.md), a copy of the repository license included so that the standalone Cargo package carries it.
