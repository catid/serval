# Serval `libFuzzer` Suite

This directory contains four OSS-Fuzz-ready `libFuzzer` targets covering Serval's Mode 1 Fountain codec, Mode 2 Streaming codec, wire framing parsers, and C99 ABI.

## Targets

| Target | Source | Coverage |
| --- | --- | --- |
| `fuzz_headers` | [fuzz_headers.cpp](fuzz_headers.cpp) | Mode 1 (`FountainPacketHeader` legacy 16 B, `M1-Var`, `M1-S4`/`M1-B6`/`M1-B8`) and Mode 2 (`RepairHeader` legacy 32 B, `M2-Var`, `StreamCompactFrame`, `M2-R` relative, `StreamShortFrame`, `StreamRelativeFrame`) wire parsers and canonical round-trip bijections |
| `fuzz_fountain` | [fuzz_fountain.cpp](fuzz_fountain.cpp) | Mode 1 `FountainEncoder` + `FountainDecoder` end-to-end across `K in [1, 4097]` (plus sampled `K in {16385, 32769, 65537}` 2D Cantor `q=11..16`), `S in [1, 8193]` slabs, all 3 `FountainCachePolicy` modes, `F3-Alt` `incremental_epoch_rebase`, `F2-A` `FountainRandomRepairIndex` (`Balanced`/`Fast`/`Compact`), `F1-A1`/`F1-A2` ragged dyadic & Radix-4 supernodes, `7.4a` `verify_extra_packet`, `7.5a` `FountainDecodePlan`, `BUG-01`/`BUG-07`, `#3.1` disjoint workspace sizing, survivor overlap modes, real-thread concurrent `const` emission/verify/decode, and Scalar-vs-host ISA differential parity |
| `fuzz_stream` | [fuzz_stream.cpp](fuzz_stream.cpp) | Mode 2 `StreamEncoder` + `StreamDecoder` across `W in [16, 4096]`, `S in [1, 32768]`, `GF16`/`GF32`, `verify_wire_consistency` (`false` & `true`), `4B.4` global rolling `Q_gamma` (`W >= 1024`, out-of-order `slot_q == 15`, live toggle, `EvictionTx` rollback), `4B.1` 3-route Stage 3b (adaptive `V_b`, shared-coset `F'_u(y)`, `s_4`-Tree, GF16 `V_8 x V_7`) & `4B.2` `s_4`-FWHT (`E >= 1024`), `#3.3` tiny zero-cache, `Item 3` IFFT4 leaves & `ComponentTx`/`EvictionTx` scratch-exhaustion rollback, `C2`/`C5`/`BUG-04/05/06/12/17`, `E=256/512` Hankel & wide Schur, and Scalar-vs-host ISA differential parity |
| `fuzz_c_api` | [fuzz_c_api.cpp](fuzz_c_api.cpp) | All 200 exported C99 ABI (`serval/serval_c.h`) symbols across Mode 1 (`F3-Alt` `_ex`, `F2-A` `FountainRandomRepairIndex`, `7.4a` `verify_extra_packet`, `7.5a` `FountainDecodePlan`, `NoDfs 1C+`, `#3.1` disjoint scratch, `7A-P2-02` overlap preflight), Mode 2 (`verify_wire_consistency`, `#3.3` tiny zero-cache, `W=1024`), header serdes, C ABI vs C++20 wire identity, concurrent lock-free reads, and adversarial inputs |

All targets are wired through [cmake/fuzz.cmake](../cmake/fuzz.cmake) using dedicated fuzz-instrumented static libraries (`serval_fuzz_core` and `serval_fuzz_c`) that preserve strict per-TU x86-64/ARM64 ISA isolation without altering the normal production `cheetah_rateless` or `serval_c` libraries.

## Requirements

- A POSIX/GNU-driver Clang compiler with `libFuzzer`, AddressSanitizer, and UndefinedBehaviorSanitizer runtimes installed (for example, Ubuntu `clang++-20`).
- CMake 3.22+.

GCC and MSVC builds continue to work normally when `SERVAL_BUILD_FUZZERS=OFF` (the default) and fail with a clear diagnostic if `SERVAL_BUILD_FUZZERS=ON` is requested.

## Building & Running Smoke Tests Locally

Configure with Clang and enable `SERVAL_BUILD_FUZZERS=ON`:

```bash
cmake -S . -B build-fuzz \
    -DCMAKE_CXX_COMPILER=clang++-20 \
    -DSERVAL_BUILD_FUZZERS=ON
cmake --build build-fuzz -j
```

By default, every fuzz target and its instrumented library objects compile with `-fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g -O2` and link with `-fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all`.

Run the quick smoke suite (1,000 iterations per target by default, configurable via `-DSERVAL_FUZZ_SMOKE_RUNS=N`; CTest smoke entries are registered when `BUILD_TESTING=ON` — CTest's default — and a standalone `libFuzzer` driver is detected):

```bash
# Via CTest
ctest --test-dir build-fuzz -R "_smoke$" --output-on-failure

# Or via the convenience build target
cmake --build build-fuzz --target fuzz_smoke
```

## Multi-Core Fuzzing Campaigns & Persistent Corpora

Create a corpus directory per target and run multi-core campaigns with strict sanitizer abort settings:

```bash
mkdir -p /tmp/serval-corpus/{headers,fountain,stream,c_api}

export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"

./build-fuzz/fuzz_headers  /tmp/serval-corpus/headers  -max_total_time=60 -jobs=8 -workers=8
./build-fuzz/fuzz_fountain /tmp/serval-corpus/fountain -max_total_time=60 -jobs=8 -workers=8
./build-fuzz/fuzz_stream   /tmp/serval-corpus/stream   -max_total_time=60 -jobs=8 -workers=8
./build-fuzz/fuzz_c_api    /tmp/serval-corpus/c_api    -max_total_time=60 -jobs=8 -workers=8
```

To replay an evolved corpus against a specific SIMD backend (such as `Scalar`, `Ssse3`, `Avx128`, `Avx2`, `Avx2Gfni`, `Avx512`, or `Avx512Gfni`), set `SERVAL_FUZZ_ISA` at process startup:

```bash
SERVAL_FUZZ_ISA=Avx2 ./build-fuzz/fuzz_fountain -runs=0 /tmp/serval-corpus/fountain
```

To compact a corpus down to a minimal coverage-preserving set:

```bash
mkdir -p /tmp/serval-corpus/fountain-min
./build-fuzz/fuzz_fountain -merge=1 /tmp/serval-corpus/fountain-min /tmp/serval-corpus/fountain
```

## OSS-Fuzz Integration (`$LIB_FUZZING_ENGINE`)

[cmake/fuzz.cmake](../cmake/fuzz.cmake) automatically honors `$LIB_FUZZING_ENGINE` (and the optional CMake cache overrides `SERVAL_FUZZ_LINK_FLAGS` and `SERVAL_FUZZ_COMPILE_FLAGS`). When `$LIB_FUZZING_ENGINE` is set and `$CXXFLAGS` already carries OSS-Fuzz sanitizer or coverage flags (ASan, UBSan, MSan, or Clang source coverage), no conflicting sanitizer flags are injected:

```bash
cmake -S . -B "$WORK/build-fuzz" \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CXX_FLAGS="$CXXFLAGS" \
    -DCHEETAH_RATELESS_BUILD_TESTS=OFF \
    -DCHEETAH_RATELESS_BUILD_BENCHMARKS=OFF \
    -DCHEETAH_RATELESS_BUILD_EXAMPLES=OFF \
    -DSERVAL_BUILD_FUZZERS=ON
cmake --build "$WORK/build-fuzz" --target fuzz_headers fuzz_fountain fuzz_stream fuzz_c_api -j
cp "$WORK/build-fuzz"/fuzz_{headers,fountain,stream,c_api} "$OUT/"
```

You can also override engine flags explicitly on a local build, for example to run UBSan-only fuzzing:

```bash
cmake -S . -B build-fuzz-ubsan \
    -DCMAKE_CXX_COMPILER=clang++-20 \
    -DSERVAL_BUILD_FUZZERS=ON \
    -DSERVAL_FUZZ_LINK_FLAGS="-fsanitize=fuzzer,undefined -fno-sanitize-recover=all"
```

## Reproducing & Minimizing Crashes

If a campaign writes a reproducer artifact (such as `crash-<sha1>`, `leak-<sha1>`, or `oom-<sha1>`):

```bash
# Replay a single crashing input
./build-fuzz/fuzz_fountain ./crash-<sha1>

# Shrink the reproducer to a minimal crashing input
./build-fuzz/fuzz_fountain -minimize_crash=1 -max_total_time=30 ./crash-<sha1>

# Inspect the minimized bytes in hex
xxd ./minimized-from-<sha1>
```
