# Serval `libFuzzer` Suite

This directory contains four OSS-Fuzz-ready `libFuzzer` targets covering Serval's v1 Causal Streaming codec, Serval v2 Streaming codecs (`M2-DEC`, `R4`/`R6`, `T32`/`T64`), wire framing parsers, and pure-streaming C99 ABI.

## Targets

| Target | Source | Coverage |
| --- | --- | --- |
| `fuzz_headers` | [fuzz_headers.cpp](fuzz_headers.cpp) | v1 streaming (`RepairHeader` legacy 32 B, `M2-Var`, `StreamCompactFrame`, `M2-R` relative, `StreamShortFrame`, `StreamRelativeFrame`) wire parsers and canonical round-trip bijections |
| `fuzz_stream` | [fuzz_stream.cpp](fuzz_stream.cpp) | v1 `StreamEncoder` + `StreamDecoder` across `W in [16, 4096]`, `S in [1, 32768]`, `GF16`/`GF32`, `verify_wire_consistency` (`false` & `true`), global rolling `Q_gamma` (`W >= 1024`, out-of-order, live toggle, `EvictionTx` rollback), Stage 3b fast Cauchy burst & `s_4`-FWHT, tiny zero-cache, IFFT4 leaves, scratch-exhaustion rollback, Hankel/Schur bursts, and Scalar-vs-host ISA differential parity |
| `fuzz_v2_stream` | [fuzz_v2_stream.cpp](fuzz_v2_stream.cpp) | Serval v2 streaming profiles (`M2-DEC`, `R4`/`R6`, `T32`, and experimental `T64`) across arbitrary packet sizes, burst/random loss, reorder jitter, rollover bursts, and cross-ISA parity |
| `fuzz_c_api` | [fuzz_c_api.cpp](fuzz_c_api.cpp) | Streaming C99 ABI (`serval/serval_c.h`) across v1 streaming (`verify_wire_consistency`, tiny zero-cache, `W=1024`), shared `serval_thread_pool_t`, header serdes, C ABI vs C++20 wire identity, and adversarial inputs |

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

Run the quick smoke suite (1,000 iterations per target by default, configurable via `-DSERVAL_FUZZ_SMOKE_RUNS=N`):

```bash
# Via CTest
ctest --test-dir build-fuzz -R "_smoke$" --output-on-failure

# Or via the convenience build target
cmake --build build-fuzz --target fuzz_smoke
```

## Multi-Core Fuzzing Campaigns & Persistent Corpora

```bash
mkdir -p /tmp/serval-corpus/{headers,stream,v2_stream,c_api}

export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"

./build-fuzz/fuzz_headers   /tmp/serval-corpus/headers   -max_total_time=60 -jobs=8 -workers=8
./build-fuzz/fuzz_stream    /tmp/serval-corpus/stream    -max_total_time=60 -jobs=8 -workers=8
./build-fuzz/fuzz_v2_stream /tmp/serval-corpus/v2_stream -max_total_time=60 -jobs=8 -workers=8
./build-fuzz/fuzz_c_api     /tmp/serval-corpus/c_api     -max_total_time=60 -jobs=8 -workers=8
```

To replay an evolved corpus against a specific SIMD backend (`Scalar`, `Ssse3`, `Avx128`, `Avx2`, `Avx2Gfni`, `Avx512`, or `Avx512Gfni`), set `SERVAL_FUZZ_ISA` at process startup:

```bash
SERVAL_FUZZ_ISA=Avx2 ./build-fuzz/fuzz_stream -runs=0 /tmp/serval-corpus/stream
```

## OSS-Fuzz Integration (`$LIB_FUZZING_ENGINE`)

[cmake/fuzz.cmake](../cmake/fuzz.cmake) automatically honors `$LIB_FUZZING_ENGINE` (and optional `SERVAL_FUZZ_LINK_FLAGS` / `SERVAL_FUZZ_COMPILE_FLAGS`):

```bash
cmake -S . -B "$WORK/build-fuzz" \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CXX_FLAGS="$CXXFLAGS" \
    -DCHEETAH_RATELESS_BUILD_TESTS=OFF \
    -DCHEETAH_RATELESS_BUILD_BENCHMARKS=OFF \
    -DCHEETAH_RATELESS_BUILD_EXAMPLES=OFF \
    -DSERVAL_BUILD_FUZZERS=ON
cmake --build "$WORK/build-fuzz" --target fuzz_headers fuzz_stream fuzz_v2_stream fuzz_c_api -j
cp "$WORK/build-fuzz"/fuzz_{headers,stream,v2_stream,c_api} "$OUT/"
```
