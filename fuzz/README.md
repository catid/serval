# Serval `libFuzzer` Suite

This directory contains four OSS-Fuzz-ready `libFuzzer` targets covering Serval's Mode 1 Fountain codec, Mode 2 Streaming codec, wire framing parsers, and C99 ABI.

## Targets

| Target | Source | Coverage |
| --- | --- | --- |
| `fuzz_headers` | [fuzz_headers.cpp](fuzz_headers.cpp) | Mode 1 (`FountainPacketHeader` legacy 16 B, `M1-Var`, `M1-S4`/`M1-B6`/`M1-B8`) and Mode 2 (`RepairHeader` legacy 32 B, `M2-Var`, `StreamCompactFrame`, `M2-R` relative) wire parsers and canonical round-trip bijections |
| `fuzz_fountain` | [fuzz_fountain.cpp](fuzz_fountain.cpp) | Mode 1 `FountainEncoder` + `FountainDecoder` end-to-end across `K in [1, 512]`, `S in [1, 1024]`, all 3 `FountainCachePolicy` modes (`Full`, `NoDfs`, `Minimal`), streaming vs bulk encode, all repair emit APIs up to `UINT32_MAX`, `M1-Var` framing, loss/late-join/straddling decode, cross-policy bit equality, and adversarial inputs |
| `fuzz_stream` | [fuzz_stream.cpp](fuzz_stream.cpp) | Mode 2 `StreamEncoder` + `StreamDecoder` across `W in [16, 512]`, `S in [1, 512]`, `GF16`/`GF32`, `seq_base` up to `kStreamMaxSequence`, drops/reordering/duplicates, `M2-Var` and `M2-R` framing, re-entrancy guards, and corrupted repair headers/payloads |
| `fuzz_c_api` | [fuzz_c_api.cpp](fuzz_c_api.cpp) | C99 ABI (`serval/serval_c.h`) across Mode 1, Mode 2, header serdes, pure helpers, C ABI vs C++20 wire identity, and adversarial null/short/overlap/invalid-enum inputs |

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
