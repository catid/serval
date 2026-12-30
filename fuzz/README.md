# What do the streaming tests cover?

A normal recovery example chooses one window, one packet size and a known set of losses. These three test programs vary those inputs and the order of API calls. They share the library's [public interface](../include/serval/serval.h).

| Target | What it exercises | Related reference |
| --- | --- | --- |
| [`fuzz_stream`](fuzz_stream.cpp) | Stateful source and repair calls, batches, callbacks, draining, flush and reset across General, Tiny and Priority | [Receive loop](../docs/USAGE.md#when-should-i-retry) |
| [`fuzz_headers`](fuzz_headers.cpp) | Single and batched repair input with General, Tiny and both Priority field widths, including fixed and variable lengths | [Repair headers](../code_math.md) |
| [`fuzz_c_api`](fuzz_c_api.cpp) | Stream planning, decoder limits, caller workspaces, C++ object lifetimes, callbacks and repair batches | [Batch example](../docs/USAGE.md#how-do-i-repair-a-final-burst) |

## Which checks are in my build?

The ordinary [CTest suite](../tests/) includes [differential checks](../tests/test_fuzz_differential.cpp), [C99 ABI tests](../tests/test_abi_c99.c) and [workspace alignment and overlap checks](../tests/test_adversarial_api.cpp). These have explicit expected results and run without libFuzzer.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSERVAL_BUILD_TESTS=ON -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

<details>
<summary>Why are the three smoke tests missing from CTest?</summary>

The [optional CMake targets](../cmake/fuzz.cmake) require `SERVAL_BUILD_FUZZERS=ON` and Clang or AppleClang with libFuzzer support. CMake builds a separate `serval_fuzz_lib` with AddressSanitizer and UndefinedBehaviorSanitizer. The ordinary library has its own build flags.

Both `SERVAL_BUILD_TESTS` and `BUILD_TESTING` must be enabled to register `fuzz_stream_smoke`, `fuzz_headers_smoke` and `fuzz_c_api_smoke`. `SERVAL_FUZZ_SMOKE_RUNS` defaults to 64 per target. Use `ctest --test-dir build -N` to list the tests in your build.

A smoke test checks that the harness runs. Use the [codec examples](../codec_details.md) and the deterministic tests to check particular bytes and status codes.

</details>
