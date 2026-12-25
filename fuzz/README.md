# Serval Streaming Fuzz Targets

Build and smoke-test all three Clang `libFuzzer + ASan + UBSan` harnesses (`cmake/fuzz.cmake`):

```bash
cmake -S . -B build-fuzz -DCMAKE_C_COMPILER=clang-20 -DCMAKE_CXX_COMPILER=clang++-20 \
  -DSERVAL_BUILD_FUZZERS=ON -DSERVAL_FUZZ_SMOKE_RUNS=256
cmake --build build-fuzz --parallel
ctest --test-dir build-fuzz -R "^fuzz_.*_smoke$" --output-on-failure
```

Targets:
- `fuzz_stream`: Stateful streaming encoder/decoder fuzzer across General sliding-window, Tiny (`<= 64 B`), and 3-tier Priority streaming.
- `fuzz_headers`: Malformed wire repair frame, length-prefix padding, and `20`-byte `CRC-16/CCITT` priority header parser fuzzer.
- `fuzz_c_api`: `serval_stream_params_t` / `serval_decoder_limits_t` (`serval::StreamParams` / `serval::DecoderLimits`) parameter fuzzing, `serval_plan` (`max_repair_bytes`) sizing, RAII encoder/decoder construction, and `emit_repair_batch` / `add_repair_batch` round-trip fuzzer (workspace alignment and pointer-aliasing/overlap error contracts are verified deterministically in `tests/test_abi_c99.c` and `tests/test_adversarial_api.cpp`).
