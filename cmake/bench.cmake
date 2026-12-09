# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Modular CMake fragment for Verification Suites & Benchmarks (owned by verifier).

# === Verification Suites ===
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_algebraic_theorems.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_encoder.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_decoder.cpp")
    cheetah_rateless_add_test(test_algebraic_theorems tests/test_algebraic_theorems.cpp)
    if(TARGET test_algebraic_theorems AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/stream/stream_encoder.cpp" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/stream/stream_decoder.cpp")
        target_compile_definitions(test_algebraic_theorems PRIVATE CHEETAH_RATELESS_VERIFY_MODE2=1)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fuzz_differential.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_encoder.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_decoder.cpp")
    cheetah_rateless_add_test(test_fuzz_differential tests/test_fuzz_differential.cpp)
    if(TARGET test_fuzz_differential AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/stream/stream_encoder.cpp" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/stream/stream_decoder.cpp")
        target_compile_definitions(test_fuzz_differential PRIVATE CHEETAH_RATELESS_VERIFY_MODE2=1)
    endif()
endif()

# === Benchmarks ===
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/bench_rateless.cpp")
    cheetah_rateless_add_bench(bench_rateless bench/bench_rateless.cpp)
endif()
