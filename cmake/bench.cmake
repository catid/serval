# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Modular CMake fragment for Verification Suites & Benchmarks (owned by verifier).

# === Verification Suites ===
if(_cr_has_fountain_impl AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_algebraic_theorems.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_encoder.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_decoder.cpp")
    cheetah_rateless_add_test(test_algebraic_theorems tests/test_algebraic_theorems.cpp)
    if(TARGET test_algebraic_theorems AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/stream/stream_encoder.cpp" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/stream/stream_decoder.cpp")
        target_compile_definitions(test_algebraic_theorems PRIVATE CHEETAH_RATELESS_VERIFY_MODE2=1)
    endif()
endif()

if(_cr_has_fountain_impl AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fuzz_differential.cpp" AND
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
if(_cr_has_fountain_impl AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/bench_rateless.cpp")
    cheetah_rateless_add_bench(bench_rateless bench/bench_rateless.cpp)
endif()

if(CHEETAH_RATELESS_BUILD_BENCHMARKS AND
   TARGET serval_c AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/bench_serval_v2.cpp")
    add_executable(bench_serval_v2 bench/bench_serval_v2.cpp)
    set_target_properties(bench_serval_v2 PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_compile_definitions(bench_serval_v2 PRIVATE
        SERVAL_ENABLE_V2_FOUNTAIN=$<BOOL:${_serval_v2_fountain_enabled}>
        SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
    )
    target_compile_options(bench_serval_v2 PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
    )
    target_link_libraries(bench_serval_v2 PRIVATE serval::serval_c)
endif()
