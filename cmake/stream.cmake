# Modular CMake fragment for Mode 2 Causal Sliding-Window Streaming (owned by mode2-encoder)

cheetah_rateless_add_sources(ISA BASELINE
    src/internal/stream/stream_encoder.cpp
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/stream/stream_decoder.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/stream/stream_decoder.cpp
    )

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stream.cpp")
        cheetah_rateless_add_test(test_stream
            tests/test_stream.cpp
            src/internal/stream/stream_decoder.cpp
        )
        if(TARGET test_stream)
            target_compile_definitions(test_stream PRIVATE CHEETAH_STREAM_DECODER_TEST_DIAG=1)
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stream_algo_upgrades.cpp")
        cheetah_rateless_add_test(test_stream_algo_upgrades
            tests/test_stream_algo_upgrades.cpp
        )
    endif()
endif()

# Serval v2 common primitives & Mode-2 streaming modules (baseline ISA pure)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_common/v2_primitives.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_common/v2_primitives.cpp
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/m2_dec.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_stream/m2_dec.cpp
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/r4_stream.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_stream/r4_stream.cpp
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/t32_stream.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_stream/t32_stream.cpp
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/t64_stream.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_stream/t64_stream.cpp
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/uep_stream.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_stream/uep_stream.cpp
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_scalar.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_stream/v2_stream_scalar.cpp
    )
endif()

if(CHEETAH_RATELESS_ARCH_X86_64)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_ssse3.cpp")
        cheetah_rateless_add_sources(ISA SSSE3
            src/internal/v2_stream/v2_stream_ssse3.cpp
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_avx2.cpp")
        cheetah_rateless_add_sources(ISA AVX2
            src/internal/v2_stream/v2_stream_avx2.cpp
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp")
        cheetah_rateless_add_sources(ISA AVX2_GFNI
            src/internal/v2_stream/v2_stream_tiny_avx2_gfni.cpp
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_uep_avx2_gfni.cpp")
        cheetah_rateless_add_sources(ISA AVX2_GFNI
            src/internal/v2_stream/v2_stream_uep_avx2_gfni.cpp
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_avx512.cpp")
        cheetah_rateless_add_sources(ISA AVX512
            src/internal/v2_stream/v2_stream_avx512.cpp
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp")
        cheetah_rateless_add_sources(ISA AVX512_GFNI
            src/internal/v2_stream/v2_stream_tiny_avx512_gfni.cpp
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_uep_avx512_gfni.cpp")
        cheetah_rateless_add_sources(ISA AVX512_GFNI
            src/internal/v2_stream/v2_stream_uep_avx512_gfni.cpp
        )
    endif()
endif()

if(CHEETAH_RATELESS_ARCH_ARM64)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_neon.cpp")
        cheetah_rateless_add_sources(ISA NEON
            src/internal/v2_stream/v2_stream_neon.cpp
        )
    endif()
    if(_cr_enable_arm64_sha3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_neon_sha3.cpp")
        cheetah_rateless_add_sources(ISA NEON_SHA3
            src/internal/v2_stream/v2_stream_neon_sha3.cpp
        )
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_dispatch.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_stream/v2_stream_dispatch.cpp
    )
    target_compile_definitions(cheetah_rateless PRIVATE
        SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
    )
endif()

if(CHEETAH_RATELESS_BUILD_TESTS AND BUILD_TESTING AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_serval_v2_stream.cpp")
    add_executable(test_serval_v2_stream tests/test_serval_v2_stream.cpp)
    set_target_properties(test_serval_v2_stream PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(test_serval_v2_stream PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_compile_definitions(test_serval_v2_stream PRIVATE
        SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
    )
    if(CHEETAH_RATELESS_ARCH_X86_64)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_ssse3.cpp")
            target_compile_definitions(test_serval_v2_stream PRIVATE CHEETAH_RATELESS_HAS_SSSE3_KERNELS=1)
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx2.cpp")
            target_compile_definitions(test_serval_v2_stream PRIVATE CHEETAH_RATELESS_HAS_AVX2_KERNELS=1)
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx2_gfni.cpp")
            target_compile_definitions(test_serval_v2_stream PRIVATE CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS=1)
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx512.cpp")
            target_compile_definitions(test_serval_v2_stream PRIVATE CHEETAH_RATELESS_HAS_AVX512_KERNELS=1)
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx512_gfni.cpp")
            target_compile_definitions(test_serval_v2_stream PRIVATE CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS=1)
        endif()
    endif()
    if(CHEETAH_RATELESS_ARCH_ARM64)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_neon.cpp")
            target_compile_definitions(test_serval_v2_stream PRIVATE CHEETAH_RATELESS_HAS_NEON_KERNELS=1)
        endif()
        if(_cr_enable_arm64_sha3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_stream/v2_stream_neon_sha3.cpp")
            target_compile_definitions(test_serval_v2_stream PRIVATE CHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS=1)
        endif()
    endif()
    target_compile_options(test_serval_v2_stream PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
    )
    target_link_libraries(test_serval_v2_stream PRIVATE serval_c cheetah_rateless Threads::Threads)
    add_test(NAME test_serval_v2_stream COMMAND test_serval_v2_stream)
endif()

if(CHEETAH_RATELESS_BUILD_TESTS AND BUILD_TESTING AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_serval_r4_fixed_window_fixtures.cpp")
    add_executable(test_serval_r4_fixed_window_fixtures tests/test_serval_r4_fixed_window_fixtures.cpp)
    set_target_properties(test_serval_r4_fixed_window_fixtures PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(test_serval_r4_fixed_window_fixtures PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_compile_definitions(test_serval_r4_fixed_window_fixtures PRIVATE
        SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
    )
    target_compile_options(test_serval_r4_fixed_window_fixtures PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
    )
    target_link_libraries(test_serval_r4_fixed_window_fixtures PRIVATE serval_c cheetah_rateless Threads::Threads)
    add_test(NAME test_serval_r4_fixed_window_fixtures COMMAND test_serval_r4_fixed_window_fixtures)
endif()
