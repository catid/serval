# Modular CMake fragment for SIMD & Scalar compute kernels (owned by simd-kernels)

cheetah_rateless_add_sources(ISA BASELINE
    src/internal/kernels/kernels_dispatch.cpp
    src/internal/kernels/kernels_scalar.cpp
)

if(CHEETAH_RATELESS_ARCH_X86_64)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_ssse3.cpp")
        cheetah_rateless_add_sources(ISA SSSE3
            src/internal/kernels/kernels_ssse3.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_SSSE3_KERNELS=1)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx128.cpp")
        cheetah_rateless_add_sources(ISA AVX128
            src/internal/kernels/kernels_avx128.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_AVX128_KERNELS=1)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx2.cpp")
        cheetah_rateless_add_sources(ISA AVX2
            src/internal/kernels/kernels_avx2.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_AVX2_KERNELS=1)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx2_gfni.cpp")
        cheetah_rateless_add_sources(ISA AVX2_GFNI
            src/internal/kernels/kernels_avx2_gfni.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS=1)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx512.cpp")
        cheetah_rateless_add_sources(ISA AVX512
            src/internal/kernels/kernels_avx512.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_AVX512_KERNELS=1)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_avx512_gfni.cpp")
        cheetah_rateless_add_sources(ISA AVX512_GFNI
            src/internal/kernels/kernels_avx512_gfni.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS=1)
    endif()
endif()

if(CHEETAH_RATELESS_ARCH_ARM64)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_neon.cpp")
        cheetah_rateless_add_sources(ISA NEON
            src/internal/kernels/kernels_neon.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_NEON_KERNELS=1)
        list(APPEND CHEETAH_RATELESS_ISA_DEFINES CHEETAH_RATELESS_HAS_NEON_KERNELS=1)
    endif()
    if(_cr_enable_arm64_sha3 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels_neon_sha3.cpp")
        cheetah_rateless_add_sources(ISA NEON_SHA3
            src/internal/kernels/kernels_neon_sha3.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS=1)
        list(APPEND CHEETAH_RATELESS_ISA_DEFINES CHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS=1)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kernels.cpp")
    cheetah_rateless_add_test(test_kernels tests/test_kernels.cpp)
endif()
