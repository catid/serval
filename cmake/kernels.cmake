# Modular CMake fragment for 9-slot SIMD & Scalar compute kernel capability defines & test_kernels

function(_serval_define_kernel_cap macro_def)
    target_compile_definitions(serval PRIVATE ${macro_def})
    if(TARGET serval_shared)
        target_compile_definitions(serval_shared PRIVATE ${macro_def})
    endif()
    set(SERVAL_ISA_DEFINES "${SERVAL_ISA_DEFINES};${macro_def}" PARENT_SCOPE)
endfunction()

if(SERVAL_ARCH_X86_64)
    _serval_define_kernel_cap(SERVAL_HAS_SSSE3_KERNELS=1)
    _serval_define_kernel_cap(SERVAL_HAS_AVX128_KERNELS=1)
    _serval_define_kernel_cap(SERVAL_HAS_AVX2_KERNELS=1)
    _serval_define_kernel_cap(SERVAL_HAS_AVX2_GFNI_KERNELS=1)
    _serval_define_kernel_cap(SERVAL_HAS_AVX512_KERNELS=1)
    _serval_define_kernel_cap(SERVAL_HAS_AVX512_GFNI_KERNELS=1)
endif()

if(SERVAL_ARCH_ARM64)
    _serval_define_kernel_cap(SERVAL_HAS_NEON_KERNELS=1)
    if(_sv_enable_arm64_sha3)
        _serval_define_kernel_cap(SERVAL_HAS_NEON_SHA3_KERNELS=1)
    endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kernels.cpp")
    serval_add_test(test_kernels tests/test_kernels.cpp)
endif()
