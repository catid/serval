# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Reproducible CMake targets for Round-4 Serval UEP Live-Video Tournaments,
# Multi-Stream Pinned SFU Benchmark, Direct R4-K05 Fold ABBA, and End-to-End Video Trace Runner.

set(_uep_sha_hdr "${CMAKE_CURRENT_BINARY_DIR}/serval_uep_git_sha.hpp")
add_custom_target(serval_uep_gen_git_sha ALL
    COMMAND "${CMAKE_COMMAND}"
        "-DSRC_DIR=${CMAKE_SOURCE_DIR}"
        "-DOUT_HDR=${_uep_sha_hdr}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/gen_git_sha.cmake"
    BYPRODUCTS "${_uep_sha_hdr}"
    COMMENT "Refreshing build-time SERVAL_GIT_SHA provenance header"
    VERBATIM
)

set(_uep_shared_lib serval::serval_c)
if(TARGET serval_shared)
    set(_uep_shared_lib serval::serval_shared)
endif()

foreach(_uep_tgt_pair IN ITEMS
    "serval_uep_m2_tournaments:serval_uep_m2_tournaments.cpp:STATIC"
    "serval_uep_k05_fold_abba:serval_uep_k05_fold_abba.cpp:STATIC"
    "serval_uep_sfu_bench:serval_uep_sfu_bench.cpp:SHARED"
    "serval_uep_eval_runner:serval_uep_eval_runner.cpp:SHARED"
)
    string(REPLACE ":" ";" _pair_list "${_uep_tgt_pair}")
    list(GET _pair_list 0 _tgt)
    list(GET _pair_list 1 _src)
    list(GET _pair_list 2 _lnk)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        set(_extra_srcs "")
        if("${_tgt}" STREQUAL "serval_uep_m2_tournaments")
            list(APPEND _extra_srcs "${CMAKE_CURRENT_SOURCE_DIR}/serval_uep_d2_ctrl_tu.cpp")
        endif()
        add_executable("${_tgt}" "${CMAKE_CURRENT_SOURCE_DIR}/${_src}" ${_extra_srcs})
        add_dependencies("${_tgt}" serval_uep_gen_git_sha)
        set_target_properties("${_tgt}" PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        )
        target_include_directories("${_tgt}" PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}"
            "${CMAKE_SOURCE_DIR}/include"
            "${CMAKE_SOURCE_DIR}/src"
            "${CMAKE_SOURCE_DIR}/src/internal"
        )
        target_compile_definitions("${_tgt}" PRIVATE
            ${CHEETAH_RATELESS_ISA_DEFINES}
            SERVAL_ENABLE_EXPERIMENTAL_V2=1
        )
        if(CHEETAH_RATELESS_ARCH_X86_64)
            if(EXISTS "${CMAKE_SOURCE_DIR}/src/internal/kernels/kernels_ssse3.cpp")
                target_compile_definitions("${_tgt}" PRIVATE CHEETAH_RATELESS_HAS_SSSE3_KERNELS=1)
            endif()
            if(EXISTS "${CMAKE_SOURCE_DIR}/src/internal/kernels/kernels_avx2.cpp")
                target_compile_definitions("${_tgt}" PRIVATE CHEETAH_RATELESS_HAS_AVX2_KERNELS=1)
            endif()
            if(EXISTS "${CMAKE_SOURCE_DIR}/src/internal/kernels/kernels_avx2_gfni.cpp")
                target_compile_definitions("${_tgt}" PRIVATE CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS=1)
            endif()
            if(EXISTS "${CMAKE_SOURCE_DIR}/src/internal/kernels/kernels_avx512.cpp")
                target_compile_definitions("${_tgt}" PRIVATE CHEETAH_RATELESS_HAS_AVX512_KERNELS=1)
            endif()
            if(EXISTS "${CMAKE_SOURCE_DIR}/src/internal/kernels/kernels_avx512_gfni.cpp")
                target_compile_definitions("${_tgt}" PRIVATE CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS=1)
            endif()
        endif()
        if(CHEETAH_RATELESS_ARCH_ARM64)
            if(EXISTS "${CMAKE_SOURCE_DIR}/src/internal/kernels/kernels_neon.cpp")
                target_compile_definitions("${_tgt}" PRIVATE CHEETAH_RATELESS_HAS_NEON_KERNELS=1)
            endif()
        endif()
        if(MSVC)
            target_compile_options("${_tgt}" PRIVATE /W4 /WX "/FI${_uep_sha_hdr}")
        else()
            target_compile_options("${_tgt}" PRIVATE -Wall -Wextra -Werror -fno-lto -include "${_uep_sha_hdr}")
            target_link_options("${_tgt}" PRIVATE -fno-lto)
            if(CHEETAH_RATELESS_ARCH_X86_64 AND "${_tgt}" STREQUAL "serval_uep_m2_tournaments")
                target_compile_options("${_tgt}" PRIVATE -mavx2)
            endif()
        endif()
        if("${_lnk}" STREQUAL "STATIC")
            target_link_libraries("${_tgt}" PRIVATE serval::serval_c cheetah_rateless Threads::Threads)
        else()
            target_link_libraries("${_tgt}" PRIVATE ${_uep_shared_lib} Threads::Threads ${CMAKE_DL_LIBS})
        endif()
    endif()
endforeach()
