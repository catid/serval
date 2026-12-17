# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Reproducible CMake targets for Round-4 Serval UEP Live-Video Tournaments,
# Multi-Stream Pinned SFU Benchmark, and End-to-End Video Trace Evaluation Runner.

execute_process(
    COMMAND git rev-parse --short=12 HEAD
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE _uep_git_sha
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT _uep_git_sha)
    set(_uep_git_sha "unknown")
endif()

set(_uep_link_lib serval::serval_c)
if(TARGET serval_shared)
    set(_uep_link_lib serval::serval_shared)
endif()

foreach(_uep_tgt_pair IN ITEMS
    "serval_uep_m2_tournaments:serval_uep_m2_tournaments.cpp"
    "serval_uep_sfu_bench:serval_uep_sfu_bench.cpp"
    "serval_uep_eval_runner:serval_uep_eval_runner.cpp"
)
    string(REPLACE ":" ";" _pair_list "${_uep_tgt_pair}")
    list(GET _pair_list 0 _tgt)
    list(GET _pair_list 1 _src)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        add_executable("${_tgt}" "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        set_target_properties("${_tgt}" PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        )
        target_compile_definitions("${_tgt}" PRIVATE
            SERVAL_ENABLE_EXPERIMENTAL_V2=1
            SERVAL_GIT_SHA="${_uep_git_sha}"
        )
        if(MSVC)
            target_compile_options("${_tgt}" PRIVATE /W4 /WX)
        else()
            target_compile_options("${_tgt}" PRIVATE -Wall -Wextra -Werror -fno-lto)
            target_link_options("${_tgt}" PRIVATE -fno-lto)
            if(CHEETAH_RATELESS_ARCH_X86_64 AND "${_tgt}" STREQUAL "serval_uep_m2_tournaments")
                target_compile_options("${_tgt}" PRIVATE -mavx2)
            endif()
        endif()
        target_link_libraries("${_tgt}" PRIVATE ${_uep_link_lib} Threads::Threads)
    endif()
endforeach()
