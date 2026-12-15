# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Modular CMake fragment for OSS-Fuzz-ready libFuzzer targets.
#
# Provides (when SERVAL_BUILD_FUZZERS=ON):
#   - serval_fuzz_core : fuzz- and sanitizer-instrumented static core library
#                        preserving strict per-TU ISA isolation across baseline
#                        and SIMD leaf translation units
#   - serval_fuzz_c    : fuzz- and sanitizer-instrumented static C ABI library
#   - fuzz_headers     : Mode 1 & Mode 2 wire header parser/serializer fuzzer
#   - fuzz_fountain    : Mode 1 FountainEncoder + FountainDecoder end-to-end fuzzer
#   - fuzz_stream      : Mode 2 StreamEncoder + StreamDecoder end-to-end fuzzer
#   - fuzz_c_api       : C99 ABI (serval_c.h) + C++20 wire identity fuzzer
#   - fuzz_smoke       : custom target executing smoke iterations across all fuzzers
#   - CTest *_smoke tests (when BUILD_TESTING=ON and libFuzzer driver is active)

include(CheckCXXSourceCompiles)

option(SERVAL_BUILD_FUZZERS
    "Build libFuzzer fuzzing targets (requires Clang with libFuzzer)" OFF)
set(SERVAL_FUZZ_COMPILE_FLAGS "" CACHE STRING
    "Optional explicit compiler flags for fuzz-instrumented targets (defaults to -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g -O2 when neither SERVAL_FUZZ_LINK_FLAGS nor ENV{LIB_FUZZING_ENGINE} is set)")
set(SERVAL_FUZZ_LINK_FLAGS "" CACHE STRING
    "Optional explicit fuzzing engine link flags or archive path (defaults to ENV{LIB_FUZZING_ENGINE} if set, else -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all)")
set(SERVAL_FUZZ_SMOKE_RUNS "1000" CACHE STRING
    "Number of libFuzzer iterations per target for CTest smoke tests and fuzz_smoke")

if(NOT SERVAL_BUILD_FUZZERS)
    return()
endif()

# ----------------------------------------------------------------------------
# Compiler & Configuration Validation
# ----------------------------------------------------------------------------
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR
        "SERVAL_BUILD_FUZZERS=ON requires a Clang C++ compiler with libFuzzer support "
        "(detected compiler: '${CMAKE_CXX_COMPILER_ID}'). "
        "Re-configure with e.g. -DCMAKE_CXX_COMPILER=clang++-20.")
endif()

if(MSVC)
    message(FATAL_ERROR
        "SERVAL_BUILD_FUZZERS=ON requires a POSIX/GNU-style Clang driver "
        "(MSVC/clang-cl is not supported for libFuzzer targets).")
endif()

if(NOT TARGET cheetah_rateless)
    message(FATAL_ERROR
        "cmake/fuzz.cmake must be included after the cheetah_rateless library target is defined.")
endif()

find_package(Threads REQUIRED)

if(NOT SERVAL_FUZZ_SMOKE_RUNS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR
        "SERVAL_FUZZ_SMOKE_RUNS must be a positive integer (got '${SERVAL_FUZZ_SMOKE_RUNS}').")
endif()

get_filename_component(_serval_fuzz_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

# ----------------------------------------------------------------------------
# Fuzzing Engine & Sanitizer Flag Resolution (Local Clang + OSS-Fuzz)
# ----------------------------------------------------------------------------
set(_serval_fuzz_env_engine "$ENV{LIB_FUZZING_ENGINE}")
set(_serval_fuzz_custom_engine FALSE)
set(_serval_fuzz_is_libfuzzer_driver TRUE)

if(NOT "${SERVAL_FUZZ_LINK_FLAGS}" STREQUAL "")
    separate_arguments(_serval_fuzz_link_items UNIX_COMMAND "${SERVAL_FUZZ_LINK_FLAGS}")
    set(_serval_fuzz_custom_engine TRUE)
    set(_serval_fuzz_is_libfuzzer_driver FALSE)
    foreach(_lt IN LISTS _serval_fuzz_link_items)
        if(_lt MATCHES "^-fsanitize=([^ ,]+,)*fuzzer(,|$)")
            set(_serval_fuzz_is_libfuzzer_driver TRUE)
        endif()
    endforeach()
elseif(NOT "${_serval_fuzz_env_engine}" STREQUAL "")
    separate_arguments(_serval_fuzz_link_items UNIX_COMMAND "${_serval_fuzz_env_engine}")
    set(_serval_fuzz_custom_engine TRUE)
    set(_serval_fuzz_is_libfuzzer_driver FALSE)
    foreach(_lt IN LISTS _serval_fuzz_link_items)
        if(_lt MATCHES "^-fsanitize=([^ ,]+,)*fuzzer(,|$)")
            set(_serval_fuzz_is_libfuzzer_driver TRUE)
        endif()
    endforeach()
else()
    set(_serval_fuzz_link_items
        -fsanitize=fuzzer,address,undefined
        -fno-sanitize-recover=all
    )
endif()

function(_serval_fuzz_resolve_cfg_compile_flags inherited_cxx out_var)
    set(_flags "")
    if(NOT "${SERVAL_FUZZ_COMPILE_FLAGS}" STREQUAL "")
        separate_arguments(_flags UNIX_COMMAND "${SERVAL_FUZZ_COMPILE_FLAGS}")
    elseif(NOT _serval_fuzz_custom_engine)
        set(_flags
            -fsanitize=fuzzer-no-link,address,undefined
            -fno-sanitize-recover=all
            -fno-omit-frame-pointer
            -g
            -O2
        )
    else()
        # Custom link engine (e.g. OSS-Fuzz $LIB_FUZZING_ENGINE or SERVAL_FUZZ_LINK_FLAGS):
        # Tokenize inherited CXXFLAGS safely so substrings in paths (e.g. -I/opt/libfuzzer/include)
        # never falsely suppress coverage instrumentation, while respecting real sanitizer/coverage
        # flags (ASan/UBSan/MSan/source-coverage) without injecting conflicting sanitizers.
        set(_inh_clean "${inherited_cxx}")
        string(REPLACE "[" "_SF_LBR_" _inh_clean "${_inh_clean}")
        string(REPLACE "]" "_SF_RBR_" _inh_clean "${_inh_clean}")
        string(REPLACE ";" "_SF_SEMI_" _inh_clean "${_inh_clean}")
        separate_arguments(_inh_toks UNIX_COMMAND "${_inh_clean}")
        string(REPLACE "\\" "_SF_BSL_" _inh_toks "${_inh_toks}")

        set(_inh_has_san_or_cov FALSE)
        set(_inh_has_cov FALSE)
        foreach(_tok IN LISTS _inh_toks)
            if(_tok MATCHES "^-fsanitize=")
                set(_inh_has_san_or_cov TRUE)
                if(_tok MATCHES "^-fsanitize=([^ ,]+,)*fuzzer(-no-link)?(,|$)")
                    set(_inh_has_cov TRUE)
                endif()
            elseif(_tok MATCHES "^-fsanitize-coverage=" OR
                   _tok MATCHES "^-fprofile-instr-generate(=.*)?$")
                set(_inh_has_san_or_cov TRUE)
                set(_inh_has_cov TRUE)
            endif()
        endforeach()

        if(NOT _inh_has_san_or_cov)
            set(_has_san_fuzzer FALSE)
            foreach(_tok IN LISTS _serval_fuzz_link_items)
                if(_tok MATCHES "^-fsanitize=(.+)$")
                    set(_san_list "${CMAKE_MATCH_1}")
                    string(REGEX REPLACE "(^|,)fuzzer(,|$)" "\\1fuzzer-no-link\\2" _san_list "${_san_list}")
                    list(APPEND _flags "-fsanitize=${_san_list}")
                    if(_san_list MATCHES "(^|,)fuzzer-no-link(,|$)")
                        set(_has_san_fuzzer TRUE)
                    endif()
                elseif(_tok MATCHES "^-fno-sanitize-recover")
                    list(APPEND _flags "${_tok}")
                endif()
            endforeach()
            if(NOT _has_san_fuzzer)
                list(APPEND _flags -fsanitize=fuzzer-no-link)
            endif()
            list(APPEND _flags -fno-omit-frame-pointer -g -O2)
        elseif(NOT _inh_has_cov)
            list(APPEND _flags -fsanitize=fuzzer-no-link)
        endif()
    endif()
    set(${out_var} "${_flags}" PARENT_SCOPE)
endfunction()

set(_serval_fuzz_compile_items "")
set(_serval_fuzz_probe_compile_items "")
set(_serval_fuzz_probe_inherited_cxx "${CMAKE_CXX_FLAGS}")

if(CMAKE_CONFIGURATION_TYPES)
    # Multi-config generator (e.g. Ninja Multi-Config / Xcode): evaluate inherited flags
    # per configuration so e.g. Debug-only sanitizer flags never suppress Release coverage.
    set(_serval_fuzz_probe_cfg "")
    if(CMAKE_TRY_COMPILE_CONFIGURATION)
        set(_serval_fuzz_probe_cfg "${CMAKE_TRY_COMPILE_CONFIGURATION}")
    endif()
    set(_serval_fuzz_first_cfg TRUE)
    foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER "${_cfg}" _cfg_uc)
        set(_cfg_inherited "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_cfg_uc}}")
        _serval_fuzz_resolve_cfg_compile_flags("${_cfg_inherited}" _cfg_flags)
        foreach(_f IN LISTS _cfg_flags)
            list(APPEND _serval_fuzz_compile_items "$<$<CONFIG:${_cfg}>:${_f}>")
        endforeach()
        if((_serval_fuzz_probe_cfg STREQUAL "" AND _serval_fuzz_first_cfg) OR
           ("${_cfg}" STREQUAL "${_serval_fuzz_probe_cfg}"))
            set(_serval_fuzz_probe_compile_items "${_cfg_flags}")
            set(_serval_fuzz_probe_inherited_cxx "${_cfg_inherited}")
            set(_serval_fuzz_first_cfg FALSE)
        endif()
    endforeach()
else()
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _serval_fuzz_bt_uc)
    if(NOT "${_serval_fuzz_bt_uc}" STREQUAL "")
        set(_serval_fuzz_probe_inherited_cxx "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_serval_fuzz_bt_uc}}")
    endif()
    _serval_fuzz_resolve_cfg_compile_flags("${_serval_fuzz_probe_inherited_cxx}" _serval_fuzz_compile_items)
    set(_serval_fuzz_probe_compile_items "${_serval_fuzz_compile_items}")
endif()

# Verify that the Clang toolchain and chosen fuzzing engine link cleanly at configure time
# (catches toolchains like AppleClang that omit libclang_rt.fuzzer with a clear diagnostic).
set(_serval_fuzz_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
set(_serval_fuzz_saved_req_libs "${CMAKE_REQUIRED_LIBRARIES}")
set(_serval_fuzz_saved_req_link_opts "${CMAKE_REQUIRED_LINK_OPTIONS}")
set(_serval_fuzz_saved_req_quiet "${CMAKE_REQUIRED_QUIET}")

set(_serval_fuzz_probe_flags_list "")
foreach(_pf IN LISTS _serval_fuzz_probe_compile_items)
    if(_pf MATCHES "[ \t;]")
        string(REPLACE "\"" "\\\"" _pf_esc "${_pf}")
        list(APPEND _serval_fuzz_probe_flags_list "\"${_pf_esc}\"")
    else()
        list(APPEND _serval_fuzz_probe_flags_list "${_pf}")
    endif()
endforeach()
set(_serval_fuzz_probe_flags "")
if(_serval_fuzz_probe_flags_list)
    string(JOIN " " _serval_fuzz_probe_flags ${_serval_fuzz_probe_flags_list})
endif()
set(CMAKE_REQUIRED_FLAGS "${_serval_fuzz_probe_flags}")
set(CMAKE_REQUIRED_LINK_OPTIONS "")
set(CMAKE_REQUIRED_LIBRARIES ${_serval_fuzz_link_items})
set(CMAKE_REQUIRED_QUIET FALSE)

string(MD5 _serval_fuzz_probe_sig
    "${CMAKE_CXX_COMPILER};${_serval_fuzz_probe_inherited_cxx};${CMAKE_EXE_LINKER_FLAGS};${_serval_fuzz_probe_compile_items};${_serval_fuzz_link_items}")
set(_serval_fuzz_probe_var "_serval_fuzz_engine_works_${_serval_fuzz_probe_sig}")

check_cxx_source_compiles("
#include <cstddef>
#include <cstdint>
extern \"C\" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    return (data == nullptr && size > 0u) ? 1 : 0;
}
" ${_serval_fuzz_probe_var})

set(CMAKE_REQUIRED_FLAGS "${_serval_fuzz_saved_req_flags}")
set(CMAKE_REQUIRED_LIBRARIES "${_serval_fuzz_saved_req_libs}")
set(CMAKE_REQUIRED_LINK_OPTIONS "${_serval_fuzz_saved_req_link_opts}")
set(CMAKE_REQUIRED_QUIET "${_serval_fuzz_saved_req_quiet}")

if(NOT ${_serval_fuzz_probe_var})
    message(FATAL_ERROR
        "SERVAL_BUILD_FUZZERS=ON failed to compile and link a minimal libFuzzer probe "
        "with compiler '${CMAKE_CXX_COMPILER}' and link flags '${_serval_fuzz_link_items}'. "
        "Ensure libFuzzer and sanitizer runtimes are installed (e.g. clang++-20 on Ubuntu), "
        "or pass explicit SERVAL_FUZZ_LINK_FLAGS / LIB_FUZZING_ENGINE.")
endif()

set(_serval_fuzz_common_flags
    -Wall
    -Wextra
    -fno-exceptions
    -fno-rtti
)
if(CHEETAH_RATELESS_WARNINGS_AS_ERRORS)
    list(APPEND _serval_fuzz_common_flags -Werror)
endif()

# ----------------------------------------------------------------------------
# Fuzz-Instrumented Core Library (Preserves Per-TU ISA Isolation!)
# ----------------------------------------------------------------------------
get_target_property(_serval_fuzz_cr_src_dir cheetah_rateless SOURCE_DIR)
get_target_property(_serval_fuzz_cr_sources cheetah_rateless SOURCES)
get_target_property(_serval_fuzz_cr_defs cheetah_rateless COMPILE_DEFINITIONS)

set(_serval_fuzz_baseline_flags "${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}")
if(NOT _serval_fuzz_baseline_flags AND
   NOT "${CMAKE_CURRENT_SOURCE_DIR}" STREQUAL "${_serval_fuzz_cr_src_dir}")
    get_directory_property(_serval_fuzz_baseline_flags
        DIRECTORY "${_serval_fuzz_cr_src_dir}"
        DEFINITION CHEETAH_RATELESS_BASELINE_TARGET_FLAGS)
endif()

if(NOT _serval_fuzz_cr_sources)
    message(FATAL_ERROR "cheetah_rateless has no registered SOURCES for serval_fuzz_core.")
endif()

set(_serval_fuzz_hook_def_regex
    "(^|[:=])(CHEETAH_RATELESS_ENABLE_TEST_HOOKS|CHEETAH_STREAM_DECODER_TEST_DIAG|SERVAL_C_ENABLE_TEST_HOOKS)(=|$|>)")

set(_serval_fuzz_core_sources "")
foreach(_src IN LISTS _serval_fuzz_cr_sources)
    if(IS_ABSOLUTE "${_src}")
        set(_abs_src "${_src}")
    else()
        get_filename_component(_abs_src "${_serval_fuzz_cr_src_dir}/${_src}" ABSOLUTE)
    endif()
    list(APPEND _serval_fuzz_core_sources "${_abs_src}")

    # When included from a different directory than cheetah_rateless (e.g. an isolated
    # wrapper build), mirror per-TU ISA COMPILE_OPTIONS and COMPILE_DEFINITIONS into
    # the current directory scope so baseline and SIMD leaf TUs stay strictly isolated,
    # applying the same production hook-define filter to per-source definitions.
    if(NOT "${CMAKE_CURRENT_SOURCE_DIR}" STREQUAL "${_serval_fuzz_cr_src_dir}")
        get_source_file_property(_tu_opts "${_abs_src}" DIRECTORY "${_serval_fuzz_cr_src_dir}" COMPILE_OPTIONS)
        get_source_file_property(_tu_defs "${_abs_src}" DIRECTORY "${_serval_fuzz_cr_src_dir}" COMPILE_DEFINITIONS)
        if(_tu_opts AND NOT _tu_opts STREQUAL "NOTFOUND")
            set_source_files_properties("${_abs_src}" PROPERTIES COMPILE_OPTIONS "${_tu_opts}")
        endif()
        if(_tu_defs AND NOT _tu_defs STREQUAL "NOTFOUND")
            set(_tu_defs_filtered "")
            foreach(_def IN LISTS _tu_defs)
                if(NOT _def MATCHES "${_serval_fuzz_hook_def_regex}")
                    list(APPEND _tu_defs_filtered "${_def}")
                endif()
            endforeach()
            if(_tu_defs_filtered)
                set_source_files_properties("${_abs_src}" PROPERTIES COMPILE_DEFINITIONS "${_tu_defs_filtered}")
            endif()
        endif()
    endif()
endforeach()

set(_serval_fuzz_core_defs "")
if(_serval_fuzz_cr_defs AND NOT _serval_fuzz_cr_defs STREQUAL "NOTFOUND")
    foreach(_def IN LISTS _serval_fuzz_cr_defs)
        # Keep fuzz-instrumented core/C wrapper on the exact production allocator & non-hook path
        # (stripping both plain defines and generator-expression wrappers such as $<BUILD_INTERFACE:...>).
        if(NOT _def MATCHES "${_serval_fuzz_hook_def_regex}")
            list(APPEND _serval_fuzz_core_defs "${_def}")
        endif()
    endforeach()
endif()

add_library(serval_fuzz_core STATIC ${_serval_fuzz_core_sources})
target_compile_features(serval_fuzz_core PUBLIC cxx_std_20)
set_target_properties(serval_fuzz_core PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(serval_fuzz_core
    PUBLIC
        "${_serval_fuzz_root}/include"
    PRIVATE
        "${_serval_fuzz_root}/src"
        "${_serval_fuzz_root}/src/internal"
)
if(_serval_fuzz_core_defs)
    target_compile_definitions(serval_fuzz_core PRIVATE ${_serval_fuzz_core_defs})
endif()
# Target-level options carry NO global -march/-mavx* flags; per-source COMPILE_OPTIONS
# appended by CMake preserve exact BASELINE vs SSSE3/AVX128/AVX2/AVX512/GFNI/NEON isolation.
target_compile_options(serval_fuzz_core PRIVATE
    ${_serval_fuzz_common_flags}
    ${_serval_fuzz_compile_items}
)
target_link_libraries(serval_fuzz_core PUBLIC Threads::Threads)

string(JOIN ";" _serval_fuzz_src_joined ${_serval_fuzz_core_sources})
set(_serval_fuzz_has_fountain OFF)
set(_serval_fuzz_has_stream OFF)
if(_serval_fuzz_src_joined MATCHES "fountain_encoder\\.cpp" AND
   _serval_fuzz_src_joined MATCHES "fountain_decoder\\.cpp")
    set(_serval_fuzz_has_fountain ON)
endif()
if(_serval_fuzz_src_joined MATCHES "stream_encoder\\.cpp" AND
   _serval_fuzz_src_joined MATCHES "stream_decoder\\.cpp")
    set(_serval_fuzz_has_stream ON)
endif()

# ----------------------------------------------------------------------------
# Fuzz-Instrumented Static C ABI Wrapper
# ----------------------------------------------------------------------------
if(_serval_fuzz_has_stream AND (_serval_fuzz_has_fountain OR SERVAL_STREAM_ONLY) AND
   EXISTS "${_serval_fuzz_root}/src/serval_c.cpp")
    set(_serval_fuzz_c_sources
        "${_serval_fuzz_root}/src/serval_c.cpp"
        "${_serval_fuzz_root}/src/serval_c_stream.cpp"
    )
    if(_serval_fuzz_has_fountain AND EXISTS "${_serval_fuzz_root}/src/serval_c_fountain.cpp")
        list(APPEND _serval_fuzz_c_sources "${_serval_fuzz_root}/src/serval_c_fountain.cpp")
    endif()
    if(EXISTS "${_serval_fuzz_root}/src/serval_v2_c.cpp")
        list(APPEND _serval_fuzz_c_sources "${_serval_fuzz_root}/src/serval_v2_c.cpp")
    endif()
    add_library(serval_fuzz_c STATIC ${_serval_fuzz_c_sources})
    target_compile_features(serval_fuzz_c PRIVATE cxx_std_20)
    set_target_properties(serval_fuzz_c PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(serval_fuzz_c
        PUBLIC
            "${_serval_fuzz_root}/include"
        PRIVATE
            "${_serval_fuzz_root}/src"
    )
    target_compile_definitions(serval_fuzz_c
        PUBLIC
            SERVAL_C_STATIC
        PRIVATE
            ${_serval_fuzz_core_defs}
            SERVAL_STREAM_ONLY=$<BOOL:${SERVAL_STREAM_ONLY}>
            SERVAL_ENABLE_V2_FOUNTAIN=$<BOOL:${_serval_v2_fountain_enabled}>
            SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
    )
    target_compile_options(serval_fuzz_c PRIVATE
        ${_serval_fuzz_common_flags}
        ${_serval_fuzz_compile_items}
        ${_serval_fuzz_baseline_flags}
    )
    target_link_libraries(serval_fuzz_c PUBLIC serval_fuzz_core)
endif()

# ----------------------------------------------------------------------------
# Helper to Register Fuzz Executables & Smoke Tests
# ----------------------------------------------------------------------------
set(_serval_fuzz_targets "")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(_serval_fuzz_asan_opts "detect_leaks=1:halt_on_error=1:abort_on_error=1")
else()
    set(_serval_fuzz_asan_opts "halt_on_error=1:abort_on_error=1")
endif()
set(_serval_fuzz_ubsan_opts "print_stacktrace=1:halt_on_error=1")

function(_serval_add_fuzzer target_name src_rel)
    set(_src_abs "${_serval_fuzz_root}/${src_rel}")
    if(NOT EXISTS "${_src_abs}")
        return()
    endif()
    add_executable(${target_name} "${_src_abs}")
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_compile_options(${target_name} PRIVATE
        ${_serval_fuzz_common_flags}
        ${_serval_fuzz_compile_items}
        ${_serval_fuzz_baseline_flags}
    )
    target_link_libraries(${target_name} PRIVATE
        ${ARGN}
        ${_serval_fuzz_link_items}
    )

    list(APPEND _serval_fuzz_targets "${target_name}")
    set(_serval_fuzz_targets "${_serval_fuzz_targets}" PARENT_SCOPE)

    if(_serval_fuzz_is_libfuzzer_driver)
        set(_smoke_dir "${CMAKE_CURRENT_BINARY_DIR}/fuzz_smoke_artifacts/${target_name}")
        file(MAKE_DIRECTORY "${_smoke_dir}")
        if(BUILD_TESTING)
            add_test(
                NAME "${target_name}_smoke"
                COMMAND $<TARGET_FILE:${target_name}> "-runs=${SERVAL_FUZZ_SMOKE_RUNS}"
                WORKING_DIRECTORY "${_smoke_dir}"
            )
            set_tests_properties("${target_name}_smoke" PROPERTIES
                ENVIRONMENT "ASAN_OPTIONS=${_serval_fuzz_asan_opts};UBSAN_OPTIONS=${_serval_fuzz_ubsan_opts}"
            )
        endif()
    endif()
endfunction()

# ----------------------------------------------------------------------------
# Register All 4 Fuzz Targets
# ----------------------------------------------------------------------------
if(_serval_fuzz_has_fountain AND _serval_fuzz_has_stream)
    _serval_add_fuzzer(fuzz_headers fuzz/fuzz_headers.cpp serval_fuzz_core)
endif()

if(_serval_fuzz_has_fountain)
    _serval_add_fuzzer(fuzz_fountain fuzz/fuzz_fountain.cpp serval_fuzz_core)
endif()

if(_serval_fuzz_has_stream)
    _serval_add_fuzzer(fuzz_stream fuzz/fuzz_stream.cpp serval_fuzz_core)
endif()

if(TARGET serval_fuzz_c)
    if(_serval_fuzz_has_fountain)
        _serval_add_fuzzer(fuzz_c_api fuzz/fuzz_c_api.cpp serval_fuzz_c serval_fuzz_core)
    endif()
    _serval_add_fuzzer(fuzz_v2_stream fuzz/fuzz_v2_stream.cpp serval_fuzz_c serval_fuzz_core)
endif()

# ----------------------------------------------------------------------------
# Convenience Target: fuzz_smoke (Runs Quick Smoke Iterations Over All Fuzzers)
# ----------------------------------------------------------------------------
if(_serval_fuzz_targets AND _serval_fuzz_is_libfuzzer_driver)
    set(_serval_fuzz_smoke_cmds "")
    foreach(_ft IN LISTS _serval_fuzz_targets)
        set(_smoke_dir "${CMAKE_CURRENT_BINARY_DIR}/fuzz_smoke_artifacts/${_ft}")
        list(APPEND _serval_fuzz_smoke_cmds
            COMMAND ${CMAKE_COMMAND} -E chdir "${_smoke_dir}"
                ${CMAKE_COMMAND} -E env
                "ASAN_OPTIONS=${_serval_fuzz_asan_opts}"
                "UBSAN_OPTIONS=${_serval_fuzz_ubsan_opts}"
                $<TARGET_FILE:${_ft}> "-runs=${SERVAL_FUZZ_SMOKE_RUNS}"
        )
    endforeach()
    add_custom_target(fuzz_smoke
        ${_serval_fuzz_smoke_cmds}
        DEPENDS ${_serval_fuzz_targets}
        COMMENT "Running libFuzzer smoke suite (${SERVAL_FUZZ_SMOKE_RUNS} runs/target)"
        USES_TERMINAL
    )
endif()
