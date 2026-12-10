cmake_minimum_required(VERSION 3.22)

project(cheetah_rateless
    VERSION 0.1.0
    DESCRIPTION "Cheetah-Rateless: Horizon-Free Artin-Schreier Tower-LCH Rateless Fountain & Streaming Erasure Coding"
    LANGUAGES CXX
)

include(CheckCXXCompilerFlag)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

option(CHEETAH_RATELESS_BUILD_TESTS "Build cheetah-rateless unit and verification tests" ON)
option(CHEETAH_RATELESS_BUILD_BENCHMARKS "Build cheetah-rateless benchmarks" ON)
option(CHEETAH_RATELESS_BUILD_EXAMPLES "Build cheetah-rateless usage examples" ON)
option(SERVAL_BUILD_COMPETITORS "Build isolated competitor benchmark harness" OFF)
option(CHEETAH_RATELESS_INSTALL "Enable CMake install targets" ON)
option(CHEETAH_RATELESS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)
option(CHEETAH_RATELESS_NEON_TARGET_SPECIFIC
       "Compile NEON leaf TUs with the inherited target flags (e.g. +sha3) instead of the portable ARMv8.0-A baseline" OFF)

# Single effective test switch: BUILD_TESTING=OFF (from include(CTest)) disables ALL
# cheetah-rateless test targets, including those created by optional fragments
# (e.g. cmake/c_api.cmake) that read CHEETAH_RATELESS_BUILD_TESTS directly.
if(NOT BUILD_TESTING)
    set(CHEETAH_RATELESS_BUILD_TESTS OFF)
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "" AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

# ----------------------------------------------------------------------------
# Target Architecture Detection (respects CMAKE_OSX_ARCHITECTURES on Apple)
# ----------------------------------------------------------------------------
# Precedence: Apple CMAKE_OSX_ARCHITECTURES -> MSVC target architecture (Visual Studio -A
# platform or the detected cl.exe/clang-cl target) -> CMAKE_SYSTEM_PROCESSOR (which can name
# the HOST, e.g. AMD64 when cross-targeting ARM64 from Visual Studio).
set(_cr_proc_raw "${CMAKE_SYSTEM_PROCESSOR}")
if(MSVC)
    if(CMAKE_GENERATOR MATCHES "Visual Studio" AND CMAKE_VS_PLATFORM_NAME)
        set(_cr_proc_raw "${CMAKE_VS_PLATFORM_NAME}")
    elseif(MSVC_CXX_ARCHITECTURE_ID)
        set(_cr_proc_raw "${MSVC_CXX_ARCHITECTURE_ID}")
    endif()
endif()
set(_cr_multi_arch OFF)
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _cr_osx_arch_count)
    if(_cr_osx_arch_count EQUAL 1)
        list(GET CMAKE_OSX_ARCHITECTURES 0 _cr_proc_raw)
    elseif(_cr_osx_arch_count GREATER 1)
        set(_cr_multi_arch ON)
    endif()
endif()
string(TOLOWER "${_cr_proc_raw}" _cr_proc)
set(CHEETAH_RATELESS_ARCH_X86_64 OFF)
set(CHEETAH_RATELESS_ARCH_ARM64 OFF)
if(NOT _cr_multi_arch)
    if(_cr_proc MATCHES "^(x86_64|x86_64h|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(CHEETAH_RATELESS_ARCH_X86_64 ON)
    elseif(_cr_proc MATCHES "^(aarch64|arm64|arm64e)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(CHEETAH_RATELESS_ARCH_ARM64 ON)
    endif()
endif()

# Other x86 ABIs (i386..i686, x32): no SIMD leaf TUs, but baseline TUs still get the strict
# -mno-* list (without -march, preserving each ABI's own arch flags) so e.g. inherited
# -msse2avx is cancelled there too.
set(_cr_x86_other OFF)
if(NOT _cr_multi_arch AND NOT CHEETAH_RATELESS_ARCH_X86_64 AND
   _cr_proc MATCHES "^(i[3-6]86|x86|x86_64|x86_64h|amd64|x64)$")
    set(_cr_x86_other ON)
endif()

# ----------------------------------------------------------------------------
# Common Compiler Flags (Core Library & Tests)
# C++20, -O3 -Wall -Wextra -Werror -fno-exceptions -fno-rtti
# ----------------------------------------------------------------------------
if(MSVC)
    set(CHEETAH_RATELESS_COMMON_FLAGS /W4 /wd4324 /GR- /EHs-c-)
    if(CHEETAH_RATELESS_WARNINGS_AS_ERRORS)
        list(APPEND CHEETAH_RATELESS_COMMON_FLAGS /WX)
    endif()
    list(APPEND CHEETAH_RATELESS_COMMON_FLAGS $<$<NOT:$<CONFIG:Debug>>:/O2>)
else()
    set(CHEETAH_RATELESS_COMMON_FLAGS
        -Wall
        -Wextra
        -fno-exceptions
        -fno-rtti
    )
    if(CHEETAH_RATELESS_WARNINGS_AS_ERRORS)
        list(APPEND CHEETAH_RATELESS_COMMON_FLAGS -Werror)
    endif()
    list(APPEND CHEETAH_RATELESS_COMMON_FLAGS $<$<NOT:$<CONFIG:Debug>>:-O3>)
endif()

# ----------------------------------------------------------------------------
# Strict Per-TU ISA Isolation Flags
# NEVER add -mavx2, -mgfni, or -mavx512* globally!
# ----------------------------------------------------------------------------
set(CHEETAH_RATELESS_BASELINE_FLAGS "")
set(CHEETAH_RATELESS_NEON_FLAGS "")
set(CHEETAH_RATELESS_SSSE3_FLAGS "")
set(CHEETAH_RATELESS_AVX128_FLAGS "")
set(CHEETAH_RATELESS_AVX2_FLAGS "")
set(CHEETAH_RATELESS_AVX2_GFNI_FLAGS "")
set(CHEETAH_RATELESS_AVX512_FLAGS "")
set(CHEETAH_RATELESS_AVX512_GFNI_FLAGS "")
set(CHEETAH_RATELESS_ISA_DEFINES "")

# Strict baseline x86-64 (SSE2 only) GCC/Clang flags: zero AVX/AVX2/AVX-512/GFNI/SSSE3/PCLMUL/
# BMI/POPCNT/MOVBE/AES/VAES/SHA/ADX/RDRND/RDSEED. Shared by single-arch and macOS universal builds.
set(_cr_x86_baseline_flags
    -march=x86-64
    -mtune=generic
    -mno-sse3
    -mno-ssse3
    -mno-sse4.1
    -mno-sse4.2
    -mno-pclmul
    -mno-vpclmulqdq
    -mno-aes
    -mno-vaes
    -mno-sha
    -mno-adx
    -mno-rdrnd
    -mno-rdseed
    -mno-avx
    -mno-avx2
    -mno-avx512f
    -mno-avx512vl
    -mno-avx512bw
    -mno-avx512dq
    -mno-avx512cd
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-gfni
    -mno-bmi
    -mno-bmi2
    -mno-lzcnt
    -mno-movbe
    -mno-popcnt
    -mno-fma
    -mno-f16c
    -mno-cx16
)
# GCC's -msse2avx (e.g. via inherited CXXFLAGS) VEX-encodes legacy SSE without defining __AVX__,
# bypassing the source guards: cancel it explicitly (GCC-only option; Clang rejects it).
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND _cr_x86_baseline_flags -mno-sse2avx)
endif()

if(CHEETAH_RATELESS_ARCH_X86_64)
    list(APPEND CHEETAH_RATELESS_ISA_DEFINES CHEETAH_RATELESS_HAS_X86_SIMD=1)

    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Native MSVC: /arch selects only the ISA levels its intrinsics need.
        set(CHEETAH_RATELESS_BASELINE_FLAGS "")
        set(CHEETAH_RATELESS_SSSE3_FLAGS "")
        set(CHEETAH_RATELESS_AVX128_FLAGS /arch:AVX)
        set(CHEETAH_RATELESS_AVX2_FLAGS /arch:AVX2)
        set(CHEETAH_RATELESS_AVX2_GFNI_FLAGS /arch:AVX2)
        set(CHEETAH_RATELESS_AVX512_FLAGS /arch:AVX512)
        set(CHEETAH_RATELESS_AVX512_GFNI_FLAGS /arch:AVX512)
    else()
        # GCC / Clang, and clang-cl (which gets the same explicit feature lists below, wrapped in
        # /clang: — its /arch:AVX2 / /arch:AVX512 map to haswell / skylake-avx512 and would enable
        # MOVBE/ADX/AES/RDRND/CLWB/... that the strict per-TU guards reject).
        set(CHEETAH_RATELESS_TUNE_FLAG "")
        if(NOT MSVC)
            foreach(_tune znver5 znver4 znver3 generic)
                check_cxx_compiler_flag("-mtune=${_tune}" _cr_has_tune_${_tune})
                if(_cr_has_tune_${_tune})
                    set(CHEETAH_RATELESS_TUNE_FLAG "-mtune=${_tune}")
                    break()
                endif()
            endforeach()
        endif()

        # Baseline x86-64 (SSE2 only): see _cr_x86_baseline_flags above.
        set(CHEETAH_RATELESS_BASELINE_FLAGS ${_cr_x86_baseline_flags})

        # Legacy 128-bit SSSE3 + PCLMUL leaf TUs (NO VEX/AVX, NO YMM/ZMM, NO GFNI).
        set(CHEETAH_RATELESS_SSSE3_FLAGS
            -march=x86-64
            -mssse3
            -mpclmul
            -mno-sse4.1
            -mno-sse4.2
            -mno-avx
            -mno-avx2
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
            -mno-gfni
            -mno-vpclmulqdq
            -mno-bmi
            -mno-bmi2
            -mno-lzcnt
            -mno-popcnt
            -mno-fma
            -mno-f16c
        )
        if(CHEETAH_RATELESS_TUNE_FLAG)
            list(APPEND CHEETAH_RATELESS_SSSE3_FLAGS "${CHEETAH_RATELESS_TUNE_FLAG}")
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            list(APPEND CHEETAH_RATELESS_SSSE3_FLAGS -mno-sse2avx)  # keep legacy (non-VEX) encoding
        endif()

        # 128-bit VEX AVX + SSSE3 + PCLMUL leaf TUs (NO AVX2, NO 256-bit YMM auto-vec, NO GFNI, NO EVEX).
        set(CHEETAH_RATELESS_AVX128_FLAGS
            -march=x86-64
            -mavx
            -mssse3
            -mpclmul
            -mprefer-vector-width=128
            -mno-avx2
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
            -mno-gfni
            -mno-vpclmulqdq
            -mno-bmi
            -mno-bmi2
            -mno-lzcnt
            -mno-fma
            -mno-f16c
        )
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            list(APPEND CHEETAH_RATELESS_AVX128_FLAGS -fno-tree-loop-vectorize -fno-tree-slp-vectorize)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            list(APPEND CHEETAH_RATELESS_AVX128_FLAGS -fno-vectorize -fno-slp-vectorize)
        endif()
        if(CHEETAH_RATELESS_TUNE_FLAG)
            list(APPEND CHEETAH_RATELESS_AVX128_FLAGS "${CHEETAH_RATELESS_TUNE_FLAG}")
        endif()

        # AVX2 + SSSE3 + PCLMUL leaf TUs (NO GFNI, NO VPCLMULQDQ, NO EVEX/AVX-512).
        set(CHEETAH_RATELESS_AVX2_FLAGS
            -march=x86-64
            -mavx2
            -mssse3
            -mpclmul
            -mno-gfni
            -mno-vpclmulqdq
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
        )
        if(CHEETAH_RATELESS_TUNE_FLAG)
            list(APPEND CHEETAH_RATELESS_AVX2_FLAGS "${CHEETAH_RATELESS_TUNE_FLAG}")
        endif()

        # AVX2 + GFNI + VPCLMULQDQ leaf TUs (VEX 16-YMM only, NO EVEX/AVX-512).
        set(CHEETAH_RATELESS_AVX2_GFNI_FLAGS
            -march=x86-64
            -mavx2
            -mgfni
            -mvpclmulqdq
            -mno-avx512f
            -mno-avx512vl
            -mno-avx512bw
            -mno-avx512dq
            -mno-avx512cd
            -mno-avx512vbmi
            -mno-avx512vbmi2
        )
        if(CHEETAH_RATELESS_TUNE_FLAG)
            list(APPEND CHEETAH_RATELESS_AVX2_GFNI_FLAGS "${CHEETAH_RATELESS_TUNE_FLAG}")
        endif()

        # 512-bit AVX-512 (F+BW+VL+DQ, 32 ZMMs, NO GFNI).
        set(CHEETAH_RATELESS_AVX512_FLAGS
            -march=x86-64
            -mavx512f
            -mavx512bw
            -mavx512vl
            -mavx512dq
            -mprefer-vector-width=512
            -mno-gfni
            -mno-vpclmulqdq
        )
        if(CHEETAH_RATELESS_TUNE_FLAG)
            list(APPEND CHEETAH_RATELESS_AVX512_FLAGS "${CHEETAH_RATELESS_TUNE_FLAG}")
        endif()

        # 512-bit AVX-512 + GFNI + VPCLMULQDQ (32 ZMMs).
        set(CHEETAH_RATELESS_AVX512_GFNI_FLAGS
            -march=x86-64
            -mavx512f
            -mavx512bw
            -mavx512vl
            -mavx512dq
            -mgfni
            -mvpclmulqdq
            -mprefer-vector-width=512
        )
        if(CHEETAH_RATELESS_TUNE_FLAG)
            list(APPEND CHEETAH_RATELESS_AVX512_GFNI_FLAGS "${CHEETAH_RATELESS_TUNE_FLAG}")
        endif()
        if(MSVC)
            # clang-cl: forward every GNU-style option through /clang: (no /arch at all). Tuning is
            # skipped for clang-cl (no -mtune probe), so drop the baseline's -mtune=generic too.
            list(REMOVE_ITEM CHEETAH_RATELESS_BASELINE_FLAGS "-mtune=generic")
            foreach(_cr_isa BASELINE SSSE3 AVX128 AVX2 AVX2_GFNI AVX512 AVX512_GFNI)
                set(_cr_wrapped "")
                foreach(_cr_f IN LISTS CHEETAH_RATELESS_${_cr_isa}_FLAGS)
                    list(APPEND _cr_wrapped "/clang:${_cr_f}")
                endforeach()
                set(CHEETAH_RATELESS_${_cr_isa}_FLAGS ${_cr_wrapped})
            endforeach()
        endif()
    endif()
elseif(CHEETAH_RATELESS_ARCH_ARM64)
    list(APPEND CHEETAH_RATELESS_ISA_DEFINES CHEETAH_RATELESS_HAS_NEON=1)
    # Strict ARMv8.0-A baseline (neutralizes inherited +lse/+crypto/+sve or /arch:armv8.x).
    if(MSVC)
        # MSVC combines /feature:<ext> with /arch:armv8.0, so an inherited /feature switch would
        # silently re-enable extensions (e.g. LSE atomics) in baseline TUs: reject it outright.
        # Check base flags plus every configuration in use (standard, CMAKE_CONFIGURATION_TYPES,
        # and CMAKE_BUILD_TYPE, e.g. a custom PROFILE config), matching at option start only.
        set(_cr_cfgs DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        foreach(_cr_cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
            string(TOUPPER "${_cr_cfg}" _cr_cfg_uc)
            list(APPEND _cr_cfgs "${_cr_cfg_uc}")
        endforeach()
        list(REMOVE_DUPLICATES _cr_cfgs)
        set(_cr_flags_vars CMAKE_CXX_FLAGS)
        foreach(_cr_cfg_uc IN LISTS _cr_cfgs)
            list(APPEND _cr_flags_vars "CMAKE_CXX_FLAGS_${_cr_cfg_uc}")
        endforeach()
        foreach(_cr_flags_var IN LISTS _cr_flags_vars)
            if(" ${${_cr_flags_var}}" MATCHES " [-/]feature:")
                message(FATAL_ERROR "${_cr_flags_var} contains an ARM64 /feature: switch, which conflicts "
                                    "with the strict ARMv8.0 baseline of cheetah-rateless baseline TUs")
            endif()
        endforeach()
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            # clang-cl: override any inherited -march in the option family its AArch64 driver reads.
            set(CHEETAH_RATELESS_BASELINE_FLAGS /clang:-march=armv8-a)
        else()
            set(CHEETAH_RATELESS_BASELINE_FLAGS /arch:armv8.0)
        endif()
    else()
        set(CHEETAH_RATELESS_BASELINE_FLAGS -march=armv8-a)
    endif()
    # Portable NEON leaf TUs get the same strict ARMv8.0-A baseline (base ASIMD + vmull_p8), so an
    # inherited -march=armv8.2-a+dotprod/+sha3 cannot leak into portable objects.
    if(NOT CHEETAH_RATELESS_NEON_TARGET_SPECIFIC)
        set(CHEETAH_RATELESS_NEON_FLAGS ${CHEETAH_RATELESS_BASELINE_FLAGS})
    endif()
elseif(_cr_x86_other AND NOT MSVC)
    set(CHEETAH_RATELESS_BASELINE_FLAGS ${_cr_x86_baseline_flags})
    list(REMOVE_ITEM CHEETAH_RATELESS_BASELINE_FLAGS -march=x86-64 -mtune=generic)
elseif(_cr_multi_arch AND APPLE AND NOT MSVC)
    # macOS universal (e.g. x86_64;arm64): SIMD leaf TUs stay unregistered (portable scalar
    # dispatch only), but every baseline TU still gets the strict baseline per slice.
    # Per-source COMPILE_OPTIONS are not de-duplicated, so plain `-Xarch_<a> <flag>` pairs are
    # used there; target-level options ARE de-duplicated, so they use `SHELL:` groups.
    set(CHEETAH_RATELESS_BASELINE_FLAGS "")
    set(CHEETAH_RATELESS_BASELINE_TARGET_FLAGS "")
    foreach(_cr_osx_arch IN LISTS CMAKE_OSX_ARCHITECTURES)
        string(TOLOWER "${_cr_osx_arch}" _cr_osx_arch_lc)
        if(_cr_osx_arch_lc MATCHES "^(x86_64|x86_64h)$")
            foreach(_cr_f IN LISTS _cr_x86_baseline_flags)
                list(APPEND CHEETAH_RATELESS_BASELINE_FLAGS "-Xarch_${_cr_osx_arch}" "${_cr_f}")
                list(APPEND CHEETAH_RATELESS_BASELINE_TARGET_FLAGS "SHELL:-Xarch_${_cr_osx_arch} ${_cr_f}")
            endforeach()
        elseif(_cr_osx_arch_lc MATCHES "^(arm64|arm64e)$")
            list(APPEND CHEETAH_RATELESS_BASELINE_FLAGS "-Xarch_${_cr_osx_arch}" "-march=armv8-a")
            list(APPEND CHEETAH_RATELESS_BASELINE_TARGET_FLAGS "SHELL:-Xarch_${_cr_osx_arch} -march=armv8-a")
        endif()
    endforeach()
    if(CMAKE_GENERATOR STREQUAL "Xcode")
        # Xcode compiles each slice separately, so every slice also sees the other slices'
        # -Xarch_<arch> pairs, which Clang reports as unused command-line arguments.
        list(APPEND CHEETAH_RATELESS_BASELINE_FLAGS -Wno-unused-command-line-argument)
        list(APPEND CHEETAH_RATELESS_BASELINE_TARGET_FLAGS -Wno-unused-command-line-argument)
    endif()
endif()
# GNU as's own -msse2avx (forwarded via -Wa, / -Xassembler / --for-assembler) VEX-encodes legacy
# SSE regardless of compiler options (-mno-sse2avx cannot cancel it): reject it for every x86
# configuration. The effective command line of each configuration (CMAKE_CXX_FLAGS followed by
# CMAKE_CXX_FLAGS_<CONFIG>) is tokenized like the host shell would (quotes, tabs; Windows rules on
# Windows hosts), and every assembler-bound option is checked individually, so
# `-Wa,--defsym,sse2avx=1` stays legal while `"-Wa,-msse2avx"`, `-Xassembler --msse2avx`,
# `--for-as -msse2avx` (GCC accepts any unambiguous `--for-assembler` prefix) and abbreviations such
# as `-Wa,-msse2a` are rejected. Self-contained `-Wa,` / `--for-assembler=` tokens are always
# checked, even when they follow an option that takes a separate operand. Response files (`@file`)
# are out of scope (trusted local build).
function(_cr_check_assembler_option _cr_var _cr_opt)
    if(_cr_opt MATCHES "^--?msse2")
        message(FATAL_ERROR "${_cr_var} forwards '${_cr_opt}' to the assembler, which VEX-encodes the "
                            "strict-baseline (SSE2-only) cheetah-rateless TUs; remove it")
    endif()
endfunction()
function(_cr_check_assembler_flags _cr_var _cr_flags)
    # Brackets, literal ';' and backslashes would merge or split CMake list elements during
    # foreach(IN LISTS) (e.g. a trailing '\' in `-IC:\SDK\include\` escapes the next ';'):
    # neutralize them around the tokenizer; none of them can be part of an -msse2 match.
    string(REPLACE "[" "_CR_LBR_" _cr_flags "${_cr_flags}")
    string(REPLACE "]" "_CR_RBR_" _cr_flags "${_cr_flags}")
    string(REPLACE ";" "_CR_SEMI_" _cr_flags "${_cr_flags}")
    if(CMAKE_HOST_WIN32)
        separate_arguments(_cr_toks WINDOWS_COMMAND "${_cr_flags}")
    else()
        separate_arguments(_cr_toks UNIX_COMMAND "${_cr_flags}")
    endif()
    string(REPLACE "\\" "_CR_BSL_" _cr_toks "${_cr_toks}")
    set(_cr_sep_operand FALSE)
    foreach(_cr_tok IN LISTS _cr_toks)
        if(_cr_sep_operand)
            _cr_check_assembler_option("${_cr_var}" "${_cr_tok}")
        endif()
        if(_cr_tok MATCHES "^-Wa,(.*)$")
            string(REPLACE "," ";" _cr_parts "${CMAKE_MATCH_1}")
            foreach(_cr_part IN LISTS _cr_parts)
                _cr_check_assembler_option("${_cr_var}" "${_cr_part}")
            endforeach()
        elseif(_cr_tok MATCHES "^--for-a[a-z]*=(.*)$")
            _cr_check_assembler_option("${_cr_var}" "${CMAKE_MATCH_1}")
        endif()
        if(_cr_tok STREQUAL "-Xassembler" OR _cr_tok MATCHES "^--for-a(s(s(e(m(b(l(er?)?)?)?)?)?)?)?$")
            set(_cr_sep_operand TRUE)
        else()
            set(_cr_sep_operand FALSE)
        endif()
    endforeach()
endfunction()
if(NOT MSVC AND (CHEETAH_RATELESS_ARCH_X86_64 OR _cr_x86_other OR _cr_multi_arch))
    set(_cr_asm_cfgs DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    foreach(_cr_cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
        string(TOUPPER "${_cr_cfg}" _cr_cfg_uc)
        list(APPEND _cr_asm_cfgs "${_cr_cfg_uc}")
    endforeach()
    list(REMOVE_DUPLICATES _cr_asm_cfgs)
    _cr_check_assembler_flags(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    foreach(_cr_cfg_uc IN LISTS _cr_asm_cfgs)
        _cr_check_assembler_flags("CMAKE_CXX_FLAGS + CMAKE_CXX_FLAGS_${_cr_cfg_uc}"
                                  "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_cr_cfg_uc}}")
    endforeach()
endif()

# Target-level form of the baseline flags (for target_compile_options on tests/bench/examples).
if(NOT (_cr_multi_arch AND APPLE AND NOT MSVC))
    set(CHEETAH_RATELESS_BASELINE_TARGET_FLAGS ${CHEETAH_RATELESS_BASELINE_FLAGS})
endif()

# ----------------------------------------------------------------------------
# Core Library Target: cheetah_rateless (exported as serval::serval & cheetah_rateless::cheetah_rateless)
# ----------------------------------------------------------------------------
add_library(cheetah_rateless STATIC)
add_library(cheetah_rateless::cheetah_rateless ALIAS cheetah_rateless)

add_library(serval INTERFACE)
add_library(serval::serval ALIAS serval)
target_link_libraries(serval INTERFACE cheetah_rateless)

target_compile_features(cheetah_rateless PUBLIC cxx_std_20)
set_target_properties(cheetah_rateless PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(cheetah_rateless
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
)

target_compile_definitions(cheetah_rateless PRIVATE ${CHEETAH_RATELESS_ISA_DEFINES})
# Test-only allocator instrumentation (detail::set_aligned_alloc_test_hooks) is compiled into the
# library only when tests are enabled; production builds keep allocations direct.
if(CHEETAH_RATELESS_BUILD_TESTS)
    target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_ENABLE_TEST_HOOKS=1)
endif()
target_compile_options(cheetah_rateless PRIVATE ${CHEETAH_RATELESS_COMMON_FLAGS})
target_link_libraries(cheetah_rateless PUBLIC Threads::Threads)

# ----------------------------------------------------------------------------
# Modular Helpers for Sub-Components (zero edits to CMakeLists.txt needed)
# ----------------------------------------------------------------------------
function(cheetah_rateless_add_sources)
    cmake_parse_arguments(ARG "" "ISA" "" ${ARGN})
    if(NOT ARG_ISA)
        set(ARG_ISA "BASELINE")
    endif()
    if(NOT ARG_UNPARSED_ARGUMENTS)
        return()
    endif()

    set(_isa_flags "")
    set(_isa_defs "")
    if(ARG_ISA STREQUAL "BASELINE")
        set(_isa_flags "${CHEETAH_RATELESS_BASELINE_FLAGS}")
    elseif(ARG_ISA STREQUAL "NEON")
        if(NOT CHEETAH_RATELESS_ARCH_ARM64)
            return()
        endif()
        set(_isa_flags "${CHEETAH_RATELESS_NEON_FLAGS}")
        set(_isa_defs "CHEETAH_RATELESS_TU_NEON=1")
        if(CHEETAH_RATELESS_NEON_TARGET_SPECIFIC)
            list(APPEND _isa_defs "CHEETAH_RATELESS_NEON_TARGET_SPECIFIC=1")
        endif()
    elseif(ARG_ISA STREQUAL "SSSE3")
        if(NOT CHEETAH_RATELESS_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${CHEETAH_RATELESS_SSSE3_FLAGS}")
        set(_isa_defs "CHEETAH_RATELESS_TU_SSSE3=1")
    elseif(ARG_ISA STREQUAL "AVX128")
        if(NOT CHEETAH_RATELESS_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${CHEETAH_RATELESS_AVX128_FLAGS}")
        set(_isa_defs "CHEETAH_RATELESS_TU_AVX128=1")
    elseif(ARG_ISA STREQUAL "AVX2")
        if(NOT CHEETAH_RATELESS_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${CHEETAH_RATELESS_AVX2_FLAGS}")
        set(_isa_defs "CHEETAH_RATELESS_TU_AVX2=1")
    elseif(ARG_ISA STREQUAL "AVX2_GFNI")
        if(NOT CHEETAH_RATELESS_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${CHEETAH_RATELESS_AVX2_GFNI_FLAGS}")
        set(_isa_defs "CHEETAH_RATELESS_TU_AVX2_GFNI=1;CHEETAH_ENABLE_GFNI=1")
    elseif(ARG_ISA STREQUAL "AVX512")
        if(NOT CHEETAH_RATELESS_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${CHEETAH_RATELESS_AVX512_FLAGS}")
        set(_isa_defs "CHEETAH_RATELESS_TU_AVX512=1")
    elseif(ARG_ISA STREQUAL "AVX512_GFNI")
        if(NOT CHEETAH_RATELESS_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${CHEETAH_RATELESS_AVX512_GFNI_FLAGS}")
        set(_isa_defs "CHEETAH_RATELESS_TU_AVX512_GFNI=1;CHEETAH_ENABLE_GFNI=1")
    else()
        message(FATAL_ERROR "cheetah_rateless_add_sources: unknown ISA '${ARG_ISA}' (expected BASELINE, NEON, SSSE3, AVX128, AVX2, AVX2_GFNI, AVX512, or AVX512_GFNI)")
    endif()

    target_sources(cheetah_rateless PRIVATE ${ARG_UNPARSED_ARGUMENTS})
    if(_isa_flags)
        set_source_files_properties(${ARG_UNPARSED_ARGUMENTS} PROPERTIES
            COMPILE_OPTIONS "${_isa_flags}"
        )
    endif()
    if(_isa_defs)
        set_source_files_properties(${ARG_UNPARSED_ARGUMENTS} PROPERTIES
            COMPILE_DEFINITIONS "${_isa_defs}"
        )
    endif()
endfunction()

function(cheetah_rateless_add_test target_name)
    if(NOT (CHEETAH_RATELESS_BUILD_TESTS AND BUILD_TESTING))
        return()
    endif()
    add_executable(${target_name} ${ARGN})
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(${target_name}
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    )
    target_compile_definitions(${target_name} PRIVATE ${CHEETAH_RATELESS_ISA_DEFINES})
    target_compile_options(${target_name} PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
    )
    target_compile_definitions(${target_name} PRIVATE CHEETAH_RATELESS_ENABLE_TEST_HOOKS=1)
    target_link_libraries(${target_name} PRIVATE cheetah_rateless)
    add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

function(cheetah_rateless_add_bench target_name)
    if(NOT CHEETAH_RATELESS_BUILD_BENCHMARKS)
        return()
    endif()
    add_executable(${target_name} ${ARGN})
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(${target_name}
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    )
    target_compile_definitions(${target_name} PRIVATE ${CHEETAH_RATELESS_ISA_DEFINES})
    target_compile_options(${target_name} PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
    )
    target_link_libraries(${target_name} PRIVATE serval::serval)
endfunction()

function(cheetah_rateless_add_example target_name)
    if(NOT CHEETAH_RATELESS_BUILD_EXAMPLES)
        return()
    endif()
    add_executable(${target_name} ${ARGN})
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_compile_options(${target_name} PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
    )
    target_link_libraries(${target_name} PRIVATE serval::serval)
endfunction()

# ----------------------------------------------------------------------------
# Foundation Sources (arch-tower)
# ----------------------------------------------------------------------------
cheetah_rateless_add_sources(ISA BASELINE
    src/workspace.cpp
    src/cheetah_rateless_cpu.cpp
    src/internal/core/tower_tables.cpp
    src/internal/core/fwht_scalar.cpp
)

if(CHEETAH_RATELESS_ARCH_X86_64)
    cheetah_rateless_add_sources(ISA AVX2
        src/internal/core/fwht_avx2.cpp
    )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/core/fwht_avx512.cpp")
        cheetah_rateless_add_sources(ISA AVX512
            src/internal/core/fwht_avx512.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_FWHT_AVX512=1)
        list(APPEND CHEETAH_RATELESS_ISA_DEFINES CHEETAH_RATELESS_HAS_FWHT_AVX512=1)
    endif()
endif()

cheetah_rateless_add_test(test_tower_fwht tests/test_tower_fwht.cpp)
if(TARGET test_tower_fwht)
    target_compile_definitions(test_tower_fwht PRIVATE
        CHEETAH_RATELESS_CMAKE_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        CHEETAH_RATELESS_CMAKE_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        CHEETAH_RATELESS_CMAKE_VERSION_PATCH=${PROJECT_VERSION_PATCH}
        CHEETAH_RATELESS_CMAKE_VERSION_STR="${PROJECT_VERSION}"
    )
endif()

# Namespace coexistence (primary `serval`; legacy `cheetah` alias guarded by CHEETAH_RS_H /
# SERVAL_NO_CHEETAH_ALIAS). The live catid/cheetah check runs only when its include dir is given.
cheetah_rateless_add_test(test_namespace_coexistence tests/test_namespace_coexistence.cpp)
set(SERVAL_CHEETAH_INCLUDE_DIR "" CACHE PATH
    "Optional directory containing catid/cheetah's cheetah.hpp for the live namespace coexistence test")
if(SERVAL_CHEETAH_INCLUDE_DIR AND EXISTS "${SERVAL_CHEETAH_INCLUDE_DIR}/cheetah.hpp")
    cheetah_rateless_add_test(test_cheetah_coexistence tests/test_cheetah_coexistence.cpp)
    if(TARGET test_cheetah_coexistence)
        target_include_directories(test_cheetah_coexistence SYSTEM PRIVATE "${SERVAL_CHEETAH_INCLUDE_DIR}")
        # catid/cheetah's C++ header uses exceptions; enable them for this consumer TU only.
        if(MSVC)
            target_compile_options(test_cheetah_coexistence PRIVATE /EHsc)
        else()
            target_compile_options(test_cheetah_coexistence PRIVATE -fexceptions)
        endif()
    endif()
endif()

# ----------------------------------------------------------------------------
# Optional Modular Sub-Components
# ----------------------------------------------------------------------------
include(cmake/kernels.cmake OPTIONAL)
include(cmake/poly_trees.cmake OPTIONAL)
include(cmake/fountain.cmake OPTIONAL)
include(cmake/stream.cmake OPTIONAL)

# Determine which optional codec modules actually registered their implementations
# into `cheetah_rateless` (avoids registering consumers on partial source trees).
get_target_property(_cr_lib_sources cheetah_rateless SOURCES)
set(_cr_has_fountain_impl OFF)
set(_cr_has_stream_impl OFF)
if(_cr_lib_sources)
    string(JOIN ";" _cr_lib_sources_str ${_cr_lib_sources})
    if(_cr_lib_sources_str MATCHES "fountain_encoder\\.cpp" AND
       _cr_lib_sources_str MATCHES "fountain_decoder\\.cpp")
        set(_cr_has_fountain_impl ON)
    endif()
    if(_cr_lib_sources_str MATCHES "stream_encoder\\.cpp" AND
       _cr_lib_sources_str MATCHES "stream_decoder\\.cpp")
        set(_cr_has_stream_impl ON)
    endif()
endif()

# The C ABI wraps both codecs: include it only when both implementations are registered.
if(_cr_has_fountain_impl AND _cr_has_stream_impl)
    include(cmake/c_api.cmake OPTIONAL)
elseif(SERVAL_BUILD_PYTHON_EXAMPLES OR SERVAL_BUILD_RUST_EXAMPLES OR SERVAL_BUILD_GO_EXAMPLES)
    message(FATAL_ERROR "SERVAL_BUILD_{PYTHON,RUST,GO}_EXAMPLES requires both fountain and stream codecs and cmake/c_api.cmake")
endif()
include(cmake/bench.cmake OPTIONAL)
include(cmake/fuzz.cmake OPTIONAL)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_adversarial_api.cpp" AND
   _cr_has_fountain_impl AND _cr_has_stream_impl)
    cheetah_rateless_add_test(test_adversarial_api tests/test_adversarial_api.cpp)
endif()

# ----------------------------------------------------------------------------
# Optional Usage Examples (public API only)
# ----------------------------------------------------------------------------
if(CHEETAH_RATELESS_BUILD_EXAMPLES)
    if(_cr_has_fountain_impl)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/fountain_example.cpp")
            cheetah_rateless_add_example(fountain_example examples/fountain_example.cpp)
        endif()
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/multithreaded_example.cpp")
            cheetah_rateless_add_example(multithreaded_example examples/multithreaded_example.cpp)
        endif()
    endif()
    if(_cr_has_stream_impl)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/stream_example.cpp")
            cheetah_rateless_add_example(stream_example examples/stream_example.cpp)
        endif()
    endif()
endif()

# ----------------------------------------------------------------------------
# Optional Isolated Competitor Benchmark Harness (-DSERVAL_BUILD_COMPETITORS=ON)
# ----------------------------------------------------------------------------
if(SERVAL_BUILD_COMPETITORS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/competitors/CMakeLists.txt")
    enable_language(C)
    add_subdirectory(bench/competitors)
endif()

# ----------------------------------------------------------------------------
# Install / Export / pkg-config (mirroring cheetah/CMakeLists.txt)
# ----------------------------------------------------------------------------
if(CHEETAH_RATELESS_INSTALL)
    install(TARGETS cheetah_rateless
        EXPORT cheetah_ratelessTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(TARGETS serval cheetah_rateless
        EXPORT servalTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(FILES
        include/cheetah_rateless.hpp
        include/serval.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(FILES
        License.md
        DESTINATION ${CMAKE_INSTALL_DOCDIR}
    )
    # Single header-install rule: serval_c.h only with the C ABI targets (#423), and the
    # serval/{fountain,stream}.hpp forwarding shims only when the codec is registered.
    set(_cr_hdr_patterns PATTERN "*.hpp")
    if(TARGET serval_c OR TARGET serval_shared)
        list(APPEND _cr_hdr_patterns PATTERN "*.h")
    endif()
    if(NOT _cr_has_fountain_impl)
        list(APPEND _cr_hdr_patterns PATTERN "fountain.hpp" EXCLUDE)
    endif()
    if(NOT _cr_has_stream_impl)
        list(APPEND _cr_hdr_patterns PATTERN "stream.hpp" EXCLUDE)
    endif()
    install(DIRECTORY
        include/cheetah_rateless
        include/serval
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING
            ${_cr_hdr_patterns}
    )
    # Package-config destination: keep it prefix-relative when LIBDIR is absolute but INCLUDEDIR
    # is relative, so exported targets resolve _IMPORT_PREFIX at `cmake --install --prefix` time
    # instead of baking the configure-time prefix into the include directories.
    set(_cr_cmake_pkg_base "${CMAKE_INSTALL_LIBDIR}/cmake")
    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}" AND NOT IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        if(IS_ABSOLUTE "${CMAKE_INSTALL_DATADIR}")
            set(_cr_cmake_pkg_base "share/cmake")
        else()
            set(_cr_cmake_pkg_base "${CMAKE_INSTALL_DATADIR}/cmake")
        endif()
    endif()
    install(EXPORT cheetah_ratelessTargets
        FILE cheetah_ratelessTargets.cmake
        NAMESPACE cheetah_rateless::
        DESTINATION ${_cr_cmake_pkg_base}/cheetah_rateless
    )
    install(EXPORT servalTargets
        FILE servalTargets.cmake
        NAMESPACE serval::
        DESTINATION ${_cr_cmake_pkg_base}/serval
    )
    configure_package_config_file(
        cmake/cheetah_ratelessConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/cheetah_ratelessConfig.cmake
        INSTALL_DESTINATION ${_cr_cmake_pkg_base}/cheetah_rateless
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/cheetah_ratelessConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/cheetah_ratelessConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/cheetah_ratelessConfigVersion.cmake
        DESTINATION ${_cr_cmake_pkg_base}/cheetah_rateless
    )
    configure_package_config_file(
        cmake/servalConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/servalConfig.cmake
        INSTALL_DESTINATION ${_cr_cmake_pkg_base}/serval
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/servalConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/servalConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/servalConfigVersion.cmake
        DESTINATION ${_cr_cmake_pkg_base}/serval
    )

    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        set(CHEETAH_RATELESS_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(CHEETAH_RATELESS_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    else()
        file(RELATIVE_PATH _cr_pc_rel_prefix "/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/")
        string(REGEX REPLACE "/$" "" _cr_pc_rel_prefix "${_cr_pc_rel_prefix}")
        set(CHEETAH_RATELESS_PC_PREFIX "\${pcfiledir}/${_cr_pc_rel_prefix}")
        set(CHEETAH_RATELESS_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(CHEETAH_RATELESS_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
    else()
        set(CHEETAH_RATELESS_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    endif()

    set(_cr_pc_private_list "")
    if(NOT MSVC)
        set(_cr_pc_has_cxx_rt FALSE)
        foreach(_imp_lib IN LISTS CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
            if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+|c\\+\\+abi|supc\\+\\+|m|pthread|atomic)$")
                list(APPEND _cr_pc_private_list "-l${_imp_lib}")
                if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+)$")
                    set(_cr_pc_has_cxx_rt TRUE)
                endif()
            endif()
        endforeach()
        if(NOT _cr_pc_has_cxx_rt)
            if(APPLE)
                list(APPEND _cr_pc_private_list "-lc++")
            elseif(UNIX OR MINGW)
                list(APPEND _cr_pc_private_list "-lstdc++")
            endif()
        endif()
        if(CMAKE_THREAD_LIBS_INIT)
            list(APPEND _cr_pc_private_list "${CMAKE_THREAD_LIBS_INIT}")
        elseif(UNIX AND NOT APPLE)
            list(FIND _cr_pc_private_list "-lpthread" _cr_has_pthread)
            if(_cr_has_pthread LESS 0)
                list(APPEND _cr_pc_private_list "-lpthread")
            endif()
        endif()
        if((UNIX AND NOT APPLE) OR MINGW)
            list(APPEND _cr_pc_private_list "-lm")
        endif()
        list(REMOVE_DUPLICATES _cr_pc_private_list)
    endif()
    string(JOIN " " CHEETAH_RATELESS_PC_LIBS_PRIVATE ${_cr_pc_private_list})

    configure_file(
        cmake/cheetah_rateless.pc.in
        ${CMAKE_CURRENT_BINARY_DIR}/cheetah_rateless.pc
        @ONLY
    )
    configure_file(
        cmake/serval.pc.in
        ${CMAKE_CURRENT_BINARY_DIR}/serval.pc
        @ONLY
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/cheetah_rateless.pc
        ${CMAKE_CURRENT_BINARY_DIR}/serval.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
    )
endif()
