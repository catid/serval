cmake_minimum_required(VERSION 3.22)

project(cheetah_rateless
    VERSION 0.1.0
    DESCRIPTION "Serval: Zero-Delay Causal Sliding-Window Streaming Erasure Coding"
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
set(SERVAL_PGO_MODE "OFF" CACHE STRING
    "Deterministic Multi-ISA -fno-lto PGO mode: OFF, GENERATE (or GEN), or USE")
set_property(CACHE SERVAL_PGO_MODE PROPERTY STRINGS OFF GENERATE GEN USE)
set(SERVAL_PGO_DIR "${CMAKE_BINARY_DIR}/pgo_data" CACHE PATH
    "Directory for GCC .gcda or Clang .profraw/merged.profdata PGO profiles")
set(SERVAL_PGO_PROFILE "" CACHE FILEPATH
    "Optional explicit Clang .profdata file for SERVAL_PGO_MODE=USE (defaults to ${SERVAL_PGO_DIR}/merged.profdata)")
option(SERVAL_PGO_EXCLUDE_ZMM_LEAVES
       "Exclude AVX-512 / AVX-512+GFNI ZMM leaf TUs from PGO instrumentation/use (prevents PGO ZMM stack spills)" ON)
option(SERVAL_BUILD_PGO_TRAIN
       "Build the deterministic multi-ISA PGO trainer (tools/pgo_train_serval.cpp)" OFF)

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
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # clang-cl: per-TU /clang:-march=... overrides any inherited /arch: switch cleanly;
        # keep the unused-argument diagnostic non-fatal under /WX (P1-B3).
        list(APPEND CHEETAH_RATELESS_COMMON_FLAGS -Wno-error=unused-command-line-argument)
    endif()
    list(APPEND CHEETAH_RATELESS_COMMON_FLAGS $<$<NOT:$<CONFIG:Debug>>:/O2>)
else()
    set(CHEETAH_RATELESS_COMMON_FLAGS
        -Wall
        -Wextra
        -fno-exceptions
        -fno-rtti
        -fno-lto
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
set(CHEETAH_RATELESS_NEON_SHA3_FLAGS "")
set(_cr_enable_arm64_sha3 FALSE)
set(CHEETAH_RATELESS_SSSE3_FLAGS "")
set(CHEETAH_RATELESS_AVX128_FLAGS "")
set(CHEETAH_RATELESS_AVX2_FLAGS "")
set(CHEETAH_RATELESS_AVX2_GFNI_FLAGS "")
set(CHEETAH_RATELESS_AVX512_FLAGS "")
set(CHEETAH_RATELESS_AVX512_GFNI_FLAGS "")
set(CHEETAH_RATELESS_ISA_DEFINES "")

# Strict baseline x86-64 (SSE2 only) GCC/Clang flags: zero AVX/AVX2/AVX-512/GFNI/SSSE3/PCLMUL/
# BMI/POPCNT/MOVBE/AES/VAES/SHA/ADX/RDRND/RDSEED. Shared by single-arch, macOS universal, and C targets.
set(_cr_x86_baseline_common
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

# Derive compiler-specific strict baseline flags BEFORE architecture wrapping so C and C++
# compilers (e.g. mixed CXX=g++/CC=clang, CXX=clang++/CC=gcc, clang-cl/MSVC, _cr_x86_other,
# and Apple universal SHELL:-Xarch_*) each get exact flags for their own compiler ID.
function(_cr_compute_baseline_flags compiler_id out_src_var out_tgt_var)
    set(_x86 ${_cr_x86_baseline_common})
    if(compiler_id STREQUAL "GNU")
        # GCC's -msse2avx (e.g. via inherited CFLAGS/CXXFLAGS) VEX-encodes legacy SSE without
        # defining __AVX__, bypassing the source guards: cancel it explicitly (GCC-only option).
        list(APPEND _x86 -mno-sse2avx)
    endif()
    set(_src "")
    set(_tgt "")
    if(CHEETAH_RATELESS_ARCH_X86_64)
        if(MSVC AND NOT compiler_id MATCHES "Clang")
            set(_src "")
            set(_tgt "")
        elseif(MSVC)
            # clang-cl: forward every GNU-style option through /clang: (no /arch, no -mtune),
            # and keep inherited /arch unused-argument diagnostics non-fatal under /WX (P1-B3).
            list(REMOVE_ITEM _x86 "-mtune=generic")
            foreach(_f IN LISTS _x86)
                list(APPEND _src "/clang:${_f}")
            endforeach()
            list(APPEND _src -Wno-error=unused-command-line-argument)
            set(_tgt ${_src})
        else()
            set(_src ${_x86})
            set(_tgt ${_x86})
        endif()
    elseif(CHEETAH_RATELESS_ARCH_ARM64)
        if(MSVC)
            if(compiler_id MATCHES "Clang")
                set(_src /clang:-march=armv8-a -Wno-error=unused-command-line-argument)
            else()
                set(_src /arch:armv8.0)
            endif()
        elseif(APPLE)
            # AppleClang defaults to -mcpu=apple-m1 (ARMv8.5-A + SHA3 + Crypto + LSE);
            # -mcpu=generic must precede -march=armv8-a to enforce strict ARMv8.0-A baseline.
            set(_src -mcpu=generic -march=armv8-a)
        else()
            set(_src -march=armv8-a)
        endif()
        set(_tgt ${_src})
    elseif(_cr_x86_other AND NOT MSVC)
        set(_src ${_x86})
        list(REMOVE_ITEM _src -march=x86-64 -mtune=generic)
        set(_tgt ${_src})
    elseif(_cr_multi_arch AND APPLE AND NOT MSVC)
        # macOS universal (e.g. x86_64;arm64): per-source COMPILE_OPTIONS are not de-duplicated,
        # so plain `-Xarch_<a> <flag>` pairs are used there; target-level options ARE de-duplicated,
        # so they use `SHELL:` groups.
        foreach(_osx_arch IN LISTS CMAKE_OSX_ARCHITECTURES)
            string(TOLOWER "${_osx_arch}" _osx_arch_lc)
            if(_osx_arch_lc MATCHES "^(x86_64|x86_64h)$")
                foreach(_f IN LISTS _x86)
                    list(APPEND _src "-Xarch_${_osx_arch}" "${_f}")
                    list(APPEND _tgt "SHELL:-Xarch_${_osx_arch} ${_f}")
                endforeach()
            elseif(_osx_arch_lc MATCHES "^(arm64|arm64e)$")
                list(APPEND _src "-Xarch_${_osx_arch}" "-mcpu=generic" "-Xarch_${_osx_arch}" "-march=armv8-a")
                list(APPEND _tgt "SHELL:-Xarch_${_osx_arch} -mcpu=generic -Xarch_${_osx_arch} -march=armv8-a")
            endif()
        endforeach()
        if(CMAKE_GENERATOR STREQUAL "Xcode")
            # Xcode compiles each slice separately, so every slice sees the other slices'
            # -Xarch_<arch> pairs, which Clang reports as unused command-line arguments.
            list(APPEND _src -Wno-unused-command-line-argument)
            list(APPEND _tgt -Wno-unused-command-line-argument)
        endif()
    endif()
    set(${out_src_var} "${_src}" PARENT_SCOPE)
    set(${out_tgt_var} "${_tgt}" PARENT_SCOPE)
endfunction()

_cr_compute_baseline_flags("${CMAKE_CXX_COMPILER_ID}"
    CHEETAH_RATELESS_BASELINE_FLAGS
    CHEETAH_RATELESS_BASELINE_TARGET_FLAGS
)

# Collect active compiler flag variables (C++ and C) across standard and custom configs,
# and tokenize Windows command-line switches cleanly (handling quotes, tabs, and backslashes).
function(_cr_collect_flag_vars out_var)
    set(_cfgs DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
        if(NOT "${_cfg}" STREQUAL "")
            string(TOUPPER "${_cfg}" _cfg_uc)
            list(APPEND _cfgs "${_cfg_uc}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _cfgs)
    set(_vars CMAKE_CXX_FLAGS CMAKE_C_FLAGS)
    foreach(_cfg_uc IN LISTS _cfgs)
        list(APPEND _vars "CMAKE_CXX_FLAGS_${_cfg_uc}" "CMAKE_C_FLAGS_${_cfg_uc}")
    endforeach()
    set(${out_var} "${_vars}" PARENT_SCOPE)
endfunction()

function(_cr_tokenize_windows_flags raw_flags out_toks)
    string(REPLACE "[" "_CR_LBR_" _s "${raw_flags}")
    string(REPLACE "]" "_CR_RBR_" _s "${_s}")
    string(REPLACE ";" "_CR_SEMI_" _s "${_s}")
    separate_arguments(_toks WINDOWS_COMMAND "${_s}")
    string(REPLACE "\\" "_CR_BSL_" _toks "${_toks}")
    set(${out_toks} "${_toks}" PARENT_SCOPE)
endfunction()

if(CHEETAH_RATELESS_ARCH_X86_64)
    list(APPEND CHEETAH_RATELESS_ISA_DEFINES CHEETAH_RATELESS_HAS_X86_SIMD=1)

    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Native MSVC x64 has no /arch:SSE2 override flag, so an inherited /arch:AVX* switch
        # would leak elevated ISA instructions into baseline and SSSE3 TUs: reject it outright (P1-B2).
        _cr_collect_flag_vars(_cr_msvc_flag_vars)
        get_directory_property(_cr_dir_copts COMPILE_OPTIONS)
        foreach(_cr_flags_var IN LISTS _cr_msvc_flag_vars)
            if(NOT "${${_cr_flags_var}}" STREQUAL "")
                _cr_tokenize_windows_flags("${${_cr_flags_var}}" _cr_win_toks)
                foreach(_cr_tok IN LISTS _cr_win_toks)
                    string(TOLOWER "${_cr_tok}" _cr_tok_lc)
                    if(_cr_tok_lc MATCHES "^[-/]arch:(.+)$" AND NOT CMAKE_MATCH_1 STREQUAL "sse2")
                        message(FATAL_ERROR
                            "${_cr_flags_var} contains '${_cr_tok}', which conflicts with the strict "
                            "SSE2 baseline of cheetah-rateless baseline/SSSE3 TUs under native MSVC x64; "
                            "remove the global /arch: switch (per-TU ISA flags are managed automatically)")
                    endif()
                endforeach()
            endif()
        endforeach()
        foreach(_cr_copt IN LISTS _cr_dir_copts)
            _cr_tokenize_windows_flags("${_cr_copt}" _cr_win_toks)
            foreach(_cr_tok IN LISTS _cr_win_toks)
                string(TOLOWER "${_cr_tok}" _cr_tok_lc)
                if(_cr_tok_lc MATCHES "^[-/]arch:(.+)$" AND NOT CMAKE_MATCH_1 STREQUAL "sse2")
                    message(FATAL_ERROR
                        "Directory COMPILE_OPTIONS contains '${_cr_tok}', which conflicts with the strict "
                        "SSE2 baseline of cheetah-rateless baseline/SSSE3 TUs under native MSVC x64; "
                        "remove the global /arch: switch (per-TU ISA flags are managed automatically)")
                endif()
            endforeach()
        endforeach()
        # Native MSVC: /arch selects only the ISA levels its intrinsics need.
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

        # Extensions never required by x86-64 SIMD leaf kernels (neutralize any explicitly
        # inherited -mbmi/-mbmi2/-mmovbe/-maes/-mlzcnt/-madx/... across all SIMD TUs; P1-B1).
        # Note: -mno-fma/-mno-f16c are applied on SSSE3/AVX128/AVX2 only because LLVM treats
        # AVX-512F as implying FMA+F16C (both already gated by CPUID in cheetah_rateless_cpu.cpp).
        set(_cr_x86_simd_neg
            -mno-bmi
            -mno-bmi2
            -mno-lzcnt
            -mno-movbe
            -mno-aes
            -mno-vaes
            -mno-sha
            -mno-adx
            -mno-rdrnd
            -mno-rdseed
            -mno-cx16
        )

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
            -mno-popcnt
            -mno-fma
            -mno-f16c
            ${_cr_x86_simd_neg}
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
            -mno-fma
            -mno-f16c
            ${_cr_x86_simd_neg}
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
            -mno-fma
            -mno-f16c
            ${_cr_x86_simd_neg}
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
            -mno-fma
            -mno-f16c
            ${_cr_x86_simd_neg}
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
            -mno-avx512vbmi
            -mno-avx512vbmi2
            ${_cr_x86_simd_neg}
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
            -mno-avx512vbmi
            -mno-avx512vbmi2
            ${_cr_x86_simd_neg}
        )
        if(CHEETAH_RATELESS_TUNE_FLAG)
            list(APPEND CHEETAH_RATELESS_AVX512_GFNI_FLAGS "${CHEETAH_RATELESS_TUNE_FLAG}")
        endif()
        # Upstream Clang < 19 (LLVM 18) runtime-unrolls already-vectorized SIMD intrinsic loops by 8x
        # (+7x remainder chain = 15 copies), inflating .text by +1.57 MB past the 4.60 MB budget.
        # Suppressing only runtime loop unrolling preserves compile-time SROA small-loop full unrolling
        # while keeping GCC and Clang >= 19 bit-identical.
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "19.0")
            foreach(_cr_isa SSSE3 AVX128 AVX2 AVX2_GFNI AVX512 AVX512_GFNI)
                list(APPEND CHEETAH_RATELESS_${_cr_isa}_FLAGS -mllvm -unroll-runtime=false)
            endforeach()
        endif()
        if(MSVC)
            # clang-cl: forward every GNU-style SIMD leaf option through /clang: (no /arch at all).
            # (BASELINE was already wrapped by _cr_compute_baseline_flags above.)
            foreach(_cr_isa SSSE3 AVX128 AVX2 AVX2_GFNI AVX512 AVX512_GFNI)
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
        # Tokenize Windows command lines properly so quoted ("/feature:lse"), tab-separated, and
        # mixed-case switches across all active configs and directory COMPILE_OPTIONS are caught (P1-B4).
        _cr_collect_flag_vars(_cr_flags_vars)
        get_directory_property(_cr_dir_copts COMPILE_OPTIONS)
        foreach(_cr_flags_var IN LISTS _cr_flags_vars)
            if(NOT "${${_cr_flags_var}}" STREQUAL "")
                _cr_tokenize_windows_flags("${${_cr_flags_var}}" _cr_win_toks)
                foreach(_cr_tok IN LISTS _cr_win_toks)
                    string(TOLOWER "${_cr_tok}" _cr_tok_lc)
                    if(_cr_tok_lc MATCHES "^[-/]feature:")
                        message(FATAL_ERROR
                            "${_cr_flags_var} contains ARM64 switch '${_cr_tok}', which conflicts "
                            "with the strict ARMv8.0 baseline of cheetah-rateless baseline TUs")
                    endif()
                endforeach()
            endif()
        endforeach()
        foreach(_cr_copt IN LISTS _cr_dir_copts)
            _cr_tokenize_windows_flags("${_cr_copt}" _cr_win_toks)
            foreach(_cr_tok IN LISTS _cr_win_toks)
                string(TOLOWER "${_cr_tok}" _cr_tok_lc)
                if(_cr_tok_lc MATCHES "^[-/]feature:")
                    message(FATAL_ERROR
                        "Directory COMPILE_OPTIONS contains ARM64 switch '${_cr_tok}', which conflicts "
                        "with the strict ARMv8.0 baseline of cheetah-rateless baseline TUs")
                endif()
            endforeach()
        endforeach()
    endif()
    # Portable NEON leaf TUs get the same strict ARMv8.0-A baseline (base ASIMD + vmull_p8), so an
    # inherited -march=armv8.2-a+dotprod/+sha3 cannot leak into portable objects.
    if(NOT CHEETAH_RATELESS_NEON_TARGET_SPECIFIC)
        set(CHEETAH_RATELESS_NEON_FLAGS ${CHEETAH_RATELESS_BASELINE_FLAGS})
        if(MSVC)
            if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                check_cxx_compiler_flag("/clang:-march=armv8-a+sha3" _cr_has_arm64_sha3)
                if(_cr_has_arm64_sha3)
                    set(_cr_enable_arm64_sha3 TRUE)
                    set(CHEETAH_RATELESS_NEON_SHA3_FLAGS
                        /clang:-march=armv8-a+sha3 -Wno-error=unused-command-line-argument)
                endif()
            endif()
        elseif(APPLE)
            check_cxx_compiler_flag("-mcpu=generic -march=armv8-a+sha3" _cr_has_arm64_sha3)
            if(_cr_has_arm64_sha3)
                set(_cr_enable_arm64_sha3 TRUE)
                set(CHEETAH_RATELESS_NEON_SHA3_FLAGS -mcpu=generic -march=armv8-a+sha3)
            endif()
        else()
            check_cxx_compiler_flag("-march=armv8-a+sha3" _cr_has_arm64_sha3)
            if(_cr_has_arm64_sha3)
                set(_cr_enable_arm64_sha3 TRUE)
                set(CHEETAH_RATELESS_NEON_SHA3_FLAGS -march=armv8-a+sha3)
            endif()
        endif()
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

# CHEETAH_RATELESS_BASELINE_TARGET_FLAGS is already computed alongside
# CHEETAH_RATELESS_BASELINE_FLAGS by _cr_compute_baseline_flags above.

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
# Test-only hooks (allocator instrumentation & stream_encoder_test_* friends) are compiled and
# exposed consistently across all in-tree TUs ONLY when tests are enabled; production (Hooks-OFF)
# builds keep zero test hooks everywhere, and $<BUILD_INTERFACE:...> never exports the macro to
# installed consumers (keeping PRIVATE literal for cmake/fuzz.cmake's COMPILE_DEFINITIONS strip).
if(CHEETAH_RATELESS_BUILD_TESTS)
    target_compile_definitions(cheetah_rateless
        PRIVATE CHEETAH_RATELESS_ENABLE_TEST_HOOKS=1
        INTERFACE $<BUILD_INTERFACE:CHEETAH_RATELESS_ENABLE_TEST_HOOKS=1>
    )
endif()
target_compile_options(cheetah_rateless PRIVATE ${CHEETAH_RATELESS_COMMON_FLAGS})
target_link_libraries(cheetah_rateless PUBLIC Threads::Threads)

# ----------------------------------------------------------------------------
# Modular Helpers for Sub-Components (zero edits to CMakeLists.txt needed)
# ----------------------------------------------------------------------------
set_property(GLOBAL PROPERTY _SERVAL_PGO_ALL_SOURCES "")
set_property(GLOBAL PROPERTY _SERVAL_PGO_AVX512_SOURCES "")

function(_serval_disable_ipo_all_configs target_name)
    if(NOT TARGET "${target_name}")
        return()
    endif()
    set_target_properties("${target_name}" PROPERTIES
        INTERPROCEDURAL_OPTIMIZATION OFF
        INTERPROCEDURAL_OPTIMIZATION_DEBUG OFF
        INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF
        INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO OFF
        INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL OFF
    )
endfunction()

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
    elseif(ARG_ISA STREQUAL "NEON_SHA3")
        if(NOT CHEETAH_RATELESS_ARCH_ARM64 OR NOT _cr_enable_arm64_sha3)
            return()
        endif()
        set(_isa_flags "${CHEETAH_RATELESS_NEON_SHA3_FLAGS}")
        set(_isa_defs "CHEETAH_RATELESS_TU_NEON_SHA3=1")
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
        message(FATAL_ERROR "cheetah_rateless_add_sources: unknown ISA '${ARG_ISA}' (expected BASELINE, NEON, NEON_SHA3, SSSE3, AVX128, AVX2, AVX2_GFNI, AVX512, or AVX512_GFNI)")
    endif()

    target_sources(cheetah_rateless PRIVATE ${ARG_UNPARSED_ARGUMENTS})
    set_property(GLOBAL APPEND PROPERTY _SERVAL_PGO_ALL_SOURCES ${ARG_UNPARSED_ARGUMENTS})
    if(ARG_ISA STREQUAL "AVX512" OR ARG_ISA STREQUAL "AVX512_GFNI")
        set_property(GLOBAL APPEND PROPERTY _SERVAL_PGO_AVX512_SOURCES ${ARG_UNPARSED_ARGUMENTS})
    endif()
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
elseif(CHEETAH_RATELESS_ARCH_ARM64)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/core/fwht_neon.cpp")
        cheetah_rateless_add_sources(ISA NEON
            src/internal/core/fwht_neon.cpp
        )
        target_compile_definitions(cheetah_rateless PRIVATE CHEETAH_RATELESS_HAS_FWHT_NEON=1)
        list(APPEND CHEETAH_RATELESS_ISA_DEFINES CHEETAH_RATELESS_HAS_FWHT_NEON=1)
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
# Serval v2 & Modularity Feature Switches (must precede optional module includes)
#   Serval is streaming-only; SERVAL_STREAM_ONLY is retained as a harmless ON
#   compatibility alias for downstream build scripts.
# ----------------------------------------------------------------------------
option(SERVAL_STREAM_ONLY "Streaming-only Serval (compatibility alias; always streaming-only)" ON)
option(SERVAL_ENABLE_EXPERIMENTAL_V2 "Enable experimental Serval v2 streaming profiles (T64)" OFF)

# ----------------------------------------------------------------------------
# Optional Modular Sub-Components
# ----------------------------------------------------------------------------
include(cmake/kernels.cmake OPTIONAL)
include(cmake/poly_trees.cmake OPTIONAL)
include(cmake/stream.cmake OPTIONAL)

# Determine which optional codec modules actually registered their implementations
# into `cheetah_rateless` (avoids registering consumers on partial source trees).
get_target_property(_cr_lib_sources cheetah_rateless SOURCES)
set(_cr_has_stream_impl OFF)
if(_cr_lib_sources)
    string(JOIN ";" _cr_lib_sources_str ${_cr_lib_sources})
    if(_cr_lib_sources_str MATCHES "stream_encoder\\.cpp" AND
       _cr_lib_sources_str MATCHES "stream_decoder\\.cpp")
        set(_cr_has_stream_impl ON)
    endif()
endif()

# The C ABI wraps v1 Mode 2 and unified v2 (R4/M2-DEC/T32/UEP + exp T64) streaming codecs (exact 101 exports).
if(_cr_has_stream_impl)
    include(cmake/c_api.cmake OPTIONAL)
elseif(SERVAL_BUILD_PYTHON_EXAMPLES OR SERVAL_BUILD_RUST_EXAMPLES OR SERVAL_BUILD_GO_EXAMPLES)
    message(FATAL_ERROR "SERVAL_BUILD_{PYTHON,RUST,GO}_EXAMPLES requires stream and cmake/c_api.cmake")
endif()
include(cmake/bench.cmake OPTIONAL)
include(cmake/fuzz.cmake OPTIONAL)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_adversarial_api.cpp" AND
   _cr_has_stream_impl)
    cheetah_rateless_add_test(test_adversarial_api tests/test_adversarial_api.cpp)
    # Hostile C ABI coverage (all serval_* streaming symbols) when the C ABI targets are registered.
    if(TARGET test_adversarial_api AND TARGET serval_c)
        get_target_property(_adv_libs test_adversarial_api LINK_LIBRARIES)
        if(_adv_libs)
            set_property(TARGET test_adversarial_api PROPERTY LINK_LIBRARIES serval_c ${_adv_libs})
        else()
            target_link_libraries(test_adversarial_api PRIVATE serval_c)
        endif()
        target_compile_definitions(test_adversarial_api PRIVATE SERVAL_ADVERSARIAL_HAS_C_ABI=1)
    endif()
endif()

# ----------------------------------------------------------------------------
# Optional Usage Examples (public API only)
# ----------------------------------------------------------------------------
if(CHEETAH_RATELESS_BUILD_EXAMPLES)
    if(_cr_has_stream_impl)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/stream_example.cpp")
            cheetah_rateless_add_example(stream_example examples/stream_example.cpp)
        endif()
    endif()
endif()

if(CHEETAH_RATELESS_BUILD_BENCHMARKS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/simulations/uep_eval/CMakeLists.txt")
    add_subdirectory(simulations/uep_eval)
endif()


# ----------------------------------------------------------------------------
# Deterministic Multi-ISA -fno-lto PGO Configuration & PGO Trainer Target
#   - Zero added compiler/linker flags when SERVAL_PGO_MODE=OFF (default).
#   - Strict -fno-lto per-TU ISA isolation; GCC 13 (.gcda + -dumpbase) vs
#     Clang 20 (.profraw / merged.profdata, zero GCC-only flags on Clang).
#   - Optional SERVAL_PGO_EXCLUDE_ZMM_LEAVES=ON excludes AVX-512 ZMM leaves.
# ----------------------------------------------------------------------------
string(TOUPPER "${SERVAL_PGO_MODE}" _serval_pgo_mode)
if(_serval_pgo_mode STREQUAL "GEN")
    set(_serval_pgo_mode "GENERATE")
endif()
if(NOT _serval_pgo_mode MATCHES "^(OFF|GENERATE|USE)$")
    message(FATAL_ERROR
        "Invalid SERVAL_PGO_MODE='${SERVAL_PGO_MODE}'; expected OFF, GENERATE (or GEN), or USE")
endif()

if((SERVAL_BUILD_PGO_TRAIN OR _serval_pgo_mode STREQUAL "GENERATE") AND
   TARGET serval_c AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/pgo_train_serval.cpp")
    add_executable(pgo_train_serval tools/pgo_train_serval.cpp)
    set_target_properties(pgo_train_serval PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_compile_definitions(pgo_train_serval PRIVATE
        ${CHEETAH_RATELESS_ISA_DEFINES}
        SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
    )
    target_compile_options(pgo_train_serval PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
    )
    target_link_libraries(pgo_train_serval PRIVATE serval::serval_c serval::serval)
endif()

# Unconditionally enforce per-TU ISA isolation (-fno-lto / IPO OFF) on all
# library and consumer targets regardless of SERVAL_PGO_MODE.
_serval_disable_ipo_all_configs(cheetah_rateless)
if(NOT MSVC)
    target_compile_options(cheetah_rateless PRIVATE -fno-lto)
endif()
foreach(_serval_no_ipo_tgt IN ITEMS serval_c serval_shared bench_rateless bench_serval_v2 pgo_train_serval)
    if(TARGET "${_serval_no_ipo_tgt}")
        _serval_disable_ipo_all_configs("${_serval_no_ipo_tgt}")
        if(NOT MSVC)
            target_compile_options("${_serval_no_ipo_tgt}" PRIVATE -fno-lto)
            target_link_options("${_serval_no_ipo_tgt}" PRIVATE -fno-lto)
        endif()
    endif()
endforeach()

if(NOT _serval_pgo_mode STREQUAL "OFF")
    get_property(_serval_is_multiconfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_serval_is_multiconfig)
        message(FATAL_ERROR
            "SERVAL_PGO_MODE=${_serval_pgo_mode} requires a single-config generator (e.g. Ninja or Unix Makefiles); "
            "multi-config generators share one SERVAL_PGO_DIR across configs and collide profile data")
    endif()

    set(_serval_pgo_is_gcc FALSE)
    set(_serval_pgo_is_clang FALSE)
    if(MSVC)
        message(FATAL_ERROR
            "SERVAL_PGO_MODE=${_serval_pgo_mode} is supported only with GCC or Clang (not MSVC/clang-cl)")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(_serval_pgo_is_gcc TRUE)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        set(_serval_pgo_is_clang TRUE)
    else()
        message(FATAL_ERROR
            "SERVAL_PGO_MODE=${_serval_pgo_mode} requires GCC or Clang (got CMAKE_CXX_COMPILER_ID='${CMAKE_CXX_COMPILER_ID}')")
    endif()

    set(_serval_pgo_dir "")
    if(NOT "${SERVAL_PGO_DIR}" STREQUAL "")
        set(_serval_pgo_dir "${SERVAL_PGO_DIR}")
        cmake_path(ABSOLUTE_PATH _serval_pgo_dir BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)
    endif()
    set(_serval_pgo_profile "")

    if(_serval_pgo_mode STREQUAL "GENERATE")
        if("${_serval_pgo_dir}" STREQUAL "")
            message(FATAL_ERROR
                "SERVAL_PGO_MODE=GENERATE requires -DSERVAL_PGO_DIR=<path>")
        endif()
        file(MAKE_DIRECTORY "${_serval_pgo_dir}")
    elseif(_serval_pgo_mode STREQUAL "USE")
        if(_serval_pgo_is_gcc)
            if("${_serval_pgo_dir}" STREQUAL "" OR NOT IS_DIRECTORY "${_serval_pgo_dir}")
                message(FATAL_ERROR
                    "SERVAL_PGO_MODE=USE (GCC) requires an existing -DSERVAL_PGO_DIR=<dir> containing .gcda files (got '${_serval_pgo_dir}')")
            endif()
            file(GLOB_RECURSE _serval_pgo_gcda_files CONFIGURE_DEPENDS "${_serval_pgo_dir}/*.gcda")
            if(NOT _serval_pgo_gcda_files)
                message(FATAL_ERROR
                    "SERVAL_PGO_MODE=USE (GCC): no .gcda profile files found in '${_serval_pgo_dir}'. "
                    "Run pgo_train_serval from a SERVAL_PGO_MODE=GENERATE build first.")
            endif()
        elseif(_serval_pgo_is_clang)
            if(NOT "${SERVAL_PGO_PROFILE}" STREQUAL "")
                set(_serval_pgo_profile "${SERVAL_PGO_PROFILE}")
                cmake_path(ABSOLUTE_PATH _serval_pgo_profile BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)
            elseif(NOT "${_serval_pgo_dir}" STREQUAL "")
                set(_serval_pgo_profile "${_serval_pgo_dir}/merged.profdata")
            else()
                message(FATAL_ERROR
                    "SERVAL_PGO_MODE=USE (Clang) requires -DSERVAL_PGO_DIR=<dir> (with merged.profdata) or -DSERVAL_PGO_PROFILE=<file.profdata>")
            endif()
            if(NOT EXISTS "${_serval_pgo_profile}" OR IS_DIRECTORY "${_serval_pgo_profile}")
                message(FATAL_ERROR
                    "SERVAL_PGO_MODE=USE (Clang): profile file not found: '${_serval_pgo_profile}'. "
                    "Merge raw profiles first with: llvm-profdata-20 merge -output=\"${_serval_pgo_profile}\" \"${_serval_pgo_dir}\"/*.profraw")
            endif()
        endif()
    endif()

    get_property(_serval_pgo_sources GLOBAL PROPERTY _SERVAL_PGO_ALL_SOURCES)
    if(_serval_pgo_sources)
        list(REMOVE_DUPLICATES _serval_pgo_sources)
    endif()
    if(NOT SERVAL_ENABLE_EXPERIMENTAL_V2)
        # Experimental-only TUs are unreachable when SERVAL_ENABLE_EXPERIMENTAL_V2=OFF
        # and are excluded from PGO instrumentation so GCC -Werror=missing-profile stays strict.
        list(REMOVE_ITEM _serval_pgo_sources
            src/internal/v2_stream/t64_stream.cpp
        )
    endif()
    if(SERVAL_PGO_EXCLUDE_ZMM_LEAVES)
        get_property(_serval_pgo_avx512_sources GLOBAL PROPERTY _SERVAL_PGO_AVX512_SOURCES)
        if(_serval_pgo_avx512_sources)
            list(REMOVE_ITEM _serval_pgo_sources ${_serval_pgo_avx512_sources})
        endif()
    endif()

    set(_serval_pgo_src_flags "")
    set(_serval_pgo_runtime_link_flags "")
    set(_serval_pgo_link_private_flags "")
    if(_serval_pgo_is_gcc)
        if(_serval_pgo_mode STREQUAL "GENERATE")
            set(_serval_pgo_src_flags
                "-fprofile-generate=${_serval_pgo_dir}"
                "-fprofile-update=atomic"
                "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
            )
            set(_serval_pgo_runtime_link_flags "-fprofile-generate=${_serval_pgo_dir}")
            set(_serval_pgo_link_private_flags "-fno-lto" "${_serval_pgo_runtime_link_flags}")
        else()
            set(_serval_pgo_src_flags
                "-fprofile-use=${_serval_pgo_dir}"
                "-fprofile-correction"
                "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
                "-Werror=missing-profile"
                "-Werror=coverage-mismatch"
            )
            set(_serval_pgo_link_private_flags "-fno-lto")
        endif()
    elseif(_serval_pgo_is_clang)
        if(_serval_pgo_mode STREQUAL "GENERATE")
            set(_serval_pgo_src_flags
                "-fprofile-instr-generate=${_serval_pgo_dir}/%p_%m.profraw"
                "-fprofile-update=atomic"
            )
            set(_serval_pgo_runtime_link_flags "-fprofile-instr-generate")
            set(_serval_pgo_link_private_flags "-fno-lto" "${_serval_pgo_runtime_link_flags}")
        else()
            set(_serval_pgo_src_flags
                "-fprofile-instr-use=${_serval_pgo_profile}"
                "-Werror=profile-instr-out-of-date"
            )
            set(_serval_pgo_link_private_flags "-fno-lto")
        endif()
    endif()

    # Scope source PGO flags strictly to cheetah_rateless (so test_stream compiling
    # stream_decoder.cpp with CHEETAH_STREAM_DECODER_TEST_DIAG=1 never clashes).
    set(_serval_pgo_genex_flags "")
    foreach(_pgo_f IN LISTS _serval_pgo_src_flags)
        list(APPEND _serval_pgo_genex_flags
            "$<$<STREQUAL:$<TARGET_PROPERTY:NAME>,cheetah_rateless>:${_pgo_f}>"
        )
    endforeach()

    if(_serval_pgo_is_gcc)
        foreach(_pgo_src IN LISTS _serval_pgo_sources)
            set_property(SOURCE "${_pgo_src}" APPEND PROPERTY COMPILE_OPTIONS
                ${_serval_pgo_genex_flags}
                "$<$<STREQUAL:$<TARGET_PROPERTY:NAME>,cheetah_rateless>:-dumpbase>"
                "$<$<STREQUAL:$<TARGET_PROPERTY:NAME>,cheetah_rateless>:${_pgo_src}>"
            )
            if(_serval_pgo_mode STREQUAL "USE")
                string(REPLACE "/" "#" _serval_gcda_rel "${_pgo_src}")
                set(_serval_gcda_file "${_serval_pgo_dir}/${_serval_gcda_rel}.gcda")
                if(NOT EXISTS "${_serval_gcda_file}")
                    message(FATAL_ERROR
                        "SERVAL_PGO_MODE=USE (GCC): missing required profile '${_serval_gcda_file}' for '${_pgo_src}'. "
                        "Run pgo_train_serval from a SERVAL_PGO_MODE=GENERATE build first.")
                endif()
                set_property(SOURCE "${_pgo_src}" APPEND PROPERTY
                    OBJECT_DEPENDS "${_serval_gcda_file}"
                )
            endif()
        endforeach()
    else()
        set_property(SOURCE ${_serval_pgo_sources} APPEND PROPERTY
            COMPILE_OPTIONS ${_serval_pgo_genex_flags}
        )
        if(_serval_pgo_mode STREQUAL "USE")
            set_property(SOURCE ${_serval_pgo_sources} APPEND PROPERTY
                OBJECT_DEPENDS "${_serval_pgo_profile}"
            )
        endif()
    endif()

    _serval_disable_ipo_all_configs(cheetah_rateless)
    target_compile_options(cheetah_rateless PRIVATE -fno-lto)
    if(_serval_pgo_mode STREQUAL "GENERATE")
        target_link_options(cheetah_rateless INTERFACE
            "$<BUILD_INTERFACE:${_serval_pgo_runtime_link_flags}>"
        )
    endif()
    foreach(_pgo_tgt IN ITEMS serval_c serval_shared bench_rateless bench_serval_v2 pgo_train_serval)
        if(TARGET "${_pgo_tgt}")
            _serval_disable_ipo_all_configs("${_pgo_tgt}")
            target_compile_options("${_pgo_tgt}" PRIVATE -fno-lto)
            if("${_pgo_tgt}" STREQUAL "serval_shared")
                target_link_options("${_pgo_tgt}" PRIVATE ${_serval_pgo_link_private_flags})
            else()
                target_link_options("${_pgo_tgt}" PRIVATE -fno-lto)
            endif()
        endif()
    endforeach()

    if(_serval_pgo_is_gcc)
        message(STATUS "Serval PGO: mode=${_serval_pgo_mode} compiler=GNU dir=${_serval_pgo_dir} exclude_zmm=${SERVAL_PGO_EXCLUDE_ZMM_LEAVES}")
    else()
        if(_serval_pgo_mode STREQUAL "GENERATE")
            message(STATUS "Serval PGO: mode=GENERATE compiler=Clang dir=${_serval_pgo_dir} exclude_zmm=${SERVAL_PGO_EXCLUDE_ZMM_LEAVES}")
        else()
            message(STATUS "Serval PGO: mode=USE compiler=Clang profile=${_serval_pgo_profile} exclude_zmm=${SERVAL_PGO_EXCLUDE_ZMM_LEAVES}")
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
    # Single header-install rule: serval_c.h only with the C ABI targets (#423), and
    # stream.hpp forwarding shims only when the stream codec is registered.
    set(_cr_hdr_patterns PATTERN "*.hpp")
    if(TARGET serval_c OR TARGET serval_shared)
        list(APPEND _cr_hdr_patterns PATTERN "*.h")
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
    # Package-config destination: keep it prefix-relative whenever LIBDIR escapes the prefix
    # via `..` (e.g. ../lib; even if INCLUDEDIR is absolute; R2-P1-1 / P1-B7), or when LIBDIR
    # is absolute while INCLUDEDIR is relative, so exported targets always resolve
    # _IMPORT_PREFIX cleanly at `cmake --install --prefix` time.
    set(_cr_libdir_norm "${CMAKE_INSTALL_LIBDIR}")
    if(NOT IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        cmake_path(NORMAL_PATH _cr_libdir_norm)
    endif()
    set(_cr_cmake_pkg_base "${CMAKE_INSTALL_LIBDIR}/cmake")
    if((IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}" AND NOT IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}") OR
       _cr_libdir_norm MATCHES "^\\.\\.(/|$)")
        set(_cr_datadir_norm "${CMAKE_INSTALL_DATADIR}")
        if(NOT IS_ABSOLUTE "${CMAKE_INSTALL_DATADIR}")
            cmake_path(NORMAL_PATH _cr_datadir_norm)
        endif()
        if(IS_ABSOLUTE "${CMAKE_INSTALL_DATADIR}" OR _cr_datadir_norm MATCHES "^\\.\\.(/|$)")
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

    function(_cr_pc_escape val out_var)
        string(REPLACE " " "\\ " _esc "${val}")
        string(REPLACE "#" "\\#" _esc "${_esc}")
        set(${out_var} "${_esc}" PARENT_SCOPE)
    endfunction()

    _cr_pc_escape("${CMAKE_INSTALL_LIBDIR}" _cr_libdir_esc)
    _cr_pc_escape("${CMAKE_INSTALL_INCLUDEDIR}" _cr_incdir_esc)
    set(_cr_pc_needs_install_prefix_patch FALSE)

    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
            _cr_pc_escape("${CMAKE_INSTALL_PREFIX}" CHEETAH_RATELESS_PC_PREFIX)
        else()
            # Mixed absolute LIBDIR + relative INCLUDEDIR: render from an immutable
            # per-config template at `cmake --install [--prefix ...]` time so relocated
            # installs (`cmake --install --prefix ...`) emit the effective install prefix
            # and even CMAKE_INSTALL_MODE=SYMLINK never mutates build-tree templates.
            set(CHEETAH_RATELESS_PC_PREFIX "@CHEETAH_RATELESS_EFFECTIVE_INSTALL_PREFIX@")
            set(_cr_pc_needs_install_prefix_patch TRUE)
        endif()
        set(CHEETAH_RATELESS_PC_LIBDIR "${_cr_libdir_esc}")
    else()
        if(_cr_libdir_norm MATCHES "^\\.\\.(/|$)")
            # Parent-relative LIBDIR (e.g. ../lib) escapes CMAKE_INSTALL_PREFIX, so
            # ${pcfiledir} cannot reconstruct the prefix leaf name; stamp the effective
            # install prefix at `cmake --install [--prefix ...]` time instead.
            set(CHEETAH_RATELESS_PC_PREFIX "@CHEETAH_RATELESS_EFFECTIVE_INSTALL_PREFIX@")
            set(_cr_pc_needs_install_prefix_patch TRUE)
        else()
            if(_cr_libdir_norm STREQUAL "." OR _cr_libdir_norm STREQUAL "")
                set(_cr_pc_rel_prefix "..")
            else()
                file(RELATIVE_PATH _cr_pc_rel_prefix "/${_cr_libdir_norm}/pkgconfig" "/")
                string(REGEX REPLACE "/$" "" _cr_pc_rel_prefix "${_cr_pc_rel_prefix}")
            endif()
            _cr_pc_escape("${_cr_pc_rel_prefix}" _cr_pc_rel_prefix_esc)
            set(CHEETAH_RATELESS_PC_PREFIX "\${pcfiledir}/${_cr_pc_rel_prefix_esc}")
        endif()
        set(CHEETAH_RATELESS_PC_LIBDIR "\${exec_prefix}/${_cr_libdir_esc}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(CHEETAH_RATELESS_PC_INCLUDEDIR "${_cr_incdir_esc}")
    else()
        set(CHEETAH_RATELESS_PC_INCLUDEDIR "\${prefix}/${_cr_incdir_esc}")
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

    # Use $<TARGET_LINKER_FILE_BASE_NAME:cheetah_rateless> via file(GENERATE) so
    # CMAKE_<CONFIG>_POSTFIX, <CONFIG>_POSTFIX, OUTPUT_NAME, and ARCHIVE_OUTPUT_NAME
    # are faithfully reflected in both cheetah_rateless.pc and serval.pc.
    set(_cr_core_lname "$<TARGET_LINKER_FILE_BASE_NAME:cheetah_rateless>")
    set(_cr_pc_content "prefix=${CHEETAH_RATELESS_PC_PREFIX}
exec_prefix=\${prefix}
libdir=${CHEETAH_RATELESS_PC_LIBDIR}
includedir=${CHEETAH_RATELESS_PC_INCLUDEDIR}

Name: cheetah_rateless
Description: Zero-Delay Causal Sliding-Window Streaming Erasure Coding
Version: ${PROJECT_VERSION}
URL: https://github.com/catid/serval
Libs: -L\${libdir} -l${_cr_core_lname}
Libs.private: ${CHEETAH_RATELESS_PC_LIBS_PRIVATE}
Cflags: -I\${includedir}
")
    set(_cr_serval_pc_content "prefix=${CHEETAH_RATELESS_PC_PREFIX}
exec_prefix=\${prefix}
libdir=${CHEETAH_RATELESS_PC_LIBDIR}
includedir=${CHEETAH_RATELESS_PC_INCLUDEDIR}

Name: serval
Description: Serval: Zero-Delay Causal Sliding-Window Streaming Erasure Coding
Version: ${PROJECT_VERSION}
URL: https://github.com/catid/serval
Libs: -L\${libdir} -l${_cr_core_lname}
Libs.private: ${CHEETAH_RATELESS_PC_LIBS_PRIVATE}
Cflags: -I\${includedir}
")

    # Reject whitespace or pkg-config metacharacters in installed library basenames at
    # end-of-directory configure (once all OUTPUT_NAME / <CONFIG>_POSTFIX properties settle).
    function(_cr_resolve_target_linker_basename tgt cfg out_var)
        get_target_property(_ttype ${tgt} TYPE)
        string(TOUPPER "${cfg}" _ucfg)
        set(_props "")
        if(_ttype STREQUAL "SHARED_LIBRARY" AND NOT WIN32)
            if(NOT _ucfg STREQUAL "")
                list(APPEND _props "LIBRARY_OUTPUT_NAME_${_ucfg}")
            endif()
            list(APPEND _props "LIBRARY_OUTPUT_NAME")
            if(NOT _ucfg STREQUAL "")
                list(APPEND _props "OUTPUT_NAME_${_ucfg}")
            endif()
            list(APPEND _props "OUTPUT_NAME")
        else()
            if(NOT _ucfg STREQUAL "")
                list(APPEND _props "ARCHIVE_OUTPUT_NAME_${_ucfg}")
            endif()
            list(APPEND _props "ARCHIVE_OUTPUT_NAME")
            if(NOT _ucfg STREQUAL "")
                list(APPEND _props "OUTPUT_NAME_${_ucfg}")
            endif()
            list(APPEND _props "OUTPUT_NAME")
        endif()
        set(_base "${tgt}")
        foreach(_prop IN LISTS _props)
            get_property(_prop_set TARGET ${tgt} PROPERTY ${_prop} SET)
            if(_prop_set)
                get_target_property(_val ${tgt} ${_prop})
                if(NOT _val STREQUAL "")
                    set(_base "${_val}")
                    break()
                endif()
            endif()
        endforeach()
        set(_pfx "")
        if(NOT _ucfg STREQUAL "")
            get_property(_pfx_set TARGET ${tgt} PROPERTY ${_ucfg}_POSTFIX SET)
            if(_pfx_set)
                get_target_property(_pfx ${tgt} ${_ucfg}_POSTFIX)
            endif()
        endif()
        set(${out_var} "${_base}${_pfx}" PARENT_SCOPE)
    endfunction()

    function(_cr_validate_pc_library_name tgt)
        get_property(_is_mc GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        if(_is_mc)
            set(_cfgs ${CMAKE_CONFIGURATION_TYPES})
        elseif(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
            set(_cfgs "${CMAKE_BUILD_TYPE}")
        else()
            set(_cfgs "")
        endif()
        if(NOT _cfgs)
            _cr_resolve_target_linker_basename(${tgt} "" _lname)
            if(_lname MATCHES "[ \t\r\n;#\"'\\\\]" OR (NOT _lname MATCHES "\\$<" AND _lname MATCHES "\\$"))
                message(FATAL_ERROR
                    "Installed target '${tgt}' has pkg-config linker basename '${_lname}' "
                    "containing whitespace or pkg-config metacharacters, which cannot be safely "
                    "emitted in -l<name>.")
            endif()
            return()
        endif()
        foreach(_cfg IN LISTS _cfgs)
            _cr_resolve_target_linker_basename(${tgt} "${_cfg}" _lname)
            if(_lname MATCHES "[ \t\r\n;#\"'\\\\]" OR (NOT _lname MATCHES "\\$<" AND _lname MATCHES "\\$"))
                message(FATAL_ERROR
                    "Installed target '${tgt}' (config '${_cfg}') has pkg-config linker basename "
                    "'${_lname}' containing whitespace or pkg-config metacharacters, which cannot "
                    "be safely emitted in -l<name>.")
            endif()
        endforeach()
    endfunction()

    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _cr_validate_pc_library_name cheetah_rateless)

    # Normalize install libdir and bind paths via CMake bracket literals inside generated
    # install scripts so Windows backslashes (e.g. C:\serval\lib), quotes, or ${...} never
    # trigger CMake parse/escape errors (R2-P1-3).
    file(TO_CMAKE_PATH "${CMAKE_INSTALL_LIBDIR}" _cr_libdir_cmake)
    file(TO_CMAKE_PATH "${CMAKE_CURRENT_BINARY_DIR}" _cr_bin_dir_cmake)

    if(_cr_pc_needs_install_prefix_patch)
        set(_cr_pc_tmpl "${_cr_bin_dir_cmake}/cheetah_rateless_$<CONFIG>.pc.in")
        set(_cr_serval_pc_tmpl "${_cr_bin_dir_cmake}/serval_$<CONFIG>.pc.in")
        file(GENERATE
            OUTPUT "${_cr_pc_tmpl}"
            CONTENT "${_cr_pc_content}"
            NEWLINE_STYLE LF
        )
        file(GENERATE
            OUTPUT "${_cr_serval_pc_tmpl}"
            CONTENT "${_cr_serval_pc_content}"
            NEWLINE_STYLE LF
        )
        set(_cr_pc_install_script "${CMAKE_CURRENT_BINARY_DIR}/cheetah_rateless_pc_install_$<CONFIG>.cmake")
        file(GENERATE
            OUTPUT "${_cr_pc_install_script}"
            CONTENT "set(_cr_inst_libdir [===[${_cr_libdir_cmake}]===])
set(_cr_stage_base [===[${_cr_bin_dir_cmake}/_cr_pc_stage_$<CONFIG>]===])
set(_cr_tmpl_core [===[${_cr_pc_tmpl}]===])
set(_cr_tmpl_serval [===[${_cr_serval_pc_tmpl}]===])
string(REPLACE \" \" \"\\\\ \" _cr_eff_prefix \"\${CMAKE_INSTALL_PREFIX}\")
string(REPLACE \"#\" \"\\\\#\" _cr_eff_prefix \"\${_cr_eff_prefix}\")
string(SHA256 _pfx_sha \"\${CMAKE_INSTALL_PREFIX}\")
string(SUBSTRING \"\${_pfx_sha}\" 0 12 _pfx_hash)
set(_stage_dir \"\${_cr_stage_base}_\${_pfx_hash}\")
file(MAKE_DIRECTORY \"\${_stage_dir}\")
if(IS_ABSOLUTE \"\${_cr_inst_libdir}\")
    set(_dest_dir \"\${_cr_inst_libdir}/pkgconfig\")
else()
    set(_dest_dir \"\${CMAKE_INSTALL_PREFIX}/\${_cr_inst_libdir}/pkgconfig\")
endif()
foreach(_idx 0 1)
    if(_idx EQUAL 0)
        set(_tmpl_path \"\${_cr_tmpl_core}\")
        set(_out_name \"cheetah_rateless.pc\")
    else()
        set(_tmpl_path \"\${_cr_tmpl_serval}\")
        set(_out_name \"serval.pc\")
    endif()
    file(READ \"\${_tmpl_path}\" _pc_txt)
    string(REPLACE \"@CHEETAH_RATELESS_EFFECTIVE_INSTALL_PREFIX@\" \"\${_cr_eff_prefix}\" _pc_txt \"\${_pc_txt}\")
    set(_stage_file \"\${_stage_dir}/\${_out_name}\")
    set(_need_write TRUE)
    if(EXISTS \"\${_stage_file}\")
        file(READ \"\${_stage_file}\" _old_txt)
        if(_old_txt STREQUAL _pc_txt)
            set(_need_write FALSE)
        endif()
    endif()
    if(_need_write)
        file(WRITE \"\${_stage_file}\" \"\${_pc_txt}\")
    endif()
    set(_dest_file \"\$ENV{DESTDIR}\${_dest_dir}/\${_out_name}\")
    if(EXISTS \"\${_dest_file}\" AND NOT IS_SYMLINK \"\${_dest_file}\")
        file(READ \"\${_dest_file}\" _dest_old_txt)
        if(NOT _dest_old_txt STREQUAL _pc_txt)
            file(REMOVE \"\${_dest_file}\")
        endif()
    endif()
    file(INSTALL DESTINATION \"\${_dest_dir}\" TYPE FILE FILES \"\${_stage_file}\")
endforeach()
"
            NEWLINE_STYLE LF
        )
        install(SCRIPT "${_cr_pc_install_script}")
    else()
        # Content-aware .pc install ensures sequential multi-config installs with matching
        # timestamps (e.g. Debug then Release with different postfixes) always overwrite
        # stale destination metadata cleanly (P1-B8).
        set(_cr_pc_gen "${_cr_bin_dir_cmake}/_cr_pc_$<CONFIG>/cheetah_rateless.pc")
        set(_cr_serval_pc_gen "${_cr_bin_dir_cmake}/_cr_pc_$<CONFIG>/serval.pc")
        file(GENERATE
            OUTPUT "${_cr_pc_gen}"
            CONTENT "${_cr_pc_content}"
            NEWLINE_STYLE LF
        )
        file(GENERATE
            OUTPUT "${_cr_serval_pc_gen}"
            CONTENT "${_cr_serval_pc_content}"
            NEWLINE_STYLE LF
        )
        set(_cr_pc_install_script "${CMAKE_CURRENT_BINARY_DIR}/cheetah_rateless_pc_install_$<CONFIG>.cmake")
        file(GENERATE
            OUTPUT "${_cr_pc_install_script}"
            CONTENT "set(_cr_inst_libdir [===[${_cr_libdir_cmake}]===])
set(_cr_src_core [===[${_cr_pc_gen}]===])
set(_cr_src_serval [===[${_cr_serval_pc_gen}]===])
if(IS_ABSOLUTE \"\${_cr_inst_libdir}\")
    set(_dest_dir \"\${_cr_inst_libdir}/pkgconfig\")
else()
    set(_dest_dir \"\${CMAKE_INSTALL_PREFIX}/\${_cr_inst_libdir}/pkgconfig\")
endif()
foreach(_idx 0 1)
    if(_idx EQUAL 0)
        set(_src_path \"\${_cr_src_core}\")
        set(_out_name \"cheetah_rateless.pc\")
    else()
        set(_src_path \"\${_cr_src_serval}\")
        set(_out_name \"serval.pc\")
    endif()
    file(READ \"\${_src_path}\" _pc_txt)
    set(_dest_file \"\$ENV{DESTDIR}\${_dest_dir}/\${_out_name}\")
    if(EXISTS \"\${_dest_file}\" AND NOT IS_SYMLINK \"\${_dest_file}\")
        file(READ \"\${_dest_file}\" _dest_old_txt)
        if(NOT _dest_old_txt STREQUAL _pc_txt)
            file(REMOVE \"\${_dest_file}\")
        endif()
    endif()
    file(INSTALL DESTINATION \"\${_dest_dir}\" TYPE FILE FILES \"\${_src_path}\")
endforeach()
"
            NEWLINE_STYLE LF
        )
        install(SCRIPT "${_cr_pc_install_script}")
    endif()
endif()
