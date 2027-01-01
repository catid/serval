cmake_minimum_required(VERSION 3.22)

project(serval
    VERSION 3.0.0
    DESCRIPTION "Serval: Zero-Delay Causal Sliding-Window Streaming Erasure Coding"
    LANGUAGES C CXX
)

include(CheckCXXCompilerFlag)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

if("${CMAKE_BUILD_TYPE}" STREQUAL "" AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(SERVAL_ARCH_WASM32 OFF)
set(_sv_native_default ON)
if((CMAKE_SYSTEM_PROCESSOR MATCHES "^wasm" OR EMSCRIPTEN) AND CMAKE_SIZEOF_VOID_P EQUAL 4)
    set(SERVAL_ARCH_WASM32 ON)
    set(_sv_native_default OFF)
    if(DEFINED SERVAL_ENABLE_WASM_SIMD128 AND NOT DEFINED SERVAL_WASM_SIMD128)
        set(SERVAL_WASM_SIMD128 "${SERVAL_ENABLE_WASM_SIMD128}" CACHE BOOL "Build the WebAssembly SIMD128 kernels" FORCE)
    endif()
    option(SERVAL_WASM_SIMD128 "Build the WebAssembly SIMD128 kernels" ON)
    option(SERVAL_WASM_RELAXED_SIMD "Enable opt-in WebAssembly Relaxed SIMD (-mrelaxed-simd) in SIMD128 leaf TUs" OFF)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _sv_cfg)
    if("${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_sv_cfg}}" MATCHES "(^|[ \t])-mno-simd128([ \t]|$)")
        set(SERVAL_WASM_SIMD128 OFF)
    endif()
endif()

option(SERVAL_BUILD_TESTS "Build Serval unit and verification tests" ${_sv_native_default})
option(SERVAL_BUILD_SHARED "Build shared library libserval.so.1" ${_sv_native_default})
set(_sv_default_16k OFF)
if(ANDROID)
    set(_sv_default_16k ON)
endif()
option(SERVAL_ANDROID_16K_PAGES "Align ELF LOAD segments to 16 KiB for Android 15+" ${_sv_default_16k})
option(SERVAL_BUILD_BENCHMARKS "Build Serval benchmarks" ${_sv_native_default})
option(SERVAL_BUILD_EXAMPLES "Build Serval usage examples" ${_sv_native_default})
option(SERVAL_BUILD_COMPETITORS "Build isolated competitor benchmark harness" OFF)
option(SERVAL_BUILD_UEP_EVAL "Build UEP evaluation and SFU benchmark drivers" OFF)
option(SERVAL_BUILD_FUZZERS "Build Clang libFuzzer targets" OFF)
set(SERVAL_FUZZ_SMOKE_RUNS "64" CACHE STRING "Number of runs per CTest fuzz smoke check")
set(SERVAL_FUZZ_COMPILE_FLAGS "" CACHE STRING "Optional custom compile flags for fuzzers")
set(SERVAL_FUZZ_LINK_FLAGS "" CACHE STRING "Optional custom link flags for fuzzers")
option(SERVAL_INSTALL "Enable CMake install targets" ON)
option(SERVAL_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

set(SERVAL_PGO_MODE "OFF" CACHE STRING
    "Deterministic Multi-ISA -fno-lto PGO mode: OFF, GENERATE (or GEN), or USE")
set_property(CACHE SERVAL_PGO_MODE PROPERTY STRINGS OFF GENERATE GEN USE)
set(SERVAL_PGO_DIR "${CMAKE_BINARY_DIR}/pgo_data" CACHE PATH
    "Directory for GCC .gcda or Clang .profraw/merged.profdata PGO profiles")
set(SERVAL_PGO_PROFILE "" CACHE FILEPATH
    "Optional explicit Clang .profdata file for SERVAL_PGO_MODE=USE")
option(SERVAL_PGO_EXCLUDE_ZMM_LEAVES
       "Exclude AVX-512 / AVX-512+GFNI ZMM leaf TUs from PGO instrumentation/use" ON)
option(SERVAL_BUILD_PGO_TRAIN
       "Build the deterministic multi-ISA PGO trainer (tools/pgo_train_serval.cpp)" OFF)

if(NOT BUILD_TESTING)
    set(SERVAL_BUILD_TESTS OFF)
endif()

string(TOUPPER "${SERVAL_PGO_MODE}" _serval_pgo_mode)
if(_serval_pgo_mode STREQUAL "GEN")
    set(_serval_pgo_mode "GENERATE")
endif()
if(NOT _serval_pgo_mode MATCHES "^(OFF|GENERATE|USE)$")
    message(FATAL_ERROR
        "Invalid SERVAL_PGO_MODE='${SERVAL_PGO_MODE}'; expected OFF, GENERATE (or GEN), or USE")
endif()

if(NOT SERVAL_ARCH_WASM32)
    find_package(Threads REQUIRED)
endif()

# ----------------------------------------------------------------------------
# Target Architecture Detection (respects CMAKE_OSX_ARCHITECTURES on Apple)
# ----------------------------------------------------------------------------
set(_sv_proc_raw "${CMAKE_SYSTEM_PROCESSOR}")
if(MSVC)
    if(CMAKE_GENERATOR MATCHES "Visual Studio" AND CMAKE_VS_PLATFORM_NAME)
        set(_sv_proc_raw "${CMAKE_VS_PLATFORM_NAME}")
    elseif(MSVC_CXX_ARCHITECTURE_ID)
        set(_sv_proc_raw "${MSVC_CXX_ARCHITECTURE_ID}")
    endif()
endif()
set(_sv_multi_arch OFF)
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _sv_osx_arch_count)
    if(_sv_osx_arch_count EQUAL 1)
        list(GET CMAKE_OSX_ARCHITECTURES 0 _sv_proc_raw)
    elseif(_sv_osx_arch_count GREATER 1)
        set(_sv_multi_arch ON)
    endif()
elseif(APPLE AND "${_sv_proc_raw}" STREQUAL "" AND CMAKE_SYSTEM_NAME MATCHES "^(iOS|tvOS|visionOS|watchOS)$")
    set(_sv_proc_raw "arm64")
endif()
string(TOLOWER "${_sv_proc_raw}" _sv_proc)
set(SERVAL_ARCH_X86_64 OFF)
set(SERVAL_ARCH_ARM64 OFF)
if(NOT _sv_multi_arch)
    if(_sv_proc MATCHES "^(x86_64|x86_64h|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(SERVAL_ARCH_X86_64 ON)
    elseif(_sv_proc MATCHES "^(aarch64|arm64|arm64e)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(SERVAL_ARCH_ARM64 ON)
    endif()
endif()

if(_sv_multi_arch)
    message(WARNING
        "serval: multi-arch CMAKE_OSX_ARCHITECTURES builds contain scalar kernels only; "
        "build each architecture separately and combine with lipo or an xcframework")
elseif(NOT MSVC AND NOT SERVAL_ARCH_X86_64 AND NOT SERVAL_ARCH_ARM64 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    if(NOT CMAKE_GENERATOR STREQUAL "Xcode")
        include(CheckCXXSourceCompiles)
        set(_sv_saved_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
        set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
        check_cxx_source_compiles("
            #if !defined(__aarch64__) || defined(__AARCH64EB__)
            #error not little-endian AArch64
            #endif
            int serval_probe(void) { return 0; }
        " _sv_target_is_aarch64)
        set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_sv_saved_try_type}")
        if(_sv_target_is_aarch64)
            set(SERVAL_ARCH_ARM64 ON)
        endif()
    endif()
endif()

if(NOT APPLE AND NOT WIN32 AND NOT MSVC)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND SERVAL_ARCH_ARM64)
        add_link_options("-Wl,-z,max-page-size=65536")
    elseif(ANDROID OR SERVAL_ANDROID_16K_PAGES)
        add_link_options("-Wl,-z,max-page-size=16384")
    endif()
endif()

set(_sv_x86_other OFF)
if(NOT _sv_multi_arch AND NOT SERVAL_ARCH_X86_64 AND NOT SERVAL_ARCH_WASM32 AND
   _sv_proc MATCHES "^(i[3-6]86|x86|x86_64|x86_64h|amd64|x64)$")
    set(_sv_x86_other ON)
endif()

# ----------------------------------------------------------------------------
# Respect User Optimization Levels (P1-11: never clobber explicit -O2 with -O3!)
# ----------------------------------------------------------------------------
if(NOT MSVC)
    if("${CMAKE_CXX_FLAGS}" MATCHES "(^|[ \t])-O([0-3sfastg]|z)([ \t]|$)")
        set(_sv_rel_cxx "${CMAKE_CXX_FLAGS_RELEASE}")
        string(REGEX REPLACE "(^|[ \t])-O3([ \t]|$)" " " _sv_rel_cxx "${_sv_rel_cxx}")
        string(STRIP "${_sv_rel_cxx}" _sv_rel_cxx)
        set(CMAKE_CXX_FLAGS_RELEASE "${_sv_rel_cxx}")
    endif()
    if("${CMAKE_C_FLAGS}" MATCHES "(^|[ \t])-O([0-3sfastg]|z)([ \t]|$)")
        set(_sv_rel_c "${CMAKE_C_FLAGS_RELEASE}")
        string(REGEX REPLACE "(^|[ \t])-O3([ \t]|$)" " " _sv_rel_c "${_sv_rel_c}")
        string(STRIP "${_sv_rel_c}" _sv_rel_c)
        set(CMAKE_C_FLAGS_RELEASE "${_sv_rel_c}")
    endif()
endif()

if(MSVC)
    set(SERVAL_COMMON_FLAGS /W4 /wd4324 /GR- /EHs-c-)
    if(SERVAL_WARNINGS_AS_ERRORS)
        list(APPEND SERVAL_COMMON_FLAGS /WX)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND SERVAL_COMMON_FLAGS -Wno-error=unused-command-line-argument)
    endif()
else()
    set(SERVAL_COMMON_FLAGS
        -Wall
        -Wextra
        -fno-exceptions
        -fno-rtti
        -fno-lto
    )
    if(SERVAL_WARNINGS_AS_ERRORS)
        list(APPEND SERVAL_COMMON_FLAGS -Werror)
    endif()
endif()

# ----------------------------------------------------------------------------
# Strict Per-TU ISA Isolation Flags (Independent C and C++ Baseline Computation!)
# ----------------------------------------------------------------------------
set(SERVAL_BASELINE_CXX_FLAGS "")
set(SERVAL_BASELINE_CXX_TARGET_FLAGS "")
set(SERVAL_BASELINE_C_FLAGS "")
set(SERVAL_BASELINE_C_TARGET_FLAGS "")
set(SERVAL_NEON_FLAGS "")
set(SERVAL_NEON_SHA3_FLAGS "")
set(_sv_enable_arm64_sha3 FALSE)
set(_sv_enable_arm64_pmull FALSE)
set(SERVAL_SSSE3_FLAGS "")
set(SERVAL_AVX128_FLAGS "")
set(SERVAL_AVX2_FLAGS "")
set(SERVAL_AVX2_GFNI_FLAGS "")
set(SERVAL_AVX512_FLAGS "")
set(SERVAL_AVX512_GFNI_FLAGS "")
set(SERVAL_ISA_DEFINES "")

set(_sv_x86_baseline_common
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

function(_serval_compute_baseline_flags compiler_id out_src_var out_tgt_var)
    set(_x86 ${_sv_x86_baseline_common})
    if(compiler_id STREQUAL "GNU")
        list(APPEND _x86 -mno-sse2avx)
    endif()
    set(_src "")
    set(_tgt "")
    if(SERVAL_ARCH_X86_64)
        if(MSVC AND NOT compiler_id MATCHES "Clang")
            set(_src "")
            set(_tgt "")
        elseif(MSVC)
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
    elseif(SERVAL_ARCH_ARM64)
        if(MSVC)
            if(compiler_id MATCHES "Clang")
                set(_src /clang:-march=armv8-a -Wno-error=unused-command-line-argument)
            else()
                set(_src /arch:armv8.0)
            endif()
        elseif(APPLE)
            set(_src -mcpu=generic -march=armv8-a)
        else()
            set(_src -march=armv8-a)
        endif()
        set(_tgt ${_src})
    elseif(SERVAL_ARCH_WASM32)
        set(_src -mno-simd128 -mno-relaxed-simd)
        # WASI wrappers can pass linker selection flags even for -c.
        set(_tgt ${_src} -Wno-unused-command-line-argument)
    elseif(_sv_x86_other AND NOT MSVC)
        set(_src ${_x86})
        list(REMOVE_ITEM _src -march=x86-64 -mtune=generic)
        set(_tgt ${_src})
    elseif(_sv_multi_arch AND APPLE AND NOT MSVC)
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
            list(APPEND _src -Wno-unused-command-line-argument)
            list(APPEND _tgt -Wno-unused-command-line-argument)
        endif()
    endif()
    set(${out_src_var} "${_src}" PARENT_SCOPE)
    set(${out_tgt_var} "${_tgt}" PARENT_SCOPE)
endfunction()

_serval_compute_baseline_flags("${CMAKE_CXX_COMPILER_ID}"
    SERVAL_BASELINE_CXX_FLAGS
    SERVAL_BASELINE_CXX_TARGET_FLAGS
)
_serval_compute_baseline_flags("${CMAKE_C_COMPILER_ID}"
    SERVAL_BASELINE_C_FLAGS
    SERVAL_BASELINE_C_TARGET_FLAGS
)

function(_serval_collect_flag_vars out_var)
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

function(_serval_tokenize_windows_flags raw_flags out_toks)
    string(REPLACE "[" "_SV_LBR_" _s "${raw_flags}")
    string(REPLACE "]" "_SV_RBR_" _s "${_s}")
    string(REPLACE ";" "_SV_SEMI_" _s "${_s}")
    separate_arguments(_toks WINDOWS_COMMAND "${_s}")
    string(REPLACE "\\" "_SV_BSL_" _toks "${_toks}")
    set(${out_toks} "${_toks}" PARENT_SCOPE)
endfunction()

if(SERVAL_ARCH_X86_64)
    list(APPEND SERVAL_ISA_DEFINES SERVAL_HAS_X86_SIMD=1)

    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        _serval_collect_flag_vars(_sv_msvc_flag_vars)
        get_directory_property(_sv_dir_copts COMPILE_OPTIONS)
        foreach(_sv_flags_var IN LISTS _sv_msvc_flag_vars)
            if(NOT "${${_sv_flags_var}}" STREQUAL "")
                _serval_tokenize_windows_flags("${${_sv_flags_var}}" _sv_win_toks)
                foreach(_sv_tok IN LISTS _sv_win_toks)
                    string(TOLOWER "${_sv_tok}" _sv_tok_lc)
                    if(_sv_tok_lc MATCHES "^[-/]arch:(.+)$" AND NOT CMAKE_MATCH_1 STREQUAL "sse2")
                        message(FATAL_ERROR
                            "${_sv_flags_var} contains '${_sv_tok}', which conflicts with strict SSE2 baseline TUs under native MSVC x64")
                    endif()
                endforeach()
            endif()
        endforeach()
        foreach(_sv_copt IN LISTS _sv_dir_copts)
            _serval_tokenize_windows_flags("${_sv_copt}" _sv_win_toks)
            foreach(_sv_tok IN LISTS _sv_win_toks)
                string(TOLOWER "${_sv_tok}" _sv_tok_lc)
                if(_sv_tok_lc MATCHES "^[-/]arch:(.+)$" AND NOT CMAKE_MATCH_1 STREQUAL "sse2")
                    message(FATAL_ERROR
                        "Directory COMPILE_OPTIONS contains '${_sv_tok}', which conflicts with strict SSE2 baseline TUs under native MSVC x64")
                endif()
            endforeach()
        endforeach()
        set(SERVAL_SSSE3_FLAGS "")
        set(SERVAL_AVX128_FLAGS /arch:AVX)
        set(SERVAL_AVX2_FLAGS /arch:AVX2)
        set(SERVAL_AVX2_GFNI_FLAGS /arch:AVX2)
        set(SERVAL_AVX512_FLAGS /arch:AVX512)
        set(SERVAL_AVX512_GFNI_FLAGS /arch:AVX512)
    else()
        set(SERVAL_TUNE_FLAG "")
        if(NOT MSVC)
            foreach(_tune znver5 znver4 znver3 generic)
                check_cxx_compiler_flag("-mtune=${_tune}" _sv_has_tune_${_tune})
                if(_sv_has_tune_${_tune})
                    set(SERVAL_TUNE_FLAG "-mtune=${_tune}")
                    break()
                endif()
            endforeach()
        endif()

        set(_sv_x86_simd_neg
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

        set(SERVAL_SSSE3_FLAGS
            -march=x86-64 -mssse3 -mno-pclmul
            -mno-sse4.1 -mno-sse4.2 -mno-avx -mno-avx2
            -mno-avx512f -mno-avx512vl -mno-avx512bw -mno-avx512dq -mno-avx512cd
            -mno-avx512vbmi -mno-avx512vbmi2 -mno-gfni -mno-pclmul -mno-vpclmulqdq
            -mno-popcnt -mno-fma -mno-f16c
            ${_sv_x86_simd_neg}
        )
        if(SERVAL_TUNE_FLAG)
            list(APPEND SERVAL_SSSE3_FLAGS "${SERVAL_TUNE_FLAG}")
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            list(APPEND SERVAL_SSSE3_FLAGS -mno-sse2avx)
        endif()

        set(SERVAL_AVX128_FLAGS
            -march=x86-64 -mavx -mssse3 -mno-pclmul -mprefer-vector-width=128
            -mno-avx2
            -mno-avx512f -mno-avx512vl -mno-avx512bw -mno-avx512dq -mno-avx512cd
            -mno-avx512vbmi -mno-avx512vbmi2 -mno-gfni -mno-pclmul -mno-vpclmulqdq
            -mno-fma -mno-f16c
            ${_sv_x86_simd_neg}
        )
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            list(APPEND SERVAL_AVX128_FLAGS -fno-tree-loop-vectorize -fno-tree-slp-vectorize -falign-functions=64 -falign-loops=32)
            list(APPEND SERVAL_SSSE3_FLAGS -falign-functions=64 -falign-loops=32)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            list(APPEND SERVAL_AVX128_FLAGS -fno-vectorize -fno-slp-vectorize -falign-functions=64 -falign-loops=32)
            list(APPEND SERVAL_SSSE3_FLAGS -falign-functions=64 -falign-loops=32)
        endif()
        if(SERVAL_TUNE_FLAG)
            list(APPEND SERVAL_AVX128_FLAGS "${SERVAL_TUNE_FLAG}")
        endif()

        set(SERVAL_AVX2_FLAGS
            -march=x86-64 -mavx2 -mssse3 -mno-pclmul
            -mno-avx512f -mno-avx512vl -mno-avx512bw -mno-avx512dq -mno-avx512cd
            -mno-avx512vbmi -mno-avx512vbmi2 -mno-gfni -mno-pclmul -mno-vpclmulqdq
            -mno-fma -mno-f16c
            ${_sv_x86_simd_neg}
        )
        if(SERVAL_TUNE_FLAG)
            list(APPEND SERVAL_AVX2_FLAGS "${SERVAL_TUNE_FLAG}")
        endif()

        set(SERVAL_AVX2_GFNI_FLAGS
            -march=x86-64 -mavx2 -mgfni -mno-pclmul -mno-vpclmulqdq
            -mno-avx512f -mno-avx512vl -mno-avx512bw -mno-avx512dq -mno-avx512cd
            -mno-avx512vbmi -mno-avx512vbmi2
            -mno-fma -mno-f16c
            ${_sv_x86_simd_neg}
        )
        if(SERVAL_TUNE_FLAG)
            list(APPEND SERVAL_AVX2_GFNI_FLAGS "${SERVAL_TUNE_FLAG}")
        endif()

        set(SERVAL_AVX512_FLAGS
            -march=x86-64 -mavx512f -mavx512bw -mavx512vl -mavx512dq
            -mprefer-vector-width=512
            -mno-gfni -mno-pclmul -mno-vpclmulqdq -mno-avx512vbmi -mno-avx512vbmi2
            ${_sv_x86_simd_neg}
        )
        if(SERVAL_TUNE_FLAG)
            list(APPEND SERVAL_AVX512_FLAGS "${SERVAL_TUNE_FLAG}")
        endif()

        set(SERVAL_AVX512_GFNI_FLAGS
            -march=x86-64 -mavx512f -mavx512bw -mavx512vl -mavx512dq
            -mgfni -mno-pclmul -mno-vpclmulqdq -mprefer-vector-width=512
            -mno-avx512vbmi -mno-avx512vbmi2
            ${_sv_x86_simd_neg}
        )
        if(SERVAL_TUNE_FLAG)
            list(APPEND SERVAL_AVX512_GFNI_FLAGS "${SERVAL_TUNE_FLAG}")
        endif()

        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "19.0")
            foreach(_sv_isa SSSE3 AVX128 AVX2 AVX2_GFNI AVX512 AVX512_GFNI)
                list(APPEND SERVAL_${_sv_isa}_FLAGS -mllvm -unroll-runtime=false -fno-vectorize -fno-slp-vectorize)
            endforeach()
        endif()

        if(MSVC)
            foreach(_sv_isa SSSE3 AVX128 AVX2 AVX2_GFNI AVX512 AVX512_GFNI)
                set(_sv_wrapped "")
                foreach(_sv_f IN LISTS SERVAL_${_sv_isa}_FLAGS)
                    list(APPEND _sv_wrapped "/clang:${_sv_f}")
                endforeach()
                set(SERVAL_${_sv_isa}_FLAGS ${_sv_wrapped})
            endforeach()
        endif()
    endif()
elseif(SERVAL_ARCH_ARM64)
    list(APPEND SERVAL_ISA_DEFINES SERVAL_HAS_NEON=1)
    if(NOT APPLE AND NOT MSVC)
        check_cxx_compiler_flag("-mno-outline-atomics" _sv_no_outline_atomics)
        if(_sv_no_outline_atomics)
            list(APPEND SERVAL_COMMON_FLAGS -mno-outline-atomics)
        endif()
    endif()
    if(MSVC)
        _serval_collect_flag_vars(_sv_flags_vars)
        get_directory_property(_sv_dir_copts COMPILE_OPTIONS)
        foreach(_sv_flags_var IN LISTS _sv_flags_vars)
            if(NOT "${${_sv_flags_var}}" STREQUAL "")
                _serval_tokenize_windows_flags("${${_sv_flags_var}}" _sv_win_toks)
                foreach(_sv_tok IN LISTS _sv_win_toks)
                    string(TOLOWER "${_sv_tok}" _sv_tok_lc)
                    if(_sv_tok_lc MATCHES "^[-/]feature:")
                        message(FATAL_ERROR
                            "${_sv_flags_var} contains ARM64 switch '${_sv_tok}', which conflicts with strict ARMv8.0 baseline TUs")
                    endif()
                endforeach()
            endif()
        endforeach()
        foreach(_sv_copt IN LISTS _sv_dir_copts)
            _serval_tokenize_windows_flags("${_sv_copt}" _sv_win_toks)
            foreach(_sv_tok IN LISTS _sv_win_toks)
                string(TOLOWER "${_sv_tok}" _sv_tok_lc)
                if(_sv_tok_lc MATCHES "^[-/]feature:")
                    message(FATAL_ERROR
                        "Directory COMPILE_OPTIONS contains ARM64 switch '${_sv_tok}', which conflicts with strict ARMv8.0 baseline TUs")
                endif()
            endforeach()
        endforeach()
    endif()

    # Unconditional portable ARMv8.0-A baseline on NEON leaf TUs (P0-09: zero target-specific escape hatch!)
    set(SERVAL_NEON_FLAGS ${SERVAL_BASELINE_CXX_FLAGS})
    include(CheckCXXSourceCompiles)
    set(_sv_sha3_test_src "
        #include <arm_neon.h>
        int main() {
            uint8x16_t a = vdupq_n_u8(1), b = vdupq_n_u8(2), c = vdupq_n_u8(3);
            uint8x16_t r = veor3q_u8(a, b, c);
            return vgetq_lane_u8(r, 0);
        }
    ")
    set(_sv_pmull_attr_test_src "
        #include <arm_neon.h>
        #if defined(__clang__)
        __attribute__((target(\"aes,pmull\")))
        #else
        __attribute__((target(\"+crypto\")))
        #endif
        poly128_t f(poly64_t a, poly64_t b) { return vmull_p64(a, b); }
        int main() { return (int)f(1, 2); }
    ")
    set(_sv_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(_sv_saved_try_type2 "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    if(MSVC)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            set(CMAKE_REQUIRED_FLAGS "/clang:-march=armv8-a+sha3 -Wno-error=unused-command-line-argument")
            check_cxx_source_compiles("${_sv_sha3_test_src}" _sv_has_arm64_sha3)
            if(_sv_has_arm64_sha3)
                set(_sv_enable_arm64_sha3 TRUE)
                set(SERVAL_NEON_SHA3_FLAGS
                    /clang:-march=armv8-a+sha3 -Wno-error=unused-command-line-argument)
            endif()
            set(CMAKE_REQUIRED_FLAGS "/clang:-march=armv8-a -Wno-error=unused-command-line-argument")
            check_cxx_source_compiles("${_sv_pmull_attr_test_src}" _sv_has_arm64_pmull)
            if(_sv_has_arm64_pmull)
                set(_sv_enable_arm64_pmull TRUE)
            endif()
        endif()
    elseif(APPLE)
        set(CMAKE_REQUIRED_FLAGS "-mcpu=generic -march=armv8-a+sha3")
        check_cxx_source_compiles("${_sv_sha3_test_src}" _sv_has_arm64_sha3)
        if(_sv_has_arm64_sha3)
            set(_sv_enable_arm64_sha3 TRUE)
            set(SERVAL_NEON_SHA3_FLAGS -mcpu=generic -march=armv8-a+sha3)
        endif()
        set(CMAKE_REQUIRED_FLAGS "-mcpu=generic -march=armv8-a")
        check_cxx_source_compiles("${_sv_pmull_attr_test_src}" _sv_has_arm64_pmull)
        if(_sv_has_arm64_pmull)
            set(_sv_enable_arm64_pmull TRUE)
        endif()
    else()
        set(CMAKE_REQUIRED_FLAGS "-march=armv8-a+sha3")
        check_cxx_source_compiles("${_sv_sha3_test_src}" _sv_has_arm64_sha3)
        if(_sv_has_arm64_sha3)
            set(_sv_enable_arm64_sha3 TRUE)
            set(SERVAL_NEON_SHA3_FLAGS -march=armv8-a+sha3)
        endif()
        set(CMAKE_REQUIRED_FLAGS "-march=armv8-a")
        check_cxx_source_compiles("${_sv_pmull_attr_test_src}" _sv_has_arm64_pmull)
        if(_sv_has_arm64_pmull)
            set(_sv_enable_arm64_pmull TRUE)
        endif()
    endif()
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_sv_saved_try_type2}")
    set(CMAKE_REQUIRED_FLAGS "${_sv_saved_req_flags}")
endif()

function(_serval_check_assembler_option _sv_var _sv_opt)
    if(_sv_opt MATCHES "^--?msse2")
        message(FATAL_ERROR "${_sv_var} forwards '${_sv_opt}' to the assembler, which VEX-encodes strict-baseline (SSE2-only) Serval TUs; remove it")
    endif()
endfunction()
function(_serval_check_assembler_flags _sv_var _sv_flags)
    string(REPLACE "[" "_SV_LBR_" _sv_flags "${_sv_flags}")
    string(REPLACE "]" "_SV_RBR_" _sv_flags "${_sv_flags}")
    string(REPLACE ";" "_SV_SEMI_" _sv_flags "${_sv_flags}")
    if(CMAKE_HOST_WIN32)
        separate_arguments(_sv_toks WINDOWS_COMMAND "${_sv_flags}")
    else()
        separate_arguments(_sv_toks UNIX_COMMAND "${_sv_flags}")
    endif()
    string(REPLACE "\\" "_SV_BSL_" _sv_toks "${_sv_toks}")
    set(_sv_sep_operand FALSE)
    foreach(_sv_tok IN LISTS _sv_toks)
        if(_sv_sep_operand)
            _serval_check_assembler_option("${_sv_var}" "${_sv_tok}")
        endif()
        if(_sv_tok MATCHES "^-Wa,(.*)$")
            string(REPLACE "," ";" _sv_parts "${CMAKE_MATCH_1}")
            foreach(_sv_part IN LISTS _sv_parts)
                _serval_check_assembler_option("${_sv_var}" "${_sv_part}")
            endforeach()
        elseif(_sv_tok MATCHES "^--for-a[a-z]*=(.*)$")
            _serval_check_assembler_option("${_sv_var}" "${CMAKE_MATCH_1}")
        endif()
        if(_sv_tok STREQUAL "-Xassembler" OR _sv_tok MATCHES "^--for-a(s(s(e(m(b(l(er?)?)?)?)?)?)?)?$")
            set(_sv_sep_operand TRUE)
        else()
            set(_sv_sep_operand FALSE)
        endif()
    endforeach()
endfunction()

if(NOT MSVC AND (SERVAL_ARCH_X86_64 OR _sv_x86_other OR _sv_multi_arch))
    set(_sv_asm_cfgs DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    foreach(_sv_cfg IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
        string(TOUPPER "${_sv_cfg}" _sv_cfg_uc)
        list(APPEND _sv_asm_cfgs "${_sv_cfg_uc}")
    endforeach()
    list(REMOVE_DUPLICATES _sv_asm_cfgs)
    _serval_check_assembler_flags(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    _serval_check_assembler_flags(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    foreach(_sv_cfg_uc IN LISTS _sv_asm_cfgs)
        _serval_check_assembler_flags("CMAKE_CXX_FLAGS + CMAKE_CXX_FLAGS_${_sv_cfg_uc}"
                                      "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_sv_cfg_uc}}")
        _serval_check_assembler_flags("CMAKE_C_FLAGS + CMAKE_C_FLAGS_${_sv_cfg_uc}"
                                      "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_${_sv_cfg_uc}}")
    endforeach()
endif()

# ----------------------------------------------------------------------------
# Unified Single-Codec Library Targets
# ----------------------------------------------------------------------------
function(_serval_disable_ipo_all_configs tgt)
    set_target_properties(${tgt} PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
    foreach(_cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(${tgt} PROPERTIES INTERPROCEDURAL_OPTIMIZATION_${_cfg} OFF)
    endforeach()
endfunction()

add_library(serval STATIC)
add_library(serval::serval ALIAS serval)
if(WIN32)
    set_target_properties(serval PROPERTIES OUTPUT_NAME "serval_static")
endif()

set(_serval_lib_targets serval)
if(SERVAL_BUILD_SHARED)
    add_library(serval_shared SHARED)
    add_library(serval::serval_shared ALIAS serval_shared)
    list(APPEND _serval_lib_targets serval_shared)
endif()

foreach(_sl_tgt IN LISTS _serval_lib_targets)
    set_target_properties(${_sl_tgt} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        C_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    _serval_disable_ipo_all_configs(${_sl_tgt})
    target_include_directories(${_sl_tgt}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    )
    target_compile_definitions(${_sl_tgt} PRIVATE ${SERVAL_ISA_DEFINES} SERVAL_BUILDING=1)
    if(SERVAL_BUILD_TESTS)
        target_compile_definitions(${_sl_tgt}
            PRIVATE SERVAL_ENABLE_TEST_HOOKS=1
            INTERFACE $<BUILD_INTERFACE:SERVAL_ENABLE_TEST_HOOKS=1>
        )
    endif()
    target_compile_options(${_sl_tgt} PRIVATE ${SERVAL_COMMON_FLAGS})
    if(SERVAL_ARCH_WASM32)
        target_compile_options(${_sl_tgt} PRIVATE -Wno-unused-command-line-argument)
    else()
        target_link_libraries(${_sl_tgt} PUBLIC Threads::Threads)
    endif()
endforeach()

if(TARGET serval_shared)
    set_target_properties(serval_shared PROPERTIES
        OUTPUT_NAME "serval"
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
    )
    target_compile_definitions(serval_shared
        PRIVATE SERVAL_SHARED=1
        INTERFACE $<BUILD_INTERFACE:SERVAL_SHARED=1> $<INSTALL_INTERFACE:SERVAL_SHARED=1>
    )
    if(NOT MSVC)
        target_link_options(serval_shared PRIVATE -fno-lto)
        if(APPLE)
            target_link_options(serval_shared PRIVATE
                "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/src/serval.exports"
            )
            set_property(TARGET serval_shared APPEND PROPERTY
                LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/serval.exports"
            )
        else()
            target_link_options(serval_shared PRIVATE
                "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/serval.map"
            )
            set_property(TARGET serval_shared APPEND PROPERTY
                LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/serval.map"
            )
        endif()
    endif()
endif()

set_property(GLOBAL PROPERTY _SERVAL_PGO_ALL_SOURCES "")
set_property(GLOBAL PROPERTY _SERVAL_PGO_AVX512_SOURCES "")

function(serval_add_sources)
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
        set(_isa_flags "${SERVAL_BASELINE_CXX_FLAGS}")
    elseif(ARG_ISA STREQUAL "WASM_SIMD128")
        if(NOT SERVAL_ARCH_WASM32 OR NOT SERVAL_WASM_SIMD128)
            return()
        endif()
        # Keep explicit swizzles, avoid scalar tail LUTs becoming lane gathers.
        set(_isa_flags -msimd128 -fno-vectorize -fno-slp-vectorize)
        if(SERVAL_WASM_RELAXED_SIMD)
            list(APPEND _isa_flags -mrelaxed-simd)
            list(APPEND _isa_defs SERVAL_WASM_RELAXED_SIMD=1)
        else()
            list(APPEND _isa_flags -mno-relaxed-simd)
        endif()
    elseif(ARG_ISA STREQUAL "NEON")
        if(NOT SERVAL_ARCH_ARM64)
            return()
        endif()
        set(_isa_flags "${SERVAL_NEON_FLAGS}")
        set(_isa_defs "SERVAL_TU_NEON=1")
    elseif(ARG_ISA STREQUAL "NEON_PMULL")
        if(NOT SERVAL_ARCH_ARM64 OR NOT _sv_enable_arm64_pmull)
            return()
        endif()
        set(_isa_flags "${SERVAL_NEON_FLAGS}")
        set(_isa_defs "SERVAL_TU_NEON_PMULL=1")
    elseif(ARG_ISA STREQUAL "NEON_SHA3")
        if(NOT SERVAL_ARCH_ARM64 OR NOT _sv_enable_arm64_sha3)
            return()
        endif()
        set(_isa_flags "${SERVAL_NEON_SHA3_FLAGS}")
        set(_isa_defs "SERVAL_TU_NEON_SHA3=1")
    elseif(ARG_ISA STREQUAL "SSSE3")
        if(NOT SERVAL_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${SERVAL_SSSE3_FLAGS}")
        set(_isa_defs "SERVAL_TU_SSSE3=1")
    elseif(ARG_ISA STREQUAL "AVX128")
        if(NOT SERVAL_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${SERVAL_AVX128_FLAGS}")
        set(_isa_defs "SERVAL_TU_AVX128=1")
    elseif(ARG_ISA STREQUAL "AVX2")
        if(NOT SERVAL_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${SERVAL_AVX2_FLAGS}")
        set(_isa_defs "SERVAL_TU_AVX2=1")
    elseif(ARG_ISA STREQUAL "AVX2_GFNI")
        if(NOT SERVAL_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${SERVAL_AVX2_GFNI_FLAGS}")
        set(_isa_defs "SERVAL_TU_AVX2_GFNI=1;SERVAL_ENABLE_GFNI=1")
    elseif(ARG_ISA STREQUAL "AVX512")
        if(NOT SERVAL_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${SERVAL_AVX512_FLAGS}")
        set(_isa_defs "SERVAL_TU_AVX512=1")
    elseif(ARG_ISA STREQUAL "AVX512_GFNI")
        if(NOT SERVAL_ARCH_X86_64)
            return()
        endif()
        set(_isa_flags "${SERVAL_AVX512_GFNI_FLAGS}")
        set(_isa_defs "SERVAL_TU_AVX512_GFNI=1;SERVAL_ENABLE_GFNI=1")
    else()
        message(FATAL_ERROR "serval_add_sources: unknown ISA '${ARG_ISA}'")
    endif()

    target_sources(serval PRIVATE ${ARG_UNPARSED_ARGUMENTS})
    if(TARGET serval_shared)
        target_sources(serval_shared PRIVATE ${ARG_UNPARSED_ARGUMENTS})
    endif()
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

function(serval_add_test target_name)
    if(NOT (SERVAL_BUILD_TESTS AND BUILD_TESTING))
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
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    )
    target_compile_definitions(${target_name} PRIVATE
        ${SERVAL_ISA_DEFINES}
        SERVAL_ENABLE_TEST_HOOKS=1
    )
    target_compile_options(${target_name} PRIVATE
        ${SERVAL_COMMON_FLAGS}
        ${SERVAL_BASELINE_CXX_TARGET_FLAGS}
    )
    if(NOT MSVC)
        target_compile_options(${target_name} PRIVATE -fno-lto)
        target_link_options(${target_name} PRIVATE -fno-lto)
    endif()
    _serval_disable_ipo_all_configs(${target_name})
    target_link_libraries(${target_name} PRIVATE serval::serval)
    add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

function(serval_add_example target_name)
    if(NOT SERVAL_BUILD_EXAMPLES)
        return()
    endif()
    add_executable(${target_name} ${ARGN})
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_compile_options(${target_name} PRIVATE
        ${SERVAL_COMMON_FLAGS}
        ${SERVAL_BASELINE_CXX_TARGET_FLAGS}
    )
    if(NOT MSVC)
        target_compile_options(${target_name} PRIVATE -fno-lto)
        target_link_options(${target_name} PRIVATE -fno-lto)
    endif()
    _serval_disable_ipo_all_configs(${target_name})
    target_link_libraries(${target_name} PRIVATE serval::serval)
endfunction()

# Load single canonical source manifest (cmake/native_sources.manifest)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/native_sources.manifest" _serval_manifest_lines)
foreach(_mline IN LISTS _serval_manifest_lines)
    string(STRIP "${_mline}" _mline_s)
    if("${_mline_s}" STREQUAL "" OR _mline_s MATCHES "^#")
        continue()
    endif()
    string(REPLACE "|" ";" _mparts "${_mline_s}")
    list(LENGTH _mparts _mparts_len)
    if(NOT _mparts_len EQUAL 2)
        message(FATAL_ERROR "Malformed cmake/native_sources.manifest entry: '${_mline_s}'")
    endif()
    list(GET _mparts 0 _mtier)
    list(GET _mparts 1 _mpath)
    serval_add_sources(ISA ${_mtier} ${_mpath})
endforeach()

include(cmake/kernels.cmake)
include(cmake/stream.cmake)
include(cmake/c_api.cmake)
include(cmake/bench.cmake)

if(SERVAL_BUILD_FUZZERS)
    include(cmake/fuzz.cmake)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/stream_example.cpp")
    serval_add_example(stream_example examples/stream_example.cpp)
endif()
if(SERVAL_BUILD_EXAMPLES AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/stream_c_example.c")
    add_executable(stream_c_example examples/stream_c_example.c)
    set_target_properties(stream_c_example PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    target_include_directories(stream_c_example PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(NOT MSVC)
        target_compile_options(stream_c_example PRIVATE
            -Wall -Wextra -Wpedantic -fno-lto
            $<$<BOOL:${SERVAL_WARNINGS_AS_ERRORS}>:-Werror>
            ${SERVAL_BASELINE_C_TARGET_FLAGS}
        )
        target_link_options(stream_c_example PRIVATE -fno-lto)
    endif()
    _serval_disable_ipo_all_configs(stream_c_example)
    target_link_libraries(stream_c_example PRIVATE serval::serval)
endif()

if((SERVAL_BUILD_PGO_TRAIN OR _serval_pgo_mode STREQUAL "GENERATE") AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/pgo_train_serval.cpp")
    add_executable(pgo_train_serval tools/pgo_train_serval.cpp)
    set_target_properties(pgo_train_serval PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_compile_definitions(pgo_train_serval PRIVATE ${SERVAL_ISA_DEFINES})
    target_compile_options(pgo_train_serval PRIVATE
        ${SERVAL_COMMON_FLAGS}
        ${SERVAL_BASELINE_CXX_TARGET_FLAGS}
    )
    if(NOT MSVC)
        target_compile_options(pgo_train_serval PRIVATE -fno-lto)
        target_link_options(pgo_train_serval PRIVATE -fno-lto)
    endif()
    _serval_disable_ipo_all_configs(pgo_train_serval)
    target_link_libraries(pgo_train_serval PRIVATE serval::serval)
endif()

# ----------------------------------------------------------------------------
# Deterministic Multi-ISA -fno-lto PGO Instrumentation & Profile Use (P0-08)
#   - Zero added compiler/linker flags when SERVAL_PGO_MODE=OFF (default).
# ----------------------------------------------------------------------------
if(NOT _serval_pgo_mode STREQUAL "OFF")
    get_property(_serval_is_multiconfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_serval_is_multiconfig)
        message(FATAL_ERROR
            "SERVAL_PGO_MODE=${_serval_pgo_mode} requires a single-config generator (e.g. Ninja or Unix Makefiles)")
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
            "SERVAL_PGO_MODE=${_serval_pgo_mode} requires GCC or Clang (got '${CMAKE_CXX_COMPILER_ID}')")
    endif()

    set(_serval_pgo_dir "")
    if(NOT "${SERVAL_PGO_DIR}" STREQUAL "")
        set(_serval_pgo_dir "${SERVAL_PGO_DIR}")
        cmake_path(ABSOLUTE_PATH _serval_pgo_dir BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)
    endif()
    set(_serval_pgo_profile "")

    if(_serval_pgo_mode STREQUAL "GENERATE")
        if("${_serval_pgo_dir}" STREQUAL "")
            message(FATAL_ERROR "SERVAL_PGO_MODE=GENERATE requires -DSERVAL_PGO_DIR=<path>")
        endif()
        file(MAKE_DIRECTORY "${_serval_pgo_dir}")
    elseif(_serval_pgo_mode STREQUAL "USE")
        if(_serval_pgo_is_gcc)
            if("${_serval_pgo_dir}" STREQUAL "" OR NOT IS_DIRECTORY "${_serval_pgo_dir}")
                message(FATAL_ERROR
                    "SERVAL_PGO_MODE=USE (GCC) requires an existing -DSERVAL_PGO_DIR=<dir> containing .gcda files")
            endif()
            file(GLOB_RECURSE _serval_pgo_gcda_files CONFIGURE_DEPENDS "${_serval_pgo_dir}/*.gcda")
            if(NOT _serval_pgo_gcda_files)
                message(FATAL_ERROR
                    "SERVAL_PGO_MODE=USE (GCC): no .gcda profile files found in '${_serval_pgo_dir}'")
            endif()
        elseif(_serval_pgo_is_clang)
            if(NOT "${SERVAL_PGO_PROFILE}" STREQUAL "")
                set(_serval_pgo_profile "${SERVAL_PGO_PROFILE}")
                cmake_path(ABSOLUTE_PATH _serval_pgo_profile BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)
            elseif(NOT "${_serval_pgo_dir}" STREQUAL "")
                set(_serval_pgo_profile "${_serval_pgo_dir}/merged.profdata")
            endif()
            if("${_serval_pgo_profile}" STREQUAL "" OR NOT EXISTS "${_serval_pgo_profile}")
                message(FATAL_ERROR
                    "SERVAL_PGO_MODE=USE (Clang): missing merged profile '${_serval_pgo_profile}'")
            endif()
        endif()
    endif()

    get_property(_serval_pgo_sources GLOBAL PROPERTY _SERVAL_PGO_ALL_SOURCES)
    list(REMOVE_DUPLICATES _serval_pgo_sources)
    if(SERVAL_PGO_EXCLUDE_ZMM_LEAVES)
        get_property(_serval_pgo_avx512_sources GLOBAL PROPERTY _SERVAL_PGO_AVX512_SOURCES)
        if(_serval_pgo_avx512_sources)
            list(REMOVE_ITEM _serval_pgo_sources ${_serval_pgo_avx512_sources})
        endif()
    endif()

    set(_serval_pgo_src_flags "")
    set(_serval_pgo_runtime_link_flags "")
    if(_serval_pgo_is_gcc)
        if(_serval_pgo_mode STREQUAL "GENERATE")
            set(_serval_pgo_src_flags
                "-fprofile-generate=${_serval_pgo_dir}"
                "-fprofile-update=atomic"
                "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
            )
            set(_serval_pgo_runtime_link_flags "-fprofile-generate=${_serval_pgo_dir}")
        else()
            set(_serval_pgo_src_flags
                "-fprofile-use=${_serval_pgo_dir}"
                "-fprofile-correction"
                "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
                "-Werror=missing-profile"
                "-Werror=coverage-mismatch"
            )
        endif()
    elseif(_serval_pgo_is_clang)
        if(_serval_pgo_mode STREQUAL "GENERATE")
            set(_serval_pgo_src_flags
                "-fprofile-instr-generate=${_serval_pgo_dir}/%p_%m.profraw"
                "-fprofile-update=atomic"
            )
            set(_serval_pgo_runtime_link_flags "-fprofile-instr-generate")
        else()
            set(_serval_pgo_src_flags
                "-fprofile-instr-use=${_serval_pgo_profile}"
                "-Werror=profile-instr-out-of-date"
            )
        endif()
    endif()

    set(_serval_pgo_genex_flags "")
    foreach(_pgo_f IN LISTS _serval_pgo_src_flags)
        list(APPEND _serval_pgo_genex_flags
            "$<$<IN_LIST:$<TARGET_PROPERTY:NAME>,serval;serval_shared>:${_pgo_f}>"
        )
    endforeach()

    if(_serval_pgo_is_gcc)
        foreach(_pgo_src IN LISTS _serval_pgo_sources)
            set_property(SOURCE "${_pgo_src}" APPEND PROPERTY COMPILE_OPTIONS
                ${_serval_pgo_genex_flags}
                "$<$<IN_LIST:$<TARGET_PROPERTY:NAME>,serval;serval_shared>:-dumpbase>"
                "$<$<IN_LIST:$<TARGET_PROPERTY:NAME>,serval;serval_shared>:${_pgo_src}>"
            )
            if(_serval_pgo_mode STREQUAL "USE")
                string(REPLACE "/" "#" _serval_gcda_rel "${_pgo_src}")
                set(_serval_gcda_file "${_serval_pgo_dir}/${_serval_gcda_rel}.gcda")
                if(NOT EXISTS "${_serval_gcda_file}")
                    message(FATAL_ERROR
                        "SERVAL_PGO_MODE=USE (GCC): missing required profile '${_serval_gcda_file}' for '${_pgo_src}'")
                endif()
                set_property(SOURCE "${_pgo_src}" APPEND PROPERTY OBJECT_DEPENDS "${_serval_gcda_file}")
            endif()
        endforeach()
    else()
        set_property(SOURCE ${_serval_pgo_sources} APPEND PROPERTY COMPILE_OPTIONS ${_serval_pgo_genex_flags})
        if(_serval_pgo_mode STREQUAL "USE")
            set_property(SOURCE ${_serval_pgo_sources} APPEND PROPERTY OBJECT_DEPENDS "${_serval_pgo_profile}")
        endif()
    endif()

    if(_serval_pgo_mode STREQUAL "GENERATE")
        target_link_options(serval INTERFACE "$<BUILD_INTERFACE:${_serval_pgo_runtime_link_flags}>")
        if(TARGET serval_shared)
            target_link_options(serval_shared PRIVATE "${_serval_pgo_runtime_link_flags}")
        endif()
    endif()
endif()

if(SERVAL_BUILD_COMPETITORS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/competitors/CMakeLists.txt")
    add_subdirectory(bench/competitors)
endif()

if(SERVAL_BUILD_UEP_EVAL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/simulations/uep_eval/CMakeLists.txt")
    add_subdirectory(simulations/uep_eval)
endif()

if(SERVAL_INSTALL)
    set(_serval_install_tgts serval)
    if(TARGET serval_shared)
        list(APPEND _serval_install_tgts serval_shared)
    endif()
    install(TARGETS ${_serval_install_tgts}
        EXPORT servalTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(DIRECTORY include/serval
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING
            PATTERN "*.h"
            PATTERN "*.hpp"
            PATTERN "module.modulemap"
    )
    install(FILES License.md
        DESTINATION ${CMAKE_INSTALL_DOCDIR}
    )
    install(EXPORT servalTargets
        FILE servalTargets.cmake
        NAMESPACE serval::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/serval
    )
    configure_package_config_file(
        cmake/servalConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/servalConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/serval
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/servalConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/servalConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/servalConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/serval
    )
    set(_serval_pc "${CMAKE_CURRENT_BINARY_DIR}/serval.pc")
    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        set(_serval_pc_prefix "${CMAKE_INSTALL_PREFIX}")
        set(_serval_pc_libdir "${CMAKE_INSTALL_FULL_LIBDIR}")
    else()
        file(RELATIVE_PATH _serval_pc_rel "/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/")
        string(REGEX REPLACE "/+$" "" _serval_pc_rel "${_serval_pc_rel}")
        if(_serval_pc_rel STREQUAL "")
            set(_serval_pc_prefix "\${pcfiledir}")
        else()
            set(_serval_pc_prefix "\${pcfiledir}/${_serval_pc_rel}")
        endif()
        set(_serval_pc_libdir "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(_serval_pc_includedir "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
    else()
        set(_serval_pc_includedir "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    endif()
    set(_serval_pc_private "${CMAKE_THREAD_LIBS_INIT}")
    if(SERVAL_ARCH_WASM32)
        set(_serval_pc_private "")
    endif()
    set(_serval_pc_libname "serval")
    if(WIN32 AND NOT SERVAL_BUILD_SHARED)
        set(_serval_pc_libname "serval_static")
    endif()
    if(NOT TARGET serval_shared AND _serval_pc_private)
        string(APPEND _serval_pc_libname " ${_serval_pc_private}")
        set(_serval_pc_private "")
    endif()
    file(WRITE "${_serval_pc}"
"prefix=${_serval_pc_prefix}
exec_prefix=\${prefix}
libdir=${_serval_pc_libdir}
includedir=${_serval_pc_includedir}

Name: serval
Description: ${PROJECT_DESCRIPTION}
Version: ${PROJECT_VERSION}
Libs: -L\${libdir} -l${_serval_pc_libname}
Libs.private: ${_serval_pc_private}
Cflags: -I\${includedir}
")
    install(FILES "${_serval_pc}" DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
endif()

# The extension flags belong only to the leaf. Keep the capability probe in the caller.
option(SERVAL_SVE2 "Build optional Linux AArch64 SVE2 kernels" OFF)
if(SERVAL_SVE2 AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    add_library(serval_sve2 OBJECT src/serval_sve2.cpp)
    set_target_properties(serval_sve2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(serval_sve2 PRIVATE -march=armv8-a+sve2+sha3+sve2-aes+sve2-bitperm
        -msve-vector-bits=scalable -fstack-usage -fvisibility=hidden -fno-exceptions -fno-rtti -fno-lto)
    set_property(SOURCE
        src/internal/kernels/kernels_neon.cpp
        src/internal/kernels/arm64_pmull/kernels_neon_pmull.cpp
        src/internal/kernels/kernels_neon_sha3.cpp
        src/internal/v2_stream/v2_stream_neon.cpp
        src/internal/v2_stream/v2_stream_neon_sha3.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS SERVAL_SVE2=1)
    target_sources(serval PRIVATE $<TARGET_OBJECTS:serval_sve2>)
    if(TARGET serval_shared)
        target_sources(serval_shared PRIVATE $<TARGET_OBJECTS:serval_sve2>)
    endif()
endif()
