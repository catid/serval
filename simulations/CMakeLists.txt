cmake_minimum_required(VERSION 3.22)

project(serval_udp_simulations
    VERSION 0.1.0
    DESCRIPTION "Realistic real-UDP application simulations for Serval vs competitors"
    LANGUAGES C CXX
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

get_property(_sim_is_multiconfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_sim_is_multiconfig)
    set(_sim_single_cfg "")
else()
    if(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
        set(_sim_single_cfg "${CMAKE_BUILD_TYPE}")
    else()
        set(_sim_single_cfg "Release")
    endif()
endif()

find_package(Threads REQUIRED)

# Keep all executables and private competitor shared libs side-by-side so $ORIGIN RPATH works cleanly.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

get_filename_component(_sim_default_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(SERVAL_REPO_ROOT "${_sim_default_repo_root}" CACHE PATH
    "Path to Serval (cheetah-rateless) repository root")

option(SIM_ENABLE_COMPETITORS "Build optional competitor adapters when deps are present" ON)
option(SIM_REQUIRE_COMPETITORS "Fail configure with FATAL_ERROR if any competitor is missing or fails probes" OFF)
option(SIM_WARNINGS_AS_ERRORS "Treat compiler warnings in simulations/ as errors" ON)

set(SIM_DEPS_DIR "${_sim_default_repo_root}/build-competitors/deps" CACHE PATH
    "Directory containing cloned third-party competitor repos (gitignored)")
set(SIM_TOOLS_DIR "${_sim_default_repo_root}/build-competitors/tools" CACHE PATH
    "Directory containing optional local toolchains (e.g., rust-1.93.0)")
set(SIM_RUST_TARGET "" CACHE STRING
    "Optional explicit Rust target triple for RaptorQ FFI (must match CMake target architecture/OS)")

if(SIM_REQUIRE_COMPETITORS AND NOT SIM_ENABLE_COMPETITORS)
    message(FATAL_ERROR "[serval-sims] SIM_REQUIRE_COMPETITORS=ON conflicts with SIM_ENABLE_COMPETITORS=OFF")
endif()

function(_sim_write_if_changed file_path content)
    set(_need_write TRUE)
    if(EXISTS "${file_path}" AND NOT IS_DIRECTORY "${file_path}")
        string(SHA256 _new_hash "${content}")
        file(SHA256 "${file_path}" _prev_hash)
        if(_prev_hash STREQUAL _new_hash)
            set(_need_write FALSE)
        endif()
    endif()
    if(_need_write)
        file(WRITE "${file_path}" "${content}")
    endif()
endfunction()

# Generate a CMake bracket argument literal [==[...]==] whose delimiter never collides with in_str (#1246 P2-5).
function(_sim_quote_cmake_bracket in_str out_var)
    set(_eq "=")
    while(TRUE)
        string(FIND "${in_str}" "]${_eq}" _pos)
        if(_pos EQUAL -1)
            break()
        endif()
        string(APPEND _eq "=")
    endwhile()
    if(in_str MATCHES "^\r?\n")
        set(${out_var} "[${_eq}[\n${in_str}]${_eq}]" PARENT_SCOPE)
    else()
        set(${out_var} "[${_eq}[${in_str}]${_eq}]" PARENT_SCOPE)
    endif()
endfunction()

# Child-process staging helper inside CMake's guaranteed-writable CMakeFiles/ directory so any
# filesystem/permission/path-collision staging I/O failure is captured cleanly as a competitor
# skip reason instead of aborting an optional configure (#1246 R6-1A-P1-7, P2-4).
set(_sim_stage_io_script "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/sim_stage_io.cmake")
string(CONCAT _sim_stage_io_code
    "get_filename_component(_dst_dir \"\${DST}\" DIRECTORY)\n"
    "if(EXISTS \"\${_dst_dir}\" AND NOT IS_DIRECTORY \"\${_dst_dir}\")\n"
    "    message(FATAL_ERROR \"staging directory path '\${_dst_dir}' exists and is not a directory\")\n"
    "endif()\n"
    "file(MAKE_DIRECTORY \"\${_dst_dir}\")\n"
    "if(IS_DIRECTORY \"\${DST}\")\n"
    "    message(FATAL_ERROR \"staging target '\${DST}' is a directory\")\n"
    "endif()\n"
    "set(_need_copy TRUE)\n"
    "if(EXISTS \"\${DST}\")\n"
    "    file(SHA256 \"\${SRC}\" _src_hash)\n"
    "    file(SHA256 \"\${DST}\" _dst_hash)\n"
    "    if(_src_hash STREQUAL _dst_hash)\n"
    "        set(_need_copy FALSE)\n"
    "    endif()\n"
    "endif()\n"
    "if(_need_copy)\n"
    "    file(COPY_FILE \"\${SRC}\" \"\${DST}\")\n"
    "endif()\n"
)
_sim_write_if_changed("${_sim_stage_io_script}" "${_sim_stage_io_code}")

function(_sim_safe_stage_copy src_path dst_path out_ok out_err)
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-DSRC=${src_path}"
            "-DDST=${dst_path}"
            -P "${_sim_stage_io_script}"
        OUTPUT_VARIABLE _io_out
        ERROR_VARIABLE _io_err
        RESULT_VARIABLE _io_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _io_rc EQUAL 0)
        set(_msg "${_io_err}")
        if(_msg STREQUAL "")
            set(_msg "${_io_out}")
        endif()
        string(REPLACE "\n" " | " _msg "${_msg}")
        set(${out_ok} FALSE PARENT_SCOPE)
        set(${out_err} "staging I/O failed for '${dst_path}' (${_msg})" PARENT_SCOPE)
    else()
        set(${out_ok} TRUE PARENT_SCOPE)
        set(${out_err} "" PARENT_SCOPE)
    endif()
endfunction()

function(_sim_safe_stage_write dst_path content out_ok out_err)
    set(_tmp_payload "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/sim_stage_payload.tmp")
    file(WRITE "${_tmp_payload}" "${content}")
    _sim_safe_stage_copy("${_tmp_payload}" "${dst_path}" _ok _err)
    set(${out_ok} "${_ok}" PARENT_SCOPE)
    set(${out_err} "${_err}" PARENT_SCOPE)
endfunction()

function(_sim_toml_escape in_str out_var)
    string(REPLACE "\\" "\\\\" _esc "${in_str}")
    string(REPLACE "\"" "\\\"" _esc "${_esc}")
    string(ASCII 8 _ch_bs)
    string(ASCII 12 _ch_ff)
    string(REPLACE "${_ch_bs}" "\\b" _esc "${_esc}")
    string(REPLACE "\t" "\\t" _esc "${_esc}")
    string(REPLACE "\n" "\\n" _esc "${_esc}")
    string(REPLACE "${_ch_ff}" "\\f" _esc "${_esc}")
    string(REPLACE "\r" "\\r" _esc "${_esc}")
    # Escape all remaining representable ASCII control bytes (0x01..0x1f, 0x7f) per TOML 1.0 (#1224 P2-3).
    foreach(_pair
        "1:01" "2:02" "3:03" "4:04" "5:05" "6:06" "7:07" "11:0b"
        "14:0e" "15:0f" "16:10" "17:11" "18:12" "19:13" "20:14"
        "21:15" "22:16" "23:17" "24:18" "25:19" "26:1a" "27:1b"
        "28:1c" "29:1d" "30:1e" "31:1f" "127:7f")
        string(REGEX REPLACE "^([0-9]+):([0-9a-f]+)$" "\\1" _dec "${_pair}")
        string(REGEX REPLACE "^([0-9]+):([0-9a-f]+)$" "\\2" _hex "${_pair}")
        string(ASCII ${_dec} _ctrl_ch)
        string(REPLACE "${_ctrl_ch}" "\\u00${_hex}" _esc "${_esc}")
    endforeach()
    set(${out_var} "${_esc}" PARENT_SCOPE)
endfunction()

# Probe effective C++ compiler target architecture, pointer width, OS, libc/env, ABI, endianness,
# and RISC-V float ABI across EVERY enabled configuration without executing target binaries,
# deduplicating all archive slices so per-config/universal ABI conflicts fail closed
# (#1224 R5-1A-P1-3, #1246 R6-1A-P1-2, R6-1A-P1-3, R6-1A-P1-4, P2-1).
function(_sim_probe_cxx_target cfg_list out_ok out_arch out_ptr out_os out_env out_abi out_endian out_fabi out_err)
    set(_probe_dir "${CMAKE_CURRENT_BINARY_DIR}/cxx_target_probe")
    if(EXISTS "${_probe_dir}" AND NOT IS_DIRECTORY "${_probe_dir}")
        set(${out_ok} FALSE PARENT_SCOPE)
        set(${out_err} "C++ target ABI probe path '${_probe_dir}' exists and is not a directory" PARENT_SCOPE)
        return()
    endif()
    set(_probe_src "${_probe_dir}/probe.cpp")
    string(CONCAT _probe_code
        "#if defined(__linux__) && defined(__has_include)\n"
        "#  if __has_include(<features.h>)\n"
        "#    include <features.h>\n"
        "#  endif\n"
        "#endif\n"
        "#if defined(__APPLE__) && defined(__has_include)\n"
        "#  if __has_include(<TargetConditionals.h>)\n"
        "#    include <TargetConditionals.h>\n"
        "#  endif\n"
        "#endif\n"
        "#define SIM_FABI \"\"\n"
        "#if defined(__x86_64__) || defined(_M_X64)\n"
        "#  define SIM_A \"x86_64\"\n"
        "#  if defined(__ILP32__)\n"
        "#    define SIM_P \"32\"\n"
        "#    define SIM_ABI \"x32\"\n"
        "#  else\n"
        "#    define SIM_P \"64\"\n"
        "#    define SIM_ABI \"\"\n"
        "#  endif\n"
        "#elif defined(__i386__) || defined(_M_IX86)\n"
        "#  define SIM_A \"x86\"\n"
        "#  define SIM_P \"32\"\n"
        "#  define SIM_ABI \"\"\n"
        "#elif defined(__aarch64__) || defined(_M_ARM64)\n"
        "#  define SIM_A \"aarch64\"\n"
        "#  define SIM_P \"64\"\n"
        "#  define SIM_ABI \"\"\n"
        "#elif defined(__arm__) || defined(_M_ARM)\n"
        "#  define SIM_A \"arm\"\n"
        "#  define SIM_P \"32\"\n"
        "#  if defined(__ARM_PCS_VFP)\n"
        "#    define SIM_ABI \"eabihf\"\n"
        "#  else\n"
        "#    define SIM_ABI \"eabi\"\n"
        "#  endif\n"
        "#elif defined(__riscv) && defined(__riscv_xlen) && (__riscv_xlen == 64)\n"
        "#  define SIM_A \"riscv64\"\n"
        "#  define SIM_P \"64\"\n"
        "#  define SIM_ABI \"\"\n"
        "#  undef SIM_FABI\n"
        "#  if defined(__riscv_float_abi_double)\n"
        "#    define SIM_FABI \"lp64d\"\n"
        "#  elif defined(__riscv_float_abi_single)\n"
        "#    define SIM_FABI \"lp64f\"\n"
        "#  elif defined(__riscv_float_abi_soft)\n"
        "#    define SIM_FABI \"lp64\"\n"
        "#  else\n"
        "#    define SIM_FABI \"unknown_riscv_abi\"\n"
        "#  endif\n"
        "#elif defined(__powerpc64__)\n"
        "#  define SIM_A \"powerpc64\"\n"
        "#  define SIM_P \"64\"\n"
        "#  if defined(_CALL_ELF) && (_CALL_ELF == 2)\n"
        "#    define SIM_ABI \"elfv2\"\n"
        "#  elif defined(_CALL_ELF) && (_CALL_ELF == 1)\n"
        "#    define SIM_ABI \"elfv1\"\n"
        "#  else\n"
        "#    define SIM_ABI \"unknown_ppc64_abi\"\n"
        "#  endif\n"
        "#else\n"
        "#  define SIM_A \"unknown\"\n"
        "#  define SIM_P \"unknown\"\n"
        "#  define SIM_ABI \"\"\n"
        "#endif\n"
        "#if defined(__linux__)\n"
        "#  if defined(__ANDROID__)\n"
        "#    define SIM_OS \"android\"\n"
        "#    define SIM_ENV \"\"\n"
        "#  else\n"
        "#    define SIM_OS \"linux\"\n"
        "#    if defined(__GLIBC__)\n"
        "#      define SIM_ENV \"gnu\"\n"
        "#    else\n"
        "#      define SIM_ENV \"musl\"\n"
        "#    endif\n"
        "#  endif\n"
        "#elif defined(__APPLE__)\n"
        "#  define SIM_ENV \"\"\n"
        "#  if (defined(TARGET_OS_MACCATALYST) && TARGET_OS_MACCATALYST) || \\\n"
        "      (defined(TARGET_OS_UIKITFORMAC) && TARGET_OS_UIKITFORMAC)\n"
        "#    define SIM_OS \"ios\"\n"
        "#    undef SIM_ABI\n"
        "#    define SIM_ABI \"macabi\"\n"
        "#  elif (defined(TARGET_OS_SIMULATOR) && TARGET_OS_SIMULATOR) || \\\n"
        "        (defined(TARGET_IPHONE_SIMULATOR) && TARGET_IPHONE_SIMULATOR) || \\\n"
        "        defined(__APPLE_EMBEDDED_SIMULATOR__)\n"
        "#    if (defined(TARGET_OS_TV) && TARGET_OS_TV) || defined(__ENVIRONMENT_TV_OS_VERSION_MIN_REQUIRED__)\n"
        "#      define SIM_OS \"tvos\"\n"
        "#    elif (defined(TARGET_OS_WATCH) && TARGET_OS_WATCH) || defined(__ENVIRONMENT_WATCH_OS_VERSION_MIN_REQUIRED__)\n"
        "#      define SIM_OS \"watchos\"\n"
        "#    elif (defined(TARGET_OS_VISION) && TARGET_OS_VISION)\n"
        "#      define SIM_OS \"visionos\"\n"
        "#    else\n"
        "#      define SIM_OS \"ios\"\n"
        "#    endif\n"
        "#    undef SIM_ABI\n"
        "#    define SIM_ABI \"sim\"\n"
        "#  elif (defined(TARGET_OS_IOS) && TARGET_OS_IOS) || defined(__ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__)\n"
        "#    define SIM_OS \"ios\"\n"
        "#  elif (defined(TARGET_OS_TV) && TARGET_OS_TV) || defined(__ENVIRONMENT_TV_OS_VERSION_MIN_REQUIRED__)\n"
        "#    define SIM_OS \"tvos\"\n"
        "#  elif (defined(TARGET_OS_WATCH) && TARGET_OS_WATCH) || defined(__ENVIRONMENT_WATCH_OS_VERSION_MIN_REQUIRED__)\n"
        "#    define SIM_OS \"watchos\"\n"
        "#  elif (defined(TARGET_OS_VISION) && TARGET_OS_VISION)\n"
        "#    define SIM_OS \"visionos\"\n"
        "#  elif (defined(TARGET_OS_DRIVERKIT) && TARGET_OS_DRIVERKIT)\n"
        "#    define SIM_OS \"driverkit\"\n"
        "#  elif (defined(TARGET_OS_OSX) && TARGET_OS_OSX) || defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)\n"
        "#    define SIM_OS \"macos\"\n"
        "#  else\n"
        "#    define SIM_OS \"unknown_apple\"\n"
        "#  endif\n"
        "#elif defined(_WIN32)\n"
        "#  define SIM_OS \"windows\"\n"
        "#  if defined(_MSC_VER)\n"
        "#    define SIM_ENV \"msvc\"\n"
        "#  else\n"
        "#    define SIM_ENV \"gnu\"\n"
        "#  endif\n"
        "#else\n"
        "#  define SIM_OS \"unknown\"\n"
        "#  define SIM_ENV \"\"\n"
        "#endif\n"
        "#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)\n"
        "#  define SIM_END \"big\"\n"
        "#else\n"
        "#  define SIM_END \"little\"\n"
        "#endif\n"
        "extern const char sim_cxx_target_marker[] =\n"
        "    \"SIM_CXX_TARGET|\" SIM_A \"|\" SIM_P \"|\" SIM_OS \"|\" SIM_ENV \"|\" SIM_ABI \"|\" SIM_END \"|\" SIM_FABI \"|END\";\n"
    )
    _sim_safe_stage_write("${_probe_src}" "${_probe_code}" _stage_ok _stage_err)
    if(NOT _stage_ok)
        set(${out_ok} FALSE PARENT_SCOPE)
        set(${out_err} "C++ target ABI probe staging failed: ${_stage_err}" PARENT_SCOPE)
        return()
    endif()

    set(_saved_tc_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(_had_tc_cfg FALSE)
    if(DEFINED CMAKE_TRY_COMPILE_CONFIGURATION)
        set(_had_tc_cfg TRUE)
        set(_saved_tc_cfg "${CMAKE_TRY_COMPILE_CONFIGURATION}")
    endif()
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(_extra_flags "")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(_extra_flags -fno-lto)
    endif()

    set(_probe_cfgs ${cfg_list})
    if(NOT _probe_cfgs)
        set(_probe_cfgs "Release")
    endif()

    set(_first_cfg "")
    set(_first_marker "")
    set(_cfg_idx 0)
    set(_p_arch "")
    set(_p_ptr "")
    set(_p_os "")
    set(_p_env "")
    set(_p_abi "")
    set(_p_end "")
    set(_p_fabi "")
    set(_probe_err "")

    foreach(_pcfg ${_probe_cfgs})
        string(TOUPPER "${_pcfg}" _pcfg_upper)
        set(_pcfg_cxx_flags "")
        if(DEFINED CMAKE_CXX_FLAGS_${_pcfg_upper})
            set(_pcfg_cxx_flags "${CMAKE_CXX_FLAGS_${_pcfg_upper}}")
        endif()
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${_pcfg}")
        set(_probe_lib "${_probe_dir}/libsim_cxx_probe_${_cfg_idx}.a")
        file(REMOVE "${_probe_lib}")
        if(_sim_is_multiconfig)
            try_compile(_tc_ok "${_probe_dir}/build_${_cfg_idx}" SOURCES "${_probe_src}"
                COMPILE_DEFINITIONS ${_extra_flags}
                CMAKE_FLAGS
                    "-DCMAKE_CONFIGURATION_TYPES:STRING=${_pcfg}"
                    "-DCMAKE_CXX_FLAGS_${_pcfg_upper}:STRING=${_pcfg_cxx_flags}"
                COPY_FILE "${_probe_lib}"
                OUTPUT_VARIABLE _tc_out
            )
        else()
            try_compile(_tc_ok "${_probe_dir}/build_${_cfg_idx}" SOURCES "${_probe_src}"
                COMPILE_DEFINITIONS ${_extra_flags}
                CMAKE_FLAGS
                    "-DCMAKE_BUILD_TYPE:STRING=${_pcfg}"
                    "-DCMAKE_CXX_FLAGS_${_pcfg_upper}:STRING=${_pcfg_cxx_flags}"
                COPY_FILE "${_probe_lib}"
                OUTPUT_VARIABLE _tc_out
            )
        endif()
        math(EXPR _cfg_idx "${_cfg_idx} + 1")
        if(NOT _tc_ok OR NOT EXISTS "${_probe_lib}")
            set(_probe_err "C++ target ABI probe failed to compile for configuration '${_pcfg}'")
            break()
        endif()
        file(STRINGS "${_probe_lib}" _matches
            REGEX "SIM_CXX_TARGET\\|[^|]*\\|[^|]*\\|[^|]*\\|[^|]*\\|[^|]*\\|[^|]*\\|[^|]*\\|END")
        set(_all_markers "")
        foreach(_mline ${_matches})
            string(REGEX MATCHALL
                "SIM_CXX_TARGET\\|[^|]*\\|[^|]*\\|[^|]*\\|[^|]*\\|[^|]*\\|[^|]*\\|[^|]*\\|END"
                _line_markers "${_mline}")
            if(_line_markers)
                list(APPEND _all_markers ${_line_markers})
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _all_markers)
        list(LENGTH _all_markers _n_markers)
        if(_n_markers EQUAL 0)
            set(_probe_err "failed to read C++ target ABI probe marker for configuration '${_pcfg}'")
            break()
        elseif(_n_markers GREATER 1)
            string(JOIN ", " _slices_str ${_all_markers})
            set(_probe_err
                "multiple C++ target ABI slices in configuration '${_pcfg}' (${_slices_str}); single Rust archive cannot satisfy multi-slice binary")
            break()
        endif()
        list(GET _all_markers 0 _m0)
        if(_first_marker STREQUAL "")
            set(_first_cfg "${_pcfg}")
            set(_first_marker "${_m0}")
        elseif(NOT _m0 STREQUAL _first_marker)
            set(_probe_err
                "conflicting C++ target ABIs across configurations '${_first_cfg}' (${_first_marker}) and '${_pcfg}' (${_m0}); single Rust archive cannot satisfy both")
            break()
        endif()
    endforeach()

    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_saved_tc_type}")
    if(_had_tc_cfg)
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${_saved_tc_cfg}")
    else()
        unset(CMAKE_TRY_COMPILE_CONFIGURATION)
    endif()

    if(NOT _probe_err STREQUAL "")
        set(${out_ok} FALSE PARENT_SCOPE)
        set(${out_err} "${_probe_err}" PARENT_SCOPE)
        return()
    endif()

    if(_first_marker MATCHES "SIM_CXX_TARGET\\|([^|]*)\\|([^|]*)\\|([^|]*)\\|([^|]*)\\|([^|]*)\\|([^|]*)\\|([^|]*)\\|END")
        set(_p_arch "${CMAKE_MATCH_1}")
        set(_p_ptr "${CMAKE_MATCH_2}")
        set(_p_os "${CMAKE_MATCH_3}")
        set(_p_env "${CMAKE_MATCH_4}")
        set(_p_abi "${CMAKE_MATCH_5}")
        set(_p_end "${CMAKE_MATCH_6}")
        set(_p_fabi "${CMAKE_MATCH_7}")
        if(CMAKE_SIZEOF_VOID_P)
            math(EXPR _cmake_ptr_bits "${CMAKE_SIZEOF_VOID_P} * 8")
            if(NOT "${_p_ptr}" STREQUAL "${_cmake_ptr_bits}")
                set(${out_ok} FALSE PARENT_SCOPE)
                set(${out_err} "C++ pointer width (${_p_ptr}-bit) conflicts with CMAKE_SIZEOF_VOID_P (${_cmake_ptr_bits}-bit)" PARENT_SCOPE)
                return()
            endif()
        endif()
        if(_p_arch STREQUAL "unknown" OR _p_ptr STREQUAL "unknown" OR
           _p_os STREQUAL "unknown" OR _p_os STREQUAL "unknown_apple" OR
           _p_abi MATCHES "^unknown" OR _p_fabi MATCHES "^unknown")
            set(${out_ok} FALSE PARENT_SCOPE)
            set(${out_err} "unsupported C++ target (${_p_arch}/${_p_ptr}/${_p_os}/${_p_env}/${_p_abi}/${_p_fabi})" PARENT_SCOPE)
            return()
        endif()
        set(${out_ok} TRUE PARENT_SCOPE)
        set(${out_arch} "${_p_arch}" PARENT_SCOPE)
        set(${out_ptr} "${_p_ptr}" PARENT_SCOPE)
        set(${out_os} "${_p_os}" PARENT_SCOPE)
        set(${out_env} "${_p_env}" PARENT_SCOPE)
        set(${out_abi} "${_p_abi}" PARENT_SCOPE)
        set(${out_endian} "${_p_end}" PARENT_SCOPE)
        set(${out_fabi} "${_p_fabi}" PARENT_SCOPE)
        set(${out_err} "" PARENT_SCOPE)
    else()
        set(${out_ok} FALSE PARENT_SCOPE)
        set(${out_err} "malformed C++ target ABI probe marker" PARENT_SCOPE)
    endif()
endfunction()

# Validate a candidate Rust target triple against the probed C++ toolchain via `rustc --print cfg`
# (#1224 R5-1A-P1-3, #1246 R6-1A-P1-3, P2-1, P2-2).
function(_sim_validate_rust_target rustc_exe cand_triple cxx_arch cxx_ptr cxx_os cxx_env cxx_abi cxx_end cxx_fabi out_ok out_reason)
    execute_process(
        COMMAND "${rustc_exe}" --print cfg --target "${cand_triple}"
        OUTPUT_VARIABLE _cfg_out
        ERROR_VARIABLE _cfg_err
        RESULT_VARIABLE _cfg_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _cfg_rc EQUAL 0)
        string(REPLACE "\n" " | " _cfg_err_one "${_cfg_err}")
        set(${out_ok} FALSE PARENT_SCOPE)
        set(${out_reason} "rustc --print cfg --target ${cand_triple} failed (${_cfg_err_one})" PARENT_SCOPE)
        return()
    endif()
    set(_r_arch "")
    set(_r_ptr "")
    set(_r_os "")
    set(_r_env "")
    set(_r_has_abi FALSE)
    set(_r_abi "")
    set(_r_end "")
    if(_cfg_out MATCHES "target_arch=\"([^\"]*)\"")
        set(_r_arch "${CMAKE_MATCH_1}")
    endif()
    if(_cfg_out MATCHES "target_pointer_width=\"([^\"]*)\"")
        set(_r_ptr "${CMAKE_MATCH_1}")
    endif()
    if(_cfg_out MATCHES "target_os=\"([^\"]*)\"")
        set(_r_os "${CMAKE_MATCH_1}")
    endif()
    if(_cfg_out MATCHES "target_env=\"([^\"]*)\"")
        set(_r_env "${CMAKE_MATCH_1}")
    endif()
    if(_cfg_out MATCHES "target_abi=\"([^\"]*)\"")
        set(_r_has_abi TRUE)
        set(_r_abi "${CMAKE_MATCH_1}")
    endif()
    if(_cfg_out MATCHES "target_endian=\"([^\"]*)\"")
        set(_r_end "${CMAKE_MATCH_1}")
    endif()

    # Older rustc releases (e.g. 1.75) omit target_abi from --print cfg; resolve verified triples
    # explicitly and fail closed on unverifiable triples instead of assuming empty ABI (#1246 P2-2).
    if(NOT _r_has_abi)
        if(cand_triple MATCHES "^(x86_64|i686|aarch64|riscv64gc)-unknown-linux-(gnu|musl)$" OR
           cand_triple MATCHES "^(x86_64|aarch64)-apple-darwin$" OR
           cand_triple MATCHES "^(x86_64|aarch64)-pc-windows-(msvc|gnu)$")
            set(_r_abi "")
        elseif(cand_triple STREQUAL "x86_64-unknown-linux-gnux32")
            set(_r_abi "x32")
        elseif(cand_triple MATCHES "^powerpc64le-unknown-linux-(gnu|musl)$")
            set(_r_abi "elfv2")
        elseif(cand_triple MATCHES "^powerpc64-unknown-linux-(gnu|musl)$")
            set(_r_abi "elfv1")
        elseif(cand_triple MATCHES "^(x86_64|aarch64)-pc-windows-gnullvm$")
            set(_r_abi "llvm")
        elseif(cand_triple MATCHES "^arm(v7)?-unknown-linux-(gnu|musl)eabihf$")
            set(_r_abi "eabihf")
        elseif(cand_triple MATCHES "^arm(v7)?-unknown-linux-(gnu|musl)eabi$")
            set(_r_abi "eabi")
        elseif(cand_triple MATCHES "^(x86_64|aarch64)-apple-(ios|tvos|watchos|visionos)-sim$")
            set(_r_abi "sim")
        elseif(cand_triple MATCHES "^(x86_64|aarch64)-apple-ios-macabi$")
            set(_r_abi "macabi")
        else()
            set(${out_ok} FALSE PARENT_SCOPE)
            set(${out_reason}
                "rustc --print cfg omitted target_abi for '${cand_triple}'; cannot verify C++/Rust ABI compatibility"
                PARENT_SCOPE)
            return()
        endif()
    endif()

    if(NOT "${_r_arch}" STREQUAL "${cxx_arch}" OR
       NOT "${_r_ptr}" STREQUAL "${cxx_ptr}" OR
       NOT "${_r_os}" STREQUAL "${cxx_os}" OR
       NOT "${_r_env}" STREQUAL "${cxx_env}" OR
       NOT "${_r_abi}" STREQUAL "${cxx_abi}" OR
       NOT "${_r_end}" STREQUAL "${cxx_end}")
        set(${out_ok} FALSE PARENT_SCOPE)
        set(${out_reason}
            "Rust target '${cand_triple}' (arch=${_r_arch},ptr=${_r_ptr},os=${_r_os},env=${_r_env},abi=${_r_abi},endian=${_r_end}) is ABI-incompatible with C++ toolchain (arch=${cxx_arch},ptr=${cxx_ptr},os=${cxx_os},env=${cxx_env},abi=${cxx_abi},endian=${cxx_end})"
            PARENT_SCOPE)
        return()
    endif()

    # Enforce RISC-V floating-point calling convention parity (lp64d vs lp64f/lp64) (#1246 R6-1A-P1-3).
    if(cxx_arch STREQUAL "riscv64" OR _r_arch STREQUAL "riscv64")
        if(cand_triple MATCHES "^riscv64gc-unknown-linux-(gnu|musl)$")
            if(NOT cxx_fabi STREQUAL "lp64d")
                set(${out_ok} FALSE PARENT_SCOPE)
                set(${out_reason}
                    "Rust target '${cand_triple}' requires RISC-V double-float ABI 'lp64d', but C++ toolchain uses '${cxx_fabi}'"
                    PARENT_SCOPE)
                return()
            endif()
        else()
            set(${out_ok} FALSE PARENT_SCOPE)
            set(${out_reason}
                "cannot verify RISC-V float ABI for Rust target '${cand_triple}' against C++ float ABI '${cxx_fabi}'"
                PARENT_SCOPE)
            return()
        endif()
    endif()

    set(${out_ok} TRUE PARENT_SCOPE)
    set(${out_reason} "" PARENT_SCOPE)
endfunction()

set(_sim_missing_competitors "")

# ============================================================================
# 1. Core Serval (cheetah_rateless) library from parent repo (zero repo pollution)
# ============================================================================
if(NOT TARGET cheetah_rateless)
    set(BUILD_TESTING OFF)
    set(CHEETAH_RATELESS_BUILD_TESTS OFF)
    set(CHEETAH_RATELESS_BUILD_BENCHMARKS OFF)
    set(CHEETAH_RATELESS_BUILD_EXAMPLES OFF)
    set(CHEETAH_RATELESS_INSTALL OFF)
    set(SERVAL_BUILD_COMPETITORS OFF)
    set(SERVAL_BUILD_C_API OFF)
    add_subdirectory("${SERVAL_REPO_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/serval_build" EXCLUDE_FROM_ALL)
endif()

set(SIM_CXX_FLAGS
    -Wall -Wextra
    $<$<CONFIG:Debug>:-O0> $<$<CONFIG:Debug>:-g>
    $<$<NOT:$<CONFIG:Debug>>:-O3>
)
if(SIM_WARNINGS_AS_ERRORS)
    list(APPEND SIM_CXX_FLAGS -Werror)
endif()

set(_sim_comp_opt_flags
    $<$<CONFIG:Debug>:-O0> $<$<CONFIG:Debug>:-g>
    $<$<NOT:$<CONFIG:Debug>>:-O3> $<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>
    -w
)
if(NOT CMAKE_CROSSCOMPILING)
    list(APPEND _sim_comp_opt_flags -march=native)
endif()

# ============================================================================
# 2. Optional Mode 1 Competitors: Wirehair (V1 + V2) and RaptorQ (Self-Contained FFI)
# ============================================================================
set(SIM_HAS_WIREHAIR 0)
set(SIM_HAS_RAPTORQ 0)

set(_sim_wirehair_dir "${SIM_DEPS_DIR}/wirehair")
if(SIM_ENABLE_COMPETITORS AND EXISTS "${_sim_wirehair_dir}/CMakeLists.txt")
    if(CMAKE_CROSSCOMPILING)
        set(MARCH_NATIVE OFF)
    else()
        set(MARCH_NATIVE ON)
    endif()
    set(BUILD_TESTS OFF)
    set(BUILD_CODEC_V2 OFF)
    set(WIREHAIR_BUILD_BENCHMARKS OFF)
    set(WIREHAIR_BUILD_TOOLS OFF)
    set(BUILD_SHARED_LIBS OFF)
    set(WIREHAIR_BUILD_BOTH OFF)
    set(WIREHAIR_STRICT_WARNINGS OFF)
    add_subdirectory("${_sim_wirehair_dir}" "${CMAKE_CURRENT_BINARY_DIR}/wirehair_build" EXCLUDE_FROM_ALL)
    set(SIM_HAS_WIREHAIR 1)
    message(STATUS "[serval-sims] Mode 1 competitor enabled: wirehair (V1 + V2) from ${_sim_wirehair_dir}")
elseif(NOT SIM_ENABLE_COMPETITORS)
    message(STATUS "[serval-sims] Mode 1 competitor skipped: wirehair (disabled via SIM_ENABLE_COMPETITORS=OFF)")
else()
    set(_sim_wh_reason "not found at ${_sim_wirehair_dir}")
    list(APPEND _sim_missing_competitors "wirehair: ${_sim_wh_reason}")
    message(STATUS "[serval-sims] Mode 1 competitor skipped: wirehair (${_sim_wh_reason})")
endif()

# Self-contained simulations-only RaptorQ FFI crate targeting SIM_DEPS_DIR/raptorq authoritatively.
set(_sim_raptorq_ffi_src "${CMAKE_CURRENT_SOURCE_DIR}/adapters/raptorq_sim_ffi/src/lib.rs")
set(_sim_raptorq_ffi_inc "${CMAKE_CURRENT_SOURCE_DIR}/adapters/raptorq_sim_ffi/include")
get_filename_component(_sim_raptorq_dep_dir "${SIM_DEPS_DIR}/raptorq" ABSOLUTE)
if(SIM_ENABLE_COMPETITORS AND
   EXISTS "${_sim_raptorq_ffi_src}" AND NOT IS_DIRECTORY "${_sim_raptorq_ffi_src}" AND
   EXISTS "${_sim_raptorq_ffi_inc}/raptorq_sim_ffi.h" AND NOT IS_DIRECTORY "${_sim_raptorq_ffi_inc}/raptorq_sim_ffi.h" AND
   EXISTS "${_sim_raptorq_dep_dir}/Cargo.toml" AND NOT IS_DIRECTORY "${_sim_raptorq_dep_dir}/Cargo.toml")
    set(_sim_local_rust_bin "${SIM_TOOLS_DIR}/rust-1.93.0/bin")
    # Replace empty or -NOTFOUND cache entries when bundled toolchain exists, preserving valid overrides.
    if(NOT SIM_CARGO_EXECUTABLE)
        if(EXISTS "${_sim_local_rust_bin}/cargo")
            set(SIM_CARGO_EXECUTABLE "${_sim_local_rust_bin}/cargo" CACHE FILEPATH
                "Cargo executable for simulations RaptorQ FFI" FORCE)
        else()
            find_program(SIM_CARGO_EXECUTABLE cargo)
        endif()
    endif()
    if(NOT SIM_RUSTC_EXECUTABLE)
        if(EXISTS "${_sim_local_rust_bin}/rustc")
            set(SIM_RUSTC_EXECUTABLE "${_sim_local_rust_bin}/rustc" CACHE FILEPATH
                "Rustc executable for simulations RaptorQ FFI" FORCE)
        else()
            find_program(SIM_RUSTC_EXECUTABLE rustc)
        endif()
    endif()

    set(_sim_rq_lock_src "${CMAKE_CURRENT_SOURCE_DIR}/adapters/raptorq_sim_ffi/Cargo.lock")
    set(_sim_rq_gfni_rs "${_sim_raptorq_dep_dir}/src/octets_gfni.rs")
    file(GLOB_RECURSE _sim_rq_dep_rs CONFIGURE_DEPENDS "${_sim_raptorq_dep_dir}/src/*.rs")
    list(SORT _sim_rq_dep_rs)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${_sim_raptorq_dep_dir}/Cargo.toml"
        "${_sim_rq_lock_src}"
        "${_sim_raptorq_ffi_src}"
        ${_sim_rq_dep_rs}
    )

    # Resolve single-config vs multi-config generator configuration names cleanly (#1224 P2-4).
    if(_sim_is_multiconfig)
        set(_sim_rq_configs ${CMAKE_CONFIGURATION_TYPES})
    else()
        set(_sim_rq_configs "${_sim_single_cfg}")
    endif()
    list(REMOVE_DUPLICATES _sim_rq_configs)

    set(_sim_rust_ok FALSE)
    set(_sim_rust_skip_reason "cargo/rustc not found")
    set(_sim_rq_crate_dir "${CMAKE_CURRENT_BINARY_DIR}/raptorq_sim_ffi")
    set(_sim_rq_manifest "${_sim_rq_crate_dir}/Cargo.toml")
    set(_sim_rq_target_base "${CMAKE_CURRENT_BINARY_DIR}/raptorq_sim_target")
    set(_sim_rq_archive_name "libraptorq_sim_ffi.a")

    if(SIM_CARGO_EXECUTABLE AND SIM_RUSTC_EXECUTABLE AND EXISTS "${_sim_rq_lock_src}")
        execute_process(
            COMMAND "${SIM_RUSTC_EXECUTABLE}" -vV
            OUTPUT_VARIABLE _sim_rustc_vv_out
            RESULT_VARIABLE _sim_rustc_vv_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        set(_sim_rustc_semver "")
        set(_sim_rust_host_triple "")
        set(_sim_target_ok FALSE)
        if(_sim_rustc_vv_rc EQUAL 0 AND _sim_rustc_vv_out MATCHES "rustc ([0-9]+\\.[0-9]+\\.[0-9]+)")
            set(_sim_rustc_semver "${CMAKE_MATCH_1}")
            if(_sim_rustc_vv_out MATCHES "host: ([^\r\n]+)")
                set(_sim_rust_host_triple "${CMAKE_MATCH_1}")
                string(STRIP "${_sim_rust_host_triple}" _sim_rust_host_triple)
            endif()

            # Probe effective C++ compiler target ABI/pointer width/arch/OS across ALL enabled configs
            # (#1224 R5-1A-P1-3, #1246 R6-1A-P1-2, R6-1A-P1-3, R6-1A-P1-4, P2-1).
            _sim_probe_cxx_target(
                "${_sim_rq_configs}"
                _sim_cxx_probe_ok _sim_cxx_arch _sim_cxx_ptr _sim_cxx_os
                _sim_cxx_env _sim_cxx_abi _sim_cxx_endian _sim_cxx_fabi _sim_cxx_probe_err
            )

            set(_sim_rust_target "")
            set(_sim_target_err "")
            if(NOT _sim_cxx_probe_ok)
                set(_sim_target_err "${_sim_cxx_probe_err}")
            else()
                # When cross-compiling, verify CMake's declared CMAKE_SYSTEM_PROCESSOR is recognized and
                # agrees with the actual C++ compiler output so misconfigured cross-toolchains fail closed
                # (#1246 R6-1A-P1-5).
                if(CMAKE_CROSSCOMPILING AND NOT "${CMAKE_SYSTEM_PROCESSOR}" STREQUAL "")
                    set(_sim_decl_arch "")
                    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
                        set(_sim_decl_arch "x86_64")
                    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
                        set(_sim_decl_arch "aarch64")
                    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(i[3-6]86|x86)$")
                        set(_sim_decl_arch "x86")
                    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm|armv7|armv7l|armv7-a|armv7a|armv7hf|armhf)$")
                        set(_sim_decl_arch "arm")
                    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv64)$")
                        set(_sim_decl_arch "riscv64")
                    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ppc64le|powerpc64le|ppc64|powerpc64)$")
                        set(_sim_decl_arch "powerpc64")
                    endif()
                    if(NOT _sim_decl_arch)
                        set(_sim_target_err
                            "unrecognized cross-compile CMAKE_SYSTEM_PROCESSOR='${CMAKE_SYSTEM_PROCESSOR}' (cannot verify against C++ compiler target arch '${_sim_cxx_arch}')")
                    elseif(NOT _sim_decl_arch STREQUAL _sim_cxx_arch)
                        set(_sim_target_err
                            "C++ compiler target arch '${_sim_cxx_arch}' conflicts with cross-compile CMAKE_SYSTEM_PROCESSOR='${CMAKE_SYSTEM_PROCESSOR}' (normalized '${_sim_decl_arch}')")
                    endif()
                endif()

                # Derive default candidate Rust triple from the probed C++ compiler ABI.
                set(_sim_default_triple "")
                if(_sim_cxx_os STREQUAL "linux")
                    if(_sim_cxx_arch STREQUAL "x86_64" AND _sim_cxx_ptr STREQUAL "64" AND _sim_cxx_abi STREQUAL "")
                        set(_sim_default_triple "x86_64-unknown-linux-${_sim_cxx_env}")
                    elseif(_sim_cxx_arch STREQUAL "x86_64" AND _sim_cxx_ptr STREQUAL "32" AND _sim_cxx_abi STREQUAL "x32")
                        set(_sim_default_triple "x86_64-unknown-linux-gnux32")
                    elseif(_sim_cxx_arch STREQUAL "x86" AND _sim_cxx_ptr STREQUAL "32")
                        set(_sim_default_triple "i686-unknown-linux-${_sim_cxx_env}")
                    elseif(_sim_cxx_arch STREQUAL "aarch64" AND _sim_cxx_ptr STREQUAL "64")
                        set(_sim_default_triple "aarch64-unknown-linux-${_sim_cxx_env}")
                    elseif(_sim_cxx_arch STREQUAL "riscv64" AND _sim_cxx_ptr STREQUAL "64" AND _sim_cxx_fabi STREQUAL "lp64d")
                        set(_sim_default_triple "riscv64gc-unknown-linux-${_sim_cxx_env}")
                    elseif(_sim_cxx_arch STREQUAL "powerpc64" AND _sim_cxx_ptr STREQUAL "64" AND _sim_cxx_endian STREQUAL "little" AND _sim_cxx_abi STREQUAL "elfv2")
                        set(_sim_default_triple "powerpc64le-unknown-linux-${_sim_cxx_env}")
                    endif()
                elseif(_sim_cxx_os STREQUAL "macos")
                    if(_sim_cxx_arch STREQUAL "x86_64" AND _sim_cxx_ptr STREQUAL "64" AND _sim_cxx_abi STREQUAL "")
                        set(_sim_default_triple "x86_64-apple-darwin")
                    elseif(_sim_cxx_arch STREQUAL "aarch64" AND _sim_cxx_ptr STREQUAL "64" AND _sim_cxx_abi STREQUAL "")
                        set(_sim_default_triple "aarch64-apple-darwin")
                    endif()
                elseif(_sim_cxx_os STREQUAL "windows")
                    if(_sim_cxx_arch STREQUAL "x86_64" AND _sim_cxx_ptr STREQUAL "64" AND _sim_cxx_abi STREQUAL "")
                        set(_sim_default_triple "x86_64-pc-windows-${_sim_cxx_env}")
                    elseif(_sim_cxx_arch STREQUAL "aarch64" AND _sim_cxx_ptr STREQUAL "64" AND _sim_cxx_abi STREQUAL "")
                        set(_sim_default_triple "aarch64-pc-windows-${_sim_cxx_env}")
                    endif()
                endif()

                if(NOT _sim_target_err)
                    if(SIM_RUST_TARGET)
                        _sim_validate_rust_target(
                            "${SIM_RUSTC_EXECUTABLE}" "${SIM_RUST_TARGET}"
                            "${_sim_cxx_arch}" "${_sim_cxx_ptr}" "${_sim_cxx_os}"
                            "${_sim_cxx_env}" "${_sim_cxx_abi}" "${_sim_cxx_endian}" "${_sim_cxx_fabi}"
                            _v_ok _v_reason
                        )
                        if(_v_ok)
                            set(_sim_rust_target "${SIM_RUST_TARGET}")
                        else()
                            set(_sim_target_err "SIM_RUST_TARGET mismatch: ${_v_reason}")
                        endif()
                    else()
                        set(_sim_cand_list "")
                        if(NOT "$ENV{CARGO_BUILD_TARGET}" STREQUAL "")
                            list(APPEND _sim_cand_list "$ENV{CARGO_BUILD_TARGET}")
                        endif()
                        if(NOT CMAKE_CROSSCOMPILING AND _sim_rust_host_triple)
                            list(APPEND _sim_cand_list "${_sim_rust_host_triple}")
                        endif()
                        if(_sim_default_triple)
                            list(APPEND _sim_cand_list "${_sim_default_triple}")
                        endif()
                        list(REMOVE_DUPLICATES _sim_cand_list)
                        set(_sim_last_v_reason "")
                        foreach(_cand ${_sim_cand_list})
                            _sim_validate_rust_target(
                                "${SIM_RUSTC_EXECUTABLE}" "${_cand}"
                                "${_sim_cxx_arch}" "${_sim_cxx_ptr}" "${_sim_cxx_os}"
                                "${_sim_cxx_env}" "${_sim_cxx_abi}" "${_sim_cxx_endian}" "${_sim_cxx_fabi}"
                                _v_ok _v_reason
                            )
                            if(_v_ok)
                                set(_sim_rust_target "${_cand}")
                                break()
                            else()
                                set(_sim_last_v_reason "${_v_reason}")
                            endif()
                        endforeach()
                        if(NOT _sim_rust_target)
                            if(_sim_last_v_reason)
                                set(_sim_target_err "${_sim_last_v_reason}")
                            else()
                                set(_sim_target_err
                                    "cannot determine ABI-compatible Rust target for C++ ${_sim_cxx_arch}/${_sim_cxx_ptr}/${_sim_cxx_os}/${_sim_cxx_env}/${_sim_cxx_abi}/${_sim_cxx_fabi}")
                            endif()
                        endif()
                    endif()
                endif()
            endif()

            if(_sim_target_err)
                set(_sim_rust_skip_reason "${_sim_target_err}")
            else()
                # Fast x86/x86_64 GFNI intrinsic minimum gate (1.89.0) keyed on the resolved Rust target.
                set(_sim_min_rustc "1.70.0")
                set(_sim_min_rustc_reason "baseline")
                if(_sim_rust_target MATCHES "^(x86_64|i[3-6]86)-" AND EXISTS "${_sim_rq_gfni_rs}")
                    file(READ "${_sim_rq_gfni_rs}" _sim_rq_gfni_text)
                    if(_sim_rq_gfni_text MATCHES "_mm512_gf2p8affine_epi64_epi8")
                        set(_sim_min_rustc "1.89.0")
                        set(_sim_min_rustc_reason "x86/x86_64 GFNI intrinsic _mm512_gf2p8affine_epi64_epi8")
                    endif()
                endif()
                if(_sim_rustc_semver VERSION_LESS "${_sim_min_rustc}")
                    set(_sim_rust_skip_reason
                        "raptorq requires rustc >= ${_sim_min_rustc} (${_sim_min_rustc_reason}), found rustc ${_sim_rustc_semver}")
                else()
                    # Query exact staticlib filename for the resolved Rust target (#1224 P2-5, #1246 R6-1A-P1-7).
                    set(_sim_rq_empty_rs "${_sim_rq_crate_dir}/empty_probe.rs")
                    _sim_safe_stage_write("${_sim_rq_empty_rs}" "" _rq_empty_ok _rq_empty_err)
                    if(NOT _rq_empty_ok)
                        set(_sim_rust_skip_reason "${_rq_empty_err}")
                    else()
                        execute_process(
                            COMMAND "${SIM_RUSTC_EXECUTABLE}"
                                --crate-name raptorq_sim_ffi
                                --crate-type staticlib
                                --print file-names
                                --target "${_sim_rust_target}"
                                "${_sim_rq_empty_rs}"
                            OUTPUT_VARIABLE _sim_rq_fnames_out
                            ERROR_VARIABLE _sim_rq_fnames_err
                            RESULT_VARIABLE _sim_rq_fnames_rc
                            OUTPUT_STRIP_TRAILING_WHITESPACE
                            ERROR_STRIP_TRAILING_WHITESPACE
                        )
                        if(_sim_rq_fnames_rc EQUAL 0 AND NOT _sim_rq_fnames_out STREQUAL "")
                            string(REGEX REPLACE "\r?\n.*" "" _sim_rq_archive_name "${_sim_rq_fnames_out}")
                            set(_sim_target_ok TRUE)
                        else()
                            string(REPLACE "\n" " | " _sim_rq_fn_one "${_sim_rq_fnames_err}")
                            set(_sim_rust_skip_reason
                                "rustc --print file-names --target ${_sim_rust_target} failed (${_sim_rq_fn_one})")
                        endif()
                    endif()
                endif()
            endif()
        else()
            set(_sim_rust_skip_reason "failed to parse rustc -vV output")
        endif()

        if(_sim_target_ok)
            set(_sim_is_native_rust FALSE)
            if(NOT CMAKE_CROSSCOMPILING AND
               _sim_rust_host_triple AND
               _sim_rust_target STREQUAL _sim_rust_host_triple)
                set(_sim_is_native_rust TRUE)
            endif()

            # Preserve caller CARGO_ENCODED_RUSTFLAGS / RUSTFLAGS literally following Cargo 1.93
            # precedence (DEFINED ENV{CARGO_ENCODED_RUSTFLAGS} wins even when explicitly empty);
            # prepend -C target-cpu=native before caller flags so caller overrides win
            # (#1224 P2-1, P2-2; #1246 P2-3, P2-4).
            string(ASCII 31 _sim_us)
            if(DEFINED ENV{CARGO_ENCODED_RUSTFLAGS})
                set(_sim_caller_encoded_rf "$ENV{CARGO_ENCODED_RUSTFLAGS}")
                set(_sim_rq_flag_var "CARGO_ENCODED_RUSTFLAGS")
                set(_sim_rq_unset_var "RUSTFLAGS")
                set(_sim_rq_debug_defined TRUE)
                set(_sim_rq_release_defined TRUE)
                set(_sim_rq_val_debug "${_sim_caller_encoded_rf}")
                if(_sim_is_native_rust)
                    if(_sim_caller_encoded_rf STREQUAL "")
                        set(_sim_rq_val_release "-C${_sim_us}target-cpu=native")
                    else()
                        set(_sim_rq_val_release "-C${_sim_us}target-cpu=native${_sim_us}${_sim_caller_encoded_rf}")
                    endif()
                else()
                    set(_sim_rq_val_release "${_sim_caller_encoded_rf}")
                endif()
            else()
                set(_sim_rq_flag_var "RUSTFLAGS")
                set(_sim_rq_unset_var "CARGO_ENCODED_RUSTFLAGS")
                if(DEFINED ENV{RUSTFLAGS})
                    set(_sim_caller_rf "$ENV{RUSTFLAGS}")
                    set(_sim_rq_debug_defined TRUE)
                    set(_sim_rq_val_debug "${_sim_caller_rf}")
                else()
                    set(_sim_caller_rf "")
                    set(_sim_rq_debug_defined FALSE)
                    set(_sim_rq_val_debug "")
                endif()
                if(_sim_is_native_rust)
                    set(_sim_rq_release_defined TRUE)
                    if(_sim_caller_rf STREQUAL "")
                        set(_sim_rq_val_release "-C target-cpu=native")
                    else()
                        set(_sim_rq_val_release "-C target-cpu=native ${_sim_caller_rf}")
                    endif()
                else()
                    set(_sim_rq_release_defined ${_sim_rq_debug_defined})
                    set(_sim_rq_val_release "${_sim_caller_rf}")
                endif()
            endif()

            # Stage TOML-escaped manifest, pinned Cargo.lock, and literal flag files safely via child I/O.
            _sim_toml_escape("${_sim_raptorq_ffi_src}" _sim_rq_ffi_src_toml)
            _sim_toml_escape("${_sim_raptorq_dep_dir}" _sim_rq_dep_dir_toml)
            string(CONCAT _sim_rq_manifest_content
                "[package]\n"
                "name = \"raptorq_sim_ffi\"\n"
                "version = \"0.1.0\"\n"
                "edition = \"2021\"\n"
                "publish = false\n\n"
                "[lib]\n"
                "name = \"raptorq_sim_ffi\"\n"
                "path = \"${_sim_rq_ffi_src_toml}\"\n"
                "crate-type = [\"staticlib\"]\n\n"
                "[dependencies]\n"
                "raptorq = { path = \"${_sim_rq_dep_dir_toml}\" }\n\n"
                "[profile.release]\n"
                "opt-level = 3\n"
                "lto = \"fat\"\n"
                "codegen-units = 1\n"
                "panic = \"abort\"\n\n"
                "[profile.dev]\n"
                "opt-level = 0\n"
                "panic = \"abort\"\n"
            )
            set(_sim_rq_flags_debug_file "${_sim_rq_crate_dir}/flags_debug.txt")
            set(_sim_rq_flags_release_file "${_sim_rq_crate_dir}/flags_release.txt")
            set(_sim_rq_stage_ok TRUE)
            set(_sim_rq_stage_err "")
            _sim_safe_stage_write("${_sim_rq_manifest}" "${_sim_rq_manifest_content}" _sim_rq_stage_ok _sim_rq_stage_err)
            if(_sim_rq_stage_ok)
                _sim_safe_stage_copy("${_sim_rq_lock_src}" "${_sim_rq_crate_dir}/Cargo.lock" _sim_rq_stage_ok _sim_rq_stage_err)
            endif()
            if(_sim_rq_stage_ok)
                _sim_safe_stage_write("${_sim_rq_flags_debug_file}" "${_sim_rq_val_debug}" _sim_rq_stage_ok _sim_rq_stage_err)
            endif()
            if(_sim_rq_stage_ok)
                _sim_safe_stage_write("${_sim_rq_flags_release_file}" "${_sim_rq_val_release}" _sim_rq_stage_ok _sim_rq_stage_err)
            endif()

            if(NOT _sim_rq_stage_ok)
                set(_sim_rust_skip_reason "${_sim_rq_stage_err}")
            else()
                # Content-keyed probe AND build directories prevent backdated-mtime edits from reusing stale
                # archives across reconfigure + build (#1224 R5-1A-P1-5, #1246 R6-1A-P1-1, P2-3, P2-4).
                file(SHA256 "${_sim_rq_flags_debug_file}" _sim_rq_fd_sha)
                file(SHA256 "${_sim_rq_flags_release_file}" _sim_rq_fr_sha)
                set(_sim_rq_fp_input
                    "${_sim_rustc_vv_out}|${_sim_rust_target}|${_sim_rq_archive_name}|${_sim_rq_flag_var}|${_sim_rq_debug_defined}:${_sim_rq_fd_sha}|${_sim_rq_release_defined}:${_sim_rq_fr_sha}|")
                foreach(_fp_file
                    "${_sim_rq_manifest}"
                    "${_sim_rq_crate_dir}/Cargo.lock"
                    "${_sim_raptorq_dep_dir}/Cargo.toml"
                    "${_sim_raptorq_ffi_src}"
                    ${_sim_rq_dep_rs})
                    if(EXISTS "${_fp_file}")
                        file(SHA256 "${_fp_file}" _fh)
                        string(APPEND _sim_rq_fp_input "${_fp_file}=${_fh};")
                    endif()
                endforeach()
                string(SHA256 _sim_rq_fp_hash "${_sim_rq_fp_input}")
                string(SUBSTRING "${_sim_rq_fp_hash}" 0 16 _sim_rq_fp_short)
                set(_sim_rq_probe_dir "${CMAKE_CURRENT_BINARY_DIR}/raptorq_sim_probe_${_sim_rq_fp_short}")
                set(_sim_rq_build_dir "${CMAKE_CURRENT_BINARY_DIR}/raptorq_sim_build_${_sim_rq_fp_short}")

                # Dynamically choose bracket delimiters absent from every embedded value (#1246 P2-5).
                _sim_quote_cmake_bracket("${_sim_rq_flags_debug_file}" _q_fdbg)
                _sim_quote_cmake_bracket("${_sim_rq_flags_release_file}" _q_frel)
                _sim_quote_cmake_bracket("${_sim_rq_flag_var}" _q_fvar)
                _sim_quote_cmake_bracket("${_sim_rq_unset_var}" _q_uvar)
                _sim_quote_cmake_bracket("${SIM_RUSTC_EXECUTABLE}" _q_rustc)
                _sim_quote_cmake_bracket("${SIM_CARGO_EXECUTABLE}" _q_cargo)
                _sim_quote_cmake_bracket("${_sim_rust_target}" _q_target)
                _sim_quote_cmake_bracket("${_sim_rq_manifest}" _q_manifest)
                _sim_quote_cmake_bracket("${_sim_rq_probe_dir}" _q_pbase)
                _sim_quote_cmake_bracket("${_sim_rq_build_dir}" _q_bbase)
                _sim_quote_cmake_bracket("${_sim_rq_archive_name}" _q_arch)

                set(_sim_rq_runner "${_sim_rq_crate_dir}/run_cargo.cmake")
                string(CONCAT _sim_rq_runner_content
                    "if(MODE STREQUAL \"debug\")\n"
                    "    set(_prof \"dev\")\n"
                    "    set(_prof_sub \"debug\")\n"
                    "    set(_flag_file ${_q_fdbg})\n"
                    "    set(_flag_defined ${_sim_rq_debug_defined})\n"
                    "else()\n"
                    "    set(_prof \"release\")\n"
                    "    set(_prof_sub \"release\")\n"
                    "    set(_flag_file ${_q_frel})\n"
                    "    set(_flag_defined ${_sim_rq_release_defined})\n"
                    "endif()\n"
                    "set(_flag_var ${_q_fvar})\n"
                    "set(_unset_var ${_q_uvar})\n"
                    "set(_rustc_exe ${_q_rustc})\n"
                    "set(_cargo_exe ${_q_cargo})\n"
                    "set(_rust_target ${_q_target})\n"
                    "set(_manifest_path ${_q_manifest})\n"
                    "set(_archive_name ${_q_arch})\n"
                    "file(READ \"\${_flag_file}\" _flag_hex HEX)\n"
                    "string(LENGTH \"\${_flag_hex}\" _flag_hlen)\n"
                    "set(_flag_val \"\")\n"
                    "set(_fi 0)\n"
                    "while(_fi LESS _flag_hlen)\n"
                    "    string(SUBSTRING \"\${_flag_hex}\" \${_fi} 2 _fpair)\n"
                    "    if(NOT _fpair STREQUAL \"00\")\n"
                    "        math(EXPR _fbyte \"0x\${_fpair}\")\n"
                    "        string(ASCII \${_fbyte} _fch)\n"
                    "        string(APPEND _flag_val \"\${_fch}\")\n"
                    "    endif()\n"
                    "    math(EXPR _fi \"\${_fi} + 2\")\n"
                    "endwhile()\n"
                    "if(_flag_defined)\n"
                    "    set(_flag_env_arg \"\${_flag_var}=\${_flag_val}\")\n"
                    "else()\n"
                    "    set(_flag_env_arg \"--unset=\${_flag_var}\")\n"
                    "endif()\n"
                    "if(ACTION STREQUAL \"check\")\n"
                    "    set(_pbase ${_q_pbase})\n"
                    "    set(_tdir \"\${_pbase}/\${_prof_sub}\")\n"
                    "    execute_process(\n"
                    "        COMMAND \"\${CMAKE_COMMAND}\" -E env\n"
                    "            \"--unset=\${_unset_var}\"\n"
                    "            \"RUSTC=\${_rustc_exe}\"\n"
                    "            \"CARGO_BUILD_BUILD_DIR=\${_tdir}\"\n"
                    "            \"CARGO_TARGET_DIR=\${_tdir}\"\n"
                    "            \"\${_flag_env_arg}\"\n"
                    "            \"\${_cargo_exe}\" check\n"
                    "            --lib --profile \"\${_prof}\" --locked --offline\n"
                    "            --target \"\${_rust_target}\"\n"
                    "            --manifest-path \"\${_manifest_path}\"\n"
                    "            --target-dir \"\${_tdir}\"\n"
                    "        RESULT_VARIABLE _rc\n"
                    "    )\n"
                    "    if(NOT _rc EQUAL 0)\n"
                    "        message(FATAL_ERROR \"cargo check failed (rc=\${_rc})\")\n"
                    "    endif()\n"
                    "elseif(ACTION STREQUAL \"build\")\n"
                    "    set(_bbase ${_q_bbase})\n"
                    "    set(_tdir \"\${_bbase}/\${CFG_NAME}\")\n"
                    "    execute_process(\n"
                    "        COMMAND \"\${CMAKE_COMMAND}\" -E env\n"
                    "            \"--unset=\${_unset_var}\"\n"
                    "            \"RUSTC=\${_rustc_exe}\"\n"
                    "            \"CARGO_BUILD_BUILD_DIR=\${_tdir}\"\n"
                    "            \"CARGO_TARGET_DIR=\${_tdir}\"\n"
                    "            \"\${_flag_env_arg}\"\n"
                    "            \"\${_cargo_exe}\" build\n"
                    "            --profile \"\${_prof}\" --locked --offline\n"
                    "            --target \"\${_rust_target}\"\n"
                    "            --manifest-path \"\${_manifest_path}\"\n"
                    "            --target-dir \"\${_tdir}\"\n"
                    "        RESULT_VARIABLE _rc\n"
                    "    )\n"
                    "    if(NOT _rc EQUAL 0)\n"
                    "        message(FATAL_ERROR \"cargo build failed (rc=\${_rc})\")\n"
                    "    endif()\n"
                    "    set(_built_lib \"\${_tdir}/\${_rust_target}/\${_prof_sub}/\${_archive_name}\")\n"
                    "    if(NOT EXISTS \"\${_built_lib}\")\n"
                    "        message(FATAL_ERROR \"Expected built archive missing: \${_built_lib}\")\n"
                    "    endif()\n"
                    "    get_filename_component(_out_dir \"\${OUT_ARCHIVE}\" DIRECTORY)\n"
                    "    file(MAKE_DIRECTORY \"\${_out_dir}\")\n"
                    "    execute_process(\n"
                    "        COMMAND \"\${CMAKE_COMMAND}\" -E copy_if_different \"\${_built_lib}\" \"\${OUT_ARCHIVE}\"\n"
                    "        RESULT_VARIABLE _crc\n"
                    "    )\n"
                    "    if(NOT _crc EQUAL 0)\n"
                    "        message(FATAL_ERROR \"Failed to stage archive to \${OUT_ARCHIVE}\")\n"
                    "    endif()\n"
                    "else()\n"
                    "    message(FATAL_ERROR \"Unknown ACTION=\${ACTION}\")\n"
                    "endif()\n"
                )
                _sim_safe_stage_write("${_sim_rq_runner}" "${_sim_rq_runner_content}" _sim_rq_stage_ok _sim_rq_stage_err)
                if(NOT _sim_rq_stage_ok)
                    set(_sim_rust_skip_reason "${_sim_rq_stage_err}")
                else()
                    execute_process(
                        COMMAND "${CMAKE_COMMAND}" -E env
                            "RUSTC=${SIM_RUSTC_EXECUTABLE}"
                            "CARGO_BUILD_BUILD_DIR=${_sim_rq_probe_dir}/meta"
                            "CARGO_TARGET_DIR=${_sim_rq_probe_dir}/meta"
                            "${SIM_CARGO_EXECUTABLE}" metadata
                                --format-version 1
                                --locked
                                --offline
                                --manifest-path "${_sim_rq_manifest}"
                        OUTPUT_QUIET
                        ERROR_VARIABLE _sim_rq_meta_err
                        RESULT_VARIABLE _sim_rq_meta_rc
                        ERROR_STRIP_TRAILING_WHITESPACE
                    )
                    if(NOT _sim_rq_meta_rc EQUAL 0)
                        string(REPLACE "\n" " | " _sim_rq_meta_one "${_sim_rq_meta_err}")
                        set(_sim_rust_skip_reason
                            "cargo metadata --locked --offline failed (${_sim_rq_meta_one})")
                    else()
                        set(_sim_need_probe_debug FALSE)
                        set(_sim_need_probe_release FALSE)
                        foreach(_cfg ${_sim_rq_configs})
                            string(TOLOWER "${_cfg}" _cfg_lower)
                            if(_cfg_lower STREQUAL "debug")
                                set(_sim_need_probe_debug TRUE)
                            else()
                                set(_sim_need_probe_release TRUE)
                            endif()
                        endforeach()

                        set(_sim_probe_all_ok TRUE)
                        if(_sim_need_probe_debug AND _sim_probe_all_ok)
                            execute_process(
                                COMMAND "${CMAKE_COMMAND}" -DACTION=check -DMODE=debug -P "${_sim_rq_runner}"
                                OUTPUT_QUIET
                                ERROR_VARIABLE _sim_rq_check_err
                                RESULT_VARIABLE _sim_rq_check_rc
                                ERROR_STRIP_TRAILING_WHITESPACE
                            )
                            if(NOT _sim_rq_check_rc EQUAL 0)
                                set(_sim_probe_all_ok FALSE)
                                string(REPLACE "\n" " | " _sim_rq_check_one "${_sim_rq_check_err}")
                                set(_sim_rust_skip_reason
                                    "cargo check --lib --profile dev --locked --offline --target ${_sim_rust_target} failed with rustc ${_sim_rustc_semver} (${_sim_rq_check_one})")
                            endif()
                        endif()
                        if(_sim_need_probe_release AND _sim_probe_all_ok)
                            execute_process(
                                COMMAND "${CMAKE_COMMAND}" -DACTION=check -DMODE=release -P "${_sim_rq_runner}"
                                OUTPUT_QUIET
                                ERROR_VARIABLE _sim_rq_check_err
                                RESULT_VARIABLE _sim_rq_check_rc
                                ERROR_STRIP_TRAILING_WHITESPACE
                            )
                            if(NOT _sim_rq_check_rc EQUAL 0)
                                set(_sim_probe_all_ok FALSE)
                                string(REPLACE "\n" " | " _sim_rq_check_one "${_sim_rq_check_err}")
                                set(_sim_rust_skip_reason
                                    "cargo check --lib --profile release --locked --offline --target ${_sim_rust_target} failed with rustc ${_sim_rustc_semver} (${_sim_rq_check_one})")
                            endif()
                        endif()
                        if(_sim_probe_all_ok)
                            set(_sim_rust_ok TRUE)
                        endif()
                    endif()
                endif()
            endif()
        endif()
    elseif(NOT EXISTS "${_sim_rq_lock_src}")
        set(_sim_rust_skip_reason "missing pinned Cargo.lock")
    endif()

    if(_sim_rust_ok)
        # Single-config generators use the resolved configuration name directly (guarding against an
        # empty normal CMAKE_BUILD_TYPE shadowing cache under CMP0126); multi-config uses $<CONFIG>.
        if(_sim_is_multiconfig)
            set(_sim_rq_cfg_expr "$<CONFIG>")
            set(_sim_rq_mode_expr "$<$<CONFIG:Debug>:debug>$<$<NOT:$<CONFIG:Debug>>:release>")
            set(_sim_rq_active_lib
                "${_sim_rq_target_base}/$<CONFIG>/${_sim_rust_target}/${_sim_rq_mode_expr}/${_sim_rq_archive_name}")
        else()
            set(_sim_rq_cfg_expr "${_sim_single_cfg}")
            string(TOLOWER "${_sim_single_cfg}" _sim_single_cfg_lower)
            if(_sim_single_cfg_lower STREQUAL "debug")
                set(_sim_rq_mode_expr "debug")
            else()
                set(_sim_rq_mode_expr "release")
            endif()
            set(_sim_rq_active_lib
                "${_sim_rq_target_base}/${_sim_single_cfg}/${_sim_rust_target}/${_sim_rq_mode_expr}/${_sim_rq_archive_name}")
        endif()

        add_custom_target(sim_raptorq_ffi_build ALL
            COMMAND "${CMAKE_COMMAND}"
                -DACTION=build
                "-DCFG_NAME=${_sim_rq_cfg_expr}"
                "-DMODE=${_sim_rq_mode_expr}"
                "-DOUT_ARCHIVE=${_sim_rq_active_lib}"
                -P "${_sim_rq_runner}"
            BYPRODUCTS "${_sim_rq_active_lib}"
            COMMENT "[serval-sims] Building raptorq_sim_ffi (${_sim_rq_cfg_expr}, target=${_sim_rust_target}, dep=${_sim_raptorq_dep_dir})"
            VERBATIM
        )

        add_library(sim_raptorq_ffi_lib STATIC IMPORTED)
        set(_sim_rq_imported_cfgs "")
        foreach(_cfg ${_sim_rq_configs})
            string(TOLOWER "${_cfg}" _cfg_lower)
            string(TOUPPER "${_cfg}" _cfg_upper)
            if(_cfg_lower STREQUAL "debug")
                set(_prof_sub "debug")
            else()
                set(_prof_sub "release")
            endif()
            set(_cfg_lib_path "${_sim_rq_target_base}/${_cfg}/${_sim_rust_target}/${_prof_sub}/${_sim_rq_archive_name}")
            list(APPEND _sim_rq_imported_cfgs "${_cfg_upper}")
            set_target_properties(sim_raptorq_ffi_lib PROPERTIES
                "IMPORTED_LOCATION_${_cfg_upper}" "${_cfg_lib_path}"
            )
            if(NOT _sim_is_multiconfig)
                set_target_properties(sim_raptorq_ffi_lib PROPERTIES
                    IMPORTED_LOCATION "${_cfg_lib_path}"
                )
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _sim_rq_imported_cfgs)
        set_target_properties(sim_raptorq_ffi_lib PROPERTIES
            IMPORTED_CONFIGURATIONS "${_sim_rq_imported_cfgs}"
            INTERFACE_INCLUDE_DIRECTORIES "${_sim_raptorq_ffi_inc}"
        )
        add_dependencies(sim_raptorq_ffi_lib sim_raptorq_ffi_build)
        set(SIM_HAS_RAPTORQ 1)
        message(STATUS "[serval-sims] Mode 1 competitor enabled: raptorq (${_sim_raptorq_dep_dir}, rustc=${_sim_rustc_semver}, target=${_sim_rust_target}, lib=${_sim_rq_archive_name})")
    else()
        list(APPEND _sim_missing_competitors "raptorq: ${_sim_rust_skip_reason}")
        message(STATUS "[serval-sims] Mode 1 competitor skipped: raptorq (${_sim_rust_skip_reason})")
    endif()
elseif(NOT SIM_ENABLE_COMPETITORS)
    message(STATUS "[serval-sims] Mode 1 competitor skipped: raptorq (disabled via SIM_ENABLE_COMPETITORS=OFF)")
else()
    set(_sim_rq_reason "not found at ${_sim_raptorq_dep_dir}")
    list(APPEND _sim_missing_competitors "raptorq: ${_sim_rq_reason}")
    message(STATUS "[serval-sims] Mode 1 competitor skipped: raptorq (${_sim_rq_reason})")
endif()

# ============================================================================
# 3. Optional Mode 2 Competitors: Siamese & CauchyCaterpillar
#    Built as private SHARED libraries with linker version scripts exporting
#    STRICTLY siamese_* / ccat_* (plus -Wl,-Bsymbolic) so their duplicate
#    gf256.cpp and PacketAllocator.cpp symbols never collide in one binary!
# ============================================================================
set(SIM_HAS_SIAMESE 0)
set(SIM_HAS_CCAT 0)

set(_sim_siamese_dir "${SIM_DEPS_DIR}/siamese")
if(SIM_ENABLE_COMPETITORS AND IS_DIRECTORY "${_sim_siamese_dir}")
    set(_sim_siam_ok TRUE)
    set(_sim_siam_reason "")
    foreach(_siam_req
        gf256.cpp gf256.h Logger.cpp Logger.h PacketAllocator.cpp PacketAllocator.h
        SiameseCommon.cpp SiameseCommon.h siamese.cpp siamese.h
        SiameseDecoder.cpp SiameseDecoder.h SiameseEncoder.cpp SiameseEncoder.h
        SiameseSerializers.h SiameseTools.cpp SiameseTools.h)
        if(_sim_siam_ok AND (NOT EXISTS "${_sim_siamese_dir}/${_siam_req}" OR IS_DIRECTORY "${_sim_siamese_dir}/${_siam_req}"))
            set(_sim_siam_ok FALSE)
            set(_sim_siam_reason "missing required file ${_siam_req} in ${_sim_siamese_dir}")
        endif()
    endforeach()

    # Build-tree staging keeps third-party Siamese sources strictly read-only while adding:
    #  1) 8-lane aligned origin init on BOTH source-first and recovery-first joins (#1173 R4-1B-P1-1),
    #  2) Exact SumColumnCount == 0 check in RemoveElements, EliminateOriginalData & RetireKeepColumns (#1171 R4-1B-P1-1),
    #  3) ResetSums(0)/RecoveredColumns.Clear() in !seenSum retirement branches (#1173 R4-1B-P1-2),
    #  4) Exact prospective-head admission + monotonic equal-end wide-before-narrow ordering (#1173 R4-1B-P1-3, #1224 R5-1B-P1-1),
    #  5) Non-wrapping relative element window state queries for 64-bit lifted coordinates (#1173 R4-1B-P1-5).
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${_sim_siamese_dir}/siamese.cpp"
        "${_sim_siamese_dir}/SiameseDecoder.cpp"
        "${_sim_siamese_dir}/SiameseDecoder.h"
    )
    set(_sim_siamese_stage_dir "${CMAKE_CURRENT_BINARY_DIR}/siamese_staged")
    set(_sim_siamese_staged_dec_cpp "${_sim_siamese_stage_dir}/SiameseDecoder.cpp")
    set(_sim_siamese_staged_cpp "${_sim_siamese_stage_dir}/siamese.cpp")

    if(_sim_siam_ok)
        # Stage 3a: SiameseDecoder.cpp fixes
        file(READ "${_sim_siamese_dir}/SiameseDecoder.cpp" _sim_siam_dec_text)
        string(REPLACE "\r\n" "\n" _sim_siam_dec_norm "${_sim_siam_dec_text}")

        string(CONCAT _sim_siam_dec_ooo_orig
            "    // Check if recovery packet was received out of order\n"
            "    bool outOfOrder = IsColumnDeltaNegative(metadata.ColumnStart + metadata.SumCount - LatestColumn);\n"
            "    if (!outOfOrder) {\n"
            "        // Update the latest received column\n"
            "        LatestColumn = (metadata.ColumnStart + metadata.SumCount) % kColumnPeriod;\n"
            "    }"
        )
        string(CONCAT _sim_siam_dec_ooo_new
            "    // Check if recovery packet was received out of order (rollover-safe & empty-window-safe)\n"
            "    const unsigned recEndColumn = AddColumns(metadata.ColumnStart, metadata.SumCount);\n"
            "    bool outOfOrder = (Window.Count > 0) && IsColumnDeltaNegative(SubtractColumns(recEndColumn, LatestColumn));\n"
            "    if (!outOfOrder) {\n"
            "        // Update the latest received column\n"
            "        LatestColumn = recEndColumn;\n"
            "    }"
        )
        string(REPLACE "${_sim_siam_dec_ooo_orig}" "${_sim_siam_dec_ooo_new}" _sim_siam_dec_p1 "${_sim_siam_dec_norm}")
        if(_sim_siam_dec_p1 STREQUAL _sim_siam_dec_norm)
            set(_sim_siam_ok FALSE)
            set(_sim_siam_reason "staging failed: rollover-safe outOfOrder hook in SiameseDecoder.cpp")
        endif()

        string(CONCAT _sim_siam_dec_first_orig
            "        Window.ColumnStart = metadata.ColumnStart;\n\n"
            "        if (!Window.GrowWindow(metadata.SumCount))\n"
            "        {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            Logger.Error(\"AddRecovery.GrowWindow: OOM\");\n"
            "            return Siamese_Disabled;\n"
            "        }\n\n"
            "        elementEnd = metadata.SumCount;\n"
            "        elementStart = elementEnd - metadata.LDPCCount;\n\n"
            "        // This should only happen at the start if we get recovery first before data\n"
            "        SIAMESE_DEBUG_ASSERT(Window.NextExpectedElement == 0);"
        )
        string(CONCAT _sim_siam_dec_first_new
            "        const unsigned physStart = metadata.ColumnStart & ~(kColumnLaneCount - 1u);\n"
            "        const unsigned pad = metadata.ColumnStart - physStart;\n"
            "        Window.ColumnStart = physStart;\n\n"
            "        if (!Window.GrowWindow(pad + metadata.SumCount))\n"
            "        {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            Logger.Error(\"AddRecovery.GrowWindow: OOM\");\n"
            "            return Siamese_Disabled;\n"
            "        }\n\n"
            "        if (pad > 0u) {\n"
            "            for (unsigned p = 0u; p < pad; ++p) {\n"
            "                DecoderSubwindow* sw = Window.Subwindows.GetRef(p / kSubwindowSize);\n"
            "                const unsigned bit = p % kSubwindowSize;\n"
            "                if (!sw->Got.Check(bit)) {\n"
            "                    sw->Got.Set(bit);\n"
            "                    sw->GotCount++;\n"
            "                }\n"
            "            }\n"
            "            Window.NextExpectedElement = pad;\n"
            "        }\n"
            "        elementEnd = pad + metadata.SumCount;\n"
            "        elementStart = elementEnd - metadata.LDPCCount;\n\n"
            "        // This should only happen at the start if we get recovery first before data\n"
            "        SIAMESE_DEBUG_ASSERT(Window.NextExpectedElement == pad);"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_first_orig}" "${_sim_siam_dec_first_new}" _sim_siam_dec_p2 "${_sim_siam_dec_p1}")
            if(_sim_siam_dec_p2 STREQUAL _sim_siam_dec_p1)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: 8-lane aligned recovery origin in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_sum_orig
            "        // If the sum start point is changing:\n"
            "        if (SumColumnStart != targetSumStartColumn ||\n"
            "            SumColumnCount > targetSumColumnCount)"
        )
        string(CONCAT _sim_siam_dec_sum_new
            "        // If sums are inactive or the sum start point is changing (#1171 R4-1B-P1-1):\n"
            "        if (SumColumnCount == 0 ||\n"
            "            SumColumnStart != targetSumStartColumn ||\n"
            "            SumColumnCount > targetSumColumnCount)"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_sum_orig}" "${_sim_siam_dec_sum_new}" _sim_siam_dec_p3 "${_sim_siam_dec_p2}")
            if(_sim_siam_dec_p3 STREQUAL _sim_siam_dec_p2)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: SumColumnCount==0 fix in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_rec_orig
            "            Reset the sum column count to zero, which will prevent us from rolling up any running sums.\n"
            "            Furthermore when a sum is encountered it will be reset during recovery.\n"
            "        */\n"
            "        SumColumnCount = 0;"
        )
        string(CONCAT _sim_siam_dec_rec_new
            "            Reset the sum column count to zero, which will prevent us from rolling up any running sums.\n"
            "            Furthermore when a sum is encountered it will be reset during recovery.\n"
            "        */\n"
            "        SumColumnCount = 0;\n"
            "        ResetSums(0);"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_rec_orig}" "${_sim_siam_dec_rec_new}" _sim_siam_dec_p4 "${_sim_siam_dec_p3}")
            if(_sim_siam_dec_p4 STREQUAL _sim_siam_dec_p3)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: ResetSums(0)/RecoveredColumns.Clear() fix in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_elim_orig
            "        if (metadata.ColumnStart != Window.SumColumnStart ||\n"
            "            metadata.SumCount < Window.SumColumnCount)"
        )
        string(CONCAT _sim_siam_dec_elim_new
            "        if (Window.SumColumnCount == 0 ||\n"
            "            metadata.ColumnStart != Window.SumColumnStart ||\n"
            "            metadata.SumCount < Window.SumColumnCount)"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_elim_orig}" "${_sim_siam_dec_elim_new}" _sim_siam_dec_p5 "${_sim_siam_dec_p4}")
            if(_sim_siam_dec_p5 STREQUAL _sim_siam_dec_p4)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: EliminateOriginalData SumColumnCount==0 fix in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_loop_orig
            "        // Keep track of how many lost packets this recovery packet is facing\n"
            "        recovery->LostCount = lostCount;\n\n"
            "        nextCheckStart = elementEnd;\n"
            "    }"
        )
        string(CONCAT _sim_siam_dec_loop_new
            "        // Keep track of how many lost packets this recovery packet is facing\n"
            "        recovery->LostCount = lostCount;\n\n"
            "        nextCheckStart = elementEnd;\n"
            "        CheckedRegion.LastRecovery   = recovery;\n"
            "        CheckedRegion.NextCheckStart = nextCheckStart;\n"
            "        CheckedRegion.RecoveryCount  = recoveryCount;\n"
            "        CheckedRegion.LostCount      = lostCount;\n"
            "        CheckedRegion.SolveFailed    = false;\n"
            "    }"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_loop_orig}" "${_sim_siam_dec_loop_new}" _sim_siam_dec_p6 "${_sim_siam_dec_p5}")
            if(_sim_siam_dec_p6 STREQUAL _sim_siam_dec_p5)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: Decode loop CheckedRegion update in SiameseDecoder.cpp")
            endif()
        endif()

        # Handle columns preceding metadata.ColumnStart in GenerateMatrix() for proactive sliding windows (#1173 R4-1B-P1-3).
        string(CONCAT _sim_siam_dec_mat_cauchy_orig
            "                const unsigned element = SubtractColumns(column, metadata.ColumnStart);\n\n"
            "                // If we hit the end of the recovery packet data:\n"
            "                if (element >= metadata.SumCount)"
        )
        string(CONCAT _sim_siam_dec_mat_cauchy_new
            "                const unsigned element = SubtractColumns(column, metadata.ColumnStart);\n\n"
            "                // If column precedes this recovery packet's start:\n"
            "                if (IsColumnDeltaNegative(element))\n"
            "                {\n"
            "                    rowData[j] = 0;\n"
            "                    continue;\n"
            "                }\n\n"
            "                // If we hit the end of the recovery packet data:\n"
            "                if (element >= metadata.SumCount)"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_mat_cauchy_orig}" "${_sim_siam_dec_mat_cauchy_new}" _sim_siam_dec_p7 "${_sim_siam_dec_p6}")
            if(_sim_siam_dec_p7 STREQUAL _sim_siam_dec_p6)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: Cauchy GenerateMatrix negative-delta fix in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_mat_siam_orig
            "            const unsigned element = SubtractColumns(column, metadata.ColumnStart);\n\n"
            "            // If we hit the end of the recovery packet data:\n"
            "            if (element >= metadata.SumCount)"
        )
        string(CONCAT _sim_siam_dec_mat_siam_new
            "            const unsigned element = SubtractColumns(column, metadata.ColumnStart);\n\n"
            "            // If column precedes this recovery packet's start:\n"
            "            if (IsColumnDeltaNegative(element))\n"
            "            {\n"
            "                rowData[j] = 0;\n"
            "                continue;\n"
            "            }\n\n"
            "            // If we hit the end of the recovery packet data:\n"
            "            if (element >= metadata.SumCount)"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_mat_siam_orig}" "${_sim_siam_dec_mat_siam_new}" _sim_siam_dec_p8 "${_sim_siam_dec_p7}")
            if(_sim_siam_dec_p8 STREQUAL _sim_siam_dec_p7)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: Siamese GenerateMatrix negative-delta fix in SiameseDecoder.cpp")
            endif()
        endif()

        # Fix inverted equal-ElementEnd tie-breaker so wider (smaller ColumnStart) rows precede narrower
        # ones and identical ranges preserve FIFO, matching upstream's own comment (#1224 R5-1B-P1-1).
        string(CONCAT _sim_siam_dec_tie_orig
            "            if (recoveryEnd > prevEnd) {\n"
            "                break;\n"
            "            }\n"
            "            if (IsColumnDeltaNegative(SubtractColumns(recoveryStart, prevStart))) {\n"
            "                break;\n"
            "            }"
        )
        string(CONCAT _sim_siam_dec_tie_new
            "            if (recoveryEnd > prevEnd) {\n"
            "                break;\n"
            "            }\n"
            "            if (!IsColumnDeltaNegative(SubtractColumns(recoveryStart, prevStart))) {\n"
            "                break;\n"
            "            }"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_tie_orig}" "${_sim_siam_dec_tie_new}" _sim_siam_dec_p9 "${_sim_siam_dec_p8}")
            if(_sim_siam_dec_p9 STREQUAL _sim_siam_dec_p8)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: RecoveryPacketList::Insert equal-end tie-breaker in SiameseDecoder.cpp")
            endif()
        endif()

        # Keep auto-retirement inside AddRecovery/BackSubstitution from retiring tentative startup
        # padding (<= W <= 15,872) before deferred pre-origin packets flush (#1246 R6-1B-P1-4).
        string(CONCAT _sim_siam_dec_remthresh_orig
            "    // Quick sanity check to make sure we keep some elements around\n"
            "    if (NextExpectedElement < kDecoderRemoveThreshold) {\n"
            "        return;\n"
            "    }"
        )
        string(CONCAT _sim_siam_dec_remthresh_new
            "    // Defer premature < 16,000-column auto-retirement to adapter RetireKeepColumns so startup\n"
            "    // tentative padding (<= W) and deferred pre-origin packets flush cleanly (#1246 R6-1B-P1-4).\n"
            "    if (NextExpectedElement < SIAMESE_MAX_PACKETS) {\n"
            "        return;\n"
            "    }"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_remthresh_orig}" "${_sim_siam_dec_remthresh_new}" _sim_siam_dec_patched "${_sim_siam_dec_p9}")
            if(_sim_siam_dec_patched STREQUAL _sim_siam_dec_p9)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: RemoveElements startup threshold guard in SiameseDecoder.cpp")
            endif()
        endif()
    endif()

    if(_sim_siam_ok)
        # Stage 3b: siamese.cpp SimSiameseDecoder extension hooks
        file(READ "${_sim_siamese_dir}/siamese.cpp" _sim_siam_src_text)
        string(REPLACE "\r\n" "\n" _sim_siam_src_norm "${_sim_siam_src_text}")

        string(CONCAT _sim_siam_ext_class
            "namespace {\n"
            "class SimSiameseDecoder final : public siamese::Decoder {\n"
            "public:\n"
            "    SiameseResult InitOriginOriginal(const SiameseOriginalPacket& packet, unsigned initPhysStart) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (Window.Count == 0) {\n"
            "            const unsigned physStart = initPhysStart & ~(siamese::kColumnLaneCount - 1u);\n"
            "            const unsigned pad = siamese::SubtractColumns(packet.PacketNum, physStart);\n"
            "            if (siamese::IsColumnDeltaNegative(pad) || pad >= 2u * SIAMESE_MAX_PACKETS) {\n"
            "                return Siamese_InvalidInput;\n"
            "            }\n"
            "            Window.ColumnStart = physStart;\n"
            "            LatestColumn = physStart;\n"
            "            if (pad > 0u) {\n"
            "                if (!Window.GrowWindow(pad)) {\n"
            "                    Window.EmergencyDisabled = true;\n"
            "                    return Siamese_Disabled;\n"
            "                }\n"
            "                for (unsigned p = 0u; p < pad; ++p) {\n"
            "                    siamese::DecoderSubwindow* sw = Window.Subwindows.GetRef(p / siamese::kSubwindowSize);\n"
            "                    const unsigned bit = p % siamese::kSubwindowSize;\n"
            "                    if (!sw->Got.Check(bit)) {\n"
            "                        sw->Got.Set(bit);\n"
            "                        sw->GotCount++;\n"
            "                    }\n"
            "                }\n"
            "                Window.NextExpectedElement = pad;\n"
            "            }\n"
            "        }\n"
            "        return Window.AddOriginal(packet);\n"
            "    }\n"
            "    SiameseResult InitOriginRecovery(const SiameseRecoveryPacket& packet, unsigned initPhysStart) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (Window.Count > 0u) {\n"
            "            return AddRecovery(packet);\n"
            "        }\n"
            "        siamese::RecoveryMetadata metadata;\n"
            "        const int footerSize = siamese::DeserializeFooter_RecoveryMetadata(packet.Data, packet.DataBytes, metadata);\n"
            "        if (footerSize < 0 || static_cast<unsigned>(footerSize) >= packet.DataBytes ||\n"
            "            metadata.SumCount == 0u || metadata.SumCount > SIAMESE_MAX_PACKETS ||\n"
            "            metadata.LDPCCount == 0u || metadata.LDPCCount != metadata.SumCount ||\n"
            "            metadata.ColumnStart > SIAMESE_PACKET_NUM_MAX) {\n"
            "            return Siamese_InvalidInput;\n"
            "        }\n"
            "        const unsigned physStart = initPhysStart & ~(siamese::kColumnLaneCount - 1u);\n"
            "        const unsigned pad = siamese::SubtractColumns(metadata.ColumnStart, physStart);\n"
            "        if (siamese::IsColumnDeltaNegative(pad) || pad + metadata.SumCount > 2u * SIAMESE_MAX_PACKETS) {\n"
            "            return Siamese_InvalidInput;\n"
            "        }\n"
            "        if (pad == 0u) {\n"
            "            return AddRecovery(packet);\n"
            "        }\n"
            "        Window.ColumnStart = physStart;\n"
            "        LatestColumn = physStart;\n"
            "        if (!Window.GrowWindow(pad + metadata.SumCount)) {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            return Siamese_Disabled;\n"
            "        }\n"
            "        for (unsigned p = 0u; p < pad; ++p) {\n"
            "            siamese::DecoderSubwindow* sw = Window.Subwindows.GetRef(p / siamese::kSubwindowSize);\n"
            "            const unsigned bit = p % siamese::kSubwindowSize;\n"
            "            if (!sw->Got.Check(bit)) {\n"
            "                sw->Got.Set(bit);\n"
            "                sw->GotCount++;\n"
            "            }\n"
            "        }\n"
            "        Window.NextExpectedElement = pad;\n"
            "        if (metadata.SumCount == 1u) {\n"
            "            return AddRecovery(packet);\n"
            "        }\n"
            "        const unsigned recEndColumn = siamese::AddColumns(metadata.ColumnStart, metadata.SumCount);\n"
            "        LatestColumn = recEndColumn;\n"
            "        Stats.Counts[SiameseDecoderStats_RecoveryCount]++;\n"
            "        Stats.Counts[SiameseDecoderStats_RecoveryBytes] += packet.DataBytes;\n"
            "        siamese::RecoveryPacket* recovery =\n"
            "            reinterpret_cast<siamese::RecoveryPacket*>(TheAllocator.Construct<siamese::RecoveryPacket>());\n"
            "        if (!recovery) {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            return Siamese_Disabled;\n"
            "        }\n"
            "        const unsigned recoveryBytes = packet.DataBytes - static_cast<unsigned>(footerSize);\n"
            "        if (!recovery->Buffer.Initialize(&TheAllocator, recoveryBytes)) {\n"
            "            TheAllocator.Destruct(recovery);\n"
            "            Window.EmergencyDisabled = true;\n"
            "            return Siamese_Disabled;\n"
            "        }\n"
            "        memcpy(recovery->Buffer.Data, packet.Data, recoveryBytes);\n"
            "        recovery->Metadata = metadata;\n"
            "        recovery->ElementStart = pad;\n"
            "        recovery->ElementEnd = pad + metadata.SumCount;\n"
            "        RecoveryPackets.Insert(recovery, false);\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult UnpadOriginRange(unsigned newElemOrigin, unsigned oldElemOrigin, unsigned isSource, unsigned recElemStart, unsigned recElemEnd, unsigned* didUnpadOut) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (!didUnpadOut) { return Siamese_InvalidInput; }\n"
            "        *didUnpadOut = 0u;\n"
            "        if (Window.Count == 0u || newElemOrigin >= oldElemOrigin || oldElemOrigin > Window.Count) {\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        // Non-singleton repairs may only unpad origin when LDPC start equals sum start (#1244/#1246 R6-1B-P1-1).\n"
            "        if (isSource == 0u && (recElemStart != newElemOrigin || recElemEnd <= newElemOrigin)) {\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        if (RecoveryPackets.Head != nullptr) {\n"
            "            const unsigned headStart = RecoveryPackets.Head->ElementStart;\n"
            "            const unsigned headEnd = RecoveryPackets.Head->ElementEnd;\n"
            "            bool safeWithHead = false;\n"
            "            if (isSource != 0u) {\n"
            "                safeWithHead = (newElemOrigin + 1u == oldElemOrigin);\n"
            "            } else {\n"
            "                const unsigned newCol = Window.ElementToColumn(newElemOrigin);\n"
            "                const bool sortsBeforeHead =\n"
            "                    (recElemEnd < headEnd) ||\n"
            "                    (recElemEnd == headEnd &&\n"
            "                     siamese::IsColumnDeltaNegative(siamese::SubtractColumns(newCol, RecoveryPackets.Head->Metadata.ColumnStart)));\n"
            "                safeWithHead = sortsBeforeHead && (recElemEnd >= headStart);\n"
            "            }\n"
            "            if (!safeWithHead) {\n"
            "                return Siamese_Success;\n"
            "            }\n"
            "        }\n"
            "        for (unsigned p = newElemOrigin; p < oldElemOrigin; ++p) {\n"
            "            siamese::DecoderSubwindow* sw = Window.Subwindows.GetRef(p / siamese::kSubwindowSize);\n"
            "            const unsigned bit = p % siamese::kSubwindowSize;\n"
            "            if (sw->Originals[bit].Buffer.Bytes == 0u && sw->Got.Check(bit)) {\n"
            "                sw->Got.Clear(bit);\n"
            "                if (sw->GotCount > 0u) {\n"
            "                    sw->GotCount--;\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "        const unsigned newNext = Window.FindNextLostElement(newElemOrigin);\n"
            "        if (newNext < Window.NextExpectedElement) {\n"
            "            Window.NextExpectedElement = newNext;\n"
            "        }\n"
            "        CheckedRegion.Reset();\n"
            "        RecoveryMatrix.Reset();\n"
            "        Window.SumColumnCount = 0u;\n"
            "        Window.ResetSums(0u);\n"
            "        *didUnpadOut = 1u;\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult ExpireBeforeElement(unsigned minElem) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (minElem > 2u * SIAMESE_MAX_PACKETS) { return Siamese_InvalidInput; }\n"
            "        if (Window.Count == 0u || minElem <= Window.NextExpectedElement) {\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        if (minElem > Window.Count) {\n"
            "            if (!Window.GrowWindow(minElem)) {\n"
            "                Window.EmergencyDisabled = true;\n"
            "                return Siamese_Disabled;\n"
            "            }\n"
            "        }\n"
            "        for (unsigned e = Window.NextExpectedElement; e < minElem; ++e) {\n"
            "            siamese::DecoderSubwindow* sw = Window.Subwindows.GetRef(e / siamese::kSubwindowSize);\n"
            "            const unsigned bit = e % siamese::kSubwindowSize;\n"
            "            if (!sw->Got.Check(bit)) {\n"
            "                sw->Got.Set(bit);\n"
            "                sw->GotCount++;\n"
            "            }\n"
            "        }\n"
            "        Window.IterateNextExpectedElement(minElem);\n"
            "        unsigned coveredEnd = Window.NextExpectedElement;\n"
            "        siamese::RecoveryPacket* rp = RecoveryPackets.Head;\n"
            "        while (rp != nullptr) {\n"
            "            siamese::RecoveryPacket* next = rp->Next;\n"
            "            const unsigned sumStartElem = Window.ColumnToElement(rp->Metadata.ColumnStart);\n"
            "            const bool touchesExpired =\n"
            "                (rp->ElementStart < minElem) ||\n"
            "                siamese::IsColumnDeltaNegative(sumStartElem) ||\n"
            "                (sumStartElem < minElem);\n"
            "            const bool obsolete = (rp->ElementEnd <= Window.NextExpectedElement);\n"
            "            const bool gapped = (rp->ElementStart > coveredEnd);\n"
            "            if (obsolete || touchesExpired || gapped) {\n"
            "                if (rp->Prev != nullptr) {\n"
            "                    rp->Prev->Next = rp->Next;\n"
            "                } else {\n"
            "                    RecoveryPackets.Head = rp->Next;\n"
            "                }\n"
            "                if (rp->Next != nullptr) {\n"
            "                    rp->Next->Prev = rp->Prev;\n"
            "                } else {\n"
            "                    RecoveryPackets.Tail = rp->Prev;\n"
            "                }\n"
            "                if (RecoveryPackets.RecoveryPacketCount > 0u) {\n"
            "                    RecoveryPackets.RecoveryPacketCount--;\n"
            "                }\n"
            "                rp->Buffer.Free(&TheAllocator);\n"
            "                TheAllocator.Destruct(rp);\n"
            "            } else {\n"
            "                if (rp->ElementEnd > coveredEnd) {\n"
            "                    coveredEnd = rp->ElementEnd;\n"
            "                }\n"
            "            }\n"
            "            rp = next;\n"
            "        }\n"
            "        CheckedRegion.Reset();\n"
            "        RecoveryMatrix.Reset();\n"
            "        Window.SumColumnCount = 0u;\n"
            "        Window.ResetSums(0u);\n"
            "        const unsigned lastStart = Window.ColumnToElement(RecoveryPackets.LastRecoveryMetadata.ColumnStart);\n"
            "        const unsigned lastEnd = Window.ColumnToElement(\n"
            "            siamese::AddColumns(RecoveryPackets.LastRecoveryMetadata.ColumnStart,\n"
            "                                RecoveryPackets.LastRecoveryMetadata.SumCount));\n"
            "        if (siamese::IsColumnDeltaNegative(lastStart) || lastStart < minElem ||\n"
            "            siamese::IsColumnDeltaNegative(lastEnd) || lastEnd < RecoveryPackets.LastRecoveryMetadata.LDPCCount) {\n"
            "            RecoveryPackets.LastRecoveryMetadata.ColumnStart = Window.ElementToColumn(Window.NextExpectedElement);\n"
            "            RecoveryPackets.LastRecoveryMetadata.SumCount = 1u;\n"
            "            RecoveryPackets.LastRecoveryMetadata.LDPCCount = 1u;\n"
            "            RecoveryPackets.LastRecoveryMetadata.Row = 0u;\n"
            "            RecoveryPackets.LastRecoveryBytes = 0u;\n"
            "        }\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult QueryWindowState(unsigned* colStartOut, unsigned* nextExpElemOut, unsigned* countOut, unsigned* hasPendingRecOut, unsigned* tailElemEndOut) const {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (colStartOut) { *colStartOut = Window.ColumnStart; }\n"
            "        if (nextExpElemOut) { *nextExpElemOut = Window.NextExpectedElement; }\n"
            "        if (countOut) { *countOut = Window.Count; }\n"
            "        if (hasPendingRecOut) { *hasPendingRecOut = (RecoveryPackets.Head != nullptr) ? 1u : 0u; }\n"
            "        if (tailElemEndOut) { *tailElemEndOut = (RecoveryPackets.Tail != nullptr) ? RecoveryPackets.Tail->ElementEnd : 0u; }\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult CanAdmitRecovery(unsigned elemStart, unsigned elemEnd, unsigned colStart, unsigned* canAdmitOut) const {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (!canAdmitOut) { return Siamese_InvalidInput; }\n"
            "        // Safe immediately if no missing column precedes elemStart.\n"
            "        if (elemStart <= Window.NextExpectedElement) {\n"
            "            *canAdmitOut = 1u;\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        // Exact staged RecoveryPacketList::Insert predecessor walk (wide-before-narrow on equal end, #1224 R5-1B-P1-1).\n"
            "        const siamese::RecoveryPacket* prev = RecoveryPackets.Tail;\n"
            "        for (; prev != nullptr; prev = prev->Prev) {\n"
            "            if (elemEnd > prev->ElementEnd) {\n"
            "                break;\n"
            "            }\n"
            "            if (elemEnd == prev->ElementEnd &&\n"
            "                !siamese::IsColumnDeltaNegative(siamese::SubtractColumns(colStart, prev->Metadata.ColumnStart))) {\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "        *canAdmitOut = (prev != nullptr && prev->ElementEnd >= elemStart) ? 1u : 0u;\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult RetireKeepColumns(unsigned keepColumns) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (Window.Count == 0 || Window.NextExpectedElement <= keepColumns) { return Siamese_Success; }\n"
            "        unsigned firstKeptElement = Window.NextExpectedElement - keepColumns;\n"
            "        unsigned targetSumStartColumn = 0;\n"
            "        unsigned targetSumColumnCount = 0;\n"
            "        unsigned initialRecoveryBytes = 0;\n"
            "        bool seenSum = false;\n"
            "        const siamese::RecoveryPacket* recovery = RecoveryPackets.Head;\n"
            "        if (recovery != nullptr) {\n"
            "            if (firstKeptElement > recovery->ElementStart) { firstKeptElement = recovery->ElementStart; }\n"
            "            initialRecoveryBytes = recovery->Buffer.Bytes;\n"
            "            for (;;) {\n"
            "                const unsigned sumCount = recovery->Metadata.SumCount;\n"
            "                const unsigned columnStart = recovery->Metadata.ColumnStart;\n"
            "#ifdef SIAMESE_ENABLE_CAUCHY\n"
            "                if (sumCount > SIAMESE_CAUCHY_THRESHOLD)\n"
            "#endif\n"
            "                {\n"
            "                    if (!seenSum) {\n"
            "                        targetSumStartColumn = columnStart;\n"
            "                        targetSumColumnCount = sumCount;\n"
            "                        seenSum = true;\n"
            "                    } else if (columnStart != targetSumStartColumn || sumCount < targetSumColumnCount) {\n"
            "                        const unsigned firstSumElement = Window.ColumnToElement(columnStart);\n"
            "                        if (Window.InvalidElement(firstSumElement)) { return Siamese_Success; }\n"
            "                        if (firstKeptElement > firstSumElement) { firstKeptElement = firstSumElement; }\n"
            "                    }\n"
            "                }\n"
            "                recovery = recovery->Next;\n"
            "                if (!recovery) { break; }\n"
            "                if (firstKeptElement > recovery->ElementStart) { firstKeptElement = recovery->ElementStart; }\n"
            "                if (initialRecoveryBytes < recovery->Buffer.Bytes) { initialRecoveryBytes = recovery->Buffer.Bytes; }\n"
            "            }\n"
            "        }\n"
            "        if (firstKeptElement < siamese::kDecoderRemoveThreshold) { return Siamese_Success; }\n"
            "        unsigned firstKeptSubwindow = firstKeptElement / siamese::kSubwindowSize;\n"
            "        if (Window.Subwindows.GetSize() >= 2u && firstKeptSubwindow >= Window.Subwindows.GetSize()) {\n"
            "            firstKeptSubwindow = Window.Subwindows.GetSize() - 1u;\n"
            "        }\n"
            "        const unsigned removedElementCount = firstKeptSubwindow * siamese::kSubwindowSize;\n"
            "        if (firstKeptSubwindow < 1u || Window.Subwindows.GetSize() <= firstKeptSubwindow ||\n"
            "            removedElementCount > Window.NextExpectedElement || removedElementCount > Window.Count) {\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        if (seenSum) {\n"
            "            unsigned sumElementStart = Window.ColumnToElement(targetSumStartColumn);\n"
            "            if (Window.SumColumnCount == 0 || Window.SumColumnStart != targetSumStartColumn || Window.SumColumnCount > targetSumColumnCount) {\n"
            "                if (Window.InvalidElement(sumElementStart)) { return Siamese_Success; }\n"
            "                Window.ResetSums(sumElementStart);\n"
            "                Window.SumColumnStart = targetSumStartColumn;\n"
            "                Window.SumColumnCount = targetSumColumnCount;\n"
            "            } else {\n"
            "                if (Window.InvalidElement(sumElementStart)) { sumElementStart = 0; }\n"
            "                if (!Window.StartSums(sumElementStart, initialRecoveryBytes)) {\n"
            "                    Window.EmergencyDisabled = true;\n"
            "                    return Siamese_Disabled;\n"
            "                }\n"
            "            }\n"
            "            for (unsigned laneIndex = 0; laneIndex < siamese::kColumnLaneCount; ++laneIndex) {\n"
            "                for (unsigned sumIndex = 0; sumIndex < siamese::kColumnSumCount; ++sumIndex) {\n"
            "                    Window.GetSum(laneIndex, sumIndex, removedElementCount);\n"
            "                    if (Window.Lanes[laneIndex].Sums[sumIndex].ElementStart >= removedElementCount) {\n"
            "                        Window.Lanes[laneIndex].Sums[sumIndex].ElementStart -= removedElementCount;\n"
            "                    } else {\n"
            "                        Window.Lanes[laneIndex].Sums[sumIndex].ElementStart = laneIndex;\n"
            "                    }\n"
            "                    if (Window.Lanes[laneIndex].Sums[sumIndex].ElementEnd >= removedElementCount) {\n"
            "                        Window.Lanes[laneIndex].Sums[sumIndex].ElementEnd -= removedElementCount;\n"
            "                    } else {\n"
            "                        Window.Lanes[laneIndex].Sums[sumIndex].ElementEnd = 0;\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "        } else {\n"
            "            Window.SumColumnCount = 0;\n"
            "            Window.ResetSums(0);\n"
            "        }\n"
            "        for (unsigned i = 0; i < firstKeptSubwindow; ++i) {\n"
            "            Window.Subwindows.GetRef(i)->Reset();\n"
            "        }\n"
            "        if (!Window.SubwindowsShift.SetSize_NoCopy(firstKeptSubwindow)) {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            return Siamese_Disabled;\n"
            "        }\n"
            "        memcpy(Window.SubwindowsShift.GetPtr(0), Window.Subwindows.GetPtr(0),\n"
            "               firstKeptSubwindow * sizeof(siamese::DecoderSubwindow*));\n"
            "        const unsigned subwindowsShifted = Window.Subwindows.GetSize() - firstKeptSubwindow;\n"
            "        memmove(Window.Subwindows.GetPtr(0), Window.Subwindows.GetPtr(firstKeptSubwindow),\n"
            "                subwindowsShifted * sizeof(siamese::DecoderSubwindow*));\n"
            "        memcpy(Window.Subwindows.GetPtr(subwindowsShifted), Window.SubwindowsShift.GetPtr(0),\n"
            "               firstKeptSubwindow * sizeof(siamese::DecoderSubwindow*));\n"
            "        Window.Count -= removedElementCount;\n"
            "        Window.ColumnStart = Window.ElementToColumn(removedElementCount);\n"
            "        Window.NextExpectedElement -= removedElementCount;\n"
            "        RecoveryPackets.DecrementElementCounters(removedElementCount);\n"
            "        CheckedRegion.DecrementElementCounters(removedElementCount);\n"
            "        RecoveryMatrix.DecrementElementCounters(removedElementCount);\n"
            "        if (RecoveryPackets.Head == nullptr) {\n"
            "            const unsigned lastEnd = Window.ColumnToElement(\n"
            "                siamese::AddColumns(RecoveryPackets.LastRecoveryMetadata.ColumnStart,\n"
            "                                    RecoveryPackets.LastRecoveryMetadata.SumCount));\n"
            "            if (siamese::IsColumnDeltaNegative(lastEnd) || lastEnd < RecoveryPackets.LastRecoveryMetadata.LDPCCount) {\n"
            "                RecoveryPackets.LastRecoveryMetadata.ColumnStart = Window.ColumnStart;\n"
            "                RecoveryPackets.LastRecoveryMetadata.SumCount = 1u;\n"
            "                RecoveryPackets.LastRecoveryMetadata.LDPCCount = 1u;\n"
            "                RecoveryPackets.LastRecoveryMetadata.Row = 0u;\n"
            "                RecoveryPackets.LastRecoveryBytes = 0u;\n"
            "            }\n"
            "        }\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "};\n"
            "} // namespace\n\n"
            "SIAMESE_EXPORT SiameseDecoder siamese_decoder_create()\n"
            "{\n"
            "    SIAMESE_DEBUG_ASSERT(m_Initialized); // Must call siamese_init() first\n"
            "    if (!m_Initialized)\n"
            "        return nullptr;\n\n"
            "    SimSiameseDecoder* decoder = new(std::nothrow) SimSiameseDecoder;\n\n"
            "    return reinterpret_cast<SiameseDecoder>(static_cast<siamese::Decoder*>(decoder));\n"
            "}"
        )

        string(CONCAT _sim_siam_create_orig
            "SIAMESE_EXPORT SiameseDecoder siamese_decoder_create()\n"
            "{\n"
            "    SIAMESE_DEBUG_ASSERT(m_Initialized); // Must call siamese_init() first\n"
            "    if (!m_Initialized)\n"
            "        return nullptr;\n\n"
            "    siamese::Decoder* decoder = new(std::nothrow) siamese::Decoder;\n\n"
            "    return reinterpret_cast<SiameseDecoder>(decoder);\n"
            "}"
        )

        string(CONCAT _sim_siam_free_orig
            "SIAMESE_EXPORT void siamese_decoder_free(\n"
            "    SiameseDecoder decoder_t)\n"
            "{\n"
            "    siamese::Decoder* decoder = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (decoder == nullptr)\n"
            "        return;\n\n"
            "    delete decoder;\n"
            "}"
        )
        string(CONCAT _sim_siam_free_new
            "SIAMESE_EXPORT void siamese_decoder_free(\n"
            "    SiameseDecoder decoder_t)\n"
            "{\n"
            "    siamese::Decoder* decoder = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (decoder == nullptr)\n"
            "        return;\n\n"
            "    delete static_cast<SimSiameseDecoder*>(decoder);\n"
            "}"
        )

        string(CONCAT _sim_siam_exports_new
            "SIAMESE_EXPORT SiameseResult siamese_decoder_init_origin_original(\n"
            "    SiameseDecoder decoder_t,\n"
            "    const SiameseOriginalPacket* packet,\n"
            "    unsigned initPhysStart)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || !packet || !packet->Data || packet->DataBytes <= 0 ||\n"
            "        packet->DataBytes > SIAMESE_MAX_PACKET_BYTES ||\n"
            "        packet->PacketNum > SIAMESE_PACKET_NUM_MAX ||\n"
            "        initPhysStart > SIAMESE_PACKET_NUM_MAX) {\n"
            "        return Siamese_InvalidInput;\n"
            "    }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->InitOriginOriginal(*packet, initPhysStart);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_init_origin_recovery(\n"
            "    SiameseDecoder decoder_t,\n"
            "    const SiameseRecoveryPacket* packet,\n"
            "    unsigned initPhysStart)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || !packet || !packet->Data || packet->DataBytes <= 0 ||\n"
            "        packet->DataBytes > SIAMESE_MAX_PACKET_BYTES ||\n"
            "        initPhysStart > SIAMESE_PACKET_NUM_MAX) {\n"
            "        return Siamese_InvalidInput;\n"
            "    }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->InitOriginRecovery(*packet, initPhysStart);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_unpad_origin(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned newElemOrigin,\n"
            "    unsigned oldElemOrigin,\n"
            "    unsigned isSource,\n"
            "    unsigned recElemStart,\n"
            "    unsigned recElemEnd,\n"
            "    unsigned* didUnpadOut)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || !didUnpadOut) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->UnpadOriginRange(\n"
            "        newElemOrigin, oldElemOrigin, isSource, recElemStart, recElemEnd, didUnpadOut);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_expire_before(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned minElem)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || minElem > 2u * SIAMESE_MAX_PACKETS) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->ExpireBeforeElement(minElem);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_window_state(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned* columnStartOut,\n"
            "    unsigned* nextExpectedElemOut,\n"
            "    unsigned* countOut,\n"
            "    unsigned* hasPendingRecOut,\n"
            "    unsigned* tailElemEndOut)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->QueryWindowState(\n"
            "        columnStartOut, nextExpectedElemOut, countOut, hasPendingRecOut, tailElemEndOut);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_can_admit_recovery(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned elemStart,\n"
            "    unsigned elemEnd,\n"
            "    unsigned colStart,\n"
            "    unsigned* canAdmitOut)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || !canAdmitOut) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->CanAdmitRecovery(\n"
            "        elemStart, elemEnd, colStart, canAdmitOut);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_retire_keep(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned keepColumns)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->RetireKeepColumns(keepColumns);\n"
            "}\n\n"
            "} // extern \"C\""
        )

        string(REPLACE "#include \"SiameseDecoder.h\""
            "#include \"SiameseDecoder.h\"\n#include \"SiameseSerializers.h\""
            _sim_siam_p0 "${_sim_siam_src_norm}")
        if(_sim_siam_p0 STREQUAL _sim_siam_src_norm)
            set(_sim_siam_ok FALSE)
            set(_sim_siam_reason "staging failed: SiameseSerializers include hook in siamese.cpp")
        endif()
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_create_orig}" "${_sim_siam_ext_class}" _sim_siam_p1 "${_sim_siam_p0}")
            if(_sim_siam_p1 STREQUAL _sim_siam_p0)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: SimSiameseDecoder create hook in siamese.cpp")
            endif()
        endif()
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_free_orig}" "${_sim_siam_free_new}" _sim_siam_p2 "${_sim_siam_p1}")
            if(_sim_siam_p2 STREQUAL _sim_siam_p1)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: SimSiameseDecoder free hook in siamese.cpp")
            endif()
        endif()
        if(_sim_siam_ok)
            string(REPLACE "} // extern \"C\"" "${_sim_siam_exports_new}" _sim_siam_patched "${_sim_siam_p2}")
            if(_sim_siam_patched STREQUAL _sim_siam_p2)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: SimSiameseDecoder exports in siamese.cpp")
            endif()
        endif()
    endif()

    if(_sim_siam_ok)
        set(_sim_siamese_map "${CMAKE_CURRENT_BINARY_DIR}/sim_siamese.map")
        string(CONCAT _sim_siamese_map_content
            "{\n"
            "    global:\n"
            "        siamese_*;\n"
            "    local:\n"
            "        *;\n"
            "};\n"
        )
        _sim_safe_stage_write("${_sim_siamese_map}" "${_sim_siamese_map_content}" _sim_siam_ok _sim_siam_reason)
        if(_sim_siam_ok)
            _sim_safe_stage_write("${_sim_siamese_staged_dec_cpp}" "${_sim_siam_dec_patched}" _sim_siam_ok _sim_siam_reason)
        endif()
        if(_sim_siam_ok)
            _sim_safe_stage_write("${_sim_siamese_staged_cpp}" "${_sim_siam_patched}" _sim_siam_ok _sim_siam_reason)
        endif()
    endif()

    if(_sim_siam_ok)

        add_library(sim_siamese SHARED
            "${_sim_siamese_dir}/gf256.cpp"
            "${_sim_siamese_dir}/Logger.cpp"
            "${_sim_siamese_dir}/PacketAllocator.cpp"
            "${_sim_siamese_dir}/SiameseCommon.cpp"
            "${_sim_siamese_staged_cpp}"
            "${_sim_siamese_staged_dec_cpp}"
            "${_sim_siamese_dir}/SiameseEncoder.cpp"
            "${_sim_siamese_dir}/SiameseTools.cpp"
        )
        target_compile_features(sim_siamese PRIVATE cxx_std_14)
        target_compile_options(sim_siamese PRIVATE ${_sim_comp_opt_flags})
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            # Upstream 2017 siamese/gf256.cpp:1482 performs an intentional unaligned uint32_t tail XOR;
            # private to sim_siamese so Serval and all adapters keep full UBSan alignment checks across all configs.
            target_compile_options(sim_siamese PRIVATE -fno-sanitize=alignment)
        endif()
        # Keep C API symbols visible to linker version script even under -DCMAKE_CXX_VISIBILITY_PRESET=hidden.
        set_target_properties(sim_siamese PROPERTIES
            C_VISIBILITY_PRESET default
            CXX_VISIBILITY_PRESET default
            VISIBILITY_INLINES_HIDDEN OFF
            LINK_DEPENDS "${_sim_siamese_map}"
        )
        target_include_directories(sim_siamese PUBLIC "${_sim_siamese_dir}")
        target_link_options(sim_siamese PRIVATE
            "-Wl,--version-script=${_sim_siamese_map}"
            "-Wl,-Bsymbolic"
        )
        target_link_libraries(sim_siamese PRIVATE Threads::Threads)
        set(SIM_HAS_SIAMESE 1)
        message(STATUS "[serval-sims] Mode 2 competitor enabled: siamese (isolated shared lib) from ${_sim_siamese_dir}")
    else()
        list(APPEND _sim_missing_competitors "siamese: ${_sim_siam_reason}")
        message(STATUS "[serval-sims] Mode 2 competitor skipped: siamese (${_sim_siam_reason})")
    endif()
elseif(NOT SIM_ENABLE_COMPETITORS)
    message(STATUS "[serval-sims] Mode 2 competitor skipped: siamese (disabled via SIM_ENABLE_COMPETITORS=OFF)")
else()
    set(_sim_siam_reason "not found at ${_sim_siamese_dir}")
    list(APPEND _sim_missing_competitors "siamese: ${_sim_siam_reason}")
    message(STATUS "[serval-sims] Mode 2 competitor skipped: siamese (${_sim_siam_reason})")
endif()

set(_sim_ccat_dir "${SIM_DEPS_DIR}/CauchyCaterpillar")
set(_sim_ccat_shim_src "${CMAKE_CURRENT_SOURCE_DIR}/adapters/sim_ccat_shim.cpp")
if(SIM_ENABLE_COMPETITORS AND IS_DIRECTORY "${_sim_ccat_dir}")
    set(_sim_ccat_ok TRUE)
    set(_sim_ccat_reason "")
    foreach(_ccat_req
        ccat.cpp ccat.h CCatCodec.cpp CCatCodec.h Counter.h
        gf256.cpp gf256.h PacketAllocator.cpp PacketAllocator.h)
        if(_sim_ccat_ok AND (NOT EXISTS "${_sim_ccat_dir}/${_ccat_req}" OR IS_DIRECTORY "${_sim_ccat_dir}/${_ccat_req}"))
            set(_sim_ccat_ok FALSE)
            set(_sim_ccat_reason "missing required file ${_ccat_req} in ${_sim_ccat_dir}")
        endif()
    endforeach()
    if(_sim_ccat_ok AND (NOT EXISTS "${_sim_ccat_shim_src}" OR IS_DIRECTORY "${_sim_ccat_shim_src}"))
        set(_sim_ccat_ok FALSE)
        set(_sim_ccat_reason "missing required shim ${_sim_ccat_shim_src}")
    endif()

    # Build-tree staging preserves third-party source read-only while hardening CCatCodec.cpp's
    # single-loss prefix check (originalBytes > recoveryBytes -> recoveryBytes < 2 || originalBytes > recoveryBytes - 2).
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_sim_ccat_dir}/CCatCodec.cpp")
    if(_sim_ccat_ok)
        file(READ "${_sim_ccat_dir}/CCatCodec.cpp" _sim_ccat_src_text)
        string(REPLACE "\r\n" "\n" _sim_ccat_src_norm "${_sim_ccat_src_text}")
        string(REPLACE
            "const unsigned originalBytes = (unsigned)ReadU16_LE(data) + 1;\n    if (originalBytes > recoveryBytes)"
            "if (recoveryBytes < 2) { return CCat_InvalidInput; }\n    const unsigned originalBytes = (unsigned)ReadU16_LE(data) + 1;\n    if (originalBytes > recoveryBytes - 2)"
            _sim_ccat_src_patched
            "${_sim_ccat_src_norm}"
        )
        if(_sim_ccat_src_patched STREQUAL _sim_ccat_src_norm)
            set(_sim_ccat_ok FALSE)
            set(_sim_ccat_reason "staging failed: single-loss bounds check hook in CCatCodec.cpp")
        endif()
    endif()

    if(_sim_ccat_ok)
        set(_sim_ccat_map "${CMAKE_CURRENT_BINARY_DIR}/sim_ccat.map")
        string(CONCAT _sim_ccat_map_content
            "{\n"
            "    global:\n"
            "        ccat_*;\n"
            "    local:\n"
            "        *;\n"
            "};\n"
        )
        set(_sim_ccat_staged_cpp "${CMAKE_CURRENT_BINARY_DIR}/ccat_staged/CCatCodec.cpp")
        _sim_safe_stage_write("${_sim_ccat_map}" "${_sim_ccat_map_content}" _sim_ccat_ok _sim_ccat_reason)
        if(_sim_ccat_ok)
            _sim_safe_stage_write("${_sim_ccat_staged_cpp}" "${_sim_ccat_src_patched}" _sim_ccat_ok _sim_ccat_reason)
        endif()
    endif()

    if(_sim_ccat_ok)
        add_library(sim_ccat SHARED
            "${_sim_ccat_dir}/ccat.cpp"
            "${_sim_ccat_staged_cpp}"
            "${_sim_ccat_dir}/gf256.cpp"
            "${_sim_ccat_dir}/PacketAllocator.cpp"
            "${_sim_ccat_shim_src}"
        )
        target_compile_features(sim_ccat PRIVATE cxx_std_14)
        target_compile_options(sim_ccat PRIVATE ${_sim_comp_opt_flags})
        # Keep C API symbols visible to linker version script even under -DCMAKE_CXX_VISIBILITY_PRESET=hidden.
        set_target_properties(sim_ccat PROPERTIES
            C_VISIBILITY_PRESET default
            CXX_VISIBILITY_PRESET default
            VISIBILITY_INLINES_HIDDEN OFF
            LINK_DEPENDS "${_sim_ccat_map}"
        )
        target_include_directories(sim_ccat PUBLIC "${_sim_ccat_dir}")
        target_link_options(sim_ccat PRIVATE
            "-Wl,--version-script=${_sim_ccat_map}"
            "-Wl,-Bsymbolic"
            "-Wl,--wrap=gettimeofday"
        )
        target_link_libraries(sim_ccat PRIVATE Threads::Threads)
        set(SIM_HAS_CCAT 1)
        message(STATUS "[serval-sims] Mode 2 competitor enabled: ccat (isolated shared lib + virtual clock) from ${_sim_ccat_dir}")
    else()
        list(APPEND _sim_missing_competitors "ccat: ${_sim_ccat_reason}")
        message(STATUS "[serval-sims] Mode 2 competitor skipped: ccat (${_sim_ccat_reason})")
    endif()
elseif(NOT SIM_ENABLE_COMPETITORS)
    message(STATUS "[serval-sims] Mode 2 competitor skipped: ccat (disabled via SIM_ENABLE_COMPETITORS=OFF)")
else()
    set(_sim_ccat_reason "not found at ${_sim_ccat_dir}")
    list(APPEND _sim_missing_competitors "ccat: ${_sim_ccat_reason}")
    message(STATUS "[serval-sims] Mode 2 competitor skipped: ccat (${_sim_ccat_reason})")
endif()

if(SIM_REQUIRE_COMPETITORS AND _sim_missing_competitors)
    string(JOIN "\n  - " _sim_missing_joined ${_sim_missing_competitors})
    message(FATAL_ERROR "[serval-sims] SIM_REQUIRE_COMPETITORS=ON but required competitors failed or are missing:\n  - ${_sim_missing_joined}")
endif()

# ============================================================================
# 4. Adapter Libraries (Mode 1 & Mode 2)
# ============================================================================
add_library(sim_mode1_adapters STATIC
    adapters/mode1_adapters.cpp
)
target_compile_features(sim_mode1_adapters PUBLIC cxx_std_20)
target_compile_options(sim_mode1_adapters PRIVATE ${SIM_CXX_FLAGS})
target_include_directories(sim_mode1_adapters PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(sim_mode1_adapters PRIVATE
    SERVAL_SIM_HAS_WIREHAIR=${SIM_HAS_WIREHAIR}
    SERVAL_SIM_HAS_RAPTORQ=${SIM_HAS_RAPTORQ}
)
target_compile_definitions(sim_mode1_adapters PUBLIC
    SERVAL_SIM_BUILD_TYPE="$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,${_sim_single_cfg}>"
)
target_link_libraries(sim_mode1_adapters PUBLIC cheetah_rateless Threads::Threads)
if(SIM_HAS_WIREHAIR)
    target_link_libraries(sim_mode1_adapters PRIVATE wirehair)
endif()
if(SIM_HAS_RAPTORQ)
    if(UNIX)
        target_link_libraries(sim_mode1_adapters PRIVATE sim_raptorq_ffi_lib dl m)
    else()
        target_link_libraries(sim_mode1_adapters PRIVATE sim_raptorq_ffi_lib)
    endif()
endif()

add_library(sim_mode2_adapters STATIC
    adapters/mode2_adapters.cpp
)
target_compile_features(sim_mode2_adapters PUBLIC cxx_std_20)
target_compile_options(sim_mode2_adapters PRIVATE ${SIM_CXX_FLAGS})
target_include_directories(sim_mode2_adapters PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(sim_mode2_adapters PRIVATE
    SERVAL_SIM_HAS_SIAMESE=${SIM_HAS_SIAMESE}
    SERVAL_SIM_HAS_CCAT=${SIM_HAS_CCAT}
)
target_compile_definitions(sim_mode2_adapters PUBLIC
    SERVAL_SIM_BUILD_TYPE="$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,${_sim_single_cfg}>"
)
target_link_libraries(sim_mode2_adapters PUBLIC cheetah_rateless Threads::Threads)
if(SIM_HAS_SIAMESE)
    target_link_libraries(sim_mode2_adapters PRIVATE sim_siamese)
endif()
if(SIM_HAS_CCAT)
    target_link_libraries(sim_mode2_adapters PRIVATE sim_ccat)
endif()

# ============================================================================
# 5. Real-UDP Simulation Executables
# ============================================================================
function(serval_add_sim_executable target_name source_file adapter_lib)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${source_file}")
        add_executable(${target_name} "${source_file}")
        target_compile_features(${target_name} PRIVATE cxx_std_20)
        target_compile_options(${target_name} PRIVATE ${SIM_CXX_FLAGS})
        target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(${target_name} PRIVATE ${adapter_lib} Threads::Threads)
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
        message(STATUS "[serval-sims] Configured executable: ${target_name} (${source_file})")
    else()
        message(STATUS "[serval-sims] Skipping ${target_name} (${source_file} not present)")
    endif()
endfunction()

# Mode 1 real-UDP applications
serval_add_sim_executable(udp_file_transfer udp_file_transfer.cpp sim_mode1_adapters)
serval_add_sim_executable(udp_data_diode    udp_data_diode.cpp    sim_mode1_adapters)

# Mode 2 real-UDP applications
serval_add_sim_executable(udp_live_video    udp_live_video.cpp    sim_mode2_adapters)
serval_add_sim_executable(udp_voip_gaming   udp_voip_gaming.cpp   sim_mode2_adapters)
