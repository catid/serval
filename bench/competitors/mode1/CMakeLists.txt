cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(serval_competitors_mode1 LANGUAGES C CXX)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
endif()

find_package(Threads REQUIRED)

if(NOT DEFINED COMPETITOR_DEPS_DIR OR "${COMPETITOR_DEPS_DIR}" STREQUAL "")
    set(COMPETITOR_DEPS_DIR "/home/catid/stream/build-competitors/deps" CACHE PATH "Path to cloned competitor dependencies")
endif()
if(NOT DEFINED COMPETITOR_TOOLS_DIR OR "${COMPETITOR_TOOLS_DIR}" STREQUAL "")
    set(COMPETITOR_TOOLS_DIR "/home/catid/stream/build-competitors/tools" CACHE PATH "Path to local competitor build tools")
endif()

set(MODE1_COMMON_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common")
set(MODE1_RAPTORQ_FFI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../raptorq_ffi")

set(MODE1_BENCH_CXX_FLAGS -O3 -DNDEBUG -march=native -Wall -Wextra)

# ============================================================================
# 1. Wirehair (V1 reuseOpt + V2 BorrowedImmutable) — separate binary
# ============================================================================
set(WIREHAIR_SRC_DIR "${COMPETITOR_DEPS_DIR}/wirehair")
if(EXISTS "${WIREHAIR_SRC_DIR}/CMakeLists.txt")
    # Local non-CACHE overrides (CMP0077 NEW) avoid mutating sibling subprojects
    set(MARCH_NATIVE ON)
    set(BUILD_TESTS OFF)
    set(BUILD_CODEC_V2 OFF)
    set(WIREHAIR_BUILD_BENCHMARKS OFF)
    set(WIREHAIR_BUILD_TOOLS OFF)
    set(BUILD_SHARED_LIBS OFF)
    set(WIREHAIR_BUILD_BOTH OFF)
    set(WIREHAIR_STRICT_WARNINGS OFF)

    add_subdirectory("${WIREHAIR_SRC_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/wirehair_build" EXCLUDE_FROM_ALL)

    add_executable(bench_wirehair bench_wirehair.cpp)
    target_compile_features(bench_wirehair PRIVATE cxx_std_17)
    target_compile_options(bench_wirehair PRIVATE ${MODE1_BENCH_CXX_FLAGS})
    target_include_directories(bench_wirehair PRIVATE "${MODE1_COMMON_INCLUDE_DIR}")
    target_link_libraries(bench_wirehair PRIVATE wirehair Threads::Threads)
else()
    message(WARNING "Wirehair source directory not found at ${WIREHAIR_SRC_DIR}; skipping bench_wirehair")
endif()

# ============================================================================
# 2. RaptorQ (cberner/raptorq via zero-overhead Rust staticlib FFI)
# ============================================================================
set(RAPTORQ_DEP_DIR "${COMPETITOR_DEPS_DIR}/raptorq")
if(EXISTS "${RAPTORQ_DEP_DIR}/Cargo.toml" AND EXISTS "${MODE1_RAPTORQ_FFI_DIR}/Cargo.toml")
    set(LOCAL_RUST_BIN_DIR "${COMPETITOR_TOOLS_DIR}/rust-1.93.0/bin")
    if(EXISTS "${LOCAL_RUST_BIN_DIR}/cargo" AND EXISTS "${LOCAL_RUST_BIN_DIR}/rustc")
        set(MODE1_CARGO_EXECUTABLE "${LOCAL_RUST_BIN_DIR}/cargo")
        set(MODE1_RUSTC_EXECUTABLE "${LOCAL_RUST_BIN_DIR}/rustc")
    else()
        find_program(MODE1_CARGO_EXECUTABLE cargo REQUIRED)
        find_program(MODE1_RUSTC_EXECUTABLE rustc REQUIRED)
    endif()

    set(RAPTORQ_CARGO_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/raptorq_target")
    set(RAPTORQ_FFI_STATIC_LIB "${RAPTORQ_CARGO_TARGET_DIR}/release/libraptorq_ffi.a")

    add_custom_command(
        OUTPUT "${RAPTORQ_FFI_STATIC_LIB}"
        COMMAND "${CMAKE_COMMAND}" -E env
            "RUSTC=${MODE1_RUSTC_EXECUTABLE}"
            "RUSTFLAGS=-C opt-level=3 -C target-cpu=native"
            "${MODE1_CARGO_EXECUTABLE}" build
                --release
                --offline
                --manifest-path "${MODE1_RAPTORQ_FFI_DIR}/Cargo.toml"
                --target-dir "${RAPTORQ_CARGO_TARGET_DIR}"
        DEPENDS
            "${MODE1_RAPTORQ_FFI_DIR}/Cargo.toml"
            "${MODE1_RAPTORQ_FFI_DIR}/src/lib.rs"
            "${MODE1_RAPTORQ_FFI_DIR}/include/raptorq_ffi.h"
            "${RAPTORQ_DEP_DIR}/Cargo.toml"
        COMMENT "Building raptorq_ffi static library (Release, LTO=fat, target-cpu=native)"
        VERBATIM
    )

    add_custom_target(raptorq_ffi_build DEPENDS "${RAPTORQ_FFI_STATIC_LIB}")

    add_library(raptorq_ffi_lib STATIC IMPORTED)
    set_target_properties(raptorq_ffi_lib PROPERTIES
        IMPORTED_LOCATION "${RAPTORQ_FFI_STATIC_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${MODE1_RAPTORQ_FFI_DIR}/include"
    )
    add_dependencies(raptorq_ffi_lib raptorq_ffi_build)

    add_executable(bench_raptorq bench_raptorq.cpp)
    target_compile_features(bench_raptorq PRIVATE cxx_std_17)
    target_compile_options(bench_raptorq PRIVATE ${MODE1_BENCH_CXX_FLAGS})
    target_include_directories(bench_raptorq PRIVATE "${MODE1_COMMON_INCLUDE_DIR}")
    target_link_libraries(bench_raptorq PRIVATE raptorq_ffi_lib Threads::Threads dl m)
else()
    message(WARNING "RaptorQ source directory not found at ${RAPTORQ_DEP_DIR}; skipping bench_raptorq")
endif()

# ============================================================================
# 3. Fecal (private fecal_mode1_lib to avoid gf256.cpp symbol collision!)
# ============================================================================
set(FECAL_SRC_DIR "${COMPETITOR_DEPS_DIR}/fecal")
if(EXISTS "${FECAL_SRC_DIR}/fecal.cpp")
    add_library(fecal_mode1_lib STATIC
        "${FECAL_SRC_DIR}/gf256.cpp"
        "${FECAL_SRC_DIR}/FecalCommon.cpp"
        "${FECAL_SRC_DIR}/FecalEncoder.cpp"
        "${FECAL_SRC_DIR}/FecalDecoder.cpp"
        "${FECAL_SRC_DIR}/fecal.cpp"
    )
    target_compile_features(fecal_mode1_lib PRIVATE cxx_std_11)
    target_compile_options(fecal_mode1_lib PRIVATE -O3 -DNDEBUG -march=native)
    target_include_directories(fecal_mode1_lib PUBLIC "${FECAL_SRC_DIR}")

    add_executable(bench_fecal bench_fecal.cpp)
    target_compile_features(bench_fecal PRIVATE cxx_std_17)
    target_compile_options(bench_fecal PRIVATE ${MODE1_BENCH_CXX_FLAGS})
    target_include_directories(bench_fecal PRIVATE "${MODE1_COMMON_INCLUDE_DIR}")
    target_link_libraries(bench_fecal PRIVATE fecal_mode1_lib Threads::Threads)
else()
    message(WARNING "Fecal source directory not found at ${FECAL_SRC_DIR}; skipping bench_fecal")
endif()
