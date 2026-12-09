cmake_minimum_required(VERSION 3.22)

# Standalone OR included via top-level CMake (-DSERVAL_BUILD_COMPETITORS=ON).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(serval_competitor_benchmarks
        VERSION 0.1.0
        DESCRIPTION "Isolated competitor benchmark & reproducibility harness for serval (cheetah-rateless)"
        LANGUAGES C CXX
    )
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
endif()

find_package(Threads REQUIRED)

# Configurable paths to fetched third-party deps (strictly inside build dir) and read-only local repos.
set(COMPETITOR_DEPS_DIR "${CMAKE_BINARY_DIR}/deps" CACHE PATH
    "Directory containing cloned third-party competitor repos (gitignored)")
set(COMPETITOR_TOOLS_DIR "${CMAKE_BINARY_DIR}/tools" CACHE PATH
    "Directory containing optional local toolchains (e.g., rust-1.93.0)")
set(CHEETAH_SOURCE_DIR "/home/catid/cheetah" CACHE PATH
    "Read-only path to catid/cheetah repository")
set(LEOPARD_SOURCE_DIR "/home/catid/leopard" CACHE PATH
    "Read-only path to catid/leopard repository")
set(COMPETITOR_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH
    "Path to bench/competitors common headers")

# Fallback: if deps live in repo's standard build-competitors/deps when included from another build dir
get_filename_component(_serval_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if(NOT EXISTS "${COMPETITOR_DEPS_DIR}/wirehair" AND EXISTS "${_serval_repo_root}/build-competitors/deps/wirehair")
    set(COMPETITOR_DEPS_DIR "${_serval_repo_root}/build-competitors/deps" CACHE PATH "" FORCE)
endif()
if(NOT EXISTS "${COMPETITOR_TOOLS_DIR}/rust-1.93.0" AND EXISTS "${_serval_repo_root}/build-competitors/tools/rust-1.93.0")
    set(COMPETITOR_TOOLS_DIR "${_serval_repo_root}/build-competitors/tools" CACHE PATH "" FORCE)
endif()

option(SERVAL_COMPETITORS_MODE1 "Build Mode 1 (Block Fountain) competitors: wirehair, raptorq, fecal" ON)
option(SERVAL_COMPETITORS_MODE2 "Build Mode 2 (Streaming) competitors: siamese, CauchyCaterpillar, swif-codec" ON)
option(SERVAL_COMPETITORS_FIXED "Build Fixed-Rate MDS baselines: cheetah, leopard, optional libisal" ON)

message(STATUS "[serval-competitors] COMPETITOR_DEPS_DIR  = ${COMPETITOR_DEPS_DIR}")
message(STATUS "[serval-competitors] COMPETITOR_TOOLS_DIR = ${COMPETITOR_TOOLS_DIR}")
message(STATUS "[serval-competitors] CHEETAH_SOURCE_DIR   = ${CHEETAH_SOURCE_DIR}")
message(STATUS "[serval-competitors] LEOPARD_SOURCE_DIR   = ${LEOPARD_SOURCE_DIR}")

if(SERVAL_COMPETITORS_MODE1 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mode1/CMakeLists.txt")
    add_subdirectory(mode1)
endif()

if(SERVAL_COMPETITORS_MODE2 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mode2/CMakeLists.txt")
    add_subdirectory(mode2)
endif()

if(SERVAL_COMPETITORS_FIXED AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/fixed/CMakeLists.txt")
    add_subdirectory(fixed)
endif()
