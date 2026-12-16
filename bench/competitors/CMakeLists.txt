cmake_minimum_required(VERSION 3.22)

# Standalone OR included via top-level CMake (-DSERVAL_BUILD_COMPETITORS=ON).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(serval_competitor_benchmarks
        VERSION 0.1.0
        DESCRIPTION "Isolated streaming competitor benchmark & reproducibility harness for serval"
        LANGUAGES C CXX
    )
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
endif()

find_package(Threads REQUIRED)

# Configurable paths to fetched third-party deps (strictly inside gitignored build dir).
set(COMPETITOR_DEPS_DIR "${CMAKE_BINARY_DIR}/deps" CACHE PATH
    "Directory containing cloned third-party streaming competitor repos (gitignored)")
set(COMPETITOR_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH
    "Path to bench/competitors common headers")

# Fallback: if deps live in repo's standard build-competitors/deps when included from another build dir
get_filename_component(_serval_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if(NOT EXISTS "${COMPETITOR_DEPS_DIR}/siamese" AND EXISTS "${_serval_repo_root}/build-competitors/deps/siamese")
    set(COMPETITOR_DEPS_DIR "${_serval_repo_root}/build-competitors/deps" CACHE PATH "" FORCE)
endif()

option(SERVAL_COMPETITORS_MODE2 "Build Mode 2 (Streaming) competitors: siamese, CauchyCaterpillar, swif-codec" ON)

message(STATUS "[serval-competitors] COMPETITOR_DEPS_DIR  = ${COMPETITOR_DEPS_DIR}")

if(SERVAL_COMPETITORS_MODE2 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mode2/CMakeLists.txt")
    add_subdirectory(mode2)
endif()
