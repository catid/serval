cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(serval_competitor_fixed LANGUAGES C CXX)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
endif()

find_package(Threads REQUIRED)

set(CHEETAH_SOURCE_DIR "/home/catid/cheetah" CACHE PATH
    "Path to Cheetah-RS read-only source directory")
set(LEOPARD_SOURCE_DIR "/home/catid/leopard" CACHE PATH
    "Path to Leopard-RS read-only source directory")

set(_SERVAL_FIXED_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common")

# Common warning & optimization flags for benchmark harnesses (baseline ISA so
# Cheetah and Leopard2 runtime ISA dispatch works without COMDAT poisoning).
set(_SERVAL_FIXED_COMPILE_OPTIONS
    -Wall
    -Wextra
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:RelWithDebInfo>:-O3>
)

# ----------------------------------------------------------------------------
# 1. Cheetah-RS out-of-tree integration -> bench_cheetah
# ----------------------------------------------------------------------------
if(NOT TARGET cheetah::cheetah)
    if(NOT EXISTS "${CHEETAH_SOURCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "CHEETAH_SOURCE_DIR does not contain CMakeLists.txt: ${CHEETAH_SOURCE_DIR}")
    endif()
    set(CHEETAH_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CHEETAH_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(CHEETAH_BUILD_CLI OFF CACHE BOOL "" FORCE)
    set(CHEETAH_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory("${CHEETAH_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/cheetah_build" EXCLUDE_FROM_ALL)
endif()

add_executable(bench_cheetah bench_cheetah.cpp)
target_include_directories(bench_cheetah PRIVATE "${_SERVAL_FIXED_COMMON_DIR}")
target_link_libraries(bench_cheetah PRIVATE cheetah::cheetah Threads::Threads)
target_compile_options(bench_cheetah PRIVATE ${_SERVAL_FIXED_COMPILE_OPTIONS})
set_target_properties(bench_cheetah PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

# ----------------------------------------------------------------------------
# 2. Leopard2-RS out-of-tree integration -> bench_leopard
# ----------------------------------------------------------------------------
if(NOT TARGET leopard)
    if(NOT EXISTS "${LEOPARD_SOURCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "LEOPARD_SOURCE_DIR does not contain CMakeLists.txt: ${LEOPARD_SOURCE_DIR}")
    endif()
    set(LEO2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LEO2_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(LEO2_ENABLE_CUDA OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LEOPARD_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/leopard_build" EXCLUDE_FROM_ALL)
endif()

add_executable(bench_leopard bench_leopard.cpp)
target_include_directories(bench_leopard PRIVATE "${_SERVAL_FIXED_COMMON_DIR}")
target_link_libraries(bench_leopard PRIVATE leopard Threads::Threads)
target_compile_options(bench_leopard PRIVATE ${_SERVAL_FIXED_COMPILE_OPTIONS})
set_target_properties(bench_leopard PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

# ----------------------------------------------------------------------------
# 3. Intel ISA-L auto-detection -> bench_isal (real or clean not_installed stub)
# ----------------------------------------------------------------------------
find_library(ISAL_LIBRARY NAMES isal)
find_path(ISAL_INCLUDE_DIR NAMES isa-l/erasure_code.h erasure_code.h)

add_executable(bench_isal bench_isal.cpp)
target_include_directories(bench_isal PRIVATE "${_SERVAL_FIXED_COMMON_DIR}")
target_link_libraries(bench_isal PRIVATE Threads::Threads)
target_compile_options(bench_isal PRIVATE ${_SERVAL_FIXED_COMPILE_OPTIONS})
set_target_properties(bench_isal PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

if(ISAL_LIBRARY AND ISAL_INCLUDE_DIR)
    message(STATUS "[fixed] Found libisal: ${ISAL_LIBRARY} (include: ${ISAL_INCLUDE_DIR})")
    target_compile_definitions(bench_isal PRIVATE SERVAL_HAS_ISAL=1)
    if(EXISTS "${ISAL_INCLUDE_DIR}/isa-l/erasure_code.h")
        target_compile_definitions(bench_isal PRIVATE SERVAL_ISAL_HEADER_SUBDIR=1)
    else()
        target_compile_definitions(bench_isal PRIVATE SERVAL_ISAL_HEADER_SUBDIR=0)
    endif()
    target_include_directories(bench_isal PRIVATE "${ISAL_INCLUDE_DIR}")
    target_link_libraries(bench_isal PRIVATE "${ISAL_LIBRARY}")
else()
    message(STATUS "[fixed] libisal not found; building bench_isal with SERVAL_HAS_ISAL=0")
    target_compile_definitions(bench_isal PRIVATE SERVAL_HAS_ISAL=0)
endif()
