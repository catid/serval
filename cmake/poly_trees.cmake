# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Modular CMake fragment for novel-basis polynomial trees, Swap-Ratio locators,
# Regime C frequency-cached payload merges, and Mode 2 Cauchy burst weights.

# poly_trees.hpp depends on kernels/kernels.hpp and the scalar kernel implementation:
# register only when the kernels module actually registered its baseline sources.
get_target_property(_cr_poly_lib_sources cheetah_rateless SOURCES)
set(_cr_poly_has_kernels OFF)
if(_cr_poly_lib_sources AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/kernels/kernels.hpp")
    string(JOIN ";" _cr_poly_lib_sources_str ${_cr_poly_lib_sources})
    if(_cr_poly_lib_sources_str MATCHES "kernels_dispatch\\.cpp" AND
       _cr_poly_lib_sources_str MATCHES "kernels_scalar\\.cpp")
        set(_cr_poly_has_kernels ON)
    endif()
endif()

if(_cr_poly_has_kernels)
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/poly/poly_trees.cpp
        src/internal/poly/locators.cpp
    )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_poly_trees.cpp")
        cheetah_rateless_add_test(test_poly_trees tests/test_poly_trees.cpp)
    endif()
else()
    message(STATUS "cheetah_rateless: kernels module not registered; skipping poly_trees/locators")
endif()
