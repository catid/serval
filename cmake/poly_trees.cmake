# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Modular CMake fragment for novel-basis polynomial trees, Swap-Ratio locators,
# Regime C frequency-cached payload merges, and Mode 2 Cauchy burst weights.

cheetah_rateless_add_sources(ISA BASELINE
    src/internal/poly/poly_trees.cpp
    src/internal/poly/locators.cpp
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_poly_trees.cpp")
    cheetah_rateless_add_test(test_poly_trees tests/test_poly_trees.cpp)
endif()
