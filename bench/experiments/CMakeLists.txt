cmake_minimum_required(VERSION 3.22)
project(serval_experiments LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

# Strict per-TU ISA isolation: NEVER add -mavx2 or -mgfni globally!
set(EXP_COMMON_FLAGS -O3 -DNDEBUG -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
set(EXP_AVX2_FLAGS -mavx2 -mssse3 -mpclmul -mno-avx512f -mno-avx512vl -mno-avx512bw -mno-avx512dq -mno-avx512cd)
set(EXP_GFNI_FLAGS -mavx2 -mgfni -mvpclmulqdq -mno-avx512f -mno-avx512vl -mno-avx512bw -mno-avx512dq -mno-avx512cd)

# Experiment 1: Mode 2 Staggered Staircase Rank Monte Carlo
add_executable(exp1_staggered_rank_mc
    exp1_staggered_rank_mc.cpp
    exp1_rank_kernels_gfni.cpp
)
target_compile_options(exp1_staggered_rank_mc PRIVATE ${EXP_COMMON_FLAGS})
set_source_files_properties(exp1_rank_kernels_gfni.cpp PROPERTIES COMPILE_OPTIONS "${EXP_GFNI_FLAGS}")
target_link_libraries(exp1_staggered_rank_mc PRIVATE Threads::Threads)

# Shared SIMD kernel library for Experiments 2-6 (added once exp_kernels_scalar.cpp exists)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/exp_kernels_scalar.cpp")
    add_library(exp_kernels STATIC
        exp_kernels_scalar.cpp
        exp_kernels_avx2.cpp
        exp_kernels_gfni.cpp
    )
    target_compile_options(exp_kernels PRIVATE ${EXP_COMMON_FLAGS})
    set_source_files_properties(exp_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "${EXP_AVX2_FLAGS}")
    set_source_files_properties(exp_kernels_gfni.cpp PROPERTIES COMPILE_OPTIONS "${EXP_GFNI_FLAGS}")

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_exp_kernels.cpp")
        add_executable(test_exp_kernels test_exp_kernels.cpp)
        target_compile_options(test_exp_kernels PRIVATE ${EXP_COMMON_FLAGS})
        target_link_libraries(test_exp_kernels PRIVATE exp_kernels Threads::Threads)
    endif()

    foreach(exp_name
        exp2_dyadic_vs_padded_k
        exp3_fafft_orbit_vs_philch
        exp4_mode1_regime_crossovers
        exp5_mode2_flat_vs_dyadic_jitter
        exp6_threadripper_ccd_scaling
    )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${exp_name}.cpp")
            add_executable(${exp_name} ${exp_name}.cpp)
            target_compile_options(${exp_name} PRIVATE ${EXP_COMMON_FLAGS})
            target_link_libraries(${exp_name} PRIVATE exp_kernels Threads::Threads)
        endif()
    endforeach()
endif()
