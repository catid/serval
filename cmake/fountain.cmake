# Modular CMake fragment for Mode 1 Fountain Encoder & Decoder (owned by mode1-encoder)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_encoder.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/fountain/fountain_encoder.cpp
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_decoder.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/fountain/fountain_decoder.cpp
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fountain.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_encoder.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_decoder.cpp")
    cheetah_rateless_add_test(test_fountain tests/test_fountain.cpp)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fountain_decoder_ram.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_encoder.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/fountain/fountain_decoder.cpp")
    cheetah_rateless_add_test(test_fountain_decoder_ram tests/test_fountain_decoder_ram.cpp)
endif()

# ----------------------------------------------------------------------------
# Serval v2 Mode-1 Fountain (PC6/PC5)
# Strictly gated on SERVAL_ENABLE_V2_FOUNTAIN (defined in root CMakeLists.txt).
# Fails closed at configure time if any required source TU is missing.
# ----------------------------------------------------------------------------
if(DEFINED _serval_v2_fountain_enabled)
    set(_v2f_active ${_serval_v2_fountain_enabled})
else()
    set(_v2f_active ${SERVAL_ENABLE_V2_FOUNTAIN})
endif()
if(_v2f_active)
    foreach(_v2f_src IN ITEMS
        src/internal/v2_fountain/v2_fountain_prf.cpp
        src/internal/v2_fountain/v2_fountain_kernels_scalar.cpp
        src/internal/v2_fountain/v2_fountain_solver.cpp
        src/internal/v2_fountain/v2_fountain_p32.cpp
        src/internal/v2_fountain/v2_fountain_s5.cpp
    )
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_v2f_src}")
            message(FATAL_ERROR "SERVAL_ENABLE_V2_FOUNTAIN=ON requires missing baseline TU: ${_v2f_src}")
        endif()
    endforeach()
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/v2_fountain/v2_fountain_prf.cpp
        src/internal/v2_fountain/v2_fountain_kernels_scalar.cpp
        src/internal/v2_fountain/v2_fountain_solver.cpp
        src/internal/v2_fountain/v2_fountain_p32.cpp
        src/internal/v2_fountain/v2_fountain_s5.cpp
    )

    if(CHEETAH_RATELESS_ARCH_X86_64)
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_fountain/v2_fountain_kernels_avx2.cpp")
            message(FATAL_ERROR "SERVAL_ENABLE_V2_FOUNTAIN=ON requires missing AVX2 TU: src/internal/v2_fountain/v2_fountain_kernels_avx2.cpp")
        endif()
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_fountain/v2_fountain_kernels_avx2_gfni.cpp")
            message(FATAL_ERROR "SERVAL_ENABLE_V2_FOUNTAIN=ON requires missing AVX2_GFNI TU: src/internal/v2_fountain/v2_fountain_kernels_avx2_gfni.cpp")
        endif()
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_fountain/v2_fountain_kernels_avx512.cpp")
            message(FATAL_ERROR "SERVAL_ENABLE_V2_FOUNTAIN=ON requires missing AVX512 TU: src/internal/v2_fountain/v2_fountain_kernels_avx512.cpp")
        endif()
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/v2_fountain/v2_fountain_kernels_avx512_gfni.cpp")
            message(FATAL_ERROR "SERVAL_ENABLE_V2_FOUNTAIN=ON requires missing AVX512_GFNI TU: src/internal/v2_fountain/v2_fountain_kernels_avx512_gfni.cpp")
        endif()
        cheetah_rateless_add_sources(ISA AVX2
            src/internal/v2_fountain/v2_fountain_kernels_avx2.cpp
        )
        cheetah_rateless_add_sources(ISA AVX2_GFNI
            src/internal/v2_fountain/v2_fountain_kernels_avx2_gfni.cpp
        )
        cheetah_rateless_add_sources(ISA AVX512
            src/internal/v2_fountain/v2_fountain_kernels_avx512.cpp
        )
        cheetah_rateless_add_sources(ISA AVX512_GFNI
            src/internal/v2_fountain/v2_fountain_kernels_avx512_gfni.cpp
        )
    endif()

    target_compile_definitions(cheetah_rateless PRIVATE
        SERVAL_ENABLE_V2_FOUNTAIN=1
        SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
    )
endif()
