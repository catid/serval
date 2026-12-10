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
