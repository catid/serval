# Modular CMake fragment for Mode 2 Causal Sliding-Window Streaming (owned by mode2-encoder)

cheetah_rateless_add_sources(ISA BASELINE
    src/internal/stream/stream_encoder.cpp
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/internal/stream/stream_decoder.cpp")
    cheetah_rateless_add_sources(ISA BASELINE
        src/internal/stream/stream_decoder.cpp
    )

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stream.cpp")
        cheetah_rateless_add_test(test_stream
            tests/test_stream.cpp
            src/internal/stream/stream_decoder.cpp
        )
        if(TARGET test_stream)
            target_compile_definitions(test_stream PRIVATE CHEETAH_STREAM_DECODER_TEST_DIAG=1)
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stream_algo_upgrades.cpp")
        cheetah_rateless_add_test(test_stream_algo_upgrades
            tests/test_stream_algo_upgrades.cpp
        )
    endif()
endif()
