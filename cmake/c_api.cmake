# Canonical 21-symbol SERVAL_1.0 C99 ABI manifest & C99/C11/C++20 test targets

set(_serval_exported_symbols
    serval_version
    serval_status_string
    serval_active_isa
    serval_isa_supported
    serval_plan
    serval_encoder_create
    serval_encoder_destroy
    serval_encoder_reset
    serval_encoder_add_source
    serval_encoder_emit_repair
    serval_encoder_emit_repair_batch
    serval_decoder_create
    serval_decoder_destroy
    serval_decoder_reset
    serval_decoder_add_source
    serval_decoder_add_repair
    serval_decoder_add_repair_batch
    serval_decoder_peek_recovered
    serval_decoder_pop_recovered
    serval_decoder_flush
    serval_decoder_stats
)

list(LENGTH _serval_exported_symbols _serval_export_cnt)
if(NOT _serval_export_cnt EQUAL 21)
    message(FATAL_ERROR "Expected exact 21 SERVAL_1.0 exported symbols, got ${_serval_export_cnt}")
endif()

# Check the Mach-O list on every host, including Linux CI.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/serval.exports")
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/src/serval.exports" _serval_macho_exports)
list(TRANSFORM _serval_exported_symbols PREPEND "_" OUTPUT_VARIABLE _serval_expected_macho)
if(NOT _serval_macho_exports STREQUAL _serval_expected_macho)
    message(FATAL_ERROR "src/serval.exports must match the SERVAL_1.0 C99 manifest")
endif()

if(SERVAL_BUILD_TESTS AND BUILD_TESTING)
    foreach(_cpp_test IN ITEMS
        test_tower
        test_namespace_coexistence
        test_headers
        test_c_api
        test_adversarial_api
        test_stream
        test_frozen_window
        test_cyclic_burst
        test_algebraic_theorems
        test_fuzz_differential
    )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${_cpp_test}.cpp")
            serval_add_test(${_cpp_test} "tests/${_cpp_test}.cpp")
        endif()
    endforeach()
    if(TARGET test_namespace_coexistence AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_namespace_coexistence_tu2.cpp")
        target_sources(test_namespace_coexistence PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_namespace_coexistence_tu2.cpp")
    endif()
    if(TARGET test_adversarial_api AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "WASI")
        find_package(Threads REQUIRED)
        target_link_libraries(test_adversarial_api PRIVATE Threads::Threads)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_c99.c")
        add_executable(test_abi_c99 tests/test_abi_c99.c)
        set_target_properties(test_abi_c99 PROPERTIES
            C_STANDARD 99
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
        )
        target_include_directories(test_abi_c99 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        if(NOT MSVC)
            target_compile_options(test_abi_c99 PRIVATE
                -Wall -Wextra -Wpedantic -fno-lto
                $<$<BOOL:${SERVAL_WARNINGS_AS_ERRORS}>:-Werror>
                ${SERVAL_BASELINE_C_TARGET_FLAGS}
            )
            target_link_options(test_abi_c99 PRIVATE -fno-lto)
        endif()
        _serval_disable_ipo_all_configs(test_abi_c99)
        target_link_libraries(test_abi_c99 PRIVATE serval::serval)
        add_test(NAME test_abi_c99 COMMAND test_abi_c99)

        if(NOT MSVC)
            add_executable(test_abi_c99_short_enums tests/test_abi_c99.c)
            set_target_properties(test_abi_c99_short_enums PROPERTIES
                C_STANDARD 11
                C_STANDARD_REQUIRED ON
                C_EXTENSIONS OFF
            )
            target_include_directories(test_abi_c99_short_enums PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
            target_compile_options(test_abi_c99_short_enums PRIVATE
                -Wall -Wextra -Wpedantic -fshort-enums -fno-lto
                $<$<BOOL:${SERVAL_WARNINGS_AS_ERRORS}>:-Werror>
                ${SERVAL_BASELINE_C_TARGET_FLAGS}
            )
            target_link_options(test_abi_c99_short_enums PRIVATE -fno-lto)
            _serval_disable_ipo_all_configs(test_abi_c99_short_enums)
            target_link_libraries(test_abi_c99_short_enums PRIVATE serval::serval)
            add_test(NAME test_abi_c99_short_enums COMMAND test_abi_c99_short_enums)
        endif()

        if(TARGET serval_shared)
            add_executable(test_abi_c99_shared tests/test_abi_c99.c)
            set_target_properties(test_abi_c99_shared PROPERTIES
                C_STANDARD 99
                C_STANDARD_REQUIRED ON
                C_EXTENSIONS OFF
            )
            target_include_directories(test_abi_c99_shared PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
            if(NOT MSVC)
                target_compile_options(test_abi_c99_shared PRIVATE
                    -Wall -Wextra -Wpedantic -fno-lto
                    $<$<BOOL:${SERVAL_WARNINGS_AS_ERRORS}>:-Werror>
                    ${SERVAL_BASELINE_C_TARGET_FLAGS}
                )
                target_link_options(test_abi_c99_shared PRIVATE -fno-lto)
            endif()
            _serval_disable_ipo_all_configs(test_abi_c99_shared)
            target_link_libraries(test_abi_c99_shared PRIVATE serval::serval_shared)
            add_test(NAME test_abi_c99_shared COMMAND test_abi_c99_shared)
        endif()
    endif()
endif()
