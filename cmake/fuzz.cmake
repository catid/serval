# Clang libFuzzer targets for Unified Serval Codec (P1-12: wires SERVAL_FUZZ_{COMPILE,LINK}_FLAGS)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
    message(FATAL_ERROR "SERVAL_BUILD_FUZZERS=ON requires Clang with libFuzzer support")
endif()

set(_fuzz_compile_flags
    -fsanitize=fuzzer-no-link,address,undefined
    -fno-sanitize-recover=all
    -fno-omit-frame-pointer
    -g
    -O2
    -fno-lto
)
set(_fuzz_link_flags
    -fsanitize=fuzzer,address,undefined
    -fno-sanitize-recover=all
    -fno-lto
)

if(NOT "${SERVAL_FUZZ_COMPILE_FLAGS}" STREQUAL "")
    separate_arguments(_user_fuzz_cflags NATIVE_COMMAND "${SERVAL_FUZZ_COMPILE_FLAGS}")
    list(APPEND _fuzz_compile_flags ${_user_fuzz_cflags})
endif()
if(NOT "${SERVAL_FUZZ_LINK_FLAGS}" STREQUAL "")
    separate_arguments(_user_fuzz_lflags NATIVE_COMMAND "${SERVAL_FUZZ_LINK_FLAGS}")
    list(APPEND _fuzz_link_flags ${_user_fuzz_lflags})
endif()

get_target_property(_serval_srcs serval SOURCES)
add_library(serval_fuzz_lib STATIC ${_serval_srcs})
set_target_properties(serval_fuzz_lib PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
target_include_directories(serval_fuzz_lib
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/internal"
)
target_compile_definitions(serval_fuzz_lib PRIVATE ${SERVAL_ISA_DEFINES} SERVAL_BUILDING=1)
target_compile_options(serval_fuzz_lib PRIVATE ${SERVAL_COMMON_FLAGS} ${_fuzz_compile_flags})
target_link_libraries(serval_fuzz_lib PUBLIC Threads::Threads)
_serval_disable_ipo_all_configs(serval_fuzz_lib)

foreach(_ftgt IN ITEMS fuzz_stream fuzz_headers fuzz_c_api)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/fuzz/${_ftgt}.cpp")
        add_executable(${_ftgt} "fuzz/${_ftgt}.cpp")
        set_target_properties(${_ftgt} PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        target_compile_options(${_ftgt} PRIVATE
            ${SERVAL_COMMON_FLAGS}
            ${SERVAL_BASELINE_CXX_TARGET_FLAGS}
            ${_fuzz_compile_flags}
        )
        target_link_options(${_ftgt} PRIVATE ${_fuzz_link_flags})
        target_link_libraries(${_ftgt} PRIVATE serval_fuzz_lib)
        _serval_disable_ipo_all_configs(${_ftgt})
        if(SERVAL_BUILD_TESTS AND BUILD_TESTING)
            add_test(NAME ${_ftgt}_smoke COMMAND ${_ftgt} "-runs=${SERVAL_FUZZ_SMOKE_RUNS}")
        endif()
    endif()
endforeach()
