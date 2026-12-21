# Modular CMake fragment for Unified Serval Benchmarks

if(SERVAL_BUILD_BENCHMARKS AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/bench_serval.cpp")
    add_executable(bench_serval bench/bench_serval.cpp)
    set_target_properties(bench_serval PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(bench_serval PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/internal"
    )
    target_compile_definitions(bench_serval PRIVATE ${SERVAL_ISA_DEFINES})
    target_compile_options(bench_serval PRIVATE
        ${SERVAL_COMMON_FLAGS}
        ${SERVAL_BASELINE_CXX_TARGET_FLAGS}
    )
    if(NOT MSVC)
        target_compile_options(bench_serval PRIVATE -fno-lto)
        target_link_options(bench_serval PRIVATE -fno-lto)
    endif()
    _serval_disable_ipo_all_configs(bench_serval)
    set(THREADS_PREFER_PTHREAD_FLAG ON)
    find_package(Threads REQUIRED)
    if(TARGET serval_shared)
        target_link_libraries(bench_serval PRIVATE serval_shared Threads::Threads ${CMAKE_DL_LIBS})
    else()
        target_compile_definitions(bench_serval PRIVATE SERVAL_BENCH_STATIC_DIRECT=1)
        target_link_libraries(bench_serval PRIVATE serval::serval Threads::Threads ${CMAKE_DL_LIBS})
    endif()
endif()
