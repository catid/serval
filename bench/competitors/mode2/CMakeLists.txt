# Mode 2 (Causal Sliding-Window Streaming) Competitor Benchmarks
# Supports both add_subdirectory(mode2) from bench/competitors/CMakeLists.txt
# AND standalone invocation (cmake -S bench/competitors/mode2 -B ...).

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.16)
    project(serval_competitors_mode2 LANGUAGES C CXX)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
endif()

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

if(NOT DEFINED COMPETITOR_DEPS_DIR)
    set(COMPETITOR_DEPS_DIR "/home/catid/stream/build-competitors/deps" CACHE PATH "Path to cloned competitor repositories")
endif()

set(MODE2_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common")
set(MODE2_BENCH_COMPILE_OPTS -O3 -DNDEBUG -march=native -Wall -Wextra)

# ============================================================================
# 1. Siamese (catid/siamese) — private static library & isolated executable
#    Isolated from CauchyCaterpillar because both define gf256.cpp & PacketAllocator.cpp!
# ============================================================================
set(SIAMESE_DIR "${COMPETITOR_DEPS_DIR}/siamese")
if(EXISTS "${SIAMESE_DIR}/siamese.cpp")
    add_library(siamese_comp_lib STATIC
        "${SIAMESE_DIR}/gf256.cpp"
        "${SIAMESE_DIR}/Logger.cpp"
        "${SIAMESE_DIR}/PacketAllocator.cpp"
        "${SIAMESE_DIR}/SiameseCommon.cpp"
        "${SIAMESE_DIR}/siamese.cpp"
        "${SIAMESE_DIR}/SiameseDecoder.cpp"
        "${SIAMESE_DIR}/SiameseEncoder.cpp"
        "${SIAMESE_DIR}/SiameseTools.cpp"
    )
    target_compile_features(siamese_comp_lib PRIVATE cxx_std_14)
    target_compile_options(siamese_comp_lib PRIVATE -O3 -DNDEBUG -march=native -w)
    target_include_directories(siamese_comp_lib PUBLIC "${SIAMESE_DIR}")
    target_link_libraries(siamese_comp_lib PUBLIC Threads::Threads)

    add_executable(bench_siamese
        "${CMAKE_CURRENT_SOURCE_DIR}/bench_siamese.cpp"
    )
    target_compile_features(bench_siamese PRIVATE cxx_std_17)
    target_compile_options(bench_siamese PRIVATE ${MODE2_BENCH_COMPILE_OPTS})
    target_include_directories(bench_siamese PRIVATE
        "${MODE2_COMMON_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(bench_siamese PRIVATE siamese_comp_lib Threads::Threads)
else()
    message(WARNING "[mode2] Siamese repo not found at ${SIAMESE_DIR}; skipping bench_siamese")
endif()

# ============================================================================
# 2. CauchyCaterpillar (catid/CauchyCaterpillar) — private static lib & executable
# ============================================================================
set(CCAT_DIR "${COMPETITOR_DEPS_DIR}/CauchyCaterpillar")
if(EXISTS "${CCAT_DIR}/ccat.cpp")
    add_library(ccat_comp_lib STATIC
        "${CCAT_DIR}/ccat.cpp"
        "${CCAT_DIR}/CCatCodec.cpp"
        "${CCAT_DIR}/gf256.cpp"
        "${CCAT_DIR}/PacketAllocator.cpp"
    )
    target_compile_features(ccat_comp_lib PRIVATE cxx_std_14)
    target_compile_options(ccat_comp_lib PRIVATE -O3 -DNDEBUG -march=native -w)
    target_include_directories(ccat_comp_lib PUBLIC "${CCAT_DIR}")
    target_link_libraries(ccat_comp_lib PUBLIC Threads::Threads)

    add_executable(bench_ccat
        "${CMAKE_CURRENT_SOURCE_DIR}/bench_ccat.cpp"
    )
    target_compile_features(bench_ccat PRIVATE cxx_std_17)
    target_compile_options(bench_ccat PRIVATE ${MODE2_BENCH_COMPILE_OPTS})
    target_include_directories(bench_ccat PRIVATE
        "${MODE2_COMMON_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(bench_ccat PRIVATE ccat_comp_lib Threads::Threads)
else()
    message(WARNING "[mode2] CauchyCaterpillar repo not found at ${CCAT_DIR}; skipping bench_ccat")
endif()

# ============================================================================
# 3. swif-codec (irtf-nwcrg/swif-codec, RFC 8681 RLC reference)
#    Note: swif_api.c directly #includes "swif_rlc_api.c", which directly
#    #includes "swif_full_symbol_impl.c" (same file included by swif_full_symbol.c).
#    Compiling swif_api.c + swif_prng.c + swif_coding_coefficients.c + swif_symbol.c
#    compiles the entire codec with zero duplicate-symbol collisions.
# ============================================================================
set(SWIF_DIR "${COMPETITOR_DEPS_DIR}/swif-codec/src")
if(EXISTS "${SWIF_DIR}/swif_api.c")
    add_library(swif_comp_lib STATIC
        "${SWIF_DIR}/swif_api.c"
        "${SWIF_DIR}/swif_prng.c"
        "${SWIF_DIR}/swif_coding_coefficients.c"
        "${SWIF_DIR}/swif_symbol.c"
    )
    target_compile_options(swif_comp_lib PRIVATE -O3 -DNDEBUG -march=native -std=c99 -w)
    target_include_directories(swif_comp_lib PUBLIC "${SWIF_DIR}")
    target_link_libraries(swif_comp_lib PUBLIC m)

    add_executable(bench_swif
        "${CMAKE_CURRENT_SOURCE_DIR}/bench_swif.cpp"
    )
    target_compile_features(bench_swif PRIVATE cxx_std_17)
    target_compile_options(bench_swif PRIVATE ${MODE2_BENCH_COMPILE_OPTS})
    target_include_directories(bench_swif PRIVATE
        "${MODE2_COMMON_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(bench_swif PRIVATE swif_comp_lib Threads::Threads m)
else()
    message(WARNING "[mode2] swif-codec repo not found at ${SWIF_DIR}; skipping bench_swif")
endif()
