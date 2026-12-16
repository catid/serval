cmake_minimum_required(VERSION 3.22)

project(serval_udp_simulations
    VERSION 0.1.0
    DESCRIPTION "Realistic real-UDP application simulations for Serval vs competitors"
    LANGUAGES C CXX
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

get_property(_sim_is_multiconfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_sim_is_multiconfig)
    set(_sim_single_cfg "")
else()
    if(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
        set(_sim_single_cfg "${CMAKE_BUILD_TYPE}")
    else()
        set(_sim_single_cfg "Release")
    endif()
endif()

find_package(Threads REQUIRED)

# Keep all executables and private competitor shared libs side-by-side so $ORIGIN RPATH works cleanly.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

get_filename_component(_sim_default_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(SERVAL_REPO_ROOT "${_sim_default_repo_root}" CACHE PATH
    "Path to Serval (cheetah-rateless) repository root")

option(SIM_ENABLE_COMPETITORS "Build optional competitor adapters when deps are present" ON)
option(SIM_REQUIRE_COMPETITORS "Fail configure with FATAL_ERROR if any competitor is missing or fails probes" OFF)
option(SIM_WARNINGS_AS_ERRORS "Treat compiler warnings in simulations/ as errors" ON)

set(SIM_DEPS_DIR "${_sim_default_repo_root}/build-competitors/deps" CACHE PATH
    "Directory containing cloned third-party competitor repos (gitignored)")
set(SIM_TOOLS_DIR "${_sim_default_repo_root}/build-competitors/tools" CACHE PATH
    "Directory containing optional local toolchains (e.g., rust-1.93.0)")

if(SIM_REQUIRE_COMPETITORS AND NOT SIM_ENABLE_COMPETITORS)
    message(FATAL_ERROR "[serval-sims] SIM_REQUIRE_COMPETITORS=ON conflicts with SIM_ENABLE_COMPETITORS=OFF")
endif()

function(_sim_write_if_changed file_path content)
    set(_need_write TRUE)
    if(EXISTS "${file_path}" AND NOT IS_DIRECTORY "${file_path}")
        string(SHA256 _new_hash "${content}")
        file(SHA256 "${file_path}" _prev_hash)
        if(_prev_hash STREQUAL _new_hash)
            set(_need_write FALSE)
        endif()
    endif()
    if(_need_write)
        file(WRITE "${file_path}" "${content}")
    endif()
endfunction()

# Generate a CMake bracket argument literal [==[...]==] whose delimiter never collides with in_str (#1246 P2-5).
function(_sim_quote_cmake_bracket in_str out_var)
    set(_eq "=")
    while(TRUE)
        string(FIND "${in_str}" "]${_eq}" _pos)
        if(_pos EQUAL -1)
            break()
        endif()
        string(APPEND _eq "=")
    endwhile()
    if(in_str MATCHES "^\r?\n")
        set(${out_var} "[${_eq}[\n${in_str}]${_eq}]" PARENT_SCOPE)
    else()
        set(${out_var} "[${_eq}[${in_str}]${_eq}]" PARENT_SCOPE)
    endif()
endfunction()

# Child-process staging helper inside CMake's guaranteed-writable CMakeFiles/ directory so any
# filesystem/permission/path-collision staging I/O failure is captured cleanly as a competitor
# skip reason instead of aborting an optional configure (#1246 R6-1A-P1-7, P2-4).
set(_sim_stage_io_script "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/sim_stage_io.cmake")
string(CONCAT _sim_stage_io_code
    "get_filename_component(_dst_dir \"\${DST}\" DIRECTORY)\n"
    "if(EXISTS \"\${_dst_dir}\" AND NOT IS_DIRECTORY \"\${_dst_dir}\")\n"
    "    message(FATAL_ERROR \"staging directory path '\${_dst_dir}' exists and is not a directory\")\n"
    "endif()\n"
    "file(MAKE_DIRECTORY \"\${_dst_dir}\")\n"
    "if(IS_DIRECTORY \"\${DST}\")\n"
    "    message(FATAL_ERROR \"staging target '\${DST}' is a directory\")\n"
    "endif()\n"
    "set(_need_copy TRUE)\n"
    "if(EXISTS \"\${DST}\")\n"
    "    file(SHA256 \"\${SRC}\" _src_hash)\n"
    "    file(SHA256 \"\${DST}\" _dst_hash)\n"
    "    if(_src_hash STREQUAL _dst_hash)\n"
    "        set(_need_copy FALSE)\n"
    "    endif()\n"
    "endif()\n"
    "if(_need_copy)\n"
    "    file(COPY_FILE \"\${SRC}\" \"\${DST}\")\n"
    "endif()\n"
)
_sim_write_if_changed("${_sim_stage_io_script}" "${_sim_stage_io_code}")

function(_sim_safe_stage_copy src_path dst_path out_ok out_err)
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-DSRC=${src_path}"
            "-DDST=${dst_path}"
            -P "${_sim_stage_io_script}"
        OUTPUT_VARIABLE _io_out
        ERROR_VARIABLE _io_err
        RESULT_VARIABLE _io_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _io_rc EQUAL 0)
        set(_msg "${_io_err}")
        if(_msg STREQUAL "")
            set(_msg "${_io_out}")
        endif()
        string(REPLACE "\n" " | " _msg "${_msg}")
        set(${out_ok} FALSE PARENT_SCOPE)
        set(${out_err} "staging I/O failed for '${dst_path}' (${_msg})" PARENT_SCOPE)
    else()
        set(${out_ok} TRUE PARENT_SCOPE)
        set(${out_err} "" PARENT_SCOPE)
    endif()
endfunction()

function(_sim_safe_stage_write dst_path content out_ok out_err)
    set(_tmp_payload "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/sim_stage_payload.tmp")
    file(WRITE "${_tmp_payload}" "${content}")
    _sim_safe_stage_copy("${_tmp_payload}" "${dst_path}" _ok _err)
    set(${out_ok} "${_ok}" PARENT_SCOPE)
    set(${out_err} "${_err}" PARENT_SCOPE)
endfunction()

set(_sim_missing_competitors "")

# ============================================================================
# 1. Core Serval (cheetah_rateless) library from parent repo (zero repo pollution)
# ============================================================================
if(NOT TARGET cheetah_rateless)
    set(BUILD_TESTING OFF)
    set(CHEETAH_RATELESS_BUILD_TESTS OFF)
    set(CHEETAH_RATELESS_BUILD_BENCHMARKS OFF)
    set(CHEETAH_RATELESS_BUILD_EXAMPLES OFF)
    set(CHEETAH_RATELESS_INSTALL OFF)
    set(SERVAL_BUILD_COMPETITORS OFF)
    set(SERVAL_BUILD_C_API OFF)
    add_subdirectory("${SERVAL_REPO_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/serval_build" EXCLUDE_FROM_ALL)
endif()

set(SIM_CXX_FLAGS
    -Wall -Wextra
    $<$<CONFIG:Debug>:-O0> $<$<CONFIG:Debug>:-g>
    $<$<NOT:$<CONFIG:Debug>>:-O3>
)
if(SIM_WARNINGS_AS_ERRORS)
    list(APPEND SIM_CXX_FLAGS -Werror)
endif()

set(_sim_comp_opt_flags
    $<$<CONFIG:Debug>:-O0> $<$<CONFIG:Debug>:-g>
    $<$<NOT:$<CONFIG:Debug>>:-O3> $<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>
    -w
)
if(NOT CMAKE_CROSSCOMPILING)
    list(APPEND _sim_comp_opt_flags -march=native)
endif()

# ============================================================================
# 3. Optional Mode 2 Competitors: Siamese & CauchyCaterpillar
#    Built as private SHARED libraries with linker version scripts exporting
#    STRICTLY siamese_* / ccat_* (plus -Wl,-Bsymbolic) so their duplicate
#    gf256.cpp and PacketAllocator.cpp symbols never collide in one binary!
# ============================================================================
set(SIM_HAS_SIAMESE 0)
set(SIM_HAS_CCAT 0)

set(_sim_siamese_dir "${SIM_DEPS_DIR}/siamese")
if(SIM_ENABLE_COMPETITORS AND IS_DIRECTORY "${_sim_siamese_dir}")
    set(_sim_siam_ok TRUE)
    set(_sim_siam_reason "")
    foreach(_siam_req
        gf256.cpp gf256.h Logger.cpp Logger.h PacketAllocator.cpp PacketAllocator.h
        SiameseCommon.cpp SiameseCommon.h siamese.cpp siamese.h
        SiameseDecoder.cpp SiameseDecoder.h SiameseEncoder.cpp SiameseEncoder.h
        SiameseSerializers.h SiameseTools.cpp SiameseTools.h)
        if(_sim_siam_ok AND (NOT EXISTS "${_sim_siamese_dir}/${_siam_req}" OR IS_DIRECTORY "${_sim_siamese_dir}/${_siam_req}"))
            set(_sim_siam_ok FALSE)
            set(_sim_siam_reason "missing required file ${_siam_req} in ${_sim_siamese_dir}")
        endif()
    endforeach()

    # Build-tree staging keeps third-party Siamese sources strictly read-only while adding:
    #  1) 8-lane aligned origin init on BOTH source-first and recovery-first joins (#1173 R4-1B-P1-1),
    #  2) Exact SumColumnCount == 0 check in RemoveElements, EliminateOriginalData & RetireKeepColumns (#1171 R4-1B-P1-1),
    #  3) ResetSums(0)/RecoveredColumns.Clear() in !seenSum retirement branches (#1173 R4-1B-P1-2),
    #  4) Exact prospective-head admission + monotonic equal-end wide-before-narrow ordering (#1173 R4-1B-P1-3, #1224 R5-1B-P1-1),
    #  5) Non-wrapping relative element window state queries for 64-bit lifted coordinates (#1173 R4-1B-P1-5).
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${_sim_siamese_dir}/siamese.cpp"
        "${_sim_siamese_dir}/SiameseDecoder.cpp"
        "${_sim_siamese_dir}/SiameseDecoder.h"
    )
    set(_sim_siamese_stage_dir "${CMAKE_CURRENT_BINARY_DIR}/siamese_staged")
    set(_sim_siamese_staged_dec_cpp "${_sim_siamese_stage_dir}/SiameseDecoder.cpp")
    set(_sim_siamese_staged_cpp "${_sim_siamese_stage_dir}/siamese.cpp")

    if(_sim_siam_ok)
        # Stage 3a: SiameseDecoder.cpp fixes
        file(READ "${_sim_siamese_dir}/SiameseDecoder.cpp" _sim_siam_dec_text)
        string(REPLACE "\r\n" "\n" _sim_siam_dec_norm "${_sim_siam_dec_text}")

        string(CONCAT _sim_siam_dec_ooo_orig
            "    // Check if recovery packet was received out of order\n"
            "    bool outOfOrder = IsColumnDeltaNegative(metadata.ColumnStart + metadata.SumCount - LatestColumn);\n"
            "    if (!outOfOrder) {\n"
            "        // Update the latest received column\n"
            "        LatestColumn = (metadata.ColumnStart + metadata.SumCount) % kColumnPeriod;\n"
            "    }"
        )
        string(CONCAT _sim_siam_dec_ooo_new
            "    // Check if recovery packet was received out of order (rollover-safe & empty-window-safe)\n"
            "    const unsigned recEndColumn = AddColumns(metadata.ColumnStart, metadata.SumCount);\n"
            "    bool outOfOrder = (Window.Count > 0) && IsColumnDeltaNegative(SubtractColumns(recEndColumn, LatestColumn));\n"
            "    if (!outOfOrder) {\n"
            "        // Update the latest received column\n"
            "        LatestColumn = recEndColumn;\n"
            "    }"
        )
        string(REPLACE "${_sim_siam_dec_ooo_orig}" "${_sim_siam_dec_ooo_new}" _sim_siam_dec_p1 "${_sim_siam_dec_norm}")
        if(_sim_siam_dec_p1 STREQUAL _sim_siam_dec_norm)
            set(_sim_siam_ok FALSE)
            set(_sim_siam_reason "staging failed: rollover-safe outOfOrder hook in SiameseDecoder.cpp")
        endif()

        string(CONCAT _sim_siam_dec_first_orig
            "        Window.ColumnStart = metadata.ColumnStart;\n\n"
            "        if (!Window.GrowWindow(metadata.SumCount))\n"
            "        {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            Logger.Error(\"AddRecovery.GrowWindow: OOM\");\n"
            "            return Siamese_Disabled;\n"
            "        }\n\n"
            "        elementEnd = metadata.SumCount;\n"
            "        elementStart = elementEnd - metadata.LDPCCount;\n\n"
            "        // This should only happen at the start if we get recovery first before data\n"
            "        SIAMESE_DEBUG_ASSERT(Window.NextExpectedElement == 0);"
        )
        string(CONCAT _sim_siam_dec_first_new
            "        const unsigned physStart = metadata.ColumnStart & ~(kColumnLaneCount - 1u);\n"
            "        const unsigned pad = metadata.ColumnStart - physStart;\n"
            "        Window.ColumnStart = physStart;\n\n"
            "        if (!Window.GrowWindow(pad + metadata.SumCount))\n"
            "        {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            Logger.Error(\"AddRecovery.GrowWindow: OOM\");\n"
            "            return Siamese_Disabled;\n"
            "        }\n\n"
            "        if (pad > 0u) {\n"
            "            for (unsigned p = 0u; p < pad; ++p) {\n"
            "                DecoderSubwindow* sw = Window.Subwindows.GetRef(p / kSubwindowSize);\n"
            "                const unsigned bit = p % kSubwindowSize;\n"
            "                if (!sw->Got.Check(bit)) {\n"
            "                    sw->Got.Set(bit);\n"
            "                    sw->GotCount++;\n"
            "                }\n"
            "            }\n"
            "            Window.NextExpectedElement = pad;\n"
            "        }\n"
            "        elementEnd = pad + metadata.SumCount;\n"
            "        elementStart = elementEnd - metadata.LDPCCount;\n\n"
            "        // This should only happen at the start if we get recovery first before data\n"
            "        SIAMESE_DEBUG_ASSERT(Window.NextExpectedElement == pad);"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_first_orig}" "${_sim_siam_dec_first_new}" _sim_siam_dec_p2 "${_sim_siam_dec_p1}")
            if(_sim_siam_dec_p2 STREQUAL _sim_siam_dec_p1)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: 8-lane aligned recovery origin in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_sum_orig
            "        // If the sum start point is changing:\n"
            "        if (SumColumnStart != targetSumStartColumn ||\n"
            "            SumColumnCount > targetSumColumnCount)"
        )
        string(CONCAT _sim_siam_dec_sum_new
            "        // If sums are inactive or the sum start point is changing (#1171 R4-1B-P1-1):\n"
            "        if (SumColumnCount == 0 ||\n"
            "            SumColumnStart != targetSumStartColumn ||\n"
            "            SumColumnCount > targetSumColumnCount)"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_sum_orig}" "${_sim_siam_dec_sum_new}" _sim_siam_dec_p3 "${_sim_siam_dec_p2}")
            if(_sim_siam_dec_p3 STREQUAL _sim_siam_dec_p2)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: SumColumnCount==0 fix in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_rec_orig
            "            Reset the sum column count to zero, which will prevent us from rolling up any running sums.\n"
            "            Furthermore when a sum is encountered it will be reset during recovery.\n"
            "        */\n"
            "        SumColumnCount = 0;"
        )
        string(CONCAT _sim_siam_dec_rec_new
            "            Reset the sum column count to zero, which will prevent us from rolling up any running sums.\n"
            "            Furthermore when a sum is encountered it will be reset during recovery.\n"
            "        */\n"
            "        SumColumnCount = 0;\n"
            "        ResetSums(0);"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_rec_orig}" "${_sim_siam_dec_rec_new}" _sim_siam_dec_p4 "${_sim_siam_dec_p3}")
            if(_sim_siam_dec_p4 STREQUAL _sim_siam_dec_p3)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: ResetSums(0)/RecoveredColumns.Clear() fix in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_elim_orig
            "        if (metadata.ColumnStart != Window.SumColumnStart ||\n"
            "            metadata.SumCount < Window.SumColumnCount)"
        )
        string(CONCAT _sim_siam_dec_elim_new
            "        if (Window.SumColumnCount == 0 ||\n"
            "            metadata.ColumnStart != Window.SumColumnStart ||\n"
            "            metadata.SumCount < Window.SumColumnCount)"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_elim_orig}" "${_sim_siam_dec_elim_new}" _sim_siam_dec_p5 "${_sim_siam_dec_p4}")
            if(_sim_siam_dec_p5 STREQUAL _sim_siam_dec_p4)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: EliminateOriginalData SumColumnCount==0 fix in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_loop_orig
            "        // Keep track of how many lost packets this recovery packet is facing\n"
            "        recovery->LostCount = lostCount;\n\n"
            "        nextCheckStart = elementEnd;\n"
            "    }"
        )
        string(CONCAT _sim_siam_dec_loop_new
            "        // Keep track of how many lost packets this recovery packet is facing\n"
            "        recovery->LostCount = lostCount;\n\n"
            "        nextCheckStart = elementEnd;\n"
            "        CheckedRegion.LastRecovery   = recovery;\n"
            "        CheckedRegion.NextCheckStart = nextCheckStart;\n"
            "        CheckedRegion.RecoveryCount  = recoveryCount;\n"
            "        CheckedRegion.LostCount      = lostCount;\n"
            "        CheckedRegion.SolveFailed    = false;\n"
            "    }"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_loop_orig}" "${_sim_siam_dec_loop_new}" _sim_siam_dec_p6 "${_sim_siam_dec_p5}")
            if(_sim_siam_dec_p6 STREQUAL _sim_siam_dec_p5)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: Decode loop CheckedRegion update in SiameseDecoder.cpp")
            endif()
        endif()

        # Handle columns preceding metadata.ColumnStart in GenerateMatrix() for proactive sliding windows (#1173 R4-1B-P1-3).
        string(CONCAT _sim_siam_dec_mat_cauchy_orig
            "                const unsigned element = SubtractColumns(column, metadata.ColumnStart);\n\n"
            "                // If we hit the end of the recovery packet data:\n"
            "                if (element >= metadata.SumCount)"
        )
        string(CONCAT _sim_siam_dec_mat_cauchy_new
            "                const unsigned element = SubtractColumns(column, metadata.ColumnStart);\n\n"
            "                // If column precedes this recovery packet's start:\n"
            "                if (IsColumnDeltaNegative(element))\n"
            "                {\n"
            "                    rowData[j] = 0;\n"
            "                    continue;\n"
            "                }\n\n"
            "                // If we hit the end of the recovery packet data:\n"
            "                if (element >= metadata.SumCount)"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_mat_cauchy_orig}" "${_sim_siam_dec_mat_cauchy_new}" _sim_siam_dec_p7 "${_sim_siam_dec_p6}")
            if(_sim_siam_dec_p7 STREQUAL _sim_siam_dec_p6)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: Cauchy GenerateMatrix negative-delta fix in SiameseDecoder.cpp")
            endif()
        endif()

        string(CONCAT _sim_siam_dec_mat_siam_orig
            "            const unsigned element = SubtractColumns(column, metadata.ColumnStart);\n\n"
            "            // If we hit the end of the recovery packet data:\n"
            "            if (element >= metadata.SumCount)"
        )
        string(CONCAT _sim_siam_dec_mat_siam_new
            "            const unsigned element = SubtractColumns(column, metadata.ColumnStart);\n\n"
            "            // If column precedes this recovery packet's start:\n"
            "            if (IsColumnDeltaNegative(element))\n"
            "            {\n"
            "                rowData[j] = 0;\n"
            "                continue;\n"
            "            }\n\n"
            "            // If we hit the end of the recovery packet data:\n"
            "            if (element >= metadata.SumCount)"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_mat_siam_orig}" "${_sim_siam_dec_mat_siam_new}" _sim_siam_dec_p8 "${_sim_siam_dec_p7}")
            if(_sim_siam_dec_p8 STREQUAL _sim_siam_dec_p7)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: Siamese GenerateMatrix negative-delta fix in SiameseDecoder.cpp")
            endif()
        endif()

        # Fix inverted equal-ElementEnd tie-breaker so wider (smaller ColumnStart) rows precede narrower
        # ones and identical ranges preserve FIFO, matching upstream's own comment (#1224 R5-1B-P1-1).
        string(CONCAT _sim_siam_dec_tie_orig
            "            if (recoveryEnd > prevEnd) {\n"
            "                break;\n"
            "            }\n"
            "            if (IsColumnDeltaNegative(SubtractColumns(recoveryStart, prevStart))) {\n"
            "                break;\n"
            "            }"
        )
        string(CONCAT _sim_siam_dec_tie_new
            "            if (recoveryEnd > prevEnd) {\n"
            "                break;\n"
            "            }\n"
            "            if (!IsColumnDeltaNegative(SubtractColumns(recoveryStart, prevStart))) {\n"
            "                break;\n"
            "            }"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_tie_orig}" "${_sim_siam_dec_tie_new}" _sim_siam_dec_p9 "${_sim_siam_dec_p8}")
            if(_sim_siam_dec_p9 STREQUAL _sim_siam_dec_p8)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: RecoveryPacketList::Insert equal-end tie-breaker in SiameseDecoder.cpp")
            endif()
        endif()

        # Keep auto-retirement inside AddRecovery/BackSubstitution from retiring tentative startup
        # padding (<= W <= 15,872) before deferred pre-origin packets flush (#1246 R6-1B-P1-4).
        string(CONCAT _sim_siam_dec_remthresh_orig
            "    // Quick sanity check to make sure we keep some elements around\n"
            "    if (NextExpectedElement < kDecoderRemoveThreshold) {\n"
            "        return;\n"
            "    }"
        )
        string(CONCAT _sim_siam_dec_remthresh_new
            "    // Defer premature < 16,000-column auto-retirement to adapter RetireKeepColumns so startup\n"
            "    // tentative padding (<= W) and deferred pre-origin packets flush cleanly (#1246 R6-1B-P1-4).\n"
            "    if (NextExpectedElement < SIAMESE_MAX_PACKETS) {\n"
            "        return;\n"
            "    }"
        )
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_dec_remthresh_orig}" "${_sim_siam_dec_remthresh_new}" _sim_siam_dec_patched "${_sim_siam_dec_p9}")
            if(_sim_siam_dec_patched STREQUAL _sim_siam_dec_p9)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: RemoveElements startup threshold guard in SiameseDecoder.cpp")
            endif()
        endif()
    endif()

    if(_sim_siam_ok)
        # Stage 3b: siamese.cpp SimSiameseDecoder extension hooks
        file(READ "${_sim_siamese_dir}/siamese.cpp" _sim_siam_src_text)
        string(REPLACE "\r\n" "\n" _sim_siam_src_norm "${_sim_siam_src_text}")

        string(CONCAT _sim_siam_ext_class
            "namespace {\n"
            "class SimSiameseDecoder final : public siamese::Decoder {\n"
            "public:\n"
            "    SiameseResult InitOriginOriginal(const SiameseOriginalPacket& packet, unsigned initPhysStart) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (Window.Count == 0) {\n"
            "            const unsigned physStart = initPhysStart & ~(siamese::kColumnLaneCount - 1u);\n"
            "            const unsigned pad = siamese::SubtractColumns(packet.PacketNum, physStart);\n"
            "            if (siamese::IsColumnDeltaNegative(pad) || pad >= 2u * SIAMESE_MAX_PACKETS) {\n"
            "                return Siamese_InvalidInput;\n"
            "            }\n"
            "            Window.ColumnStart = physStart;\n"
            "            LatestColumn = physStart;\n"
            "            if (pad > 0u) {\n"
            "                if (!Window.GrowWindow(pad)) {\n"
            "                    Window.EmergencyDisabled = true;\n"
            "                    return Siamese_Disabled;\n"
            "                }\n"
            "                for (unsigned p = 0u; p < pad; ++p) {\n"
            "                    siamese::DecoderSubwindow* sw = Window.Subwindows.GetRef(p / siamese::kSubwindowSize);\n"
            "                    const unsigned bit = p % siamese::kSubwindowSize;\n"
            "                    if (!sw->Got.Check(bit)) {\n"
            "                        sw->Got.Set(bit);\n"
            "                        sw->GotCount++;\n"
            "                    }\n"
            "                }\n"
            "                Window.NextExpectedElement = pad;\n"
            "            }\n"
            "        }\n"
            "        return Window.AddOriginal(packet);\n"
            "    }\n"
            "    SiameseResult InitOriginRecovery(const SiameseRecoveryPacket& packet, unsigned initPhysStart) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (Window.Count > 0u) {\n"
            "            return AddRecovery(packet);\n"
            "        }\n"
            "        siamese::RecoveryMetadata metadata;\n"
            "        const int footerSize = siamese::DeserializeFooter_RecoveryMetadata(packet.Data, packet.DataBytes, metadata);\n"
            "        if (footerSize < 0 || static_cast<unsigned>(footerSize) >= packet.DataBytes ||\n"
            "            metadata.SumCount == 0u || metadata.SumCount > SIAMESE_MAX_PACKETS ||\n"
            "            metadata.LDPCCount == 0u || metadata.LDPCCount != metadata.SumCount ||\n"
            "            metadata.ColumnStart > SIAMESE_PACKET_NUM_MAX) {\n"
            "            return Siamese_InvalidInput;\n"
            "        }\n"
            "        const unsigned physStart = initPhysStart & ~(siamese::kColumnLaneCount - 1u);\n"
            "        const unsigned pad = siamese::SubtractColumns(metadata.ColumnStart, physStart);\n"
            "        if (siamese::IsColumnDeltaNegative(pad) || pad + metadata.SumCount > 2u * SIAMESE_MAX_PACKETS) {\n"
            "            return Siamese_InvalidInput;\n"
            "        }\n"
            "        if (pad == 0u) {\n"
            "            return AddRecovery(packet);\n"
            "        }\n"
            "        Window.ColumnStart = physStart;\n"
            "        LatestColumn = physStart;\n"
            "        if (!Window.GrowWindow(pad + metadata.SumCount)) {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            return Siamese_Disabled;\n"
            "        }\n"
            "        for (unsigned p = 0u; p < pad; ++p) {\n"
            "            siamese::DecoderSubwindow* sw = Window.Subwindows.GetRef(p / siamese::kSubwindowSize);\n"
            "            const unsigned bit = p % siamese::kSubwindowSize;\n"
            "            if (!sw->Got.Check(bit)) {\n"
            "                sw->Got.Set(bit);\n"
            "                sw->GotCount++;\n"
            "            }\n"
            "        }\n"
            "        Window.NextExpectedElement = pad;\n"
            "        if (metadata.SumCount == 1u) {\n"
            "            return AddRecovery(packet);\n"
            "        }\n"
            "        const unsigned recEndColumn = siamese::AddColumns(metadata.ColumnStart, metadata.SumCount);\n"
            "        LatestColumn = recEndColumn;\n"
            "        Stats.Counts[SiameseDecoderStats_RecoveryCount]++;\n"
            "        Stats.Counts[SiameseDecoderStats_RecoveryBytes] += packet.DataBytes;\n"
            "        siamese::RecoveryPacket* recovery =\n"
            "            reinterpret_cast<siamese::RecoveryPacket*>(TheAllocator.Construct<siamese::RecoveryPacket>());\n"
            "        if (!recovery) {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            return Siamese_Disabled;\n"
            "        }\n"
            "        const unsigned recoveryBytes = packet.DataBytes - static_cast<unsigned>(footerSize);\n"
            "        if (!recovery->Buffer.Initialize(&TheAllocator, recoveryBytes)) {\n"
            "            TheAllocator.Destruct(recovery);\n"
            "            Window.EmergencyDisabled = true;\n"
            "            return Siamese_Disabled;\n"
            "        }\n"
            "        memcpy(recovery->Buffer.Data, packet.Data, recoveryBytes);\n"
            "        recovery->Metadata = metadata;\n"
            "        recovery->ElementStart = pad;\n"
            "        recovery->ElementEnd = pad + metadata.SumCount;\n"
            "        RecoveryPackets.Insert(recovery, false);\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult UnpadOriginRange(unsigned newElemOrigin, unsigned oldElemOrigin, unsigned isSource, unsigned recElemStart, unsigned recElemEnd, unsigned* didUnpadOut) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (!didUnpadOut) { return Siamese_InvalidInput; }\n"
            "        *didUnpadOut = 0u;\n"
            "        if (Window.Count == 0u || newElemOrigin >= oldElemOrigin || oldElemOrigin > Window.Count) {\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        // Non-singleton repairs may only unpad origin when LDPC start equals sum start (#1244/#1246 R6-1B-P1-1).\n"
            "        if (isSource == 0u && (recElemStart != newElemOrigin || recElemEnd <= newElemOrigin)) {\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        if (RecoveryPackets.Head != nullptr) {\n"
            "            const unsigned headStart = RecoveryPackets.Head->ElementStart;\n"
            "            const unsigned headEnd = RecoveryPackets.Head->ElementEnd;\n"
            "            bool safeWithHead = false;\n"
            "            if (isSource != 0u) {\n"
            "                safeWithHead = (newElemOrigin + 1u == oldElemOrigin);\n"
            "            } else {\n"
            "                const unsigned newCol = Window.ElementToColumn(newElemOrigin);\n"
            "                const bool sortsBeforeHead =\n"
            "                    (recElemEnd < headEnd) ||\n"
            "                    (recElemEnd == headEnd &&\n"
            "                     siamese::IsColumnDeltaNegative(siamese::SubtractColumns(newCol, RecoveryPackets.Head->Metadata.ColumnStart)));\n"
            "                safeWithHead = sortsBeforeHead && (recElemEnd >= headStart);\n"
            "            }\n"
            "            if (!safeWithHead) {\n"
            "                return Siamese_Success;\n"
            "            }\n"
            "        }\n"
            "        for (unsigned p = newElemOrigin; p < oldElemOrigin; ++p) {\n"
            "            siamese::DecoderSubwindow* sw = Window.Subwindows.GetRef(p / siamese::kSubwindowSize);\n"
            "            const unsigned bit = p % siamese::kSubwindowSize;\n"
            "            if (sw->Originals[bit].Buffer.Bytes == 0u && sw->Got.Check(bit)) {\n"
            "                sw->Got.Clear(bit);\n"
            "                if (sw->GotCount > 0u) {\n"
            "                    sw->GotCount--;\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "        const unsigned newNext = Window.FindNextLostElement(newElemOrigin);\n"
            "        if (newNext < Window.NextExpectedElement) {\n"
            "            Window.NextExpectedElement = newNext;\n"
            "        }\n"
            "        CheckedRegion.Reset();\n"
            "        RecoveryMatrix.Reset();\n"
            "        Window.SumColumnCount = 0u;\n"
            "        Window.ResetSums(0u);\n"
            "        *didUnpadOut = 1u;\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult ExpireBeforeElement(unsigned minElem) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (minElem > 2u * SIAMESE_MAX_PACKETS) { return Siamese_InvalidInput; }\n"
            "        if (Window.Count == 0u || minElem <= Window.NextExpectedElement) {\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        if (minElem > Window.Count) {\n"
            "            if (!Window.GrowWindow(minElem)) {\n"
            "                Window.EmergencyDisabled = true;\n"
            "                return Siamese_Disabled;\n"
            "            }\n"
            "        }\n"
            "        for (unsigned e = Window.NextExpectedElement; e < minElem; ++e) {\n"
            "            siamese::DecoderSubwindow* sw = Window.Subwindows.GetRef(e / siamese::kSubwindowSize);\n"
            "            const unsigned bit = e % siamese::kSubwindowSize;\n"
            "            if (!sw->Got.Check(bit)) {\n"
            "                sw->Got.Set(bit);\n"
            "                sw->GotCount++;\n"
            "            }\n"
            "        }\n"
            "        Window.IterateNextExpectedElement(minElem);\n"
            "        unsigned coveredEnd = Window.NextExpectedElement;\n"
            "        siamese::RecoveryPacket* rp = RecoveryPackets.Head;\n"
            "        while (rp != nullptr) {\n"
            "            siamese::RecoveryPacket* next = rp->Next;\n"
            "            const unsigned sumStartElem = Window.ColumnToElement(rp->Metadata.ColumnStart);\n"
            "            const bool touchesExpired =\n"
            "                (rp->ElementStart < minElem) ||\n"
            "                siamese::IsColumnDeltaNegative(sumStartElem) ||\n"
            "                (sumStartElem < minElem);\n"
            "            const bool obsolete = (rp->ElementEnd <= Window.NextExpectedElement);\n"
            "            const bool gapped = (rp->ElementStart > coveredEnd);\n"
            "            if (obsolete || touchesExpired || gapped) {\n"
            "                if (rp->Prev != nullptr) {\n"
            "                    rp->Prev->Next = rp->Next;\n"
            "                } else {\n"
            "                    RecoveryPackets.Head = rp->Next;\n"
            "                }\n"
            "                if (rp->Next != nullptr) {\n"
            "                    rp->Next->Prev = rp->Prev;\n"
            "                } else {\n"
            "                    RecoveryPackets.Tail = rp->Prev;\n"
            "                }\n"
            "                if (RecoveryPackets.RecoveryPacketCount > 0u) {\n"
            "                    RecoveryPackets.RecoveryPacketCount--;\n"
            "                }\n"
            "                rp->Buffer.Free(&TheAllocator);\n"
            "                TheAllocator.Destruct(rp);\n"
            "            } else {\n"
            "                if (rp->ElementEnd > coveredEnd) {\n"
            "                    coveredEnd = rp->ElementEnd;\n"
            "                }\n"
            "            }\n"
            "            rp = next;\n"
            "        }\n"
            "        CheckedRegion.Reset();\n"
            "        RecoveryMatrix.Reset();\n"
            "        Window.SumColumnCount = 0u;\n"
            "        Window.ResetSums(0u);\n"
            "        const unsigned lastStart = Window.ColumnToElement(RecoveryPackets.LastRecoveryMetadata.ColumnStart);\n"
            "        const unsigned lastEnd = Window.ColumnToElement(\n"
            "            siamese::AddColumns(RecoveryPackets.LastRecoveryMetadata.ColumnStart,\n"
            "                                RecoveryPackets.LastRecoveryMetadata.SumCount));\n"
            "        if (siamese::IsColumnDeltaNegative(lastStart) || lastStart < minElem ||\n"
            "            siamese::IsColumnDeltaNegative(lastEnd) || lastEnd < RecoveryPackets.LastRecoveryMetadata.LDPCCount) {\n"
            "            RecoveryPackets.LastRecoveryMetadata.ColumnStart = Window.ElementToColumn(Window.NextExpectedElement);\n"
            "            RecoveryPackets.LastRecoveryMetadata.SumCount = 1u;\n"
            "            RecoveryPackets.LastRecoveryMetadata.LDPCCount = 1u;\n"
            "            RecoveryPackets.LastRecoveryMetadata.Row = 0u;\n"
            "            RecoveryPackets.LastRecoveryBytes = 0u;\n"
            "        }\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult QueryWindowState(unsigned* colStartOut, unsigned* nextExpElemOut, unsigned* countOut, unsigned* hasPendingRecOut, unsigned* tailElemEndOut) const {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (colStartOut) { *colStartOut = Window.ColumnStart; }\n"
            "        if (nextExpElemOut) { *nextExpElemOut = Window.NextExpectedElement; }\n"
            "        if (countOut) { *countOut = Window.Count; }\n"
            "        if (hasPendingRecOut) { *hasPendingRecOut = (RecoveryPackets.Head != nullptr) ? 1u : 0u; }\n"
            "        if (tailElemEndOut) { *tailElemEndOut = (RecoveryPackets.Tail != nullptr) ? RecoveryPackets.Tail->ElementEnd : 0u; }\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult CanAdmitRecovery(unsigned elemStart, unsigned elemEnd, unsigned colStart, unsigned* canAdmitOut) const {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (!canAdmitOut) { return Siamese_InvalidInput; }\n"
            "        // Safe immediately if no missing column precedes elemStart.\n"
            "        if (elemStart <= Window.NextExpectedElement) {\n"
            "            *canAdmitOut = 1u;\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        // Exact staged RecoveryPacketList::Insert predecessor walk (wide-before-narrow on equal end, #1224 R5-1B-P1-1).\n"
            "        const siamese::RecoveryPacket* prev = RecoveryPackets.Tail;\n"
            "        for (; prev != nullptr; prev = prev->Prev) {\n"
            "            if (elemEnd > prev->ElementEnd) {\n"
            "                break;\n"
            "            }\n"
            "            if (elemEnd == prev->ElementEnd &&\n"
            "                !siamese::IsColumnDeltaNegative(siamese::SubtractColumns(colStart, prev->Metadata.ColumnStart))) {\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "        *canAdmitOut = (prev != nullptr && prev->ElementEnd >= elemStart) ? 1u : 0u;\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "    SiameseResult RetireKeepColumns(unsigned keepColumns) {\n"
            "        if (Window.EmergencyDisabled) { return Siamese_Disabled; }\n"
            "        if (Window.Count == 0 || Window.NextExpectedElement <= keepColumns) { return Siamese_Success; }\n"
            "        unsigned firstKeptElement = Window.NextExpectedElement - keepColumns;\n"
            "        unsigned targetSumStartColumn = 0;\n"
            "        unsigned targetSumColumnCount = 0;\n"
            "        unsigned initialRecoveryBytes = 0;\n"
            "        bool seenSum = false;\n"
            "        const siamese::RecoveryPacket* recovery = RecoveryPackets.Head;\n"
            "        if (recovery != nullptr) {\n"
            "            if (firstKeptElement > recovery->ElementStart) { firstKeptElement = recovery->ElementStart; }\n"
            "            initialRecoveryBytes = recovery->Buffer.Bytes;\n"
            "            for (;;) {\n"
            "                const unsigned sumCount = recovery->Metadata.SumCount;\n"
            "                const unsigned columnStart = recovery->Metadata.ColumnStart;\n"
            "#ifdef SIAMESE_ENABLE_CAUCHY\n"
            "                if (sumCount > SIAMESE_CAUCHY_THRESHOLD)\n"
            "#endif\n"
            "                {\n"
            "                    if (!seenSum) {\n"
            "                        targetSumStartColumn = columnStart;\n"
            "                        targetSumColumnCount = sumCount;\n"
            "                        seenSum = true;\n"
            "                    } else if (columnStart != targetSumStartColumn || sumCount < targetSumColumnCount) {\n"
            "                        const unsigned firstSumElement = Window.ColumnToElement(columnStart);\n"
            "                        if (Window.InvalidElement(firstSumElement)) { return Siamese_Success; }\n"
            "                        if (firstKeptElement > firstSumElement) { firstKeptElement = firstSumElement; }\n"
            "                    }\n"
            "                }\n"
            "                recovery = recovery->Next;\n"
            "                if (!recovery) { break; }\n"
            "                if (firstKeptElement > recovery->ElementStart) { firstKeptElement = recovery->ElementStart; }\n"
            "                if (initialRecoveryBytes < recovery->Buffer.Bytes) { initialRecoveryBytes = recovery->Buffer.Bytes; }\n"
            "            }\n"
            "        }\n"
            "        if (firstKeptElement < siamese::kDecoderRemoveThreshold) { return Siamese_Success; }\n"
            "        unsigned firstKeptSubwindow = firstKeptElement / siamese::kSubwindowSize;\n"
            "        if (Window.Subwindows.GetSize() >= 2u && firstKeptSubwindow >= Window.Subwindows.GetSize()) {\n"
            "            firstKeptSubwindow = Window.Subwindows.GetSize() - 1u;\n"
            "        }\n"
            "        const unsigned removedElementCount = firstKeptSubwindow * siamese::kSubwindowSize;\n"
            "        if (firstKeptSubwindow < 1u || Window.Subwindows.GetSize() <= firstKeptSubwindow ||\n"
            "            removedElementCount > Window.NextExpectedElement || removedElementCount > Window.Count) {\n"
            "            return Siamese_Success;\n"
            "        }\n"
            "        if (seenSum) {\n"
            "            unsigned sumElementStart = Window.ColumnToElement(targetSumStartColumn);\n"
            "            if (Window.SumColumnCount == 0 || Window.SumColumnStart != targetSumStartColumn || Window.SumColumnCount > targetSumColumnCount) {\n"
            "                if (Window.InvalidElement(sumElementStart)) { return Siamese_Success; }\n"
            "                Window.ResetSums(sumElementStart);\n"
            "                Window.SumColumnStart = targetSumStartColumn;\n"
            "                Window.SumColumnCount = targetSumColumnCount;\n"
            "            } else {\n"
            "                if (Window.InvalidElement(sumElementStart)) { sumElementStart = 0; }\n"
            "                if (!Window.StartSums(sumElementStart, initialRecoveryBytes)) {\n"
            "                    Window.EmergencyDisabled = true;\n"
            "                    return Siamese_Disabled;\n"
            "                }\n"
            "            }\n"
            "            for (unsigned laneIndex = 0; laneIndex < siamese::kColumnLaneCount; ++laneIndex) {\n"
            "                for (unsigned sumIndex = 0; sumIndex < siamese::kColumnSumCount; ++sumIndex) {\n"
            "                    Window.GetSum(laneIndex, sumIndex, removedElementCount);\n"
            "                    if (Window.Lanes[laneIndex].Sums[sumIndex].ElementStart >= removedElementCount) {\n"
            "                        Window.Lanes[laneIndex].Sums[sumIndex].ElementStart -= removedElementCount;\n"
            "                    } else {\n"
            "                        Window.Lanes[laneIndex].Sums[sumIndex].ElementStart = laneIndex;\n"
            "                    }\n"
            "                    if (Window.Lanes[laneIndex].Sums[sumIndex].ElementEnd >= removedElementCount) {\n"
            "                        Window.Lanes[laneIndex].Sums[sumIndex].ElementEnd -= removedElementCount;\n"
            "                    } else {\n"
            "                        Window.Lanes[laneIndex].Sums[sumIndex].ElementEnd = 0;\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "        } else {\n"
            "            Window.SumColumnCount = 0;\n"
            "            Window.ResetSums(0);\n"
            "        }\n"
            "        for (unsigned i = 0; i < firstKeptSubwindow; ++i) {\n"
            "            Window.Subwindows.GetRef(i)->Reset();\n"
            "        }\n"
            "        if (!Window.SubwindowsShift.SetSize_NoCopy(firstKeptSubwindow)) {\n"
            "            Window.EmergencyDisabled = true;\n"
            "            return Siamese_Disabled;\n"
            "        }\n"
            "        memcpy(Window.SubwindowsShift.GetPtr(0), Window.Subwindows.GetPtr(0),\n"
            "               firstKeptSubwindow * sizeof(siamese::DecoderSubwindow*));\n"
            "        const unsigned subwindowsShifted = Window.Subwindows.GetSize() - firstKeptSubwindow;\n"
            "        memmove(Window.Subwindows.GetPtr(0), Window.Subwindows.GetPtr(firstKeptSubwindow),\n"
            "                subwindowsShifted * sizeof(siamese::DecoderSubwindow*));\n"
            "        memcpy(Window.Subwindows.GetPtr(subwindowsShifted), Window.SubwindowsShift.GetPtr(0),\n"
            "               firstKeptSubwindow * sizeof(siamese::DecoderSubwindow*));\n"
            "        Window.Count -= removedElementCount;\n"
            "        Window.ColumnStart = Window.ElementToColumn(removedElementCount);\n"
            "        Window.NextExpectedElement -= removedElementCount;\n"
            "        RecoveryPackets.DecrementElementCounters(removedElementCount);\n"
            "        CheckedRegion.DecrementElementCounters(removedElementCount);\n"
            "        RecoveryMatrix.DecrementElementCounters(removedElementCount);\n"
            "        if (RecoveryPackets.Head == nullptr) {\n"
            "            const unsigned lastEnd = Window.ColumnToElement(\n"
            "                siamese::AddColumns(RecoveryPackets.LastRecoveryMetadata.ColumnStart,\n"
            "                                    RecoveryPackets.LastRecoveryMetadata.SumCount));\n"
            "            if (siamese::IsColumnDeltaNegative(lastEnd) || lastEnd < RecoveryPackets.LastRecoveryMetadata.LDPCCount) {\n"
            "                RecoveryPackets.LastRecoveryMetadata.ColumnStart = Window.ColumnStart;\n"
            "                RecoveryPackets.LastRecoveryMetadata.SumCount = 1u;\n"
            "                RecoveryPackets.LastRecoveryMetadata.LDPCCount = 1u;\n"
            "                RecoveryPackets.LastRecoveryMetadata.Row = 0u;\n"
            "                RecoveryPackets.LastRecoveryBytes = 0u;\n"
            "            }\n"
            "        }\n"
            "        return Siamese_Success;\n"
            "    }\n"
            "};\n"
            "} // namespace\n\n"
            "SIAMESE_EXPORT SiameseDecoder siamese_decoder_create()\n"
            "{\n"
            "    SIAMESE_DEBUG_ASSERT(m_Initialized); // Must call siamese_init() first\n"
            "    if (!m_Initialized)\n"
            "        return nullptr;\n\n"
            "    SimSiameseDecoder* decoder = new(std::nothrow) SimSiameseDecoder;\n\n"
            "    return reinterpret_cast<SiameseDecoder>(static_cast<siamese::Decoder*>(decoder));\n"
            "}"
        )

        string(CONCAT _sim_siam_create_orig
            "SIAMESE_EXPORT SiameseDecoder siamese_decoder_create()\n"
            "{\n"
            "    SIAMESE_DEBUG_ASSERT(m_Initialized); // Must call siamese_init() first\n"
            "    if (!m_Initialized)\n"
            "        return nullptr;\n\n"
            "    siamese::Decoder* decoder = new(std::nothrow) siamese::Decoder;\n\n"
            "    return reinterpret_cast<SiameseDecoder>(decoder);\n"
            "}"
        )

        string(CONCAT _sim_siam_free_orig
            "SIAMESE_EXPORT void siamese_decoder_free(\n"
            "    SiameseDecoder decoder_t)\n"
            "{\n"
            "    siamese::Decoder* decoder = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (decoder == nullptr)\n"
            "        return;\n\n"
            "    delete decoder;\n"
            "}"
        )
        string(CONCAT _sim_siam_free_new
            "SIAMESE_EXPORT void siamese_decoder_free(\n"
            "    SiameseDecoder decoder_t)\n"
            "{\n"
            "    siamese::Decoder* decoder = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (decoder == nullptr)\n"
            "        return;\n\n"
            "    delete static_cast<SimSiameseDecoder*>(decoder);\n"
            "}"
        )

        string(CONCAT _sim_siam_exports_new
            "SIAMESE_EXPORT SiameseResult siamese_decoder_init_origin_original(\n"
            "    SiameseDecoder decoder_t,\n"
            "    const SiameseOriginalPacket* packet,\n"
            "    unsigned initPhysStart)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || !packet || !packet->Data || packet->DataBytes <= 0 ||\n"
            "        packet->DataBytes > SIAMESE_MAX_PACKET_BYTES ||\n"
            "        packet->PacketNum > SIAMESE_PACKET_NUM_MAX ||\n"
            "        initPhysStart > SIAMESE_PACKET_NUM_MAX) {\n"
            "        return Siamese_InvalidInput;\n"
            "    }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->InitOriginOriginal(*packet, initPhysStart);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_init_origin_recovery(\n"
            "    SiameseDecoder decoder_t,\n"
            "    const SiameseRecoveryPacket* packet,\n"
            "    unsigned initPhysStart)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || !packet || !packet->Data || packet->DataBytes <= 0 ||\n"
            "        packet->DataBytes > SIAMESE_MAX_PACKET_BYTES ||\n"
            "        initPhysStart > SIAMESE_PACKET_NUM_MAX) {\n"
            "        return Siamese_InvalidInput;\n"
            "    }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->InitOriginRecovery(*packet, initPhysStart);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_unpad_origin(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned newElemOrigin,\n"
            "    unsigned oldElemOrigin,\n"
            "    unsigned isSource,\n"
            "    unsigned recElemStart,\n"
            "    unsigned recElemEnd,\n"
            "    unsigned* didUnpadOut)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || !didUnpadOut) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->UnpadOriginRange(\n"
            "        newElemOrigin, oldElemOrigin, isSource, recElemStart, recElemEnd, didUnpadOut);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_expire_before(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned minElem)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || minElem > 2u * SIAMESE_MAX_PACKETS) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->ExpireBeforeElement(minElem);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_window_state(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned* columnStartOut,\n"
            "    unsigned* nextExpectedElemOut,\n"
            "    unsigned* countOut,\n"
            "    unsigned* hasPendingRecOut,\n"
            "    unsigned* tailElemEndOut)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->QueryWindowState(\n"
            "        columnStartOut, nextExpectedElemOut, countOut, hasPendingRecOut, tailElemEndOut);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_can_admit_recovery(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned elemStart,\n"
            "    unsigned elemEnd,\n"
            "    unsigned colStart,\n"
            "    unsigned* canAdmitOut)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base || !canAdmitOut) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->CanAdmitRecovery(\n"
            "        elemStart, elemEnd, colStart, canAdmitOut);\n"
            "}\n\n"
            "SIAMESE_EXPORT SiameseResult siamese_decoder_retire_keep(\n"
            "    SiameseDecoder decoder_t,\n"
            "    unsigned keepColumns)\n"
            "{\n"
            "    siamese::Decoder* base = reinterpret_cast<siamese::Decoder*>(decoder_t);\n"
            "    if (!base) { return Siamese_InvalidInput; }\n"
            "    return static_cast<SimSiameseDecoder*>(base)->RetireKeepColumns(keepColumns);\n"
            "}\n\n"
            "} // extern \"C\""
        )

        string(REPLACE "#include \"SiameseDecoder.h\""
            "#include \"SiameseDecoder.h\"\n#include \"SiameseSerializers.h\""
            _sim_siam_p0 "${_sim_siam_src_norm}")
        if(_sim_siam_p0 STREQUAL _sim_siam_src_norm)
            set(_sim_siam_ok FALSE)
            set(_sim_siam_reason "staging failed: SiameseSerializers include hook in siamese.cpp")
        endif()
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_create_orig}" "${_sim_siam_ext_class}" _sim_siam_p1 "${_sim_siam_p0}")
            if(_sim_siam_p1 STREQUAL _sim_siam_p0)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: SimSiameseDecoder create hook in siamese.cpp")
            endif()
        endif()
        if(_sim_siam_ok)
            string(REPLACE "${_sim_siam_free_orig}" "${_sim_siam_free_new}" _sim_siam_p2 "${_sim_siam_p1}")
            if(_sim_siam_p2 STREQUAL _sim_siam_p1)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: SimSiameseDecoder free hook in siamese.cpp")
            endif()
        endif()
        if(_sim_siam_ok)
            string(REPLACE "} // extern \"C\"" "${_sim_siam_exports_new}" _sim_siam_patched "${_sim_siam_p2}")
            if(_sim_siam_patched STREQUAL _sim_siam_p2)
                set(_sim_siam_ok FALSE)
                set(_sim_siam_reason "staging failed: SimSiameseDecoder exports in siamese.cpp")
            endif()
        endif()
    endif()

    if(_sim_siam_ok)
        set(_sim_siamese_map "${CMAKE_CURRENT_BINARY_DIR}/sim_siamese.map")
        string(CONCAT _sim_siamese_map_content
            "{\n"
            "    global:\n"
            "        siamese_*;\n"
            "    local:\n"
            "        *;\n"
            "};\n"
        )
        _sim_safe_stage_write("${_sim_siamese_map}" "${_sim_siamese_map_content}" _sim_siam_ok _sim_siam_reason)
        if(_sim_siam_ok)
            _sim_safe_stage_write("${_sim_siamese_staged_dec_cpp}" "${_sim_siam_dec_patched}" _sim_siam_ok _sim_siam_reason)
        endif()
        if(_sim_siam_ok)
            _sim_safe_stage_write("${_sim_siamese_staged_cpp}" "${_sim_siam_patched}" _sim_siam_ok _sim_siam_reason)
        endif()
    endif()

    if(_sim_siam_ok)

        add_library(sim_siamese SHARED
            "${_sim_siamese_dir}/gf256.cpp"
            "${_sim_siamese_dir}/Logger.cpp"
            "${_sim_siamese_dir}/PacketAllocator.cpp"
            "${_sim_siamese_dir}/SiameseCommon.cpp"
            "${_sim_siamese_staged_cpp}"
            "${_sim_siamese_staged_dec_cpp}"
            "${_sim_siamese_dir}/SiameseEncoder.cpp"
            "${_sim_siamese_dir}/SiameseTools.cpp"
        )
        target_compile_features(sim_siamese PRIVATE cxx_std_14)
        target_compile_options(sim_siamese PRIVATE ${_sim_comp_opt_flags})
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            # Upstream 2017 siamese/gf256.cpp:1482 performs an intentional unaligned uint32_t tail XOR;
            # private to sim_siamese so Serval and all adapters keep full UBSan alignment checks across all configs.
            target_compile_options(sim_siamese PRIVATE -fno-sanitize=alignment)
        endif()
        # Keep C API symbols visible to linker version script even under -DCMAKE_CXX_VISIBILITY_PRESET=hidden.
        set_target_properties(sim_siamese PROPERTIES
            C_VISIBILITY_PRESET default
            CXX_VISIBILITY_PRESET default
            VISIBILITY_INLINES_HIDDEN OFF
            LINK_DEPENDS "${_sim_siamese_map}"
        )
        target_include_directories(sim_siamese PUBLIC "${_sim_siamese_dir}")
        target_link_options(sim_siamese PRIVATE
            "-Wl,--version-script=${_sim_siamese_map}"
            "-Wl,-Bsymbolic"
        )
        target_link_libraries(sim_siamese PRIVATE Threads::Threads)
        set(SIM_HAS_SIAMESE 1)
        message(STATUS "[serval-sims] Mode 2 competitor enabled: siamese (isolated shared lib) from ${_sim_siamese_dir}")
    else()
        list(APPEND _sim_missing_competitors "siamese: ${_sim_siam_reason}")
        message(STATUS "[serval-sims] Mode 2 competitor skipped: siamese (${_sim_siam_reason})")
    endif()
elseif(NOT SIM_ENABLE_COMPETITORS)
    message(STATUS "[serval-sims] Mode 2 competitor skipped: siamese (disabled via SIM_ENABLE_COMPETITORS=OFF)")
else()
    set(_sim_siam_reason "not found at ${_sim_siamese_dir}")
    list(APPEND _sim_missing_competitors "siamese: ${_sim_siam_reason}")
    message(STATUS "[serval-sims] Mode 2 competitor skipped: siamese (${_sim_siam_reason})")
endif()

set(_sim_ccat_dir "${SIM_DEPS_DIR}/CauchyCaterpillar")
set(_sim_ccat_shim_src "${CMAKE_CURRENT_SOURCE_DIR}/adapters/sim_ccat_shim.cpp")
if(SIM_ENABLE_COMPETITORS AND IS_DIRECTORY "${_sim_ccat_dir}")
    set(_sim_ccat_ok TRUE)
    set(_sim_ccat_reason "")
    foreach(_ccat_req
        ccat.cpp ccat.h CCatCodec.cpp CCatCodec.h Counter.h
        gf256.cpp gf256.h PacketAllocator.cpp PacketAllocator.h)
        if(_sim_ccat_ok AND (NOT EXISTS "${_sim_ccat_dir}/${_ccat_req}" OR IS_DIRECTORY "${_sim_ccat_dir}/${_ccat_req}"))
            set(_sim_ccat_ok FALSE)
            set(_sim_ccat_reason "missing required file ${_ccat_req} in ${_sim_ccat_dir}")
        endif()
    endforeach()
    if(_sim_ccat_ok AND (NOT EXISTS "${_sim_ccat_shim_src}" OR IS_DIRECTORY "${_sim_ccat_shim_src}"))
        set(_sim_ccat_ok FALSE)
        set(_sim_ccat_reason "missing required shim ${_sim_ccat_shim_src}")
    endif()

    # Build-tree staging preserves third-party source read-only while hardening CCatCodec.cpp's
    # single-loss prefix check (originalBytes > recoveryBytes -> recoveryBytes < 2 || originalBytes > recoveryBytes - 2).
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_sim_ccat_dir}/CCatCodec.cpp")
    if(_sim_ccat_ok)
        file(READ "${_sim_ccat_dir}/CCatCodec.cpp" _sim_ccat_src_text)
        string(REPLACE "\r\n" "\n" _sim_ccat_src_norm "${_sim_ccat_src_text}")
        string(REPLACE
            "const unsigned originalBytes = (unsigned)ReadU16_LE(data) + 1;\n    if (originalBytes > recoveryBytes)"
            "if (recoveryBytes < 2) { return CCat_InvalidInput; }\n    const unsigned originalBytes = (unsigned)ReadU16_LE(data) + 1;\n    if (originalBytes > recoveryBytes - 2)"
            _sim_ccat_src_patched
            "${_sim_ccat_src_norm}"
        )
        if(_sim_ccat_src_patched STREQUAL _sim_ccat_src_norm)
            set(_sim_ccat_ok FALSE)
            set(_sim_ccat_reason "staging failed: single-loss bounds check hook in CCatCodec.cpp")
        endif()
    endif()

    if(_sim_ccat_ok)
        set(_sim_ccat_map "${CMAKE_CURRENT_BINARY_DIR}/sim_ccat.map")
        string(CONCAT _sim_ccat_map_content
            "{\n"
            "    global:\n"
            "        ccat_*;\n"
            "    local:\n"
            "        *;\n"
            "};\n"
        )
        set(_sim_ccat_staged_cpp "${CMAKE_CURRENT_BINARY_DIR}/ccat_staged/CCatCodec.cpp")
        _sim_safe_stage_write("${_sim_ccat_map}" "${_sim_ccat_map_content}" _sim_ccat_ok _sim_ccat_reason)
        if(_sim_ccat_ok)
            _sim_safe_stage_write("${_sim_ccat_staged_cpp}" "${_sim_ccat_src_patched}" _sim_ccat_ok _sim_ccat_reason)
        endif()
    endif()

    if(_sim_ccat_ok)
        add_library(sim_ccat SHARED
            "${_sim_ccat_dir}/ccat.cpp"
            "${_sim_ccat_staged_cpp}"
            "${_sim_ccat_dir}/gf256.cpp"
            "${_sim_ccat_dir}/PacketAllocator.cpp"
            "${_sim_ccat_shim_src}"
        )
        target_compile_features(sim_ccat PRIVATE cxx_std_14)
        target_compile_options(sim_ccat PRIVATE ${_sim_comp_opt_flags})
        # Keep C API symbols visible to linker version script even under -DCMAKE_CXX_VISIBILITY_PRESET=hidden.
        set_target_properties(sim_ccat PROPERTIES
            C_VISIBILITY_PRESET default
            CXX_VISIBILITY_PRESET default
            VISIBILITY_INLINES_HIDDEN OFF
            LINK_DEPENDS "${_sim_ccat_map}"
        )
        target_include_directories(sim_ccat PUBLIC "${_sim_ccat_dir}")
        target_link_options(sim_ccat PRIVATE
            "-Wl,--version-script=${_sim_ccat_map}"
            "-Wl,-Bsymbolic"
            "-Wl,--wrap=gettimeofday"
        )
        target_link_libraries(sim_ccat PRIVATE Threads::Threads)
        set(SIM_HAS_CCAT 1)
        message(STATUS "[serval-sims] Mode 2 competitor enabled: ccat (isolated shared lib + virtual clock) from ${_sim_ccat_dir}")
    else()
        list(APPEND _sim_missing_competitors "ccat: ${_sim_ccat_reason}")
        message(STATUS "[serval-sims] Mode 2 competitor skipped: ccat (${_sim_ccat_reason})")
    endif()
elseif(NOT SIM_ENABLE_COMPETITORS)
    message(STATUS "[serval-sims] Mode 2 competitor skipped: ccat (disabled via SIM_ENABLE_COMPETITORS=OFF)")
else()
    set(_sim_ccat_reason "not found at ${_sim_ccat_dir}")
    list(APPEND _sim_missing_competitors "ccat: ${_sim_ccat_reason}")
    message(STATUS "[serval-sims] Mode 2 competitor skipped: ccat (${_sim_ccat_reason})")
endif()

if(SIM_REQUIRE_COMPETITORS AND _sim_missing_competitors)
    string(JOIN "\n  - " _sim_missing_joined ${_sim_missing_competitors})
    message(FATAL_ERROR "[serval-sims] SIM_REQUIRE_COMPETITORS=ON but required competitors failed or are missing:\n  - ${_sim_missing_joined}")
endif()

# ============================================================================
# 4. Adapter Libraries (Mode 2 Streaming)
# ============================================================================
add_library(sim_mode2_adapters STATIC
    adapters/mode2_adapters.cpp
)
target_compile_features(sim_mode2_adapters PUBLIC cxx_std_20)
target_compile_options(sim_mode2_adapters PRIVATE ${SIM_CXX_FLAGS})
target_include_directories(sim_mode2_adapters PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(sim_mode2_adapters PRIVATE
    SERVAL_SIM_HAS_SIAMESE=${SIM_HAS_SIAMESE}
    SERVAL_SIM_HAS_CCAT=${SIM_HAS_CCAT}
)
target_compile_definitions(sim_mode2_adapters PUBLIC
    SERVAL_SIM_BUILD_TYPE="$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,${_sim_single_cfg}>"
)
target_link_libraries(sim_mode2_adapters PUBLIC cheetah_rateless Threads::Threads)
if(SIM_HAS_SIAMESE)
    target_link_libraries(sim_mode2_adapters PRIVATE sim_siamese)
endif()
if(SIM_HAS_CCAT)
    target_link_libraries(sim_mode2_adapters PRIVATE sim_ccat)
endif()

# ============================================================================
# 5. Real-UDP Simulation Executables
# ============================================================================
function(serval_add_sim_executable target_name source_file adapter_lib)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${source_file}")
        add_executable(${target_name} "${source_file}")
        target_compile_features(${target_name} PRIVATE cxx_std_20)
        target_compile_options(${target_name} PRIVATE ${SIM_CXX_FLAGS})
        target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(${target_name} PRIVATE ${adapter_lib} Threads::Threads)
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
        message(STATUS "[serval-sims] Configured executable: ${target_name} (${source_file})")
    else()
        message(STATUS "[serval-sims] Skipping ${target_name} (${source_file} not present)")
    endif()
endfunction()

# Mode 2 real-UDP applications
serval_add_sim_executable(udp_live_video    udp_live_video.cpp    sim_mode2_adapters)
serval_add_sim_executable(udp_voip_gaming   udp_voip_gaming.cpp   sim_mode2_adapters)
