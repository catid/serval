# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Build-time git provenance stamp generator (appends `-dirty` when tracked working tree is modified).

execute_process(
    COMMAND git rev-parse --short=12 HEAD
    WORKING_DIRECTORY "${SRC_DIR}"
    OUTPUT_VARIABLE _sha
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT _sha)
    set(_sha "unknown")
else()
    execute_process(
        COMMAND git status --porcelain --untracked-files=no
        WORKING_DIRECTORY "${SRC_DIR}"
        OUTPUT_VARIABLE _dirty
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(NOT "${_dirty}" STREQUAL "")
        set(_sha "${_sha}-dirty")
    endif()
endif()

set(_hdr_content "#pragma once\n#undef SERVAL_GIT_SHA\n#define SERVAL_GIT_SHA \"${_sha}\"\n")
set(_tmp_hdr "${OUT_HDR}.tmp")
file(WRITE "${_tmp_hdr}" "${_hdr_content}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_tmp_hdr}" "${OUT_HDR}")
file(REMOVE "${_tmp_hdr}")
