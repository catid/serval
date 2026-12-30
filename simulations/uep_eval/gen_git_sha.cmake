# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Fail-closed build-time git provenance stamp generator (`R43-P2-8`):
#   - Inside any git repository or worktree (`EXISTS "${SRC_DIR}/.git"`), failed `git rev-parse`
#     or `git status --porcelain -uall` aborts the build immediately (`FATAL_ERROR`).
#   - In non-git `git archive` snapshots (`NOT EXISTS "${SRC_DIR}/.git"`), emits `"nongit-archive"`
#     (unless `SERVAL_GIT_SHA_OVERRIDE` is provided) so CTest compilation succeeds while evaluation
#     binaries reject non-hex provenance stamps fail-closed at runtime.

if(DEFINED SERVAL_GIT_SHA_OVERRIDE AND NOT "${SERVAL_GIT_SHA_OVERRIDE}" STREQUAL "")
    set(_sha "${SERVAL_GIT_SHA_OVERRIDE}")
elseif(EXISTS "${SRC_DIR}/.git")
    execute_process(
        COMMAND git rev-parse --short=12 HEAD
        WORKING_DIRECTORY "${SRC_DIR}"
        RESULT_VARIABLE _sha_rc
        OUTPUT_VARIABLE _sha
        ERROR_VARIABLE _sha_err
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _sha_rc EQUAL 0 OR NOT _sha MATCHES "^[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]$")
        message(FATAL_ERROR "gen_git_sha.cmake: git rev-parse failed in ${SRC_DIR} (rc=${_sha_rc}, out='${_sha}'): ${_sha_err}")
    endif()
    execute_process(
        COMMAND git status --porcelain -uall
        WORKING_DIRECTORY "${SRC_DIR}"
        RESULT_VARIABLE _dirty_rc
        OUTPUT_VARIABLE _dirty
        ERROR_VARIABLE _dirty_err
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _dirty_rc EQUAL 0)
        message(FATAL_ERROR "gen_git_sha.cmake: git status --porcelain -uall failed in ${SRC_DIR} (rc=${_dirty_rc}): ${_dirty_err}")
    endif()
    if(NOT "${_dirty}" STREQUAL "")
        set(_sha "${_sha}-dirty")
    endif()
else()
    set(_sha "nongit-archive")
endif()

set(_hdr_content "#pragma once\n#undef SERVAL_GIT_SHA\n#define SERVAL_GIT_SHA \"${_sha}\"\n")
set(_tmp_hdr "${OUT_HDR}.tmp")
file(WRITE "${_tmp_hdr}" "${_hdr_content}")
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_tmp_hdr}" "${OUT_HDR}"
    RESULT_VARIABLE _cp_rc
)
file(REMOVE "${_tmp_hdr}")
if(NOT _cp_rc EQUAL 0)
    message(FATAL_ERROR "gen_git_sha.cmake: failed to update ${OUT_HDR} (rc=${_cp_rc})")
endif()
