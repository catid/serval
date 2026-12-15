# Modular CMake fragment for Serval C99 / C11 FFI (owned by bindings-c-abi)
#
# Provides:
#   - serval_c      (STATIC library, ALIAS serval::serval_c; libserval.a on POSIX,
#                    serval_static.lib / libserval_static.a on Windows)
#   - serval_shared (SHARED library, ALIAS serval::serval_shared; libserval.so /
#                    libserval.dylib / serval.dll exporting strictly v1 serval_* symbols)
#   - Optional CTest hooks for examples/{python,rust,go} defaulting to OFF
#     (core CMake has ZERO Python / Rust / Go dependencies).

option(SERVAL_BUILD_PYTHON_EXAMPLES "Enable optional Python ctypes binding tests" OFF)
option(SERVAL_BUILD_RUST_EXAMPLES "Enable optional Rust binding tests" OFF)
option(SERVAL_BUILD_GO_EXAMPLES "Enable optional Go cgo binding tests" OFF)
set(SERVAL_C_CXX_RUNTIME_LIBS "" CACHE STRING
    "Optional explicit C++ runtime link libraries/flags for static pure-C consumers")
set(SERVAL_RUST_TARGET "" CACHE STRING
    "Optional Rust target triple for cross-compiled test_rust_bindings")
set(SERVAL_RUST_RUNNER "" CACHE STRING
    "Optional Cargo target runner command for cross-compiled test_rust_bindings")

set(_serval_c_any_binding_hook FALSE)
if(SERVAL_BUILD_PYTHON_EXAMPLES OR SERVAL_BUILD_RUST_EXAMPLES OR SERVAL_BUILD_GO_EXAMPLES)
    set(_serval_c_any_binding_hook TRUE)
endif()

set(_serval_c_build_tests FALSE)
if(CHEETAH_RATELESS_BUILD_TESTS AND BUILD_TESTING)
    set(_serval_c_build_tests TRUE)
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/serval_c.cpp")
    if(_serval_c_any_binding_hook)
        message(FATAL_ERROR
            "SERVAL_BUILD_{PYTHON,RUST,GO}_EXAMPLES requires src/serval_c.cpp, which is missing")
    endif()
    return()
endif()

if(_serval_c_any_binding_hook AND NOT _serval_c_build_tests)
    message(FATAL_ERROR
        "SERVAL_BUILD_{PYTHON,RUST,GO}_EXAMPLES is ON, which requires both CHEETAH_RATELESS_BUILD_TESTS=ON and BUILD_TESTING=ON")
endif()

# Collision-free CMake bracket-string serializer for arbitrary literal values
# (handles ]=], quotes, backslashes, ${...}, semicolons, and leading newlines).
function(_serval_c_cmake_quote value out_var)
    set(_val "${value}")
    if(_val MATCHES "^\r?\n")
        set(_val "\n${_val}")
    endif()
    set(_eq "=")
    while(TRUE)
        set(_close "]${_eq}]")
        string(FIND "${_val}]" "${_close}" _pos)
        if(_pos EQUAL -1)
            break()
        endif()
        string(APPEND _eq "=")
    endwhile()
    set(${out_var} "[${_eq}[${_val}]${_eq}]" PARENT_SCOPE)
endfunction()

# TOML basic-string escaper (handles \, ", and all ASCII control characters 0x01-0x1F, 0x7F).
function(_serval_c_toml_escape value out_var)
    set(_s "${value}")
    string(REPLACE "\\" "\\\\" _s "${_s}")
    string(REPLACE "\"" "\\\"" _s "${_s}")
    string(ASCII 8 _ch_bs)
    string(ASCII 9 _ch_tab)
    string(ASCII 10 _ch_lf)
    string(ASCII 12 _ch_ff)
    string(ASCII 13 _ch_cr)
    string(REPLACE "${_ch_bs}" "\\b" _s "${_s}")
    string(REPLACE "${_ch_tab}" "\\t" _s "${_s}")
    string(REPLACE "${_ch_lf}" "\\n" _s "${_s}")
    string(REPLACE "${_ch_ff}" "\\f" _s "${_s}")
    string(REPLACE "${_ch_cr}" "\\r" _s "${_s}")
    foreach(_code IN ITEMS 1 2 3 4 5 6 7 11 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 127)
        string(ASCII ${_code} _ch)
        if(_code LESS 16)
            set(_hex_digits "0123456789abcdef")
            string(SUBSTRING "${_hex_digits}" ${_code} 1 _lo)
            set(_esc "\\u000${_lo}")
        elseif(_code LESS 32)
            math(EXPR _lo_idx "${_code} - 16")
            set(_hex_digits "0123456789abcdef")
            string(SUBSTRING "${_hex_digits}" ${_lo_idx} 1 _lo)
            set(_esc "\\u001${_lo}")
        else()
            set(_esc "\\u007f")
        endif()
        string(REPLACE "${_ch}" "${_esc}" _s "${_s}")
    endforeach()
    set(${out_var} "${_s}" PARENT_SCOPE)
endfunction()

# ============================================================================
# Exact v1 (200) + v2 (19) = 219 Exported C ABI Symbol Manifest
#   - _serval_c_v1_exported_symbols: 168 immutable baseline + 32 Wave-D additive = 200 frozen v1
#   - _serval_c_v2_exported_symbols: 19 additive Serval v2 entry points
#   - _serval_c_exported_symbols   : 219 union exported by serval_c & serval_shared
# ============================================================================
set(_serval_c_v1_exported_symbols
    serval_abi_version
    serval_version_string
    serval_status_string
    serval_tier_name
    serval_isa_name
    serval_active_isa
    serval_host_max_isa
    serval_active_isa_name
    serval_host_max_isa_name
    serval_isa_supported
    serval_set_forced_isa
    serval_clear_forced_isa
    serval_has_forced_isa
    serval_thread_pool_create
    serval_thread_pool_destroy
    serval_thread_pool_num_threads
    serval_fountain_regime_name
    serval_fountain_config_default
    serval_fountain_domain_size
    serval_fountain_max_repair_count
    serval_fountain_is_source_packet
    serval_fountain_is_valid_packet_id
    serval_fountain_repair_packet_id
    serval_fountain_repair_coord
    serval_fountain_packet_id_to_coord
    serval_fountain_packet_tier
    serval_fountain_max_repair_wire_bytes
    serval_fountain_packet_wire_bytes
    serval_fountain_repair_wire_bytes_for_index
    serval_fountain_header_serialize
    serval_fountain_header_deserialize
    serval_fountain_header_validate
    serval_fountain_header_compact_size_from_tag
    serval_fountain_header_compact_size
    serval_fountain_header_serialize_compact
    serval_fountain_header_deserialize_compact
    serval_fountain_header_serialize_session_id4
    serval_fountain_header_deserialize_session_id4
    serval_fountain_header_serialize_session_blk16_id4
    serval_fountain_header_deserialize_session_blk16_id4
    serval_fountain_header_serialize_session_blk32_id4
    serval_fountain_header_deserialize_session_blk32_id4
    serval_fountain_encoder_workspace_bytes_with_policy
    serval_fountain_encoder_emit_scratch_bytes_with_policy
    serval_fountain_encoder_create
    serval_fountain_encoder_create_with_policy
    serval_fountain_encoder_create_with_pool
    serval_fountain_encoder_destroy
    serval_fountain_encoder_reset
    serval_fountain_encoder_reset_with_policy
    serval_fountain_encoder_add_source_packet
    serval_fountain_encoder_finalize_source
    serval_fountain_encoder_encode_block
    serval_fountain_encoder_encode_block_contiguous
    serval_fountain_encoder_emit_repair
    serval_fountain_encoder_emit_repair_batch
    serval_fountain_encoder_emit_repair_batch_contiguous
    serval_fountain_encoder_emit_repair_set
    serval_fountain_encoder_emit_repair_set_contiguous
    serval_fountain_encoder_const_emit_scratch_bytes
    serval_fountain_encoder_const_emit_batch_scratch_bytes
    serval_fountain_encoder_const_emit_set_scratch_bytes
    serval_fountain_encoder_emit_repair_const
    serval_fountain_encoder_emit_repair_batch_const
    serval_fountain_encoder_emit_repair_batch_contiguous_const
    serval_fountain_encoder_emit_repair_set_const
    serval_fountain_encoder_emit_repair_set_contiguous_const
    serval_fountain_encoder_finalized
    serval_fountain_encoder_source_count
    serval_fountain_encoder_domain_size
    serval_fountain_encoder_packet_bytes
    serval_fountain_encoder_added_source_count
    serval_fountain_encoder_base_tier
    serval_fountain_encoder_active_tier
    serval_fountain_encoder_emitted_repairs
    serval_fountain_encoder_num_threads
    serval_fountain_encoder_cache_policy
    serval_fountain_decoder_create
    serval_fountain_decoder_create_with_pool
    serval_fountain_decoder_destroy
    serval_fountain_decoder_reset
    serval_fountain_decoder_add_packet
    serval_fountain_decoder_can_decode
    serval_fountain_decoder_decode
    serval_fountain_decoder_decode_contiguous
    serval_fountain_decoder_decode_block
    serval_fountain_decoder_decode_block_contiguous
    serval_fountain_decoder_source_count
    serval_fountain_decoder_domain_size
    serval_fountain_decoder_packet_bytes
    serval_fountain_decoder_received_source_count
    serval_fountain_decoder_received_repair_count
    serval_fountain_decoder_received_count
    serval_fountain_decoder_missing_source_count
    serval_fountain_decoder_active_tier
    serval_fountain_decoder_last_regime
    serval_fountain_decoder_last_stats
    serval_fountain_decoder_num_threads
    serval_fountain_decode_block_scratch_bytes
    serval_fountain_decode_block
    serval_fountain_decode_block_contiguous
    serval_stream_config_default
    serval_stream_repair_wire_bytes
    serval_stream_repair_header_serialize
    serval_stream_repair_header_deserialize
    serval_stream_repair_header_is_canonical_anchored
    serval_stream_repair_header_compact_size
    serval_stream_repair_header_serialize_compact
    serval_stream_repair_header_deserialize_compact
    serval_stream_repair_header_relative_size
    serval_stream_repair_header_serialize_relative
    serval_stream_repair_header_deserialize_relative
    serval_stream_compact_frame_size_from_prefix
    serval_stream_compact_frame_source_size
    serval_stream_compact_frame_serialize_source
    serval_stream_compact_frame_serialize_repair
    serval_stream_compact_frame_deserialize
    serval_stream_short_frame_size_from_prefix
    serval_stream_short_frame_source_size
    serval_stream_short_frame_repair_size
    serval_stream_short_frame_serialize_source
    serval_stream_short_frame_serialize_repair
    serval_stream_short_frame_deserialize
    serval_stream_relative_frame_size_from_prefix
    serval_stream_relative_frame_source_size
    serval_stream_relative_frame_repair_size
    serval_stream_relative_frame_serialize_source
    serval_stream_relative_frame_serialize_repair
    serval_stream_relative_frame_deserialize
    serval_stream_encoder_create
    serval_stream_encoder_create_with_pool
    serval_stream_encoder_destroy
    serval_stream_encoder_reset
    serval_stream_encoder_add_source_packet
    serval_stream_encoder_advance_window
    serval_stream_encoder_emit_repair
    serval_stream_encoder_emit_repair_batch
    serval_stream_encoder_emit_repair_batch_contiguous
    serval_stream_encoder_packet_bytes
    serval_stream_encoder_repair_wire_bytes
    serval_stream_encoder_window_size
    serval_stream_encoder_window_start
    serval_stream_encoder_window_end_exclusive
    serval_stream_encoder_active_window_count
    serval_stream_encoder_next_repair_seq
    serval_stream_encoder_num_threads
    serval_stream_decoder_create
    serval_stream_decoder_create_with_pool
    serval_stream_decoder_destroy
    serval_stream_decoder_reset
    serval_stream_decoder_set_recover_callback
    serval_stream_decoder_set_verify_wire_consistency
    serval_stream_decoder_get_verify_wire_consistency
    serval_stream_decoder_add_source_packet
    serval_stream_decoder_add_repair_packet
    serval_stream_decoder_add_repair_batch
    serval_stream_decoder_add_repair_batch_contiguous
    serval_stream_decoder_recovered_count
    serval_stream_decoder_pop_recovered
    serval_stream_decoder_has_source_packet
    serval_stream_decoder_copy_source_packet
    serval_stream_decoder_packet_bytes
    serval_stream_decoder_repair_wire_bytes
    serval_stream_decoder_window_size
    serval_stream_decoder_active_equation_count
    serval_stream_decoder_unresolved_erasure_count
    serval_stream_decoder_stats
    serval_stream_decoder_num_threads
)
list(LENGTH _serval_c_v1_exported_symbols _serval_c_baseline_cnt)
if(NOT _serval_c_baseline_cnt EQUAL 168)
    message(FATAL_ERROR
        "Immutable v1 baseline C ABI subset must remain exact 168 symbols (found ${_serval_c_baseline_cnt})")
endif()
# Wave-D additive v1 exports (32 symbols: 4 F3-Alt + 11 F2-A + 2 7.4a + 15 7.5a).
list(APPEND _serval_c_v1_exported_symbols
    serval_random_repair_index_mode_name
    serval_fountain_encoder_workspace_bytes_ex
    serval_fountain_encoder_create_ex
    serval_fountain_encoder_reset_ex
    serval_fountain_encoder_incremental_epoch_rebase
    serval_fountain_random_repair_index_workspace_bytes
    serval_fountain_random_repair_index_init_scratch_bytes
    serval_fountain_random_repair_index_emit_scratch_bytes
    serval_fountain_random_repair_index_create
    serval_fountain_random_repair_index_destroy
    serval_fountain_random_repair_index_emit_repair
    serval_fountain_random_repair_index_source_count
    serval_fountain_random_repair_index_domain_size
    serval_fountain_random_repair_index_packet_bytes
    serval_fountain_random_repair_index_mode
    serval_fountain_decoder_verify_extra_scratch_bytes
    serval_fountain_decoder_verify_extra_packet
    serval_fountain_decode_plan_workspace_bytes
    serval_fountain_decode_plan_init_scratch_bytes
    serval_fountain_decode_plan_stripe_scratch_bytes
    serval_fountain_decode_plan_plan_stripe_scratch_bytes
    serval_fountain_decode_plan_create
    serval_fountain_decode_plan_destroy
    serval_fountain_decode_plan_decode_stripe
    serval_fountain_decode_plan_decode_stripe_contiguous
    serval_fountain_decode_plan_source_count
    serval_fountain_decode_plan_domain_size
    serval_fountain_decode_plan_input_packet_count
    serval_fountain_decode_plan_lost_source_count
    serval_fountain_decode_plan_dense_block_count
    serval_fountain_decode_plan_sparse_repair_count
    serval_fountain_decode_plan_active_tier
)

# Serval v2 additive exports (exact 19 symbols).
set(_serval_c_v2_exported_symbols
    serval_wire_profile_name
    serval_stream_v2_config_default
    serval_stream_v2_encoder_workspace_bytes
    serval_stream_v2_encoder_create
    serval_stream_v2_encoder_reset
    serval_stream_v2_encoder_destroy
    serval_stream_v2_encoder_add_source
    serval_stream_v2_encoder_emit_repair
    serval_stream_v2_decoder_workspace_bytes
    serval_stream_v2_decoder_create
    serval_stream_v2_decoder_reset
    serval_stream_v2_decoder_destroy
    serval_stream_v2_decoder_add_source
    serval_stream_v2_decoder_add_repair
    serval_stream_v2_decoder_pop_recovered
    serval_fountain_v2_config_default
    serval_fountain_v2_workspace_bytes
    serval_fountain_v2_encode_block
    serval_fountain_v2_decode_block
)

set(_serval_c_exported_symbols
    ${_serval_c_v1_exported_symbols}
    ${_serval_c_v2_exported_symbols}
)

# Streaming-only C ABI export subset (when SERVAL_STREAM_ONLY=ON):
# preserves all 16 common + 67 v1 stream + 19 v2 symbols = exact 102 symbols
# (omitting all 117 v1 fountain symbols while keeping the full 219-symbol header/manifest
# parity gate intact below).
set(_serval_c_stream_only_exported_symbols "")
foreach(_sym IN LISTS _serval_c_v1_exported_symbols)
    if(NOT _sym MATCHES "^(serval_fountain_|serval_random_repair_index_)")
        list(APPEND _serval_c_stream_only_exported_symbols "${_sym}")
    endif()
endforeach()
list(APPEND _serval_c_stream_only_exported_symbols ${_serval_c_v2_exported_symbols})
list(LENGTH _serval_c_stream_only_exported_symbols _serval_c_so_cnt)
if(NOT _serval_c_so_cnt EQUAL 102)
    message(FATAL_ERROR
        "Streaming-only C ABI subset must contain exact 102 symbols (found ${_serval_c_so_cnt})")
endif()
if(SERVAL_STREAM_ONLY)
    set(_serval_c_active_exported_symbols ${_serval_c_stream_only_exported_symbols})
else()
    set(_serval_c_active_exported_symbols ${_serval_c_exported_symbols})
endif()

if(DEFINED _serval_v2_fountain_enabled)
    set(_serval_c_v2_fountain_enabled ${_serval_v2_fountain_enabled})
else()
    if(SERVAL_STREAM_ONLY)
        set(_serval_c_v2_fountain_enabled OFF)
    else()
        set(_serval_c_v2_fountain_enabled ${SERVAL_ENABLE_V2_FOUNTAIN})
    endif()
endif()

# Configure-time parity check: strip comments & preprocessor lines, validate EVERY
# SERVAL_C_API declaration matches `SERVAL_CALL serval_*(...)`, enforce v1 + Wave-2
# + Wave-B3D + Wave-C2.5 + Wave-C4 + Wave-D count (200), and verify 1:1 equality with _serval_c_exported_symbols.
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/serval/serval_c.h")
    message(FATAL_ERROR "Missing public C ABI header: ${CMAKE_CURRENT_SOURCE_DIR}/include/serval/serval_c.h")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/include/serval/serval_c.h"
)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/serval/serval_c.h" _serval_c_header_text)
string(ASCII 30 _serval_c_rs)
string(ASCII 31 _serval_c_us)
string(REPLACE "*/" "${_serval_c_us}" _serval_c_no_comments "${_serval_c_header_text}")
string(REGEX REPLACE "/\\*[^${_serval_c_us}]*${_serval_c_us}" " " _serval_c_no_comments "${_serval_c_no_comments}")
string(REGEX REPLACE "//[^\r\n]*" "" _serval_c_no_comments "${_serval_c_no_comments}")
string(REGEX REPLACE "(^|\n)[ \t]*#[^\n]*" "\n" _serval_c_decls_only "${_serval_c_no_comments}")
string(REPLACE ";" "${_serval_c_rs}" _serval_c_decls_no_semi "${_serval_c_decls_only}")

string(REGEX MATCHALL "SERVAL_C_API[^${_serval_c_rs}]*${_serval_c_rs}" _serval_c_api_decls "${_serval_c_decls_no_semi}")
set(_serval_c_header_symbols "")
foreach(_decl IN LISTS _serval_c_api_decls)
    # Require each SERVAL_C_API statement to be a single complete function declarator:
    # return-type tokens only (identifiers, whitespace, pointer stars — NO commas or parens)
    # before SERVAL_CALL, and no trailing comma-separated declarators after the closing ')'.
    if(_decl MATCHES "^SERVAL_C_API[ \t\r\n]+[A-Za-z0-9_* \t\r\n]+[ \t\r\n*]SERVAL_CALL[ \t\r\n]+(serval_[A-Za-z0-9_]+)[ \t\r\n]*\\([^()]*\\)[ \t\r\n]*${_serval_c_rs}$")
        list(APPEND _serval_c_header_symbols "${CMAKE_MATCH_1}")
    else()
        string(REPLACE "${_serval_c_rs}" ";" _decl_pretty "${_decl}")
        message(FATAL_ERROR
            "SERVAL_C_API declaration in serval_c.h violates required single-declarator `SERVAL_CALL serval_*(...)` pattern:\n${_decl_pretty}")
    endif()
endforeach()

string(REGEX MATCHALL "SERVAL_CALL[ \t\r\n]+serval_[A-Za-z0-9_]+[ \t\r\n]*\\("
       _serval_c_all_call_matches "${_serval_c_decls_only}")
list(LENGTH _serval_c_header_symbols _serval_c_hdr_api_len)
list(LENGTH _serval_c_all_call_matches _serval_c_hdr_call_len)
if(NOT _serval_c_hdr_api_len EQUAL _serval_c_hdr_call_len)
    message(FATAL_ERROR
        "serval_c.h has ${_serval_c_hdr_call_len} SERVAL_CALL serval_* declarations but ${_serval_c_hdr_api_len} SERVAL_C_API declarations")
endif()

set(_serval_c_frozen_v1_symbol_count 200)
set(_serval_c_frozen_v2_symbol_count 19)
set(_serval_c_frozen_union_symbol_count 219)

# 1. Preserve immutable 200-symbol v1 subset uniqueness & exact count check.
set(_serval_c_v1_sorted ${_serval_c_v1_exported_symbols})
list(SORT _serval_c_v1_sorted)
set(_serval_c_v1_unique ${_serval_c_v1_sorted})
list(REMOVE_DUPLICATES _serval_c_v1_unique)
if(NOT "${_serval_c_v1_sorted}" STREQUAL "${_serval_c_v1_unique}")
    message(FATAL_ERROR "Duplicate symbol in _serval_c_v1_exported_symbols manifest")
endif()
list(LENGTH _serval_c_v1_unique _serval_c_v1_cnt)
if(NOT _serval_c_v1_cnt EQUAL ${_serval_c_frozen_v1_symbol_count})
    message(FATAL_ERROR
        "Frozen v1 C ABI subset must contain exact ${_serval_c_frozen_v1_symbol_count} symbols (found ${_serval_c_v1_cnt})")
endif()

# 2. Enforce exact 19-symbol v2 subset uniqueness & count check.
set(_serval_c_v2_sorted ${_serval_c_v2_exported_symbols})
list(SORT _serval_c_v2_sorted)
set(_serval_c_v2_unique ${_serval_c_v2_sorted})
list(REMOVE_DUPLICATES _serval_c_v2_unique)
if(NOT "${_serval_c_v2_sorted}" STREQUAL "${_serval_c_v2_unique}")
    message(FATAL_ERROR "Duplicate symbol in _serval_c_v2_exported_symbols manifest")
endif()
list(LENGTH _serval_c_v2_unique _serval_c_v2_cnt)
if(NOT _serval_c_v2_cnt EQUAL ${_serval_c_frozen_v2_symbol_count})
    message(FATAL_ERROR
        "Serval v2 C ABI subset must contain exact ${_serval_c_frozen_v2_symbol_count} symbols (found ${_serval_c_v2_cnt})")
endif()

# 3. Enforce exact 219-symbol union uniqueness, count & 1:1 serval_c.h match.
set(_serval_c_header_sorted ${_serval_c_header_symbols})
set(_serval_c_manifest_sorted ${_serval_c_exported_symbols})
list(SORT _serval_c_header_sorted)
list(SORT _serval_c_manifest_sorted)
set(_serval_c_manifest_unique ${_serval_c_manifest_sorted})
list(REMOVE_DUPLICATES _serval_c_manifest_unique)
if(NOT "${_serval_c_manifest_sorted}" STREQUAL "${_serval_c_manifest_unique}")
    message(FATAL_ERROR "Duplicate symbol in _serval_c_exported_symbols union manifest")
endif()
list(LENGTH _serval_c_manifest_unique _serval_c_man_cnt)
if(NOT _serval_c_man_cnt EQUAL ${_serval_c_frozen_union_symbol_count})
    message(FATAL_ERROR
        "Combined v1+v2 C ABI manifest must contain exact ${_serval_c_frozen_union_symbol_count} symbols (found ${_serval_c_man_cnt})")
endif()
if(NOT "${_serval_c_header_sorted}" STREQUAL "${_serval_c_manifest_sorted}")
    list(LENGTH _serval_c_header_sorted _hdr_len)
    list(LENGTH _serval_c_manifest_sorted _man_len)
    message(FATAL_ERROR
        "serval_c.h declarations (${_hdr_len}) do not match _serval_c_exported_symbols manifest (${_man_len})")
endif()

# ============================================================================
# Toolchain C++ Runtime & System Link Dependency Discovery (For C-Driver Links)
# ============================================================================
# Enable C before probing implicit link directories when building C API tests so
# CMAKE_C_IMPLICIT_LINK_DIRECTORIES is available for exact C++ vs C diffing.
if(_serval_c_build_tests)
    enable_language(C)
endif()

set(_serval_c_cmake_runtime_libs "")
set(_serval_c_cmake_runtime_dirs "")
set(_serval_c_pc_sys_priv_list "")
set(_serval_c_sidecar_rt_lines "")

function(_serval_c_pc_escape val out_var)
    string(REPLACE " " "\\ " _esc "${val}")
    string(REPLACE "#" "\\#" _esc "${_esc}")
    set(${out_var} "${_esc}" PARENT_SCOPE)
endfunction()

if(SERVAL_C_CXX_RUNTIME_LIBS)
    # Preserve exact user-specified order and any repetitions (e.g. cyclic static archives A;B;A).
    foreach(_ov_item IN LISTS SERVAL_C_CXX_RUNTIME_LIBS)
        if(_ov_item MATCHES "^-L(.+)$")
            set(_ov_dir "${CMAKE_MATCH_1}")
            list(APPEND _serval_c_cmake_runtime_dirs "${_ov_dir}")
            _serval_c_pc_escape("${_ov_dir}" _ov_dir_pc)
            list(APPEND _serval_c_pc_sys_priv_list "-L${_ov_dir_pc}")
            list(APPEND _serval_c_sidecar_rt_lines "-L${_ov_dir}")
        elseif(_ov_item MATCHES "^-l(.+)$")
            set(_ov_lib "${CMAKE_MATCH_1}")
            list(APPEND _serval_c_cmake_runtime_libs "${_ov_lib}")
            list(APPEND _serval_c_pc_sys_priv_list "-l${_ov_lib}")
            list(APPEND _serval_c_sidecar_rt_lines "${_ov_lib}")
        elseif(_ov_item MATCHES "^-")
            list(APPEND _serval_c_cmake_runtime_libs "${_ov_item}")
            _serval_c_pc_escape("${_ov_item}" _ov_flag_pc)
            list(APPEND _serval_c_pc_sys_priv_list "${_ov_flag_pc}")
            list(APPEND _serval_c_sidecar_rt_lines "${_ov_item}")
        elseif(IS_ABSOLUTE "${_ov_item}")
            list(APPEND _serval_c_cmake_runtime_libs "${_ov_item}")
            _serval_c_pc_escape("${_ov_item}" _ov_abs_pc)
            list(APPEND _serval_c_pc_sys_priv_list "${_ov_abs_pc}")
            list(APPEND _serval_c_sidecar_rt_lines "${_ov_item}")
        else()
            list(APPEND _serval_c_cmake_runtime_libs "${_ov_item}")
            list(APPEND _serval_c_pc_sys_priv_list "-l${_ov_item}")
            list(APPEND _serval_c_sidecar_rt_lines "${_ov_item}")
        endif()
    endforeach()
elseif(NOT MSVC)
    # Identify C++-only implicit link directories by comparing canonical paths against the
    # matching C driver's search directories (from CMAKE_C_IMPLICIT_LINK_DIRECTORIES when C
    # is enabled, or by probing the companion C driver with -print-search-dirs in tests-off
    # production packaging builds).
    set(_serval_c_c_imp_real_dirs "")
    if(CMAKE_C_IMPLICIT_LINK_DIRECTORIES)
        foreach(_c_dir IN LISTS CMAKE_C_IMPLICIT_LINK_DIRECTORIES)
            if(EXISTS "${_c_dir}")
                file(REAL_PATH "${_c_dir}" _c_dir_real)
                list(APPEND _serval_c_c_imp_real_dirs "${_c_dir_real}")
            else()
                list(APPEND _serval_c_c_imp_real_dirs "${_c_dir}")
            endif()
        endforeach()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        set(_serval_c_probe_c_driver "")
        if(CMAKE_C_COMPILER AND EXISTS "${CMAKE_C_COMPILER}")
            set(_serval_c_probe_c_driver "${CMAKE_C_COMPILER}")
        elseif(CMAKE_CXX_COMPILER)
            get_filename_component(_cxx_dir_part "${CMAKE_CXX_COMPILER}" DIRECTORY)
            get_filename_component(_cxx_name_part "${CMAKE_CXX_COMPILER}" NAME)
            set(_cand_c_name "${_cxx_name_part}")
            if(_cand_c_name MATCHES "clang\\+\\+")
                string(REGEX REPLACE "clang\\+\\+" "clang" _cand_c_name "${_cand_c_name}")
            elseif(_cand_c_name MATCHES "g\\+\\+")
                string(REGEX REPLACE "g\\+\\+" "gcc" _cand_c_name "${_cand_c_name}")
            elseif(_cand_c_name MATCHES "(^|-)c\\+\\+")
                string(REGEX REPLACE "(^|-)c\\+\\+" "\\1cc" _cand_c_name "${_cand_c_name}")
            endif()
            if(NOT _cand_c_name STREQUAL _cxx_name_part)
                if(_cxx_dir_part)
                    set(_cand_c_path "${_cxx_dir_part}/${_cand_c_name}")
                else()
                    set(_cand_c_path "${_cand_c_name}")
                endif()
                if(EXISTS "${_cand_c_path}")
                    set(_serval_c_probe_c_driver "${_cand_c_path}")
                endif()
            endif()
        endif()
        if(_serval_c_probe_c_driver)
            set(_c_probe_args "")
            if(CMAKE_CXX_COMPILER_TARGET)
                list(APPEND _c_probe_args "--target=${CMAKE_CXX_COMPILER_TARGET}")
            endif()
            if(CMAKE_SYSROOT)
                list(APPEND _c_probe_args "--sysroot=${CMAKE_SYSROOT}")
            endif()
            list(APPEND _c_probe_args "-print-search-dirs")
            execute_process(
                COMMAND "${_serval_c_probe_c_driver}" ${_c_probe_args}
                OUTPUT_VARIABLE _c_search_out
                ERROR_QUIET
                RESULT_VARIABLE _c_search_rc
            )
            if(_c_search_rc EQUAL 0 AND _c_search_out MATCHES "libraries:[ \t]*=([^\r\n]+)")
                set(_c_libs_raw "${CMAKE_MATCH_1}")
                if(CMAKE_HOST_WIN32)
                    set(_c_libs_list "${_c_libs_raw}")
                else()
                    string(REPLACE ":" ";" _c_libs_list "${_c_libs_raw}")
                endif()
                foreach(_c_dir IN LISTS _c_libs_list)
                    if(_c_dir AND EXISTS "${_c_dir}")
                        file(REAL_PATH "${_c_dir}" _c_dir_real)
                        list(APPEND _serval_c_c_imp_real_dirs "${_c_dir_real}")
                    endif()
                endforeach()
            endif()
        endif()
    endif()
    list(REMOVE_DUPLICATES _serval_c_c_imp_real_dirs)

    set(_serval_c_cxx_only_dirs "")
    foreach(_cxx_dir IN LISTS CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
        if(EXISTS "${_cxx_dir}")
            file(REAL_PATH "${_cxx_dir}" _cxx_dir_real)
        else()
            set(_cxx_dir_real "${_cxx_dir}")
        endif()
        if(_serval_c_c_imp_real_dirs)
            if(NOT "${_cxx_dir_real}" IN_LIST _serval_c_c_imp_real_dirs)
                list(APPEND _serval_c_cxx_only_dirs "${_cxx_dir}")
            endif()
        else()
            # Conservative fallback when no C driver directories can be established.
            if(NOT _cxx_dir MATCHES "^(/usr)?(/local)?/lib(64)?(/(x86_64|aarch64|i386|arm)[-_A-Za-z0-9]*)?$" AND
               NOT _cxx_dir MATCHES "/lib/(gcc|gcc-cross|clang)/")
                list(APPEND _serval_c_cxx_only_dirs "${_cxx_dir}")
            endif()
        endif()
    endforeach()

    set(_serval_c_has_cxx_rt FALSE)
    set(_serval_c_needed_cxx_dirs "")
    set(_serval_c_auto_libs_cmake "")
    set(_serval_c_auto_libs_pc "")
    set(_serval_c_auto_libs_sidecar "")
    foreach(_imp_lib IN LISTS CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
        if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+|c\\+\\+abi|supc\\+\\+|m|atomic)$")
            # Resolve bare runtime libraries in exact producer search order using ONLY
            # the target linker's linkable bare-name candidates (on ELF, never stop at a
            # non-linkable versioned .so.N before a later linkable .so; include Windows .lib
            # for non-MSVC Windows toolchains and Apple .tbd stubs).
            foreach(_search_dir IN LISTS CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
                if(APPLE)
                    set(_cand_files
                        "${_search_dir}/lib${_imp_lib}.tbd"
                        "${_search_dir}/lib${_imp_lib}.dylib"
                        "${_search_dir}/lib${_imp_lib}.a"
                    )
                elseif(WIN32)
                    set(_cand_files
                        "${_search_dir}/lib${_imp_lib}.dll.a"
                        "${_search_dir}/${_imp_lib}.dll.a"
                        "${_search_dir}/lib${_imp_lib}.a"
                        "${_search_dir}/lib${_imp_lib}.lib"
                        "${_search_dir}/${_imp_lib}.lib"
                    )
                else()
                    set(_cand_files
                        "${_search_dir}/lib${_imp_lib}.so"
                        "${_search_dir}/lib${_imp_lib}.a"
                    )
                endif()
                set(_found_in_dir FALSE)
                foreach(_cf IN LISTS _cand_files)
                    if(EXISTS "${_cf}")
                        set(_found_in_dir TRUE)
                        break()
                    endif()
                endforeach()
                if(_found_in_dir)
                    if("${_search_dir}" IN_LIST _serval_c_cxx_only_dirs)
                        list(APPEND _serval_c_needed_cxx_dirs "${_search_dir}")
                    endif()
                    break()
                endif()
            endforeach()
            if(NOT "${_imp_lib}" IN_LIST _serval_c_auto_libs_cmake)
                list(APPEND _serval_c_auto_libs_cmake "${_imp_lib}")
                list(APPEND _serval_c_auto_libs_pc "-l${_imp_lib}")
                list(APPEND _serval_c_auto_libs_sidecar "${_imp_lib}")
            endif()
            if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+)$")
                set(_serval_c_has_cxx_rt TRUE)
            endif()
        elseif(IS_ABSOLUTE "${_imp_lib}" AND
               _imp_lib MATCHES "(^|[/\\\\])(lib)?(stdc\\+\\+|c\\+\\+|c\\+\\+abi|supc\\+\\+|m|atomic)(\\.so(\\.[0-9]+)*|\\.a|\\.dylib|\\.tbd|\\.dll\\.a|\\.lib)?$")
            if(NOT "${_imp_lib}" IN_LIST _serval_c_auto_libs_cmake)
                list(APPEND _serval_c_auto_libs_cmake "${_imp_lib}")
                _serval_c_pc_escape("${_imp_lib}" _imp_lib_pc)
                list(APPEND _serval_c_auto_libs_pc "${_imp_lib_pc}")
                list(APPEND _serval_c_auto_libs_sidecar "${_imp_lib}")
            endif()
            if(_imp_lib MATCHES "(^|[/\\\\])(lib)?(stdc\\+\\+|c\\+\\+)(\\.so(\\.[0-9]+)*|\\.a|\\.dylib|\\.tbd|\\.dll\\.a|\\.lib)?$")
                set(_serval_c_has_cxx_rt TRUE)
            endif()
        endif()
    endforeach()

    # Emit needed C++-only search directories in exact original producer search order
    # BEFORE runtime library flags across all three metadata outputs.
    if(_serval_c_needed_cxx_dirs)
        foreach(_search_dir IN LISTS CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
            if("${_search_dir}" IN_LIST _serval_c_needed_cxx_dirs AND
               NOT "${_search_dir}" IN_LIST _serval_c_cmake_runtime_dirs)
                list(APPEND _serval_c_cmake_runtime_dirs "${_search_dir}")
                _serval_c_pc_escape("${_search_dir}" _cand_dir_pc)
                list(APPEND _serval_c_pc_sys_priv_list "-L${_cand_dir_pc}")
                list(APPEND _serval_c_sidecar_rt_lines "-L${_search_dir}")
            endif()
        endforeach()
    endif()
    list(APPEND _serval_c_cmake_runtime_libs ${_serval_c_auto_libs_cmake})
    list(APPEND _serval_c_pc_sys_priv_list ${_serval_c_auto_libs_pc})
    list(APPEND _serval_c_sidecar_rt_lines ${_serval_c_auto_libs_sidecar})

    if(NOT _serval_c_has_cxx_rt)
        message(WARNING
            "Could not detect C++ runtime library from CMAKE_CXX_IMPLICIT_LINK_LIBRARIES; "
            "falling back to platform default. Set -DSERVAL_C_CXX_RUNTIME_LIBS=... to override.")
        if(APPLE)
            list(APPEND _serval_c_cmake_runtime_libs "c++")
            list(APPEND _serval_c_pc_sys_priv_list "-lc++")
            list(APPEND _serval_c_sidecar_rt_lines "c++")
        elseif(UNIX OR MINGW)
            list(APPEND _serval_c_cmake_runtime_libs "stdc++")
            list(APPEND _serval_c_pc_sys_priv_list "-lstdc++")
            list(APPEND _serval_c_sidecar_rt_lines "stdc++")
        endif()
    endif()
endif()

# Always apply independently required system & thread dependencies (including when
# SERVAL_C_CXX_RUNTIME_LIBS overrides only the C++ standard library), without disturbing
# explicit user override order or repetitions.
if(NOT MSVC)
    if(CMAKE_THREAD_LIBS_INIT)
        string(REPLACE " " "\\ " _thr_pc "${CMAKE_THREAD_LIBS_INIT}")
        if(NOT "${_thr_pc}" IN_LIST _serval_c_pc_sys_priv_list)
            list(APPEND _serval_c_pc_sys_priv_list "${_thr_pc}")
        endif()
        string(REGEX REPLACE "^-l" "" _thr_dep "${CMAKE_THREAD_LIBS_INIT}")
        if(NOT "${_thr_dep}" IN_LIST _serval_c_sidecar_rt_lines)
            list(APPEND _serval_c_sidecar_rt_lines "${_thr_dep}")
        endif()
    endif()
    if((UNIX AND NOT APPLE) OR MINGW)
        if(NOT "m" IN_LIST _serval_c_cmake_runtime_libs)
            list(APPEND _serval_c_cmake_runtime_libs "m")
        endif()
        if(NOT "-lm" IN_LIST _serval_c_pc_sys_priv_list)
            list(APPEND _serval_c_pc_sys_priv_list "-lm")
        endif()
        if(NOT "m" IN_LIST _serval_c_sidecar_rt_lines)
            list(APPEND _serval_c_sidecar_rt_lines "m")
        endif()
    endif()
endif()
if(_serval_c_cmake_runtime_dirs)
    list(REMOVE_DUPLICATES _serval_c_cmake_runtime_dirs)
endif()
string(JOIN " " _serval_c_pc_sys_libs_private ${_serval_c_pc_sys_priv_list})

# ============================================================================
# Static C ABI Wrapper Target: serval_c (libserval.a / serval_static.lib)
# ============================================================================
set(_serval_c_wrapper_sources
    src/serval_c.cpp
    src/serval_c_stream.cpp
    src/serval_v2_c.cpp
)
if(NOT SERVAL_STREAM_ONLY)
    list(APPEND _serval_c_wrapper_sources src/serval_c_fountain.cpp)
endif()

add_library(serval_c STATIC ${_serval_c_wrapper_sources})
add_library(serval::serval_c ALIAS serval_c)

if(WIN32)
    set(_serval_c_static_output_name "serval_static")
else()
    set(_serval_c_static_output_name "serval")
endif()

target_compile_features(serval_c PRIVATE cxx_std_20)
set_target_properties(serval_c PROPERTIES
    OUTPUT_NAME "${_serval_c_static_output_name}"
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(serval_c
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
target_compile_definitions(serval_c
    PUBLIC
        SERVAL_C_STATIC
    PRIVATE
        ${CHEETAH_RATELESS_ISA_DEFINES}
        SERVAL_STREAM_ONLY=$<BOOL:${SERVAL_STREAM_ONLY}>
        SERVAL_ENABLE_V2_FOUNTAIN=$<BOOL:${_serval_c_v2_fountain_enabled}>
        SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
)
target_compile_options(serval_c PRIVATE
    ${CHEETAH_RATELESS_COMMON_FLAGS}
    ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
)
# PRIVATE link on a STATIC library exports $<LINK_ONLY:serval::cheetah_rateless>
# (and C++ runtime libs for C-only consumers) without imposing cxx_std_20 compile
# features or C++ headers on downstream C/C++ consumers of serval_c.h.
target_link_libraries(serval_c PRIVATE cheetah_rateless)
if(_serval_c_cmake_runtime_dirs)
    target_link_directories(serval_c INTERFACE ${_serval_c_cmake_runtime_dirs})
endif()
if(_serval_c_cmake_runtime_libs)
    target_link_libraries(serval_c PRIVATE ${_serval_c_cmake_runtime_libs})
endif()

# ============================================================================
# Shared C ABI Library Target: serval_shared (libserval.so / libserval.dylib / serval.dll)
# Self-contained; exports strictly the v1 serval_* symbol manifest.
# ============================================================================
add_library(serval_shared SHARED ${_serval_c_wrapper_sources})
add_library(serval::serval_shared ALIAS serval_shared)

target_compile_features(serval_shared PRIVATE cxx_std_20)
set_target_properties(serval_shared PROPERTIES
    OUTPUT_NAME "serval"
    VERSION "${PROJECT_VERSION}"
    SOVERSION 1
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
    MACOSX_RPATH ON
    INSTALL_NAME_DIR "@rpath"
)
if(APPLE)
    set_target_properties(serval_shared PROPERTIES
        MACHO_COMPATIBILITY_VERSION "1.0.0"
        MACHO_CURRENT_VERSION "1.0.0"
    )
elseif(MINGW)
    set_target_properties(serval_shared PROPERTIES
        PREFIX ""
        IMPORT_PREFIX "lib"
    )
endif()
target_include_directories(serval_shared
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
target_compile_definitions(serval_shared
    PRIVATE
        SERVAL_C_BUILDING_SHARED
        ${CHEETAH_RATELESS_ISA_DEFINES}
        SERVAL_STREAM_ONLY=$<BOOL:${SERVAL_STREAM_ONLY}>
        SERVAL_ENABLE_V2_FOUNTAIN=$<BOOL:${_serval_c_v2_fountain_enabled}>
        SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
)
target_compile_options(serval_shared PRIVATE
    ${CHEETAH_RATELESS_COMMON_FLAGS}
    ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
)
if(NOT MSVC)
    target_compile_options(serval_shared PRIVATE
        -fvisibility=hidden
        -fvisibility-inlines-hidden
    )
endif()
target_link_libraries(serval_shared PRIVATE cheetah_rateless)

if(APPLE)
    set(_serval_c_exp_content "")
    foreach(_sym IN LISTS _serval_c_active_exported_symbols)
        string(APPEND _serval_c_exp_content "_${_sym}\n")
    endforeach()
    string(SHA256 _serval_c_exp_sha "${_serval_c_exp_content}")
    string(SUBSTRING "${_serval_c_exp_sha}" 0 12 _serval_c_exp_hash)
    set(_serval_c_exp_file "${CMAKE_CURRENT_BINARY_DIR}/serval_c_${_serval_c_exp_hash}.exp")
    file(CONFIGURE
        OUTPUT "${_serval_c_exp_file}"
        CONTENT "@_serval_c_exp_content@"
        @ONLY
        NEWLINE_STYLE LF
    )
    target_link_options(serval_shared PRIVATE
        "SHELL:-Xlinker -exported_symbols_list -Xlinker \"${_serval_c_exp_file}\""
    )
    set_property(TARGET serval_shared APPEND PROPERTY LINK_DEPENDS "${_serval_c_exp_file}")
elseif(UNIX)
    set(_serval_c_ver_file "${CMAKE_CURRENT_BINARY_DIR}/serval_c.ver")
    set(_serval_c_ver_content "{\n  global:\n")
    foreach(_sym IN LISTS _serval_c_active_exported_symbols)
        string(APPEND _serval_c_ver_content "    ${_sym};\n")
    endforeach()
    string(APPEND _serval_c_ver_content "  local:\n    *;\n};\n")
    file(CONFIGURE
        OUTPUT "${_serval_c_ver_file}"
        CONTENT "@_serval_c_ver_content@"
        @ONLY
        NEWLINE_STYLE LF
    )
    target_link_options(serval_shared PRIVATE
        "SHELL:-Xlinker --version-script=\"${_serval_c_ver_file}\""
        "-Wl,--exclude-libs,ALL"
    )
    set_property(TARGET serval_shared APPEND PROPERTY LINK_DEPENDS "${_serval_c_ver_file}")
elseif(MINGW)
    target_link_options(serval_shared PRIVATE "-Wl,--exclude-libs,ALL")
endif()

# Emit config-keyed static link dependency sidecar (never colliding across
# multi-config generators sharing one output directory) and declare build-rule
# outputs beside the archive (`<archive_base>_static_deps.txt` and
# `serval_c_static_deps.txt`) so deleting either copy and rebuilding `serval_c`
# always recreates it even when libserval.a is already up to date.
set(_serval_c_static_dep_lines
    "$<TARGET_LINKER_FILE_BASE_NAME:serval_c>"
    "$<TARGET_LINKER_FILE_BASE_NAME:cheetah_rateless>"
)
foreach(_rt_line IN LISTS _serval_c_sidecar_rt_lines)
    list(APPEND _serval_c_static_dep_lines "${_rt_line}")
endforeach()
string(JOIN "\n" _serval_c_static_deps_content ${_serval_c_static_dep_lines})
string(APPEND _serval_c_static_deps_content "\n")
set(_serval_c_static_deps_gen
    "${CMAKE_CURRENT_BINARY_DIR}/serval_c_static_deps_$<CONFIG>/$<TARGET_LINKER_FILE_BASE_NAME:serval_c>_static_deps.txt"
)
file(GENERATE
    OUTPUT "${_serval_c_static_deps_gen}"
    CONTENT "${_serval_c_static_deps_content}"
    NEWLINE_STYLE LF
)
get_property(_serval_c_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
set(_serval_c_sidecar_sync_cmds
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_LINKER_FILE_DIR:serval_c>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${_serval_c_static_deps_gen}"
        "$<TARGET_LINKER_FILE_DIR:serval_c>/$<TARGET_LINKER_FILE_BASE_NAME:serval_c>_static_deps.txt"
)
# Emit the generic `serval_c_static_deps.txt` alias ONLY on single-config
# generators where it has a single configuration owner (avoids multi-config
# collisions in shared archive/install directories).
if(NOT _serval_c_is_multi_config)
    list(APPEND _serval_c_sidecar_sync_cmds
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_serval_c_static_deps_gen}"
            "$<TARGET_LINKER_FILE_DIR:serval_c>/serval_c_static_deps.txt"
    )
endif()
add_custom_target(serval_c_static_deps ALL
    ${_serval_c_sidecar_sync_cmds}
    DEPENDS "${_serval_c_static_deps_gen}"
    COMMENT "Syncing static link dependency sidecar beside serval_c archive"
    VERBATIM
)
add_dependencies(serval_c serval_c_static_deps)

# On multi-config generators, detect ambiguous archive-keyed sidecar destinations
# at end-of-directory configure (after all target properties settle): if two configs
# share the same wrapper basename (in the same archive dir or install libdir) while
# linking different core archive basenames, fail loudly rather than clobbering.
if(_serval_c_is_multi_config)
    # Resolve per-config generator expressions ($<CONFIG>, $<UPPER/LOWER_CASE:$<CONFIG>>,
    # $<CONFIG:name>, and arbitrarily nested innermost $<IF:0/1,t,f>) cleanly (P1-B5 / R2-P1-2).
    function(_serval_c_eval_config_genex expr cfg out_var)
        string(TOUPPER "${cfg}" _ucfg)
        string(TOLOWER "${cfg}" _lcfg)
        set(_val "${expr}")
        string(REPLACE "$<UPPER_CASE:$<CONFIG>>" "${_ucfg}" _val "${_val}")
        string(REPLACE "$<LOWER_CASE:$<CONFIG>>" "${_lcfg}" _val "${_val}")
        string(REPLACE "$<CONFIG>" "${cfg}" _val "${_val}")
        set(_guard 0)
        while(_val MATCHES "\\$<CONFIG:([^<>]+)>" AND _guard LESS 32)
            math(EXPR _guard "${_guard} + 1")
            set(_full_match "${CMAKE_MATCH_0}")
            string(REPLACE "," ";" _cfg_list "${CMAKE_MATCH_1}")
            set(_matched "0")
            foreach(_cand IN LISTS _cfg_list)
                string(TOUPPER "${_cand}" _cand_uc)
                if(_cand_uc STREQUAL _ucfg)
                    set(_matched "1")
                    break()
                endif()
            endforeach()
            string(REPLACE "${_full_match}" "${_matched}" _val "${_val}")
        endwhile()
        set(_guard 0)
        while(_val MATCHES "\\$<IF:([01]),([^,<>]*),([^,<>]*)>" AND _guard LESS 32)
            math(EXPR _guard "${_guard} + 1")
            set(_full_match "${CMAKE_MATCH_0}")
            if(CMAKE_MATCH_1 STREQUAL "1")
                set(_branch "${CMAKE_MATCH_2}")
            else()
                set(_branch "${CMAKE_MATCH_3}")
            endif()
            string(REPLACE "${_full_match}" "${_branch}" _val "${_val}")
        endwhile()
        set(${out_var} "${_val}" PARENT_SCOPE)
    endfunction()

    function(_serval_c_resolve_archive_basename tgt cfg out_var)
        string(TOUPPER "${cfg}" _ucfg)
        set(_base "${tgt}")
        foreach(_prop ARCHIVE_OUTPUT_NAME_${_ucfg} ARCHIVE_OUTPUT_NAME OUTPUT_NAME_${_ucfg} OUTPUT_NAME)
            get_property(_prop_set TARGET ${tgt} PROPERTY ${_prop} SET)
            if(_prop_set)
                get_target_property(_val ${tgt} ${_prop})
                if(NOT _val STREQUAL "")
                    set(_base "${_val}")
                    break()
                endif()
            endif()
        endforeach()
        _serval_c_eval_config_genex("${_base}" "${cfg}" _base)
        set(_pfx "")
        get_property(_pfx_set TARGET ${tgt} PROPERTY ${_ucfg}_POSTFIX SET)
        if(_pfx_set)
            get_target_property(_pfx ${tgt} ${_ucfg}_POSTFIX)
        endif()
        set(${out_var} "${_base}${_pfx}" PARENT_SCOPE)
    endfunction()

    function(_serval_c_resolve_archive_dir tgt cfg default_bin_dir out_var)
        string(TOUPPER "${cfg}" _ucfg)
        get_target_property(_tgt_bin_dir ${tgt} BINARY_DIR)
        if(NOT _tgt_bin_dir)
            set(_tgt_bin_dir "${default_bin_dir}")
        endif()
        get_target_property(_dir_cfg ${tgt} ARCHIVE_OUTPUT_DIRECTORY_${_ucfg})
        if(_dir_cfg)
            set(_dir_eval "${_dir_cfg}")
        else()
            get_target_property(_dir ${tgt} ARCHIVE_OUTPUT_DIRECTORY)
            if(_dir)
                if(_dir MATCHES "\\$<")
                    set(_dir_eval "${_dir}")
                else()
                    set(_dir_eval "${_dir}/${cfg}")
                endif()
            else()
                set(_dir_eval "${_tgt_bin_dir}/${cfg}")
            endif()
        endif()
        _serval_c_eval_config_genex("${_dir_eval}" "${cfg}" _dir_eval)
        if(NOT _dir_eval MATCHES "\\$<")
            if(NOT IS_ABSOLUTE "${_dir_eval}")
                set(_dir_eval "${_tgt_bin_dir}/${_dir_eval}")
            endif()
            cmake_path(NORMAL_PATH _dir_eval)
        endif()
        set(${out_var} "${_dir_eval}" PARENT_SCOPE)
    endfunction()

    function(_serval_c_check_sidecar_collisions install_enabled default_bin_dir)
        set(_cfgs ${CMAKE_CONFIGURATION_TYPES})
        list(LENGTH _cfgs _n_cfgs)
        if(_n_cfgs LESS 2)
            return()
        endif()
        set(_seen_cfgs "")
        set(_seen_wbase "")
        set(_seen_cbase "")
        set(_seen_wdir "")
        foreach(_cfg IN LISTS _cfgs)
            _serval_c_resolve_archive_basename(serval_c "${_cfg}" _wb)
            _serval_c_resolve_archive_basename(cheetah_rateless "${_cfg}" _cb)
            _serval_c_resolve_archive_dir(serval_c "${_cfg}" "${default_bin_dir}" _wd)
            list(LENGTH _seen_cfgs _n_prev)
            if(_n_prev GREATER 0)
                math(EXPR _last_i "${_n_prev} - 1")
                foreach(_i RANGE 0 ${_last_i})
                    list(GET _seen_cfgs ${_i} _pcfg)
                    list(GET _seen_wbase ${_i} _pwb)
                    list(GET _seen_cbase ${_i} _pcb)
                    list(GET _seen_wdir ${_i} _pwd)
                    if(_wb STREQUAL _pwb AND NOT _cb STREQUAL _pcb)
                        if(install_enabled)
                            message(FATAL_ERROR
                                "Ambiguous installed static sidecar `${_wb}_static_deps.txt` across "
                                "multi-config configurations `${_pcfg}` (core `${_pcb}`) and `${_cfg}` "
                                "(core `${_cb}`). Assign a distinct per-config postfix or output name to `serval_c`.")
                        elseif(_wd STREQUAL _pwd)
                            message(FATAL_ERROR
                                "Ambiguous build-tree static sidecar `${_wd}/${_wb}_static_deps.txt` across "
                                "multi-config configurations `${_pcfg}` (core `${_pcb}`) and `${_cfg}` "
                                "(core `${_cb}`). Use distinct per-config archive directories or a distinct "
                                "per-config postfix on `serval_c`.")
                        endif()
                    endif()
                endforeach()
            endif()
            list(APPEND _seen_cfgs "${_cfg}")
            list(APPEND _seen_wbase "${_wb}")
            list(APPEND _seen_cbase "${_cb}")
            list(APPEND _seen_wdir "${_wd}")
        endforeach()
    endfunction()

    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _serval_c_check_sidecar_collisions
        "${CHEETAH_RATELESS_INSTALL}" "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# ============================================================================
# Install Targets & pkg-config (Integrated into servalTargets Export Set)
# Note: include/serval/serval_c.h is installed by CMakeLists.txt (PATTERN "*.h").
# ============================================================================
if(CHEETAH_RATELESS_INSTALL)
    install(TARGETS serval_c serval_shared
        EXPORT servalTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(FILES "${_serval_c_static_deps_gen}"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
    if(NOT _serval_c_is_multi_config)
        install(FILES "${_serval_c_static_deps_gen}"
            DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RENAME serval_c_static_deps.txt
        )
    endif()

    _serval_c_pc_escape("${CMAKE_INSTALL_LIBDIR}" _serval_c_libdir_esc)
    _serval_c_pc_escape("${CMAKE_INSTALL_INCLUDEDIR}" _serval_c_incdir_esc)
    set(_serval_c_pc_needs_install_prefix_patch FALSE)

    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
            _serval_c_pc_escape("${CMAKE_INSTALL_PREFIX}" _serval_c_pc_prefix)
        else()
            # Mixed absolute LIBDIR + relative INCLUDEDIR: render from an immutable
            # per-config template at `cmake --install [--prefix ...]` time so even
            # CMAKE_INSTALL_MODE=SYMLINK never mutates build-tree templates.
            set(_serval_c_pc_prefix "@SERVAL_C_EFFECTIVE_INSTALL_PREFIX@")
            set(_serval_c_pc_needs_install_prefix_patch TRUE)
        endif()
        set(_serval_c_pc_libdir "${_serval_c_libdir_esc}")
    else()
        set(_serval_c_libdir_norm "${CMAKE_INSTALL_LIBDIR}")
        cmake_path(NORMAL_PATH _serval_c_libdir_norm)
        if(_serval_c_libdir_norm MATCHES "^\\.\\.(/|$)")
            # Parent-relative LIBDIR (e.g. ../lib) escapes CMAKE_INSTALL_PREFIX, so
            # ${pcfiledir} cannot reconstruct the prefix leaf name; stamp the effective
            # install prefix at `cmake --install [--prefix ...]` time instead.
            set(_serval_c_pc_prefix "@SERVAL_C_EFFECTIVE_INSTALL_PREFIX@")
            set(_serval_c_pc_needs_install_prefix_patch TRUE)
        else()
            if(_serval_c_libdir_norm STREQUAL "." OR _serval_c_libdir_norm STREQUAL "")
                set(_serval_c_pc_rel "..")
            else()
                file(RELATIVE_PATH _serval_c_pc_rel "/${_serval_c_libdir_norm}/pkgconfig" "/")
                string(REGEX REPLACE "/$" "" _serval_c_pc_rel "${_serval_c_pc_rel}")
            endif()
            _serval_c_pc_escape("${_serval_c_pc_rel}" _serval_c_pc_rel_esc)
            set(_serval_c_pc_prefix "\${pcfiledir}/${_serval_c_pc_rel_esc}")
        endif()
        set(_serval_c_pc_libdir "\${exec_prefix}/${_serval_c_libdir_esc}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(_serval_c_pc_includedir "${_serval_c_incdir_esc}")
    else()
        set(_serval_c_pc_includedir "\${prefix}/${_serval_c_incdir_esc}")
    endif()

    set(_serval_c_shared_lname "$<TARGET_LINKER_FILE_BASE_NAME:serval_shared>")
    set(_serval_c_static_lname "$<TARGET_LINKER_FILE_BASE_NAME:serval_c>")
    set(_serval_c_core_lname "$<TARGET_LINKER_FILE_BASE_NAME:cheetah_rateless>")

    if(_serval_c_pc_sys_libs_private)
        set(_serval_c_pc_libs_private "-l${_serval_c_core_lname} ${_serval_c_pc_sys_libs_private}")
        set(_serval_c_pc_win_static_libs "-L\${libdir} -l${_serval_c_static_lname} -l${_serval_c_core_lname} ${_serval_c_pc_sys_libs_private}")
    else()
        set(_serval_c_pc_libs_private "-l${_serval_c_core_lname}")
        set(_serval_c_pc_win_static_libs "-L\${libdir} -l${_serval_c_static_lname} -l${_serval_c_core_lname}")
    endif()

    set(_serval_c_pc_content "prefix=${_serval_c_pc_prefix}
exec_prefix=\${prefix}
libdir=${_serval_c_pc_libdir}
includedir=${_serval_c_pc_includedir}

Name: serval_c
Description: Serval C99/C11 FFI (Horizon-Free Fountain and Causal Sliding-Window FEC)
Version: ${PROJECT_VERSION}
URL: https://github.com/catid/serval
Libs: -L\${libdir} -l${_serval_c_shared_lname}
Libs.private: ${_serval_c_pc_libs_private}
Cflags: -I\${includedir}
")
    set(_serval_c_static_pc_content "prefix=${_serval_c_pc_prefix}
exec_prefix=\${prefix}
libdir=${_serval_c_pc_libdir}
includedir=${_serval_c_pc_includedir}

Name: serval_c_static
Description: Serval C99/C11 Static FFI (Windows)
Version: ${PROJECT_VERSION}
URL: https://github.com/catid/serval
Libs: ${_serval_c_pc_win_static_libs}
Cflags: -I\${includedir} -DSERVAL_C_STATIC
")

    function(_serval_c_resolve_linker_basename tgt cfg out_var)
        get_target_property(_ttype ${tgt} TYPE)
        string(TOUPPER "${cfg}" _ucfg)
        set(_props "")
        if(_ttype STREQUAL "SHARED_LIBRARY" AND NOT WIN32)
            if(NOT _ucfg STREQUAL "")
                list(APPEND _props "LIBRARY_OUTPUT_NAME_${_ucfg}")
            endif()
            list(APPEND _props "LIBRARY_OUTPUT_NAME")
            if(NOT _ucfg STREQUAL "")
                list(APPEND _props "OUTPUT_NAME_${_ucfg}")
            endif()
            list(APPEND _props "OUTPUT_NAME")
        else()
            if(NOT _ucfg STREQUAL "")
                list(APPEND _props "ARCHIVE_OUTPUT_NAME_${_ucfg}")
            endif()
            list(APPEND _props "ARCHIVE_OUTPUT_NAME")
            if(NOT _ucfg STREQUAL "")
                list(APPEND _props "OUTPUT_NAME_${_ucfg}")
            endif()
            list(APPEND _props "OUTPUT_NAME")
        endif()
        set(_base "${tgt}")
        foreach(_prop IN LISTS _props)
            get_property(_prop_set TARGET ${tgt} PROPERTY ${_prop} SET)
            if(_prop_set)
                get_target_property(_val ${tgt} ${_prop})
                if(NOT _val STREQUAL "")
                    set(_base "${_val}")
                    break()
                endif()
            endif()
        endforeach()
        set(_pfx "")
        if(NOT _ucfg STREQUAL "")
            get_property(_pfx_set TARGET ${tgt} PROPERTY ${_ucfg}_POSTFIX SET)
            if(_pfx_set)
                get_target_property(_pfx ${tgt} ${_ucfg}_POSTFIX)
            endif()
        endif()
        set(${out_var} "${_base}${_pfx}" PARENT_SCOPE)
    endfunction()

    function(_serval_c_validate_pc_library_names)
        get_property(_is_mc GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        if(_is_mc)
            set(_cfgs ${CMAKE_CONFIGURATION_TYPES})
        elseif(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
            set(_cfgs "${CMAKE_BUILD_TYPE}")
        else()
            set(_cfgs "")
        endif()
        foreach(_tgt serval_shared serval_c cheetah_rateless)
            if(NOT _cfgs)
                _serval_c_resolve_linker_basename(${_tgt} "" _lname)
                if(_lname MATCHES "[ \t\r\n;#\"'\\\\]" OR (NOT _lname MATCHES "\\$<" AND _lname MATCHES "\\$"))
                    message(FATAL_ERROR
                        "Installed target '${_tgt}' has pkg-config linker basename '${_lname}' "
                        "containing whitespace or pkg-config metacharacters, which cannot be safely "
                        "emitted in -l<name>.")
                endif()
            else()
                foreach(_cfg IN LISTS _cfgs)
                    _serval_c_resolve_linker_basename(${_tgt} "${_cfg}" _lname)
                    if(_lname MATCHES "[ \t\r\n;#\"'\\\\]" OR (NOT _lname MATCHES "\\$<" AND _lname MATCHES "\\$"))
                        message(FATAL_ERROR
                            "Installed target '${_tgt}' (config '${_cfg}') has pkg-config linker "
                            "basename '${_lname}' containing whitespace or pkg-config metacharacters, "
                            "which cannot be safely emitted in -l<name>.")
                    endif()
                endforeach()
            endif()
        endforeach()
    endfunction()

    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _serval_c_validate_pc_library_names)

    # Normalize install libdir and bind paths via CMake bracket literals inside generated
    # install scripts so Windows backslashes (e.g. C:\serval\lib), quotes, or ${...} never
    # trigger CMake parse/escape errors (R2-P1-3).
    file(TO_CMAKE_PATH "${CMAKE_INSTALL_LIBDIR}" _serval_c_libdir_cmake)
    file(TO_CMAKE_PATH "${CMAKE_CURRENT_BINARY_DIR}" _serval_c_bin_dir_cmake)

    if(_serval_c_pc_needs_install_prefix_patch)
        # Render from a $<CONFIG>-selected immutable template into a prefix-hashed
        # staging file, then install via file(INSTALL) so CMake records the installed
        # .pc file in install_manifest.txt and honors DESTDIR/SYMLINK safely.
        set(_serval_c_pc_tmpl "${_serval_c_bin_dir_cmake}/serval_c_$<CONFIG>.pc.in")
        file(GENERATE
            OUTPUT "${_serval_c_pc_tmpl}"
            CONTENT "${_serval_c_pc_content}"
            NEWLINE_STYLE LF
        )
        set(_serval_c_pc_install_script "${CMAKE_CURRENT_BINARY_DIR}/serval_c_pc_install_$<CONFIG>.cmake")
        file(GENERATE
            OUTPUT "${_serval_c_pc_install_script}"
            CONTENT "set(_serval_inst_libdir [===[${_serval_c_libdir_cmake}]===])
set(_serval_stage_base [===[${_serval_c_bin_dir_cmake}/_pc_stage_$<CONFIG>]===])
set(_serval_tmpl_path [===[${_serval_c_pc_tmpl}]===])
file(READ \"\${_serval_tmpl_path}\" _pc_txt)
string(REPLACE \" \" \"\\\\ \" _serval_eff_prefix \"\${CMAKE_INSTALL_PREFIX}\")
string(REPLACE \"#\" \"\\\\#\" _serval_eff_prefix \"\${_serval_eff_prefix}\")
string(REPLACE \"@SERVAL_C_EFFECTIVE_INSTALL_PREFIX@\" \"\${_serval_eff_prefix}\" _pc_txt \"\${_pc_txt}\")
string(SHA256 _pfx_sha \"\${CMAKE_INSTALL_PREFIX}\")
string(SUBSTRING \"\${_pfx_sha}\" 0 12 _pfx_hash)
set(_stage_dir \"\${_serval_stage_base}_\${_pfx_hash}\")
file(MAKE_DIRECTORY \"\${_stage_dir}\")
set(_stage_file \"\${_stage_dir}/serval_c.pc\")
set(_need_write TRUE)
if(EXISTS \"\${_stage_file}\")
    file(READ \"\${_stage_file}\" _old_txt)
    if(_old_txt STREQUAL _pc_txt)
        set(_need_write FALSE)
    endif()
endif()
if(_need_write)
    file(WRITE \"\${_stage_file}\" \"\${_pc_txt}\")
endif()
if(IS_ABSOLUTE \"\${_serval_inst_libdir}\")
    set(_dest_dir \"\${_serval_inst_libdir}/pkgconfig\")
else()
    set(_dest_dir \"\${CMAKE_INSTALL_PREFIX}/\${_serval_inst_libdir}/pkgconfig\")
endif()
set(_dest_file \"\$ENV{DESTDIR}\${_dest_dir}/serval_c.pc\")
if(EXISTS \"\${_dest_file}\" AND NOT IS_SYMLINK \"\${_dest_file}\")
    file(READ \"\${_dest_file}\" _dest_old_txt)
    if(NOT _dest_old_txt STREQUAL _pc_txt)
        file(REMOVE \"\${_dest_file}\")
    endif()
endif()
file(INSTALL DESTINATION \"\${_dest_dir}\" TYPE FILE FILES \"\${_stage_file}\")
"
            NEWLINE_STYLE LF
        )
        install(SCRIPT "${_serval_c_pc_install_script}")
        if(WIN32)
            set(_serval_c_static_pc_tmpl "${_serval_c_bin_dir_cmake}/serval_c_static_$<CONFIG>.pc.in")
            file(GENERATE
                OUTPUT "${_serval_c_static_pc_tmpl}"
                CONTENT "${_serval_c_static_pc_content}"
                NEWLINE_STYLE LF
            )
            set(_serval_c_static_pc_install_script "${CMAKE_CURRENT_BINARY_DIR}/serval_c_static_pc_install_$<CONFIG>.cmake")
            file(GENERATE
                OUTPUT "${_serval_c_static_pc_install_script}"
                CONTENT "set(_serval_inst_libdir [===[${_serval_c_libdir_cmake}]===])
set(_serval_stage_base [===[${_serval_c_bin_dir_cmake}/_pc_stage_$<CONFIG>]===])
set(_serval_tmpl_path [===[${_serval_c_static_pc_tmpl}]===])
file(READ \"\${_serval_tmpl_path}\" _pc_txt)
string(REPLACE \" \" \"\\\\ \" _serval_eff_prefix \"\${CMAKE_INSTALL_PREFIX}\")
string(REPLACE \"#\" \"\\\\#\" _serval_eff_prefix \"\${_serval_eff_prefix}\")
string(REPLACE \"@SERVAL_C_EFFECTIVE_INSTALL_PREFIX@\" \"\${_serval_eff_prefix}\" _pc_txt \"\${_pc_txt}\")
string(SHA256 _pfx_sha \"\${CMAKE_INSTALL_PREFIX}\")
string(SUBSTRING \"\${_pfx_sha}\" 0 12 _pfx_hash)
set(_stage_dir \"\${_serval_stage_base}_\${_pfx_hash}\")
file(MAKE_DIRECTORY \"\${_stage_dir}\")
set(_stage_file \"\${_stage_dir}/serval_c_static.pc\")
set(_need_write TRUE)
if(EXISTS \"\${_stage_file}\")
    file(READ \"\${_stage_file}\" _old_txt)
    if(_old_txt STREQUAL _pc_txt)
        set(_need_write FALSE)
    endif()
endif()
if(_need_write)
    file(WRITE \"\${_stage_file}\" \"\${_pc_txt}\")
endif()
if(IS_ABSOLUTE \"\${_serval_inst_libdir}\")
    set(_dest_dir \"\${_serval_inst_libdir}/pkgconfig\")
else()
    set(_dest_dir \"\${CMAKE_INSTALL_PREFIX}/\${_serval_inst_libdir}/pkgconfig\")
endif()
set(_dest_file \"\$ENV{DESTDIR}\${_dest_dir}/serval_c_static.pc\")
if(EXISTS \"\${_dest_file}\" AND NOT IS_SYMLINK \"\${_dest_file}\")
    file(READ \"\${_dest_file}\" _dest_old_txt)
    if(NOT _dest_old_txt STREQUAL _pc_txt)
        file(REMOVE \"\${_dest_file}\")
    endif()
endif()
file(INSTALL DESTINATION \"\${_dest_dir}\" TYPE FILE FILES \"\${_stage_file}\")
"
                NEWLINE_STYLE LF
            )
            install(SCRIPT "${_serval_c_static_pc_install_script}")
        endif()
    else()
        # Content-aware .pc install ensures sequential multi-config installs with matching
        # timestamps (e.g. Debug then Release with different postfixes) always update
        # destination metadata cleanly (P1-B8).
        set(_serval_c_pc_gen "${_serval_c_bin_dir_cmake}/_serval_c_pc_$<CONFIG>/serval_c.pc")
        file(GENERATE
            OUTPUT "${_serval_c_pc_gen}"
            CONTENT "${_serval_c_pc_content}"
            NEWLINE_STYLE LF
        )
        set(_serval_c_pc_install_script "${CMAKE_CURRENT_BINARY_DIR}/serval_c_pc_install_$<CONFIG>.cmake")
        file(GENERATE
            OUTPUT "${_serval_c_pc_install_script}"
            CONTENT "set(_serval_inst_libdir [===[${_serval_c_libdir_cmake}]===])
set(_serval_src_path [===[${_serval_c_pc_gen}]===])
file(READ \"\${_serval_src_path}\" _pc_txt)
if(IS_ABSOLUTE \"\${_serval_inst_libdir}\")
    set(_dest_dir \"\${_serval_inst_libdir}/pkgconfig\")
else()
    set(_dest_dir \"\${CMAKE_INSTALL_PREFIX}/\${_serval_inst_libdir}/pkgconfig\")
endif()
set(_dest_file \"\$ENV{DESTDIR}\${_dest_dir}/serval_c.pc\")
if(EXISTS \"\${_dest_file}\" AND NOT IS_SYMLINK \"\${_dest_file}\")
    file(READ \"\${_dest_file}\" _dest_old_txt)
    if(NOT _dest_old_txt STREQUAL _pc_txt)
        file(REMOVE \"\${_dest_file}\")
    endif()
endif()
file(INSTALL DESTINATION \"\${_dest_dir}\" TYPE FILE FILES \"\${_serval_src_path}\")
"
            NEWLINE_STYLE LF
        )
        install(SCRIPT "${_serval_c_pc_install_script}")
        if(WIN32)
            set(_serval_c_static_pc_gen "${_serval_c_bin_dir_cmake}/_serval_c_pc_$<CONFIG>/serval_c_static.pc")
            file(GENERATE
                OUTPUT "${_serval_c_static_pc_gen}"
                CONTENT "${_serval_c_static_pc_content}"
                NEWLINE_STYLE LF
            )
            set(_serval_c_static_pc_install_script "${CMAKE_CURRENT_BINARY_DIR}/serval_c_static_pc_install_$<CONFIG>.cmake")
            file(GENERATE
                OUTPUT "${_serval_c_static_pc_install_script}"
                CONTENT "set(_serval_inst_libdir [===[${_serval_c_libdir_cmake}]===])
set(_serval_src_path [===[${_serval_c_static_pc_gen}]===])
file(READ \"\${_serval_src_path}\" _pc_txt)
if(IS_ABSOLUTE \"\${_serval_inst_libdir}\")
    set(_dest_dir \"\${_serval_inst_libdir}/pkgconfig\")
else()
    set(_dest_dir \"\${CMAKE_INSTALL_PREFIX}/\${_serval_inst_libdir}/pkgconfig\")
endif()
set(_dest_file \"\$ENV{DESTDIR}\${_dest_dir}/serval_c_static.pc\")
if(EXISTS \"\${_dest_file}\" AND NOT IS_SYMLINK \"\${_dest_file}\")
    file(READ \"\${_dest_file}\" _dest_old_txt)
    if(NOT _dest_old_txt STREQUAL _pc_txt)
        file(REMOVE \"\${_dest_file}\")
    endif()
endif()
file(INSTALL DESTINATION \"\${_dest_dir}\" TYPE FILE FILES \"\${_serval_src_path}\")
"
                NEWLINE_STYLE LF
            )
            install(SCRIPT "${_serval_c_static_pc_install_script}")
        endif()
    endif()
endif()

# ============================================================================
# C++20, Whitebox & Strict C99 / C11 / Static / -fshort-enums C API Tests
# ============================================================================
if(_serval_c_build_tests)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c_api.cpp")
        message(FATAL_ERROR "Missing C API test source: ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c_api.cpp")
    endif()

    set(_serval_c_cxx_test_extra_flags "")
    if(NOT MSVC)
        list(APPEND _serval_c_cxx_test_extra_flags -Wshadow)
    endif()

    # Comma- and platform-safe build rpath for shared-library smoke executables:
    # - On known-ELF Unix targets with no comma in CMAKE_CURRENT_BINARY_DIR or any
    #   effective (generic or per-config) library/runtime output directory, use
    #   BUILD_RPATH_USE_ORIGIN so tests run directly and via CTest without absolute paths.
    # - Whenever ANY effective output directory contains a comma, or on non-ELF Unix
    #   (Apple, AIX, etc.), skip build rpath and supply the target platform's loader env.
    # - On Windows, prepend the shared target's runtime dir to PATH in CTest.
    function(_serval_c_apply_shared_test_rpath target_name)
        set(_has_comma FALSE)
        set(_dir_candidates "${CMAKE_CURRENT_BINARY_DIR}")
        set(_cfg_suffixes "" "_DEBUG" "_RELEASE" "_RELWITHDEBINFO" "_MINSIZEREL")
        if(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
            string(TOUPPER "${CMAKE_BUILD_TYPE}" _ubt)
            list(APPEND _cfg_suffixes "_${_ubt}")
        endif()
        foreach(_ct IN LISTS CMAKE_CONFIGURATION_TYPES)
            string(TOUPPER "${_ct}" _uct)
            list(APPEND _cfg_suffixes "_${_uct}")
        endforeach()
        list(REMOVE_DUPLICATES _cfg_suffixes)
        foreach(_sfx IN LISTS _cfg_suffixes)
            if(DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY${_sfx} AND NOT "${CMAKE_LIBRARY_OUTPUT_DIRECTORY${_sfx}}" STREQUAL "")
                list(APPEND _dir_candidates "${CMAKE_LIBRARY_OUTPUT_DIRECTORY${_sfx}}")
            endif()
            if(DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY${_sfx} AND NOT "${CMAKE_RUNTIME_OUTPUT_DIRECTORY${_sfx}}" STREQUAL "")
                list(APPEND _dir_candidates "${CMAKE_RUNTIME_OUTPUT_DIRECTORY${_sfx}}")
            endif()
            get_target_property(_t_lib serval_shared LIBRARY_OUTPUT_DIRECTORY${_sfx})
            if(_t_lib)
                list(APPEND _dir_candidates "${_t_lib}")
            endif()
            get_target_property(_t_run ${target_name} RUNTIME_OUTPUT_DIRECTORY${_sfx})
            if(_t_run)
                list(APPEND _dir_candidates "${_t_run}")
            endif()
        endforeach()
        foreach(_dc IN LISTS _dir_candidates)
            if(_dc MATCHES ",")
                set(_has_comma TRUE)
                break()
            endif()
        endforeach()

        if(WIN32)
            set_tests_properties(${target_name} PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:serval_shared>"
            )
        elseif(APPLE)
            if(_has_comma)
                set_target_properties(${target_name} PROPERTIES SKIP_BUILD_RPATH ON)
                set_tests_properties(${target_name} PROPERTIES
                    ENVIRONMENT_MODIFICATION "DYLD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:serval_shared>"
                )
            endif()
        elseif(UNIX)
            if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|FreeBSD|NetBSD|OpenBSD|DragonFly|SunOS|Android)$" AND NOT _has_comma)
                set_target_properties(${target_name} PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
            else()
                set_target_properties(${target_name} PROPERTIES SKIP_BUILD_RPATH ON)
                if(CMAKE_SYSTEM_NAME STREQUAL "AIX")
                    set(_loader_var "LIBPATH")
                elseif(CYGWIN)
                    set(_loader_var "PATH")
                else()
                    set(_loader_var "LD_LIBRARY_PATH")
                endif()
                set_tests_properties(${target_name} PROPERTIES
                    ENVIRONMENT_MODIFICATION "${_loader_var}=path_list_prepend:$<TARGET_FILE_DIR:serval_shared>"
                )
            endif()
        endif()
    endfunction()

    if(NOT SERVAL_STREAM_ONLY)
    # Opt-in Mode 1+2 framing unit test (StreamShortFrame F1 + StreamRelativeFrame F2 + Fountain framing)
    cheetah_rateless_add_test(test_headers tests/test_headers.cpp)

    # Shared-library C++20 adversarial test (verifies libserval.so symbol export & runtime)
    add_executable(test_c_api tests/test_c_api.cpp)
    set_target_properties(test_c_api PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_compile_options(test_c_api PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
        ${_serval_c_cxx_test_extra_flags}
    )
    target_link_libraries(test_c_api PRIVATE serval_shared Threads::Threads)
    add_test(NAME test_c_api COMMAND test_c_api)
    _serval_c_apply_shared_test_rpath(test_c_api)

    # Static-archive C++20 test (verifies libserval.a / serval_static linkage)
    add_executable(test_c_api_static tests/test_c_api.cpp)
    set_target_properties(test_c_api_static PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_compile_options(test_c_api_static PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
        ${_serval_c_cxx_test_extra_flags}
    )
    target_link_libraries(test_c_api_static PRIVATE serval_c Threads::Threads)
    add_test(NAME test_c_api_static COMMAND test_c_api_static)

    # Whitebox test executable with internal test hooks (pool failure injection,
    # dispatch observer, K=1 scratch inspection). Never compiled into libserval.so/.a!
    add_executable(test_c_api_whitebox
        tests/test_c_api.cpp
        src/serval_c.cpp
        src/serval_c_stream.cpp
        src/serval_c_fountain.cpp
    )
    set_target_properties(test_c_api_whitebox PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(test_c_api_whitebox PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_definitions(test_c_api_whitebox PRIVATE
        SERVAL_C_STATIC
        SERVAL_C_ENABLE_TEST_HOOKS
        CHEETAH_RATELESS_ENABLE_TEST_HOOKS=1
        ${CHEETAH_RATELESS_ISA_DEFINES}
    )
    target_compile_options(test_c_api_whitebox PRIVATE
        ${CHEETAH_RATELESS_COMMON_FLAGS}
        ${CHEETAH_RATELESS_BASELINE_TARGET_FLAGS}
        ${_serval_c_cxx_test_extra_flags}
    )
    target_link_libraries(test_c_api_whitebox PRIVATE cheetah_rateless Threads::Threads)
    add_test(NAME test_c_api_whitebox COMMAND test_c_api_whitebox)
    endif()

    set(_serval_c_smoke_src "${CMAKE_CURRENT_BINARY_DIR}/test_c_api_c_smoke.c")
    set(_serval_c_smoke_code "#include \"serval/serval_c.h\"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Independently spelled prototypes pinning the frozen Stream emit ABI signatures. */
typedef serval_status_t (SERVAL_CALL *serval_pin_stream_emit_fn)(
    serval_stream_encoder_t*,
    uint8_t*,
    size_t,
    serval_stream_repair_header_t*);
typedef serval_status_t (SERVAL_CALL *serval_pin_stream_emit_batch_fn)(
    serval_stream_encoder_t*,
    uint32_t,
    uint8_t* const*,
    const size_t*,
    serval_stream_repair_header_t*);
/* Independently spelled prototypes pinning the Wave-D additive C99 ABI signatures. */
typedef serval_status_t (SERVAL_CALL *serval_pin_fountain_create_ex_fn)(
    uint32_t,
    size_t,
    const serval_fountain_config_t*,
    serval_fountain_cache_policy_t,
    int,
    serval_thread_pool_t*,
    serval_fountain_encoder_t**);
typedef serval_status_t (SERVAL_CALL *serval_pin_fountain_reset_ex_fn)(
    serval_fountain_encoder_t*,
    uint32_t,
    size_t,
    const serval_fountain_config_t*,
    serval_fountain_cache_policy_t,
    int);
typedef serval_status_t (SERVAL_CALL *serval_pin_rri_create_fn)(
    const serval_fountain_encoder_t*,
    serval_random_repair_index_mode_t,
    serval_thread_pool_t*,
    void*,
    size_t,
    serval_fountain_random_repair_index_t**);
typedef serval_status_t (SERVAL_CALL *serval_pin_rri_emit_fn)(
    const serval_fountain_random_repair_index_t*,
    uint32_t,
    uint8_t*,
    size_t,
    size_t*,
    serval_thread_pool_t*,
    void*,
    size_t);
typedef serval_status_t (SERVAL_CALL *serval_pin_verify_extra_fn)(
    const serval_fountain_decoder_t*,
    uint32_t,
    const uint8_t*,
    size_t,
    int*,
    serval_thread_pool_t*,
    void*,
    size_t);
typedef serval_status_t (SERVAL_CALL *serval_pin_plan_create_fn)(
    uint32_t,
    const uint32_t*,
    uint32_t,
    const serval_fountain_config_t*,
    serval_thread_pool_t*,
    void*,
    size_t,
    serval_fountain_decode_plan_t**);
typedef serval_status_t (SERVAL_CALL *serval_pin_plan_decode_stripe_fn)(
    const serval_fountain_decode_plan_t*,
    size_t,
    const uint8_t* const*,
    const size_t*,
    uint32_t,
    uint8_t* const*,
    uint32_t,
    serval_thread_pool_t*,
    void*,
    size_t,
    serval_fountain_decode_stats_t*);
typedef serval_status_t (SERVAL_CALL *serval_pin_plan_decode_stripe_contig_fn)(
    const serval_fountain_decode_plan_t*,
    size_t,
    const uint8_t*,
    size_t,
    size_t,
    const size_t*,
    uint32_t,
    uint8_t*,
    size_t,
    size_t,
    serval_thread_pool_t*,
    void*,
    size_t,
    serval_fountain_decode_stats_t*);
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(
    _Generic(&serval_stream_encoder_emit_repair,
             serval_pin_stream_emit_fn: 1,
             default: 0),
    \"serval_stream_encoder_emit_repair ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_stream_encoder_emit_repair_batch,
             serval_pin_stream_emit_batch_fn: 1,
             default: 0),
    \"serval_stream_encoder_emit_repair_batch ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_fountain_encoder_create_ex,
             serval_pin_fountain_create_ex_fn: 1,
             default: 0),
    \"serval_fountain_encoder_create_ex ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_fountain_encoder_reset_ex,
             serval_pin_fountain_reset_ex_fn: 1,
             default: 0),
    \"serval_fountain_encoder_reset_ex ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_fountain_random_repair_index_create,
             serval_pin_rri_create_fn: 1,
             default: 0),
    \"serval_fountain_random_repair_index_create ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_fountain_random_repair_index_emit_repair,
             serval_pin_rri_emit_fn: 1,
             default: 0),
    \"serval_fountain_random_repair_index_emit_repair ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_fountain_decoder_verify_extra_packet,
             serval_pin_verify_extra_fn: 1,
             default: 0),
    \"serval_fountain_decoder_verify_extra_packet ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_fountain_decode_plan_create,
             serval_pin_plan_create_fn: 1,
             default: 0),
    \"serval_fountain_decode_plan_create ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_fountain_decode_plan_decode_stripe,
             serval_pin_plan_decode_stripe_fn: 1,
             default: 0),
    \"serval_fountain_decode_plan_decode_stripe ABI signature mismatch\");
_Static_assert(
    _Generic(&serval_fountain_decode_plan_decode_stripe_contiguous,
             serval_pin_plan_decode_stripe_contig_fn: 1,
             default: 0),
    \"serval_fountain_decode_plan_decode_stripe_contiguous ABI signature mismatch\");
#endif

static int check_abi_and_fountain(void) {
    serval_fountain_config_t cfg;
    serval_fountain_encoder_t* enc = NULL;
    serval_fountain_decoder_t* dec = NULL;
    serval_fountain_decode_stats_t stats;
    serval_fountain_packet_header_t hdr;
    serval_fountain_packet_header_t hdr2;
    uint8_t hdr_bytes[SERVAL_FOUNTAIN_HEADER_BYTES];
    const uint8_t golden_fh[SERVAL_FOUNTAIN_HEADER_BYTES] = {
        0x07u, 0x00u, 0x00u, 0x00u,
        0x7Bu, 0x00u, 0x00u, 0x00u,
        0x0Au, 0x00u, 0x00u, 0x00u,
        0x11u, 0x00u, 0x00u, 0x00u
    };
    uint8_t src[10 * 17];
    uint8_t repairs[6 * 20];
    uint8_t recovered[10 * 17];
    size_t written[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    const size_t expected_written[6] = { 17u, 17u, 20u, 20u, 20u, 20u };
    const uint32_t indices[6] = { 0u, 1u, 240u, 241u, 65536u, 100000u };
    serval_pin_stream_emit_fn pin_emit = &serval_stream_encoder_emit_repair;
    serval_pin_stream_emit_batch_fn pin_batch = &serval_stream_encoder_emit_repair_batch;
    uint32_t i;
    size_t b;
    int rc = 0;

    if (pin_emit == NULL || pin_batch == NULL) { rc = 1; goto cleanup; }
    if (serval_abi_version() != SERVAL_C_ABI_VERSION) { rc = 2; goto cleanup; }
    if (serval_version_string() == NULL || serval_version_string()[0] == '\\0') { rc = 3; goto cleanup; }
    if (serval_status_string(SERVAL_STATUS_OK) == NULL) { rc = 4; goto cleanup; }
    if (serval_tier_name(SERVAL_TIER_INVALID) == NULL) { rc = 5; goto cleanup; }
    if (serval_isa_name(serval_active_isa()) == NULL) { rc = 6; goto cleanup; }
    if (serval_active_isa_name() == NULL || serval_host_max_isa_name() == NULL) { rc = 7; goto cleanup; }
    if (serval_isa_supported(SERVAL_ISA_SCALAR) != 1) { rc = 8; goto cleanup; }
    if (serval_isa_supported(256u) != 0) { rc = 9; goto cleanup; }

    /* Fixed-width ABI checks (must hold even under -fshort-enums). */
    if (sizeof(serval_status_t) != 4u) { rc = 10; goto cleanup; }
    if (sizeof(serval_isa_t) != 4u) { rc = 11; goto cleanup; }
    if (sizeof(serval_tier_t) != 4u) { rc = 12; goto cleanup; }
    if (sizeof(serval_fountain_decode_regime_t) != 4u) { rc = 13; goto cleanup; }
    if (sizeof(serval_stream_parity_field_t) != 4u) { rc = 14; goto cleanup; }
    if (sizeof(serval_stream_chunk_schedule_t) != 4u) { rc = 15; goto cleanup; }
    if (sizeof(serval_fountain_cache_policy_t) != 4u) { rc = 100; goto cleanup; }
    if (sizeof(serval_stream_compact_frame_kind_t) != 4u) { rc = 101; goto cleanup; }
    if (sizeof(serval_stream_compact_frame_t) != 48u ||
        offsetof(serval_stream_compact_frame_t, kind) != 0u ||
        offsetof(serval_stream_compact_frame_t, reserved) != 4u ||
        offsetof(serval_stream_compact_frame_t, source_seq) != 8u ||
        offsetof(serval_stream_compact_frame_t, repair) != 16u) {
        rc = 102;
        goto cleanup;
    }

    if (sizeof(serval_fountain_config_t) != 24u ||
        offsetof(serval_fountain_config_t, direct_cauchy_max_erasures) != 0u ||
        offsetof(serval_fountain_config_t, residual_fastpath_max_erasures) != 4u ||
        offsetof(serval_fountain_config_t, dense_block_min_packets) != 8u ||
        offsetof(serval_fountain_config_t, sparse_direct_max_count) != 12u ||
        offsetof(serval_fountain_config_t, single_emit_cache_rows) != 16u ||
        offsetof(serval_fountain_config_t, num_threads) != 20u) {
        rc = 16;
        goto cleanup;
    }
    if (sizeof(serval_fountain_decode_stats_t) != 40u ||
        offsetof(serval_fountain_decode_stats_t, regime) != 0u ||
        offsetof(serval_fountain_decode_stats_t, active_tier) != 4u ||
        offsetof(serval_fountain_decode_stats_t, k) != 8u ||
        offsetof(serval_fountain_decode_stats_t, domain_t) != 12u ||
        offsetof(serval_fountain_decode_stats_t, lost_source_count) != 16u ||
        offsetof(serval_fountain_decode_stats_t, repair_used_count) != 20u ||
        offsetof(serval_fountain_decode_stats_t, dense_block_count) != 24u ||
        offsetof(serval_fountain_decode_stats_t, sparse_repair_count) != 28u ||
        offsetof(serval_fountain_decode_stats_t, max_coord) != 32u ||
        offsetof(serval_fountain_decode_stats_t, reserved) != 36u) {
        rc = 17;
        goto cleanup;
    }
    if (sizeof(serval_fountain_packet_header_t) != 16u ||
        offsetof(serval_fountain_packet_header_t, block_id) != 0u ||
        offsetof(serval_fountain_packet_header_t, packet_id) != 4u ||
        offsetof(serval_fountain_packet_header_t, k) != 8u ||
        offsetof(serval_fountain_packet_header_t, payload_bytes) != 12u) {
        rc = 18;
        goto cleanup;
    }
    if (sizeof(serval_stream_config_t) != sizeof(size_t) + 32u ||
        offsetof(serval_stream_config_t, packet_bytes) != 0u ||
        offsetof(serval_stream_config_t, window_size) != sizeof(size_t) ||
        offsetof(serval_stream_config_t, parity_field) != sizeof(size_t) + 4u ||
        offsetof(serval_stream_config_t, chunk_schedule) != sizeof(size_t) + 8u ||
        offsetof(serval_stream_config_t, max_chunk_size) != sizeof(size_t) + 12u ||
        offsetof(serval_stream_config_t, key_seed) != sizeof(size_t) + 16u ||
        offsetof(serval_stream_config_t, decoder_history_windows) != sizeof(size_t) + 20u ||
        offsetof(serval_stream_config_t, decoder_max_active_repairs) != sizeof(size_t) + 24u ||
        offsetof(serval_stream_config_t, num_threads) != sizeof(size_t) + 28u) {
        rc = 19;
        goto cleanup;
    }
    if (sizeof(serval_stream_repair_header_t) != 32u ||
        offsetof(serval_stream_repair_header_t, win_start) != 0u ||
        offsetof(serval_stream_repair_header_t, win_end_exclusive) != 8u ||
        offsetof(serval_stream_repair_header_t, repair_seq) != 16u ||
        offsetof(serval_stream_repair_header_t, repair_coord) != 24u ||
        offsetof(serval_stream_repair_header_t, flags) != 28u ||
        offsetof(serval_stream_repair_header_t, reserved) != 30u) {
        rc = 20;
        goto cleanup;
    }
    if (sizeof(serval_stream_decoder_stats_t) != 72u ||
        offsetof(serval_stream_decoder_stats_t, source_received) != 0u ||
        offsetof(serval_stream_decoder_stats_t, repairs_received) != 8u ||
        offsetof(serval_stream_decoder_stats_t, packets_recovered) != 16u ||
        offsetof(serval_stream_decoder_stats_t, stage1_chunk_cancellations) != 24u ||
        offsetof(serval_stream_decoder_stats_t, stage2_chunk_cancellations) != 32u ||
        offsetof(serval_stream_decoder_stats_t, stage3_deg1_peels) != 40u ||
        offsetof(serval_stream_decoder_stats_t, stage3_dense_cauchy_solves) != 48u ||
        offsetof(serval_stream_decoder_stats_t, stage3_staircase_pivots) != 56u ||
        offsetof(serval_stream_decoder_stats_t, singular_holds) != 64u) {
        rc = 21;
        goto cleanup;
    }

    hdr.block_id = 7u;
    hdr.packet_id = 123u;
    hdr.k = 10u;
    hdr.payload_bytes = 17u;
    if (serval_fountain_header_serialize(&hdr, hdr_bytes, sizeof(hdr_bytes)) != SERVAL_STATUS_OK) { rc = 22; goto cleanup; }
    if (memcmp(hdr_bytes, golden_fh, sizeof(golden_fh)) != 0) { rc = 23; goto cleanup; }
    if (serval_fountain_header_deserialize(hdr_bytes, sizeof(hdr_bytes), &hdr2) != SERVAL_STATUS_OK) { rc = 24; goto cleanup; }
    if (hdr2.block_id != 7u || hdr2.packet_id != 123u || hdr2.k != 10u || hdr2.payload_bytes != 17u) { rc = 25; goto cleanup; }

    for (i = 0u; i < 10u; ++i) {
        for (b = 0u; b < 17u; ++b) {
            src[i * 17u + b] = (uint8_t)(((i * 37u) ^ (b * 13u) ^ 0x5Au) & 0xFFu);
        }
    }

    serval_fountain_config_default(&cfg);
    if (serval_fountain_encoder_create(10u, 17u, &cfg, &enc) != SERVAL_STATUS_OK) { rc = 26; goto cleanup; }
    if (serval_fountain_encoder_encode_block_contiguous(enc, src, sizeof(src), 0u) != SERVAL_STATUS_OK) { rc = 27; goto cleanup; }
    if (serval_fountain_encoder_emit_repair_set_contiguous(
            enc, indices, 6u, repairs, sizeof(repairs), 0u, written) != SERVAL_STATUS_OK) {
        rc = 28;
        goto cleanup;
    }
    for (i = 0u; i < 6u; ++i) {
        if (written[i] != expected_written[i]) { rc = 29; goto cleanup; }
    }

    if (serval_fountain_decoder_create(10u, 17u, NULL, &dec) != SERVAL_STATUS_OK) { rc = 30; goto cleanup; }
    for (i = 0u; i < 4u; ++i) {
        if (serval_fountain_decoder_add_packet(dec, i, src + i * 17u, 17u) != SERVAL_STATUS_OK) { rc = 31; goto cleanup; }
    }
    for (i = 0u; i < 6u; ++i) {
        const uint32_t pid = serval_fountain_repair_packet_id(10u, indices[i]);
        if (serval_fountain_decoder_add_packet(dec, pid, repairs + i * 20u, written[i]) != SERVAL_STATUS_OK) {
            rc = 32;
            goto cleanup;
        }
    }
    if (serval_fountain_decoder_can_decode(dec) != 1) { rc = 33; goto cleanup; }
    memset(recovered, 0, sizeof(recovered));
    if (serval_fountain_decoder_decode_contiguous(dec, recovered, sizeof(recovered), 0u) != SERVAL_STATUS_OK) {
        rc = 34;
        goto cleanup;
    }
    if (memcmp(src, recovered, sizeof(src)) != 0) { rc = 35; goto cleanup; }
    if (serval_fountain_decoder_last_stats(dec, &stats) != SERVAL_STATUS_OK) { rc = 36; goto cleanup; }
    if (stats.lost_source_count != 6u || stats.repair_used_count != 6u) { rc = 37; goto cleanup; }

cleanup:
    if (dec != NULL && serval_fountain_decoder_destroy(dec) != SERVAL_STATUS_OK && rc == 0) { rc = 38; }
    if (enc != NULL && serval_fountain_encoder_destroy(enc) != SERVAL_STATUS_OK && rc == 0) { rc = 39; }
    return rc;
}

static int check_stream(void) {
    serval_stream_config_t cfg;
    serval_stream_encoder_t* enc = NULL;
    serval_stream_decoder_t* dec = NULL;
    serval_stream_repair_header_t hdrs[4];
    serval_stream_repair_header_t hdr_rt;
    uint8_t hdr_wire[SERVAL_STREAM_REPAIR_HEADER_BYTES];
    uint8_t src[32 * 19];
    uint8_t rep[4 * 20];
    uint8_t out_pkt[19];
    serval_stream_decoder_stats_t st;
    uint64_t seq;
    size_t got = 0u;
    size_t recovered_cnt = 0u;
    unsigned seen_mask = 0u;
    serval_status_t pop_st = SERVAL_STATUS_OK;
    size_t b;
    int rc = 0;

    serval_stream_config_default(&cfg);
    cfg.window_size = 32u;
    cfg.packet_bytes = 19u;
    cfg.parity_field = SERVAL_STREAM_PARITY_GF16;
    cfg.key_seed = 42u;

    if (serval_stream_repair_wire_bytes(19u, SERVAL_STREAM_PARITY_GF16) != 20u) { rc = 40; goto cleanup; }
    if (serval_stream_encoder_create(&cfg, &enc) != SERVAL_STATUS_OK) { rc = 41; goto cleanup; }
    if (serval_stream_decoder_create(&cfg, NULL, NULL, &dec) != SERVAL_STATUS_OK) { rc = 42; goto cleanup; }
    if (serval_stream_decoder_get_verify_wire_consistency(NULL) != 0 ||
        serval_stream_decoder_get_verify_wire_consistency(dec) != 0 ||
        serval_stream_decoder_set_verify_wire_consistency(NULL, (uint8_t)1u) != SERVAL_STATUS_INVALID_ARGUMENT) {
        rc = 155;
        goto cleanup;
    }
    if (serval_stream_decoder_set_verify_wire_consistency(dec, (uint8_t)1u) != SERVAL_STATUS_OK ||
        serval_stream_decoder_get_verify_wire_consistency(dec) != 1 ||
        serval_stream_decoder_set_verify_wire_consistency(dec, (uint8_t)0u) != SERVAL_STATUS_OK ||
        serval_stream_decoder_get_verify_wire_consistency(dec) != 0) {
        rc = 156;
        goto cleanup;
    }

    for (seq = 0u; seq < 32u; ++seq) {
        for (b = 0u; b < 19u; ++b) {
            src[seq * 19u + b] = (uint8_t)(((seq * 53u) ^ (b * 11u) ^ 0xA5u) & 0xFFu);
        }
        if (serval_stream_encoder_add_source_packet(enc, seq, src + seq * 19u, 19u) != SERVAL_STATUS_OK) {
            rc = 43;
            goto cleanup;
        }
        if (seq < 10u || seq >= 14u) {
            if (serval_stream_decoder_add_source_packet(dec, seq, src + seq * 19u, 19u) != SERVAL_STATUS_OK) {
                rc = 44;
                goto cleanup;
            }
        }
    }

    if (serval_stream_encoder_emit_repair_batch_contiguous(
            enc, 4u, rep, sizeof(rep), 0u, hdrs) != SERVAL_STATUS_OK) {
        rc = 45;
        goto cleanup;
    }
    if (serval_stream_repair_header_serialize(&hdrs[0], hdr_wire, sizeof(hdr_wire)) != SERVAL_STATUS_OK) {
        rc = 46;
        goto cleanup;
    }
    if (serval_stream_repair_header_deserialize(hdr_wire, sizeof(hdr_wire), &hdr_rt) != SERVAL_STATUS_OK) {
        rc = 47;
        goto cleanup;
    }
    if (hdr_rt.win_start != hdrs[0].win_start ||
        hdr_rt.win_end_exclusive != hdrs[0].win_end_exclusive ||
        hdr_rt.repair_seq != hdrs[0].repair_seq ||
        hdr_rt.repair_coord != hdrs[0].repair_coord ||
        hdr_rt.flags != hdrs[0].flags ||
        hdr_rt.reserved != hdrs[0].reserved) {
        rc = 48;
        goto cleanup;
    }

    if (serval_stream_decoder_add_repair_batch_contiguous(
            dec, hdrs, rep, sizeof(rep), 0u, 4u) != SERVAL_STATUS_OK) {
        rc = 49;
        goto cleanup;
    }
    if (serval_stream_decoder_recovered_count(dec) != 4u) { rc = 50; goto cleanup; }
    for (;;) {
        got = 999u;
        pop_st = serval_stream_decoder_pop_recovered(dec, &seq, out_pkt, sizeof(out_pkt), &got);
        if (pop_st != SERVAL_STATUS_OK) {
            break;
        }
        if (got != 19u || seq < 10u || seq >= 14u) { rc = 51; goto cleanup; }
        if ((seen_mask & (1u << (unsigned)(seq - 10u))) != 0u) { rc = 52; goto cleanup; }
        seen_mask |= (1u << (unsigned)(seq - 10u));
        if (memcmp(out_pkt, src + seq * 19u, 19u) != 0) { rc = 53; goto cleanup; }
        ++recovered_cnt;
        if (recovered_cnt > 4u) { rc = 54; goto cleanup; }
    }
    if (pop_st != SERVAL_STATUS_NEED_MORE_PACKETS || got != 0u) { rc = 55; goto cleanup; }
    if (recovered_cnt != 4u || seen_mask != 0xFu) { rc = 56; goto cleanup; }
    if (serval_stream_decoder_stats(dec, &st) != SERVAL_STATUS_OK || st.packets_recovered != 4u) {
        rc = 57;
        goto cleanup;
    }

cleanup:
    if (dec != NULL && serval_stream_decoder_destroy(dec) != SERVAL_STATUS_OK && rc == 0) { rc = 58; }
    if (enc != NULL && serval_stream_encoder_destroy(enc) != SERVAL_STATUS_OK && rc == 0) { rc = 59; }
    return rc;
}

static int check_wave2_c99(void) {
    serval_fountain_packet_header_t fh;
    serval_fountain_packet_header_t fh_rt;
    uint8_t fbuf[SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES];
    size_t fw = 0u;
    size_t fc = 0u;
    size_t ws_full = 0u;
    size_t ws_nodfs = 0u;
    size_t ws_min = 0u;
    size_t sc_full = 0u;
    size_t sc_nodfs = 0u;
    size_t sc_min = 0u;
    serval_fountain_encoder_t* enc = NULL;
    serval_fountain_cache_policy_t pol = SERVAL_FOUNTAIN_CACHE_FULL;
    uint8_t src[10 * 17];
    uint8_t rep[20];
    size_t rep_w = 0u;
    serval_stream_repair_header_t rh;
    serval_stream_repair_header_t rh_rt;
    serval_stream_compact_frame_t frame;
    uint8_t sbuf[SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES];
    size_t sw = 0u;
    size_t sc = 0u;
    size_t i;
    int rc = 0;

    /* Mode 1 compact & session framing (11 symbols) */
    fh.block_id = 7u;
    fh.packet_id = 123u;
    fh.k = 10u;
    fh.payload_bytes = 17u;
    if (serval_fountain_header_validate(&fh) != 1) { rc = 60; goto cleanup; }
    if (serval_fountain_header_compact_size(&fh) != 5u) { rc = 61; goto cleanup; }
    if (serval_fountain_header_serialize_compact(&fh, fbuf, sizeof(fbuf), &fw) != SERVAL_STATUS_OK ||
        fw != 5u) { rc = 62; goto cleanup; }
    if (serval_fountain_header_compact_size_from_tag(fbuf[0]) != 5u) { rc = 63; goto cleanup; }
    memset(&fh_rt, 0xA5, sizeof(fh_rt));
    if (serval_fountain_header_deserialize_compact(fbuf, fw, &fh_rt, &fc) != SERVAL_STATUS_OK ||
        fc != 5u || fh_rt.block_id != 7u || fh_rt.packet_id != 123u ||
        fh_rt.k != 10u || fh_rt.payload_bytes != 17u) { rc = 64; goto cleanup; }

    if (serval_fountain_header_serialize_session_id4(&fh, fbuf, SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES) !=
        SERVAL_STATUS_OK) { rc = 65; goto cleanup; }
    memset(&fh_rt, 0xA5, sizeof(fh_rt));
    if (serval_fountain_header_deserialize_session_id4(
            fbuf, SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES, 7u, 10u, 17u, &fh_rt) != SERVAL_STATUS_OK ||
        fh_rt.block_id != 7u || fh_rt.packet_id != 123u ||
        fh_rt.k != 10u || fh_rt.payload_bytes != 17u) { rc = 66; goto cleanup; }

    if (serval_fountain_header_serialize_session_blk16_id4(
            &fh, fbuf, SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES) != SERVAL_STATUS_OK) { rc = 67; goto cleanup; }
    memset(&fh_rt, 0xA5, sizeof(fh_rt));
    if (serval_fountain_header_deserialize_session_blk16_id4(
            fbuf, SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES, 10u, 17u, &fh_rt) != SERVAL_STATUS_OK ||
        fh_rt.block_id != 7u || fh_rt.packet_id != 123u ||
        fh_rt.k != 10u || fh_rt.payload_bytes != 17u) { rc = 68; goto cleanup; }

    fh.block_id = 0x01020304u;
    if (serval_fountain_header_serialize_session_blk32_id4(
            &fh, fbuf, SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES) != SERVAL_STATUS_OK) { rc = 69; goto cleanup; }
    memset(&fh_rt, 0xA5, sizeof(fh_rt));
    if (serval_fountain_header_deserialize_session_blk32_id4(
            fbuf, SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES, 10u, 17u, &fh_rt) != SERVAL_STATUS_OK ||
        fh_rt.block_id != 0x01020304u || fh_rt.packet_id != 123u ||
        fh_rt.k != 10u || fh_rt.payload_bytes != 17u) { rc = 70; goto cleanup; }

    /* Mode 1 cache policy (5 symbols) */
    ws_full = serval_fountain_encoder_workspace_bytes_with_policy(256u, 1408u, NULL, SERVAL_FOUNTAIN_CACHE_FULL);
    ws_nodfs = serval_fountain_encoder_workspace_bytes_with_policy(256u, 1408u, NULL, SERVAL_FOUNTAIN_CACHE_NO_DFS);
    ws_min = serval_fountain_encoder_workspace_bytes_with_policy(256u, 1408u, NULL, SERVAL_FOUNTAIN_CACHE_MINIMAL);
    if (ws_min == 0u || !(ws_min < ws_nodfs && ws_nodfs < ws_full)) { rc = 71; goto cleanup; }
    sc_full = serval_fountain_encoder_emit_scratch_bytes_with_policy(256u, 1408u, 1u, SERVAL_FOUNTAIN_CACHE_FULL);
    sc_nodfs = serval_fountain_encoder_emit_scratch_bytes_with_policy(256u, 1408u, 1u, SERVAL_FOUNTAIN_CACHE_NO_DFS);
    sc_min = serval_fountain_encoder_emit_scratch_bytes_with_policy(256u, 1408u, 1u, SERVAL_FOUNTAIN_CACHE_MINIMAL);
    if (sc_full == 0u || sc_nodfs == 0u || sc_min == 0u) { rc = 72; goto cleanup; }

    for (i = 0u; i < sizeof(src); ++i) {
        src[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
    }
    if (serval_fountain_encoder_create_with_policy(
            10u, 17u, NULL, SERVAL_FOUNTAIN_CACHE_MINIMAL, &enc) != SERVAL_STATUS_OK) { rc = 73; goto cleanup; }
    if (serval_fountain_encoder_cache_policy(enc, &pol) != SERVAL_STATUS_OK ||
        pol != SERVAL_FOUNTAIN_CACHE_MINIMAL) { rc = 74; goto cleanup; }
    if (serval_fountain_encoder_encode_block_contiguous(enc, src, sizeof(src), 0u) != SERVAL_STATUS_OK) {
        rc = 75;
        goto cleanup;
    }
    if (serval_fountain_encoder_emit_repair(enc, 0u, rep, sizeof(rep), &rep_w) != SERVAL_STATUS_OK ||
        rep_w != 17u) { rc = 76; goto cleanup; }
    if (serval_fountain_encoder_reset_with_policy(
            enc, 10u, 17u, NULL, SERVAL_FOUNTAIN_CACHE_NO_DFS) != SERVAL_STATUS_OK) { rc = 77; goto cleanup; }
    if (serval_fountain_encoder_cache_policy(enc, &pol) != SERVAL_STATUS_OK ||
        pol != SERVAL_FOUNTAIN_CACHE_NO_DFS) { rc = 78; goto cleanup; }

    /* Mode 2 compact, relative & multiplexed framing (12 symbols) */
    rh.win_start = 100u;
    rh.win_end_exclusive = 132u;
    rh.repair_seq = 55u;
    rh.repair_coord = 0x8003u;
    rh.flags = 0u;
    rh.reserved = 0u;
    if (serval_stream_repair_header_is_canonical_anchored(&rh) != 1) { rc = 79; goto cleanup; }
    if (serval_stream_repair_header_compact_size(&rh) != SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES) {
        rc = 80;
        goto cleanup;
    }
    if (serval_stream_repair_header_serialize_compact(&rh, sbuf, sizeof(sbuf), &sw) != SERVAL_STATUS_OK ||
        sw != 8u) { rc = 81; goto cleanup; }
    memset(&rh_rt, 0xA5, sizeof(rh_rt));
    if (serval_stream_repair_header_deserialize_compact(sbuf, sw, &rh_rt, &sc) != SERVAL_STATUS_OK ||
        sc != 8u || rh_rt.win_start != 100u || rh_rt.win_end_exclusive != 132u ||
        rh_rt.repair_seq != 0u || rh_rt.repair_coord != 0x8003u ||
        rh_rt.flags != 0u || rh_rt.reserved != 0u) { rc = 82; goto cleanup; }

    if (serval_stream_repair_header_relative_size(&rh) != SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES) {
        rc = 83;
        goto cleanup;
    }
    if (serval_stream_repair_header_serialize_relative(&rh, sbuf, sizeof(sbuf), &sw) != SERVAL_STATUS_OK ||
        sw != 6u) { rc = 84; goto cleanup; }
    memset(&rh_rt, 0xA5, sizeof(rh_rt));
    if (serval_stream_repair_header_deserialize_relative(sbuf, sw, 50u, 200u, &rh_rt, &sc) != SERVAL_STATUS_OK ||
        sc != 6u || rh_rt.win_start != 100u || rh_rt.win_end_exclusive != 132u ||
        rh_rt.repair_seq != 0u || rh_rt.repair_coord != 0x8003u ||
        rh_rt.flags != 0u || rh_rt.reserved != 0u) { rc = 85; goto cleanup; }

    if (serval_stream_compact_frame_source_size(1234u) != SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES) {
        rc = 86;
        goto cleanup;
    }
    if (serval_stream_compact_frame_serialize_source(1234u, sbuf, sizeof(sbuf), &sw) != SERVAL_STATUS_OK ||
        sw != 5u) { rc = 87; goto cleanup; }
    if (serval_stream_compact_frame_size_from_prefix(sbuf, sw) != 5u) { rc = 88; goto cleanup; }
    memset(&frame, 0xA5, sizeof(frame));
    if (serval_stream_compact_frame_deserialize(sbuf, sw, &frame, &sc) != SERVAL_STATUS_OK ||
        sc != 5u || frame.kind != SERVAL_STREAM_FRAME_SOURCE ||
        frame.reserved != 0u || frame.source_seq != 1234u ||
        frame.repair.win_start != 0u || frame.repair.win_end_exclusive != 0u ||
        frame.repair.repair_seq != 0u || frame.repair.repair_coord != 0u ||
        frame.repair.flags != 0u || frame.repair.reserved != 0u) {
        rc = 89;
        goto cleanup;
    }

    if (serval_stream_compact_frame_serialize_repair(&rh, sbuf, sizeof(sbuf), &sw) != SERVAL_STATUS_OK ||
        sw != 8u) { rc = 90; goto cleanup; }
    if (serval_stream_compact_frame_size_from_prefix(sbuf, sw) != 8u) { rc = 91; goto cleanup; }
    memset(&frame, 0xA5, sizeof(frame));
    if (serval_stream_compact_frame_deserialize(sbuf, sw, &frame, &sc) != SERVAL_STATUS_OK ||
        sc != 8u || frame.kind != SERVAL_STREAM_FRAME_REPAIR ||
        frame.reserved != 0u || frame.source_seq != 0u ||
        frame.repair.win_start != 100u ||
        frame.repair.win_end_exclusive != 132u || frame.repair.repair_coord != 0x8003u ||
        frame.repair.repair_seq != 0u || frame.repair.flags != 0u || frame.repair.reserved != 0u) {
        rc = 92;
        goto cleanup;
    }

cleanup:
    if (enc != NULL && serval_fountain_encoder_destroy(enc) != SERVAL_STATUS_OK && rc == 0) { rc = 93; }
    return rc;
}

static int check_wave_b3d_c99(void) {
    serval_thread_pool_t* pool = NULL;
    serval_fountain_encoder_t* fenc = NULL;
    serval_fountain_decoder_t* fdec = NULL;
    serval_stream_encoder_t* senc = NULL;
    serval_stream_decoder_t* sdec = NULL;
    serval_fountain_config_t fcfg;
    serval_stream_config_t scfg;
    uint8_t src[10 * 17];
    uint8_t rep1[20];
    uint8_t rep_batch[4 * 20];
    uint8_t rep_set[4 * 20];
    uint8_t rx_buf[10 * 20];
    uint8_t out_buf[10 * 17];
    uint8_t* batch_ptrs[4];
    uint8_t* set_ptrs[4];
    const uint8_t* rx_ptrs[10];
    uint8_t* out_ptrs[10];
    size_t out_caps[4] = { 20u, 20u, 20u, 20u };
    size_t lens[4] = { 0u, 0u, 0u, 0u };
    uint32_t pids[10];
    const uint32_t set_idxs[4] = { 0u, 1u, 240u, 241u };
    serval_fountain_decode_stats_t dstats;
    uint8_t* scratch = NULL;
    size_t sc_single = 0u;
    size_t sc_batch = 0u;
    size_t sc_set = 0u;
    size_t sc_dec = 0u;
    size_t sc_max = 0u;
    size_t written = 0u;
    size_t b;
    uint32_t i;
    int rc = 0;

    if (serval_thread_pool_create(2u, &pool) != SERVAL_STATUS_OK ||
        serval_thread_pool_num_threads(pool) != 2u) { rc = 110; goto cleanup; }

    serval_fountain_config_default(&fcfg);
    fcfg.num_threads = 1u;
    if (serval_fountain_encoder_create_with_pool(
            10u, 17u, &fcfg, SERVAL_FOUNTAIN_CACHE_MINIMAL, pool, &fenc) != SERVAL_STATUS_OK ||
        serval_fountain_encoder_num_threads(fenc) != 2u) { rc = 111; goto cleanup; }
    if (serval_fountain_decoder_create_with_pool(10u, 17u, &fcfg, pool, &fdec) != SERVAL_STATUS_OK ||
        serval_fountain_decoder_num_threads(fdec) != 2u) { rc = 112; goto cleanup; }

    serval_stream_config_default(&scfg);
    scfg.window_size = 32u;
    scfg.packet_bytes = 19u;
    scfg.num_threads = 1u;
    if (serval_stream_encoder_create_with_pool(&scfg, pool, &senc) != SERVAL_STATUS_OK ||
        serval_stream_encoder_num_threads(senc) != 2u) { rc = 113; goto cleanup; }
    if (serval_stream_decoder_create_with_pool(&scfg, NULL, NULL, pool, &sdec) != SERVAL_STATUS_OK ||
        serval_stream_decoder_num_threads(sdec) != 2u) { rc = 114; goto cleanup; }

    for (b = 0u; b < sizeof(src); ++b) {
        src[b] = (uint8_t)((b * 41u + 13u) & 0xFFu);
    }
    if (serval_fountain_encoder_encode_block_contiguous(fenc, src, sizeof(src), 0u) != SERVAL_STATUS_OK) {
        rc = 115;
        goto cleanup;
    }

    sc_single = serval_fountain_encoder_const_emit_scratch_bytes(10u, 17u, 1u);
    sc_batch = serval_fountain_encoder_const_emit_batch_scratch_bytes(10u, 17u, 4u, 2u);
    sc_set = serval_fountain_encoder_const_emit_set_scratch_bytes(10u, 17u, 4u, 2u);
    sc_dec = serval_fountain_decode_block_scratch_bytes(10u, 17u, 10u, &fcfg, 2u);
    if (sc_single == 0u || sc_batch == 0u || sc_set == 0u || sc_dec == 0u) { rc = 116; goto cleanup; }
    sc_max = sc_single;
    if (sc_batch > sc_max) sc_max = sc_batch;
    if (sc_set > sc_max) sc_max = sc_set;
    if (sc_dec > sc_max) sc_max = sc_dec;
    scratch = (uint8_t*)malloc(sc_max + 1u);
    if (scratch == NULL) { rc = 117; goto cleanup; }

    if (serval_fountain_encoder_emit_repair_const(
            fenc, 0u, rep1, sizeof(rep1), &written, scratch + 1u, sc_single) != SERVAL_STATUS_OK ||
        written != 17u) { rc = 118; goto cleanup; }

    for (i = 0u; i < 4u; ++i) {
        batch_ptrs[i] = rep_batch + i * 20u;
        set_ptrs[i] = rep_set + i * 20u;
    }
    if (serval_fountain_encoder_emit_repair_batch_const(
            fenc, 0u, 4u, batch_ptrs, out_caps, lens, pool, scratch + 1u, sc_batch) != SERVAL_STATUS_OK ||
        memcmp(rep1, rep_batch, 17u) != 0) { rc = 119; goto cleanup; }
    if (serval_fountain_encoder_emit_repair_batch_contiguous_const(
            fenc, 0u, 4u, rep_batch, sizeof(rep_batch), 20u, lens, pool, scratch + 1u, sc_batch) !=
            SERVAL_STATUS_OK ||
        memcmp(rep1, rep_batch, 17u) != 0) { rc = 120; goto cleanup; }
    if (serval_fountain_encoder_emit_repair_set_const(
            fenc, set_idxs, 4u, set_ptrs, out_caps, lens, pool, scratch + 1u, sc_set) != SERVAL_STATUS_OK ||
        lens[2] != 20u) { rc = 121; goto cleanup; }
    if (serval_fountain_encoder_emit_repair_set_contiguous_const(
            fenc, set_idxs, 4u, rep_set, sizeof(rep_set), 20u, lens, pool, scratch + 1u, sc_set) !=
            SERVAL_STATUS_OK ||
        lens[3] != 20u) { rc = 122; goto cleanup; }

    /* Stateless zero-copy block decode (both pointer-form and contiguous-form). */
    for (i = 0u; i < 6u; ++i) {
        pids[i] = i + 4u;
        memcpy(rx_buf + i * 20u, src + (i + 4u) * 17u, 17u);
        rx_ptrs[i] = rx_buf + i * 20u;
    }
    for (i = 0u; i < 4u; ++i) {
        pids[6u + i] = serval_fountain_repair_packet_id(10u, set_idxs[i]);
        memcpy(rx_buf + (6u + i) * 20u, rep_set + i * 20u, lens[i]);
        rx_ptrs[6u + i] = rx_buf + (6u + i) * 20u;
    }
    for (i = 0u; i < 10u; ++i) {
        out_ptrs[i] = out_buf + i * 17u;
    }
    memset(out_buf, 0, sizeof(out_buf));
    memset(&dstats, 0xCC, sizeof(dstats));
    if (serval_fountain_decode_block(
            10u, 17u, &fcfg, pids, rx_ptrs, NULL, 10u, out_ptrs, 10u,
            pool, scratch + 1u, sc_dec, &dstats) != SERVAL_STATUS_OK ||
        memcmp(src, out_buf, sizeof(src)) != 0 ||
        dstats.lost_source_count != 4u || dstats.reserved != 0u) { rc = 123; goto cleanup; }

    memset(out_buf, 0, sizeof(out_buf));
    memset(&dstats, 0xCC, sizeof(dstats));
    if (serval_fountain_decode_block_contiguous(
            10u, 17u, &fcfg, pids, rx_buf, sizeof(rx_buf), 20u, NULL, 10u,
            out_buf, sizeof(out_buf), 17u, pool, scratch + 1u, sc_dec, &dstats) != SERVAL_STATUS_OK ||
        memcmp(src, out_buf, sizeof(src)) != 0 ||
        dstats.lost_source_count != 4u || dstats.reserved != 0u) { rc = 124; goto cleanup; }

cleanup:
    free(scratch);
    if (sdec != NULL && serval_stream_decoder_destroy(sdec) != SERVAL_STATUS_OK && rc == 0) { rc = 125; }
    if (senc != NULL && serval_stream_encoder_destroy(senc) != SERVAL_STATUS_OK && rc == 0) { rc = 126; }
    if (fdec != NULL && serval_fountain_decoder_destroy(fdec) != SERVAL_STATUS_OK && rc == 0) { rc = 127; }
    if (fenc != NULL && serval_fountain_encoder_destroy(fenc) != SERVAL_STATUS_OK && rc == 0) { rc = 128; }
    if (pool != NULL && serval_thread_pool_destroy(pool) != SERVAL_STATUS_OK && rc == 0) { rc = 129; }
    return rc;
}

static int check_wave_c25_framing_c99(void) {
    uint8_t buf[SERVAL_STREAM_FRAME_SHORT_MAX_BYTES];
    serval_stream_repair_header_t rh;
    serval_stream_compact_frame_t frame;
    size_t w = 0u;
    size_t c = 0u;

    /* Pin all 11 Wave C-2.5 framing macro constants in pure C99 */
    if (SERVAL_STREAM_FRAME_SHORT_MIN_BYTES != 2u ||
        SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES != 6u ||
        SERVAL_STREAM_FRAME_SHORT_MAX_BYTES != 14u ||
        SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW != 256u ||
        SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES != 2u ||
        SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES != 2u ||
        SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES != 5u ||
        SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES != 6u ||
        SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES != 7u ||
        SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES != 7u ||
        SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN != UINT64_C(32768)) { return 129; }

    /* F1 StreamShortFrame: 2 B source (0xC4) + 6 B short GF16 repair (0xC7) */
    if (serval_stream_short_frame_source_size(42u) != SERVAL_STREAM_FRAME_SHORT_MIN_BYTES) { return 130; }
    if (serval_stream_short_frame_serialize_source(42u, buf, sizeof(buf), &w) != SERVAL_STATUS_OK ||
        w != 2u || buf[0] != 0xC4u || buf[1] != 42u) { return 131; }
    if (serval_stream_short_frame_size_from_prefix(buf, 1u) != 2u) { return 132; }
    memset(&frame, 0xA5, sizeof(frame));
    if (serval_stream_short_frame_deserialize(buf, w, &frame, &c) != SERVAL_STATUS_OK ||
        c != 2u || frame.kind != SERVAL_STREAM_FRAME_SOURCE ||
        frame.reserved != 0u || frame.source_seq != 42u) { return 133; }

    rh.win_start = 100u;
    rh.win_end_exclusive = 164u;
    rh.repair_seq = 999u;
    rh.repair_coord = 0x8003u;
    rh.flags = 0u;
    rh.reserved = 0u;
    if (serval_stream_short_frame_repair_size(&rh) != SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES) { return 134; }
    if (serval_stream_short_frame_serialize_repair(&rh, buf, sizeof(buf), &w) != SERVAL_STATUS_OK ||
        w != 6u || buf[0] != 0xC7u) { return 135; }
    if (serval_stream_short_frame_size_from_prefix(buf, 1u) != 6u) { return 136; }
    memset(&frame, 0xA5, sizeof(frame));
    if (serval_stream_short_frame_deserialize(buf, w, &frame, &c) != SERVAL_STATUS_OK ||
        c != 6u || frame.kind != SERVAL_STREAM_FRAME_REPAIR || frame.reserved != 0u ||
        frame.source_seq != 0u || frame.repair.win_start != 100u ||
        frame.repair.win_end_exclusive != 164u || frame.repair.repair_coord != 0x8003u ||
        frame.repair.repair_seq != 0u || frame.repair.flags != 0u || frame.repair.reserved != 0u) { return 137; }

    /* F2 StreamRelativeFrame: 2 B source + 5 B tiny GF16 + 6 B full GF16 + 7 B full GF32 */
    if (serval_stream_relative_frame_source_size(12345u) != SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES) { return 138; }
    if (serval_stream_relative_frame_serialize_source(12345u, buf, sizeof(buf), &w) != SERVAL_STATUS_OK ||
        w != 2u) { return 139; }
    if (serval_stream_relative_frame_size_from_prefix(buf, 1u) != 2u) { return 140; }
    memset(&frame, 0xA5, sizeof(frame));
    if (serval_stream_relative_frame_deserialize(buf, w, 12000u, 13000u, &frame, &c) != SERVAL_STATUS_OK ||
        c != 2u || frame.kind != SERVAL_STREAM_FRAME_SOURCE ||
        frame.reserved != 0u || frame.source_seq != 12345u) { return 141; }

    if (serval_stream_relative_frame_repair_size(&rh) != SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES) { return 142; }
    if (serval_stream_relative_frame_serialize_repair(&rh, buf, sizeof(buf), &w) != SERVAL_STATUS_OK ||
        w != 5u) { return 143; }
    if (serval_stream_relative_frame_size_from_prefix(buf, 1u) != 5u) { return 144; }
    memset(&frame, 0xA5, sizeof(frame));
    if (serval_stream_relative_frame_deserialize(buf, w, 50u, 200u, &frame, &c) != SERVAL_STATUS_OK ||
        c != 5u || frame.kind != SERVAL_STREAM_FRAME_REPAIR ||
        frame.repair.win_start != 100u || frame.repair.win_end_exclusive != 164u ||
        frame.repair.repair_coord != 0x8003u || frame.repair.repair_seq != 0u) { return 145; }

    /* 6 B full GF16 (W = 257) */
    rh.win_start = 32765u;
    rh.win_end_exclusive = 32765u + 257u;
    rh.repair_coord = 0xFFFFu;
    rh.flags = 0u;
    if (serval_stream_relative_frame_repair_size(&rh) != SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES) { return 146; }
    if (serval_stream_relative_frame_serialize_repair(&rh, buf, sizeof(buf), &w) != SERVAL_STATUS_OK ||
        w != 6u) { return 147; }
    if (serval_stream_relative_frame_size_from_prefix(buf, 1u) != 6u) { return 148; }
    memset(&frame, 0xA5, sizeof(frame));
    if (serval_stream_relative_frame_deserialize(buf, w, 32700u, 32900u, &frame, &c) != SERVAL_STATUS_OK ||
        c != 6u || frame.kind != SERVAL_STREAM_FRAME_REPAIR ||
        frame.repair.win_start != 32765u || frame.repair.win_end_exclusive != 32765u + 257u ||
        frame.repair.repair_coord != 0xFFFFu || frame.repair.flags != 0u ||
        frame.repair.repair_seq != 0u) { return 149; }

    /* 7 B full GF32 (W = 64) */
    rh.win_start = 32765u;
    rh.win_end_exclusive = 32765u + 64u;
    rh.repair_coord = 0x812345u;
    rh.flags = SERVAL_STREAM_REPAIR_FLAG_GF32;
    if (serval_stream_relative_frame_repair_size(&rh) != SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES) { return 150; }
    if (serval_stream_relative_frame_serialize_repair(&rh, buf, sizeof(buf), &w) != SERVAL_STATUS_OK ||
        w != 7u) { return 151; }
    if (serval_stream_relative_frame_size_from_prefix(buf, 1u) != 7u) { return 152; }
    memset(&frame, 0xA5, sizeof(frame));
    if (serval_stream_relative_frame_deserialize(buf, w, 32700u, 32900u, &frame, &c) != SERVAL_STATUS_OK ||
        c != 7u || frame.kind != SERVAL_STREAM_FRAME_REPAIR ||
        frame.repair.win_start != 32765u || frame.repair.win_end_exclusive != 32765u + 64u ||
        frame.repair.repair_coord != 0x812345u ||
        frame.repair.flags != SERVAL_STREAM_REPAIR_FLAG_GF32 ||
        frame.repair.repair_seq != 0u) { return 153; }

    /* Reject non-canonical 6 B full GF16 with win_len == 1 (80 00 00 00 00 00) */
    memset(buf, 0, sizeof(buf));
    buf[0] = 0x80u;
    if (serval_stream_relative_frame_deserialize(buf, 6u, 0u, 100u, &frame, &c) != SERVAL_STATUS_INVALID_ARGUMENT) {
        return 154;
    }
    return 0;
}

static int check_wave_d_c99(void) {
    serval_fountain_config_t cfg;
    serval_fountain_config_t plan_cfg;
    serval_pin_fountain_create_ex_fn pin_create_ex = &serval_fountain_encoder_create_ex;
    serval_pin_fountain_reset_ex_fn pin_reset_ex = &serval_fountain_encoder_reset_ex;
    serval_pin_rri_create_fn pin_rri_create = &serval_fountain_random_repair_index_create;
    serval_pin_rri_emit_fn pin_rri_emit = &serval_fountain_random_repair_index_emit_repair;
    serval_pin_verify_extra_fn pin_verify_extra = &serval_fountain_decoder_verify_extra_packet;
    serval_pin_plan_create_fn pin_plan_create = &serval_fountain_decode_plan_create;
    serval_pin_plan_decode_stripe_fn pin_plan_decode = &serval_fountain_decode_plan_decode_stripe;
    serval_pin_plan_decode_stripe_contig_fn pin_plan_decode_c = &serval_fountain_decode_plan_decode_stripe_contiguous;
    serval_thread_pool_t* pool = NULL;
    serval_fountain_encoder_t* enc_base = NULL;
    serval_fountain_encoder_t* enc_inc = NULL;
    serval_fountain_random_repair_index_t* ridx = NULL;
    serval_fountain_decoder_t* dec = NULL;
    serval_fountain_decode_plan_t* plan = NULL;
    uint8_t* scratch = NULL;
    uint8_t src[16u * 17u];
    uint8_t rep_a[20u];
    uint8_t rep_b[20u];
    uint8_t rep_idx[20u];
    uint8_t rep_extra[20u];
    uint8_t rx_buf[16u * 20u];
    const uint8_t* rx_ptrs[16u];
    uint8_t out_buf[16u * 17u];
    uint8_t* out_ptrs[16u];
    uint32_t pids[16u];
    size_t w_a = 0u, w_b = 0u, w_idx = 0u, w_ex = 0u;
    size_t ws_off = 0u, ws_on = 0u;
    size_t sc_idx_init = 0u, sc_idx_emit = 0u, sc_ver = 0u, sc_pinit = 0u, sc_pstr = 0u, sc_ptight = 0u, sc_max = 0u;
    serval_random_repair_index_mode_t qmode = SERVAL_RANDOM_REPAIR_INDEX_COMPACT;
    serval_fountain_decode_stats_t dstats;
    int consistent = 77;
    uint32_t i;
    size_t b;
    int rc = 0;

    if (pin_create_ex == NULL || pin_reset_ex == NULL || pin_rri_create == NULL ||
        pin_rri_emit == NULL || pin_verify_extra == NULL || pin_plan_create == NULL ||
        pin_plan_decode == NULL || pin_plan_decode_c == NULL) { return 159; }
    if (sizeof(serval_random_repair_index_mode_t) != 4u) { return 160; }
    if (sizeof(serval_fountain_config_t) != 24u) { return 161; }
    if (strcmp(serval_random_repair_index_mode_name(SERVAL_RANDOM_REPAIR_INDEX_BALANCED), \"Balanced\") != 0 ||
        strcmp(serval_random_repair_index_mode_name(SERVAL_RANDOM_REPAIR_INDEX_FAST), \"Fast\") != 0 ||
        strcmp(serval_random_repair_index_mode_name(SERVAL_RANDOM_REPAIR_INDEX_COMPACT), \"Compact\") != 0 ||
        strcmp(serval_random_repair_index_mode_name(99u), \"Unknown\") != 0) { return 162; }

    serval_fountain_config_default(&cfg);
    serval_fountain_config_default(&plan_cfg);
    plan_cfg.direct_cauchy_max_erasures = 0u;
    plan_cfg.residual_fastpath_max_erasures = 0u;
    plan_cfg.dense_block_min_packets = 4u;
    ws_off = serval_fountain_encoder_workspace_bytes_ex(16u, 17u, &cfg, SERVAL_FOUNTAIN_CACHE_FULL, 0);
    ws_on = serval_fountain_encoder_workspace_bytes_ex(16u, 17u, &cfg, SERVAL_FOUNTAIN_CACHE_FULL, 1);
    if (ws_off == 0u || ws_on == 0u || ws_on <= ws_off ||
        ws_off != serval_fountain_encoder_workspace_bytes_with_policy(16u, 17u, &cfg, SERVAL_FOUNTAIN_CACHE_FULL) ||
        serval_fountain_encoder_workspace_bytes_ex(16u, 17u, &cfg, SERVAL_FOUNTAIN_CACHE_FULL, 2) != 0u ||
        serval_fountain_encoder_workspace_bytes_ex(16u, 17u, &cfg, SERVAL_FOUNTAIN_CACHE_FULL, -1) != 0u) {
        return 163;
    }

    if (serval_thread_pool_create(2u, &pool) != SERVAL_STATUS_OK) { rc = 164; goto cleanup; }
    if (serval_fountain_encoder_create_ex(16u, 17u, &cfg, SERVAL_FOUNTAIN_CACHE_FULL, 0, pool, &enc_base) != SERVAL_STATUS_OK ||
        serval_fountain_encoder_incremental_epoch_rebase(enc_base) != 0) { rc = 165; goto cleanup; }
    if (serval_fountain_encoder_create_ex(16u, 17u, &cfg, SERVAL_FOUNTAIN_CACHE_FULL, 1, pool, &enc_inc) != SERVAL_STATUS_OK ||
        serval_fountain_encoder_incremental_epoch_rebase(enc_inc) != 1) { rc = 166; goto cleanup; }
    if (serval_fountain_encoder_incremental_epoch_rebase(NULL) != 0) { rc = 167; goto cleanup; }

    /* Reset preserves flag via reset_with_policy, toggles 1 -> 0 -> 1 via reset_ex */
    if (serval_fountain_encoder_reset_with_policy(enc_inc, 16u, 17u, NULL, SERVAL_FOUNTAIN_CACHE_NO_DFS) != SERVAL_STATUS_OK ||
        serval_fountain_encoder_incremental_epoch_rebase(enc_inc) != 1) { rc = 168; goto cleanup; }
    if (serval_fountain_encoder_reset_ex(enc_inc, 16u, 17u, NULL, SERVAL_FOUNTAIN_CACHE_FULL, 0) != SERVAL_STATUS_OK ||
        serval_fountain_encoder_incremental_epoch_rebase(enc_inc) != 0) { rc = 169; goto cleanup; }
    if (serval_fountain_encoder_reset_ex(enc_inc, 16u, 17u, NULL, SERVAL_FOUNTAIN_CACHE_FULL, 1) != SERVAL_STATUS_OK ||
        serval_fountain_encoder_incremental_epoch_rebase(enc_inc) != 1) { rc = 193; goto cleanup; }

    for (b = 0u; b < sizeof(src); ++b) {
        src[b] = (uint8_t)((b * 53u + 19u) & 0xFFu);
    }
    if (serval_fountain_encoder_encode_block_contiguous(enc_base, src, sizeof(src), 0u) != SERVAL_STATUS_OK ||
        serval_fountain_encoder_encode_block_contiguous(enc_inc, src, sizeof(src), 0u) != SERVAL_STATUS_OK) {
        rc = 170;
        goto cleanup;
    }

    /* F3-Alt parity at Tier 3 repair index (also reused as reference for F2-A & 7.4a BEFORE creating ridx) */
    if (serval_fountain_encoder_emit_repair(enc_base, 70000u, rep_a, sizeof(rep_a), &w_a) != SERVAL_STATUS_OK ||
        serval_fountain_encoder_emit_repair(enc_inc, 70000u, rep_b, sizeof(rep_b), &w_b) != SERVAL_STATUS_OK ||
        w_a != 20u || w_b != 20u || memcmp(rep_a, rep_b, 20u) != 0) {
        rc = 171;
        goto cleanup;
    }

    /* Build packet_ids (10 sources + 6 cross-tier repairs: 2 sparse T1 + 4 dense T3) BEFORE creating ridx */
    for (i = 0u; i < 10u; ++i) {
        pids[i] = i;
        memcpy(rx_buf + i * 20u, src + i * 17u, 17u);
        rx_ptrs[i] = rx_buf + i * 20u;
    }
    for (i = 0u; i < 6u; ++i) {
        uint32_t ridx_id = (i < 2u) ? i : (65536u + (i - 2u));
        size_t exp_w = serval_fountain_repair_wire_bytes_for_index(17u, 16u, ridx_id);
        size_t wlen = 0u;
        pids[10u + i] = serval_fountain_repair_packet_id(16u, ridx_id);
        if (serval_fountain_encoder_emit_repair(enc_base, ridx_id, rx_buf + (10u + i) * 20u, 20u, &wlen) != SERVAL_STATUS_OK ||
            wlen != exp_w) {
            rc = 172;
            goto cleanup;
        }
        rx_ptrs[10u + i] = rx_buf + (10u + i) * 20u;
    }

    /* Compute all scratch sizes + allocate 1 unaligned (+1) scratch buffer */
    sc_idx_init = serval_fountain_random_repair_index_init_scratch_bytes(16u, 17u, SERVAL_RANDOM_REPAIR_INDEX_BALANCED, 2u);
    sc_idx_emit = serval_fountain_random_repair_index_emit_scratch_bytes(16u, 17u, SERVAL_RANDOM_REPAIR_INDEX_BALANCED, 2u);
    sc_ver = serval_fountain_decoder_verify_extra_scratch_bytes(16u, 17u, &cfg, 2u);
    sc_pinit = serval_fountain_decode_plan_init_scratch_bytes(16u, pids, 16u, &plan_cfg, 2u);
    sc_pstr = serval_fountain_decode_plan_stripe_scratch_bytes(16u, 17u, 16u, &plan_cfg, 2u);
    if (serval_fountain_random_repair_index_workspace_bytes(16u, 17u, SERVAL_RANDOM_REPAIR_INDEX_BALANCED) == 0u ||
        serval_fountain_decode_plan_workspace_bytes(16u, pids, 16u, &plan_cfg) == 0u ||
        sc_idx_init == 0u || sc_idx_emit == 0u || sc_ver == 0u || sc_pinit == 0u || sc_pstr == 0u) {
        rc = 173;
        goto cleanup;
    }
    sc_max = sc_idx_init;
    if (sc_idx_emit > sc_max) sc_max = sc_idx_emit;
    if (sc_ver > sc_max) sc_max = sc_ver;
    if (sc_pinit > sc_max) sc_max = sc_pinit;
    if (sc_pstr > sc_max) sc_max = sc_pstr;
    scratch = (uint8_t*)malloc(sc_max + 1u);
    if (scratch == NULL) { rc = 174; goto cleanup; }

    /* F2-A: create + accessors + bit-exact emit_repair (enc_base stays strictly unmutated while ridx lives) */
    if (serval_fountain_random_repair_index_create(
            enc_base, SERVAL_RANDOM_REPAIR_INDEX_BALANCED, pool, scratch + 1u, sc_idx_init, &ridx) != SERVAL_STATUS_OK ||
        serval_fountain_random_repair_index_source_count(ridx) != 16u ||
        serval_fountain_random_repair_index_domain_size(ridx) != 16u ||
        serval_fountain_random_repair_index_packet_bytes(ridx) != 17u ||
        serval_fountain_random_repair_index_mode(ridx, &qmode) != SERVAL_STATUS_OK ||
        qmode != SERVAL_RANDOM_REPAIR_INDEX_BALANCED) {
        rc = 175;
        goto cleanup;
    }
    if (serval_fountain_random_repair_index_emit_repair(
            ridx, 70000u, rep_idx, sizeof(rep_idx), &w_idx, pool, scratch + 1u, sc_idx_emit) != SERVAL_STATUS_OK ||
        w_idx != 20u || memcmp(rep_a, rep_idx, 20u) != 0) {
        rc = 176;
        goto cleanup;
    }

    /* 7.4a: K+1 verify_extra_packet (valid, corrupted, duplicate canonical) reusing pre-emitted rep_a */
    if (serval_fountain_decoder_create(16u, 17u, &cfg, &dec) != SERVAL_STATUS_OK) { rc = 177; goto cleanup; }
    for (i = 0u; i < 16u; ++i) {
        size_t plen = serval_fountain_packet_wire_bytes(17u, 16u, pids[i]);
        if (serval_fountain_decoder_add_packet(dec, pids[i], rx_ptrs[i], plen) != SERVAL_STATUS_OK) {
            rc = 178;
            goto cleanup;
        }
    }
    memcpy(rep_extra, rep_a, w_a);
    w_ex = w_a;
    consistent = 77;
    if (serval_fountain_decoder_verify_extra_packet(
            dec, serval_fountain_repair_packet_id(16u, 70000u), rep_extra, w_ex,
            &consistent, pool, scratch + 1u, sc_ver) != SERVAL_STATUS_OK || consistent != 1) {
        rc = 180;
        goto cleanup;
    }
    rep_extra[3] ^= 0x04u;
    consistent = 77;
    if (serval_fountain_decoder_verify_extra_packet(
            dec, serval_fountain_repair_packet_id(16u, 70000u), rep_extra, w_ex,
            &consistent, pool, scratch + 1u, sc_ver) != SERVAL_STATUS_INVALID_ARGUMENT || consistent != 0) {
        rc = 181;
        goto cleanup;
    }
    consistent = 77;
    if (serval_fountain_decoder_verify_extra_packet(
            dec, pids[0], rx_ptrs[0], 17u, &consistent, NULL, scratch + 1u, sc_ver) != SERVAL_STATUS_DUPLICATE_PACKET ||
        consistent != 77) {
        rc = 182;
        goto cleanup;
    }

    /* 7.5a: FountainDecodePlan create + accessors + decode_stripe (nullable surviving) + contiguous */
    if (serval_fountain_decode_plan_create(
            16u, pids, 16u, &plan_cfg, pool, scratch + 1u, sc_pinit, &plan) != SERVAL_STATUS_OK ||
        serval_fountain_decode_plan_source_count(plan) != 16u ||
        serval_fountain_decode_plan_domain_size(plan) != 16u ||
        serval_fountain_decode_plan_input_packet_count(plan) != 16u ||
        serval_fountain_decode_plan_lost_source_count(plan) != 6u ||
        serval_fountain_decode_plan_active_tier(plan) != SERVAL_TIER_32) {
        rc = 183;
        goto cleanup;
    }
    sc_ptight = serval_fountain_decode_plan_plan_stripe_scratch_bytes(plan, 17u, 2u);
    if (sc_ptight == 0u || sc_ptight > sc_pstr) { rc = 184; goto cleanup; }

    memset(out_buf, 0xA5, sizeof(out_buf));
    for (i = 0u; i < 16u; ++i) {
        out_ptrs[i] = (i == 0u) ? NULL : (out_buf + i * 17u);
    }
    memset(&dstats, 0xCC, sizeof(dstats));
    if (serval_fountain_decode_plan_decode_stripe(
            plan, 17u, rx_ptrs, NULL, 16u, out_ptrs, 16u, pool, scratch + 1u, sc_ptight, &dstats) != SERVAL_STATUS_OK ||
        memcmp(src + 17u, out_buf + 17u, 15u * 17u) != 0 ||
        dstats.lost_source_count != 6u || dstats.reserved != 0u ||
        serval_fountain_decode_plan_dense_block_count(plan) != dstats.dense_block_count ||
        serval_fountain_decode_plan_sparse_repair_count(plan) != dstats.sparse_repair_count) {
        rc = 185;
        goto cleanup;
    }

    memset(out_buf, 0, sizeof(out_buf));
    memset(&dstats, 0xCC, sizeof(dstats));
    if (serval_fountain_decode_plan_decode_stripe_contiguous(
            plan, 17u, rx_buf, sizeof(rx_buf), 20u, NULL, 16u,
            out_buf, sizeof(out_buf), 17u, pool, scratch + 1u, sc_ptight, &dstats) != SERVAL_STATUS_OK ||
        memcmp(src, out_buf, sizeof(src)) != 0 ||
        dstats.lost_source_count != 6u || dstats.reserved != 0u ||
        serval_fountain_decode_plan_dense_block_count(plan) != dstats.dense_block_count ||
        serval_fountain_decode_plan_sparse_repair_count(plan) != dstats.sparse_repair_count) {
        rc = 186;
        goto cleanup;
    }

cleanup:
    free(scratch);
    if (plan != NULL && serval_fountain_decode_plan_destroy(plan) != SERVAL_STATUS_OK && rc == 0) { rc = 187; }
    if (dec != NULL && serval_fountain_decoder_destroy(dec) != SERVAL_STATUS_OK && rc == 0) { rc = 188; }
    if (ridx != NULL && serval_fountain_random_repair_index_destroy(ridx) != SERVAL_STATUS_OK && rc == 0) { rc = 189; }
    if (enc_inc != NULL && serval_fountain_encoder_destroy(enc_inc) != SERVAL_STATUS_OK && rc == 0) { rc = 190; }
    if (enc_base != NULL && serval_fountain_encoder_destroy(enc_base) != SERVAL_STATUS_OK && rc == 0) { rc = 191; }
    if (pool != NULL && serval_thread_pool_destroy(pool) != SERVAL_STATUS_OK && rc == 0) { rc = 192; }
    return rc;
}

int main(void) {
    int rc = check_abi_and_fountain();
    if (rc != 0) {
        fprintf(stderr, \"C smoke fountain failed: %d\\n\", rc);
        return rc;
    }
    rc = check_stream();
    if (rc != 0) {
        fprintf(stderr, \"C smoke stream failed: %d\\n\", rc);
        return rc;
    }
    rc = check_wave2_c99();
    if (rc != 0) {
        fprintf(stderr, \"C smoke wave2 failed: %d\\n\", rc);
        return rc;
    }
    rc = check_wave_b3d_c99();
    if (rc != 0) {
        fprintf(stderr, \"C smoke wave_b3d failed: %d\\n\", rc);
        return rc;
    }
    rc = check_wave_c25_framing_c99();
    if (rc != 0) {
        fprintf(stderr, \"C smoke wave_c25_framing failed: %d\\n\", rc);
        return rc;
    }
    rc = check_wave_d_c99();
    if (rc != 0) {
        fprintf(stderr, \"C smoke wave_d failed: %d\\n\", rc);
        return rc;
    }
    printf(\"serval C smoke: PASS (abi=%u, ver=%s, isa=%s)\\n\",
           (unsigned)serval_abi_version(), serval_version_string(), serval_active_isa_name());
    return 0;
}
")
    if(SERVAL_STREAM_ONLY)
        set(_serval_c_smoke_code "#include \"serval/serval_c.h\"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    serval_stream_config_t scfg;
    serval_stream_encoder_t* enc = NULL;
    serval_stream_decoder_t* dec = NULL;
    serval_thread_pool_t* pool = NULL;
    uint8_t src[8][64];
    uint8_t rep[256];
    uint8_t rec[64];
    serval_stream_repair_header_t rhdr;
    uint64_t rseq = 0u;
    size_t rwritten = 0u;
    size_t i = 0u;
    size_t j = 0u;

    if (serval_abi_version() != SERVAL_C_ABI_VERSION) return 1;
    if (serval_version_string() == NULL) return 2;
    if (serval_active_isa_name() == NULL) return 3;
    if (serval_thread_pool_create(2u, &pool) != SERVAL_STATUS_OK || pool == NULL) return 4;
    if (serval_thread_pool_num_threads(pool) != 2u) {
        (void)serval_thread_pool_destroy(pool);
        return 5;
    }

    serval_stream_config_default(&scfg);
    scfg.packet_bytes = 64u;
    scfg.window_size = 16u;
    scfg.parity_field = SERVAL_STREAM_PARITY_GF16;
    if (serval_stream_encoder_create_with_pool(&scfg, pool, &enc) != SERVAL_STATUS_OK) return 6;
    if (serval_stream_decoder_create_with_pool(&scfg, NULL, NULL, pool, &dec) != SERVAL_STATUS_OK) return 7;

    for (i = 0u; i < 8u; ++i) {
        for (j = 0u; j < 64u; ++j) {
            src[i][j] = (uint8_t)((i * 37u + j * 13u + 5u) & 0xFFu);
        }
        if (serval_stream_encoder_add_source_packet(enc, (uint64_t)i, src[i], 64u) != SERVAL_STATUS_OK) return 8;
        if (i != 3u) {
            if (serval_stream_decoder_add_source_packet(dec, (uint64_t)i, src[i], 64u) != SERVAL_STATUS_OK) return 9;
        }
    }
    if (serval_stream_encoder_emit_repair(enc, rep, sizeof(rep), &rhdr) != SERVAL_STATUS_OK) return 10;
    if (serval_stream_decoder_add_repair_packet(dec, &rhdr, rep, serval_stream_encoder_repair_wire_bytes(enc)) != SERVAL_STATUS_OK) return 11;
    if (serval_stream_decoder_recovered_count(dec) != 1u) return 12;
    if (serval_stream_decoder_pop_recovered(dec, &rseq, rec, sizeof(rec), &rwritten) != SERVAL_STATUS_OK) return 13;
    if (rseq != 3u || rwritten != 64u || memcmp(rec, src[3], 64u) != 0) return 14;

    (void)serval_stream_decoder_destroy(dec);
    (void)serval_stream_encoder_destroy(enc);
    (void)serval_thread_pool_destroy(pool);

    /* v2 stream & unsupported v2 fountain check */
    {
        serval_v2_options_t v2opts;
        size_t ews_sz = 0u;
        if (serval_stream_v2_config_default(&v2opts, SERVAL_WIRE_V2_STREAM_R4) != SERVAL_STATUS_OK) return 15;
        if (serval_stream_v2_encoder_workspace_bytes(&v2opts, &ews_sz) != SERVAL_STATUS_OK || ews_sz == 0u) return 16;
        if (serval_fountain_v2_config_default(&v2opts, SERVAL_WIRE_V2_BLOCK_PC) != SERVAL_STATUS_UNSUPPORTED) return 17;
    }

    printf(\"serval C stream-only smoke: PASS (abi=%u, ver=%s, isa=%s)\\n\",
           (unsigned)serval_abi_version(), serval_version_string(), serval_active_isa_name());
    return 0;
}
")
    endif()
    file(CONFIGURE
        OUTPUT "${_serval_c_smoke_src}"
        CONTENT "@_serval_c_smoke_code@"
        @ONLY
        NEWLINE_STYLE LF
    )

    if(MSVC)
        # /we4113 enforces hard compile errors on function-pointer ABI signature drift even when /WX is OFF.
        set(_serval_c_warn_flags /W4 /we4113)
        if(CHEETAH_RATELESS_WARNINGS_AS_ERRORS)
            list(APPEND _serval_c_warn_flags /WX)
        endif()
    else()
        # -Werror=incompatible-pointer-types enforces hard compile errors on ABI signature drift even when -Werror is OFF.
        set(_serval_c_warn_flags -Wall -Wextra -pedantic -Wstrict-prototypes -Wmissing-prototypes -Werror=incompatible-pointer-types)
        if(CHEETAH_RATELESS_WARNINGS_AS_ERRORS)
            list(APPEND _serval_c_warn_flags -Werror)
        endif()
    endif()

    # Derive C-compiler baseline flags from CMAKE_C_COMPILER_ID BEFORE architecture
    # wrapping (handles mixed CXX=g++/CC=clang, CXX=clang++/CC=gcc, clang-cl/MSVC,
    # _cr_x86_other, and Apple universal SHELL:-Xarch_* cleanly).
    _cr_compute_baseline_flags("${CMAKE_C_COMPILER_ID}"
        _serval_c_c_baseline_src_flags
        _serval_c_c_baseline_flags
    )

    # Strict C99 consumer test (shared library)
    add_executable(test_c_api_c99 "${_serval_c_smoke_src}")
    set_target_properties(test_c_api_c99 PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    target_compile_options(test_c_api_c99 PRIVATE
        ${_serval_c_warn_flags}
        ${_serval_c_c_baseline_flags}
    )
    target_link_libraries(test_c_api_c99 PRIVATE serval_shared)
    add_test(NAME test_c_api_c99 COMMAND test_c_api_c99)
    _serval_c_apply_shared_test_rpath(test_c_api_c99)

    # Strict C99 consumer test (static library via C linker driver!)
    add_executable(test_c_api_c99_static "${_serval_c_smoke_src}")
    set_target_properties(test_c_api_c99_static PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        LINKER_LANGUAGE C
    )
    target_compile_options(test_c_api_c99_static PRIVATE
        ${_serval_c_warn_flags}
        ${_serval_c_c_baseline_flags}
    )
    target_link_libraries(test_c_api_c99_static PRIVATE serval_c)
    add_test(NAME test_c_api_c99_static COMMAND test_c_api_c99_static)

    # Strict C11 consumer test
    add_executable(test_c_api_c11 "${_serval_c_smoke_src}")
    set_target_properties(test_c_api_c11 PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    target_compile_options(test_c_api_c11 PRIVATE
        ${_serval_c_warn_flags}
        ${_serval_c_c_baseline_flags}
    )
    target_link_libraries(test_c_api_c11 PRIVATE serval_shared)
    add_test(NAME test_c_api_c11 COMMAND test_c_api_c11)
    _serval_c_apply_shared_test_rpath(test_c_api_c11)

    # Strict C99 -fshort-enums ABI immunity test (GCC/Clang)
    if(NOT MSVC)
        add_executable(test_c_api_c99_short_enums "${_serval_c_smoke_src}")
        set_target_properties(test_c_api_c99_short_enums PROPERTIES
            C_STANDARD 99
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
        )
        target_compile_options(test_c_api_c99_short_enums PRIVATE
            ${_serval_c_warn_flags}
            -fshort-enums
            ${_serval_c_c_baseline_flags}
        )
        target_link_libraries(test_c_api_c99_short_enums PRIVATE serval_shared)
        add_test(NAME test_c_api_c99_short_enums COMMAND test_c_api_c99_short_enums)
        _serval_c_apply_shared_test_rpath(test_c_api_c99_short_enums)
    endif()

    # Strict -std=c99 Serval v2 ABI layout, offset, enum & stub/feature-toggle tests
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_serval_v2_abi_c99.c")
        add_executable(test_serval_v2_abi_c99 tests/test_serval_v2_abi_c99.c)
        set_target_properties(test_serval_v2_abi_c99 PROPERTIES
            C_STANDARD 99
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
            LINKER_LANGUAGE C
        )
        target_compile_definitions(test_serval_v2_abi_c99 PRIVATE
            SERVAL_ENABLE_V2_FOUNTAIN=$<BOOL:${_serval_c_v2_fountain_enabled}>
            SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
        )
        target_compile_options(test_serval_v2_abi_c99 PRIVATE
            ${_serval_c_warn_flags}
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-pedantic>
            ${_serval_c_c_baseline_flags}
        )
        target_link_libraries(test_serval_v2_abi_c99 PRIVATE serval_c)
        add_test(NAME test_serval_v2_abi_c99 COMMAND test_serval_v2_abi_c99)

        add_executable(test_serval_v2_abi_c99_shared tests/test_serval_v2_abi_c99.c)
        set_target_properties(test_serval_v2_abi_c99_shared PROPERTIES
            C_STANDARD 99
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
            LINKER_LANGUAGE C
        )
        target_compile_definitions(test_serval_v2_abi_c99_shared PRIVATE
            SERVAL_ENABLE_V2_FOUNTAIN=$<BOOL:${_serval_c_v2_fountain_enabled}>
            SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
        )
        target_compile_options(test_serval_v2_abi_c99_shared PRIVATE
            ${_serval_c_warn_flags}
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-pedantic>
            ${_serval_c_c_baseline_flags}
        )
        target_link_libraries(test_serval_v2_abi_c99_shared PRIVATE serval_shared)
        add_test(NAME test_serval_v2_abi_c99_shared COMMAND test_serval_v2_abi_c99_shared)
        _serval_c_apply_shared_test_rpath(test_serval_v2_abi_c99_shared)

        if(NOT MSVC)
            add_executable(test_serval_v2_abi_c99_short_enums tests/test_serval_v2_abi_c99.c)
            set_target_properties(test_serval_v2_abi_c99_short_enums PROPERTIES
                C_STANDARD 99
                C_STANDARD_REQUIRED ON
                C_EXTENSIONS OFF
                LINKER_LANGUAGE C
            )
            target_compile_definitions(test_serval_v2_abi_c99_short_enums PRIVATE
                SERVAL_ENABLE_V2_FOUNTAIN=$<BOOL:${_serval_c_v2_fountain_enabled}>
                SERVAL_ENABLE_EXPERIMENTAL_V2=$<BOOL:${SERVAL_ENABLE_EXPERIMENTAL_V2}>
            )
            target_compile_options(test_serval_v2_abi_c99_short_enums PRIVATE
                ${_serval_c_warn_flags}
                -pedantic
                -fshort-enums
                ${_serval_c_c_baseline_flags}
            )
            target_link_libraries(test_serval_v2_abi_c99_short_enums PRIVATE serval_shared)
            add_test(NAME test_serval_v2_abi_c99_short_enums COMMAND test_serval_v2_abi_c99_short_enums)
            _serval_c_apply_shared_test_rpath(test_serval_v2_abi_c99_short_enums)
        endif()
    endif()

    # Fresh standalone installed pure-C consumer test (`project(... LANGUAGES C)`, NO C++ enabled!)
    # Uses a unique per-invocation private staging directory, pre-serialized initial caches (-C),
    # post-toolchain artifact/install pinning (CMAKE_PROJECT_*_INCLUDE), containment checks before
    # build/install/cleanup, and target-platform loader handling. NEVER modifies CMAKE_BINARY_DIR
    # or writes outside its private staging directory.
    if(CHEETAH_RATELESS_INSTALL)
        # Collect active & standard configuration names (uppercased) to forward per-config flags.
        set(_serval_c_fwd_cfgs "DEBUG" "RELEASE" "RELWITHDEBINFO" "MINSIZEREL")
        if(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
            string(TOUPPER "${CMAKE_BUILD_TYPE}" _ubt)
            list(APPEND _serval_c_fwd_cfgs "${_ubt}")
        endif()
        foreach(_ct IN LISTS CMAKE_CONFIGURATION_TYPES)
            string(TOUPPER "${_ct}" _uct)
            list(APPEND _serval_c_fwd_cfgs "${_uct}")
        endforeach()
        list(REMOVE_DUPLICATES _serval_c_fwd_cfgs)

        # Helper to append one collision-free `set(VAR [=[VAL]=] CACHE TYPE "" FORCE)` line.
        function(_serval_c_append_cache_set out_buf var_name var_type var_val)
            _serval_c_cmake_quote("${var_val}" _qval)
            set(_line "set(${var_name} ${_qval} CACHE ${var_type} \"\" FORCE)\n")
            set(${out_buf} "${${out_buf}}${_line}" PARENT_SCOPE)
        endfunction()

        set(_serval_c_cons_init_txt "")
        set(_serval_c_prod_init_txt "")

        if(_serval_c_is_multi_config AND NOT "${CMAKE_CONFIGURATION_TYPES}" STREQUAL "")
            _serval_c_append_cache_set(_serval_c_cons_init_txt CMAKE_CONFIGURATION_TYPES STRING "${CMAKE_CONFIGURATION_TYPES}")
            _serval_c_append_cache_set(_serval_c_prod_init_txt CMAKE_CONFIGURATION_TYPES STRING "${CMAKE_CONFIGURATION_TYPES}")
        endif()
        foreach(_osx_v IN ITEMS CMAKE_OSX_ARCHITECTURES CMAKE_OSX_SYSROOT CMAKE_OSX_DEPLOYMENT_TARGET)
            if(DEFINED ${_osx_v} AND NOT "${${_osx_v}}" STREQUAL "")
                set(_vt STRING)
                if(_osx_v STREQUAL "CMAKE_OSX_SYSROOT")
                    set(_vt PATH)
                endif()
                _serval_c_append_cache_set(_serval_c_cons_init_txt ${_osx_v} ${_vt} "${${_osx_v}}")
                _serval_c_append_cache_set(_serval_c_prod_init_txt ${_osx_v} ${_vt} "${${_osx_v}}")
            endif()
        endforeach()

        if(NOT CMAKE_TOOLCHAIN_FILE)
            foreach(_plat_v IN ITEMS
                CMAKE_C_COMPILER CMAKE_C_COMPILER_TARGET CMAKE_C_COMPILER_EXTERNAL_TOOLCHAIN
                CMAKE_SYSROOT)
                if(DEFINED ${_plat_v} AND NOT "${${_plat_v}}" STREQUAL "")
                    _serval_c_append_cache_set(_serval_c_cons_init_txt ${_plat_v} STRING "${${_plat_v}}")
                    _serval_c_append_cache_set(_serval_c_prod_init_txt ${_plat_v} STRING "${${_plat_v}}")
                endif()
            endforeach()
            foreach(_cxx_plat_v IN ITEMS
                CMAKE_CXX_COMPILER CMAKE_CXX_COMPILER_TARGET CMAKE_CXX_COMPILER_EXTERNAL_TOOLCHAIN)
                if(DEFINED ${_cxx_plat_v} AND NOT "${${_cxx_plat_v}}" STREQUAL "")
                    _serval_c_append_cache_set(_serval_c_prod_init_txt ${_cxx_plat_v} STRING "${${_cxx_plat_v}}")
                endif()
            endforeach()
            if(CMAKE_CROSSCOMPILING)
                foreach(_cross_v IN ITEMS
                    CMAKE_SYSTEM_NAME CMAKE_SYSTEM_PROCESSOR CMAKE_SYSTEM_VERSION
                    CMAKE_FIND_ROOT_PATH
                    CMAKE_FIND_ROOT_PATH_MODE_PROGRAM CMAKE_FIND_ROOT_PATH_MODE_LIBRARY
                    CMAKE_FIND_ROOT_PATH_MODE_INCLUDE CMAKE_FIND_ROOT_PATH_MODE_PACKAGE)
                    if(DEFINED ${_cross_v} AND NOT "${${_cross_v}}" STREQUAL "")
                        _serval_c_append_cache_set(_serval_c_cons_init_txt ${_cross_v} STRING "${${_cross_v}}")
                        _serval_c_append_cache_set(_serval_c_prod_init_txt ${_cross_v} STRING "${${_cross_v}}")
                    endif()
                endforeach()
            endif()
        endif()

        # Forward base & per-configuration C and C++ compiler flags verbatim.
        # Do NOT forward parent CMAKE_*_LINKER_FLAGS* into this isolated smoke test so
        # parent linker side-output flags (e.g. -Wl,-Map=/parent/serval.map) cannot touch
        # parent-build artifacts.
        if(DEFINED CMAKE_C_FLAGS AND NOT "${CMAKE_C_FLAGS}" STREQUAL "")
            _serval_c_append_cache_set(_serval_c_cons_init_txt CMAKE_C_FLAGS STRING "${CMAKE_C_FLAGS}")
            _serval_c_append_cache_set(_serval_c_prod_init_txt CMAKE_C_FLAGS STRING "${CMAKE_C_FLAGS}")
        endif()
        if(DEFINED CMAKE_CXX_FLAGS AND NOT "${CMAKE_CXX_FLAGS}" STREQUAL "")
            _serval_c_append_cache_set(_serval_c_prod_init_txt CMAKE_CXX_FLAGS STRING "${CMAKE_CXX_FLAGS}")
        endif()
        foreach(_ucfg IN LISTS _serval_c_fwd_cfgs)
            if(DEFINED CMAKE_C_FLAGS_${_ucfg} AND NOT "${CMAKE_C_FLAGS_${_ucfg}}" STREQUAL "")
                _serval_c_append_cache_set(_serval_c_cons_init_txt CMAKE_C_FLAGS_${_ucfg} STRING "${CMAKE_C_FLAGS_${_ucfg}}")
                _serval_c_append_cache_set(_serval_c_prod_init_txt CMAKE_C_FLAGS_${_ucfg} STRING "${CMAKE_C_FLAGS_${_ucfg}}")
            endif()
            if(DEFINED CMAKE_CXX_FLAGS_${_ucfg} AND NOT "${CMAKE_CXX_FLAGS_${_ucfg}}" STREQUAL "")
                _serval_c_append_cache_set(_serval_c_prod_init_txt CMAKE_CXX_FLAGS_${_ucfg} STRING "${CMAKE_CXX_FLAGS_${_ucfg}}")
            endif()
        endforeach()
        if(SERVAL_C_CXX_RUNTIME_LIBS)
            _serval_c_append_cache_set(_serval_c_prod_init_txt SERVAL_C_CXX_RUNTIME_LIBS STRING "${SERVAL_C_CXX_RUNTIME_LIBS}")
        endif()

        set(_serval_c_prod_init_file "${CMAKE_CURRENT_BINARY_DIR}/_test_pure_c_prod_init.cmake")
        set(_serval_c_cons_init_file "${CMAKE_CURRENT_BINARY_DIR}/_test_pure_c_cons_init.cmake")
        file(CONFIGURE
            OUTPUT "${_serval_c_prod_init_file}"
            CONTENT "@_serval_c_prod_init_txt@"
            @ONLY
            NEWLINE_STYLE LF
        )
        file(CONFIGURE
            OUTPUT "${_serval_c_cons_init_file}"
            CONTENT "@_serval_c_cons_init_txt@"
            @ONLY
            NEWLINE_STYLE LF
        )

        # Serialize parent metadata once with collision-free bracket quoting so the
        # driver script never re-parses arbitrary strings through double quotes.
        set(_serval_c_meta_txt "")
        function(_serval_c_append_meta out_buf var_name val)
            _serval_c_cmake_quote("${val}" _qval)
            set(${out_buf} "${${out_buf}}set(${var_name} ${_qval})\n" PARENT_SCOPE)
        endfunction()
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_source_dir "${CMAKE_CURRENT_SOURCE_DIR}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_parent_binary_dir "${CMAKE_CURRENT_BINARY_DIR}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_stage_base "${CMAKE_CURRENT_BINARY_DIR}/_test_pure_c_install")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_smoke_src "${_serval_c_smoke_src}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_stream_only "${SERVAL_STREAM_ONLY}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_generator "${CMAKE_GENERATOR}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_platform "${CMAKE_GENERATOR_PLATFORM}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_toolset "${CMAKE_GENERATOR_TOOLSET}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_toolchain "${CMAKE_TOOLCHAIN_FILE}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_is_multi_config "${_serval_c_is_multi_config}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_is_cross "${CMAKE_CROSSCOMPILING}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_target_win32 "${WIN32}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_target_apple "${APPLE}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_target_unix "${UNIX}")
        _serval_c_append_meta(_serval_c_meta_txt _serval_meta_target_system_name "${CMAKE_SYSTEM_NAME}")
        if(_serval_c_is_multi_config)
            _serval_c_append_meta(_serval_c_meta_txt _serval_meta_allow_empty_cfg "FALSE")
            set(_serval_c_allowed_cfgs_line "set(_serval_meta_allowed_cfgs")
            foreach(_mc_cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
                _serval_c_cmake_quote("${_mc_cfg}" _qmc)
                string(APPEND _serval_c_allowed_cfgs_line " ${_qmc}")
            endforeach()
            string(APPEND _serval_c_allowed_cfgs_line ")\n")
            string(APPEND _serval_c_meta_txt "${_serval_c_allowed_cfgs_line}")
        elseif(NOT "${CMAKE_BUILD_TYPE}" STREQUAL "")
            _serval_c_append_meta(_serval_c_meta_txt _serval_meta_allow_empty_cfg "FALSE")
            _serval_c_cmake_quote("${CMAKE_BUILD_TYPE}" _qsbt)
            string(APPEND _serval_c_meta_txt "set(_serval_meta_allowed_cfgs ${_qsbt})\n")
        else()
            _serval_c_append_meta(_serval_c_meta_txt _serval_meta_allow_empty_cfg "TRUE")
            string(APPEND _serval_c_meta_txt "set(_serval_meta_allowed_cfgs)\n")
        endif()
        set(_serval_c_emu_line "set(_serval_meta_emulator")
        foreach(_ea IN LISTS CMAKE_CROSSCOMPILING_EMULATOR)
            string(REPLACE ";" "\\;" _ea_escaped "${_ea}")
            _serval_c_cmake_quote("${_ea_escaped}" _qea)
            string(APPEND _serval_c_emu_line " ${_qea}")
        endforeach()
        string(APPEND _serval_c_emu_line ")\n")
        string(APPEND _serval_c_meta_txt "${_serval_c_emu_line}")

        set(_serval_c_meta_file "${CMAKE_CURRENT_BINARY_DIR}/_test_pure_c_meta.cmake")
        file(CONFIGURE
            OUTPUT "${_serval_c_meta_file}"
            CONTENT "@_serval_c_meta_txt@"
            @ONLY
            NEWLINE_STYLE LF
        )

        set(_serval_c_installed_driver "${CMAKE_CURRENT_BINARY_DIR}/test_c_api_installed_pure_c.cmake")
        set(_serval_c_installed_driver_code [====[cmake_minimum_required(VERSION 3.22)
if(NOT DEFINED CFG)
    set(CFG "")
endif()
# Never inherit a caller's DESTDIR into the isolated staging install.
unset(ENV{DESTDIR})

include("${CMAKE_CURRENT_LIST_DIR}/_test_pure_c_meta.cmake")
set(_prod_init_cmake "${CMAKE_CURRENT_LIST_DIR}/_test_pure_c_prod_init.cmake")
set(_cons_init_cmake "${CMAKE_CURRENT_LIST_DIR}/_test_pure_c_cons_init.cmake")

# Validate CFG strictly against the parent's configured build names and reject any
# path separators or traversal segments BEFORE touching the filesystem or invoking children.
if(CFG STREQUAL "")
    if(NOT _serval_meta_allow_empty_cfg)
        message(FATAL_ERROR
            "Empty CFG is not permitted (parent configured: ${_serval_meta_allowed_cfgs})")
    endif()
else()
    if(CFG MATCHES "[/\\\\]" OR CFG MATCHES "\\.\\." OR NOT CFG MATCHES "^[A-Za-z0-9_+.-]+$")
        message(FATAL_ERROR "Invalid CFG value (contains path components or disallowed chars): ${CFG}")
    endif()
    list(FIND _serval_meta_allowed_cfgs "${CFG}" _cfg_allowed_idx)
    if(_cfg_allowed_idx EQUAL -1)
        message(FATAL_ERROR
            "CFG (${CFG}) is not one of parent's configured build types (${_serval_meta_allowed_cfgs})")
    endif()
endif()
string(TOUPPER "${CFG}" _cfg_upper)

function(_serval_quote val out_var)
    set(_v "${val}")
    if(_v MATCHES "^\r?\n")
        set(_v "\n${_v}")
    endif()
    set(_eq "=")
    while(TRUE)
        set(_close "]${_eq}]")
        string(FIND "${_v}]" "${_close}" _pos)
        if(_pos EQUAL -1)
            break()
        endif()
        string(APPEND _eq "=")
    endwhile()
    set(${out_var} "[${_eq}[${_v}]${_eq}]" PARENT_SCOPE)
endfunction()

# Component-wise canonical path resolver that walks '/' offsets without list splitting
# (preserves ';' in POSIX pathnames), resolves every existing symlink ancestor BEFORE
# collapsing any '..' segment, rejects dangling symlinks, and verifies containment under
# allowed_real (or strict descendant when strict_descendant is TRUE).
function(_serval_resolve_and_assert_inside path_val base_dir allowed_real label strict_descendant)
    if(path_val STREQUAL "")
        return()
    endif()
    string(REPLACE "\\" "/" _raw "${path_val}")
    if(NOT IS_ABSOLUTE "${_raw}")
        string(REPLACE "\\" "/" _base_norm "${base_dir}")
        set(_raw "${_base_norm}/${_raw}")
    endif()
    cmake_path(GET _raw ROOT_PATH _acc)
    cmake_path(GET _raw RELATIVE_PART _rel)
    if(_acc STREQUAL "")
        _serval_fail("${label}: could not determine root path for ${_raw}")
    endif()
    if(EXISTS "${_acc}")
        file(REAL_PATH "${_acc}" _acc)
    endif()
    set(_rem "${_rel}")
    while(NOT _rem STREQUAL "")
        string(FIND "${_rem}" "/" _slash_pos)
        if(_slash_pos EQUAL -1)
            set(_seg "${_rem}")
            set(_rem "")
        else()
            string(SUBSTRING "${_rem}" 0 ${_slash_pos} _seg)
            math(EXPR _next_pos "${_slash_pos} + 1")
            string(SUBSTRING "${_rem}" ${_next_pos} -1 _rem)
        endif()
        if(_seg STREQUAL "" OR _seg STREQUAL ".")
            continue()
        elseif(_seg STREQUAL "..")
            get_filename_component(_acc "${_acc}" DIRECTORY)
        else()
            if(_acc MATCHES "/$")
                set(_next "${_acc}${_seg}")
            else()
                set(_next "${_acc}/${_seg}")
            endif()
            if(IS_SYMLINK "${_next}")
                if(NOT EXISTS "${_next}")
                    _serval_fail("${label}: dangling symlink in output path: ${_next}")
                endif()
                file(REAL_PATH "${_next}" _acc)
            elseif(EXISTS "${_next}")
                file(REAL_PATH "${_next}" _acc)
            else()
                set(_acc "${_next}")
            endif()
        endif()
    endwhile()
    cmake_path(NORMAL_PATH _acc)
    string(FIND "${_acc}/" "${allowed_real}/" _pos)
    if(NOT _pos EQUAL 0)
        _serval_fail("${label} escapes private staging root: ${_acc} not under ${allowed_real} (raw=${path_val})")
    endif()
    if(strict_descendant AND _acc STREQUAL allowed_real)
        _serval_fail("${label} must be a strict descendant of ${allowed_real} (got ${_acc})")
    endif()
    if(ARGC GREATER 5)
        set(${ARGV5} "${_acc}" PARENT_SCOPE)
    endif()
endfunction()

# Exclusively allocate a unique per-invocation private directory under _serval_meta_stage_base,
# anchored to the canonical parent binary directory and refusing symlinked base or lock paths.
if(IS_SYMLINK "${_serval_meta_stage_base}")
    message(FATAL_ERROR "Refusing to use symlinked staging base: ${_serval_meta_stage_base}")
endif()
if(EXISTS "${_serval_meta_stage_base}" AND NOT IS_DIRECTORY "${_serval_meta_stage_base}")
    message(FATAL_ERROR "Staging base exists and is not a directory: ${_serval_meta_stage_base}")
endif()
file(REAL_PATH "${_serval_meta_parent_binary_dir}" _parent_bin_real)
file(MAKE_DIRECTORY "${_serval_meta_stage_base}")
if(IS_SYMLINK "${_serval_meta_stage_base}" OR NOT IS_DIRECTORY "${_serval_meta_stage_base}")
    message(FATAL_ERROR "Staging base is invalid or symlinked after creation: ${_serval_meta_stage_base}")
endif()
file(REAL_PATH "${_serval_meta_stage_base}" _stage_base_real)
if(NOT _stage_base_real STREQUAL "${_parent_bin_real}/_test_pure_c_install")
    message(FATAL_ERROR
        "Staging base resolved outside canonical parent binary dir: ${_stage_base_real} != ${_parent_bin_real}/_test_pure_c_install")
endif()
set(_root "")
set(_root_expected_real "")
set(_run_token "")

function(_serval_allocate_stage_root)
    set(_alloc_lock "${_stage_base_real}/.stage_alloc.lock")
    if(IS_SYMLINK "${_alloc_lock}" OR (EXISTS "${_alloc_lock}" AND IS_DIRECTORY "${_alloc_lock}"))
        message(FATAL_ERROR "Refusing to lock invalid or symlinked allocator lock: ${_alloc_lock}")
    endif()
    file(LOCK "${_alloc_lock}" GUARD FUNCTION RESULT_VARIABLE _lock_rc TIMEOUT 60)
    if(NOT _lock_rc EQUAL 0)
        message(FATAL_ERROR "Failed to acquire staging allocator lock ${_alloc_lock}: ${_lock_rc}")
    endif()
    if(IS_SYMLINK "${_alloc_lock}")
        message(FATAL_ERROR "Allocator lock became a symlink: ${_alloc_lock}")
    endif()
    set(_chosen "")
    set(_chosen_real "")
    set(_chosen_tok "")
    foreach(_attempt RANGE 1 32)
        string(TIMESTAMP _ts "%Y%m%d%H%M%S")
        string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef _rand)
        set(_run_name "run_${_ts}_${_rand}")
        set(_cand "${_stage_base_real}/${_run_name}")
        if(NOT EXISTS "${_cand}" AND NOT IS_SYMLINK "${_cand}")
            file(MAKE_DIRECTORY "${_cand}")
            if(IS_SYMLINK "${_cand}" OR NOT IS_DIRECTORY "${_cand}")
                continue()
            endif()
            string(REGEX REPLACE "([]\\[*?])" "[\\1]" _cand_glob "${_cand}")
            file(GLOB _pre_entries LIST_DIRECTORIES TRUE "${_cand_glob}/*")
            file(GLOB _pre_dot_entries LIST_DIRECTORIES TRUE "${_cand_glob}/.?*")
            set(_cand_nonempty FALSE)
            foreach(_ce IN LISTS _pre_entries _pre_dot_entries)
                get_filename_component(_cbase "${_ce}" NAME)
                if(NOT _cbase STREQUAL "." AND NOT _cbase STREQUAL "..")
                    set(_cand_nonempty TRUE)
                    break()
                endif()
            endforeach()
            if(_cand_nonempty)
                continue()
            endif()
            file(REAL_PATH "${_cand}" _cand_real)
            if(NOT _cand_real STREQUAL "${_stage_base_real}/${_run_name}")
                message(FATAL_ERROR "Allocated staging dir canonical identity mismatch: ${_cand_real}")
            endif()
            string(RANDOM LENGTH 32 ALPHABET 0123456789abcdef _tok)
            file(WRITE "${_cand}/.serval_run_token" "${_tok}")
            set(_chosen "${_cand}")
            set(_chosen_real "${_cand_real}")
            set(_chosen_tok "${_tok}")
            break()
        endif()
    endforeach()
    if(NOT _chosen)
        message(FATAL_ERROR "Failed to exclusively allocate private staging directory under ${_stage_base_real}")
    endif()
    set(_root "${_chosen}" PARENT_SCOPE)
    set(_root_expected_real "${_chosen_real}" PARENT_SCOPE)
    set(_run_token "${_chosen_tok}" PARENT_SCOPE)
endfunction()
_serval_allocate_stage_root()

function(_serval_safe_cleanup)
    if(_root STREQUAL "" OR _root_expected_real STREQUAL "" OR _run_token STREQUAL "")
        return()
    endif()
    if(IS_SYMLINK "${_root}")
        message(FATAL_ERROR "Refusing to remove symlink at originally allocated staging path: ${_root}")
    endif()
    if(NOT EXISTS "${_root}")
        return()
    endif()
    if(NOT IS_DIRECTORY "${_root}")
        message(FATAL_ERROR "Refusing to remove non-directory staging root: ${_root}")
    endif()
    file(REAL_PATH "${_root}" _root_now_real)
    get_filename_component(_parent_real "${_root_now_real}" DIRECTORY)
    if(NOT _root_now_real STREQUAL _root_expected_real OR
       NOT _parent_real STREQUAL _stage_base_real OR
       _root_now_real STREQUAL _stage_base_real)
        message(FATAL_ERROR
            "Refusing to remove staging directory whose canonical identity changed: now=${_root_now_real} expected=${_root_expected_real}")
    endif()
    set(_tok_file "${_root}/.serval_run_token")
    if(NOT EXISTS "${_tok_file}" OR IS_SYMLINK "${_tok_file}")
        message(FATAL_ERROR "Refusing to remove staging directory missing run ownership token: ${_root}")
    endif()
    file(READ "${_tok_file}" _tok_read)
    if(NOT _tok_read STREQUAL _run_token)
        message(FATAL_ERROR "Refusing to remove staging directory with mismatched ownership token: ${_root}")
    endif()
    file(REMOVE_RECURSE "${_root}")
endfunction()

function(_serval_fail msg)
    _serval_safe_cleanup()
    message(FATAL_ERROR "${msg}")
endfunction()

set(_prod "${_root}/producer")
set(_pfx "${_root}/prefix")
set(_src "${_root}/consumer")
set(_bld "${_root}/build")
set(_prod_art "${_root}/artifacts/producer")
set(_cons_art "${_root}/artifacts/consumer")
set(_stamps_dir "${_root}/_stamps")
set(_prod_stamp "${_stamps_dir}/_prod_verified.stamp")
set(_cons_stamp "${_stamps_dir}/_cons_verified.stamp")
set(_prod_manifest "${_root}/_prod_targets.manifest")
set(_cons_manifest "${_root}/_cons_targets.manifest")
set(_cons_shared_path_file "${_root}/_cons_use_shared.path")
set(_cons_static_path_file "${_root}/_cons_use_static.path")
string(RANDOM LENGTH 32 ALPHABET 0123456789abcdef _prod_nonce)
string(RANDOM LENGTH 32 ALPHABET 0123456789abcdef _cons_nonce)

file(MAKE_DIRECTORY "${_src}" "${_pfx}" "${_prod_art}" "${_cons_art}" "${_stamps_dir}")
file(REAL_PATH "${_root}" _root_real)
file(REAL_PATH "${_pfx}" _pfx_real)

_serval_quote("${_root_real}" _q_root_real)
_serval_quote("${_pfx_real}" _q_pfx_real)
_serval_quote("${_prod_art}" _q_prod_art)
_serval_quote("${_cons_art}" _q_cons_art)
_serval_quote("${_stamps_dir}" _q_stamps_dir)
_serval_quote("${_prod_stamp}" _q_prod_stamp)
_serval_quote("${_cons_stamp}" _q_cons_stamp)
_serval_quote("${_prod_nonce}" _q_prod_nonce)
_serval_quote("${_cons_nonce}" _q_cons_nonce)
_serval_quote("${_prod_manifest}" _q_prod_manifest)
_serval_quote("${_cons_manifest}" _q_cons_manifest)
_serval_quote("${_cons_shared_path_file}" _q_cons_shared_path_file)
_serval_quote("${_cons_static_path_file}" _q_cons_static_path_file)
_serval_quote("${CFG}" _q_active_cfg)
_serval_quote("${_cfg_upper}" _q_active_cfg_upper)
_serval_quote("${_serval_meta_is_multi_config}" _q_is_multi_config)

# Shared symlink-resolving containment & no-replace stamp helper code embedded into both child hooks.
set(_hook_path_helper_code [===[
function(_serval_hook_assert_inside path_val base_dir allowed_real label)
    if(path_val STREQUAL "")
        return()
    endif()
    string(REPLACE "\\" "/" _raw "${path_val}")
    if(NOT IS_ABSOLUTE "${_raw}")
        string(REPLACE "\\" "/" _base_norm "${base_dir}")
        set(_raw "${_base_norm}/${_raw}")
    endif()
    cmake_path(GET _raw ROOT_PATH _acc)
    cmake_path(GET _raw RELATIVE_PART _rel)
    if(_acc STREQUAL "")
        message(FATAL_ERROR "Isolated ${label}: could not determine root path for ${_raw}")
    endif()
    if(EXISTS "${_acc}")
        file(REAL_PATH "${_acc}" _acc)
    endif()
    set(_rem "${_rel}")
    while(NOT _rem STREQUAL "")
        string(FIND "${_rem}" "/" _slash_pos)
        if(_slash_pos EQUAL -1)
            set(_seg "${_rem}")
            set(_rem "")
        else()
            string(SUBSTRING "${_rem}" 0 ${_slash_pos} _seg)
            math(EXPR _next_pos "${_slash_pos} + 1")
            string(SUBSTRING "${_rem}" ${_next_pos} -1 _rem)
        endif()
        if(_seg STREQUAL "" OR _seg STREQUAL ".")
            continue()
        elseif(_seg STREQUAL "..")
            get_filename_component(_acc "${_acc}" DIRECTORY)
        else()
            if(_acc MATCHES "/$")
                set(_next "${_acc}${_seg}")
            else()
                set(_next "${_acc}/${_seg}")
            endif()
            if(IS_SYMLINK "${_next}")
                if(NOT EXISTS "${_next}")
                    message(FATAL_ERROR "Isolated ${label}: dangling symlink in path: ${_next}")
                endif()
                file(REAL_PATH "${_next}" _acc)
            elseif(EXISTS "${_next}")
                file(REAL_PATH "${_next}" _acc)
            else()
                set(_acc "${_next}")
            endif()
        endif()
    endwhile()
    cmake_path(NORMAL_PATH _acc)
    string(FIND "${_acc}/" "${allowed_real}/" _pos)
    if(NOT _pos EQUAL 0)
        message(FATAL_ERROR "Isolated ${label} escapes staging tree: ${_acc} not under ${allowed_real} (raw=${path_val})")
    endif()
endfunction()

function(_serval_hook_assert_plain_name name_val label)
    if(name_val STREQUAL "")
        return()
    endif()
    if(IS_ABSOLUTE "${name_val}" OR name_val MATCHES "[/\\\\]" OR name_val MATCHES "\\.\\.")
        message(FATAL_ERROR "Isolated ${label} must be a plain filename without path components: ${name_val}")
    endif()
endfunction()

function(_serval_hook_publish_stamp stamp_dir stamp_path nonce_val)
    if(NOT IS_DIRECTORY "${stamp_dir}" OR IS_SYMLINK "${stamp_dir}")
        message(FATAL_ERROR "Isolated stamp directory is missing or symlinked: ${stamp_dir}")
    endif()
    if(EXISTS "${stamp_path}" OR IS_SYMLINK "${stamp_path}")
        message(FATAL_ERROR "Refusing to overwrite pre-existing or symlinked stamp: ${stamp_path}")
    endif()
    string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef _tmp_sfx)
    set(_tmp_stamp "${stamp_dir}/_tmp_${_tmp_sfx}.stamp")
    if(EXISTS "${_tmp_stamp}" OR IS_SYMLINK "${_tmp_stamp}")
        message(FATAL_ERROR "Refusing to overwrite pre-existing temporary stamp: ${_tmp_stamp}")
    endif()
    file(WRITE "${_tmp_stamp}" "${nonce_val}")
    file(RENAME "${_tmp_stamp}" "${stamp_path}" RESULT _rn_err NO_REPLACE)
    if(NOT _rn_err EQUAL 0)
        file(REMOVE "${_tmp_stamp}")
        message(FATAL_ERROR "Failed to atomically publish verification stamp without replacement: ${_rn_err}")
    endif()
endfunction()
]===])

# Write post-toolchain pinning hook for the private producer (runs via
# CMAKE_PROJECT_cheetah_rateless_INCLUDE AFTER toolchain & project(), BEFORE GNUInstallDirs
# and target definitions) + deferred isolation check + generated target-output manifest + stamp.
set(_prod_pin "${_root}/prod_pin.cmake")
file(WRITE "${_prod_pin}" "
set(_serval_pin_root ${_q_root_real})
set(_serval_pin_pfx ${_q_pfx_real})
set(_serval_pin_art ${_q_prod_art})
set(_serval_pin_stamp_dir ${_q_stamps_dir})
set(_serval_pin_stamp ${_q_prod_stamp})
set(_serval_pin_nonce ${_q_prod_nonce})
set(_serval_pin_manifest ${_q_prod_manifest})
set(_serval_pin_active_cfg ${_q_active_cfg})
set(_serval_pin_active_cfg_upper ${_q_active_cfg_upper})
set(_serval_pin_is_multi_config ${_q_is_multi_config})

${_hook_path_helper_code}

# Override any toolchain-supplied generic or per-config artifact & PDB output directories.
get_cmake_property(_all_vars VARIABLES)
foreach(_v IN LISTS _all_vars)
    if(_v MATCHES \"^CMAKE_(ARCHIVE|LIBRARY|RUNTIME|PDB|COMPILE_PDB)_OUTPUT_DIRECTORY(_(.+))?$\")
        set(_role \"\${CMAKE_MATCH_1}\")
        set(_cfg_sfx \"\${CMAKE_MATCH_3}\")
        if(NOT _cfg_sfx STREQUAL \"\")
            set(_pinned \"\${_serval_pin_art}/\${_role}/\${_cfg_sfx}\")
        else()
            set(_pinned \"\${_serval_pin_art}/\${_role}\")
        endif()
        set(\${_v} \"\${_pinned}\" CACHE PATH \"\" FORCE)
        set(\${_v} \"\${_pinned}\")
    endif()
endforeach()
foreach(_role IN ITEMS ARCHIVE LIBRARY RUNTIME PDB COMPILE_PDB)
    set(CMAKE_\${_role}_OUTPUT_DIRECTORY \"\${_serval_pin_art}/\${_role}\" CACHE PATH \"\" FORCE)
    set(CMAKE_\${_role}_OUTPUT_DIRECTORY \"\${_serval_pin_art}/\${_role}\")
    if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
        set(CMAKE_\${_role}_OUTPUT_DIRECTORY_\${_serval_pin_active_cfg_upper} \"\${_serval_pin_art}/\${_role}/\${_serval_pin_active_cfg_upper}\" CACHE PATH \"\" FORCE)
        set(CMAKE_\${_role}_OUTPUT_DIRECTORY_\${_serval_pin_active_cfg_upper} \"\${_serval_pin_art}/\${_role}/\${_serval_pin_active_cfg_upper}\")
    endif()
endforeach()

# Pin configure-time prefix and GNUInstallDirs destinations strictly inside _pfx.
set(CMAKE_INSTALL_PREFIX \"\${_serval_pin_pfx}\" CACHE PATH \"\" FORCE)
set(CMAKE_INSTALL_PREFIX \"\${_serval_pin_pfx}\")
set(_rel_dirs
    LIBDIR:lib
    INCLUDEDIR:include
    BINDIR:bin
    SBINDIR:sbin
    LIBEXECDIR:libexec
    DATADIR:share
    DATAROOTDIR:share
    DOCDIR:share/doc/serval
    MANDIR:share/man
    INFODIR:share/info
    LOCALEDIR:share/locale
    SYSCONFDIR:etc
    LOCALSTATEDIR:var
    RUNSTATEDIR:var/run
    SHAREDSTATEDIR:com
    OLDINCLUDEDIR:include
)
foreach(_pair IN LISTS _rel_dirs)
    string(REPLACE \":\" \";\" _kv \"\${_pair}\")
    list(GET _kv 0 _k)
    list(GET _kv 1 _v)
    set(CMAKE_INSTALL_\${_k} \"\${_v}\" CACHE PATH \"\" FORCE)
    set(CMAKE_INSTALL_\${_k} \"\${_v}\")
endforeach()

function(_serval_verify_prod_isolation)
    if(NOT _serval_pin_is_multi_config)
        if(NOT \"\${CMAKE_BUILD_TYPE}\" STREQUAL \"\${_serval_pin_active_cfg}\")
            message(FATAL_ERROR \"Isolated producer CMAKE_BUILD_TYPE mismatch: got '\${CMAKE_BUILD_TYPE}' expected '\${_serval_pin_active_cfg}'\")
        endif()
    endif()
    _serval_hook_assert_inside(\"\${CMAKE_INSTALL_PREFIX}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_pfx}\" \"producer CMAKE_INSTALL_PREFIX\")
    foreach(_k IN ITEMS LIBDIR INCLUDEDIR BINDIR SBINDIR LIBEXECDIR DATADIR DATAROOTDIR DOCDIR MANDIR INFODIR LOCALEDIR SYSCONFDIR LOCALSTATEDIR RUNSTATEDIR SHAREDSTATEDIR OLDINCLUDEDIR)
        set(_rv \"\${CMAKE_INSTALL_\${_k}}\")
        if(IS_ABSOLUTE \"\${_rv}\")
            _serval_hook_assert_inside(\"\${_rv}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_pfx}\" \"producer CMAKE_INSTALL_\${_k}\")
        elseif(_rv MATCHES \"(^|[/\\\\\\\\])\\\\.\\\\.([/\\\\\\\\]|$)\")
            message(FATAL_ERROR \"Isolated producer CMAKE_INSTALL_\${_k} contains parent traversal: \${_rv}\")
        endif()
        if(DEFINED CMAKE_INSTALL_FULL_\${_k} AND NOT \"\${CMAKE_INSTALL_FULL_\${_k}}\" STREQUAL \"\")
            _serval_hook_assert_inside(\"\${CMAKE_INSTALL_FULL_\${_k}}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_pfx}\" \"producer CMAKE_INSTALL_FULL_\${_k}\")
        endif()
    endforeach()
    get_cmake_property(_vars VARIABLES)
    foreach(_v IN LISTS _vars)
        if(_v MATCHES \"^CMAKE_(ARCHIVE|LIBRARY|RUNTIME|PDB|COMPILE_PDB)_OUTPUT_DIRECTORY(_.+)?$\" AND NOT \"\${\${_v}}\" STREQUAL \"\")
            _serval_hook_assert_inside(\"\${\${_v}}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_root}\" \"producer \${_v}\")
        endif()
    endforeach()

    set(_cfg_uppers DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
        list(APPEND _cfg_uppers \"\${_serval_pin_active_cfg_upper}\")
    endif()
    if(NOT \"\${CMAKE_BUILD_TYPE}\" STREQUAL \"\")
        string(TOUPPER \"\${CMAKE_BUILD_TYPE}\" _bt_u)
        list(APPEND _cfg_uppers \"\${_bt_u}\")
    endif()
    foreach(_mc IN LISTS CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER \"\${_mc}\" _mc_u)
        list(APPEND _cfg_uppers \"\${_mc_u}\")
    endforeach()
    list(REMOVE_DUPLICATES _cfg_uppers)

    set(_manifest_content \"CFG|ACTIVE|\$<CONFIG>\\n\")
    foreach(_tgt IN ITEMS cheetah_rateless serval_c serval_shared)
        if(NOT TARGET \${_tgt})
            message(FATAL_ERROR \"Isolated producer missing required target: \${_tgt}\")
        endif()
        foreach(_role IN ITEMS ARCHIVE LIBRARY RUNTIME PDB COMPILE_PDB)
            set(_prop \"\${_role}_OUTPUT_DIRECTORY\")
            get_target_property(_pv \${_tgt} \${_prop})
            if(DEFINED _pv AND NOT _pv STREQUAL \"_pv-NOTFOUND\" AND NOT _pv STREQUAL \"\")
                if(NOT _pv MATCHES \"\\\\\\$<\")
                    _serval_hook_assert_inside(\"\${_pv}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_root}\" \"producer \${_tgt}.\${_prop}\")
                endif()
            endif()
            foreach(_cu IN LISTS _cfg_uppers)
                get_target_property(_pv_c \${_tgt} \${_prop}_\${_cu})
                if(DEFINED _pv_c AND NOT _pv_c STREQUAL \"_pv_c-NOTFOUND\" AND NOT _pv_c STREQUAL \"\")
                    if(NOT _pv_c MATCHES \"\\\\\\$<\")
                        _serval_hook_assert_inside(\"\${_pv_c}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_root}\" \"producer \${_tgt}.\${_prop}_\${_cu}\")
                    endif()
                endif()
            endforeach()
            string(APPEND _manifest_content \"PROP|\${_tgt}.\${_prop}|\$<TARGET_GENEX_EVAL:\${_tgt},\$<TARGET_PROPERTY:\${_tgt},\${_prop}>>\\n\")
            if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
                string(APPEND _manifest_content \"PROP|\${_tgt}.\${_prop}_\${_serval_pin_active_cfg_upper}|\$<TARGET_GENEX_EVAL:\${_tgt},\$<TARGET_PROPERTY:\${_tgt},\${_prop}_\${_serval_pin_active_cfg_upper}>>\\n\")
            endif()
        endforeach()
        foreach(_nprop IN ITEMS COMPILE_PDB_NAME PDB_NAME)
            get_target_property(_nv \${_tgt} \${_nprop})
            if(DEFINED _nv AND NOT _nv STREQUAL \"_nv-NOTFOUND\" AND NOT _nv STREQUAL \"\" AND NOT _nv MATCHES \"\\\\\\$<\")
                _serval_hook_assert_plain_name(\"\${_nv}\" \"producer \${_tgt}.\${_nprop}\")
            endif()
            foreach(_cu IN LISTS _cfg_uppers)
                get_target_property(_nv_c \${_tgt} \${_nprop}_\${_cu})
                if(DEFINED _nv_c AND NOT _nv_c STREQUAL \"_nv_c-NOTFOUND\" AND NOT _nv_c STREQUAL \"\" AND NOT _nv_c MATCHES \"\\\\\\$<\")
                    _serval_hook_assert_plain_name(\"\${_nv_c}\" \"producer \${_tgt}.\${_nprop}_\${_cu}\")
                endif()
            endforeach()
        endforeach()
        # Pin a distinct COMPILE_PDB_NAME per target when unset so parallel MSVC builds
        # never share a toolset vc*.pdb and the manifest verifies the exact leaf.
        get_target_property(_cpn \${_tgt} COMPILE_PDB_NAME)
        if(NOT DEFINED _cpn OR _cpn STREQUAL \"_cpn-NOTFOUND\" OR _cpn STREQUAL \"\")
            set_target_properties(\${_tgt} PROPERTIES COMPILE_PDB_NAME \"serval_iso_\${_tgt}\")
        endif()
        if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
            get_target_property(_cpn_c \${_tgt} COMPILE_PDB_NAME_\${_serval_pin_active_cfg_upper})
            if(NOT DEFINED _cpn_c OR _cpn_c STREQUAL \"_cpn_c-NOTFOUND\" OR _cpn_c STREQUAL \"\")
                set_target_properties(\${_tgt} PROPERTIES COMPILE_PDB_NAME_\${_serval_pin_active_cfg_upper} \"serval_iso_\${_tgt}\")
            endif()
        endif()
        foreach(_nprop IN ITEMS COMPILE_PDB_NAME PDB_NAME)
            string(APPEND _manifest_content \"NAME|\${_tgt}.\${_nprop}|\$<TARGET_GENEX_EVAL:\${_tgt},\$<TARGET_PROPERTY:\${_tgt},\${_nprop}>>\\n\")
            if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
                string(APPEND _manifest_content \"NAME|\${_tgt}.\${_nprop}_\${_serval_pin_active_cfg_upper}|\$<TARGET_GENEX_EVAL:\${_tgt},\$<TARGET_PROPERTY:\${_tgt},\${_nprop}_\${_serval_pin_active_cfg_upper}>>\\n\")
            endif()
        endforeach()
        string(APPEND _manifest_content \"REQ|\${_tgt}.TARGET_FILE|\$<TARGET_FILE:\${_tgt}>\\n\")
        string(APPEND _manifest_content \"REQ|\${_tgt}.TARGET_LINKER_FILE|\$<TARGET_LINKER_FILE:\${_tgt}>\\n\")
        get_target_property(_ttype \${_tgt} TYPE)
        if(MSVC AND (_ttype STREQUAL \"SHARED_LIBRARY\" OR _ttype STREQUAL \"EXECUTABLE\"))
            string(APPEND _manifest_content \"OPT|\${_tgt}.TARGET_PDB_FILE|\$<TARGET_PDB_FILE:\${_tgt}>\\n\")
        endif()
    endforeach()
    if(_serval_pin_is_multi_config)
        file(GENERATE
            OUTPUT \"\${_serval_pin_manifest}\"
            CONTENT \"\${_manifest_content}\"
            CONDITION \$<CONFIG:\${_serval_pin_active_cfg}>
            NEWLINE_STYLE LF
        )
    else()
        file(GENERATE
            OUTPUT \"\${_serval_pin_manifest}\"
            CONTENT \"\${_manifest_content}\"
            NEWLINE_STYLE LF
        )
    endif()
    _serval_hook_publish_stamp(\"\${_serval_pin_stamp_dir}\" \"\${_serval_pin_stamp}\" \"\${_serval_pin_nonce}\")
endfunction()
cmake_language(DEFER CALL _serval_verify_prod_isolation)
")

# Post-toolchain pinning hook for the pure-C consumer + deferred isolation check +
# generated target-output manifest + fixed plain-data executable paths + verification stamp.
set(_cons_pin "${_root}/cons_pin.cmake")
file(WRITE "${_cons_pin}" "
set(_serval_pin_root ${_q_root_real})
set(_serval_pin_art ${_q_cons_art})
set(_serval_pin_stamp_dir ${_q_stamps_dir})
set(_serval_pin_stamp ${_q_cons_stamp})
set(_serval_pin_nonce ${_q_cons_nonce})
set(_serval_pin_manifest ${_q_cons_manifest})
set(_serval_pin_shared_path_file ${_q_cons_shared_path_file})
set(_serval_pin_static_path_file ${_q_cons_static_path_file})
set(_serval_pin_active_cfg ${_q_active_cfg})
set(_serval_pin_active_cfg_upper ${_q_active_cfg_upper})
set(_serval_pin_is_multi_config ${_q_is_multi_config})

${_hook_path_helper_code}

set(CMAKE_ENABLE_EXPORTS OFF CACHE BOOL \"\" FORCE)
set(CMAKE_ENABLE_EXPORTS OFF)

get_cmake_property(_all_vars VARIABLES)
foreach(_v IN LISTS _all_vars)
    if(_v MATCHES \"^CMAKE_(ARCHIVE|LIBRARY|RUNTIME|PDB|COMPILE_PDB)_OUTPUT_DIRECTORY(_(.+))?$\")
        set(_role \"\${CMAKE_MATCH_1}\")
        set(_cfg_sfx \"\${CMAKE_MATCH_3}\")
        if(NOT _cfg_sfx STREQUAL \"\")
            set(_pinned \"\${_serval_pin_art}/\${_role}/\${_cfg_sfx}\")
        else()
            set(_pinned \"\${_serval_pin_art}/\${_role}\")
        endif()
        set(\${_v} \"\${_pinned}\" CACHE PATH \"\" FORCE)
        set(\${_v} \"\${_pinned}\")
    endif()
endforeach()
foreach(_role IN ITEMS ARCHIVE LIBRARY RUNTIME PDB COMPILE_PDB)
    set(CMAKE_\${_role}_OUTPUT_DIRECTORY \"\${_serval_pin_art}/\${_role}\" CACHE PATH \"\" FORCE)
    set(CMAKE_\${_role}_OUTPUT_DIRECTORY \"\${_serval_pin_art}/\${_role}\")
    if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
        set(CMAKE_\${_role}_OUTPUT_DIRECTORY_\${_serval_pin_active_cfg_upper} \"\${_serval_pin_art}/\${_role}/\${_serval_pin_active_cfg_upper}\" CACHE PATH \"\" FORCE)
        set(CMAKE_\${_role}_OUTPUT_DIRECTORY_\${_serval_pin_active_cfg_upper} \"\${_serval_pin_art}/\${_role}/\${_serval_pin_active_cfg_upper}\")
    endif()
endforeach()

function(_serval_verify_cons_isolation)
    if(NOT _serval_pin_is_multi_config)
        if(NOT \"\${CMAKE_BUILD_TYPE}\" STREQUAL \"\${_serval_pin_active_cfg}\")
            message(FATAL_ERROR \"Isolated consumer CMAKE_BUILD_TYPE mismatch: got '\${CMAKE_BUILD_TYPE}' expected '\${_serval_pin_active_cfg}'\")
        endif()
    endif()
    get_cmake_property(_vars VARIABLES)
    foreach(_v IN LISTS _vars)
        if(_v MATCHES \"^CMAKE_(ARCHIVE|LIBRARY|RUNTIME|PDB|COMPILE_PDB)_OUTPUT_DIRECTORY(_.+)?$\" AND NOT \"\${\${_v}}\" STREQUAL \"\")
            _serval_hook_assert_inside(\"\${\${_v}}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_root}\" \"consumer \${_v}\")
        endif()
    endforeach()

    set(_cfg_uppers DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
        list(APPEND _cfg_uppers \"\${_serval_pin_active_cfg_upper}\")
    endif()
    if(NOT \"\${CMAKE_BUILD_TYPE}\" STREQUAL \"\")
        string(TOUPPER \"\${CMAKE_BUILD_TYPE}\" _bt_u)
        list(APPEND _cfg_uppers \"\${_bt_u}\")
    endif()
    foreach(_mc IN LISTS CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER \"\${_mc}\" _mc_u)
        list(APPEND _cfg_uppers \"\${_mc_u}\")
    endforeach()
    list(REMOVE_DUPLICATES _cfg_uppers)

    set(_manifest_content \"CFG|ACTIVE|\$<CONFIG>\\n\")
    foreach(_tgt IN ITEMS use_shared use_static)
        if(NOT TARGET \${_tgt})
            message(FATAL_ERROR \"Isolated consumer missing required target: \${_tgt}\")
        endif()
        get_target_property(_ee \${_tgt} ENABLE_EXPORTS)
        if(_ee)
            message(FATAL_ERROR \"Isolated consumer target \${_tgt} must have ENABLE_EXPORTS OFF\")
        endif()
        string(APPEND _manifest_content \"ZERO|\${_tgt}.ENABLE_EXPORTS|\$<BOOL:\$<TARGET_PROPERTY:\${_tgt},ENABLE_EXPORTS>>\\n\")
        foreach(_role IN ITEMS ARCHIVE LIBRARY RUNTIME PDB COMPILE_PDB)
            set(_prop \"\${_role}_OUTPUT_DIRECTORY\")
            get_target_property(_pv \${_tgt} \${_prop})
            if(DEFINED _pv AND NOT _pv STREQUAL \"_pv-NOTFOUND\" AND NOT _pv STREQUAL \"\" AND NOT _pv MATCHES \"\\\\\\$<\")
                _serval_hook_assert_inside(\"\${_pv}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_root}\" \"consumer \${_tgt}.\${_prop}\")
            endif()
            foreach(_cu IN LISTS _cfg_uppers)
                get_target_property(_pv_c \${_tgt} \${_prop}_\${_cu})
                if(DEFINED _pv_c AND NOT _pv_c STREQUAL \"_pv_c-NOTFOUND\" AND NOT _pv_c STREQUAL \"\" AND NOT _pv_c MATCHES \"\\\\\\$<\")
                    _serval_hook_assert_inside(\"\${_pv_c}\" \"\${CMAKE_CURRENT_BINARY_DIR}\" \"\${_serval_pin_root}\" \"consumer \${_tgt}.\${_prop}_\${_cu}\")
                endif()
            endforeach()
            string(APPEND _manifest_content \"PROP|\${_tgt}.\${_prop}|\$<TARGET_GENEX_EVAL:\${_tgt},\$<TARGET_PROPERTY:\${_tgt},\${_prop}>>\\n\")
            if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
                string(APPEND _manifest_content \"PROP|\${_tgt}.\${_prop}_\${_serval_pin_active_cfg_upper}|\$<TARGET_GENEX_EVAL:\${_tgt},\$<TARGET_PROPERTY:\${_tgt},\${_prop}_\${_serval_pin_active_cfg_upper}>>\\n\")
            endif()
        endforeach()
        foreach(_nprop IN ITEMS COMPILE_PDB_NAME PDB_NAME)
            get_target_property(_nv \${_tgt} \${_nprop})
            if(DEFINED _nv AND NOT _nv STREQUAL \"_nv-NOTFOUND\" AND NOT _nv STREQUAL \"\" AND NOT _nv MATCHES \"\\\\\\$<\")
                _serval_hook_assert_plain_name(\"\${_nv}\" \"consumer \${_tgt}.\${_nprop}\")
            endif()
            foreach(_cu IN LISTS _cfg_uppers)
                get_target_property(_nv_c \${_tgt} \${_nprop}_\${_cu})
                if(DEFINED _nv_c AND NOT _nv_c STREQUAL \"_nv_c-NOTFOUND\" AND NOT _nv_c STREQUAL \"\" AND NOT _nv_c MATCHES \"\\\\\\$<\")
                    _serval_hook_assert_plain_name(\"\${_nv_c}\" \"consumer \${_tgt}.\${_nprop}_\${_cu}\")
                endif()
            endforeach()
        endforeach()
        get_target_property(_cpn \${_tgt} COMPILE_PDB_NAME)
        if(NOT DEFINED _cpn OR _cpn STREQUAL \"_cpn-NOTFOUND\" OR _cpn STREQUAL \"\")
            set_target_properties(\${_tgt} PROPERTIES COMPILE_PDB_NAME \"serval_iso_\${_tgt}\")
        endif()
        if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
            get_target_property(_cpn_c \${_tgt} COMPILE_PDB_NAME_\${_serval_pin_active_cfg_upper})
            if(NOT DEFINED _cpn_c OR _cpn_c STREQUAL \"_cpn_c-NOTFOUND\" OR _cpn_c STREQUAL \"\")
                set_target_properties(\${_tgt} PROPERTIES COMPILE_PDB_NAME_\${_serval_pin_active_cfg_upper} \"serval_iso_\${_tgt}\")
            endif()
        endif()
        foreach(_nprop IN ITEMS COMPILE_PDB_NAME PDB_NAME)
            string(APPEND _manifest_content \"NAME|\${_tgt}.\${_nprop}|\$<TARGET_GENEX_EVAL:\${_tgt},\$<TARGET_PROPERTY:\${_tgt},\${_nprop}>>\\n\")
            if(NOT _serval_pin_active_cfg_upper STREQUAL \"\")
                string(APPEND _manifest_content \"NAME|\${_tgt}.\${_nprop}_\${_serval_pin_active_cfg_upper}|\$<TARGET_GENEX_EVAL:\${_tgt},\$<TARGET_PROPERTY:\${_tgt},\${_nprop}_\${_serval_pin_active_cfg_upper}>>\\n\")
            endif()
        endforeach()
        string(APPEND _manifest_content \"REQ|\${_tgt}.TARGET_FILE|\$<TARGET_FILE:\${_tgt}>\\n\")
        if(MSVC)
            string(APPEND _manifest_content \"OPT|\${_tgt}.TARGET_PDB_FILE|\$<TARGET_PDB_FILE:\${_tgt}>\\n\")
        endif()
    endforeach()
    if(_serval_pin_is_multi_config)
        file(GENERATE
            OUTPUT \"\${_serval_pin_manifest}\"
            CONTENT \"\${_manifest_content}\"
            CONDITION \$<CONFIG:\${_serval_pin_active_cfg}>
            NEWLINE_STYLE LF
        )
        file(GENERATE
            OUTPUT \"\${_serval_pin_shared_path_file}\"
            CONTENT \"\$<TARGET_FILE:use_shared>\"
            CONDITION \$<CONFIG:\${_serval_pin_active_cfg}>
            NEWLINE_STYLE LF
        )
        file(GENERATE
            OUTPUT \"\${_serval_pin_static_path_file}\"
            CONTENT \"\$<TARGET_FILE:use_static>\"
            CONDITION \$<CONFIG:\${_serval_pin_active_cfg}>
            NEWLINE_STYLE LF
        )
    else()
        file(GENERATE
            OUTPUT \"\${_serval_pin_manifest}\"
            CONTENT \"\${_manifest_content}\"
            NEWLINE_STYLE LF
        )
        file(GENERATE
            OUTPUT \"\${_serval_pin_shared_path_file}\"
            CONTENT \"\$<TARGET_FILE:use_shared>\"
            NEWLINE_STYLE LF
        )
        file(GENERATE
            OUTPUT \"\${_serval_pin_static_path_file}\"
            CONTENT \"\$<TARGET_FILE:use_static>\"
            NEWLINE_STYLE LF
        )
    endif()
    _serval_hook_publish_stamp(\"\${_serval_pin_stamp_dir}\" \"\${_serval_pin_stamp}\" \"\${_serval_pin_nonce}\")
endfunction()
cmake_language(DEFER CALL _serval_verify_cons_isolation)
")

function(_serval_verify_hook_and_manifest stamp_file expected_nonce manifest_file base_dir expected_req_csv expected_zero_csv target_csv phase_label)
    if(NOT EXISTS "${stamp_file}" OR IS_SYMLINK "${stamp_file}")
        _serval_fail("${phase_label}: isolation hook verification stamp missing (hook may have been shadowed by toolchain): ${stamp_file}")
    endif()
    file(READ "${stamp_file}" _got_nonce)
    if(NOT _got_nonce STREQUAL expected_nonce)
        _serval_fail("${phase_label}: isolation hook verification nonce mismatch")
    endif()
    if(NOT EXISTS "${manifest_file}" OR IS_SYMLINK "${manifest_file}")
        _serval_fail("${phase_label}: configuration-resolved target output manifest missing: ${manifest_file}")
    endif()
    string(REPLACE "," ";" _expected_reqs "${expected_req_csv}")
    set(_expected_zeros "")
    if(NOT expected_zero_csv STREQUAL "")
        string(REPLACE "," ";" _expected_zeros "${expected_zero_csv}")
    endif()
    string(REPLACE "," ";" _targets "${target_csv}")
    set(_seen_reqs "")
    set(_seen_zeros "")
    set(_cfg_seen 0)
    # Read verbatim UTF-8 bytes and split on '\n' without file(STRINGS) ASCII mangling
    # or CMake ';' list corruption.
    file(READ "${manifest_file}" _raw_manifest)
    while(NOT _raw_manifest STREQUAL "")
        string(FIND "${_raw_manifest}" "\n" _nl_pos)
        if(_nl_pos EQUAL -1)
            set(_line "${_raw_manifest}")
            set(_raw_manifest "")
        else()
            string(SUBSTRING "${_raw_manifest}" 0 ${_nl_pos} _line)
            math(EXPR _next_nl "${_nl_pos} + 1")
            string(SUBSTRING "${_raw_manifest}" ${_next_nl} -1 _raw_manifest)
        endif()
        string(REGEX REPLACE "\r$" "" _line "${_line}")
        if(_line STREQUAL "")
            continue()
        endif()
        if(_line MATCHES "^(CFG|REQ|OPT|PROP|NAME|ZERO)\\|([^|]+)\\|(.*)$")
            set(_kind "${CMAKE_MATCH_1}")
            set(_lbl "${CMAKE_MATCH_2}")
            set(_val "${CMAKE_MATCH_3}")
            if(_kind STREQUAL "CFG")
                if(NOT _lbl STREQUAL "ACTIVE")
                    _serval_fail("${phase_label}: unexpected CFG manifest label: ${_lbl}")
                endif()
                math(EXPR _cfg_seen "${_cfg_seen} + 1")
                if(_cfg_seen GREATER 1)
                    _serval_fail("${phase_label}: duplicate CFG|ACTIVE record in manifest")
                endif()
                if(NOT _val STREQUAL CFG)
                    _serval_fail("${phase_label}: effective configuration mismatch (got '${_val}', expected '${CFG}')")
                endif()
            elseif(_kind STREQUAL "REQ")
                if(_val STREQUAL "")
                    _serval_fail("${phase_label}: required target output path ${_lbl} is empty")
                endif()
                list(FIND _expected_reqs "${_lbl}" _exp_idx)
                if(_exp_idx EQUAL -1)
                    _serval_fail("${phase_label}: unexpected required manifest label: ${_lbl}")
                endif()
                list(FIND _seen_reqs "${_lbl}" _dup_idx)
                if(NOT _dup_idx EQUAL -1)
                    _serval_fail("${phase_label}: duplicate required manifest label: ${_lbl}")
                endif()
                list(APPEND _seen_reqs "${_lbl}")
                _serval_resolve_and_assert_inside("${_val}" "${base_dir}" "${_root_expected_real}" "${phase_label} ${_lbl}" TRUE)
            elseif(_kind STREQUAL "OPT")
                if(NOT _val STREQUAL "")
                    _serval_resolve_and_assert_inside("${_val}" "${base_dir}" "${_root_expected_real}" "${phase_label} ${_lbl}" TRUE)
                endif()
            elseif(_kind STREQUAL "PROP")
                if(NOT _val STREQUAL "")
                    _serval_resolve_and_assert_inside("${_val}" "${base_dir}" "${_root_expected_real}" "${phase_label} ${_lbl}" FALSE)
                    set("_mp_${_lbl}" "${_val}")
                endif()
            elseif(_kind STREQUAL "NAME")
                if(NOT _val STREQUAL "")
                    if(IS_ABSOLUTE "${_val}" OR _val MATCHES "[/\\\\]" OR _val MATCHES "\\.\\.")
                        _serval_fail("${phase_label}: ${_lbl} must be a plain filename without path components: ${_val}")
                    endif()
                    set("_mn_${_lbl}" "${_val}")
                endif()
            elseif(_kind STREQUAL "ZERO")
                if(NOT _val STREQUAL "0")
                    _serval_fail("${phase_label}: ${_lbl} must be disabled (got ${_val})")
                endif()
                list(FIND _expected_zeros "${_lbl}" _zexp_idx)
                if(_zexp_idx EQUAL -1)
                    _serval_fail("${phase_label}: unexpected ZERO manifest label: ${_lbl}")
                endif()
                list(FIND _seen_zeros "${_lbl}" _zdup_idx)
                if(NOT _zdup_idx EQUAL -1)
                    _serval_fail("${phase_label}: duplicate ZERO manifest label: ${_lbl}")
                endif()
                list(APPEND _seen_zeros "${_lbl}")
            endif()
        else()
            _serval_fail("${phase_label}: malformed manifest line: ${_line}")
        endif()
    endwhile()
    if(NOT _cfg_seen EQUAL 1)
        _serval_fail("${phase_label}: missing CFG|ACTIVE record in manifest")
    endif()
    foreach(_req_lbl IN LISTS _expected_reqs)
        list(FIND _seen_reqs "${_req_lbl}" _found_idx)
        if(_found_idx EQUAL -1)
            _serval_fail("${phase_label}: missing required target output manifest entry: ${_req_lbl}")
        endif()
    endforeach()
    foreach(_z_lbl IN LISTS _expected_zeros)
        list(FIND _seen_zeros "${_z_lbl}" _zfound_idx)
        if(_zfound_idx EQUAL -1)
            _serval_fail("${phase_label}: missing required ZERO manifest entry: ${_z_lbl}")
        endif()
    endforeach()
    # Verify pinned distinct COMPILE_PDB leaf (and any explicit PDB leaf) for every target.
    # Hash the canonical resolved path (lowercased on case-insensitive Win32/Apple targets)
    # so ';' in build dirs never splits a list and case/path-alias collisions are caught.
    foreach(_tgt IN LISTS _targets)
        set(_cpdir "")
        if(NOT _cfg_upper STREQUAL "" AND DEFINED "_mp_${_tgt}.COMPILE_PDB_OUTPUT_DIRECTORY_${_cfg_upper}")
            set(_cpdir "${_mp_${_tgt}.COMPILE_PDB_OUTPUT_DIRECTORY_${_cfg_upper}}")
        elseif(DEFINED "_mp_${_tgt}.COMPILE_PDB_OUTPUT_DIRECTORY")
            set(_cpdir "${_mp_${_tgt}.COMPILE_PDB_OUTPUT_DIRECTORY}")
        endif()
        set(_cpname "")
        if(NOT _cfg_upper STREQUAL "" AND DEFINED "_mn_${_tgt}.COMPILE_PDB_NAME_${_cfg_upper}")
            set(_cpname "${_mn_${_tgt}.COMPILE_PDB_NAME_${_cfg_upper}}")
        elseif(DEFINED "_mn_${_tgt}.COMPILE_PDB_NAME")
            set(_cpname "${_mn_${_tgt}.COMPILE_PDB_NAME}")
        endif()
        if(_cpdir STREQUAL "" OR _cpname STREQUAL "")
            _serval_fail("${phase_label}: ${_tgt} missing pinned COMPILE_PDB_OUTPUT_DIRECTORY or COMPILE_PDB_NAME")
        endif()
        set(_cp_leaf "${_cpdir}/${_cpname}.pdb")
        set(_cp_resolved "")
        _serval_resolve_and_assert_inside("${_cp_leaf}" "${base_dir}" "${_root_expected_real}" "${phase_label} ${_tgt}.COMPILE_PDB_LEAF" TRUE _cp_resolved)
        set(_cp_key_src "${_cp_resolved}")
        if(CMAKE_HOST_WIN32 OR _serval_meta_target_win32 OR CMAKE_HOST_APPLE OR _serval_meta_target_apple)
            string(TOLOWER "${_cp_key_src}" _cp_key_src)
        endif()
        string(SHA256 _cp_key "${_cp_key_src}")
        if(DEFINED "_seen_cpdb_${_cp_key}")
            _serval_fail("${phase_label}: targets share identical COMPILE_PDB leaf: ${_cp_resolved}")
        endif()
        set("_seen_cpdb_${_cp_key}" TRUE)

        set(_pdir "")
        if(NOT _cfg_upper STREQUAL "" AND DEFINED "_mp_${_tgt}.PDB_OUTPUT_DIRECTORY_${_cfg_upper}")
            set(_pdir "${_mp_${_tgt}.PDB_OUTPUT_DIRECTORY_${_cfg_upper}}")
        elseif(DEFINED "_mp_${_tgt}.PDB_OUTPUT_DIRECTORY")
            set(_pdir "${_mp_${_tgt}.PDB_OUTPUT_DIRECTORY}")
        endif()
        set(_pname "")
        if(NOT _cfg_upper STREQUAL "" AND DEFINED "_mn_${_tgt}.PDB_NAME_${_cfg_upper}")
            set(_pname "${_mn_${_tgt}.PDB_NAME_${_cfg_upper}}")
        elseif(DEFINED "_mn_${_tgt}.PDB_NAME")
            set(_pname "${_mn_${_tgt}.PDB_NAME}")
        endif()
        if(NOT _pdir STREQUAL "" AND NOT _pname STREQUAL "")
            _serval_resolve_and_assert_inside("${_pdir}/${_pname}.pdb" "${base_dir}" "${_root_expected_real}" "${phase_label} ${_tgt}.PDB_LEAF" TRUE)
        endif()
    endforeach()
endfunction()

# Keep ONLY non-path generator/config flags in lists; pass EVERY path-bearing argument
# directly as a quoted argument to execute_process() so ';' in paths never splits args.
set(_gen_args "")
if(NOT _serval_meta_generator STREQUAL "")
    list(APPEND _gen_args -G "${_serval_meta_generator}")
endif()
if(NOT _serval_meta_platform STREQUAL "")
    list(APPEND _gen_args -A "${_serval_meta_platform}")
endif()
if(NOT _serval_meta_toolset STREQUAL "")
    list(APPEND _gen_args -T "${_serval_meta_toolset}")
endif()
set(_bt_args "")
if(NOT _serval_meta_is_multi_config)
    list(APPEND _bt_args "-DCMAKE_BUILD_TYPE=${CFG}")
endif()
set(_cfg_cli_args "")
if(NOT CFG STREQUAL "")
    list(APPEND _cfg_cli_args --config "${CFG}")
endif()

# 1. Configure, verify isolation evidence & target output paths, then build & install private producer.
if(NOT _serval_meta_toolchain STREQUAL "")
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            -C "${_prod_init_cmake}"
            -S "${_serval_meta_source_dir}"
            -B "${_prod}"
            ${_gen_args}
            "-DCMAKE_TOOLCHAIN_FILE=${_serval_meta_toolchain}"
            ${_bt_args}
            "-DCMAKE_PROJECT_cheetah_rateless_INCLUDE=${_prod_pin}"
            -DCHEETAH_RATELESS_BUILD_TESTS=OFF
            -DCHEETAH_RATELESS_BUILD_BENCHMARKS=OFF
            -DCHEETAH_RATELESS_BUILD_EXAMPLES=OFF
            -DCHEETAH_RATELESS_INSTALL=ON
            "-DSERVAL_STREAM_ONLY=${_serval_meta_stream_only}"
            "-DCMAKE_INSTALL_PREFIX=${_pfx_real}"
            -DCMAKE_INSTALL_LIBDIR=lib
            -DCMAKE_INSTALL_INCLUDEDIR=include
            -DCMAKE_INSTALL_BINDIR=bin
            -DCMAKE_INSTALL_DATADIR=share
            -DCMAKE_INSTALL_DATAROOTDIR=share
            -DCMAKE_INSTALL_DOCDIR=share/doc/serval
        RESULT_VARIABLE _rc
    )
else()
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            -C "${_prod_init_cmake}"
            -S "${_serval_meta_source_dir}"
            -B "${_prod}"
            ${_gen_args}
            ${_bt_args}
            "-DCMAKE_PROJECT_cheetah_rateless_INCLUDE=${_prod_pin}"
            -DCHEETAH_RATELESS_BUILD_TESTS=OFF
            -DCHEETAH_RATELESS_BUILD_BENCHMARKS=OFF
            -DCHEETAH_RATELESS_BUILD_EXAMPLES=OFF
            -DCHEETAH_RATELESS_INSTALL=ON
            "-DSERVAL_STREAM_ONLY=${_serval_meta_stream_only}"
            "-DCMAKE_INSTALL_PREFIX=${_pfx_real}"
            -DCMAKE_INSTALL_LIBDIR=lib
            -DCMAKE_INSTALL_INCLUDEDIR=include
            -DCMAKE_INSTALL_BINDIR=bin
            -DCMAKE_INSTALL_DATADIR=share
            -DCMAKE_INSTALL_DATAROOTDIR=share
            -DCMAKE_INSTALL_DOCDIR=share/doc/serval
        RESULT_VARIABLE _rc
    )
endif()
if(NOT _rc EQUAL 0)
    _serval_fail("isolated producer configure failed (${_rc})")
endif()
# Require independent run-specific proof that _prod_pin executed AND every resolved
# target output path stays strictly inside canonical _root BEFORE building or installing!
_serval_verify_hook_and_manifest(
    "${_prod_stamp}" "${_prod_nonce}" "${_prod_manifest}" "${_prod}"
    "cheetah_rateless.TARGET_FILE,cheetah_rateless.TARGET_LINKER_FILE,serval_c.TARGET_FILE,serval_c.TARGET_LINKER_FILE,serval_shared.TARGET_FILE,serval_shared.TARGET_LINKER_FILE"
    ""
    "cheetah_rateless,serval_c,serval_shared"
    "isolated producer"
)

execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${_prod}" --target serval_c serval_shared --parallel ${_cfg_cli_args}
    RESULT_VARIABLE _rc
)
if(NOT _rc EQUAL 0)
    _serval_fail("isolated producer build failed (${_rc})")
endif()

# Require the owned install prefix to be real, symlink-free, and completely empty immediately before --install
# (escape glob metacharacters like '[' / ']' / '*' / '?' in _pfx so build dirs like build[ci] are enumerated literally).
if(IS_SYMLINK "${_pfx}" OR NOT IS_DIRECTORY "${_pfx}")
    _serval_fail("isolated install prefix is missing or symlinked before --install: ${_pfx}")
endif()
file(REAL_PATH "${_pfx}" _pfx_now_real)
if(NOT _pfx_now_real STREQUAL _pfx_real)
    _serval_fail("isolated install prefix canonical identity changed before --install: ${_pfx_now_real} != ${_pfx_real}")
endif()
_serval_resolve_and_assert_inside("${_pfx_now_real}" "${_root}" "${_root_expected_real}" "isolated install prefix" TRUE)
string(REGEX REPLACE "([]\\[*?])" "[\\1]" _pfx_glob "${_pfx}")
file(GLOB _pfx_entries LIST_DIRECTORIES TRUE "${_pfx_glob}/*")
file(GLOB _pfx_dot_entries LIST_DIRECTORIES TRUE "${_pfx_glob}/.?*")
foreach(_pe IN LISTS _pfx_entries _pfx_dot_entries)
    get_filename_component(_pbase "${_pe}" NAME)
    if(NOT _pbase STREQUAL "." AND NOT _pbase STREQUAL "..")
        _serval_fail("isolated install prefix must be empty before --install (found ${_pe})")
    endif()
endforeach()

execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${_prod}" --prefix "${_pfx_real}" ${_cfg_cli_args}
    RESULT_VARIABLE _rc
)
if(NOT _rc EQUAL 0)
    _serval_fail("isolated producer install failed (${_rc})")
endif()

# 2. Configure & verify isolation evidence + target output paths, then build fresh pure-C consumer.
configure_file("${_serval_meta_smoke_src}" "${_src}/main.c" COPYONLY)
file(WRITE "${_src}/CMakeLists.txt" "cmake_minimum_required(VERSION 3.22)
project(serval_pure_c_consumer LANGUAGES C)
set(_staged_pfx ${_q_pfx_real})
set(_staged_cfg_dir \"\${_staged_pfx}/lib/cmake/serval\")
set(serval_DIR \"\${_staged_cfg_dir}\" CACHE PATH \"\" FORCE)
set(serval_DIR \"\${_staged_cfg_dir}\")
find_package(serval CONFIG REQUIRED NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH PATHS \"\${_staged_cfg_dir}\")
file(REAL_PATH \"\${serval_CONFIG}\" _resolved_cfg_real)
string(FIND \"\${_resolved_cfg_real}/\" \"\${_staged_pfx}/\" _cfg_in_stage)
if(NOT _cfg_in_stage EQUAL 0)
    message(FATAL_ERROR \"serval_CONFIG (\${_resolved_cfg_real}) resolved outside staged prefix (\${_staged_pfx})\")
endif()
add_executable(use_shared main.c)
set_target_properties(use_shared PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    ENABLE_EXPORTS OFF
    SKIP_BUILD_RPATH ON
)
target_link_libraries(use_shared PRIVATE serval::serval_shared)
add_executable(use_static main.c)
set_target_properties(use_static PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    ENABLE_EXPORTS OFF
)
target_link_libraries(use_static PRIVATE serval::serval_c)
")

if(NOT _serval_meta_toolchain STREQUAL "")
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            -C "${_cons_init_cmake}"
            -S "${_src}"
            -B "${_bld}"
            ${_gen_args}
            "-DCMAKE_TOOLCHAIN_FILE=${_serval_meta_toolchain}"
            ${_bt_args}
            "-DCMAKE_PROJECT_serval_pure_c_consumer_INCLUDE=${_cons_pin}"
        RESULT_VARIABLE _rc
    )
else()
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            -C "${_cons_init_cmake}"
            -S "${_src}"
            -B "${_bld}"
            ${_gen_args}
            ${_bt_args}
            "-DCMAKE_PROJECT_serval_pure_c_consumer_INCLUDE=${_cons_pin}"
        RESULT_VARIABLE _rc
    )
endif()
if(NOT _rc EQUAL 0)
    _serval_fail("pure-C consumer configure failed (${_rc})")
endif()
# Require independent run-specific proof that _cons_pin executed AND every resolved
# consumer target output path stays strictly inside canonical _root BEFORE building!
_serval_verify_hook_and_manifest(
    "${_cons_stamp}" "${_cons_nonce}" "${_cons_manifest}" "${_bld}"
    "use_shared.TARGET_FILE,use_static.TARGET_FILE"
    "use_shared.ENABLE_EXPORTS,use_static.ENABLE_EXPORTS"
    "use_shared,use_static"
    "isolated consumer"
)
if(NOT EXISTS "${_cons_shared_path_file}" OR IS_SYMLINK "${_cons_shared_path_file}" OR
   NOT EXISTS "${_cons_static_path_file}" OR IS_SYMLINK "${_cons_static_path_file}")
    _serval_fail("isolated consumer missing generated executable path files")
endif()
file(READ "${_cons_shared_path_file}" _use_shared_exe)
file(READ "${_cons_static_path_file}" _use_static_exe)
string(REGEX REPLACE "\r?\n$" "" _use_shared_exe "${_use_shared_exe}")
string(REGEX REPLACE "\r?\n$" "" _use_static_exe "${_use_static_exe}")
_serval_resolve_and_assert_inside("${_use_shared_exe}" "${_bld}" "${_root_expected_real}" "consumer use_shared" TRUE)
_serval_resolve_and_assert_inside("${_use_static_exe}" "${_bld}" "${_root_expected_real}" "consumer use_static" TRUE)

execute_process(
    COMMAND "${CMAKE_COMMAND}" --build "${_bld}" --parallel ${_cfg_cli_args}
    RESULT_VARIABLE _rc
)
if(NOT _rc EQUAL 0)
    _serval_fail("pure-C consumer build failed (${_rc})")
endif()

# 3. Execute binaries natively (or via CMAKE_CROSSCOMPILING_EMULATOR when cross-compiling;
#    link-only verification if cross-compiling with no emulator configured).
#    Uses fixed plain-data $<TARGET_FILE:...> paths and target-platform loader setup.
if(NOT _serval_meta_is_cross OR _serval_meta_emulator)
    if(NOT EXISTS "${_use_shared_exe}" OR NOT EXISTS "${_use_static_exe}")
        _serval_fail("missing built consumer executables: ${_use_shared_exe} / ${_use_static_exe}")
    endif()
    _serval_resolve_and_assert_inside("${_use_shared_exe}" "${_bld}" "${_root_expected_real}" "built use_shared" TRUE)
    _serval_resolve_and_assert_inside("${_use_static_exe}" "${_bld}" "${_root_expected_real}" "built use_static" TRUE)
    if(_serval_meta_target_win32)
        get_filename_component(_shared_dir "${_use_shared_exe}" DIRECTORY)
        string(REGEX REPLACE "([]\\[*?])" "[\\1]" _pfx_bin_glob "${_pfx_real}/bin")
        file(GLOB _staged_dlls "${_pfx_bin_glob}/*.dll")
        foreach(_dll IN LISTS _staged_dlls)
            file(COPY "${_dll}" DESTINATION "${_shared_dir}")
        endforeach()
        if(CMAKE_HOST_WIN32)
            set(ENV{PATH} "${_pfx_real}/bin;$ENV{PATH}")
        endif()
    elseif(_serval_meta_target_apple)
        set(ENV{DYLD_LIBRARY_PATH} "${_pfx_real}/lib:$ENV{DYLD_LIBRARY_PATH}")
    elseif(_serval_meta_target_system_name STREQUAL "AIX")
        set(ENV{LIBPATH} "${_pfx_real}/lib:$ENV{LIBPATH}")
    elseif(_serval_meta_target_unix)
        set(ENV{LD_LIBRARY_PATH} "${_pfx_real}/lib:$ENV{LD_LIBRARY_PATH}")
    endif()
    foreach(_bin_exe IN ITEMS "${_use_shared_exe}" "${_use_static_exe}")
        if(_serval_meta_is_cross)
            execute_process(COMMAND ${_serval_meta_emulator} "${_bin_exe}" RESULT_VARIABLE _rc)
        else()
            execute_process(COMMAND "${_bin_exe}" RESULT_VARIABLE _rc)
        endif()
        if(NOT _rc EQUAL 0)
            _serval_fail("pure-C consumer ${_bin_exe} failed (${_rc})")
        endif()
    endforeach()
endif()
_serval_safe_cleanup()
]====])
        file(CONFIGURE
            OUTPUT "${_serval_c_installed_driver}"
            CONTENT "@_serval_c_installed_driver_code@"
            @ONLY
            NEWLINE_STYLE LF
        )
        add_test(
            NAME test_c_api_installed_pure_c
            COMMAND ${CMAKE_COMMAND} "-DCFG=$<CONFIG>" -P "${_serval_c_installed_driver}"
        )
    endif()
endif()

# ============================================================================
# Strictly Optional Language Binding CTest Hooks (ALL Default OFF)
# ============================================================================
if(_serval_c_build_tests)
    if(SERVAL_BUILD_PYTHON_EXAMPLES)
        set(_serval_py_test "${CMAKE_CURRENT_SOURCE_DIR}/examples/python/test_serval.py")
        if(NOT EXISTS "${_serval_py_test}")
            message(FATAL_ERROR "SERVAL_BUILD_PYTHON_EXAMPLES is ON, but missing entrypoint: ${_serval_py_test}")
        endif()
        if(CMAKE_CROSSCOMPILING)
            message(STATUS "Skipping test_python_bindings under CMAKE_CROSSCOMPILING (host Python cannot dlopen target shared libraries)")
        else()
            find_package(Python3 REQUIRED COMPONENTS Interpreter)
            add_test(
                NAME test_python_bindings
                COMMAND ${Python3_EXECUTABLE} "${_serval_py_test}"
            )
            set_tests_properties(test_python_bindings PROPERTIES
                ENVIRONMENT "SERVAL_LIB_PATH=$<TARGET_FILE:serval_shared>"
            )
        endif()
    endif()

    if(SERVAL_BUILD_RUST_EXAMPLES)
        set(_serval_rs_manifest "${CMAKE_CURRENT_SOURCE_DIR}/examples/rust/Cargo.toml")
        if(NOT EXISTS "${_serval_rs_manifest}")
            message(FATAL_ERROR "SERVAL_BUILD_RUST_EXAMPLES is ON, but missing entrypoint: ${_serval_rs_manifest}")
        endif()
        if(CMAKE_CROSSCOMPILING)
            set(_serval_rs_runner_var "")
            if(SERVAL_RUST_RUNNER)
                set(_serval_rs_runner_var SERVAL_RUST_RUNNER)
            elseif(CMAKE_CROSSCOMPILING_EMULATOR)
                set(_serval_rs_runner_var CMAKE_CROSSCOMPILING_EMULATOR)
            endif()
            if(NOT SERVAL_RUST_TARGET OR NOT _serval_rs_runner_var)
                message(STATUS
                    "Skipping test_rust_bindings under CMAKE_CROSSCOMPILING "
                    "(set SERVAL_RUST_TARGET and SERVAL_RUST_RUNNER or CMAKE_CROSSCOMPILING_EMULATOR to enable cross Cargo test execution)")
            else()
                find_program(SERVAL_CARGO_EXECUTABLE cargo REQUIRED)
                # Iterate the original list variable directly (preserving escaped `\;` within
                # a single argument) and append TOML-escaped strings directly to the array text
                # (escaping \, ", and all ASCII control chars including newlines).
                set(_serval_rs_runner_toml_body "")
                set(_serval_rs_runner_first TRUE)
                foreach(_arg IN LISTS ${_serval_rs_runner_var})
                    _serval_c_toml_escape("${_arg}" _arg_esc)
                    if(_serval_rs_runner_first)
                        set(_serval_rs_runner_first FALSE)
                    else()
                        string(APPEND _serval_rs_runner_toml_body ", ")
                    endif()
                    string(APPEND _serval_rs_runner_toml_body "\"${_arg_esc}\"")
                endforeach()
                _serval_c_toml_escape("${SERVAL_RUST_TARGET}" _serval_rs_target_esc)
                set(_serval_rs_runner_cfg "target.\"${_serval_rs_target_esc}\".runner=[${_serval_rs_runner_toml_body}]")
                add_test(
                    NAME test_rust_bindings
                    COMMAND ${SERVAL_CARGO_EXECUTABLE} test
                        --target "${SERVAL_RUST_TARGET}"
                        --config "${_serval_rs_runner_cfg}"
                        --manifest-path "${_serval_rs_manifest}"
                )
                set(_serval_rs_cross_env
                    "SERVAL_LIB_DIR=$<TARGET_LINKER_FILE_DIR:serval_shared>;SERVAL_SHARED_LIB_NAME=$<TARGET_LINKER_FILE_BASE_NAME:serval_shared>;SERVAL_STATIC_LIB_NAME=$<TARGET_LINKER_FILE_BASE_NAME:serval_c>;SERVAL_CORE_LIB_NAME=$<TARGET_LINKER_FILE_BASE_NAME:cheetah_rateless>;SERVAL_STATIC_DEPS_FILE=${_serval_c_static_deps_gen}"
                )
                if(WIN32)
                    string(APPEND _serval_rs_cross_env ";SERVAL_LINK_ONLY=1")
                endif()
                set_tests_properties(test_rust_bindings PROPERTIES
                    ENVIRONMENT "${_serval_rs_cross_env}"
                )
                if(WIN32)
                    set_tests_properties(test_rust_bindings PROPERTIES
                        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:serval_shared>"
                    )
                endif()
            endif()
        else()
            find_program(SERVAL_CARGO_EXECUTABLE cargo REQUIRED)
            add_test(
                NAME test_rust_bindings
                COMMAND ${SERVAL_CARGO_EXECUTABLE} test --manifest-path "${_serval_rs_manifest}"
            )
            set(_serval_rs_env
                "SERVAL_LIB_DIR=$<TARGET_LINKER_FILE_DIR:serval_shared>;SERVAL_SHARED_LIB_NAME=$<TARGET_LINKER_FILE_BASE_NAME:serval_shared>;SERVAL_STATIC_LIB_NAME=$<TARGET_LINKER_FILE_BASE_NAME:serval_c>;SERVAL_CORE_LIB_NAME=$<TARGET_LINKER_FILE_BASE_NAME:cheetah_rateless>;SERVAL_STATIC_DEPS_FILE=${_serval_c_static_deps_gen}"
            )
            if(WIN32)
                # On Windows with separate archive/runtime dirs (e.g. lib/Debug vs bin/Debug),
                # CTest puts the exact DLL dir on PATH while SERVAL_LINK_ONLY=1 allows build.rs
                # to accept the import library without requiring a co-located DLL copy.
                string(APPEND _serval_rs_env ";SERVAL_LINK_ONLY=1")
            endif()
            set_tests_properties(test_rust_bindings PROPERTIES
                ENVIRONMENT "${_serval_rs_env}"
            )
            if(WIN32)
                set_tests_properties(test_rust_bindings PROPERTIES
                    ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:serval_shared>"
                )
            endif()
        endif()
    endif()

    if(SERVAL_BUILD_GO_EXAMPLES)
        set(_serval_go_mod "${CMAKE_CURRENT_SOURCE_DIR}/examples/go/go.mod")
        if(NOT EXISTS "${_serval_go_mod}")
            message(FATAL_ERROR "SERVAL_BUILD_GO_EXAMPLES is ON, but missing entrypoint: ${_serval_go_mod}")
        endif()
        if(CMAKE_CROSSCOMPILING)
            message(STATUS "Skipping test_go_bindings under CMAKE_CROSSCOMPILING (host go test requires native target libraries)")
        else()
            find_program(SERVAL_GO_EXECUTABLE go REQUIRED)
            add_test(
                NAME test_go_bindings
                COMMAND ${SERVAL_GO_EXECUTABLE} test -count=1 -a -v -tags serval_custom_cgo ./...
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/examples/go"
            )
            # Go's cmd/internal/quoted.Split recognizes quotes only at argument start; quote
            # entire "-I..." / "-L..." operands and pass Unix rpath via separate -Xlinker args
            # so paths containing both spaces AND commas link cleanly.
            set(_serval_go_cflags "\"-I${CMAKE_CURRENT_SOURCE_DIR}/include\"")
            if(UNIX)
                set(_serval_go_ldflags "\"-L$<TARGET_LINKER_FILE_DIR:serval_shared>\" -Xlinker -rpath -Xlinker \"$<TARGET_FILE_DIR:serval_shared>\" -l$<TARGET_LINKER_FILE_BASE_NAME:serval_shared>")
            else()
                set(_serval_go_ldflags "\"-L$<TARGET_LINKER_FILE_DIR:serval_shared>\" -l$<TARGET_LINKER_FILE_BASE_NAME:serval_shared>")
            endif()
            set_tests_properties(test_go_bindings PROPERTIES
                ENVIRONMENT "CGO_CFLAGS=${_serval_go_cflags};CGO_LDFLAGS=${_serval_go_ldflags}"
            )
            if(WIN32)
                set_tests_properties(test_go_bindings PROPERTIES
                    ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:serval_shared>"
                )
            endif()
        endif()
    endif()
endif()
