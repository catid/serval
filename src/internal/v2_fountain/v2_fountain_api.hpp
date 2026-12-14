#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Internal C++ bridge header for Serval v2 Mode-1 Fountain (included by
// src/serval_v2_c.cpp when SERVAL_ENABLE_V2_FOUNTAIN=1).

#include <cstddef>
#include <cstdint>

#include "serval/serval_c.h"

namespace serval {
namespace v2 {
namespace fountain {

#if defined(SERVAL_V2_ISA_AUTO)

serval_status_t config_default(serval_v2_options_t* out_opts,
                               serval_wire_profile_t profile) noexcept;

serval_status_t workspace_bytes(const serval_v2_options_t* opts,
                                size_t* out_bytes) noexcept;

serval_status_t encode_block(const serval_v2_options_t* opts,
                             const uint8_t* const* src_ptrs,
                             const uint32_t* repair_ids,
                             uint8_t* const* out_repairs,
                             size_t repair_count,
                             void* workspace,
                             size_t workspace_bytes) noexcept;

serval_status_t decode_block(const serval_v2_options_t* opts,
                             const uint32_t* pkt_ids,
                             uint8_t* const* pkt_slots,
                             size_t pkt_count,
                             uint8_t* const* out_sources,
                             void* workspace,
                             size_t workspace_bytes) noexcept;

#endif  // defined(SERVAL_V2_ISA_AUTO)

}  // namespace fountain
}  // namespace v2
}  // namespace serval
