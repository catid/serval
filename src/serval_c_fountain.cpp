// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Zero-dependency C99 / C11 FFI Mode-1 Fountain wrappers for Serval (cheetah-rateless).
// Compiled strictly at baseline ISA with -fno-exceptions -fno-rtti; omitted under SERVAL_STREAM_ONLY=ON.

#include "internal/c_api/serval_c_internal.hpp"
#include "serval/fountain.hpp"

using namespace serval::c_api_detail;

namespace {

static_assert(sizeof(serval_fountain_config_t) == 24u, "serval_fountain_config_t size mismatch");
static_assert(offsetof(serval_fountain_config_t, direct_cauchy_max_erasures) == 0u);
static_assert(offsetof(serval_fountain_config_t, residual_fastpath_max_erasures) == 4u);
static_assert(offsetof(serval_fountain_config_t, dense_block_min_packets) == 8u);
static_assert(offsetof(serval_fountain_config_t, sparse_direct_max_count) == 12u);
static_assert(offsetof(serval_fountain_config_t, single_emit_cache_rows) == 16u);
static_assert(offsetof(serval_fountain_config_t, num_threads) == 20u);

static_assert(sizeof(serval_fountain_decode_stats_t) == 40u, "serval_fountain_decode_stats_t size mismatch");
static_assert(offsetof(serval_fountain_decode_stats_t, regime) == 0u);
static_assert(offsetof(serval_fountain_decode_stats_t, active_tier) == 4u);
static_assert(offsetof(serval_fountain_decode_stats_t, k) == 8u);
static_assert(offsetof(serval_fountain_decode_stats_t, domain_t) == 12u);
static_assert(offsetof(serval_fountain_decode_stats_t, lost_source_count) == 16u);
static_assert(offsetof(serval_fountain_decode_stats_t, repair_used_count) == 20u);
static_assert(offsetof(serval_fountain_decode_stats_t, dense_block_count) == 24u);
static_assert(offsetof(serval_fountain_decode_stats_t, sparse_repair_count) == 28u);
static_assert(offsetof(serval_fountain_decode_stats_t, max_coord) == 32u);
static_assert(offsetof(serval_fountain_decode_stats_t, reserved) == 36u);

static_assert(sizeof(serval_fountain_packet_header_t) == SERVAL_FOUNTAIN_HEADER_BYTES);
static_assert(offsetof(serval_fountain_packet_header_t, block_id) == 0u);
static_assert(offsetof(serval_fountain_packet_header_t, packet_id) == 4u);
static_assert(offsetof(serval_fountain_packet_header_t, k) == 8u);
static_assert(offsetof(serval_fountain_packet_header_t, payload_bytes) == 12u);


static_assert(SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES == serval::FountainPacketHeader::kMinCompactBytes);
static_assert(SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES == serval::FountainPacketHeader::kMaxCompactBytes);
static_assert(SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES == serval::FountainPacketHeader::kSessionId4Bytes);
static_assert(SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES ==
              serval::FountainPacketHeader::kSessionBlk16Id4Bytes);
static_assert(SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES ==
              serval::FountainPacketHeader::kSessionBlk32Id4Bytes);

static_assert(static_cast<uint32_t>(serval::FountainDecodeRegime::None) == SERVAL_FOUNTAIN_REGIME_NONE);
static_assert(static_cast<uint32_t>(serval::FountainDecodeRegime::ZeroLoss) == SERVAL_FOUNTAIN_REGIME_ZERO_LOSS);
static_assert(static_cast<uint32_t>(serval::FountainDecodeRegime::RegimeA_Direct) == SERVAL_FOUNTAIN_REGIME_A_DIRECT);
static_assert(static_cast<uint32_t>(serval::FountainDecodeRegime::RegimeA_Residual) == SERVAL_FOUNTAIN_REGIME_A_RESIDUAL);
static_assert(static_cast<uint32_t>(serval::FountainDecodeRegime::RegimeB_Dense) == SERVAL_FOUNTAIN_REGIME_B_DENSE);
static_assert(static_cast<uint32_t>(serval::FountainDecodeRegime::RegimeC_Sparse) == SERVAL_FOUNTAIN_REGIME_C_SPARSE);
static_assert(static_cast<uint32_t>(serval::FountainDecodeRegime::RegimeBC_Hybrid) == SERVAL_FOUNTAIN_REGIME_BC_HYBRID);

static_assert(static_cast<uint32_t>(serval::FountainCachePolicy::Full) == SERVAL_FOUNTAIN_CACHE_FULL);
static_assert(static_cast<uint32_t>(serval::FountainCachePolicy::NoDfs) == SERVAL_FOUNTAIN_CACHE_NO_DFS);
static_assert(static_cast<uint32_t>(serval::FountainCachePolicy::Minimal) == SERVAL_FOUNTAIN_CACHE_MINIMAL);

static_assert(sizeof(serval_random_repair_index_mode_t) == 4u,
              "serval_random_repair_index_mode_t must be fixed 32-bit");
static_assert(static_cast<uint32_t>(serval::RandomRepairIndexMode::Balanced) ==
              SERVAL_RANDOM_REPAIR_INDEX_BALANCED);
static_assert(static_cast<uint32_t>(serval::RandomRepairIndexMode::Fast) ==
              SERVAL_RANDOM_REPAIR_INDEX_FAST);
static_assert(static_cast<uint32_t>(serval::RandomRepairIndexMode::Compact) ==
              SERVAL_RANDOM_REPAIR_INDEX_COMPACT);


inline serval_fountain_decode_regime_t to_c_regime(serval::FountainDecodeRegime r) noexcept {
    return static_cast<serval_fountain_decode_regime_t>(static_cast<uint8_t>(r));
}

inline bool to_cpp_cache_policy(serval_fountain_cache_policy_t p,
                                serval::FountainCachePolicy& out) noexcept {
    switch (p) {
        case SERVAL_FOUNTAIN_CACHE_FULL:    out = serval::FountainCachePolicy::Full; return true;
        case SERVAL_FOUNTAIN_CACHE_NO_DFS:  out = serval::FountainCachePolicy::NoDfs; return true;
        case SERVAL_FOUNTAIN_CACHE_MINIMAL: out = serval::FountainCachePolicy::Minimal; return true;
        default: return false;
    }
}

inline serval_fountain_cache_policy_t to_c_cache_policy(serval::FountainCachePolicy p) noexcept {
    return static_cast<serval_fountain_cache_policy_t>(static_cast<uint8_t>(p));
}

inline bool to_cpp_random_repair_index_mode(serval_random_repair_index_mode_t m,
                                            serval::RandomRepairIndexMode& out) noexcept {
    switch (m) {
        case SERVAL_RANDOM_REPAIR_INDEX_BALANCED: out = serval::RandomRepairIndexMode::Balanced; return true;
        case SERVAL_RANDOM_REPAIR_INDEX_FAST:     out = serval::RandomRepairIndexMode::Fast; return true;
        case SERVAL_RANDOM_REPAIR_INDEX_COMPACT:  out = serval::RandomRepairIndexMode::Compact; return true;
        default: return false;
    }
}

inline serval_random_repair_index_mode_t to_c_random_repair_index_mode(
    serval::RandomRepairIndexMode m) noexcept {
    return static_cast<serval_random_repair_index_mode_t>(static_cast<uint8_t>(m));
}


// Fieldwise conversion between C and C++ FountainPacketHeader / RepairHeader (zero strict-aliasing UB).
// Omitted fields (`block_id` for validate/session_id4; `repair_seq` for compact/relative Mode 2)
// are NOT read from `h` so C callers with indeterminate omitted members never trigger UB.
inline serval::FountainPacketHeader to_cpp_fountain_header(
    const serval_fountain_packet_header_t& h,
    bool read_block_id = true) noexcept {
    serval::FountainPacketHeader out{};
    out.block_id = read_block_id ? h.block_id : 0u;
    out.packet_id = h.packet_id;
    out.k = h.k;
    out.payload_bytes = h.payload_bytes;
    return out;
}

inline serval_fountain_packet_header_t to_c_fountain_header(
    const serval::FountainPacketHeader& h) noexcept {
    serval_fountain_packet_header_t out{};
    out.block_id = h.block_id;
    out.packet_id = h.packet_id;
    out.k = h.k;
    out.payload_bytes = h.payload_bytes;
    return out;
}


inline bool fountain_config_equal(const serval::FountainConfig& a,
                                  const serval::FountainConfig& b) noexcept {
    return a.direct_cauchy_max_erasures == b.direct_cauchy_max_erasures &&
           a.residual_fastpath_max_erasures == b.residual_fastpath_max_erasures &&
           a.dense_block_min_packets == b.dense_block_min_packets &&
           a.sparse_direct_max_count == b.sparse_direct_max_count &&
           a.single_emit_cache_rows == b.single_emit_cache_rows &&
           a.max_parallel_threads == b.max_parallel_threads &&
           a.parallel_min_slab_bytes == b.parallel_min_slab_bytes &&
           a.parallel_min_work_bytes == b.parallel_min_work_bytes &&
           a.incremental_epoch_rebase == b.incremental_epoch_rebase;
}


inline serval_fountain_config_t default_c_fountain_config() noexcept {
    const serval::FountainConfig def{};
    serval_fountain_config_t out{};
    out.direct_cauchy_max_erasures = def.direct_cauchy_max_erasures;
    out.residual_fastpath_max_erasures = def.residual_fastpath_max_erasures;
    out.dense_block_min_packets = def.dense_block_min_packets;
    out.sparse_direct_max_count = def.sparse_direct_max_count;
    out.single_emit_cache_rows = def.single_emit_cache_rows;
    out.num_threads = 1u;
    return out;
}

inline serval_status_t parse_fountain_config(const serval_fountain_config_t& c_cfg,
                                             serval::FountainConfig& out_cpp,
                                             uint32_t& out_eff_threads) noexcept {
    if (c_cfg.num_threads > SERVAL_MAX_THREADS) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    out_eff_threads = (c_cfg.num_threads <= 1u) ? 1u : c_cfg.num_threads;
    out_cpp = serval::FountainConfig{};
    out_cpp.direct_cauchy_max_erasures = c_cfg.direct_cauchy_max_erasures;
    out_cpp.residual_fastpath_max_erasures = c_cfg.residual_fastpath_max_erasures;
    out_cpp.dense_block_min_packets = c_cfg.dense_block_min_packets;
    out_cpp.sparse_direct_max_count = c_cfg.sparse_direct_max_count;
    out_cpp.single_emit_cache_rows = c_cfg.single_emit_cache_rows;
    out_cpp.max_parallel_threads = (out_eff_threads > 1u) ? out_eff_threads : 0u;
    return SERVAL_STATUS_OK;
}


inline serval_status_t validate_fountain_k_s(uint32_t k, size_t packet_bytes) noexcept {
    if (k == 0u || k > serval::FountainEncoder::kMaxK) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (packet_bytes == 0u || serval::FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    return SERVAL_STATUS_OK;
}

inline bool is_valid_fountain_packet_len(uint32_t k,
                                         size_t packet_bytes,
                                         uint32_t packet_id,
                                         size_t len) noexcept {
    const size_t wire_aligned = serval::FountainEncoder::max_repair_wire_bytes(packet_bytes);
    if (wire_aligned == 0u) {
        return false;
    }
    if (packet_id < k || serval::FountainEncoder::packet_tier(k, packet_id) == serval::Tier::Tier8) {
        return len == packet_bytes || len == wire_aligned;
    }
    return len == wire_aligned;
}

inline void write_c_decode_stats(const serval::FountainDecodeStats& s,
                                 serval_fountain_decode_stats_t& out) noexcept {
    out.regime = to_c_regime(s.regime);
    out.active_tier = to_c_tier(s.active_tier);
    out.k = s.k;
    out.domain_t = s.domain_t;
    out.lost_source_count = s.lost_source_count;
    out.repair_used_count = s.repair_used_count;
    out.dense_block_count = s.dense_block_count;
    out.sparse_repair_count = s.sparse_repair_count;
    out.max_coord = s.max_coord;
    out.reserved = 0u;
}

// Shared exact call-scoped scratch layout for const Fountain emission and stateless block decode:
//   C++ Workspace of EXACT W = align_up(core_ws_bytes, 64) bytes at aligned_base,
//   followed strictly after W by naturally aligned C pointer tables P1, P2 so C++
//   core workspace claims (e.g. FountainDecoder::decode_block_stateless) never alias P1/P2.
//   External bound: 63 + (W + P1 + P2) guarantees sufficiency for ANY pointer alignment.
struct CallScratchLayout {
    size_t ws_bytes = 0u;
    size_t ptr_offset = 0u;
    size_t ptr1_bytes = 0u;
    size_t ptr2_offset = 0u;
    size_t ptr2_bytes = 0u;
    size_t aligned_total = 0u;
    size_t external_total = 0u;
};

[[nodiscard]] inline bool compute_call_scratch_layout(
    size_t core_ws_bytes,
    size_t ptr1_count,
    size_t ptr2_count,
    CallScratchLayout& out) noexcept {
    out = CallScratchLayout{};
    constexpr size_t kAlign = serval::kWorkspaceAlignment;
    static_assert(kAlign == 64u, "CallScratchLayout alignment must match 64-byte workspace slack");
    static_assert(kAlign >= alignof(void*),
                  "Workspace alignment must satisfy pointer alignment");

    if (core_ws_bytes > std::numeric_limits<size_t>::max() - (kAlign - 1u)) {
        return false;
    }
    const size_t ws_aligned = (core_ws_bytes + (kAlign - 1u)) & ~(kAlign - 1u);

    size_t p1_bytes = 0u;
    size_t p2_bytes = 0u;
    if (!checked_mul_size(ptr1_count, sizeof(void*), p1_bytes) ||
        !checked_mul_size(ptr2_count, sizeof(void*), p2_bytes)) {
        return false;
    }
    size_t total_end = ws_aligned;
    const size_t p1_off = total_end;
    if (!checked_add_size(total_end, p1_bytes, total_end)) {
        return false;
    }
    const size_t p2_off = total_end;
    if (!checked_add_size(total_end, p2_bytes, total_end)) {
        return false;
    }

    size_t ext_total = 0u;
    if (!checked_add_size(total_end, kAlign - 1u, ext_total)) {
        return false;
    }

    out.ws_bytes = ws_aligned;
    out.ptr_offset = p1_off;
    out.ptr1_bytes = p1_bytes;
    out.ptr2_offset = p2_off;
    out.ptr2_bytes = p2_bytes;
    out.aligned_total = total_end;
    out.external_total = ext_total;
    return true;
}

// Dual-mode call-scoped scratch storage (external zero-alloc OR temporary aligned auto-alloc,
// with zero unnecessary full-buffer memset of multi-MiB FFT workspace).
class ScopedCallScratch {
public:
    ScopedCallScratch() noexcept = default;
    ~ScopedCallScratch() noexcept {
        if (owned_ != nullptr) {
            serval::aligned_free_bytes(owned_);
            owned_ = nullptr;
        }
    }
    ScopedCallScratch(const ScopedCallScratch&) = delete;
    ScopedCallScratch& operator=(const ScopedCallScratch&) = delete;

    [[nodiscard]] serval_status_t acquire(void* ext_scratch,
                                          size_t ext_bytes,
                                          size_t aligned_needed,
                                          size_t min_ext_bytes) noexcept {
        if (ext_scratch != nullptr) {
            if (range_wraps(ext_scratch, ext_bytes)) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
            if (ext_bytes < min_ext_bytes) {
                return SERVAL_STATUS_WORKSPACE_TOO_SMALL;
            }
            constexpr uintptr_t kMask = static_cast<uintptr_t>(serval::kWorkspaceAlignment - 1u);
            const uintptr_t raw = reinterpret_cast<uintptr_t>(ext_scratch);
            if (raw > std::numeric_limits<uintptr_t>::max() - kMask) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
            const uintptr_t aligned_addr = (raw + kMask) & ~kMask;
            const size_t pad = static_cast<size_t>(aligned_addr - raw);
            if (pad > ext_bytes || (ext_bytes - pad) < aligned_needed) {
                return SERVAL_STATUS_WORKSPACE_TOO_SMALL;
            }
            base_ = reinterpret_cast<uint8_t*>(aligned_addr);
            return SERVAL_STATUS_OK;
        }
        if (ext_bytes != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (aligned_needed == 0u) {
            base_ = nullptr;
            return SERVAL_STATUS_OK;
        }
        void* raw = serval::aligned_alloc_bytes(aligned_needed, serval::kWorkspaceAlignment);
        if (raw == nullptr) {
            return SERVAL_STATUS_OUT_OF_MEMORY;
        }
        owned_ = raw;
        base_ = static_cast<uint8_t*>(raw);
        return SERVAL_STATUS_OK;
    }

    [[nodiscard]] uint8_t* data() noexcept { return base_; }

private:
    void* owned_ = nullptr;
    uint8_t* base_ = nullptr;
};

}  // namespace

struct serval_fountain_encoder {
    serval::Workspace ws;
    serval::Workspace scratch;
    serval::FountainEncoder impl;
    CThreadPool* owned_pool = nullptr;
    serval_thread_pool* shared_pool = nullptr;
    serval_fountain_config_t c_cfg = default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    serval::FountainCachePolicy cache_policy = serval::FountainCachePolicy::Full;
    uint32_t eff_threads = 1u;
    uint32_t k = 0u;
    size_t packet_bytes = 0u;
    AlignedArray<const uint8_t*> src_ptrs_buf;
    AlignedArray<uint8_t*> out_ptrs_buf;
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    size_t last_scratch_hwm = 0u;
#endif

    ~serval_fountain_encoder() noexcept {
        impl = serval::FountainEncoder{};
        c_pool_destroy(owned_pool);
        owned_pool = nullptr;
        serval_thread_pool::release(shared_pool);
        shared_pool = nullptr;
    }

    serval::ParallelForFn parallel_for() noexcept {
        if (shared_pool != nullptr) {
            return shared_pool->parallel_for();
        }
        return (owned_pool != nullptr) ? c_pool_parallel_for_fn(owned_pool) : serval::ParallelForFn{};
    }

    const CThreadPool* active_pool() const noexcept {
        return (shared_pool != nullptr) ? shared_pool->pool : owned_pool;
    }
};

struct serval_fountain_decoder {
    serval::Workspace ws;
    serval::FountainDecoder impl;
    CThreadPool* owned_pool = nullptr;
    serval_thread_pool* shared_pool = nullptr;
    serval_fountain_config_t c_cfg = default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    uint32_t k = 0u;
    size_t packet_bytes = 0u;
    size_t req_ws_1t = 0u;
    size_t req_ws_mt = 0u;
    AlignedArray<uint8_t*> out_ptrs_buf;

    ~serval_fountain_decoder() noexcept {
        impl = serval::FountainDecoder{};
        c_pool_destroy(owned_pool);
        owned_pool = nullptr;
        serval_thread_pool::release(shared_pool);
        shared_pool = nullptr;
    }

    serval::ParallelForFn parallel_for() noexcept {
        if (shared_pool != nullptr) {
            return shared_pool->parallel_for();
        }
        return (owned_pool != nullptr) ? c_pool_parallel_for_fn(owned_pool) : serval::ParallelForFn{};
    }

    const CThreadPool* active_pool() const noexcept {
        return (shared_pool != nullptr) ? shared_pool->pool : owned_pool;
    }
};

struct serval_fountain_random_repair_index {
    serval::Workspace ws;
    serval::FountainRandomRepairIndex impl;
    const serval_fountain_encoder_t* parent_enc = nullptr;
    uint32_t k = 0u;
    size_t packet_bytes = 0u;
    serval_random_repair_index_mode_t mode = SERVAL_RANDOM_REPAIR_INDEX_BALANCED;

    ~serval_fountain_random_repair_index() noexcept {
        impl = serval::FountainRandomRepairIndex{};
        parent_enc = nullptr;
    }
};

struct serval_fountain_decode_plan {
    serval::Workspace ws;
    serval::FountainDecodePlan impl;
    AlignedArray<uint32_t> packet_ids_copy;
    AlignedArray<uint8_t> src_present;
    uint32_t k = 0u;
    uint32_t input_packet_count = 0u;

    ~serval_fountain_decode_plan() noexcept {
        impl = serval::FountainDecodePlan{};
    }
};


extern "C" {

// ============================================================================
// Mode 1: Pure Helpers & Framing
// ============================================================================

SERVAL_C_API const char* SERVAL_CALL serval_fountain_regime_name(
    serval_fountain_decode_regime_t regime) {
    switch (regime) {
        case SERVAL_FOUNTAIN_REGIME_NONE:       return serval::fountain_regime_name(serval::FountainDecodeRegime::None);
        case SERVAL_FOUNTAIN_REGIME_ZERO_LOSS:  return serval::fountain_regime_name(serval::FountainDecodeRegime::ZeroLoss);
        case SERVAL_FOUNTAIN_REGIME_A_DIRECT:   return serval::fountain_regime_name(serval::FountainDecodeRegime::RegimeA_Direct);
        case SERVAL_FOUNTAIN_REGIME_A_RESIDUAL: return serval::fountain_regime_name(serval::FountainDecodeRegime::RegimeA_Residual);
        case SERVAL_FOUNTAIN_REGIME_B_DENSE:    return serval::fountain_regime_name(serval::FountainDecodeRegime::RegimeB_Dense);
        case SERVAL_FOUNTAIN_REGIME_C_SPARSE:   return serval::fountain_regime_name(serval::FountainDecodeRegime::RegimeC_Sparse);
        case SERVAL_FOUNTAIN_REGIME_BC_HYBRID:  return serval::fountain_regime_name(serval::FountainDecodeRegime::RegimeBC_Hybrid);
        default:                                return "Unknown";
    }
}

SERVAL_C_API const char* SERVAL_CALL serval_random_repair_index_mode_name(
    serval_random_repair_index_mode_t mode) {
    switch (mode) {
        case SERVAL_RANDOM_REPAIR_INDEX_BALANCED: return "Balanced";
        case SERVAL_RANDOM_REPAIR_INDEX_FAST:     return "Fast";
        case SERVAL_RANDOM_REPAIR_INDEX_COMPACT:  return "Compact";
        default:                                  return "Unknown";
    }
}

SERVAL_C_API void SERVAL_CALL serval_fountain_config_default(serval_fountain_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    *out_cfg = default_c_fountain_config();
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_domain_size(uint32_t k) {
    return serval::FountainEncoder::domain_size(k);
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_max_repair_count(uint32_t k) {
    return serval::FountainEncoder::max_repair_count(k);
}

SERVAL_C_API int SERVAL_CALL serval_fountain_is_source_packet(uint32_t k, uint32_t packet_id) {
    return serval::FountainEncoder::is_source_packet(k, packet_id) ? 1 : 0;
}

SERVAL_C_API int SERVAL_CALL serval_fountain_is_valid_packet_id(uint32_t k, uint32_t packet_id) {
    return serval::FountainEncoder::is_valid_packet_id(k, packet_id) ? 1 : 0;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_repair_packet_id(uint32_t k, uint32_t repair_idx) {
    return serval::FountainEncoder::repair_packet_id(k, repair_idx);
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_repair_coord(uint32_t k, uint32_t repair_idx) {
    return serval::FountainEncoder::repair_coord(k, repair_idx);
}

SERVAL_C_API uint64_t SERVAL_CALL serval_fountain_packet_id_to_coord(uint32_t k, uint32_t packet_id) {
    return serval::FountainEncoder::packet_id_to_coord64(k, packet_id);
}

SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_packet_tier(uint32_t k, uint32_t packet_id) {
    if (!serval::FountainEncoder::is_valid_packet_id(k, packet_id)) {
        return SERVAL_TIER_INVALID;
    }
    return to_c_tier(serval::FountainEncoder::packet_tier(k, packet_id));
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_max_repair_wire_bytes(size_t packet_bytes) {
    return serval::FountainEncoder::max_repair_wire_bytes(packet_bytes);
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_packet_wire_bytes(
    size_t packet_bytes,
    uint32_t k,
    uint32_t packet_id) {
    return serval::FountainEncoder::packet_wire_bytes(packet_bytes, k, packet_id);
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_repair_wire_bytes_for_index(
    size_t packet_bytes,
    uint32_t k,
    uint32_t repair_idx) {
    return serval::FountainEncoder::repair_wire_bytes_for_index(packet_bytes, k, repair_idx);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_FOUNTAIN_HEADER_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st =
        check_disjoint_ranges(hdr, sizeof(*hdr), out_buf, SERVAL_FOUNTAIN_HEADER_BYTES);
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }
    serval::FountainPacketHeader checked{};
    if (!serval::FountainPacketHeader::make(
            hdr->block_id, hdr->packet_id, hdr->k, hdr->payload_bytes, checked)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    put_le32(out_buf + 0u, checked.block_id);
    put_le32(out_buf + 4u, checked.packet_id);
    put_le32(out_buf + 8u, checked.k);
    put_le32(out_buf + 12u, checked.payload_bytes);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_fountain_packet_header_t* out_hdr) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < SERVAL_FOUNTAIN_HEADER_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st =
        check_disjoint_ranges(in_buf, SERVAL_FOUNTAIN_HEADER_BYTES, out_hdr, sizeof(*out_hdr));
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }
    const uint32_t blk = get_le32(in_buf + 0u);
    const uint32_t pid = get_le32(in_buf + 4u);
    const uint32_t k = get_le32(in_buf + 8u);
    const uint32_t pb = get_le32(in_buf + 12u);
    serval::FountainPacketHeader checked{};
    if (!serval::FountainPacketHeader::make(blk, pid, k, pb, checked)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    out_hdr->block_id = checked.block_id;
    out_hdr->packet_id = checked.packet_id;
    out_hdr->k = checked.k;
    out_hdr->payload_bytes = checked.payload_bytes;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_fountain_header_validate(
    const serval_fountain_packet_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0;
    }
    return to_cpp_fountain_header(*hdr, false).validate() ? 1 : 0;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_header_compact_size_from_tag(uint8_t tag) {
    return serval::FountainPacketHeader::compact_encoded_size_from_tag(tag);
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_header_compact_size(
    const serval_fountain_packet_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return to_cpp_fountain_header(*hdr).compact_serialized_size();
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize_compact(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::FountainPacketHeader cpp_hdr = to_cpp_fountain_header(*hdr);
    const size_t need = cpp_hdr.compact_serialized_size();
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, out_cap, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st =
        cpp_hdr.serialize_compact(serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize_compact(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_fountain_packet_header_t* out_hdr,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_hdr, sizeof(*out_hdr)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t need = serval::FountainPacketHeader::compact_encoded_size_from_tag(in_buf[0]);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, in_bytes, out_hdr, sizeof(*out_hdr), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::FountainPacketHeader cpp_hdr{};
    size_t consumed = 0u;
    const serval::Status st = serval::FountainPacketHeader::deserialize_compact(
        serval::ConstByteSpan{in_buf, in_bytes}, cpp_hdr, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_hdr = to_c_fountain_header(cpp_hdr);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize_session_id4(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(hdr, sizeof(*hdr), out_buf, out_cap);
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    const serval::FountainPacketHeader cpp_hdr = to_cpp_fountain_header(*hdr, false);
    return to_c_status(cpp_hdr.serialize_session_id4(serval::ByteSpan{out_buf, out_cap}));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize_session_id4(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint32_t session_block_id,
    uint32_t session_k,
    uint32_t session_s,
    serval_fountain_packet_header_t* out_hdr) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(in_buf, in_bytes, out_hdr, sizeof(*out_hdr));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::FountainPacketHeader cpp_hdr{};
    const serval::Status st = serval::FountainPacketHeader::deserialize_session_id4(
        serval::ConstByteSpan{in_buf, in_bytes}, session_block_id, session_k, session_s, cpp_hdr);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_hdr = to_c_fountain_header(cpp_hdr);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize_session_blk16_id4(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(hdr, sizeof(*hdr), out_buf, out_cap);
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    const serval::FountainPacketHeader cpp_hdr = to_cpp_fountain_header(*hdr);
    return to_c_status(cpp_hdr.serialize_session_blk16_id4(serval::ByteSpan{out_buf, out_cap}));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize_session_blk16_id4(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint32_t session_k,
    uint32_t session_s,
    serval_fountain_packet_header_t* out_hdr) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(in_buf, in_bytes, out_hdr, sizeof(*out_hdr));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::FountainPacketHeader cpp_hdr{};
    const serval::Status st = serval::FountainPacketHeader::deserialize_session_blk16_id4(
        serval::ConstByteSpan{in_buf, in_bytes}, session_k, session_s, cpp_hdr);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_hdr = to_c_fountain_header(cpp_hdr);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_serialize_session_blk32_id4(
    const serval_fountain_packet_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(hdr, sizeof(*hdr), out_buf, out_cap);
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    const serval::FountainPacketHeader cpp_hdr = to_cpp_fountain_header(*hdr);
    return to_c_status(cpp_hdr.serialize_session_blk32_id4(serval::ByteSpan{out_buf, out_cap}));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_header_deserialize_session_blk32_id4(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint32_t session_k,
    uint32_t session_s,
    serval_fountain_packet_header_t* out_hdr) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(in_buf, in_bytes, out_hdr, sizeof(*out_hdr));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::FountainPacketHeader cpp_hdr{};
    const serval::Status st = serval::FountainPacketHeader::deserialize_session_blk32_id4(
        serval::ConstByteSpan{in_buf, in_bytes}, session_k, session_s, cpp_hdr);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_hdr = to_c_fountain_header(cpp_hdr);
    return SERVAL_STATUS_OK;
}

// ============================================================================
// Mode 1: Fountain Encoder
// ============================================================================

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_workspace_bytes_ex(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    int incremental_epoch_rebase) {
    if (!is_valid_c_bool(incremental_epoch_rebase)) {
        return 0u;
    }
    serval::FountainCachePolicy cpp_policy{};
    if (!to_cpp_cache_policy(policy, cpp_policy)) {
        return 0u;
    }
    serval::FountainConfig cpp_cfg{};
    if (cfg != nullptr) {
        if (range_wraps(cfg, sizeof(*cfg))) {
            return 0u;
        }
        uint32_t eff_threads = 1u;
        if (parse_fountain_config(*cfg, cpp_cfg, eff_threads) != SERVAL_STATUS_OK) {
            return 0u;
        }
    }
    cpp_cfg.incremental_epoch_rebase = (incremental_epoch_rebase != 0);
    return serval::FountainEncoder::required_workspace_bytes(k, packet_bytes, cpp_cfg, cpp_policy);
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_workspace_bytes_with_policy(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy) {
    return serval_fountain_encoder_workspace_bytes_ex(k, packet_bytes, cfg, policy, 0);
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_emit_scratch_bytes_with_policy(
    uint32_t k,
    size_t packet_bytes,
    uint32_t max_threads,
    serval_fountain_cache_policy_t policy) {
    serval::FountainCachePolicy cpp_policy{};
    if (!to_cpp_cache_policy(policy, cpp_policy)) {
        return 0u;
    }
    return serval::FountainEncoder::required_emit_scratch_bytes(
        k, packet_bytes, max_threads, cpp_policy);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_create_ex(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    int incremental_epoch_rebase,
    serval_thread_pool_t* pool,
    serval_fountain_encoder_t** out_enc) {
    if (out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_enc, sizeof(*out_enc))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (cfg != nullptr) {
        const serval_status_t ov_st =
            check_disjoint_ranges(out_enc, sizeof(*out_enc), cfg, sizeof(*cfg));
        if (ov_st != SERVAL_STATUS_OK) {
            return ov_st;
        }
    }
    if (pool != nullptr) {
        const serval_status_t ov_p =
            check_disjoint_ranges(out_enc, sizeof(*out_enc), pool, sizeof(*pool));
        if (ov_p != SERVAL_STATUS_OK) {
            return ov_p;
        }
    }
    *out_enc = nullptr;

    if (k == 0u || k > serval::FountainEncoder::kMaxK || !is_valid_c_bool(incremental_epoch_rebase)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    serval::FountainCachePolicy cpp_policy{};
    if (!to_cpp_cache_policy(policy, cpp_policy)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t ks_st = validate_fountain_k_s(k, packet_bytes);
    if (ks_st != SERVAL_STATUS_OK) {
        return ks_st;
    }

    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_fountain_config(eff_c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    cpp_cfg.incremental_epoch_rebase = (incremental_epoch_rebase != 0);
    if (pool != nullptr) {
        eff_threads = pool->eff_threads;
        cpp_cfg.max_parallel_threads = (eff_threads > 1u) ? eff_threads : 0u;
    }

    const size_t req_ws =
        serval::FountainEncoder::required_workspace_bytes(k, packet_bytes, cpp_cfg, cpp_policy);
    if (req_ws == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t req_scratch =
        serval::FountainEncoder::required_emit_scratch_bytes(k, packet_bytes, eff_threads, cpp_policy);
    if (req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    serval_fountain_encoder_t* enc = alloc_handle<serval_fountain_encoder_t>();
    if (enc == nullptr) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    if (pool != nullptr) {
        if (!pool->try_retain()) {
            free_handle(enc);
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        enc->shared_pool = pool;
    }

    if (!enc->ws.reserve(req_ws)) {
        free_handle(enc);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    if (!enc->scratch.reserve(req_scratch)) {
        free_handle(enc);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    const serval_status_t ptrs_st = enc->src_ptrs_buf.ensure(k);
    if (ptrs_st != SERVAL_STATUS_OK) {
        free_handle(enc);
        return ptrs_st;
    }

    if (pool == nullptr && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        enc->owned_pool = c_pool_create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            free_handle(enc);
            return pool_st;
        }
    }

    const serval::Status st = enc->impl.reset(k, packet_bytes, enc->ws, cpp_cfg, cpp_policy);
    if (st != serval::Status::Ok) {
        free_handle(enc);
        return to_c_status(st);
    }

    enc->c_cfg = eff_c_cfg;
    enc->cpp_cfg = cpp_cfg;
    enc->cache_policy = cpp_policy;
    enc->eff_threads = eff_threads;
    enc->k = k;
    enc->packet_bytes = packet_bytes;
    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_create_with_pool(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    serval_thread_pool_t* pool,
    serval_fountain_encoder_t** out_enc) {
    return serval_fountain_encoder_create_ex(k, packet_bytes, cfg, policy, 0, pool, out_enc);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_create_with_policy(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    serval_fountain_encoder_t** out_enc) {
    return serval_fountain_encoder_create_ex(k, packet_bytes, cfg, policy, 0, nullptr, out_enc);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_create(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_encoder_t** out_enc) {
    return serval_fountain_encoder_create_ex(
        k, packet_bytes, cfg, SERVAL_FOUNTAIN_CACHE_FULL, 0, nullptr, out_enc);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_destroy(
    serval_fountain_encoder_t* enc) {
    free_handle(enc);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_reset_ex(
    serval_fountain_encoder_t* enc,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy,
    int incremental_epoch_rebase) {
    if (enc == nullptr || !is_valid_c_bool(incremental_epoch_rebase)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    serval::FountainCachePolicy cpp_policy{};
    if (!to_cpp_cache_policy(policy, cpp_policy)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t ks_st = validate_fountain_k_s(k, packet_bytes);
    if (ks_st != SERVAL_STATUS_OK) {
        return ks_st;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Copy effective config by value before touching any internal storage.
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : enc->c_cfg;
    serval::FountainConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_fountain_config(eff_c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    cpp_cfg.incremental_epoch_rebase = (incremental_epoch_rebase != 0);
    if (enc->shared_pool != nullptr) {
        eff_threads = enc->shared_pool->eff_threads;
        cpp_cfg.max_parallel_threads = (eff_threads > 1u) ? eff_threads : 0u;
    }

    const size_t req_ws =
        serval::FountainEncoder::required_workspace_bytes(k, packet_bytes, cpp_cfg, cpp_policy);
    if (req_ws == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t req_scratch =
        serval::FountainEncoder::required_emit_scratch_bytes(k, packet_bytes, eff_threads, cpp_policy);
    if (req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Reuse existing arena in-place ONLY when the exact layout, policy & rebase flag already
    // succeeded in enc->ws; stage independent storage for any change so failure leaves prior state
    // intact and switching to a smaller policy or disabling rebase releases excess RAM.
    const bool policy_changed = (cpp_policy != enc->cache_policy);
    const bool rebase_changed =
        (cpp_cfg.incremental_epoch_rebase != enc->cpp_cfg.incremental_epoch_rebase);
    const bool same_layout = (k == enc->k && packet_bytes == enc->packet_bytes &&
                              fountain_config_equal(cpp_cfg, enc->cpp_cfg) &&
                              !policy_changed && req_ws <= enc->ws.capacity());
    const bool stage_new_ws = !same_layout;
    const bool need_new_scratch =
        (req_scratch > enc->scratch.capacity() || policy_changed || rebase_changed);
    const bool need_new_src_ptrs = (k > enc->src_ptrs_buf.capacity());
    const bool need_new_pool = (enc->shared_pool == nullptr) && (eff_threads != enc->eff_threads);

    serval::Workspace new_ws;
    if (stage_new_ws && !new_ws.reserve(req_ws)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    serval::Workspace new_scratch;
    if (need_new_scratch && !new_scratch.reserve(req_scratch)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    AlignedArray<const uint8_t*> new_src_ptrs;
    if (need_new_src_ptrs) {
        const serval_status_t ptrs_st = new_src_ptrs.ensure(k);
        if (ptrs_st != SERVAL_STATUS_OK) {
            return ptrs_st;
        }
    }

    CThreadPool* new_pool = nullptr;
    if (need_new_pool && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        new_pool = c_pool_create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            return pool_st;
        }
    }

    if (stage_new_ws) {
        serval::FountainEncoder new_impl;
        const serval::Status st = new_impl.reset(k, packet_bytes, new_ws, cpp_cfg, cpp_policy);
        if (st != serval::Status::Ok) {
            c_pool_destroy(new_pool);
            return to_c_status(st);
        }
        enc->impl = std::move(new_impl);
        enc->ws = std::move(new_ws);
    } else {
        enc->impl = serval::FountainEncoder{};
        enc->ws.reset();
        const serval::Status st = enc->impl.reset(k, packet_bytes, enc->ws, cpp_cfg, cpp_policy);
        if (st != serval::Status::Ok) {
            c_pool_destroy(new_pool);
            return to_c_status(st);
        }
    }

    if (need_new_scratch) {
        enc->scratch = std::move(new_scratch);
    } else {
        enc->scratch.reset();
    }
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    enc->last_scratch_hwm = 0u;
#endif
    if (need_new_src_ptrs) {
        enc->src_ptrs_buf = std::move(new_src_ptrs);
    }
    if (need_new_pool) {
        c_pool_destroy(enc->owned_pool);
        enc->owned_pool = new_pool;
    }

    enc->c_cfg = eff_c_cfg;
    enc->cpp_cfg = cpp_cfg;
    enc->cache_policy = cpp_policy;
    enc->eff_threads = eff_threads;
    enc->k = k;
    enc->packet_bytes = packet_bytes;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_reset_with_policy(
    serval_fountain_encoder_t* enc,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_cache_policy_t policy) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return serval_fountain_encoder_reset_ex(
        enc, k, packet_bytes, cfg, policy, enc->cpp_cfg.incremental_epoch_rebase ? 1 : 0);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_reset(
    serval_fountain_encoder_t* enc,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return serval_fountain_encoder_reset_ex(
        enc,
        k,
        packet_bytes,
        cfg,
        to_c_cache_policy(enc->cache_policy),
        enc->cpp_cfg.incremental_epoch_rebase ? 1 : 0);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_add_source_packet(
    serval_fountain_encoder_t* enc,
    uint32_t source_idx,
    const uint8_t* data,
    size_t data_bytes) {
    if (enc == nullptr || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes != enc->packet_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    return to_c_status(enc->impl.add_source_packet(source_idx, data));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_finalize_source(
    serval_fountain_encoder_t* enc) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return to_c_status(enc->impl.finalize_source(enc->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_encode_block(
    serval_fountain_encoder_t* enc,
    const uint8_t* const* src_ptrs,
    uint32_t src_count) {
    if (enc == nullptr || src_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (src_count != enc->k) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    size_t ptr_arr_bytes = 0u;
    const serval_status_t ext_st =
        check_array_extent(src_ptrs, src_count, sizeof(const uint8_t*), ptr_arr_bytes);
    if (ext_st != SERVAL_STATUS_OK) {
        return ext_st;
    }
    for (uint32_t i = 0u; i < src_count; ++i) {
        if (src_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uintptr_t base = reinterpret_cast<uintptr_t>(src_ptrs[i]);
        if (enc->packet_bytes > std::numeric_limits<uintptr_t>::max() - base) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    return to_c_status(enc->impl.encode_block(src_ptrs, enc->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_encode_block_contiguous(
    serval_fountain_encoder_t* enc,
    const uint8_t* src_data,
    size_t src_bytes,
    size_t row_stride) {
    if (enc == nullptr || src_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const size_t s = enc->packet_bytes;
    const size_t stride = (row_stride == 0u) ? s : row_stride;
    if (stride < s) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(enc->k - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, s, required_bytes) ||
        src_bytes < required_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(src_data);
    if (required_bytes > std::numeric_limits<uintptr_t>::max() - base) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint8_t** ptrs = enc->src_ptrs_buf.data();
    ScopedZeroArray<const uint8_t*> clear_ptrs(ptrs, enc->k);
    for (uint32_t i = 0u; i < enc->k; ++i) {
        ptrs[i] = src_data + static_cast<size_t>(i) * stride;
    }
    return to_c_status(enc->impl.encode_block(ptrs, enc->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair(
    serval_fountain_encoder_t* enc,
    uint32_t repair_idx,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (enc == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const size_t wire_len =
        serval::FountainEncoder::repair_wire_bytes_for_index(enc->packet_bytes, enc->k, repair_idx);
    if (wire_len == 0u) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    if (out_cap < wire_len) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[2];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 2u, out_buf, wire_len, true) ||
        !push_interval(ivs, n_ivs, 2u, out_written, sizeof(size_t), true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    enc->scratch.reset();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    enc->last_scratch_hwm = 0u;
#endif
    size_t written = 0u;
    const serval::Status st =
        enc->impl.emit_repair(repair_idx, out_buf, enc->scratch, &written, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_batch(
    serval_fountain_encoder_t* enc,
    uint32_t start_repair_idx,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    size_t* out_written_lens) {
    if (enc == nullptr || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (out_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t max_rep = serval::FountainEncoder::max_repair_count(enc->k);
    if (start_repair_idx >= max_rep || count > max_rep - start_repair_idx) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    size_t ptr_arr_bytes = 0u;
    size_t caps_arr_bytes = 0u;
    size_t lens_arr_bytes = 0u;
    if (check_array_extent(out_ptrs, count, sizeof(uint8_t*), ptr_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_caps, count, sizeof(size_t), caps_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_written_lens, count, sizeof(size_t), lens_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const size_t wire_len = serval::FountainEncoder::repair_wire_bytes_for_index(
            enc->packet_bytes, enc->k, start_repair_idx + i);
        if (wire_len == 0u) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        if (out_caps != nullptr && out_caps[i] < wire_len) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (range_wraps(out_ptrs[i], wire_len)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    ByteInterval fixed_ivs[3];
    size_t n_fixed = 0u;
    if (!push_interval(fixed_ivs, n_fixed, 3u, out_ptrs, ptr_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 3u, out_caps, caps_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 3u, out_written_lens, lens_arr_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st = check_write_disjoint_readonly(
        fixed_ivs,
        n_fixed,
        static_cast<size_t>(count),
        [&](size_t i, ByteInterval& out) noexcept {
            const size_t wire_len = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, start_repair_idx + static_cast<uint32_t>(i));
            return make_interval(out_ptrs[i], wire_len, true, out);
        },
        0u,
        empty_interval_fetcher);
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }

    enc->scratch.reset();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    enc->last_scratch_hwm = 0u;
#endif
    const serval::Status st = enc->impl.emit_repair_batch(
        start_repair_idx, count, out_ptrs, enc->scratch, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written_lens != nullptr) {
        for (uint32_t i = 0u; i < count; ++i) {
            out_written_lens[i] = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, start_repair_idx + i);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_batch_contiguous(
    serval_fountain_encoder_t* enc,
    uint32_t start_repair_idx,
    uint32_t count,
    uint8_t* out_buf,
    size_t out_bytes,
    size_t row_stride,
    size_t* out_written_lens) {
    if (enc == nullptr || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t max_rep = serval::FountainEncoder::max_repair_count(enc->k);
    if (start_repair_idx >= max_rep || count > max_rep - start_repair_idx) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(enc->packet_bytes);
    const size_t stride = (row_stride == 0u) ? max_wire : row_stride;
    if (stride == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Because repair_idx is monotonic, max required wire_len occurs at the last packet.
    const size_t last_wire = serval::FountainEncoder::repair_wire_bytes_for_index(
        enc->packet_bytes, enc->k, start_repair_idx + (count - 1u));
    if (last_wire == 0u) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    if (stride < last_wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(count - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, last_wire, required_bytes) ||
        out_bytes < required_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t lens_arr_bytes = 0u;
    if (check_array_extent(out_written_lens, count, sizeof(size_t), lens_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteInterval ivs[2];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 2u, out_buf, required_bytes, true) ||
        !push_interval(ivs, n_ivs, 2u, out_written_lens, lens_arr_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    constexpr uint32_t kStackPtrs = 256u;
    uint8_t* stack_ptrs[kStackPtrs];
    uint8_t** ptrs = nullptr;
    if (count <= kStackPtrs) {
        ptrs = stack_ptrs;
    } else {
        const serval_status_t ptrs_st = enc->out_ptrs_buf.ensure(count);
        if (ptrs_st != SERVAL_STATUS_OK) {
            return ptrs_st;
        }
        ptrs = enc->out_ptrs_buf.data();
    }
    ScopedZeroArray<uint8_t*> clear_ptrs((count > kStackPtrs) ? ptrs : nullptr, count);
    for (uint32_t i = 0u; i < count; ++i) {
        ptrs[i] = out_buf + static_cast<size_t>(i) * stride;
    }

    enc->scratch.reset();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    enc->last_scratch_hwm = 0u;
#endif
    const serval::Status st = enc->impl.emit_repair_batch(
        start_repair_idx, count, ptrs, enc->scratch, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written_lens != nullptr) {
        for (uint32_t i = 0u; i < count; ++i) {
            out_written_lens[i] = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, start_repair_idx + i);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_set(
    serval_fountain_encoder_t* enc,
    const uint32_t* repair_indices,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    size_t* out_written_lens) {
    if (enc == nullptr || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (repair_indices == nullptr || out_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t idx_arr_bytes = 0u;
    size_t ptr_arr_bytes = 0u;
    size_t caps_arr_bytes = 0u;
    size_t lens_arr_bytes = 0u;
    if (check_array_extent(repair_indices, count, sizeof(uint32_t), idx_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_ptrs, count, sizeof(uint8_t*), ptr_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_caps, count, sizeof(size_t), caps_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_written_lens, count, sizeof(size_t), lens_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t max_rep = serval::FountainEncoder::max_repair_count(enc->k);
    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t r_idx = repair_indices[i];
        if (r_idx >= max_rep) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        const size_t wire_len =
            serval::FountainEncoder::repair_wire_bytes_for_index(enc->packet_bytes, enc->k, r_idx);
        if (wire_len == 0u) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        if (out_caps != nullptr && out_caps[i] < wire_len) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (range_wraps(out_ptrs[i], wire_len)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    ByteInterval fixed_ivs[4];
    size_t n_fixed = 0u;
    if (!push_interval(fixed_ivs, n_fixed, 4u, repair_indices, idx_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 4u, out_ptrs, ptr_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 4u, out_caps, caps_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 4u, out_written_lens, lens_arr_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st = check_write_disjoint_readonly(
        fixed_ivs,
        n_fixed,
        static_cast<size_t>(count),
        [&](size_t i, ByteInterval& out) noexcept {
            const size_t wire_len = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, repair_indices[i]);
            return make_interval(out_ptrs[i], wire_len, true, out);
        },
        0u,
        empty_interval_fetcher);
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }

    const size_t req_scratch = serval::FountainEncoder::required_emit_set_scratch_bytes(
        enc->k, enc->packet_bytes, count, enc->eff_threads);
    if (req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    enc->scratch.reset();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    enc->last_scratch_hwm = 0u;
#endif
    if (req_scratch > enc->scratch.capacity() && !enc->scratch.reserve(req_scratch)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    serval::Workspace call_scratch =
        serval::Workspace::from_external(enc->scratch.data(), req_scratch);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    ScopedRecordScratchHwm record_hwm(call_scratch, &enc->last_scratch_hwm);
#endif

    const serval::Status st = enc->impl.emit_repair_set(
        repair_indices, count, out_ptrs, call_scratch, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written_lens != nullptr) {
        for (uint32_t i = 0u; i < count; ++i) {
            out_written_lens[i] = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, repair_indices[i]);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_set_contiguous(
    serval_fountain_encoder_t* enc,
    const uint32_t* repair_indices,
    uint32_t count,
    uint8_t* out_buf,
    size_t out_bytes,
    size_t row_stride,
    size_t* out_written_lens) {
    if (enc == nullptr || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (repair_indices == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t idx_arr_bytes = 0u;
    size_t lens_arr_bytes = 0u;
    if (check_array_extent(repair_indices, count, sizeof(uint32_t), idx_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_written_lens, count, sizeof(size_t), lens_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(enc->packet_bytes);
    const size_t stride = (row_stride == 0u) ? max_wire : row_stride;
    if (stride == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t max_rep = serval::FountainEncoder::max_repair_count(enc->k);
    size_t last_wire = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t r_idx = repair_indices[i];
        if (r_idx >= max_rep) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        const size_t wire_len =
            serval::FountainEncoder::repair_wire_bytes_for_index(enc->packet_bytes, enc->k, r_idx);
        if (wire_len == 0u) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        if (stride < wire_len) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (i + 1u == count) {
            last_wire = wire_len;
        }
    }

    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(count - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, last_wire, required_bytes) ||
        out_bytes < required_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[3];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 3u, repair_indices, idx_arr_bytes, false) ||
        !push_interval(ivs, n_ivs, 3u, out_buf, required_bytes, true) ||
        !push_interval(ivs, n_ivs, 3u, out_written_lens, lens_arr_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    constexpr uint32_t kStackPtrs = 256u;
    uint8_t* stack_ptrs[kStackPtrs];
    uint8_t** ptrs = nullptr;
    if (count <= kStackPtrs) {
        ptrs = stack_ptrs;
    } else {
        const serval_status_t ptrs_st = enc->out_ptrs_buf.ensure(count);
        if (ptrs_st != SERVAL_STATUS_OK) {
            return ptrs_st;
        }
        ptrs = enc->out_ptrs_buf.data();
    }
    const size_t req_scratch = serval::FountainEncoder::required_emit_set_scratch_bytes(
        enc->k, enc->packet_bytes, count, enc->eff_threads);
    if (req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    enc->scratch.reset();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    enc->last_scratch_hwm = 0u;
#endif
    if (req_scratch > enc->scratch.capacity() && !enc->scratch.reserve(req_scratch)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    serval::Workspace call_scratch =
        serval::Workspace::from_external(enc->scratch.data(), req_scratch);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    ScopedRecordScratchHwm record_hwm(call_scratch, &enc->last_scratch_hwm);
#endif

    ScopedZeroArray<uint8_t*> clear_ptrs((count > kStackPtrs) ? ptrs : nullptr, count);
    for (uint32_t i = 0u; i < count; ++i) {
        ptrs[i] = out_buf + static_cast<size_t>(i) * stride;
    }

    const serval::Status st = enc->impl.emit_repair_set(
        repair_indices, count, ptrs, call_scratch, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written_lens != nullptr) {
        for (uint32_t i = 0u; i < count; ++i) {
            out_written_lens[i] = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, repair_indices[i]);
        }
    }
    return SERVAL_STATUS_OK;
}

static serval_status_t check_zero_work_const_emit_overlap(
    const serval_fountain_encoder_t* enc,
    const serval_thread_pool_t* pool,
    const void* scratch,
    size_t scratch_bytes) noexcept {
    if (pool != nullptr && range_wraps(pool, sizeof(*pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteInterval ivs[4];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 4u, enc, sizeof(*enc), false) ||
        !push_interval(ivs, n_ivs, 4u, enc->ws.data(), enc->ws.capacity(), false) ||
        !push_interval(ivs, n_ivs, 4u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
        !push_interval(ivs, n_ivs, 4u, scratch, scratch_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    return has_write_overlap(ivs, n_ivs) ? SERVAL_STATUS_INVALID_ARGUMENT : SERVAL_STATUS_OK;
}

static serval_status_t check_zero_work_decode_overlap(
    const serval_fountain_config_t* cfg,
    const serval_thread_pool_t* pool,
    const void* scratch,
    size_t scratch_bytes,
    const serval_fountain_decode_stats_t* out_stats) noexcept {
    if (pool != nullptr && range_wraps(pool, sizeof(*pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteInterval ivs[4];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 4u, cfg, (cfg != nullptr) ? sizeof(*cfg) : 0u, false) ||
        !push_interval(ivs, n_ivs, 4u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
        !push_interval(ivs, n_ivs, 4u, scratch, scratch_bytes, true) ||
        !push_interval(
            ivs, n_ivs, 4u, out_stats, (out_stats != nullptr) ? sizeof(*out_stats) : 0u, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    return has_write_overlap(ivs, n_ivs) ? SERVAL_STATUS_INVALID_ARGUMENT : SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_const_emit_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t max_threads) {
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    // serval_fountain_encoder_emit_repair_const() has no pool parameter and always
    // executes strictly single-threaded (1T); report the exact 1T minimum it enforces.
    const size_t core =
        serval::FountainEncoder::required_const_emit_scratch_bytes(k, packet_bytes, 1u);
    CallScratchLayout lay{};
    if (core == 0u || !compute_call_scratch_layout(core, 0u, 0u, lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_const_emit_batch_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t count,
    uint32_t max_threads) {
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        count > serval::FountainEncoder::max_repair_count(k) ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    const uint32_t eff = (max_threads <= 1u) ? 1u : max_threads;
    const size_t core =
        serval::FountainEncoder::required_const_emit_scratch_bytes(k, packet_bytes, eff);
    if (core == 0u) {
        return 0u;
    }
    CallScratchLayout lay{};
    if (!compute_call_scratch_layout(core, static_cast<size_t>(count), 0u, lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_const_emit_set_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t count,
    uint32_t max_threads) {
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        count == 0u || max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    const uint32_t eff = (max_threads <= 1u) ? 1u : max_threads;
    const size_t core =
        serval::FountainEncoder::required_emit_set_scratch_bytes(k, packet_bytes, count, eff);
    CallScratchLayout lay{};
    if (core == 0u || !compute_call_scratch_layout(core, static_cast<size_t>(count), 0u, lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_const(
    const serval_fountain_encoder_t* enc,
    uint32_t repair_idx,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    void* scratch,
    size_t scratch_bytes) {
    if (enc == nullptr || !enc->impl.finalized() || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(scratch, scratch_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t wire_len =
        serval::FountainEncoder::repair_wire_bytes_for_index(enc->packet_bytes, enc->k, repair_idx);
    if (wire_len == 0u) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    if (out_cap < wire_len) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Phase-0 non-destructive overlap check BEFORE touching scratch or outputs.
    {
        ByteInterval ivs[5];
        size_t n_ivs = 0u;
        if (!push_interval(ivs, n_ivs, 5u, enc, sizeof(*enc), false) ||
            !push_interval(ivs, n_ivs, 5u, enc->ws.data(), enc->ws.capacity(), false) ||
            !push_interval(ivs, n_ivs, 5u, out_buf, wire_len, true) ||
            !push_interval(ivs, n_ivs, 5u, out_written, sizeof(size_t), true) ||
            !push_interval(ivs, n_ivs, 5u, scratch, scratch_bytes, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const size_t core_ws =
        serval::FountainEncoder::required_const_emit_scratch_bytes(enc->k, enc->packet_bytes, 1u);
    CallScratchLayout lay{};
    if (core_ws == 0u || !compute_call_scratch_layout(core_ws, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }
    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);

    const serval::FountainEncoder& cenc = enc->impl;
    size_t written = 0u;
    const serval::Status st = cenc.emit_repair(repair_idx, out_buf, call_ws, &written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_batch_const(
    const serval_fountain_encoder_t* enc,
    uint32_t start_repair_idx,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    size_t* out_written_lens,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes) {
    if (enc == nullptr || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(scratch, scratch_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (count == 0u) {
        return check_zero_work_const_emit_overlap(enc, pool, scratch, scratch_bytes);
    }
    if (out_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t max_rep = serval::FountainEncoder::max_repair_count(enc->k);
    if (start_repair_idx >= max_rep || count > max_rep - start_repair_idx) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    size_t ptr_arr_bytes = 0u;
    size_t caps_arr_bytes = 0u;
    size_t lens_arr_bytes = 0u;
    if (check_array_extent(out_ptrs, count, sizeof(uint8_t*), ptr_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_caps, count, sizeof(size_t), caps_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_written_lens, count, sizeof(size_t), lens_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (pool != nullptr && range_wraps(pool, sizeof(*pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Phase-0 / Phase-1 strictly read-only preflight BEFORE touching scratch or outputs.
    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const size_t wire_len = serval::FountainEncoder::repair_wire_bytes_for_index(
            enc->packet_bytes, enc->k, start_repair_idx + i);
        if (wire_len == 0u) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        if (out_caps != nullptr && out_caps[i] < wire_len) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (range_wraps(out_ptrs[i], wire_len)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    {
        ByteInterval fixed_ivs[7];
        size_t n_fixed = 0u;
        if (!push_interval(fixed_ivs, n_fixed, 7u, enc, sizeof(*enc), false) ||
            !push_interval(fixed_ivs, n_fixed, 7u, enc->ws.data(), enc->ws.capacity(), false) ||
            !push_interval(fixed_ivs, n_fixed, 7u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(fixed_ivs, n_fixed, 7u, out_ptrs, ptr_arr_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 7u, out_caps, caps_arr_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 7u, out_written_lens, lens_arr_bytes, true) ||
            !push_interval(fixed_ivs, n_fixed, 7u, scratch, scratch_bytes, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const serval_status_t ov_st = check_write_disjoint_readonly(
            fixed_ivs,
            n_fixed,
            static_cast<size_t>(count),
            [&](size_t i, ByteInterval& out) noexcept {
                const size_t wire_len = serval::FountainEncoder::repair_wire_bytes_for_index(
                    enc->packet_bytes, enc->k, start_repair_idx + static_cast<uint32_t>(i));
                return make_interval(out_ptrs[i], wire_len, true, out);
            },
            0u,
            empty_interval_fetcher);
        if (ov_st != SERVAL_STATUS_OK) {
            return ov_st;
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    const size_t core_ws = serval::FountainEncoder::required_const_emit_scratch_bytes(
        enc->k, enc->packet_bytes, eff_threads);
    CallScratchLayout public_lay{};
    CallScratchLayout lay{};
    if (core_ws == 0u ||
        !compute_call_scratch_layout(core_ws, static_cast<size_t>(count), 0u, public_lay) ||
        !compute_call_scratch_layout(core_ws, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, public_lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    // Phase 2: lock-free const batch emission with exact W-byte Workspace view.
    // Specialize count == 1 to reach parallel single-point eval_point_hybrid_to_wire.
    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const serval::FountainEncoder& cenc = enc->impl;
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    const serval::Status st =
        (count == 1u)
            ? cenc.emit_repair(start_repair_idx, out_ptrs[0], call_ws, nullptr, pf)
            : cenc.emit_repair_batch(start_repair_idx, count, out_ptrs, call_ws, pf);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written_lens != nullptr) {
        for (uint32_t i = 0u; i < count; ++i) {
            out_written_lens[i] = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, start_repair_idx + i);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_batch_contiguous_const(
    const serval_fountain_encoder_t* enc,
    uint32_t start_repair_idx,
    uint32_t count,
    uint8_t* out_buf,
    size_t out_bytes,
    size_t row_stride,
    size_t* out_written_lens,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes) {
    if (enc == nullptr || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(scratch, scratch_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (count == 0u) {
        return check_zero_work_const_emit_overlap(enc, pool, scratch, scratch_bytes);
    }
    if (out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (pool != nullptr && range_wraps(pool, sizeof(*pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t max_rep = serval::FountainEncoder::max_repair_count(enc->k);
    if (start_repair_idx >= max_rep || count > max_rep - start_repair_idx) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(enc->packet_bytes);
    const size_t stride = (row_stride == 0u) ? max_wire : row_stride;
    if (stride == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t last_wire = serval::FountainEncoder::repair_wire_bytes_for_index(
        enc->packet_bytes, enc->k, start_repair_idx + (count - 1u));
    if (last_wire == 0u) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    if (stride < last_wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(count - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, last_wire, required_bytes) ||
        out_bytes < required_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t lens_arr_bytes = 0u;
    if (check_array_extent(out_written_lens, count, sizeof(size_t), lens_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Phase-0 / Phase-1 stack overlap check BEFORE touching scratch or outputs.
    {
        ByteInterval ivs[6];
        size_t n_ivs = 0u;
        if (!push_interval(ivs, n_ivs, 6u, enc, sizeof(*enc), false) ||
            !push_interval(ivs, n_ivs, 6u, enc->ws.data(), enc->ws.capacity(), false) ||
            !push_interval(ivs, n_ivs, 6u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(ivs, n_ivs, 6u, out_buf, required_bytes, true) ||
            !push_interval(ivs, n_ivs, 6u, out_written_lens, lens_arr_bytes, true) ||
            !push_interval(ivs, n_ivs, 6u, scratch, scratch_bytes, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    const size_t core_ws = serval::FountainEncoder::required_const_emit_scratch_bytes(
        enc->k, enc->packet_bytes, eff_threads);
    CallScratchLayout public_lay{};
    CallScratchLayout lay{};
    if (core_ws == 0u ||
        !compute_call_scratch_layout(core_ws, static_cast<size_t>(count), 0u, public_lay) ||
        !compute_call_scratch_layout(
            core_ws, (count == 1u) ? 0u : static_cast<size_t>(count), 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, public_lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    // Phase 2: exact W-byte Workspace at [0, W) and pointer table strictly after W at [W, W + P1).
    // Specialize count == 1 to reach parallel single-point eval_point_hybrid_to_wire.
    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const serval::FountainEncoder& cenc = enc->impl;
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    serval::Status st = serval::Status::Ok;
    if (count == 1u) {
        st = cenc.emit_repair(start_repair_idx, out_buf, call_ws, nullptr, pf);
    } else {
        uint8_t** ptrs = ::new (call_mem.data() + lay.ptr_offset) uint8_t*[static_cast<size_t>(count)];
        for (uint32_t i = 0u; i < count; ++i) {
            ptrs[i] = out_buf + static_cast<size_t>(i) * stride;
        }
        st = cenc.emit_repair_batch(start_repair_idx, count, ptrs, call_ws, pf);
    }
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written_lens != nullptr) {
        for (uint32_t i = 0u; i < count; ++i) {
            out_written_lens[i] = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, start_repair_idx + i);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_set_const(
    const serval_fountain_encoder_t* enc,
    const uint32_t* repair_indices,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    size_t* out_written_lens,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes) {
    if (enc == nullptr || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(scratch, scratch_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (count == 0u) {
        return check_zero_work_const_emit_overlap(enc, pool, scratch, scratch_bytes);
    }
    if (repair_indices == nullptr || out_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t idx_arr_bytes = 0u;
    size_t ptr_arr_bytes = 0u;
    size_t caps_arr_bytes = 0u;
    size_t lens_arr_bytes = 0u;
    if (check_array_extent(repair_indices, count, sizeof(uint32_t), idx_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_ptrs, count, sizeof(uint8_t*), ptr_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_caps, count, sizeof(size_t), caps_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_written_lens, count, sizeof(size_t), lens_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (pool != nullptr && range_wraps(pool, sizeof(*pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Phase-0 / Phase-1 strictly read-only preflight BEFORE touching scratch or outputs.
    const uint32_t max_rep = serval::FountainEncoder::max_repair_count(enc->k);
    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t r_idx = repair_indices[i];
        if (r_idx >= max_rep) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        const size_t wire_len =
            serval::FountainEncoder::repair_wire_bytes_for_index(enc->packet_bytes, enc->k, r_idx);
        if (wire_len == 0u) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        if (out_caps != nullptr && out_caps[i] < wire_len) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (range_wraps(out_ptrs[i], wire_len)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    {
        ByteInterval fixed_ivs[8];
        size_t n_fixed = 0u;
        if (!push_interval(fixed_ivs, n_fixed, 8u, enc, sizeof(*enc), false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, enc->ws.data(), enc->ws.capacity(), false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, repair_indices, idx_arr_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, out_ptrs, ptr_arr_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, out_caps, caps_arr_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, out_written_lens, lens_arr_bytes, true) ||
            !push_interval(fixed_ivs, n_fixed, 8u, scratch, scratch_bytes, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const serval_status_t ov_st = check_write_disjoint_readonly(
            fixed_ivs,
            n_fixed,
            static_cast<size_t>(count),
            [&](size_t i, ByteInterval& out) noexcept {
                const size_t wire_len = serval::FountainEncoder::repair_wire_bytes_for_index(
                    enc->packet_bytes, enc->k, repair_indices[i]);
                return make_interval(out_ptrs[i], wire_len, true, out);
            },
            0u,
            empty_interval_fetcher);
        if (ov_st != SERVAL_STATUS_OK) {
            return ov_st;
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    const size_t core_ws = serval::FountainEncoder::required_emit_set_scratch_bytes(
        enc->k, enc->packet_bytes, count, eff_threads);
    CallScratchLayout public_lay{};
    CallScratchLayout lay{};
    if (core_ws == 0u ||
        !compute_call_scratch_layout(core_ws, static_cast<size_t>(count), 0u, public_lay) ||
        !compute_call_scratch_layout(core_ws, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, public_lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    // Phase 2: lock-free const arbitrary-set emission with exact W-byte Workspace view.
    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const serval::FountainEncoder& cenc = enc->impl;
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    const serval::Status st = cenc.emit_repair_set(repair_indices, count, out_ptrs, call_ws, pf);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written_lens != nullptr) {
        for (uint32_t i = 0u; i < count; ++i) {
            out_written_lens[i] = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, repair_indices[i]);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_emit_repair_set_contiguous_const(
    const serval_fountain_encoder_t* enc,
    const uint32_t* repair_indices,
    uint32_t count,
    uint8_t* out_buf,
    size_t out_bytes,
    size_t row_stride,
    size_t* out_written_lens,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes) {
    if (enc == nullptr || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(scratch, scratch_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (count == 0u) {
        return check_zero_work_const_emit_overlap(enc, pool, scratch, scratch_bytes);
    }
    if (repair_indices == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (pool != nullptr && range_wraps(pool, sizeof(*pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t idx_arr_bytes = 0u;
    size_t lens_arr_bytes = 0u;
    if (check_array_extent(repair_indices, count, sizeof(uint32_t), idx_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_written_lens, count, sizeof(size_t), lens_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(enc->packet_bytes);
    const size_t stride = (row_stride == 0u) ? max_wire : row_stride;
    if (stride == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t max_rep = serval::FountainEncoder::max_repair_count(enc->k);
    size_t last_wire = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t r_idx = repair_indices[i];
        if (r_idx >= max_rep) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        const size_t wire_len =
            serval::FountainEncoder::repair_wire_bytes_for_index(enc->packet_bytes, enc->k, r_idx);
        if (wire_len == 0u) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        if (stride < wire_len) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (i + 1u == count) {
            last_wire = wire_len;
        }
    }

    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(count - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, last_wire, required_bytes) ||
        out_bytes < required_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Phase-0 / Phase-1 stack overlap check BEFORE touching scratch or outputs.
    {
        ByteInterval ivs[7];
        size_t n_ivs = 0u;
        if (!push_interval(ivs, n_ivs, 7u, enc, sizeof(*enc), false) ||
            !push_interval(ivs, n_ivs, 7u, enc->ws.data(), enc->ws.capacity(), false) ||
            !push_interval(ivs, n_ivs, 7u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(ivs, n_ivs, 7u, repair_indices, idx_arr_bytes, false) ||
            !push_interval(ivs, n_ivs, 7u, out_buf, required_bytes, true) ||
            !push_interval(ivs, n_ivs, 7u, out_written_lens, lens_arr_bytes, true) ||
            !push_interval(ivs, n_ivs, 7u, scratch, scratch_bytes, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    const size_t core_ws = serval::FountainEncoder::required_emit_set_scratch_bytes(
        enc->k, enc->packet_bytes, count, eff_threads);
    CallScratchLayout lay{};
    if (core_ws == 0u || !compute_call_scratch_layout(core_ws, static_cast<size_t>(count), 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    // Phase 2: exact W-byte Workspace at [0, W) and pointer table strictly after W at [W, W + P1).
    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    uint8_t** ptrs = ::new (call_mem.data() + lay.ptr_offset) uint8_t*[static_cast<size_t>(count)];
    for (uint32_t i = 0u; i < count; ++i) {
        ptrs[i] = out_buf + static_cast<size_t>(i) * stride;
    }

    const serval::FountainEncoder& cenc = enc->impl;
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    const serval::Status st = cenc.emit_repair_set(repair_indices, count, ptrs, call_ws, pf);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written_lens != nullptr) {
        for (uint32_t i = 0u; i < count; ++i) {
            out_written_lens[i] = serval::FountainEncoder::repair_wire_bytes_for_index(
                enc->packet_bytes, enc->k, repair_indices[i]);
        }
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_fountain_encoder_finalized(const serval_fountain_encoder_t* enc) {
    return (enc != nullptr && enc->impl.finalized()) ? 1 : 0;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_encoder_source_count(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.source_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_encoder_domain_size(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.domain_size() : 0u;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_encoder_packet_bytes(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.packet_bytes() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_encoder_added_source_count(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.added_source_count() : 0u;
}

SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_encoder_base_tier(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? to_c_tier(enc->impl.base_tier())
                            : static_cast<serval_tier_t>(SERVAL_TIER_INVALID);
}

SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_encoder_active_tier(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? to_c_tier(enc->impl.active_tier())
                            : static_cast<serval_tier_t>(SERVAL_TIER_INVALID);
}

SERVAL_C_API uint64_t SERVAL_CALL serval_fountain_encoder_emitted_repairs(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.emitted_repairs() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_encoder_num_threads(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->eff_threads : 0u;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_encoder_cache_policy(
    const serval_fountain_encoder_t* enc,
    serval_fountain_cache_policy_t* out_policy) {
    if (enc == nullptr || out_policy == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_policy, sizeof(*out_policy))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    *out_policy = to_c_cache_policy(enc->impl.cache_policy());
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_fountain_encoder_incremental_epoch_rebase(
    const serval_fountain_encoder_t* enc) {
    return (enc != nullptr && enc->cpp_cfg.incremental_epoch_rebase) ? 1 : 0;
}

// ============================================================================
// Mode 1: Opt-In Random-Repair Jet Index (F2-A)
// ============================================================================

SERVAL_C_API size_t SERVAL_CALL serval_fountain_random_repair_index_workspace_bytes(
    uint32_t k,
    size_t packet_bytes,
    serval_random_repair_index_mode_t mode) {
    serval::RandomRepairIndexMode cpp_mode{};
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        !to_cpp_random_repair_index_mode(mode, cpp_mode)) {
        return 0u;
    }
    return serval::FountainRandomRepairIndex::required_workspace_bytes(k, packet_bytes, cpp_mode);
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_random_repair_index_init_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    serval_random_repair_index_mode_t mode,
    uint32_t max_threads) {
    serval::RandomRepairIndexMode cpp_mode{};
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        !to_cpp_random_repair_index_mode(mode, cpp_mode) ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    const uint32_t eff = (max_threads <= 1u) ? 1u : max_threads;
    const size_t core = serval::FountainRandomRepairIndex::required_init_scratch_bytes(
        k, packet_bytes, cpp_mode, eff);
    CallScratchLayout lay{};
    if (core == 0u || !compute_call_scratch_layout(core, 0u, 0u, lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_random_repair_index_emit_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    serval_random_repair_index_mode_t mode,
    uint32_t max_threads) {
    serval::RandomRepairIndexMode cpp_mode{};
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        !to_cpp_random_repair_index_mode(mode, cpp_mode) ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    const uint32_t eff = (max_threads <= 1u) ? 1u : max_threads;
    const size_t core = serval::FountainRandomRepairIndex::required_emit_scratch_bytes(
        k, packet_bytes, cpp_mode, eff);
    CallScratchLayout lay{};
    if (core == 0u || !compute_call_scratch_layout(core, 0u, 0u, lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_random_repair_index_create(
    const serval_fountain_encoder_t* enc,
    serval_random_repair_index_mode_t mode,
    serval_thread_pool_t* pool,
    void* init_scratch,
    size_t init_scratch_bytes,
    serval_fountain_random_repair_index_t** out_index) {
    if (out_index == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_index, sizeof(*out_index)) ||
        (enc != nullptr && range_wraps(enc, sizeof(*enc))) ||
        (pool != nullptr && range_wraps(pool, sizeof(*pool))) ||
        range_wraps(init_scratch, init_scratch_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    {
        ByteInterval ivs[5];
        size_t n_ivs = 0u;
        if (!push_interval(ivs, n_ivs, 5u, out_index, sizeof(*out_index), true) ||
            !push_interval(ivs, n_ivs, 5u, init_scratch, init_scratch_bytes, true) ||
            !push_interval(ivs, n_ivs, 5u, enc, (enc != nullptr) ? sizeof(*enc) : 0u, false) ||
            !push_interval(ivs, n_ivs, 5u,
                           (enc != nullptr) ? enc->ws.data() : nullptr,
                           (enc != nullptr) ? enc->ws.capacity() : 0u, false) ||
            !push_interval(ivs, n_ivs, 5u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    *out_index = nullptr;

    if (enc == nullptr || !enc->impl.initialized() || !enc->impl.finalized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (init_scratch == nullptr && init_scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    serval::RandomRepairIndexMode cpp_mode{};
    if (!to_cpp_random_repair_index_mode(mode, cpp_mode)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t k = enc->k;
    const size_t packet_bytes = enc->packet_bytes;
    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;

    const size_t req_ws =
        serval::FountainRandomRepairIndex::required_workspace_bytes(k, packet_bytes, cpp_mode);
    if (req_ws == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t core_init = serval::FountainRandomRepairIndex::required_init_scratch_bytes(
        k, packet_bytes, cpp_mode, eff_threads);
    CallScratchLayout lay{};
    if (core_init == 0u || !compute_call_scratch_layout(core_init, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ScopedCallScratch init_mem;
    const serval_status_t mem_st =
        init_mem.acquire(init_scratch, init_scratch_bytes, lay.aligned_total, lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    serval_fountain_random_repair_index_t* idx =
        alloc_handle<serval_fountain_random_repair_index_t>();
    if (idx == nullptr) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    if (!idx->ws.reserve(req_ws)) {
        free_handle(idx);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    serval::Workspace call_init_ws = serval::Workspace::from_external(init_mem.data(), lay.ws_bytes);
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    const serval::Status st = idx->impl.init(enc->impl, idx->ws, call_init_ws, cpp_mode, pf);
    if (st != serval::Status::Ok) {
        free_handle(idx);
        return to_c_status(st);
    }

    idx->parent_enc = enc;
    idx->k = k;
    idx->packet_bytes = packet_bytes;
    idx->mode = mode;
    *out_index = idx;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_random_repair_index_destroy(
    serval_fountain_random_repair_index_t* index) {
    free_handle(index);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_random_repair_index_emit_repair(
    const serval_fountain_random_repair_index_t* index,
    uint32_t repair_idx,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes) {
    if (index == nullptr || !index->impl.initialized() || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(scratch, scratch_bytes) ||
        (pool != nullptr && range_wraps(pool, sizeof(*pool)))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (repair_idx >= serval::FountainEncoder::max_repair_count(index->k)) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    const size_t wire_len = serval::FountainEncoder::repair_wire_bytes_for_index(
        index->packet_bytes, index->k, repair_idx);
    if (wire_len == 0u) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    if (out_cap < wire_len) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Phase-0 non-destructive overlap check BEFORE touching scratch or outputs.
    {
        const serval_fountain_encoder_t* const penc = index->parent_enc;
        ByteInterval ivs[8];
        size_t n_ivs = 0u;
        if (!push_interval(ivs, n_ivs, 8u, index, sizeof(*index), false) ||
            !push_interval(ivs, n_ivs, 8u, index->ws.data(), index->ws.capacity(), false) ||
            !push_interval(ivs, n_ivs, 8u, penc, (penc != nullptr) ? sizeof(*penc) : 0u, false) ||
            !push_interval(ivs, n_ivs, 8u,
                           (penc != nullptr) ? penc->ws.data() : nullptr,
                           (penc != nullptr) ? penc->ws.capacity() : 0u, false) ||
            !push_interval(ivs, n_ivs, 8u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(ivs, n_ivs, 8u, out_buf, wire_len, true) ||
            !push_interval(ivs, n_ivs, 8u, out_written, sizeof(size_t), true) ||
            !push_interval(ivs, n_ivs, 8u, scratch, scratch_bytes, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    serval::RandomRepairIndexMode cpp_mode{};
    if (!to_cpp_random_repair_index_mode(index->mode, cpp_mode)) {
        return SERVAL_STATUS_INTERNAL_ERROR;
    }
    const size_t core_ws = serval::FountainRandomRepairIndex::required_emit_scratch_bytes(
        index->k, index->packet_bytes, cpp_mode, eff_threads);
    CallScratchLayout lay{};
    if (core_ws == 0u || !compute_call_scratch_layout(core_ws, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    size_t written = 0u;
    const serval::Status st = index->impl.emit_repair(repair_idx, out_buf, call_ws, &written, pf);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_random_repair_index_source_count(
    const serval_fountain_random_repair_index_t* index) {
    return (index != nullptr) ? index->impl.source_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_random_repair_index_domain_size(
    const serval_fountain_random_repair_index_t* index) {
    return (index != nullptr) ? index->impl.domain_size() : 0u;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_random_repair_index_packet_bytes(
    const serval_fountain_random_repair_index_t* index) {
    return (index != nullptr) ? index->impl.packet_bytes() : 0u;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_random_repair_index_mode(
    const serval_fountain_random_repair_index_t* index,
    serval_random_repair_index_mode_t* out_mode) {
    if (index == nullptr || out_mode == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_fountain_encoder_t* const penc = index->parent_enc;
    ByteInterval ivs[5];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 5u, index, sizeof(*index), false) ||
        !push_interval(ivs, n_ivs, 5u, index->ws.data(), index->ws.capacity(), false) ||
        !push_interval(ivs, n_ivs, 5u, penc, (penc != nullptr) ? sizeof(*penc) : 0u, false) ||
        !push_interval(ivs, n_ivs, 5u,
                       (penc != nullptr) ? penc->ws.data() : nullptr,
                       (penc != nullptr) ? penc->ws.capacity() : 0u, false) ||
        !push_interval(ivs, n_ivs, 5u, out_mode, sizeof(*out_mode), true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_mode = to_c_random_repair_index_mode(index->impl.mode());
    return SERVAL_STATUS_OK;
}

// ============================================================================
// Mode 1: Fountain Decoder
// ============================================================================

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_create_with_pool(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_thread_pool_t* pool,
    serval_fountain_decoder_t** out_dec) {
    if (out_dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (sizeof(*out_dec) >
        std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(out_dec)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (cfg != nullptr) {
        const serval_status_t ov_st =
            check_disjoint_ranges(out_dec, sizeof(*out_dec), cfg, sizeof(*cfg));
        if (ov_st != SERVAL_STATUS_OK) {
            return ov_st;
        }
    }
    if (pool != nullptr) {
        const serval_status_t ov_p =
            check_disjoint_ranges(out_dec, sizeof(*out_dec), pool, sizeof(*pool));
        if (ov_p != SERVAL_STATUS_OK) {
            return ov_p;
        }
    }
    *out_dec = nullptr;

    const serval_status_t ks_st = validate_fountain_k_s(k, packet_bytes);
    if (ks_st != SERVAL_STATUS_OK) {
        return ks_st;
    }

    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_fountain_config(eff_c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (pool != nullptr) {
        eff_threads = pool->eff_threads;
        cpp_cfg.max_parallel_threads = (eff_threads > 1u) ? eff_threads : 0u;
    }

    const size_t req_ws =
        serval::FountainDecoder::required_workspace_bytes(k, packet_bytes, cpp_cfg, eff_threads);
    if (req_ws == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    serval_fountain_decoder_t* dec = alloc_handle<serval_fountain_decoder_t>();
    if (dec == nullptr) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    if (pool != nullptr) {
        if (!pool->try_retain()) {
            free_handle(dec);
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        dec->shared_pool = pool;
    }

    if (!dec->ws.reserve(req_ws)) {
        free_handle(dec);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    const serval_status_t ptrs_st = dec->out_ptrs_buf.ensure(k);
    if (ptrs_st != SERVAL_STATUS_OK) {
        free_handle(dec);
        return ptrs_st;
    }

    if (pool == nullptr && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        dec->owned_pool = c_pool_create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            free_handle(dec);
            return pool_st;
        }
    }

    const serval::Status st = dec->impl.reset(k, packet_bytes, dec->ws, cpp_cfg);
    if (st != serval::Status::Ok) {
        free_handle(dec);
        return to_c_status(st);
    }

    dec->c_cfg = eff_c_cfg;
    dec->cpp_cfg = cpp_cfg;
    dec->eff_threads = eff_threads;
    dec->k = k;
    dec->packet_bytes = packet_bytes;
    dec->req_ws_mt = req_ws;
    dec->req_ws_1t = (eff_threads > 1u)
                         ? serval::FountainDecoder::required_workspace_bytes(k, packet_bytes, cpp_cfg, 1u)
                         : req_ws;
    *out_dec = dec;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_create(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    serval_fountain_decoder_t** out_dec) {
    return serval_fountain_decoder_create_with_pool(k, packet_bytes, cfg, nullptr, out_dec);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_destroy(
    serval_fountain_decoder_t* dec) {
    free_handle(dec);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_reset(
    serval_fountain_decoder_t* dec,
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg) {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t ks_st = validate_fountain_k_s(k, packet_bytes);
    if (ks_st != SERVAL_STATUS_OK) {
        return ks_st;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Copy effective config by value before touching any arena state.
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : dec->c_cfg;
    serval::FountainConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_fountain_config(eff_c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (dec->shared_pool != nullptr) {
        eff_threads = dec->shared_pool->eff_threads;
        cpp_cfg.max_parallel_threads = (eff_threads > 1u) ? eff_threads : 0u;
    }

    const size_t req_ws =
        serval::FountainDecoder::required_workspace_bytes(k, packet_bytes, cpp_cfg, eff_threads);
    if (req_ws == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Reuse existing arena in-place ONLY when the exact layout already succeeded in dec->ws;
    // stage independent storage for any geometry/config change so failure leaves prior state untouched.
    const bool same_layout = (k == dec->k && packet_bytes == dec->packet_bytes &&
                              fountain_config_equal(cpp_cfg, dec->cpp_cfg) &&
                              req_ws <= dec->ws.capacity());
    const bool stage_new_ws = !same_layout;
    const bool need_new_out_ptrs = (k > dec->out_ptrs_buf.capacity());
    const bool need_new_pool = (dec->shared_pool == nullptr) && (eff_threads != dec->eff_threads);

    serval::Workspace new_ws;
    if (stage_new_ws && !new_ws.reserve(req_ws)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    AlignedArray<uint8_t*> new_out_ptrs;
    if (need_new_out_ptrs) {
        const serval_status_t ptrs_st = new_out_ptrs.ensure(k);
        if (ptrs_st != SERVAL_STATUS_OK) {
            return ptrs_st;
        }
    }

    CThreadPool* new_pool = nullptr;
    if (need_new_pool && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        new_pool = c_pool_create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            return pool_st;
        }
    }

    if (stage_new_ws) {
        serval::FountainDecoder new_impl;
        const serval::Status st = new_impl.reset(k, packet_bytes, new_ws, cpp_cfg);
        if (st != serval::Status::Ok) {
            c_pool_destroy(new_pool);
            return to_c_status(st);
        }
        dec->impl = std::move(new_impl);
        dec->ws = std::move(new_ws);
    } else {
        dec->impl = serval::FountainDecoder{};
        dec->ws.reset();
        const serval::Status st = dec->impl.reset(k, packet_bytes, dec->ws, cpp_cfg);
        if (st != serval::Status::Ok) {
            c_pool_destroy(new_pool);
            return to_c_status(st);
        }
    }

    if (need_new_out_ptrs) {
        dec->out_ptrs_buf = std::move(new_out_ptrs);
    }
    if (need_new_pool) {
        c_pool_destroy(dec->owned_pool);
        dec->owned_pool = new_pool;
    }

    dec->c_cfg = eff_c_cfg;
    dec->cpp_cfg = cpp_cfg;
    dec->eff_threads = eff_threads;
    dec->k = k;
    dec->packet_bytes = packet_bytes;
    dec->req_ws_mt = req_ws;
    dec->req_ws_1t = (eff_threads > 1u)
                         ? serval::FountainDecoder::required_workspace_bytes(k, packet_bytes, cpp_cfg, 1u)
                         : req_ws;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_add_packet(
    serval_fountain_decoder_t* dec,
    uint32_t packet_id,
    const uint8_t* data,
    size_t data_bytes) {
    if (dec == nullptr || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return to_c_status(dec->impl.add_packet(packet_id, data, data_bytes));
}

SERVAL_C_API int SERVAL_CALL serval_fountain_decoder_can_decode(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr && dec->impl.can_decode()) ? 1 : 0;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_decode(
    serval_fountain_decoder_t* dec,
    uint8_t* const* out_src_ptrs,
    uint32_t out_count) {
    if (dec == nullptr || out_src_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_count != dec->k) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (!dec->impl.can_decode()) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    size_t ptr_arr_bytes = 0u;
    if (check_array_extent(out_src_ptrs, out_count, sizeof(uint8_t*), ptr_arr_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteInterval fixed_ivs[1];
    size_t n_fixed = 0u;
    if (!push_interval(fixed_ivs, n_fixed, 1u, out_src_ptrs, ptr_arr_bytes, false)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st = check_write_disjoint_readonly(
        fixed_ivs,
        n_fixed,
        static_cast<size_t>(out_count),
        [&](size_t i, ByteInterval& out) noexcept {
            return make_interval(out_src_ptrs[i], dec->packet_bytes, true, out);
        },
        0u,
        empty_interval_fetcher);
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }

    return to_c_status(dec->impl.decode(out_src_ptrs, dec->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_decode_contiguous(
    serval_fountain_decoder_t* dec,
    uint8_t* out_data,
    size_t out_bytes,
    size_t row_stride) {
    if (dec == nullptr || out_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const size_t s = dec->packet_bytes;
    const size_t stride = (row_stride == 0u) ? s : row_stride;
    if (stride < s) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(dec->k - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, s, required_bytes) ||
        out_bytes < required_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(out_data);
    if (required_bytes > std::numeric_limits<uintptr_t>::max() - base) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (!dec->impl.can_decode()) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    uint8_t** ptrs = dec->out_ptrs_buf.data();
    ScopedZeroArray<uint8_t*> clear_ptrs(ptrs, dec->k);
    for (uint32_t i = 0u; i < dec->k; ++i) {
        ptrs[i] = out_data + static_cast<size_t>(i) * stride;
    }
    return to_c_status(dec->impl.decode(ptrs, dec->parallel_for()));
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decoder_verify_extra_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    uint32_t max_threads) {
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return 0u;
    }
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t cfg_threads_unused = 1u;
    if (parse_fountain_config(eff_c_cfg, cpp_cfg, cfg_threads_unused) != SERVAL_STATUS_OK) {
        return 0u;
    }
    cpp_cfg.max_parallel_threads = 0u;
    const uint32_t eff_threads = (max_threads <= 1u) ? 1u : max_threads;
    const size_t core = serval::FountainDecoder::required_verify_extra_scratch_bytes(
        k, packet_bytes, cpp_cfg, eff_threads);
    CallScratchLayout lay{};
    if (core == 0u || !compute_call_scratch_layout(core, 0u, 0u, lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_verify_extra_packet(
    const serval_fountain_decoder_t* dec,
    uint32_t packet_id,
    const uint8_t* data,
    size_t data_bytes,
    int* out_consistent,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes) {
    if (dec == nullptr || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(data, data_bytes) ||
        (out_consistent != nullptr && range_wraps(out_consistent, sizeof(*out_consistent))) ||
        (pool != nullptr && range_wraps(pool, sizeof(*pool))) ||
        range_wraps(scratch, scratch_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Phase-0 non-destructive overlap check BEFORE touching scratch or *out_consistent.
    {
        ByteInterval ivs[6];
        size_t n_ivs = 0u;
        if (!push_interval(ivs, n_ivs, 6u, dec, sizeof(*dec), false) ||
            !push_interval(ivs, n_ivs, 6u, dec->ws.data(), dec->ws.capacity(), false) ||
            !push_interval(ivs, n_ivs, 6u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(ivs, n_ivs, 6u, data, data_bytes, false) ||
            !push_interval(ivs, n_ivs, 6u, out_consistent,
                           (out_consistent != nullptr) ? sizeof(*out_consistent) : 0u, true) ||
            !push_interval(ivs, n_ivs, 6u, scratch, scratch_bytes, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    if (!dec->impl.initialized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!dec->impl.can_decode()) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    if (!serval::FountainEncoder::is_valid_packet_id(dec->k, packet_id)) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    // Zero-alloc preflight BEFORE sizing or allocating scratch: enforces exact C++
    // precedence (DuplicatePacket / InvalidSize before WorkspaceTooSmall / OOM) for
    // BOTH external scratch and (scratch == NULL, scratch_bytes == 0).
    {
        serval::Workspace empty_ws;
        const serval::Status pre = dec->impl.verify_extra_packet(
            packet_id, data, data_bytes, empty_ws, nullptr, serval::ParallelForFn{});
        if (pre != serval::Status::WorkspaceTooSmall) {
            return (pre == serval::Status::Ok) ? SERVAL_STATUS_INTERNAL_ERROR : to_c_status(pre);
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    const size_t core_ws = serval::FountainDecoder::required_verify_extra_scratch_bytes(
        dec->k, dec->packet_bytes, dec->cpp_cfg, eff_threads);
    CallScratchLayout lay{};
    if (core_ws == 0u || !compute_call_scratch_layout(core_ws, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    // Sentinel `true`: C++ writes `false` ONLY on algebraic mismatch, leaving it `true` on any
    // preflight InvalidArgument so *out_consistent stays untouched on preflight errors.
    bool cpp_consistent = true;
    const serval::Status st = dec->impl.verify_extra_packet(
        packet_id, data, data_bytes, call_ws,
        (out_consistent != nullptr) ? &cpp_consistent : nullptr, pf);
    if (st == serval::Status::Ok) {
        if (out_consistent != nullptr) {
            *out_consistent = 1;
        }
        return SERVAL_STATUS_OK;
    }
    if (st == serval::Status::InvalidArgument && out_consistent != nullptr && !cpp_consistent) {
        *out_consistent = 0;
    }
    return to_c_status(st);
}

namespace {

[[nodiscard]] inline serval_status_t restore_clean_fountain_decoder(
    serval_fountain_decoder_t* dec) noexcept {
    // Fast path: already an empty initialized decoder (no ingested packets or prior stats).
    if (dec->impl.initialized() &&
        dec->impl.received_count() == 0u &&
        dec->impl.last_regime_used() == serval::FountainDecodeRegime::None &&
        dec->impl.active_tier() == serval::FountainEncoder::base_tier_for_k(dec->k)) {
        return SERVAL_STATUS_OK;
    }

    // Use cached layout sizing computed in create/reset (recompute defensively only if unset).
    size_t req_ws_mt = dec->req_ws_mt;
    size_t req_ws_1t = dec->req_ws_1t;
    if (req_ws_1t == 0u) [[unlikely]] {
        req_ws_mt = serval::FountainDecoder::required_workspace_bytes(
            dec->k, dec->packet_bytes, dec->cpp_cfg, dec->eff_threads);
        req_ws_1t = serval::FountainDecoder::required_workspace_bytes(
            dec->k, dec->packet_bytes, dec->cpp_cfg, 1u);
    }
    const size_t req_ws = (req_ws_mt > 0u) ? req_ws_mt : req_ws_1t;
    if (req_ws == 0u) {
        return SERVAL_STATUS_INTERNAL_ERROR;
    }

    if (dec->ws.capacity() < req_ws_1t) {
        serval::Workspace staged_ws;
        if (!staged_ws.reserve(req_ws) &&
            (req_ws == req_ws_1t || !staged_ws.reserve(req_ws_1t))) {
            return SERVAL_STATUS_OUT_OF_MEMORY;
        }
        serval::FountainDecoder staged_impl;
        const serval::Status st =
            staged_impl.reset(dec->k, dec->packet_bytes, staged_ws, dec->cpp_cfg);
        if (st != serval::Status::Ok) {
            return to_c_status(st);
        }
        dec->impl = std::move(staged_impl);
        dec->ws = std::move(staged_ws);
        return SERVAL_STATUS_OK;
    }

    dec->ws.reset();
    serval::FountainDecoder fresh_impl;
    const serval::Status st =
        fresh_impl.reset(dec->k, dec->packet_bytes, dec->ws, dec->cpp_cfg);
    if (st == serval::Status::Ok) {
        dec->impl = std::move(fresh_impl);
        return SERVAL_STATUS_OK;
    }

    // Defensive recovery: should be unreachable for an already-validated layout on a
    // pre-reserved arena; stage an independent workspace rather than leaving dec uninitialized.
    serval::Workspace fallback_ws;
    if (fallback_ws.reserve(req_ws) ||
        (req_ws != req_ws_1t && fallback_ws.reserve(req_ws_1t))) {
        serval::FountainDecoder fallback_impl;
        if (fallback_impl.reset(dec->k, dec->packet_bytes, fallback_ws, dec->cpp_cfg) ==
            serval::Status::Ok) {
            dec->impl = std::move(fallback_impl);
            dec->ws = std::move(fallback_ws);
            return SERVAL_STATUS_OK;
        }
    }
    dec->impl = serval::FountainDecoder{};
    return to_c_status(st);
}

}  // namespace

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_decode_block(
    serval_fountain_decoder_t* dec,
    const uint32_t* packet_ids,
    const uint8_t* const* packet_ptrs,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* const* out_src_ptrs,
    uint32_t out_count) {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    // Establish the documented clean empty-decoder postcondition immediately so
    // EVERY error return (preflight or late) leaves an empty initialized decoder.
    const serval_status_t init_clr = restore_clean_fountain_decoder(dec);
    if (init_clr != SERVAL_STATUS_OK) {
        return init_clr;
    }
    if (packet_count == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    if (out_src_ptrs == nullptr || packet_ids == nullptr || packet_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_count != dec->k) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Validate control-array extents before any indexed read, then validate all
    // packet IDs, wire lengths, and full read/write disjointness before ingesting.
    size_t ids_bytes = 0u;
    size_t in_ptrs_bytes = 0u;
    size_t lens_bytes = 0u;
    size_t out_ptrs_bytes = 0u;
    if (check_array_extent(packet_ids, packet_count, sizeof(uint32_t), ids_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(packet_ptrs, packet_count, sizeof(const uint8_t*), in_ptrs_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(packet_lens, packet_count, sizeof(size_t), lens_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_src_ptrs, out_count, sizeof(uint8_t*), out_ptrs_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t k = dec->k;
    const size_t s = dec->packet_bytes;
    const size_t wire_aligned = serval::FountainEncoder::max_repair_wire_bytes(s);
    if (wire_aligned == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    for (uint32_t i = 0u; i < packet_count; ++i) {
        if (packet_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t pid = packet_ids[i];
        size_t len = 0u;
        if (pid < k) [[likely]] {
            if (packet_lens != nullptr) {
                len = packet_lens[i];
                if (len != s && len != wire_aligned) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            } else {
                len = s;
            }
        } else {
            if (!serval::FountainEncoder::is_valid_packet_id(k, pid)) {
                return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            len = (packet_lens != nullptr)
                      ? packet_lens[i]
                      : serval::FountainEncoder::packet_wire_bytes(s, k, pid);
            if (!is_valid_fountain_packet_len(k, s, pid, len)) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
        }
        if (range_wraps(packet_ptrs[i], len)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    for (uint32_t i = 0u; i < out_count; ++i) {
        if (out_src_ptrs[i] != nullptr && range_wraps(out_src_ptrs[i], s)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    ByteInterval fixed_ivs[4];
    size_t n_fixed = 0u;
    if (!push_interval(fixed_ivs, n_fixed, 4u, packet_ids, ids_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 4u, packet_ptrs, in_ptrs_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 4u, packet_lens, lens_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 4u, out_src_ptrs, out_ptrs_bytes, false)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st = check_write_disjoint_readonly(
        fixed_ivs,
        n_fixed,
        static_cast<size_t>(out_count),
        [&](size_t i, ByteInterval& out) noexcept {
            return make_interval(out_src_ptrs[i], s, true, out);
        },
        static_cast<size_t>(packet_count),
        [&](size_t j, ByteInterval& out) noexcept {
            const uint32_t pid = packet_ids[j];
            const size_t len =
                (packet_lens != nullptr)
                    ? packet_lens[j]
                    : ((pid < k) ? s : serval::FountainEncoder::packet_wire_bytes(s, k, pid));
            return make_interval(packet_ptrs[j], len, false, out);
        });
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }

    // Staged add_packet + decode so success leaves planes_populated == true (reusable!)
    // and any error restores a clean initialized decoder without half-populated state.
    for (uint32_t i = 0u; i < packet_count; ++i) {
        const uint32_t pid = packet_ids[i];
        const size_t len =
            (packet_lens != nullptr)
                ? packet_lens[i]
                : ((pid < k) ? s : serval::FountainEncoder::packet_wire_bytes(s, k, pid));
        const serval::Status st = dec->impl.add_packet(pid, packet_ptrs[i], len);
        if (st != serval::Status::Ok) {
            const serval_status_t clr = restore_clean_fountain_decoder(dec);
            return (clr != SERVAL_STATUS_OK) ? clr : to_c_status(st);
        }
    }
    if (!dec->impl.can_decode()) {
        const serval_status_t clr = restore_clean_fountain_decoder(dec);
        return (clr != SERVAL_STATUS_OK) ? clr : SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    const serval::Status dec_st = dec->impl.decode(out_src_ptrs, dec->parallel_for());
    if (dec_st != serval::Status::Ok) {
        const serval_status_t clr = restore_clean_fountain_decoder(dec);
        return (clr != SERVAL_STATUS_OK) ? clr : to_c_status(dec_st);
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_decode_block_contiguous(
    serval_fountain_decoder_t* dec,
    const uint32_t* packet_ids,
    const uint8_t* packets_data,
    size_t packets_bytes,
    size_t in_row_stride,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t out_row_stride) {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t init_clr = restore_clean_fountain_decoder(dec);
    if (init_clr != SERVAL_STATUS_OK) {
        return init_clr;
    }
    if (packet_count == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    if (out_data == nullptr || packet_ids == nullptr || packets_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t ids_bytes = 0u;
    size_t lens_bytes = 0u;
    if (check_array_extent(packet_ids, packet_count, sizeof(uint32_t), ids_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(packet_lens, packet_count, sizeof(size_t), lens_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t k = dec->k;
    const size_t s = dec->packet_bytes;
    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(s);
    if (max_wire == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t in_stride = (in_row_stride == 0u) ? max_wire : in_row_stride;
    const size_t out_stride = (out_row_stride == 0u) ? s : out_row_stride;
    if (out_stride < s || in_stride == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t out_offset_last = 0u;
    size_t out_required = 0u;
    if (!checked_mul_size(static_cast<size_t>(k - 1u), out_stride, out_offset_last) ||
        !checked_add_size(out_offset_last, s, out_required) ||
        out_bytes < out_required) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t in_used_bytes = 0u;
    for (uint32_t i = 0u; i < packet_count; ++i) {
        const uint32_t pid = packet_ids[i];
        size_t len = 0u;
        if (pid < k) [[likely]] {
            if (packet_lens != nullptr) {
                len = packet_lens[i];
                if ((len != s && len != max_wire) || len > in_stride) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            } else {
                len = s;
                if (len > in_stride) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            }
        } else {
            if (!serval::FountainEncoder::is_valid_packet_id(k, pid)) {
                return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            len = (packet_lens != nullptr)
                      ? packet_lens[i]
                      : serval::FountainEncoder::packet_wire_bytes(s, k, pid);
            if (!is_valid_fountain_packet_len(k, s, pid, len) || len > in_stride) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
        }
        size_t off = 0u;
        size_t end_off = 0u;
        if (!checked_mul_size(static_cast<size_t>(i), in_stride, off) ||
            !checked_add_size(off, len, end_off) ||
            end_off > packets_bytes) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (end_off > in_used_bytes) {
            in_used_bytes = end_off;
        }
    }

    ByteInterval ivs[4];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 4u, packet_ids, ids_bytes, false) ||
        !push_interval(ivs, n_ivs, 4u, packet_lens, lens_bytes, false) ||
        !push_interval(ivs, n_ivs, 4u, packets_data, in_used_bytes, false) ||
        !push_interval(ivs, n_ivs, 4u, out_data, out_required, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    for (uint32_t i = 0u; i < packet_count; ++i) {
        const uint32_t pid = packet_ids[i];
        const size_t len =
            (packet_lens != nullptr)
                ? packet_lens[i]
                : ((pid < k) ? s : serval::FountainEncoder::packet_wire_bytes(s, k, pid));
        const uint8_t* pkt = packets_data + static_cast<size_t>(i) * in_stride;
        const serval::Status st = dec->impl.add_packet(pid, pkt, len);
        if (st != serval::Status::Ok) {
            const serval_status_t clr = restore_clean_fountain_decoder(dec);
            return (clr != SERVAL_STATUS_OK) ? clr : to_c_status(st);
        }
    }
    if (!dec->impl.can_decode()) {
        const serval_status_t clr = restore_clean_fountain_decoder(dec);
        return (clr != SERVAL_STATUS_OK) ? clr : SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    uint8_t** out_ptrs = dec->out_ptrs_buf.data();
    ScopedZeroArray<uint8_t*> clear_ptrs(out_ptrs, dec->k);
    for (uint32_t i = 0u; i < dec->k; ++i) {
        out_ptrs[i] = out_data + static_cast<size_t>(i) * out_stride;
    }
    const serval::Status dec_st = dec->impl.decode(out_ptrs, dec->parallel_for());
    if (dec_st != serval::Status::Ok) {
        const serval_status_t clr = restore_clean_fountain_decoder(dec);
        return (clr != SERVAL_STATUS_OK) ? clr : to_c_status(dec_st);
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_source_count(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.source_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_domain_size(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.domain_size() : 0u;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decoder_packet_bytes(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.packet_bytes() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_received_source_count(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.received_source_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_received_repair_count(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.received_repair_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_received_count(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.received_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_missing_source_count(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.missing_source_count() : 0u;
}

SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_decoder_active_tier(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? to_c_tier(dec->impl.active_tier())
                            : static_cast<serval_tier_t>(SERVAL_TIER_INVALID);
}

SERVAL_C_API serval_fountain_decode_regime_t SERVAL_CALL serval_fountain_decoder_last_regime(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? to_c_regime(dec->impl.last_regime_used())
                            : static_cast<serval_fountain_decode_regime_t>(SERVAL_FOUNTAIN_REGIME_NONE);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decoder_last_stats(
    const serval_fountain_decoder_t* dec,
    serval_fountain_decode_stats_t* out_stats) {
    if (dec == nullptr || out_stats == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_stats, sizeof(*out_stats))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    write_c_decode_stats(dec->impl.last_stats(), *out_stats);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decoder_num_threads(
    const serval_fountain_decoder_t* dec) {
    return (dec != nullptr) ? dec->eff_threads : 0u;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_block_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg,
    uint32_t max_threads) {
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return 0u;
    }
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t cfg_threads_unused = 1u;
    if (parse_fountain_config(eff_c_cfg, cpp_cfg, cfg_threads_unused) != SERVAL_STATUS_OK) {
        return 0u;
    }
    const uint32_t eff_threads = (max_threads <= 1u) ? 1u : max_threads;
    cpp_cfg.max_parallel_threads = (eff_threads > 1u) ? eff_threads : 0u;

    const size_t core_ws =
        serval::FountainDecoder::required_disjoint_decode_block_workspace_bytes(
            k, packet_bytes, cpp_cfg, eff_threads);
    if (core_ws == 0u) {
        return 0u;
    }
    const size_t eff_pkt =
        (packet_count == 0u) ? static_cast<size_t>(k) : static_cast<size_t>(packet_count);
    CallScratchLayout lay{};
    if (!compute_call_scratch_layout(core_ws, eff_pkt, static_cast<size_t>(k), lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_block(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    const uint32_t* packet_ids,
    const uint8_t* const* packet_ptrs,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* const* out_src_ptrs,
    uint32_t out_count,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes,
    serval_fountain_decode_stats_t* out_stats) {
    const serval_status_t ks_st = validate_fountain_k_s(k, packet_bytes);
    if (ks_st != SERVAL_STATUS_OK) {
        return ks_st;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t cfg_threads_unused = 1u;
    const serval_status_t cfg_st = parse_fountain_config(eff_c_cfg, cpp_cfg, cfg_threads_unused);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(scratch, scratch_bytes) ||
        range_wraps(out_stats, (out_stats != nullptr) ? sizeof(*out_stats) : 0u)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (out_count != k) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (packet_count == 0u) {
        const serval_status_t z_st =
            check_zero_work_decode_overlap(cfg, pool, scratch, scratch_bytes, out_stats);
        if (z_st != SERVAL_STATUS_OK) {
            return z_st;
        }
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    if (packet_ids == nullptr || packet_ptrs == nullptr || out_src_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (pool != nullptr && range_wraps(pool, sizeof(*pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    cpp_cfg.max_parallel_threads = (eff_threads > 1u) ? eff_threads : 0u;

    size_t ids_bytes = 0u;
    size_t in_ptrs_bytes = 0u;
    size_t lens_bytes = 0u;
    size_t out_ptrs_bytes = 0u;
    if (check_array_extent(packet_ids, packet_count, sizeof(uint32_t), ids_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(packet_ptrs, packet_count, sizeof(const uint8_t*), in_ptrs_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(packet_lens, packet_count, sizeof(size_t), lens_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_src_ptrs, out_count, sizeof(uint8_t*), out_ptrs_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t wire_aligned = serval::FountainEncoder::max_repair_wire_bytes(packet_bytes);
    if (wire_aligned == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Phase-0 / Phase-1 strictly read-only preflight BEFORE touching scratch, outputs, or out_stats.
    for (uint32_t i = 0u; i < packet_count; ++i) {
        if (packet_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t pid = packet_ids[i];
        size_t len = 0u;
        if (pid < k) [[likely]] {
            if (packet_lens != nullptr) {
                len = packet_lens[i];
                if (len != packet_bytes && len != wire_aligned) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            } else {
                len = packet_bytes;
            }
        } else {
            if (!serval::FountainEncoder::is_valid_packet_id(k, pid)) {
                return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            len = (packet_lens != nullptr)
                      ? packet_lens[i]
                      : serval::FountainEncoder::packet_wire_bytes(packet_bytes, k, pid);
            if (!is_valid_fountain_packet_len(k, packet_bytes, pid, len)) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
        }
        if (range_wraps(packet_ptrs[i], len)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    for (uint32_t i = 0u; i < out_count; ++i) {
        if (out_src_ptrs[i] != nullptr && range_wraps(out_src_ptrs[i], packet_bytes)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    {
        ByteInterval fixed_ivs[8];
        size_t n_fixed = 0u;
        if (!push_interval(fixed_ivs, n_fixed, 8u, cfg, (cfg != nullptr) ? sizeof(*cfg) : 0u, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, packet_ids, ids_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, packet_ptrs, in_ptrs_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, packet_lens, lens_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, out_src_ptrs, out_ptrs_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 8u, scratch, scratch_bytes, true) ||
            !push_interval(
                fixed_ivs, n_fixed, 8u, out_stats, (out_stats != nullptr) ? sizeof(*out_stats) : 0u, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const serval_status_t ov_st = check_write_disjoint_readonly(
            fixed_ivs,
            n_fixed,
            static_cast<size_t>(out_count),
            [&](size_t i, ByteInterval& out) noexcept {
                return make_interval(out_src_ptrs[i], packet_bytes, true, out);
            },
            static_cast<size_t>(packet_count),
            [&](size_t j, ByteInterval& out) noexcept {
                const uint32_t pid = packet_ids[j];
                const size_t len =
                    (packet_lens != nullptr)
                        ? packet_lens[j]
                        : ((pid < k) ? packet_bytes
                                     : serval::FountainEncoder::packet_wire_bytes(packet_bytes, k, pid));
                return make_interval(packet_ptrs[j], len, false, out);
            });
        if (ov_st != SERVAL_STATUS_OK) {
            return ov_st;
        }
    }

    const size_t core_ws =
        serval::FountainDecoder::required_disjoint_decode_block_workspace_bytes(
            k, packet_bytes, cpp_cfg, eff_threads);
    CallScratchLayout public_lay{};
    CallScratchLayout lay{};
    if (core_ws == 0u ||
        !compute_call_scratch_layout(
            core_ws, static_cast<size_t>(packet_count), static_cast<size_t>(k), public_lay) ||
        !compute_call_scratch_layout(core_ws, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, public_lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    // Phase 2: zero-copy stateless borrowed-input block decode with exact W-byte Workspace.
    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    serval::FountainDecodeStats cpp_stats{};
    const serval::Status st = serval::FountainDecoder::decode_block_stateless(
        k,
        packet_bytes,
        packet_ids,
        packet_ptrs,
        packet_lens,
        packet_count,
        out_src_ptrs,
        call_ws,
        pf,
        cpp_cfg,
        (out_stats != nullptr) ? &cpp_stats : nullptr);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_stats != nullptr) {
        write_c_decode_stats(cpp_stats, *out_stats);
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_block_contiguous(
    uint32_t k,
    size_t packet_bytes,
    const serval_fountain_config_t* cfg,
    const uint32_t* packet_ids,
    const uint8_t* packets_data,
    size_t packets_bytes,
    size_t in_row_stride,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t out_row_stride,
    serval_thread_pool_t* pool,
    void* scratch,
    size_t scratch_bytes,
    serval_fountain_decode_stats_t* out_stats) {
    const serval_status_t ks_st = validate_fountain_k_s(k, packet_bytes);
    if (ks_st != SERVAL_STATUS_OK) {
        return ks_st;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t cfg_threads_unused = 1u;
    const serval_status_t cfg_st = parse_fountain_config(eff_c_cfg, cpp_cfg, cfg_threads_unused);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (scratch == nullptr && scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(scratch, scratch_bytes) ||
        range_wraps(out_stats, (out_stats != nullptr) ? sizeof(*out_stats) : 0u)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (packet_count == 0u) {
        const serval_status_t z_st =
            check_zero_work_decode_overlap(cfg, pool, scratch, scratch_bytes, out_stats);
        if (z_st != SERVAL_STATUS_OK) {
            return z_st;
        }
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    if (out_data == nullptr || packet_ids == nullptr || packets_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (pool != nullptr && range_wraps(pool, sizeof(*pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t ids_bytes = 0u;
    size_t lens_bytes = 0u;
    if (check_array_extent(packet_ids, packet_count, sizeof(uint32_t), ids_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(packet_lens, packet_count, sizeof(size_t), lens_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(packet_bytes);
    if (max_wire == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t in_stride = (in_row_stride == 0u) ? max_wire : in_row_stride;
    const size_t out_stride = (out_row_stride == 0u) ? packet_bytes : out_row_stride;
    if (out_stride < packet_bytes || in_stride == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t out_offset_last = 0u;
    size_t out_required = 0u;
    if (!checked_mul_size(static_cast<size_t>(k - 1u), out_stride, out_offset_last) ||
        !checked_add_size(out_offset_last, packet_bytes, out_required) ||
        out_bytes < out_required) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    size_t in_used_bytes = 0u;
    for (uint32_t i = 0u; i < packet_count; ++i) {
        const uint32_t pid = packet_ids[i];
        size_t len = 0u;
        if (pid < k) [[likely]] {
            if (packet_lens != nullptr) {
                len = packet_lens[i];
                if ((len != packet_bytes && len != max_wire) || len > in_stride) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            } else {
                len = packet_bytes;
                if (len > in_stride) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            }
        } else {
            if (!serval::FountainEncoder::is_valid_packet_id(k, pid)) {
                return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            len = (packet_lens != nullptr)
                      ? packet_lens[i]
                      : serval::FountainEncoder::packet_wire_bytes(packet_bytes, k, pid);
            if (!is_valid_fountain_packet_len(k, packet_bytes, pid, len) || len > in_stride) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
        }
        size_t off = 0u;
        size_t end_off = 0u;
        if (!checked_mul_size(static_cast<size_t>(i), in_stride, off) ||
            !checked_add_size(off, len, end_off) ||
            end_off > packets_bytes) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (end_off > in_used_bytes) {
            in_used_bytes = end_off;
        }
    }

    // Phase-0 / Phase-1 stack overlap check BEFORE touching scratch, outputs, or out_stats.
    {
        ByteInterval ivs[8];
        size_t n_ivs = 0u;
        if (!push_interval(ivs, n_ivs, 8u, cfg, (cfg != nullptr) ? sizeof(*cfg) : 0u, false) ||
            !push_interval(ivs, n_ivs, 8u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(ivs, n_ivs, 8u, packet_ids, ids_bytes, false) ||
            !push_interval(ivs, n_ivs, 8u, packet_lens, lens_bytes, false) ||
            !push_interval(ivs, n_ivs, 8u, packets_data, in_used_bytes, false) ||
            !push_interval(ivs, n_ivs, 8u, out_data, out_required, true) ||
            !push_interval(ivs, n_ivs, 8u, scratch, scratch_bytes, true) ||
            !push_interval(ivs, n_ivs, 8u, out_stats, (out_stats != nullptr) ? sizeof(*out_stats) : 0u, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    cpp_cfg.max_parallel_threads = (eff_threads > 1u) ? eff_threads : 0u;

    const size_t core_ws =
        serval::FountainDecoder::required_disjoint_decode_block_workspace_bytes(
            k, packet_bytes, cpp_cfg, eff_threads);
    CallScratchLayout lay{};
    if (core_ws == 0u ||
        !compute_call_scratch_layout(
            core_ws, static_cast<size_t>(packet_count), static_cast<size_t>(k), lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st =
        call_mem.acquire(scratch, scratch_bytes, lay.aligned_total, lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    // Phase 2: exact W-byte Workspace at [0, W), input/output pointer tables strictly after W.
    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const uint8_t** in_ptrs =
        ::new (call_mem.data() + lay.ptr_offset) const uint8_t*[static_cast<size_t>(packet_count)];
    uint8_t** out_ptrs =
        ::new (call_mem.data() + lay.ptr2_offset) uint8_t*[static_cast<size_t>(k)];
    for (uint32_t i = 0u; i < packet_count; ++i) {
        in_ptrs[i] = packets_data + static_cast<size_t>(i) * in_stride;
    }
    for (uint32_t i = 0u; i < k; ++i) {
        out_ptrs[i] = out_data + static_cast<size_t>(i) * out_stride;
    }

    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    serval::FountainDecodeStats cpp_stats{};
    const serval::Status st = serval::FountainDecoder::decode_block_stateless(
        k,
        packet_bytes,
        packet_ids,
        in_ptrs,
        packet_lens,
        packet_count,
        out_ptrs,
        call_ws,
        pf,
        cpp_cfg,
        (out_stats != nullptr) ? &cpp_stats : nullptr);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_stats != nullptr) {
        write_c_decode_stats(cpp_stats, *out_stats);
    }
    return SERVAL_STATUS_OK;
}

// ============================================================================
// Mode 1: Immutable Shared Multi-Stripe Decode Plan (7.5a)
// ============================================================================

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_plan_workspace_bytes(
    uint32_t k,
    const uint32_t* packet_ids,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg) {
    if (k == 0u || k > serval::FountainEncoder::kMaxK || packet_ids == nullptr) {
        return 0u;
    }
    size_t ids_bytes = 0u;
    if (check_array_extent(packet_ids, packet_count, sizeof(uint32_t), ids_bytes) != SERVAL_STATUS_OK) {
        return 0u;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return 0u;
    }
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t cfg_threads_unused = 1u;
    if (parse_fountain_config(eff_c_cfg, cpp_cfg, cfg_threads_unused) != SERVAL_STATUS_OK) {
        return 0u;
    }
    cpp_cfg.max_parallel_threads = 0u;
    return serval::FountainDecodePlan::required_workspace_bytes(k, packet_ids, packet_count, cpp_cfg);
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_plan_init_scratch_bytes(
    uint32_t k,
    const uint32_t* packet_ids,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg,
    uint32_t max_threads) {
    if (k == 0u || k > serval::FountainEncoder::kMaxK || packet_ids == nullptr ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    size_t ids_bytes = 0u;
    if (check_array_extent(packet_ids, packet_count, sizeof(uint32_t), ids_bytes) != SERVAL_STATUS_OK) {
        return 0u;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return 0u;
    }
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t cfg_threads_unused = 1u;
    if (parse_fountain_config(eff_c_cfg, cpp_cfg, cfg_threads_unused) != SERVAL_STATUS_OK) {
        return 0u;
    }
    cpp_cfg.max_parallel_threads = 0u;
    const uint32_t eff_threads = (max_threads <= 1u) ? 1u : max_threads;
    const size_t core = serval::FountainDecodePlan::required_init_scratch_bytes(
        k, packet_ids, packet_count, cpp_cfg, eff_threads);
    CallScratchLayout lay{};
    if (core == 0u || !compute_call_scratch_layout(core, 0u, 0u, lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_plan_stripe_scratch_bytes(
    uint32_t k,
    size_t packet_bytes,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg,
    uint32_t max_threads) {
    if (validate_fountain_k_s(k, packet_bytes) != SERVAL_STATUS_OK ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return 0u;
    }
    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t cfg_threads_unused = 1u;
    if (parse_fountain_config(eff_c_cfg, cpp_cfg, cfg_threads_unused) != SERVAL_STATUS_OK) {
        return 0u;
    }
    cpp_cfg.max_parallel_threads = 0u;
    const uint32_t eff_threads = (max_threads <= 1u) ? 1u : max_threads;
    const size_t core = serval::FountainDecodePlan::required_stripe_scratch_bytes(
        k, packet_bytes, cpp_cfg, eff_threads);
    if (core == 0u) {
        return 0u;
    }
    const size_t eff_pkt =
        (packet_count < k) ? static_cast<size_t>(k) : static_cast<size_t>(packet_count);
    CallScratchLayout lay{};
    if (!compute_call_scratch_layout(core, eff_pkt, static_cast<size_t>(k), lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API size_t SERVAL_CALL serval_fountain_decode_plan_plan_stripe_scratch_bytes(
    const serval_fountain_decode_plan_t* plan,
    size_t packet_bytes,
    uint32_t max_threads) {
    if (plan == nullptr || !plan->impl.initialized() ||
        packet_bytes == 0u ||
        serval::FountainEncoder::max_repair_wire_bytes(packet_bytes) == 0u ||
        max_threads > SERVAL_MAX_THREADS) {
        return 0u;
    }
    const uint32_t eff_threads = (max_threads <= 1u) ? 1u : max_threads;
    const size_t core = plan->impl.stripe_scratch_bytes(packet_bytes, eff_threads);
    CallScratchLayout lay{};
    if (core == 0u ||
        !compute_call_scratch_layout(
            core, static_cast<size_t>(plan->input_packet_count), static_cast<size_t>(plan->k), lay)) {
        return 0u;
    }
    return lay.external_total;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_plan_create(
    uint32_t k,
    const uint32_t* packet_ids,
    uint32_t packet_count,
    const serval_fountain_config_t* cfg,
    serval_thread_pool_t* pool,
    void* init_scratch,
    size_t init_scratch_bytes,
    serval_fountain_decode_plan_t** out_plan) {
    if (out_plan == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_plan, sizeof(*out_plan)) ||
        (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) ||
        (pool != nullptr && range_wraps(pool, sizeof(*pool))) ||
        range_wraps(init_scratch, init_scratch_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    size_t ids_bytes = 0u;
    if (packet_ids != nullptr &&
        check_array_extent(packet_ids, packet_count, sizeof(uint32_t), ids_bytes) != SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    {
        ByteInterval ivs[5];
        size_t n_ivs = 0u;
        if (!push_interval(ivs, n_ivs, 5u, out_plan, sizeof(*out_plan), true) ||
            !push_interval(ivs, n_ivs, 5u, init_scratch, init_scratch_bytes, true) ||
            !push_interval(ivs, n_ivs, 5u, cfg, (cfg != nullptr) ? sizeof(*cfg) : 0u, false) ||
            !push_interval(ivs, n_ivs, 5u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(ivs, n_ivs, 5u, packet_ids, ids_bytes, false)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    *out_plan = nullptr;

    if (k == 0u || k > serval::FountainEncoder::kMaxK || packet_ids == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (init_scratch == nullptr && init_scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const serval_fountain_config_t eff_c_cfg = (cfg != nullptr) ? *cfg : default_c_fountain_config();
    serval::FountainConfig cpp_cfg{};
    uint32_t cfg_threads_unused = 1u;
    const serval_status_t cfg_st = parse_fountain_config(eff_c_cfg, cpp_cfg, cfg_threads_unused);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    cpp_cfg.max_parallel_threads = 0u;

    const size_t req_ws =
        serval::FountainDecodePlan::required_workspace_bytes(k, packet_ids, packet_count, cpp_cfg);
    if (req_ws == 0u) {
        // Run zero-heap exact scanner via empty workspaces so CapacityExceeded / DuplicatePacket /
        // NeedMorePackets take exact C++ precedence before WorkspaceTooSmall or INVALID_SIZE.
        serval::FountainDecodePlan tmp_plan;
        serval::Workspace empty_ws;
        serval::Workspace empty_sc;
        const serval::Status scan_st = tmp_plan.init(
            k, packet_ids, packet_count, cpp_cfg, empty_ws, empty_sc);
        return (scan_st == serval::Status::WorkspaceTooSmall || scan_st == serval::Status::Ok)
                   ? SERVAL_STATUS_INVALID_SIZE
                   : to_c_status(scan_st);
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    const size_t core_init = serval::FountainDecodePlan::required_init_scratch_bytes(
        k, packet_ids, packet_count, cpp_cfg, eff_threads);
    CallScratchLayout lay{};
    if (core_init == 0u || !compute_call_scratch_layout(core_init, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ScopedCallScratch init_mem;
    const serval_status_t mem_st =
        init_mem.acquire(init_scratch, init_scratch_bytes, lay.aligned_total, lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    serval_fountain_decode_plan_t* plan = alloc_handle<serval_fountain_decode_plan_t>();
    if (plan == nullptr) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    if (!plan->ws.reserve(req_ws)) {
        free_handle(plan);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    const serval_status_t ids_st = plan->packet_ids_copy.ensure(packet_count);
    if (ids_st != SERVAL_STATUS_OK) {
        free_handle(plan);
        return ids_st;
    }
    const serval_status_t pres_st = plan->src_present.ensure(k);
    if (pres_st != SERVAL_STATUS_OK) {
        free_handle(plan);
        return pres_st;
    }
    if (packet_count > 0u) {
        std::memcpy(plan->packet_ids_copy.data(), packet_ids, ids_bytes);
        uint8_t* const pres = plan->src_present.data();
        for (uint32_t i = 0u; i < packet_count; ++i) {
            const uint32_t pid = plan->packet_ids_copy.data()[i];
            if (pid < k) {
                pres[pid] = 1u;
            }
        }
    }

    serval::Workspace call_init_ws = serval::Workspace::from_external(init_mem.data(), lay.ws_bytes);
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    const serval::Status st = plan->impl.init(
        k, plan->packet_ids_copy.data(), packet_count, cpp_cfg, plan->ws, call_init_ws, pf);
    if (st != serval::Status::Ok) {
        free_handle(plan);
        return to_c_status(st);
    }

    plan->k = k;
    plan->input_packet_count = packet_count;
    *out_plan = plan;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_plan_destroy(
    serval_fountain_decode_plan_t* plan) {
    free_handle(plan);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_plan_decode_stripe(
    const serval_fountain_decode_plan_t* plan,
    size_t packet_bytes,
    const uint8_t* const* packet_ptrs,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* const* out_src_ptrs,
    uint32_t out_count,
    serval_thread_pool_t* pool,
    void* stripe_scratch,
    size_t stripe_scratch_bytes,
    serval_fountain_decode_stats_t* out_stats) {
    if (plan == nullptr || !plan->impl.initialized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (stripe_scratch == nullptr && stripe_scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(stripe_scratch, stripe_scratch_bytes) ||
        (out_stats != nullptr && range_wraps(out_stats, sizeof(*out_stats))) ||
        (pool != nullptr && range_wraps(pool, sizeof(*pool)))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t wire_aligned = serval::FountainEncoder::max_repair_wire_bytes(packet_bytes);
    if (packet_bytes == 0u || wire_aligned == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (packet_count != plan->input_packet_count || out_count != plan->k) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (packet_ptrs == nullptr || out_src_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t in_ptrs_bytes = 0u;
    size_t lens_bytes = 0u;
    size_t out_ptrs_bytes = 0u;
    if (check_array_extent(packet_ptrs, packet_count, sizeof(const uint8_t*), in_ptrs_bytes) !=
            SERVAL_STATUS_OK ||
        check_array_extent(packet_lens, packet_count, sizeof(size_t), lens_bytes) !=
            SERVAL_STATUS_OK ||
        check_array_extent(out_src_ptrs, out_count, sizeof(uint8_t*), out_ptrs_bytes) !=
            SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t k = plan->k;
    const uint32_t* const pids = plan->packet_ids_copy.data();
    for (uint32_t i = 0u; i < packet_count; ++i) {
        if (packet_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        const uint32_t pid = pids[i];
        size_t len = 0u;
        if (pid < k) [[likely]] {
            if (packet_lens != nullptr) {
                len = packet_lens[i];
                if (len != packet_bytes && len != wire_aligned) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            } else {
                len = packet_bytes;
            }
        } else {
            len = (packet_lens != nullptr)
                      ? packet_lens[i]
                      : serval::FountainEncoder::packet_wire_bytes(packet_bytes, k, pid);
            if (!is_valid_fountain_packet_len(k, packet_bytes, pid, len)) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
        }
        if (range_wraps(packet_ptrs[i], len)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    const uint8_t* const pres = plan->src_present.data();
    for (uint32_t i = 0u; i < out_count; ++i) {
        if (out_src_ptrs[i] == nullptr) {
            if (pres[i] == 0u) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
            continue;
        }
        if (range_wraps(out_src_ptrs[i], packet_bytes)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    // Phase-0 / Phase-1 strictly read-only preflight BEFORE touching scratch, outputs, or out_stats.
    {
        const size_t pids_bytes = static_cast<size_t>(packet_count) * sizeof(uint32_t);
        ByteInterval fixed_ivs[10];
        size_t n_fixed = 0u;
        if (!push_interval(fixed_ivs, n_fixed, 10u, plan, sizeof(*plan), false) ||
            !push_interval(fixed_ivs, n_fixed, 10u, plan->ws.data(), plan->ws.capacity(), false) ||
            !push_interval(fixed_ivs, n_fixed, 10u, pids, pids_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 10u, pres, static_cast<size_t>(k), false) ||
            !push_interval(fixed_ivs, n_fixed, 10u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(fixed_ivs, n_fixed, 10u, packet_ptrs, in_ptrs_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 10u, packet_lens, lens_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 10u, out_src_ptrs, out_ptrs_bytes, false) ||
            !push_interval(fixed_ivs, n_fixed, 10u, stripe_scratch, stripe_scratch_bytes, true) ||
            !push_interval(fixed_ivs, n_fixed, 10u, out_stats,
                           (out_stats != nullptr) ? sizeof(*out_stats) : 0u, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const serval_status_t ov_st = check_write_disjoint_readonly(
            fixed_ivs,
            n_fixed,
            static_cast<size_t>(out_count),
            [&](size_t i, ByteInterval& out) noexcept {
                return make_interval(out_src_ptrs[i], packet_bytes, true, out);
            },
            static_cast<size_t>(packet_count),
            [&](size_t j, ByteInterval& out) noexcept {
                const uint32_t pid = pids[j];
                const size_t len =
                    (packet_lens != nullptr)
                        ? packet_lens[j]
                        : ((pid < k) ? packet_bytes
                                     : serval::FountainEncoder::packet_wire_bytes(packet_bytes, k, pid));
                return make_interval(packet_ptrs[j], len, false, out);
            });
        if (ov_st != SERVAL_STATUS_OK) {
            return ov_st;
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    const size_t core_ws = plan->impl.stripe_scratch_bytes(packet_bytes, eff_threads);
    CallScratchLayout public_lay{};
    CallScratchLayout lay{};
    if (core_ws == 0u ||
        !compute_call_scratch_layout(
            core_ws, static_cast<size_t>(packet_count), static_cast<size_t>(k), public_lay) ||
        !compute_call_scratch_layout(core_ws, 0u, 0u, lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st = call_mem.acquire(
        stripe_scratch, stripe_scratch_bytes, lay.aligned_total, public_lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    serval::FountainDecodeStats cpp_stats{};
    const serval::Status st = plan->impl.decode_stripe(
        k,
        packet_bytes,
        packet_ptrs,
        out_src_ptrs,
        call_ws,
        pf,
        packet_lens,
        (out_stats != nullptr) ? &cpp_stats : nullptr);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_stats != nullptr) {
        write_c_decode_stats(cpp_stats, *out_stats);
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_fountain_decode_plan_decode_stripe_contiguous(
    const serval_fountain_decode_plan_t* plan,
    size_t packet_bytes,
    const uint8_t* packets_data,
    size_t packets_bytes,
    size_t in_row_stride,
    const size_t* packet_lens,
    uint32_t packet_count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t out_row_stride,
    serval_thread_pool_t* pool,
    void* stripe_scratch,
    size_t stripe_scratch_bytes,
    serval_fountain_decode_stats_t* out_stats) {
    if (plan == nullptr || !plan->impl.initialized()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (stripe_scratch == nullptr && stripe_scratch_bytes != 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(stripe_scratch, stripe_scratch_bytes) ||
        (out_stats != nullptr && range_wraps(out_stats, sizeof(*out_stats))) ||
        (pool != nullptr && range_wraps(pool, sizeof(*pool)))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t max_wire = serval::FountainEncoder::max_repair_wire_bytes(packet_bytes);
    if (packet_bytes == 0u || max_wire == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (packet_count != plan->input_packet_count) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (packets_data == nullptr || out_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t lens_bytes = 0u;
    if (check_array_extent(packet_lens, packet_count, sizeof(size_t), lens_bytes) !=
        SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t in_stride = (in_row_stride == 0u) ? max_wire : in_row_stride;
    const size_t out_stride = (out_row_stride == 0u) ? packet_bytes : out_row_stride;
    if (out_stride < packet_bytes || in_stride == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t k = plan->k;
    size_t out_offset_last = 0u;
    size_t out_required = 0u;
    if (!checked_mul_size(static_cast<size_t>(k - 1u), out_stride, out_offset_last) ||
        !checked_add_size(out_offset_last, packet_bytes, out_required) ||
        out_bytes < out_required) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint32_t* const pids = plan->packet_ids_copy.data();
    size_t in_used_bytes = 0u;
    for (uint32_t i = 0u; i < packet_count; ++i) {
        const uint32_t pid = pids[i];
        size_t len = 0u;
        if (pid < k) [[likely]] {
            if (packet_lens != nullptr) {
                len = packet_lens[i];
                if ((len != packet_bytes && len != max_wire) || len > in_stride) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            } else {
                len = packet_bytes;
                if (len > in_stride) {
                    return SERVAL_STATUS_INVALID_SIZE;
                }
            }
        } else {
            len = (packet_lens != nullptr)
                      ? packet_lens[i]
                      : serval::FountainEncoder::packet_wire_bytes(packet_bytes, k, pid);
            if (!is_valid_fountain_packet_len(k, packet_bytes, pid, len) || len > in_stride) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
        }
        size_t off = 0u;
        size_t end_off = 0u;
        if (!checked_mul_size(static_cast<size_t>(i), in_stride, off) ||
            !checked_add_size(off, len, end_off) ||
            end_off > packets_bytes) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (end_off > in_used_bytes) {
            in_used_bytes = end_off;
        }
    }

    // Phase-0 / Phase-1 stack overlap check BEFORE touching scratch, outputs, or out_stats.
    {
        const size_t pids_bytes = static_cast<size_t>(packet_count) * sizeof(uint32_t);
        ByteInterval fixed_ivs[10];
        size_t n_ivs = 0u;
        if (!push_interval(fixed_ivs, n_ivs, 10u, plan, sizeof(*plan), false) ||
            !push_interval(fixed_ivs, n_ivs, 10u, plan->ws.data(), plan->ws.capacity(), false) ||
            !push_interval(fixed_ivs, n_ivs, 10u, pids, pids_bytes, false) ||
            !push_interval(fixed_ivs, n_ivs, 10u, plan->src_present.data(), static_cast<size_t>(k), false) ||
            !push_interval(fixed_ivs, n_ivs, 10u, pool, (pool != nullptr) ? sizeof(*pool) : 0u, false) ||
            !push_interval(fixed_ivs, n_ivs, 10u, packet_lens, lens_bytes, false) ||
            !push_interval(fixed_ivs, n_ivs, 10u, packets_data, in_used_bytes, false) ||
            !push_interval(fixed_ivs, n_ivs, 10u, out_data, out_required, true) ||
            !push_interval(fixed_ivs, n_ivs, 10u, stripe_scratch, stripe_scratch_bytes, true) ||
            !push_interval(fixed_ivs, n_ivs, 10u, out_stats,
                           (out_stats != nullptr) ? sizeof(*out_stats) : 0u, true)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (has_write_overlap(fixed_ivs, n_ivs)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    const uint32_t eff_threads = (pool != nullptr) ? pool->eff_threads : 1u;
    const size_t core_ws = plan->impl.stripe_scratch_bytes(packet_bytes, eff_threads);
    CallScratchLayout lay{};
    if (core_ws == 0u ||
        !compute_call_scratch_layout(
            core_ws, static_cast<size_t>(packet_count), static_cast<size_t>(k), lay)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ScopedCallScratch call_mem;
    const serval_status_t mem_st = call_mem.acquire(
        stripe_scratch, stripe_scratch_bytes, lay.aligned_total, lay.external_total);
    if (mem_st != SERVAL_STATUS_OK) {
        return mem_st;
    }

    serval::Workspace call_ws = serval::Workspace::from_external(call_mem.data(), lay.ws_bytes);
    const uint8_t** in_ptrs =
        ::new (call_mem.data() + lay.ptr_offset) const uint8_t*[static_cast<size_t>(packet_count)];
    uint8_t** out_ptrs =
        ::new (call_mem.data() + lay.ptr2_offset) uint8_t*[static_cast<size_t>(k)];
    for (uint32_t i = 0u; i < packet_count; ++i) {
        in_ptrs[i] = packets_data + static_cast<size_t>(i) * in_stride;
    }
    for (uint32_t i = 0u; i < k; ++i) {
        out_ptrs[i] = out_data + static_cast<size_t>(i) * out_stride;
    }

    const serval::ParallelForFn pf = (pool != nullptr) ? pool->parallel_for() : serval::ParallelForFn{};
    serval::FountainDecodeStats cpp_stats{};
    const serval::Status st = plan->impl.decode_stripe(
        k,
        packet_bytes,
        in_ptrs,
        out_ptrs,
        call_ws,
        pf,
        packet_lens,
        (out_stats != nullptr) ? &cpp_stats : nullptr);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_stats != nullptr) {
        write_c_decode_stats(cpp_stats, *out_stats);
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_source_count(
    const serval_fountain_decode_plan_t* plan) {
    return (plan != nullptr) ? plan->impl.source_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_domain_size(
    const serval_fountain_decode_plan_t* plan) {
    return (plan != nullptr) ? plan->impl.domain_size() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_input_packet_count(
    const serval_fountain_decode_plan_t* plan) {
    return (plan != nullptr) ? plan->impl.input_packet_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_lost_source_count(
    const serval_fountain_decode_plan_t* plan) {
    return (plan != nullptr) ? plan->impl.lost_source_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_dense_block_count(
    const serval_fountain_decode_plan_t* plan) {
    return (plan != nullptr) ? plan->impl.dense_block_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_fountain_decode_plan_sparse_repair_count(
    const serval_fountain_decode_plan_t* plan) {
    return (plan != nullptr) ? plan->impl.sparse_repair_count() : 0u;
}

SERVAL_C_API serval_tier_t SERVAL_CALL serval_fountain_decode_plan_active_tier(
    const serval_fountain_decode_plan_t* plan) {
    return (plan != nullptr) ? to_c_tier(plan->impl.active_tier())
                             : static_cast<serval_tier_t>(SERVAL_TIER_INVALID);
}


#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
size_t serval_c_test_fountain_encoder_scratch_capacity(const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->scratch.capacity() : 0u;
}

size_t serval_c_test_fountain_encoder_last_scratch_hwm(const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->last_scratch_hwm : 0u;
}

uint32_t serval_c_test_fountain_encoder_pool_workers(const serval_fountain_encoder_t* enc) {
    const CThreadPool* p = (enc != nullptr) ? enc->active_pool() : nullptr;
    return (p != nullptr) ? c_pool_started_workers(p) : 0u;
}

uint32_t serval_c_test_fountain_decoder_pool_workers(const serval_fountain_decoder_t* dec) {
    const CThreadPool* p = (dec != nullptr) ? dec->active_pool() : nullptr;
    return (p != nullptr) ? c_pool_started_workers(p) : 0u;
}


int serval_c_test_fountain_encoder_ptrs_cleared(const serval_fountain_encoder_t* enc) {
    if (enc == nullptr) {
        return 1;
    }
    return (buf_is_all_zero(enc->src_ptrs_buf.data(),
                            enc->src_ptrs_buf.capacity() * sizeof(const uint8_t*)) &&
            buf_is_all_zero(enc->out_ptrs_buf.data(),
                            enc->out_ptrs_buf.capacity() * sizeof(uint8_t*)))
               ? 1
               : 0;
}

int serval_c_test_fountain_decoder_ptrs_cleared(const serval_fountain_decoder_t* dec) {
    if (dec == nullptr) {
        return 1;
    }
    return buf_is_all_zero(dec->out_ptrs_buf.data(),
                           dec->out_ptrs_buf.capacity() * sizeof(uint8_t*))
               ? 1
               : 0;
}


size_t serval_c_test_fountain_encoder_ws_capacity(const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->ws.capacity() : 0u;
}
#endif

}  // extern "C"
