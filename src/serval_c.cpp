// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Zero-dependency C99 / C11 FFI implementation for Serval (cheetah-rateless).
// Compiled strictly at baseline ISA with -fno-exceptions -fno-rtti.

#if !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
# if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
     defined(__SSE4A__) || defined(__POPCNT__) || defined(__ABM__) || defined(__CRC32__) ||    \
     defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__AES__) || defined(__VAES__) ||\
     defined(__SHA__) || defined(__BMI__) || defined(__BMI2__) || defined(__LZCNT__) ||        \
     defined(__TBM__) || defined(__MOVBE__) || defined(__ADX__) || defined(__RDRND__) ||       \
     defined(__RDSEED__) || defined(__CLFLUSHOPT__) || defined(__CLWB__) || defined(__CLZERO__)||\
     defined(__FSGSBASE__) || defined(__XSAVE__) || defined(__XSAVEOPT__) ||                   \
     defined(__XSAVEC__) || defined(__XSAVES__) || defined(__MOVDIRI__) ||                     \
     defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || defined(__PRFCHW__)||\
     defined(__RDPID__) || defined(__RDPRU__) || defined(__WBNOINVD__) || defined(__WAITPKG__)||\
     defined(__SERIALIZE__) || defined(__PTWRITE__) || defined(__ENQCMD__) ||                  \
     defined(__AMX_TILE__) || defined(__FMA__) || defined(__FMA4__) || defined(__XOP__) ||     \
     defined(__F16C__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVXVNNI__) ||     \
     defined(__GFNI__) || defined(__AVX512F__) || defined(__AVX512VL__) ||                     \
     defined(__AVX512BW__) || defined(__AVX512DQ__) || defined(__AVX512CD__) ||                \
     defined(__AVX512IFMA__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) ||         \
     defined(__AVX512VNNI__) || defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) ||   \
     defined(__AVX512BF16__) || defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) ||  \
     defined(__AVX512ER__) || defined(__AVX512PF__) || defined(__AVX5124VNNIW__) ||            \
     defined(__AVX5124FMAPS__) || defined(__CLDEMOTE__) || defined(__RTM__) ||                 \
     defined(__HLE__) || defined(__PREFETCHWT1__) || defined(__PREFETCHI__) ||                 \
     defined(__SGX__) || defined(__SHSTK__) || defined(__TSXLDTRK__) || defined(__UINTR__) ||  \
     defined(__HRESET__) || defined(__LWP__) || defined(__PCONFIG__) || defined(__KL__) ||     \
     defined(__WIDEKL__) || defined(__INVPCID__) || defined(__3dNOW__) || defined(__3dNOW_A__)||\
     defined(__RAOINT__) || defined(__CMPCCXADD__) || defined(__AVXVNNIINT8__) ||              \
     defined(__AVXVNNIINT16__) || defined(__AVXNECONVERT__) || defined(__AVXIFMA__) ||         \
     defined(__SHA512__) || defined(__SM3__) || defined(__SM4__) || defined(__USERMSR__) ||    \
     defined(__MOVRS__) || defined(__AVX10_1__) || defined(__AVX10_1_512__) ||                 \
     defined(__AVX10_2__) || defined(__AVX10_2_512__) || defined(__AVX10_VER__) ||             \
     defined(__AMX_AVX512__) || defined(__AMX_FP8__) || defined(__AMX_MOVRS__) ||              \
     defined(__AMX_TF32__) || defined(__AMX_TRANSPOSE__) || defined(__APX_F__) ||              \
     defined(__EGPR__) || defined(__PUSH2POP2__) || defined(__PPX__) || defined(__NDD__) ||    \
     defined(__CCMP__) || defined(__NF__) || defined(__ZU__) || defined(__CF__) ||             \
     defined(__EVEX256__) || defined(__EVEX512__) ||                                           \
     ((defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)) ||                   \
     (!defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) &&                       \
      defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16))
#  error "src/serval_c.cpp must be compiled at strict baseline x86-64 (SSE2) ISA"
# endif
#endif

#include "serval/serval_c.h"

#include "serval/dispatch.hpp"
#include "serval/fountain.hpp"
#include "serval/stream.hpp"
#include "serval/types.hpp"
#include "serval/workspace.hpp"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#if defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <process.h>
# include <windows.h>
#else
# include <pthread.h>
#endif

namespace {

// ============================================================================
// ABI Layout & Enum Parity Static Assertions
// ============================================================================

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

static_assert(sizeof(serval_stream_config_t) == sizeof(size_t) + 32u,
              "serval_stream_config_t must have zero implicit padding");
static_assert(offsetof(serval_stream_config_t, packet_bytes) == 0u);
static_assert(offsetof(serval_stream_config_t, window_size) == sizeof(size_t));
static_assert(offsetof(serval_stream_config_t, parity_field) == sizeof(size_t) + 4u);
static_assert(offsetof(serval_stream_config_t, chunk_schedule) == sizeof(size_t) + 8u);
static_assert(offsetof(serval_stream_config_t, max_chunk_size) == sizeof(size_t) + 12u);
static_assert(offsetof(serval_stream_config_t, key_seed) == sizeof(size_t) + 16u);
static_assert(offsetof(serval_stream_config_t, decoder_history_windows) == sizeof(size_t) + 20u);
static_assert(offsetof(serval_stream_config_t, decoder_max_active_repairs) == sizeof(size_t) + 24u);
static_assert(offsetof(serval_stream_config_t, num_threads) == sizeof(size_t) + 28u);

static_assert(sizeof(serval_stream_repair_header_t) == SERVAL_STREAM_REPAIR_HEADER_BYTES);
static_assert(sizeof(serval_stream_repair_header_t) == sizeof(serval::RepairHeader));
static_assert(offsetof(serval_stream_repair_header_t, win_start) == 0u);
static_assert(offsetof(serval_stream_repair_header_t, win_end_exclusive) == 8u);
static_assert(offsetof(serval_stream_repair_header_t, repair_seq) == 16u);
static_assert(offsetof(serval_stream_repair_header_t, repair_coord) == 24u);
static_assert(offsetof(serval_stream_repair_header_t, flags) == 28u);
static_assert(offsetof(serval_stream_repair_header_t, reserved) == 30u);

static_assert(sizeof(serval_stream_compact_frame_t) == 48u,
              "serval_stream_compact_frame_t must be 48 bytes with zero implicit padding");
static_assert(offsetof(serval_stream_compact_frame_t, kind) == 0u);
static_assert(offsetof(serval_stream_compact_frame_t, reserved) == 4u);
static_assert(offsetof(serval_stream_compact_frame_t, source_seq) == 8u);
static_assert(offsetof(serval_stream_compact_frame_t, repair) == 16u);

static_assert(SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES == serval::FountainPacketHeader::kMinCompactBytes);
static_assert(SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES == serval::FountainPacketHeader::kMaxCompactBytes);
static_assert(SERVAL_FOUNTAIN_HEADER_SESSION_ID4_BYTES == serval::FountainPacketHeader::kSessionId4Bytes);
static_assert(SERVAL_FOUNTAIN_HEADER_SESSION_BLK16_ID4_BYTES ==
              serval::FountainPacketHeader::kSessionBlk16Id4Bytes);
static_assert(SERVAL_FOUNTAIN_HEADER_SESSION_BLK32_ID4_BYTES ==
              serval::FountainPacketHeader::kSessionBlk32Id4Bytes);
static_assert(SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES == serval::RepairHeader::kMinCompactBytes);
static_assert(SERVAL_STREAM_HEADER_COMPACT_MAX_BYTES == serval::RepairHeader::kMaxCompactBytes);
static_assert(SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES == serval::StreamCompactFrame::kMinBytes);
static_assert(SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES == serval::StreamCompactFrame::kMaxBytes);
static_assert(SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES == serval::RepairHeader::kRelativeGf16Bytes);
static_assert(SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES == serval::RepairHeader::kRelativeGf32Bytes);
static_assert(SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN == serval::RepairHeader::kRelativeMaxSpan);
static_assert(SERVAL_STREAM_FRAME_SHORT_MIN_BYTES == serval::StreamShortFrame::kMinBytes);
static_assert(SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES == serval::StreamShortFrame::kMinRepairBytes);
static_assert(SERVAL_STREAM_FRAME_SHORT_MAX_BYTES == serval::StreamShortFrame::kMaxBytes);
static_assert(SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW == serval::StreamShortFrame::kShortRepairMaxWindow);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES == serval::StreamRelativeFrame::kMinBytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES == serval::StreamRelativeFrame::kSourceBytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES ==
              serval::StreamRelativeFrame::kTinyRepairBytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES ==
              serval::StreamRelativeFrame::kFullGf16Bytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES ==
              serval::StreamRelativeFrame::kFullGf32Bytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES == serval::StreamRelativeFrame::kMaxBytes);
static_assert(SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN == serval::StreamRelativeFrame::kMaxSpan);

static_assert(sizeof(serval_stream_decoder_stats_t) == 72u);
static_assert(offsetof(serval_stream_decoder_stats_t, source_received) == 0u);
static_assert(offsetof(serval_stream_decoder_stats_t, singular_holds) == 64u);

static_assert(static_cast<int32_t>(serval::Status::Ok) == SERVAL_STATUS_OK);
static_assert(static_cast<int32_t>(serval::Status::NeedMorePackets) == SERVAL_STATUS_NEED_MORE_PACKETS);
static_assert(static_cast<int32_t>(serval::Status::InvalidArgument) == SERVAL_STATUS_INVALID_ARGUMENT);
static_assert(static_cast<int32_t>(serval::Status::InvalidSize) == SERVAL_STATUS_INVALID_SIZE);
static_assert(static_cast<int32_t>(serval::Status::BadAlignment) == SERVAL_STATUS_BAD_ALIGNMENT);
static_assert(static_cast<int32_t>(serval::Status::WorkspaceTooSmall) == SERVAL_STATUS_WORKSPACE_TOO_SMALL);
static_assert(static_cast<int32_t>(serval::Status::OutOfMemory) == SERVAL_STATUS_OUT_OF_MEMORY);
static_assert(static_cast<int32_t>(serval::Status::CapacityExceeded) == SERVAL_STATUS_CAPACITY_EXCEEDED);
static_assert(static_cast<int32_t>(serval::Status::DuplicatePacket) == SERVAL_STATUS_DUPLICATE_PACKET);
static_assert(static_cast<int32_t>(serval::Status::Unsupported) == SERVAL_STATUS_UNSUPPORTED);
static_assert(static_cast<int32_t>(serval::Status::InternalError) == SERVAL_STATUS_INTERNAL_ERROR);

static_assert(static_cast<uint32_t>(serval::IsaLevel::Scalar) == SERVAL_ISA_SCALAR);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Neon) == SERVAL_ISA_NEON);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Ssse3) == SERVAL_ISA_SSSE3);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx128) == SERVAL_ISA_AVX128);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx2) == SERVAL_ISA_AVX2);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx2Gfni) == SERVAL_ISA_AVX2_GFNI);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx512) == SERVAL_ISA_AVX512);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx512Gfni) == SERVAL_ISA_AVX512_GFNI);

static_assert(static_cast<uint32_t>(serval::Tier::Tier8) == SERVAL_TIER_8);
static_assert(static_cast<uint32_t>(serval::Tier::Tier16) == SERVAL_TIER_16);
static_assert(static_cast<uint32_t>(serval::Tier::Tier32) == SERVAL_TIER_32);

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

static_assert(static_cast<uint32_t>(serval::StreamParityField::GF16) == SERVAL_STREAM_PARITY_GF16);
static_assert(static_cast<uint32_t>(serval::StreamParityField::GF32) == SERVAL_STREAM_PARITY_GF32);
static_assert(static_cast<uint32_t>(serval::StreamChunkSchedule::Flat256) == SERVAL_STREAM_CHUNK_FLAT256);
static_assert(static_cast<uint32_t>(serval::StreamChunkSchedule::DyadicRamp) == SERVAL_STREAM_CHUNK_DYADIC_RAMP);
static_assert(static_cast<uint32_t>(serval::StreamCompactFrame::Kind::Source) == SERVAL_STREAM_FRAME_SOURCE);
static_assert(static_cast<uint32_t>(serval::StreamCompactFrame::Kind::Repair) == SERVAL_STREAM_FRAME_REPAIR);

// ============================================================================
// Checked Arithmetic, Enum Conversion & Endian Helpers
// ============================================================================

inline serval_status_t to_c_status(serval::Status st) noexcept {
    return static_cast<serval_status_t>(static_cast<int32_t>(st));
}

inline bool to_cpp_status(serval_status_t st, serval::Status& out) noexcept {
    switch (st) {
        case SERVAL_STATUS_OK:                  out = serval::Status::Ok; return true;
        case SERVAL_STATUS_NEED_MORE_PACKETS:   out = serval::Status::NeedMorePackets; return true;
        case SERVAL_STATUS_INVALID_ARGUMENT:    out = serval::Status::InvalidArgument; return true;
        case SERVAL_STATUS_INVALID_SIZE:        out = serval::Status::InvalidSize; return true;
        case SERVAL_STATUS_BAD_ALIGNMENT:       out = serval::Status::BadAlignment; return true;
        case SERVAL_STATUS_WORKSPACE_TOO_SMALL: out = serval::Status::WorkspaceTooSmall; return true;
        case SERVAL_STATUS_OUT_OF_MEMORY:       out = serval::Status::OutOfMemory; return true;
        case SERVAL_STATUS_CAPACITY_EXCEEDED:   out = serval::Status::CapacityExceeded; return true;
        case SERVAL_STATUS_DUPLICATE_PACKET:    out = serval::Status::DuplicatePacket; return true;
        case SERVAL_STATUS_UNSUPPORTED:         out = serval::Status::Unsupported; return true;
        case SERVAL_STATUS_INTERNAL_ERROR:      out = serval::Status::InternalError; return true;
        default: return false;
    }
}

inline bool to_cpp_isa(serval_isa_t isa, serval::IsaLevel& out) noexcept {
    switch (isa) {
        case SERVAL_ISA_SCALAR:      out = serval::IsaLevel::Scalar; return true;
        case SERVAL_ISA_NEON:        out = serval::IsaLevel::Neon; return true;
        case SERVAL_ISA_SSSE3:       out = serval::IsaLevel::Ssse3; return true;
        case SERVAL_ISA_AVX128:      out = serval::IsaLevel::Avx128; return true;
        case SERVAL_ISA_AVX2:        out = serval::IsaLevel::Avx2; return true;
        case SERVAL_ISA_AVX2_GFNI:   out = serval::IsaLevel::Avx2Gfni; return true;
        case SERVAL_ISA_AVX512:      out = serval::IsaLevel::Avx512; return true;
        case SERVAL_ISA_AVX512_GFNI: out = serval::IsaLevel::Avx512Gfni; return true;
        default: return false;
    }
}

inline serval_isa_t to_c_isa(serval::IsaLevel isa) noexcept {
    return static_cast<serval_isa_t>(static_cast<uint8_t>(isa));
}

inline serval_tier_t to_c_tier(serval::Tier t) noexcept {
    return static_cast<serval_tier_t>(static_cast<uint8_t>(t));
}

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

inline bool is_valid_c_bool(int v) noexcept {
    return v == 0 || v == 1;
}

inline bool to_cpp_parity_field(serval_stream_parity_field_t f, serval::StreamParityField& out) noexcept {
    switch (f) {
        case SERVAL_STREAM_PARITY_GF16: out = serval::StreamParityField::GF16; return true;
        case SERVAL_STREAM_PARITY_GF32: out = serval::StreamParityField::GF32; return true;
        default: return false;
    }
}

inline bool to_cpp_chunk_schedule(serval_stream_chunk_schedule_t s, serval::StreamChunkSchedule& out) noexcept {
    switch (s) {
        case SERVAL_STREAM_CHUNK_FLAT256:     out = serval::StreamChunkSchedule::Flat256; return true;
        case SERVAL_STREAM_CHUNK_DYADIC_RAMP: out = serval::StreamChunkSchedule::DyadicRamp; return true;
        default: return false;
    }
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline void put_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void put_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void put_le64(uint8_t* p, uint64_t v) noexcept {
    put_le32(p + 0u, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    put_le32(p + 4u, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFu));
}

inline uint16_t get_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t get_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t get_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(get_le32(p + 0u)) |
           (static_cast<uint64_t>(get_le32(p + 4u)) << 32u);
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

inline serval::RepairHeader to_cpp_repair_header(
    const serval_stream_repair_header_t& h,
    bool read_repair_seq = true) noexcept {
    serval::RepairHeader out{};
    out.win_start = h.win_start;
    out.win_end_exclusive = h.win_end_exclusive;
    out.repair_seq = read_repair_seq ? h.repair_seq : 0u;
    out.repair_coord = h.repair_coord;
    out.flags = h.flags;
    out.reserved = h.reserved;
    return out;
}

// Decoder ingestion never consumes repair_seq (which compact/short/relative wire profiles omit).
inline serval::RepairHeader to_cpp_decoder_repair_header(
    const serval_stream_repair_header_t& h) noexcept {
    return to_cpp_repair_header(h, false);
}

inline serval_stream_repair_header_t to_c_repair_header(const serval::RepairHeader& h) noexcept {
    serval_stream_repair_header_t out{};
    out.win_start = h.win_start;
    out.win_end_exclusive = h.win_end_exclusive;
    out.repair_seq = h.repair_seq;
    out.repair_coord = h.repair_coord;
    out.flags = h.flags;
    out.reserved = h.reserved;
    return out;
}

inline bool range_wraps(const void* ptr, size_t len) noexcept {
    if (ptr == nullptr || len == 0u) {
        return false;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    return len > std::numeric_limits<uintptr_t>::max() - start;
}

inline serval_status_t check_array_extent(const void* ptr,
                                          size_t count,
                                          size_t elem_size,
                                          size_t& out_bytes) noexcept {
    if (ptr == nullptr || count == 0u) {
        out_bytes = 0u;
        return SERVAL_STATUS_OK;
    }
    if (!checked_mul_size(count, elem_size, out_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    if (out_bytes > std::numeric_limits<uintptr_t>::max() - base) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    return SERVAL_STATUS_OK;
}

inline serval_status_t check_disjoint_ranges(const void* a,
                                             size_t a_len,
                                             const void* b,
                                             size_t b_len) noexcept {
    if (range_wraps(a, a_len) || range_wraps(b, b_len)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (a == nullptr || a_len == 0u || b == nullptr || b_len == 0u) {
        return SERVAL_STATUS_OK;
    }
    const uintptr_t a_start = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b_start = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a_end = a_start + static_cast<uintptr_t>(a_len);
    const uintptr_t b_end = b_start + static_cast<uintptr_t>(b_len);
    if (a_start < b_end && b_start < a_end) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return SERVAL_STATUS_OK;
}

inline serval_status_t check_disjoint_ranges3(const void* a,
                                              size_t a_len,
                                              const void* b,
                                              size_t b_len,
                                              const void* c,
                                              size_t c_len) noexcept {
    if (range_wraps(a, a_len) || range_wraps(b, b_len) || range_wraps(c, c_len)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    serval_status_t st = check_disjoint_ranges(a, a_len, b, b_len);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    st = check_disjoint_ranges(a, a_len, c, c_len);
    if (st != SERVAL_STATUS_OK) {
        return st;
    }
    return check_disjoint_ranges(b, b_len, c, c_len);
}

inline bool stream_coord_collides_with_window(uint32_t repair_coord,
                                              uint64_t win_start,
                                              uint64_t win_end) noexcept {
    if (repair_coord >= serval::kStreamSourceDomainSize) {
        return false;
    }
    const uint64_t len = win_end - win_start;
    if (len >= serval::kStreamSourceDomainSize) {
        return true;
    }
    const uint32_t start_mod = static_cast<uint32_t>(win_start & serval::kStreamSourceCoordMask);
    const uint32_t end_mod = static_cast<uint32_t>((win_end - 1u) & serval::kStreamSourceCoordMask);
    if (start_mod <= end_mod) {
        return repair_coord >= start_mod && repair_coord <= end_mod;
    }
    return repair_coord >= start_mod || repair_coord <= end_mod;
}

inline bool is_valid_stream_repair_header_fields(uint64_t win_start,
                                                 uint64_t win_end_exclusive,
                                                 uint32_t repair_coord,
                                                 uint16_t flags,
                                                 uint16_t reserved) noexcept {
    if ((flags & ~serval::kRepairFlagParityGf32) != 0u || reserved != 0u) {
        return false;
    }
    if (win_end_exclusive < win_start) {
        return false;
    }
    const uint64_t win_len = win_end_exclusive - win_start;
    if (win_len >= serval::kStreamSourceDomainSize) {
        return false;
    }
    const bool is_gf32 = ((flags & serval::kRepairFlagParityGf32) != 0u);
    if (is_gf32) {
        if (repair_coord >= serval::kMaxDomainSize) {
            return false;
        }
    } else {
        if (repair_coord >= 65536u) {
            return false;
        }
    }
    if (win_len > 0u &&
        stream_coord_collides_with_window(repair_coord, win_start, win_end_exclusive)) {
        return false;
    }
    return true;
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

inline bool stream_config_equal(const serval::StreamConfig& a,
                                const serval::StreamConfig& b) noexcept {
    return a.window_size == b.window_size &&
           a.packet_bytes == b.packet_bytes &&
           a.parity_field == b.parity_field &&
           a.chunk_schedule == b.chunk_schedule &&
           a.max_chunk_size == b.max_chunk_size &&
           a.key_seed == b.key_seed &&
           a.decoder_history_windows == b.decoder_history_windows &&
           a.decoder_max_active_repairs == b.decoder_max_active_repairs &&
           a.verify_wire_consistency == b.verify_wire_consistency;
}

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
using TestDispatchObserverFn = void (*)(void* ctx,
                                        uint64_t dispatch_id,
                                        uint32_t worker_id,
                                        size_t begin,
                                        size_t end,
                                        size_t total_begin,
                                        size_t total_end,
                                        uint64_t os_tid,
                                        int is_exit);

// Packed whitebox pool-failure injection config:
// upper 32 bits = mode (0=off, 1=alloc OOM, 2=worker spawn OOM), lower 32 bits = fail_after.
std::atomic<uint64_t> g_test_pool_fail_cfg{0u};
std::atomic<uint64_t> g_test_pool_workers_started{0u};
std::atomic<uint64_t> g_test_pool_workers_exited{0u};
std::atomic<uint64_t> g_test_pool_workers_joined{0u};
std::atomic_flag g_test_dispatch_obs_lock = ATOMIC_FLAG_INIT;
std::atomic<TestDispatchObserverFn> g_test_dispatch_obs{nullptr};
std::atomic<void*> g_test_dispatch_obs_ctx{nullptr};
std::atomic<uint64_t> g_test_dispatch_seq{0u};

inline uint64_t current_os_tid() noexcept {
# if defined(_WIN32)
    return static_cast<uint64_t>(GetCurrentThreadId());
# else
    uint64_t tid = 0u;
    const pthread_t self = pthread_self();
    const size_t n = (sizeof(tid) < sizeof(self)) ? sizeof(tid) : sizeof(self);
    std::memcpy(&tid, &self, n);
    return tid;
# endif
}
#endif

// ============================================================================
// Non-Throwing Aligned Array (Zero std::vector, Zero operator new)
// ============================================================================

template <typename T>
class AlignedArray {
    static_assert(std::is_trivially_copyable_v<T> &&
                      std::is_trivially_destructible_v<T> &&
                      std::is_nothrow_default_constructible_v<T>,
                  "AlignedArray requires trivially copyable, trivially destructible, "
                  "nothrow default-constructible T");

public:
    AlignedArray() noexcept = default;
    ~AlignedArray() noexcept { release(); }

    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;

    AlignedArray(AlignedArray&& other) noexcept
        : raw_(std::exchange(other.raw_, nullptr)),
          data_(std::exchange(other.data_, nullptr)),
          cap_(std::exchange(other.cap_, 0u)) {}

    AlignedArray& operator=(AlignedArray&& other) noexcept {
        if (this != &other) {
            release();
            raw_ = std::exchange(other.raw_, nullptr);
            data_ = std::exchange(other.data_, nullptr);
            cap_ = std::exchange(other.cap_, 0u);
        }
        return *this;
    }

    void release() noexcept {
        if (raw_ != nullptr) {
            serval::aligned_free_bytes(raw_);
            raw_ = nullptr;
            data_ = nullptr;
            cap_ = 0u;
        }
    }

    // Transactional growth: leaves existing storage intact on overflow/OOM.
    // Explicitly distinguishes byte-count overflow (INVALID_SIZE) from allocator OOM.
    [[nodiscard]] serval_status_t ensure(size_t count) noexcept {
        if (count <= cap_) {
            return SERVAL_STATUS_OK;
        }
        size_t bytes = 0u;
        if (!checked_mul_size(count, sizeof(T), bytes)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const size_t align = (alignof(T) > serval::kWorkspaceAlignment)
                                 ? alignof(T)
                                 : serval::kWorkspaceAlignment;
        if (bytes > std::numeric_limits<size_t>::max() - (align - 1u)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        void* fresh = serval::aligned_alloc_bytes(bytes, align);
        if (fresh == nullptr) {
            return SERVAL_STATUS_OUT_OF_MEMORY;
        }
        // Start element lifetimes first, then clear all live object & padding bytes.
        T* typed = ::new (fresh) T[count]();
        std::memset(static_cast<void*>(typed), 0, bytes);
        release();
        raw_ = fresh;
        data_ = typed;
        cap_ = count;
        return SERVAL_STATUS_OK;
    }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }

private:
    void* raw_ = nullptr;
    T* data_ = nullptr;
    size_t cap_ = 0u;
};

// Non-elidable memory erase so caller pointers/addresses staged inside
// persistent reusable C-heap handle tables are never left behind via DSE
// (caller-provided call-scoped scratch buffers are not erased per serval_c.h).
inline void secure_zero_bytes(void* ptr, size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0u) {
        return;
    }
#if defined(_WIN32)
    SecureZeroMemory(ptr, bytes);
#elif defined(__GNUC__) || defined(__clang__)
    std::memset(ptr, 0, bytes);
    asm volatile("" : : "r"(ptr) : "memory");
#else
    volatile unsigned char* vp = static_cast<volatile unsigned char*>(ptr);
    for (size_t i = 0u; i < bytes; ++i) {
        vp[i] = 0u;
    }
#endif
}

template <typename T>
class ScopedZeroArray {
public:
    ScopedZeroArray(T* ptr, size_t count) noexcept : ptr_(ptr), count_(count) {}
    ~ScopedZeroArray() noexcept {
        if (ptr_ != nullptr && count_ > 0u) {
            secure_zero_bytes(ptr_, count_ * sizeof(T));
        }
    }
    void set_count(size_t count) noexcept { count_ = count; }
    ScopedZeroArray(const ScopedZeroArray&) = delete;
    ScopedZeroArray& operator=(const ScopedZeroArray&) = delete;

private:
    T* ptr_ = nullptr;
    size_t count_ = 0u;
};

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
class ScopedRecordScratchHwm {
public:
    ScopedRecordScratchHwm(const serval::Workspace& ws, size_t* out_hwm) noexcept
        : ws_(ws), out_hwm_(out_hwm) {}
    ~ScopedRecordScratchHwm() noexcept {
        if (out_hwm_ != nullptr) {
            *out_hwm_ = (ws_.high_water_mark() <= ws_.capacity())
                            ? ws_.high_water_mark()
                            : ws_.capacity();
        }
    }
    ScopedRecordScratchHwm(const ScopedRecordScratchHwm&) = delete;
    ScopedRecordScratchHwm& operator=(const ScopedRecordScratchHwm&) = delete;

private:
    const serval::Workspace& ws_;
    size_t* out_hwm_ = nullptr;
};
#endif

template <typename T>
T* alloc_handle() noexcept {
    const size_t align = (alignof(T) > serval::kCacheLineBytes)
                             ? alignof(T)
                             : serval::kCacheLineBytes;
    void* raw = serval::aligned_alloc_bytes(sizeof(T), align);
    if (raw == nullptr) {
        return nullptr;
    }
    return ::new (raw) T();
}

template <typename T>
void free_handle(T* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
    ptr->~T();
    serval::aligned_free_bytes(ptr);
}

// ============================================================================
// O(n log n) In-Place Heapsort Byte-Interval Disjointness Validator
//   Rejects all write/write and read/write overlaps; permits read/read overlap.
//   Zero recursion, zero heap allocations, zero exceptions.
// ============================================================================

struct ByteInterval {
    uintptr_t start;
    uintptr_t end;
    uint8_t is_write;
};

inline bool interval_less(const ByteInterval& a, const ByteInterval& b) noexcept {
    if (a.start != b.start) {
        return a.start < b.start;
    }
    if (a.is_write != b.is_write) {
        return a.is_write > b.is_write;  // writes before reads at identical start
    }
    return a.end < b.end;
}

inline void sift_down(ByteInterval* a, size_t root, size_t end) noexcept {
    for (;;) {
        const size_t left = (root << 1u) + 1u;
        if (left >= end) {
            break;
        }
        size_t largest = root;
        if (interval_less(a[largest], a[left])) {
            largest = left;
        }
        const size_t right = left + 1u;
        if (right < end && interval_less(a[largest], a[right])) {
            largest = right;
        }
        if (largest == root) {
            break;
        }
        const ByteInterval tmp = a[root];
        a[root] = a[largest];
        a[largest] = tmp;
        root = largest;
    }
}

inline void heapsort_intervals(ByteInterval* a, size_t n) noexcept {
    if (n <= 1u) {
        return;
    }
    if (n <= 16u) {
        for (size_t i = 1u; i < n; ++i) {
            const ByteInterval key = a[i];
            size_t j = i;
            while (j > 0u && interval_less(key, a[j - 1u])) {
                a[j] = a[j - 1u];
                --j;
            }
            a[j] = key;
        }
        return;
    }
    size_t i = n >> 1u;
    while (i > 0u) {
        --i;
        sift_down(a, i, n);
    }
    for (size_t end = n - 1u; end > 0u; --end) {
        const ByteInterval tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        sift_down(a, 0u, end);
    }
}

inline bool push_interval(ByteInterval* arr,
                          size_t& count,
                          size_t cap,
                          const void* ptr,
                          size_t len,
                          bool is_write) noexcept {
    if (ptr == nullptr || len == 0u) {
        return true;
    }
    const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
    if (len > std::numeric_limits<uintptr_t>::max() - s) {
        return false;  // address-space wraparound
    }
    if (count >= cap) {
        return false;
    }
    arr[count++] = ByteInterval{s, s + static_cast<uintptr_t>(len), is_write ? uint8_t{1u} : uint8_t{0u}};
    return true;
}

inline bool has_write_overlap(ByteInterval* arr, size_t n) noexcept {
    if (n <= 1u) {
        return false;
    }
    heapsort_intervals(arr, n);

    bool has_any = false;
    bool has_write = false;
    uintptr_t max_any_end = 0u;
    uintptr_t max_write_end = 0u;

    for (size_t i = 0u; i < n; ++i) {
        const ByteInterval& iv = arr[i];
        if (iv.is_write != 0u) {
            if (has_any && iv.start < max_any_end) {
                return true;
            }
            if (!has_write || iv.end > max_write_end) {
                max_write_end = iv.end;
                has_write = true;
            }
        } else {
            if (has_write && iv.start < max_write_end) {
                return true;
            }
        }
        if (!has_any || iv.end > max_any_end) {
            max_any_end = iv.end;
            has_any = true;
        }
    }
    return false;
}

inline serval_status_t make_interval(const void* ptr,
                                     size_t len,
                                     bool is_write,
                                     ByteInterval& out) noexcept {
    if (ptr == nullptr || len == 0u) {
        out = ByteInterval{0u, 0u, is_write ? uint8_t{1u} : uint8_t{0u}};
        return SERVAL_STATUS_OK;
    }
    const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
    if (len > std::numeric_limits<uintptr_t>::max() - s) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    out = ByteInterval{s, s + static_cast<uintptr_t>(len), is_write ? uint8_t{1u} : uint8_t{0u}};
    return SERVAL_STATUS_OK;
}

inline bool sorted_disjoint_overlaps(const ByteInterval* sorted,
                                     size_t m,
                                     uintptr_t q_start,
                                     uintptr_t q_end) noexcept {
    size_t lo = 0u;
    size_t hi = m;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (sorted[mid].end <= q_start) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo < m && sorted[lo].start < q_end);
}

// Bounded-stack, zero-heap-alloc, strictly read-only write-overlap validator.
// Verifies that NO writable interval (from fixed_ivs where is_write != 0, or from
// writes[0..n_writes)) overlaps ANY other interval (from fixed_ivs, writes, or
// reads[0..n_reads)). Permits read/read overlaps. Touches ZERO bytes of caller
// scratch and uses <= 3 KiB bounded stack regardless of n_writes/n_reads.
template <typename FetchWriteFn, typename FetchReadFn>
[[nodiscard]] inline serval_status_t check_write_disjoint_readonly(
    ByteInterval* fixed_ivs,
    size_t n_fixed,
    size_t n_writes,
    FetchWriteFn&& fetch_write,
    size_t n_reads,
    FetchReadFn&& fetch_read) noexcept {
    if (has_write_overlap(fixed_ivs, n_fixed)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t live_writes = 0u;
    bool w_asc = true;
    bool w_desc = true;
    uintptr_t w_prev_start = 0u;
    uintptr_t w_prev_end = 0u;
    uintptr_t w_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t w_max = 0u;
    for (size_t i = 0u; i < n_writes; ++i) {
        ByteInterval w{};
        const serval_status_t st = fetch_write(i, w);
        if (st != SERVAL_STATUS_OK) {
            return st;
        }
        if (w.start == w.end) {
            continue;
        }
        for (size_t f = 0u; f < n_fixed; ++f) {
            if (w.start < fixed_ivs[f].end && fixed_ivs[f].start < w.end) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
        }
        if (live_writes > 0u) {
            if (w_prev_end > w.start) {
                w_asc = false;
            }
            if (w.end > w_prev_start) {
                w_desc = false;
            }
        }
        w_prev_start = w.start;
        w_prev_end = w.end;
        if (w.start < w_min) {
            w_min = w.start;
        }
        if (w.end > w_max) {
            w_max = w.end;
        }
        ++live_writes;
    }

    size_t live_reads = 0u;
    bool r_asc = true;
    bool r_desc = true;
    uintptr_t r_prev_start = 0u;
    uintptr_t r_prev_end = 0u;
    uintptr_t r_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t r_max = 0u;
    for (size_t j = 0u; j < n_reads; ++j) {
        ByteInterval r{};
        const serval_status_t st = fetch_read(j, r);
        if (st != SERVAL_STATUS_OK) {
            return st;
        }
        if (r.start == r.end) {
            continue;
        }
        for (size_t f = 0u; f < n_fixed; ++f) {
            if (fixed_ivs[f].is_write != 0u &&
                r.start < fixed_ivs[f].end && fixed_ivs[f].start < r.end) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
        }
        if (live_reads > 0u) {
            if (r_prev_end > r.start) {
                r_asc = false;
            }
            if (r.end > r_prev_start) {
                r_desc = false;
            }
        }
        r_prev_start = r.start;
        r_prev_end = r.end;
        if (r.start < r_min) {
            r_min = r.start;
        }
        if (r.end > r_max) {
            r_max = r.end;
        }
        ++live_reads;
    }

    if (live_writes == 0u) {
        return SERVAL_STATUS_OK;
    }

    const bool w_monotone = (live_writes <= 1u) || w_asc || w_desc;
    const bool r_needed = (live_reads > 0u) && (w_min < r_max && r_min < w_max);

    if (w_monotone && !r_needed) {
        return SERVAL_STATUS_OK;
    }

    if (w_monotone && ((live_reads <= 1u) || r_asc || r_desc)) {
        const bool w_rev = !w_asc && w_desc;
        const bool r_rev = !r_asc && r_desc;
        size_t wi_pos = 0u;
        size_t ri_pos = 0u;
        ByteInterval w{};
        ByteInterval r{};
        auto next_w = [&]() noexcept -> bool {
            while (wi_pos < n_writes) {
                const size_t idx = w_rev ? (n_writes - 1u - wi_pos) : wi_pos;
                ++wi_pos;
                (void)fetch_write(idx, w);
                if (w.start < w.end) {
                    return true;
                }
            }
            return false;
        };
        auto next_r = [&]() noexcept -> bool {
            while (ri_pos < n_reads) {
                const size_t idx = r_rev ? (n_reads - 1u - ri_pos) : ri_pos;
                ++ri_pos;
                (void)fetch_read(idx, r);
                if (r.start < r.end) {
                    return true;
                }
            }
            return false;
        };
        bool have_w = next_w();
        bool have_r = next_r();
        while (have_w && have_r) {
            if (w.start < r.end && r.start < w.end) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
            if (w.end <= r.start) {
                have_w = next_w();
            } else {
                have_r = next_r();
            }
        }
        return SERVAL_STATUS_OK;
    }

    {
        constexpr size_t kChunk = 80u;
        ByteInterval chunk[kChunk];

        size_t cursor = 0u;
        while (cursor < n_writes) {
            size_t m = 0u;
            while (cursor < n_writes && m < kChunk) {
                ByteInterval w{};
                (void)fetch_write(cursor++, w);
                if (w.start < w.end) {
                    chunk[m++] = w;
                }
            }
            if (m == 0u) {
                break;
            }
            heapsort_intervals(chunk, m);
            for (size_t t = 1u; t < m; ++t) {
                if (chunk[t].start < chunk[t - 1u].end) {
                    return SERVAL_STATUS_INVALID_ARGUMENT;
                }
            }
            const uintptr_t b_min = chunk[0].start;
            const uintptr_t b_max = chunk[m - 1u].end;

            if (!w_monotone) {
                for (size_t k_idx = cursor; k_idx < n_writes; ++k_idx) {
                    ByteInterval w2{};
                    (void)fetch_write(k_idx, w2);
                    if (w2.start < w2.end && w2.end > b_min && w2.start < b_max &&
                        sorted_disjoint_overlaps(chunk, m, w2.start, w2.end)) {
                        return SERVAL_STATUS_INVALID_ARGUMENT;
                    }
                }
            }
            if (r_needed && r_max > b_min && r_min < b_max) {
                for (size_t j = 0u; j < n_reads; ++j) {
                    ByteInterval r{};
                    (void)fetch_read(j, r);
                    if (r.start < r.end && r.end > b_min && r.start < b_max &&
                        sorted_disjoint_overlaps(chunk, m, r.start, r.end)) {
                        return SERVAL_STATUS_INVALID_ARGUMENT;
                    }
                }
            }
        }
    }
    return SERVAL_STATUS_OK;
}

inline serval_status_t empty_interval_fetcher(size_t, ByteInterval& out) noexcept {
    out = ByteInterval{0u, 0u, 0u};
    return SERVAL_STATUS_OK;
}

// ============================================================================
// 100% Zero-Exception Per-Handle Thread Pool (POSIX pthread / Win32)
//   - Zero std::vector, zero std::thread, zero std::atomic::wait.
//   - Checked OS primitive initialization & partial-startup rollback.
//   - POSIX cancellation deferred across publish, barrier wait, and teardown.
//   - Paired 32-bit wake/completion epochs with synchronous completion barrier.
//   - Strict synchronous join before dispatch_range() returns.
//   - Zero thread_local state -> safe to transfer handle ownership across threads.
// ============================================================================

#if !defined(_WIN32)
class ScopedDisableCancel {
public:
    ScopedDisableCancel() noexcept {
        if (pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_state_) == 0) {
            active_ = true;
        }
    }
    ~ScopedDisableCancel() noexcept {
        if (active_) {
            int ignored = 0;
            (void)pthread_setcancelstate(old_state_, &ignored);
        }
    }
    ScopedDisableCancel(const ScopedDisableCancel&) = delete;
    ScopedDisableCancel& operator=(const ScopedDisableCancel&) = delete;

private:
    int old_state_ = PTHREAD_CANCEL_ENABLE;
    bool active_ = false;
};

inline serval_status_t map_posix_resource_error(int rc) noexcept {
    return (rc == ENOMEM || rc == EAGAIN) ? SERVAL_STATUS_OUT_OF_MEMORY
                                          : SERVAL_STATUS_INTERNAL_ERROR;
}
#endif

inline void c_pool_cpu_pause() noexcept {
#if defined(_WIN32)
    YieldProcessor();
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

class CThreadPool {
public:
    // Matches serval::ThreadPool::kSpinIterations (256u): #987 sweep over {32,128,256,1024}
    // wins 7/7 8T C-ABI benchmarks with zero regressions while parking idle helpers in ~4 us.
    static constexpr uint32_t kSpinIterations = 256u;

    static_assert(std::atomic<uint32_t>::is_always_lock_free,
                  "CThreadPool requires lock-free std::atomic<uint32_t>");
    static_assert(std::atomic<bool>::is_always_lock_free,
                  "CThreadPool requires lock-free std::atomic<bool>");
    static CThreadPool* create(uint32_t num_threads, serval_status_t& out_status) noexcept {
        if (num_threads <= 1u) {
            out_status = SERVAL_STATUS_OK;
            return nullptr;
        }
        if (num_threads > SERVAL_MAX_THREADS) {
            out_status = SERVAL_STATUS_INVALID_ARGUMENT;
            return nullptr;
        }

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const uint64_t fail_cfg = g_test_pool_fail_cfg.load(std::memory_order_acquire);
        const uint32_t fail_mode = static_cast<uint32_t>(fail_cfg >> 32u);
        const uint32_t fail_after = static_cast<uint32_t>(fail_cfg & UINT64_C(0xFFFFFFFF));
        if (fail_mode == 1u) {
            out_status = SERVAL_STATUS_OUT_OF_MEMORY;
            return nullptr;
        }
#endif

        void* raw = serval::aligned_alloc_bytes(sizeof(CThreadPool), serval::kCacheLineBytes);
        if (raw == nullptr) {
            out_status = SERVAL_STATUS_OUT_OF_MEMORY;
            return nullptr;
        }
        CThreadPool* pool = ::new (raw) CThreadPool();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const serval_status_t init_st = pool->init(num_threads, fail_mode, fail_after);
#else
        const serval_status_t init_st = pool->init(num_threads);
#endif
        if (init_st != SERVAL_STATUS_OK) {
            pool->~CThreadPool();
            serval::aligned_free_bytes(pool);
            out_status = init_st;
            return nullptr;
        }
        out_status = SERVAL_STATUS_OK;
        return pool;
    }

    static void destroy(CThreadPool* pool) noexcept {
        if (pool == nullptr) {
            return;
        }
        pool->~CThreadPool();
        serval::aligned_free_bytes(pool);
    }

    [[nodiscard]] uint32_t num_threads() const noexcept { return num_threads_; }
    [[nodiscard]] uint32_t started_workers() const noexcept { return started_workers_; }

    [[nodiscard]] serval::ParallelForFn parallel_for_fn() noexcept {
        return serval::ParallelForFn{&CThreadPool::dispatch_trampoline, this, num_threads_};
    }

private:
    struct alignas(serval::kCacheLineBytes) Slot {
        std::atomic<uint32_t> wake_epoch{0u};
        std::atomic<uint32_t> done_epoch{0u};
        std::atomic<uint32_t> sleeping{0u};
        std::atomic<uint32_t> caller_waiting{0u};
        size_t begin = 0u;
        size_t end = 0u;
        uint32_t target_epoch = 0u;
    };

    struct WorkerArg {
        CThreadPool* pool = nullptr;
        uint32_t slot_idx = 0u;
    };

    CThreadPool() noexcept = default;
    ~CThreadPool() noexcept { shutdown(); }

    CThreadPool(const CThreadPool&) = delete;
    CThreadPool& operator=(const CThreadPool&) = delete;

#if defined(_WIN32)
    static unsigned __stdcall worker_entry(void* raw) noexcept {
        auto* arg = static_cast<WorkerArg*>(raw);
        arg->pool->worker_main(arg->slot_idx);
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        g_test_pool_workers_exited.fetch_add(1u, std::memory_order_release);
# endif
        return 0u;
    }

    void lock() noexcept { EnterCriticalSection(&cs_); }
    void unlock() noexcept { LeaveCriticalSection(&cs_); }
    void wait_work() noexcept { SleepConditionVariableCS(&cv_work_, &cs_, INFINITE); }
    void wait_done() noexcept { SleepConditionVariableCS(&cv_done_, &cs_, INFINITE); }
    void broadcast_work() noexcept { WakeAllConditionVariable(&cv_work_); }
    void signal_done() noexcept { WakeConditionVariable(&cv_done_); }
#else
    static void* worker_entry(void* raw) noexcept {
        ScopedDisableCancel no_cancel;
        auto* arg = static_cast<WorkerArg*>(raw);
        arg->pool->worker_main(arg->slot_idx);
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        g_test_pool_workers_exited.fetch_add(1u, std::memory_order_release);
# endif
        return nullptr;
    }

    void lock() noexcept { (void)pthread_mutex_lock(&mu_); }
    void unlock() noexcept { (void)pthread_mutex_unlock(&mu_); }
    void wait_work() noexcept { (void)pthread_cond_wait(&cv_work_, &mu_); }
    void wait_done() noexcept { (void)pthread_cond_wait(&cv_done_, &mu_); }
    void broadcast_work() noexcept { (void)pthread_cond_broadcast(&cv_work_); }
    void signal_done() noexcept { (void)pthread_cond_signal(&cv_done_); }
#endif

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    serval_status_t init(uint32_t num_threads,
                         uint32_t fail_mode,
                         uint32_t fail_after) noexcept {
#else
    serval_status_t init(uint32_t num_threads) noexcept {
#endif
        num_threads_ = num_threads;
        const uint32_t num_helpers = num_threads - 1u;

        slots_raw_ = serval::aligned_alloc_bytes(static_cast<size_t>(num_helpers) * sizeof(Slot),
                                                 alignof(Slot));
        args_raw_ = serval::aligned_alloc_bytes(static_cast<size_t>(num_helpers) * sizeof(WorkerArg),
                                                serval::kCacheLineBytes);
#if defined(_WIN32)
        using ThreadHandle = HANDLE;
#else
        using ThreadHandle = pthread_t;
#endif
        static_assert(std::is_trivially_destructible_v<Slot> &&
                      std::is_nothrow_default_constructible_v<Slot>);
        static_assert(std::is_trivially_destructible_v<WorkerArg> &&
                      std::is_nothrow_default_constructible_v<WorkerArg>);
        static_assert(std::is_trivially_destructible_v<ThreadHandle> &&
                      std::is_nothrow_default_constructible_v<ThreadHandle>);
        threads_raw_ = serval::aligned_alloc_bytes(
            static_cast<size_t>(num_helpers) * sizeof(ThreadHandle), serval::kCacheLineBytes);
        if (slots_raw_ == nullptr || args_raw_ == nullptr || threads_raw_ == nullptr) {
            return SERVAL_STATUS_OUT_OF_MEMORY;
        }
        slots_ = ::new (slots_raw_) Slot[num_helpers];
        args_ = ::new (args_raw_) WorkerArg[num_helpers];
        threads_ = ::new (threads_raw_) ThreadHandle[num_helpers];
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            args_[w].pool = this;
            args_[w].slot_idx = w;
        }

#if defined(_WIN32)
        InitializeCriticalSection(&cs_);
        InitializeConditionVariable(&cv_work_);
        InitializeConditionVariable(&cv_done_);
        sync_inited_ = true;

        for (uint32_t w = 0u; w < num_helpers; ++w) {
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            if (fail_mode == 2u && w == fail_after) {
                return SERVAL_STATUS_OUT_OF_MEMORY;
            }
# endif
            const uintptr_t h = _beginthreadex(nullptr, 0u, &CThreadPool::worker_entry,
                                               args_ + w, 0u, nullptr);
            if (h == 0u) {
                const int err = errno;
                return (err == ENOMEM || err == EAGAIN) ? SERVAL_STATUS_OUT_OF_MEMORY
                                                        : SERVAL_STATUS_INTERNAL_ERROR;
            }
            threads_[w] = reinterpret_cast<HANDLE>(h);
            started_workers_ = w + 1u;
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            g_test_pool_workers_started.fetch_add(1u, std::memory_order_release);
# endif
        }
#else
        if (const int rc = pthread_mutex_init(&mu_, nullptr); rc != 0) {
            return map_posix_resource_error(rc);
        }
        mu_inited_ = true;
        if (const int rc = pthread_cond_init(&cv_work_, nullptr); rc != 0) {
            return map_posix_resource_error(rc);
        }
        cv_work_inited_ = true;
        if (const int rc = pthread_cond_init(&cv_done_, nullptr); rc != 0) {
            return map_posix_resource_error(rc);
        }
        cv_done_inited_ = true;

        for (uint32_t w = 0u; w < num_helpers; ++w) {
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            if (fail_mode == 2u && w == fail_after) {
                return SERVAL_STATUS_OUT_OF_MEMORY;
            }
# endif
            const int rc = pthread_create(&threads_[w], nullptr, &CThreadPool::worker_entry,
                                          args_ + w);
            if (rc != 0) {
                return map_posix_resource_error(rc);
            }
            started_workers_ = w + 1u;
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            g_test_pool_workers_started.fetch_add(1u, std::memory_order_release);
# endif
        }
#endif
        return SERVAL_STATUS_OK;
    }

    void shutdown() noexcept {
#if defined(_WIN32)
        if (sync_inited_) {
            if (started_workers_ > 0u) {
                lock();
                stop_.store(true, std::memory_order_release);
                broadcast_work();
                unlock();
                for (uint32_t w = 0u; w < started_workers_; ++w) {
                    const DWORD wr = WaitForSingleObject(threads_[w], INFINITE);
                    const BOOL cr = CloseHandle(threads_[w]);
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
                    if (wr == WAIT_OBJECT_0 && cr != 0) {
                        g_test_pool_workers_joined.fetch_add(1u, std::memory_order_release);
                    }
# else
                    (void)wr;
                    (void)cr;
# endif
                }
                started_workers_ = 0u;
            }
            DeleteCriticalSection(&cs_);
            sync_inited_ = false;
        }
#else
        ScopedDisableCancel no_cancel;
        if (started_workers_ > 0u && mu_inited_ && cv_work_inited_) {
            lock();
            stop_.store(true, std::memory_order_release);
            broadcast_work();
            unlock();
            for (uint32_t w = 0u; w < started_workers_; ++w) {
                const int jrc = pthread_join(threads_[w], nullptr);
# if defined(SERVAL_C_ENABLE_TEST_HOOKS)
                if (jrc == 0) {
                    g_test_pool_workers_joined.fetch_add(1u, std::memory_order_release);
                }
# else
                (void)jrc;
# endif
            }
            started_workers_ = 0u;
        }
        if (cv_done_inited_) {
            (void)pthread_cond_destroy(&cv_done_);
            cv_done_inited_ = false;
        }
        if (cv_work_inited_) {
            (void)pthread_cond_destroy(&cv_work_);
            cv_work_inited_ = false;
        }
        if (mu_inited_) {
            (void)pthread_mutex_destroy(&mu_);
            mu_inited_ = false;
        }
#endif
        if (threads_raw_ != nullptr) {
            serval::aligned_free_bytes(threads_raw_);
            threads_raw_ = nullptr;
            threads_ = nullptr;
        }
        if (args_raw_ != nullptr) {
            serval::aligned_free_bytes(args_raw_);
            args_raw_ = nullptr;
            args_ = nullptr;
        }
        if (slots_raw_ != nullptr) {
            serval::aligned_free_bytes(slots_raw_);
            slots_raw_ = nullptr;
            slots_ = nullptr;
        }
    }

    static void dispatch_trampoline(void* user_ctx,
                                    size_t begin,
                                    size_t end,
                                    serval::ParallelRangeFn task,
                                    void* task_ctx) noexcept {
        static_cast<CThreadPool*>(user_ctx)->dispatch_range(begin, end, task, task_ctx);
    }

    void dispatch_range(size_t begin,
                        size_t end,
                        serval::ParallelRangeFn task,
                        void* task_ctx) noexcept {
        if (begin >= end || task == nullptr) {
            return;
        }
        const size_t total = end - begin;
        const uint32_t max_workers = started_workers_ + 1u;
        const uint32_t active = (total < static_cast<size_t>(max_workers))
                                    ? static_cast<uint32_t>(total)
                                    : max_workers;
        if (active <= 1u) {
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            const TestDispatchObserverFn obs =
                g_test_dispatch_obs.load(std::memory_order_acquire);
            void* const obs_ctx = g_test_dispatch_obs_ctx.load(std::memory_order_acquire);
            const uint64_t did =
                (obs != nullptr) ? (g_test_dispatch_seq.fetch_add(1u, std::memory_order_relaxed) + 1u) : 0u;
            const uint64_t tid = (obs != nullptr) ? current_os_tid() : 0u;
            if (obs != nullptr) {
                obs(obs_ctx, did, 0u, begin, end, begin, end, tid, 0);
            }
#endif
            task(task_ctx, 0u, begin, end);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            if (obs != nullptr) {
                obs(obs_ctx, did, 0u, begin, end, begin, end, tid, 1);
            }
#endif
            return;
        }

#if !defined(_WIN32)
        // Guard the entire parallel dispatch (acquire, caller slice, helper joins, release)
        // against deferred POSIX cancellation so helpers never dangle on caller stack ctx
        // and dispatch_active_ is never left stuck true.
        ScopedDisableCancel no_cancel;
#endif
        bool expected = false;
        if (stop_.load(std::memory_order_acquire) ||
            !dispatch_active_.compare_exchange_strong(
                expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            const TestDispatchObserverFn obs =
                g_test_dispatch_obs.load(std::memory_order_acquire);
            void* const obs_ctx = g_test_dispatch_obs_ctx.load(std::memory_order_acquire);
            const uint64_t did =
                (obs != nullptr) ? (g_test_dispatch_seq.fetch_add(1u, std::memory_order_relaxed) + 1u) : 0u;
            const uint64_t tid = (obs != nullptr) ? current_os_tid() : 0u;
            if (obs != nullptr) {
                obs(obs_ctx, did, 0u, begin, end, begin, end, tid, 0);
            }
#endif
            task(task_ctx, 0u, begin, end);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            if (obs != nullptr) {
                obs(obs_ctx, did, 0u, begin, end, begin, end, tid, 1);
            }
#endif
            return;
        }

        current_task_ = task;
        current_ctx_ = task_ctx;
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const uint64_t did = g_test_dispatch_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
        current_dispatch_id_ = did;
        current_total_begin_ = begin;
        current_total_end_ = end;
#endif

        const size_t base = total / active;
        const size_t rem = total % active;
        const size_t caller_end = begin + base + (rem > 0u ? 1u : 0u);
        size_t cursor = caller_end;

        const uint32_t num_helpers = active - 1u;
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            const uint32_t worker_id = w + 1u;
            const size_t len = base + (worker_id < rem ? 1u : 0u);
            Slot& slot = slots_[w];
            slot.begin = cursor;
            slot.end = cursor + len;
            cursor += len;

            const uint32_t next_ep = slot.target_epoch + 1u;
            slot.target_epoch = next_ep;
            slot.wake_epoch.store(next_ep, std::memory_order_release);
        }
        // Single C++20 [atomics.order] p5 Dekker fence pairing with worker cold-sleep fence.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        bool any_sleeping = false;
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            if (slots_[w].sleeping.load(std::memory_order_relaxed) != 0u) {
                any_sleeping = true;
                break;
            }
        }
        if (any_sleeping) {
            lock();
            broadcast_work();
            unlock();
        }

        // Execute worker 0 slice on the calling thread.
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const TestDispatchObserverFn obs =
            g_test_dispatch_obs.load(std::memory_order_acquire);
        void* const obs_ctx = g_test_dispatch_obs_ctx.load(std::memory_order_acquire);
        const uint64_t tid = (obs != nullptr) ? current_os_tid() : 0u;
        if (obs != nullptr) {
            obs(obs_ctx, did, 0u, begin, caller_end, begin, end, tid, 0);
        }
#endif
        task(task_ctx, 0u, begin, caller_end);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        if (obs != nullptr) {
            obs(obs_ctx, did, 0u, begin, caller_end, begin, end, tid, 1);
        }
#endif

        // Synchronously wait for all dispatched helpers: lock-free spin, cold mutex/condvar park.
        for (uint32_t w = 0u; w < num_helpers; ++w) {
            Slot& slot = slots_[w];
            const uint32_t target = slot.target_epoch;
            uint32_t spins = 0u;
            while (slot.done_epoch.load(std::memory_order_acquire) != target) {
                if (spins < kSpinIterations) {
                    c_pool_cpu_pause();
                    ++spins;
                } else {
                    lock();
                    slot.caller_waiting.store(1u, std::memory_order_relaxed);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    while (slot.done_epoch.load(std::memory_order_acquire) != target) {
                        wait_done();
                    }
                    slot.caller_waiting.store(0u, std::memory_order_relaxed);
                    unlock();
                    break;
                }
            }
        }
        current_task_ = nullptr;
        current_ctx_ = nullptr;
        dispatch_active_.store(false, std::memory_order_release);
    }

    void worker_main(uint32_t slot_idx) noexcept {
        const uint32_t worker_id = slot_idx + 1u;
        Slot& slot = slots_[slot_idx];
        uint32_t seen_epoch = 0u;

        for (;;) {
            uint32_t cur = slot.wake_epoch.load(std::memory_order_acquire);
            if (cur == seen_epoch) {
                uint32_t spins = 0u;
                while ((cur = slot.wake_epoch.load(std::memory_order_acquire)) == seen_epoch) {
                    if (stop_.load(std::memory_order_acquire)) {
                        return;
                    }
                    if (spins < kSpinIterations) {
                        c_pool_cpu_pause();
                        ++spins;
                    } else {
                        lock();
                        slot.sleeping.store(1u, std::memory_order_relaxed);
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        for (;;) {
                            cur = slot.wake_epoch.load(std::memory_order_acquire);
                            if (cur != seen_epoch || stop_.load(std::memory_order_acquire)) {
                                break;
                            }
                            wait_work();
                        }
                        slot.sleeping.store(0u, std::memory_order_relaxed);
                        unlock();
                        break;
                    }
                }
            }

            if (stop_.load(std::memory_order_acquire)) {
                return;
            }

            seen_epoch = cur;
            const serval::ParallelRangeFn fn = current_task_;
            void* const ctx = current_ctx_;
            const size_t b = slot.begin;
            const size_t e = slot.end;
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
            const uint64_t did = current_dispatch_id_;
            const size_t tb = current_total_begin_;
            const size_t te = current_total_end_;
#endif

            if (fn != nullptr && b < e) {
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
                const TestDispatchObserverFn obs =
                    g_test_dispatch_obs.load(std::memory_order_acquire);
                void* const obs_ctx = g_test_dispatch_obs_ctx.load(std::memory_order_acquire);
                const uint64_t tid = (obs != nullptr) ? current_os_tid() : 0u;
                if (obs != nullptr) {
                    obs(obs_ctx, did, worker_id, b, e, tb, te, tid, 0);
                }
#endif
                fn(ctx, worker_id, b, e);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
                if (obs != nullptr) {
                    obs(obs_ctx, did, worker_id, b, e, tb, te, tid, 1);
                }
#endif
            }

            slot.done_epoch.store(seen_epoch, std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (slot.caller_waiting.load(std::memory_order_relaxed) != 0u) {
                lock();
                signal_done();
                unlock();
            }
        }
    }

    uint32_t num_threads_ = 1u;
    uint32_t started_workers_ = 0u;
    void* slots_raw_ = nullptr;
    void* args_raw_ = nullptr;
    void* threads_raw_ = nullptr;
    Slot* slots_ = nullptr;
    WorkerArg* args_ = nullptr;
#if defined(_WIN32)
    HANDLE* threads_ = nullptr;
    CRITICAL_SECTION cs_{};
    CONDITION_VARIABLE cv_work_{};
    CONDITION_VARIABLE cv_done_{};
    bool sync_inited_ = false;
#else
    pthread_t* threads_ = nullptr;
    pthread_mutex_t mu_{};
    pthread_cond_t cv_work_{};
    pthread_cond_t cv_done_{};
    bool mu_inited_ = false;
    bool cv_work_inited_ = false;
    bool cv_done_inited_ = false;
#endif
    serval::ParallelRangeFn current_task_ = nullptr;
    void* current_ctx_ = nullptr;
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    uint64_t current_dispatch_id_ = 0u;
    size_t current_total_begin_ = 0u;
    size_t current_total_end_ = 0u;
#endif
    alignas(serval::kCacheLineBytes) std::atomic<bool> dispatch_active_{false};
    alignas(serval::kCacheLineBytes) std::atomic<bool> stop_{false};
};

// ============================================================================
// Mode 1 & Mode 2 Config Validation / Conversion Helpers
// ============================================================================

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

inline serval_stream_config_t default_c_stream_config() noexcept {
    const serval::StreamConfig def{};
    serval_stream_config_t out{};
    out.packet_bytes = def.packet_bytes;
    out.window_size = def.window_size;
    out.parity_field = static_cast<serval_stream_parity_field_t>(static_cast<uint8_t>(def.parity_field));
    out.chunk_schedule = static_cast<serval_stream_chunk_schedule_t>(static_cast<uint8_t>(def.chunk_schedule));
    out.max_chunk_size = def.max_chunk_size;
    out.key_seed = def.key_seed;
    out.decoder_history_windows = def.decoder_history_windows;
    out.decoder_max_active_repairs = def.decoder_max_active_repairs;
    out.num_threads = 1u;
    return out;
}

inline serval_status_t parse_stream_config(const serval_stream_config_t& c_cfg,
                                           serval::StreamConfig& out_cpp,
                                           uint32_t& out_eff_threads) noexcept {
    if (c_cfg.num_threads > SERVAL_MAX_THREADS) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    serval::StreamParityField pf{};
    if (!to_cpp_parity_field(c_cfg.parity_field, pf)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    serval::StreamChunkSchedule cs{};
    if (!to_cpp_chunk_schedule(c_cfg.chunk_schedule, cs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    serval::StreamConfig cfg{};
    cfg.window_size = c_cfg.window_size;
    cfg.packet_bytes = c_cfg.packet_bytes;
    cfg.parity_field = pf;
    cfg.chunk_schedule = cs;
    cfg.max_chunk_size = c_cfg.max_chunk_size;
    cfg.key_seed = c_cfg.key_seed;
    cfg.decoder_history_windows = c_cfg.decoder_history_windows;
    cfg.decoder_max_active_repairs = c_cfg.decoder_max_active_repairs;
    if (!serval::validate_stream_config(cfg)) {
        return (cfg.packet_bytes == 0u) ? SERVAL_STATUS_INVALID_SIZE : SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (serval::stream_repair_wire_bytes(cfg.packet_bytes, cfg.parity_field) == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    out_cpp = cfg;
    out_eff_threads = (c_cfg.num_threads <= 1u) ? 1u : c_cfg.num_threads;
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

// ============================================================================
// Opaque Handle Definitions
// ============================================================================

struct serval_thread_pool {
    static_assert(std::atomic<size_t>::is_always_lock_free,
                  "serval_thread_pool refcount requires lock-free std::atomic<size_t>");

    std::atomic<size_t> refcount{1u};
    CThreadPool* pool = nullptr;
    uint32_t eff_threads = 1u;

    ~serval_thread_pool() noexcept {
        CThreadPool::destroy(pool);
        pool = nullptr;
    }

    // Relaxed CAS loop rejecting cur == SIZE_MAX before incrementing (zero hot-path cost).
    [[nodiscard]] bool try_retain() noexcept {
        size_t cur = refcount.load(std::memory_order_relaxed);
        for (;;) {
            if (cur == 0u || cur == std::numeric_limits<size_t>::max()) {
                return false;
            }
            if (refcount.compare_exchange_weak(
                    cur, cur + 1u, std::memory_order_relaxed, std::memory_order_relaxed)) {
                return true;
            }
        }
    }

    static void release(serval_thread_pool* p) noexcept {
        if (p == nullptr) {
            return;
        }
        if (p->refcount.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            free_handle(p);
        }
    }

    [[nodiscard]] serval::ParallelForFn parallel_for() noexcept {
        return (pool != nullptr) ? pool->parallel_for_fn() : serval::ParallelForFn{};
    }
};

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
        CThreadPool::destroy(owned_pool);
        owned_pool = nullptr;
        serval_thread_pool::release(shared_pool);
        shared_pool = nullptr;
    }

    serval::ParallelForFn parallel_for() noexcept {
        if (shared_pool != nullptr) {
            return shared_pool->parallel_for();
        }
        return (owned_pool != nullptr) ? owned_pool->parallel_for_fn() : serval::ParallelForFn{};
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
        CThreadPool::destroy(owned_pool);
        owned_pool = nullptr;
        serval_thread_pool::release(shared_pool);
        shared_pool = nullptr;
    }

    serval::ParallelForFn parallel_for() noexcept {
        if (shared_pool != nullptr) {
            return shared_pool->parallel_for();
        }
        return (owned_pool != nullptr) ? owned_pool->parallel_for_fn() : serval::ParallelForFn{};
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

struct serval_stream_encoder {
    serval::Workspace ws;
    serval::Workspace scratch;
    serval::StreamEncoder impl;
    CThreadPool* owned_pool = nullptr;
    serval_thread_pool* shared_pool = nullptr;
    serval_stream_config_t c_cfg = default_c_stream_config();
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    size_t repair_wire = 0u;
    AlignedArray<uint8_t*> out_ptrs_buf;
    AlignedArray<serval::RepairHeader> hdrs_buf;

    ~serval_stream_encoder() noexcept {
        impl = serval::StreamEncoder{};
        CThreadPool::destroy(owned_pool);
        owned_pool = nullptr;
        serval_thread_pool::release(shared_pool);
        shared_pool = nullptr;
    }

    serval::ParallelForFn parallel_for() noexcept {
        if (shared_pool != nullptr) {
            return shared_pool->parallel_for();
        }
        return (owned_pool != nullptr) ? owned_pool->parallel_for_fn() : serval::ParallelForFn{};
    }

    const CThreadPool* active_pool() const noexcept {
        return (shared_pool != nullptr) ? shared_pool->pool : owned_pool;
    }
};

struct serval_stream_decoder {
    serval::Workspace ws;
    serval::Workspace scratch;
    serval::StreamDecoder impl;
    CThreadPool* owned_pool = nullptr;
    serval_thread_pool* shared_pool = nullptr;
    serval_stream_config_t c_cfg = default_c_stream_config();
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    size_t repair_wire = 0u;
    serval_stream_recover_fn user_cb = nullptr;
    void* user_ctx = nullptr;
    bool in_callback = false;
    bool verify_wire_consistency = false;
    AlignedArray<serval::RepairHeader> hdrs_buf;
    AlignedArray<const uint8_t*> ptrs_buf;
    AlignedArray<size_t> lens_buf;

    ~serval_stream_decoder() noexcept {
        impl = serval::StreamDecoder{};
        CThreadPool::destroy(owned_pool);
        owned_pool = nullptr;
        serval_thread_pool::release(shared_pool);
        shared_pool = nullptr;
    }

    serval::ParallelForFn parallel_for() noexcept {
        if (shared_pool != nullptr) {
            return shared_pool->parallel_for();
        }
        return (owned_pool != nullptr) ? owned_pool->parallel_for_fn() : serval::ParallelForFn{};
    }

    const CThreadPool* active_pool() const noexcept {
        return (shared_pool != nullptr) ? shared_pool->pool : owned_pool;
    }

    inline serval::StreamRecoverCallback make_cpp_callback() noexcept;
};

namespace {

void stream_recover_trampoline(void* raw_ctx,
                               uint64_t seq,
                               const uint8_t* data,
                               size_t packet_bytes) noexcept {
    auto* self = static_cast<serval_stream_decoder*>(raw_ctx);
    serval_stream_recover_fn cb = self->user_cb;
    void* uctx = self->user_ctx;
    if (cb == nullptr) {
        return;
    }
    self->in_callback = true;
    cb(uctx, seq, data, packet_bytes);
    self->in_callback = false;
}

}  // namespace

inline serval::StreamRecoverCallback serval_stream_decoder::make_cpp_callback() noexcept {
    if (user_cb == nullptr) {
        return serval::StreamRecoverCallback{};
    }
    return serval::StreamRecoverCallback{&stream_recover_trampoline, this};
}

// ============================================================================
// Version, Status, Tier & ISA Introspection
// ============================================================================

extern "C" {

SERVAL_C_API uint32_t SERVAL_CALL serval_abi_version(void) {
    return SERVAL_C_ABI_VERSION;
}

SERVAL_C_API const char* SERVAL_CALL serval_version_string(void) {
    return "0.1.0";
}

SERVAL_C_API const char* SERVAL_CALL serval_status_string(serval_status_t status) {
    switch (status) {
        case SERVAL_STATUS_DEPENDENT_REPAIR:      return "DependentRepair";
        case SERVAL_STATUS_NEED_DRAIN:            return "NeedDrain";
        case SERVAL_STATUS_INCONSISTENT_EQUATION: return "InconsistentEquation";
        case SERVAL_STATUS_EXPIRED_UNRECOVERABLE: return "ExpiredUnrecoverable";
        case SERVAL_STATUS_AUTH_REQUIRED:         return "AuthRequired";
        default: break;
    }
    serval::Status st{};
    if (!to_cpp_status(status, st)) {
        return "UnknownStatus";
    }
    return serval::status_string(st);
}

SERVAL_C_API const char* SERVAL_CALL serval_tier_name(serval_tier_t tier) {
    switch (tier) {
        case SERVAL_TIER_INVALID: return "Invalid";
        case SERVAL_TIER_8:       return serval::tier_name(serval::Tier::Tier8);
        case SERVAL_TIER_16:      return serval::tier_name(serval::Tier::Tier16);
        case SERVAL_TIER_32:      return serval::tier_name(serval::Tier::Tier32);
        default:                  return "Unknown";
    }
}

SERVAL_C_API const char* SERVAL_CALL serval_isa_name(serval_isa_t isa) {
    serval::IsaLevel level{};
    if (!to_cpp_isa(isa, level)) {
        return "Unknown";
    }
    return serval::isa_level_name(level);
}

SERVAL_C_API serval_isa_t SERVAL_CALL serval_active_isa(void) {
    return to_c_isa(serval::active_isa());
}

SERVAL_C_API serval_isa_t SERVAL_CALL serval_host_max_isa(void) {
    return to_c_isa(serval::supported_isa());
}

SERVAL_C_API const char* SERVAL_CALL serval_active_isa_name(void) {
    return serval::isa_level_name(serval::active_isa());
}

SERVAL_C_API const char* SERVAL_CALL serval_host_max_isa_name(void) {
    return serval::isa_level_name(serval::supported_isa());
}

SERVAL_C_API int SERVAL_CALL serval_isa_supported(serval_isa_t isa) {
    serval::IsaLevel level{};
    if (!to_cpp_isa(isa, level)) {
        return 0;
    }
    return serval::isa_supported(level) ? 1 : 0;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_set_forced_isa(serval_isa_t isa) {
    serval::IsaLevel level{};
    if (!to_cpp_isa(isa, level)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!serval::set_forced_isa(level)) {
        return SERVAL_STATUS_UNSUPPORTED;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API void SERVAL_CALL serval_clear_forced_isa(void) {
    serval::clear_forced_isa();
}

SERVAL_C_API int SERVAL_CALL serval_has_forced_isa(void) {
    return serval::has_forced_isa() ? 1 : 0;
}

// ============================================================================
// Shared Reusable Thread Pool (Sync, Intrusively Reference-Counted)
// ============================================================================

SERVAL_C_API serval_status_t SERVAL_CALL serval_thread_pool_create(
    uint32_t num_threads,
    serval_thread_pool_t** out_pool) {
    if (out_pool == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_pool, sizeof(*out_pool))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    *out_pool = nullptr;
    if (num_threads > SERVAL_MAX_THREADS) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t eff = (num_threads <= 1u) ? 1u : num_threads;

    serval_thread_pool_t* tp = alloc_handle<serval_thread_pool_t>();
    if (tp == nullptr) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    if (eff > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        tp->pool = CThreadPool::create(eff, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            free_handle(tp);
            return pool_st;
        }
    }
    tp->eff_threads = eff;
    *out_pool = tp;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_thread_pool_destroy(
    serval_thread_pool_t* pool) {
    serval_thread_pool::release(pool);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_thread_pool_num_threads(
    const serval_thread_pool_t* pool) {
    return (pool != nullptr) ? pool->eff_threads : 0u;
}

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
        enc->owned_pool = CThreadPool::create(eff_threads, pool_st);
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
        new_pool = CThreadPool::create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            return pool_st;
        }
    }

    if (stage_new_ws) {
        serval::FountainEncoder new_impl;
        const serval::Status st = new_impl.reset(k, packet_bytes, new_ws, cpp_cfg, cpp_policy);
        if (st != serval::Status::Ok) {
            CThreadPool::destroy(new_pool);
            return to_c_status(st);
        }
        enc->impl = std::move(new_impl);
        enc->ws = std::move(new_ws);
    } else {
        enc->impl = serval::FountainEncoder{};
        enc->ws.reset();
        const serval::Status st = enc->impl.reset(k, packet_bytes, enc->ws, cpp_cfg, cpp_policy);
        if (st != serval::Status::Ok) {
            CThreadPool::destroy(new_pool);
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
        CThreadPool::destroy(enc->owned_pool);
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
        dec->owned_pool = CThreadPool::create(eff_threads, pool_st);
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
        new_pool = CThreadPool::create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            return pool_st;
        }
    }

    if (stage_new_ws) {
        serval::FountainDecoder new_impl;
        const serval::Status st = new_impl.reset(k, packet_bytes, new_ws, cpp_cfg);
        if (st != serval::Status::Ok) {
            CThreadPool::destroy(new_pool);
            return to_c_status(st);
        }
        dec->impl = std::move(new_impl);
        dec->ws = std::move(new_ws);
    } else {
        dec->impl = serval::FountainDecoder{};
        dec->ws.reset();
        const serval::Status st = dec->impl.reset(k, packet_bytes, dec->ws, cpp_cfg);
        if (st != serval::Status::Ok) {
            CThreadPool::destroy(new_pool);
            return to_c_status(st);
        }
    }

    if (need_new_out_ptrs) {
        dec->out_ptrs_buf = std::move(new_out_ptrs);
    }
    if (need_new_pool) {
        CThreadPool::destroy(dec->owned_pool);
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

// ============================================================================
// Mode 2: Pure Helpers & Framing
// ============================================================================

SERVAL_C_API void SERVAL_CALL serval_stream_config_default(serval_stream_config_t* out_cfg) {
    if (out_cfg == nullptr) {
        return;
    }
    *out_cfg = default_c_stream_config();
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_wire_bytes(
    size_t packet_bytes,
    serval_stream_parity_field_t parity_field) {
    serval::StreamParityField pf{};
    if (!to_cpp_parity_field(parity_field, pf)) {
        return 0u;
    }
    const size_t max_pad = (pf == serval::StreamParityField::GF32) ? 3u : 1u;
    if (packet_bytes == 0u || packet_bytes > std::numeric_limits<size_t>::max() - max_pad) {
        return 0u;
    }
    return serval::stream_repair_wire_bytes(packet_bytes, pf);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_REPAIR_HEADER_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st =
        check_disjoint_ranges(hdr, sizeof(*hdr), out_buf, SERVAL_STREAM_REPAIR_HEADER_BYTES);
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }
    const uint64_t ws = hdr->win_start;
    const uint64_t we = hdr->win_end_exclusive;
    const uint64_t rs = hdr->repair_seq;
    const uint32_t rc = hdr->repair_coord;
    const uint16_t fl = hdr->flags;
    const uint16_t rv = hdr->reserved;
    if (!is_valid_stream_repair_header_fields(ws, we, rc, fl, rv)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    put_le64(out_buf + 0u, ws);
    put_le64(out_buf + 8u, we);
    put_le64(out_buf + 16u, rs);
    put_le32(out_buf + 24u, rc);
    put_le16(out_buf + 28u, fl);
    put_le16(out_buf + 30u, rv);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_repair_header_t* out_hdr) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < SERVAL_STREAM_REPAIR_HEADER_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st =
        check_disjoint_ranges(in_buf, SERVAL_STREAM_REPAIR_HEADER_BYTES, out_hdr, sizeof(*out_hdr));
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }
    const uint64_t ws = get_le64(in_buf + 0u);
    const uint64_t we = get_le64(in_buf + 8u);
    const uint64_t rs = get_le64(in_buf + 16u);
    const uint32_t rc = get_le32(in_buf + 24u);
    const uint16_t fl = get_le16(in_buf + 28u);
    const uint16_t rv = get_le16(in_buf + 30u);
    if (!is_valid_stream_repair_header_fields(ws, we, rc, fl, rv)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    out_hdr->win_start = ws;
    out_hdr->win_end_exclusive = we;
    out_hdr->repair_seq = rs;
    out_hdr->repair_coord = rc;
    out_hdr->flags = fl;
    out_hdr->reserved = rv;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_stream_repair_header_is_canonical_anchored(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0;
    }
    return to_cpp_repair_header(*hdr, false).is_canonical_anchored_repair() ? 1 : 0;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_header_compact_size(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return to_cpp_repair_header(*hdr, false).compact_serialized_size();
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize_compact(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_HEADER_COMPACT_MIN_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_repair_header(*hdr, false);
    const size_t need = cpp_hdr.compact_serialized_size();
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, need, out_written, sizeof(size_t));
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

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize_compact(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_repair_header_t* out_hdr,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_hdr, sizeof(*out_hdr)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uint8_t tag = in_buf[0];
    const uint32_t hi = static_cast<uint32_t>(tag >> 6u);
    size_t total = 0u;
    if (hi < 3u) {
        const size_t meta_bytes = ((tag & 0x20u) != 0u) ? 4u : 3u;
        const size_t ws_bytes = (hi == 0u) ? 4u : ((hi == 1u) ? 6u : 8u);
        total = 1u + meta_bytes + ws_bytes;
        if (in_bytes < total) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    } else if (tag != 0xC0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    } else {
        if (in_bytes < 11u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        total = ((in_buf[10] & 0x80u) != 0u) ? 14u : 13u;
        if (in_bytes < total) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_hdr, sizeof(*out_hdr), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::RepairHeader cpp_hdr{};
    size_t consumed = 0u;
    const serval::Status st = serval::RepairHeader::deserialize_compact(
        serval::ConstByteSpan{in_buf, in_bytes}, cpp_hdr, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_hdr = to_c_repair_header(cpp_hdr);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_repair_header_relative_size(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return to_cpp_repair_header(*hdr, false).relative_serialized_size();
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_serialize_relative(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_repair_header(*hdr, false);
    const size_t need = cpp_hdr.relative_serialized_size();
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st =
        cpp_hdr.serialize_relative(serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_repair_header_deserialize_relative(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint64_t min_win_start,
    uint64_t max_win_start,
    serval_stream_repair_header_t* out_hdr,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_hdr == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_hdr, sizeof(*out_hdr)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t total = ((in_buf[0] & 0x80u) != 0u)
                             ? SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES
                             : SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES;
    if (in_bytes < total) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_hdr, sizeof(*out_hdr), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::RepairHeader cpp_hdr{};
    size_t consumed = 0u;
    const serval::Status st = serval::RepairHeader::deserialize_relative(
        serval::ConstByteSpan{in_buf, in_bytes}, min_win_start, max_win_start, cpp_hdr, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_hdr = to_c_repair_header(cpp_hdr);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_compact_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len) {
    if (prefix == nullptr || prefix_len == 0u || range_wraps(prefix, prefix_len)) {
        return 0u;
    }
    return serval::StreamCompactFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{prefix, prefix_len});
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_compact_frame_source_size(uint64_t seq) {
    return serval::StreamCompactFrame::source_serialized_size(seq);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(out_buf, out_cap) || range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t need = serval::StreamCompactFrame::source_serialized_size(seq);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamCompactFrame::serialize_source(
        seq, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    return serval_stream_repair_header_serialize_compact(hdr, out_buf, out_cap, out_written);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_compact_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_frame == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_frame, sizeof(*out_frame)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uint8_t tag = in_buf[0];
    size_t total = 0u;
    if (tag == 0xC1u || tag == 0xC2u || tag == 0xC3u) {
        total = (tag == 0xC1u) ? 5u : ((tag == 0xC2u) ? 7u : 9u);
        if (in_bytes < total) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    } else if (tag > 0xC0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    } else {
        if (tag == 0xC0u && in_bytes < 11u) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        total = serval::StreamCompactFrame::encoded_size_from_prefix(
            serval::ConstByteSpan{in_buf, in_bytes});
        if (total == 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (in_bytes < total) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_frame, sizeof(*out_frame), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::StreamCompactFrame cpp_frame{};
    size_t consumed = 0u;
    const serval::Status st = serval::StreamCompactFrame::deserialize(
        serval::ConstByteSpan{in_buf, in_bytes}, cpp_frame, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    out_frame->kind = (cpp_frame.kind == serval::StreamCompactFrame::Kind::Repair)
                          ? static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_REPAIR)
                          : static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_SOURCE);
    out_frame->reserved = 0u;
    out_frame->source_seq = cpp_frame.source_seq;
    out_frame->repair = to_c_repair_header(cpp_frame.repair);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len) {
    if (prefix == nullptr || prefix_len == 0u || range_wraps(prefix, prefix_len)) {
        return 0u;
    }
    return serval::StreamShortFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{prefix, prefix_len});
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_source_size(uint64_t seq) {
    return serval::StreamShortFrame::source_serialized_size(seq);
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_short_frame_repair_size(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return serval::StreamShortFrame::repair_serialized_size(to_cpp_repair_header(*hdr, false));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_SHORT_MIN_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(out_buf, out_cap) || range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t need = serval::StreamShortFrame::source_serialized_size(seq);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges(out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamShortFrame::serialize_source(
        seq, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_repair_header(*hdr, false);
    const size_t need = serval::StreamShortFrame::repair_serialized_size(cpp_hdr);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamShortFrame::serialize_repair(
        cpp_hdr, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_short_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_frame == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_frame, sizeof(*out_frame)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (in_buf[0] == 0xC0u && in_bytes < 11u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t total = serval::StreamShortFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{in_buf, in_bytes});
    if (total == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < total) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_frame, sizeof(*out_frame), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::StreamShortFrame cpp_frame{};
    size_t consumed = 0u;
    const serval::Status st = serval::StreamShortFrame::deserialize(
        serval::ConstByteSpan{in_buf, in_bytes}, cpp_frame, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    out_frame->kind = (cpp_frame.kind == serval::StreamShortFrame::Kind::Repair)
                          ? static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_REPAIR)
                          : static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_SOURCE);
    out_frame->reserved = 0u;
    out_frame->source_seq = cpp_frame.source_seq;
    out_frame->repair = to_c_repair_header(cpp_frame.repair);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_size_from_prefix(
    const uint8_t* prefix,
    size_t prefix_len) {
    if (prefix == nullptr || prefix_len == 0u || range_wraps(prefix, prefix_len)) {
        return 0u;
    }
    return serval::StreamRelativeFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{prefix, prefix_len});
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_source_size(uint64_t seq) {
    return serval::StreamRelativeFrame::source_serialized_size(seq);
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_relative_frame_repair_size(
    const serval_stream_repair_header_t* hdr) {
    if (hdr == nullptr || range_wraps(hdr, sizeof(*hdr))) {
        return 0u;
    }
    return serval::StreamRelativeFrame::repair_serialized_size(to_cpp_repair_header(*hdr, false));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_serialize_source(
    uint64_t seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(out_buf, out_cap) || range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t need = serval::StreamRelativeFrame::source_serialized_size(seq);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const serval_status_t ov = check_disjoint_ranges(out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamRelativeFrame::serialize_source(
        seq, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_serialize_repair(
    const serval_stream_repair_header_t* hdr,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written) {
    if (hdr == nullptr || out_buf == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(out_buf, out_cap) ||
        range_wraps(out_written, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_repair_header(*hdr, false);
    const size_t need = serval::StreamRelativeFrame::repair_serialized_size(cpp_hdr);
    if (need == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < need) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        hdr, sizeof(*hdr), out_buf, need, out_written, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    size_t written = 0u;
    const serval::Status st = serval::StreamRelativeFrame::serialize_repair(
        cpp_hdr, serval::ByteSpan{out_buf, out_cap}, written);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = written;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_relative_frame_deserialize(
    const uint8_t* in_buf,
    size_t in_bytes,
    uint64_t min_seq,
    uint64_t max_seq,
    serval_stream_compact_frame_t* out_frame,
    size_t* out_consumed) {
    if (in_buf == nullptr || out_frame == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (range_wraps(in_buf, in_bytes) ||
        range_wraps(out_frame, sizeof(*out_frame)) ||
        range_wraps(out_consumed, sizeof(size_t))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const size_t total = serval::StreamRelativeFrame::encoded_size_from_prefix(
        serval::ConstByteSpan{in_buf, in_bytes});
    if (total == 0u) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (in_bytes < total) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov = check_disjoint_ranges3(
        in_buf, total, out_frame, sizeof(*out_frame), out_consumed, sizeof(size_t));
    if (ov != SERVAL_STATUS_OK) {
        return ov;
    }
    serval::StreamRelativeFrame cpp_frame{};
    size_t consumed = 0u;
    const serval::Status st = serval::StreamRelativeFrame::deserialize(
        serval::ConstByteSpan{in_buf, in_bytes}, min_seq, max_seq, cpp_frame, consumed);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    out_frame->kind = (cpp_frame.kind == serval::StreamRelativeFrame::Kind::Repair)
                          ? static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_REPAIR)
                          : static_cast<serval_stream_compact_frame_kind_t>(SERVAL_STREAM_FRAME_SOURCE);
    out_frame->reserved = 0u;
    out_frame->source_seq = cpp_frame.source_seq;
    out_frame->repair = to_c_repair_header(cpp_frame.repair);
    if (out_consumed != nullptr) {
        *out_consumed = consumed;
    }
    return SERVAL_STATUS_OK;
}

// ============================================================================
// Mode 2: Stream Encoder
// ============================================================================

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_create_with_pool(
    const serval_stream_config_t* cfg,
    serval_thread_pool_t* pool,
    serval_stream_encoder_t** out_enc) {
    if (out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (sizeof(*out_enc) >
        std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(out_enc)) {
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
    if (cfg == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const serval_stream_config_t c_cfg = *cfg;
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_stream_config(c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (pool != nullptr) {
        eff_threads = pool->eff_threads;
    }

    const size_t req_ws = serval::StreamEncoder::required_workspace_bytes(cpp_cfg);
    const size_t req_scratch = serval::StreamEncoder::required_scratch_bytes(cpp_cfg);
    if (req_ws == 0u || req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    serval_stream_encoder_t* enc = alloc_handle<serval_stream_encoder_t>();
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

    if (!enc->ws.reserve(req_ws) || !enc->scratch.reserve(req_scratch)) {
        free_handle(enc);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    constexpr size_t kStreamBatchPrealloc = 256u;
    if (enc->out_ptrs_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK ||
        enc->hdrs_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK) {
        free_handle(enc);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    if (pool == nullptr && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        enc->owned_pool = CThreadPool::create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            free_handle(enc);
            return pool_st;
        }
    }

    const serval::Status st = enc->impl.reset(cpp_cfg, enc->ws);
    if (st != serval::Status::Ok) {
        free_handle(enc);
        return to_c_status(st);
    }

    enc->c_cfg = c_cfg;
    enc->cpp_cfg = cpp_cfg;
    enc->eff_threads = eff_threads;
    enc->repair_wire = enc->impl.repair_wire_bytes();
    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_create(
    const serval_stream_config_t* cfg,
    serval_stream_encoder_t** out_enc) {
    return serval_stream_encoder_create_with_pool(cfg, nullptr, out_enc);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_destroy(
    serval_stream_encoder_t* enc) {
    free_handle(enc);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_reset(
    serval_stream_encoder_t* enc,
    const serval_stream_config_t* cfg) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Copy effective config by value onto the stack before touching any arena state.
    const serval_stream_config_t c_cfg = (cfg != nullptr) ? *cfg : enc->c_cfg;
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_stream_config(c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (enc->shared_pool != nullptr) {
        eff_threads = enc->shared_pool->eff_threads;
    }

    const size_t req_ws = serval::StreamEncoder::required_workspace_bytes(cpp_cfg);
    const size_t req_scratch = serval::StreamEncoder::required_scratch_bytes(cpp_cfg);
    if (req_ws == 0u || req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const bool same_layout =
        (stream_config_equal(cpp_cfg, enc->cpp_cfg) && req_ws <= enc->ws.capacity());
    const bool stage_new_ws = !same_layout;
    const bool need_new_scratch = (req_scratch > enc->scratch.capacity());
    const bool need_new_pool = (enc->shared_pool == nullptr) && (eff_threads != enc->eff_threads);

    serval::Workspace new_ws;
    if (stage_new_ws && !new_ws.reserve(req_ws)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    serval::Workspace new_scratch;
    if (need_new_scratch && !new_scratch.reserve(req_scratch)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    CThreadPool* new_pool = nullptr;
    if (need_new_pool && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        new_pool = CThreadPool::create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            return pool_st;
        }
    }

    if (stage_new_ws) {
        serval::StreamEncoder new_impl;
        const serval::Status st = new_impl.reset(cpp_cfg, new_ws);
        if (st != serval::Status::Ok) {
            CThreadPool::destroy(new_pool);
            return to_c_status(st);
        }
        enc->impl = std::move(new_impl);
        enc->ws = std::move(new_ws);
    } else {
        enc->impl = serval::StreamEncoder{};
        enc->ws.reset();
        const serval::Status st = enc->impl.reset(cpp_cfg, enc->ws);
        if (st != serval::Status::Ok) {
            CThreadPool::destroy(new_pool);
            return to_c_status(st);
        }
    }

    if (need_new_scratch) {
        enc->scratch = std::move(new_scratch);
    } else {
        enc->scratch.reset();
    }

    if (need_new_pool) {
        CThreadPool::destroy(enc->owned_pool);
        enc->owned_pool = new_pool;
    }

    enc->c_cfg = c_cfg;
    enc->cpp_cfg = cpp_cfg;
    enc->eff_threads = eff_threads;
    enc->repair_wire = enc->impl.repair_wire_bytes();
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_add_source_packet(
    serval_stream_encoder_t* enc,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes) {
    if (enc == nullptr || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes != enc->cpp_cfg.packet_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    return to_c_status(enc->impl.add_source_packet(seq, data));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_advance_window(
    serval_stream_encoder_t* enc,
    uint64_t new_win_start) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return to_c_status(enc->impl.advance_window(new_win_start));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair(
    serval_stream_encoder_t* enc,
    uint8_t* out,
    size_t out_cap,
    serval_stream_repair_header_t* out_header) {
    if (enc == nullptr || out == nullptr || out_header == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < enc->repair_wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[2];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 2u, out, enc->repair_wire, true) ||
        !push_interval(ivs, n_ivs, 2u, out_header, sizeof(serval_stream_repair_header_t), true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    enc->scratch.reset();
    serval::RepairHeader cpp_hdr{};
    const serval::Status st = enc->impl.emit_repair(out, &cpp_hdr, enc->scratch, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    *out_header = to_c_repair_header(cpp_hdr);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair_batch(
    serval_stream_encoder_t* enc,
    uint32_t count,
    uint8_t* const* out_ptrs,
    const size_t* out_caps,
    serval_stream_repair_header_t* out_headers) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (out_ptrs == nullptr || out_headers == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    size_t ptr_arr_bytes = 0u;
    size_t caps_arr_bytes = 0u;
    size_t hdrs_arr_bytes = 0u;
    if (check_array_extent(out_ptrs, count, sizeof(uint8_t*), ptr_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_caps, count, sizeof(size_t), caps_arr_bytes) != SERVAL_STATUS_OK ||
        check_array_extent(out_headers, count, sizeof(serval_stream_repair_header_t), hdrs_arr_bytes) !=
            SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    for (uint32_t i = 0u; i < count; ++i) {
        if (out_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (out_caps != nullptr && out_caps[i] < enc->repair_wire) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (range_wraps(out_ptrs[i], enc->repair_wire)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    ByteInterval fixed_ivs[3];
    size_t n_fixed = 0u;
    if (!push_interval(fixed_ivs, n_fixed, 3u, out_ptrs, ptr_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 3u, out_caps, caps_arr_bytes, false) ||
        !push_interval(fixed_ivs, n_fixed, 3u, out_headers, hdrs_arr_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval_status_t ov_st = check_write_disjoint_readonly(
        fixed_ivs,
        n_fixed,
        static_cast<size_t>(count),
        [&](size_t i, ByteInterval& out) noexcept {
            return make_interval(out_ptrs[i], enc->repair_wire, true, out);
        },
        0u,
        empty_interval_fetcher);
    if (ov_st != SERVAL_STATUS_OK) {
        return ov_st;
    }

    const serval_status_t hdrs_st = enc->hdrs_buf.ensure(count);
    if (hdrs_st != SERVAL_STATUS_OK) {
        return hdrs_st;
    }

    enc->scratch.reset();
    const serval::Status st = enc->impl.emit_repair_batch(
        count, out_ptrs, enc->hdrs_buf.data(), enc->scratch, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    const serval::RepairHeader* src_hdrs = enc->hdrs_buf.data();
    for (uint32_t i = 0u; i < count; ++i) {
        out_headers[i] = to_c_repair_header(src_hdrs[i]);
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_encoder_emit_repair_batch_contiguous(
    serval_stream_encoder_t* enc,
    uint32_t count,
    uint8_t* out_data,
    size_t out_bytes,
    size_t row_stride,
    serval_stream_repair_header_t* out_headers) {
    if (enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (out_data == nullptr || out_headers == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const size_t wire = enc->repair_wire;
    const size_t stride = (row_stride == 0u) ? wire : row_stride;
    if (stride < wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    size_t hdrs_arr_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(count - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, wire, required_bytes) ||
        out_bytes < required_bytes ||
        check_array_extent(out_headers, count, sizeof(serval_stream_repair_header_t), hdrs_arr_bytes) !=
            SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[2];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 2u, out_data, required_bytes, true) ||
        !push_interval(ivs, n_ivs, 2u, out_headers, hdrs_arr_bytes, true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const serval_status_t ptrs_st = enc->out_ptrs_buf.ensure(count);
    if (ptrs_st != SERVAL_STATUS_OK) {
        return ptrs_st;
    }
    const serval_status_t hdrs_st = enc->hdrs_buf.ensure(count);
    if (hdrs_st != SERVAL_STATUS_OK) {
        return hdrs_st;
    }
    uint8_t** ptrs = enc->out_ptrs_buf.data();
    ScopedZeroArray<uint8_t*> clear_ptrs(ptrs, count);
    for (uint32_t i = 0u; i < count; ++i) {
        ptrs[i] = out_data + static_cast<size_t>(i) * stride;
    }

    enc->scratch.reset();
    const serval::Status st = enc->impl.emit_repair_batch(
        count, ptrs, enc->hdrs_buf.data(), enc->scratch, enc->parallel_for());
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    const serval::RepairHeader* src_hdrs = enc->hdrs_buf.data();
    for (uint32_t i = 0u; i < count; ++i) {
        out_headers[i] = to_c_repair_header(src_hdrs[i]);
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_encoder_packet_bytes(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->cpp_cfg.packet_bytes : 0u;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_encoder_repair_wire_bytes(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->repair_wire : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_window_size(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->cpp_cfg.window_size : 0u;
}

SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_window_start(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.window_start() : 0u;
}

SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_window_end_exclusive(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.window_end_exclusive() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_active_window_count(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.active_window_count() : 0u;
}

SERVAL_C_API uint64_t SERVAL_CALL serval_stream_encoder_next_repair_seq(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->impl.next_repair_seq() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_encoder_num_threads(
    const serval_stream_encoder_t* enc) {
    return (enc != nullptr) ? enc->eff_threads : 0u;
}

// ============================================================================
// Mode 2: Stream Decoder
// ============================================================================

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_create_with_pool(
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx,
    serval_thread_pool_t* pool,
    serval_stream_decoder_t** out_dec) {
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
    if (cfg == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const serval_stream_config_t c_cfg = *cfg;
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_stream_config(c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    if (pool != nullptr) {
        eff_threads = pool->eff_threads;
    }

    const size_t req_ws = serval::StreamDecoder::required_workspace_bytes(cpp_cfg);
    const size_t req_scratch = serval::StreamDecoder::required_scratch_bytes(cpp_cfg);
    if (req_ws == 0u || req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    serval_stream_decoder_t* dec = alloc_handle<serval_stream_decoder_t>();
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

    if (!dec->ws.reserve(req_ws) || !dec->scratch.reserve(req_scratch)) {
        free_handle(dec);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    constexpr size_t kStreamBatchPrealloc = 256u;
    if (dec->hdrs_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK ||
        dec->ptrs_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK ||
        dec->lens_buf.ensure(kStreamBatchPrealloc) != SERVAL_STATUS_OK) {
        free_handle(dec);
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    if (pool == nullptr && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        dec->owned_pool = CThreadPool::create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            free_handle(dec);
            return pool_st;
        }
    }

    dec->user_cb = on_recover;
    dec->user_ctx = (on_recover != nullptr) ? user_ctx : nullptr;
    const serval::Status st = dec->impl.reset(cpp_cfg, dec->ws, dec->make_cpp_callback());
    if (st != serval::Status::Ok) {
        free_handle(dec);
        return to_c_status(st);
    }

    dec->c_cfg = c_cfg;
    dec->cpp_cfg = cpp_cfg;
    dec->eff_threads = eff_threads;
    dec->repair_wire = dec->impl.repair_wire_bytes();
    *out_dec = dec;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_create(
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx,
    serval_stream_decoder_t** out_dec) {
    return serval_stream_decoder_create_with_pool(cfg, on_recover, user_ctx, nullptr, out_dec);
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_destroy(
    serval_stream_decoder_t* dec) {
    if (dec == nullptr) {
        return SERVAL_STATUS_OK;
    }
    if (dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    free_handle(dec);
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_reset(
    serval_stream_decoder_t* dec,
    const serval_stream_config_t* cfg,
    serval_stream_recover_fn on_recover,
    void* user_ctx) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (cfg != nullptr && range_wraps(cfg, sizeof(*cfg))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    // Copy effective config by value onto the stack before touching any arena state.
    const serval_stream_config_t c_cfg = (cfg != nullptr) ? *cfg : dec->c_cfg;
    serval::StreamConfig cpp_cfg{};
    uint32_t eff_threads = 1u;
    const serval_status_t cfg_st = parse_stream_config(c_cfg, cpp_cfg, eff_threads);
    if (cfg_st != SERVAL_STATUS_OK) {
        return cfg_st;
    }
    cpp_cfg.verify_wire_consistency = dec->verify_wire_consistency;
    if (dec->shared_pool != nullptr) {
        eff_threads = dec->shared_pool->eff_threads;
    }

    const size_t req_ws = serval::StreamDecoder::required_workspace_bytes(cpp_cfg);
    const size_t req_scratch = serval::StreamDecoder::required_scratch_bytes(cpp_cfg);
    if (req_ws == 0u || req_scratch == 0u) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const bool same_layout =
        (stream_config_equal(cpp_cfg, dec->cpp_cfg) && req_ws <= dec->ws.capacity());
    const bool stage_new_ws = !same_layout;
    const bool need_new_scratch = (req_scratch > dec->scratch.capacity());
    const bool need_new_pool = (dec->shared_pool == nullptr) && (eff_threads != dec->eff_threads);

    serval::Workspace new_ws;
    if (stage_new_ws && !new_ws.reserve(req_ws)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }
    serval::Workspace new_scratch;
    if (need_new_scratch && !new_scratch.reserve(req_scratch)) {
        return SERVAL_STATUS_OUT_OF_MEMORY;
    }

    CThreadPool* new_pool = nullptr;
    if (need_new_pool && eff_threads > 1u) {
        serval_status_t pool_st = SERVAL_STATUS_OK;
        new_pool = CThreadPool::create(eff_threads, pool_st);
        if (pool_st != SERVAL_STATUS_OK) {
            return pool_st;
        }
    }

    const serval::StreamRecoverCallback next_cb =
        (on_recover != nullptr)
            ? serval::StreamRecoverCallback{&stream_recover_trampoline, dec}
            : serval::StreamRecoverCallback{};

    if (stage_new_ws) {
        serval::StreamDecoder new_impl;
        const serval::Status st = new_impl.reset(cpp_cfg, new_ws, next_cb);
        if (st != serval::Status::Ok) {
            CThreadPool::destroy(new_pool);
            return to_c_status(st);
        }
        dec->impl = std::move(new_impl);
        dec->ws = std::move(new_ws);
    } else {
        dec->impl = serval::StreamDecoder{};
        dec->ws.reset();
        const serval::Status st = dec->impl.reset(cpp_cfg, dec->ws, next_cb);
        if (st != serval::Status::Ok) {
            CThreadPool::destroy(new_pool);
            return to_c_status(st);
        }
    }

    if (need_new_scratch) {
        dec->scratch = std::move(new_scratch);
    } else {
        dec->scratch.reset();
    }

    if (need_new_pool) {
        CThreadPool::destroy(dec->owned_pool);
        dec->owned_pool = new_pool;
    }

    dec->c_cfg = c_cfg;
    dec->cpp_cfg = cpp_cfg;
    dec->eff_threads = eff_threads;
    dec->repair_wire = dec->impl.repair_wire_bytes();
    dec->user_cb = on_recover;
    dec->user_ctx = (on_recover != nullptr) ? user_ctx : nullptr;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_set_recover_callback(
    serval_stream_decoder_t* dec,
    serval_stream_recover_fn on_recover,
    void* user_ctx) {
    if (dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    dec->user_cb = on_recover;
    dec->user_ctx = (on_recover != nullptr) ? user_ctx : nullptr;
    dec->impl.set_recover_callback(dec->make_cpp_callback());
    return SERVAL_STATUS_OK;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_set_verify_wire_consistency(
    serval_stream_decoder_t* dec,
    uint8_t enable) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const bool flag = (enable != 0u);
    const serval::Status st = dec->impl.set_verify_wire_consistency(flag);
    if (st != serval::Status::Ok) {
        return to_c_status(st);
    }
    dec->verify_wire_consistency = flag;
    dec->cpp_cfg.verify_wire_consistency = flag;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_stream_decoder_get_verify_wire_consistency(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr && dec->verify_wire_consistency) ? 1 : 0;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_source_packet(
    serval_stream_decoder_t* dec,
    uint64_t seq,
    const uint8_t* data,
    size_t data_bytes) {
    if (dec == nullptr || dec->in_callback || data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes != dec->cpp_cfg.packet_bytes || range_wraps(data, data_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    dec->scratch.reset();
    return to_c_status(dec->impl.add_source_packet(seq, data, dec->scratch, dec->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_packet(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdr,
    const uint8_t* repair_data,
    size_t repair_bytes) {
    if (dec == nullptr || dec->in_callback || hdr == nullptr || repair_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (repair_bytes != dec->repair_wire || range_wraps(hdr, sizeof(*hdr)) ||
        range_wraps(repair_data, repair_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::RepairHeader cpp_hdr = to_cpp_decoder_repair_header(*hdr);
    dec->scratch.reset();
    return to_c_status(dec->impl.add_repair_packet(
        cpp_hdr, repair_data, repair_bytes, dec->scratch, dec->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_batch(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdrs,
    const uint8_t* const* repair_ptrs,
    const size_t* repair_bytes_arr,
    uint32_t count) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (hdrs == nullptr || repair_ptrs == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    size_t hdrs_bytes = 0u;
    size_t ptrs_bytes = 0u;
    size_t lens_bytes = 0u;
    if (check_array_extent(hdrs, count, sizeof(serval_stream_repair_header_t), hdrs_bytes) !=
            SERVAL_STATUS_OK ||
        check_array_extent(repair_ptrs, count, sizeof(const uint8_t*), ptrs_bytes) !=
            SERVAL_STATUS_OK ||
        check_array_extent(repair_bytes_arr, count, sizeof(size_t), lens_bytes) !=
            SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (repair_ptrs[i] == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (repair_bytes_arr != nullptr && repair_bytes_arr[i] != dec->repair_wire) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const uintptr_t base = reinterpret_cast<uintptr_t>(repair_ptrs[i]);
        if (dec->repair_wire > std::numeric_limits<uintptr_t>::max() - base) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    const serval_status_t hdrs_st = dec->hdrs_buf.ensure(count);
    if (hdrs_st != SERVAL_STATUS_OK) {
        return hdrs_st;
    }
    const size_t* lens = repair_bytes_arr;
    if (lens == nullptr) {
        const serval_status_t lens_st = dec->lens_buf.ensure(count);
        if (lens_st != SERVAL_STATUS_OK) {
            return lens_st;
        }
        size_t* dst_lens = dec->lens_buf.data();
        for (uint32_t i = 0u; i < count; ++i) {
            dst_lens[i] = dec->repair_wire;
        }
        lens = dst_lens;
    }
    serval::RepairHeader* dst_hdrs = dec->hdrs_buf.data();
    for (uint32_t i = 0u; i < count; ++i) {
        dst_hdrs[i] = to_cpp_decoder_repair_header(hdrs[i]);
    }

    dec->scratch.reset();
    return to_c_status(dec->impl.add_repair_batch(
        dst_hdrs, repair_ptrs, lens, count, dec->scratch, dec->parallel_for()));
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_add_repair_batch_contiguous(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdrs,
    const uint8_t* repairs_data,
    size_t repairs_bytes,
    size_t row_stride,
    uint32_t count) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (count == 0u) {
        return SERVAL_STATUS_OK;
    }
    if (hdrs == nullptr || repairs_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    size_t hdrs_bytes = 0u;
    if (check_array_extent(hdrs, count, sizeof(serval_stream_repair_header_t), hdrs_bytes) !=
        SERVAL_STATUS_OK) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const size_t wire = dec->repair_wire;
    const size_t stride = (row_stride == 0u) ? wire : row_stride;
    if (stride < wire) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    size_t offset_last = 0u;
    size_t required_bytes = 0u;
    if (!checked_mul_size(static_cast<size_t>(count - 1u), stride, offset_last) ||
        !checked_add_size(offset_last, wire, required_bytes) ||
        repairs_bytes < required_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(repairs_data);
    if (required_bytes > std::numeric_limits<uintptr_t>::max() - base) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const serval_status_t hdrs_st = dec->hdrs_buf.ensure(count);
    if (hdrs_st != SERVAL_STATUS_OK) {
        return hdrs_st;
    }
    const serval_status_t ptrs_st = dec->ptrs_buf.ensure(count);
    if (ptrs_st != SERVAL_STATUS_OK) {
        return ptrs_st;
    }
    const serval_status_t lens_st = dec->lens_buf.ensure(count);
    if (lens_st != SERVAL_STATUS_OK) {
        return lens_st;
    }

    serval::RepairHeader* dst_hdrs = dec->hdrs_buf.data();
    const uint8_t** dst_ptrs = dec->ptrs_buf.data();
    ScopedZeroArray<const uint8_t*> clear_ptrs(dst_ptrs, count);
    size_t* dst_lens = dec->lens_buf.data();
    for (uint32_t i = 0u; i < count; ++i) {
        dst_hdrs[i] = to_cpp_decoder_repair_header(hdrs[i]);
        dst_ptrs[i] = repairs_data + static_cast<size_t>(i) * stride;
        dst_lens[i] = wire;
    }

    dec->scratch.reset();
    return to_c_status(dec->impl.add_repair_batch(
        dst_hdrs, dst_ptrs, dst_lens, count, dec->scratch, dec->parallel_for()));
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_recovered_count(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.pending_recovered_count() : 0u;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_pop_recovered(
    serval_stream_decoder_t* dec,
    uint64_t* out_seq,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_written) {
    if (dec == nullptr || dec->in_callback) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const size_t pkt_bytes = dec->cpp_cfg.packet_bytes;
    if (out_data != nullptr && out_cap < pkt_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[3];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 3u, out_seq, sizeof(uint64_t), true) ||
        !push_interval(ivs, n_ivs, 3u, out_data, pkt_bytes, true) ||
        !push_interval(ivs, n_ivs, 3u, out_written, sizeof(size_t), true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    uint64_t seq = 0u;
    if (!dec->impl.pop_recovered(&seq, out_data)) {
        if (out_written != nullptr) {
            *out_written = 0u;
        }
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    if (out_seq != nullptr) {
        *out_seq = seq;
    }
    if (out_written != nullptr) {
        *out_written = (out_data != nullptr) ? pkt_bytes : 0u;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API int SERVAL_CALL serval_stream_decoder_has_source_packet(
    const serval_stream_decoder_t* dec,
    uint64_t seq) {
    return (dec != nullptr && dec->impl.has_source_packet(seq)) ? 1 : 0;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_copy_source_packet(
    const serval_stream_decoder_t* dec,
    uint64_t seq,
    uint8_t* out_data,
    size_t out_cap,
    size_t* out_written) {
    if (dec == nullptr || out_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const size_t pkt_bytes = dec->cpp_cfg.packet_bytes;
    if (out_cap < pkt_bytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    ByteInterval ivs[2];
    size_t n_ivs = 0u;
    if (!push_interval(ivs, n_ivs, 2u, out_data, pkt_bytes, true) ||
        !push_interval(ivs, n_ivs, 2u, out_written, sizeof(size_t), true)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (has_write_overlap(ivs, n_ivs)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const serval::Status st = dec->impl.copy_source_packet(seq, out_data);
    if (st != serval::Status::Ok) {
        if (out_written != nullptr) {
            *out_written = 0u;
        }
        return to_c_status(st);
    }
    if (out_written != nullptr) {
        *out_written = pkt_bytes;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_packet_bytes(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->cpp_cfg.packet_bytes : 0u;
}

SERVAL_C_API size_t SERVAL_CALL serval_stream_decoder_repair_wire_bytes(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->repair_wire : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_window_size(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->cpp_cfg.window_size : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_active_equation_count(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.active_equation_count() : 0u;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_unresolved_erasure_count(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->impl.unresolved_erasure_count() : 0u;
}

SERVAL_C_API serval_status_t SERVAL_CALL serval_stream_decoder_stats(
    const serval_stream_decoder_t* dec,
    serval_stream_decoder_stats_t* out_stats) {
    if (dec == nullptr || out_stats == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (range_wraps(out_stats, sizeof(*out_stats))) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    const serval::StreamDecoderStats st = dec->impl.stats();
    out_stats->source_received = st.source_received;
    out_stats->repairs_received = st.repairs_received;
    out_stats->packets_recovered = st.packets_recovered;
    out_stats->stage1_chunk_cancellations = st.stage1_chunk_cancellations;
    out_stats->stage2_chunk_cancellations = st.stage2_chunk_cancellations;
    out_stats->stage3_deg1_peels = st.stage3_deg1_peels;
    out_stats->stage3_dense_cauchy_solves = st.stage3_dense_cauchy_solves;
    out_stats->stage3_staircase_pivots = st.stage3_staircase_pivots;
    out_stats->singular_holds = st.singular_holds;
    return SERVAL_STATUS_OK;
}

SERVAL_C_API uint32_t SERVAL_CALL serval_stream_decoder_num_threads(
    const serval_stream_decoder_t* dec) {
    return (dec != nullptr) ? dec->eff_threads : 0u;
}

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
void serval_c_test_set_pool_fail_injection(int mode, uint32_t fail_after_workers) {
    const uint32_t packed_mode = (mode == 1 || mode == 2) ? static_cast<uint32_t>(mode) : 0u;
    const uint64_t packed = (static_cast<uint64_t>(packed_mode) << 32u) |
                            static_cast<uint64_t>(fail_after_workers);
    g_test_pool_fail_cfg.store(packed, std::memory_order_release);
}

void serval_c_test_pool_worker_lifecycle_counts(uint64_t* out_started,
                                                uint64_t* out_exited,
                                                uint64_t* out_joined) {
    if (out_started != nullptr) {
        *out_started = g_test_pool_workers_started.load(std::memory_order_acquire);
    }
    if (out_exited != nullptr) {
        *out_exited = g_test_pool_workers_exited.load(std::memory_order_acquire);
    }
    if (out_joined != nullptr) {
        *out_joined = g_test_pool_workers_joined.load(std::memory_order_acquire);
    }
}

// PRECONDITION (whitebox test hook): Callers MUST ensure process-wide dispatch
// quiescence (no active parallel dispatches on any handle) AND process-wide
// serialization across observer changes when installing, replacing, or clearing
// the dispatch observer, and before releasing the old ctx. Internal spinlock
// serialization also prevents concurrent setters from interleaving (fn, ctx).
void serval_c_test_set_dispatch_observer(TestDispatchObserverFn fn, void* ctx) {
    while (g_test_dispatch_obs_lock.test_and_set(std::memory_order_acquire)) {
    }
    if (fn == nullptr) {
        g_test_dispatch_obs.store(nullptr, std::memory_order_release);
        g_test_dispatch_obs_ctx.store(nullptr, std::memory_order_release);
    } else {
        g_test_dispatch_obs_ctx.store(ctx, std::memory_order_release);
        g_test_dispatch_obs.store(fn, std::memory_order_release);
    }
    g_test_dispatch_obs_lock.clear(std::memory_order_release);
}

size_t serval_c_test_fountain_encoder_scratch_capacity(const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->scratch.capacity() : 0u;
}

size_t serval_c_test_fountain_encoder_last_scratch_hwm(const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->last_scratch_hwm : 0u;
}

uint32_t serval_c_test_fountain_encoder_pool_workers(const serval_fountain_encoder_t* enc) {
    const CThreadPool* p = (enc != nullptr) ? enc->active_pool() : nullptr;
    return (p != nullptr) ? p->started_workers() : 0u;
}

uint32_t serval_c_test_fountain_decoder_pool_workers(const serval_fountain_decoder_t* dec) {
    const CThreadPool* p = (dec != nullptr) ? dec->active_pool() : nullptr;
    return (p != nullptr) ? p->started_workers() : 0u;
}

uint32_t serval_c_test_stream_encoder_pool_workers(const serval_stream_encoder_t* enc) {
    const CThreadPool* p = (enc != nullptr) ? enc->active_pool() : nullptr;
    return (p != nullptr) ? p->started_workers() : 0u;
}

uint32_t serval_c_test_stream_decoder_pool_workers(const serval_stream_decoder_t* dec) {
    const CThreadPool* p = (dec != nullptr) ? dec->active_pool() : nullptr;
    return (p != nullptr) ? p->started_workers() : 0u;
}

static bool buf_is_all_zero(const void* p, size_t n) noexcept {
    if (p == nullptr || n == 0u) {
        return true;
    }
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0u; i < n; ++i) {
        if (b[i] != 0u) {
            return false;
        }
    }
    return true;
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

int serval_c_test_stream_encoder_ptrs_cleared(const serval_stream_encoder_t* enc) {
    if (enc == nullptr) {
        return 1;
    }
    return buf_is_all_zero(enc->out_ptrs_buf.data(),
                           enc->out_ptrs_buf.capacity() * sizeof(uint8_t*))
               ? 1
               : 0;
}

int serval_c_test_stream_decoder_ptrs_cleared(const serval_stream_decoder_t* dec) {
    if (dec == nullptr) {
        return 1;
    }
    return (buf_is_all_zero(dec->ptrs_buf.data(),
                            dec->ptrs_buf.capacity() * sizeof(const uint8_t*)) &&
            (dec->user_cb != nullptr || dec->user_ctx == nullptr))
               ? 1
               : 0;
}

void serval_c_test_stream_decoder_callback_state(const serval_stream_decoder_t* dec,
                                                 serval_stream_recover_fn* out_cb,
                                                 void** out_ctx) {
    if (out_cb != nullptr) {
        *out_cb = (dec != nullptr) ? dec->user_cb : nullptr;
    }
    if (out_ctx != nullptr) {
        *out_ctx = (dec != nullptr) ? dec->user_ctx : nullptr;
    }
}

size_t serval_c_test_fountain_encoder_ws_capacity(const serval_fountain_encoder_t* enc) {
    return (enc != nullptr) ? enc->ws.capacity() : 0u;
}
#endif

}  // extern "C"
