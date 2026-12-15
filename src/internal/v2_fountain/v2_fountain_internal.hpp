#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Internal declarations for Serval v2 Mode-1 Fountain (PC6/PC5).
// Pure baseline C++20 declarations (NO SIMD intrinsics).

#include <cstddef>
#include <cstdint>

#include "internal/v2_fountain/v2_fountain_kernels.hpp"

namespace serval {
namespace v2 {
namespace fountain {

// Mirror of frozen C99 ABI constants.
// Verified via static_assert against serval_c.h whenever SERVAL_V2_ISA_AUTO is defined.
inline constexpr uint32_t kV2OptionsSize = 160u;
inline constexpr uint32_t kV2IsaAuto     = 0xFFFFFFFFu;

inline constexpr int32_t kStatusOk                   =   0;
inline constexpr int32_t kStatusNeedMorePackets      =   1;
inline constexpr int32_t kStatusDependentRepair      =   2;
inline constexpr int32_t kStatusNeedDrain            =   3;
inline constexpr int32_t kStatusInvalidArgument      =  -1;
inline constexpr int32_t kStatusInvalidSize          =  -2;
inline constexpr int32_t kStatusBadAlignment         =  -3;
inline constexpr int32_t kStatusWorkspaceTooSmall    =  -4;
inline constexpr int32_t kStatusOutOfMemory          =  -5;
inline constexpr int32_t kStatusCapacityExceeded     =  -6;
inline constexpr int32_t kStatusDuplicatePacket      =  -7;
inline constexpr int32_t kStatusUnsupported          =  -8;
inline constexpr int32_t kStatusInternalError        =  -9;
inline constexpr int32_t kStatusInconsistentEquation = -10;
inline constexpr int32_t kStatusExpiredUnrecoverable = -11;
inline constexpr int32_t kStatusAuthRequired         = -12;

inline constexpr uint32_t kProfileV1                =   0u;
inline constexpr uint32_t kProfileStreamR4          =   1u;
inline constexpr uint32_t kProfileStreamT32         =   2u;
inline constexpr uint32_t kProfileBlockPc           =   3u;
inline constexpr uint32_t kProfileBlockP32          =   4u;
inline constexpr uint32_t kProfileStreamT64         = 100u;
inline constexpr uint32_t kProfileBlockCauchySmall  = 101u;
inline constexpr uint32_t kProfileBlockB32Heavy     = 102u;
inline constexpr uint32_t kProfileBlockCauchy32     = 103u;

inline constexpr uint32_t kRoleUnspecified = 0u;
inline constexpr uint32_t kRoleEncoder     = 1u;
inline constexpr uint32_t kRoleDecoder     = 2u;

inline constexpr uint32_t kLawDefault = 0u;
inline constexpr uint32_t kLawPc5     = 1u;
inline constexpr uint32_t kLawR4D5    = 2u;
inline constexpr uint32_t kLawR6Ortho = 3u;

inline constexpr uint32_t kFlagBorrowSource  = 1u << 0;
inline constexpr uint32_t kFlagBorrowRepair  = 1u << 1;
inline constexpr uint32_t kFlagLazyFullScan  = 1u << 2;
inline constexpr uint32_t kFlagRefShake128   = 1u << 3;
inline constexpr uint32_t kFlagFullSpill     = 1u << 4;

// Exact binary layout mirror of serval_v2_options_t (160 bytes).
struct Options {
    uint32_t struct_size, abi_version, profile, flags;
    uint32_t k, w, packet_bytes, stripe_group_count;
    uint32_t u_cap, v_max, reorder_capacity, pending_capacity;
    uint32_t role, isa, coding_law, attempt;
    uint64_t session_epoch, block_id, source_id, repair_id;
    uint8_t  code_seed[32];
    uint8_t  reserved[32];
};
static_assert(sizeof(Options) == 160u, "Options layout must match 160-byte serval_v2_options_t");

// Canonical PC6/PC5 parameters for K in {1024, 4096, 16384}, h = 48.
struct PcParams {
    uint32_t k;
    uint32_t s;           // sparse precode checks: 72 / 355 / 1622
    uint32_t h;           // heavy pencil dimension: 48 (BLOCK_PC)
    uint32_t n;           // k + s + h: 1144 / 4499 / 18054
    uint32_t p;           // permanent symbols: 104 / 253 / 253
    uint32_t a;           // active symbols n - p: 1040 / 4246 / 17801
    uint32_t tag_m;       // Latin/Triple modulus: 67 / 87 / 80
    uint32_t tag_dim;     // 2 (Latin m^2) or 3 (Triple m^3)
    uint32_t c0;          // precode check base degree: 1 / 1 / 2
    uint32_t c1;          // precode check extra binomial bits: 1 / 2 / 1
    uint32_t draw_w;      // SipHash candidate bit width: 20 / 24 / 24
    uint32_t default_ucap;// 192 / 416 / 800
    uint32_t max_supp_deg;// 6 (K=1024) or 5 (K=4096/16384)
};

bool get_pc_params(uint32_t k, PcParams* out) noexcept;

// Derived HKDF-SipHash keys for a (profile, K, session_epoch, attempt, code_seed) session.
struct PcPrfKeys {
    uint64_t sup_k0, sup_k1;
    uint64_t chk_k0, chk_k1;
    uint64_t tag_k0, tag_k1;
    bool use_ref_shake128;
};

// Exact portable bit helpers (ZERO tzcnt/lzcnt/popcnt in BASELINE TUs).
uint32_t portable_ctz64(uint64_t x) noexcept;
uint32_t portable_bit_length64(uint64_t x) noexcept;
uint32_t portable_popcount32(uint32_t x) noexcept;
uint32_t portable_popcount64(uint64_t x) noexcept;

// Cryptographic PRF primitives (v2_fountain_prf.cpp, ISA BASELINE).
uint64_t siphash24_u64(uint64_t k0, uint64_t k1, uint64_t msg_le) noexcept;
uint64_t siphash24_bytes(uint64_t k0, uint64_t k1, const uint8_t* data, size_t len) noexcept;
void sha256_hash(const uint8_t* data, size_t len, uint8_t out[32]) noexcept;
void hkdf_sha256_expand_16(const uint8_t salt[32],
                           const uint8_t ikm[32],
                           const uint8_t* info,
                           size_t info_len,
                           uint8_t out_okm[16]) noexcept;
void shake128_digest(const uint8_t* input, size_t input_len, uint8_t* out, size_t out_len) noexcept;

void derive_pc_prf_keys(const Options& opts, PcPrfKeys* out) noexcept;

// Frozen support(K, id) sampler:
//   - Production (use_ref_shake128 == false): 16-attempt (retry 0..15) fixed-selector
//     HKDF+SipHash-2-4 + whole-group Lemire rejection + Floyd sampling.
//   - Reference (use_ref_shake128 == true): canonical SHAKE128 reference sampler.
// Returns kStatusOk on success (writes *out_deg in {5, 6} and out_cols[0..*out_deg-1]),
// or kStatusInternalError if all 16 attempts reject.
int32_t sample_pc_support(const PcParams& pm,
                          const PcPrfKeys& keys,
                          uint32_t pkt_id,
                          uint16_t out_cols[6],
                          uint8_t* out_deg,
                          uint32_t* out_retry_used = nullptr) noexcept;

// Batched production support sampler using kt->siphash24_batch (8-way AVX-512 / 4-way AVX2).
// If pkt_ids == nullptr, samples sequential IDs [id_base .. id_base + count - 1].
// Writes stride = pm.max_supp_deg uint16_t entries per packet (sentinel 0xFFFFu in slot 5 when deg == 5 and max == 6).
int32_t sample_pc_support_batch(const PcParams& pm,
                                const PcPrfKeys& keys,
                                const V2FountainKernelTable& kt,
                                const uint32_t* pkt_ids,
                                uint32_t id_base,
                                size_t count,
                                uint16_t* out_supp) noexcept;

// Fast precode + tag builder using kt->siphash24_batch (bit-identical to build_pc_precode_and_tags).
int32_t build_pc_precode_and_tags_kt(const PcParams& pm,
                                     const PcPrfKeys& keys,
                                     const V2FountainKernelTable& kt,
                                     uint32_t* precode_offsets,
                                     uint16_t* precode_cols,
                                     uint32_t* out_nnz,
                                     uint16_t* tag_coords_latin,
                                     uint8_t* tag_coords_triple,
                                     Tag96* tag_R,
                                     void* scratch,
                                     size_t scratch_bytes) noexcept;

// Deterministic sparse precode CSR + compact Latin/Triple tag table generation.
// Caller supplies pre-allocated buffers inside workspace:
//   - precode_offsets[s + 1]
//   - precode_cols[max_precode_nnz] (max_precode_nnz = (c0 + c1) * n)
//   - tag_coords_u16[n] (when tag_dim == 2) OR tag_coords_u8[3 * n] (when tag_dim == 3)
//   - tag_R[3 * tag_m]
// Returns exact nnz written to precode_cols via *out_nnz.
int32_t build_pc_precode_and_tags(const PcParams& pm,
                                  const PcPrfKeys& keys,
                                  uint32_t* precode_offsets,
                                  uint16_t* precode_cols,
                                  uint32_t* out_nnz,
                                  uint16_t* tag_coords_latin,
                                  uint8_t* tag_coords_triple,
                                  Tag96* tag_R,
                                  void* scratch,
                                  size_t scratch_bytes) noexcept;

// Required scratch bytes for build_pc_precode_and_tags (strictly bounded, reused immediately).
size_t build_pc_precode_scratch_bytes(const PcParams& pm) noexcept;

// Evaluate original column tag T[col] in O(1) (3 XORs from tag_R).
Tag96 eval_original_tag(const PcParams& pm,
                        uint32_t col,
                        const uint16_t* tag_coords_latin,
                        const uint8_t* tag_coords_triple,
                        const Tag96* tag_R) noexcept;

// ============================================================================
// GF(2^64) Scalar Arithmetic & Compiled Krylov Pencil Schedule (<= 2,432 B)
// ============================================================================

inline constexpr uint64_t kGf64Poly = 0x1Bu;

uint64_t gf64_mul_scalar(uint64_t a, uint64_t b) noexcept;
uint64_t gf64_inv_scalar(uint64_t a) noexcept;

// Compile h_rows x f_cols pencil (A_rows + theta * B_rows) into schedule.
// Returns true iff pencil has full column rank f_cols over GF(2^64).
bool compile_pencil_schedule(const uint64_t* A_rows,
                             const uint64_t* B_rows,
                             uint32_t h_rows,
                             uint32_t f_cols,
                             PencilSchedule* out) noexcept;

// Pack a compiled PencilSchedule + (orig_A, orig_B) into stack-resident 8x8 GFNI panels.
void pack_pencil_gfni_panels(const PencilSchedule& sched,
                             const uint64_t* orig_A,
                             const uint64_t* orig_B,
                             PencilGfniPanels* out) noexcept;

// Execute compiled schedule on h_rows x 64-byte RHS strips -> f_cols x 64-byte solution strips.
// Verifies ALL h_rows equations against (orig_A, orig_B) (including unused heavy equations when f < h).
// Returns true iff consistent across all 8 GF(2^64) lanes of all h_rows.
// scratch64 must hold at least (2 * h_rows + 2) * 64 B (64 B-aligned).
bool execute_pencil_schedule_64(const PencilSchedule& sched,
                                const uint64_t* orig_A,
                                const uint64_t* orig_B,
                                const V2FountainKernelTable& kt,
                                const uint8_t* rhs_h_x64,
                                uint8_t* out_x_f_x64,
                                uint8_t* scratch64) noexcept;

// ============================================================================
// Core Internal Entry Points (Independent of serval_c.h typedef visibility)
// ============================================================================

struct PcDecodeDiagnostics {
    uint32_t u;
    uint32_t rank_r;
    uint32_t free_f;
    uint32_t pencil_core_dim;
    uint32_t pencil_num_chains;
    uint32_t pencil_total_shifts;
    size_t   workspace_used_bytes;
};

int32_t pc_config_default_internal(Options* out_opts, uint32_t profile) noexcept;
int32_t pc_workspace_bytes_internal(const Options& opts,
                                    size_t* out_bytes,
                                    const void* caller_opts = nullptr) noexcept;

int32_t pc_encode_block_internal(const Options& opts,
                                 const uint8_t* const* src_ptrs,
                                 const uint32_t* repair_ids,
                                 uint8_t* const* out_repairs,
                                 size_t repair_count,
                                 void* workspace,
                                 size_t workspace_bytes,
                                 const void* caller_opts = nullptr) noexcept;

int32_t pc_decode_block_internal(const Options& opts,
                                 const uint32_t* pkt_ids,
                                 uint8_t* const* pkt_slots,
                                 size_t pkt_count,
                                 uint8_t* const* out_sources,
                                 void* workspace,
                                 size_t workspace_bytes,
                                 PcDecodeDiagnostics* opt_diag = nullptr,
                                 const void* caller_opts = nullptr) noexcept;

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
// Verification-only symbolic peeling & compiled systematic plan footprint helpers.
// Strictly compiled out of production (-DBUILD_TESTING=OFF) libraries.
int32_t pc_peel_only_for_verify(const Options& opts,
                                const uint32_t* pkt_ids,
                                size_t pkt_count,
                                uint32_t* out_u,
                                uint32_t* out_rank,
                                uint32_t* out_free,
                                bool* out_full_rank,
                                void* workspace,
                                size_t workspace_bytes) noexcept;

int32_t pc_measure_compiled_systematic_plan_bytes(const Options& opts,
                                                  void* workspace,
                                                  size_t workspace_bytes,
                                                  size_t* out_plan_bytes) noexcept;

// S-4b BLOCK_P32 reference Mhash & compiled plan footprint test hooks.
int32_t p32_verify_ref_mhash_for_verify(uint32_t k,
                                        uint32_t isa,
                                        char out_mhash_hex[25],
                                        bool* out_hot_eq_ref,
                                        size_t* out_plan_bytes,
                                        void* workspace,
                                        size_t workspace_bytes) noexcept;
#endif

// S-4b BLOCK_P32 (profile = 4, h = 32) internal entry points (v2_fountain_p32.cpp).
bool get_p32_params(uint32_t k, PcParams* out) noexcept;

int32_t p32_workspace_bytes_internal(const Options& opts,
                                     size_t* out_bytes,
                                     const void* caller_opts = nullptr) noexcept;

int32_t p32_encode_block_internal(const Options& opts,
                                  const uint8_t* const* src_ptrs,
                                  const uint32_t* repair_ids,
                                  uint8_t* const* out_repairs,
                                  size_t repair_count,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  const void* caller_opts = nullptr) noexcept;

int32_t p32_decode_block_internal(const Options& opts,
                                  const uint32_t* pkt_ids,
                                  uint8_t* const* pkt_slots,
                                  size_t pkt_count,
                                  uint8_t* const* out_sources,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  PcDecodeDiagnostics* opt_diag = nullptr,
                                  const void* caller_opts = nullptr) noexcept;

// S-5 experimental profiles (101 CAUCHY_SMALL, 102 B32_HEAVY, 103 CAUCHY32_EXACT; v2_fountain_s5.cpp).
int32_t s5_workspace_bytes_internal(const Options& opts,
                                    size_t* out_bytes,
                                    const void* caller_opts = nullptr) noexcept;

int32_t s5_encode_block_internal(const Options& opts,
                                 const uint8_t* const* src_ptrs,
                                 const uint32_t* repair_ids,
                                 uint8_t* const* out_repairs,
                                 size_t repair_count,
                                 void* workspace,
                                 size_t workspace_bytes,
                                 const void* caller_opts = nullptr) noexcept;

int32_t s5_decode_block_internal(const Options& opts,
                                 const uint32_t* pkt_ids,
                                 uint8_t* const* pkt_slots,
                                 size_t pkt_count,
                                 uint8_t* const* out_sources,
                                 void* workspace,
                                 size_t workspace_bytes,
                                 const void* caller_opts = nullptr) noexcept;

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS && \
    defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
bool s5_verify_gf16_gf32_inverses_for_verify() noexcept;
#endif

}  // namespace fountain
}  // namespace v2
}  // namespace serval
