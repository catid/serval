// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Serval v2 Mode-1 Fountain PC6/PC5 (SERVAL_WIRE_V2_BLOCK_PC):
//   - GF(2^64) (0x1B, theta = 2) Krylov companion-chain + singular-B' recursive
//     pencil compiler (exact 2,432 B PencilSchedule, pulled-out theta <= 94 shifts)
//   - Flat-CSR inactivation peeling
//   - M4RI 4-column nibble-sweep RREF over [H | I_q] -> deferred 8x8 GFNI panel compilation
//   - Phase-reusing 64B-aligned bump-arena achieving <= 1.15x RAM at u_cap=192/416/800
//     and <= 1.912 / 12.937 / 139.383 MiB under FULL_SPILL
//   - Atomic Phase-1 preflight + protected-systematic in-place borrow/alias engine
//   - C99 ABI bridge (serval::v2::fountain::{config_default,workspace_bytes,encode_block,decode_block})
//
// Pure-baseline TU: ZERO SIMD intrinsics, ZERO tzcnt/lzcnt/popcnt, ZERO heap, ZERO .init_array.

#include "internal/v2_fountain/v2_fountain_api.hpp"
#include "internal/v2_fountain/v2_fountain_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

namespace serval {
namespace v2 {
namespace fountain {

#if defined(SERVAL_V2_ISA_AUTO)
static_assert(sizeof(Options) == sizeof(serval_v2_options_t), "Options size mismatch");
static_assert(kV2IsaAuto == SERVAL_V2_ISA_AUTO, "ISA_AUTO mismatch");
static_assert(kStatusOk == SERVAL_STATUS_OK, "status Ok mismatch");
static_assert(kStatusNeedMorePackets == SERVAL_STATUS_NEED_MORE_PACKETS, "status NeedMore mismatch");
static_assert(kStatusDependentRepair == SERVAL_STATUS_DEPENDENT_REPAIR, "status Dep mismatch");
static_assert(kStatusNeedDrain == SERVAL_STATUS_NEED_DRAIN, "status Drain mismatch");
static_assert(kStatusInvalidArgument == SERVAL_STATUS_INVALID_ARGUMENT, "status InvArg mismatch");
static_assert(kStatusInvalidSize == SERVAL_STATUS_INVALID_SIZE, "status InvSize mismatch");
static_assert(kStatusBadAlignment == SERVAL_STATUS_BAD_ALIGNMENT, "status BadAlign mismatch");
static_assert(kStatusWorkspaceTooSmall == SERVAL_STATUS_WORKSPACE_TOO_SMALL, "status WsSmall mismatch");
static_assert(kStatusCapacityExceeded == SERVAL_STATUS_CAPACITY_EXCEEDED, "status CapExc mismatch");
static_assert(kStatusDuplicatePacket == SERVAL_STATUS_DUPLICATE_PACKET, "status Dup mismatch");
static_assert(kStatusUnsupported == SERVAL_STATUS_UNSUPPORTED, "status Unsup mismatch");
static_assert(kStatusInternalError == SERVAL_STATUS_INTERNAL_ERROR, "status IntErr mismatch");
static_assert(kStatusInconsistentEquation == SERVAL_STATUS_INCONSISTENT_EQUATION, "status Incons mismatch");
static_assert(kProfileBlockPc == SERVAL_WIRE_V2_BLOCK_PC, "profile BlockPc mismatch");
static_assert(kProfileBlockP32 == SERVAL_WIRE_V2_BLOCK_P32, "profile BlockP32 mismatch");
static_assert(kFlagBorrowSource == SERVAL_V2_FLAG_BORROW_SOURCE, "flag BorrowSource mismatch");
static_assert(kFlagBorrowRepair == SERVAL_V2_FLAG_BORROW_REPAIR, "flag BorrowRepair mismatch");
static_assert(kFlagRefShake128 == SERVAL_V2_FLAG_REF_SHAKE128, "flag RefShake mismatch");
static_assert(kFlagFullSpill == SERVAL_V2_FLAG_FULL_SPILL, "flag FullSpill mismatch");
#endif

namespace {

inline constexpr uint64_t kMask48 = (uint64_t{1u} << 48u) - 1u;

[[nodiscard]] inline size_t align_up_64(size_t v) noexcept {
    return (v + 63u) & ~size_t{63u};
}

[[nodiscard]] inline bool is_aligned_64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

[[nodiscard]] inline bool checked_mul_sz(size_t a, size_t b, size_t* out) noexcept {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

[[nodiscard]] inline bool checked_add_sz(size_t a, size_t b, size_t* out) noexcept {
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
    return true;
}

[[nodiscard]] inline bool span_valid(const void* ptr, size_t len) noexcept {
    if (len == 0u) return true;
    if (ptr == nullptr) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
    return lo <= (UINTPTR_MAX - len);
}

[[nodiscard]] inline bool ranges_overlap(const void* a, size_t a_len,
                                         const void* b, size_t b_len) noexcept {
    if (a_len == 0u || b_len == 0u) return false;
    const uintptr_t a_lo = reinterpret_cast<uintptr_t>(a);
    const uintptr_t a_hi = a_lo + a_len;
    const uintptr_t b_lo = reinterpret_cast<uintptr_t>(b);
    const uintptr_t b_hi = b_lo + b_len;
    return (a_lo < b_hi) && (b_lo < a_hi);
}

// Simple 64B-aligned bump allocator over caller workspace (tracks high-water mark).
struct BumpArena {
    uint8_t* base = nullptr;
    size_t   cap  = 0u;
    size_t   pos  = 0u;
    size_t   peak = 0u;

    void init(void* ws, size_t ws_bytes) noexcept {
        base = static_cast<uint8_t*>(ws);
        cap  = ws_bytes;
        pos  = 0u;
        peak = 0u;
    }

    size_t mark() const noexcept { return pos; }

    void rewind(size_t m) noexcept { pos = m; }

    void* alloc_bytes(size_t bytes) noexcept {
        if (pos > SIZE_MAX - 63u || bytes > SIZE_MAX - 63u) {
            return nullptr;
        }
        const size_t aligned_pos = align_up_64(pos);
        const size_t aligned_sz  = align_up_64(bytes);
        if (aligned_pos > cap || aligned_sz > cap - aligned_pos) {
            return nullptr;
        }
        void* p = base + aligned_pos;
        pos = aligned_pos + aligned_sz;
        if (pos > peak) peak = pos;
        return p;
    }

    template <typename T>
    T* alloc(size_t count) noexcept {
        static_assert(!std::is_const_v<T> &&
                          std::is_trivially_default_constructible_v<T> &&
                          std::is_trivially_destructible_v<T>,
                      "BumpArena::alloc requires trivial non-const types");
        size_t bytes = 0u;
        if (!checked_mul_sz(count, sizeof(T), &bytes)) return nullptr;
        void* raw = alloc_bytes(bytes);
        if (raw == nullptr) return nullptr;
        if (count == 0u) return static_cast<T*>(raw);
        return ::new (raw) T[count];
    }
};

inline bool reserved_all_zero(const uint8_t reserved[32]) noexcept {
    uint8_t acc = 0u;
    for (size_t i = 0u; i < 32u; ++i) {
        acc |= reserved[i];
    }
    return acc == 0u;
}

inline uint32_t resolve_effective_u_cap(const Options& opts, const PcParams& pm) noexcept {
    if ((opts.flags & kFlagFullSpill) != 0u) {
        return pm.n;
    }
    return (opts.u_cap == 0u) ? pm.default_ucap : opts.u_cap;
}

inline bool is_borrowing_mode(const Options& opts) noexcept {
    const uint32_t both = kFlagBorrowSource | kFlagBorrowRepair;
    return (opts.flags & both) == both;
}

// Validate Options for BLOCK_PC (Wave-1 S-4a). Returns kStatusOk or error code.
int32_t validate_pc_options(const Options& opts,
                            uint32_t required_role,
                            PcParams* out_pm,
                            size_t* out_row_bytes,
                            const V2FountainKernelTable** out_kt) noexcept {
    if (opts.struct_size != kV2OptionsSize) {
        return kStatusInvalidArgument;
    }
#if defined(SERVAL_C_ABI_VERSION)
    if (opts.abi_version != SERVAL_C_ABI_VERSION) {
        return kStatusInvalidArgument;
    }
#endif
    if (!reserved_all_zero(opts.reserved)) {
        return kStatusInvalidArgument;
    }
    if (opts.profile == kProfileV1) {
        return kStatusInvalidArgument;
    }
    if (opts.profile == kProfileBlockP32) {
        // Cycle-1 S-4b (P32)
        return kStatusUnsupported;
    }
    if (opts.profile == kProfileBlockCauchySmall ||
        opts.profile == kProfileBlockB32Heavy ||
        opts.profile == kProfileBlockCauchy32) {
        // Cycle-1 S-5 experimental profiles
        return kStatusUnsupported;
    }
    if (opts.profile != kProfileBlockPc) {
        return kStatusInvalidArgument;
    }

    // Role checks
    if (opts.role > kRoleDecoder) {
        return kStatusInvalidArgument;
    }
    if (required_role == kRoleEncoder && opts.role == kRoleDecoder) {
        return kStatusInvalidArgument;
    }
    if (required_role == kRoleDecoder && opts.role == kRoleEncoder) {
        return kStatusInvalidArgument;
    }

    // Flags validation: only BORROW_SOURCE | BORROW_REPAIR | REF_SHAKE128 | FULL_SPILL
    const uint32_t allowed_flags =
        kFlagBorrowSource | kFlagBorrowRepair | kFlagRefShake128 | kFlagFullSpill;
    if ((opts.flags & ~allowed_flags) != 0u) {
        return kStatusInvalidArgument;
    }

    // K & coding_law validation
    PcParams pm{};
    if (!get_pc_params(opts.k, &pm)) {
        return kStatusInvalidArgument;
    }
    if (opts.coding_law == kLawDefault) {
        // PC6 @ K=1024, PC5 @ K in {4096, 16384}
    } else if (opts.coding_law == kLawPc5) {
        if (opts.k == 1024u) {
            return kStatusInvalidArgument;
        }
    } else {
        return kStatusInvalidArgument;
    }

    // Attempt range 0..15
    if (opts.attempt > 15u) {
        return kStatusInvalidArgument;
    }

    // packet_bytes >= 8 && multiple of 8 (GF(2^64) lane alignment); stripe_group_count in 1..32
    if (opts.packet_bytes < 8u || (opts.packet_bytes & 7u) != 0u) {
        return kStatusInvalidSize;
    }
    if (opts.stripe_group_count < 1u || opts.stripe_group_count > 32u) {
        return kStatusInvalidArgument;
    }
    size_t row_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(opts.stripe_group_count),
                        static_cast<size_t>(opts.packet_bytes),
                        &row_bytes)) {
        return kStatusInvalidSize;
    }

    // u_cap bounds check (0 -> auto default_ucap; otherwise must be in [h, n])
    if (opts.u_cap != 0u) {
        if (opts.u_cap < pm.h || opts.u_cap > pm.n) {
            return kStatusInvalidArgument;
        }
    }

    // ISA selection check
    if (opts.isa != kV2IsaAuto && opts.isa > 7u) {
        return kStatusInvalidArgument;
    }
    const V2FountainKernelTable* kt = select_v2_fountain_kernels(opts.isa);
    if (kt == nullptr) {
        return kStatusUnsupported;
    }

    if (out_pm != nullptr) *out_pm = pm;
    if (out_row_bytes != nullptr) *out_row_bytes = row_bytes;
    if (out_kt != nullptr) *out_kt = kt;
    return kStatusOk;
}

// ============================================================================
// Exact Phase-Reusing Workspace Budget Computation
// ============================================================================

struct PcArenaLayout {
    size_t prefix_bytes;
    size_t panels_bytes;
    size_t phase0_bytes;  // precode + tag build scratch
    size_t phase1_bytes;  // flat-CSR peeling + pointer-sort overlap check
    size_t phase2_bytes;  // deferred-panel H_aug + max(F, M4RI, Q_tmp + Y_tmp)
    size_t phase3_bytes;  // persistent panels + TT[n]
    size_t phase4_bytes;  // persistent panels + striped 64B payload execution
    size_t staging_bytes; // (K+2) * row_bytes when non-borrowing decoder
    size_t total_bytes;
};

bool compute_pc_arena_layout(const PcParams& pm,
                             uint32_t eff_u_cap,
                             size_t row_bytes,
                             bool need_staging,
                             PcArenaLayout* out) noexcept {
    const size_t n = pm.n;
    const size_t s = pm.s;
    const size_t k = pm.k;
    const size_t k_plus_2 = k + 2u;
    const size_t m_max = k_plus_2 + s;
    const size_t max_precode_nnz = static_cast<size_t>(pm.c0 + pm.c1) * n;
    const size_t max_supp_deg = pm.max_supp_deg;
    const size_t e_max = max_supp_deg * k_plus_2 + max_precode_nnz;

    // Persistent Prefix (Plan + State)
    size_t prefix = 0u;
    prefix += align_up_64((s + 1u) * sizeof(uint32_t));                 // precode_offsets
    prefix += align_up_64(max_precode_nnz * sizeof(uint16_t));          // precode_cols
    if (pm.tag_dim == 2u) {
        prefix += align_up_64(n * sizeof(uint16_t));                    // tag_coords_latin
    } else {
        prefix += align_up_64(3u * n * sizeof(uint8_t));                // tag_coords_triple
    }
    prefix += align_up_64(3u * static_cast<size_t>(pm.tag_m) * sizeof(Tag96)); // tag_R
    prefix += align_up_64(k_plus_2 * max_supp_deg * sizeof(uint16_t));  // rx_supp
    prefix += align_up_64(k_plus_2 * sizeof(uint8_t));                  // rx_deg
    prefix += align_up_64(n * sizeof(uint16_t));                        // C[n]
    prefix += align_up_64(m_max * sizeof(uint16_t));                    // O[m_max]
    prefix += align_up_64(static_cast<size_t>(eff_u_cap) * sizeof(uint16_t)); // piv_cols
    prefix += align_up_64(48u * sizeof(uint16_t));                      // free_cols
    prefix += align_up_64(((k + 7u) / 8u) * sizeof(uint8_t));           // sys_present_bits
    prefix += align_up_64(k_plus_2 * sizeof(uint16_t));                 // slot_assign / sys_to_slot

    // Persistent PackedPanels (deferred until AFTER H_aug/F/M4RI complete!)
    const size_t q_max = (eff_u_cap + 2u > pm.h) ? (eff_u_cap + 2u - pm.h) : 0u;
    const size_t u_blk = (eff_u_cap + 7u) / 8u;
    const size_t q_blk = (q_max + 7u) / 8u;
    const size_t m3_blk = (3u * static_cast<size_t>(pm.tag_m) + 7u) / 8u;

    const size_t q_pan_words = ((q_blk + 1u) * q_blk > 0u) ? ((q_blk + 1u) * q_blk) : 1u;
    const size_t y_pan_words = ((u_blk * 6u) > 0u) ? (u_blk * 6u) : 1u;
    const size_t q_pan_bytes = align_up_64(q_pan_words * sizeof(uint64_t));
    const size_t y_pan_bytes = align_up_64(y_pan_words * sizeof(uint64_t));

    size_t panels = 0u;
    panels += q_pan_bytes;                                              // Q_top + Q_bot panels
    panels += y_pan_bytes;                                              // Y panels (r x f)
    panels += align_up_64(sizeof(PencilSchedule));                      // 2,432 B exact
    panels += align_up_64(48u * sizeof(uint64_t));                      // orig_A[48]
    panels += align_up_64(48u * sizeof(uint64_t));                      // orig_B[48]
    panels += align_up_64(((u_blk > 0u) ? (12u * u_blk) : 1u) * sizeof(uint64_t)); // U_p panels
    panels += align_up_64(12u * m3_blk * sizeof(uint64_t));             // R panels (96 x 3m)

    // Phase 0: Precode + tag builder scratch (and pointer overlap sort scratch)
    const size_t sort_scratch = align_up_64(k_plus_2 * 16u) + align_up_64(k * 16u);
    const size_t pre_scratch = build_pc_precode_scratch_bytes(pm);
    const size_t phase0 = (pre_scratch > sort_scratch) ? pre_scratch : sort_scratch;

    // Phase 1: Flat-CSR Peeling
    size_t phase1 = 0u;
    phase1 += align_up_64((n + 1u) * sizeof(uint32_t));                 // col_head
    phase1 += align_up_64(n * sizeof(uint16_t));                        // col_deg
    phase1 += align_up_64(n * sizeof(uint32_t));                        // col_cur
    phase1 += align_up_64(e_max * sizeof(uint16_t));                    // col_rows
    phase1 += align_up_64(m_max * sizeof(uint16_t));                    // row_live_deg
    phase1 += align_up_64(m_max * sizeof(uint16_t));                    // row_live_xor
    phase1 += align_up_64(m_max * sizeof(uint32_t));                    // row_stamp
    phase1 += align_up_64(n * sizeof(int32_t));                         // dsu_parent
    phase1 += align_up_64(n * sizeof(uint8_t));                         // col_active
    phase1 += align_up_64(m_max * sizeof(uint16_t));                    // deg1_stack
    phase1 += align_up_64(n * sizeof(int32_t));                         // dsu_next
    phase1 += align_up_64(n * sizeof(uint16_t));                        // dsu_val

    // Phase 2: Deferred-panel symbolic elimination directly at after_prefix:
    //   2a: H_aug + F
    //   2b: H_aug + M4RI table + is_piv (F freed)
    //   2c: H_aug + Q_tmp + Y_tmp (M4RI freed), then compacted down to after_prefix
    const size_t u_words = (eff_u_cap + 63u) / 64u;
    const size_t q_words = (q_max + 63u) / 64u;
    const size_t row_words = u_words + q_words;
    const size_t h_aug_bytes = align_up_64(q_max * row_words * sizeof(uint64_t));
    const size_t f_bytes = align_up_64(n * u_words * sizeof(uint64_t));
    const size_t m4ri_bytes = align_up_64(16u * row_words * sizeof(uint64_t)) +
                              align_up_64(eff_u_cap * sizeof(uint8_t));
    size_t phase2 = h_aug_bytes + f_bytes;
    if (h_aug_bytes + m4ri_bytes > phase2) phase2 = h_aug_bytes + m4ri_bytes;
    if (h_aug_bytes + q_pan_bytes + y_pan_bytes > phase2) {
        phase2 = h_aug_bytes + q_pan_bytes + y_pan_bytes;
    }

    // Phase 3: Persistent PackedPanels + reverse heavy-tag propagation TT[n]
    const size_t tt_bytes = align_up_64(n * sizeof(Tag96));
    const size_t phase3 = panels + tt_bytes;

    // Phase 4: Striped 64B Payload Execution
    //   - d_stripe[n * 64]
    //   - w_buf[q_blk * 512] (since rank_r <= q <= q_max)
    //   - shared_stage = max(e_buf[q_blk*512], buckets[m3_blk*512], pencil_scratch[98*64])
    //   - ab_buf[12 * 512] reused as: chk_buf (512 B) during Q_bot*e -> [A_part; B_part] (96*64)
    //     -> r_H in-place in ab_buf[0..48*64) & I_f in-place in ab_buf[48*64..96*64)
    const size_t d_stripe_bytes = align_up_64(n * 64u);
    const size_t w_buf_bytes = align_up_64(((q_blk > 1u) ? q_blk : 1u) * 512u);
    const size_t e_buf_bytes = align_up_64(((q_blk > 1u) ? q_blk : 1u) * 512u);
    const size_t buckets_bytes = align_up_64(m3_blk * 512u);
    const size_t pencil_scr_bytes = align_up_64((2u * 48u + 2u) * 64u); // 6,272 B
    size_t shared_stage = e_buf_bytes;
    if (buckets_bytes > shared_stage) shared_stage = buckets_bytes;
    if (pencil_scr_bytes > shared_stage) shared_stage = pencil_scr_bytes;
    const size_t ab_buf_bytes = align_up_64(12u * 512u);
    const size_t phase4 = panels + d_stripe_bytes + w_buf_bytes + shared_stage + ab_buf_bytes;

    size_t max_phase = phase0;
    if (phase1 > max_phase) max_phase = phase1;
    if (phase2 > max_phase) max_phase = phase2;
    if (phase3 > max_phase) max_phase = phase3;
    if (phase4 > max_phase) max_phase = phase4;

    size_t staging = 0u;
    if (need_staging) {
        if (!checked_mul_sz(k_plus_2, row_bytes, &staging)) {
            return false;
        }
    }

    size_t total = 0u;
    if (!checked_add_sz(prefix, max_phase, &total)) return false;
    if (!checked_add_sz(total, staging, &total)) return false;
    if (total > SIZE_MAX - 63u) return false;
    total = align_up_64(total);

    out->prefix_bytes  = prefix;
    out->panels_bytes  = panels;
    out->phase0_bytes  = phase0;
    out->phase1_bytes  = phase1;
    out->phase2_bytes  = phase2;
    out->phase3_bytes  = phase3;
    out->phase4_bytes  = phase4;
    out->staging_bytes = staging;
    out->total_bytes   = total;
    return true;
}

// ============================================================================
// In-Place Heapsort for O(N log N) Pointer Overlap & Aliasing Preflight
// ============================================================================

struct AddrEntry {
    uintptr_t lo;
    uint32_t  idx;
    uint32_t  pad;
};

void heapsort_addr_entries(AddrEntry* a, size_t n) noexcept {
    if (n < 2u) return;
    auto sift_down = [&](size_t root, size_t end) noexcept {
        while (root * 2u + 1u < end) {
            size_t child = root * 2u + 1u;
            if (child + 1u < end && a[child].lo < a[child + 1u].lo) {
                ++child;
            }
            if (a[root].lo < a[child].lo) {
                const AddrEntry tmp = a[root];
                a[root] = a[child];
                a[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    };
    for (size_t start = n / 2u; start > 0u; --start) {
        sift_down(start - 1u, n);
    }
    for (size_t end = n; end > 1u; --end) {
        const AddrEntry tmp = a[0];
        a[0] = a[end - 1u];
        a[end - 1u] = tmp;
        sift_down(0u, end - 1u);
    }
}

// ============================================================================
// Flat-CSR Inactivation Peeling
// ============================================================================

struct PeelInput {
    const PcParams* pm;
    const uint16_t* rx_supp;      // [pkt_count * max_supp_deg]
    const uint8_t*  rx_deg;       // [pkt_count]
    uint32_t        pkt_count;
    const uint32_t* pre_offsets;  // [s + 1]
    const uint16_t* pre_cols;     // [pre_nnz]
};

inline void get_row_cols(const PeelInput& in,
                         uint32_t row,
                         const uint16_t** out_ptr,
                         uint32_t* out_len) noexcept {
    if (row < in.pkt_count) {
        *out_ptr = in.rx_supp + static_cast<size_t>(row) * in.pm->max_supp_deg;
        *out_len = in.rx_deg[row];
    } else {
        const uint32_t pr = row - in.pkt_count;
        const uint32_t beg = in.pre_offsets[pr];
        const uint32_t end = in.pre_offsets[pr + 1u];
        *out_ptr = in.pre_cols + beg;
        *out_len = end - beg;
    }
}

// Executes inactivation peeling into C[0..n-1], O[0..M-1], *out_u.
bool run_inactivation_peel(const PeelInput& in,
                           uint16_t* C_out,
                           uint16_t* O_out,
                           uint32_t* out_u,
                           BumpArena* arena) noexcept {
    const PcParams& pm = *in.pm;
    const uint32_t n = pm.n;
    const uint32_t M = in.pkt_count + pm.s;
    const uint32_t pre_nnz = in.pre_offsets[pm.s];

    const size_t mark = arena->mark();
    uint32_t* col_head     = arena->alloc<uint32_t>(static_cast<size_t>(n) + 1u);
    uint16_t* orig_col_deg = arena->alloc<uint16_t>(n);
    uint32_t* col_cur      = arena->alloc<uint32_t>(n);
    uint16_t* row_live_deg = arena->alloc<uint16_t>(M);
    uint16_t* row_live_xor = arena->alloc<uint16_t>(M);
    uint32_t* row_stamp    = arena->alloc<uint32_t>(M);
    int32_t*  dsu_parent   = arena->alloc<int32_t>(n);
    uint8_t*  col_active   = arena->alloc<uint8_t>(n);
    uint16_t* deg1_stack   = arena->alloc<uint16_t>(M);
    int32_t*  dsu_next     = arena->alloc<int32_t>(n);
    uint16_t* dsu_val      = arena->alloc<uint16_t>(n);

    // Count exact edges E
    size_t total_edges = pre_nnz;
    for (uint32_t r = 0u; r < in.pkt_count; ++r) {
        total_edges += in.rx_deg[r];
    }
    uint16_t* col_rows = arena->alloc<uint16_t>(total_edges > 0u ? total_edges : 1u);
    if (col_head == nullptr || orig_col_deg == nullptr || col_cur == nullptr ||
        row_live_deg == nullptr || row_live_xor == nullptr || row_stamp == nullptr ||
        dsu_parent == nullptr || col_active == nullptr || deg1_stack == nullptr ||
        dsu_next == nullptr || dsu_val == nullptr || col_rows == nullptr) {
        arena->rewind(mark);
        return false;
    }

    std::memset(orig_col_deg, 0, static_cast<size_t>(n) * sizeof(uint16_t));

    // Pass 1: count column degrees and initialize row degrees / live XORs
    uint32_t deg1_top = 0u;
    uint32_t stamp_ctr = 0u;
    for (uint32_t r = 0u; r < M; ++r) {
        const uint16_t* cols = nullptr;
        uint32_t len = 0u;
        get_row_cols(in, r, &cols, &len);
        row_live_deg[r] = static_cast<uint16_t>(len);
        uint16_t xr = 0u;
        for (uint32_t j = 0u; j < len; ++j) {
            const uint16_t v = cols[j];
            orig_col_deg[v] = static_cast<uint16_t>(orig_col_deg[v] + 1u);
            xr = static_cast<uint16_t>(xr ^ v);
        }
        row_live_xor[r] = xr;
        row_stamp[r] = ++stamp_ctr;
        if (len == 1u) {
            deg1_stack[deg1_top++] = static_cast<uint16_t>(r);
        }
    }

    uint32_t offset = 0u;
    for (uint32_t v = 0u; v < n; ++v) {
        col_head[v] = offset;
        col_cur[v] = offset;
        offset += orig_col_deg[v];
        dsu_parent[v] = -1;
        col_active[v] = 1u;
    }
    col_head[n] = offset;

    // Pass 2: fill column-to-row CSR in exact row order 0..M-1
    for (uint32_t r = 0u; r < M; ++r) {
        const uint16_t* cols = nullptr;
        uint32_t len = 0u;
        get_row_cols(in, r, &cols, &len);
        for (uint32_t j = 0u; j < len; ++j) {
            const uint16_t v = cols[j];
            col_rows[col_cur[v]++] = static_cast<uint16_t>(r);
        }
    }

    int32_t bucket_head[24];
    for (uint32_t h = 0u; h < 24u; ++h) bucket_head[h] = -1;
    uint32_t dsu_pool_top = 0u;
    uint32_t peak = 0u;

    auto leader = [&](uint32_t v) noexcept -> uint32_t {
        while (dsu_parent[v] >= 0) {
            const int32_t p = dsu_parent[v];
            if (dsu_parent[p] >= 0) {
                dsu_parent[v] = dsu_parent[p];
            }
            v = static_cast<uint32_t>(dsu_parent[v]);
        }
        return v;
    };

    auto kill_col = [&](uint32_t v) noexcept {
        col_active[v] = 0u;
        const uint32_t beg = col_head[v];
        const uint32_t end = col_head[v + 1u];
        for (uint32_t idx = beg; idx < end; ++idx) {
            const uint32_t r = col_rows[idx];
            const uint16_t d = row_live_deg[r];
            if (d == 0u || d == 0xFFFFu) continue;  // 0xFFFFu marks pivoted (-1)
            const uint16_t nd = static_cast<uint16_t>(d - 1u);
            row_live_deg[r] = nd;
            row_live_xor[r] = static_cast<uint16_t>(row_live_xor[r] ^ v);
            if (nd != 0u) {
                row_stamp[r] = ++stamp_ctr;
                if (nd == 1u) {
                    deg1_stack[deg1_top++] = static_cast<uint16_t>(r);
                } else if (nd == 2u) {
                    // Find first live variable in row r; second is row_live_xor[r] ^ a!
                    const uint16_t* rcols = nullptr;
                    uint32_t rlen = 0u;
                    get_row_cols(in, r, &rcols, &rlen);
                    uint32_t a = 0u;
                    for (uint32_t t = 0u; t < rlen; ++t) {
                        if (col_active[rcols[t]] != 0u) {
                            a = rcols[t];
                            break;
                        }
                    }
                    const uint32_t b = static_cast<uint32_t>(row_live_xor[r] ^ a);
                    uint32_t ra = leader(a);
                    uint32_t rb = leader(b);
                    if (ra != rb) {
                        if (dsu_parent[ra] > dsu_parent[rb]) {
                            const uint32_t tmp = ra; ra = rb; rb = tmp;
                        }
                        dsu_parent[ra] += dsu_parent[rb];
                        dsu_parent[rb] = static_cast<int32_t>(ra);
                        const uint32_t comp_sz = static_cast<uint32_t>(-dsu_parent[ra]);
                        const uint32_t h = portable_bit_length64(comp_sz);
                        const uint32_t node = dsu_pool_top++;
                        dsu_val[node] = static_cast<uint16_t>(ra);
                        dsu_next[node] = bucket_head[h];
                        bucket_head[h] = static_cast<int32_t>(node);
                        if (h > peak) peak = h;
                    }
                }
            }
        }
    };

    // Store Inact in reverse from end of C_out and reverse it at the end (0 extra memory).
    uint32_t piv_cnt = 0u;
    uint32_t inact_cnt = 0u;
    auto push_inact = [&](uint16_t v) noexcept {
        C_out[n - 1u - inact_cnt] = v;
        ++inact_cnt;
    };

    // 1. Kill permanent columns [n - p .. n - 1] in increasing order
    for (uint32_t v = n - pm.p; v < n; ++v) {
        kill_col(v);
        push_inact(static_cast<uint16_t>(v));
    }

    // 2. Main peeling loop
    for (;;) {
        // (a) Degree-1 ripple stack (LIFO)
        bool found_deg1 = false;
        while (deg1_top > 0u) {
            const uint32_t r = deg1_stack[--deg1_top];
            if (row_live_deg[r] != 1u) continue;
            const uint16_t piv_col = row_live_xor[r];
            row_live_deg[r] = 0xFFFFu;  // mark pivoted (-1)
            kill_col(piv_col);
            C_out[piv_cnt] = piv_col;
            O_out[piv_cnt] = static_cast<uint16_t>(r);
            ++piv_cnt;
            found_deg1 = true;
            break;
        }
        if (found_deg1) continue;

        // (b) Largest DSU component leader inactivation
        bool did_dsu = false;
        while (peak > 0u) {
            const int32_t node = bucket_head[peak];
            if (node < 0) {
                --peak;
                continue;
            }
            bucket_head[peak] = dsu_next[node];
            const uint16_t v = dsu_val[node];
            if (col_active[v] == 0u || dsu_parent[v] >= 0) continue;
            push_inact(v);
            kill_col(v);
            did_dsu = true;
            break;
        }
        if (did_dsu) continue;

        // (c) Minimum live degree >= 2, newest-transition tie-break (exact LIFO queue[j] match)
        uint16_t best_deg = 0xFFFFu;
        uint32_t best_stamp = 0u;
        uint32_t best_row = M;
        for (uint32_t r = 0u; r < M; ++r) {
            const uint16_t d = row_live_deg[r];
            if (d == 0u || d == 0xFFFFu) continue;
            if (d < best_deg || (d == best_deg && row_stamp[r] > best_stamp)) {
                best_deg = d;
                best_stamp = row_stamp[r];
                best_row = r;
            }
        }
        if (best_row == M) break;  // All rows exhausted!

        // Collect live variables U in row order and stable-sort by orig_col_deg ascending.
        // Reuse col_cur as uint32_t* (dead after Pass 2, capacity n >= rlen, zero type-punning).
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        get_row_cols(in, best_row, &rcols, &rlen);
        uint32_t* U = col_cur;
        uint32_t u_len = 0u;
        for (uint32_t t = 0u; t < rlen; ++t) {
            const uint16_t v = rcols[t];
            if (col_active[v] != 0u) {
                U[u_len++] = static_cast<uint32_t>(v);
            }
        }
        // Stable insertion sort by orig_col_deg[v] ascending
        for (uint32_t a = 1u; a < u_len; ++a) {
            const uint32_t key = U[a];
            const uint16_t key_deg = orig_col_deg[key];
            uint32_t b = a;
            while (b > 0u && orig_col_deg[U[b - 1u]] > key_deg) {
                U[b] = U[b - 1u];
                --b;
            }
            U[b] = key;
        }
        row_live_deg[best_row] = 0xFFFFu;
        // Kill U[1:] first, then U[0]
        for (uint32_t t = 1u; t < u_len; ++t) {
            kill_col(U[t]);
        }
        kill_col(U[0]);
        for (uint32_t t = 1u; t < u_len; ++t) {
            push_inact(static_cast<uint16_t>(U[t]));
        }
        C_out[piv_cnt] = static_cast<uint16_t>(U[0]);
        O_out[piv_cnt] = static_cast<uint16_t>(best_row);
        ++piv_cnt;
    }

    // 3. Remaining isolated active columns -> Inact in increasing index order
    for (uint32_t v = 0u; v < n; ++v) {
        if (col_active[v] != 0u) {
            push_inact(static_cast<uint16_t>(v));
        }
    }

    // Reverse the inactives stored at C_out[piv_cnt .. n-1] so they are in exact insertion order
    for (uint32_t i = 0u; i < inact_cnt / 2u; ++i) {
        const uint16_t tmp = C_out[piv_cnt + i];
        C_out[piv_cnt + i] = C_out[n - 1u - i];
        C_out[n - 1u - i] = tmp;
    }

    // Collect unpivoted residual rows E (row_live_deg == 0) in increasing order into O_out[piv_cnt..]
    uint32_t e_pos = piv_cnt;
    for (uint32_t r = 0u; r < M; ++r) {
        if (row_live_deg[r] == 0u) {
            O_out[e_pos++] = static_cast<uint16_t>(r);
        }
    }

    *out_u = inact_cnt;
    arena->rewind(mark);
    return (piv_cnt + inact_cnt == n) && (e_pos == M);
}

// ============================================================================
// GF(2^64) Scalar Arithmetic & Krylov Pencil Compiler / Executor
// ============================================================================

inline uint64_t gf64_xt_scalar_local(uint64_t a) noexcept {
    const uint64_t m = 0u - (a >> 63u);
    return (a << 1u) ^ (m & kGf64Poly);
}

inline uint64_t pack_8x8_gfni_block(const uint64_t* rows_words,
                                    size_t row_stride_words,
                                    uint32_t total_rows,
                                    uint32_t total_cols,
                                    uint32_t bi,
                                    uint32_t bj,
                                    uint32_t col_bit_offset) noexcept {
    uint64_t mat = 0u;
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        const uint32_t r = bi * 8u + ri;
        if (r >= total_rows) break;
        const uint64_t* rw = rows_words + static_cast<size_t>(r) * row_stride_words;
        uint8_t mask = 0u;
        for (uint32_t cj = 0u; cj < 8u; ++cj) {
            const uint32_t c = bj * 8u + cj;
            if (c >= total_cols) break;
            const uint32_t bit_idx = col_bit_offset + c;
            if (((rw[bit_idx >> 6u] >> (bit_idx & 63u)) & 1u) != 0u) {
                mask = static_cast<uint8_t>(mask | (uint8_t{1u} << cj));
            }
        }
        mat |= static_cast<uint64_t>(mask) << ((7u - ri) * 8u);
    }
    return mat;
}

}  // namespace

uint64_t gf64_mul_scalar(uint64_t a, uint64_t b) noexcept {
    uint64_t acc = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        const uint64_t m = 0u - (b & 1u);
        acc ^= (a & m);
        a = gf64_xt_scalar_local(a);
        b >>= 1u;
    }
    return acc;
}

uint64_t gf64_inv_scalar(uint64_t a) noexcept {
    if (a == 0u) return 0u;
    // a^(2^64 - 2) via square-and-multiply (bits 1..63 all 1)
    uint64_t p = 1u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (i > 0u) {
            p = gf64_mul_scalar(p, a);
        }
        a = gf64_mul_scalar(a, a);
    }
    return p;
}

bool compile_pencil_schedule(const uint64_t* A_rows,
                             const uint64_t* B_rows,
                             uint32_t h_rows,
                             uint32_t f_cols,
                             PencilSchedule* out) noexcept {
    if (out == nullptr || h_rows == 0u || h_rows > PencilSchedule::kMaxH || f_cols > h_rows) {
        return false;
    }
    std::memset(out, 0, sizeof(*out));
    out->h_rows = static_cast<uint8_t>(h_rows);
    out->f_cols = static_cast<uint8_t>(f_cols);

    if (f_cols == 0u) {
        out->valid = 1u;
        return true;
    }

    uint64_t cur_A[PencilSchedule::kMaxH];
    uint64_t cur_B[PencilSchedule::kMaxH];
    for (uint32_t r = 0u; r < h_rows; ++r) {
        cur_A[r] = A_rows[r];
        cur_B[r] = B_rows[r];
    }

    uint64_t active_rows = (uint64_t{1u} << h_rows) - 1u;
    uint64_t active_cols = (uint64_t{1u} << f_cols) - 1u;
    uint32_t num_rec = 0u;
    uint32_t total_shifts = 0u;

    // Step 1: Iterative singular-B' column-kernel elimination
    for (;;) {
        if (active_cols == 0u) break;

        uint64_t piv_am[PencilSchedule::kMaxH];
        uint64_t piv_bm[PencilSchedule::kMaxH];
        uint64_t piv_vm[PencilSchedule::kMaxH];
        uint8_t  piv_has[PencilSchedule::kMaxH];
        std::memset(piv_has, 0, sizeof(piv_has));

        bool found_null = false;
        uint64_t null_am = 0u;
        uint64_t null_vm = 0u;

        uint64_t c_iter = active_cols;
        while (c_iter != 0u) {
            const uint32_t c = portable_ctz64(c_iter);
            c_iter &= (c_iter - 1u);

            uint64_t am = 0u;
            uint64_t bm = 0u;
            uint64_t r_iter = active_rows;
            while (r_iter != 0u) {
                const uint32_t r = portable_ctz64(r_iter);
                r_iter &= (r_iter - 1u);
                if (((cur_A[r] >> c) & 1u) != 0u) am |= (uint64_t{1u} << r);
                if (((cur_B[r] >> c) & 1u) != 0u) bm |= (uint64_t{1u} << r);
            }
            uint64_t vm = uint64_t{1u} << c;

            while (bm != 0u) {
                const uint32_t lb = portable_bit_length64(bm) - 1u;
                if (piv_has[lb] == 0u) {
                    piv_has[lb] = 1u;
                    piv_am[lb] = am;
                    piv_bm[lb] = bm;
                    piv_vm[lb] = vm;
                    break;
                }
                am ^= piv_am[lb];
                bm ^= piv_bm[lb];
                vm ^= piv_vm[lb];
            }
            if (bm == 0u) {
                found_null = true;
                null_am = am;
                null_vm = vm;
                break;
            }
        }

        if (!found_null) {
            break;  // B_active has full column rank!
        }

        if (null_am == 0u) {
            return false;  // Singular pencil!
        }

        const uint32_t p_row = portable_bit_length64(null_am) - 1u;
        const uint32_t q_col = portable_bit_length64(null_vm) - 1u;
        const uint64_t rem_cols = active_cols ^ (uint64_t{1u} << q_col);
        const uint64_t elim_rows = null_am ^ (uint64_t{1u} << p_row);

        const uint64_t back_A = cur_A[p_row] & rem_cols;
        const uint64_t back_B = cur_B[p_row] & rem_cols;
        if (back_B != 0u) {
            ++total_shifts;  // Pulled-out theta: 1 shift per nonempty recursive B mask!
        }

        out->rec_piv_row[num_rec] = static_cast<uint8_t>(p_row);
        out->row_map[num_rec] = elim_rows;
        out->col_map[num_rec] = null_vm;
        out->upper_A[num_rec] = back_A;
        out->upper_B[num_rec] = back_B;
        ++num_rec;

        uint64_t er = elim_rows;
        while (er != 0u) {
            const uint32_t r = portable_ctz64(er);
            er &= (er - 1u);
            cur_A[r] ^= cur_A[p_row];
            cur_B[r] ^= cur_B[p_row];
        }

        active_rows ^= (uint64_t{1u} << p_row);
        active_cols = rem_cols;
    }

    out->num_rec = static_cast<uint8_t>(num_rec);
    const uint32_t m = f_cols - num_rec;
    out->core_dim = static_cast<uint8_t>(m);

    if (m == 0u) {
        out->num_chains = 0u;
        out->total_shifts = static_cast<uint16_t>(total_shifts);
        out->valid = 1u;
        return true;
    }

    // Step 2: Full-column-rank B_active -> find L_top * B_active = I_m, T = L_top * A_active
    uint8_t core_cols[PencilSchedule::kMaxH];
    uint32_t ci = 0u;
    {
        uint64_t tmp = active_cols;
        while (tmp != 0u) {
            const uint32_t c = portable_ctz64(tmp);
            tmp &= (tmp - 1u);
            core_cols[ci] = static_cast<uint8_t>(c);
            out->core_col_map[ci] = static_cast<uint8_t>(c);
            ++ci;
        }
    }

    uint32_t R_act = 0u;
    uint64_t B_mat[PencilSchedule::kMaxH];
    uint64_t A_mat[PencilSchedule::kMaxH];
    uint64_t inv_L_orig[PencilSchedule::kMaxH];
    {
        uint64_t tmp = active_rows;
        while (tmp != 0u) {
            const uint32_t r = portable_ctz64(tmp);
            tmp &= (tmp - 1u);
            uint64_t am = 0u;
            uint64_t bm = 0u;
            for (uint32_t j = 0u; j < m; ++j) {
                const uint32_t oc = core_cols[j];
                if (((cur_A[r] >> oc) & 1u) != 0u) am |= (uint64_t{1u} << j);
                if (((cur_B[r] >> oc) & 1u) != 0u) bm |= (uint64_t{1u} << j);
            }
            A_mat[R_act] = am;
            B_mat[R_act] = bm;
            inv_L_orig[R_act] = uint64_t{1u} << r;
            ++R_act;
        }
    }

    // Gauss-Jordan on B_mat (R_act x m) to produce top m rows L_top with L_top * B = I_m
    uint64_t B_copy[PencilSchedule::kMaxH];
    for (uint32_t r = 0u; r < R_act; ++r) B_copy[r] = B_mat[r];

    for (uint32_t col = 0u; col < m; ++col) {
        uint32_t piv = R_act;
        for (uint32_t r = col; r < R_act; ++r) {
            if (((B_copy[r] >> col) & 1u) != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == R_act) return false;  // Should be impossible since B has full rank
        if (piv != col) {
            const uint64_t tb = B_copy[col]; B_copy[col] = B_copy[piv]; B_copy[piv] = tb;
            const uint64_t tl = inv_L_orig[col]; inv_L_orig[col] = inv_L_orig[piv]; inv_L_orig[piv] = tl;
        }
        for (uint32_t r = 0u; r < R_act; ++r) {
            if (r != col && ((B_copy[r] >> col) & 1u) != 0u) {
                B_copy[r] ^= B_copy[col];
                inv_L_orig[r] ^= inv_L_orig[col];
            }
        }
    }

    // Map original row index -> A_mat row index to compute T_rows = L_top * A_active
    uint64_t orig_row_A[PencilSchedule::kMaxH];
    std::memset(orig_row_A, 0, sizeof(orig_row_A));
    {
        uint32_t idx = 0u;
        uint64_t tmp = active_rows;
        while (tmp != 0u) {
            const uint32_t r = portable_ctz64(tmp);
            tmp &= (tmp - 1u);
            orig_row_A[r] = A_mat[idx++];
        }
    }

    uint64_t T_rows[PencilSchedule::kMaxH];
    for (uint32_t i = 0u; i < m; ++i) {
        uint64_t tr = 0u;
        uint64_t lm = inv_L_orig[i];
        while (lm != 0u) {
            const uint32_t r = portable_ctz64(lm);
            lm &= (lm - 1u);
            tr ^= orig_row_A[r];
        }
        T_rows[i] = tr;
    }

    // Step 3: Cyclic Krylov decomposition of T_rows (m x m)
    auto mat_vec_f2 = [&](uint64_t v) noexcept -> uint64_t {
        uint64_t res = 0u;
        for (uint32_t r = 0u; r < m; ++r) {
            if ((portable_popcount64(T_rows[r] & v) & 1u) != 0u) {
                res |= (uint64_t{1u} << r);
            }
        }
        return res;
    };

    uint64_t basis[PencilSchedule::kMaxH];
    uint64_t ech_rv[PencilSchedule::kMaxH];
    uint64_t ech_cm[PencilSchedule::kMaxH];
    uint8_t  ech_has[PencilSchedule::kMaxH];
    std::memset(ech_has, 0, sizeof(ech_has));

    auto sift = [&](uint64_t v, uint64_t* out_cm) noexcept -> uint64_t {
        uint64_t cm = 0u;
        uint64_t rem = v;
        while (rem != 0u) {
            const uint32_t lb = portable_bit_length64(rem) - 1u;
            if (ech_has[lb] == 0u) break;
            rem ^= ech_rv[lb];
            cm ^= ech_cm[lb];
        }
        *out_cm = cm;
        return rem;
    };

    uint32_t basis_len = 0u;
    uint32_t num_chains = 0u;
    uint32_t seed_bit = 0u;
    while (basis_len < m) {
        while (seed_bit < m) {
            uint64_t dummy = 0u;
            if (sift(uint64_t{1u} << seed_bit, &dummy) != 0u) break;
            ++seed_bit;
        }
        const uint32_t start = basis_len;
        uint64_t cur = uint64_t{1u} << seed_bit;
        for (;;) {
            uint64_t cm = 0u;
            const uint64_t rem = sift(cur, &cm);
            if (rem == 0u) {
                const uint32_t len = basis_len - start;
                // Evaluate monic char poly p(theta) = theta^len + sum_{j=0}^{len-1} a_j theta^j
                uint64_t p_val = 1u;
                for (uint32_t j = len; j > 0u; --j) {
                    const uint64_t aj = (cm >> (start + j - 1u)) & 1u;
                    p_val = gf64_xt_scalar_local(p_val) ^ aj;
                }
                const uint64_t p_inv = gf64_inv_scalar(p_val);
                out->chains[num_chains].desc =
                    (cm & kMask48) |
                    (static_cast<uint64_t>(start) << 48u) |
                    (static_cast<uint64_t>(len) << 54u);
                out->chains[num_chains].p_theta_inv = p_inv;
                ++num_chains;
                total_shifts += 2u * (len - 1u);
                break;
            }
            const uint32_t idx = basis_len++;
            basis[idx] = cur;
            const uint32_t lb = portable_bit_length64(rem) - 1u;
            ech_has[lb] = 1u;
            ech_rv[lb] = rem;
            ech_cm[lb] = cm ^ (uint64_t{1u} << idx);
            cur = mat_vec_f2(cur);
        }
    }

    // Invert W (row r of W has bit c iff (basis[c] >> r) & 1)
    uint64_t W_rows[PencilSchedule::kMaxH];
    uint64_t W_copy[PencilSchedule::kMaxH];
    uint64_t W_inv[PencilSchedule::kMaxH];
    for (uint32_t r = 0u; r < m; ++r) {
        uint64_t row_m = 0u;
        for (uint32_t c = 0u; c < m; ++c) {
            if (((basis[c] >> r) & 1u) != 0u) {
                row_m |= (uint64_t{1u} << c);
            }
        }
        W_rows[r] = row_m;
        W_copy[r] = row_m;
        W_inv[r]  = uint64_t{1u} << r;
    }

    for (uint32_t col = 0u; col < m; ++col) {
        uint32_t piv = m;
        for (uint32_t r = col; r < m; ++r) {
            if (((W_copy[r] >> col) & 1u) != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == m) return false;
        if (piv != col) {
            const uint64_t tw = W_copy[col]; W_copy[col] = W_copy[piv]; W_copy[piv] = tw;
            const uint64_t ti = W_inv[col];  W_inv[col]  = W_inv[piv];  W_inv[piv]  = ti;
        }
        for (uint32_t r = 0u; r < m; ++r) {
            if (r != col && ((W_copy[r] >> col) & 1u) != 0u) {
                W_copy[r] ^= W_copy[col];
                W_inv[r]  ^= W_inv[col];
            }
        }
    }

    // Fuse W^{-1} with L_top into row_map[num_rec + j], store W_rows[j] in col_map[num_rec + j]
    for (uint32_t j = 0u; j < m; ++j) {
        uint64_t fused_L = 0u;
        uint64_t wm = W_inv[j];
        while (wm != 0u) {
            const uint32_t i = portable_ctz64(wm);
            wm &= (wm - 1u);
            fused_L ^= inv_L_orig[i];
        }
        out->row_map[num_rec + j] = fused_L;
        out->col_map[num_rec + j] = W_rows[j];
    }

    out->num_chains = static_cast<uint8_t>(num_chains);
    out->total_shifts = static_cast<uint16_t>(total_shifts);
    out->valid = 1u;
    return true;
}

bool execute_pencil_schedule_64(const PencilSchedule& sched,
                                const uint64_t* orig_A,
                                const uint64_t* orig_B,
                                const V2FountainKernelTable& kt,
                                const uint8_t* rhs_h_x64,
                                uint8_t* out_x_f_x64,
                                uint8_t* scratch64) noexcept {
    if (sched.valid == 0u) return false;
    const uint32_t h = sched.h_rows;
    const uint32_t f = sched.f_cols;
    const uint32_t num_rec = sched.num_rec;
    const uint32_t m = sched.core_dim;

    // Partition scratch64: r_cur[h*64] + y_buf[h*64] + tmp0[64] + tmp1[64]
    uint8_t* r_cur = scratch64;
    uint8_t* y_buf = scratch64 + static_cast<size_t>(h) * 64u;
    uint8_t* tmp0  = scratch64 + static_cast<size_t>(2u * h) * 64u;
    uint8_t* tmp1  = tmp0 + 64u;

    if (f == 0u) {
        for (uint32_t r = 0u; r < h; ++r) {
            if (kt.or_reduce_64(rhs_h_x64 + static_cast<size_t>(r) * 64u) != 0u) {
                return false;
            }
        }
        return true;
    }

    std::memcpy(r_cur, rhs_h_x64, static_cast<size_t>(h) * 64u);
    std::memset(out_x_f_x64, 0, static_cast<size_t>(f) * 64u);

    // 1. Forward recursive RHS eliminations
    for (uint32_t k = 0u; k < num_rec; ++k) {
        const uint8_t* piv_r = r_cur + static_cast<size_t>(sched.rec_piv_row[k]) * 64u;
        uint64_t em = sched.row_map[k];
        while (em != 0u) {
            const uint32_t r = portable_ctz64(em);
            em &= (em - 1u);
            kt.xor_64(r_cur + static_cast<size_t>(r) * 64u, piv_r);
        }
    }

    // 2. Solve Krylov core of dimension m = core_dim
    if (m > 0u) {
        // Compute y_b[0..m-1] = (W^{-1} L_top) * r_cur directly into y_buf[0..m-1]
        for (uint32_t j = 0u; j < m; ++j) {
            uint8_t* dst = y_buf + static_cast<size_t>(j) * 64u;
            std::memset(dst, 0, 64u);
            uint64_t lm = sched.row_map[num_rec + j];
            while (lm != 0u) {
                const uint32_t r = portable_ctz64(lm);
                lm &= (lm - 1u);
                kt.xor_64(dst, r_cur + static_cast<size_t>(r) * 64u);
            }
        }

        // Solve blocks in reverse order, storing solution y_x in-place?
        // Note: while solving block [start..start+len-1], we read y_buf[start..start+len-1]
        // and update earlier blocks y_buf[i] (i < start) before writing y_x[start..start+len-1]!
        // Store y_x directly into r_cur[0..m-1] ONLY AFTER recursive RHS is no longer needed?
        // Careful: r_cur[rec_piv_row[k]] IS needed for Step 3 back-substitution!
        // Instead, we can overwrite y_buf[start..start+len-1] in-place after Horner evaluation:
        // Wait: Horner reads y_buf[start+len-1 .. start], then back-sub needs y_buf[start+1 .. start+len-1]
        // in reverse order j = len-1 down to 1, overwriting y_buf[start + j - 1] ONLY AFTER reading y_buf[start + j]!
        // Let's check exact order:
        //   - Compute u_last -> store in tmp0 (save old y_buf[start+len-1] not needed after j=len-1!).
        //   - Wait: at j = len-1, we read y_buf[start+len-1] and compute u[len-2]. Then we overwrite y_buf[start+len-1] = u_last!
        //   - At j = len-2, we read y_buf[start+len-2] and compute u[len-3]. Then we overwrite y_buf[start+len-2] = u[len-2]!
        //   - ...
        //   - At j = 1, we read y_buf[start+1] and compute u[0]. Overwrite y_buf[start+1] = u[1], then y_buf[start] = u[0]!
        // ZERO extra buffer needed!!
        for (uint32_t ci = sched.num_chains; ci > 0u; --ci) {
            const KrylovChain& ch = sched.chains[ci - 1u];
            const uint64_t dep_mask = ch.desc & kMask48;
            const uint32_t start = static_cast<uint32_t>((ch.desc >> 48u) & 0x3Fu);
            const uint32_t len   = static_cast<uint32_t>((ch.desc >> 54u) & 0x3Fu);

            // Horner: tmp0 = sum_{j=0}^{len-1} theta^j * r_loc[j]
            std::memcpy(tmp0, y_buf + static_cast<size_t>(start + len - 1u) * 64u, 64u);
            for (uint32_t j = len - 1u; j > 0u; --j) {
                kt.gf64_xt_xor_64(tmp0, y_buf + static_cast<size_t>(start + j - 1u) * 64u);
            }
            // u_last = tmp0 * p_theta_inv -> store into tmp1
            kt.gf64_mul_64(tmp1, tmp0, ch.p_theta_inv);

            // Subtract off-diagonal coupling into earlier blocks i < start
            uint64_t earlier = dep_mask & ((uint64_t{1u} << start) - 1u);
            while (earlier != 0u) {
                const uint32_t i = portable_ctz64(earlier);
                earlier &= (earlier - 1u);
                kt.xor_64(y_buf + static_cast<size_t>(i) * 64u, tmp1);
            }

            // Back-substitute u_{len-2} .. u_0 in-place in y_buf[start..start+len-1]
            // Maintain current u_j in tmp0; u_last stays in tmp1.
            std::memcpy(tmp0, tmp1, 64u);
            for (uint32_t j = len - 1u; j > 0u; --j) {
                uint8_t* slot_j = y_buf + static_cast<size_t>(start + j) * 64u;
                // Compute u_{j-1} = r_loc[j] ^ theta * u_j ^ (a_j ? u_last : 0) into slot_j temporarily,
                // then swap u_j into slot_j and u_{j-1} into tmp0!
                kt.gf64_xor_xt_64(slot_j, tmp0);
                if (((dep_mask >> (start + j)) & 1u) != 0u) {
                    kt.xor_64(slot_j, tmp1);
                }
                // Now slot_j holds u_{j-1}, tmp0 holds u_j -> swap them so slot_j holds u_j and tmp0 holds u_{j-1}!
                for (size_t b = 0u; b < 64u; b += 8u) {
                    uint64_t va = 0u, vb = 0u;
                    std::memcpy(&va, slot_j + b, 8u);
                    std::memcpy(&vb, tmp0 + b, 8u);
                    std::memcpy(slot_j + b, &vb, 8u);
                    std::memcpy(tmp0 + b, &va, 8u);
                }
            }
            std::memcpy(y_buf + static_cast<size_t>(start) * 64u, tmp0, 64u);
        }

        // Transform back to core original columns: out_x[core_col_map[j]] = XOR_{c in W_rows[j]} y_buf[c]
        for (uint32_t j = 0u; j < m; ++j) {
            uint8_t* dst = out_x_f_x64 + static_cast<size_t>(sched.core_col_map[j]) * 64u;
            uint64_t wm = sched.col_map[num_rec + j];
            while (wm != 0u) {
                const uint32_t c = portable_ctz64(wm);
                wm &= (wm - 1u);
                kt.xor_64(dst, y_buf + static_cast<size_t>(c) * 64u);
            }
        }
    }

    // 3. Reverse recursive back-substitution (with pulled-out theta!)
    for (uint32_t k = num_rec; k > 0u; --k) {
        const uint32_t step = k - 1u;
        // alpha = r_cur[rec_piv_row[step]] ^ XOR_{c in upper_A} x[c] ^ theta * (XOR_{c in upper_B} x[c])
        std::memcpy(tmp0, r_cur + static_cast<size_t>(sched.rec_piv_row[step]) * 64u, 64u);
        uint64_t am = sched.upper_A[step];
        while (am != 0u) {
            const uint32_t c = portable_ctz64(am);
            am &= (am - 1u);
            kt.xor_64(tmp0, out_x_f_x64 + static_cast<size_t>(c) * 64u);
        }
        uint64_t bm = sched.upper_B[step];
        if (bm != 0u) {
            std::memset(tmp1, 0, 64u);
            while (bm != 0u) {
                const uint32_t c = portable_ctz64(bm);
                bm &= (bm - 1u);
                kt.xor_64(tmp1, out_x_f_x64 + static_cast<size_t>(c) * 64u);
            }
            kt.gf64_xor_xt_64(tmp0, tmp1);
        }
        uint64_t vm = sched.col_map[step];
        while (vm != 0u) {
            const uint32_t c = portable_ctz64(vm);
            vm &= (vm - 1u);
            kt.xor_64(out_x_f_x64 + static_cast<size_t>(c) * 64u, tmp0);
        }
    }

    // 4. Verify ALL h_rows original equations (including all h - f unused heavy equations!)
    for (uint32_t r = 0u; r < h; ++r) {
        std::memcpy(tmp0, rhs_h_x64 + static_cast<size_t>(r) * 64u, 64u);
        uint64_t am = orig_A[r];
        while (am != 0u) {
            const uint32_t c = portable_ctz64(am);
            am &= (am - 1u);
            kt.xor_64(tmp0, out_x_f_x64 + static_cast<size_t>(c) * 64u);
        }
        uint64_t bm = orig_B[r];
        if (bm != 0u) {
            std::memset(tmp1, 0, 64u);
            while (bm != 0u) {
                const uint32_t c = portable_ctz64(bm);
                bm &= (bm - 1u);
                kt.xor_64(tmp1, out_x_f_x64 + static_cast<size_t>(c) * 64u);
            }
            kt.gf64_xor_xt_64(tmp0, tmp1);
        }
        if (kt.or_reduce_64(tmp0) != 0u) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Shared Symbolic Compiler + Striped Payload Engine (Decode & Encode)
// ============================================================================

namespace {

struct CompiledPcSystem {
    // Persistent Plan & State pointers (live inside arena prefix)
    uint32_t* precode_offsets;
    uint16_t* precode_cols;
    uint16_t* tag_coords_latin;
    uint8_t*  tag_coords_triple;
    Tag96*    tag_R;
    uint16_t* rx_supp;
    uint8_t*  rx_deg;
    uint16_t* C;
    uint16_t* O;
    uint16_t* piv_cols;
    uint16_t* free_cols;

    // Compiled Panels & Pencil (live immediately after prefix)
    PencilSchedule* pencil;
    uint64_t* orig_A;
    uint64_t* orig_B;
    uint64_t* Q_top_panels;
    uint64_t* Q_bot_panels;
    uint64_t* Y_panels;
    uint64_t* U_p_panels;
    uint64_t* R_panels;

    // Dimensions
    uint32_t pkt_count;
    uint32_t p0;       // n - u
    uint32_t u;        // inactive count
    uint32_t q;        // residual rows = M - p0 = u - h + t
    uint32_t rank_r;   // binary rank of H
    uint32_t free_f;   // u - r <= 48
    uint32_t q_chk;    // q - r consistency rows
    uint32_t r_blk;    // (r + 7) / 8
    uint32_t q_blk;    // (q + 7) / 8
    uint32_t f_blk;    // (f + 7) / 8
    uint32_t chk_blk;  // (q_chk + 7) / 8
    uint32_t m3_blk;   // (3 * tag_m + 7) / 8
    size_t   after_panels_mark;
};

// Runs Phase-1 Symbolic Compilation (Precode/Tags -> Support -> Peel -> F/H -> M4RI RREF -> TT -> Pencil).
// Zero payload bytes are touched!
int32_t compile_pc_system(const PcParams& pm,
                          const PcPrfKeys& keys,
                          uint32_t eff_u_cap,
                          const uint32_t* pkt_ids,
                          uint32_t pkt_count,
                          BumpArena* arena,
                          CompiledPcSystem* sys) noexcept {
    std::memset(sys, 0, sizeof(*sys));
    sys->pkt_count = pkt_count;

    const size_t n = pm.n;
    const size_t s = pm.s;
    const size_t M = static_cast<size_t>(pkt_count) + s;
    const size_t max_precode_nnz = static_cast<size_t>(pm.c0 + pm.c1) * n;

    // 1. Allocate persistent Plan + State in arena prefix
    sys->precode_offsets = arena->alloc<uint32_t>(s + 1u);
    sys->precode_cols    = arena->alloc<uint16_t>(max_precode_nnz);
    if (pm.tag_dim == 2u) {
        sys->tag_coords_latin  = arena->alloc<uint16_t>(n);
        sys->tag_coords_triple = nullptr;
    } else {
        sys->tag_coords_latin  = nullptr;
        sys->tag_coords_triple = arena->alloc<uint8_t>(3u * n);
    }
    sys->tag_R    = arena->alloc<Tag96>(3u * static_cast<size_t>(pm.tag_m));
    sys->rx_supp  = arena->alloc<uint16_t>(static_cast<size_t>(pkt_count) * pm.max_supp_deg);
    sys->rx_deg   = arena->alloc<uint8_t>(pkt_count);
    sys->C        = arena->alloc<uint16_t>(n);
    sys->O        = arena->alloc<uint16_t>(M);
    sys->piv_cols = arena->alloc<uint16_t>(eff_u_cap);
    sys->free_cols = arena->alloc<uint16_t>(48u);

    if (sys->precode_offsets == nullptr || sys->precode_cols == nullptr ||
        (pm.tag_dim == 2u ? (sys->tag_coords_latin == nullptr) : (sys->tag_coords_triple == nullptr)) ||
        sys->tag_R == nullptr || sys->rx_supp == nullptr || sys->rx_deg == nullptr ||
        sys->C == nullptr || sys->O == nullptr || sys->piv_cols == nullptr || sys->free_cols == nullptr) {
        return kStatusWorkspaceTooSmall;
    }

    // 2. Phase 0: Build precode CSR + Latin/Triple tags (scratch rewound immediately)
    {
        const size_t mark0 = arena->mark();
        const size_t scr_need = build_pc_precode_scratch_bytes(pm);
        void* scr = arena->alloc_bytes(scr_need);
        if (scr == nullptr) return kStatusWorkspaceTooSmall;
        uint32_t pre_nnz = 0u;
        const int32_t rc = build_pc_precode_and_tags(
            pm, keys, sys->precode_offsets, sys->precode_cols, &pre_nnz,
            sys->tag_coords_latin, sys->tag_coords_triple, sys->tag_R, scr, scr_need);
        arena->rewind(mark0);
        if (rc != kStatusOk) return rc;
    }

    // 3. Sample supports for all pkt_count packets (pkt_ids == nullptr -> systematic 0..pkt_count-1)
    for (uint32_t i = 0u; i < pkt_count; ++i) {
        uint16_t tmp_cols[6];
        uint8_t deg = 0u;
        const uint32_t id = (pkt_ids != nullptr) ? pkt_ids[i] : i;
        const int32_t rc = sample_pc_support(pm, keys, id, tmp_cols, &deg);
        if (rc != kStatusOk) return rc;
        sys->rx_deg[i] = deg;
        uint16_t* dst = sys->rx_supp + static_cast<size_t>(i) * pm.max_supp_deg;
        for (uint32_t j = 0u; j < deg; ++j) {
            dst[j] = tmp_cols[j];
        }
    }

    // 4. Phase 1: Flat-CSR Inactivation Peeling
    const PeelInput pin{&pm, sys->rx_supp, sys->rx_deg, pkt_count, sys->precode_offsets, sys->precode_cols};
    uint32_t u = 0u;
    if (!run_inactivation_peel(pin, sys->C, sys->O, &u, arena)) {
        return kStatusWorkspaceTooSmall;
    }

    sys->u = u;
    if (u > eff_u_cap) {
        return kStatusCapacityExceeded;
    }
    const uint32_t p0 = pm.n - u;
    const uint32_t q  = static_cast<uint32_t>(M) - p0;
    sys->p0 = p0;
    sys->q  = q;

    const uint32_t q_blk  = (q + 7u) / 8u;
    const uint32_t m3     = 3u * pm.tag_m;
    const uint32_t m3_blk = (m3 + 7u) / 8u;
    sys->q_blk  = q_blk;
    sys->m3_blk = m3_blk;

    // 5. Phase 2 (Deferred Panels): Run H_aug + F -> M4RI RREF -> pack Q_tmp & Y_tmp ->
    //    compact Q_all_panels & Y_panels down to after_prefix_mark BEFORE allocating remaining panels!
    //    Keeps FULL_SPILL strictly <= 1.912 / 12.937 / 139.383 MiB across K = 1024 / 4096 / 16384.
    const size_t after_prefix_mark = arena->mark();
    const size_t q_panel_words =
        (static_cast<size_t>(q_blk + 1u) * q_blk > 0u) ? (static_cast<size_t>(q_blk + 1u) * q_blk) : 1u;

    uint32_t rank_r = 0u;
    uint32_t free_f = u;
    uint64_t* Q_all_panels = nullptr;
    if (q > 0u && u > 0u) {
        const uint32_t u_words = (u + 63u) / 64u;
        const uint32_t q_words = (q + 63u) / 64u;
        const uint32_t row_words = u_words + q_words;

        uint64_t* H_aug = arena->alloc<uint64_t>(static_cast<size_t>(q) * row_words);
        const size_t after_h_mark = arena->mark();
        uint64_t* F = arena->alloc<uint64_t>(static_cast<size_t>(n) * u_words);
        if (H_aug == nullptr || F == nullptr) {
            arena->rewind(after_prefix_mark);
            return kStatusWorkspaceTooSmall;
        }

        // Initialize F[C[p0 + i]] = e_i, all pivot rows computed forward
        std::memset(F, 0, static_cast<size_t>(n) * u_words * sizeof(uint64_t));
        for (uint32_t i = 0u; i < u; ++i) {
            const uint32_t col = sys->C[p0 + i];
            F[static_cast<size_t>(col) * u_words + (i >> 6u)] = uint64_t{1u} << (i & 63u);
        }
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = sys->C[step];
            const uint16_t row = sys->O[step];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            get_row_cols(pin, row, &rcols, &rlen);
            uint64_t* dst = F + static_cast<size_t>(piv_col) * u_words;
            for (uint32_t t = 0u; t < rlen; ++t) {
                const uint16_t c = rcols[t];
                if (c == piv_col) continue;
                const uint64_t* src = F + static_cast<size_t>(c) * u_words;
                for (uint32_t w = 0u; w < u_words; ++w) dst[w] ^= src[w];
            }
        }

        // Fill H_aug = [H | I_q] for residual rows O[p0 .. M-1]
        std::memset(H_aug, 0, static_cast<size_t>(q) * row_words * sizeof(uint64_t));
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = sys->O[p0 + m_idx];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            get_row_cols(pin, row, &rcols, &rlen);
            uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
            for (uint32_t t = 0u; t < rlen; ++t) {
                const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
                for (uint32_t w = 0u; w < u_words; ++w) hrow[w] ^= src[w];
            }
            hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
        }

        // Free F immediately! (H_aug remains live at after_prefix_mark.)
        arena->rewind(after_h_mark);

        // M4RI 4-column nibble-sweep RREF on H_aug (q rows x u left cols, augmented by q right cols)
        uint64_t* m4ri_tbl = arena->alloc<uint64_t>(size_t{16u} * row_words);
        uint8_t*  is_piv   = arena->alloc<uint8_t>(u);
        if (m4ri_tbl == nullptr || is_piv == nullptr) {
            arena->rewind(after_prefix_mark);
            return kStatusWorkspaceTooSmall;
        }
        std::memset(is_piv, 0, u);
        rank_r = 0u;
        uint32_t col = 0u;
        while (col < u && rank_r < q) {
            uint32_t blk_cols[4];
            uint32_t blk_cnt = 0u;
            const uint32_t blk_row_start = rank_r;

            while (col < u && rank_r < q && blk_cnt < 4u) {
                const uint32_t cw = col >> 6u;
                const uint64_t cb = uint64_t{1u} << (col & 63u);

                // Find first row r >= rank_r whose bit `col` is 1 AFTER reducing against
                // the `blk_cnt` (<= 3) already-reduced pivots in this mini-block.
                uint32_t piv = q;
                for (uint32_t r = rank_r; r < q; ++r) {
                    const uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                    uint64_t bit_val = (rr[cw] & cb) ? 1u : 0u;
                    for (uint32_t p = 0u; p < blk_cnt; ++p) {
                        const uint32_t pc = blk_cols[p];
                        if ((rr[pc >> 6u] & (uint64_t{1u} << (pc & 63u))) != 0u) {
                            const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                            if ((pr[cw] & cb) != 0u) {
                                bit_val ^= 1u;
                            }
                        }
                    }
                    if (bit_val != 0u) {
                        piv = r;
                        break;
                    }
                }
                if (piv == q) {
                    ++col;
                    continue;
                }
                if (piv != rank_r) {
                    uint64_t* ra = H_aug + static_cast<size_t>(rank_r) * row_words;
                    uint64_t* rb = H_aug + static_cast<size_t>(piv) * row_words;
                    for (uint32_t w = 0u; w < row_words; ++w) {
                        const uint64_t t = ra[w]; ra[w] = rb[w]; rb[w] = t;
                    }
                }
                uint64_t* cur = H_aug + static_cast<size_t>(rank_r) * row_words;
                for (uint32_t p = 0u; p < blk_cnt; ++p) {
                    const uint32_t pc = blk_cols[p];
                    if ((cur[pc >> 6u] & (uint64_t{1u} << (pc & 63u))) != 0u) {
                        const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                        for (uint32_t w = 0u; w < row_words; ++w) cur[w] ^= pr[w];
                    }
                }
                // Back-clear `col` from earlier pivots in this mini-block so mini-block is RREF.
                for (uint32_t p = 0u; p < blk_cnt; ++p) {
                    uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                    if ((pr[cw] & cb) != 0u) {
                        for (uint32_t w = 0u; w < row_words; ++w) pr[w] ^= cur[w];
                    }
                }
                blk_cols[blk_cnt] = col;
                sys->piv_cols[rank_r] = static_cast<uint16_t>(col);
                is_piv[col] = 1u;
                ++blk_cnt;
                ++rank_r;
                ++col;
            }

            if (blk_cnt == 0u) break;

            // Build 2^blk_cnt M4RI lookup table (<= 16 rows)
            std::memset(m4ri_tbl, 0, static_cast<size_t>(row_words) * sizeof(uint64_t));
            for (uint32_t b = 0u; b < blk_cnt; ++b) {
                const uint32_t bit = uint32_t{1u} << b;
                const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + b) * row_words;
                for (uint32_t idx = 0u; idx < bit; ++idx) {
                    const uint64_t* prev_t = m4ri_tbl + static_cast<size_t>(idx) * row_words;
                    uint64_t* dst_t = m4ri_tbl + static_cast<size_t>(idx | bit) * row_words;
                    for (uint32_t w = 0u; w < row_words; ++w) dst_t[w] = prev_t[w] ^ pr[w];
                }
            }

            // Single nibble sweep across ALL rows outside [blk_row_start .. blk_row_start + blk_cnt)
            for (uint32_t r = 0u; r < q; ++r) {
                if (r >= blk_row_start && r < blk_row_start + blk_cnt) continue;
                uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                uint32_t nib = 0u;
                for (uint32_t b = 0u; b < blk_cnt; ++b) {
                    const uint32_t pc = blk_cols[b];
                    if ((rr[pc >> 6u] & (uint64_t{1u} << (pc & 63u))) != 0u) {
                        nib |= (uint32_t{1u} << b);
                    }
                }
                if (nib != 0u) {
                    const uint64_t* add_r = m4ri_tbl + static_cast<size_t>(nib) * row_words;
                    for (uint32_t w = 0u; w < row_words; ++w) rr[w] ^= add_r[w];
                }
            }
        }

        free_f = u - rank_r;
        sys->rank_r = rank_r;
        sys->free_f = free_f;
        if (free_f > pm.h) {
            arena->rewind(after_prefix_mark);
            return kStatusNeedMorePackets;
        }

        uint32_t fi = 0u;
        for (uint32_t c = 0u; c < u; ++c) {
            if (is_piv[c] == 0u) {
                sys->free_cols[fi++] = static_cast<uint16_t>(c);
            }
        }

        // Free m4ri_tbl & is_piv; keep H_aug live while packing Q_tmp & Y_tmp directly after H_aug!
        arena->rewind(after_h_mark);

        const uint32_t r_blk = (rank_r + 7u) / 8u;
        const uint32_t q_chk = q - rank_r;
        const uint32_t chk_blk = (q_chk + 7u) / 8u;
        const uint32_t f_blk = (free_f + 7u) / 8u;
        sys->rank_r  = rank_r;
        sys->free_f  = free_f;
        sys->q_chk   = q_chk;
        sys->r_blk   = r_blk;
        sys->chk_blk = chk_blk;
        sys->f_blk   = f_blk;

        const size_t y_panel_words =
            (static_cast<size_t>(r_blk) * f_blk > 0u) ? (static_cast<size_t>(r_blk) * f_blk) : 1u;
        uint64_t* Q_tmp = arena->alloc<uint64_t>(q_panel_words);
        uint64_t* Y_tmp = arena->alloc<uint64_t>(y_panel_words);
        if (Q_tmp == nullptr || Y_tmp == nullptr) {
            arena->rewind(after_prefix_mark);
            return kStatusWorkspaceTooSmall;
        }

        uint64_t* Q_top_tmp = Q_tmp;
        uint64_t* Q_bot_tmp = Q_tmp + static_cast<size_t>(r_blk) * q_blk;
        for (uint32_t bi = 0u; bi < r_blk; ++bi) {
            for (uint32_t bj = 0u; bj < q_blk; ++bj) {
                Q_top_tmp[static_cast<size_t>(bi) * q_blk + bj] =
                    pack_8x8_gfni_block(H_aug, row_words, rank_r, q, bi, bj, u_words * 64u);
            }
        }
        for (uint32_t bi = 0u; bi < chk_blk; ++bi) {
            for (uint32_t bj = 0u; bj < q_blk; ++bj) {
                Q_bot_tmp[static_cast<size_t>(bi) * q_blk + bj] =
                    pack_8x8_gfni_block(H_aug + static_cast<size_t>(rank_r) * row_words,
                                        row_words, q_chk, q, bi, bj, u_words * 64u);
            }
        }
        for (uint32_t bi = 0u; bi < r_blk; ++bi) {
            for (uint32_t bj = 0u; bj < f_blk; ++bj) {
                uint64_t mat = 0u;
                for (uint32_t ri = 0u; ri < 8u; ++ri) {
                    const uint32_t row = bi * 8u + ri;
                    if (row >= rank_r) break;
                    const uint64_t* hr = H_aug + static_cast<size_t>(row) * row_words;
                    uint8_t mask = 0u;
                    for (uint32_t cj = 0u; cj < 8u; ++cj) {
                        const uint32_t fc = bj * 8u + cj;
                        if (fc >= free_f) break;
                        const uint32_t orig_c = sys->free_cols[fc];
                        if (((hr[orig_c >> 6u] >> (orig_c & 63u)) & 1u) != 0u) {
                            mask = static_cast<uint8_t>(mask | (uint8_t{1u} << cj));
                        }
                    }
                    mat |= static_cast<uint64_t>(mask) << ((7u - ri) * 8u);
                }
                Y_tmp[static_cast<size_t>(bi) * f_blk + bj] = mat;
            }
        }

        // H_aug is now dead! Rewind to after_prefix_mark and compact Q_tmp & Y_tmp into
        // freshly started permanent arrays (strictly disjoint since h_aug_bytes >= q_pan, y_pan).
        arena->rewind(after_prefix_mark);
        Q_all_panels = arena->alloc<uint64_t>(q_panel_words);
        if (Q_all_panels == nullptr) return kStatusWorkspaceTooSmall;
        if (reinterpret_cast<uintptr_t>(Q_all_panels) + q_panel_words * sizeof(uint64_t) >
            reinterpret_cast<uintptr_t>(Q_tmp)) {
            return kStatusInternalError;
        }
        std::memcpy(Q_all_panels, Q_tmp, q_panel_words * sizeof(uint64_t));

        sys->Y_panels = arena->alloc<uint64_t>(y_panel_words);
        if (sys->Y_panels == nullptr) return kStatusWorkspaceTooSmall;
        if (reinterpret_cast<uintptr_t>(sys->Y_panels) + y_panel_words * sizeof(uint64_t) >
            reinterpret_cast<uintptr_t>(Y_tmp)) {
            return kStatusInternalError;
        }
        std::memcpy(sys->Y_panels, Y_tmp, y_panel_words * sizeof(uint64_t));

        sys->Q_top_panels = Q_all_panels;
        sys->Q_bot_panels = Q_all_panels + static_cast<size_t>(r_blk) * q_blk;
    } else {
        if (u > pm.h) {
            return kStatusNeedMorePackets;
        }
        sys->rank_r  = 0u;
        sys->free_f  = u;
        sys->q_chk   = q;
        sys->r_blk   = 0u;
        sys->chk_blk = (q + 7u) / 8u;
        sys->f_blk   = (u + 7u) / 8u;

        Q_all_panels  = arena->alloc<uint64_t>(q_panel_words);
        sys->Y_panels = arena->alloc<uint64_t>(1u);
        if (Q_all_panels == nullptr || sys->Y_panels == nullptr) {
            return kStatusWorkspaceTooSmall;
        }
        sys->Q_top_panels = Q_all_panels;
        sys->Q_bot_panels = Q_all_panels;
        // If q > 0 and u == 0, Q_bot = I_q (every residual row must vanish).
        for (uint32_t bi = 0u; bi < sys->chk_blk; ++bi) {
            for (uint32_t bj = 0u; bj < q_blk; ++bj) {
                uint64_t mat = 0u;
                if (bi == bj) {
                    for (uint32_t ri = 0u; ri < 8u; ++ri) {
                        if (bi * 8u + ri < q) {
                            mat |= static_cast<uint64_t>(uint8_t{1u} << ri) << ((7u - ri) * 8u);
                        }
                    }
                }
                sys->Q_bot_panels[static_cast<size_t>(bi) * q_blk + bj] = mat;
            }
        }
        for (uint32_t c = 0u; c < u; ++c) {
            sys->free_cols[c] = static_cast<uint16_t>(c);
        }
    }

    // 6. Allocate remaining persistent PackedPanels right after Q_all_panels & Y_panels
    sys->pencil     = arena->alloc<PencilSchedule>(1u);
    sys->orig_A     = arena->alloc<uint64_t>(48u);
    sys->orig_B     = arena->alloc<uint64_t>(48u);
    sys->U_p_panels = arena->alloc<uint64_t>((sys->r_blk > 0u) ? (size_t{12u} * sys->r_blk) : 1u);
    sys->R_panels   = arena->alloc<uint64_t>(size_t{12u} * m3_blk);
    if (sys->pencil == nullptr || sys->orig_A == nullptr || sys->orig_B == nullptr ||
        sys->U_p_panels == nullptr || sys->R_panels == nullptr) {
        return kStatusWorkspaceTooSmall;
    }
    sys->after_panels_mark = arena->mark();

    // Pack R_panels (96 x 3m: rows 0..47 are tag_R[b].a, rows 48..95 are tag_R[b].b)
    for (uint32_t bi = 0u; bi < 12u; ++bi) {
        for (uint32_t bj = 0u; bj < m3_blk; ++bj) {
            uint64_t mat = 0u;
            for (uint32_t ri = 0u; ri < 8u; ++ri) {
                const uint32_t row = bi * 8u + ri;
                uint8_t mask = 0u;
                for (uint32_t cj = 0u; cj < 8u; ++cj) {
                    const uint32_t b = bj * 8u + cj;
                    if (b >= m3) break;
                    const uint64_t w = (row < 48u) ? sys->tag_R[b].a : sys->tag_R[b].b;
                    const uint32_t bit = (row < 48u) ? row : (row - 48u);
                    if (((w >> bit) & 1u) != 0u) {
                        mask = static_cast<uint8_t>(mask | (uint8_t{1u} << cj));
                    }
                }
                mat |= static_cast<uint64_t>(mask) << ((7u - ri) * 8u);
            }
            sys->R_panels[static_cast<size_t>(bi) * m3_blk + bj] = mat;
        }
    }

    // 7. Phase 3B: Reverse heavy-tag propagation TT[n] -> U_p_panels & 48 x f pencil (orig_A, orig_B)
    {
        const size_t mark_tt = arena->mark();
        Tag96* TT = arena->alloc<Tag96>(n);
        if (TT == nullptr) {
            arena->rewind(mark_tt);
            return kStatusWorkspaceTooSmall;
        }
        for (uint32_t c = 0u; c < pm.n; ++c) {
            TT[c] = eval_original_tag(pm, c, sys->tag_coords_latin, sys->tag_coords_triple, sys->tag_R);
        }
        for (uint32_t step = p0; step > 0u; --step) {
            const uint32_t k_idx = step - 1u;
            const uint16_t piv_col = sys->C[k_idx];
            const uint16_t row = sys->O[k_idx];
            const Tag96 tj = TT[piv_col];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            get_row_cols(pin, row, &rcols, &rlen);
            for (uint32_t t = 0u; t < rlen; ++t) {
                const uint16_t c = rcols[t];
                if (c != piv_col) {
                    TT[c].a ^= tj.a;
                    TT[c].b ^= tj.b;
                }
            }
        }

        // Pack U_p_panels (96 x rank_r): col i is TT[C[p0 + piv_cols[i]]]
        for (uint32_t bi = 0u; bi < 12u; ++bi) {
            for (uint32_t bj = 0u; bj < sys->r_blk; ++bj) {
                uint64_t mat = 0u;
                for (uint32_t ri = 0u; ri < 8u; ++ri) {
                    const uint32_t row = bi * 8u + ri;
                    uint8_t mask = 0u;
                    for (uint32_t cj = 0u; cj < 8u; ++cj) {
                        const uint32_t p_i = bj * 8u + cj;
                        if (p_i >= sys->rank_r) break;
                        const Tag96& tp = TT[sys->C[p0 + sys->piv_cols[p_i]]];
                        const uint64_t w = (row < 48u) ? tp.a : tp.b;
                        const uint32_t bit = (row < 48u) ? row : (row - 48u);
                        if (((w >> bit) & 1u) != 0u) {
                            mask = static_cast<uint8_t>(mask | (uint8_t{1u} << cj));
                        }
                    }
                    mat |= static_cast<uint64_t>(mask) << ((7u - ri) * 8u);
                }
                sys->U_p_panels[static_cast<size_t>(bi) * sys->r_blk + bj] = mat;
            }
        }

        // Form 48 x free_f reduced pencil columns: col c = TT[C[p0 + free_cols[c]]] ^ XOR_{i: Y[i,c]=1} TT[C[p0 + piv_cols[i]]]
        Tag96 pen_cols[48];
        for (uint32_t c = 0u; c < sys->free_f; ++c) {
            Tag96 acc = TT[sys->C[p0 + sys->free_cols[c]]];
            const uint32_t bj = c >> 3u;
            const uint32_t cj = c & 7u;
            for (uint32_t i = 0u; i < sys->rank_r; ++i) {
                const uint32_t bi = i >> 3u;
                const uint32_t ri = i & 7u;
                const uint64_t mat = sys->Y_panels[static_cast<size_t>(bi) * sys->f_blk + bj];
                const uint8_t row_mask = static_cast<uint8_t>((mat >> ((7u - ri) * 8u)) & 0xFFu);
                if (((row_mask >> cj) & 1u) != 0u) {
                    const Tag96& tp = TT[sys->C[p0 + sys->piv_cols[i]]];
                    acc.a ^= tp.a;
                    acc.b ^= tp.b;
                }
            }
            pen_cols[c] = acc;
        }
        arena->rewind(mark_tt);

        for (uint32_t r = 0u; r < 48u; ++r) {
            uint64_t am = 0u;
            uint64_t bm = 0u;
            for (uint32_t c = 0u; c < sys->free_f; ++c) {
                if (((pen_cols[c].a >> r) & 1u) != 0u) am |= (uint64_t{1u} << c);
                if (((pen_cols[c].b >> r) & 1u) != 0u) bm |= (uint64_t{1u} << c);
            }
            sys->orig_A[r] = am;
            sys->orig_B[r] = bm;
        }
    }

    // 8. Compile 48 x free_f Krylov + singular-B' pencil schedule (2,432 B)
    if (!compile_pencil_schedule(sys->orig_A, sys->orig_B, 48u, sys->free_f, sys->pencil)) {
        return kStatusNeedMorePackets;
    }

    return kStatusOk;
}

// Phase-4 Striped 64-Byte Payload Solver: solves one strip [off .. off + strip_len) (strip_len <= 64)
// from `input_ptrs[0..pkt_count-1]` into `d_stripe[0..n-1]` (64 B each).
// `ab_buf` (12 * 512 B = 96 * 64 B) is cleanly phased:
//   1. chk_buf (512 B at ab_buf[0..512)) during Q_bot * e check
//   2. [A_part (rows 0..47); B_part (rows 48..95)] during R*buckets ^ U_p*w
//   3. r_H in-place at ab_buf[0..48*64) and I_f in-place at ab_buf[48*64..96*64) during pencil solve!
// Returns false iff a binary consistency equation or heavy equation fails!
bool solve_pc_strip_64(const PcParams& pm,
                       const CompiledPcSystem& sys,
                       const V2FountainKernelTable& kt,
                       const uint8_t* const* input_ptrs,
                       size_t off,
                       size_t strip_len,
                       uint8_t* d_stripe,
                       uint8_t* w_buf,
                       uint8_t* shared_stage,
                       uint8_t* ab_buf) noexcept {
    const uint32_t p0 = sys.p0;
    const uint32_t u  = sys.u;
    const uint32_t q  = sys.q;
    const uint32_t m  = pm.tag_m;
    const uint32_t m3 = 3u * m;

    const PeelInput pin{&pm, sys.rx_supp, sys.rx_deg, sys.pkt_count,
                        sys.precode_offsets, sys.precode_cols};

    auto load_rhs_64 = [&](uint16_t row, uint8_t* dst64) noexcept {
        if (row < sys.pkt_count) {
            const uint8_t* src = input_ptrs[row] + off;
            if (strip_len == 64u) {
                std::memcpy(dst64, src, 64u);
            } else {
                std::memcpy(dst64, src, strip_len);
                std::memset(dst64 + strip_len, 0, 64u - strip_len);
            }
        } else {
            std::memset(dst64, 0, 64u);
        }
    };

    // 1. Initialize inactive columns to 0 in d_stripe and compute d_P forward along sparse pivots
    for (uint32_t i = 0u; i < u; ++i) {
        std::memset(d_stripe + static_cast<size_t>(sys.C[p0 + i]) * 64u, 0, 64u);
    }
    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = sys.C[step];
        const uint16_t row = sys.O[step];
        uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
        load_rhs_64(row, dst);
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        get_row_cols(pin, row, &rcols, &rlen);
        for (uint32_t t = 0u; t < rlen; ++t) {
            const uint16_t c = rcols[t];
            if (c != piv_col) {
                kt.xor_64(dst, d_stripe + static_cast<size_t>(c) * 64u);
            }
        }
    }

    // 2. Compute residual RHS e[0..q-1] inside shared_stage, bit-transpose -> w_buf (Q_top*e) & ab_buf (Q_bot*e)
    if (q > 0u) {
        const size_t e_padded_rows = static_cast<size_t>(sys.q_blk) * 8u;
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = sys.O[p0 + m_idx];
            uint8_t* dst = shared_stage + static_cast<size_t>(m_idx) * 64u;
            load_rhs_64(row, dst);
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            get_row_cols(pin, row, &rcols, &rlen);
            for (uint32_t t = 0u; t < rlen; ++t) {
                kt.xor_64(dst, d_stripe + static_cast<size_t>(rcols[t]) * 64u);
            }
        }
        for (size_t z = q; z < e_padded_rows; ++z) {
            std::memset(shared_stage + z * 64u, 0, 64u);
        }
        for (uint32_t bj = 0u; bj < sys.q_blk; ++bj) {
            kt.transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);
        }

        // Check q - r binary consistency equations BEFORE proceeding (using ab_buf as chk_buf)
        if (sys.q_chk > 0u) {
            kt.panel_matvec_64(ab_buf, shared_stage, sys.Q_bot_panels, sys.chk_blk, sys.q_blk);
            const size_t chk_rows = static_cast<size_t>(sys.chk_blk) * 8u;
            for (size_t i = 0u; i < chk_rows; ++i) {
                if (kt.or_reduce_64(ab_buf + i * 64u) != 0u) {
                    return false;
                }
            }
        }

        // Compute w_transposed = Q_top * e_transposed into w_buf (stays bit-transposed!)
        if (sys.r_blk > 0u) {
            kt.panel_matvec_64(w_buf, shared_stage, sys.Q_top_panels, sys.r_blk, sys.q_blk);
        }
    }

    // 3. Bucket-project d_P using original Latin/Triple tags (reusing shared_stage!)
    const size_t m3_padded = static_cast<size_t>(sys.m3_blk) * 8u;
    std::memset(shared_stage, 0, m3_padded * 64u);
    if (pm.tag_dim == 2u) {
        for (uint32_t c = 0u; c < pm.n; ++c) {
            const uint32_t x = sys.tag_coords_latin[c];
            const uint32_t r0 = x / m;
            const uint32_t r1 = x - r0 * m;
            uint32_t r2 = r0 + r1;
            if (r2 >= m) r2 -= m;
            const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
            kt.xor_64(shared_stage + static_cast<size_t>(r0) * 64u, src);
            kt.xor_64(shared_stage + static_cast<size_t>(m + r1) * 64u, src);
            kt.xor_64(shared_stage + static_cast<size_t>(2u * m + r2) * 64u, src);
        }
    } else {
        for (uint32_t c = 0u; c < pm.n; ++c) {
            const uint32_t r0 = sys.tag_coords_triple[static_cast<size_t>(c) * 3u + 0u];
            const uint32_t r1 = sys.tag_coords_triple[static_cast<size_t>(c) * 3u + 1u];
            const uint32_t r2 = sys.tag_coords_triple[static_cast<size_t>(c) * 3u + 2u];
            const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
            kt.xor_64(shared_stage + static_cast<size_t>(r0) * 64u, src);
            kt.xor_64(shared_stage + static_cast<size_t>(m + r1) * 64u, src);
            kt.xor_64(shared_stage + static_cast<size_t>(2u * m + r2) * 64u, src);
        }
    }
    (void)m3;
    for (uint32_t bj = 0u; bj < sys.m3_blk; ++bj) {
        kt.transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);
    }

    // ab_buf (12 blocks = 96 rows) = R * buckets ^ U_p * w (both in bit-transposed form!)
    kt.panel_matvec_64(ab_buf, shared_stage, sys.R_panels, 12u, sys.m3_blk);
    if (sys.r_blk > 0u) {
        kt.panel_matvec_xor_64(ab_buf, w_buf, sys.U_p_panels, 12u, sys.r_blk);
    }
    for (uint32_t bi = 0u; bi < 12u; ++bi) {
        kt.transpose_8x64(ab_buf + static_cast<size_t>(bi) * 512u);
    }

    // Combine A_part (rows 0..47) ^ theta * B_part (rows 48..95) IN-PLACE into rh_buf = ab_buf[0..48*64)!
    // Then if_buf = ab_buf[48*64..96*64) is completely free for the Krylov pencil output!
    uint8_t* rh_buf = ab_buf;
    uint8_t* if_buf = ab_buf + 48u * 64u;
    for (uint32_t r = 0u; r < 48u; ++r) {
        kt.gf64_xor_xt_64(rh_buf + static_cast<size_t>(r) * 64u,
                          if_buf + static_cast<size_t>(r) * 64u);
    }

    // 4. Solve 48 x free_f Krylov pencil (reusing shared_stage as pencil_scratch!) & verify ALL 48 rows
    if (!execute_pencil_schedule_64(*sys.pencil, sys.orig_A, sys.orig_B, kt, rh_buf, if_buf, shared_stage)) {
        return false;
    }

    // 5. Recover I_p = w ^ Y * I_f in-place inside w_buf, then untranspose!
    if (sys.rank_r > 0u) {
        if (sys.free_f > 0u) {
            const size_t f_padded = static_cast<size_t>(sys.f_blk) * 8u;
            for (size_t z = sys.free_f; z < f_padded; ++z) {
                std::memset(if_buf + z * 64u, 0, 64u);
            }
            for (uint32_t bj = 0u; bj < sys.f_blk; ++bj) {
                kt.transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
            }
            kt.panel_matvec_xor_64(w_buf, if_buf, sys.Y_panels, sys.r_blk, sys.f_blk);
            // Untranspose if_buf back so we can write I_f into d_stripe!
            for (uint32_t bj = 0u; bj < sys.f_blk; ++bj) {
                kt.transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
            }
        }
        for (uint32_t bi = 0u; bi < sys.r_blk; ++bi) {
            kt.transpose_8x64(w_buf + static_cast<size_t>(bi) * 512u);
        }
    }

    // 6. Write I_p and I_f into inactive positions of d_stripe, then replay sparse pivots -> exact Z!
    for (uint32_t i = 0u; i < sys.rank_r; ++i) {
        std::memcpy(d_stripe + static_cast<size_t>(sys.C[p0 + sys.piv_cols[i]]) * 64u,
                    w_buf + static_cast<size_t>(i) * 64u, 64u);
    }
    for (uint32_t c = 0u; c < sys.free_f; ++c) {
        std::memcpy(d_stripe + static_cast<size_t>(sys.C[p0 + sys.free_cols[c]]) * 64u,
                    if_buf + static_cast<size_t>(c) * 64u, 64u);
    }
    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = sys.C[step];
        const uint16_t row = sys.O[step];
        uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
        load_rhs_64(row, dst);
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        get_row_cols(pin, row, &rcols, &rlen);
        for (uint32_t t = 0u; t < rlen; ++t) {
            const uint16_t c = rcols[t];
            if (c != piv_col) {
                kt.xor_64(dst, d_stripe + static_cast<size_t>(c) * 64u);
            }
        }
    }

    return true;
}

}  // namespace

// ============================================================================
// Core Internal Entry Points
// ============================================================================

int32_t pc_config_default_internal(Options* out_opts, uint32_t profile) noexcept {
    if (out_opts == nullptr) return kStatusInvalidArgument;
    if (profile == kProfileV1 ||
        profile == kProfileStreamR4 ||
        profile == kProfileStreamT32 ||
        profile == kProfileStreamT64) {
        return kStatusInvalidArgument;
    }

    constexpr bool kExpEnabled =
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        true;
#else
        false;
#endif

    if (profile == kProfileBlockCauchySmall ||
        profile == kProfileBlockB32Heavy ||
        profile == kProfileBlockCauchy32) {
        if (!kExpEnabled) return kStatusUnsupported;
    } else if (profile != kProfileBlockPc && profile != kProfileBlockP32) {
        return kStatusInvalidArgument;
    }

    std::memset(out_opts, 0, sizeof(*out_opts));
    out_opts->struct_size = kV2OptionsSize;
#if defined(SERVAL_C_ABI_VERSION)
    out_opts->abi_version = SERVAL_C_ABI_VERSION;
#else
    out_opts->abi_version = 1u;
#endif
    out_opts->profile = profile;
    out_opts->flags = kFlagBorrowSource | kFlagBorrowRepair;
    out_opts->stripe_group_count = 1u;
    out_opts->role = kRoleUnspecified;
    out_opts->isa = kV2IsaAuto;
    out_opts->coding_law = kLawDefault;
    out_opts->attempt = 0u;

    if (profile == kProfileBlockPc || profile == kProfileBlockP32) {
        out_opts->k = 1024u;
        out_opts->packet_bytes = 1408u;
        out_opts->u_cap = 192u;
    } else if (profile == kProfileBlockCauchySmall) {
        out_opts->k = 256u;
        out_opts->packet_bytes = 64u;
    } else if (profile == kProfileBlockB32Heavy) {
        out_opts->k = 1024u;
        out_opts->packet_bytes = 64u;
    } else if (profile == kProfileBlockCauchy32) {
        out_opts->k = 4096u;
        out_opts->packet_bytes = 64u;
    }
    return kStatusOk;
}

int32_t pc_workspace_bytes_internal(const Options& opts,
                                    size_t* out_bytes,
                                    const void* caller_opts) noexcept {
    if (out_bytes == nullptr || !span_valid(out_bytes, sizeof(size_t))) {
        return kStatusInvalidArgument;
    }
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(caller_opts, kV2OptionsSize, out_bytes, sizeof(size_t))) {
            return kStatusInvalidArgument;
        }
    }
    PcParams pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_pc_options(opts, kRoleUnspecified, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    const uint32_t eff_u_cap = resolve_effective_u_cap(opts, pm);
    const bool need_staging = (opts.role != kRoleEncoder) && !is_borrowing_mode(opts);

    PcArenaLayout lay{};
    if (!compute_pc_arena_layout(pm, eff_u_cap, row_bytes, need_staging, &lay)) {
        return kStatusInvalidSize;
    }
    *out_bytes = lay.total_bytes;
    return kStatusOk;
}

int32_t pc_encode_block_internal(const Options& opts,
                                 const uint8_t* const* src_ptrs,
                                 const uint32_t* repair_ids,
                                 uint8_t* const* out_repairs,
                                 size_t repair_count,
                                 void* workspace,
                                 size_t workspace_bytes,
                                 const void* caller_opts) noexcept {
    PcParams pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_pc_options(opts, kRoleEncoder, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    if (workspace == nullptr) return kStatusInvalidArgument;
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    if (!span_valid(workspace, workspace_bytes)) return kStatusInvalidArgument;
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(workspace, workspace_bytes, caller_opts, kV2OptionsSize)) {
            return kStatusInvalidArgument;
        }
    }

    const uint32_t eff_u_cap = resolve_effective_u_cap(opts, pm);
    PcArenaLayout lay{};
    if (!compute_pc_arena_layout(pm, eff_u_cap, row_bytes, false, &lay)) {
        return kStatusInvalidSize;
    }
    if (workspace_bytes < lay.total_bytes) return kStatusWorkspaceTooSmall;

    if (src_ptrs == nullptr) return kStatusInvalidArgument;
    if (repair_count > 0u && (repair_ids == nullptr || out_repairs == nullptr)) {
        return kStatusInvalidArgument;
    }

    // Validate descriptor arrays don't overlap workspace
    const size_t src_tbl_bytes = static_cast<size_t>(pm.k) * sizeof(const uint8_t*);
    if (!span_valid(src_ptrs, src_tbl_bytes) ||
        ranges_overlap(workspace, workspace_bytes, src_ptrs, src_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    size_t rid_bytes = 0u, out_tbl_bytes = 0u;
    if (repair_count > 0u) {
        if (!checked_mul_sz(repair_count, sizeof(uint32_t), &rid_bytes) ||
            !checked_mul_sz(repair_count, sizeof(uint8_t*), &out_tbl_bytes)) {
            return kStatusInvalidSize;
        }
        if (!span_valid(repair_ids, rid_bytes) || !span_valid(out_repairs, out_tbl_bytes) ||
            ranges_overlap(workspace, workspace_bytes, repair_ids, rid_bytes) ||
            ranges_overlap(workspace, workspace_bytes, out_repairs, out_tbl_bytes)) {
            return kStatusInvalidArgument;
        }
    }

    for (uint32_t i = 0u; i < pm.k; ++i) {
        if (src_ptrs[i] == nullptr || !span_valid(src_ptrs[i], row_bytes) ||
            ranges_overlap(workspace, workspace_bytes, src_ptrs[i], row_bytes)) {
            return kStatusInvalidArgument;
        }
    }
    for (size_t r = 0u; r < repair_count; ++r) {
        if (repair_ids[r] < pm.k) return kStatusInvalidArgument;
        if (out_repairs[r] == nullptr || !span_valid(out_repairs[r], row_bytes) ||
            ranges_overlap(workspace, workspace_bytes, out_repairs[r], row_bytes)) {
            return kStatusInvalidArgument;
        }
        // Output repair buffers must not alias opts, src_ptrs table, repair_ids, or out_repairs table
        if (ranges_overlap(out_repairs[r], row_bytes, src_ptrs, src_tbl_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, repair_ids, rid_bytes) ||
            ranges_overlap(out_repairs[r], row_bytes, out_repairs, out_tbl_bytes) ||
            (caller_opts != nullptr &&
             ranges_overlap(out_repairs[r], row_bytes, caller_opts, kV2OptionsSize))) {
            return kStatusInvalidArgument;
        }
    }

    if (repair_count == 0u) return kStatusOk;

    // Pairwise-disjoint check on out_repairs and out_repairs vs src_ptrs (using workspace scratch,
    // falling back unconditionally to exact quadratic scan if repair_count exceeds arena scratch).
    {
        BumpArena pre_arena;
        pre_arena.init(workspace, workspace_bytes);
        AddrEntry* src_e = nullptr;
        AddrEntry* rep_e = nullptr;
        if (repair_count <= 2u * pm.k) {
            src_e = pre_arena.alloc<AddrEntry>(pm.k);
            rep_e = pre_arena.alloc<AddrEntry>(repair_count);
        }
        if (src_e != nullptr && rep_e != nullptr) {
            for (uint32_t i = 0u; i < pm.k; ++i) {
                src_e[i] = AddrEntry{reinterpret_cast<uintptr_t>(src_ptrs[i]), i, 0u};
            }
            for (size_t r = 0u; r < repair_count; ++r) {
                rep_e[r] = AddrEntry{reinterpret_cast<uintptr_t>(out_repairs[r]),
                                     static_cast<uint32_t>(r), 0u};
            }
            heapsort_addr_entries(src_e, pm.k);
            heapsort_addr_entries(rep_e, repair_count);
            for (size_t r = 1u; r < repair_count; ++r) {
                if (rep_e[r].lo < rep_e[r - 1u].lo + row_bytes) {
                    return kStatusInvalidArgument;
                }
            }
            size_t si = 0u, ri = 0u;
            while (si < pm.k && ri < repair_count) {
                const uintptr_t s_lo = src_e[si].lo;
                const uintptr_t r_lo = rep_e[ri].lo;
                if (s_lo + row_bytes <= r_lo) {
                    ++si;
                } else if (r_lo + row_bytes <= s_lo) {
                    ++ri;
                } else {
                    return kStatusInvalidArgument;
                }
            }
        } else {
            for (size_t r = 0u; r < repair_count; ++r) {
                for (size_t q = r + 1u; q < repair_count; ++q) {
                    if (ranges_overlap(out_repairs[r], row_bytes, out_repairs[q], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
                for (uint32_t i = 0u; i < pm.k; ++i) {
                    if (ranges_overlap(out_repairs[r], row_bytes, src_ptrs[i], row_bytes)) {
                        return kStatusInvalidArgument;
                    }
                }
            }
        }
    }

    PcPrfKeys keys{};
    derive_pc_prf_keys(opts, &keys);

    BumpArena arena;
    arena.init(workspace, workspace_bytes);

    CompiledPcSystem sys{};
    const int32_t crc = compile_pc_system(pm, keys, eff_u_cap, nullptr, pm.k, &arena, &sys);
    if (crc != kStatusOk) {
        return (crc == kStatusNeedMorePackets) ? kStatusInternalError : crc;
    }

    // Allocate Phase-4 striped buffers
    const size_t n = pm.n;
    const size_t q_blk = sys.q_blk;
    const size_t m3_blk = sys.m3_blk;
    const size_t e_bytes = ((q_blk > 1u) ? q_blk : 1u) * 512u;
    const size_t b_bytes = m3_blk * 512u;
    const size_t p_bytes = (2u * 48u + 2u) * 64u;
    size_t shared_bytes = e_bytes;
    if (b_bytes > shared_bytes) shared_bytes = b_bytes;
    if (p_bytes > shared_bytes) shared_bytes = p_bytes;

    uint8_t* d_stripe     = arena.alloc<uint8_t>(n * 64u);
    uint8_t* w_buf        = arena.alloc<uint8_t>(((q_blk > 1u) ? q_blk : 1u) * 512u);
    uint8_t* shared_stage = arena.alloc<uint8_t>(shared_bytes);
    uint8_t* ab_buf       = arena.alloc<uint8_t>(12u * 512u);
    if (d_stripe == nullptr || w_buf == nullptr || shared_stage == nullptr || ab_buf == nullptr) {
        return kStatusWorkspaceTooSmall;
    }

    // Validate all repair_ids supports before mutating out_repairs (16-attempt check)
    for (size_t r = 0u; r < repair_count; ++r) {
        uint16_t tmp_c[6];
        uint8_t tmp_d = 0u;
        const int32_t src = sample_pc_support(pm, keys, repair_ids[r], tmp_c, &tmp_d);
        if (src != kStatusOk) return src;
    }

    // Striped 64-byte solve + emit all repair_count packets!
    for (size_t off = 0u; off < row_bytes; off += 64u) {
        const size_t strip_len = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
        if (!solve_pc_strip_64(pm, sys, *kt, src_ptrs, off, strip_len,
                               d_stripe, w_buf, shared_stage, ab_buf)) {
            return kStatusInternalError;
        }
        alignas(64) uint8_t acc64[64];
        for (size_t r = 0u; r < repair_count; ++r) {
            uint16_t cols[6];
            uint8_t deg = 0u;
            (void)sample_pc_support(pm, keys, repair_ids[r], cols, &deg);
            std::memcpy(acc64, d_stripe + static_cast<size_t>(cols[0]) * 64u, 64u);
            for (uint32_t j = 1u; j < deg; ++j) {
                kt->xor_64(acc64, d_stripe + static_cast<size_t>(cols[j]) * 64u);
            }
            std::memcpy(out_repairs[r] + off, acc64, strip_len);
        }
    }

    return kStatusOk;
}

int32_t pc_decode_block_internal(const Options& opts,
                                 const uint32_t* pkt_ids,
                                 uint8_t* const* pkt_slots,
                                 size_t pkt_count,
                                 uint8_t* const* out_sources,
                                 void* workspace,
                                 size_t workspace_bytes,
                                 PcDecodeDiagnostics* opt_diag,
                                 const void* caller_opts) noexcept {
    PcParams pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_pc_options(opts, kRoleDecoder, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    const bool borrow = is_borrowing_mode(opts);
    const uint32_t eff_u_cap = resolve_effective_u_cap(opts, pm);
    const size_t k = pm.k;
    const size_t k_plus_2 = k + 2u;

    // 1. Validate workspace & basic pointers BEFORE touching any byte
    if (workspace == nullptr) return kStatusInvalidArgument;
    if (!is_aligned_64(workspace)) return kStatusBadAlignment;
    if (!span_valid(workspace, workspace_bytes)) return kStatusInvalidArgument;
    if (caller_opts != nullptr) {
        if (!span_valid(caller_opts, kV2OptionsSize) ||
            ranges_overlap(workspace, workspace_bytes, caller_opts, kV2OptionsSize)) {
            return kStatusInvalidArgument;
        }
    }

    PcArenaLayout lay{};
    if (!compute_pc_arena_layout(pm, eff_u_cap, row_bytes, !borrow, &lay)) {
        return kStatusInvalidSize;
    }
    if (workspace_bytes < lay.total_bytes) return kStatusWorkspaceTooSmall;

    if (pkt_count < k) return kStatusNeedMorePackets;
    if (pkt_count > k_plus_2) return kStatusInvalidArgument;
    if (pkt_ids == nullptr || pkt_slots == nullptr || out_sources == nullptr) {
        return kStatusInvalidArgument;
    }

    const size_t num_slots = borrow ? k_plus_2 : pkt_count;
    const size_t pid_bytes = pkt_count * sizeof(uint32_t);
    const size_t pslot_tbl_bytes = num_slots * sizeof(uint8_t*);
    const size_t osrc_tbl_bytes = k * sizeof(uint8_t*);

    if (!span_valid(pkt_ids, pid_bytes) ||
        !span_valid(pkt_slots, pslot_tbl_bytes) ||
        !span_valid(out_sources, osrc_tbl_bytes)) {
        return kStatusInvalidArgument;
    }
    if (ranges_overlap(workspace, workspace_bytes, pkt_ids, pid_bytes) ||
        ranges_overlap(workspace, workspace_bytes, pkt_slots, pslot_tbl_bytes) ||
        ranges_overlap(workspace, workspace_bytes, out_sources, osrc_tbl_bytes)) {
        return kStatusInvalidArgument;
    }

    // 2. Validate strictly increasing pkt_ids (reject duplicates / out-of-order)
    uint32_t num_surv_sys = 0u;
    for (size_t i = 0u; i < pkt_count; ++i) {
        if (i > 0u) {
            if (pkt_ids[i] == pkt_ids[i - 1u]) return kStatusDuplicatePacket;
            if (pkt_ids[i] < pkt_ids[i - 1u]) return kStatusInvalidArgument;
        }
        if (pkt_ids[i] < pm.k) {
            ++num_surv_sys;
        }
    }

    // 3. Validate alignment, non-null, valid spans, and writable-buffer disjointness.
    //    When !borrow, pkt_slots[0..pkt_count-1] are strictly read-only inputs: read/read overlap
    //    with other pkt_slots, pkt_ids, descriptor tables, or opts is permitted (only writable
    //    workspace and writable out_sources must remain disjoint from pkt_slots).
    for (size_t m = 0u; m < num_slots; ++m) {
        if (pkt_slots[m] == nullptr || !span_valid(pkt_slots[m], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow && !is_aligned_64(pkt_slots[m])) {
            return kStatusBadAlignment;
        }
        if (ranges_overlap(pkt_slots[m], row_bytes, workspace, workspace_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow) {
            if (ranges_overlap(pkt_slots[m], row_bytes, pkt_ids, pid_bytes) ||
                ranges_overlap(pkt_slots[m], row_bytes, pkt_slots, pslot_tbl_bytes) ||
                ranges_overlap(pkt_slots[m], row_bytes, out_sources, osrc_tbl_bytes) ||
                (caller_opts != nullptr &&
                 ranges_overlap(pkt_slots[m], row_bytes, caller_opts, kV2OptionsSize))) {
                return kStatusInvalidArgument;
            }
        }
    }
    for (size_t i = 0u; i < k; ++i) {
        if (out_sources[i] == nullptr || !span_valid(out_sources[i], row_bytes)) {
            return kStatusInvalidArgument;
        }
        if (borrow && !is_aligned_64(out_sources[i])) {
            return kStatusBadAlignment;
        }
        if (ranges_overlap(out_sources[i], row_bytes, workspace, workspace_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, pkt_ids, pid_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, pkt_slots, pslot_tbl_bytes) ||
            ranges_overlap(out_sources[i], row_bytes, out_sources, osrc_tbl_bytes) ||
            (caller_opts != nullptr &&
             ranges_overlap(out_sources[i], row_bytes, caller_opts, kV2OptionsSize))) {
            return kStatusInvalidArgument;
        }
    }

    // 4. O(N log N) pairwise-disjointness & exact borrow/alias contract verification
    // Reserve staging area at the TOP of workspace when !borrow so arena stays cleanly bounded.
    const size_t arena_cap = workspace_bytes - lay.staging_bytes;
    uint8_t* staging_base = static_cast<uint8_t*>(workspace) + arena_cap;

    BumpArena arena;
    arena.init(workspace, arena_cap);

    uint8_t*  sys_present = arena.alloc<uint8_t>((k + 7u) / 8u);
    uint16_t* out_to_slot = arena.alloc<uint16_t>(k_plus_2);  // for i < k: slot index if aliased, else 0xFFFF
    if (sys_present == nullptr || out_to_slot == nullptr) {
        return kStatusWorkspaceTooSmall;
    }
    std::memset(sys_present, 0, (k + 7u) / 8u);
    for (size_t i = 0u; i < k_plus_2; ++i) out_to_slot[i] = 0xFFFFu;
    for (size_t j = 0u; j < pkt_count; ++j) {
        if (pkt_ids[j] < pm.k) {
            const uint32_t sid = pkt_ids[j];
            sys_present[sid >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (sid & 7u));
        }
    }

    {
        const size_t sort_mark = arena.mark();
        AddrEntry* s_ent = arena.alloc<AddrEntry>(num_slots);
        AddrEntry* o_ent = arena.alloc<AddrEntry>(k);
        if (s_ent == nullptr || o_ent == nullptr) return kStatusWorkspaceTooSmall;

        bool s_sorted = true;
        for (size_t m = 0u; m < num_slots; ++m) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(pkt_slots[m]);
            s_ent[m] = AddrEntry{lo, static_cast<uint32_t>(m), 0u};
            if (m > 0u) {
                if (borrow ? (lo < s_ent[m - 1u].lo + row_bytes) : (lo < s_ent[m - 1u].lo)) {
                    s_sorted = false;
                }
            }
        }
        if (!s_sorted) {
            heapsort_addr_entries(s_ent, num_slots);
            if (borrow) {
                for (size_t m = 1u; m < num_slots; ++m) {
                    if (s_ent[m].lo < s_ent[m - 1u].lo + row_bytes) {
                        return kStatusInvalidArgument;
                    }
                }
            }
        }

        bool o_sorted = true;
        for (size_t i = 0u; i < k; ++i) {
            const uintptr_t lo = reinterpret_cast<uintptr_t>(out_sources[i]);
            o_ent[i] = AddrEntry{lo, static_cast<uint32_t>(i), 0u};
            if (i > 0u && lo < o_ent[i - 1u].lo + row_bytes) o_sorted = false;
        }
        if (!o_sorted) {
            heapsort_addr_entries(o_ent, k);
            for (size_t i = 1u; i < k; ++i) {
                if (o_ent[i].lo < o_ent[i - 1u].lo + row_bytes) {
                    return kStatusInvalidArgument;
                }
            }
        }

        // Two-pointer sweep between sorted pkt_slots and sorted out_sources.
        // Because every interval has identical width row_bytes, both left and right endpoints
        // are non-decreasing even when !borrow allows read/read overlap among pkt_slots.
        size_t si = 0u, oi = 0u;
        while (si < num_slots && oi < k) {
            const uintptr_t s_lo = s_ent[si].lo;
            const uintptr_t o_lo = o_ent[oi].lo;
            if (s_lo + row_bytes <= o_lo) {
                ++si;
            } else if (o_lo + row_bytes <= s_lo) {
                ++oi;
            } else {
                // Overlap detected!
                if (!borrow) {
                    return kStatusInvalidArgument;  // Non-borrowing branch forbids ALL overlaps
                }
                if (s_lo != o_lo) {
                    return kStatusInvalidArgument;  // Zero partial byte overlaps permitted
                }
                const uint32_t slot_m = s_ent[si].idx;
                const uint32_t out_i  = o_ent[oi].idx;
                const bool slot_is_surv_sys = (slot_m < pkt_count) && (pkt_ids[slot_m] < pm.k);
                const bool out_is_surv_sys  = ((sys_present[out_i >> 3u] >> (out_i & 7u)) & 1u) != 0u;
                if (slot_is_surv_sys) {
                    // Rule 1: surviving systematic slot may ONLY alias its own identity out_sources[pkt_ids[slot_m]]
                    if (pkt_ids[slot_m] != out_i) {
                        return kStatusInvalidArgument;
                    }
                } else {
                    // Rule 2: non-systematic (repair or spare) slot may ONLY alias a MISSING systematic source
                    if (out_is_surv_sys) {
                        return kStatusInvalidArgument;
                    }
                }
                out_to_slot[out_i] = static_cast<uint16_t>(slot_m);
                ++si;
                ++oi;
            }
        }
        arena.rewind(sort_mark);
    }

    // Zero-loss fastpath when ALL K systematic packets arrived and NO redundant repairs need verification
    if (num_surv_sys == pm.k && pkt_count == k) {
        for (size_t i = 0u; i < k; ++i) {
            if (out_sources[i] != pkt_slots[i]) {
                std::memcpy(out_sources[i], pkt_slots[i], row_bytes);
            }
        }
        if (opt_diag != nullptr) {
            std::memset(opt_diag, 0, sizeof(*opt_diag));
            opt_diag->workspace_used_bytes = arena.peak;
        }
        return kStatusOk;
    }

    // 5. Phase-1 Symbolic Preflight Compilation (ZERO payload bytes touched!)
    PcPrfKeys keys{};
    derive_pc_prf_keys(opts, &keys);

    CompiledPcSystem sys{};
    const int32_t crc = compile_pc_system(pm, keys, eff_u_cap, pkt_ids,
                                          static_cast<uint32_t>(pkt_count), &arena, &sys);
    if (crc != kStatusOk) return crc;

    // 6. Allocate Phase-4 striped workspace buffers
    const size_t n = pm.n;
    const size_t q_blk = sys.q_blk;
    const size_t m3_blk = sys.m3_blk;
    const size_t e_bytes = ((q_blk > 1u) ? q_blk : 1u) * 512u;
    const size_t b_bytes = m3_blk * 512u;
    const size_t p_bytes = (2u * 48u + 2u) * 64u;
    size_t shared_bytes = e_bytes;
    if (b_bytes > shared_bytes) shared_bytes = b_bytes;
    if (p_bytes > shared_bytes) shared_bytes = p_bytes;

    uint8_t* d_stripe     = arena.alloc<uint8_t>(n * 64u);
    uint8_t* w_buf        = arena.alloc<uint8_t>(((q_blk > 1u) ? q_blk : 1u) * 512u);
    uint8_t* shared_stage = arena.alloc<uint8_t>(shared_bytes);
    uint8_t* ab_buf       = arena.alloc<uint8_t>(12u * 512u);
    if (d_stripe == nullptr || w_buf == nullptr || shared_stage == nullptr || ab_buf == nullptr) {
        return kStatusWorkspaceTooSmall;
    }

    // Pre-check that every missing systematic packet's support(K, id) succeeds (16-attempt check)
    // BEFORE Phase-2 Destructive Payload Execution begins!
    for (uint32_t i = 0u; i < pm.k; ++i) {
        if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) == 0u) {
            uint16_t tmp_c[6];
            uint8_t tmp_d = 0u;
            const int32_t src = sample_pc_support(pm, keys, i, tmp_c, &tmp_d);
            if (src != kStatusOk) return src;
        }
    }

    // 7. Assign a unique writable non-systematic destination slot for each missing systematic packet!
    //    - Borrowing branch: use out_to_slot[i] directly if caller aliased out_sources[i] to a
    //      non-systematic pkt_slots[m]; otherwise assign an unused non-systematic pkt_slots[m]
    //      (always exists since total non-systematic slots = (K+2) - num_surv_sys = num_missing + 2!).
    //    - Non-borrowing branch: stage into workspace's internal staging_base[0 .. K+1] so BOTH
    //      pkt_slots and out_sources remain 100% untouched on INCONSISTENT_EQUATION.
    const size_t stage_stride = row_bytes;
    if (borrow) {
        // Track which non-systematic slots in [0 .. K+1] are already claimed by aliased out_sources
        // Reuse shared_stage temporarily (before strip loop, >= 13,312 B >> 2,049 B) as claimed bitset!
        const size_t claim_bytes = (k_plus_2 + 7u) / 8u;
        std::memset(shared_stage, 0, claim_bytes);
        for (size_t j = 0u; j < pkt_count; ++j) {
            if (pkt_ids[j] < pm.k) {
                shared_stage[j >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (j & 7u));
            }
        }
        for (size_t i = 0u; i < k; ++i) {
            if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) == 0u && out_to_slot[i] != 0xFFFFu) {
                const uint16_t m = out_to_slot[i];
                shared_stage[m >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (m & 7u));
            }
        }
        uint32_t free_cursor = 0u;
        for (size_t i = 0u; i < k; ++i) {
            if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) == 0u && out_to_slot[i] == 0xFFFFu) {
                while (free_cursor < k_plus_2 &&
                       ((shared_stage[free_cursor >> 3u] >> (free_cursor & 7u)) & 1u) != 0u) {
                    ++free_cursor;
                }
                if (free_cursor >= k_plus_2) return kStatusInternalError;
                out_to_slot[i] = static_cast<uint16_t>(free_cursor);
                shared_stage[free_cursor >> 3u] |= static_cast<uint8_t>(uint8_t{1u} << (free_cursor & 7u));
                ++free_cursor;
            }
        }
    } else {
        uint32_t next_slot = 0u;
        for (size_t i = 0u; i < k; ++i) {
            if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) == 0u) {
                out_to_slot[i] = static_cast<uint16_t>(next_slot++);
            }
        }
    }

    // 8. Phase-2 Striped 64-Byte Payload Execution
    //    - Reads pkt_slots[0..pkt_count-1][off..off+strip_len-1]
    //    - Verifies ALL q - r binary consistency equations AND ALL 48 heavy equations on every strip
    //    - Writes missing systematic packets into assigned non-systematic slot (borrow) or staging_base (!borrow)
    //    - NEVER writes any surviving systematic pkt_slots[j] or disjoint out_sources[i] before all strips pass!
    const uint8_t* const* const_pkt_slots = reinterpret_cast<const uint8_t* const*>(pkt_slots);
    for (size_t off = 0u; off < row_bytes; off += 64u) {
        const size_t strip_len = (row_bytes - off < 64u) ? (row_bytes - off) : 64u;
        if (!solve_pc_strip_64(pm, sys, *kt, const_pkt_slots, off, strip_len,
                               d_stripe, w_buf, shared_stage, ab_buf)) {
            return kStatusInconsistentEquation;
        }
        alignas(64) uint8_t acc64[64];
        for (uint32_t i = 0u; i < pm.k; ++i) {
            if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) != 0u) continue;
            uint16_t cols[6];
            uint8_t deg = 0u;
            (void)sample_pc_support(pm, keys, i, cols, &deg);
            std::memcpy(acc64, d_stripe + static_cast<size_t>(cols[0]) * 64u, 64u);
            for (uint32_t j = 1u; j < deg; ++j) {
                kt->xor_64(acc64, d_stripe + static_cast<size_t>(cols[j]) * 64u);
            }
            uint8_t* dst_slot = borrow
                ? pkt_slots[out_to_slot[i]]
                : (staging_base + static_cast<size_t>(out_to_slot[i]) * stage_stride);
            std::memcpy(dst_slot + off, acc64, strip_len);
        }
    }

    // 9. All consistency & heavy equations passed across ALL strips! Final publication into out_sources:
    //    - Surviving systematics: copy if out_sources[sid] != pkt_slots[j]
    //    - Missing systematics: copy from assigned slot if dst_slot != out_sources[i]
    for (size_t j = 0u; j < pkt_count; ++j) {
        if (pkt_ids[j] < pm.k) {
            const uint32_t sid = pkt_ids[j];
            if (out_sources[sid] != pkt_slots[j]) {
                std::memcpy(out_sources[sid], pkt_slots[j], row_bytes);
            }
        }
    }
    for (size_t i = 0u; i < k; ++i) {
        if (((sys_present[i >> 3u] >> (i & 7u)) & 1u) != 0u) continue;
        const uint8_t* src_slot = borrow
            ? pkt_slots[out_to_slot[i]]
            : (staging_base + static_cast<size_t>(out_to_slot[i]) * stage_stride);
        if (out_sources[i] != src_slot) {
            std::memcpy(out_sources[i], src_slot, row_bytes);
        }
    }

    if (opt_diag != nullptr) {
        opt_diag->u = sys.u;
        opt_diag->rank_r = sys.rank_r;
        opt_diag->free_f = sys.free_f;
        opt_diag->pencil_core_dim = sys.pencil->core_dim;
        opt_diag->pencil_num_chains = sys.pencil->num_chains;
        opt_diag->pencil_total_shifts = sys.pencil->total_shifts;
        opt_diag->workspace_used_bytes = arena.peak + lay.staging_bytes;
    }

    return kStatusOk;
}

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
int32_t pc_peel_only_for_verify(const Options& opts,
                                const uint32_t* pkt_ids,
                                size_t pkt_count,
                                uint32_t* out_u,
                                uint32_t* out_rank,
                                uint32_t* out_free,
                                bool* out_full_rank,
                                void* workspace,
                                size_t workspace_bytes) noexcept {
    PcParams pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_pc_options(opts, kRoleDecoder, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;
    if (pkt_ids == nullptr || workspace == nullptr || !is_aligned_64(workspace)) {
        return kStatusInvalidArgument;
    }
    if (pkt_count < pm.k || pkt_count > pm.k + 2u) return kStatusInvalidArgument;

    PcPrfKeys keys{};
    derive_pc_prf_keys(opts, &keys);

    BumpArena arena;
    arena.init(workspace, workspace_bytes);

    CompiledPcSystem sys{};
    const uint32_t eff_u_cap = resolve_effective_u_cap(opts, pm);
    const int32_t crc = compile_pc_system(pm, keys, eff_u_cap, pkt_ids,
                                          static_cast<uint32_t>(pkt_count), &arena, &sys);
    if (out_u != nullptr) *out_u = sys.u;
    if (out_rank != nullptr) *out_rank = sys.rank_r;
    if (out_free != nullptr) *out_free = sys.free_f;
    if (out_full_rank != nullptr) *out_full_rank = (crc == kStatusOk);
    return crc;
}

int32_t pc_measure_compiled_systematic_plan_bytes(const Options& opts,
                                                  void* workspace,
                                                  size_t workspace_bytes,
                                                  size_t* out_plan_bytes) noexcept {
    if (out_plan_bytes == nullptr || workspace == nullptr || !is_aligned_64(workspace)) {
        return kStatusInvalidArgument;
    }
    PcParams pm{};
    size_t row_bytes = 0u;
    const V2FountainKernelTable* kt = nullptr;
    const int32_t vrc = validate_pc_options(opts, kRoleEncoder, &pm, &row_bytes, &kt);
    if (vrc != kStatusOk) return vrc;

    PcPrfKeys keys{};
    derive_pc_prf_keys(opts, &keys);

    BumpArena arena;
    arena.init(workspace, workspace_bytes);

    CompiledPcSystem sys{};
    const uint32_t eff_u_cap = resolve_effective_u_cap(opts, pm);
    const int32_t crc = compile_pc_system(pm, keys, eff_u_cap, nullptr, pm.k, &arena, &sys);
    if (crc != kStatusOk) return crc;

    // Sum exact compact persistent footprint of the compiled systematic encoder plan.
    const size_t pre_nnz = sys.precode_offsets[pm.s];
    const size_t tag_coords_bytes =
        (pm.tag_dim == 2u) ? (static_cast<size_t>(pm.n) * sizeof(uint16_t))
                           : (size_t{3u} * static_cast<size_t>(pm.n) * sizeof(uint8_t));
    size_t bytes = 0u;
    bytes += (static_cast<size_t>(pm.s) + 1u) * sizeof(uint32_t);             // precode_offsets
    bytes += pre_nnz * sizeof(uint16_t);                                      // precode_cols
    bytes += tag_coords_bytes;                                                // Latin/Triple coords
    bytes += size_t{3u} * static_cast<size_t>(pm.tag_m) * sizeof(Tag96);      // tag_R
    bytes += static_cast<size_t>(pm.n) * sizeof(uint16_t);                    // C[n]
    bytes += (static_cast<size_t>(pm.k) + pm.s) * sizeof(uint16_t);           // O[K+s]
    bytes += static_cast<size_t>(sys.rank_r) * sizeof(uint16_t);              // piv_cols
    bytes += static_cast<size_t>(sys.free_f) * sizeof(uint16_t);              // free_cols
    bytes += sizeof(PencilSchedule);                                          // 2,432 B pencil
    bytes += size_t{48u} * sizeof(uint64_t) * 2u;                             // orig_A + orig_B
    bytes += static_cast<size_t>(sys.r_blk) * sys.q_blk * sizeof(uint64_t);   // Q_top_panels
    bytes += static_cast<size_t>(sys.r_blk) * sys.f_blk * sizeof(uint64_t);   // Y_panels
    bytes += size_t{12u} * sys.r_blk * sizeof(uint64_t);                      // U_p_panels
    bytes += size_t{12u} * sys.m3_blk * sizeof(uint64_t);                     // R_panels
    *out_plan_bytes = bytes;
    return kStatusOk;
}
#endif

// ============================================================================
// C99 ABI Bridge (called from src/serval_v2_c.cpp when SERVAL_ENABLE_V2_FOUNTAIN=1)
// ============================================================================

#if defined(SERVAL_V2_ISA_AUTO)

namespace {

inline Options from_c_opts(const serval_v2_options_t& c) noexcept {
    Options o;
    std::memcpy(&o, &c, sizeof(o));
    return o;
}

}  // namespace

serval_status_t config_default(serval_v2_options_t* out_opts,
                               serval_wire_profile_t profile) noexcept {
    if (out_opts == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    Options o{};
    const int32_t rc = pc_config_default_internal(&o, profile);
    if (rc == kStatusOk) {
        std::memcpy(out_opts, &o, sizeof(*out_opts));
    }
    return static_cast<serval_status_t>(rc);
}

serval_status_t workspace_bytes(const serval_v2_options_t* opts,
                                size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    const Options o = from_c_opts(*opts);
    return static_cast<serval_status_t>(pc_workspace_bytes_internal(o, out_bytes, opts));
}

serval_status_t encode_block(const serval_v2_options_t* opts,
                             const uint8_t* const* src_ptrs,
                             const uint32_t* repair_ids,
                             uint8_t* const* out_repairs,
                             size_t repair_count,
                             void* workspace,
                             size_t workspace_bytes) noexcept {
    if (opts == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    const Options o = from_c_opts(*opts);
    return static_cast<serval_status_t>(pc_encode_block_internal(
        o, src_ptrs, repair_ids, out_repairs, repair_count, workspace, workspace_bytes, opts));
}

serval_status_t decode_block(const serval_v2_options_t* opts,
                             const uint32_t* pkt_ids,
                             uint8_t* const* pkt_slots,
                             size_t pkt_count,
                             uint8_t* const* out_sources,
                             void* workspace,
                             size_t workspace_bytes) noexcept {
    if (opts == nullptr) return SERVAL_STATUS_INVALID_ARGUMENT;
    const Options o = from_c_opts(*opts);
    return static_cast<serval_status_t>(pc_decode_block_internal(
        o, pkt_ids, pkt_slots, pkt_count, out_sources, workspace, workspace_bytes, nullptr, opts));
}

#endif  // defined(SERVAL_V2_ISA_AUTO)

}  // namespace fountain
}  // namespace v2
}  // namespace serval
