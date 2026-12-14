// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/v2_stream/m2_dec.hpp"

#include <cstring>
#include <new>
#include <type_traits>

namespace serval::v2::stream {

namespace {

template <typename T>
[[nodiscard]] inline T* start_trivial_array(uint8_t* ptr, size_t count) noexcept {
    static_assert(std::is_trivial_v<T>);
    if (count == 0u) {
        return nullptr;
    }
    return ::new (static_cast<void*>(ptr)) T[count];
}

inline constexpr uint64_t kM2DecMagic = 0x5356324D32444543ULL;  // "SV2M2DEC"
inline constexpr uint16_t kInvalidIdx = 0xFFFFu;

enum class VarState : uint8_t {
    Empty = 0u,
    Free = 1u,
    Pivot = 2u,
};

enum class DeliverySlotKind : uint8_t {
    Ring = 0u,
    PivotRhs = 1u,
    TransientScratch = 2u,
};

struct alignas(16) RingTag {
    uint64_t seq;
    uint32_t valid;
    uint32_t pinned_delivery;
};
static_assert(sizeof(RingTag) == 16u && std::is_trivial_v<RingTag>);

struct alignas(16) DeferredTag {
    uint64_t repair_ord;
    uint64_t newest_seq;
    uint32_t valid;
    uint32_t wire_bytes;
    uint64_t pad;
};
static_assert(sizeof(DeferredTag) == 32u && std::is_trivial_v<DeferredTag>);

struct alignas(16) PivotMeta {
    uint16_t piv_var;
    uint16_t free_nnz;
    uint8_t  valid;
    uint8_t  pinned_delivery;
    uint16_t pad0;
    uint64_t piv_seq;
    uint64_t pad1;
    uint64_t pad2;
};
static_assert(sizeof(PivotMeta) == 32u && std::is_trivial_v<PivotMeta>);

struct alignas(16) VarMeta {
    uint64_t seq;
    uint16_t piv_row;
    uint16_t ref_count;
    uint8_t  state;  // VarState
    uint8_t  pad0[3];
    uint64_t pad1;
    uint64_t pad2;
};
static_assert(sizeof(VarMeta) == 32u && std::is_trivial_v<VarMeta>);

struct alignas(16) DeliveryEntry {
    uint64_t seq;
    uint32_t pkt_len;
    uint16_t slot_idx;
    uint8_t  slot_kind;
    uint8_t  pad;
};
static_assert(sizeof(DeliveryEntry) == 16u && std::is_trivial_v<DeliveryEntry>);

struct M2Layout {
    size_t hdr_bytes = 0u;
    size_t ring_off = 0u;
    size_t ring_tags_off = 0u;
    size_t def_off = 0u;
    size_t def_tags_off = 0u;
    size_t rhs_off = 0u;
    size_t rref_off = 0u;
    size_t piv_meta_off = 0u;
    size_t var_meta_off = 0u;
    size_t cache_off = 0u;
    size_t shadow_off = 0u;
    size_t cache_present_off = 0u;
    size_t scratch_pkt_off = 0u;
    size_t scalar_scratch_off = 0u;
    size_t delivery_off = 0u;
    size_t total_bytes = 0u;

    uint32_t ring_cap = 0u;
    uint32_t def_cap = 0u;
    uint32_t u_cap = 0u;
    uint32_t v_max = 0u;
    uint32_t cache_slots = 0u;
    uint32_t m_mom = 0u;
    size_t coded_bytes = 0u;
    R4ProfileParams r4{};
};

[[nodiscard]] bool is_all_zero_bytes(const uint8_t* p, size_t n) noexcept {
    uint8_t acc = 0u;
    for (size_t i = 0u; i < n; ++i) {
        acc = static_cast<uint8_t>(acc | p[i]);
    }
    return acc == 0u;
}

}  // namespace

struct alignas(64) M2Decoder {
    uint64_t magic = 0u;
    serval_v2_options_t opts{};
    R4ProfileParams r4{};
    const serval::KernelTable* kt = nullptr;

    void* workspace_base = nullptr;
    size_t workspace_bytes = 0u;
    size_t coded_bytes = 0u;

    uint32_t ring_cap = 0u;
    uint32_t def_cap = 0u;
    uint32_t u_cap = 0u;
    uint32_t v_max = 0u;
    uint32_t m_mom = 0u;
    uint32_t cache_slots = 0u;
    bool ref_shake128 = false;

    // Sub-arena pointers inside caller workspace.
    uint8_t* ring_data = nullptr;
    RingTag* ring_tags = nullptr;
    uint8_t* def_data = nullptr;
    DeferredTag* def_tags = nullptr;
    uint8_t* rhs_data = nullptr;
    uint32_t* rref = nullptr;
    PivotMeta* piv_meta = nullptr;
    VarMeta* var_meta = nullptr;
    uint8_t* cache_data = nullptr;    // [L bins | m_mom moments]
    uint8_t* shadow_data = nullptr;   // [L bins | m_mom moments]
    uint64_t* cache_present = nullptr; // ring_cap-entry seq tag: cache_present[s % R] == s + 1 iff s is in cache
    uint8_t* scratch_pkt = nullptr;   // 8 * coded_bytes
    uint32_t* scalar_scratch = nullptr; // 4 * v_max u32 + aux u16 scratch
    DeliveryEntry* delivery_q = nullptr; // (u_cap + 1) entries

    // Runtime state.
    bool has_any_event = false;
    uint64_t high_end = 0u;
    uint32_t active_pivots = 0u;
    uint32_t active_vars = 0u;
    uint32_t deferred_count = 0u;

    // Delivery queue state.
    uint32_t delivery_head = 0u;
    uint32_t delivery_count = 0u;
    bool transient_pinned = false;

    // Known-source cache state.
    bool cache_valid = false;
    uint64_t cache_q = 0u;
    uint64_t cache_lo = 0u;
    uint64_t cache_hi = 0u;
    uint32_t cache_count = 0u;

    // Diagnostics / witness counters.
    M2DecStats stats{};
};

namespace {

[[nodiscard]] bool compute_m2_layout(const serval_v2_options_t& opts, M2Layout& out) noexcept {
    R4ProfileParams pp{};
    if (!r4_get_profile_params(opts.w, pp)) {
        return false;
    }
    const uint32_t m_mom = (opts.coding_law == SERVAL_V2_LAW_R6_ORTHO) ? 6u : 4u;
    const uint32_t ring_cap = opts.w + opts.reorder_capacity + 128u;
    const uint32_t def_cap = opts.pending_capacity;
    const uint32_t u_cap = opts.u_cap;
    const uint32_t v_max = opts.v_max;
    const uint32_t cache_slots = pp.L + m_mom;
    const size_t coded_bytes = static_cast<size_t>(opts.packet_bytes);

    out = M2Layout{};
    out.r4 = pp;
    out.ring_cap = ring_cap;
    out.def_cap = def_cap;
    out.u_cap = u_cap;
    out.v_max = v_max;
    out.m_mom = m_mom;
    out.cache_slots = cache_slots;
    out.coded_bytes = coded_bytes;

    size_t cur = 0u;
    auto alloc = [&](size_t bytes, size_t& off) noexcept -> bool {
        size_t aligned = 0u;
        if (!align_up_64(bytes, aligned)) {
            return false;
        }
        off = cur;
        return checked_add_sz(cur, aligned, cur);
    };

    size_t sz = 0u;
    if (!alloc(sizeof(M2Decoder), out.hdr_bytes)) return false;

    if (!checked_mul_sz(ring_cap, coded_bytes, sz) || !alloc(sz, out.ring_off)) return false;
    if (!checked_mul_sz(ring_cap, sizeof(RingTag), sz) || !alloc(sz, out.ring_tags_off)) return false;

    if (!checked_mul_sz(def_cap, coded_bytes, sz) || !alloc(sz, out.def_off)) return false;
    if (!checked_mul_sz(def_cap, sizeof(DeferredTag), sz) || !alloc(sz, out.def_tags_off)) return false;

    if (!checked_mul_sz(u_cap, coded_bytes, sz) || !alloc(sz, out.rhs_off)) return false;
    size_t uv = 0u;
    if (!checked_mul_sz(u_cap, v_max, uv) || !checked_mul_sz(uv, sizeof(uint32_t), sz) ||
        !alloc(sz, out.rref_off)) return false;
    if (!checked_mul_sz(u_cap, sizeof(PivotMeta), sz) || !alloc(sz, out.piv_meta_off)) return false;
    if (!checked_mul_sz(v_max, sizeof(VarMeta), sz) || !alloc(sz, out.var_meta_off)) return false;

    if (!checked_mul_sz(cache_slots, coded_bytes, sz) || !alloc(sz, out.cache_off)) return false;
    if (!checked_mul_sz(cache_slots, coded_bytes, sz) || !alloc(sz, out.shadow_off)) return false;
    if (!checked_mul_sz(ring_cap, sizeof(uint64_t), sz) || !alloc(sz, out.cache_present_off)) return false;

    // 8 packet-sized scratch slots (0 = transient pivot RHS / incoming residual, 1..7 = fold/eval/temp).
    if (!checked_mul_sz(8u, coded_bytes, sz) || !alloc(sz, out.scratch_pkt_off)) return false;

    // Scalar scratch: 4 * v_max uint32_t (row_in, work_row, aux_row, pivot_list/temp).
    if (!checked_mul_sz(static_cast<size_t>(v_max) * 4u, sizeof(uint32_t), sz) ||
        !alloc(sz, out.scalar_scratch_off)) return false;

    // Delivery queue: (u_cap + 1) entries (257 entries for 256 pivots + 1 transient pivot).
    if (!checked_mul_sz(static_cast<size_t>(u_cap) + 1u, sizeof(DeliveryEntry), sz) ||
        !alloc(sz, out.delivery_off)) return false;

    out.total_bytes = cur;
    return true;
}

[[nodiscard]] inline uint8_t* ring_slot_ptr(M2Decoder* dec, uint32_t slot) noexcept {
    return dec->ring_data + static_cast<size_t>(slot) * dec->coded_bytes;
}

[[nodiscard]] inline uint8_t* def_slot_ptr(M2Decoder* dec, uint32_t slot) noexcept {
    return dec->def_data + static_cast<size_t>(slot) * dec->coded_bytes;
}

[[nodiscard]] inline uint8_t* rhs_slot_ptr(M2Decoder* dec, uint32_t p) noexcept {
    return dec->rhs_data + static_cast<size_t>(p) * dec->coded_bytes;
}

[[nodiscard]] inline uint32_t* rref_row_ptr(M2Decoder* dec, uint32_t p) noexcept {
    return dec->rref + static_cast<size_t>(p) * static_cast<size_t>(dec->v_max);
}

[[nodiscard]] inline uint8_t* cache_slot_ptr(uint8_t* base, uint32_t idx, size_t coded_bytes) noexcept {
    return base + static_cast<size_t>(idx) * coded_bytes;
}

[[nodiscard]] inline uint8_t* scratch_slot_ptr(M2Decoder* dec, uint32_t idx) noexcept {
    return dec->scratch_pkt + static_cast<size_t>(idx) * dec->coded_bytes;
}

[[nodiscard]] inline bool ring_has_seq(const M2Decoder* dec, uint64_t seq, uint32_t& out_slot) noexcept {
    const uint32_t slot = static_cast<uint32_t>(seq % static_cast<uint64_t>(dec->ring_cap));
    const RingTag& tag = dec->ring_tags[slot];
    if (tag.valid != 0u && tag.seq == seq) {
        out_slot = slot;
        return true;
    }
    return false;
}

inline void ring_store_if_not_older(M2Decoder* dec, uint64_t seq, const uint8_t* payload) noexcept {
    const uint32_t slot = static_cast<uint32_t>(seq % static_cast<uint64_t>(dec->ring_cap));
    RingTag& tag = dec->ring_tags[slot];
    if (tag.valid != 0u && tag.seq > seq) {
        return;  // Never overwrite a newer live packet with an ancient recovered/late packet.
    }
    if (tag.pinned_delivery != 0u) {
        return;  // Defensive guard; never clobber a delivery-pinned slot.
    }
    std::memcpy(ring_slot_ptr(dec, slot), payload, dec->coded_bytes);
    tag.seq = seq;
    tag.valid = 1u;
}

[[nodiscard]] uint16_t find_var(const M2Decoder* dec, uint64_t seq) noexcept {
    for (uint32_t v = 0u; v < dec->v_max; ++v) {
        if (dec->var_meta[v].state != static_cast<uint8_t>(VarState::Empty) &&
            dec->var_meta[v].seq == seq) {
            return static_cast<uint16_t>(v);
        }
    }
    return kInvalidIdx;
}

[[nodiscard]] uint16_t alloc_free_var(M2Decoder* dec, uint64_t seq) noexcept {
    for (uint32_t v = 0u; v < dec->v_max; ++v) {
        if (dec->var_meta[v].state == static_cast<uint8_t>(VarState::Empty)) {
            VarMeta& vm = dec->var_meta[v];
            vm.seq = seq;
            vm.piv_row = kInvalidIdx;
            vm.ref_count = 0u;
            vm.state = static_cast<uint8_t>(VarState::Free);
            ++dec->active_vars;
            return static_cast<uint16_t>(v);
        }
    }
    return kInvalidIdx;
}

inline void free_var_slot(M2Decoder* dec, uint16_t v) noexcept {
    if (v >= dec->v_max) {
        return;
    }
    VarMeta& vm = dec->var_meta[v];
    if (vm.state != static_cast<uint8_t>(VarState::Empty)) {
        vm.state = static_cast<uint8_t>(VarState::Empty);
        vm.piv_row = kInvalidIdx;
        vm.ref_count = 0u;
        vm.seq = 0u;
        if (dec->active_vars > 0u) {
            --dec->active_vars;
        }
    }
}

[[nodiscard]] uint16_t find_free_pivot_slot(const M2Decoder* dec) noexcept {
    for (uint32_t p = 0u; p < dec->u_cap; ++p) {
        if (dec->piv_meta[p].valid == 0u && dec->piv_meta[p].pinned_delivery == 0u) {
            return static_cast<uint16_t>(p);
        }
    }
    return kInvalidIdx;
}

inline void reset_m2_state(M2Decoder* dec, uint64_t new_session_epoch) noexcept {
    dec->opts.session_epoch = new_session_epoch;
    std::memset(dec->ring_tags, 0, static_cast<size_t>(dec->ring_cap) * sizeof(RingTag));
    if (dec->def_cap > 0u) {
        std::memset(dec->def_tags, 0, static_cast<size_t>(dec->def_cap) * sizeof(DeferredTag));
    }
    std::memset(dec->piv_meta, 0, static_cast<size_t>(dec->u_cap) * sizeof(PivotMeta));
    for (uint32_t p = 0u; p < dec->u_cap; ++p) {
        dec->piv_meta[p].piv_var = kInvalidIdx;
    }
    std::memset(dec->var_meta, 0, static_cast<size_t>(dec->v_max) * sizeof(VarMeta));
    for (uint32_t v = 0u; v < dec->v_max; ++v) {
        dec->var_meta[v].piv_row = kInvalidIdx;
    }
    std::memset(dec->rref, 0,
                static_cast<size_t>(dec->u_cap) * static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
    std::memset(dec->cache_present, 0, static_cast<size_t>(dec->ring_cap) * sizeof(uint64_t));
    std::memset(dec->delivery_q, 0, (static_cast<size_t>(dec->u_cap) + 1u) * sizeof(DeliveryEntry));

    dec->has_any_event = false;
    dec->high_end = 0u;
    dec->active_pivots = 0u;
    dec->active_vars = 0u;
    dec->deferred_count = 0u;
    dec->delivery_head = 0u;
    dec->delivery_count = 0u;
    dec->transient_pinned = false;
    dec->cache_valid = false;
    dec->cache_q = 0u;
    dec->cache_lo = 0u;
    dec->cache_hi = 0u;
    dec->cache_count = 0u;
    dec->stats = M2DecStats{};
}

// Recompute exact free_nnz for every active pivot & ref_count for every active Free variable,
// and reclaim any Free variable with ref_count == 0.
void refresh_rref_counts_and_gc(M2Decoder* dec) noexcept {
    for (uint32_t v = 0u; v < dec->v_max; ++v) {
        dec->var_meta[v].ref_count = 0u;
    }
    for (uint32_t p = 0u; p < dec->u_cap; ++p) {
        if (dec->piv_meta[p].valid == 0u) {
            continue;
        }
        const uint32_t* row = rref_row_ptr(dec, p);
        const uint16_t pv = dec->piv_meta[p].piv_var;
        uint16_t fnnz = 0u;
        for (uint32_t v = 0u; v < dec->v_max; ++v) {
            if (v == pv || row[v] == 0u) {
                continue;
            }
            if (dec->var_meta[v].state == static_cast<uint8_t>(VarState::Free)) {
                ++fnnz;
                ++dec->var_meta[v].ref_count;
            }
        }
        dec->piv_meta[p].free_nnz = fnnz;
    }
    for (uint32_t v = 0u; v < dec->v_max; ++v) {
        if (dec->var_meta[v].state == static_cast<uint8_t>(VarState::Free) &&
            dec->var_meta[v].ref_count == 0u) {
            free_var_slot(dec, static_cast<uint16_t>(v));
        }
    }
}

void sort_deliveries_by_seq(M2Decoder* dec) noexcept {
    // Simple insertion sort on <= 257 entries (zero heap, O(n^2) worst case <= 33k comparisons).
    for (uint32_t i = 1u; i < dec->delivery_count; ++i) {
        const DeliveryEntry key = dec->delivery_q[i];
        uint32_t j = i;
        while (j > 0u && dec->delivery_q[j - 1u].seq > key.seq) {
            dec->delivery_q[j] = dec->delivery_q[j - 1u];
            --j;
        }
        dec->delivery_q[j] = key;
    }
}

void enqueue_delivery(M2Decoder* dec,
                      uint64_t seq,
                      DeliverySlotKind kind,
                      uint16_t slot_idx) noexcept {
    if (dec->delivery_count > dec->u_cap) {
        return;
    }
    DeliveryEntry& e = dec->delivery_q[dec->delivery_count++];
    e.seq = seq;
    e.pkt_len = dec->opts.packet_bytes;
    e.slot_idx = slot_idx;
    e.slot_kind = static_cast<uint8_t>(kind);
    e.pad = 0u;
    ++dec->stats.total_recovered;
}

// Harvest any active pivot row whose free_nnz == 0 (uniquely determined!).
// Unlinks the pivot from RREF, copies into ring if within ring horizon, and pins rhs[p]
// for zero-copy pop_recovered delivery!
void harvest_determined_pivots(M2Decoder* dec) noexcept {
    for (uint32_t p = 0u; p < dec->u_cap; ++p) {
        PivotMeta& pm = dec->piv_meta[p];
        if (pm.valid == 0u || pm.free_nnz != 0u) {
            continue;
        }
        const uint16_t pv = pm.piv_var;
        const uint64_t seq = pm.piv_seq;
        // Install into source ring if not older than existing occupant (keeps known cache fresh!).
        ring_store_if_not_older(dec, seq, rhs_slot_ptr(dec, p));
        // Pin rhs[p] for delivery, unlink pivot row from active RREF.
        pm.valid = 0u;
        pm.pinned_delivery = 1u;
        pm.piv_var = kInvalidIdx;
        std::memset(rref_row_ptr(dec, p), 0, static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
        if (dec->active_pivots > 0u) {
            --dec->active_pivots;
        }
        free_var_slot(dec, pv);
        enqueue_delivery(dec, seq, DeliverySlotKind::PivotRhs, static_cast<uint16_t>(p));
    }
}

// ============================================================================
// R4 / R6 Known-Source Cache & Shadow Cache Patching + Folded Evaluation
// ============================================================================

void cache_xor_source(const M2Decoder* dec,
                      uint8_t* cache_base,
                      uint64_t q_bank,
                      uint64_t seq,
                      const uint8_t* payload) noexcept {
    const uint32_t b_q = r4_bank_base_freq(dec->r4, q_bank);
    const uint32_t exp_idx =
        static_cast<uint32_t>((static_cast<uint64_t>(b_q) * (seq % 65535ULL)) % 65535ULL);
    const uint16_t c16 = serval::gf16_log_exp_tables().exp_table[exp_idx];
    const uint32_t bin_idx = static_cast<uint32_t>(seq % static_cast<uint64_t>(dec->r4.L));
    packet_mul_add_gf16(*dec->kt,
                        cache_slot_ptr(cache_base, bin_idx, dec->coded_bytes),
                        payload,
                        c16,
                        dec->coded_bytes);

    const uint16_t y_s = static_cast<uint16_t>(seq % static_cast<uint64_t>(dec->r4.w));
    uint16_t yp = 1u;
    for (uint32_t i = 0u; i < dec->m_mom; ++i) {
        packet_mul_add_gf16(*dec->kt,
                            cache_slot_ptr(cache_base, dec->r4.L + i, dec->coded_bytes),
                            payload,
                            yp,
                            dec->coded_bytes);
        yp = serval::gf16_mul_log(yp, y_s);
    }
}

void evaluate_cache_for_repair(M2Decoder* dec,
                               const uint8_t* cache_base,
                               uint64_t repair_ord,
                               uint8_t* out_known_sum) noexcept {
    const uint32_t L = dec->r4.L;
    const uint32_t A = dec->r4.A;
    const uint32_t d = dec->r4.d;
    const uint32_t j_r = static_cast<uint32_t>(repair_ord % static_cast<uint64_t>(L));
    const uint32_t h_r = j_r % d;
    const auto& tbl = serval::gf16_log_exp_tables();
    const uint32_t step_L = 65535u / L;

    uint8_t* fold_tmp = scratch_slot_ptr(dec, 2u);
    std::memset(out_known_sum, 0, dec->coded_bytes);

    // Precompute rho^((h_r * k) % d) in GF(2^8).
    uint8_t rho_pows[8];
    rho_pows[0] = 1u;
    for (uint32_t k = 1u; k < d; ++k) {
        rho_pows[k] = serval::gf8_mul(rho_pows[k - 1u], dec->r4.rho);
    }

    // Fold d bins per residue class a in [0, A) via GF(2^8), then 1 GF(2^16) MAC per class a!
    for (uint32_t a_i = 0u; a_i < A; ++a_i) {
        std::memcpy(fold_tmp, cache_slot_ptr(const_cast<uint8_t*>(cache_base), a_i, dec->coded_bytes),
                    dec->coded_bytes);
        for (uint32_t k = 1u; k < d; ++k) {
            const uint8_t c8 = rho_pows[(h_r * k) % d];
            packet_mul_add_gf8(*dec->kt,
                               fold_tmp,
                               cache_slot_ptr(const_cast<uint8_t*>(cache_base), a_i + k * A, dec->coded_bytes),
                               c8,
                               dec->coded_bytes);
        }
        const uint32_t exp_ja = static_cast<uint32_t>((static_cast<uint64_t>(j_r) * a_i * step_L) % 65535ULL);
        const uint16_t w_ja = tbl.exp_table[exp_ja];
        packet_mul_add_gf16(*dec->kt, out_known_sum, fold_tmp, w_ja, dec->coded_bytes);
    }

    // Add m_mom GF(2^32) moment contributions.
    uint32_t a_coef[6];
    r4_row_moments(dec->ref_shake128, dec->m_mom, dec->opts.code_seed,
                   dec->opts.session_epoch, repair_ord, a_coef);
    for (uint32_t i = 0u; i < dec->m_mom; ++i) {
        packet_mul_add_gf32(*dec->kt,
                            out_known_sum,
                            cache_slot_ptr(const_cast<uint8_t*>(cache_base), L + i, dec->coded_bytes),
                            a_coef[i],
                            dec->coded_bytes);
    }
}

void compute_known_window_sum(M2Decoder* dec,
                              uint64_t repair_ord,
                              uint64_t win_start,
                              uint64_t win_end,
                              uint8_t* out_known_sum) noexcept {
    const uint64_t q_r = repair_ord / static_cast<uint64_t>(dec->r4.L);
    const bool is_backward = dec->has_any_event && (win_end < dec->high_end);
    const size_t total_cache_bytes = static_cast<size_t>(dec->cache_slots) * dec->coded_bytes;

    // Count how many known sources exist in [win_start, win_end) AND symmetric-diff cost vs cache.
    uint32_t known_in_win = 0u;
    uint32_t add_needed = 0u;
    uint32_t overlap_present = 0u;
    const bool can_diff = dec->cache_valid && (dec->cache_q == q_r);

    for (uint64_t s = win_start; s < win_end; ++s) {
        uint32_t rslot = 0u;
        const bool in_ring = ring_has_seq(dec, s, rslot);
        if (in_ring) {
            ++known_in_win;
            if (can_diff) {
                const bool in_cache = (dec->cache_present[rslot] == s + 1u);
                if (in_cache) {
                    ++overlap_present;
                } else {
                    ++add_needed;
                }
            }
        }
    }

    const uint32_t remove_needed = can_diff ? (dec->cache_count - overlap_present) : 0u;
    const uint32_t diff_ops = add_needed + remove_needed;

    if (known_in_win == 0u) {
        std::memset(out_known_sum, 0, dec->coded_bytes);
        return;
    }

    if (is_backward) {
        // Use shadow cache so forward cache stays intact!
        if (can_diff && diff_ops < known_in_win) {
            std::memcpy(dec->shadow_data, dec->cache_data, total_cache_bytes);
            // Remove cached items outside [win_start, win_end).
            for (uint64_t s = dec->cache_lo; s < dec->cache_hi; ++s) {
                if (s >= win_start && s < win_end) {
                    continue;
                }
                const uint32_t rslot = static_cast<uint32_t>(s % static_cast<uint64_t>(dec->ring_cap));
                if (dec->cache_present[rslot] == s + 1u) {
                    if (dec->ring_tags[rslot].valid != 0u && dec->ring_tags[rslot].seq == s) {
                        cache_xor_source(dec, dec->shadow_data, q_r, s, ring_slot_ptr(dec, rslot));
                        ++dec->stats.cache_patches;
                    } else {
                        // Old item evicted from ring -> fall back to clean shadow rebuild!
                        goto shadow_rebuild;
                    }
                }
            }
            // Add newly known items in [win_start, win_end) not in cache (late systematic / recovered!).
            for (uint64_t s = win_start; s < win_end; ++s) {
                uint32_t rslot = 0u;
                if (ring_has_seq(dec, s, rslot) && dec->cache_present[rslot] != s + 1u) {
                    cache_xor_source(dec, dec->shadow_data, q_r, s, ring_slot_ptr(dec, rslot));
                    ++dec->stats.cache_patches;
                }
            }
            evaluate_cache_for_repair(dec, dec->shadow_data, repair_ord, out_known_sum);
            return;
        }
shadow_rebuild:
        std::memset(dec->shadow_data, 0, total_cache_bytes);
        for (uint64_t s = win_start; s < win_end; ++s) {
            uint32_t rslot = 0u;
            if (ring_has_seq(dec, s, rslot)) {
                cache_xor_source(dec, dec->shadow_data, q_r, s, ring_slot_ptr(dec, rslot));
            }
        }
        ++dec->stats.cache_rebuilds;
        evaluate_cache_for_repair(dec, dec->shadow_data, repair_ord, out_known_sum);
        return;
    }

    // Forward / same-endpoint update onto primary cache.
    if (can_diff && diff_ops < known_in_win) {
        // First verify every cached item to be removed is still intact in ring!
        bool all_removable_in_ring = true;
        for (uint64_t s = dec->cache_lo; s < dec->cache_hi; ++s) {
            if (s >= win_start && s < win_end) {
                continue;
            }
            const uint32_t rslot = static_cast<uint32_t>(s % static_cast<uint64_t>(dec->ring_cap));
            if (dec->cache_present[rslot] == s + 1u) {
                if (dec->ring_tags[rslot].valid == 0u || dec->ring_tags[rslot].seq != s) {
                    all_removable_in_ring = false;
                    break;
                }
            }
        }
        if (all_removable_in_ring) {
            for (uint64_t s = dec->cache_lo; s < dec->cache_hi; ++s) {
                if (s >= win_start && s < win_end) {
                    continue;
                }
                const uint32_t rslot = static_cast<uint32_t>(s % static_cast<uint64_t>(dec->ring_cap));
                if (dec->cache_present[rslot] == s + 1u) {
                    cache_xor_source(dec, dec->cache_data, q_r, s, ring_slot_ptr(dec, rslot));
                    dec->cache_present[rslot] = 0u;
                    --dec->cache_count;
                    ++dec->stats.cache_patches;
                }
            }
            for (uint64_t s = win_start; s < win_end; ++s) {
                uint32_t rslot = 0u;
                if (ring_has_seq(dec, s, rslot) && dec->cache_present[rslot] != s + 1u) {
                    cache_xor_source(dec, dec->cache_data, q_r, s, ring_slot_ptr(dec, rslot));
                    dec->cache_present[rslot] = s + 1u;
                    ++dec->cache_count;
                    ++dec->stats.cache_patches;
                }
            }
            dec->cache_lo = win_start;
            dec->cache_hi = win_end;
            evaluate_cache_for_repair(dec, dec->cache_data, repair_ord, out_known_sum);
            return;
        }
    }

    // Full rebuild of primary cache for [win_start, win_end) on bank q_r.
    std::memset(dec->cache_data, 0, total_cache_bytes);
    std::memset(dec->cache_present, 0, static_cast<size_t>(dec->ring_cap) * sizeof(uint64_t));
    uint32_t cnt = 0u;
    for (uint64_t s = win_start; s < win_end; ++s) {
        uint32_t rslot = 0u;
        if (ring_has_seq(dec, s, rslot)) {
            cache_xor_source(dec, dec->cache_data, q_r, s, ring_slot_ptr(dec, rslot));
            dec->cache_present[rslot] = s + 1u;
            ++cnt;
        }
    }
    dec->cache_valid = true;
    dec->cache_q = q_r;
    dec->cache_lo = win_start;
    dec->cache_hi = win_end;
    dec->cache_count = cnt;
    ++dec->stats.cache_rebuilds;
    evaluate_cache_for_repair(dec, dec->cache_data, repair_ord, out_known_sum);
}

// ============================================================================
// Core Transactional Equation Insertion into Rectangular Full-RREF
//
// Precondition:
//   - `in_row[0..v_max)` holds coefficients over ALREADY-allocated active variable slots
//     (and any newly allocated temporary vars have NOT yet been committed if we abort,
//      OR caller rolls back any newly allocated var slots on non-OK return!).
//   - `in_rhs` (`scratch[0]`) holds the equation's right-hand-side payload (after cancelling knowns).
//
// Performs 100% transactional scalar preflight BEFORE mutating any existing RREF row or pivot RHS!
// Supports simultaneous 257-source burst via `scratch[0]` transient pivot slot!
// ============================================================================

[[nodiscard]] serval_status_t insert_reduced_equation_tx(M2Decoder* dec,
                                                         uint32_t* in_row,
                                                         uint8_t* in_rhs) noexcept {
    const uint32_t v_max = dec->v_max;
    const uint32_t u_cap = dec->u_cap;

    // Scratch layout inside dec->scalar_scratch (4 * v_max u32):
    //   [0 .. v_max)           : in_row (caller-owned pointer, typically scalar_scratch + 0)
    //   [v_max .. 2*v_max)     : work_row (scalar reduction preview)
    //   [2*v_max .. 3*v_max)   : piv_coeffs (pivot coefficients c_p used during reduction)
    //   [3*v_max .. 4*v_max)   : free_idx / temp
    uint32_t* work_row = dec->scalar_scratch + v_max;
    uint32_t* piv_coeffs = dec->scalar_scratch + 2u * v_max;

    std::memcpy(work_row, in_row, static_cast<size_t>(v_max) * sizeof(uint32_t));
    std::memset(piv_coeffs, 0, static_cast<size_t>(u_cap) * sizeof(uint32_t));

    // Phase 1: Scalar reduction of work_row against all active pivot rows (ZERO state mutations!).
    for (uint32_t p = 0u; p < u_cap; ++p) {
        if (dec->piv_meta[p].valid == 0u) {
            continue;
        }
        const uint16_t pv = dec->piv_meta[p].piv_var;
        const uint32_t c = work_row[pv];
        if (c == 0u) {
            continue;
        }
        piv_coeffs[p] = c;
        const uint32_t* prow = rref_row_ptr(dec, p);
        work_row[pv] = 0u;
        for (uint32_t v = 0u; v < v_max; ++v) {
            if (prow[v] != 0u && v != pv) {
                work_row[v] ^= serval::gf32_mul_log(c, prow[v]);
            }
        }
    }

    // Count remaining nonzero Free columns and choose oldest seq as candidate new pivot v_new.
    uint32_t nnz_free = 0u;
    uint16_t v_new = kInvalidIdx;
    uint64_t best_seq = 0u;
    for (uint32_t v = 0u; v < v_max; ++v) {
        if (work_row[v] != 0u) {
            ++nnz_free;
            if (v_new == kInvalidIdx || dec->var_meta[v].seq < best_seq) {
                v_new = static_cast<uint16_t>(v);
                best_seq = dec->var_meta[v].seq;
            }
        }
    }

    // Apply identical pivot RHS cancellations onto in_rhs (in_rhs is private scratch!).
    for (uint32_t p = 0u; p < u_cap; ++p) {
        if (piv_coeffs[p] != 0u) {
            packet_mul_add_gf32(*dec->kt, in_rhs, rhs_slot_ptr(dec, p), piv_coeffs[p], dec->coded_bytes);
        }
    }

    // Case 0: Dependent equation (work_row == 0).
    if (nnz_free == 0u) {
        if (is_all_zero_bytes(in_rhs, dec->coded_bytes)) {
            ++dec->stats.dependent_repairs;
            return SERVAL_STATUS_DEPENDENT_REPAIR;
        }
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    // Phase 2: Prospective post-reduction pivot capacity preflight (ZERO state mutations!).
    // Normalize work_row by inv(work_row[v_new]) in place (work_row is scratch!).
    const uint32_t inv_piv = serval::gf32_inv(work_row[v_new]);
    for (uint32_t v = 0u; v < v_max; ++v) {
        if (work_row[v] != 0u) {
            work_row[v] = (v == v_new) ? 1u : serval::gf32_mul_log(work_row[v], inv_piv);
        }
    }

    // Simulate how many existing pivots become uniquely determined (free_nnz -> 0) after eliminating v_new.
    uint32_t newly_determined_existing = 0u;
    if (nnz_free == 1u) {
        // work_row is unit equation X_{v_new} = in_rhs_scaled!
        // Any existing pivot p with rref[p][v_new] != 0 and free_nnz == 1 drops to free_nnz == 0!
        for (uint32_t p = 0u; p < u_cap; ++p) {
            if (dec->piv_meta[p].valid != 0u &&
                rref_row_ptr(dec, p)[v_new] != 0u &&
                dec->piv_meta[p].free_nnz == 1u) {
                ++newly_determined_existing;
            }
        }
    } else {
        // General case: check if eliminating v_new from row p cancels all free entries in row p!
        for (uint32_t p = 0u; p < u_cap; ++p) {
            if (dec->piv_meta[p].valid == 0u) {
                continue;
            }
            const uint32_t* prow = rref_row_ptr(dec, p);
            const uint32_t fac = prow[v_new];
            if (fac == 0u) {
                continue;
            }
            const uint16_t pv = dec->piv_meta[p].piv_var;
            bool any_free_left = false;
            for (uint32_t v = 0u; v < v_max; ++v) {
                if (v == pv || v == v_new) {
                    continue;
                }
                if (dec->var_meta[v].state != static_cast<uint8_t>(VarState::Free)) {
                    continue;
                }
                const uint32_t nv = prow[v] ^ (work_row[v] ? serval::gf32_mul_log(fac, work_row[v]) : 0u);
                if (nv != 0u) {
                    any_free_left = true;
                    break;
                }
            }
            if (!any_free_left) {
                ++newly_determined_existing;
            }
        }
    }

    const bool new_row_persists = (nnz_free > 1u);
    const uint32_t post_pivots =
        dec->active_pivots + (new_row_persists ? 1u : 0u) - newly_determined_existing;
    if (post_pivots > u_cap) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    // Phase 3: Commit! Scale in_rhs by inv_piv.
    packet_scale_gf32(*dec->kt, in_rhs, in_rhs, inv_piv, dec->coded_bytes);

    // Eliminate v_new from every existing active pivot row p.
    for (uint32_t p = 0u; p < u_cap; ++p) {
        if (dec->piv_meta[p].valid == 0u) {
            continue;
        }
        uint32_t* prow = rref_row_ptr(dec, p);
        const uint32_t fac = prow[v_new];
        if (fac == 0u) {
            continue;
        }
        prow[v_new] = 0u;
        if (nnz_free > 1u) {
            for (uint32_t v = 0u; v < v_max; ++v) {
                if (v != v_new && work_row[v] != 0u) {
                    prow[v] ^= serval::gf32_mul_log(fac, work_row[v]);
                }
            }
        }
        packet_mul_add_gf32(*dec->kt, rhs_slot_ptr(dec, p), in_rhs, fac, dec->coded_bytes);
    }

    // Harvest any existing pivot rows that just became uniquely determined!
    // (Must refresh free_nnz first; note we keep v_new intact until we handle it below.)
    for (uint32_t p = 0u; p < u_cap; ++p) {
        if (dec->piv_meta[p].valid == 0u) {
            continue;
        }
        const uint32_t* prow = rref_row_ptr(dec, p);
        const uint16_t pv = dec->piv_meta[p].piv_var;
        uint16_t fnnz = 0u;
        for (uint32_t v = 0u; v < v_max; ++v) {
            if (v != pv && prow[v] != 0u &&
                dec->var_meta[v].state == static_cast<uint8_t>(VarState::Free)) {
                ++fnnz;
            }
        }
        dec->piv_meta[p].free_nnz = fnnz;
    }
    harvest_determined_pivots(dec);

    // Handle v_new itself:
    if (nnz_free == 1u) {
        // v_new is uniquely determined in in_rhs (`scratch[0]`)!
        // Supports the 257th simultaneous delivery without needing a 257th permanent pivot slot!
        const uint64_t seq = dec->var_meta[v_new].seq;
        ring_store_if_not_older(dec, seq, in_rhs);
        free_var_slot(dec, v_new);
        dec->transient_pinned = true;
        enqueue_delivery(dec, seq, DeliverySlotKind::TransientScratch, 0u);
    } else {
        // Install persistent new pivot row into a free pivot slot (guaranteed available!).
        const uint16_t p_slot = find_free_pivot_slot(dec);
        // Note: if all non-valid slots were just pinned for delivery (e.g. 256 pivots active,
        // 1 newly determined -> pinned_delivery == 1), wait: could p_slot be kInvalidIdx if
        // active_pivots == 256 and newly_determined_existing >= 1 so a slot became pinned_delivery?
        // GREAT CATCH!! If active_pivots was 256 and 1 existing pivot became pinned_delivery,
        // we MUST check `available_unpinned_slots >= 1` in Phase 2 when `new_row_persists`!
        // Let's handle that cleanly: if p_slot == kInvalidIdx, we shouldn't reach here because
        // we will enforce `available_unpinned >= 1` in preflight below!
        if (p_slot == kInvalidIdx) {
            return SERVAL_STATUS_INTERNAL_ERROR;
        }
        std::memcpy(rref_row_ptr(dec, p_slot), work_row, static_cast<size_t>(v_max) * sizeof(uint32_t));
        std::memcpy(rhs_slot_ptr(dec, p_slot), in_rhs, dec->coded_bytes);
        dec->piv_meta[p_slot].valid = 1u;
        dec->piv_meta[p_slot].pinned_delivery = 0u;
        dec->piv_meta[p_slot].piv_var = v_new;
        dec->piv_meta[p_slot].piv_seq = dec->var_meta[v_new].seq;
        dec->piv_meta[p_slot].free_nnz = static_cast<uint16_t>(nnz_free - 1u);
        dec->var_meta[v_new].state = static_cast<uint8_t>(VarState::Pivot);
        dec->var_meta[v_new].piv_row = p_slot;
        ++dec->active_pivots;
    }

    refresh_rref_counts_and_gc(dec);
    if (dec->delivery_count > 1u) {
        sort_deliveries_by_seq(dec);
    }
    return SERVAL_STATUS_OK;
}

// Internal repair ingestion (shared by direct add_repair and deferred replay).
[[nodiscard]] serval_status_t process_repair_internal(M2Decoder* dec,
                                                      uint64_t repair_ord,
                                                      uint64_t newest_seq,
                                                      const uint8_t* wire_data,
                                                      bool from_deferred) noexcept {
    if (newest_seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t win_end = newest_seq + 1u;
    const uint64_t win_start =
        (win_end > static_cast<uint64_t>(dec->r4.w)) ? (win_end - static_cast<uint64_t>(dec->r4.w)) : 0u;

    // Enforce authenticated endpoint retention window: win_end >= high_end - J.
    if (dec->has_any_event) {
        const uint64_t min_allowed_end =
            (dec->high_end > static_cast<uint64_t>(dec->opts.reorder_capacity))
                ? (dec->high_end - static_cast<uint64_t>(dec->opts.reorder_capacity))
                : 0u;
        if (win_end < min_allowed_end) {
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
    }

    const bool is_backward = dec->has_any_event && (win_end < dec->high_end);

    // Deduplicate against any queued deferred (repair_ord, newest_seq) entry unconditionally
    // BEFORE checking v_max capacity (prevents bypass with altered bytes when unknowns now fit!).
    if (!from_deferred && dec->deferred_count > 0u) {
        for (uint32_t q = 0u; q < dec->def_cap; ++q) {
            if (dec->def_tags[q].valid != 0u &&
                dec->def_tags[q].repair_ord == repair_ord &&
                dec->def_tags[q].newest_seq == newest_seq) {
                if (std::memcmp(def_slot_ptr(dec, q), wire_data, dec->coded_bytes) == 0) {
                    return SERVAL_STATUS_DUPLICATE_PACKET;
                }
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        }
    }

    // Preflight unknown count in [win_start, win_end) BEFORE allocating any variable slots!
    uint32_t new_vars_needed = 0u;
    uint32_t total_unknowns = 0u;
    for (uint64_t s = win_start; s < win_end; ++s) {
        uint32_t rslot = 0u;
        if (!ring_has_seq(dec, s, rslot)) {
            ++total_unknowns;
            if (find_var(dec, s) == kInvalidIdx) {
                ++new_vars_needed;
            }
        }
    }

    // Check variable capacity transactionally (zero state mutation on rejection!).
    if (dec->active_vars + new_vars_needed > dec->v_max) {
        // If this is a future repair (win_end > high_end) and not already replaying deferred,
        // park in the Q-slot deferred queue if space permits!
        if (!from_deferred && (!dec->has_any_event || win_end > dec->high_end) &&
            dec->deferred_count < dec->def_cap) {
            for (uint32_t q = 0u; q < dec->def_cap; ++q) {
                if (dec->def_tags[q].valid == 0u) {
                    std::memcpy(def_slot_ptr(dec, q), wire_data, dec->coded_bytes);
                    dec->def_tags[q].repair_ord = repair_ord;
                    dec->def_tags[q].newest_seq = newest_seq;
                    dec->def_tags[q].wire_bytes = dec->opts.packet_bytes;
                    dec->def_tags[q].valid = 1u;
                    ++dec->deferred_count;
                    return SERVAL_STATUS_NEED_MORE_PACKETS;
                }
            }
        }
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    // Pre-check available unpinned pivot slot if a new persistent pivot could be needed!
    // (When active_pivots == u_cap, ONLY a unit equation resolving >= 1 pivot — i.e., nnz_free == 1 —
    //  can succeed because newly determined pivots keep their rhs slots pinned until drain!)
    // Compute known-source sum via R4 cache/shadow cache into scratch[1], then residual in scratch[0].
    uint8_t* in_rhs = scratch_slot_ptr(dec, 0u);
    uint8_t* known_sum = scratch_slot_ptr(dec, 1u);
    compute_known_window_sum(dec, repair_ord, win_start, win_end, known_sum);
    std::memcpy(in_rhs, wire_data, dec->coded_bytes);
    packet_xor(*dec->kt, in_rhs, known_sum, dec->coded_bytes);

    if (total_unknowns == 0u) {
        if (is_all_zero_bytes(in_rhs, dec->coded_bytes)) {
            if (is_backward && !from_deferred) {
                ++dec->stats.backward_endpoints;
            }
            if (!dec->has_any_event || win_end > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = win_end;
            }
            ++dec->stats.dependent_repairs;
            return SERVAL_STATUS_DEPENDENT_REPAIR;
        }
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    // Track newly allocated variable slots in scalar_scratch[3*v_max .. 4*v_max) for transactional rollback!
    uint32_t* in_row = dec->scalar_scratch;
    uint32_t* added_vars = dec->scalar_scratch + 3u * dec->v_max;
    uint32_t added_count = 0u;
    std::memset(in_row, 0, static_cast<size_t>(dec->v_max) * sizeof(uint32_t));

    // Pre-evaluate moment coefficients once for this repair!
    uint32_t a_coef[6];
    r4_row_moments(dec->ref_shake128, dec->m_mom, dec->opts.code_seed,
                   dec->opts.session_epoch, repair_ord, a_coef);
    const uint32_t fr = r4_freq(dec->r4, repair_ord);
    const auto& tbl = serval::gf16_log_exp_tables();

    for (uint64_t s = win_start; s < win_end; ++s) {
        uint32_t rslot = 0u;
        if (ring_has_seq(dec, s, rslot)) {
            continue;
        }
        uint16_t v = find_var(dec, s);
        if (v == kInvalidIdx) {
            v = alloc_free_var(dec, s);
            if (v == kInvalidIdx) {
                for (uint32_t i = 0u; i < added_count; ++i) {
                    free_var_slot(dec, static_cast<uint16_t>(added_vars[i]));
                }
                return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            added_vars[added_count++] = v;
        }
        const uint32_t exp_idx =
            static_cast<uint32_t>((static_cast<uint64_t>(fr) * (s % 65535ULL)) % 65535ULL);
        uint32_t coeff = static_cast<uint32_t>(tbl.exp_table[exp_idx]);
        const uint16_t y_s = static_cast<uint16_t>(s % static_cast<uint64_t>(dec->r4.w));
        uint16_t yp = 1u;
        for (uint32_t i = 0u; i < dec->m_mom; ++i) {
            coeff ^= gf32_mul_gf16(a_coef[i], yp);
            yp = serval::gf16_mul_log(yp, y_s);
        }
        in_row[v] = coeff;
    }

    // Check unpinned pivot slot availability BEFORE calling insert_reduced_equation_tx:
    // If active_pivots == u_cap (zero unpinned free slots!), insert_reduced_equation_tx can ONLY
    // succeed if the reduced equation is dependent (nnz_free == 0) OR a unit equation (nnz_free == 1,
    // which uses scratch[0] transient slot without needing a permanent pivot slot!).
    // If nnz_free >= 2 and zero unpinned free pivot slots exist, reject cleanly with CAPACITY_EXCEEDED!
    const bool has_free_piv_slot = (find_free_pivot_slot(dec) != kInvalidIdx);
    if (!has_free_piv_slot) {
        // Quick scalar pre-check of nnz_free after reduction so we never hit INTERNAL_ERROR!
        uint32_t* preview = dec->scalar_scratch + dec->v_max;
        std::memcpy(preview, in_row, static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
        for (uint32_t p = 0u; p < dec->u_cap; ++p) {
            if (dec->piv_meta[p].valid == 0u) continue;
            const uint16_t pv = dec->piv_meta[p].piv_var;
            const uint32_t c = preview[pv];
            if (c == 0u) continue;
            const uint32_t* prow = rref_row_ptr(dec, p);
            preview[pv] = 0u;
            for (uint32_t v = 0u; v < dec->v_max; ++v) {
                if (prow[v] != 0u && v != pv) {
                    preview[v] ^= serval::gf32_mul_log(c, prow[v]);
                }
            }
        }
        uint32_t rem_free = 0u;
        for (uint32_t v = 0u; v < dec->v_max; ++v) {
            if (preview[v] != 0u) ++rem_free;
        }
        if (rem_free > 1u) {
            for (uint32_t i = 0u; i < added_count; ++i) {
                free_var_slot(dec, static_cast<uint16_t>(added_vars[i]));
            }
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
    }

    const serval_status_t st = insert_reduced_equation_tx(dec, in_row, in_rhs);
    if (st != SERVAL_STATUS_OK) {
        // Transactional rollback of newly allocated variable slots!
        for (uint32_t i = 0u; i < added_count; ++i) {
            free_var_slot(dec, static_cast<uint16_t>(added_vars[i]));
        }
        if (st == SERVAL_STATUS_DEPENDENT_REPAIR) {
            if (is_backward && !from_deferred) {
                ++dec->stats.backward_endpoints;
            }
            if (!dec->has_any_event || win_end > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = win_end;
            }
        }
        return st;
    }

    // Authenticated accepted repair updates backward_endpoints & advances high_end monotonically!
    if (is_backward && !from_deferred) {
        ++dec->stats.backward_endpoints;
    }
    if (!dec->has_any_event || win_end > dec->high_end) {
        dec->has_any_event = true;
        dec->high_end = win_end;
    }
    if (dec->delivery_count == 0u) {
        (void)m2_decoder_project_expired(dec);
    }
    return SERVAL_STATUS_OK;
}

// Replay eligible deferred out-of-window repairs once high_end / known ring advances.
void replay_deferred_repairs(M2Decoder* dec) noexcept {
    if (dec->deferred_count == 0u || dec->delivery_count > 0u) {
        return;
    }
    bool progress = true;
    while (progress && dec->deferred_count > 0u && dec->delivery_count == 0u) {
        progress = false;
        for (uint32_t q = 0u; q < dec->def_cap; ++q) {
            if (dec->def_tags[q].valid == 0u) {
                continue;
            }
            const uint64_t r_ord = dec->def_tags[q].repair_ord;
            const uint64_t n_seq = dec->def_tags[q].newest_seq;
            const uint64_t w_end = n_seq + 1u;
            // Evict stale deferred entry behind high_end - J.
            if (dec->has_any_event &&
                dec->high_end > static_cast<uint64_t>(dec->opts.reorder_capacity) &&
                w_end < dec->high_end - static_cast<uint64_t>(dec->opts.reorder_capacity)) {
                dec->def_tags[q].valid = 0u;
                --dec->deferred_count;
                progress = true;
                continue;
            }
            // Attempt replay when high_end has caught up (or unknowns now fit!).
            const serval_status_t st =
                process_repair_internal(dec, r_ord, n_seq, def_slot_ptr(dec, q), true);
            if (st == SERVAL_STATUS_OK ||
                st == SERVAL_STATUS_DEPENDENT_REPAIR ||
                st == SERVAL_STATUS_INCONSISTENT_EQUATION ||
                st == SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                dec->def_tags[q].valid = 0u;
                --dec->deferred_count;
                progress = true;
                if (dec->delivery_count > 0u) {
                    return;
                }
            }
        }
    }
}

}  // namespace

// ============================================================================
// Public Internal M2-DEC Entry Points
// ============================================================================

serval_status_t m2_decoder_workspace_bytes(const serval_v2_options_t* opts,
                                           size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    M2Layout layout{};
    if (!compute_m2_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_bytes = layout.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t m2_decoder_create(const serval_v2_options_t* opts,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  M2Decoder** out_dec) noexcept {
    if (opts == nullptr || out_dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_dec, sizeof(*out_dec), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (workspace != nullptr) {
        if (!make_span(workspace, workspace_bytes, sp_ws) ||
            spans_overlap(sp_ws, sp_opts) ||
            spans_overlap(sp_ws, sp_out)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    *out_dec = nullptr;

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) {
        return kst;
    }

    M2Layout layout{};
    if (!compute_m2_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (workspace == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_STATUS_BAD_ALIGNMENT;
    }
    if (workspace_bytes < layout.total_bytes) {
        return SERVAL_STATUS_WORKSPACE_TOO_SMALL;
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* dec = new (base) M2Decoder{};
    dec->magic = kM2DecMagic;
    dec->opts = *opts;
    dec->r4 = layout.r4;
    dec->kt = kt;
    dec->workspace_base = workspace;
    dec->workspace_bytes = workspace_bytes;
    dec->coded_bytes = layout.coded_bytes;
    dec->ring_cap = layout.ring_cap;
    dec->def_cap = layout.def_cap;
    dec->u_cap = layout.u_cap;
    dec->v_max = layout.v_max;
    dec->m_mom = layout.m_mom;
    dec->cache_slots = layout.cache_slots;
    dec->ref_shake128 = (opts->flags & SERVAL_V2_FLAG_REF_SHAKE128) != 0u;

    dec->ring_data = start_trivial_array<uint8_t>(
        base + layout.ring_off, static_cast<size_t>(layout.ring_cap) * layout.coded_bytes);
    dec->ring_tags = start_trivial_array<RingTag>(base + layout.ring_tags_off, layout.ring_cap);
    dec->def_data = start_trivial_array<uint8_t>(
        base + layout.def_off, static_cast<size_t>(layout.def_cap) * layout.coded_bytes);
    dec->def_tags = start_trivial_array<DeferredTag>(base + layout.def_tags_off, layout.def_cap);
    dec->rhs_data = start_trivial_array<uint8_t>(
        base + layout.rhs_off, static_cast<size_t>(layout.u_cap) * layout.coded_bytes);
    dec->rref = start_trivial_array<uint32_t>(
        base + layout.rref_off,
        static_cast<size_t>(layout.u_cap) * static_cast<size_t>(layout.v_max));
    dec->piv_meta = start_trivial_array<PivotMeta>(base + layout.piv_meta_off, layout.u_cap);
    dec->var_meta = start_trivial_array<VarMeta>(base + layout.var_meta_off, layout.v_max);
    dec->cache_data = start_trivial_array<uint8_t>(
        base + layout.cache_off, static_cast<size_t>(layout.cache_slots) * layout.coded_bytes);
    dec->shadow_data = start_trivial_array<uint8_t>(
        base + layout.shadow_off, static_cast<size_t>(layout.cache_slots) * layout.coded_bytes);
    dec->cache_present = start_trivial_array<uint64_t>(base + layout.cache_present_off, layout.ring_cap);
    dec->scratch_pkt = start_trivial_array<uint8_t>(
        base + layout.scratch_pkt_off, size_t{8u} * layout.coded_bytes);
    dec->scalar_scratch = start_trivial_array<uint32_t>(
        base + layout.scalar_scratch_off, static_cast<size_t>(layout.v_max) * 4u);
    dec->delivery_q = start_trivial_array<DeliveryEntry>(
        base + layout.delivery_off, static_cast<size_t>(layout.u_cap) + 1u);

    reset_m2_state(dec, opts->session_epoch);
    *out_dec = dec;
    return SERVAL_STATUS_OK;
}

serval_status_t m2_decoder_reset(M2Decoder* dec, uint64_t session_epoch) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    reset_m2_state(dec, session_epoch);
    return SERVAL_STATUS_OK;
}

void m2_decoder_destroy(M2Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return;
    }
    reset_m2_state(dec, 0u);
    dec->magic = 0u;
    dec->workspace_base = nullptr;
    dec->workspace_bytes = 0u;
}

serval_status_t m2_decoder_add_source(M2Decoder* dec,
                                      uint64_t seq,
                                      const uint8_t* data,
                                      size_t data_bytes) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data == nullptr || seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes != static_cast<size_t>(dec->opts.packet_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteSpan sp_ws{}, sp_in{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(data, data_bytes, sp_in) ||
        spans_overlap(sp_ws, sp_in)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->delivery_count > 0u) {
        return SERVAL_STATUS_NEED_DRAIN;
    }

    // 1. Check duplicate against known ring!
    uint32_t rslot = 0u;
    if (ring_has_seq(dec, seq, rslot)) {
        if (std::memcmp(ring_slot_ptr(dec, rslot), data, dec->coded_bytes) == 0) {
            return SERVAL_STATUS_DUPLICATE_PACKET;
        }
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    // 2. Check if seq is currently an active variable in RREF (Free or Pivot!).
    const uint16_t v = find_var(dec, seq);
    if (v != kInvalidIdx) {
        const auto st_v = static_cast<VarState>(dec->var_meta[v].state);
        if (st_v == VarState::Free) {
            // Substitute X_v = data into every referencing pivot row!
            for (uint32_t p = 0u; p < dec->u_cap; ++p) {
                if (dec->piv_meta[p].valid == 0u) {
                    continue;
                }
                uint32_t* prow = rref_row_ptr(dec, p);
                const uint32_t c = prow[v];
                if (c != 0u) {
                    prow[v] = 0u;
                    packet_mul_add_gf32(*dec->kt, rhs_slot_ptr(dec, p), data, c, dec->coded_bytes);
                }
            }
            ring_store_if_not_older(dec, seq, data);
            free_var_slot(dec, v);
            refresh_rref_counts_and_gc(dec);
            harvest_determined_pivots(dec);
            refresh_rref_counts_and_gc(dec);
            if (dec->delivery_count > 1u) {
                sort_deliveries_by_seq(dec);
            }
            if (!dec->has_any_event || seq + 1u > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = seq + 1u;
            }
            if (dec->delivery_count == 0u) {
                (void)m2_decoder_project_expired(dec);
            }
            replay_deferred_repairs(dec);
            return SERVAL_STATUS_OK;
        }

        // Case Pivot: incoming systematic gives unit equation X_v = data!
        // Reducing against existing pivot row p_v eliminates X_v and produces a residual equation
        // over the remaining free variables: sum_{f} rref[p_v][f] * X_f = rhs[p_v] ^ data.
        const uint16_t pv_row = dec->var_meta[v].piv_row;
        const uint32_t* prow = rref_row_ptr(dec, pv_row);
        uint32_t* in_row = dec->scalar_scratch;
        std::memcpy(in_row, prow, static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
        in_row[v] = 0u;  // Remove X_v!

        uint8_t* in_rhs = scratch_slot_ptr(dec, 0u);
        std::memcpy(in_rhs, rhs_slot_ptr(dec, pv_row), dec->coded_bytes);
        packet_xor(*dec->kt, in_rhs, data, dec->coded_bytes);

        // Check if residual equation is all-zero (contradiction vs redundant).
        uint32_t rem_nnz = 0u;
        for (uint32_t j = 0u; j < dec->v_max; ++j) {
            if (in_row[j] != 0u) ++rem_nnz;
        }
        if (rem_nnz == 0u) {
            if (!is_all_zero_bytes(in_rhs, dec->coded_bytes)) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            // Release pivot row pv_row cleanly.
            dec->piv_meta[pv_row].valid = 0u;
            dec->piv_meta[pv_row].piv_var = kInvalidIdx;
            std::memset(rref_row_ptr(dec, pv_row), 0, static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
            --dec->active_pivots;
            ring_store_if_not_older(dec, seq, data);
            free_var_slot(dec, v);
            refresh_rref_counts_and_gc(dec);
            if (!dec->has_any_event || seq + 1u > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = seq + 1u;
            }
            if (dec->delivery_count == 0u) {
                (void)m2_decoder_project_expired(dec);
            }
            replay_deferred_repairs(dec);
            return SERVAL_STATUS_OK;
        }

        // Unlink pv_row (since X_v is now known!) so pv_row's slot becomes immediately available,
        // then insert the residual equation over the remaining free variables!
        // Notice: `insert_reduced_equation_tx` CANNOT fail with CAPACITY_EXCEEDED here because
        // we just freed slot `pv_row` (so post_pivots <= active_pivots <= u_cap) and the residual
        // equation is nonzero over Free columns (since prow had zero in all other pivot columns)!
        dec->piv_meta[pv_row].valid = 0u;
        dec->piv_meta[pv_row].piv_var = kInvalidIdx;
        std::memset(rref_row_ptr(dec, pv_row), 0, static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
        --dec->active_pivots;
        ring_store_if_not_older(dec, seq, data);
        free_var_slot(dec, v);

        const serval_status_t st = insert_reduced_equation_tx(dec, in_row, in_rhs);
        if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_DEPENDENT_REPAIR) {
            return st;
        }
        if (!dec->has_any_event || seq + 1u > dec->high_end) {
            dec->has_any_event = true;
            dec->high_end = seq + 1u;
        }
        if (dec->delivery_count == 0u) {
            (void)m2_decoder_project_expired(dec);
        }
        replay_deferred_repairs(dec);
        return SERVAL_STATUS_OK;
    }

    // 3. New systematic not in ring and not in RREF.
    if (dec->has_any_event &&
        dec->high_end > static_cast<uint64_t>(dec->ring_cap) &&
        seq < dec->high_end - static_cast<uint64_t>(dec->ring_cap)) {
        return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
    }

    ring_store_if_not_older(dec, seq, data);
    if (!dec->has_any_event || seq + 1u > dec->high_end) {
        dec->has_any_event = true;
        dec->high_end = seq + 1u;
    }
    (void)m2_decoder_project_expired(dec);
    replay_deferred_repairs(dec);
    return SERVAL_STATUS_OK;
}

serval_status_t m2_decoder_add_repair(M2Decoder* dec,
                                      uint64_t repair_ord,
                                      uint64_t newest_seq,
                                      const uint8_t* wire_data,
                                      size_t wire_bytes) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (wire_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (wire_bytes != static_cast<size_t>(dec->opts.packet_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteSpan sp_ws{}, sp_in{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(wire_data, wire_bytes, sp_in) ||
        spans_overlap(sp_ws, sp_in)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->delivery_count > 0u) {
        return SERVAL_STATUS_NEED_DRAIN;
    }

    const serval_status_t st =
        process_repair_internal(dec, repair_ord, newest_seq, wire_data, false);
    if (st == SERVAL_STATUS_OK && dec->delivery_count == 0u) {
        replay_deferred_repairs(dec);
    }
    return st;
}

serval_status_t m2_decoder_pop_recovered(M2Decoder* dec,
                                         uint64_t* out_seq,
                                         uint8_t* out_data,
                                         size_t out_cap,
                                         size_t* out_bytes) noexcept {
    // 1. Metadata preflight BEFORE touching any output byte, cursor, or pin!
    if (dec == nullptr || dec->magic != kM2DecMagic ||
        out_seq == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap > 0u && out_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_seq{}, sp_bytes{}, sp_data{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(out_seq, sizeof(*out_seq), sp_seq) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_bytes) ||
        !make_span(out_data, out_cap, sp_data)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (spans_overlap(sp_seq, sp_bytes) ||
        spans_overlap(sp_seq, sp_ws) ||
        spans_overlap(sp_bytes, sp_ws) ||
        spans_overlap(sp_data, sp_seq) ||
        spans_overlap(sp_data, sp_bytes) ||
        spans_overlap(sp_data, sp_ws)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    // 2. Empty queue check.
    if (dec->delivery_count == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    // 3. Peek next delivery; report metadata and verify out_cap BEFORE advancing cursor or unpinning!
    const DeliveryEntry& e = dec->delivery_q[dec->delivery_head];
    *out_seq = e.seq;
    *out_bytes = static_cast<size_t>(e.pkt_len);
    if (out_data == nullptr || out_cap < static_cast<size_t>(e.pkt_len)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint8_t* src_ptr = nullptr;
    const auto kind = static_cast<DeliverySlotKind>(e.slot_kind);
    if (kind == DeliverySlotKind::Ring) {
        src_ptr = ring_slot_ptr(dec, e.slot_idx);
        dec->ring_tags[e.slot_idx].pinned_delivery = 0u;
    } else if (kind == DeliverySlotKind::PivotRhs) {
        src_ptr = rhs_slot_ptr(dec, e.slot_idx);
        dec->piv_meta[e.slot_idx].pinned_delivery = 0u;
    } else {
        src_ptr = scratch_slot_ptr(dec, 0u);
        dec->transient_pinned = false;
    }

    std::memcpy(out_data, src_ptr, static_cast<size_t>(e.pkt_len));
    ++dec->delivery_head;
    --dec->delivery_count;
    if (dec->delivery_count == 0u) {
        dec->delivery_head = 0u;
        dec->transient_pinned = false;
        (void)m2_decoder_project_expired(dec);
        replay_deferred_repairs(dec);
    }
    return SERVAL_STATUS_OK;
}

M2DecStats m2_decoder_stats(const M2Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return M2DecStats{};
    }
    M2DecStats s = dec->stats;
    s.active_pivots = dec->active_pivots;
    s.active_vars = dec->active_vars;
    s.deferred_count = dec->deferred_count;
    s.pending_deliveries = dec->delivery_count;
    return s;
}

uint32_t m2_decoder_project_expired(M2Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic || !dec->has_any_event) {
        return 0u;
    }
    // Dual authenticated retention floors: variable is eligible ONLY when strictly older
    // than BOTH (high_end - W - J) AND (high_end - R) where R = W + J + 128!
    const uint64_t floor_span = static_cast<uint64_t>(dec->ring_cap);
    if (dec->high_end <= floor_span) {
        return 0u;
    }
    const uint64_t expire_floor = dec->high_end - floor_span;
    uint32_t projected = 0u;

    bool changed = true;
    while (changed) {
        changed = false;
        // Find oldest expired variable.
        uint16_t v_exp = kInvalidIdx;
        uint64_t min_seq = 0u;
        for (uint32_t v = 0u; v < dec->v_max; ++v) {
            if (dec->var_meta[v].state != static_cast<uint8_t>(VarState::Empty) &&
                dec->var_meta[v].seq < expire_floor) {
                if (v_exp == kInvalidIdx || dec->var_meta[v].seq < min_seq) {
                    v_exp = static_cast<uint16_t>(v);
                    min_seq = dec->var_meta[v].seq;
                }
            }
        }
        if (v_exp == kInvalidIdx) {
            break;
        }
        changed = true;
        ++projected;
        ++dec->stats.projected_vars;

        if (dec->var_meta[v_exp].state == static_cast<uint8_t>(VarState::Pivot)) {
            // In full RREF, v_exp appears ONLY in its own pivot row! Drop that pivot row cleanly.
            const uint16_t p_exp = dec->var_meta[v_exp].piv_row;
            dec->piv_meta[p_exp].valid = 0u;
            dec->piv_meta[p_exp].piv_var = kInvalidIdx;
            std::memset(rref_row_ptr(dec, p_exp), 0, static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
            if (dec->active_pivots > 0u) {
                --dec->active_pivots;
            }
            free_var_slot(dec, v_exp);
            refresh_rref_counts_and_gc(dec);
            continue;
        }

        // v_exp is Free: select oldest containing pivot p_sel, eliminate v_exp from all other
        // pivot rows using p_sel, discard p_sel, and transition p_sel's pivot var -> Free!
        uint16_t p_sel = kInvalidIdx;
        uint64_t best_p_seq = 0u;
        for (uint32_t p = 0u; p < dec->u_cap; ++p) {
            if (dec->piv_meta[p].valid != 0u && rref_row_ptr(dec, p)[v_exp] != 0u) {
                if (p_sel == kInvalidIdx || dec->piv_meta[p].piv_seq < best_p_seq) {
                    p_sel = static_cast<uint16_t>(p);
                    best_p_seq = dec->piv_meta[p].piv_seq;
                }
            }
        }
        if (p_sel == kInvalidIdx) {
            free_var_slot(dec, v_exp);
            continue;
        }

        uint32_t* sel_row = rref_row_ptr(dec, p_sel);
        const uint16_t v_psel = dec->piv_meta[p_sel].piv_var;
        const uint32_t inv_c = serval::gf32_inv(sel_row[v_exp]);
        for (uint32_t v = 0u; v < dec->v_max; ++v) {
            if (sel_row[v] != 0u) {
                sel_row[v] = (v == v_exp) ? 1u : serval::gf32_mul_log(sel_row[v], inv_c);
            }
        }
        packet_scale_gf32(*dec->kt, rhs_slot_ptr(dec, p_sel), rhs_slot_ptr(dec, p_sel),
                          inv_c, dec->coded_bytes);

        for (uint32_t q = 0u; q < dec->u_cap; ++q) {
            if (q == p_sel || dec->piv_meta[q].valid == 0u) {
                continue;
            }
            uint32_t* qrow = rref_row_ptr(dec, q);
            const uint32_t fac = qrow[v_exp];
            if (fac == 0u) {
                continue;
            }
            qrow[v_exp] = 0u;
            for (uint32_t v = 0u; v < dec->v_max; ++v) {
                if (v != v_exp && sel_row[v] != 0u) {
                    qrow[v] ^= serval::gf32_mul_log(fac, sel_row[v]);
                }
            }
            packet_mul_add_gf32(*dec->kt, rhs_slot_ptr(dec, q), rhs_slot_ptr(dec, p_sel),
                                fac, dec->coded_bytes);
        }

        // Discard p_sel; v_psel becomes Free; v_exp is freed.
        dec->var_meta[v_psel].state = static_cast<uint8_t>(VarState::Free);
        dec->var_meta[v_psel].piv_row = kInvalidIdx;
        dec->piv_meta[p_sel].valid = 0u;
        dec->piv_meta[p_sel].piv_var = kInvalidIdx;
        std::memset(sel_row, 0, static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
        if (dec->active_pivots > 0u) {
            --dec->active_pivots;
        }
        free_var_slot(dec, v_exp);
        refresh_rref_counts_and_gc(dec);
        // Note: eliminating v_exp may even leave another surviving pivot uniquely determined!
        harvest_determined_pivots(dec);
        refresh_rref_counts_and_gc(dec);
    }

    if (dec->delivery_count > 1u) {
        sort_deliveries_by_seq(dec);
    }
    return projected;
}

}  // namespace serval::v2::stream
