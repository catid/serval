// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/v2_stream/r4_stream.hpp"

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

inline constexpr uint64_t kR4EncMagic = 0x5356325234454E43ULL;  // "SV2R4ENC"
inline constexpr uint32_t kMaxFifoCap = 5u;

struct R4EncLayout {
    size_t hdr_bytes = 0u;
    size_t raw_off = 0u;
    size_t raw_tags_off = 0u;
    size_t banks_off = 0u;
    size_t btags_off = 0u;
    size_t moments_off = 0u;
    size_t delay_fifo_off = 0u;
    size_t scratch_off = 0u;
    size_t total_bytes = 0u;

    R4ProfileParams r4{};
    uint32_t m_mom = 4u;
    uint32_t r_delay = 4u;
    uint32_t fifo_cap = 3u;
    bool lazy_mode = false;
    size_t coded_bytes = 0u;
};

}  // namespace

struct alignas(64) R4Encoder {
    uint64_t magic = 0u;
    serval_v2_options_t opts{};
    R4ProfileParams r4{};
    const serval::KernelTable* kt = nullptr;

    void* workspace_base = nullptr;
    size_t workspace_bytes = 0u;
    size_t coded_bytes = 0u;

    uint32_t m_mom = 4u;
    uint32_t r_delay = 4u;      // 4 for W in {64, 1024} (W % L == 4); 0 otherwise
    uint32_t fifo_cap = 3u;     // D = 3 (LAW_DEFAULT / R6) or D = 5 (LAW_R4_D5)
    bool lazy_mode = false;     // Mode 2B copy-only add_source
    bool ref_shake128 = false;

    // Sub-arena pointers inside caller workspace.
    uint8_t* raw_data = nullptr;        // W * coded_bytes
    uint64_t* raw_tags = nullptr;       // W * 8 (0 = empty, seq + 1 = live seq)
    uint8_t* banks_data = nullptr;      // 2 * L * coded_bytes (Mode 2A) or L * coded_bytes (Mode 2B)
    uint64_t* btags = nullptr;          // 2 * L * 8 generation tags (Mode 2A)
    uint8_t* moments_data = nullptr;    // m_mom * coded_bytes
    uint8_t* delay_fifo_data = nullptr; // (r_delay + fifo_cap) * coded_bytes
    uint8_t* scratch_data = nullptr;    // 8 * coded_bytes ([0..3]=active scratch, [4..7]=next_delay)

    // Sequence & window state.
    uint64_t base_seq = 0u;
    uint64_t t_count = 0u;
    uint64_t next_seq = 0u;

    // Moving-origin shifted moment state (h_cur aligned to 256 for W >= 256; 0 for W < 256).
    uint16_t moment_origin = 0u;

    // 2-bank rolling state (Mode 2A).
    uint32_t cur_bank = 0u;
    uint64_t cur_q = 0u;
    uint64_t cur_gen = 1u;
    uint64_t nxt_q = 1u;
    uint64_t nxt_gen = 2u;
    uint64_t gen_counter = 2u;

    bool has_emitted = false;
    uint64_t next_repair_ord = 0u;
    uint32_t bank_step_j = 0u;      // Number of repair steps already executed in cur_q [0..L]
    uint32_t scan_start = 0u;       // Circular physical ring start for nxt_bank
    uint32_t next_cursor = 0u;      // Number of physical slots scanned in nxt_bank [0..W]
    uint32_t folded_a = 0u;         // Number of residue classes folded in nxt_bank [0..A]
    uint32_t c_hat = 4u;            // Cadence hint for circular scan offset

    // Delay ring (4 slots) & bounded D-FIFO metadata.
    uint64_t delay_seq[4]{};
    uint8_t  delay_valid_slot[4]{};
    uint64_t next_delay_seq[4]{};
    uint8_t  next_delay_valid[4]{};

    uint32_t fifo_head = 0u;
    uint32_t fifo_count = 0u;
    uint16_t fifo_res[kMaxFifoCap]{};  // residue in [0, L)

    // Precomputed rho^k in GF(2^8) for k in [0, d).
    uint8_t rho_pows[8]{};

    // Per-emit incremental work counters (bounded <= 14 scans, <= 2 folds per sequential emit).
    uint32_t last_emit_scans = 0u;
    uint32_t last_emit_folds = 0u;
};

namespace {

[[nodiscard]] bool compute_r4_enc_layout(const serval_v2_options_t& opts, R4EncLayout& out) noexcept {
    R4ProfileParams pp{};
    if (!r4_get_profile_params(opts.w, pp)) {
        return false;
    }
    const bool lazy = (opts.flags & SERVAL_V2_FLAG_LAZY_FULL_SCAN) != 0u;
    const uint32_t m_mom = (opts.coding_law == SERVAL_V2_LAW_R6_ORTHO) ? 6u : 4u;
    const uint32_t r_delay = ((opts.w % pp.L) == 4u) ? 4u : 0u;
    const uint32_t fifo_cap = (opts.coding_law == SERVAL_V2_LAW_R4_D5) ? 5u : 3u;
    const size_t coded_bytes = static_cast<size_t>(opts.packet_bytes);

    out = R4EncLayout{};
    out.r4 = pp;
    out.m_mom = m_mom;
    out.r_delay = r_delay;
    out.fifo_cap = fifo_cap;
    out.lazy_mode = lazy;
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
    if (!alloc(sizeof(R4Encoder), out.hdr_bytes)) return false;
    if (!checked_mul_sz(opts.w, coded_bytes, sz) || !alloc(sz, out.raw_off)) return false;
    if (!checked_mul_sz(opts.w, sizeof(uint64_t), sz) || !alloc(sz, out.raw_tags_off)) return false;

    if (lazy) {
        // Mode 2B: only 1 temporary L-bin buffer + moments + 2 scratch slots.
        if (!checked_mul_sz(pp.L, coded_bytes, sz) || !alloc(sz, out.banks_off)) return false;
        out.btags_off = cur;
        if (!checked_mul_sz(m_mom, coded_bytes, sz) || !alloc(sz, out.moments_off)) return false;
        out.delay_fifo_off = cur;
        if (!checked_mul_sz(2u, coded_bytes, sz) || !alloc(sz, out.scratch_off)) return false;
    } else {
        // Mode 2A: exact 2-bank + btags + moments + (r_delay + D) delay_fifo + 8-slot scratch.
        if (!checked_mul_sz(static_cast<size_t>(2u) * pp.L, coded_bytes, sz) ||
            !alloc(sz, out.banks_off)) return false;
        if (!checked_mul_sz(static_cast<size_t>(2u) * pp.L, sizeof(uint64_t), sz) ||
            !alloc(sz, out.btags_off)) return false;
        if (!checked_mul_sz(m_mom, coded_bytes, sz) || !alloc(sz, out.moments_off)) return false;
        if (!checked_mul_sz(static_cast<size_t>(r_delay + fifo_cap), coded_bytes, sz) ||
            !alloc(sz, out.delay_fifo_off)) return false;
        if (!checked_mul_sz(8u, coded_bytes, sz) || !alloc(sz, out.scratch_off)) return false;
    }

    out.total_bytes = cur;
    return true;
}

[[nodiscard]] inline uint8_t* raw_slot(R4Encoder* enc, uint32_t phys) noexcept {
    return enc->raw_data + static_cast<size_t>(phys) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* bank_slot(R4Encoder* enc, uint32_t bank_idx, uint32_t slot) noexcept {
    return enc->banks_data +
           (static_cast<size_t>(bank_idx) * enc->r4.L + slot) * enc->coded_bytes;
}

[[nodiscard]] inline uint64_t& bank_tag(R4Encoder* enc, uint32_t bank_idx, uint32_t slot) noexcept {
    return enc->btags[static_cast<size_t>(bank_idx) * enc->r4.L + slot];
}

[[nodiscard]] inline uint8_t* moment_slot(R4Encoder* enc, uint32_t idx) noexcept {
    return enc->moments_data + static_cast<size_t>(idx) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* delay_slot(R4Encoder* enc, uint32_t idx) noexcept {
    return enc->delay_fifo_data + static_cast<size_t>(idx) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* fifo_slot(R4Encoder* enc, uint32_t idx) noexcept {
    return enc->delay_fifo_data + static_cast<size_t>(enc->r_delay + idx) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* scratch_slot(R4Encoder* enc, uint32_t idx) noexcept {
    return enc->scratch_data + static_cast<size_t>(idx) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* next_delay_slot(R4Encoder* enc, uint32_t idx) noexcept {
    // Non-overlapping schedule: scratch[4..7] permanently hold B_next's 4 next_delay slots!
    return enc->scratch_data + static_cast<size_t>(4u + idx) * enc->coded_bytes;
}

[[nodiscard]] inline bool is_phys_scanned(const R4Encoder* enc, uint32_t phys) noexcept {
    const uint32_t mask = enc->r4.w - 1u;
    const uint32_t rel = (phys - enc->scan_start) & mask;
    return rel < enc->next_cursor;
}

[[nodiscard]] inline uint16_t bank_gf16_coeff(const R4Encoder* enc, uint64_t q_bank, uint64_t seq) noexcept {
    const uint32_t b_q = r4_bank_base_freq(enc->r4, q_bank);
    const uint32_t exp_idx =
        static_cast<uint32_t>((static_cast<uint64_t>(b_q) * (seq % 65535ULL)) % 65535ULL);
    return serval::gf16_log_exp_tables().exp_table[exp_idx];
}

// Lazy-zero XOR into a bank slot (O(1) generation tag avoids bulk bank clears!).
inline void bank_xor_gen(R4Encoder* enc,
                         uint32_t bank_idx,
                         uint64_t gen,
                         uint32_t slot,
                         const uint8_t* src,
                         uint8_t c8) noexcept {
    uint8_t* dst = bank_slot(enc, bank_idx, slot);
    uint64_t& tag = bank_tag(enc, bank_idx, slot);
    if (tag != gen) {
        tag = gen;
        packet_scale_gf8(*enc->kt, dst, src, c8, enc->coded_bytes);
    } else {
        packet_mul_add_gf8(*enc->kt, dst, src, c8, enc->coded_bytes);
    }
}

// Fold a pre-scaled GF(2^16) delta for residue `bin_r` into a FOLDED bank (cur_bank or folded class of nxt_bank).
inline void add_scaled_delta_to_folded_bank(R4Encoder* enc,
                                            uint32_t bank_idx,
                                            uint64_t gen,
                                            uint32_t bin_r,
                                            const uint8_t* scaled_delta) noexcept {
    const uint32_t A = enc->r4.A;
    const uint32_t d = enc->r4.d;
    const uint32_t a = bin_r % A;
    const uint32_t k = bin_r / A;
    const uint32_t base = a * d;
    for (uint32_t h = 0u; h < d; ++h) {
        const uint8_t c8 = enc->rho_pows[(h * k) % d];
        bank_xor_gen(enc, bank_idx, gen, base + h, scaled_delta, c8);
    }
}

// Add a pre-scaled GF(2^16) delta for residue `bin_r` into nxt_bank (raw if a >= folded_a, folded if a < folded_a).
inline void add_scaled_delta_to_nxt_bank(R4Encoder* enc,
                                         uint32_t bin_r,
                                         const uint8_t* scaled_delta) noexcept {
    const uint32_t nxt_bank = 1u - enc->cur_bank;
    const uint32_t A = enc->r4.A;
    const uint32_t d = enc->r4.d;
    const uint32_t a = bin_r % A;
    const uint32_t k = bin_r / A;
    if (a < enc->folded_a) {
        add_scaled_delta_to_folded_bank(enc, nxt_bank, enc->nxt_gen, bin_r, scaled_delta);
    } else {
        bank_xor_gen(enc, nxt_bank, enc->nxt_gen, a * d + k, scaled_delta, 1u);
    }
}

// Drain 1 delta from the front of cur_bank's D-FIFO into folded C_cur.
inline void drain_one_fifo(R4Encoder* enc) noexcept {
    if (enc->fifo_count == 0u) {
        return;
    }
    const uint32_t slot = enc->fifo_head;
    const uint32_t bin_r = enc->fifo_res[slot];
    add_scaled_delta_to_folded_bank(enc, enc->cur_bank, enc->cur_gen, bin_r, fifo_slot(enc, slot));
    enc->fifo_head = (slot + 1u) % enc->fifo_cap;
    --enc->fifo_count;
}

// Drain ALL pending deltas from cur_bank's D-FIFO into folded C_cur (called before querying cur_bank).
inline void drain_all_fifo(R4Encoder* enc) noexcept {
    while (enc->fifo_count > 0u) {
        drain_one_fifo(enc);
    }
}

// Enqueue one combined B_cur-scaled delta `(delta_buf, bin_r)` into D-FIFO with mandatory drain-before-enqueue!
inline void enqueue_cur_fifo(R4Encoder* enc, uint32_t bin_r, const uint8_t* delta_buf) noexcept {
    if (enc->fifo_count == enc->fifo_cap) {
        drain_one_fifo(enc);
    }
    const uint32_t tail = (enc->fifo_head + enc->fifo_count) % enc->fifo_cap;
    std::memcpy(fifo_slot(enc, tail), delta_buf, enc->coded_bytes);
    enc->fifo_res[tail] = static_cast<uint16_t>(bin_r);
    ++enc->fifo_count;
}

// Fold one residue class `a` in nxt_bank from raw B[a*d + 0..d-1] to folded C[a*d + 0..d-1]
// using ONLY scratch[0..3] (keeping scratch[4..7] = next_delay untouched!).
void fold_nxt_class(R4Encoder* enc, uint32_t a) noexcept {
    const uint32_t nxt_bank = 1u - enc->cur_bank;
    const uint64_t gen = enc->nxt_gen;
    const uint32_t d = enc->r4.d;
    const uint32_t base = a * d;
    const size_t S = enc->coded_bytes;

    // Check if all d raw entries are untouched (generation != gen) -> all-zero class, O(1)!
    bool any_live = false;
    for (uint32_t k = 0u; k < d; ++k) {
        if (bank_tag(enc, nxt_bank, base + k) == gen) {
            any_live = true;
            break;
        }
    }
    if (!any_live) {
        return;  // Generation tags remain != gen -> logically all zero!
    }

    // Materialize zero for untouched slots inside class `a` before transform.
    for (uint32_t k = 0u; k < d; ++k) {
        if (bank_tag(enc, nxt_bank, base + k) != gen) {
            std::memset(bank_slot(enc, nxt_bank, base + k), 0, S);
            bank_tag(enc, nxt_bank, base + k) = gen;
        }
    }

    // Compute F[h] = sum_{k=0}^{d-1} rho^((h*k)%d) * raw[base + k] for h = 0..d-1.
    // Store F[0 .. d-2] in scratch[0 .. d-2] (d-1 <= 4 slots!), then write F[d-1] directly
    // into bank[base + d - 1] (after computing into scratch? No: for d=5, h=0..3 go to scratch[0..3],
    // then compute h=4 into raw[base+0]?! Wait: raw[base+0] is read by h=4! Instead, compute h=4
    // using raw[base+0..4] by overwriting raw[base+0] only AFTER reading it:
    //   1. F[0..3] -> scratch[0..3] (reads raw[base+0..4] untouched)
    //   2. Scale raw[base+4] in-place by rho^((4*4)%5) = rho^1, then mul_add raw[base+0..3] into raw[base+4]!
    //   3. Copy scratch[0..3] -> raw[base+0..3]!
    // CHECK THAT!! ZERO extra scratch slots beyond scratch[0..3]! Works for BOTH d=3 and d=5!).
    for (uint32_t h = 0u; h < d - 1u; ++h) {
        uint8_t* dst = scratch_slot(enc, h);
        std::memcpy(dst, bank_slot(enc, nxt_bank, base + 0u), S);
        for (uint32_t k = 1u; k < d; ++k) {
            const uint8_t c8 = enc->rho_pows[(h * k) % d];
            packet_mul_add_gf8(*enc->kt, dst, bank_slot(enc, nxt_bank, base + k), c8, S);
        }
    }
    // Compute F[d - 1] directly into bank_slot(base + d - 1)!
    {
        const uint32_t h = d - 1u;
        uint8_t* dst = bank_slot(enc, nxt_bank, base + h);
        const uint8_t c_last = enc->rho_pows[(h * (d - 1u)) % d];
        packet_scale_gf8(*enc->kt, dst, dst, c_last, S);
        for (uint32_t k = 0u; k < d - 1u; ++k) {
            const uint8_t c8 = enc->rho_pows[(h * k) % d];
            packet_mul_add_gf8(*enc->kt, dst, bank_slot(enc, nxt_bank, base + k), c8, S);
        }
    }
    for (uint32_t h = 0u; h < d - 1u; ++h) {
        std::memcpy(bank_slot(enc, nxt_bank, base + h), scratch_slot(enc, h), S);
    }
}

// Start fresh nxt_bank for bank epoch `q_new` in O(1) via generation bump.
void start_next_bank(R4Encoder* enc, uint64_t q_new) noexcept {
    enc->nxt_q = q_new;
    enc->nxt_gen = ++enc->gen_counter;
    const uint32_t offset = static_cast<uint32_t>(
        (enc->next_seq + std::min<uint64_t>(static_cast<uint64_t>(enc->r4.scan_steps) * enc->c_hat,
                                            enc->r4.w)) &
        static_cast<uint64_t>(enc->r4.w - 1u));
    enc->scan_start = offset;
    enc->next_cursor = 0u;
    enc->folded_a = 0u;

    for (uint32_t i = 0u; i < 4u; ++i) {
        enc->next_delay_valid[i] = 0u;
        enc->next_delay_seq[i] = 0u;
    }
    // Pre-seed next_delay for the newest min(t_count, r_delay) live sources so Rule 1/3 hold
    // identically even if zero new sources arrive or cold startup starts mid-scan!
    if (enc->r_delay > 0u && enc->t_count > 0u) {
        const uint64_t delay_cnt =
            (enc->t_count < enc->r_delay) ? enc->t_count : static_cast<uint64_t>(enc->r_delay);
        const uint64_t newest_lo = enc->next_seq - delay_cnt;
        for (uint64_t s = newest_lo; s < enc->next_seq; ++s) {
            const uint32_t phys = static_cast<uint32_t>(s & static_cast<uint64_t>(enc->r4.w - 1u));
            const uint32_t dslot = static_cast<uint32_t>(s & 3u);
            const uint16_t c16 = bank_gf16_coeff(enc, enc->nxt_q, s);
            packet_scale_gf16(*enc->kt, next_delay_slot(enc, dslot), raw_slot(enc, phys),
                              c16, enc->coded_bytes);
            enc->next_delay_seq[dslot] = s;
            enc->next_delay_valid[dslot] = 1u;
        }
    }
}

// Advance nxt_bank by one repair-step `j` in `[0, L)`:
//   - j < scan_steps: scan physical ring slots [floor(j*W/n), floor((j+1)*W/n))
//   - j >= scan_steps: fold <= 2 residue classes per emit until folded_a == A
void advance_next_bank_step(R4Encoder* enc, uint32_t step_j) noexcept {
    const uint32_t n = enc->r4.scan_steps;
    const uint32_t W = enc->r4.w;
    const uint32_t mask = W - 1u;

    if (step_j < n) {
        const uint32_t target = static_cast<uint32_t>(
            (static_cast<uint64_t>(step_j + 1u) * W) / static_cast<uint64_t>(n));
        const uint64_t delay_cnt =
            (enc->t_count < enc->r_delay) ? enc->t_count : static_cast<uint64_t>(enc->r_delay);
        const uint64_t newest_lo = enc->next_seq - delay_cnt;
        const uint64_t win_lo = (enc->t_count > W) ? (enc->next_seq - W) : enc->base_seq;

        uint8_t* tmp = scratch_slot(enc, 0u);
        while (enc->next_cursor < target) {
            const uint32_t phys = (enc->scan_start + enc->next_cursor) & mask;
            ++enc->next_cursor;
            ++enc->last_emit_scans;
            const uint64_t tag = enc->raw_tags[phys];
            if (tag == 0u) {
                continue;
            }
            const uint64_t s = tag - 1u;
            if (s < win_lo || s >= enc->next_seq) {
                continue;
            }
            const uint16_t c16 = bank_gf16_coeff(enc, enc->nxt_q, s);
            // Rule 3: exclude newest r_delay sources [newest_lo, next_seq) from nxt_bank's bins,
            // reconciling them in next_delay[s % 4]!
            if (enc->r_delay > 0u && s >= newest_lo) {
                const uint32_t dslot = static_cast<uint32_t>(s & 3u);
                packet_scale_gf16(*enc->kt, next_delay_slot(enc, dslot), raw_slot(enc, phys),
                                  c16, enc->coded_bytes);
                enc->next_delay_seq[dslot] = s;
                enc->next_delay_valid[dslot] = 1u;
                continue;
            }
            packet_scale_gf16(*enc->kt, tmp, raw_slot(enc, phys), c16, enc->coded_bytes);
            add_scaled_delta_to_nxt_bank(enc, static_cast<uint32_t>(s % enc->r4.L), tmp);
        }
    } else {
        // Fold <= 2 residue classes per emit across the remaining (L - scan_steps) emissions.
        uint32_t to_fold = 2u;
        while (to_fold > 0u && enc->folded_a < enc->r4.A) {
            fold_nxt_class(enc, enc->folded_a);
            ++enc->folded_a;
            ++enc->last_emit_folds;
            --to_fold;
        }
    }
}

// Complete any remaining steps of nxt_bank before swapping cur_bank <- nxt_bank!
void finish_and_swap_banks(R4Encoder* enc) noexcept {
    while (enc->bank_step_j < enc->r4.L) {
        advance_next_bank_step(enc, enc->bank_step_j);
        ++enc->bank_step_j;
    }
    // Defensive: ensure all W physical slots scanned & all A classes folded before swap!
    if (enc->next_cursor < enc->r4.w) {
        advance_next_bank_step(enc, enc->r4.scan_steps - 1u);
    }
    while (enc->folded_a < enc->r4.A) {
        fold_nxt_class(enc, enc->folded_a);
        ++enc->folded_a;
        ++enc->last_emit_folds;
    }

    // Swap active bank pointer in O(1); dispose outgoing cur_bank FIFO and install next_delay!
    enc->cur_bank = 1u - enc->cur_bank;
    enc->cur_q = enc->nxt_q;
    enc->cur_gen = enc->nxt_gen;
    enc->fifo_head = 0u;
    enc->fifo_count = 0u;
    enc->bank_step_j = 0u;

    for (uint32_t i = 0u; i < 4u; ++i) {
        enc->delay_valid_slot[i] = enc->next_delay_valid[i];
        enc->delay_seq[i] = enc->next_delay_seq[i];
        if (enc->r_delay > 0u && enc->next_delay_valid[i] != 0u) {
            std::memcpy(delay_slot(enc, i), next_delay_slot(enc, i), enc->coded_bytes);
        }
    }

    start_next_bank(enc, enc->cur_q + 1u);
}

// Rebuild cur_bank directly for arbitrary target bank q_target (used only on non-contiguous > L jump).
void rebuild_cur_bank_direct(R4Encoder* enc, uint64_t q_target) noexcept {
    enc->cur_q = q_target;
    enc->cur_gen = ++enc->gen_counter;
    enc->fifo_head = 0u;
    enc->fifo_count = 0u;
    enc->bank_step_j = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        enc->delay_valid_slot[i] = 0u;
        enc->delay_seq[i] = 0u;
    }

    const uint32_t W = enc->r4.w;
    const uint64_t win_lo = (enc->t_count > W) ? (enc->next_seq - W) : enc->base_seq;
    const uint64_t delay_cnt =
        (enc->t_count < enc->r_delay) ? enc->t_count : static_cast<uint64_t>(enc->r_delay);
    const uint64_t newest_lo = enc->next_seq - delay_cnt;

    uint8_t* tmp = scratch_slot(enc, 0u);
    for (uint64_t s = win_lo; s < enc->next_seq; ++s) {
        const uint32_t phys = static_cast<uint32_t>(s & static_cast<uint64_t>(W - 1u));
        const uint16_t c16 = bank_gf16_coeff(enc, enc->cur_q, s);
        if (enc->r_delay > 0u && s >= newest_lo) {
            const uint32_t dslot = static_cast<uint32_t>(s & 3u);
            packet_scale_gf16(*enc->kt, delay_slot(enc, dslot), raw_slot(enc, phys), c16, enc->coded_bytes);
            enc->delay_seq[dslot] = s;
            enc->delay_valid_slot[dslot] = 1u;
        } else {
            packet_scale_gf16(*enc->kt, tmp, raw_slot(enc, phys), c16, enc->coded_bytes);
            add_scaled_delta_to_folded_bank(
                enc, enc->cur_bank, enc->cur_gen, static_cast<uint32_t>(s % enc->r4.L), tmp);
        }
        ++enc->last_emit_scans;
    }
    start_next_bank(enc, enc->cur_q + 1u);
}

// Char-2 moving-origin binomial shift for R4 (4 GF16 MACs) or R6 (subset binomial shift) on moments!
void shift_moment_origin(R4Encoder* enc, uint16_t new_origin) noexcept {
    const uint16_t delta = static_cast<uint16_t>(enc->moment_origin ^ new_origin);
    if (delta == 0u) {
        return;
    }
    const size_t S = enc->coded_bytes;
    if (enc->m_mom == 4u) {
        // Exact 4-GF16-MAC Horner formula from verify_carbon_m2.py:687-691:
        //   M0' = M0
        //   M1' = M1 ^ delta * M0
        //   M2' = M2 ^ delta^2 * M0
        //   M3' = M3 ^ delta * (M2 ^ delta * M1')
        uint8_t* m0 = moment_slot(enc, 0u);
        uint8_t* m1 = moment_slot(enc, 1u);
        uint8_t* m2 = moment_slot(enc, 2u);
        uint8_t* m3 = moment_slot(enc, 3u);
        uint8_t* tmp = scratch_slot(enc, 3u);
        const uint16_t d2 = serval::gf16_mul_log(delta, delta);

        // Compute M1' in place
        packet_mul_add_gf16(*enc->kt, m1, m0, delta, S);
        // Compute tmp = M2_old ^ delta * M1' BEFORE updating M2 -> M2'
        std::memcpy(tmp, m2, S);
        packet_mul_add_gf16(*enc->kt, tmp, m1, delta, S);
        // Update M3' = M3 ^ delta * tmp
        packet_mul_add_gf16(*enc->kt, m3, tmp, delta, S);
        // Update M2' = M2_old ^ delta^2 * M0
        packet_mul_add_gf16(*enc->kt, m2, m0, d2, S);
    } else {
        // General char-2 subset binomial shift M'_j = sum_{i subseteq j} delta^(j-i) M_i (descending j!).
        uint16_t dpows[6]{};
        dpows[0] = 1u;
        for (uint32_t k = 1u; k < enc->m_mom && k < 6u; ++k) {
            dpows[k] = serval::gf16_mul_log(dpows[k - 1u], delta);
        }
        for (int j = static_cast<int>(enc->m_mom) - 1; j >= 1; --j) {
            uint8_t* mj = moment_slot(enc, static_cast<uint32_t>(j));
            for (int i = 0; i < j; ++i) {
                if ((i & j) == i) {
                    packet_mul_add_gf16(*enc->kt, mj, moment_slot(enc, static_cast<uint32_t>(i)),
                                        dpows[static_cast<uint32_t>(j - i)], S);
                }
            }
        }
    }
    enc->moment_origin = new_origin;
}

void reset_r4_enc_state(R4Encoder* enc, uint64_t new_epoch) noexcept {
    enc->opts.session_epoch = new_epoch;
    std::memset(enc->raw_tags, 0, static_cast<size_t>(enc->r4.w) * sizeof(uint64_t));
    std::memset(enc->moments_data, 0, static_cast<size_t>(enc->m_mom) * enc->coded_bytes);
    if (!enc->lazy_mode) {
        std::memset(enc->btags, 0, static_cast<size_t>(2u * enc->r4.L) * sizeof(uint64_t));
    }
    enc->base_seq = 0u;
    enc->t_count = 0u;
    enc->next_seq = 0u;
    enc->moment_origin = 0u;
    enc->cur_bank = 0u;
    enc->cur_q = 0u;
    enc->cur_gen = 1u;
    enc->nxt_q = 1u;
    enc->nxt_gen = 2u;
    enc->gen_counter = 2u;
    enc->has_emitted = false;
    enc->next_repair_ord = 0u;
    enc->bank_step_j = 0u;
    enc->scan_start = 0u;
    enc->next_cursor = 0u;
    enc->folded_a = 0u;
    enc->fifo_head = 0u;
    enc->fifo_count = 0u;
    enc->last_emit_scans = 0u;
    enc->last_emit_folds = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        enc->delay_valid_slot[i] = 0u;
        enc->delay_seq[i] = 0u;
        enc->next_delay_valid[i] = 0u;
        enc->next_delay_seq[i] = 0u;
    }
    if (!enc->lazy_mode) {
        start_next_bank(enc, 1u);
    }
}

}  // namespace

serval_status_t r4_encoder_workspace_bytes(const serval_v2_options_t* opts,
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
    R4EncLayout layout{};
    if (!compute_r4_enc_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_bytes = layout.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_create(const serval_v2_options_t* opts,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  R4Encoder** out_enc) noexcept {
    if (opts == nullptr || out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_enc, sizeof(*out_enc), sp_out) ||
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
    *out_enc = nullptr;

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) {
        return kst;
    }

    R4EncLayout layout{};
    if (!compute_r4_enc_layout(*opts, layout)) {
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
    auto* enc = new (base) R4Encoder{};
    enc->magic = kR4EncMagic;
    enc->opts = *opts;
    enc->r4 = layout.r4;
    enc->kt = kt;
    enc->workspace_base = workspace;
    enc->workspace_bytes = workspace_bytes;
    enc->coded_bytes = layout.coded_bytes;
    enc->m_mom = layout.m_mom;
    enc->r_delay = layout.r_delay;
    enc->fifo_cap = layout.fifo_cap;
    enc->lazy_mode = layout.lazy_mode;
    enc->ref_shake128 = (opts->flags & SERVAL_V2_FLAG_REF_SHAKE128) != 0u;

    enc->raw_data = start_trivial_array<uint8_t>(
        base + layout.raw_off, static_cast<size_t>(layout.r4.w) * layout.coded_bytes);
    enc->raw_tags = start_trivial_array<uint64_t>(base + layout.raw_tags_off, layout.r4.w);
    enc->banks_data = start_trivial_array<uint8_t>(
        base + layout.banks_off,
        static_cast<size_t>(layout.lazy_mode ? 1u : 2u) * static_cast<size_t>(layout.r4.L) *
            layout.coded_bytes);
    enc->btags = layout.lazy_mode
                     ? nullptr
                     : start_trivial_array<uint64_t>(
                           base + layout.btags_off, static_cast<size_t>(2u) * layout.r4.L);
    enc->moments_data = start_trivial_array<uint8_t>(
        base + layout.moments_off, static_cast<size_t>(layout.m_mom) * layout.coded_bytes);
    enc->delay_fifo_data =
        layout.lazy_mode
            ? nullptr
            : start_trivial_array<uint8_t>(
                  base + layout.delay_fifo_off,
                  static_cast<size_t>(layout.r_delay + layout.fifo_cap) * layout.coded_bytes);
    enc->scratch_data = start_trivial_array<uint8_t>(
        base + layout.scratch_off,
        static_cast<size_t>(layout.lazy_mode ? 2u : 8u) * layout.coded_bytes);

    enc->rho_pows[0] = 1u;
    for (uint32_t k = 1u; k < enc->r4.d && k < 8u; ++k) {
        enc->rho_pows[k] = serval::gf8_mul(enc->rho_pows[k - 1u], enc->r4.rho);
    }

    reset_r4_enc_state(enc, opts->session_epoch);
    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_reset(R4Encoder* enc, uint64_t session_epoch) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    reset_r4_enc_state(enc, session_epoch);
    return SERVAL_STATUS_OK;
}

void r4_encoder_destroy(R4Encoder* enc) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic) {
        return;
    }
    enc->magic = 0u;
    enc->workspace_base = nullptr;
    enc->workspace_bytes = 0u;
}

serval_status_t r4_encoder_add_source(R4Encoder* enc,
                                      uint64_t seq,
                                      const uint8_t* data,
                                      size_t data_bytes) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic ||
        data == nullptr || seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes != static_cast<size_t>(enc->opts.packet_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteSpan sp_ws{}, sp_in{};
    if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
        !make_span(data, data_bytes, sp_in) ||
        spans_overlap(sp_ws, sp_in)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    if (enc->t_count == 0u) {
        if (seq != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        enc->base_seq = 0u;
        enc->next_seq = 0u;
    } else if (seq != enc->next_seq) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t W = enc->r4.w;
    const uint32_t phys = static_cast<uint32_t>(seq & static_cast<uint64_t>(W - 1u));
    const size_t S = enc->coded_bytes;

    // Mode 2B: Pure copy-only ring insertion!
    if (enc->lazy_mode) {
        std::memcpy(raw_slot(enc, phys), data, S);
        enc->raw_tags[phys] = seq + 1u;
        ++enc->t_count;
        enc->next_seq = enc->base_seq + enc->t_count;
        return SERVAL_STATUS_OK;
    }

    // Mode 2A: Delayed-Pair 2-Bank + Moving-Origin Shifted Moments!
    const bool has_eviction = (enc->t_count >= static_cast<uint64_t>(W));
    const uint64_t seq_ev = has_eviction ? (seq - W) : 0u;
    const uint16_t y_s = static_cast<uint16_t>(seq & static_cast<uint64_t>(W - 1u));

    // Align moving-origin h_cur to high byte of y_s so z_s = y_s ^ h_cur < 256 (GF(2^8)!)
    const uint16_t target_origin = (W >= 256u) ? static_cast<uint16_t>(y_s & 0xFF00u) : 0u;
    if (target_origin != enc->moment_origin) {
        shift_moment_origin(enc, target_origin);
    }

    // Compute moment update delta: since (seq - W) % W == seq % W, eviction + insertion share z_s!
    const uint8_t z_s = static_cast<uint8_t>((y_s ^ enc->moment_origin) & 0xFFu);
    const uint8_t* mom_delta = data;
    if (has_eviction) {
        // Prepare scratch[2] = B_cur-scaled eviction AND scratch[3] = B_next-scaled eviction BEFORE overwriting raw[phys]!
        const uint16_t ev_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq_ev);
        packet_scale_gf16(*enc->kt, scratch_slot(enc, 2u), raw_slot(enc, phys), ev_cur_c16, S);

        // Rule 5: Scanned-only eviction subtraction from nxt_bank!
        if (is_phys_scanned(enc, phys)) {
            const uint16_t ev_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq_ev);
            packet_scale_gf16(*enc->kt, scratch_slot(enc, 3u), raw_slot(enc, phys), ev_nxt_c16, S);
            add_scaled_delta_to_nxt_bank(enc, static_cast<uint32_t>(seq_ev % enc->r4.L), scratch_slot(enc, 3u));
        }

        // scratch[1] = data ^ old_raw for fused moment update!
        std::memcpy(scratch_slot(enc, 1u), data, S);
        packet_xor(*enc->kt, scratch_slot(enc, 1u), raw_slot(enc, phys), S);
        mom_delta = scratch_slot(enc, 1u);
    }

    // Update all m_mom shifted moments in GF(2^8) (3 GF8 MACs for R4, 5 for R6)!
    packet_xor(*enc->kt, moment_slot(enc, 0u), mom_delta, S);
    uint8_t zp = z_s;
    for (uint32_t i = 1u; i < enc->m_mom; ++i) {
        packet_mul_add_gf8(*enc->kt, moment_slot(enc, i), mom_delta, zp, S);
        zp = serval::gf8_mul(zp, z_s);
    }

    // Store incoming source into raw ring!
    std::memcpy(raw_slot(enc, phys), data, S);
    enc->raw_tags[phys] = seq + 1u;

    if (enc->r_delay == 4u) {
        const uint32_t dslot = static_cast<uint32_t>(seq & 3u);
        // Rule 2 & Rule 4: Retire outgoing delayed entry seq_d = seq - 4 when t >= 4!
        if (enc->t_count >= 4u) {
            const uint64_t seq_d = seq - 4u;
            const uint32_t bin_r = static_cast<uint32_t>(seq_d % enc->r4.L);
            std::memcpy(scratch_slot(enc, 0u), delay_slot(enc, dslot), S);
            if (has_eviction) {
                // Delayed-pair identity: (seq - 4) % L == (seq - W) % L -> combine into ONE delta!
                packet_xor(*enc->kt, scratch_slot(enc, 0u), scratch_slot(enc, 2u), S);
            }
            enqueue_cur_fifo(enc, bin_r, scratch_slot(enc, 0u));

            // Rule 4: Fold B_next-scaled seq_d into nxt_bank iff phys(seq_d) was already scanned!
            const uint32_t phys_d = static_cast<uint32_t>(seq_d & static_cast<uint64_t>(W - 1u));
            if (is_phys_scanned(enc, phys_d)) {
                add_scaled_delta_to_nxt_bank(enc, bin_r, next_delay_slot(enc, dslot));
            }
        }

        // Rule 1: UNCONDITIONAL write of B_cur-scaled seq into delay_ring[seq % 4]
        // AND B_next-scaled seq into next_delay[seq % 4] (incl. cold 0 <= t < 4)!
        const uint16_t in_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq);
        packet_scale_gf16(*enc->kt, delay_slot(enc, dslot), data, in_cur_c16, S);
        enc->delay_seq[dslot] = seq;
        enc->delay_valid_slot[dslot] = 1u;

        const uint16_t in_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq);
        packet_scale_gf16(*enc->kt, next_delay_slot(enc, dslot), data, in_nxt_c16, S);
        enc->next_delay_seq[dslot] = seq;
        enc->next_delay_valid[dslot] = 1u;
    } else {
        // General r_delay == 0 path (W in {128, 4096, 16384}): enqueue eviction & insertion directly!
        if (has_eviction) {
            enqueue_cur_fifo(enc, static_cast<uint32_t>(seq_ev % enc->r4.L), scratch_slot(enc, 2u));
        }
        const uint16_t in_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq);
        packet_scale_gf16(*enc->kt, scratch_slot(enc, 0u), data, in_cur_c16, S);
        enqueue_cur_fifo(enc, static_cast<uint32_t>(seq % enc->r4.L), scratch_slot(enc, 0u));

        if (is_phys_scanned(enc, phys)) {
            const uint16_t in_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq);
            packet_scale_gf16(*enc->kt, scratch_slot(enc, 0u), data, in_nxt_c16, S);
            add_scaled_delta_to_nxt_bank(enc, static_cast<uint32_t>(seq % enc->r4.L), scratch_slot(enc, 0u));
        }
    }

    ++enc->t_count;
    enc->next_seq = enc->base_seq + enc->t_count;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_emit_repair(R4Encoder* enc,
                                       uint64_t repair_ord,
                                       uint8_t* out_wire,
                                       size_t out_cap,
                                       size_t* out_written) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic ||
        out_wire == nullptr || out_written == nullptr ||
        repair_ord == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_out{}, sp_wr{};
    if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
        !make_span(out_wire, out_cap, sp_out) ||
        !make_span(out_written, sizeof(*out_written), sp_wr)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (spans_overlap(sp_out, sp_wr) || spans_overlap(sp_out, sp_ws) ||
        spans_overlap(sp_wr, sp_ws)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < static_cast<size_t>(enc->opts.packet_bytes)) {
        *out_written = static_cast<size_t>(enc->opts.packet_bytes);
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (enc->t_count == 0u) {
        if (enc->has_emitted && repair_ord < enc->next_repair_ord) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        enc->last_emit_scans = 0u;
        enc->last_emit_folds = 0u;
        // O(1) Mode 2A empty-bank metadata fast-forward: empty banks are identically zero,
        // so advancing cur_q / nxt_q / bank_step_j / next_cursor / folded_a keeps future
        // non-empty emissions strictly within the <= 14-packet incremental bound!
        if (!enc->lazy_mode) {
            const uint32_t L = enc->r4.L;
            const uint32_t W = enc->r4.w;
            const uint32_t A = enc->r4.A;
            const uint32_t n = enc->r4.scan_steps;
            const uint64_t q_r = repair_ord / static_cast<uint64_t>(L);
            const uint32_t j_r = static_cast<uint32_t>(repair_ord % static_cast<uint64_t>(L));
            if (q_r != enc->cur_q) {
                enc->cur_q = q_r;
                enc->cur_gen = ++enc->gen_counter;
                enc->nxt_q = q_r + 1u;
                enc->nxt_gen = ++enc->gen_counter;
                enc->fifo_head = 0u;
                enc->fifo_count = 0u;
                enc->scan_start = static_cast<uint32_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(n) * enc->c_hat, W) &
                    static_cast<uint64_t>(W - 1u));
                enc->bank_step_j = 0u;
                enc->next_cursor = 0u;
                enc->folded_a = 0u;
            }
            const uint32_t next_step = j_r + 1u;
            if (next_step > enc->bank_step_j) {
                enc->bank_step_j = next_step;
            }
            if (enc->bank_step_j <= n) {
                enc->next_cursor = static_cast<uint32_t>(
                    (static_cast<uint64_t>(enc->bank_step_j) * W) / static_cast<uint64_t>(n));
                enc->folded_a = 0u;
            } else {
                enc->next_cursor = W;
                const uint32_t fold_steps = enc->bank_step_j - n;
                const uint32_t f_cnt = fold_steps * 2u;
                enc->folded_a = (f_cnt < A) ? f_cnt : A;
            }
        }
        enc->has_emitted = true;
        enc->next_repair_ord = repair_ord + 1u;
        std::memset(out_wire, 0, enc->coded_bytes);
        *out_written = enc->coded_bytes;
        return SERVAL_STATUS_OK;
    }

    if (enc->has_emitted && repair_ord < enc->next_repair_ord) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    enc->last_emit_scans = 0u;
    enc->last_emit_folds = 0u;

    const size_t S = enc->coded_bytes;
    const uint32_t L = enc->r4.L;
    const uint32_t A = enc->r4.A;
    const uint32_t d = enc->r4.d;
    const uint64_t q_r = repair_ord / static_cast<uint64_t>(L);
    const uint32_t j_r = static_cast<uint32_t>(repair_ord % static_cast<uint64_t>(L));
    const uint32_t h_r = j_r % d;
    const auto& tbl = serval::gf16_log_exp_tables();
    const uint32_t step_L = 65535u / L;

    uint32_t a_coef[6];
    r4_row_moments(enc->ref_shake128, enc->m_mom, enc->opts.code_seed,
                   enc->opts.session_epoch, repair_ord, a_coef);

    // Mode 2B: Direct folded full-window scan over live ring [win_lo, next_seq)!
    if (enc->lazy_mode) {
        const uint32_t W = enc->r4.w;
        const uint64_t win_lo = (enc->t_count > W) ? (enc->next_seq - W) : enc->base_seq;
        std::memset(enc->banks_data, 0, static_cast<size_t>(L) * S);
        std::memset(enc->moments_data, 0, static_cast<size_t>(enc->m_mom) * S);

        for (uint64_t s = win_lo; s < enc->next_seq; ++s) {
            const uint32_t phys = static_cast<uint32_t>(s & static_cast<uint64_t>(W - 1u));
            const uint8_t* src = raw_slot(enc, phys);
            const uint16_t c16 = bank_gf16_coeff(enc, q_r, s);
            const uint32_t bin_r = static_cast<uint32_t>(s % L);
            packet_mul_add_gf16(*enc->kt, enc->banks_data + static_cast<size_t>(bin_r) * S, src, c16, S);

            const uint16_t y_s = static_cast<uint16_t>(s & static_cast<uint64_t>(W - 1u));
            uint16_t yp = 1u;
            for (uint32_t i = 0u; i < enc->m_mom; ++i) {
                packet_mul_add_gf16(*enc->kt, moment_slot(enc, i), src, yp, S);
                yp = serval::gf16_mul_log(yp, y_s);
            }
        }

        std::memset(out_wire, 0, S);
        uint8_t* fold_tmp = scratch_slot(enc, 0u);
        for (uint32_t a_i = 0u; a_i < A; ++a_i) {
            std::memcpy(fold_tmp, enc->banks_data + static_cast<size_t>(a_i) * S, S);
            for (uint32_t k = 1u; k < d; ++k) {
                const uint8_t c8 = enc->rho_pows[(h_r * k) % d];
                packet_mul_add_gf8(*enc->kt, fold_tmp,
                                   enc->banks_data + static_cast<size_t>(a_i + k * A) * S, c8, S);
            }
            const uint32_t exp_ja =
                static_cast<uint32_t>((static_cast<uint64_t>(j_r) * a_i * step_L) % 65535ULL);
            packet_mul_add_gf16(*enc->kt, out_wire, fold_tmp, tbl.exp_table[exp_ja], S);
        }
        for (uint32_t i = 0u; i < enc->m_mom; ++i) {
            packet_mul_add_gf32(*enc->kt, out_wire, moment_slot(enc, i), a_coef[i], S);
        }
        enc->has_emitted = true;
        enc->next_repair_ord = repair_ord + 1u;
        *out_written = S;
        return SERVAL_STATUS_OK;
    }

    // Mode 2A: O(1) Delayed-Pair 2-Bank Rollover + Query!
    if (!enc->has_emitted) {
        if (q_r != enc->cur_q) {
            rebuild_cur_bank_direct(enc, q_r);
        }
        enc->has_emitted = true;
        enc->next_repair_ord = repair_ord;
    }

    if (q_r == enc->nxt_q) {
        finish_and_swap_banks(enc);
    } else if (q_r != enc->cur_q) {
        rebuild_cur_bank_direct(enc, q_r);
    }

    // Advance nxt_bank schedule up through current j_r (1 step for normal sequential emit).
    while (enc->bank_step_j <= j_r && enc->bank_step_j < L) {
        advance_next_bank_step(enc, enc->bank_step_j);
        ++enc->bank_step_j;
    }

    // Flush all <= D queued FIFO deltas into cur_bank BEFORE querying!
    drain_all_fifo(enc);

    // 1. Combine all A folded bins of cur_bank for sub-index h_r = j_r % d!
    std::memset(out_wire, 0, S);
    for (uint32_t a_i = 0u; a_i < A; ++a_i) {
        const uint32_t slot = a_i * d + h_r;
        if (bank_tag(enc, enc->cur_bank, slot) != enc->cur_gen) {
            continue;
        }
        const uint32_t exp_ja =
            static_cast<uint32_t>((static_cast<uint64_t>(j_r) * a_i * step_L) % 65535ULL);
        packet_mul_add_gf16(*enc->kt, out_wire, bank_slot(enc, enc->cur_bank, slot),
                            tbl.exp_table[exp_ja], S);
    }

    // 2. Fold the min(t_count, 4) valid delay_ring entries directly into out_wire!
    if (enc->r_delay > 0u) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (enc->delay_valid_slot[i] == 0u) {
                continue;
            }
            const uint32_t bin_r = static_cast<uint32_t>(enc->delay_seq[i] % L);
            const uint32_t exp_jb =
                static_cast<uint32_t>((static_cast<uint64_t>(j_r) * bin_r * step_L) % 65535ULL);
            packet_mul_add_gf16(*enc->kt, out_wire, delay_slot(enc, i), tbl.exp_table[exp_jb], S);
        }
    }

    // 3. Apply transposed scalar transformation a'_i = sum_{j supseteq i} h_cur^(j-i) a_j
    //    to shifted moments M_shifted[0..m_mom-1] (verify_carbon_m2.py:693-709)!
    uint32_t a_prime[6]{};
    const uint16_t h_cur = enc->moment_origin;
    if (h_cur == 0u) {
        for (uint32_t i = 0u; i < enc->m_mom; ++i) {
            a_prime[i] = a_coef[i];
        }
    } else {
        uint16_t hpows[6]{};
        hpows[0] = 1u;
        for (uint32_t k = 1u; k < enc->m_mom && k < 6u; ++k) {
            hpows[k] = serval::gf16_mul_log(hpows[k - 1u], h_cur);
        }
        for (uint32_t i = 0u; i < enc->m_mom; ++i) {
            uint32_t acc = 0u;
            for (uint32_t j = i; j < enc->m_mom; ++j) {
                if ((i & j) == i) {
                    acc ^= gf32_mul_gf16(a_coef[j], hpows[j - i]);
                }
            }
            a_prime[i] = acc;
        }
    }
    for (uint32_t i = 0u; i < enc->m_mom; ++i) {
        packet_mul_add_gf32(*enc->kt, out_wire, moment_slot(enc, i), a_prime[i], S);
    }

    enc->next_repair_ord = repair_ord + 1u;
    *out_written = S;
    return SERVAL_STATUS_OK;
}

R4EncStats r4_encoder_stats(const R4Encoder* enc) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic) {
        return R4EncStats{};
    }
    R4EncStats s{};
    s.last_emit_scans = enc->last_emit_scans;
    s.last_emit_folds = enc->last_emit_folds;
    s.bank_step_j = enc->bank_step_j;
    s.next_cursor = enc->next_cursor;
    s.folded_a = enc->folded_a;
    return s;
}

}  // namespace serval::v2::stream
