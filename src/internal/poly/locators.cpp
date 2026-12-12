// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA Swap-Ratio locator synthesis (Mode 1) and O(E log^2 E)
// closed-form Cauchy burst weights (Mode 2 Stage 3) over GF(2^8), GF(2^16), GF(2^32).
// Automatically dispatches AVX2/Scalar end-around-carry FWHT mod 255 / 65535
// vs Novel-Basis Binary Subproduct Trees with zero hot-path heap allocations.

// Strict baseline-ISA guard (x86-scoped, excluding ARM64EC which defines _M_X64; the ARM64
// baseline is enforced via -march=armv8-a / /arch:armv8.0). Kept in sync with the codec TUs.
#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__SSE4A__) || defined(__3dNOW__) || defined(__3dNOW_A__) || defined(__POPCNT__) || \
    defined(__ABM__) || defined(__CRC32__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || \
    defined(__AES__) || defined(__VAES__) || defined(__SHA__) || defined(__SHA512__) || \
    defined(__SM3__) || defined(__SM4__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__) || defined(__TBM__) || defined(__LWP__) || defined(__MOVBE__) || \
    defined(__ADX__) || defined(__RDRND__) || defined(__RDSEED__) || defined(__RDPRU__) || \
    defined(__INVPCID__) || defined(__RTM__) || defined(__HLE__) || defined(__CLFLUSHOPT__) || \
    defined(__CLWB__) || defined(__CLZERO__) || defined(__CLDEMOTE__) || defined(__FSGSBASE__) || \
    defined(__XSAVE__) || defined(__XSAVEOPT__) || defined(__XSAVEC__) || defined(__XSAVES__) || \
    defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || \
    defined(__PRFCHW__) || defined(__PREFETCHWT1__) || defined(__PCONFIG__) || defined(__SGX__) || \
    defined(__RDPID__) || defined(__WBNOINVD__) || defined(__WAITPKG__) || \
    defined(__SERIALIZE__) || defined(__TSXLDTRK__) || defined(__UINTR__) || \
    defined(__HRESET__) || defined(__CMPCCXADD__) || defined(__PREFETCHI__) || \
    defined(__PTWRITE__) || defined(__ENQCMD__) || defined(__USERMSR__) || defined(__MOVRS__) || \
    defined(__KL__) || defined(__WIDEKL__) || defined(__AMX_TILE__) || defined(__AMX_AVX512__) || \
    defined(__AMX_FP8__) || defined(__AMX_MOVRS__) || defined(__AMX_TF32__) || \
    defined(__AMX_TRANSPOSE__) || defined(__EGPR__) || defined(__PUSH2POP2__) || \
    defined(__PPX__) || defined(__NDD__) || defined(__CCMP__) || defined(__NF__) || \
    defined(__ZU__) || defined(__CF__) || defined(__APX_F__) || defined(__FMA__) || defined(__FMA4__) || defined(__XOP__) || \
    defined(__F16C__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVXVNNI__) || \
    defined(__AVXIFMA__) || defined(__AVXVNNIINT8__) || defined(__AVXVNNIINT16__) || \
    defined(__AVXNECONVERT__) || defined(__RAOINT__) || defined(__GFNI__) || \
    defined(__AVX512F__) || defined(__AVX512VL__) || defined(__AVX512BW__) || \
    defined(__AVX512DQ__) || defined(__AVX512CD__) || defined(__AVX512ER__) || \
    defined(__AVX512PF__) || defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || \
    defined(__AVX512IFMA__) || defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || \
    defined(__AVX512VNNI__) || defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || \
    defined(__AVX512BF16__) || defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) || \
    defined(__AVX10_1__) || defined(__AVX10_1_512__) || defined(__AVX10_2__) || \
    defined(__AVX10_2_512__) || (defined(__AVX10_VER__) && __AVX10_VER__ > 0) || \
    defined(__SHSTK__) || defined(__EVEX256__) || defined(__EVEX512__) || \
    (!defined(__APPLE__) && (defined(__x86_64__) || defined(_M_X64)) && \
     defined(__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16))
# error "src/internal/poly/locators.cpp must be compiled at strict baseline ISA"
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)
# error "src/internal/poly/locators.cpp must be compiled at baseline x86-64 without LAHF/SAHF extension"
#endif
#endif

#include "poly/poly_trees.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#else
// POSIX primitives probed independently by availability (covers Fuchsia and other non-__unix__
// POSIX-like targets): nanosleep() is base POSIX.1-2001; sched_yield() is base POSIX.1-2008 or
// the Process Scheduling option. The final tier blocks whenever nanosleep() exists.
# if defined(__has_include)
#  if __has_include(<unistd.h>)
#   include <unistd.h>
#  endif
# elif defined(__unix__) || defined(__APPLE__)
#  include <unistd.h>
# endif
# if defined(_POSIX_VERSION)
#  include <time.h>
#  define CHEETAH_CACHE_WAIT_HAS_NANOSLEEP 1
#  if (_POSIX_VERSION >= 200809L) || (defined(_POSIX_PRIORITY_SCHEDULING) && (_POSIX_PRIORITY_SCHEDULING > 0))
#   include <sched.h>
#   define CHEETAH_CACHE_WAIT_HAS_SCHED_YIELD 1
#  endif
# endif
#endif

namespace serval::poly {

namespace {

// Nonthrowing wait primitives for single-writer lazy cache publication.
inline void cache_wait_cpu_relax() noexcept {
#if defined(_WIN32)
    YieldProcessor();
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

inline void cache_wait_os_yield() noexcept {
#if defined(_WIN32)
    (void)SwitchToThread();
#elif defined(CHEETAH_CACHE_WAIT_HAS_SCHED_YIELD)
    (void)sched_yield();
#elif defined(CHEETAH_CACHE_WAIT_HAS_NANOSLEEP)
    const struct timespec ts{0, 1000L};  // 1 us: surrender the CPU without sched_yield()
    (void)nanosleep(&ts, nullptr);
#else
    cache_wait_cpu_relax();
#endif
}

inline void cache_wait_os_sleep() noexcept {
#if defined(_WIN32)
    Sleep(1u);
#elif defined(CHEETAH_CACHE_WAIT_HAS_NANOSLEEP)
    const struct timespec ts{0, 100000L};  // 100 us; EINTR simply re-checks the state
    (void)nanosleep(&ts, nullptr);
#else
    cache_wait_cpu_relax();  // no blocking primitive detected on this target
#endif
}

constexpr size_t kSatMaxWsBytes =
    std::numeric_limits<size_t>::max() & ~(kWorkspaceAlignment - 1u);

[[nodiscard]] constexpr size_t sat_add(size_t a, size_t b) noexcept {
    return (a > kSatMaxWsBytes - b) ? kSatMaxWsBytes : (a + b);
}

[[nodiscard]] constexpr size_t sat_mul(size_t a, size_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return (a > kSatMaxWsBytes / b) ? kSatMaxWsBytes : (a * b);
}

[[nodiscard]] constexpr size_t sat_align_up_ws(size_t v) noexcept {
    if (v >= kSatMaxWsBytes) {
        return kSatMaxWsBytes;
    }
    const size_t r = align_up(v, kWorkspaceAlignment);
    return (r == 0u) ? kSatMaxWsBytes : r;
}

// Single-writer lazy initialization (nonthrowing bounded spin + OS yield, zero
// libstdc++ atomic::wait / __throw_system_error imports) with one acquire load on
// a ready hit, zero global ctors, and zero __cxa_guard for constant FWHT locator
// kernel spectra k0_hat (shift = 0) and Block-1 ks1_hat (shift = omega(2^t)).
// Every t >= 1 slice starts on a 64-byte boundary (multiple of 16 uint32_t).
[[nodiscard]] constexpr size_t fwht_cache_offset(uint32_t t) noexcept {
    return (t <= 4u) ? (static_cast<size_t>(t - 1u) * 16u)
                     : ((size_t{1u} << t) + 32u);
}

alignas(64) uint32_t g_k0_hat_gf8[544]{};        // t = 1..8 (T = 2..256)
std::atomic<uint32_t> g_k0_state_gf8[9]{};

alignas(64) uint32_t g_ks1_hat_gf8[288]{};       // t = 1..7 (T = 2..128, shift = omega8(1<<t))
std::atomic<uint32_t> g_ks1_state_gf8[8]{};

alignas(64) uint32_t g_k0_hat_gf16[131104]{};    // t = 1..16 (T = 2..65536)
std::atomic<uint32_t> g_k0_state_gf16[17]{};

alignas(64) uint32_t g_ks1_hat_gf16[65568]{};    // t = 1..15 (T = 2..32768, shift = omega16(1<<t))
std::atomic<uint32_t> g_ks1_state_gf16[16]{};

// 4,096-entry s_4-quotiented GF(2^16) FWHT kernel (Wave D `4B.2`, 16 KiB L1d-resident):
//   h_{s4}[0] = 0, h_{s4}[d] = (16 * log_g(s_4(omega16(d << 4)))) mod 65535  for d = 1..4095,
//   pre-transformed via `fwht_mod65535` (4096^{-1} == 16 mod 65535 baked in!).
alignas(64) uint32_t g_ks4_hat_gf16[4096]{};
std::atomic<uint32_t> g_ks4_state_gf16[2]{};

template <bool kNeedsGf16Tables, typename BuildFn>
[[nodiscard]] const uint32_t* get_or_build_cached_kernel(uint32_t t,
                                                         uint32_t* pool,
                                                         std::atomic<uint32_t>* states,
                                                         BuildFn&& build_fn) noexcept {
    uint32_t* const dst = pool + fwht_cache_offset(t);
    std::atomic<uint32_t>& st = states[t];
    if (st.load(std::memory_order_acquire) == 2u) {
        return dst;
    }
    uint32_t expected = 0u;
    // GF16 kernels: resolve the GF16 log/exp table dependency BEFORE claiming a cold slot, so the
    // slot owner never blocks (no POSIX cancellation point such as nanosleep) between its winning
    // CAS and the release-store of state 2. GF8 kernels use constexpr tables and skip this.
    if constexpr (kNeedsGf16Tables) {
        (void)gf16_log_exp_tables();
    }
    if (st.compare_exchange_strong(
            expected, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
        build_fn(dst);
        st.store(2u, std::memory_order_release);
    } else {
        // Nonthrowing 3-tier wait with acquire recheck: 64 CPU relax hints -> 16 OS yields ->
        // repeated short OS sleeps (prevents starvation of a lower-priority initializer under
        // RT/SCHED_FIFO pinning; avoids libstdc++ std::atomic::wait -> __throw_system_error).
        uint32_t spins = 0u;
        while (st.load(std::memory_order_acquire) != 2u) {
            if (spins < 64u) {
                cache_wait_cpu_relax();
            } else if (spins < 80u) {
                cache_wait_os_yield();
            } else {
                cache_wait_os_sleep();
                continue;  // remain in the sleep tier
            }
            ++spins;
        }
    }
    return dst;
}

template <typename T>
struct LocTraits;

template <>
struct LocTraits<uint8_t> {
    static constexpr uint32_t kMaxDomain = 256u;
    static constexpr uint32_t kMod = kMod255;
    static inline uint8_t mul(uint8_t a, uint8_t b) noexcept { return gf8_mul(a, b); }
    static inline uint8_t omega(uint32_t idx) noexcept { return omega8(static_cast<uint8_t>(idx)); }
    static inline uint8_t eval_s(uint32_t j, uint8_t x) noexcept { return eval_s_gf8(j, x); }
    static inline void batch_inv(const uint8_t* in, uint8_t* out, size_t n) noexcept {
        batch_inv_gf8(in, out, n);
    }
    static inline void fft(uint8_t* buf, uint32_t n, uint8_t shift) noexcept {
        lch_fft_scalar_gf8(buf, n, shift);
    }
    static inline void ifft(uint8_t* buf, uint32_t n, uint8_t shift) noexcept {
        lch_ifft_scalar_gf8(buf, n, shift);
    }
    static inline void fold(const uint8_t* p, size_t len, uint32_t q, uint8_t sh, uint8_t* o) noexcept {
        fold_poly_to_coset_gf8(p, len, q, sh, o);
    }
    static inline bool build_tree(const uint8_t* r, uint32_t n, SubproductTree<uint8_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_gf8(r, n, t, ws);
    }
    static inline bool build_tree_coords(const uint32_t* c, uint32_t n, SubproductTree<uint8_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_coords_gf8(c, n, t, ws);
    }
    static inline bool eval_mp(const uint8_t* p, size_t len, const SubproductTree<uint8_t>& t, uint8_t* o, Workspace& ws) noexcept {
        return eval_multipoint_with_tree_gf8(p, len, t, o, ws);
    }
    static inline bool eval_deriv(const SubproductTree<uint8_t>& t, uint8_t* o, Workspace& ws) noexcept {
        return eval_derivative_at_roots_gf8(t, o, ws);
    }
    static inline void eval_fwht_precomputed(const uint8_t* mask, size_t n, const uint32_t* k_hat, uint8_t* o, uint32_t* scr) noexcept {
        eval_locator_gf8_fwht_precomputed(mask, n, k_hat, o, scr);
    }
    static inline void build_kernel(size_t n, uint8_t sh, uint32_t* out_hat) noexcept {
        build_locator_fwht_kernel_gf8(n, sh, out_hat);
    }
    static inline const uint32_t* cached_k0_hat(uint32_t t) noexcept {
        if (t == 0u || t > 8u) {
            return nullptr;
        }
        return get_or_build_cached_kernel<false>(t, g_k0_hat_gf8, g_k0_state_gf8, [t](uint32_t* dst) noexcept {
            build_locator_fwht_kernel_gf8(size_t{1u} << t, uint8_t{0u}, dst);
        });
    }
    static inline const uint32_t* cached_ks_hat(uint32_t t, uint32_t blk) noexcept {
        if (blk != 1u || t == 0u || t > 7u) {
            return nullptr;
        }
        return get_or_build_cached_kernel<false>(t, g_ks1_hat_gf8, g_ks1_state_gf8, [t](uint32_t* dst) noexcept {
            build_locator_fwht_kernel_gf8(size_t{1u} << t, omega8(static_cast<uint8_t>(1u << t)), dst);
        });
    }
    static inline void fwht(uint32_t* d, size_t n) noexcept { fwht_mod255(d, n); }
    static inline void mul_mod_arr(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
        mul_mod255_array(dst, rhs, n);
    }
    static inline uint32_t add_mod(uint32_t a, uint32_t b) noexcept { return add_mod255(a, b); }
    static inline uint32_t canon_mod(uint32_t v) noexcept { return canon_mod255(v); }
    static inline const uint8_t* log_table() noexcept { return kGf8Tables.log_table; }
    static inline const uint8_t* exp_table() noexcept { return kGf8Tables.exp_table; }
};

template <>
struct LocTraits<uint16_t> {
    static constexpr uint32_t kMaxDomain = 65536u;
    static constexpr uint32_t kMod = kMod65535;
    static inline uint16_t mul(uint16_t a, uint16_t b) noexcept { return gf16_mul_log(a, b); }
    static inline uint16_t omega(uint32_t idx) noexcept { return omega16(static_cast<uint16_t>(idx)); }
    static inline uint16_t eval_s(uint32_t j, uint16_t x) noexcept { return eval_s_gf16(j, x); }
    static inline void batch_inv(const uint16_t* in, uint16_t* out, size_t n) noexcept {
        get_kernels().batch_inv_gf16(in, out, n);
    }
    static inline void fft(uint16_t* buf, uint32_t n, uint16_t shift) noexcept {
        lch_fft_scalar_gf16(buf, n, shift);
    }
    static inline void ifft(uint16_t* buf, uint32_t n, uint16_t shift) noexcept {
        lch_ifft_scalar_gf16(buf, n, shift);
    }
    static inline void fold(const uint16_t* p, size_t len, uint32_t q, uint16_t sh, uint16_t* o) noexcept {
        fold_poly_to_coset_gf16(p, len, q, sh, o);
    }
    static inline bool build_tree(const uint16_t* r, uint32_t n, SubproductTree<uint16_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_gf16(r, n, t, ws);
    }
    static inline bool build_tree_coords(const uint32_t* c, uint32_t n, SubproductTree<uint16_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_coords_gf16(c, n, t, ws);
    }
    static inline bool eval_mp(const uint16_t* p, size_t len, const SubproductTree<uint16_t>& t, uint16_t* o, Workspace& ws) noexcept {
        return eval_multipoint_with_tree_gf16(p, len, t, o, ws);
    }
    static inline bool eval_deriv(const SubproductTree<uint16_t>& t, uint16_t* o, Workspace& ws) noexcept {
        return eval_derivative_at_roots_gf16(t, o, ws);
    }
    static inline void eval_fwht_precomputed(const uint8_t* mask, size_t n, const uint32_t* k_hat, uint16_t* o, uint32_t* scr) noexcept {
        eval_locator_gf16_fwht_precomputed(mask, n, k_hat, o, scr);
    }
    static inline void build_kernel(size_t n, uint16_t sh, uint32_t* out_hat) noexcept {
        build_locator_fwht_kernel_gf16(n, sh, out_hat);
    }
    static inline const uint32_t* cached_k0_hat(uint32_t t) noexcept {
        if (t == 0u || t > 16u) {
            return nullptr;
        }
        return get_or_build_cached_kernel<true>(t, g_k0_hat_gf16, g_k0_state_gf16, [t](uint32_t* dst) noexcept {
            build_locator_fwht_kernel_gf16(size_t{1u} << t, uint16_t{0u}, dst);
        });
    }
    static inline const uint32_t* cached_ks_hat(uint32_t t, uint32_t blk) noexcept {
        if (blk != 1u || t == 0u || t > 15u) {
            return nullptr;
        }
        return get_or_build_cached_kernel<true>(t, g_ks1_hat_gf16, g_ks1_state_gf16, [t](uint32_t* dst) noexcept {
            build_locator_fwht_kernel_gf16(size_t{1u} << t, omega16(static_cast<uint16_t>(1u << t)), dst);
        });
    }
    static inline const uint32_t* cached_ks4_hat() noexcept {
        return get_or_build_cached_kernel<true>(1u, g_ks4_hat_gf16, g_ks4_state_gf16, [](uint32_t* dst) noexcept {
            const auto& tbl = gf16_log_exp_tables();
            // In Cantor's basis s_4 is monic of degree 16 with unit derivative s_4'(0) == 1,
            // so log_g(s_4'(0)) == log_g(1) == 0 (`dst[0] = 0u` is algebraically exact).
            // Multiplying by 16 pre-bakes 4096^-1 == 16 (mod 65535) for the inverse 4096-pt FWHT.
            dst[0] = 0u;
            for (uint32_t d = 1u; d < 4096u; ++d) {
                const uint16_t s4v = eval_s_gf16(4u, omega16(static_cast<uint16_t>(d << 4u)));
                dst[d] = canon_mod65535(static_cast<uint32_t>(tbl.log_table[s4v]) * 16u);
            }
            fwht_mod65535(dst, 4096u);
        });
    }
    static inline void fwht(uint32_t* d, size_t n) noexcept { fwht_mod65535(d, n); }
    static inline void mul_mod_arr(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept {
        mul_mod65535_array(dst, rhs, n);
    }
    static inline uint32_t add_mod(uint32_t a, uint32_t b) noexcept { return add_mod65535(a, b); }
    static inline uint32_t canon_mod(uint32_t v) noexcept { return canon_mod65535(v); }
    static inline const uint16_t* log_table() noexcept { return gf16_log_exp_tables().log_table; }
    static inline const uint16_t* exp_table() noexcept { return gf16_log_exp_tables().exp_table; }
};

template <>
struct LocTraits<uint32_t> {
    static inline uint32_t mul(uint32_t a, uint32_t b) noexcept { return gf32_mul_log(a, b); }
    static inline uint32_t omega(uint32_t idx) noexcept { return omega32(idx); }
    static inline uint32_t eval_s(uint32_t j, uint32_t x) noexcept { return eval_s_gf32(j, x); }
    static inline void batch_inv(const uint32_t* in, uint32_t* out, size_t n) noexcept {
        get_kernels().batch_inv_gf32(in, out, n);
    }
    static inline void fft(uint32_t* buf, uint32_t n, uint32_t shift) noexcept {
        lch_fft_scalar_gf32(buf, n, shift);
    }
    static inline void ifft(uint32_t* buf, uint32_t n, uint32_t shift) noexcept {
        lch_ifft_scalar_gf32(buf, n, shift);
    }
    static inline void fold(const uint32_t* p, size_t len, uint32_t q, uint32_t sh, uint32_t* o) noexcept {
        fold_poly_to_coset_gf32(p, len, q, sh, o);
    }
    static inline bool build_tree(const uint32_t* r, uint32_t n, SubproductTree<uint32_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_gf32(r, n, t, ws);
    }
    static inline bool build_tree_coords(const uint32_t* c, uint32_t n, SubproductTree<uint32_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_coords_gf32(c, n, t, ws);
    }
    static inline bool eval_mp(const uint32_t* p, size_t len, const SubproductTree<uint32_t>& t, uint32_t* o, Workspace& ws) noexcept {
        return eval_multipoint_with_tree_gf32(p, len, t, o, ws);
    }
    static inline bool eval_deriv(const SubproductTree<uint32_t>& t, uint32_t* o, Workspace& ws) noexcept {
        return eval_derivative_at_roots_gf32(t, o, ws);
    }
};

// Direct O(e0 * T) locator computation (fast for small e0 <= 32).
// Returns false if lost_sys or repair_coords contains duplicate roots.
template <typename T>
bool compute_swap_ratio_direct_t(uint32_t T_domain,
                                 const uint32_t* lost_sys,
                                 const uint32_t* repair_coords,
                                 uint32_t e0,
                                 SwapRatioLocators<T>& out,
                                 Workspace& ws) noexcept {
    for (uint32_t i = 0u; i < e0; ++i) {
        for (uint32_t j = i + 1u; j < e0; ++j) {
            if (lost_sys[i] == lost_sys[j] || repair_coords[i] == repair_coords[j]) {
                return false;
            }
        }
    }

    Workspace::Scope scope(ws);
    T* l_elems = ws.alloc<T>(e0);
    T* r_elems = ws.alloc<T>(e0);
    // Fallback stack array if e0 <= 32 so direct path never fails on tiny scratch.
    T l_stack[32]{};
    T r_stack[32]{};
    if (!l_elems || !r_elems) {
        l_elems = l_stack;
        r_elems = r_stack;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        l_elems[i] = LocTraits<T>::omega(lost_sys[i]);
        r_elems[i] = LocTraits<T>::omega(repair_coords[i]);
    }

    if constexpr (!std::is_same_v<T, uint32_t>) {
        // Branchless log-domain accumulation (e0 <= 32 -> sum <= 32 * 65534 << 2^32).
        // Because log_table[0] == 0, the single zero difference at m == lost_sys[i]
        // (and i == j in R'(r_j)) naturally contributes 0, yielding exact derivatives!
        const T* const log_tbl = LocTraits<T>::log_table();
        const T* const exp_tbl = LocTraits<T>::exp_table();
        for (uint32_t m = 0u; m < T_domain; ++m) {
            const T xm = LocTraits<T>::omega(m);
            uint32_t sum_l = 0u;
            uint32_t sum_r = 0u;
            for (uint32_t i = 0u; i < e0; ++i) {
                sum_l += static_cast<uint32_t>(log_tbl[static_cast<T>(xm ^ l_elems[i])]);
                sum_r += static_cast<uint32_t>(log_tbl[static_cast<T>(xm ^ r_elems[i])]);
            }
            out.L_sys[m] = exp_tbl[LocTraits<T>::canon_mod(sum_l)];
            out.R_sys[m] = exp_tbl[LocTraits<T>::canon_mod(sum_r)];
        }
        for (uint32_t j = 0u; j < e0; ++j) {
            const T xj = r_elems[j];
            uint32_t sum_l = 0u;
            uint32_t sum_rd = 0u;
            for (uint32_t i = 0u; i < e0; ++i) {
                sum_l += static_cast<uint32_t>(log_tbl[static_cast<T>(xj ^ l_elems[i])]);
                sum_rd += static_cast<uint32_t>(log_tbl[static_cast<T>(xj ^ r_elems[i])]);
            }
            out.L_rep[j] = exp_tbl[LocTraits<T>::canon_mod(sum_l)];
            out.R_deriv_rep[j] = exp_tbl[LocTraits<T>::canon_mod(sum_rd)];
        }
    } else {
        const auto& tbl = gf16_log_exp_tables();
        for (uint32_t m = 0u; m < T_domain; ++m) {
            const uint32_t xm = omega32(m);
            uint32_t acc_l = 1u;
            uint32_t acc_r = 1u;
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t dl = xm ^ l_elems[i];
                if (dl != 0u) {
                    acc_l = gf32_mul_log_with_tables(acc_l, dl, tbl);
                }
                const uint32_t dr = xm ^ r_elems[i];
                acc_r = gf32_mul_log_with_tables(acc_r, dr, tbl);
            }
            out.L_sys[m] = acc_l;
            out.R_sys[m] = acc_r;
        }
        for (uint32_t j = 0u; j < e0; ++j) {
            const uint32_t xj = r_elems[j];
            uint32_t acc_l = 1u;
            uint32_t acc_rd = 1u;
            for (uint32_t i = 0u; i < e0; ++i) {
                acc_l = gf32_mul_log_with_tables(acc_l, xj ^ l_elems[i], tbl);
                if (i != j) {
                    acc_rd = gf32_mul_log_with_tables(acc_rd, xj ^ r_elems[i], tbl);
                }
            }
            out.L_rep[j] = acc_l;
            out.R_deriv_rep[j] = acc_rd;
        }
    }
    return true;
}

// Helper: multiply GF(2^32) element by GF(2^16) element using cached log/exp tables.
inline uint32_t mul_gf32_by_gf16_log(uint32_t a, uint16_t b, const Gf16LogExpTables& tbl) noexcept {
    if (b == 0u || a == 0u) {
        return 0u;
    }
    if (b == 1u) {
        return a;
    }
    const uint32_t lb = tbl.log_table[b];
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    const uint16_t r0 = (a0 == 0u) ? uint16_t{0u} : tbl.exp_table[lb + tbl.log_table[a0]];
    const uint16_t r1 = (a1 == 0u) ? uint16_t{0u} : tbl.exp_table[lb + tbl.log_table[a1]];
    return gf32_pack(r0, r1);
}

// Helper for 1B (T = C * 65536, C in {2, 4}):
// Assembles one aligned T-block (0 < count < T) into:
//   - self_out[0..T-1]: P_local(omega_m) off roots, P'_local(omega_m) on roots
//   - poly_out[0..T-1]: novel-basis coefficients of P_local(y) (deg = count < T)
void assemble_block_1b_gf32(uint32_t T_domain,
                            const uint8_t* mask,
                            const uint32_t* k0_hat,
                            uint32_t* fwht_scr,
                            uint16_t* q16_buf,
                            uint32_t* eval32_64k,
                            uint32_t* self_out,
                            uint32_t* poly_out,
                            const Gf16LogExpTables& tbl) noexcept {
    constexpr uint32_t kSubN = 65536u;
    const uint32_t C = T_domain >> 16u;
    for (uint32_t m = 0u; m < T_domain; ++m) {
        self_out[m] = 1u;
    }

    for (uint32_t c = 0u; c < C; ++c) {
        const uint8_t* mask_c = mask + static_cast<size_t>(c) * kSubN;
        uint32_t cnt_c = 0u;
        for (uint32_t u = 0u; u < kSubN; ++u) {
            cnt_c += mask_c[u];
        }
        if (cnt_c == 0u) {
            continue;
        }
        if (cnt_c == kSubN) {
            // Full local V_16 coset: Q_c(y) = s_16(y) -> Q'_c = 1 on home coset,
            // Q_c(eta_c ^ eta_d ^ omega_u) = s_16(eta_c ^ eta_d) on other cosets d != c.
            for (uint32_t d = 0u; d < C; ++d) {
                if (d == c) {
                    continue;
                }
                const uint16_t s16_val = static_cast<uint16_t>(
                    eval_s_gf32(16u, omega32((c ^ d) << 16u)));
                uint32_t* dst_d = self_out + static_cast<size_t>(d) * kSubN;
                for (uint32_t u = 0u; u < kSubN; ++u) {
                    dst_d[u] = mul_gf32_by_gf16_log(dst_d[u], s16_val, tbl);
                }
            }
            continue;
        }

        // Partial local V_16 coset (0 < cnt_c < 65536): 1 GF16 FWHT + 1 GF16 IFFT + (C-1) GF32 FFTs.
        eval_locator_gf16_fwht_precomputed(mask_c, kSubN, k0_hat, q16_buf, fwht_scr);
        uint32_t* dst_c = self_out + static_cast<size_t>(c) * kSubN;
        for (uint32_t u = 0u; u < kSubN; ++u) {
            dst_c[u] = mul_gf32_by_gf16_log(dst_c[u], q16_buf[u], tbl);
        }
        // MANDATORY TRAP GUARD: zero occupied slots (which hold derivatives) before GF16 IFFT!
        for (uint32_t u = 0u; u < kSubN; ++u) {
            if (mask_c[u] != 0u) {
                q16_buf[u] = 0u;
            }
        }
        lch_ifft_scalar_gf16(q16_buf, kSubN, uint16_t{0u});

        for (uint32_t d = 0u; d < C; ++d) {
            if (d == c) {
                continue;
            }
            const uint32_t delta_cd = omega32((c ^ d) << 16u);
            lch_fft_scalar_gf32_from_gf16(q16_buf, eval32_64k, kSubN, delta_cd);
            uint32_t* dst_d = self_out + static_cast<size_t>(d) * kSubN;
            for (uint32_t u = 0u; u < kSubN; ++u) {
                dst_d[u] = gf32_mul_log_with_tables(dst_d[u], eval32_64k[u], tbl);
            }
        }
    }

    // Interpolate P_local(y) (deg = count < T) in global novel basis at shift = 0.
    for (uint32_t m = 0u; m < T_domain; ++m) {
        poly_out[m] = (mask[m] != 0u) ? 0u : self_out[m];
    }
    lch_ifft_scalar_gf32(poly_out, T_domain, 0u);
}

// ============================================================================
// Fastpath 1A-MW: unified 1-to-4-window dyadic subfield locator solver (Tier 2 & Tier 3).
//
// Repairs are partitioned into <= 4 disjoint aligned dyadic windows
//   win_s = [B_s, B_s + W_s),  W_s = 2^{w_s} <= 65536,  B_s = 0 (mod W_s)
// (membership `(r ^ B_s) < W_s`, wraparound-free up to 0xFFFFFFFF; W_s <= 65536 pins the epoch)
// plus <= 64 "direct" points (stray epochs, tiny buckets, singleton split halves, TinyDirect
// windows). omega is F_2-linear and omega(index < 2^16) = omega16, so every window repair is
// x = b_s ^ y with b_s = omega(B_s), y = omega16(r ^ B_s) in V_{w_s}, and
//   R(x) = prod_s Q_s(x ^ b_s) * prod_{direct k} (x ^ x_k),  Q_s in GF(2^16)[y] rooted in V_{w_s}.
// Hence, per window: Q_s on V_{w_s} (+ Q'_s at its roots) = 1 cached GF(2^16) FWHT, its novel
// coefficients = 1 GF(2^16) IFFT (deg Q_s = count_s < W_s), and Q_s on any other window or on
// Block 0 = 1 degree-dispatched coset FFT (pure GF(2^16) when the coset shift lies in GF(2^16),
// i.e. same epoch; GF(2^32)-from-GF(2^16) otherwise; folding only when deg >= coset size).
// Full windows (count == W_s, validated duplicate-free) use Q_s = s_{w_s} in closed form.
// Exact: every output equals the general SubproductTree path bit-for-bit.
// ============================================================================
enum class MwStatus : uint8_t { Success, DeclineFallback, InvalidDuplicate };
enum class MwKind : uint8_t { Transform, Full };

struct MwWindow {
    uint32_t B = 0u;      // aligned base coordinate (multiple of 2^w)
    uint32_t w = 0u;      // log2 of the window size (<= 16)
    uint32_t count = 0u;  // repairs inside the window
    MwKind kind = MwKind::Transform;
};

constexpr uint32_t kMwMaxWins = 4u;
constexpr uint32_t kMwMaxStrays = 32u;
constexpr uint32_t kMwMaxDirect = 64u;

[[nodiscard]] inline bool mw_in(const MwWindow& win, uint32_t r) noexcept {
    return (r ^ win.B) < (1u << win.w);
}

// One pass: tight aligned windows around the two halves of `par` split at bit h (= par.w - 1).
inline void mw_split(const uint32_t* rc, uint32_t e0, const MwWindow& par, uint32_t h,
                     MwWindow& lo, MwWindow& hi) noexcept {
    uint32_t first[2] = {0u, 0u};
    uint32_t spread[2] = {0u, 0u};
    uint32_t count[2] = {0u, 0u};
    const uint32_t W_par = 1u << par.w;
    for (uint32_t i = 0u; i < e0; ++i) {
        const uint32_t r = rc[i];
        if ((r ^ par.B) >= W_par) continue;
        const uint32_t side = (r >> h) & 1u;
        if (count[side] == 0u) {
            first[side] = r;
        } else {
            spread[side] |= r ^ first[side];
        }
        ++count[side];
    }
    MwWindow* out_w[2] = {&lo, &hi};
    for (uint32_t k = 0u; k < 2u; ++k) {
        MwWindow& win = *out_w[k];
        win = MwWindow{};
        win.count = count[k];
        win.w = (spread[k] == 0u) ? 0u : (floor_log2(spread[k]) + 1u);
        win.B = first[k] & ~((1u << win.w) - 1u);
    }
}

[[nodiscard]] inline bool mw_is_tiny(uint32_t count, uint32_t w) noexcept {
    return count <= 8u || (count <= 16u && (static_cast<uint64_t>(count) * 64u) < (uint64_t{1u} << w));
}

[[nodiscard]] inline bool mw_is_full(uint32_t count, uint32_t w) noexcept {
    return w >= 1u && count == (1u << w);
}

// Transform-window volume (sum of W over windows that need FWHT + IFFT).
[[nodiscard]] inline uint64_t mw_tr_volume(const MwWindow* wins, uint32_t n) noexcept {
    uint64_t v = 0u;
    for (uint32_t s = 0u; s < n; ++s) {
        if (!mw_is_full(wins[s].count, wins[s].w) && !mw_is_tiny(wins[s].count, wins[s].w)) {
            v += uint64_t{1u} << wins[s].w;
        }
    }
    return v;
}

// Gate 1 density threshold: e0 must cover max(transform volume, Block 0 volume) / 64 (>= 64).
[[nodiscard]] inline uint64_t mw_min_e0(uint64_t tr_volume, uint32_t T_domain) noexcept {
    const uint64_t vol = (tr_volume > T_domain) ? tr_volume : uint64_t{T_domain};
    const uint64_t g = (vol + 63u) >> 6u;
    return (g > 64u) ? g : 64u;
}

template <typename E>
struct MwOps;

template <>
struct MwOps<uint16_t> {
    static inline uint16_t omega(uint32_t c) noexcept { return omega16(static_cast<uint16_t>(c)); }
    static inline uint16_t mul(uint16_t a, uint16_t b, const Gf16LogExpTables&) noexcept {
        return gf16_mul_log(a, b);
    }
    static inline uint16_t mul16(uint16_t a, uint16_t b, const Gf16LogExpTables&) noexcept {
        return gf16_mul_log(a, b);
    }
};

template <>
struct MwOps<uint32_t> {
    static inline uint32_t omega(uint32_t c) noexcept { return omega32(c); }
    static inline uint32_t mul(uint32_t a, uint32_t b, const Gf16LogExpTables& tbl) noexcept {
        return gf32_mul_log_with_tables(a, b, tbl);
    }
    static inline uint32_t mul16(uint32_t a, uint16_t b, const Gf16LogExpTables& tbl) noexcept {
        return mul_gf32_by_gf16_log(a, b, tbl);
    }
};

// Identity short-circuit accumulate: acc *= v.
template <typename E>
inline void mw_mul_acc(E& acc, E v, const Gf16LogExpTables& tbl) noexcept {
    if (v == E{1u}) return;
    acc = (acc == E{1u}) ? v : MwOps<E>::mul(acc, v, tbl);
}

template <typename E>
inline void mw_mul_acc16(E& acc, uint16_t v, const Gf16LogExpTables& tbl) noexcept {
    if (v == 1u) return;
    acc = (acc == E{1u}) ? static_cast<E>(v) : MwOps<E>::mul16(acc, v, tbl);
}

// Values of a novel-basis polynomial on a coset (exactly one of v16 / v32 is set).
struct MwEval {
    const uint16_t* v16 = nullptr;
    const uint32_t* v32 = nullptr;
};

// Evaluate p16[0..p_len) (GF(2^16) novel-basis coefficients) on delta ^ V_n (N = 2^n <= 65536)
// into scratch allocated from `ws` (caller owns the Scope). Degree-dispatched: pure GF(2^16)
// when delta < 2^16; GF(2^32)-from-GF(2^16) FFT when p_len <= N; GF(2^32) fold + FFT otherwise.
[[nodiscard]] bool mw_eval_coset(const uint16_t* p16, size_t p_len, uint32_t delta, uint32_t n,
                                 Workspace& ws, MwEval& ev) noexcept {
    const size_t N = size_t{1u} << n;
    ev = MwEval{};
    if (delta < 65536u) {
        uint16_t* b = ws.alloc<uint16_t>(N);
        if (!b) return false;
        if (p_len <= N) {
            std::memcpy(b, p16, p_len * sizeof(uint16_t));
            std::memset(b + p_len, 0, (N - p_len) * sizeof(uint16_t));
        } else {
            fold_poly_to_coset_gf16(p16, p_len, n, static_cast<uint16_t>(delta), b);
        }
        lch_fft_scalar_gf16(b, static_cast<uint32_t>(N), static_cast<uint16_t>(delta));
        ev.v16 = b;
        return true;
    }
    uint32_t* e = ws.alloc<uint32_t>(N);
    if (!e) return false;
    if (p_len <= N) {
        uint16_t* b = ws.alloc<uint16_t>(N);
        if (!b) return false;
        std::memcpy(b, p16, p_len * sizeof(uint16_t));
        std::memset(b + p_len, 0, (N - p_len) * sizeof(uint16_t));
        lch_fft_scalar_gf32_from_gf16(b, e, static_cast<uint32_t>(N), delta);
    } else {
        uint32_t* p32 = ws.alloc<uint32_t>(p_len);
        if (!p32) return false;
        for (size_t k = 0u; k < p_len; ++k) p32[k] = static_cast<uint32_t>(p16[k]);
        fold_poly_to_coset_gf32(p32, p_len, n, delta, e);
        lch_fft_scalar_gf32(e, static_cast<uint32_t>(N), delta);
    }
    ev.v32 = e;
    return true;
}

// dst[j] *= ev[j]
template <typename E>
inline void mw_mul_eval(E& dst, const MwEval& ev, size_t j, const Gf16LogExpTables& tbl) noexcept {
    if (ev.v16 != nullptr) {
        mw_mul_acc16<E>(dst, ev.v16[j], tbl);
    } else {
        if constexpr (std::is_same_v<E, uint32_t>) {
            mw_mul_acc<E>(dst, ev.v32[j], tbl);
        }
    }
}

template <typename E>
[[nodiscard]] MwStatus try_swap_ratio_mw_t(uint32_t T_domain,
                                           const uint32_t* lost_sys,
                                           const uint32_t* rc,
                                           uint32_t e0,
                                           uint32_t num_blks,
                                           SwapRatioLocators<E>& out,
                                           Workspace& ws) noexcept {
    constexpr bool kTier32 = std::is_same_v<E, uint32_t>;
    if (e0 < 64u || T_domain < 64u) return MwStatus::DeclineFallback;
    if (T_domain > 65536u && (!kTier32 || (T_domain != 131072u && T_domain != 262144u))) {
        return MwStatus::DeclineFallback;
    }
    const uint32_t t = floor_log2(T_domain);

    // ---- Partition: the <= 4 most populated epochs become buckets; every other repair is a
    //      stray (<= 32). Order-independent selection (ties: first seen). ----
    constexpr uint32_t kMwEpochTable = 16u;
    uint32_t tab_id[kMwEpochTable]{};
    uint32_t tab_cnt[kMwEpochTable]{};
    uint32_t tab_first[kMwEpochTable]{};
    uint32_t tab_spread[kMwEpochTable]{};
    uint32_t tab_n = 0u;
    uint32_t last_b = 0u;
    for (uint32_t i = 0u; i < e0; ++i) {
        const uint32_t r = rc[i];
        const uint32_t ep = r >> 16u;
        uint32_t b = last_b;
        if (b >= tab_n || tab_id[b] != ep) {
            b = 0u;
            while (b < tab_n && tab_id[b] != ep) ++b;
        }
        if (b < tab_n) {
            ++tab_cnt[b];
            tab_spread[b] |= r ^ tab_first[b];
            last_b = b;
        } else if (tab_n < kMwEpochTable) {
            tab_id[tab_n] = ep;
            tab_cnt[tab_n] = 1u;
            tab_first[tab_n] = r;
            tab_spread[tab_n] = 0u;
            last_b = tab_n;
            ++tab_n;
        }
    }
    uint32_t ep_id[kMwMaxWins]{};
    uint32_t ep_cnt[kMwMaxWins]{};
    MwWindow ep_win[kMwMaxWins]{};
    uint32_t num_eps = 0u;
    uint32_t bucketed = 0u;
    for (uint32_t k = 0u; k < kMwMaxWins && k < tab_n; ++k) {
        uint32_t best = tab_n;
        for (uint32_t b = 0u; b < tab_n; ++b) {
            if (tab_cnt[b] != 0u && (best == tab_n || tab_cnt[b] > tab_cnt[best])) best = b;
        }
        if (best == tab_n) break;
        ep_id[num_eps] = tab_id[best];
        ep_cnt[num_eps] = tab_cnt[best];
        ep_win[num_eps].count = tab_cnt[best];
        ep_win[num_eps].w = (tab_spread[best] == 0u) ? 0u : (floor_log2(tab_spread[best]) + 1u);
        ep_win[num_eps].B = tab_first[best] & ~((1u << ep_win[num_eps].w) - 1u);
        bucketed += tab_cnt[best];
        ++num_eps;
        tab_cnt[best] = 0u;
    }
    if (e0 - bucketed > kMwMaxStrays) return MwStatus::DeclineFallback;
    uint32_t direct_idx[kMwMaxDirect]{};
    uint32_t num_direct = 0u;
    for (uint32_t i = 0u; i < e0 && bucketed != e0; ++i) {
        const uint32_t ep = rc[i] >> 16u;
        bool in_bucket = false;
        for (uint32_t b = 0u; b < num_eps && !in_bucket; ++b) in_bucket = (ep_id[b] == ep);
        if (!in_bucket) direct_idx[num_direct++] = i;
    }
    auto push_direct_members = [&](uint32_t B, uint32_t w, int32_t h, uint32_t side) noexcept -> bool {
        const uint32_t W = 1u << w;
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t r = rc[i];
            if ((r ^ B) >= W) continue;
            if (h >= 0 && ((r >> static_cast<uint32_t>(h)) & 1u) != side) continue;
            if (num_direct >= kMwMaxDirect) return false;
            direct_idx[num_direct++] = i;
        }
        return true;
    };
    MwWindow wins[kMwMaxWins]{};
    uint32_t num_wins = 0u;
    for (uint32_t b = 0u; b < num_eps; ++b) {
        if (ep_cnt[b] < 4u && num_direct + ep_cnt[b] <= kMwMaxStrays) {
            if (!push_direct_members(ep_id[b] << 16u, 16u, -1, 0u)) return MwStatus::DeclineFallback;
            continue;
        }
        wins[num_wins++] = ep_win[b];
    }

    // ---- MSB dyadic split (h = 31 - clz(min ^ max) = w - 1): tighter windows, <= 4 total ----
    for (uint32_t s = 0u; s < num_wins;) {
        const MwWindow par = wins[s];
        const uint32_t W1 = 1u << par.w;
        if (W1 < 128u || W1 <= T_domain || num_wins >= kMwMaxWins) {
            ++s;
            continue;
        }
        const int32_t h = static_cast<int32_t>(par.w) - 1;
        MwWindow lo{}, hi{};
        mw_split(rc, e0, par, static_cast<uint32_t>(h), lo, hi);
        bool accept = ((uint64_t{1u} << lo.w) + (uint64_t{1u} << hi.w)) <= (W1 >> 1u);
        if (!accept) {
            MwWindow trial[kMwMaxWins]{};
            uint32_t n_trial = 0u;
            for (uint32_t u = 0u; u < num_wins; ++u) {
                if (u != s) trial[n_trial++] = wins[u];
            }
            trial[n_trial] = lo;
            trial[n_trial + 1u] = hi;
            const uint64_t split_vol = mw_tr_volume(trial, n_trial + 2u);
            trial[n_trial] = par;
            const uint64_t par_vol = mw_tr_volume(trial, n_trial + 1u);
            accept = (e0 < mw_min_e0(par_vol, T_domain)) && (e0 >= mw_min_e0(split_vol, T_domain));
        }
        if (!accept) {
            ++s;
            continue;
        }
        // Singleton halves become direct points (when capacity allows); otherwise windows.
        uint32_t n_new = 0u;
        MwWindow kids[2] = {lo, hi};
        MwWindow keep[2]{};
        for (const MwWindow& k : kids) {
            if (k.count == 1u && num_direct < kMwMaxStrays) {
                if (!push_direct_members(k.B, k.w, -1, 0u)) return MwStatus::DeclineFallback;
            } else {
                keep[n_new++] = k;
            }
        }
        if (n_new == 0u) {
            wins[s] = wins[num_wins - 1u];
            --num_wins;
        } else {
            wins[s] = keep[0];
            if (n_new == 2u) wins[num_wins++] = keep[1];
        }
        // re-examine slot s (its new occupant may split again)
    }

    // ---- Classification: Full / TinyDirect (-> direct points) / Transform ----
    uint32_t n_dense = 0u;
    for (uint32_t s = 0u; s < num_wins; ++s) {
        const MwWindow win = wins[s];
        if (mw_is_full(win.count, win.w)) {
            wins[n_dense] = win;
            wins[n_dense].kind = MwKind::Full;
            ++n_dense;
        } else if (mw_is_tiny(win.count, win.w)) {
            if (!push_direct_members(win.B, win.w, -1, 0u)) return MwStatus::DeclineFallback;
        } else {
            wins[n_dense] = win;
            wins[n_dense].kind = MwKind::Transform;
            ++n_dense;
        }
    }
    num_wins = n_dense;

    // ---- Gate 1: >= 1 dense window, > 32 dense repairs, e0 >= max(volume) / 64 ----
    uint32_t dense_reps = 0u;
    uint64_t tr_vol = 0u;
    uint32_t max_w = 0u;
    for (uint32_t s = 0u; s < num_wins; ++s) {
        dense_reps += wins[s].count;
        if (wins[s].kind == MwKind::Transform) tr_vol += uint64_t{1u} << wins[s].w;
        if (wins[s].w > max_w) max_w = wins[s].w;
    }
    if (num_wins == 0u || dense_reps <= 32u || e0 < mw_min_e0(tr_vol, T_domain)) {
        return MwStatus::DeclineFallback;
    }
    // ---- Gate 2 (T_domain >= 131072): defer to Fastpath 1B / tree when they are cheaper ----
    if (T_domain > 65536u) {
        const uint32_t min_e0_big = (num_blks == 1u) ? (T_domain >> 5u) : (T_domain / 24u);
        if (e0 < min_e0_big) return MwStatus::DeclineFallback;
        if (num_blks <= 2u) {
            uint64_t mw_est = T_domain;
            for (uint32_t s = 0u; s < num_wins; ++s) mw_est += uint64_t{1u} << wins[s].w;
            for (uint32_t s = 0u; s < num_wins; ++s) {
                if (wins[s].kind != MwKind::Transform) continue;
                mw_est += (uint64_t{2u} << wins[s].w) + T_domain;
                for (uint32_t u = 0u; u < num_wins; ++u) {
                    if (u != s) mw_est += uint64_t{1u} << wins[u].w;
                }
            }
            const uint64_t b1_est = (1u + 2u * static_cast<uint64_t>(num_blks)) * T_domain;
            if (mw_est >= b1_est) return MwStatus::DeclineFallback;
        }
    }

    // ---- Workspace pre-check (so no work is wasted on a tight arena) ----
    const size_t M = size_t{1u} << max_w;
    const size_t Tn = (T_domain < 65536u) ? T_domain : 65536u;
    const size_t Mx = (M > Tn) ? M : Tn;
    const size_t slop = 16u * kWorkspaceAlignment;
    const size_t eval_peak = 4u * Mx + 4u * (Mx + 1u) + 2u * Mx;
    const size_t r_peak = 3u * M + ((4u * M > eval_peak) ? 4u * M : eval_peak);
    size_t l_peak = 0u;
    if (T_domain <= 65536u) {
        l_peak = 3u * static_cast<size_t>(T_domain) +
                 ((4u * static_cast<size_t>(T_domain) > eval_peak) ? 4u * static_cast<size_t>(T_domain)
                                                                   : eval_peak);
    } else {
        l_peak = 5u * static_cast<size_t>(T_domain) + 10u * 65536u + 4u * M;
    }
    const size_t need = ((r_peak > l_peak) ? r_peak : l_peak) + slop;
    if (ws.remaining() < need) return MwStatus::DeclineFallback;

    const auto& tbl = gf16_log_exp_tables();
    using Ops = MwOps<E>;

    // ---- Uniqueness: direct points pairwise; Full windows via test-and-set (anti count-spoof) ----
    for (uint32_t a = 0u; a < num_direct; ++a) {
        for (uint32_t b = a + 1u; b < num_direct; ++b) {
            if (rc[direct_idx[a]] == rc[direct_idx[b]]) return MwStatus::InvalidDuplicate;
        }
    }
    {
        Workspace::Scope full_scope(ws);
        uint8_t* fmask = nullptr;
        for (uint32_t s = 0u; s < num_wins; ++s) {
            if (wins[s].kind != MwKind::Full) continue;
            const uint32_t W = 1u << wins[s].w;
            if (!fmask) {
                fmask = ws.alloc<uint8_t>(M);
                if (!fmask) return MwStatus::DeclineFallback;
            }
            std::memset(fmask, 0, W);
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t off = rc[i] ^ wins[s].B;
                if (off >= W) continue;
                if (fmask[off] != 0u) return MwStatus::InvalidDuplicate;
                fmask[off] = 1u;
            }
        }
    }

    // ---- Phase L: L_sys, then L(x_i) on every window and at every direct point ----
    {
        Workspace::Scope l_scope(ws);
        uint8_t* l_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        if (!l_mask) return MwStatus::DeclineFallback;
        for (uint32_t i = 0u; i < e0; ++i) {
            if (l_mask[lost_sys[i]] != 0u) return MwStatus::InvalidDuplicate;
            l_mask[lost_sys[i]] = 1u;
        }
        if (e0 == T_domain) {
            // L(x) = s_t(x): L'(omega_m) = 1, L(x_i) = s_t(omega(r_i)).
            for (uint32_t m = 0u; m < T_domain; ++m) out.L_sys[m] = E{1u};
            for (uint32_t i = 0u; i < e0; ++i) out.L_rep[i] = static_cast<E>(eval_s_omega(t, rc[i]));
        } else if (T_domain <= 65536u) {
            uint16_t* lpoly = ws.alloc<uint16_t>(T_domain);
            if (!lpoly) return MwStatus::DeclineFallback;
            {
                Workspace::Scope f_scope(ws);
                uint32_t* fwht_scr = ws.alloc<uint32_t>(T_domain);
                const uint32_t* k0_hat = LocTraits<uint16_t>::cached_k0_hat(t);
                if (!fwht_scr || !k0_hat) return MwStatus::DeclineFallback;
                eval_locator_gf16_fwht_precomputed(l_mask, T_domain, k0_hat, lpoly, fwht_scr);
            }
            for (uint32_t m = 0u; m < T_domain; ++m) {
                out.L_sys[m] = static_cast<E>(lpoly[m]);
                if (l_mask[m] != 0u) lpoly[m] = 0u;
            }
            lch_ifft_scalar_gf16(lpoly, T_domain, uint16_t{0u});
            const size_t l_len = static_cast<size_t>(e0) + 1u;  // deg L = e0 < T
            for (uint32_t s = 0u; s < num_wins; ++s) {
                Workspace::Scope e_scope(ws);
                MwEval ev{};
                if (!mw_eval_coset(lpoly, l_len, Ops::omega(wins[s].B), wins[s].w, ws, ev)) {
                    return MwStatus::DeclineFallback;
                }
                for (uint32_t i = 0u; i < e0; ++i) {
                    const uint32_t off = rc[i] ^ wins[s].B;
                    if (off >= (1u << wins[s].w)) continue;
                    out.L_rep[i] = (ev.v16 != nullptr) ? static_cast<E>(ev.v16[off])
                                                       : static_cast<E>(ev.v32[off]);
                }
            }
        } else {
            if constexpr (kTier32) {
                // T in {131072, 262144}: L_sys + GF(2^32) coefficients via the 1B per-V_16 assembly.
                uint32_t* poly_T = ws.alloc<uint32_t>(T_domain);
                if (!poly_T) return MwStatus::DeclineFallback;
                {
                    Workspace::Scope a_scope(ws);
                    uint32_t* fwht_scr = ws.alloc<uint32_t>(65536u);
                    uint16_t* q16 = ws.alloc<uint16_t>(65536u);
                    uint32_t* e64 = ws.alloc<uint32_t>(65536u);
                    const uint32_t* k0_hat16 = LocTraits<uint16_t>::cached_k0_hat(16u);
                    if (!fwht_scr || !q16 || !e64 || !k0_hat16) return MwStatus::DeclineFallback;
                    assemble_block_1b_gf32(T_domain, l_mask, k0_hat16, fwht_scr, q16, e64,
                                           out.L_sys, poly_T, tbl);
                }
                const size_t l_len = static_cast<size_t>(e0) + 1u;
                for (uint32_t s = 0u; s < num_wins; ++s) {
                    Workspace::Scope e_scope(ws);
                    const uint32_t W = 1u << wins[s].w;
                    uint32_t* ev32 = ws.alloc<uint32_t>(W);
                    if (!ev32) return MwStatus::DeclineFallback;
                    const uint32_t b_s = omega32(wins[s].B);
                    fold_poly_to_coset_gf32(poly_T, l_len, wins[s].w, b_s, ev32);
                    lch_fft_scalar_gf32(ev32, W, b_s);
                    for (uint32_t i = 0u; i < e0; ++i) {
                        const uint32_t off = rc[i] ^ wins[s].B;
                        if (off < W) out.L_rep[i] = ev32[off];
                    }
                }
            } else {
                return MwStatus::DeclineFallback;
            }
        }
        if (e0 != T_domain) {
            for (uint32_t d = 0u; d < num_direct; ++d) {
                const E xk = Ops::omega(rc[direct_idx[d]]);
                E acc{1u};
                for (uint32_t i = 0u; i < e0; ++i) {
                    mw_mul_acc<E>(acc, static_cast<E>(xk ^ Ops::omega(lost_sys[i])), tbl);
                }
                out.L_rep[direct_idx[d]] = acc;
            }
        }
    }

    // ---- Phase R: windows (home derivative, cross-window, Block 0), then direct points ----
    for (uint32_t m = 0u; m < T_domain; ++m) out.R_sys[m] = E{1u};
    for (uint32_t i = 0u; i < e0; ++i) out.R_deriv_rep[i] = E{1u};

    // Block-0 evaluation of window s's factor R_s(omega_m) = Q_s(omega_m ^ b_s), m < T.
    bool r_sys_fresh = true;  // R_sys still all-ones: the first Block-0 factor is written in place
    auto block0_eval = [&](const uint16_t* q, size_t q_len, uint32_t B_s) noexcept -> bool {
        if constexpr (kTier32) {
            const uint32_t b_s = omega32(B_s);
            if (T_domain <= 65536u && r_sys_fresh && b_s >= 65536u) {
                r_sys_fresh = false;
                Workspace::Scope e_scope(ws);
                if (q_len <= T_domain) {
                    uint16_t* b = ws.alloc<uint16_t>(T_domain);
                    if (!b) return false;
                    std::memcpy(b, q, q_len * sizeof(uint16_t));
                    std::memset(b + q_len, 0, (T_domain - q_len) * sizeof(uint16_t));
                    lch_fft_scalar_gf32_from_gf16(b, out.R_sys, T_domain, b_s);
                } else {
                    uint32_t* p32 = ws.alloc<uint32_t>(q_len);
                    if (!p32) return false;
                    for (size_t k = 0u; k < q_len; ++k) p32[k] = static_cast<uint32_t>(q[k]);
                    fold_poly_to_coset_gf32(p32, q_len, t, b_s, out.R_sys);
                    lch_fft_scalar_gf32(out.R_sys, T_domain, b_s);
                }
                return true;
            }
        }
        r_sys_fresh = false;
        if (T_domain <= 65536u) {
            Workspace::Scope e_scope(ws);
            MwEval ev{};
            if (!mw_eval_coset(q, q_len, Ops::omega(B_s), t, ws, ev)) return false;
            for (uint32_t m = 0u; m < T_domain; ++m) mw_mul_eval<E>(out.R_sys[m], ev, m, tbl);
            return true;
        }
        if constexpr (kTier32) {
            for (uint32_t c = 0u; c < (T_domain >> 16u); ++c) {
                Workspace::Scope e_scope(ws);
                MwEval ev{};
                if (!mw_eval_coset(q, q_len, omega32(B_s) ^ omega32(c << 16u), 16u, ws, ev)) return false;
                E* dst = out.R_sys + (static_cast<size_t>(c) << 16u);
                for (uint32_t j = 0u; j < 65536u; ++j) mw_mul_eval<E>(dst[j], ev, j, tbl);
            }
            return true;
        } else {
            return false;
        }
    };

    {
        Workspace::Scope r_scope(ws);
        uint8_t* r_mask = ws.alloc<uint8_t>(M);
        uint16_t* q16 = ws.alloc<uint16_t>(M);
        if (!r_mask || !q16) return MwStatus::DeclineFallback;
        for (uint32_t s = 0u; s < num_wins; ++s) {
            const MwWindow win = wins[s];
            const uint32_t W = 1u << win.w;
            if (win.kind == MwKind::Full) {
                // Q_s = s_{w_s}: Q'_s = 1 at home; R_s(omega(c)) = s_{w_s}(omega(c ^ B_s)) elsewhere.
                for (uint32_t u = 0u; u < num_wins; ++u) {
                    if (u == s) continue;
                    for (uint32_t i = 0u; i < e0; ++i) {
                        if (!mw_in(wins[u], rc[i])) continue;
                        mw_mul_acc<E>(out.R_deriv_rep[i],
                                      static_cast<E>(eval_s_omega(win.w, rc[i] ^ win.B)), tbl);
                    }
                }
                for (uint32_t m = 0u; m < T_domain; ++m) {
                    mw_mul_acc<E>(out.R_sys[m], static_cast<E>(eval_s_omega(win.w, m ^ win.B)), tbl);
                }
                r_sys_fresh = false;
                continue;
            }
            // Transform: mask (duplicate test-and-set) -> FWHT -> home derivatives -> IFFT.
            std::memset(r_mask, 0, W);
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t off = rc[i] ^ win.B;
                if (off >= W) continue;
                if (r_mask[off] != 0u) return MwStatus::InvalidDuplicate;
                r_mask[off] = 1u;
            }
            {
                Workspace::Scope f_scope(ws);
                uint32_t* fwht_scr = ws.alloc<uint32_t>(W);
                const uint32_t* k0_hat = LocTraits<uint16_t>::cached_k0_hat(win.w);
                if (!fwht_scr || !k0_hat) return MwStatus::DeclineFallback;
                eval_locator_gf16_fwht_precomputed(r_mask, W, k0_hat, q16, fwht_scr);
            }
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t off = rc[i] ^ win.B;
                if (off < W) mw_mul_acc16<E>(out.R_deriv_rep[i], q16[off], tbl);
            }
            for (uint32_t j = 0u; j < W; ++j) {
                if (r_mask[j] != 0u) q16[j] = 0u;
            }
            lch_ifft_scalar_gf16(q16, W, uint16_t{0u});
            const size_t q_len = static_cast<size_t>(win.count) + 1u;  // deg Q_s = count_s < W

            for (uint32_t u = 0u; u < num_wins; ++u) {
                if (u == s) continue;
                Workspace::Scope e_scope(ws);
                MwEval ev{};
                if (!mw_eval_coset(q16, q_len, Ops::omega(win.B ^ wins[u].B), wins[u].w, ws, ev)) {
                    return MwStatus::DeclineFallback;
                }
                for (uint32_t i = 0u; i < e0; ++i) {
                    const uint32_t off = rc[i] ^ wins[u].B;
                    if (off < (1u << wins[u].w)) mw_mul_eval<E>(out.R_deriv_rep[i], ev, off, tbl);
                }
            }
            if (!block0_eval(q16, q_len, win.B)) return MwStatus::DeclineFallback;
        }
    }

    // Direct points: full R'(x_k) by products; their factors into every other output.
    for (uint32_t d = 0u; d < num_direct; ++d) {
        const uint32_t kd = direct_idx[d];
        const E xk = Ops::omega(rc[kd]);
        E acc{1u};
        for (uint32_t i = 0u; i < e0; ++i) {
            if (i == kd) continue;
            const E xi = Ops::omega(rc[i]);
            mw_mul_acc<E>(acc, static_cast<E>(xk ^ xi), tbl);
        }
        out.R_deriv_rep[kd] = acc;
    }
    if (num_direct > 0u) {
        E xd[kMwMaxDirect]{};
        for (uint32_t d = 0u; d < num_direct; ++d) xd[d] = Ops::omega(rc[direct_idx[d]]);
        for (uint32_t i = 0u; i < e0; ++i) {
            bool in_win = false;
            for (uint32_t s = 0u; s < num_wins && !in_win; ++s) in_win = mw_in(wins[s], rc[i]);
            if (!in_win) continue;
            const E xi = Ops::omega(rc[i]);
            E acc = out.R_deriv_rep[i];
            for (uint32_t d = 0u; d < num_direct; ++d) mw_mul_acc<E>(acc, static_cast<E>(xi ^ xd[d]), tbl);
            out.R_deriv_rep[i] = acc;
        }
        for (uint32_t m = 0u; m < T_domain; ++m) {
            const E xm = Ops::omega(m);
            E acc = out.R_sys[m];
            for (uint32_t d = 0u; d < num_direct; ++d) mw_mul_acc<E>(acc, static_cast<E>(xm ^ xd[d]), tbl);
            out.R_sys[m] = acc;
        }
    }
    return MwStatus::Success;
}

// Tier 1 (GF8) & Tier 2 (GF16) Swap-Ratio locator synthesis with collapsed FWHT (1C: 1-blk 8 FWHTs,
// 2-blk 13 FWHTs via log-domain linearity) + Subproduct Tree fallback for >= 3 blocks.
template <typename T>
bool compute_swap_ratio_fwht_or_tree_t(uint32_t T_domain,
                                       const uint32_t* lost_sys,
                                       const uint32_t* repair_coords,
                                       uint32_t e0,
                                       SwapRatioLocators<T>& out,
                                       Workspace& ws,
                                       SubproductTree<T>* out_r_tree) noexcept {
    out = SwapRatioLocators<T>{};
    if (out_r_tree) {
        *out_r_tree = SubproductTree<T>{};
    }
    if (!is_pow2(T_domain) || T_domain > LocTraits<T>::kMaxDomain || e0 > T_domain) {
        return false;
    }
    if (e0 > 0u && (!lost_sys || !repair_coords)) {
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (lost_sys[i] >= T_domain || repair_coords[i] < T_domain ||
            repair_coords[i] >= LocTraits<T>::kMaxDomain) {
            return false;
        }
    }

    const Workspace::Mark start_mark = ws.mark();
    out.T_domain = T_domain;
    out.e0 = e0;
    out.L_sys = ws.alloc<T>(T_domain);
    out.R_sys = ws.alloc<T>(T_domain);
    if (e0 > 0u) {
        out.L_rep = ws.alloc<T>(e0);
        out.R_deriv_rep = ws.alloc<T>(e0);
    }
    if (!out.L_sys || !out.R_sys || (e0 > 0u && (!out.L_rep || !out.R_deriv_rep))) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<T>{};
        return false;
    }

    if (e0 == 0u) {
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = T{1};
            out.R_sys[m] = T{1};
        }
        return true;
    }

    if (e0 <= 32u && (e0 <= 16u || T_domain <= 2048u)) {
        if (!compute_swap_ratio_direct_t(T_domain, lost_sys, repair_coords, e0, out, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        return true;
    }

    const uint32_t t = floor_log2(T_domain);
    const uint32_t blk_mask = T_domain - 1u;

    // Detect whether repairs fall into 1, 2, or >= 3 aligned blocks of size T_domain.
    uint32_t blk0 = repair_coords[0] >> t;
    uint32_t blk1 = 0xFFFFFFFFu;
    uint32_t num_blks = 1u;
    for (uint32_t i = 1u; i < e0; ++i) {
        const uint32_t b = repair_coords[i] >> t;
        if (b == blk0) {
            continue;
        }
        if (num_blks == 1u) {
            blk1 = b;
            num_blks = 2u;
        } else if (b != blk1) {
            num_blks = 3u;
            break;
        }
    }

    // Tier 2: >= 3 blocks (or T > 32768) -> Fastpath 1A-MW before any subproduct tree.
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (num_blks >= 3u || T_domain > 32768u) {
            const MwStatus mw =
                try_swap_ratio_mw_t<uint16_t>(T_domain, lost_sys, repair_coords, e0, num_blks, out, ws);
            if (mw == MwStatus::Success) {
                return true;
            }
            if (mw == MwStatus::InvalidDuplicate) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<T>{};
                return false;
            }
        }
    }

    // Multi-block (>= 3 blocks): if caller requested `out_r_tree`, allocate it BEFORE `scope`
    // so it persists in `ws` alongside `out`.
    SubproductTree<T> persistent_r_tree{};
    if (num_blks >= 3u && out_r_tree != nullptr) {
        if (!LocTraits<T>::build_tree_coords(repair_coords, e0, persistent_r_tree, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            *out_r_tree = SubproductTree<T>{};
            return false;
        }
    }

    Workspace::Scope scope(ws);
    uint8_t* l_mask = ws.alloc_zeroed<uint8_t>(T_domain);
    if (!l_mask) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<T>{};
        if (out_r_tree) *out_r_tree = SubproductTree<T>{};
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (l_mask[lost_sys[i]] != 0u) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            if (out_r_tree) *out_r_tree = SubproductTree<T>{};
            return false;
        }
        l_mask[lost_sys[i]] = 1u;
    }

    if (num_blks == 1u) {
        // 1-block fastpath (Theorem 1C): reuses K_0_hat & K_s0_hat -> 8 FWHTs (0 FWHTs when e0 == T!).
        const T shift0 = LocTraits<T>::omega(blk0 << t);
        uint8_t* r_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        if (!r_mask) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t u = repair_coords[i] & blk_mask;
            if (r_mask[u] != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<T>{};
                return false;
            }
            r_mask[u] = 1u;
        }

        if (e0 == T_domain) {
            // Both Block 0 and Repair blk0 are full V_t cosets: L(x) = s_t(x), R(x) = s_t(x) ^ s_t(shift0).
            const T s_val = LocTraits<T>::eval_s(t, shift0);
            for (uint32_t m = 0u; m < T_domain; ++m) {
                out.L_sys[m] = T{1};
                out.R_sys[m] = s_val;
            }
            for (uint32_t i = 0u; i < e0; ++i) {
                out.L_rep[i] = s_val;
                out.R_deriv_rep[i] = T{1};
            }
            return true;
        }

        const uint32_t* k0_hat = LocTraits<T>::cached_k0_hat(t);
        const uint32_t* ks0_hat = LocTraits<T>::cached_ks_hat(t, blk0);
        uint32_t* ks0_ws = (ks0_hat == nullptr) ? ws.alloc<uint32_t>(T_domain) : nullptr;
        uint32_t* buf_a = ws.alloc<uint32_t>(T_domain);
        uint32_t* buf_b = ws.alloc<uint32_t>(T_domain);
        if (!k0_hat || (ks0_hat == nullptr && !ks0_ws) || !buf_a || !buf_b) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        if (ks0_hat == nullptr) {
            LocTraits<T>::build_kernel(T_domain, shift0, ks0_ws);
            ks0_hat = ks0_ws;
        }
        const T* const exp_tbl = LocTraits<T>::exp_table();

        // L_sys & L_rep from shared A_hat = H(l_mask) (cached k0_hat & ks0_hat are strictly read-only)
        for (uint32_t m = 0u; m < T_domain; ++m) buf_a[m] = l_mask[m];
        LocTraits<T>::fwht(buf_a, T_domain);
        std::memcpy(buf_b, buf_a, static_cast<size_t>(T_domain) * sizeof(uint32_t));
        LocTraits<T>::mul_mod_arr(buf_b, k0_hat, T_domain);
        LocTraits<T>::fwht(buf_b, T_domain);
        for (uint32_t m = 0u; m < T_domain; ++m) out.L_sys[m] = exp_tbl[buf_b[m]];

        LocTraits<T>::mul_mod_arr(buf_a, ks0_hat, T_domain);
        LocTraits<T>::fwht(buf_a, T_domain);
        for (uint32_t i = 0u; i < e0; ++i) {
            out.L_rep[i] = exp_tbl[buf_a[repair_coords[i] & blk_mask]];
        }

        // R_deriv_rep & R_sys from shared B0_hat = H(r_mask)
        for (uint32_t m = 0u; m < T_domain; ++m) buf_a[m] = r_mask[m];
        LocTraits<T>::fwht(buf_a, T_domain);
        std::memcpy(buf_b, buf_a, static_cast<size_t>(T_domain) * sizeof(uint32_t));
        LocTraits<T>::mul_mod_arr(buf_b, k0_hat, T_domain);
        LocTraits<T>::fwht(buf_b, T_domain);
        for (uint32_t i = 0u; i < e0; ++i) {
            out.R_deriv_rep[i] = exp_tbl[buf_b[repair_coords[i] & blk_mask]];
        }

        LocTraits<T>::mul_mod_arr(buf_a, ks0_hat, T_domain);
        LocTraits<T>::fwht(buf_a, T_domain);
        for (uint32_t m = 0u; m < T_domain; ++m) out.R_sys[m] = exp_tbl[buf_a[m]];
        return true;
    }

    if (num_blks == 2u) {
        // 2-block log-domain collapsed FWHT (Theorem 1C): reuses cached read-only k0_hat
        // (and cached Block-1 ks1_hat whenever blk0 == 1, blk1 == 1, or (blk0 ^ blk1) == 1).
        const T shift0 = LocTraits<T>::omega(blk0 << t);
        const T shift1 = LocTraits<T>::omega(blk1 << t);
        const T rel_shift = static_cast<T>(shift0 ^ shift1);

        const uint32_t* k0_hat = LocTraits<T>::cached_k0_hat(t);
        const uint32_t* ks0_hat = LocTraits<T>::cached_ks_hat(t, blk0);
        const uint32_t* ks1_hat = LocTraits<T>::cached_ks_hat(t, blk1);
        const uint32_t* krel_hat = LocTraits<T>::cached_ks_hat(t, blk0 ^ blk1);

        uint8_t* r0_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint8_t* r1_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint32_t* ks0_ws = (ks0_hat == nullptr) ? ws.alloc<uint32_t>(T_domain) : nullptr;
        uint32_t* ks1_ws = (ks1_hat == nullptr) ? ws.alloc<uint32_t>(T_domain) : nullptr;
        uint32_t* b0_hat = ws.alloc<uint32_t>(T_domain);
        uint32_t* b1_hat = ws.alloc<uint32_t>(T_domain);
        uint32_t* work = ws.alloc<uint32_t>(T_domain);
        uint32_t* tmp = ws.alloc<uint32_t>(T_domain);
        if (!k0_hat || !r0_mask || !r1_mask ||
            (ks0_hat == nullptr && !ks0_ws) || (ks1_hat == nullptr && !ks1_ws) ||
            !b0_hat || !b1_hat || !work || !tmp) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t b = repair_coords[i] >> t;
            const uint32_t u = repair_coords[i] & blk_mask;
            uint8_t& slot = (b == blk0) ? r0_mask[u] : r1_mask[u];
            if (slot != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<T>{};
                return false;
            }
            slot = 1u;
        }

        const size_t n_bytes = static_cast<size_t>(T_domain) * sizeof(uint32_t);
        if (ks0_hat == nullptr) {
            LocTraits<T>::build_kernel(T_domain, shift0, ks0_ws);
            ks0_hat = ks0_ws;
        }
        if (ks1_hat == nullptr) {
            LocTraits<T>::build_kernel(T_domain, shift1, ks1_ws);
            ks1_hat = ks1_ws;
        }
        const T* const exp_tbl = LocTraits<T>::exp_table();

        // Step A: L_sys & L_rep across blk0 and blk1 (k0_hat, ks0_hat, ks1_hat are read-only).
        if (e0 == T_domain) {
            const T s0 = LocTraits<T>::eval_s(t, shift0);
            const T s1 = LocTraits<T>::eval_s(t, shift1);
            for (uint32_t m = 0u; m < T_domain; ++m) out.L_sys[m] = T{1};
            for (uint32_t i = 0u; i < e0; ++i) {
                out.L_rep[i] = ((repair_coords[i] >> t) == blk0) ? s0 : s1;
            }
        } else {
            for (uint32_t m = 0u; m < T_domain; ++m) b0_hat[m] = l_mask[m];
            LocTraits<T>::fwht(b0_hat, T_domain);  // A_hat temporarily in b0_hat

            std::memcpy(work, b0_hat, n_bytes);
            LocTraits<T>::mul_mod_arr(work, k0_hat, T_domain);
            LocTraits<T>::fwht(work, T_domain);
            for (uint32_t m = 0u; m < T_domain; ++m) out.L_sys[m] = exp_tbl[work[m]];

            std::memcpy(work, b0_hat, n_bytes);
            LocTraits<T>::mul_mod_arr(work, ks0_hat, T_domain);
            LocTraits<T>::fwht(work, T_domain);
            for (uint32_t i = 0u; i < e0; ++i) {
                if ((repair_coords[i] >> t) == blk0) {
                    out.L_rep[i] = exp_tbl[work[repair_coords[i] & blk_mask]];
                }
            }

            LocTraits<T>::mul_mod_arr(b0_hat, ks1_hat, T_domain);
            LocTraits<T>::fwht(b0_hat, T_domain);
            for (uint32_t i = 0u; i < e0; ++i) {
                if ((repair_coords[i] >> t) == blk1) {
                    out.L_rep[i] = exp_tbl[b0_hat[repair_coords[i] & blk_mask]];
                }
            }
        }

        // Step B: B0_hat = H(r0_mask), B1_hat = H(r1_mask).
        for (uint32_t m = 0u; m < T_domain; ++m) {
            b0_hat[m] = r0_mask[m];
            b1_hat[m] = r1_mask[m];
        }
        LocTraits<T>::fwht(b0_hat, T_domain);
        LocTraits<T>::fwht(b1_hat, T_domain);

        // Step C: R_sys = exp(H(B0_hat * K_s0_hat + B1_hat * K_s1_hat mod M)).
        // Uses scratch `work` & `tmp` so cached ks0_hat/ks1_hat are NEVER mutated.
        std::memcpy(work, b0_hat, n_bytes);
        LocTraits<T>::mul_mod_arr(work, ks0_hat, T_domain);
        std::memcpy(tmp, b1_hat, n_bytes);
        LocTraits<T>::mul_mod_arr(tmp, ks1_hat, T_domain);
        for (uint32_t m = 0u; m < T_domain; ++m) {
            work[m] = LocTraits<T>::add_mod(work[m], tmp[m]);
        }
        LocTraits<T>::fwht(work, T_domain);
        for (uint32_t m = 0u; m < T_domain; ++m) out.R_sys[m] = exp_tbl[work[m]];

        // Step D: Obtain K_rel_hat (cached if (blk0 ^ blk1) == 1, else reuse dead ks0_ws / ks1_ws).
        if (krel_hat == nullptr) {
            uint32_t* krel_ws = (ks0_ws != nullptr) ? ks0_ws :
                                (ks1_ws != nullptr) ? ks1_ws : ws.alloc<uint32_t>(T_domain);
            if (!krel_ws) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<T>{};
                return false;
            }
            LocTraits<T>::build_kernel(T_domain, rel_shift, krel_ws);
            krel_hat = krel_ws;
        }

        // Step E: R_deriv_rep on blk0 = exp(H(B0_hat * K_0_hat + B1_hat * K_rel_hat mod M)).
        std::memcpy(work, b0_hat, n_bytes);
        LocTraits<T>::mul_mod_arr(work, k0_hat, T_domain);
        std::memcpy(tmp, b1_hat, n_bytes);
        LocTraits<T>::mul_mod_arr(tmp, krel_hat, T_domain);
        for (uint32_t m = 0u; m < T_domain; ++m) {
            work[m] = LocTraits<T>::add_mod(work[m], tmp[m]);
        }
        LocTraits<T>::fwht(work, T_domain);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk0) {
                out.R_deriv_rep[i] = exp_tbl[work[repair_coords[i] & blk_mask]];
            }
        }

        // Step F: R_deriv_rep on blk1 = exp(H(B0_hat * K_rel_hat + B1_hat * K_0_hat mod M)).
        LocTraits<T>::mul_mod_arr(b0_hat, krel_hat, T_domain);
        LocTraits<T>::mul_mod_arr(b1_hat, k0_hat, T_domain);
        for (uint32_t m = 0u; m < T_domain; ++m) {
            b0_hat[m] = LocTraits<T>::add_mod(b0_hat[m], b1_hat[m]);
        }
        LocTraits<T>::fwht(b0_hat, T_domain);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk1) {
                out.R_deriv_rep[i] = exp_tbl[b0_hat[repair_coords[i] & blk_mask]];
            }
        }
        return true;
    }

    // Multi-block (>= 3 blocks) / scattered repairs: L_sys via cached-kernel FWHT + Binary Subproduct Tree for R(x).
    if (e0 == T_domain) {
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = T{1};
        }
    } else {
        const uint32_t* k0_hat = LocTraits<T>::cached_k0_hat(t);
        uint32_t* fwht_scr = ws.alloc<uint32_t>(T_domain);
        if (!k0_hat || !fwht_scr) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            if (out_r_tree) *out_r_tree = SubproductTree<T>{};
            return false;
        }
        LocTraits<T>::eval_fwht_precomputed(l_mask, T_domain, k0_hat, out.L_sys, fwht_scr);
    }

    SubproductTree<T> local_r_tree{};
    const SubproductTree<T>* r_tree_ptr = &persistent_r_tree;
    if (out_r_tree == nullptr) {
        if (!LocTraits<T>::build_tree_coords(repair_coords, e0, local_r_tree, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        r_tree_ptr = &local_r_tree;
    }

    // R_deriv_rep via tree derivative evaluation (0 indicates duplicate root in repair_coords).
    if (!LocTraits<T>::eval_deriv(*r_tree_ptr, out.R_deriv_rep, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<T>{};
        if (out_r_tree) *out_r_tree = SubproductTree<T>{};
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (out.R_deriv_rep[i] == T{0}) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            if (out_r_tree) *out_r_tree = SubproductTree<T>{};
            return false;
        }
    }

    // R_sys via fold onto Block 0 + 1 size-T scalar LCH-FFT (handles e0 == T_domain!)
    LocTraits<T>::fold(r_tree_ptr->root_poly(), r_tree_ptr->root_poly_len(), t, T{0}, out.R_sys);
    LocTraits<T>::fft(out.R_sys, T_domain, T{0});

    // L_rep
    if (e0 == T_domain) {
        for (uint32_t i = 0u; i < e0; ++i) {
            out.L_rep[i] = LocTraits<T>::eval_s(t, LocTraits<T>::omega(repair_coords[i]));
        }
    } else {
        // Interpolate novel-basis L(x) (deg = e0 < T) from L_sys via 1 size-T IFFT!
        T* l_poly = ws.alloc<T>(T_domain);
        if (!l_poly) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            if (out_r_tree) *out_r_tree = SubproductTree<T>{};
            return false;
        }
        for (uint32_t m = 0u; m < T_domain; ++m) {
            l_poly[m] = (l_mask[m] != 0u) ? T{0} : out.L_sys[m];
        }
        LocTraits<T>::ifft(l_poly, T_domain, T{0});
        if (!LocTraits<T>::eval_mp(l_poly, static_cast<size_t>(e0) + 1u, *r_tree_ptr, out.L_rep, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            if (out_r_tree) *out_r_tree = SubproductTree<T>{};
            return false;
        }
    }

    if (out_r_tree != nullptr) {
        *out_r_tree = persistent_r_tree;
    }
    return true;
}

// Mode 2 Stage 3 O(E log^2 E) Cauchy burst weights template.
template <typename T>
bool compute_cauchy_burst_weights_t(const T* y_erased,
                                    const T* x_repairs,
                                    uint32_t E,
                                    CauchyBurstWeights<T>& out,
                                    Workspace& ws) noexcept {
    out = CauchyBurstWeights<T>{};
    if (E == 0u) {
        return true;
    }
    if (!y_erased || !x_repairs) {
        return false;
    }
    // Two disjoint sets of size E require 2*E <= |GF(2^b)|.
    if constexpr (std::is_same_v<T, uint8_t>) {
        if (E > 128u) {
            return false;
        }
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        if (E > 32768u) {
            return false;
        }
    }

    const Workspace::Mark start_mark = ws.mark();
    out.E = E;
    out.A_at_y = ws.alloc<T>(E);
    out.A_deriv_at_x = ws.alloc<T>(E);
    out.B_at_x = ws.alloc<T>(E);
    out.B_deriv_at_y = ws.alloc<T>(E);
    out.row_scale = ws.alloc<T>(E);
    out.col_scale = ws.alloc<T>(E);
    if (!out.A_at_y || !out.A_deriv_at_x || !out.B_at_x ||
        !out.B_deriv_at_y || !out.row_scale || !out.col_scale) {
        ws.rewind(start_mark);
        out = CauchyBurstWeights<T>{};
        return false;
    }

    bool evaluated = false;
    if constexpr (!std::is_same_v<T, uint32_t>) {
        // Fast symmetric log-domain path for GF(2^8) (all valid E <= 128) and GF(2^16) (E <= 1024).
        // Exploits y[b]^x[a] == x[a]^y[b] and pairwise y[b]^y[k], x[a]^x[k] symmetry to compute
        // all 6 outputs directly in Z_{255} / Z_{65535} with ZERO SubproductTrees & ZERO batch_inv!
        // Max sum: 1024 * 65534 = 67,106,816 << 2^32 (no modular reduction inside inner loops).
        auto run_log_direct = [&]() noexcept -> bool {
            Workspace::Scope log_scope(ws);
            uint32_t* sums = ws.alloc_zeroed<uint32_t>(static_cast<size_t>(4u) * E);
            if (!sums) {
                ws.rewind(start_mark);
                out = CauchyBurstWeights<T>{};
                return false;
            }
            uint32_t* const sum_A_y = sums;
            uint32_t* const sum_B_x = sums + E;
            uint32_t* const sum_Bd_y = sums + static_cast<size_t>(2u) * E;
            uint32_t* const sum_Ad_x = sums + static_cast<size_t>(3u) * E;

            const T* const log_tbl = LocTraits<T>::log_table();
            const T* const exp_tbl = LocTraits<T>::exp_table();
            constexpr uint32_t kMod = LocTraits<T>::kMod;

            // Cross terms: d = y[b] ^ x[a] contributes identically to A(y[b]) and B(x[a]).
            for (uint32_t b = 0u; b < E; ++b) {
                const T yb = y_erased[b];
                uint32_t s_ay = 0u;
                for (uint32_t a = 0u; a < E; ++a) {
                    const T d = static_cast<T>(yb ^ x_repairs[a]);
                    if (d == 0u) {
                        ws.rewind(start_mark);
                        out = CauchyBurstWeights<T>{};
                        return false;
                    }
                    const uint32_t ld = static_cast<uint32_t>(log_tbl[d]);
                    s_ay += ld;
                    sum_B_x[a] += ld;
                }
                sum_A_y[b] = s_ay;
            }

            // Symmetric y-derivatives: d = y[b] ^ y[k] for 0 <= b < k < E.
            for (uint32_t b = 0u; b < E; ++b) {
                const T yb = y_erased[b];
                uint32_t s_bd = sum_Bd_y[b];
                for (uint32_t k = b + 1u; k < E; ++k) {
                    const T d = static_cast<T>(yb ^ y_erased[k]);
                    if (d == 0u) {
                        ws.rewind(start_mark);
                        out = CauchyBurstWeights<T>{};
                        return false;
                    }
                    const uint32_t ld = static_cast<uint32_t>(log_tbl[d]);
                    s_bd += ld;
                    sum_Bd_y[k] += ld;
                }
                sum_Bd_y[b] = s_bd;
            }

            // Symmetric x-derivatives: d = x[a] ^ x[k] for 0 <= a < k < E.
            for (uint32_t a = 0u; a < E; ++a) {
                const T xa = x_repairs[a];
                uint32_t s_ad = sum_Ad_x[a];
                for (uint32_t k = a + 1u; k < E; ++k) {
                    const T d = static_cast<T>(xa ^ x_repairs[k]);
                    if (d == 0u) {
                        ws.rewind(start_mark);
                        out = CauchyBurstWeights<T>{};
                        return false;
                    }
                    const uint32_t ld = static_cast<uint32_t>(log_tbl[d]);
                    s_ad += ld;
                    sum_Ad_x[k] += ld;
                }
                sum_Ad_x[a] = s_ad;
            }

            // Final pass: canonicalize mod M and emit all 6 outputs directly via exp_tbl.
            // la, lbd in [0, kMod - 1] -> la + kMod - lbd in [1, 2*kMod - 1] (always in bounds!).
            for (uint32_t i = 0u; i < E; ++i) {
                const uint32_t la = LocTraits<T>::canon_mod(sum_A_y[i]);
                const uint32_t lbd = LocTraits<T>::canon_mod(sum_Bd_y[i]);
                const uint32_t lb = LocTraits<T>::canon_mod(sum_B_x[i]);
                const uint32_t lad = LocTraits<T>::canon_mod(sum_Ad_x[i]);
                out.A_at_y[i] = exp_tbl[la];
                out.B_deriv_at_y[i] = exp_tbl[lbd];
                out.row_scale[i] = exp_tbl[la + kMod - lbd];
                out.B_at_x[i] = exp_tbl[lb];
                out.A_deriv_at_x[i] = exp_tbl[lad];
                out.col_scale[i] = exp_tbl[lb + kMod - lad];
            }
            return true;
        };

        constexpr uint32_t kLogDirectSafeMaxE = std::is_same_v<T, uint8_t> ? 128u : 1024u;
        const uint32_t log_direct_max_e =
            (!std::is_same_v<T, uint8_t> &&
             get_kernels().lch_fft_1d_gf16 != &::serval::detail::scalar_lch_fft_1d_gf16)
                ? 512u
                : kLogDirectSafeMaxE;
        if (E <= log_direct_max_e) {
            return run_log_direct();
        }
        // On GFNI with GF(2^16) E in (512, 1024], prefer the O(E log^2 E) tree + 1-FFT path,
        // falling back cleanly to log-direct if a tight caller arena cannot fit the trees.
        if constexpr (std::is_same_v<T, uint16_t>) {
            if (E <= kLogDirectSafeMaxE) {
                bool tree_ok = false;
                {
                    Workspace::Scope scope(ws);
                    SubproductTree<T> a_tree{};
                    SubproductTree<T> b_tree{};
                    tree_ok =
                        LocTraits<T>::build_tree(x_repairs, E, a_tree, ws) &&
                        LocTraits<T>::build_tree(y_erased, E, b_tree, ws) &&
                        LocTraits<T>::eval_mp(a_tree.root_poly(), a_tree.root_poly_len(), b_tree, out.A_at_y, ws) &&
                        LocTraits<T>::eval_deriv(a_tree, out.A_deriv_at_x, ws) &&
                        LocTraits<T>::eval_mp(b_tree.root_poly(), b_tree.root_poly_len(), a_tree, out.B_at_x, ws) &&
                        LocTraits<T>::eval_deriv(b_tree, out.B_deriv_at_y, ws);
                }
                if (!tree_ok) {
                    return run_log_direct();
                }
                evaluated = true;
            } else {
                // Wave D `4B.2`: GF(2^16) E > 1,024 signed log-domain FWHT weights!
                //   - Fastpath A (`rem_x <= 96 && rem_y <= 96 && (rem_x + rem_y) * E <= 262,144`,
                //     e.g. aligned/unaligned bursts): 4,096-entry s_4-quotiented FWHT (16 KiB
                //     L1d-resident kernel, 49,152 butterflies per convolution = 98,304 across warm
                //     X & Y convolutions) + direct O(|rem| * E) boundary log-sum fixups, zero
                //     SubproductTrees & zero batch_inv!
                //   - Fastpath B (otherwise, e.g. scattered random E > 1,024):
                //     2 sequential passes reusing ONE 256 KiB 65,536-entry FWHT buffer with `cached_k0_hat(16)`.
                Workspace::Scope fwht_scope(ws);
                uint16_t* y_mask = ws.alloc_zeroed<uint16_t>(4096u);
                uint16_t* x_mask = ws.alloc_zeroed<uint16_t>(4096u);
                if (y_mask != nullptr && x_mask != nullptr) {
                    for (uint32_t b = 0u; b < E; ++b) {
                        const uint16_t idx = omega16_index(y_erased[b]);
                        const uint32_t q = static_cast<uint32_t>(idx) >> 4u;
                        const uint16_t bit = static_cast<uint16_t>(1u << (idx & 15u));
                        if ((y_mask[q] & bit) != 0u) {
                            ws.rewind(start_mark);
                            out = CauchyBurstWeights<T>{};
                            return false;
                        }
                        y_mask[q] = static_cast<uint16_t>(y_mask[q] | bit);
                    }
                    for (uint32_t a = 0u; a < E; ++a) {
                        const uint16_t idx = omega16_index(x_repairs[a]);
                        const uint32_t q = static_cast<uint32_t>(idx) >> 4u;
                        const uint16_t bit = static_cast<uint16_t>(1u << (idx & 15u));
                        if (((x_mask[q] | y_mask[q]) & bit) != 0u) {
                            ws.rewind(start_mark);
                            out = CauchyBurstWeights<T>{};
                            return false;
                        }
                        x_mask[q] = static_cast<uint16_t>(x_mask[q] | bit);
                    }

                    constexpr uint32_t kMaxRemPts = 96u;
                    uint16_t rem_y[kMaxRemPts];
                    uint16_t rem_x[kMaxRemPts];
                    uint32_t rem_y_cnt = 0u;
                    uint32_t rem_x_cnt = 0u;
                    uint32_t full_y_cnt = 0u;
                    uint32_t full_x_cnt = 0u;
                    bool quot_ok = true;
                    for (uint32_t q = 0u; q < 4096u; ++q) {
                        const uint16_t ym = y_mask[q];
                        if (ym == 0xFFFFu) {
                            ++full_y_cnt;
                        } else if (ym != 0u && quot_ok) {
                            for (uint32_t t = 0u; t < 16u; ++t) {
                                if (((ym >> t) & 1u) != 0u) {
                                    if (rem_y_cnt >= kMaxRemPts) {
                                        quot_ok = false;
                                        break;
                                    }
                                    rem_y[rem_y_cnt++] =
                                        omega16(static_cast<uint16_t>((q << 4u) | t));
                                }
                            }
                        }
                        const uint16_t xm = x_mask[q];
                        if (xm == 0xFFFFu) {
                            ++full_x_cnt;
                        } else if (xm != 0u && quot_ok) {
                            for (uint32_t t = 0u; t < 16u; ++t) {
                                if (((xm >> t) & 1u) != 0u) {
                                    if (rem_x_cnt >= kMaxRemPts) {
                                        quot_ok = false;
                                        break;
                                    }
                                    rem_x[rem_x_cnt++] =
                                        omega16(static_cast<uint16_t>((q << 4u) | t));
                                }
                            }
                        }
                    }

                    const uint16_t* const log_tbl = LocTraits<uint16_t>::log_table();
                    const uint16_t* const exp_tbl = LocTraits<uint16_t>::exp_table();
                    if (quot_ok &&
                        static_cast<uint64_t>(rem_x_cnt + rem_y_cnt) * static_cast<uint64_t>(E) >
                            262144ull) {
                        quot_ok = false;
                    }

                    if (quot_ok) {
                        uint32_t* conv_x = ws.alloc_zeroed<uint32_t>(4096u);
                        uint32_t* conv_y = ws.alloc_zeroed<uint32_t>(4096u);
                        if (conv_x != nullptr && conv_y != nullptr) {
                            const uint32_t* const ks4_hat = LocTraits<uint16_t>::cached_ks4_hat();
                            if (full_x_cnt > 0u) {
                                for (uint32_t q = 0u; q < 4096u; ++q) {
                                    conv_x[q] = (x_mask[q] == 0xFFFFu) ? 1u : 0u;
                                }
                                fwht_mod65535(conv_x, 4096u);
                                mul_mod65535_array(conv_x, ks4_hat, 4096u);
                                fwht_mod65535(conv_x, 4096u);
                            }
                            if (full_y_cnt > 0u) {
                                for (uint32_t q = 0u; q < 4096u; ++q) {
                                    conv_y[q] = (y_mask[q] == 0xFFFFu) ? 1u : 0u;
                                }
                                fwht_mod65535(conv_y, 4096u);
                                mul_mod65535_array(conv_y, ks4_hat, 4096u);
                                fwht_mod65535(conv_y, 4096u);
                            }
                            for (uint32_t b = 0u; b < E; ++b) {
                                const uint16_t yb = y_erased[b];
                                const uint32_t qb = static_cast<uint32_t>(omega16_index(yb)) >> 4u;
                                uint32_t s_ay = conv_x[qb];
                                uint32_t s_bd = conv_y[qb];
                                for (uint32_t r = 0u; r < rem_x_cnt; ++r) {
                                    s_ay += static_cast<uint32_t>(log_tbl[static_cast<uint16_t>(yb ^ rem_x[r])]);
                                }
                                for (uint32_t r = 0u; r < rem_y_cnt; ++r) {
                                    // `log_tbl[0] == 0` automatically excludes the self-term `yb ^ yb == 0` for B'(y_b).
                                    s_bd += static_cast<uint32_t>(log_tbl[static_cast<uint16_t>(yb ^ rem_y[r])]);
                                }
                                const uint32_t la = canon_mod65535(s_ay);
                                const uint32_t lbd = canon_mod65535(s_bd);
                                out.A_at_y[b] = exp_tbl[la];
                                out.B_deriv_at_y[b] = exp_tbl[lbd];
                                out.row_scale[b] = exp_tbl[la + kMod65535 - lbd];
                            }
                            for (uint32_t a = 0u; a < E; ++a) {
                                const uint16_t xa = x_repairs[a];
                                const uint32_t qa = static_cast<uint32_t>(omega16_index(xa)) >> 4u;
                                uint32_t s_bx = conv_y[qa];
                                uint32_t s_ad = conv_x[qa];
                                for (uint32_t r = 0u; r < rem_y_cnt; ++r) {
                                    s_bx += static_cast<uint32_t>(log_tbl[static_cast<uint16_t>(xa ^ rem_y[r])]);
                                }
                                for (uint32_t r = 0u; r < rem_x_cnt; ++r) {
                                    // `log_tbl[0] == 0` automatically excludes the self-term `xa ^ xa == 0` for A'(x_a).
                                    s_ad += static_cast<uint32_t>(log_tbl[static_cast<uint16_t>(xa ^ rem_x[r])]);
                                }
                                const uint32_t lb = canon_mod65535(s_bx);
                                const uint32_t lad = canon_mod65535(s_ad);
                                out.B_at_x[a] = exp_tbl[lb];
                                out.A_deriv_at_x[a] = exp_tbl[lad];
                                out.col_scale[a] = exp_tbl[lb + kMod65535 - lad];
                            }
                            return true;
                        }
                    } else {
                        uint32_t* buf64k = ws.alloc_zeroed<uint32_t>(65536u);
                        if (buf64k != nullptr) {
                            const uint32_t* const k0_hat = LocTraits<uint16_t>::cached_k0_hat(16u);
                            for (uint32_t a = 0u; a < E; ++a) {
                                buf64k[omega16_index(x_repairs[a])] = 1u;
                            }
                            fwht_mod65535(buf64k, 65536u);
                            mul_mod65535_array(buf64k, k0_hat, 65536u);
                            fwht_mod65535(buf64k, 65536u);
                            for (uint32_t b = 0u; b < E; ++b) {
                                out.A_at_y[b] = exp_tbl[buf64k[omega16_index(y_erased[b])]];
                            }
                            for (uint32_t a = 0u; a < E; ++a) {
                                out.A_deriv_at_x[a] = exp_tbl[buf64k[omega16_index(x_repairs[a])]];
                            }

                            std::memset(buf64k, 0, 65536u * sizeof(uint32_t));
                            for (uint32_t b = 0u; b < E; ++b) {
                                buf64k[omega16_index(y_erased[b])] = 1u;
                            }
                            fwht_mod65535(buf64k, 65536u);
                            mul_mod65535_array(buf64k, k0_hat, 65536u);
                            fwht_mod65535(buf64k, 65536u);
                            for (uint32_t b = 0u; b < E; ++b) {
                                const uint32_t lbd = buf64k[omega16_index(y_erased[b])];
                                out.B_deriv_at_y[b] = exp_tbl[lbd];
                                out.row_scale[b] =
                                    exp_tbl[static_cast<uint32_t>(log_tbl[out.A_at_y[b]]) +
                                            kMod65535 - lbd];
                            }
                            for (uint32_t a = 0u; a < E; ++a) {
                                const uint32_t lb = buf64k[omega16_index(x_repairs[a])];
                                out.B_at_x[a] = exp_tbl[lb];
                                out.col_scale[a] =
                                    exp_tbl[lb + kMod65535 -
                                            static_cast<uint32_t>(log_tbl[out.A_deriv_at_x[a]])];
                            }
                            return true;
                        }
                    }
                }
            }
        }
    }

    if (!evaluated) {
    if (E <= 32u) {
        if constexpr (std::is_same_v<T, uint32_t>) {
            const auto& tbl = gf16_log_exp_tables();
            for (uint32_t b = 0u; b < E; ++b) {
                const uint32_t yb = y_erased[b];
                uint32_t ay = 1u;
                uint32_t bdy = 1u;
                for (uint32_t k = 0u; k < E; ++k) {
                    ay = gf32_mul_log_with_tables(ay, yb ^ x_repairs[k], tbl);
                    if (k != b) {
                        bdy = gf32_mul_log_with_tables(bdy, yb ^ y_erased[k], tbl);
                    }
                }
                out.A_at_y[b] = ay;
                out.B_deriv_at_y[b] = bdy;
            }
            for (uint32_t a = 0u; a < E; ++a) {
                const uint32_t xa = x_repairs[a];
                uint32_t bx = 1u;
                uint32_t adx = 1u;
                for (uint32_t k = 0u; k < E; ++k) {
                    bx = gf32_mul_log_with_tables(bx, xa ^ y_erased[k], tbl);
                    if (k != a) {
                        adx = gf32_mul_log_with_tables(adx, xa ^ x_repairs[k], tbl);
                    }
                }
                out.B_at_x[a] = bx;
                out.A_deriv_at_x[a] = adx;
            }
        } else {
            for (uint32_t b = 0u; b < E; ++b) {
                const T yb = y_erased[b];
                T ay = T{1};
                T bdy = T{1};
                for (uint32_t k = 0u; k < E; ++k) {
                    ay = LocTraits<T>::mul(ay, static_cast<T>(yb ^ x_repairs[k]));
                    if (k != b) {
                        bdy = LocTraits<T>::mul(bdy, static_cast<T>(yb ^ y_erased[k]));
                    }
                }
                out.A_at_y[b] = ay;
                out.B_deriv_at_y[b] = bdy;
            }
            for (uint32_t a = 0u; a < E; ++a) {
                const T xa = x_repairs[a];
                T bx = T{1};
                T adx = T{1};
                for (uint32_t k = 0u; k < E; ++k) {
                    bx = LocTraits<T>::mul(bx, static_cast<T>(xa ^ y_erased[k]));
                    if (k != a) {
                        adx = LocTraits<T>::mul(adx, static_cast<T>(xa ^ x_repairs[k]));
                    }
                }
                out.B_at_x[a] = bx;
                out.A_deriv_at_x[a] = adx;
            }
        }
    } else {
        Workspace::Scope scope(ws);
        SubproductTree<T> a_tree{};
        SubproductTree<T> b_tree{};
        if (!LocTraits<T>::build_tree(x_repairs, E, a_tree, ws) ||
            !LocTraits<T>::build_tree(y_erased, E, b_tree, ws)) {
            ws.rewind(start_mark);
            out = CauchyBurstWeights<T>{};
            return false;
        }
        if (!LocTraits<T>::eval_mp(a_tree.root_poly(), a_tree.root_poly_len(), b_tree, out.A_at_y, ws) ||
            !LocTraits<T>::eval_deriv(a_tree, out.A_deriv_at_x, ws) ||
            !LocTraits<T>::eval_mp(b_tree.root_poly(), b_tree.root_poly_len(), a_tree, out.B_at_x, ws) ||
            !LocTraits<T>::eval_deriv(b_tree, out.B_deriv_at_y, ws)) {
            ws.rewind(start_mark);
            out = CauchyBurstWeights<T>{};
            return false;
        }
    }
    }  // if (!evaluated)

    // Exact O(E) singularity certificate BEFORE batch inversion:
    //   - A'(x_a) != 0 <-> x_repairs pairwise distinct
    //   - B'(y_b) != 0 <-> y_erased pairwise distinct
    //   - A(y_b) != 0 && B(x_a) != 0 <-> x_repairs and y_erased disjoint
    for (uint32_t i = 0u; i < E; ++i) {
        if (out.A_at_y[i] == T{0} || out.B_at_x[i] == T{0} ||
            out.A_deriv_at_x[i] == T{0} || out.B_deriv_at_y[i] == T{0}) {
            ws.rewind(start_mark);
            out = CauchyBurstWeights<T>{};
            return false;
        }
    }

    // Batch invert B'(y_b) and A'(x_a) -> row_scale[b] = A(y_b)/B'(y_b), col_scale[a] = B(x_a)/A'(x_a).
    Workspace::Scope inv_scope(ws);
    T* inv_tmp = ws.alloc<T>(E);
    if (!inv_tmp) {
        ws.rewind(start_mark);
        out = CauchyBurstWeights<T>{};
        return false;
    }
    LocTraits<T>::batch_inv(out.B_deriv_at_y, inv_tmp, E);
    for (uint32_t b = 0u; b < E; ++b) {
        out.row_scale[b] = LocTraits<T>::mul(out.A_at_y[b], inv_tmp[b]);
    }
    LocTraits<T>::batch_inv(out.A_deriv_at_x, inv_tmp, E);
    for (uint32_t a = 0u; a < E; ++a) {
        out.col_scale[a] = LocTraits<T>::mul(out.B_at_x[a], inv_tmp[a]);
    }
    return true;
}

}  // namespace

size_t swap_ratio_locators_workspace_bytes(Tier tier, uint32_t T_domain, uint32_t e0) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u) {
        return 0u;
    }
    const size_t t_sz = (T_domain < 1u) ? 1u : static_cast<size_t>(T_domain);
    const size_t e_sz = static_cast<size_t>(e0);
    const size_t out_bytes = sat_mul(sat_add(sat_mul(2u, t_sz), sat_mul(2u, e_sz)), elem_bytes);
    // Covers 1C (6 * T uint32_t + 3 * T masks), 1A (3*T + 3*T*4 + T*2), and 1B (3*T + 2*T*4 + 1 MiB 64K bufs).
    const size_t fwht_bytes = sat_add(
        sat_add(sat_mul(sat_mul(6u, t_sz), sizeof(uint32_t)),
                sat_mul(sat_mul(2u, t_sz), elem_bytes)),
        sat_add(sat_mul(3u, t_sz), (tier == Tier::Tier32 && t_sz >= 65536u) ? (size_t{1u} << 20u) : 0u));
    const size_t trees_bytes = sat_mul(2u, subproduct_tree_workspace_bytes(tier, e0));
    const size_t peak_work = (fwht_bytes > trees_bytes) ? fwht_bytes : trees_bytes;
    return sat_align_up_ws(sat_add(sat_add(sat_add(out_bytes, peak_work), trees_bytes), 16384u));
}

bool compute_swap_ratio_locators_gf8(uint32_t T_domain,
                                     const uint32_t* lost_sys,
                                     const uint32_t* repair_coords,
                                     uint32_t e0,
                                     SwapRatioLocators<uint8_t>& out,
                                     Workspace& ws,
                                     SubproductTree<uint8_t>* out_r_tree) noexcept {
    return compute_swap_ratio_fwht_or_tree_t<uint8_t>(
        T_domain, lost_sys, repair_coords, e0, out, ws, out_r_tree);
}

bool compute_swap_ratio_locators_gf16(uint32_t T_domain,
                                      const uint32_t* lost_sys,
                                      const uint32_t* repair_coords,
                                      uint32_t e0,
                                      SwapRatioLocators<uint16_t>& out,
                                      Workspace& ws,
                                      SubproductTree<uint16_t>* out_r_tree) noexcept {
    return compute_swap_ratio_fwht_or_tree_t<uint16_t>(
        T_domain, lost_sys, repair_coords, e0, out, ws, out_r_tree);
}

bool compute_swap_ratio_locators_gf32(uint32_t T_domain,
                                      const uint32_t* lost_sys,
                                      const uint32_t* repair_coords,
                                      uint32_t e0,
                                      SwapRatioLocators<uint32_t>& out,
                                      Workspace& ws,
                                      SubproductTree<uint32_t>* out_r_tree) noexcept {
    out = SwapRatioLocators<uint32_t>{};
    if (out_r_tree) {
        *out_r_tree = SubproductTree<uint32_t>{};
    }
    if (!is_pow2(T_domain) || T_domain > kMaxDomainSize || e0 > T_domain) {
        return false;
    }
    if (e0 > 0u && (!lost_sys || !repair_coords)) {
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (lost_sys[i] >= T_domain || repair_coords[i] < T_domain) {
            return false;
        }
    }

    const Workspace::Mark start_mark = ws.mark();
    out.T_domain = T_domain;
    out.e0 = e0;
    out.L_sys = ws.alloc<uint32_t>(T_domain);
    out.R_sys = ws.alloc<uint32_t>(T_domain);
    if (e0 > 0u) {
        out.L_rep = ws.alloc<uint32_t>(e0);
        out.R_deriv_rep = ws.alloc<uint32_t>(e0);
    }
    if (!out.L_sys || !out.R_sys || (e0 > 0u && (!out.L_rep || !out.R_deriv_rep))) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        return false;
    }

    if (e0 == 0u) {
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = 1u;
            out.R_sys[m] = 1u;
        }
        return true;
    }

    if (e0 <= 32u && (e0 <= 16u || T_domain <= 2048u)) {
        if (!compute_swap_ratio_direct_t<uint32_t>(T_domain, lost_sys, repair_coords, e0, out, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
        return true;
    }

    const uint32_t t = floor_log2(T_domain);
    const uint32_t blk_mask = T_domain - 1u;

    // Detect whether repairs fall into 1 or 2 aligned blocks of size T_domain.
    uint32_t blk0 = repair_coords[0] >> t;
    uint32_t blk1 = 0xFFFFFFFFu;
    uint32_t num_blks = 1u;
    for (uint32_t i = 1u; i < e0; ++i) {
        const uint32_t b = repair_coords[i] >> t;
        if (b == blk0) {
            continue;
        }
        if (num_blks == 1u) {
            blk1 = b;
            num_blks = 2u;
        } else if (b != blk1) {
            num_blks = 3u;
            break;
        }
    }

    // ------------------------------------------------------------------------
    // Fastpath 1A: T_domain <= 65536, 1-2 aligned repair blocks, cost-gated e0.
    // Uses zero-shift GF(2^16) FWHT + GF(2^16) IFFT + subfield-collapsed GF(2^32) FFT!
    // ------------------------------------------------------------------------
    const uint32_t min_e0_1a = (T_domain >> 6u) > 64u ? (T_domain >> 6u) : 64u;
    if (T_domain <= 65536u && num_blks <= 2u && e0 >= min_e0_1a) {
        Workspace::Scope scope_1a(ws);
        uint8_t* l_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint8_t* r0_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint8_t* r1_mask = (num_blks == 2u) ? ws.alloc_zeroed<uint8_t>(T_domain) : nullptr;
        uint32_t* fwht_scr = ws.alloc<uint32_t>(T_domain);
        uint16_t* q16_buf = ws.alloc<uint16_t>(T_domain);
        uint32_t* eval32_buf = ws.alloc<uint32_t>(T_domain);
        const bool need_fwht = (e0 < T_domain) || (num_blks == 2u);
        const uint32_t* k0_hat = need_fwht ? LocTraits<uint16_t>::cached_k0_hat(t) : nullptr;
        if (!l_mask || !r0_mask || (num_blks == 2u && !r1_mask) ||
            (need_fwht && !k0_hat) || !fwht_scr || !q16_buf || !eval32_buf) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }

        for (uint32_t i = 0u; i < e0; ++i) {
            if (l_mask[lost_sys[i]] != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<uint32_t>{};
                return false;
            }
            l_mask[lost_sys[i]] = 1u;
        }
        uint32_t c0 = 0u;
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t b = repair_coords[i] >> t;
            const uint32_t u = repair_coords[i] & blk_mask;
            uint8_t& slot = (b == blk0) ? r0_mask[u] : r1_mask[u];
            if (slot != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<uint32_t>{};
                return false;
            }
            slot = 1u;
            if (b == blk0) {
                ++c0;
            }
        }

        const uint32_t shift0 = omega32(blk0 << t);
        const uint32_t shift1 = (num_blks == 2u) ? omega32(blk1 << t) : 0u;

        // L_sys & L_rep
        if (e0 == T_domain) {
            const uint32_t s0 = eval_s_gf32(t, shift0);
            const uint32_t s1 = (num_blks == 2u) ? eval_s_gf32(t, shift1) : 0u;
            for (uint32_t m = 0u; m < T_domain; ++m) out.L_sys[m] = 1u;
            for (uint32_t i = 0u; i < e0; ++i) {
                out.L_rep[i] = ((repair_coords[i] >> t) == blk0) ? s0 : s1;
            }
        } else {
            eval_locator_gf16_fwht_precomputed(l_mask, T_domain, k0_hat, q16_buf, fwht_scr);
            for (uint32_t m = 0u; m < T_domain; ++m) {
                out.L_sys[m] = static_cast<uint32_t>(q16_buf[m]);
                if (l_mask[m] != 0u) {
                    q16_buf[m] = 0u;
                }
            }
            lch_ifft_scalar_gf16(q16_buf, T_domain, uint16_t{0u});

            lch_fft_scalar_gf32_from_gf16(q16_buf, eval32_buf, T_domain, shift0);
            for (uint32_t i = 0u; i < e0; ++i) {
                if ((repair_coords[i] >> t) == blk0) {
                    out.L_rep[i] = eval32_buf[repair_coords[i] & blk_mask];
                }
            }
            if (num_blks == 2u) {
                lch_fft_scalar_gf32_from_gf16(q16_buf, eval32_buf, T_domain, shift1);
                for (uint32_t i = 0u; i < e0; ++i) {
                    if ((repair_coords[i] >> t) == blk1) {
                        out.L_rep[i] = eval32_buf[repair_coords[i] & blk_mask];
                    }
                }
            }
        }

        // R_deriv_rep & R_sys
        if (num_blks == 1u) {
            if (c0 == T_domain) {
                // Full-coset edge case: Q_0(y) = s_t(y) -> R'_0 = 1, R_0(omega_m) = s_t(shift0) in GF32!
                const uint32_t s0 = eval_s_gf32(t, shift0);
                for (uint32_t i = 0u; i < e0; ++i) out.R_deriv_rep[i] = 1u;
                for (uint32_t m = 0u; m < T_domain; ++m) out.R_sys[m] = s0;
            } else {
                eval_locator_gf16_fwht_precomputed(r0_mask, T_domain, k0_hat, q16_buf, fwht_scr);
                for (uint32_t i = 0u; i < e0; ++i) {
                    out.R_deriv_rep[i] = static_cast<uint32_t>(q16_buf[repair_coords[i] & blk_mask]);
                }
                for (uint32_t m = 0u; m < T_domain; ++m) {
                    if (r0_mask[m] != 0u) {
                        q16_buf[m] = 0u;
                    }
                }
                lch_ifft_scalar_gf16(q16_buf, T_domain, uint16_t{0u});
                lch_fft_scalar_gf32_from_gf16(q16_buf, out.R_sys, T_domain, shift0);
            }
            return true;
        }

        // 2-block 1A (both c0 < T_domain and c1 < T_domain; rel_shift is full 32-bit!).
        const auto& tbl = gf16_log_exp_tables();
        const uint32_t rel_shift = shift0 ^ shift1;

        // Block 0: Q_0 -> R'_0 on blk0, R_0 on Block 0 (out.R_sys), and R_0 on blk1 (rel_shift)
        eval_locator_gf16_fwht_precomputed(r0_mask, T_domain, k0_hat, q16_buf, fwht_scr);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk0) {
                out.R_deriv_rep[i] = static_cast<uint32_t>(q16_buf[repair_coords[i] & blk_mask]);
            }
        }
        for (uint32_t m = 0u; m < T_domain; ++m) {
            if (r0_mask[m] != 0u) q16_buf[m] = 0u;
        }
        lch_ifft_scalar_gf16(q16_buf, T_domain, uint16_t{0u});
        lch_fft_scalar_gf32_from_gf16(q16_buf, out.R_sys, T_domain, shift0);
        lch_fft_scalar_gf32_from_gf16(q16_buf, eval32_buf, T_domain, rel_shift);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk1) {
                out.R_deriv_rep[i] = eval32_buf[repair_coords[i] & blk_mask];
            }
        }

        // Block 1: Q_1 -> multiply Q'_1 into blk1 derivs, R_1 into R_sys, and R_1 into blk0 derivs
        eval_locator_gf16_fwht_precomputed(r1_mask, T_domain, k0_hat, q16_buf, fwht_scr);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk1) {
                out.R_deriv_rep[i] = mul_gf32_by_gf16_log(
                    out.R_deriv_rep[i], q16_buf[repair_coords[i] & blk_mask], tbl);
            }
        }
        for (uint32_t m = 0u; m < T_domain; ++m) {
            if (r1_mask[m] != 0u) q16_buf[m] = 0u;
        }
        lch_ifft_scalar_gf16(q16_buf, T_domain, uint16_t{0u});
        lch_fft_scalar_gf32_from_gf16(q16_buf, eval32_buf, T_domain, shift1);
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.R_sys[m] = gf32_mul_log_with_tables(out.R_sys[m], eval32_buf[m], tbl);
        }
        lch_fft_scalar_gf32_from_gf16(q16_buf, eval32_buf, T_domain, rel_shift);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk0) {
                out.R_deriv_rep[i] = gf32_mul_log_with_tables(
                    out.R_deriv_rep[i], eval32_buf[repair_coords[i] & blk_mask], tbl);
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Fastpath 1A-MW: <= 4 aligned dyadic windows (W <= 65536) + <= 64 direct points, covering
    // intra-epoch multi-block sets AND sets straddling 32768 / 65536 / epoch boundaries (e.g.
    // 0xFFFF0000) with tight windows. Gate 2 defers T >= 131072 to Fastpath 1B when cheaper.
    // ------------------------------------------------------------------------
    {
        const MwStatus mw =
            try_swap_ratio_mw_t<uint32_t>(T_domain, lost_sys, repair_coords, e0, num_blks, out, ws);
        if (mw == MwStatus::Success) {
            return true;
        }
        if (mw == MwStatus::InvalidDuplicate) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
    }

    // ------------------------------------------------------------------------
    // Fastpath 1B: T_domain in {131072, 262144} (C = 2 or 4 V_16-cosets),
    // 1-2 aligned repair blocks, cost-gated at empirical crossover vs subproduct tree:
    //   1-block: e0 >= T / 32 (4096 @ 128K, 8192 @ 256K)
    //   2-block: e0 >= T / 24 (5461 @ 128K, 10922 @ 256K)
    // Grouped block assembly: zero SubproductTrees!
    // ------------------------------------------------------------------------
    const uint32_t min_e0_1b = (num_blks == 1u) ? (T_domain >> 5u) : (T_domain / 24u);
    if ((T_domain == 131072u || T_domain == 262144u) && num_blks <= 2u && e0 >= min_e0_1b) {
        constexpr uint32_t kSubN = 65536u;
        Workspace::Scope scope_1b(ws);
        uint8_t* l_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint8_t* r0_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint8_t* r1_mask = (num_blks == 2u) ? ws.alloc_zeroed<uint8_t>(T_domain) : nullptr;
        uint32_t* fwht_scr = ws.alloc<uint32_t>(kSubN);
        uint16_t* q16_buf = ws.alloc<uint16_t>(kSubN);
        uint32_t* eval32_64k = ws.alloc<uint32_t>(kSubN);
        uint32_t* poly_T = ws.alloc<uint32_t>(T_domain);
        uint32_t* tmp_T = ws.alloc<uint32_t>(T_domain);
        const bool need_fwht_1b = (e0 < T_domain) || (num_blks == 2u);
        const uint32_t* k0_hat = need_fwht_1b ? LocTraits<uint16_t>::cached_k0_hat(16u) : nullptr;
        if (!l_mask || !r0_mask || (num_blks == 2u && !r1_mask) ||
            (need_fwht_1b && !k0_hat) || !fwht_scr || !q16_buf || !eval32_64k || !poly_T || !tmp_T) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }

        for (uint32_t i = 0u; i < e0; ++i) {
            if (l_mask[lost_sys[i]] != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<uint32_t>{};
                return false;
            }
            l_mask[lost_sys[i]] = 1u;
        }
        uint32_t c0 = 0u;
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t b = repair_coords[i] >> t;
            const uint32_t u = repair_coords[i] & blk_mask;
            uint8_t& slot = (b == blk0) ? r0_mask[u] : r1_mask[u];
            if (slot != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<uint32_t>{};
                return false;
            }
            slot = 1u;
            if (b == blk0) {
                ++c0;
            }
        }

        const auto& tbl = gf16_log_exp_tables();
        const uint32_t shift0 = omega32(blk0 << t);
        const uint32_t shift1 = (num_blks == 2u) ? omega32(blk1 << t) : 0u;

        // Block 0 (L): L_sys & L_rep
        if (e0 == T_domain) {
            const uint32_t s0 = eval_s_gf32(t, shift0);
            const uint32_t s1 = (num_blks == 2u) ? eval_s_gf32(t, shift1) : 0u;
            for (uint32_t m = 0u; m < T_domain; ++m) out.L_sys[m] = 1u;
            for (uint32_t i = 0u; i < e0; ++i) {
                out.L_rep[i] = ((repair_coords[i] >> t) == blk0) ? s0 : s1;
            }
        } else {
            assemble_block_1b_gf32(T_domain, l_mask, k0_hat, fwht_scr, q16_buf, eval32_64k,
                                   out.L_sys, poly_T, tbl);
            if (num_blks == 1u) {
                lch_fft_scalar_gf32(poly_T, T_domain, shift0);
                for (uint32_t i = 0u; i < e0; ++i) {
                    out.L_rep[i] = poly_T[repair_coords[i] & blk_mask];
                }
            } else {
                std::memcpy(tmp_T, poly_T, static_cast<size_t>(T_domain) * sizeof(uint32_t));
                lch_fft_scalar_gf32(tmp_T, T_domain, shift0);
                for (uint32_t i = 0u; i < e0; ++i) {
                    if ((repair_coords[i] >> t) == blk0) {
                        out.L_rep[i] = tmp_T[repair_coords[i] & blk_mask];
                    }
                }
                lch_fft_scalar_gf32(poly_T, T_domain, shift1);
                for (uint32_t i = 0u; i < e0; ++i) {
                    if ((repair_coords[i] >> t) == blk1) {
                        out.L_rep[i] = poly_T[repair_coords[i] & blk_mask];
                    }
                }
            }
        }

        // Repair block(s): R_deriv_rep & R_sys
        if (num_blks == 1u) {
            if (c0 == T_domain) {
                const uint32_t s0 = eval_s_gf32(t, shift0);
                for (uint32_t i = 0u; i < e0; ++i) out.R_deriv_rep[i] = 1u;
                for (uint32_t m = 0u; m < T_domain; ++m) out.R_sys[m] = s0;
            } else {
                assemble_block_1b_gf32(T_domain, r0_mask, k0_hat, fwht_scr, q16_buf, eval32_64k,
                                       tmp_T, poly_T, tbl);
                for (uint32_t i = 0u; i < e0; ++i) {
                    out.R_deriv_rep[i] = tmp_T[repair_coords[i] & blk_mask];
                }
                std::memcpy(out.R_sys, poly_T, static_cast<size_t>(T_domain) * sizeof(uint32_t));
                lch_fft_scalar_gf32(out.R_sys, T_domain, shift0);
            }
            return true;
        }

        // Grouped 2-block 1B (both c0 < T_domain and c1 < T_domain).
        const uint32_t rel_shift = shift0 ^ shift1;
        assemble_block_1b_gf32(T_domain, r0_mask, k0_hat, fwht_scr, q16_buf, eval32_64k,
                               tmp_T, poly_T, tbl);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk0) {
                out.R_deriv_rep[i] = tmp_T[repair_coords[i] & blk_mask];
            }
        }
        std::memcpy(out.R_sys, poly_T, static_cast<size_t>(T_domain) * sizeof(uint32_t));
        lch_fft_scalar_gf32(out.R_sys, T_domain, shift0);
        lch_fft_scalar_gf32(poly_T, T_domain, rel_shift);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk1) {
                out.R_deriv_rep[i] = poly_T[repair_coords[i] & blk_mask];
            }
        }

        assemble_block_1b_gf32(T_domain, r1_mask, k0_hat, fwht_scr, q16_buf, eval32_64k,
                               tmp_T, poly_T, tbl);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk1) {
                out.R_deriv_rep[i] = gf32_mul_log_with_tables(
                    out.R_deriv_rep[i], tmp_T[repair_coords[i] & blk_mask], tbl);
            }
        }
        std::memcpy(tmp_T, poly_T, static_cast<size_t>(T_domain) * sizeof(uint32_t));
        lch_fft_scalar_gf32(tmp_T, T_domain, shift1);
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.R_sys[m] = gf32_mul_log_with_tables(out.R_sys[m], tmp_T[m], tbl);
        }
        lch_fft_scalar_gf32(poly_T, T_domain, rel_shift);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk0) {
                out.R_deriv_rep[i] = gf32_mul_log_with_tables(
                    out.R_deriv_rep[i], poly_T[repair_coords[i] & blk_mask], tbl);
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // General Multi-Block / Scattered / Small-e0 Tier-3 SubproductTree Path
    // ------------------------------------------------------------------------
    SubproductTree<uint32_t> persistent_r_tree{};
    if (out_r_tree != nullptr) {
        if (!build_subproduct_tree_coords_gf32(repair_coords, e0, persistent_r_tree, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            *out_r_tree = SubproductTree<uint32_t>{};
            return false;
        }
    }

    Workspace::Scope scope(ws);

    // Step 1: Build (or reuse persistent) GF(2^32) subproduct tree for R_set -> R_deriv_rep and R_sys.
    SubproductTree<uint32_t> local_r_tree{};
    const SubproductTree<uint32_t>* r_tree_ptr = &persistent_r_tree;
    if (out_r_tree == nullptr) {
        if (!build_subproduct_tree_coords_gf32(repair_coords, e0, local_r_tree, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
        r_tree_ptr = &local_r_tree;
    }
    if (!eval_derivative_at_roots_gf32(*r_tree_ptr, out.R_deriv_rep, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (out.R_deriv_rep[i] == 0u) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
            return false;
        }
    }
    fold_poly_to_coset_gf32(r_tree_ptr->root_poly(), r_tree_ptr->root_poly_len(), t, 0u, out.R_sys);
    lch_fft_scalar_gf32(out.R_sys, T_domain, 0u);

    // Step 2: Compute L_sys and L_rep.
    if (e0 == T_domain) {
        // Verify lost_sys is a permutation of [0, T_domain) with zero duplicates.
        Workspace::Scope dup_scope(ws);
        const size_t bitset_bytes = (static_cast<size_t>(T_domain) + 7u) >> 3u;
        uint8_t* seen_bits = ws.alloc_zeroed<uint8_t>(bitset_bytes);
        if (!seen_bits) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
            return false;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t idx = lost_sys[i];
            const uint8_t mask = static_cast<uint8_t>(1u << (idx & 7u));
            uint8_t& byte = seen_bits[idx >> 3u];
            if ((byte & mask) != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<uint32_t>{};
                if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
                return false;
            }
            byte = static_cast<uint8_t>(byte | mask);
        }
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = 1u;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            out.L_rep[i] = eval_s_omega(t, repair_coords[i]);
        }
        if (out_r_tree != nullptr) {
            *out_r_tree = persistent_r_tree;
        }
        return true;
    }

    // Fastpath: if T_domain <= 65536, all L_0 roots live inside subfield GF(2^16)!
    // Use 1 AVX2 FWHT mod 65535 for L_sys + 1 GF(2^16) IFFT for novel-basis L(x),
    // then promote coefficients to GF(2^32) to evaluate L(omega_r) on R_tree!
    if (T_domain <= 65536u) {
        const uint32_t* k0_hat = LocTraits<uint16_t>::cached_k0_hat(t);
        uint8_t* l_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint16_t* l16_sys = ws.alloc<uint16_t>(T_domain);
        uint32_t* fwht_scr = ws.alloc<uint32_t>(T_domain);
        uint32_t* l32_poly = ws.alloc<uint32_t>(static_cast<size_t>(e0) + 1u);
        if (!k0_hat || !l_mask || !l16_sys || !fwht_scr || !l32_poly) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
            return false;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            if (l_mask[lost_sys[i]] != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<uint32_t>{};
                if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
                return false;
            }
            l_mask[lost_sys[i]] = 1u;
        }
        eval_locator_gf16_fwht_precomputed(l_mask, T_domain, k0_hat, l16_sys, fwht_scr);
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = static_cast<uint32_t>(l16_sys[m]);
            if (l_mask[m] != 0u) {
                l16_sys[m] = 0u;
            }
        }
        lch_ifft_scalar_gf16(l16_sys, T_domain, uint16_t{0u});
        for (uint32_t k = 0u; k <= e0; ++k) {
            l32_poly[k] = static_cast<uint32_t>(l16_sys[k]);
        }
        if (!eval_multipoint_with_tree_gf32(l32_poly, static_cast<size_t>(e0) + 1u, *r_tree_ptr, out.L_rep, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
            return false;
        }
        if (out_r_tree != nullptr) {
            *out_r_tree = persistent_r_tree;
        }
        return true;
    }

    // Large Tier-3 domain (T_domain > 65536): full GF(2^32) subproduct tree for L_0.
    SubproductTree<uint32_t> l_tree{};
    uint32_t* dl_vals = ws.alloc<uint32_t>(e0);
    if (!dl_vals || !build_subproduct_tree_coords_gf32(lost_sys, e0, l_tree, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
        return false;
    }
    fold_poly_to_coset_gf32(l_tree.root_poly(), l_tree.root_poly_len(), t, 0u, out.L_sys);
    lch_fft_scalar_gf32(out.L_sys, T_domain, 0u);
    if (!eval_derivative_at_roots_gf32(l_tree, dl_vals, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (dl_vals[i] == 0u) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
            return false;
        }
        out.L_sys[lost_sys[i]] = dl_vals[i];
    }
    if (!eval_multipoint_with_tree_gf32(l_tree.root_poly(), l_tree.root_poly_len(), *r_tree_ptr, out.L_rep, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        if (out_r_tree) *out_r_tree = SubproductTree<uint32_t>{};
        return false;
    }
    if (out_r_tree != nullptr) {
        *out_r_tree = persistent_r_tree;
    }
    return true;
}

size_t cauchy_burst_weights_workspace_bytes(Tier tier, uint32_t E) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u) {
        return 0u;
    }
    const size_t out_bytes = sat_mul(sat_mul(7u, static_cast<size_t>(E)), elem_bytes);
    const size_t trees_bytes = sat_mul(2u, subproduct_tree_workspace_bytes(tier, E));
    return sat_align_up_ws(sat_add(sat_add(out_bytes, trees_bytes), 8192u));
}

bool compute_cauchy_burst_weights_gf8(const uint8_t* y_erased,
                                      const uint8_t* x_repairs,
                                      uint32_t E,
                                      CauchyBurstWeights<uint8_t>& out,
                                      Workspace& ws) noexcept {
    return compute_cauchy_burst_weights_t<uint8_t>(y_erased, x_repairs, E, out, ws);
}

bool compute_cauchy_burst_weights_gf16(const uint16_t* y_erased,
                                       const uint16_t* x_repairs,
                                       uint32_t E,
                                       CauchyBurstWeights<uint16_t>& out,
                                       Workspace& ws) noexcept {
    return compute_cauchy_burst_weights_t<uint16_t>(y_erased, x_repairs, E, out, ws);
}

bool compute_cauchy_burst_weights_gf32(const uint32_t* y_erased,
                                       const uint32_t* x_repairs,
                                       uint32_t E,
                                       CauchyBurstWeights<uint32_t>& out,
                                       Workspace& ws) noexcept {
    return compute_cauchy_burst_weights_t<uint32_t>(y_erased, x_repairs, E, out, ws);
}

}  // namespace serval::poly
