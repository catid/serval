// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive functional, adversarial & whitebox test suite for the Serval
// C99/C11 FFI (include/serval/serval_c.h). Includes ONLY the C header +
// standard library (+ OS guard-page primitives for zero-OOB verification).

#include "serval/serval_c.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <set>
#include <thread>
#include <vector>

#if defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
# define SERVAL_HAS_GUARD_PAGES 1
#elif defined(__unix__) || defined(__APPLE__)
# include <sys/mman.h>
# include <unistd.h>
# define SERVAL_HAS_GUARD_PAGES 1
#endif

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
extern "C" {
typedef void (*serval_c_test_dispatch_observer_fn)(
    void* ctx,
    uint64_t dispatch_id,
    uint32_t worker_id,
    size_t begin,
    size_t end,
    size_t total_begin,
    size_t total_end,
    uint64_t os_tid,
    int is_exit);
void serval_c_test_set_pool_fail_injection(int mode, uint32_t fail_after_workers);
void serval_c_test_pool_worker_lifecycle_counts(
    uint64_t* out_started,
    uint64_t* out_exited,
    uint64_t* out_joined);
void serval_c_test_set_dispatch_observer(serval_c_test_dispatch_observer_fn fn, void* ctx);
size_t serval_c_test_fountain_encoder_scratch_capacity(const serval_fountain_encoder_t* enc);
size_t serval_c_test_fountain_encoder_ws_capacity(const serval_fountain_encoder_t* enc);
size_t serval_c_test_fountain_encoder_last_scratch_hwm(const serval_fountain_encoder_t* enc);
uint32_t serval_c_test_fountain_encoder_pool_workers(const serval_fountain_encoder_t* enc);
uint32_t serval_c_test_fountain_decoder_pool_workers(const serval_fountain_decoder_t* dec);
uint32_t serval_c_test_stream_encoder_pool_workers(const serval_stream_encoder_t* enc);
uint32_t serval_c_test_stream_decoder_pool_workers(const serval_stream_decoder_t* dec);
int serval_c_test_fountain_encoder_ptrs_cleared(const serval_fountain_encoder_t* enc);
int serval_c_test_fountain_decoder_ptrs_cleared(const serval_fountain_decoder_t* dec);
int serval_c_test_stream_encoder_ptrs_cleared(const serval_stream_encoder_t* enc);
int serval_c_test_stream_decoder_ptrs_cleared(const serval_stream_decoder_t* dec);
void serval_c_test_stream_decoder_callback_state(const serval_stream_decoder_t* dec,
                                                 serval_stream_recover_fn* out_cb,
                                                 void** out_ctx);
}
#endif

namespace {

int g_failures = 0;
uint64_t g_assertions = 0u;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_assertions;                                                                 \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);      \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

#define REQUIRE(expr)                                                                   \
    do {                                                                                \
        ++g_assertions;                                                                 \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FATAL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);     \
            ++g_failures;                                                               \
            return;                                                                     \
        }                                                                               \
    } while (0)

#define CHECK_STR_EQ(expr, expected)                                                    \
    do {                                                                                \
        const char* _serval_str_val = (expr);                                           \
        REQUIRE(_serval_str_val != nullptr);                                            \
        CHECK(std::strcmp(_serval_str_val, (expected)) == 0);                           \
    } while (0)

template <typename T, serval_status_t(SERVAL_CALL* DestroyFn)(T*)>
class ScopedHandle {
public:
    ScopedHandle() noexcept = default;
    ~ScopedHandle() noexcept { reset(); }

    ScopedHandle(const ScopedHandle&) = delete;
    ScopedHandle& operator=(const ScopedHandle&) = delete;

    T** out() noexcept {
        reset();
        return &ptr_;
    }
    T* get() const noexcept { return ptr_; }
    T* release() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        return p;
    }
    serval_status_t destroy_now() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        return DestroyFn(p);
    }
    void reset() noexcept {
        if (ptr_ != nullptr) {
            (void)DestroyFn(ptr_);
            ptr_ = nullptr;
        }
    }

private:
    T* ptr_ = nullptr;
};

using ScopedFountainEncoder =
    ScopedHandle<serval_fountain_encoder_t, &serval_fountain_encoder_destroy>;
using ScopedFountainDecoder =
    ScopedHandle<serval_fountain_decoder_t, &serval_fountain_decoder_destroy>;
using ScopedStreamEncoder =
    ScopedHandle<serval_stream_encoder_t, &serval_stream_encoder_destroy>;
using ScopedStreamDecoder =
    ScopedHandle<serval_stream_decoder_t, &serval_stream_decoder_destroy>;

// Sentinel-aware scoped output slot for invalid-create tests: initializes to a
// non-null sentinel to assert null-on-error AND destroys any unexpectedly
// returned live handle so a buggy create never leaks!
template <typename T, serval_status_t(SERVAL_CALL* DestroyFn)(T*)>
class ScopedSentinelOut {
public:
    ScopedSentinelOut() noexcept = default;
    ~ScopedSentinelOut() noexcept { cleanup(); }

    ScopedSentinelOut(const ScopedSentinelOut&) = delete;
    ScopedSentinelOut& operator=(const ScopedSentinelOut&) = delete;

    T** arm() noexcept {
        cleanup();
        ptr_ = sentinel();
        return &ptr_;
    }
    bool is_null() const noexcept { return ptr_ == nullptr; }

private:
    static T* sentinel() noexcept {
        return reinterpret_cast<T*>(static_cast<uintptr_t>(0x10u));
    }
    void cleanup() noexcept {
        if (ptr_ != nullptr && ptr_ != sentinel()) {
            (void)DestroyFn(ptr_);
        }
        ptr_ = nullptr;
    }

    T* ptr_ = nullptr;
};

using ScopedFountainEncoderSentinelOut =
    ScopedSentinelOut<serval_fountain_encoder_t, &serval_fountain_encoder_destroy>;
using ScopedFountainDecoderSentinelOut =
    ScopedSentinelOut<serval_fountain_decoder_t, &serval_fountain_decoder_destroy>;
using ScopedStreamEncoderSentinelOut =
    ScopedSentinelOut<serval_stream_encoder_t, &serval_stream_encoder_destroy>;
using ScopedStreamDecoderSentinelOut =
    ScopedSentinelOut<serval_stream_decoder_t, &serval_stream_decoder_destroy>;

inline size_t expected_fountain_max_wire(size_t s) noexcept {
    return (s + 3u) & ~size_t{3u};
}

inline size_t expected_stream_wire(size_t s, serval_stream_parity_field_t pf) noexcept {
    const size_t align = (pf == SERVAL_STREAM_PARITY_GF32) ? 4u : 2u;
    return (s + align - 1u) & ~(align - 1u);
}

class ScopedIsaGuard {
public:
    ScopedIsaGuard() noexcept
        : had_forced_(serval_has_forced_isa() != 0), prev_isa_(serval_active_isa()) {}
    ~ScopedIsaGuard() noexcept {
        if (had_forced_) {
            (void)serval_set_forced_isa(prev_isa_);
        } else {
            serval_clear_forced_isa();
        }
    }
    ScopedIsaGuard(const ScopedIsaGuard&) = delete;
    ScopedIsaGuard& operator=(const ScopedIsaGuard&) = delete;

private:
    bool had_forced_ = false;
    serval_isa_t prev_isa_ = SERVAL_ISA_SCALAR;
};

inline void fill_pattern(uint8_t* dst, size_t n, uint64_t seed) noexcept {
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    for (size_t i = 0u; i < n; ++i) {
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        dst[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1DULL) >> 56u);
    }
}

inline void check_empty_fountain_decoder(const serval_fountain_decoder_t* dec, uint32_t k) {
    CHECK(serval_fountain_decoder_can_decode(dec) == 0);
    CHECK(serval_fountain_decoder_received_count(dec) == 0u);
    CHECK(serval_fountain_decoder_received_source_count(dec) == 0u);
    CHECK(serval_fountain_decoder_received_repair_count(dec) == 0u);
    CHECK(serval_fountain_decoder_missing_source_count(dec) == k);
    CHECK(serval_fountain_decoder_last_regime(dec) == SERVAL_FOUNTAIN_REGIME_NONE);
    serval_fountain_decode_stats_t st;
    std::memset(&st, 0xAA, sizeof(st));
    CHECK(serval_fountain_decoder_last_stats(dec, &st) == SERVAL_STATUS_OK);
    CHECK(st.regime == SERVAL_FOUNTAIN_REGIME_NONE);
    CHECK(st.active_tier == serval_fountain_decoder_active_tier(dec));
    CHECK(st.k == k);
    CHECK(st.domain_t == serval_fountain_domain_size(k));
    CHECK(st.lost_source_count == 0u);
    CHECK(st.repair_used_count == 0u);
    CHECK(st.dense_block_count == 0u);
    CHECK(st.sparse_repair_count == 0u);
    CHECK(st.max_coord == 0u);
    CHECK(st.reserved == 0u);
}

// ============================================================================
// Test 1: ABI Version, Status/Tier/Regime/ISA Introspection & Bogus Enums
// ============================================================================
void test_introspection_and_enums() {
    ScopedIsaGuard isa_guard;

    CHECK(serval_abi_version() == SERVAL_C_ABI_VERSION);
    const char* ver = serval_version_string();
    REQUIRE(ver != nullptr);
    CHECK(std::strcmp(ver, "0.1.0") == 0);

    // Status strings (valid + bogus)
    const serval_status_t statuses[] = {
        SERVAL_STATUS_OK,
        SERVAL_STATUS_NEED_MORE_PACKETS,
        SERVAL_STATUS_INVALID_ARGUMENT,
        SERVAL_STATUS_INVALID_SIZE,
        SERVAL_STATUS_BAD_ALIGNMENT,
        SERVAL_STATUS_WORKSPACE_TOO_SMALL,
        SERVAL_STATUS_OUT_OF_MEMORY,
        SERVAL_STATUS_CAPACITY_EXCEEDED,
        SERVAL_STATUS_DUPLICATE_PACKET,
        SERVAL_STATUS_UNSUPPORTED,
        SERVAL_STATUS_INTERNAL_ERROR,
    };
    for (serval_status_t st : statuses) {
        const char* s = serval_status_string(st);
        REQUIRE(s != nullptr);
        CHECK(s[0] != '\0');
        CHECK(std::strcmp(s, "UnknownStatus") != 0);
    }
    CHECK_STR_EQ(serval_status_string(999), "UnknownStatus");
    CHECK_STR_EQ(serval_status_string(-999), "UnknownStatus");
    CHECK_STR_EQ(serval_status_string(std::numeric_limits<int32_t>::min()), "UnknownStatus");
    CHECK_STR_EQ(serval_status_string(std::numeric_limits<int32_t>::max()), "UnknownStatus");

    // Tier names (incl. SERVAL_TIER_INVALID = 0 and enum-narrowing traps 256/257)
    CHECK_STR_EQ(serval_tier_name(SERVAL_TIER_INVALID), "Invalid");
    CHECK_STR_EQ(serval_tier_name(SERVAL_TIER_8), "Tier8(GF256)");
    CHECK_STR_EQ(serval_tier_name(SERVAL_TIER_16), "Tier16(GF65536)");
    CHECK_STR_EQ(serval_tier_name(SERVAL_TIER_32), "Tier32(GF2^32)");
    CHECK_STR_EQ(serval_tier_name(4u), "Unknown");
    CHECK_STR_EQ(serval_tier_name(256u), "Unknown");
    CHECK_STR_EQ(serval_tier_name(257u), "Unknown");
    CHECK_STR_EQ(serval_tier_name(0xFFFFFFFFu), "Unknown");

    // Regime names
    for (uint32_t r = 0u; r <= SERVAL_FOUNTAIN_REGIME_BC_HYBRID; ++r) {
        const char* rn = serval_fountain_regime_name(r);
        REQUIRE(rn != nullptr);
        CHECK(std::strcmp(rn, "Unknown") != 0);
    }
    CHECK_STR_EQ(serval_fountain_regime_name(7u), "Unknown");
    CHECK_STR_EQ(serval_fountain_regime_name(256u), "Unknown");

    // ISA introspection + narrowing checks (256 must NOT wrap to Scalar=0!)
    const serval_isa_t host_max = serval_host_max_isa();
    CHECK(serval_isa_supported(SERVAL_ISA_SCALAR) == 1);
    CHECK(serval_isa_supported(host_max) == 1);
    CHECK(serval_isa_supported(8u) == 0);
    CHECK(serval_isa_supported(256u) == 0);
    CHECK(serval_isa_supported(257u) == 0);
    CHECK(serval_isa_supported(0xFFFFFFFFu) == 0);

    CHECK_STR_EQ(serval_isa_name(SERVAL_ISA_SCALAR), "Scalar");
    CHECK_STR_EQ(serval_isa_name(SERVAL_ISA_NEON), "Neon");
    CHECK_STR_EQ(serval_isa_name(SERVAL_ISA_SSSE3), "Ssse3");
    CHECK_STR_EQ(serval_isa_name(SERVAL_ISA_AVX128), "Avx128");
    CHECK_STR_EQ(serval_isa_name(SERVAL_ISA_AVX2), "Avx2");
    CHECK_STR_EQ(serval_isa_name(SERVAL_ISA_AVX2_GFNI), "Avx2Gfni");
    CHECK_STR_EQ(serval_isa_name(SERVAL_ISA_AVX512), "Avx512");
    CHECK_STR_EQ(serval_isa_name(SERVAL_ISA_AVX512_GFNI), "Avx512Gfni");
    CHECK_STR_EQ(serval_isa_name(8u), "Unknown");
    CHECK_STR_EQ(serval_isa_name(256u), "Unknown");
    const char* host_max_nm = serval_isa_name(host_max);
    REQUIRE(host_max_nm != nullptr);
    CHECK(std::strcmp(host_max_nm, "Unknown") != 0);
    CHECK_STR_EQ(serval_host_max_isa_name(), host_max_nm);
    CHECK_STR_EQ(serval_active_isa_name(), host_max_nm);
    CHECK(serval_has_forced_isa() == 0);
    CHECK(serval_active_isa() == host_max);

    CHECK(serval_set_forced_isa(8u) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_set_forced_isa(256u) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_set_forced_isa(0xFFFFFFFFu) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_has_forced_isa() == 0);

    CHECK(serval_set_forced_isa(SERVAL_ISA_SCALAR) == SERVAL_STATUS_OK);
    CHECK(serval_has_forced_isa() == 1);
    CHECK(serval_active_isa() == SERVAL_ISA_SCALAR);
    const char* active_nm = serval_active_isa_name();
    REQUIRE(active_nm != nullptr);
    CHECK(std::strcmp(active_nm, "Scalar") == 0);
    // While Scalar is forced, host_max_isa and host_max_isa_name MUST still reflect the host CPU!
    CHECK(serval_host_max_isa() == host_max);
    CHECK_STR_EQ(serval_host_max_isa_name(), host_max_nm);

#if defined(__x86_64__) || defined(_M_X64)
    CHECK(serval_isa_supported(SERVAL_ISA_NEON) == 0);
    CHECK(serval_set_forced_isa(SERVAL_ISA_NEON) == SERVAL_STATUS_UNSUPPORTED);
    // Failed set_forced_isa must leave prior forced ISA intact
    CHECK(serval_active_isa() == SERVAL_ISA_SCALAR);
#endif

    serval_clear_forced_isa();
    CHECK(serval_has_forced_isa() == 0);
    CHECK(serval_active_isa() == host_max);
}

// ============================================================================
// Test 2: Pure Wire/Coordinate Helpers, Boundary Overflows & Header Validation
// ============================================================================
void test_pure_helpers_and_headers() {
    CHECK(serval_fountain_domain_size(0u) == 0u);
    CHECK(serval_fountain_domain_size(1u) == 1u);
    CHECK(serval_fountain_domain_size(3u) == 4u);
    CHECK(serval_fountain_domain_size(100u) == 128u);
    CHECK(serval_fountain_domain_size(SERVAL_FOUNTAIN_MAX_K) == (1u << 24u));
    CHECK(serval_fountain_domain_size(SERVAL_FOUNTAIN_MAX_K + 1u) == 0u);

    CHECK(serval_fountain_max_repair_count(0u) == 0u);
    CHECK(serval_fountain_max_repair_count(1u) == 0xFFFFFFFFu);
    CHECK(serval_fountain_max_repair_count(4u) == 0xFFFFFFFCu);
    CHECK(serval_fountain_max_repair_count(3u) == 0xFFFFFFFCu);

    CHECK(serval_fountain_is_source_packet(0u, 0u) == 0);
    CHECK(serval_fountain_is_source_packet(4u, 3u) == 1);
    CHECK(serval_fountain_is_source_packet(4u, 4u) == 0);

    // 2^32 coordinate boundary: K=4 (T=4) allows pid=0xFFFFFFFF -> coord=0xFFFFFFFF;
    // K=3 (T=4) has max valid pid=0xFFFFFFFE -> coord=0xFFFFFFFF, and pid=0xFFFFFFFF is invalid!
    CHECK(serval_fountain_is_valid_packet_id(4u, 0xFFFFFFFFu) == 1);
    CHECK(serval_fountain_packet_id_to_coord(4u, 0xFFFFFFFFu) == UINT64_C(0xFFFFFFFF));
    CHECK(serval_fountain_packet_tier(4u, 0xFFFFFFFFu) == SERVAL_TIER_32);

    CHECK(serval_fountain_is_valid_packet_id(3u, 0xFFFFFFFEu) == 1);
    CHECK(serval_fountain_packet_id_to_coord(3u, 0xFFFFFFFEu) == UINT64_C(0xFFFFFFFF));
    CHECK(serval_fountain_is_valid_packet_id(3u, 0xFFFFFFFFu) == 0);
    CHECK(serval_fountain_packet_id_to_coord(3u, 0xFFFFFFFFu) == SERVAL_FOUNTAIN_INVALID_COORD);
    CHECK(serval_fountain_packet_tier(3u, 0xFFFFFFFFu) == SERVAL_TIER_INVALID);
    CHECK(serval_fountain_packet_tier(0u, 0u) == SERVAL_TIER_INVALID);

    CHECK(serval_fountain_repair_packet_id(4u, 0xFFFFFFFBu) == 0xFFFFFFFFu);
    CHECK(serval_fountain_repair_coord(4u, 0xFFFFFFFBu) == 0xFFFFFFFFu);
    CHECK(serval_fountain_repair_packet_id(4u, 0xFFFFFFFCu) == 0u);
    CHECK(serval_fountain_repair_coord(4u, 0xFFFFFFFCu) == 0u);

    // Overflow wire size checks (Mode 1 + Mode 2 exact GF16/GF32 cutoffs!)
    const size_t kSizeMax = std::numeric_limits<size_t>::max();
    CHECK(serval_fountain_max_repair_wire_bytes(0u) == 0u);
    CHECK(serval_fountain_max_repair_wire_bytes(1u) == 4u);
    CHECK(serval_fountain_max_repair_wire_bytes(5u) == 8u);
    CHECK(serval_fountain_max_repair_wire_bytes(kSizeMax) == 0u);
    CHECK(serval_fountain_max_repair_wire_bytes(kSizeMax - 2u) == 0u);
    CHECK(serval_fountain_max_repair_wire_bytes(kSizeMax - 3u) == kSizeMax - 3u);
    CHECK(serval_fountain_packet_wire_bytes(5u, 3u, 0u) == 5u);
    CHECK(serval_fountain_repair_wire_bytes_for_index(5u, 3u, 251u) == 5u);  // coord 255 -> Tier 8
    CHECK(serval_fountain_repair_wire_bytes_for_index(5u, 3u, 252u) == 8u);  // coord 256 -> Tier 16
    CHECK(serval_fountain_repair_wire_bytes_for_index(5u, 3u, 65531u) == 8u);
    CHECK(serval_fountain_repair_wire_bytes_for_index(5u, 3u, 65532u) == 8u);
    CHECK(serval_fountain_repair_wire_bytes_for_index(kSizeMax, 3u, 0u) == 0u);

    // Mode 2 wire size checks: GF16 allows SIZE_MAX-2 & SIZE_MAX-1 (-> SIZE_MAX-1),
    // GF32 allows SIZE_MAX-3 (-> SIZE_MAX-3) and rejects SIZE_MAX-2..SIZE_MAX!
    CHECK(serval_stream_repair_wire_bytes(0u, SERVAL_STREAM_PARITY_GF16) == 0u);
    CHECK(serval_stream_repair_wire_bytes(5u, SERVAL_STREAM_PARITY_GF16) == 6u);
    CHECK(serval_stream_repair_wire_bytes(5u, SERVAL_STREAM_PARITY_GF32) == 8u);
    CHECK(serval_stream_repair_wire_bytes(5u, 2u) == 0u);
    CHECK(serval_stream_repair_wire_bytes(5u, 256u) == 0u);
    CHECK(serval_stream_repair_wire_bytes(kSizeMax - 2u, SERVAL_STREAM_PARITY_GF16) == kSizeMax - 1u);
    CHECK(serval_stream_repair_wire_bytes(kSizeMax - 1u, SERVAL_STREAM_PARITY_GF16) == kSizeMax - 1u);
    CHECK(serval_stream_repair_wire_bytes(kSizeMax, SERVAL_STREAM_PARITY_GF16) == 0u);
    CHECK(serval_stream_repair_wire_bytes(kSizeMax - 3u, SERVAL_STREAM_PARITY_GF32) == kSizeMax - 3u);
    CHECK(serval_stream_repair_wire_bytes(kSizeMax - 2u, SERVAL_STREAM_PARITY_GF32) == 0u);
    CHECK(serval_stream_repair_wire_bytes(kSizeMax - 1u, SERVAL_STREAM_PARITY_GF32) == 0u);
    CHECK(serval_stream_repair_wire_bytes(kSizeMax, SERVAL_STREAM_PARITY_GF32) == 0u);

    // Mode 1 16B header serialize/deserialize: golden vector + overlap + field validation
    serval_fountain_packet_header_t fh{0x11223344u, 0x55667788u, 0x00010203u, 0xAABBCCDDu};
    const uint8_t golden_fbuf[SERVAL_FOUNTAIN_HEADER_BYTES] = {
        0x44u, 0x33u, 0x22u, 0x11u,
        0x88u, 0x77u, 0x66u, 0x55u,
        0x03u, 0x02u, 0x01u, 0x00u,
        0xDDu, 0xCCu, 0xBBu, 0xAAu,
    };
    uint8_t fbuf[SERVAL_FOUNTAIN_HEADER_BYTES]{};
    CHECK(serval_fountain_header_serialize(nullptr, fbuf, sizeof(fbuf)) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_header_serialize(&fh, nullptr, sizeof(fbuf)) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_header_serialize(&fh, fbuf, 15u) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(serval_fountain_header_serialize(&fh, fbuf, sizeof(fbuf)) == SERVAL_STATUS_OK);
    CHECK(std::memcmp(fbuf, golden_fbuf, sizeof(golden_fbuf)) == 0);

    // Mode 1 framing overlap rejection (live struct object + byte view, zero inactive union access!)
    struct FountainAliasObj {
        serval_fountain_packet_header_t hdr;
        uint8_t tail[16];
    } f_alias{};
    f_alias.hdr = fh;
    std::memset(f_alias.tail, 0x5Au, sizeof(f_alias.tail));
    uint8_t* f_alias_bytes = reinterpret_cast<uint8_t*>(&f_alias);
    uint8_t f_alias_snap[sizeof(f_alias)];
    std::memcpy(f_alias_snap, f_alias_bytes, sizeof(f_alias_snap));
    CHECK(serval_fountain_header_serialize(&f_alias.hdr, f_alias_bytes, 16u) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_header_serialize(&f_alias.hdr, f_alias_bytes + 4u, 16u) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(std::memcmp(f_alias_bytes, f_alias_snap, sizeof(f_alias_snap)) == 0);
    std::memcpy(f_alias_bytes, golden_fbuf, sizeof(golden_fbuf));
    std::memcpy(f_alias_snap, f_alias_bytes, sizeof(f_alias_snap));
    CHECK(serval_fountain_header_deserialize(f_alias_bytes, 16u, &f_alias.hdr) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_header_deserialize(f_alias_bytes + 4u, 16u, &f_alias.hdr) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(std::memcmp(f_alias_bytes, f_alias_snap, sizeof(f_alias_snap)) == 0);

    // Mode 1 structural field validation (serialize + deserialize; verify full no-write!)
    const serval_fountain_packet_header_t bad_fhs[] = {
        {1u, 0u, 0u, 16u},                         // k == 0
        {1u, 0u, SERVAL_FOUNTAIN_MAX_K + 1u, 16u}, // k == kMaxDomainSize (invalid)
        {1u, 0u, 4u, 0u},                          // payload_bytes == 0
        {1u, 0xFFFFFFFFu, 3u, 16u},                // packet_id outside 2^32 domain for K=3 (T=4)
    };
    for (const auto& bfh : bad_fhs) {
        uint8_t out_tmp[16];
        uint8_t out_snap[16];
        std::memset(out_tmp, 0xA5, sizeof(out_tmp));
        std::memcpy(out_snap, out_tmp, sizeof(out_snap));
        CHECK(serval_fountain_header_serialize(&bfh, out_tmp, sizeof(out_tmp)) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(out_tmp, out_snap, sizeof(out_snap)) == 0);
        uint8_t raw[16]{};
        raw[0] = static_cast<uint8_t>(bfh.block_id & 0xFFu);
        raw[1] = static_cast<uint8_t>((bfh.block_id >> 8u) & 0xFFu);
        raw[2] = static_cast<uint8_t>((bfh.block_id >> 16u) & 0xFFu);
        raw[3] = static_cast<uint8_t>((bfh.block_id >> 24u) & 0xFFu);
        raw[4] = static_cast<uint8_t>(bfh.packet_id & 0xFFu);
        raw[5] = static_cast<uint8_t>((bfh.packet_id >> 8u) & 0xFFu);
        raw[6] = static_cast<uint8_t>((bfh.packet_id >> 16u) & 0xFFu);
        raw[7] = static_cast<uint8_t>((bfh.packet_id >> 24u) & 0xFFu);
        raw[8] = static_cast<uint8_t>(bfh.k & 0xFFu);
        raw[9] = static_cast<uint8_t>((bfh.k >> 8u) & 0xFFu);
        raw[10] = static_cast<uint8_t>((bfh.k >> 16u) & 0xFFu);
        raw[11] = static_cast<uint8_t>((bfh.k >> 24u) & 0xFFu);
        raw[12] = static_cast<uint8_t>(bfh.payload_bytes & 0xFFu);
        raw[13] = static_cast<uint8_t>((bfh.payload_bytes >> 8u) & 0xFFu);
        raw[14] = static_cast<uint8_t>((bfh.payload_bytes >> 16u) & 0xFFu);
        raw[15] = static_cast<uint8_t>((bfh.payload_bytes >> 24u) & 0xFFu);
        serval_fountain_packet_header_t dst_fh = fh;
        CHECK(serval_fountain_header_deserialize(raw, sizeof(raw), &dst_fh) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(&dst_fh, &fh, sizeof(fh)) == 0);
    }

    serval_fountain_packet_header_t fh2{};
    CHECK(serval_fountain_header_deserialize(nullptr, sizeof(fbuf), &fh2) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_header_deserialize(fbuf, sizeof(fbuf), nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_header_deserialize(fbuf, 15u, &fh2) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(serval_fountain_header_deserialize(fbuf, sizeof(fbuf), &fh2) == SERVAL_STATUS_OK);
    CHECK(fh2.block_id == fh.block_id && fh2.packet_id == fh.packet_id &&
          fh2.k == fh.k && fh2.payload_bytes == fh.payload_bytes);

    // Mode 2 32B repair header serialize/deserialize: golden vector + overlap + field validation
    serval_stream_repair_header_t sh{
        UINT64_C(0x0102030405060708),
        UINT64_C(0x0102030405060808),
        UINT64_C(0x2122232425262728),
        0x00801234u,
        SERVAL_STREAM_REPAIR_FLAG_GF32,
        0x0000u,
    };
    const uint8_t golden_sbuf[SERVAL_STREAM_REPAIR_HEADER_BYTES] = {
        0x08u, 0x07u, 0x06u, 0x05u, 0x04u, 0x03u, 0x02u, 0x01u,
        0x08u, 0x08u, 0x06u, 0x05u, 0x04u, 0x03u, 0x02u, 0x01u,
        0x28u, 0x27u, 0x26u, 0x25u, 0x24u, 0x23u, 0x22u, 0x21u,
        0x34u, 0x12u, 0x80u, 0x00u,
        0x01u, 0x00u,
        0x00u, 0x00u,
    };
    uint8_t sbuf[SERVAL_STREAM_REPAIR_HEADER_BYTES]{};
    CHECK(serval_stream_repair_header_serialize(nullptr, sbuf, sizeof(sbuf)) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_repair_header_serialize(&sh, nullptr, sizeof(sbuf)) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_repair_header_serialize(&sh, sbuf, 31u) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(serval_stream_repair_header_serialize(&sh, sbuf, sizeof(sbuf)) == SERVAL_STATUS_OK);
    CHECK(std::memcmp(sbuf, golden_sbuf, sizeof(golden_sbuf)) == 0);

    // Mode 2 framing overlap rejection (live struct object + byte view, zero inactive union access!)
    struct StreamHdrAliasObj {
        serval_stream_repair_header_t hdr;
        uint8_t tail[32];
    } s_alias{};
    s_alias.hdr = sh;
    std::memset(s_alias.tail, 0x3Cu, sizeof(s_alias.tail));
    uint8_t* s_alias_bytes = reinterpret_cast<uint8_t*>(&s_alias);
    uint8_t s_alias_snap[sizeof(s_alias)];
    std::memcpy(s_alias_snap, s_alias_bytes, sizeof(s_alias_snap));
    CHECK(serval_stream_repair_header_serialize(&s_alias.hdr, s_alias_bytes, 32u) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_repair_header_serialize(&s_alias.hdr, s_alias_bytes + 8u, 32u) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(std::memcmp(s_alias_bytes, s_alias_snap, sizeof(s_alias_snap)) == 0);
    std::memcpy(s_alias_bytes, golden_sbuf, sizeof(golden_sbuf));
    std::memcpy(s_alias_snap, s_alias_bytes, sizeof(s_alias_snap));
    CHECK(serval_stream_repair_header_deserialize(s_alias_bytes, 32u, &s_alias.hdr) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_repair_header_deserialize(s_alias_bytes + 8u, 32u, &s_alias.hdr) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(std::memcmp(s_alias_bytes, s_alias_snap, sizeof(s_alias_snap)) == 0);

    // Mode 2 structural field validation (verify full no-write on reject!)
    const serval_stream_repair_header_t bad_shs[] = {
        {100u, 110u, 0u, 0x8000u, 0x0002u, 0u},                     // unknown flag bit
        {100u, 110u, 0u, 0x8000u, 0x0000u, 1u},                     // nonzero reserved
        {110u, 100u, 0u, 0x8000u, 0x0000u, 0u},                     // reversed bounds
        {0u, 32768u, 0u, 0x8000u, 0x0000u, 0u},                     // win_len >= 32768
        {0u, 16u, 0u, 65536u, 0x0000u, 0u},                         // GF16 coord >= 65536
        {0u, 16u, 0u, (1u << 24u), SERVAL_STREAM_REPAIR_FLAG_GF32, 0u},  // GF32 coord >= 2^24
        {10u, 20u, 0u, 15u, 0x0000u, 0u},                           // coord collides with window
    };
    for (const auto& bsh : bad_shs) {
        uint8_t out_tmp[32];
        uint8_t out_snap[32];
        std::memset(out_tmp, 0x5A, sizeof(out_tmp));
        std::memcpy(out_snap, out_tmp, sizeof(out_snap));
        CHECK(serval_stream_repair_header_serialize(&bsh, out_tmp, sizeof(out_tmp)) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(out_tmp, out_snap, sizeof(out_snap)) == 0);
        uint8_t wire[32]{};
        auto put64 = [](uint8_t* p, uint64_t v) {
            for (int k = 0; k < 8; ++k) p[k] = static_cast<uint8_t>((v >> (8 * k)) & 0xFFu);
        };
        put64(wire + 0u, bsh.win_start);
        put64(wire + 8u, bsh.win_end_exclusive);
        put64(wire + 16u, bsh.repair_seq);
        for (int k = 0; k < 4; ++k) wire[24 + k] = static_cast<uint8_t>((bsh.repair_coord >> (8 * k)) & 0xFFu);
        wire[28] = static_cast<uint8_t>(bsh.flags & 0xFFu);
        wire[29] = static_cast<uint8_t>((bsh.flags >> 8u) & 0xFFu);
        wire[30] = static_cast<uint8_t>(bsh.reserved & 0xFFu);
        wire[31] = static_cast<uint8_t>((bsh.reserved >> 8u) & 0xFFu);
        serval_stream_repair_header_t dst_sh = sh;
        CHECK(serval_stream_repair_header_deserialize(wire, sizeof(wire), &dst_sh) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(&dst_sh, &sh, sizeof(sh)) == 0);
    }

    serval_stream_repair_header_t sh2{};
    CHECK(serval_stream_repair_header_deserialize(nullptr, sizeof(sbuf), &sh2) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_repair_header_deserialize(sbuf, sizeof(sbuf), nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_repair_header_deserialize(sbuf, 31u, &sh2) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(serval_stream_repair_header_deserialize(sbuf, sizeof(sbuf), &sh2) == SERVAL_STATUS_OK);
    CHECK(sh2.win_start == sh.win_start && sh2.win_end_exclusive == sh.win_end_exclusive &&
          sh2.repair_seq == sh.repair_seq && sh2.repair_coord == sh.repair_coord &&
          sh2.flags == sh.flags && sh2.reserved == sh.reserved);
}

// ============================================================================
// Test 3: Null Handles, Constructor Overlap, Live Accessors & Payload-Preserving Reset
// ============================================================================
struct SimpleCbCounter {
    uint32_t count = 0u;
    uint64_t last_seq = UINT64_MAX;
};

void SERVAL_CALL simple_count_cb(void* raw_ctx, uint64_t seq, const uint8_t*, size_t) {
    auto* c = static_cast<SimpleCbCounter*>(raw_ctx);
    ++c->count;
    c->last_seq = seq;
}

void test_null_invalid_and_transactional_reset() {
    // NULL destroy & NULL accessors
    CHECK(serval_fountain_encoder_destroy(nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_destroy(nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_stream_encoder_destroy(nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_stream_decoder_destroy(nullptr) == SERVAL_STATUS_OK);

    CHECK(serval_fountain_encoder_finalized(nullptr) == 0);
    CHECK(serval_fountain_encoder_source_count(nullptr) == 0u);
    CHECK(serval_fountain_encoder_domain_size(nullptr) == 0u);
    CHECK(serval_fountain_encoder_packet_bytes(nullptr) == 0u);
    CHECK(serval_fountain_encoder_added_source_count(nullptr) == 0u);
    CHECK(serval_fountain_encoder_base_tier(nullptr) == SERVAL_TIER_INVALID);
    CHECK(serval_fountain_encoder_active_tier(nullptr) == SERVAL_TIER_INVALID);
    CHECK(serval_fountain_encoder_emitted_repairs(nullptr) == 0u);
    CHECK(serval_fountain_encoder_num_threads(nullptr) == 0u);

    CHECK(serval_fountain_decoder_can_decode(nullptr) == 0);
    CHECK(serval_fountain_decoder_source_count(nullptr) == 0u);
    CHECK(serval_fountain_decoder_domain_size(nullptr) == 0u);
    CHECK(serval_fountain_decoder_packet_bytes(nullptr) == 0u);
    CHECK(serval_fountain_decoder_received_source_count(nullptr) == 0u);
    CHECK(serval_fountain_decoder_received_repair_count(nullptr) == 0u);
    CHECK(serval_fountain_decoder_received_count(nullptr) == 0u);
    CHECK(serval_fountain_decoder_missing_source_count(nullptr) == 0u);
    CHECK(serval_fountain_decoder_active_tier(nullptr) == SERVAL_TIER_INVALID);
    CHECK(serval_fountain_decoder_last_regime(nullptr) == SERVAL_FOUNTAIN_REGIME_NONE);
    CHECK(serval_fountain_decoder_num_threads(nullptr) == 0u);
    serval_fountain_decode_stats_t fstats{};
    CHECK(serval_fountain_decoder_last_stats(nullptr, &fstats) == SERVAL_STATUS_INVALID_ARGUMENT);

    CHECK(serval_stream_encoder_packet_bytes(nullptr) == 0u);
    CHECK(serval_stream_encoder_repair_wire_bytes(nullptr) == 0u);
    CHECK(serval_stream_encoder_window_size(nullptr) == 0u);
    CHECK(serval_stream_encoder_window_start(nullptr) == 0u);
    CHECK(serval_stream_encoder_window_end_exclusive(nullptr) == 0u);
    CHECK(serval_stream_encoder_active_window_count(nullptr) == 0u);
    CHECK(serval_stream_encoder_next_repair_seq(nullptr) == 0u);
    CHECK(serval_stream_encoder_num_threads(nullptr) == 0u);

    CHECK(serval_stream_decoder_recovered_count(nullptr) == 0u);
    CHECK(serval_stream_decoder_has_source_packet(nullptr, 0u) == 0);
    CHECK(serval_stream_decoder_packet_bytes(nullptr) == 0u);
    CHECK(serval_stream_decoder_repair_wire_bytes(nullptr) == 0u);
    CHECK(serval_stream_decoder_window_size(nullptr) == 0u);
    CHECK(serval_stream_decoder_active_equation_count(nullptr) == 0u);
    CHECK(serval_stream_decoder_unresolved_erasure_count(nullptr) == 0u);
    CHECK(serval_stream_decoder_num_threads(nullptr) == 0u);
    serval_stream_decoder_stats_t sstats{};
    CHECK(serval_stream_decoder_stats(nullptr, &sstats) == SERVAL_STATUS_INVALID_ARGUMENT);

    // Constructor out_h / cfg overlap rejection BEFORE clearing *out_h!
    // Use a fresh alias fixture per probe and destroy any unexpectedly returned live handle.
    {
        union FCreateAlias {
            serval_fountain_config_t cfg;
            serval_fountain_encoder_t* enc;
            serval_fountain_decoder_t* dec;
        };
        {
            FCreateAlias fa{};
            serval_fountain_config_default(&fa.cfg);
            const serval_fountain_config_t fa_snap = fa.cfg;
            const serval_status_t st = serval_fountain_encoder_create(4u, 32u, &fa.cfg, &fa.enc);
            CHECK(st == SERVAL_STATUS_INVALID_ARGUMENT);
            if (st == SERVAL_STATUS_OK && fa.enc != nullptr) {
                (void)serval_fountain_encoder_destroy(fa.enc);
            } else {
                CHECK(std::memcmp(&fa.cfg, &fa_snap, sizeof(fa_snap)) == 0);
            }
        }
        {
            FCreateAlias fa{};
            serval_fountain_config_default(&fa.cfg);
            const serval_fountain_config_t fa_snap = fa.cfg;
            const serval_status_t st = serval_fountain_decoder_create(4u, 32u, &fa.cfg, &fa.dec);
            CHECK(st == SERVAL_STATUS_INVALID_ARGUMENT);
            if (st == SERVAL_STATUS_OK && fa.dec != nullptr) {
                (void)serval_fountain_decoder_destroy(fa.dec);
            } else {
                CHECK(std::memcmp(&fa.cfg, &fa_snap, sizeof(fa_snap)) == 0);
            }
        }

        union SCreateAlias {
            serval_stream_config_t cfg;
            serval_stream_encoder_t* enc;
            serval_stream_decoder_t* dec;
        };
        {
            SCreateAlias sa{};
            serval_stream_config_default(&sa.cfg);
            const serval_stream_config_t sa_snap = sa.cfg;
            const serval_status_t st = serval_stream_encoder_create(&sa.cfg, &sa.enc);
            CHECK(st == SERVAL_STATUS_INVALID_ARGUMENT);
            if (st == SERVAL_STATUS_OK && sa.enc != nullptr) {
                (void)serval_stream_encoder_destroy(sa.enc);
            } else {
                CHECK(std::memcmp(&sa.cfg, &sa_snap, sizeof(sa_snap)) == 0);
            }
        }
        {
            SCreateAlias sa{};
            serval_stream_config_default(&sa.cfg);
            const serval_stream_config_t sa_snap = sa.cfg;
            const serval_status_t st = serval_stream_decoder_create(&sa.cfg, nullptr, nullptr, &sa.dec);
            CHECK(st == SERVAL_STATUS_INVALID_ARGUMENT);
            if (st == SERVAL_STATUS_OK && sa.dec != nullptr) {
                (void)serval_stream_decoder_destroy(sa.dec);
            } else {
                CHECK(std::memcmp(&sa.cfg, &sa_snap, sizeof(sa_snap)) == 0);
            }
        }
    }

    // Invalid create arguments (sentinel-aware scoped outputs prevent leaks on unexpected success!)
    const size_t kSizeMax = std::numeric_limits<size_t>::max();
    ScopedFountainEncoderSentinelOut fenc_out;
    CHECK(serval_fountain_encoder_create(0u, 64u, nullptr, fenc_out.arm()) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(fenc_out.is_null());
    CHECK(serval_fountain_encoder_create(SERVAL_FOUNTAIN_MAX_K + 1u, 64u, nullptr, fenc_out.arm()) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(fenc_out.is_null());
    CHECK(serval_fountain_encoder_create(4u, 0u, nullptr, fenc_out.arm()) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(fenc_out.is_null());
    CHECK(serval_fountain_encoder_create(4u, kSizeMax, nullptr, fenc_out.arm()) ==
          SERVAL_STATUS_INVALID_SIZE);
    CHECK(fenc_out.is_null());
    CHECK(serval_fountain_encoder_create(4u, kSizeMax - 1u, nullptr, fenc_out.arm()) ==
          SERVAL_STATUS_INVALID_SIZE);
    CHECK(fenc_out.is_null());
    CHECK(serval_fountain_encoder_create(4u, 64u, nullptr, nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);

    serval_fountain_config_t bad_fcfg{};
    serval_fountain_config_default(&bad_fcfg);
    bad_fcfg.num_threads = SERVAL_MAX_THREADS + 1u;
    CHECK(serval_fountain_encoder_create(4u, 64u, &bad_fcfg, fenc_out.arm()) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(fenc_out.is_null());

    ScopedFountainDecoderSentinelOut fdec_out;
    CHECK(serval_fountain_decoder_create(4u, 64u, &bad_fcfg, fdec_out.arm()) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(fdec_out.is_null());
    CHECK(serval_fountain_decoder_create(4u, kSizeMax, nullptr, fdec_out.arm()) ==
          SERVAL_STATUS_INVALID_SIZE);
    CHECK(fdec_out.is_null());

    // Stream invalid configs (including enum narrowing 256!)
    ScopedStreamEncoderSentinelOut senc_out;
    CHECK(serval_stream_encoder_create(nullptr, senc_out.arm()) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(senc_out.is_null());
    serval_stream_config_t bad_scfg{};
    serval_stream_config_default(&bad_scfg);
    bad_scfg.parity_field = 256u;
    CHECK(serval_stream_encoder_create(&bad_scfg, senc_out.arm()) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(senc_out.is_null());
    serval_stream_config_default(&bad_scfg);
    bad_scfg.chunk_schedule = 256u;
    CHECK(serval_stream_encoder_create(&bad_scfg, senc_out.arm()) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(senc_out.is_null());
    serval_stream_config_default(&bad_scfg);
    bad_scfg.window_size = 15u;
    CHECK(serval_stream_encoder_create(&bad_scfg, senc_out.arm()) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(senc_out.is_null());
    serval_stream_config_default(&bad_scfg);
    bad_scfg.packet_bytes = 0u;
    CHECK(serval_stream_encoder_create(&bad_scfg, senc_out.arm()) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(senc_out.is_null());
    serval_stream_config_default(&bad_scfg);
    bad_scfg.num_threads = SERVAL_MAX_THREADS + 1u;
    CHECK(serval_stream_encoder_create(&bad_scfg, senc_out.arm()) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(senc_out.is_null());

    ScopedStreamDecoderSentinelOut sdec_out;
    CHECK(serval_stream_decoder_create(nullptr, nullptr, nullptr, sdec_out.arm()) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(sdec_out.is_null());
    CHECK(serval_stream_decoder_create(&bad_scfg, nullptr, nullptr, sdec_out.arm()) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(sdec_out.is_null());

    // Payload-preserving transactional reset() + LIVE assertions on ALL 17 previously null-only accessors!
    serval_fountain_config_t fcfg{};
    serval_fountain_config_default(&fcfg);
    fcfg.num_threads = 2u;
    ScopedFountainEncoder fenc;
    ScopedFountainDecoder fdec;
    REQUIRE(serval_fountain_encoder_create(3u, 33u, &fcfg, fenc.out()) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_num_threads(fenc.get()) == 2u);
    CHECK(serval_fountain_encoder_domain_size(fenc.get()) == 4u);
    CHECK(serval_fountain_encoder_base_tier(fenc.get()) == SERVAL_TIER_8);
    CHECK(serval_fountain_encoder_active_tier(fenc.get()) == SERVAL_TIER_8);
    CHECK(serval_fountain_encoder_emitted_repairs(fenc.get()) == 0u);

    std::vector<uint8_t> src(3u * 33u);
    fill_pattern(src.data(), src.size(), 101u);
    REQUIRE(serval_fountain_encoder_encode_block_contiguous(fenc.get(), src.data(), src.size(), 0u) ==
            SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_finalized(fenc.get()) == 1);

    // Emit pre-failure repair at Tier-8 (ridx=0) and Tier-16 (ridx=260) -> verify active_tier & emitted_repairs!
    uint8_t rep_pre[36]{};
    uint8_t rep_t16[36]{};
    size_t wlen = 0u;
    REQUIRE(serval_fountain_encoder_emit_repair(fenc.get(), 0u, rep_pre, sizeof(rep_pre), &wlen) ==
            SERVAL_STATUS_OK);
    CHECK(wlen == 33u);
    CHECK(serval_fountain_encoder_emitted_repairs(fenc.get()) == 1u);
    CHECK(serval_fountain_encoder_active_tier(fenc.get()) == SERVAL_TIER_8);

    REQUIRE(serval_fountain_encoder_emit_repair(fenc.get(), 260u, rep_t16, sizeof(rep_t16), &wlen) ==
            SERVAL_STATUS_OK);
    CHECK(wlen == 36u);
    CHECK(serval_fountain_encoder_emitted_repairs(fenc.get()) == 2u);
    CHECK(serval_fountain_encoder_active_tier(fenc.get()) == SERVAL_TIER_16);

    // Failed resets must preserve finalized state, counters, AND exact repair bytes!
    CHECK(serval_fountain_encoder_reset(fenc.get(), 0u, 33u, nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_encoder_reset(fenc.get(), 3u, kSizeMax, nullptr) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(serval_fountain_encoder_reset(fenc.get(), 3u, 33u, &bad_fcfg) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_encoder_finalized(fenc.get()) == 1);
    CHECK(serval_fountain_encoder_source_count(fenc.get()) == 3u);
    CHECK(serval_fountain_encoder_num_threads(fenc.get()) == 2u);
    CHECK(serval_fountain_encoder_emitted_repairs(fenc.get()) == 2u);

    uint8_t rep_post[36]{};
    REQUIRE(serval_fountain_encoder_emit_repair(fenc.get(), 0u, rep_post, sizeof(rep_post), &wlen) ==
            SERVAL_STATUS_OK);
    CHECK(wlen == 33u);
    CHECK(std::memcmp(rep_pre, rep_post, 33u) == 0);
    CHECK(serval_fountain_encoder_emitted_repairs(fenc.get()) == 3u);

    // Valid reset with cfg == NULL preserves num_threads == 2!
    CHECK(serval_fountain_encoder_reset(fenc.get(), 6u, 37u, nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_source_count(fenc.get()) == 6u);
    CHECK(serval_fountain_encoder_domain_size(fenc.get()) == 8u);
    CHECK(serval_fountain_encoder_packet_bytes(fenc.get()) == 37u);
    CHECK(serval_fountain_encoder_num_threads(fenc.get()) == 2u);
    CHECK(serval_fountain_encoder_finalized(fenc.get()) == 0);

    // Poison Fountain default config, initialize via public default helper, and assert ALL documented defaults!
    serval_fountain_config_t def_fcfg;
    std::memset(&def_fcfg, 0xAA, sizeof(def_fcfg));
    serval_fountain_config_default(&def_fcfg);
    CHECK(def_fcfg.direct_cauchy_max_erasures == SERVAL_FOUNTAIN_AUTO_THRESHOLD);
    CHECK(def_fcfg.residual_fastpath_max_erasures == SERVAL_FOUNTAIN_AUTO_THRESHOLD);
    CHECK(def_fcfg.dense_block_min_packets == 0u);
    CHECK(def_fcfg.sparse_direct_max_count == 32u);
    CHECK(def_fcfg.single_emit_cache_rows == 16u);
    CHECK(def_fcfg.num_threads == 1u);
    CHECK(serval_fountain_encoder_reset(fenc.get(), 3u, 33u, &def_fcfg) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_num_threads(fenc.get()) == 1u);

    // FountainDecoder: live accessors + finish decoding ORIGINAL block after failed resets!
    REQUIRE(serval_fountain_decoder_create(3u, 33u, &fcfg, fdec.out()) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_domain_size(fdec.get()) == 4u);
    CHECK(serval_fountain_decoder_packet_bytes(fdec.get()) == 33u);
    CHECK(serval_fountain_decoder_missing_source_count(fdec.get()) == 3u);
    CHECK(serval_fountain_decoder_received_repair_count(fdec.get()) == 0u);
    CHECK(serval_fountain_decoder_active_tier(fdec.get()) == SERVAL_TIER_8);
    CHECK(serval_fountain_decoder_last_regime(fdec.get()) == SERVAL_FOUNTAIN_REGIME_NONE);

    REQUIRE(serval_fountain_decoder_add_packet(fdec.get(), 0u, src.data(), 33u) == SERVAL_STATUS_OK);
    REQUIRE(serval_fountain_decoder_add_packet(fdec.get(), 3u + 260u, rep_t16, 36u) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_received_count(fdec.get()) == 2u);
    CHECK(serval_fountain_decoder_received_source_count(fdec.get()) == 1u);
    CHECK(serval_fountain_decoder_received_repair_count(fdec.get()) == 1u);
    CHECK(serval_fountain_decoder_missing_source_count(fdec.get()) == 2u);
    CHECK(serval_fountain_decoder_active_tier(fdec.get()) == SERVAL_TIER_16);

    // Failed resets must preserve previously ingested packets so original block finishes decoding!
    CHECK(serval_fountain_decoder_reset(fdec.get(), 0u, 33u, nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_decoder_reset(fdec.get(), 3u, 33u, &bad_fcfg) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_fountain_decoder_received_count(fdec.get()) == 2u);
    CHECK(serval_fountain_decoder_received_source_count(fdec.get()) == 1u);
    CHECK(serval_fountain_decoder_received_repair_count(fdec.get()) == 1u);
    CHECK(serval_fountain_decoder_num_threads(fdec.get()) == 2u);

    REQUIRE(serval_fountain_decoder_add_packet(fdec.get(), 3u + 0u, rep_pre, 33u) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_received_count(fdec.get()) == 3u);
    CHECK(serval_fountain_decoder_can_decode(fdec.get()) == 1);
    std::vector<uint8_t> rec_orig(3u * 33u, 0u);
    REQUIRE(serval_fountain_decoder_decode_contiguous(fdec.get(), rec_orig.data(), rec_orig.size(), 0u) ==
            SERVAL_STATUS_OK);
    CHECK(std::memcmp(src.data(), rec_orig.data(), src.size()) == 0);
    const serval_fountain_decode_regime_t post_regime = serval_fountain_decoder_last_regime(fdec.get());
    CHECK(post_regime != SERVAL_FOUNTAIN_REGIME_NONE);
    serval_fountain_decode_stats_t post_st;
    std::memset(&post_st, 0xAA, sizeof(post_st));
    REQUIRE(serval_fountain_decoder_last_stats(fdec.get(), &post_st) == SERVAL_STATUS_OK);
    CHECK(post_st.regime == post_regime);
    CHECK(post_st.active_tier == SERVAL_TIER_16);
    CHECK(post_st.k == 3u);
    CHECK(post_st.domain_t == 4u);
    CHECK(post_st.lost_source_count == 2u);
    CHECK(post_st.repair_used_count == 2u);
    CHECK(post_st.max_coord == 4u + 260u);
    CHECK(post_st.reserved == 0u);

    CHECK(serval_fountain_decoder_reset(fdec.get(), 8u, 19u, nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_source_count(fdec.get()) == 8u);
    CHECK(serval_fountain_decoder_domain_size(fdec.get()) == 8u);
    CHECK(serval_fountain_decoder_packet_bytes(fdec.get()) == 19u);
    CHECK(serval_fountain_decoder_num_threads(fdec.get()) == 2u);

    // StreamEncoder & StreamDecoder: poison config first to verify ALL documented defaults!
    serval_stream_config_t scfg;
    std::memset(&scfg, 0xAA, sizeof(scfg));
    serval_stream_config_default(&scfg);
    CHECK(scfg.packet_bytes == 1408u);
    CHECK(scfg.window_size == 1024u);
    CHECK(scfg.parity_field == SERVAL_STREAM_PARITY_GF16);
    CHECK(scfg.chunk_schedule == SERVAL_STREAM_CHUNK_FLAT256);
    CHECK(scfg.max_chunk_size == 256u);
    CHECK(scfg.key_seed == 0u);
    CHECK(scfg.decoder_history_windows == 2u);
    CHECK(scfg.decoder_max_active_repairs == 0u);
    CHECK(scfg.num_threads == 1u);
    scfg.window_size = 32u;
    scfg.packet_bytes = 25u;
    scfg.num_threads = 2u;
    SimpleCbCounter cb_cnt{};  // Declared BEFORE sdec so context outlives handle on any exit!
    ScopedStreamEncoder senc;
    ScopedStreamDecoder sdec;
    REQUIRE(serval_stream_encoder_create(&scfg, senc.out()) == SERVAL_STATUS_OK);
    REQUIRE(serval_stream_decoder_create(&scfg, &simple_count_cb, &cb_cnt, sdec.out()) == SERVAL_STATUS_OK);
    CHECK(serval_stream_encoder_repair_wire_bytes(senc.get()) == 26u);
    CHECK(serval_stream_decoder_repair_wire_bytes(sdec.get()) == 26u);
    CHECK(serval_stream_encoder_window_start(senc.get()) == 0u);
    CHECK(serval_stream_encoder_window_end_exclusive(senc.get()) == 0u);
    CHECK(serval_stream_encoder_next_repair_seq(senc.get()) == 0u);
    CHECK(serval_stream_decoder_active_equation_count(sdec.get()) == 0u);
    CHECK(serval_stream_decoder_unresolved_erasure_count(sdec.get()) == 0u);

    std::vector<uint8_t> spkts(10u * 25u);
    fill_pattern(spkts.data(), spkts.size(), 55u);
    for (uint64_t q = 0u; q < 8u; ++q) {
        CHECK(serval_stream_encoder_add_source_packet(senc.get(), q, spkts.data() + q * 25u, 25u) ==
              SERVAL_STATUS_OK);
        if (q != 3u && q != 4u) {
            CHECK(serval_stream_decoder_add_source_packet(sdec.get(), q, spkts.data() + q * 25u, 25u) ==
                  SERVAL_STATUS_OK);
        }
    }
    CHECK(serval_stream_encoder_window_start(senc.get()) == 0u);
    CHECK(serval_stream_encoder_window_end_exclusive(senc.get()) == 8u);
    CHECK(serval_stream_encoder_active_window_count(senc.get()) == 8u);

    // Exercise serval_stream_encoder_advance_window (valid advance + idempotent non-rewind!)
    CHECK(serval_stream_encoder_advance_window(nullptr, 2u) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_encoder_advance_window(senc.get(), 2u) == SERVAL_STATUS_OK);
    CHECK(serval_stream_encoder_window_start(senc.get()) == 2u);
    CHECK(serval_stream_encoder_window_end_exclusive(senc.get()) == 8u);
    CHECK(serval_stream_encoder_active_window_count(senc.get()) == 6u);
    // Rewind value <= window_start is an idempotent no-op returning OK without rewinding!
    CHECK(serval_stream_encoder_advance_window(senc.get(), 1u) == SERVAL_STATUS_OK);
    CHECK(serval_stream_encoder_window_start(senc.get()) == 2u);
    CHECK(serval_stream_encoder_active_window_count(senc.get()) == 6u);

    // Failed reset on StreamEncoder must preserve window [2, 8) and original source payload bytes!
    CHECK(serval_stream_encoder_reset(senc.get(), &bad_scfg) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_encoder_window_start(senc.get()) == 2u);
    CHECK(serval_stream_encoder_window_end_exclusive(senc.get()) == 8u);
    CHECK(serval_stream_encoder_num_threads(senc.get()) == 2u);

    uint8_t srep0[26]{}, srep1[26]{};
    serval_stream_repair_header_t shdr0{}, shdr1{};
    REQUIRE(serval_stream_encoder_emit_repair(senc.get(), srep0, sizeof(srep0), &shdr0) == SERVAL_STATUS_OK);
    CHECK(shdr0.win_start == 2u && shdr0.win_end_exclusive == 8u);
    CHECK(serval_stream_encoder_next_repair_seq(senc.get()) == 1u);

    // Feed 1 repair for 2 erasures -> creates 1 active equation & 2 unresolved erasures!
    REQUIRE(serval_stream_decoder_add_repair_packet(sdec.get(), &shdr0, srep0, sizeof(srep0)) ==
            SERVAL_STATUS_OK);
    CHECK(serval_stream_decoder_active_equation_count(sdec.get()) == 1u);
    CHECK(serval_stream_decoder_unresolved_erasure_count(sdec.get()) == 2u);

    // Failed reset on StreamDecoder must preserve retained bytes, active equations, AND prior callback!
    CHECK(serval_stream_decoder_reset(sdec.get(), &bad_scfg, nullptr, nullptr) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_decoder_has_source_packet(sdec.get(), 2u) == 1);
    CHECK(serval_stream_decoder_active_equation_count(sdec.get()) == 1u);
    CHECK(serval_stream_decoder_unresolved_erasure_count(sdec.get()) == 2u);
    CHECK(serval_stream_decoder_num_threads(sdec.get()) == 2u);

    uint8_t copied[25]{};
    size_t cgot = 0u;
    REQUIRE(serval_stream_decoder_copy_source_packet(sdec.get(), 2u, copied, sizeof(copied), &cgot) ==
            SERVAL_STATUS_OK);
    CHECK(cgot == 25u && std::memcmp(copied, spkts.data() + 2u * 25u, 25u) == 0);

    // Emit 2nd repair from StreamEncoder & feed to StreamDecoder -> BOTH lost pkts recover & callback fires!
    REQUIRE(serval_stream_encoder_emit_repair(senc.get(), srep1, sizeof(srep1), &shdr1) == SERVAL_STATUS_OK);
    CHECK(serval_stream_encoder_next_repair_seq(senc.get()) == 2u);
    REQUIRE(serval_stream_decoder_add_repair_packet(sdec.get(), &shdr1, srep1, sizeof(srep1)) ==
            SERVAL_STATUS_OK);
    CHECK(serval_stream_decoder_active_equation_count(sdec.get()) == 0u);
    CHECK(serval_stream_decoder_unresolved_erasure_count(sdec.get()) == 0u);
    CHECK(cb_cnt.count == 2u);
    CHECK(serval_stream_decoder_recovered_count(sdec.get()) == 2u);

    // Pop BOTH recovered packets (seqs 3 & 4) and verify exact payload bytes + live decoder stats!
    {
        serval_stream_decoder_stats_t live_st{};
        REQUIRE(serval_stream_decoder_stats(sdec.get(), &live_st) == SERVAL_STATUS_OK);
        CHECK(live_st.source_received == 6u);
        CHECK(live_st.repairs_received == 2u);
        CHECK(live_st.packets_recovered == 2u);

        uint32_t rec_mask = 0u;
        for (int r = 0; r < 2; ++r) {
            uint64_t rseq = 0u;
            uint8_t rbuf[25]{};
            size_t rgot = 0u;
            REQUIRE(serval_stream_decoder_pop_recovered(sdec.get(), &rseq, rbuf, sizeof(rbuf), &rgot) ==
                    SERVAL_STATUS_OK);
            REQUIRE(rgot == 25u && (rseq == 3u || rseq == 4u));
            const uint32_t bit = 1u << static_cast<uint32_t>(rseq - 3u);
            CHECK((rec_mask & bit) == 0u);
            rec_mask |= bit;
            CHECK(std::memcmp(rbuf, spkts.data() + static_cast<size_t>(rseq) * 25u, 25u) == 0);
        }
        CHECK(rec_mask == 0x3u);
    }

    // Advancing past window_end_exclusive clamps cleanly to window_end_exclusive (empty window)!
    CHECK(serval_stream_encoder_advance_window(senc.get(), 99u) == SERVAL_STATUS_OK);
    CHECK(serval_stream_encoder_window_start(senc.get()) == 8u);
    CHECK(serval_stream_encoder_active_window_count(senc.get()) == 0u);
    CHECK(serval_stream_encoder_emit_repair(senc.get(), srep1, sizeof(srep1), &shdr1) ==
          SERVAL_STATUS_NEED_MORE_PACKETS);

    // Valid cfg == NULL resets preserve config & num_threads == 2
    CHECK(serval_stream_encoder_reset(senc.get(), nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_stream_encoder_active_window_count(senc.get()) == 0u);
    CHECK(serval_stream_encoder_window_size(senc.get()) == 32u);
    CHECK(serval_stream_encoder_packet_bytes(senc.get()) == 25u);
    CHECK(serval_stream_encoder_num_threads(senc.get()) == 2u);
    CHECK(serval_stream_encoder_next_repair_seq(senc.get()) == 0u);

    CHECK(serval_stream_decoder_reset(sdec.get(), nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_stream_decoder_has_source_packet(sdec.get(), 2u) == 0);
    CHECK(serval_stream_decoder_window_size(sdec.get()) == 32u);
    CHECK(serval_stream_decoder_packet_bytes(sdec.get()) == 25u);
    CHECK(serval_stream_decoder_num_threads(sdec.get()) == 2u);

    CHECK(fenc.destroy_now() == SERVAL_STATUS_OK);
    CHECK(fdec.destroy_now() == SERVAL_STATUS_OK);
    CHECK(senc.destroy_now() == SERVAL_STATUS_OK);
    CHECK(sdec.destroy_now() == SERVAL_STATUS_OK);
}

// ============================================================================
// Test 4: K=1 Singleton/Set, K=3 S=5 Cross-Tier, K=4 UINT32_MAX, Padded Short-Tier,
//         Pointer-Form Batch Emit & Pointer-Form Decode (NULL Survivors)
// ============================================================================
void test_fountain_k1_odd_s_cross_tier_and_2p32() {
    // 4a. K = 1 across odd sizes {1, 3, 5, 1409}, singleton + pointer set + contiguous set + 0xFFFFFFFF!
    const size_t k1_sizes[] = {1u, 3u, 5u, 1409u};
    const uint32_t k1_ridxs[] = {0u, 254u, 255u, 65535u, 0xFFFFFFFEu};
    for (size_t s : k1_sizes) {
        std::vector<uint8_t> src(s);
        fill_pattern(src.data(), s, 700u + s);

        ScopedFountainEncoder enc;
        ScopedFountainDecoder dec;
        REQUIRE(serval_fountain_encoder_create(1u, s, nullptr, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_create(1u, s, nullptr, dec.out()) == SERVAL_STATUS_OK);

        CHECK(serval_fountain_encoder_add_source_packet(enc.get(), 0u, src.data(), s) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_finalize_source(enc.get()) == SERVAL_STATUS_OK);

        const size_t max_w = serval_fountain_max_repair_wire_bytes(s);
        REQUIRE(max_w == expected_fountain_max_wire(s));
        std::vector<uint8_t> single_rep(max_w, 0xBBu);
        size_t single_w = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), k1_ridxs[4], single_rep.data(), max_w, &single_w) ==
                SERVAL_STATUS_OK);
        REQUIRE(single_w == max_w);

        std::vector<uint8_t> rep_flat(5u * max_w, 0xCCu);
        size_t written[5]{};
        CHECK(serval_fountain_encoder_emit_repair_set_contiguous(
                  enc.get(), k1_ridxs, 5u, rep_flat.data(), rep_flat.size(), 0u, written) ==
              SERVAL_STATUS_OK);
        CHECK(written[0] == s);      // coord 1   -> Tier 8
        CHECK(written[1] == s);      // coord 255 -> Tier 8
        CHECK(written[2] == max_w);  // coord 256 -> Tier 16
        CHECK(written[3] == max_w);  // coord 65536 -> Tier 32
        CHECK(written[4] == max_w);  // coord 0xFFFFFFFF -> Tier 32
        CHECK(std::memcmp(single_rep.data(), rep_flat.data() + 4u * max_w, max_w) == 0);

        // Pointer-array emit_repair_set at K=1 matches contiguous set bit-for-bit!
        std::vector<uint8_t> rep_ptr_flat(5u * max_w, 0xDDu);
        uint8_t* ptrs[5];
        size_t caps[5];
        size_t ptr_written[5]{};
        for (uint32_t j = 0u; j < 5u; ++j) {
            ptrs[j] = rep_ptr_flat.data() + j * max_w;
            caps[j] = max_w;
        }
        CHECK(serval_fountain_encoder_emit_repair_set(
                  enc.get(), k1_ridxs, 5u, ptrs, caps, ptr_written) == SERVAL_STATUS_OK);
        for (uint32_t j = 0u; j < 5u; ++j) {
            const size_t exp_w = (j < 2u) ? s : max_w;
            REQUIRE(written[j] == exp_w);
            REQUIRE(ptr_written[j] == exp_w);
            CHECK(std::memcmp(ptrs[j], rep_flat.data() + j * max_w, exp_w) == 0);
        }

        // Decode from each single repair independently!
        for (uint32_t j = 0u; j < 5u; ++j) {
            CHECK(serval_fountain_decoder_reset(dec.get(), 1u, s, nullptr) == SERVAL_STATUS_OK);
            const uint32_t pid = serval_fountain_repair_packet_id(1u, k1_ridxs[j]);
            CHECK(serval_fountain_decoder_add_packet(
                      dec.get(), pid, rep_flat.data() + j * max_w, written[j]) == SERVAL_STATUS_OK);
            CHECK(serval_fountain_decoder_can_decode(dec.get()) == 1);
            std::vector<uint8_t> rec(s, 0u);
            CHECK(serval_fountain_decoder_decode_contiguous(dec.get(), rec.data(), rec.size(), 0u) ==
                  SERVAL_STATUS_OK);
            CHECK(std::memcmp(src.data(), rec.data(), s) == 0);
        }
    }

    // 4b. Non-degenerate K = 4, S = 13 round-trip using literal packet_id = UINT32_MAX!
    {
        const uint32_t K4 = 4u;
        const size_t S4 = 13u;
        const size_t mw4 = serval_fountain_max_repair_wire_bytes(S4);  // 16
        REQUIRE(mw4 == expected_fountain_max_wire(S4));
        std::vector<uint8_t> src4(K4 * S4);
        fill_pattern(src4.data(), src4.size(), 4444u);

        ScopedFountainEncoder enc4;
        ScopedFountainDecoder dec4;
        REQUIRE(serval_fountain_encoder_create(K4, S4, nullptr, enc4.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_create(K4, S4, nullptr, dec4.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(enc4.get(), src4.data(), src4.size(), 0u) ==
                SERVAL_STATUS_OK);

        const uint32_t max_ridx = serval_fountain_max_repair_count(K4) - 1u;  // 0xFFFFFFFB
        CHECK(serval_fountain_repair_packet_id(K4, max_ridx) == UINT32_MAX);
        uint8_t rep_max[16]{};
        size_t wmax = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc4.get(), max_ridx, rep_max, sizeof(rep_max), &wmax) ==
                SERVAL_STATUS_OK);
        REQUIRE(wmax == mw4);

        // Drop source 1; supply sources {0, 2, 3} + repair pid = UINT32_MAX!
        CHECK(serval_fountain_decoder_add_packet(dec4.get(), 0u, src4.data() + 0u * S4, S4) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_decoder_add_packet(dec4.get(), 2u, src4.data() + 2u * S4, S4) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_decoder_add_packet(dec4.get(), 3u, src4.data() + 3u * S4, S4) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_decoder_add_packet(dec4.get(), UINT32_MAX, rep_max, wmax) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_decoder_can_decode(dec4.get()) == 1);

        // Directly exercise serval_fountain_decoder_decode (pointer-array form):
        //   - NULL surviving slots {0, 2, 3} skipped cleanly; lost slot 1 recovered!
        //   - NULL lost slot 1 rejected; wrong out_count rejected; overlap rejected!
        uint8_t rec_slot1[13]{};
        uint8_t rec_slot0[13]{};
        uint8_t* null_lost[4] = {rec_slot0, nullptr, nullptr, nullptr};
        CHECK(serval_fountain_decoder_decode(dec4.get(), null_lost, K4) == SERVAL_STATUS_INVALID_ARGUMENT);
        uint8_t* ok_ptrs[4] = {nullptr, rec_slot1, nullptr, nullptr};
        CHECK(serval_fountain_decoder_decode(dec4.get(), ok_ptrs, K4 - 1u) == SERVAL_STATUS_INVALID_SIZE);
        uint8_t* ov_ptrs[4] = {rec_slot1, rec_slot1, nullptr, nullptr};
        CHECK(serval_fountain_decoder_decode(dec4.get(), ov_ptrs, K4) == SERVAL_STATUS_INVALID_ARGUMENT);

        REQUIRE(serval_fountain_decoder_decode(dec4.get(), ok_ptrs, K4) == SERVAL_STATUS_OK);
        CHECK(std::memcmp(rec_slot1, src4.data() + 1u * S4, S4) == 0);
    }

    // 4c. K = 3, S = 5 cross-tier set {251, 252, 65531, 65532} -> lengths {5, 8, 8, 8}
    const uint32_t K = 3u;
    const size_t S = 5u;
    uint8_t src3[3u * 5u];
    fill_pattern(src3, sizeof(src3), 999u);

    ScopedFountainEncoder enc;
    ScopedFountainDecoder dec;
    REQUIRE(serval_fountain_encoder_create(K, S, nullptr, enc.out()) == SERVAL_STATUS_OK);
    REQUIRE(serval_fountain_decoder_create(K, S, nullptr, dec.out()) == SERVAL_STATUS_OK);

    // Out-of-order streaming ingestion + wrong size rejection
    CHECK(serval_fountain_encoder_add_source_packet(enc.get(), 2u, src3 + 10u, 4u) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(serval_fountain_encoder_add_source_packet(enc.get(), 2u, src3 + 10u, S) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_add_source_packet(enc.get(), 0u, src3 + 0u, S) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_add_source_packet(enc.get(), 1u, src3 + 5u, S) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_added_source_count(enc.get()) == 3u);
    CHECK(serval_fountain_encoder_finalize_source(enc.get()) == SERVAL_STATUS_OK);

    // count == 0 no-ops with NULL arrays must succeed!
    CHECK(serval_fountain_encoder_emit_repair_batch(enc.get(), 0u, 0u, nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_emit_repair_batch_contiguous(enc.get(), 0u, 0u, nullptr, 0u, 0u, nullptr) ==
          SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_emit_repair_set(enc.get(), nullptr, 0u, nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_emit_repair_set_contiguous(enc.get(), nullptr, 0u, nullptr, 0u, 0u, nullptr) ==
          SERVAL_STATUS_OK);

    // Positive pointer-array serval_fountain_encoder_emit_repair_batch vs single emits (across Tier 8 -> Tier 16!)
    // Snapshot payload, lengths, and counter around short-capacity reject BEFORE reusing buffers!
    uint8_t pbatch_buf[4u * 8u];
    std::memset(pbatch_buf, 0xA7, sizeof(pbatch_buf));
    uint8_t pbatch_snap[4u * 8u];
    std::memcpy(pbatch_snap, pbatch_buf, sizeof(pbatch_snap));
    uint8_t* pbatch_ptrs[4] = {pbatch_buf, pbatch_buf + 8u, pbatch_buf + 16u, pbatch_buf + 24u};
    const size_t pbatch_caps[4] = {5u, 5u, 8u, 8u};
    const size_t pbatch_short_caps[4] = {5u, 5u, 7u, 8u};
    size_t pbatch_written[4] = {77u, 77u, 77u, 77u};
    const uint64_t pbatch_emits_before = serval_fountain_encoder_emitted_repairs(enc.get());
    CHECK(serval_fountain_encoder_emit_repair_batch(
              enc.get(), 250u, 4u, pbatch_ptrs, pbatch_short_caps, pbatch_written) ==
          SERVAL_STATUS_INVALID_SIZE);
    CHECK(std::memcmp(pbatch_buf, pbatch_snap, sizeof(pbatch_snap)) == 0);
    CHECK(pbatch_written[0] == 77u && pbatch_written[1] == 77u &&
          pbatch_written[2] == 77u && pbatch_written[3] == 77u);
    CHECK(serval_fountain_encoder_emitted_repairs(enc.get()) == pbatch_emits_before);

    REQUIRE(serval_fountain_encoder_emit_repair_batch(
                enc.get(), 250u, 4u, pbatch_ptrs, pbatch_caps, pbatch_written) == SERVAL_STATUS_OK);
    CHECK(pbatch_written[0] == 5u && pbatch_written[1] == 5u &&
          pbatch_written[2] == 8u && pbatch_written[3] == 8u);
    for (uint32_t i = 0u; i < 4u; ++i) {
        const size_t exp_w = (i < 2u) ? 5u : 8u;
        uint8_t single[8]{};
        size_t sw = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), 250u + i, single, sizeof(single), &sw) ==
                SERVAL_STATUS_OK);
        REQUIRE(pbatch_written[i] == exp_w);
        REQUIRE(sw == exp_w);
        CHECK(std::memcmp(single, pbatch_ptrs[i], exp_w) == 0);
    }

    // Pure Tier-1 batch with tight row_stride == S (5) succeeds!
    uint8_t t1_batch[4u * 5u];
    size_t t1_written[4]{};
    CHECK(serval_fountain_encoder_emit_repair_batch_contiguous(
              enc.get(), 0u, 4u, t1_batch, sizeof(t1_batch), 5u, t1_written) == SERVAL_STATUS_OK);
    CHECK(t1_written[0] == 5u && t1_written[1] == 5u && t1_written[2] == 5u && t1_written[3] == 5u);

    // Cross-tier set with tight row_stride == 5 MUST fail with INVALID_SIZE without writing ANY byte!
    const uint32_t cross_ridx[4] = {251u, 252u, 65531u, 65532u};
    uint8_t cross_buf[4u * 8u];
    std::memset(cross_buf, 0xEE, sizeof(cross_buf));
    uint8_t cross_snap[4u * 8u];
    std::memcpy(cross_snap, cross_buf, sizeof(cross_snap));
    size_t cross_written[4] = {99u, 99u, 99u, 99u};
    const uint64_t emitted_before = serval_fountain_encoder_emitted_repairs(enc.get());
    CHECK(serval_fountain_encoder_emit_repair_set_contiguous(
              enc.get(), cross_ridx, 4u, cross_buf, 4u * 5u, 5u, cross_written) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(std::memcmp(cross_buf, cross_snap, sizeof(cross_buf)) == 0);
    CHECK(cross_written[0] == 99u && cross_written[1] == 99u &&
          cross_written[2] == 99u && cross_written[3] == 99u);
    CHECK(serval_fountain_encoder_emitted_repairs(enc.get()) == emitted_before);

    // Same cross-tier set with row_stride == 0 (-> 8) succeeds with {5, 8, 8, 8}
    CHECK(serval_fountain_encoder_emit_repair_set_contiguous(
              enc.get(), cross_ridx, 4u, cross_buf, sizeof(cross_buf), 0u, cross_written) == SERVAL_STATUS_OK);
    CHECK(cross_written[0] == 5u && cross_written[1] == 8u &&
          cross_written[2] == 8u && cross_written[3] == 8u);

    // Verify padded short-tier admission (Source & Tier-8 padded to align_up(5,4)=8 with 0xFF slack!)
    uint8_t padded_src0[8];
    std::memcpy(padded_src0, src3, 5u);
    padded_src0[5] = 0xFFu;
    padded_src0[6] = 0xFFu;
    padded_src0[7] = 0xFFu;

    uint8_t padded_t1[8];
    std::memcpy(padded_t1, cross_buf + 0u, 5u);
    padded_t1[5] = 0xFFu;
    padded_t1[6] = 0xFFu;
    padded_t1[7] = 0xFFu;

    CHECK(serval_fountain_decoder_add_packet(dec.get(), 0u, padded_src0, 8u) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_add_packet(dec.get(), 0u, padded_src0, 8u) == SERVAL_STATUS_DUPLICATE_PACKET);
    CHECK(serval_fountain_decoder_add_packet(dec.get(), K + 251u, padded_t1, 8u) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_add_packet(dec.get(), K + 65532u, cross_buf + 3u * 8u, 5u) ==
          SERVAL_STATUS_INVALID_SIZE);  // Tier-32 MUST be 8 bytes, never 5!
    CHECK(serval_fountain_decoder_add_packet(dec.get(), K + 65532u, cross_buf + 3u * 8u, 8u) ==
          SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_received_count(dec.get()) == 3u);
    CHECK(serval_fountain_decoder_can_decode(dec.get()) == 1);

    uint8_t rec3[3u * 5u]{};
    CHECK(serval_fountain_decoder_decode_contiguous(dec.get(), rec3, sizeof(rec3), 0u) == SERVAL_STATUS_OK);
    CHECK(std::memcmp(src3, rec3, sizeof(src3)) == 0);
    {
        serval_fountain_decode_stats_t dec3_st;
        std::memset(&dec3_st, 0xAA, sizeof(dec3_st));
        REQUIRE(serval_fountain_decoder_last_stats(dec.get(), &dec3_st) == SERVAL_STATUS_OK);
        CHECK(dec3_st.regime != SERVAL_FOUNTAIN_REGIME_NONE);
        CHECK(dec3_st.active_tier == SERVAL_TIER_32);
        CHECK(dec3_st.k == K);
        CHECK(dec3_st.domain_t == 4u);
        CHECK(dec3_st.lost_source_count == 2u);
        CHECK(dec3_st.repair_used_count == 2u);
        CHECK(dec3_st.max_coord == 4u + 65532u);
        CHECK(dec3_st.reserved == 0u);
    }

    // Also test decode_block_contiguous with padded short-tier lengths!
    const uint32_t blk_ids[3] = {0u, K + 251u, K + 65532u};
    uint8_t blk_in[3u * 8u];
    std::memcpy(blk_in + 0u, padded_src0, 8u);
    std::memcpy(blk_in + 8u, padded_t1, 8u);
    std::memcpy(blk_in + 16u, cross_buf + 3u * 8u, 8u);
    const size_t blk_lens[3] = {8u, 8u, 8u};
    std::memset(rec3, 0, sizeof(rec3));
    CHECK(serval_fountain_decoder_decode_block_contiguous(
              dec.get(), blk_ids, blk_in, sizeof(blk_in), 8u, blk_lens, 3u, rec3, sizeof(rec3), 0u) ==
          SERVAL_STATUS_OK);
    CHECK(std::memcmp(src3, rec3, sizeof(src3)) == 0);
}

// ============================================================================
// Test 5: Post-decode_block Clean-On-Error, Reuse & Typed Overlap Rejection
// ============================================================================
void test_decode_block_reuse_and_overlap_checks() {
    const uint32_t K = 8u;
    const size_t S = 37u;
    const size_t max_w = serval_fountain_max_repair_wire_bytes(S);  // 40
    REQUIRE(max_w == expected_fountain_max_wire(S));

    std::vector<uint8_t> src(K * S);
    fill_pattern(src.data(), src.size(), 1234u);

    ScopedFountainEncoder enc;
    ScopedFountainDecoder dec;
    REQUIRE(serval_fountain_encoder_create(K, S, nullptr, enc.out()) == SERVAL_STATUS_OK);
    REQUIRE(serval_fountain_decoder_create(K, S, nullptr, dec.out()) == SERVAL_STATUS_OK);

    // Read/read overlap in encode_block is ALLOWED (duplicate source rows); verify repair oracle
    // from pointer-form encode_block BEFORE resetting!
    const uint8_t* dup_src_ptrs[8];
    for (uint32_t i = 0u; i < K; ++i) {
        dup_src_ptrs[i] = src.data();
    }
    REQUIRE(serval_fountain_encoder_encode_block(enc.get(), dup_src_ptrs, K) == SERVAL_STATUS_OK);
    {
        uint8_t dup_rep[40]{};
        size_t dup_w = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), 0u, dup_rep, sizeof(dup_rep), &dup_w) ==
                SERVAL_STATUS_OK);
        REQUIRE(dup_w == S);
        ScopedFountainDecoder dup_dec;
        REQUIRE(serval_fountain_decoder_create(K, S, nullptr, dup_dec.out()) == SERVAL_STATUS_OK);
        for (uint32_t i = 1u; i < K; ++i) {
            REQUIRE(serval_fountain_decoder_add_packet(dup_dec.get(), i, src.data(), S) ==
                    SERVAL_STATUS_OK);
        }
        REQUIRE(serval_fountain_decoder_add_packet(dup_dec.get(), K, dup_rep, dup_w) ==
                SERVAL_STATUS_OK);
        std::vector<uint8_t> dup_rec(K * S, 0u);
        REQUIRE(serval_fountain_decoder_decode_contiguous(dup_dec.get(), dup_rec.data(), dup_rec.size(), 0u) ==
                SERVAL_STATUS_OK);
        for (uint32_t i = 0u; i < K; ++i) {
            CHECK(std::memcmp(dup_rec.data() + i * S, src.data(), S) == 0);
        }
    }
    // Also verify distinct-row pointer-form encode_block recovers ALL distinct rows (catches row-0 repeat)!
    REQUIRE(serval_fountain_encoder_reset(enc.get(), K, S, nullptr) == SERVAL_STATUS_OK);
    const uint8_t* distinct_src_ptrs[8];
    for (uint32_t i = 0u; i < K; ++i) {
        distinct_src_ptrs[i] = src.data() + i * S;
    }
    REQUIRE(serval_fountain_encoder_encode_block(enc.get(), distinct_src_ptrs, K) == SERVAL_STATUS_OK);
    {
        uint8_t dist_rep[40]{};
        size_t dist_w = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), 0u, dist_rep, sizeof(dist_rep), &dist_w) ==
                SERVAL_STATUS_OK);
        REQUIRE(dist_w == S);
        ScopedFountainDecoder dist_dec;
        REQUIRE(serval_fountain_decoder_create(K, S, nullptr, dist_dec.out()) == SERVAL_STATUS_OK);
        for (uint32_t i = 1u; i < K; ++i) {
            REQUIRE(serval_fountain_decoder_add_packet(dist_dec.get(), i, src.data() + i * S, S) ==
                    SERVAL_STATUS_OK);
        }
        REQUIRE(serval_fountain_decoder_add_packet(dist_dec.get(), K, dist_rep, dist_w) ==
                SERVAL_STATUS_OK);
        std::vector<uint8_t> dist_rec(K * S, 0u);
        REQUIRE(serval_fountain_decoder_decode_contiguous(dist_dec.get(), dist_rec.data(), dist_rec.size(), 0u) ==
                SERVAL_STATUS_OK);
        CHECK(std::memcmp(dist_rec.data(), src.data(), src.size()) == 0);
    }
    REQUIRE(serval_fountain_encoder_reset(enc.get(), K, S, nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_encoder_encode_block_contiguous(enc.get(), src.data(), src.size(), 0u) ==
          SERVAL_STATUS_OK);

    // Properly aligned/typed backing storage for isolated overlap tests!
    alignas(64) size_t typed_caps_storage[32]{};
    alignas(64) uint32_t typed_idx_storage[32]{};
    alignas(64) uint8_t* typed_ptrs_storage[32]{};

    std::vector<uint8_t> rep_flat(K * max_w, 0xA5u);
    uint8_t* rep_ptrs[8];
    size_t rep_caps[8];
    size_t rep_written[8];
    for (uint32_t i = 0u; i < K; ++i) {
        rep_ptrs[i] = rep_flat.data() + i * max_w;
        rep_caps[i] = max_w;
        rep_written[i] = 55u + i;
    }

    // Isolated overlap rejections on encoder emit: verify payload, lengths, aliased metadata,
    // AND emission counter are unchanged IMMEDIATELY after EVERY individual rejection!
    const uint64_t enc_emits0 = serval_fountain_encoder_emitted_repairs(enc.get());
    std::fill(std::begin(typed_caps_storage), std::end(typed_caps_storage), max_w);
    typed_ptrs_storage[0] = reinterpret_cast<uint8_t*>(typed_ptrs_storage);
    typed_ptrs_storage[1] = rep_ptrs[1];
    typed_idx_storage[0] = 0u;
    typed_idx_storage[1] = 1u;

    const std::vector<uint8_t> rep_flat_snap = rep_flat;
    size_t rep_caps_snap[8];
    std::memcpy(rep_caps_snap, rep_caps, sizeof(rep_caps_snap));
    size_t rep_written_snap[8];
    std::memcpy(rep_written_snap, rep_written, sizeof(rep_written_snap));
    size_t typed_caps_snap[32];
    std::memcpy(typed_caps_snap, typed_caps_storage, sizeof(typed_caps_snap));
    uint8_t* typed_ptrs_snap[32];
    std::memcpy(typed_ptrs_snap, typed_ptrs_storage, sizeof(typed_ptrs_snap));
    uint32_t typed_idx_snap[32];
    std::memcpy(typed_idx_snap, typed_idx_storage, sizeof(typed_idx_snap));

    auto check_fountain_emit_unchanged = [&]() {
        CHECK(std::memcmp(rep_flat.data(), rep_flat_snap.data(), rep_flat_snap.size()) == 0);
        CHECK(std::memcmp(rep_caps, rep_caps_snap, sizeof(rep_caps_snap)) == 0);
        CHECK(std::memcmp(rep_written, rep_written_snap, sizeof(rep_written_snap)) == 0);
        CHECK(std::memcmp(typed_caps_storage, typed_caps_snap, sizeof(typed_caps_snap)) == 0);
        CHECK(std::memcmp(typed_ptrs_storage, typed_ptrs_snap, sizeof(typed_ptrs_snap)) == 0);
        CHECK(std::memcmp(typed_idx_storage, typed_idx_snap, sizeof(typed_idx_snap)) == 0);
        CHECK(serval_fountain_encoder_emitted_repairs(enc.get()) == enc_emits0);
    };

    uint8_t* cap_byte_view = reinterpret_cast<uint8_t*>(typed_caps_storage);
    CHECK(serval_fountain_encoder_emit_repair(
              enc.get(), 0u, cap_byte_view, max_w, &typed_caps_storage[0]) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    check_fountain_emit_unchanged();

    // out_written_lens == out_caps
    CHECK(serval_fountain_encoder_emit_repair_batch(
              enc.get(), 0u, 4u, rep_ptrs, rep_caps, rep_caps) == SERVAL_STATUS_INVALID_ARGUMENT);
    check_fountain_emit_unchanged();

    // payload overlaps out_caps
    uint8_t* cap_ov_ptrs[4] = {cap_byte_view, rep_ptrs[1], rep_ptrs[2], rep_ptrs[3]};
    CHECK(serval_fountain_encoder_emit_repair_batch(
              enc.get(), 0u, 4u, cap_ov_ptrs, typed_caps_storage, rep_written) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    check_fountain_emit_unchanged();

    // payload overlaps out_ptrs pointer table itself!
    CHECK(serval_fountain_encoder_emit_repair_batch(
              enc.get(), 0u, 2u, typed_ptrs_storage, rep_caps, rep_written) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    check_fountain_emit_unchanged();

    // Duplicate / partially overlapping output buffers
    uint8_t* bad_out_ptrs[4] = {rep_ptrs[0], rep_ptrs[0] + 4u, rep_ptrs[2], rep_ptrs[3]};
    CHECK(serval_fountain_encoder_emit_repair_batch(
              enc.get(), 0u, 4u, bad_out_ptrs, rep_caps, rep_written) == SERVAL_STATUS_INVALID_ARGUMENT);
    check_fountain_emit_unchanged();

    // repair_indices overlapping output buffer (typed uint32_t backing -> byte view!)
    uint8_t* idx_ov_ptrs[2] = {reinterpret_cast<uint8_t*>(typed_idx_storage), rep_ptrs[1]};
    CHECK(serval_fountain_encoder_emit_repair_set(
              enc.get(), typed_idx_storage, 2u, idx_ov_ptrs, rep_caps, rep_written) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    check_fountain_emit_unchanged();

    // Valid batch emit (4 Tier-1 + 4 Tier-2)
    const uint32_t ridxs[8] = {0u, 1u, 2u, 3u, 250u, 251u, 252u, 253u};
    REQUIRE(serval_fountain_encoder_emit_repair_set(
                enc.get(), ridxs, K, rep_ptrs, rep_caps, rep_written) == SERVAL_STATUS_OK);
    for (uint32_t i = 0u; i < 8u; ++i) {
        REQUIRE(rep_written[i] == ((i < 4u) ? S : max_w));
    }

    // Prepare 10 packets (> K!) to test packet_count > K interval sizing + decode_block
    alignas(64) uint32_t pids[32]{};
    alignas(64) size_t in_lens[32]{};
    const uint8_t* in_ptrs[10]{};
    pids[0] = 0u; in_ptrs[0] = src.data() + 0u * S; in_lens[0] = S;
    pids[1] = 2u; in_ptrs[1] = src.data() + 2u * S; in_lens[1] = S;
    for (uint32_t i = 0u; i < 8u; ++i) {
        pids[2u + i] = serval_fountain_repair_packet_id(K, ridxs[i]);
        in_ptrs[2u + i] = rep_ptrs[i];
        in_lens[2u + i] = rep_written[i];
    }

    std::vector<uint8_t> out_flat(K * S, 0xCCu);
    uint8_t* out_ptrs[8];
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_flat.data() + i * S;
    }

    // 1. Valid pointer-form decode_block -> success leaves decoder reusable (can_decode() == 1)!
    REQUIRE(serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, in_lens, 10u, out_ptrs, K) ==
            SERVAL_STATUS_OK);
    CHECK(std::memcmp(src.data(), out_flat.data(), src.size()) == 0);
    CHECK(serval_fountain_decoder_can_decode(dec.get()) == 1);
    CHECK(serval_fountain_decoder_received_count(dec.get()) >= K);
    {
        serval_fountain_decode_stats_t dec5_st;
        std::memset(&dec5_st, 0xAA, sizeof(dec5_st));
        REQUIRE(serval_fountain_decoder_last_stats(dec.get(), &dec5_st) == SERVAL_STATUS_OK);
        CHECK(dec5_st.regime != SERVAL_FOUNTAIN_REGIME_NONE);
        CHECK(dec5_st.k == K);
        CHECK(dec5_st.domain_t == K);
        CHECK(dec5_st.lost_source_count == 6u);
        CHECK(dec5_st.repair_used_count == 6u);
        CHECK(dec5_st.reserved == 0u);
    }
    std::vector<uint8_t> out_again(K * S, 0u);
    CHECK(serval_fountain_decoder_decode_contiguous(dec.get(), out_again.data(), out_again.size(), 0u) ==
          SERVAL_STATUS_OK);
    CHECK(std::memcmp(src.data(), out_again.data(), src.size()) == 0);

    // 2. Starting from a POPULATED/DECODED decoder, EVERY preflight error on BOTH
    //    decode_block and decode_block_contiguous MUST reset cleanly to an empty decoder!
    auto repopulate_decoder = [&]() -> bool {
        return serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, in_lens, 10u, out_ptrs, K) ==
                   SERVAL_STATUS_OK &&
               serval_fountain_decoder_can_decode(dec.get()) == 1;
    };

    // 2a. Pointer-form preflight errors (each preceded by repopulate_decoder!)
    // - packet_count == 0 -> NEED_MORE_PACKETS + clean empty decoder!
    REQUIRE(repopulate_decoder());
    CHECK(serval_fountain_decoder_decode_block(dec.get(), nullptr, nullptr, nullptr, 0u, nullptr, 0u) ==
          SERVAL_STATUS_NEED_MORE_PACKETS);
    check_empty_fountain_decoder(dec.get(), K);

    // - bad out_count -> INVALID_SIZE + clean empty decoder!
    REQUIRE(repopulate_decoder());
    CHECK(serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, in_lens, 10u, out_ptrs, K - 1u) ==
          SERVAL_STATUS_INVALID_SIZE);
    check_empty_fountain_decoder(dec.get(), K);

    // - bad packet length -> INVALID_SIZE + clean empty decoder!
    REQUIRE(repopulate_decoder());
    size_t bad_lens[10];
    std::memcpy(bad_lens, in_lens, sizeof(bad_lens));
    bad_lens[9] = S - 1u;
    CHECK(serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, bad_lens, 10u, out_ptrs, K) ==
          SERVAL_STATUS_INVALID_SIZE);
    check_empty_fountain_decoder(dec.get(), K);

    // - output vs output overlap -> INVALID_ARGUMENT + clean empty decoder + zero output mutation!
    REQUIRE(repopulate_decoder());
    std::fill(out_flat.begin(), out_flat.end(), 0x5Au);
    const std::vector<uint8_t> out_snap = out_flat;
    uint8_t* dup_out_ptrs[8];
    for (uint32_t i = 0u; i < K; ++i) dup_out_ptrs[i] = out_ptrs[i];
    dup_out_ptrs[1] = out_ptrs[0] + 1u;
    CHECK(serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, in_lens, 10u, dup_out_ptrs, K) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(out_flat == out_snap);
    check_empty_fountain_decoder(dec.get(), K);

    // - output aliases input AT INDEX >= K (index 9 > K=8! Proves validator inspects past K!)
    REQUIRE(repopulate_decoder());
    dup_out_ptrs[1] = out_ptrs[1];
    dup_out_ptrs[0] = const_cast<uint8_t*>(in_ptrs[9]);
    CHECK(serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, in_lens, 10u, dup_out_ptrs, K) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    check_empty_fountain_decoder(dec.get(), K);

    // - output aliases packet_ids metadata (typed uint32_t[32] -> byte view)
    REQUIRE(repopulate_decoder());
    dup_out_ptrs[0] = reinterpret_cast<uint8_t*>(pids);
    CHECK(serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, in_lens, 10u, dup_out_ptrs, K) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    check_empty_fountain_decoder(dec.get(), K);

    // - output aliases packet_lens metadata (typed size_t[32] -> byte view)
    REQUIRE(repopulate_decoder());
    dup_out_ptrs[0] = reinterpret_cast<uint8_t*>(in_lens);
    CHECK(serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, in_lens, 10u, dup_out_ptrs, K) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    check_empty_fountain_decoder(dec.get(), K);

    // - late failure (NeedMorePackets) -> clean empty decoder!
    REQUIRE(repopulate_decoder());
    CHECK(serval_fountain_decoder_decode_block(dec.get(), pids, in_ptrs, in_lens, 3u, out_ptrs, K) ==
          SERVAL_STATUS_NEED_MORE_PACKETS);
    check_empty_fountain_decoder(dec.get(), K);

    // 2b. Contiguous decode_block_contiguous: success (incl. packet_lens == NULL!),
    //     early preflight failures from populated state, late failure, and full reuse!
    std::vector<uint8_t> contig_out(K * S, 0u);
    REQUIRE(serval_fountain_decoder_decode_block_contiguous(
                dec.get(), pids + 2u, rep_flat.data(), rep_flat.size(), max_w, nullptr, 8u,
                contig_out.data(), contig_out.size(), 0u) == SERVAL_STATUS_OK);
    CHECK(std::memcmp(src.data(), contig_out.data(), src.size()) == 0);
    CHECK(serval_fountain_decoder_can_decode(dec.get()) == 1);

    // Contiguous packet_count == 0 from populated state -> NEED_MORE_PACKETS + clean empty decoder!
    CHECK(serval_fountain_decoder_decode_block_contiguous(
              dec.get(), nullptr, nullptr, 0u, 0u, nullptr, 0u, nullptr, 0u, 0u) ==
          SERVAL_STATUS_NEED_MORE_PACKETS);
    check_empty_fountain_decoder(dec.get(), K);

    // Repopulate via contiguous, then trigger short out_bytes -> clean empty decoder!
    REQUIRE(serval_fountain_decoder_decode_block_contiguous(
                dec.get(), pids + 2u, rep_flat.data(), rep_flat.size(), max_w, in_lens + 2u, 8u,
                contig_out.data(), contig_out.size(), 0u) == SERVAL_STATUS_OK);
    CHECK(serval_fountain_decoder_decode_block_contiguous(
              dec.get(), pids + 2u, rep_flat.data(), rep_flat.size(), max_w, in_lens + 2u, 8u,
              contig_out.data(), K * S - 1u, 0u) == SERVAL_STATUS_INVALID_SIZE);
    check_empty_fountain_decoder(dec.get(), K);

    // Repopulate via contiguous, then trigger input/output overlap -> clean empty decoder!
    REQUIRE(serval_fountain_decoder_decode_block_contiguous(
                dec.get(), pids + 2u, rep_flat.data(), rep_flat.size(), max_w, in_lens + 2u, 8u,
                contig_out.data(), contig_out.size(), 0u) == SERVAL_STATUS_OK);
    const std::vector<uint8_t> rep_snap = rep_flat;
    CHECK(serval_fountain_decoder_decode_block_contiguous(
              dec.get(), pids + 2u, rep_flat.data(), rep_flat.size(), max_w, in_lens + 2u, 8u,
              rep_flat.data() + 16u, K * S, 0u) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(rep_flat == rep_snap);
    check_empty_fountain_decoder(dec.get(), K);

    // Repopulate via contiguous, then trigger duplicate-packet late failure -> clean empty decoder!
    REQUIRE(serval_fountain_decoder_decode_block_contiguous(
                dec.get(), pids + 2u, rep_flat.data(), rep_flat.size(), max_w, in_lens + 2u, 8u,
                contig_out.data(), contig_out.size(), 0u) == SERVAL_STATUS_OK);
    uint32_t dup_ids[8];
    std::memcpy(dup_ids, pids + 2u, sizeof(dup_ids));
    dup_ids[1] = dup_ids[0];
    CHECK(serval_fountain_decoder_decode_block_contiguous(
              dec.get(), dup_ids, rep_flat.data(), rep_flat.size(), max_w, in_lens + 2u, 8u,
              contig_out.data(), contig_out.size(), 0u) == SERVAL_STATUS_DUPLICATE_PACKET);
    check_empty_fountain_decoder(dec.get(), K);

    // Reuse clean decoder incrementally via add_packet + decode!
    for (uint32_t i = 0u; i < K; ++i) {
        CHECK(serval_fountain_decoder_add_packet(dec.get(), pids[2u + i], in_ptrs[2u + i], in_lens[2u + i]) ==
              SERVAL_STATUS_OK);
    }
    std::fill(out_again.begin(), out_again.end(), 0u);
    CHECK(serval_fountain_decoder_decode_contiguous(dec.get(), out_again.data(), out_again.size(), 0u) ==
          SERVAL_STATUS_OK);
    CHECK(std::memcmp(src.data(), out_again.data(), src.size()) == 0);
}

// ============================================================================
// Test 6: Mode 2 Pointer-Array Batch, Callback Re-Entrancy (Valid Args),
//         Pristine vs Forged Pair, and True Bounded FIFO Eviction (> Ring Cap)
// ============================================================================
struct CallbackAuditCtx {
    serval_stream_decoder_t* dec = nullptr;
    const uint8_t* truth = nullptr;
    size_t truth_count = 0u;
    size_t packet_bytes = 0u;
    uint64_t lost_begin = 20u;
    uint64_t lost_end = 24u;
    // Valid prepared probe inputs proven to succeed on a sibling decoder outside callback!
    uint64_t valid_src_seq = 0u;
    const uint8_t* valid_src_data = nullptr;
    serval_stream_repair_header_t valid_rep_hdr{};
    const uint8_t* valid_rep_data = nullptr;
    size_t valid_rep_bytes = 0u;
    uint32_t callbacks = 0u;
    bool unregister_after_first = false;
    bool all_guards_ok = true;
};

void SERVAL_CALL audit_recover_cb(void* raw_ctx,
                                  uint64_t seq,
                                  const uint8_t* data,
                                  size_t packet_bytes) {
    auto* ctx = static_cast<CallbackAuditCtx*>(raw_ctx);
    ++ctx->callbacks;
    if (data == nullptr || packet_bytes != ctx->packet_bytes ||
        seq < ctx->lost_begin || seq >= ctx->lost_end || seq >= ctx->truth_count) {
        ctx->all_guards_ok = false;
        return;  // Do NOT dereference invalid data or accept non-lost/out-of-range seq!
    }
    if (std::memcmp(data, ctx->truth + static_cast<size_t>(seq) * packet_bytes, packet_bytes) != 0) {
        ctx->all_guards_ok = false;
        return;  // Abort probes immediately on payload mismatch!
    }

    // Mutating operations and destroy MUST be rejected during callback WITHOUT freeing!
    if (serval_stream_decoder_destroy(ctx->dec) != SERVAL_STATUS_INVALID_ARGUMENT) {
        std::fprintf(stderr, "FATAL: serval_stream_decoder_destroy succeeded inside on_recover!\n");
        std::abort();  // Never return into C trampoline or double-free via ScopedHandle!
    }
    if (serval_stream_decoder_reset(ctx->dec, nullptr, nullptr, nullptr) != SERVAL_STATUS_INVALID_ARGUMENT) {
        ctx->all_guards_ok = false;
    }
    // Every add_* probe uses 100% VALID arguments proven to succeed outside callback!
    if (serval_stream_decoder_add_source_packet(
            ctx->dec, ctx->valid_src_seq, ctx->valid_src_data, ctx->packet_bytes) !=
        SERVAL_STATUS_INVALID_ARGUMENT) {
        ctx->all_guards_ok = false;
    }
    if (serval_stream_decoder_add_repair_packet(
            ctx->dec, &ctx->valid_rep_hdr, ctx->valid_rep_data, ctx->valid_rep_bytes) !=
        SERVAL_STATUS_INVALID_ARGUMENT) {
        ctx->all_guards_ok = false;
    }
    const uint8_t* rep_ptr_arr[1] = {ctx->valid_rep_data};
    const size_t rep_len_arr[1] = {ctx->valid_rep_bytes};
    if (serval_stream_decoder_add_repair_batch(
            ctx->dec, &ctx->valid_rep_hdr, rep_ptr_arr, rep_len_arr, 1u) !=
        SERVAL_STATUS_INVALID_ARGUMENT) {
        ctx->all_guards_ok = false;
    }
    if (serval_stream_decoder_add_repair_batch_contiguous(
            ctx->dec, &ctx->valid_rep_hdr, ctx->valid_rep_data, ctx->valid_rep_bytes, 0u, 1u) !=
        SERVAL_STATUS_INVALID_ARGUMENT) {
        ctx->all_guards_ok = false;
    }
    uint64_t pop_seq = 0u;
    uint8_t tmp[64]{};
    size_t got = 0u;
    if (serval_stream_decoder_pop_recovered(ctx->dec, &pop_seq, tmp, sizeof(tmp), &got) !=
        SERVAL_STATUS_INVALID_ARGUMENT) {
        ctx->all_guards_ok = false;
    }

    // Read-only getters + copy_source_packet + set_recover_callback MUST be allowed!
    if (serval_stream_decoder_packet_bytes(ctx->dec) != packet_bytes) {
        ctx->all_guards_ok = false;
    }
    if (serval_stream_decoder_copy_source_packet(ctx->dec, seq, tmp, sizeof(tmp), &got) != SERVAL_STATUS_OK ||
        got != packet_bytes || std::memcmp(tmp, data, packet_bytes) != 0) {
        ctx->all_guards_ok = false;
    }

    if (ctx->unregister_after_first) {
        if (serval_stream_decoder_set_recover_callback(ctx->dec, nullptr, nullptr) != SERVAL_STATUS_OK) {
            ctx->all_guards_ok = false;
        }
    }
}

void test_stream_poll_eviction_and_callbacks() {
    // 6a. Pointer-array emit_repair_batch & add_repair_batch + callback re-entrancy (valid probes!)
    //     + pristine vs tampered forged-repair pair + non-destructive FIFO checks
    {
        serval_stream_config_t cfg{};
        serval_stream_config_default(&cfg);
        cfg.window_size = 64u;
        cfg.packet_bytes = 37u;
        cfg.parity_field = SERVAL_STREAM_PARITY_GF32;
        cfg.chunk_schedule = SERVAL_STREAM_CHUNK_DYADIC_RAMP;
        cfg.key_seed = 77u;

        const size_t S = cfg.packet_bytes;
        const size_t wire = serval_stream_repair_wire_bytes(S, cfg.parity_field);
        REQUIRE(wire == expected_stream_wire(S, cfg.parity_field));
        REQUIRE(wire == 40u);

        const size_t kNumPkts = 64u;
        std::vector<uint8_t> truth(kNumPkts * S);
        fill_pattern(truth.data(), truth.size(), 4242u);

        // Declare cb_ctx BEFORE dec so context outlives registered decoder on any exit!
        CallbackAuditCtx cb_ctx{};
        cb_ctx.truth = truth.data();
        cb_ctx.truth_count = kNumPkts;
        cb_ctx.packet_bytes = S;
        cb_ctx.lost_begin = 20u;
        cb_ctx.lost_end = 24u;
        cb_ctx.unregister_after_first = true;

        ScopedStreamEncoder enc;
        ScopedStreamEncoder enc_single;
        ScopedStreamDecoder dec;
        ScopedStreamDecoder dec_ptr;
        ScopedStreamDecoder dec_probe;
        ScopedStreamDecoder dec_probe_batch;
        ScopedStreamDecoder dec_probe_contig;

        REQUIRE(serval_stream_encoder_create(&cfg, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_create(&cfg, enc_single.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, &audit_recover_cb, &cb_ctx, dec.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec_ptr.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec_probe.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec_probe_batch.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec_probe_contig.out()) == SERVAL_STATUS_OK);
        cb_ctx.dec = dec.get();

        // Drop 4 packets [20..23]
        for (uint64_t seq = 0u; seq < 40u; ++seq) {
            const uint8_t* p = truth.data() + static_cast<size_t>(seq) * S;
            CHECK(serval_stream_encoder_add_source_packet(enc.get(), seq, p, S) == SERVAL_STATUS_OK);
            CHECK(serval_stream_encoder_add_source_packet(enc_single.get(), seq, p, S) == SERVAL_STATUS_OK);
            if (seq < 20u || seq >= 24u) {
                CHECK(serval_stream_decoder_add_source_packet(dec.get(), seq, p, S) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_add_source_packet(dec_ptr.get(), seq, p, S) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_add_source_packet(dec_probe.get(), seq, p, S) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_add_source_packet(dec_probe_batch.get(), seq, p, S) == SERVAL_STATUS_OK);
                CHECK(serval_stream_decoder_add_source_packet(dec_probe_contig.get(), seq, p, S) == SERVAL_STATUS_OK);
            }
        }
        CHECK(serval_stream_decoder_has_source_packet(dec.get(), 20u) == 0);
        uint8_t tmp[64]{};
        size_t got = 99u;
        CHECK(serval_stream_decoder_copy_source_packet(dec.get(), 20u, tmp, S, &got) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);
        CHECK(got == 0u);

        // Emit 1 extra valid repair first to serve as the valid callback re-entrancy probe!
        uint8_t probe_rep[40]{};
        serval_stream_repair_header_t probe_hdr{};
        REQUIRE(serval_stream_encoder_emit_repair(enc.get(), probe_rep, sizeof(probe_rep), &probe_hdr) ==
                SERVAL_STATUS_OK);
        {
            uint8_t probe_rep_s[40]{};
            serval_stream_repair_header_t probe_hdr_s{};
            REQUIRE(serval_stream_encoder_emit_repair(enc_single.get(), probe_rep_s, sizeof(probe_rep_s), &probe_hdr_s) ==
                    SERVAL_STATUS_OK);
        }
        cb_ctx.valid_src_seq = 40u;
        cb_ctx.valid_src_data = truth.data() + 40u * S;
        cb_ctx.valid_rep_hdr = probe_hdr;
        cb_ctx.valid_rep_data = probe_rep;
        cb_ctx.valid_rep_bytes = wire;

        // Prove ALL THREE probe forms (single, 1-row pointer batch, 1-row contiguous batch)
        // SUCCEED on identically populated sibling decoders outside callback!
        CHECK(serval_stream_decoder_add_source_packet(
                  dec_probe.get(), cb_ctx.valid_src_seq, cb_ctx.valid_src_data, S) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_add_repair_packet(
                  dec_probe.get(), &cb_ctx.valid_rep_hdr, cb_ctx.valid_rep_data, cb_ctx.valid_rep_bytes) ==
              SERVAL_STATUS_OK);
        const uint8_t* probe_batch_ptrs[1] = {cb_ctx.valid_rep_data};
        const size_t probe_batch_lens[1] = {cb_ctx.valid_rep_bytes};
        CHECK(serval_stream_decoder_add_repair_batch(
                  dec_probe_batch.get(), &cb_ctx.valid_rep_hdr, probe_batch_ptrs, probe_batch_lens, 1u) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_add_repair_batch_contiguous(
                  dec_probe_contig.get(), &cb_ctx.valid_rep_hdr, cb_ctx.valid_rep_data,
                  cb_ctx.valid_rep_bytes, 0u, 1u) == SERVAL_STATUS_OK);

        // Typed overlap rejections on stream_encoder_emit_repair & emit_repair_batch
        // (fill hdr_ov_storage with non-zero bytes so zeroing on error is caught!)
        alignas(64) serval_stream_repair_header_t hdr_ov_storage[8];
        std::memset(hdr_ov_storage, 0x5A, sizeof(hdr_ov_storage));
        alignas(64) size_t caps_ov_storage[16]{};
        alignas(64) uint8_t* ptrs_ov_storage[16]{};
        for (size_t i = 0u; i < 16u; ++i) caps_ov_storage[i] = wire;
        uint8_t rep_buf[4u * 40u];
        std::memset(rep_buf, 0xD4, sizeof(rep_buf));
        uint8_t* rep_ptrs[4] = {rep_buf, rep_buf + 40u, rep_buf + 80u, rep_buf + 120u};
        const size_t rep_caps[4] = {wire, wire, wire, wire};
        const size_t short_caps[4] = {wire, wire, wire - 1u, wire};
        serval_stream_repair_header_t hdrs[4]{};
        for (size_t i = 0u; i < 4u; ++i) hdrs[i].repair_seq = 0xDEADBEEFULL + i;

        const uint64_t next_seq_before = serval_stream_encoder_next_repair_seq(enc.get());
        ptrs_ov_storage[0] = reinterpret_cast<uint8_t*>(ptrs_ov_storage);
        ptrs_ov_storage[1] = rep_ptrs[1];

        uint8_t rep_buf_snap[sizeof(rep_buf)];
        std::memcpy(rep_buf_snap, rep_buf, sizeof(rep_buf_snap));
        serval_stream_repair_header_t hdrs_snap[4];
        std::memcpy(hdrs_snap, hdrs, sizeof(hdrs_snap));
        serval_stream_repair_header_t hdr_ov_snap[8];
        std::memcpy(hdr_ov_snap, hdr_ov_storage, sizeof(hdr_ov_snap));
        size_t caps_ov_snap[16];
        std::memcpy(caps_ov_snap, caps_ov_storage, sizeof(caps_ov_snap));
        uint8_t* ptrs_ov_snap[16];
        std::memcpy(ptrs_ov_snap, ptrs_ov_storage, sizeof(ptrs_ov_snap));

        auto check_stream_emit_unchanged = [&]() {
            CHECK(std::memcmp(rep_buf, rep_buf_snap, sizeof(rep_buf_snap)) == 0);
            CHECK(std::memcmp(hdrs, hdrs_snap, sizeof(hdrs_snap)) == 0);
            CHECK(std::memcmp(hdr_ov_storage, hdr_ov_snap, sizeof(hdr_ov_snap)) == 0);
            CHECK(std::memcmp(caps_ov_storage, caps_ov_snap, sizeof(caps_ov_snap)) == 0);
            CHECK(std::memcmp(ptrs_ov_storage, ptrs_ov_snap, sizeof(ptrs_ov_snap)) == 0);
            CHECK(serval_stream_encoder_next_repair_seq(enc.get()) == next_seq_before);
        };

        // Single emit overlap (header storage viewed as bytes)
        CHECK(serval_stream_encoder_emit_repair(
                  enc.get(), reinterpret_cast<uint8_t*>(hdr_ov_storage), wire, &hdr_ov_storage[0]) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        check_stream_emit_unchanged();
        // Pointer-batch short out_caps
        CHECK(serval_stream_encoder_emit_repair_batch(
                  enc.get(), 4u, rep_ptrs, short_caps, hdrs) == SERVAL_STATUS_INVALID_SIZE);
        check_stream_emit_unchanged();
        // Pointer-batch payload overlaps out_headers
        uint8_t* hdr_ov_ptrs[4] = {reinterpret_cast<uint8_t*>(hdr_ov_storage), rep_ptrs[1], rep_ptrs[2], rep_ptrs[3]};
        CHECK(serval_stream_encoder_emit_repair_batch(
                  enc.get(), 4u, hdr_ov_ptrs, rep_caps, hdr_ov_storage) == SERVAL_STATUS_INVALID_ARGUMENT);
        check_stream_emit_unchanged();
        // Pointer-batch payload overlaps out_caps
        uint8_t* cap_ov_ptrs[4] = {reinterpret_cast<uint8_t*>(caps_ov_storage), rep_ptrs[1], rep_ptrs[2], rep_ptrs[3]};
        CHECK(serval_stream_encoder_emit_repair_batch(
                  enc.get(), 4u, cap_ov_ptrs, caps_ov_storage, hdrs) == SERVAL_STATUS_INVALID_ARGUMENT);
        check_stream_emit_unchanged();
        // Pointer-batch payload overlaps out_ptrs table
        CHECK(serval_stream_encoder_emit_repair_batch(
                  enc.get(), 2u, ptrs_ov_storage, rep_caps, hdrs) == SERVAL_STATUS_INVALID_ARGUMENT);
        check_stream_emit_unchanged();

        // Positive pointer-array serval_stream_encoder_emit_repair_batch compared bit-for-bit
        // (all 6 header fields + exact expected repair_seq ordinal + full wire payloads) against single emits!
        REQUIRE(serval_stream_encoder_emit_repair_batch(
                    enc.get(), 4u, rep_ptrs, rep_caps, hdrs) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_next_repair_seq(enc.get()) == next_seq_before + 4u);
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint8_t single_rep[40]{};
            serval_stream_repair_header_t single_hdr{};
            REQUIRE(serval_stream_encoder_emit_repair(
                        enc_single.get(), single_rep, sizeof(single_rep), &single_hdr) == SERVAL_STATUS_OK);
            CHECK(hdrs[i].win_start == single_hdr.win_start);
            CHECK(hdrs[i].win_end_exclusive == single_hdr.win_end_exclusive);
            CHECK(hdrs[i].repair_seq == next_seq_before + i);
            CHECK(hdrs[i].repair_seq == single_hdr.repair_seq);
            CHECK(hdrs[i].repair_coord == single_hdr.repair_coord);
            CHECK(hdrs[i].flags == single_hdr.flags);
            CHECK(hdrs[i].reserved == single_hdr.reserved);
            CHECK(std::memcmp(rep_ptrs[i], single_rep, wire) == 0);
        }

        // Feed via pointer-array serval_stream_decoder_add_repair_batch (with NULL lengths AND explicit lengths!)
        const uint8_t* const_rep_ptrs[4] = {rep_ptrs[0], rep_ptrs[1], rep_ptrs[2], rep_ptrs[3]};
        const size_t bad_rep_lens[4] = {wire, wire, wire - 1u, wire};
        CHECK(serval_stream_decoder_add_repair_batch(dec.get(), hdrs, const_rep_ptrs, bad_rep_lens, 4u) ==
              SERVAL_STATUS_INVALID_SIZE);
        REQUIRE(serval_stream_decoder_add_repair_batch(dec.get(), hdrs, const_rep_ptrs, nullptr, 4u) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_add_repair_batch(dec_ptr.get(), hdrs, const_rep_ptrs, rep_caps, 4u) ==
                SERVAL_STATUS_OK);

        // Callback ran once with valid probes, self-unregistered cleanly, all guards passed!
        CHECK(cb_ctx.all_guards_ok);
        CHECK(cb_ctx.callbacks == 1u);

        // ALL 4 recovered packets must be intact in BOTH decoders' pull FIFOs!
        CHECK(serval_stream_decoder_recovered_count(dec.get()) == 4u);
        CHECK(serval_stream_decoder_recovered_count(dec_ptr.get()) == 4u);

        // Short out_cap MUST fail WITHOUT popping!
        uint64_t pop_seq = 0u;
        CHECK(serval_stream_decoder_pop_recovered(dec.get(), &pop_seq, tmp, S - 1u, &got) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_stream_decoder_recovered_count(dec.get()) == 4u);

        // Overlapping out_seq / out_data / out_written MUST fail WITHOUT popping (typed alignment!)
        alignas(64) uint64_t pop_alias_seq[16]{};
        CHECK(serval_stream_decoder_pop_recovered(
                  dec.get(), &pop_alias_seq[0], reinterpret_cast<uint8_t*>(pop_alias_seq), S, &got) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_decoder_recovered_count(dec.get()) == 4u);

        // Pop 3 with payload, 1 seq-only (out_data == NULL), then empty -> NEED_MORE_PACKETS!
        uint32_t seen_mask = 0u;
        for (uint32_t k = 0u; k < 3u; ++k) {
            REQUIRE(serval_stream_decoder_pop_recovered(dec.get(), &pop_seq, tmp, S, &got) == SERVAL_STATUS_OK);
            REQUIRE(got == S);
            REQUIRE(pop_seq >= 20u && pop_seq < 24u);
            const uint32_t bit = 1u << static_cast<uint32_t>(pop_seq - 20u);
            CHECK((seen_mask & bit) == 0u);
            seen_mask |= bit;
            CHECK(std::memcmp(tmp, truth.data() + static_cast<size_t>(pop_seq) * S, S) == 0);
        }
        got = 99u;
        REQUIRE(serval_stream_decoder_pop_recovered(dec.get(), &pop_seq, nullptr, 0u, &got) == SERVAL_STATUS_OK);
        REQUIRE(pop_seq >= 20u && pop_seq < 24u);
        seen_mask |= (1u << static_cast<uint32_t>(pop_seq - 20u));
        CHECK(seen_mask == 0xFu && got == 0u);

        got = 99u;
        CHECK(serval_stream_decoder_pop_recovered(dec.get(), &pop_seq, tmp, S, &got) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);
        CHECK(got == 0u);

        // Drain dec_ptr as well to verify pointer-array batch with explicit repair_bytes_arr!
        uint32_t ptr_mask = 0u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            REQUIRE(serval_stream_decoder_pop_recovered(dec_ptr.get(), &pop_seq, tmp, S, &got) ==
                    SERVAL_STATUS_OK);
            REQUIRE(got == S && pop_seq >= 20u && pop_seq < 24u);
            ptr_mask |= (1u << static_cast<uint32_t>(pop_seq - 20u));
            CHECK(std::memcmp(tmp, truth.data() + static_cast<size_t>(pop_seq) * S, S) == 0);
        }
        CHECK(ptr_mask == 0xFu);
        got = 99u;
        CHECK(serval_stream_decoder_pop_recovered(dec_ptr.get(), &pop_seq, tmp, S, &got) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);
        CHECK(got == 0u);

        // Pristine vs tampered degree-0 repair pair on two equivalently populated decoders!
        uint8_t pristine_rep[40]{};
        serval_stream_repair_header_t fresh_hdr{};
        REQUIRE(serval_stream_encoder_emit_repair(enc.get(), pristine_rep, sizeof(pristine_rep), &fresh_hdr) ==
                SERVAL_STATUS_OK);
        uint8_t tampered_rep[40]{};
        std::memcpy(tampered_rep, pristine_rep, sizeof(tampered_rep));
        tampered_rep[0] ^= 0xFFu;

        // Pristine degree-0 repair succeeds on dec_ptr; tampered fails cleanly on dec!
        CHECK(serval_stream_decoder_add_repair_packet(dec_ptr.get(), &fresh_hdr, pristine_rep, wire) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_add_repair_packet(dec.get(), &fresh_hdr, tampered_rep, wire) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        // Retained source bytes, empty FIFO, and subsequent valid recovery still work on dec!
        CHECK(serval_stream_decoder_recovered_count(dec.get()) == 0u);
        REQUIRE(serval_stream_decoder_copy_source_packet(dec.get(), 20u, tmp, S, &got) == SERVAL_STATUS_OK);
        CHECK(got == S && std::memcmp(tmp, truth.data() + 20u * S, S) == 0);

        // Feed seq 40 (lost on dec), seq 41, plus 1 valid repair -> dec still recovers seq 40 cleanly!
        CHECK(serval_stream_encoder_add_source_packet(enc.get(), 40u, truth.data() + 40u * S, S) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_add_source_packet(enc.get(), 41u, truth.data() + 41u * S, S) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_add_source_packet(dec.get(), 41u, truth.data() + 41u * S, S) ==
              SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_emit_repair(enc.get(), pristine_rep, sizeof(pristine_rep), &fresh_hdr) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_add_repair_packet(dec.get(), &fresh_hdr, pristine_rep, wire) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_pop_recovered(dec.get(), &pop_seq, tmp, S, &got) == SERVAL_STATUS_OK);
        CHECK(pop_seq == 40u && got == S && std::memcmp(tmp, truth.data() + 40u * S, S) == 0);
        // Self-unregistration MUST stay in effect across subsequent recoveries!
        CHECK(cb_ctx.callbacks == 1u);
        CHECK(cb_ctx.all_guards_ok);
        got = 99u;
        CHECK(serval_stream_decoder_pop_recovered(dec.get(), &pop_seq, tmp, S, &got) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);
        CHECK(got == 0u);
    }

    // 6b. True bounded FIFO eviction: recover > ring_cap (256) packets WITHOUT polling!
    {
        serval_stream_config_t cfg{};
        serval_stream_config_default(&cfg);
        cfg.window_size = 16u;
        cfg.packet_bytes = 21u;
        cfg.parity_field = SERVAL_STREAM_PARITY_GF16;
        cfg.decoder_history_windows = 1u;  // effective ring_cap = next_pow2(max(16*1, 256)) = 256!

        const size_t S = cfg.packet_bytes;
        const size_t wire = serval_stream_repair_wire_bytes(S, cfg.parity_field);
        REQUIRE(wire == expected_stream_wire(S, cfg.parity_field));
        const size_t kRingCap = 256u;
        const uint64_t kTotalPkts = 600u;  // Drop every even seq -> 300 recoveries > 256 without polling!

        ScopedStreamEncoder enc;
        ScopedStreamDecoder dec;
        REQUIRE(serval_stream_encoder_create(&cfg, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec.out()) == SERVAL_STATUS_OK);

        std::vector<uint8_t> all_truth(static_cast<size_t>(kTotalPkts) * S);
        std::vector<uint8_t> rep(wire);
        serval_stream_repair_header_t hdr{};

        for (uint64_t seq = 0u; seq < kTotalPkts; ++seq) {
            uint8_t* p = all_truth.data() + static_cast<size_t>(seq) * S;
            fill_pattern(p, S, 8000u + seq);
            REQUIRE(serval_stream_encoder_add_source_packet(enc.get(), seq, p, S) == SERVAL_STATUS_OK);
            if ((seq & 1u) == 0u) {
                // Drop every even seq, recover it immediately after odd seq+1, and NEVER poll!
                continue;
            }
            REQUIRE(serval_stream_decoder_add_source_packet(dec.get(), seq, p, S) == SERVAL_STATUS_OK);
            REQUIRE(serval_stream_encoder_emit_repair(enc.get(), rep.data(), rep.size(), &hdr) ==
                    SERVAL_STATUS_OK);
            REQUIRE(serval_stream_decoder_add_repair_packet(dec.get(), &hdr, rep.data(), rep.size()) ==
                    SERVAL_STATUS_OK);
        }

        // Verify 300 cumulative recoveries actually occurred, and before the first pop
        // FIFO depth satisfies the exact documented upper-bound contract: 128 <= depth <= 256!
        serval_stream_decoder_stats_t ev_stats{};
        REQUIRE(serval_stream_decoder_stats(dec.get(), &ev_stats) == SERVAL_STATUS_OK);
        REQUIRE(ev_stats.packets_recovered == kTotalPkts / 2u);  // 300 cumulative recoveries
        const size_t expected_live = kRingCap / 2u;              // 128 live suffix packets
        const size_t depth_before_pop = serval_stream_decoder_recovered_count(dec.get());
        CHECK(depth_before_pop >= expected_live && depth_before_pop <= kRingCap);
        CHECK(serval_stream_decoder_has_source_packet(dec.get(), 0u) == 0);

        // Drain FIFO: every live suffix packet in [kTotalPkts - kRingCap, kTotalPkts) that was
        // dropped (even seq) must appear in exact ascending order, matching all_truth!
        const uint64_t min_retained = kTotalPkts - kRingCap;  // 344
        std::vector<uint64_t> popped_seqs;
        std::vector<uint8_t> out_pkt(S);
        uint64_t pop_seq = 0u;
        size_t got = 0u;
        serval_status_t pop_st = SERVAL_STATUS_OK;
        for (size_t iter = 0u; iter <= kRingCap + 2u; ++iter) {
            got = 99u;
            pop_st = serval_stream_decoder_pop_recovered(dec.get(), &pop_seq, out_pkt.data(), S, &got);
            if (pop_st != SERVAL_STATUS_OK) {
                break;
            }
            REQUIRE(got == S);
            REQUIRE(pop_seq >= min_retained && pop_seq < kTotalPkts);
            CHECK((pop_seq & 1u) == 0u);
            CHECK(std::memcmp(out_pkt.data(), all_truth.data() + static_cast<size_t>(pop_seq) * S, S) == 0);
            popped_seqs.push_back(pop_seq);
        }
        CHECK(pop_st == SERVAL_STATUS_NEED_MORE_PACKETS);
        CHECK(got == 0u);

        // Expected live suffix: all even seqs in [344, 600) = 128 packets!
        REQUIRE(popped_seqs.size() == expected_live);
        for (size_t i = 0u; i < expected_live; ++i) {
            CHECK(popped_seqs[i] == min_retained + 2u * static_cast<uint64_t>(i));
        }
    }
}

// ============================================================================
// Test 7: OS Guard-Page Boundary Tests (POSIX mmap/mprotect & Win32 VirtualAlloc)
//         Covers Tier-8, Tier-16, AND Tier-32 + Mode 2 GF16/GF32 Directly Against Guard!
// ============================================================================
#if defined(SERVAL_HAS_GUARD_PAGES)
struct GuardBuffer {
    uint8_t* mapping = nullptr;
    size_t map_bytes = 0u;
    size_t page_size = 0u;

    GuardBuffer() noexcept = default;
    GuardBuffer(const GuardBuffer&) = delete;
    GuardBuffer& operator=(const GuardBuffer&) = delete;
    GuardBuffer(GuardBuffer&&) = delete;
    GuardBuffer& operator=(GuardBuffer&&) = delete;

    bool init(size_t payload_bytes) noexcept {
#if defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        if (si.dwPageSize == 0u) return false;
        page_size = static_cast<size_t>(si.dwPageSize);
        const size_t data_pages = (payload_bytes + page_size - 1u) / page_size;
        const size_t rw_bytes = (data_pages == 0u ? 1u : data_pages) * page_size;
        map_bytes = rw_bytes + page_size;
        void* p = VirtualAlloc(nullptr, map_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p == nullptr) {
            mapping = nullptr;
            return false;
        }
        DWORD old_prot = 0u;
        if (!VirtualProtect(static_cast<uint8_t*>(p) + rw_bytes, page_size, PAGE_NOACCESS, &old_prot)) {
            VirtualFree(p, 0u, MEM_RELEASE);
            mapping = nullptr;
            return false;
        }
        mapping = static_cast<uint8_t*>(p);
        return true;
#else
        const long ps = sysconf(_SC_PAGESIZE);
        if (ps <= 0) return false;
        page_size = static_cast<size_t>(ps);
        const size_t data_pages = (payload_bytes + page_size - 1u) / page_size;
        const size_t rw_bytes = (data_pages == 0u ? 1u : data_pages) * page_size;
        map_bytes = rw_bytes + page_size;
        void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            mapping = nullptr;
            return false;
        }
        if (mprotect(static_cast<uint8_t*>(p) + rw_bytes, page_size, PROT_NONE) != 0) {
            munmap(p, map_bytes);
            mapping = nullptr;
            return false;
        }
        mapping = static_cast<uint8_t*>(p);
        return true;
#endif
    }

    // Returns pointer flush against the guard page (exact `n` valid bytes).
    uint8_t* end_aligned(size_t n) const noexcept {
        return mapping + (map_bytes - page_size) - n;
    }

    ~GuardBuffer() noexcept {
        if (mapping != nullptr) {
#if defined(_WIN32)
            VirtualFree(mapping, 0u, MEM_RELEASE);
#else
            munmap(mapping, map_bytes);
#endif
        }
    }
};

void test_guard_page_boundaries() {
    // Mode 1: K = 3, odd S = 5 AND K = 16, odd S = 1409 (Tier-8 + Tier-16 + Tier-32 against guard!)
    struct Case {
        uint32_t k;
        size_t s;
        uint32_t t1_ridx;
        uint32_t t2_ridx;
        uint32_t t3_ridx;
    };
    const Case cases[2] = {
        {3u, 5u, 0u, 252u, 65536u},
        {16u, 1409u, 0u, 240u, 65536u},
    };
    for (const Case& tc : cases) {
        const size_t max_w = serval_fountain_max_repair_wire_bytes(tc.s);
        REQUIRE(max_w == expected_fountain_max_wire(tc.s));
        GuardBuffer src_gb, t1_gb, t2_gb, t3_gb, dec_gb;
        REQUIRE(src_gb.init(tc.k * tc.s));
        REQUIRE(t1_gb.init(tc.s));
        REQUIRE(t2_gb.init(max_w));
        REQUIRE(t3_gb.init(max_w));
        REQUIRE(dec_gb.init(tc.k * tc.s));

        uint8_t* src_end = src_gb.end_aligned(tc.k * tc.s);
        fill_pattern(src_end, tc.k * tc.s, 3333u + tc.s);

        ScopedFountainEncoder enc;
        ScopedFountainDecoder dec;
        REQUIRE(serval_fountain_encoder_create(tc.k, tc.s, nullptr, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_create(tc.k, tc.s, nullptr, dec.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(enc.get(), src_end, tc.k * tc.s, 0u) ==
                SERVAL_STATUS_OK);

        // Emit Tier-8, Tier-16, and Tier-32 repairs flush against guard page!
        // REQUIRE exact returned lengths BEFORE passing them back into the decoder!
        uint8_t* t1_end = t1_gb.end_aligned(tc.s);
        size_t w1 = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), tc.t1_ridx, t1_end, tc.s, &w1) ==
                SERVAL_STATUS_OK);
        REQUIRE(w1 == tc.s);

        uint8_t* t2_end = t2_gb.end_aligned(max_w);
        size_t w2 = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), tc.t2_ridx, t2_end, max_w, &w2) ==
                SERVAL_STATUS_OK);
        REQUIRE(w2 == max_w);

        uint8_t* t3_end = t3_gb.end_aligned(max_w);
        size_t w3 = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), tc.t3_ridx, t3_end, max_w, &w3) ==
                SERVAL_STATUS_OK);
        REQUIRE(w3 == max_w);
        CHECK(serval_fountain_packet_tier(tc.k, tc.k + tc.t3_ridx) == SERVAL_TIER_32);

        // Decode reading directly from Tier-8 + Tier-16 + Tier-32 guard-backed buffers into guard-backed output!
        for (uint32_t i = 3u; i < tc.k; ++i) {
            REQUIRE(serval_fountain_decoder_add_packet(dec.get(), i, src_end + i * tc.s, tc.s) ==
                    SERVAL_STATUS_OK);
        }
        REQUIRE(serval_fountain_decoder_add_packet(dec.get(), tc.k + tc.t1_ridx, t1_end, w1) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_add_packet(dec.get(), tc.k + tc.t2_ridx, t2_end, w2) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_add_packet(dec.get(), tc.k + tc.t3_ridx, t3_end, w3) ==
                SERVAL_STATUS_OK);
        uint8_t* dec_end = dec_gb.end_aligned(tc.k * tc.s);
        REQUIRE(serval_fountain_decoder_decode_contiguous(dec.get(), dec_end, tc.k * tc.s, 0u) ==
                SERVAL_STATUS_OK);
        CHECK(std::memcmp(src_end, dec_end, tc.k * tc.s) == 0);
    }

    // Mode 2 odd S = 1409 guard pages for both GF16 (1410 B) and GF32 (1412 B)
    const serval_stream_parity_field_t fields[2] = {SERVAL_STREAM_PARITY_GF16, SERVAL_STREAM_PARITY_GF32};
    for (serval_stream_parity_field_t pf : fields) {
        serval_stream_config_t cfg{};
        serval_stream_config_default(&cfg);
        cfg.window_size = 32u;
        cfg.packet_bytes = 1409u;
        cfg.parity_field = pf;
        const size_t S = cfg.packet_bytes;
        const size_t wire = serval_stream_repair_wire_bytes(S, pf);
        REQUIRE(wire == expected_stream_wire(S, pf));

        GuardBuffer src_gb, rep_gb, out_gb;
        REQUIRE(src_gb.init(S));
        REQUIRE(rep_gb.init(wire));
        REQUIRE(out_gb.init(S));

        ScopedStreamEncoder enc;
        ScopedStreamDecoder dec;
        REQUIRE(serval_stream_encoder_create(&cfg, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec.out()) == SERVAL_STATUS_OK);

        std::vector<uint8_t> lost_truth(S);
        uint8_t* src_end = src_gb.end_aligned(S);
        for (uint64_t seq = 0u; seq < 16u; ++seq) {
            fill_pattern(src_end, S, 6000u + seq);
            REQUIRE(serval_stream_encoder_add_source_packet(enc.get(), seq, src_end, S) == SERVAL_STATUS_OK);
            if (seq == 7u) {
                std::memcpy(lost_truth.data(), src_end, S);
            } else {
                REQUIRE(serval_stream_decoder_add_source_packet(dec.get(), seq, src_end, S) ==
                        SERVAL_STATUS_OK);
            }
        }
        uint8_t* rep_end = rep_gb.end_aligned(wire);
        serval_stream_repair_header_t hdr{};
        REQUIRE(serval_stream_encoder_emit_repair(enc.get(), rep_end, wire, &hdr) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_add_repair_packet(dec.get(), &hdr, rep_end, wire) == SERVAL_STATUS_OK);
        uint8_t* out_end = out_gb.end_aligned(S);
        uint64_t pop_seq = 0u;
        size_t got = 0u;
        REQUIRE(serval_stream_decoder_pop_recovered(dec.get(), &pop_seq, out_end, S, &got) ==
                SERVAL_STATUS_OK);
        REQUIRE(pop_seq == 7u && got == S);
        CHECK(std::memcmp(lost_truth.data(), out_end, S) == 0);
    }
}
#endif

// ============================================================================
// Test 8: Asymmetric T_enc != T_dec (>= 256 KiB Dispatched Ops), Simultaneous-Alive
//         Send Handoff & Rendezvoused 4-Worker Parallel Fountain + Stream Stress
// ============================================================================
void test_asymmetric_threads_and_send() {
    // 8a. Mode 1 >= 256 KiB dispatched ops (K = 512, S = 1409 = 721 KiB, R = 256 = 361 KiB batch!)
    {
        const uint32_t K = 512u;
        const size_t S = 1409u;
        const size_t max_w = serval_fountain_max_repair_wire_bytes(S);
        REQUIRE(max_w == expected_fountain_max_wire(S));
        const uint32_t R = 256u;
        std::vector<uint8_t> src(K * S);
        fill_pattern(src.data(), src.size(), 5151u);

        std::vector<uint8_t> ref_repairs;
        const uint32_t enc_threads[4] = {1u, 4u, 3u, 7u};
        const uint32_t dec_threads[4] = {4u, 1u, 7u, 3u};

        for (size_t idx = 0u; idx < 4u; ++idx) {
            serval_fountain_config_t ecfg{};
            serval_fountain_config_default(&ecfg);
            ecfg.num_threads = enc_threads[idx];

            ScopedFountainEncoder enc;
            REQUIRE(serval_fountain_encoder_create(K, S, &ecfg, enc.out()) == SERVAL_STATUS_OK);
            CHECK(serval_fountain_encoder_num_threads(enc.get()) == enc_threads[idx]);
            REQUIRE(serval_fountain_encoder_encode_block_contiguous(enc.get(), src.data(), src.size(), 0u) ==
                    SERVAL_STATUS_OK);

            std::vector<uint8_t> repairs(R * max_w);
            std::vector<size_t> written(R, 0u);
            REQUIRE(serval_fountain_encoder_emit_repair_batch_contiguous(
                        enc.get(), 0u, R, repairs.data(), repairs.size(), max_w, written.data()) ==
                    SERVAL_STATUS_OK);
            for (uint32_t r = 0u; r < R; ++r) {
                REQUIRE(written[r] == max_w);
            }
            if (idx == 0u) {
                ref_repairs = repairs;
            } else {
                // Bit-identical wire repairs regardless of encoder thread count!
                CHECK(repairs == ref_repairs);
            }

            serval_fountain_config_t dcfg{};
            serval_fountain_config_default(&dcfg);
            dcfg.num_threads = dec_threads[idx];
            ScopedFountainDecoder dec;
            REQUIRE(serval_fountain_decoder_create(K, S, &dcfg, dec.out()) == SERVAL_STATUS_OK);
            CHECK(serval_fountain_decoder_num_threads(dec.get()) == dec_threads[idx]);

            std::vector<uint32_t> pids;
            std::vector<uint8_t> in_flat(K * max_w, 0u);
            std::vector<size_t> in_lens;
            pids.reserve(K);
            in_lens.reserve(K);
            for (uint32_t i = R; i < K; ++i) {
                const size_t row = pids.size();
                pids.push_back(i);
                std::memcpy(in_flat.data() + row * max_w, src.data() + i * S, S);
                in_lens.push_back(S);
            }
            for (uint32_t r = 0u; r < R; ++r) {
                const size_t row = pids.size();
                pids.push_back(serval_fountain_repair_packet_id(K, r));
                std::memcpy(in_flat.data() + row * max_w, repairs.data() + r * max_w, written[r]);
                in_lens.push_back(written[r]);
            }

            std::vector<uint8_t> recovered(K * S, 0u);
            CHECK(serval_fountain_decoder_decode_block_contiguous(
                      dec.get(), pids.data(), in_flat.data(), in_flat.size(), max_w, in_lens.data(),
                      K, recovered.data(), recovered.size(), 0u) == SERVAL_STATUS_OK);
            CHECK(std::memcmp(src.data(), recovered.data(), src.size()) == 0);
        }
    }

    // 8b. Mode 2 >= 256 KiB dispatched ops (W = 256, S = 4096 = 1 MiB, kBurst = 64 = 256 KiB batch!)
    //     Compares BOTH serialized 32B wire headers AND repair payloads across thread counts!
    {
        const uint32_t W = 256u;
        const size_t S = 4096u;
        const size_t wire = serval_stream_repair_wire_bytes(S, SERVAL_STREAM_PARITY_GF16);
        REQUIRE(wire == expected_stream_wire(S, SERVAL_STREAM_PARITY_GF16));
        std::vector<uint8_t> truth(W * S);
        fill_pattern(truth.data(), truth.size(), 7171u);

        std::vector<uint8_t> ref_rep;
        std::vector<uint8_t> ref_hdr_wires;
        const uint32_t enc_threads[3] = {1u, 4u, 3u};
        const uint32_t dec_threads[3] = {4u, 1u, 2u};
        const uint32_t kBurst = 64u;
        const uint64_t kDropStart = 100u;

        for (size_t idx = 0u; idx < 3u; ++idx) {
            serval_stream_config_t ecfg{};
            serval_stream_config_default(&ecfg);
            ecfg.window_size = W;
            ecfg.packet_bytes = S;
            ecfg.num_threads = enc_threads[idx];

            serval_stream_config_t dcfg = ecfg;
            dcfg.num_threads = dec_threads[idx];

            ScopedStreamEncoder enc;
            ScopedStreamDecoder dec;
            REQUIRE(serval_stream_encoder_create(&ecfg, enc.out()) == SERVAL_STATUS_OK);
            REQUIRE(serval_stream_decoder_create(&dcfg, nullptr, nullptr, dec.out()) == SERVAL_STATUS_OK);

            for (uint64_t seq = 0u; seq < W; ++seq) {
                const uint8_t* p = truth.data() + static_cast<size_t>(seq) * S;
                CHECK(serval_stream_encoder_add_source_packet(enc.get(), seq, p, S) == SERVAL_STATUS_OK);
                if (seq < kDropStart || seq >= kDropStart + kBurst) {
                    CHECK(serval_stream_decoder_add_source_packet(dec.get(), seq, p, S) == SERVAL_STATUS_OK);
                }
            }
            std::vector<uint8_t> rep(kBurst * wire);
            std::vector<serval_stream_repair_header_t> hdrs(kBurst);
            REQUIRE(serval_stream_encoder_emit_repair_batch_contiguous(
                        enc.get(), kBurst, rep.data(), rep.size(), 0u, hdrs.data()) == SERVAL_STATUS_OK);

            std::vector<uint8_t> hdr_wires(kBurst * SERVAL_STREAM_REPAIR_HEADER_BYTES);
            for (uint32_t h = 0u; h < kBurst; ++h) {
                REQUIRE(serval_stream_repair_header_serialize(
                            &hdrs[h], hdr_wires.data() + h * SERVAL_STREAM_REPAIR_HEADER_BYTES,
                            SERVAL_STREAM_REPAIR_HEADER_BYTES) == SERVAL_STATUS_OK);
            }
            if (idx == 0u) {
                ref_rep = rep;
                ref_hdr_wires = hdr_wires;
            } else {
                CHECK(rep == ref_rep);
                CHECK(hdr_wires == ref_hdr_wires);
            }

            REQUIRE(serval_stream_decoder_add_repair_batch_contiguous(
                        dec.get(), hdrs.data(), rep.data(), rep.size(), 0u, kBurst) == SERVAL_STATUS_OK);
            CHECK(serval_stream_decoder_recovered_count(dec.get()) == kBurst);

            std::vector<uint8_t> out(S);
            std::vector<uint8_t> seen(kBurst, 0u);
            uint32_t popped = 0u;
            uint64_t seq = 0u;
            size_t got = 0u;
            serval_status_t pop_st = SERVAL_STATUS_OK;
            for (uint32_t iter = 0u; iter <= kBurst + 1u; ++iter) {
                got = 99u;
                pop_st = serval_stream_decoder_pop_recovered(dec.get(), &seq, out.data(), S, &got);
                if (pop_st != SERVAL_STATUS_OK) {
                    break;
                }
                REQUIRE(got == S);
                REQUIRE(seq >= kDropStart && seq < kDropStart + kBurst);
                const size_t rel = static_cast<size_t>(seq - kDropStart);
                CHECK(seen[rel] == 0u);
                seen[rel] = 1u;
                CHECK(std::memcmp(out.data(), truth.data() + static_cast<size_t>(seq) * S, S) == 0);
                ++popped;
            }
            CHECK(pop_st == SERVAL_STATUS_NEED_MORE_PACKETS);
            CHECK(got == 0u);
            CHECK(popped == kBurst);
            for (uint32_t j = 0u; j < kBurst; ++j) {
                CHECK(seen[j] == 1u);
            }
        }
    }

    // 8c. Cross-thread Send ownership transfer (T0 create -> T1 use -> T2 destroy)
    //     T1 and T2 are kept alive SIMULTANEOUSLY across an exclusive handoff so the OS
    //     cannot reuse T1's thread ID for T2, and every destroy executes independently!
    {
        serval_fountain_config_t fcfg{};
        serval_fountain_config_default(&fcfg);
        fcfg.num_threads = 3u;
        ScopedFountainEncoder fenc_owner;
        ScopedFountainDecoder fdec_owner;
        REQUIRE(serval_fountain_encoder_create(16u, 65u, &fcfg, fenc_owner.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_create(16u, 65u, &fcfg, fdec_owner.out()) == SERVAL_STATUS_OK);

        serval_stream_config_t scfg{};
        serval_stream_config_default(&scfg);
        scfg.window_size = 32u;
        scfg.packet_bytes = 65u;
        scfg.num_threads = 3u;
        ScopedStreamEncoder senc_owner;
        ScopedStreamDecoder sdec_owner;
        REQUIRE(serval_stream_encoder_create(&scfg, senc_owner.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&scfg, nullptr, nullptr, sdec_owner.out()) == SERVAL_STATUS_OK);

        serval_fountain_encoder_t* fenc = fenc_owner.release();
        serval_fountain_decoder_t* fdec = fdec_owner.release();
        serval_stream_encoder_t* senc = senc_owner.release();
        serval_stream_decoder_t* sdec = sdec_owner.release();

        std::mutex handoff_mu;
        std::condition_variable handoff_cv;
        bool t1_done = false;
        bool t2_done = false;
        std::thread::id t1_id{};
        std::thread::id t2_id{};
        std::atomic<bool> worker_ok{true};
        std::atomic<bool> destroy_ok{true};

        std::thread t1([&]() {
            t1_id = std::this_thread::get_id();
            std::vector<uint8_t> src(16u * 65u);
            fill_pattern(src.data(), src.size(), 888u);
            bool ok = true;
            ok = ok && (serval_fountain_encoder_encode_block_contiguous(fenc, src.data(), src.size(), 0u) ==
                        SERVAL_STATUS_OK);
            std::vector<uint8_t> rep(4u * 68u);
            size_t lens[4]{};
            ok = ok && (serval_fountain_encoder_emit_repair_batch_contiguous(
                            fenc, 0u, 4u, rep.data(), rep.size(), 0u, lens) == SERVAL_STATUS_OK);
            for (uint32_t i = 4u; ok && i < 16u; ++i) {
                ok = (serval_fountain_decoder_add_packet(fdec, i, src.data() + i * 65u, 65u) ==
                      SERVAL_STATUS_OK);
            }
            for (uint32_t r = 0u; ok && r < 4u; ++r) {
                ok = (lens[r] == 65u) &&
                     (serval_fountain_decoder_add_packet(
                          fdec, 16u + r, rep.data() + r * 68u, lens[r]) == SERVAL_STATUS_OK);
            }
            std::vector<uint8_t> rec(16u * 65u);
            ok = ok && (serval_fountain_decoder_decode_contiguous(fdec, rec.data(), rec.size(), 0u) ==
                        SERVAL_STATUS_OK) &&
                 (std::memcmp(src.data(), rec.data(), src.size()) == 0);
            for (uint64_t seq = 0u; ok && seq < 16u; ++seq) {
                ok = (serval_stream_encoder_add_source_packet(senc, seq, src.data() + seq * 65u, 65u) ==
                      SERVAL_STATUS_OK);
                if (ok && seq != 5u) {
                    ok = (serval_stream_decoder_add_source_packet(sdec, seq, src.data() + seq * 65u, 65u) ==
                          SERVAL_STATUS_OK);
                }
            }
            uint8_t srep[66]{};
            serval_stream_repair_header_t shdr{};
            ok = ok && (serval_stream_encoder_emit_repair(senc, srep, sizeof(srep), &shdr) == SERVAL_STATUS_OK) &&
                 (serval_stream_decoder_add_repair_packet(sdec, &shdr, srep, sizeof(srep)) == SERVAL_STATUS_OK);
            uint64_t pseq = 0u;
            uint8_t sout[65]{};
            size_t sgot = 0u;
            ok = ok &&
                 (serval_stream_decoder_pop_recovered(sdec, &pseq, sout, sizeof(sout), &sgot) ==
                  SERVAL_STATUS_OK) &&
                 pseq == 5u && sgot == 65u && (std::memcmp(sout, src.data() + 5u * 65u, 65u) == 0);
            worker_ok.store(ok);

            // Hand off exclusive ownership to T2 while staying alive until T2 finishes destroying!
            std::unique_lock<std::mutex> lk(handoff_mu);
            t1_done = true;
            handoff_cv.notify_all();
            handoff_cv.wait(lk, [&]() { return t2_done; });
        });

        std::thread t2([&]() {
            t2_id = std::this_thread::get_id();
            {
                std::unique_lock<std::mutex> lk(handoff_mu);
                handoff_cv.wait(lk, [&]() { return t1_done; });
            }
            // Run ALL four destroys independently (no short-circuit ||)!
            const serval_status_t st1 = serval_fountain_encoder_destroy(fenc);
            const serval_status_t st2 = serval_fountain_decoder_destroy(fdec);
            const serval_status_t st3 = serval_stream_encoder_destroy(senc);
            const serval_status_t st4 = serval_stream_decoder_destroy(sdec);
            destroy_ok.store(st1 == SERVAL_STATUS_OK && st2 == SERVAL_STATUS_OK &&
                             st3 == SERVAL_STATUS_OK && st4 == SERVAL_STATUS_OK);
            std::lock_guard<std::mutex> lk(handoff_mu);
            t2_done = true;
            handoff_cv.notify_all();
        });

        t1.join();
        t2.join();
        CHECK(t1_id != t2_id);
        CHECK(t1_id != std::this_thread::get_id() && t2_id != std::this_thread::get_id());
        CHECK(worker_ok.load());
        CHECK(destroy_ok.load());
    }

    // 8d. 4 parallel threads rendezvoused after handle creation running independent
    //     Fountain AND Stream pairs simultaneously (TSan stress!)
    {
        std::atomic<int> errs{0};
        std::mutex bar_mu;
        std::condition_variable bar_cv;
        int ready_count = 0;

        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([t, &errs, &bar_mu, &bar_cv, &ready_count]() {
                const uint32_t K = 32u;
                const size_t S = 131u + static_cast<size_t>(t);
                const size_t mw = serval_fountain_max_repair_wire_bytes(S);
                const size_t exp_mw = expected_fountain_max_wire(S);
                std::vector<uint8_t> src(K * S);
                fill_pattern(src.data(), src.size(), static_cast<uint64_t>(9000 + t));

                ScopedFountainEncoder fenc;
                ScopedFountainDecoder fdec;
                ScopedStreamEncoder senc;
                ScopedStreamDecoder sdec;

                serval_stream_config_t scfg{};
                serval_stream_config_default(&scfg);
                scfg.window_size = 32u;
                scfg.packet_bytes = S;
                scfg.parity_field = ((t & 1) != 0) ? SERVAL_STREAM_PARITY_GF32 : SERVAL_STREAM_PARITY_GF16;
                scfg.key_seed = static_cast<uint32_t>(t + 1);
                const size_t swire = serval_stream_repair_wire_bytes(S, scfg.parity_field);
                const size_t exp_swire = expected_stream_wire(S, scfg.parity_field);

                const bool created =
                    (mw == exp_mw) && (swire == exp_swire) &&
                    (serval_fountain_encoder_create(K, S, nullptr, fenc.out()) == SERVAL_STATUS_OK) &&
                    (serval_fountain_decoder_create(K, S, nullptr, fdec.out()) == SERVAL_STATUS_OK) &&
                    (serval_stream_encoder_create(&scfg, senc.out()) == SERVAL_STATUS_OK) &&
                    (serval_stream_decoder_create(&scfg, nullptr, nullptr, sdec.out()) == SERVAL_STATUS_OK);

                // Rendezvous all 4 threads before exercising handles concurrently!
                {
                    std::unique_lock<std::mutex> lk(bar_mu);
                    ++ready_count;
                    if (ready_count == 4) {
                        bar_cv.notify_all();
                    } else {
                        bar_cv.wait(lk, [&]() { return ready_count == 4; });
                    }
                }
                if (!created) {
                    ++errs;
                    return;
                }

                // Mode 1 parallel round-trip
                std::vector<uint8_t> reps(12u * mw);
                std::vector<size_t> lens(12u, 0u);
                if (serval_fountain_encoder_encode_block_contiguous(fenc.get(), src.data(), src.size(), 0u) !=
                        SERVAL_STATUS_OK ||
                    serval_fountain_encoder_emit_repair_batch_contiguous(
                        fenc.get(), 100u, 12u, reps.data(), reps.size(), mw, lens.data()) != SERVAL_STATUS_OK) {
                    ++errs;
                } else {
                    for (uint32_t i = 12u; i < K; ++i) {
                        if (serval_fountain_decoder_add_packet(fdec.get(), i, src.data() + i * S, S) !=
                            SERVAL_STATUS_OK) {
                            ++errs;
                        }
                    }
                    for (uint32_t r = 0u; r < 12u; ++r) {
                        if (lens[r] != S ||
                            serval_fountain_decoder_add_packet(
                                fdec.get(), K + 100u + r, reps.data() + r * mw, lens[r]) != SERVAL_STATUS_OK) {
                            ++errs;
                        }
                    }
                    std::vector<uint8_t> rec(K * S);
                    if (serval_fountain_decoder_decode_contiguous(fdec.get(), rec.data(), rec.size(), 0u) !=
                            SERVAL_STATUS_OK ||
                        std::memcmp(src.data(), rec.data(), src.size()) != 0) {
                        ++errs;
                    }
                }

                // Mode 2 parallel round-trip
                for (uint64_t q = 0u; q < 24u; ++q) {
                    const uint8_t* p = src.data() + static_cast<size_t>(q) * S;
                    if (serval_stream_encoder_add_source_packet(senc.get(), q, p, S) != SERVAL_STATUS_OK) {
                        ++errs;
                    }
                    if (q < 8u || q >= 12u) {
                        if (serval_stream_decoder_add_source_packet(sdec.get(), q, p, S) != SERVAL_STATUS_OK) {
                            ++errs;
                        }
                    }
                }
                std::vector<uint8_t> srep(4u * swire);
                serval_stream_repair_header_t shdrs[4]{};
                if (serval_stream_encoder_emit_repair_batch_contiguous(
                        senc.get(), 4u, srep.data(), srep.size(), 0u, shdrs) != SERVAL_STATUS_OK ||
                    serval_stream_decoder_add_repair_batch_contiguous(
                        sdec.get(), shdrs, srep.data(), srep.size(), 0u, 4u) != SERVAL_STATUS_OK) {
                    ++errs;
                } else {
                    std::vector<uint8_t> out_s(S);
                    uint32_t smask = 0u;
                    for (int k = 0; k < 4; ++k) {
                        uint64_t ps = 0u;
                        size_t sg = 0u;
                        if (serval_stream_decoder_pop_recovered(sdec.get(), &ps, out_s.data(), S, &sg) !=
                                SERVAL_STATUS_OK ||
                            sg != S || ps < 8u || ps >= 12u ||
                            std::memcmp(out_s.data(), src.data() + static_cast<size_t>(ps) * S, S) != 0) {
                            ++errs;
                            break;
                        }
                        smask |= (1u << static_cast<uint32_t>(ps - 8u));
                    }
                    if (smask != 0xFu) {
                        ++errs;
                    }
                }
            });
        }
        for (std::thread& th : threads) th.join();
        CHECK(errs.load() == 0);
    }
}

// ============================================================================
// Test 9: Cross-ISA Parity (Scalar Encode <-> Every Supported Host ISA Decode)
// ============================================================================
void test_cross_isa_parity() {
    ScopedIsaGuard isa_guard;

    const serval_isa_t host_max = serval_host_max_isa();
    const uint32_t K = 40u;
    const size_t S = 257u;
    const size_t mw = serval_fountain_max_repair_wire_bytes(S);
    REQUIRE(mw == expected_fountain_max_wire(S));
    std::vector<uint8_t> src(K * S);
    fill_pattern(src.data(), src.size(), 2026u);

    // Encode under Scalar
    REQUIRE(serval_set_forced_isa(SERVAL_ISA_SCALAR) == SERVAL_STATUS_OK);
    ScopedFountainEncoder enc;
    REQUIRE(serval_fountain_encoder_create(K, S, nullptr, enc.out()) == SERVAL_STATUS_OK);
    REQUIRE(serval_fountain_encoder_encode_block_contiguous(enc.get(), src.data(), src.size(), 0u) ==
            SERVAL_STATUS_OK);
    std::vector<uint8_t> scalar_reps(20u * mw);
    std::vector<size_t> lens(20u);
    REQUIRE(serval_fountain_encoder_emit_repair_batch_contiguous(
                enc.get(), 200u, 20u, scalar_reps.data(), scalar_reps.size(), mw, lens.data()) ==
            SERVAL_STATUS_OK);

    // Decode under every supported host ISA & verify bit-exact parity
    for (uint32_t isa = SERVAL_ISA_SCALAR; isa <= SERVAL_ISA_AVX512_GFNI; ++isa) {
        if (serval_isa_supported(isa) != 1) continue;
        CHECK(serval_set_forced_isa(isa) == SERVAL_STATUS_OK);

        ScopedFountainDecoder dec;
        REQUIRE(serval_fountain_decoder_create(K, S, nullptr, dec.out()) == SERVAL_STATUS_OK);
        for (uint32_t i = 20u; i < K; ++i) {
            CHECK(serval_fountain_decoder_add_packet(dec.get(), i, src.data() + i * S, S) == SERVAL_STATUS_OK);
        }
        for (uint32_t r = 0u; r < 20u; ++r) {
            REQUIRE(lens[r] == mw);
            CHECK(serval_fountain_decoder_add_packet(
                      dec.get(), K + 200u + r, scalar_reps.data() + r * mw, lens[r]) == SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> rec(K * S);
        CHECK(serval_fountain_decoder_decode_contiguous(dec.get(), rec.data(), rec.size(), 0u) ==
              SERVAL_STATUS_OK);
        CHECK(std::memcmp(src.data(), rec.data(), src.size()) == 0);
    }

    serval_clear_forced_isa();
    CHECK(serval_active_isa() == host_max);
}

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
// ============================================================================
// Test 10 (Whitebox Only): Pool Failure Injection, Dispatch Observer & K=1 Scratch
// ============================================================================
struct DispatchLog {
    struct Entry {
        uint64_t dispatch_id;
        uint32_t worker_id;
        size_t begin;
        size_t end;
        size_t total_begin;
        size_t total_end;
        uint64_t os_tid;
        int is_exit;
    };
    std::mutex mu;
    std::vector<Entry> entries;
    std::atomic<int> in_flight{0};

    void clear() {
        std::lock_guard<std::mutex> lk(mu);
        entries.clear();
    }
};

void verify_dispatch_partitions(DispatchLog& log,
                                uint32_t expected_threads,
                                bool require_helpers,
                                const char* op_name) {
    // Process-fatal fail-fast if any worker is still in flight so caller NEVER races
    // a late writer by reading output buffers or destroying `log`!
    const int inflight = log.in_flight.load(std::memory_order_acquire);
    if (inflight != 0) {
        std::fprintf(stderr, "FATAL: dispatch %s returned with in_flight=%d\n", op_name, inflight);
        std::abort();
    }
    std::vector<DispatchLog::Entry> snap;
    {
        std::lock_guard<std::mutex> lk(log.mu);
        snap = log.entries;
    }
    if (snap.empty()) {
        std::fprintf(stderr, "FATAL: DISPATCH EMPTY for %s\n", op_name);
        std::abort();
    }
    std::set<uint64_t> dids;
    for (const auto& e : snap) {
        CHECK(e.begin < e.end);
        CHECK(e.is_exit == 0 || e.is_exit == 1);
        dids.insert(e.dispatch_id);
    }
    bool saw_multi_thread_dispatch = false;
    for (uint64_t did : dids) {
        std::vector<DispatchLog::Entry> enters;
        std::vector<DispatchLog::Entry> exits;
        for (const auto& e : snap) {
            if (e.dispatch_id == did) {
                if (e.is_exit == 0) {
                    enters.push_back(e);
                } else {
                    exits.push_back(e);
                }
            }
        }
        if (enters.empty() || enters.size() != exits.size()) {
            std::fprintf(stderr,
                         "FATAL: incomplete dispatch %s did=%llu enters=%zu exits=%zu\n",
                         op_name, static_cast<unsigned long long>(did),
                         enters.size(), exits.size());
            std::abort();
        }
        auto by_begin = [](const DispatchLog::Entry& a, const DispatchLog::Entry& b) {
            return a.begin < b.begin;
        };
        std::sort(enters.begin(), enters.end(), by_begin);
        std::sort(exits.begin(), exits.end(), by_begin);

        std::set<uint32_t> wids;
        std::set<uint64_t> did_tids;
        uint32_t did_max_wid = 0u;
        const size_t tb = enters[0].total_begin;
        const size_t te = enters[0].total_end;
        CHECK(enters[0].begin == tb);
        size_t cur = tb;
        for (size_t i = 0u; i < enters.size(); ++i) {
            const auto& en = enters[i];
            CHECK(en.total_begin == tb && en.total_end == te);
            CHECK(en.begin == cur);  // Exact once-only disjoint contiguous partition!
            CHECK(wids.insert(en.worker_id).second);  // Distinct worker IDs within dispatch!
            did_tids.insert(en.os_tid);
            if (en.worker_id > did_max_wid) did_max_wid = en.worker_id;
            const auto& ex = exits[i];
            CHECK(ex.worker_id == en.worker_id && ex.begin == en.begin && ex.end == en.end &&
                  ex.total_begin == en.total_begin && ex.total_end == en.total_end &&
                  ex.os_tid == en.os_tid);
            cur = en.end;
        }
        if (cur != te) {
            std::fprintf(stderr,
                         "FATAL: incomplete range coverage in %s did=%llu cur=%zu te=%zu\n",
                         op_name, static_cast<unsigned long long>(did), cur, te);
            std::abort();
        }
        // Every eligible top-level dispatch MUST use min(expected_threads, te - tb)
        // partitions, each executing on its own distinct OS thread!
        const size_t expected_parts = std::min<size_t>(expected_threads, te - tb);
        CHECK(enters.size() == expected_parts);
        CHECK(did_tids.size() == enters.size());
        if (enters.size() >= 2u && did_tids.size() == enters.size() && did_max_wid >= 1u) {
            saw_multi_thread_dispatch = true;
        }
    }
    if (require_helpers) {
        CHECK(saw_multi_thread_dispatch);
    }
}

void dispatch_observer_cb(void* raw_ctx,
                          uint64_t dispatch_id,
                          uint32_t worker_id,
                          size_t begin,
                          size_t end,
                          size_t total_begin,
                          size_t total_end,
                          uint64_t os_tid,
                          int is_exit) {
    auto* log = static_cast<DispatchLog*>(raw_ctx);
    if (is_exit == 0) {
        log->in_flight.fetch_add(1, std::memory_order_acq_rel);
    }
    {
        std::lock_guard<std::mutex> lk(log->mu);
        log->entries.push_back(DispatchLog::Entry{
            dispatch_id, worker_id, begin, end, total_begin, total_end, os_tid, is_exit});
    }
    if (is_exit != 0) {
        log->in_flight.fetch_sub(1, std::memory_order_acq_rel);
    }
}

struct ScopedHooksCleanup {
    ~ScopedHooksCleanup() noexcept {
        serval_c_test_set_pool_fail_injection(0, 0u);
        serval_c_test_set_dispatch_observer(nullptr, nullptr);
    }
};

void test_whitebox_pool_injection_dispatch_and_k1_scratch() {
    ScopedHooksCleanup cleanup;

    // 10a. K=1 minimal 64-byte scratch sentinel verification across odd sizes
    for (size_t s : {size_t{1u}, size_t{5u}, size_t{1409u}}) {
        ScopedFountainEncoder k1;
        REQUIRE(serval_fountain_encoder_create(1u, s, nullptr, k1.out()) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_encoder_scratch_capacity(k1.get()) == 64u);
    }

    // 10b. CThreadPool failure injection on create() and all 4 handle reset()s
    //      Modes: mode=1 (pool alloc OOM), mode=2 fail_after={0, 1, 2} (partial worker startup rollback!)
    struct FailSpec {
        int mode;
        uint32_t fail_after;
    };
    const FailSpec specs[] = {
        {1, 0u},
        {2, 0u},
        {2, 1u},
        {2, 2u},
    };

    for (const FailSpec& sp : specs) {
        // Test create() failure rollback on all 4 handle types (using RAII owners + worker lifecycle tracking!)
        serval_fountain_config_t fcfg4{};
        serval_fountain_config_default(&fcfg4);
        fcfg4.num_threads = 4u;
        serval_stream_config_t scfg4{};
        serval_stream_config_default(&scfg4);
        scfg4.window_size = 32u;
        scfg4.packet_bytes = 33u;
        scfg4.num_threads = 4u;

        uint64_t ws_before = 0u, we_before = 0u, wj_before = 0u;
        serval_c_test_pool_worker_lifecycle_counts(&ws_before, &we_before, &wj_before);

        serval_c_test_set_pool_fail_injection(sp.mode, sp.fail_after);
        ScopedFountainEncoderSentinelOut fe;
        ScopedFountainDecoderSentinelOut fd;
        ScopedStreamEncoderSentinelOut se;
        ScopedStreamDecoderSentinelOut sd;
        CHECK(serval_fountain_encoder_create(8u, 33u, &fcfg4, fe.arm()) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(fe.is_null());
        CHECK(serval_fountain_decoder_create(8u, 33u, &fcfg4, fd.arm()) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(fd.is_null());
        CHECK(serval_stream_encoder_create(&scfg4, se.arm()) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(se.is_null());
        CHECK(serval_stream_decoder_create(&scfg4, nullptr, nullptr, sd.arm()) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(sd.is_null());
        serval_c_test_set_pool_fail_injection(0, 0u);

        uint64_t ws_after = 0u, we_after = 0u, wj_after = 0u;
        serval_c_test_pool_worker_lifecycle_counts(&ws_after, &we_after, &wj_after);
        // Every partially spawned worker across all 4 failed creates MUST have exited AND been joined/closed (0 orphans)!
        CHECK((ws_after - ws_before) == (we_after - we_before));
        CHECK((ws_after - ws_before) == (wj_after - wj_before));
        if (sp.mode == 2) {
            CHECK((ws_after - ws_before) == 4u * static_cast<uint64_t>(sp.fail_after));
        }

        // Test transactional reset() rollback (2T live handles -> failing 4T reset + larger K!)
        // Declare cb_cnt BEFORE sdec so callback context outlives registered handle on any exit!
        serval_fountain_config_t fcfg2{};
        serval_fountain_config_default(&fcfg2);
        fcfg2.num_threads = 2u;
        serval_stream_config_t scfg2 = scfg4;
        scfg2.num_threads = 2u;

        SimpleCbCounter cb_cnt{};
        ScopedFountainEncoder fenc;
        ScopedFountainDecoder fdec;
        ScopedStreamEncoder senc;
        ScopedStreamDecoder sdec;
        REQUIRE(serval_fountain_encoder_create(4u, 33u, &fcfg2, fenc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_create(4u, 33u, &fcfg2, fdec.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_create(&scfg2, senc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&scfg2, &simple_count_cb, &cb_cnt, sdec.out()) ==
                SERVAL_STATUS_OK);

        std::vector<uint8_t> src(4u * 33u);
        fill_pattern(src.data(), src.size(), 9100u + sp.fail_after);
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(fenc.get(), src.data(), src.size(), 0u) ==
                SERVAL_STATUS_OK);
        const size_t exp_pre_w = serval_fountain_repair_wire_bytes_for_index(33u, 4u, 0u);
        REQUIRE(exp_pre_w == 33u);
        uint8_t pre_rep[36]{};
        size_t pre_w = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(fenc.get(), 0u, pre_rep, sizeof(pre_rep), &pre_w) ==
                SERVAL_STATUS_OK);
        REQUIRE(pre_w == exp_pre_w);
        REQUIRE(serval_fountain_decoder_add_packet(fdec.get(), 0u, src.data(), 33u) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_add_packet(fdec.get(), 1u, src.data() + 33u, 33u) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_add_packet(fdec.get(), 2u, src.data() + 66u, 33u) == SERVAL_STATUS_OK);

        // Seed StreamDecoder with a NON-EMPTY recovery FIFO (recover seq 0 without popping!)
        // AND an unresolved erasure (seq 1) + non-zero stats before injecting reset() failure!
        REQUIRE(serval_stream_encoder_add_source_packet(senc.get(), 0u, src.data(), 33u) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_add_source_packet(senc.get(), 1u, src.data() + 33u, 33u) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_add_source_packet(senc.get(), 2u, src.data() + 66u, 33u) == SERVAL_STATUS_OK);
        // Feed only seq 2 to decoder, emit 1 repair covering [0, 3) -> holds; then drop seq 1, give repair on [0, 1)?
        // Simpler: recover seq 0 before adding seq 1:
        // Reset senc/sdec for clean 2-step seeding:
        // Step 1: send seq 0 on encoder only (dropped), emit repair r0 covering [0, 1) -> recovers seq 0 into FIFO!
        REQUIRE(serval_stream_encoder_reset(senc.get(), nullptr) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_add_source_packet(senc.get(), 0u, src.data(), 33u) == SERVAL_STATUS_OK);
        uint8_t srep0[34]{};
        serval_stream_repair_header_t shdr0{};
        REQUIRE(serval_stream_encoder_emit_repair(senc.get(), srep0, sizeof(srep0), &shdr0) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_add_repair_packet(sdec.get(), &shdr0, srep0, sizeof(srep0)) ==
                SERVAL_STATUS_OK);
        CHECK(cb_cnt.count == 1u && cb_cnt.last_seq == 0u);
        CHECK(serval_stream_decoder_recovered_count(sdec.get()) == 1u);

        // Step 2: send seqs 1..3 on encoder, drop seq 1 on decoder (so seq 1 awaits next repair!)
        for (uint64_t q = 1u; q < 4u; ++q) {
            REQUIRE(serval_stream_encoder_add_source_packet(senc.get(), q, src.data() + q * 33u, 33u) ==
                    SERVAL_STATUS_OK);
            if (q != 1u) {
                REQUIRE(serval_stream_decoder_add_source_packet(sdec.get(), q, src.data() + q * 33u, 33u) ==
                        SERVAL_STATUS_OK);
            }
        }
        serval_stream_decoder_stats_t pre_sstats{};
        REQUIRE(serval_stream_decoder_stats(sdec.get(), &pre_sstats) == SERVAL_STATUS_OK);
        CHECK(pre_sstats.source_received == 2u);
        CHECK(pre_sstats.repairs_received == 1u);
        CHECK(pre_sstats.packets_recovered == 1u);

        // Inject failure while resetting all 4 handles to 4 threads (+ larger K=64 on Fountain!)
        serval_c_test_pool_worker_lifecycle_counts(&ws_before, &we_before, &wj_before);
        serval_c_test_set_pool_fail_injection(sp.mode, sp.fail_after);
        CHECK(serval_fountain_encoder_reset(fenc.get(), 64u, 33u, &fcfg4) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(serval_fountain_decoder_reset(fdec.get(), 64u, 33u, &fcfg4) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(serval_stream_encoder_reset(senc.get(), &scfg4) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(serval_stream_decoder_reset(sdec.get(), &scfg4, nullptr, nullptr) ==
              SERVAL_STATUS_OUT_OF_MEMORY);
        serval_c_test_set_pool_fail_injection(0, 0u);
        serval_c_test_pool_worker_lifecycle_counts(&ws_after, &we_after, &wj_after);
        // Zero orphan workers or unjoined thread handles leaked by failed replacement pools!
        CHECK((ws_after - ws_before) == (we_after - we_before));
        CHECK((ws_after - ws_before) == (wj_after - wj_before));
        if (sp.mode == 2) {
            CHECK((ws_after - ws_before) == 4u * static_cast<uint64_t>(sp.fail_after));
        }

        // Verify live 2T pools, old packets, stats, non-empty FIFO, and callbacks ALL survived intact!
        CHECK(serval_fountain_encoder_num_threads(fenc.get()) == 2u);
        CHECK(serval_c_test_fountain_encoder_pool_workers(fenc.get()) == 1u);
        CHECK(serval_fountain_encoder_source_count(fenc.get()) == 4u);
        uint8_t post_rep[36]{};
        size_t post_w = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(fenc.get(), 0u, post_rep, sizeof(post_rep), &post_w) ==
                SERVAL_STATUS_OK);
        REQUIRE(post_w == exp_pre_w);
        CHECK(std::memcmp(pre_rep, post_rep, exp_pre_w) == 0);

        CHECK(serval_fountain_decoder_num_threads(fdec.get()) == 2u);
        CHECK(serval_c_test_fountain_decoder_pool_workers(fdec.get()) == 1u);
        CHECK(serval_fountain_decoder_source_count(fdec.get()) == 4u);
        REQUIRE(serval_fountain_decoder_add_packet(fdec.get(), 4u, pre_rep, exp_pre_w) == SERVAL_STATUS_OK);
        std::vector<uint8_t> rec4(4u * 33u, 0u);
        REQUIRE(serval_fountain_decoder_decode_contiguous(fdec.get(), rec4.data(), rec4.size(), 0u) ==
                SERVAL_STATUS_OK);
        CHECK(std::memcmp(src.data(), rec4.data(), src.size()) == 0);

        CHECK(serval_stream_encoder_num_threads(senc.get()) == 2u);
        CHECK(serval_c_test_stream_encoder_pool_workers(senc.get()) == 1u);
        CHECK(serval_stream_decoder_num_threads(sdec.get()) == 2u);
        CHECK(serval_c_test_stream_decoder_pool_workers(sdec.get()) == 1u);

        // Non-empty FIFO & all 9 stats fields survived failed reset unchanged!
        CHECK(serval_stream_decoder_recovered_count(sdec.get()) == 1u);
        serval_stream_decoder_stats_t post_sstats{};
        REQUIRE(serval_stream_decoder_stats(sdec.get(), &post_sstats) == SERVAL_STATUS_OK);
        CHECK(std::memcmp(&pre_sstats, &post_sstats, sizeof(pre_sstats)) == 0);
        uint64_t pseq = 0u;
        uint8_t spkt[33]{};
        size_t sgot = 0u;
        REQUIRE(serval_stream_decoder_pop_recovered(sdec.get(), &pseq, spkt, sizeof(spkt), &sgot) ==
                SERVAL_STATUS_OK);
        CHECK(pseq == 0u && sgot == 33u && std::memcmp(spkt, src.data(), 33u) == 0);

        // Subsequent repair recovers seq 1 & invokes surviving callback!
        uint8_t srep[34]{};
        serval_stream_repair_header_t shdr{};
        REQUIRE(serval_stream_encoder_emit_repair(senc.get(), srep, sizeof(srep), &shdr) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_add_repair_packet(sdec.get(), &shdr, srep, sizeof(srep)) ==
                SERVAL_STATUS_OK);
        CHECK(cb_cnt.count == 2u && cb_cnt.last_seq == 1u);
        REQUIRE(serval_stream_decoder_pop_recovered(sdec.get(), &pseq, spkt, sizeof(spkt), &sgot) ==
                SERVAL_STATUS_OK);
        CHECK(pseq == 1u && sgot == 33u && std::memcmp(spkt, src.data() + 33u, 33u) == 0);
    }

    // 10c. Dispatch observer: verify REAL helper-thread execution per individual operation
    //      (entry+exit pairing, distinct OS TIDs & helper worker_id > 0 within the SAME dispatch_id,
    //       exact disjoint once-only range coverage, and in_flight == 0 on return!)
    DispatchLog log;
    serval_c_test_set_dispatch_observer(&dispatch_observer_cb, &log);

    // Fountain 4T: verify encode, emit, AND decode EACH independently!
    {
        const uint32_t K = 512u;
        const size_t S = 1409u;
        const size_t max_w = serval_fountain_max_repair_wire_bytes(S);
        REQUIRE(max_w == expected_fountain_max_wire(S));
        const uint32_t R = 256u;
        std::vector<uint8_t> src(K * S);
        fill_pattern(src.data(), src.size(), 10101u);

        serval_fountain_config_t cfg4{};
        serval_fountain_config_default(&cfg4);
        cfg4.num_threads = 4u;
        ScopedFountainEncoder enc;
        ScopedFountainDecoder dec;
        REQUIRE(serval_fountain_encoder_create(K, S, &cfg4, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_create(K, S, &cfg4, dec.out()) == SERVAL_STATUS_OK);

        log.clear();
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(enc.get(), src.data(), src.size(), 0u) ==
                SERVAL_STATUS_OK);
        verify_dispatch_partitions(log, 4u, true, "fountain_encode");

        log.clear();
        std::vector<uint8_t> reps(R * max_w);
        std::vector<size_t> lens(R, 0u);
        REQUIRE(serval_fountain_encoder_emit_repair_batch_contiguous(
                    enc.get(), 0u, R, reps.data(), reps.size(), max_w, lens.data()) == SERVAL_STATUS_OK);
        verify_dispatch_partitions(log, 4u, true, "fountain_emit");

        for (uint32_t i = R; i < K; ++i) {
            REQUIRE(serval_fountain_decoder_add_packet(dec.get(), i, src.data() + i * S, S) ==
                    SERVAL_STATUS_OK);
        }
        for (uint32_t r = 0u; r < R; ++r) {
            REQUIRE(lens[r] == max_w);
            REQUIRE(serval_fountain_decoder_add_packet(
                        dec.get(), K + r, reps.data() + r * max_w, lens[r]) == SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> rec(K * S, 0u);
        // Clear IMMEDIATELY before decode and verify completion BEFORE reading `rec`!
        log.clear();
        REQUIRE(serval_fountain_decoder_decode_contiguous(dec.get(), rec.data(), rec.size(), 0u) ==
                SERVAL_STATUS_OK);
        verify_dispatch_partitions(log, 4u, true, "fountain_decode");
        CHECK(std::memcmp(src.data(), rec.data(), src.size()) == 0);
    }

    // Stream 4T: verify emit AND decode EACH independently!
    // Use S = 32768 (GF16 l_bytes = 16384 = 4 * 4096 preferred slab, W*S = 4 MiB) so BOTH
    // StreamEncoder AND StreamDecoder exceed the core parallel slab & CCD thresholds!
    {
        const uint32_t W = 128u;
        const size_t S = 32768u;
        const uint32_t kBurst = 32u;
        const size_t wire = serval_stream_repair_wire_bytes(S, SERVAL_STREAM_PARITY_GF16);
        REQUIRE(wire == expected_stream_wire(S, SERVAL_STREAM_PARITY_GF16));
        std::vector<uint8_t> truth(W * S);
        fill_pattern(truth.data(), truth.size(), 20202u);

        serval_stream_config_t cfg4{};
        serval_stream_config_default(&cfg4);
        cfg4.window_size = W;
        cfg4.packet_bytes = S;
        cfg4.num_threads = 4u;
        ScopedStreamEncoder enc;
        ScopedStreamDecoder dec;
        REQUIRE(serval_stream_encoder_create(&cfg4, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg4, nullptr, nullptr, dec.out()) == SERVAL_STATUS_OK);

        for (uint64_t q = 0u; q < W; ++q) {
            REQUIRE(serval_stream_encoder_add_source_packet(enc.get(), q, truth.data() + q * S, S) ==
                    SERVAL_STATUS_OK);
            if (q < 40u || q >= 40u + kBurst) {
                REQUIRE(serval_stream_decoder_add_source_packet(dec.get(), q, truth.data() + q * S, S) ==
                        SERVAL_STATUS_OK);
            }
        }

        std::vector<uint8_t> reps(kBurst * wire);
        std::vector<serval_stream_repair_header_t> hdrs(kBurst);
        log.clear();
        REQUIRE(serval_stream_encoder_emit_repair_batch_contiguous(
                    enc.get(), kBurst, reps.data(), reps.size(), 0u, hdrs.data()) == SERVAL_STATUS_OK);
        verify_dispatch_partitions(log, 4u, true, "stream_emit");

        log.clear();
        REQUIRE(serval_stream_decoder_add_repair_batch_contiguous(
                    dec.get(), hdrs.data(), reps.data(), reps.size(), 0u, kBurst) == SERVAL_STATUS_OK);
        verify_dispatch_partitions(log, 4u, true, "stream_decode");
        CHECK(serval_stream_decoder_recovered_count(dec.get()) == kBurst);
    }

    // Quiescently unregister dispatch observer before `log` goes out of scope!
    serval_c_test_set_dispatch_observer(nullptr, nullptr);

    // 10d. Verify ZERO retained caller pointers in handle-owned pointer/interval buffers,
    //      call-scoped Fountain scratch (including pointer-form paths, fresh-encoder comparison,
    //      invalidation on reuse/reset, & post-staging error paths!), and cleared Stream callback user_ctx!
    {
        const uint32_t K = 8u;
        const size_t S = 37u;
        const size_t mw = serval_fountain_max_repair_wire_bytes(S);
        REQUIRE(mw == expected_fountain_max_wire(S));
        std::vector<uint8_t> src(K * S);
        fill_pattern(src.data(), src.size(), 55555u);
        ScopedFountainEncoder fenc;
        ScopedFountainDecoder fdec;
        REQUIRE(serval_fountain_encoder_create(K, S, nullptr, fenc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_decoder_create(K, S, nullptr, fdec.out()) == SERVAL_STATUS_OK);
        // Fresh handle arrays must already hold live zero-initialized elements!
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);
        CHECK(serval_c_test_fountain_decoder_ptrs_cleared(fdec.get()) == 1);

        // Pointer-form encode_block with distinct rows: verify repair oracle BEFORE reset!
        const uint8_t* src_ptrs[8];
        for (uint32_t i = 0u; i < K; ++i) src_ptrs[i] = src.data() + i * S;
        REQUIRE(serval_fountain_encoder_encode_block(fenc.get(), src_ptrs, K) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);
        {
            uint8_t ptr_rep[40]{};
            size_t ptr_w = 0u;
            REQUIRE(serval_fountain_encoder_emit_repair(fenc.get(), 0u, ptr_rep, sizeof(ptr_rep), &ptr_w) ==
                    SERVAL_STATUS_OK);
            REQUIRE(ptr_w == S);
            ScopedFountainDecoder ptr_dec;
            REQUIRE(serval_fountain_decoder_create(K, S, nullptr, ptr_dec.out()) == SERVAL_STATUS_OK);
            for (uint32_t i = 1u; i < K; ++i) {
                REQUIRE(serval_fountain_decoder_add_packet(ptr_dec.get(), i, src.data() + i * S, S) ==
                        SERVAL_STATUS_OK);
            }
            REQUIRE(serval_fountain_decoder_add_packet(ptr_dec.get(), K, ptr_rep, ptr_w) ==
                    SERVAL_STATUS_OK);
            std::vector<uint8_t> ptr_rec(K * S, 0u);
            REQUIRE(serval_fountain_decoder_decode_contiguous(ptr_dec.get(), ptr_rec.data(), ptr_rec.size(), 0u) ==
                    SERVAL_STATUS_OK);
            CHECK(std::memcmp(ptr_rec.data(), src.data(), src.size()) == 0);
        }
        REQUIRE(serval_fountain_encoder_reset(fenc.get(), K, S, nullptr) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(fenc.get(), src.data(), src.size(), 0u) ==
                SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);

        // Contiguous & pointer-form emit_repair_batch + post-staging overlap error!
        std::vector<uint8_t> reps(16u * mw, 0u);
        std::vector<size_t> lens(16u, 0u);
        uint8_t* rep_ptrs[16];
        size_t rep_caps[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            rep_ptrs[i] = reps.data() + i * mw;
            rep_caps[i] = mw;
        }
        REQUIRE(serval_fountain_encoder_emit_repair_batch_contiguous(
                    fenc.get(), 0u, K, reps.data(), K * mw, mw, lens.data()) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);
        REQUIRE(serval_fountain_encoder_emit_repair_batch(
                    fenc.get(), 0u, K, rep_ptrs, rep_caps, lens.data()) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);
        // Error AFTER staging intervals_buf (duplicate output pointer at end of batch):
        uint8_t* dup_rep_ptrs[4] = {rep_ptrs[0], rep_ptrs[1], rep_ptrs[2], rep_ptrs[0]};
        CHECK(serval_fountain_encoder_emit_repair_batch(
                  fenc.get(), 0u, 4u, dup_rep_ptrs, rep_caps, lens.data()) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);

        // Pointer-form & contiguous emit_repair_set: verify scratch WAS used (last_scratch_hwm > 0),
        // ALL touched scratch bytes were securely erased to 0, AND subsequent 1-packet emit matches
        // an identical fresh encoder (strictly smaller than the 16-packet scattered call)!
        const uint32_t ridxs16[16] = {0u, 1u, 2u, 3u, 250u, 260u, 261u, 262u,
                                      65536u, 65537u, 70000u, 80000u, 90000u, 100000u, 110000u, 120000u};
        REQUIRE(serval_fountain_encoder_emit_repair_set(
                    fenc.get(), ridxs16, 16u, rep_ptrs, rep_caps, lens.data()) == SERVAL_STATUS_OK);
        const size_t hwm_big = serval_c_test_fountain_encoder_last_scratch_hwm(fenc.get());
        CHECK(hwm_big > 0u);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);

        const uint32_t ridxs1[1] = {0u};
        REQUIRE(serval_fountain_encoder_emit_repair_set_contiguous(
                    fenc.get(), ridxs1, 1u, reps.data(), mw, mw, lens.data()) == SERVAL_STATUS_OK);
        const size_t hwm_small = serval_c_test_fountain_encoder_last_scratch_hwm(fenc.get());
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);

        // Compare small-call hwm against an identical fresh encoder!
        ScopedFountainEncoder fenc_fresh;
        REQUIRE(serval_fountain_encoder_create(K, S, nullptr, fenc_fresh.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(fenc_fresh.get(), src.data(), src.size(), 0u) ==
                SERVAL_STATUS_OK);
        std::vector<uint8_t> fresh_rep(mw, 0u);
        size_t fresh_len = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair_set_contiguous(
                    fenc_fresh.get(), ridxs1, 1u, fresh_rep.data(), mw, mw, &fresh_len) == SERVAL_STATUS_OK);
        const size_t hwm_fresh = serval_c_test_fountain_encoder_last_scratch_hwm(fenc_fresh.get());
        CHECK(hwm_small > 0u && hwm_small == hwm_fresh && hwm_small < hwm_big);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc_fresh.get()) == 1);

        // Ordinary emit_repair_batch repurposes scratch -> MUST invalidate last_scratch_hwm to 0
        // so ptrs_cleared never flags codec data as retained pointers!
        REQUIRE(serval_fountain_encoder_emit_repair_batch(
                    fenc.get(), 0u, K, rep_ptrs, rep_caps, lens.data()) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_encoder_last_scratch_hwm(fenc.get()) == 0u);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);

        // Growing reset replaces scratch arena after non-zero emit_repair_set -> MUST invalidate hwm to 0!
        REQUIRE(serval_fountain_encoder_emit_repair_set_contiguous(
                    fenc_fresh.get(), ridxs1, 1u, fresh_rep.data(), mw, mw, &fresh_len) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_encoder_last_scratch_hwm(fenc_fresh.get()) > 0u);
        REQUIRE(serval_fountain_encoder_reset(fenc_fresh.get(), 64u, 64u, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_encoder_last_scratch_hwm(fenc_fresh.get()) == 0u);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc_fresh.get()) == 1);

        // Pointer-form emit_repair_set post-staging error (overlap on last pointer):
        CHECK(serval_fountain_encoder_emit_repair_set(
                  fenc.get(), ridxs16, 4u, dup_rep_ptrs, rep_caps, lens.data()) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_c_test_fountain_encoder_ptrs_cleared(fenc.get()) == 1);

        // FountainDecoder: pointer-form & contiguous decode_block / decode + post-staging errors!
        uint32_t pids[8];
        for (uint32_t i = 0u; i < K; ++i) pids[i] = i;
        std::vector<uint8_t> rec(K * S, 0u);
        uint8_t* rec_ptrs[8];
        for (uint32_t i = 0u; i < K; ++i) rec_ptrs[i] = rec.data() + i * S;

        REQUIRE(serval_fountain_decoder_decode_block(
                    fdec.get(), pids, src_ptrs, nullptr, K, rec_ptrs, K) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_decoder_ptrs_cleared(fdec.get()) == 1);
        REQUIRE(serval_fountain_decoder_decode(fdec.get(), rec_ptrs, K) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_decoder_ptrs_cleared(fdec.get()) == 1);
        // Post-staging error on pointer-form decode_block (duplicate packet ID after intervals_buf staged!):
        uint32_t dup_pids[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 0u};
        CHECK(serval_fountain_decoder_decode_block(
                  fdec.get(), dup_pids, src_ptrs, nullptr, K, rec_ptrs, K) == SERVAL_STATUS_DUPLICATE_PACKET);
        CHECK(serval_c_test_fountain_decoder_ptrs_cleared(fdec.get()) == 1);
        // Post-staging error on pointer-form decode_block (overlap on last output pointer):
        uint8_t* bad_rec_ptrs[8] = {rec_ptrs[0], rec_ptrs[1], rec_ptrs[2], rec_ptrs[3],
                                    rec_ptrs[4], rec_ptrs[5], rec_ptrs[6], rec_ptrs[0]};
        CHECK(serval_fountain_decoder_decode_block(
                  fdec.get(), pids, src_ptrs, nullptr, K, bad_rec_ptrs, K) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_c_test_fountain_decoder_ptrs_cleared(fdec.get()) == 1);

        REQUIRE(serval_fountain_decoder_decode_block_contiguous(
                    fdec.get(), pids, src.data(), src.size(), S, nullptr, K, rec.data(), rec.size(), 0u) ==
                SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_decoder_ptrs_cleared(fdec.get()) == 1);
        REQUIRE(serval_fountain_decoder_decode_contiguous(fdec.get(), rec.data(), rec.size(), 0u) ==
                SERVAL_STATUS_OK);
        CHECK(serval_c_test_fountain_decoder_ptrs_cleared(fdec.get()) == 1);
        CHECK(serval_fountain_decoder_decode_block_contiguous(
                  fdec.get(), dup_pids, src.data(), src.size(), S, nullptr, K, rec.data(), rec.size(), 0u) ==
              SERVAL_STATUS_DUPLICATE_PACKET);
        CHECK(serval_c_test_fountain_decoder_ptrs_cleared(fdec.get()) == 1);

        // StreamEncoder & StreamDecoder: pointer-form & contiguous batches + post-staging errors + NULL cb user_ctx wipe!
        serval_stream_config_t scfg{};
        serval_stream_config_default(&scfg);
        scfg.window_size = 32u;
        scfg.packet_bytes = S;
        const size_t sw = serval_stream_repair_wire_bytes(S, scfg.parity_field);
        REQUIRE(sw == expected_stream_wire(S, scfg.parity_field));
        int dummy_ctx = 42;
        SimpleCbCounter cb_cnt_clear{};  // Declared BEFORE sdec so context outlives handle on any exit!
        ScopedStreamEncoder senc;
        ScopedStreamDecoder sdec;
        REQUIRE(serval_stream_encoder_create(&scfg, senc.out()) == SERVAL_STATUS_OK);
        // 1) create() with on_recover == NULL + non-NULL user_ctx MUST NOT retain dummy_ctx!
        REQUIRE(serval_stream_decoder_create(&scfg, nullptr, &dummy_ctx, sdec.out()) == SERVAL_STATUS_OK);
        serval_stream_recover_fn obs_cb = &simple_count_cb;
        void* obs_ctx = &dummy_ctx;
        serval_c_test_stream_decoder_callback_state(sdec.get(), &obs_cb, &obs_ctx);
        CHECK(obs_cb == nullptr && obs_ctx == nullptr);
        CHECK(serval_c_test_stream_decoder_ptrs_cleared(sdec.get()) == 1);
        // 2) Install REAL callback + context (verify stored pair), then unregister with (NULL, &dummy_ctx) -> BOTH MUST be NULL!
        REQUIRE(serval_stream_decoder_set_recover_callback(sdec.get(), &simple_count_cb, &cb_cnt_clear) ==
                SERVAL_STATUS_OK);
        serval_c_test_stream_decoder_callback_state(sdec.get(), &obs_cb, &obs_ctx);
        CHECK(obs_cb == &simple_count_cb && obs_ctx == &cb_cnt_clear);
        CHECK(serval_stream_decoder_set_recover_callback(sdec.get(), nullptr, &dummy_ctx) == SERVAL_STATUS_OK);
        serval_c_test_stream_decoder_callback_state(sdec.get(), &obs_cb, &obs_ctx);
        CHECK(obs_cb == nullptr && obs_ctx == nullptr);
        CHECK(serval_c_test_stream_decoder_ptrs_cleared(sdec.get()) == 1);
        // 3) Re-install REAL callback + context (verify stored pair), then reset() to (NULL, &dummy_ctx) -> BOTH MUST be NULL!
        REQUIRE(serval_stream_decoder_set_recover_callback(sdec.get(), &simple_count_cb, &cb_cnt_clear) ==
                SERVAL_STATUS_OK);
        serval_c_test_stream_decoder_callback_state(sdec.get(), &obs_cb, &obs_ctx);
        CHECK(obs_cb == &simple_count_cb && obs_ctx == &cb_cnt_clear);
        REQUIRE(serval_stream_decoder_reset(sdec.get(), nullptr, nullptr, &dummy_ctx) == SERVAL_STATUS_OK);
        serval_c_test_stream_decoder_callback_state(sdec.get(), &obs_cb, &obs_ctx);
        CHECK(obs_cb == nullptr && obs_ctx == nullptr);
        CHECK(serval_c_test_stream_decoder_ptrs_cleared(sdec.get()) == 1);

        for (uint64_t q = 0u; q < 8u; ++q) {
            REQUIRE(serval_stream_encoder_add_source_packet(senc.get(), q, src.data() + q * S, S) ==
                    SERVAL_STATUS_OK);
            if (q >= 2u) {
                REQUIRE(serval_stream_decoder_add_source_packet(sdec.get(), q, src.data() + q * S, S) ==
                        SERVAL_STATUS_OK);
            }
        }
        std::vector<uint8_t> srep(2u * sw);
        uint8_t* srep_ptrs[2] = {srep.data(), srep.data() + sw};
        const size_t srep_caps[2] = {sw, sw};
        serval_stream_repair_header_t shdrs[2]{};
        // Pointer-form emit + post-staging overlap error:
        uint8_t* srep_dup_ptrs[2] = {srep.data(), srep.data()};
        CHECK(serval_stream_encoder_emit_repair_batch(
                  senc.get(), 2u, srep_dup_ptrs, srep_caps, shdrs) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_c_test_stream_encoder_ptrs_cleared(senc.get()) == 1);
        REQUIRE(serval_stream_encoder_emit_repair_batch(
                    senc.get(), 2u, srep_ptrs, srep_caps, shdrs) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_stream_encoder_ptrs_cleared(senc.get()) == 1);
        REQUIRE(serval_stream_encoder_emit_repair_batch_contiguous(
                    senc.get(), 2u, srep.data(), srep.size(), 0u, shdrs) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_stream_encoder_ptrs_cleared(senc.get()) == 1);

        // Post-staging core rejection on BOTH StreamDecoder repair batch forms (invalid header reserved != 0
        // rejected by core AFTER ptrs_buf is staged!):
        serval_stream_repair_header_t bad_shdrs[2] = {shdrs[0], shdrs[1]};
        bad_shdrs[0].reserved = 1u;
        const uint8_t* const_srep_ptrs[2] = {srep.data(), srep.data() + sw};
        CHECK(serval_stream_decoder_add_repair_batch(
                  sdec.get(), bad_shdrs, const_srep_ptrs, nullptr, 2u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_c_test_stream_decoder_ptrs_cleared(sdec.get()) == 1);
        CHECK(serval_stream_decoder_add_repair_batch_contiguous(
                  sdec.get(), bad_shdrs, srep.data(), srep.size(), 0u, 2u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_c_test_stream_decoder_ptrs_cleared(sdec.get()) == 1);

        REQUIRE(serval_stream_decoder_add_repair_batch(
                    sdec.get(), shdrs, const_srep_ptrs, nullptr, 2u) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_stream_decoder_ptrs_cleared(sdec.get()) == 1);
        REQUIRE(serval_stream_decoder_add_repair_batch_contiguous(
                    sdec.get(), shdrs, srep.data(), srep.size(), 0u, 2u) == SERVAL_STATUS_OK);
        CHECK(serval_c_test_stream_decoder_ptrs_cleared(sdec.get()) == 1);
    }
}
#endif

// ============================================================================
// Test 11 (Wave-2): Mode 1 Compact (M1-Var) & Session-Known-(K,S) Wire Framing
// ============================================================================
void test_wave2_fountain_compact_and_session_framing() {
    // 11a. serval_fountain_header_validate()
    CHECK(serval_fountain_header_validate(nullptr) == 0);
    const auto* wrap_fh = reinterpret_cast<const serval_fountain_packet_header_t*>(
        std::numeric_limits<uintptr_t>::max() - 3u);
    CHECK(serval_fountain_header_validate(wrap_fh) == 0);
    CHECK(serval_fountain_header_compact_size(nullptr) == 0u);
    CHECK(serval_fountain_header_compact_size(wrap_fh) == 0u);

    const serval_fountain_packet_header_t invalid_fhs[] = {
        {0u, 0u, 0u, 16u},                                // k == 0
        {0u, 0u, SERVAL_FOUNTAIN_MAX_K + 1u, 16u},        // k > MAX_K
        {0u, 0u, 4u, 0u},                                 // payload_bytes == 0
        {0u, 0xFFFFFFFFu, 3u, 16u},                       // pid out of 2^32 coord horizon for K=3 (T=4)
    };
    for (const auto& bad : invalid_fhs) {
        CHECK(serval_fountain_header_validate(&bad) == 0);
        CHECK(serval_fountain_header_compact_size(&bad) == 0u);
    }
    const serval_fountain_packet_header_t valid_edge_fhs[] = {
        {0u, 0u, 1u, 1u},
        {UINT32_MAX, 0xFFFFFFFEu, 3u, 1u},
        {0u, 0xFFFFFFFFu, 4u, 1408u},
        {1u, 0u, SERVAL_FOUNTAIN_MAX_K, 0xFFFFFFFCu},
    };
    for (const auto& ok : valid_edge_fhs) {
        CHECK(serval_fountain_header_validate(&ok) == 1);
        const size_t sz = serval_fountain_header_compact_size(&ok);
        CHECK(sz >= SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES &&
              sz <= SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES);
    }

    // 11b. Exhaustive 256-entry tag-length check
    for (uint32_t t = 0u; t < 256u; ++t) {
        const uint8_t tag = static_cast<uint8_t>(t);
        const uint32_t blk_c = tag & 0x03u;
        const uint32_t pid_c = (tag >> 2u) & 0x03u;
        const uint32_t k_c = (tag >> 4u) & 0x03u;
        const uint32_t s_c = (tag >> 6u) & 0x03u;
        const size_t got = serval_fountain_header_compact_size_from_tag(tag);
        if (k_c == 3u) {
            CHECK(got == 0u);
        } else {
            const size_t blk_b = (blk_c == 3u) ? 4u : static_cast<size_t>(blk_c);
            const size_t exp = 1u + blk_b + (pid_c + 1u) + (k_c + 1u) + (s_c + 1u);
            CHECK(got == exp);
            CHECK(got >= SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES &&
                  got <= SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES);
        }
    }

    // 11c. Compact serialize/deserialize across ALL width classes (4B..16B)
    const uint32_t blk_vals[] = {0u, 1u, 255u, 256u, 65535u, 65536u, UINT32_MAX};
    const uint32_t pid_vals[] = {0u, 255u, 256u, 65535u, 65536u, 0xFFFFFFu, 0x1000000u, 0xFFFFFFFFu};
    const uint32_t k_vals[] = {4u, 256u, 257u, 65536u, 65537u, SERVAL_FOUNTAIN_MAX_K};
    const uint32_t s_vals[] = {1u, 256u, 257u, 65536u, 65537u, 0x1000000u, 0x1000001u};
    for (uint32_t blk : blk_vals) {
        for (uint32_t pid : pid_vals) {
            for (uint32_t k : k_vals) {
                for (uint32_t s : s_vals) {
                    const serval_fountain_packet_header_t h{blk, pid, k, s};
                    const size_t need = serval_fountain_header_compact_size(&h);
                    if (serval_fountain_is_valid_packet_id(k, pid) == 0) {
                        CHECK(need == 0u);
                        continue;
                    }
                    REQUIRE(need >= 4u && need <= 16u);
                    uint8_t buf[20];
                    std::memset(buf, 0xCC, sizeof(buf));
                    size_t written = 999u;
                    CHECK(serval_fountain_header_serialize_compact(&h, buf, sizeof(buf), &written) ==
                          SERVAL_STATUS_OK);
                    CHECK(written == need);
                    CHECK(serval_fountain_header_compact_size_from_tag(buf[0]) == need);
                    // Trailing guard bytes must remain untouched!
                    for (size_t z = need; z < sizeof(buf); ++z) {
                        CHECK(buf[z] == 0xCCu);
                    }
                    serval_fountain_packet_header_t rt{};
                    size_t consumed = 999u;
                    CHECK(serval_fountain_header_deserialize_compact(buf, sizeof(buf), &rt, &consumed) ==
                          SERVAL_STATUS_OK);
                    CHECK(consumed == need);
                    CHECK(rt.block_id == h.block_id && rt.packet_id == h.packet_id &&
                          rt.k == h.k && rt.payload_bytes == h.payload_bytes);
                }
            }
        }
    }
    // Verify exact 4B minimum and 16B maximum + optional out_written/out_consumed == NULL
    {
        const serval_fountain_packet_header_t h_min{0u, 0u, 1u, 1u};
        const serval_fountain_packet_header_t h_max{
            UINT32_MAX, 0xFFFFFFFEu, SERVAL_FOUNTAIN_MAX_K, 0x1000001u};
        CHECK(serval_fountain_header_compact_size(&h_min) == SERVAL_FOUNTAIN_HEADER_COMPACT_MIN_BYTES);
        CHECK(serval_fountain_header_compact_size(&h_max) == SERVAL_FOUNTAIN_HEADER_COMPACT_MAX_BYTES);
        uint8_t buf[16]{};
        CHECK(serval_fountain_header_serialize_compact(&h_min, buf, 4u, nullptr) == SERVAL_STATUS_OK);
        serval_fountain_packet_header_t rt{};
        CHECK(serval_fountain_header_deserialize_compact(buf, 4u, &rt, nullptr) == SERVAL_STATUS_OK);
        CHECK(rt.block_id == 0u && rt.packet_id == 0u && rt.k == 1u && rt.payload_bytes == 1u);
        CHECK(serval_fountain_header_serialize_compact(&h_max, buf, 16u, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_header_deserialize_compact(buf, 16u, &rt, nullptr) == SERVAL_STATUS_OK);
        CHECK(rt.block_id == h_max.block_id && rt.packet_id == h_max.packet_id &&
              rt.k == h_max.k && rt.payload_bytes == h_max.payload_bytes);
    }

    // 11d. Error rejection, non-canonical overlong rejection, wrap > overlap precedence & untouched outputs
    {
        const serval_fountain_packet_header_t h{7u, 123u, 10u, 17u};  // need == 5
        uint8_t buf[16];
        std::memset(buf, 0xA5, sizeof(buf));
        size_t w_sent = 0xDEADu;
        CHECK(serval_fountain_header_serialize_compact(nullptr, buf, sizeof(buf), &w_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_serialize_compact(&h, nullptr, sizeof(buf), &w_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_serialize_compact(&h, buf, 3u, &w_sent) == SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_fountain_header_serialize_compact(&h, buf, 4u, &w_sent) == SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_fountain_header_serialize_compact(&invalid_fhs[0], buf, sizeof(buf), &w_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(w_sent == 0xDEADu);
        for (uint8_t b : buf) CHECK(b == 0xA5u);

        // Non-canonical encodings + reserved k_code == 3 MUST be rejected without mutating out_hdr/out_consumed
        const std::vector<std::vector<uint8_t>> bad_compact_wires = {
            {0x30u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u},                   // reserved k_code == 3
            {0x01u, 0x00u, 0x01u, 0x09u, 0x10u},                          // blk_code=1 with blk=0
            {0x02u, 0xFFu, 0x00u, 0x01u, 0x09u, 0x10u},                   // blk_code=2 with blk=255
            {0x03u, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x01u, 0x09u, 0x10u},     // blk_code=3 with blk=65535
            {0x04u, 0xFFu, 0x00u, 0x09u, 0x10u},                          // pid_code=1 with pid=255
            {0x10u, 0x01u, 0xFFu, 0x00u, 0x10u},                          // k_code=1 with k_m1=255
            {0x40u, 0x01u, 0x09u, 0xFFu, 0x00u},                          // s_code=1 with s_m1=255
            {0x0Cu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x02u, 0x0Fu},            // K=3, pid=0xFFFFFFFF invalid
        };
        for (const auto& wire : bad_compact_wires) {
            serval_fountain_packet_header_t dst = h;
            size_t c_sent = 0xBEEFu;
            CHECK(serval_fountain_header_deserialize_compact(wire.data(), wire.size(), &dst, &c_sent) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(&dst, &h, sizeof(h)) == 0);
            CHECK(c_sent == 0xBEEFu);
        }
        // Short buffer rejection
        uint8_t ok_wire[8]{};
        size_t ok_w = 0u;
        REQUIRE(serval_fountain_header_serialize_compact(&h, ok_wire, sizeof(ok_wire), &ok_w) ==
                SERVAL_STATUS_OK);
        REQUIRE(ok_w == 5u);
        {
            const serval_fountain_packet_header_t dst_sent{
                0x11111111u, 0x22222222u, 0x00333333u, 0x44444444u};
            serval_fountain_packet_header_t dst = dst_sent;
            size_t c_sent = 0xCAFEu;
            CHECK(serval_fountain_header_deserialize_compact(nullptr, 5u, &dst, &c_sent) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_fountain_header_deserialize_compact(ok_wire, 5u, nullptr, &c_sent) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_fountain_header_deserialize_compact(ok_wire, 3u, &dst, &c_sent) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(std::memcmp(&dst, &dst_sent, sizeof(dst_sent)) == 0);
            CHECK(c_sent == 0xCAFEu);
            CHECK(serval_fountain_header_deserialize_compact(ok_wire, 4u, &dst, &c_sent) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(std::memcmp(&dst, &dst_sent, sizeof(dst_sent)) == 0);
            CHECK(c_sent == 0xCAFEu);
        }

        // Strict C++20 byte-array arena for isolated 3-way overlap, trailing-span & wrap > overlap checks
        alignas(16) uint8_t arena[96];
        std::memset(arena, 0x77, sizeof(arena));
        auto* wrap_u8 = reinterpret_cast<uint8_t*>(std::numeric_limits<uintptr_t>::max() - 2u);
        auto* wrap_sz = reinterpret_cast<size_t*>(std::numeric_limits<uintptr_t>::max() - 2u);

        // Serialize: wrap beats overlap (INVALID_SIZE), plus 3 isolated pairs including trailing out_cap > need
        {
            auto* h_ptr = new (arena + 0u) serval_fountain_packet_header_t(h);
            auto* c_ptr = new (arena + 32u) size_t(0x1234u);
            uint8_t arena_snap[sizeof(arena)];
            std::memcpy(arena_snap, arena, sizeof(arena_snap));

            // Wrap beats overlap (INVALID_SIZE)
            CHECK(serval_fountain_header_serialize_compact(h_ptr, wrap_u8, 8u, c_ptr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_fountain_header_serialize_compact(h_ptr, arena + 0u, 16u, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_fountain_header_serialize_compact(wrap_fh, arena + 32u, 16u, c_ptr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            // Pair 1 (isolated hdr vs out_buf, trailing cap [12..28) overlaps [0..16) only)
            CHECK(serval_fountain_header_serialize_compact(h_ptr, arena + 12u, 16u, nullptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            // Pair 2 (isolated out_buf vs out_written: written [20..25) disjoint from [32..40),
            //         but full out_cap [20..36) overlaps out_written -> proves Mode 1 full-span check!)
            CHECK(serval_fountain_header_serialize_compact(h_ptr, arena + 20u, 16u, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            // Pair 3 (isolated hdr vs out_written: out_buf at [64..80) is disjoint)
            auto* c_alias_h = reinterpret_cast<size_t*>(arena + 0u);
            CHECK(serval_fountain_header_serialize_compact(h_ptr, arena + 64u, 16u, c_alias_h) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(arena, arena_snap, sizeof(arena_snap)) == 0);
        }

        // Deserialize: wrap beats overlap + 3 isolated pairs including trailing in_bytes > need
        {
            std::memset(arena, 0x77, sizeof(arena));
            auto* h_ptr = new (arena + 0u) serval_fountain_packet_header_t(h);
            auto* c_ptr = new (arena + 48u) size_t(0x5678u);
            std::memcpy(arena + 64u, ok_wire, 5u);
            uint8_t arena_snap[sizeof(arena)];
            std::memcpy(arena_snap, arena, sizeof(arena_snap));

            CHECK(serval_fountain_header_deserialize_compact(wrap_u8, 8u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_fountain_header_deserialize_compact(arena + 64u, 8u, h_ptr, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_fountain_header_deserialize_compact(
                      arena + 64u, 8u, reinterpret_cast<serval_fountain_packet_header_t*>(wrap_u8), c_ptr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            // Pair 3 (isolated out_hdr vs out_consumed, in_buf at [64..69) disjoint)
            CHECK(serval_fountain_header_deserialize_compact(
                      arena + 64u, 5u, h_ptr, reinterpret_cast<size_t*>(arena + 0u)) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(arena, arena_snap, sizeof(arena_snap)) == 0);

            // Pair 1 (isolated in_buf vs out_hdr: valid 5B wire at [12..17) overlaps [0..16), c_ptr at [48..56) disjoint)
            std::memcpy(arena + 12u, ok_wire, 5u);
            std::memcpy(arena_snap, arena, sizeof(arena_snap));
            // Simultaneous overlap (in_buf vs out_hdr) + wrap (out_consumed) -> wrap MUST beat overlap!
            REQUIRE(serval_fountain_header_deserialize_compact(arena + 12u, 5u, h_ptr, wrap_sz) ==
                    SERVAL_STATUS_INVALID_SIZE);
            CHECK(std::memcmp(arena, arena_snap, sizeof(arena_snap)) == 0);
            CHECK(serval_fountain_header_deserialize_compact(arena + 12u, 5u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(arena, arena_snap, sizeof(arena_snap)) == 0);

            // Pair 2 (isolated in_buf vs out_consumed via trailing span: valid 5B wire at [36..41)
            //         is disjoint from [48..56), but in_bytes=16 [36..52) overlaps c_ptr -> Mode 1 full-span!)
            std::memcpy(arena + 36u, ok_wire, 5u);
            std::memcpy(arena_snap, arena, sizeof(arena_snap));
            CHECK(serval_fountain_header_deserialize_compact(arena + 36u, 16u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(arena, arena_snap, sizeof(arena_snap)) == 0);
        }

        // Indeterminate omitted `block_id` MUST NOT be read by validate() or serialize_session_id4()
        serval_fountain_packet_header_t uninit_blk;
        uninit_blk.packet_id = 123u;
        uninit_blk.k = 10u;
        uninit_blk.payload_bytes = 17u;
        CHECK(serval_fountain_header_validate(&uninit_blk) == 1);
        uint8_t id4_tmp[4]{};
        CHECK(serval_fountain_header_serialize_session_id4(&uninit_blk, id4_tmp, sizeof(id4_tmp)) ==
              SERVAL_STATUS_OK);
        CHECK(id4_tmp[0] == 123u && id4_tmp[1] == 0u && id4_tmp[2] == 0u && id4_tmp[3] == 0u);
    }

    // 11e. Session-known-(K, S) framing: id4 (4B), blk16_id4 (6B), blk32_id4 (8B)
    {
        const serval_fountain_packet_header_t h16{0xFFFFu, 0x11223344u, 256u, 1408u};
        const serval_fountain_packet_header_t h32{0x00010000u, 0x11223344u, 256u, 1408u};
        uint8_t wire[16];
        serval_fountain_packet_header_t rt{0xAAAAAAAAu, 0xBBBBBBBBu, 7u, 13u};
        serval_fountain_packet_header_t snap_rt = rt;

        // id4 (4B) + untouched output checks on short buffers
        std::memset(wire, 0xEE, sizeof(wire));
        CHECK(serval_fountain_header_serialize_session_id4(&h32, wire, 3u) == SERVAL_STATUS_INVALID_SIZE);
        for (uint8_t b : wire) CHECK(b == 0xEEu);
        CHECK(serval_fountain_header_serialize_session_id4(&h32, wire, 4u) == SERVAL_STATUS_OK);
        CHECK(wire[0] == 0x44u && wire[1] == 0x33u && wire[2] == 0x22u && wire[3] == 0x11u);
        CHECK(wire[4] == 0xEEu);
        CHECK(serval_fountain_header_deserialize_session_id4(wire, 3u, 99u, 256u, 1408u, &rt) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(std::memcmp(&rt, &snap_rt, sizeof(rt)) == 0);
        CHECK(serval_fountain_header_deserialize_session_id4(wire, 4u, 99u, 256u, 1408u, &rt) ==
              SERVAL_STATUS_OK);
        CHECK(rt.block_id == 99u && rt.packet_id == 0x11223344u &&
              rt.k == 256u && rt.payload_bytes == 1408u);
        // Invalid session_k / session_s / out-of-domain pid -> untouched out_hdr
        snap_rt = rt;
        CHECK(serval_fountain_header_deserialize_session_id4(wire, 4u, 99u, 0u, 1408u, &rt) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_deserialize_session_id4(wire, 4u, 99u, 256u, 0u, &rt) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        const uint8_t ff_wire[4] = {0xFFu, 0xFFu, 0xFFu, 0xFFu};
        CHECK(serval_fountain_header_deserialize_session_id4(ff_wire, 4u, 99u, 3u, 1408u, &rt) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(&rt, &snap_rt, sizeof(rt)) == 0);

        // blk16_id4 (6B): block_id == 65535 OK, block_id == 65536 rejected + short-buffer untouched!
        std::memset(wire, 0xDD, sizeof(wire));
        CHECK(serval_fountain_header_serialize_session_blk16_id4(&h32, wire, 6u) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_serialize_session_blk16_id4(&h16, wire, 5u) ==
              SERVAL_STATUS_INVALID_SIZE);
        for (uint8_t b : wire) CHECK(b == 0xDDu);
        CHECK(serval_fountain_header_serialize_session_blk16_id4(&h16, wire, 6u) == SERVAL_STATUS_OK);
        CHECK(wire[0] == 0xFFu && wire[1] == 0xFFu &&
              wire[2] == 0x44u && wire[3] == 0x33u && wire[4] == 0x22u && wire[5] == 0x11u);
        CHECK(wire[6] == 0xDDu);
        snap_rt = rt;
        CHECK(serval_fountain_header_deserialize_session_blk16_id4(wire, 5u, 256u, 1408u, &rt) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(std::memcmp(&rt, &snap_rt, sizeof(rt)) == 0);
        CHECK(serval_fountain_header_deserialize_session_blk16_id4(wire, 6u, 256u, 1408u, &rt) ==
              SERVAL_STATUS_OK);
        CHECK(rt.block_id == 0xFFFFu && rt.packet_id == 0x11223344u &&
              rt.k == 256u && rt.payload_bytes == 1408u);

        // blk32_id4 (8B) + short-buffer untouched
        std::memset(wire, 0xBB, sizeof(wire));
        CHECK(serval_fountain_header_serialize_session_blk32_id4(&h32, wire, 7u) ==
              SERVAL_STATUS_INVALID_SIZE);
        for (uint8_t b : wire) CHECK(b == 0xBBu);
        CHECK(serval_fountain_header_serialize_session_blk32_id4(&h32, wire, 8u) == SERVAL_STATUS_OK);
        CHECK(wire[0] == 0x00u && wire[1] == 0x00u && wire[2] == 0x01u && wire[3] == 0x00u &&
              wire[4] == 0x44u && wire[5] == 0x33u && wire[6] == 0x22u && wire[7] == 0x11u);
        CHECK(wire[8] == 0xBBu);
        snap_rt = rt;
        CHECK(serval_fountain_header_deserialize_session_blk32_id4(wire, 7u, 256u, 1408u, &rt) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(std::memcmp(&rt, &snap_rt, sizeof(rt)) == 0);
        CHECK(serval_fountain_header_deserialize_session_blk32_id4(wire, 8u, 256u, 1408u, &rt) ==
              SERVAL_STATUS_OK);
        CHECK(rt.block_id == 0x00010000u && rt.packet_id == 0x11223344u &&
              rt.k == 256u && rt.payload_bytes == 1408u);

        // NULL, wrap & overlap checks across all 6 session functions
        auto* wrap_u8 = reinterpret_cast<uint8_t*>(std::numeric_limits<uintptr_t>::max() - 2u);
        serval_fountain_packet_header_t alias_fh = h16;
        uint8_t* alias_bytes = reinterpret_cast<uint8_t*>(&alias_fh);
        CHECK(serval_fountain_header_serialize_session_id4(nullptr, wire, 4u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_serialize_session_id4(&h16, nullptr, 4u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_serialize_session_id4(&alias_fh, alias_bytes, 4u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_serialize_session_id4(&h16, wrap_u8, 4u) == SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_fountain_header_deserialize_session_id4(alias_bytes, 4u, 0u, 256u, 1408u, &alias_fh) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_deserialize_session_id4(wrap_u8, 4u, 0u, 256u, 1408u, &alias_fh) ==
              SERVAL_STATUS_INVALID_SIZE);

        CHECK(serval_fountain_header_serialize_session_blk16_id4(&alias_fh, alias_bytes, 6u) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_serialize_session_blk16_id4(&h16, wrap_u8, 6u) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_fountain_header_deserialize_session_blk16_id4(alias_bytes, 6u, 256u, 1408u, &alias_fh) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_deserialize_session_blk16_id4(wrap_u8, 6u, 256u, 1408u, &alias_fh) ==
              SERVAL_STATUS_INVALID_SIZE);

        CHECK(serval_fountain_header_serialize_session_blk32_id4(&alias_fh, alias_bytes, 8u) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_serialize_session_blk32_id4(&h32, wrap_u8, 8u) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_fountain_header_deserialize_session_blk32_id4(alias_bytes, 8u, 256u, 1408u, &alias_fh) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_header_deserialize_session_blk32_id4(wrap_u8, 8u, 256u, 1408u, &alias_fh) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(std::memcmp(&alias_fh, &h16, sizeof(h16)) == 0);
    }
}

// ============================================================================
// Test 12 (Wave-2): Mode 1 FountainEncoder Opt-In Cache Policies
// ============================================================================
void test_wave2_fountain_cache_policy() {
    // 12a. Sizing helpers: monotonic footprint + invalid argument/policy/wrap rejection
    for (uint32_t k : {256u, 1024u, 4096u}) {
        const size_t s = 1408u;
        const size_t ws_full = serval_fountain_encoder_workspace_bytes_with_policy(
            k, s, nullptr, SERVAL_FOUNTAIN_CACHE_FULL);
        const size_t ws_nodfs = serval_fountain_encoder_workspace_bytes_with_policy(
            k, s, nullptr, SERVAL_FOUNTAIN_CACHE_NO_DFS);
        const size_t ws_min = serval_fountain_encoder_workspace_bytes_with_policy(
            k, s, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL);
        CHECK(ws_min > 0u);
        CHECK(ws_min < ws_nodfs && ws_nodfs < ws_full);
        CHECK(ws_min * 2u < ws_full);  // >50% workspace RAM reduction (~3.0x -> ~1.004x)

        const size_t sc0 = serval_fountain_encoder_emit_scratch_bytes_with_policy(
            k, s, 0u, SERVAL_FOUNTAIN_CACHE_MINIMAL);
        const size_t sc1 = serval_fountain_encoder_emit_scratch_bytes_with_policy(
            k, s, 1u, SERVAL_FOUNTAIN_CACHE_MINIMAL);
        const size_t sc4 = serval_fountain_encoder_emit_scratch_bytes_with_policy(
            k, s, 4u, SERVAL_FOUNTAIN_CACHE_MINIMAL);
        const size_t sc128 = serval_fountain_encoder_emit_scratch_bytes_with_policy(
            k, s, 128u, SERVAL_FOUNTAIN_CACHE_MINIMAL);
        const size_t sc256 = serval_fountain_encoder_emit_scratch_bytes_with_policy(
            k, s, 256u, SERVAL_FOUNTAIN_CACHE_MINIMAL);
        const size_t sc_full = serval_fountain_encoder_emit_scratch_bytes_with_policy(
            k, s, 1u, SERVAL_FOUNTAIN_CACHE_FULL);
        CHECK(sc0 > 0u && sc0 == sc1);
        CHECK(sc4 >= sc1);
        CHECK(sc128 >= sc4 && sc256 == sc128);
        CHECK(sc1 <= sc_full);
    }

    // Invalid policy, k, S, cfg->num_threads, wrapping cfg
    const auto* wrap_cfg = reinterpret_cast<const serval_fountain_config_t*>(
        std::numeric_limits<uintptr_t>::max() - 3u);
    serval_fountain_config_t bad_cfg{};
    serval_fountain_config_default(&bad_cfg);
    bad_cfg.num_threads = SERVAL_MAX_THREADS + 1u;
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(64u, 64u, nullptr, 3u) == 0u);
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(64u, 64u, nullptr, 256u) == 0u);
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(64u, 64u, nullptr, 0xFFFFFFFFu) == 0u);
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(0u, 64u, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL) == 0u);
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(
              SERVAL_FOUNTAIN_MAX_K + 1u, 64u, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL) == 0u);
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(64u, 0u, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL) == 0u);
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(
              64u, std::numeric_limits<size_t>::max(), nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL) == 0u);
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(64u, 64u, &bad_cfg, SERVAL_FOUNTAIN_CACHE_MINIMAL) == 0u);
    CHECK(serval_fountain_encoder_workspace_bytes_with_policy(64u, 64u, wrap_cfg, SERVAL_FOUNTAIN_CACHE_MINIMAL) == 0u);
    CHECK(serval_fountain_encoder_emit_scratch_bytes_with_policy(64u, 64u, 1u, 3u) == 0u);
    CHECK(serval_fountain_encoder_emit_scratch_bytes_with_policy(64u, 64u, 1u, 256u) == 0u);
    CHECK(serval_fountain_encoder_emit_scratch_bytes_with_policy(0u, 64u, 1u, SERVAL_FOUNTAIN_CACHE_MINIMAL) == 0u);
    CHECK(serval_fountain_encoder_emit_scratch_bytes_with_policy(64u, 0u, 1u, SERVAL_FOUNTAIN_CACHE_MINIMAL) == 0u);

    // 12b. Preflight NULL, wrap, overlap, bogus policy on create_with_policy & cache_policy
    {
        ScopedFountainEncoderSentinelOut sent;
        CHECK(serval_fountain_encoder_create_with_policy(
                  16u, 64u, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL, nullptr) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        auto** wrap_out = reinterpret_cast<serval_fountain_encoder_t**>(
            std::numeric_limits<uintptr_t>::max() - 2u);
        CHECK(serval_fountain_encoder_create_with_policy(
                  16u, 64u, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL, wrap_out) ==
              SERVAL_STATUS_INVALID_SIZE);
        // Overlap between out_enc and cfg MUST leave out_enc untouched!
        union CreatePolicyAlias {
            serval_fountain_config_t cfg;
            serval_fountain_encoder_t* enc;
        } cpa{};
        serval_fountain_config_default(&cpa.cfg);
        const serval_fountain_config_t cpa_snap = cpa.cfg;
        CHECK(serval_fountain_encoder_create_with_policy(
                  16u, 64u, &cpa.cfg, SERVAL_FOUNTAIN_CACHE_MINIMAL, &cpa.enc) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(&cpa.cfg, &cpa_snap, sizeof(cpa_snap)) == 0);
        // Bogus policy clears *out_enc to NULL
        CHECK(serval_fountain_encoder_create_with_policy(16u, 64u, nullptr, 3u, sent.arm()) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(sent.is_null());
        CHECK(serval_fountain_encoder_create_with_policy(16u, 64u, nullptr, 256u, sent.arm()) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(sent.is_null());

        serval_fountain_cache_policy_t pol = 77u;
        CHECK(serval_fountain_encoder_cache_policy(nullptr, &pol) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(pol == 77u);
    }

    // 12c. Bit-exact cross-policy parity (Full == NoDfs == Minimal) across Tier 1/2/3 & 1T/4T + decode roundtrip
    struct Case {
        uint32_t k;
        size_t s;
        uint32_t threads;
    };
    const Case cases[] = {
        {64u, 37u, 1u},
        {256u, 1408u, 1u},
        {256u, 1408u, 4u},
    };
    const serval_fountain_cache_policy_t policies[3] = {
        SERVAL_FOUNTAIN_CACHE_FULL,
        SERVAL_FOUNTAIN_CACHE_NO_DFS,
        SERVAL_FOUNTAIN_CACHE_MINIMAL,
    };
    for (const Case& tc : cases) {
        const size_t max_w = serval_fountain_max_repair_wire_bytes(tc.s);
        std::vector<uint8_t> src(static_cast<size_t>(tc.k) * tc.s);
        fill_pattern(src.data(), src.size(), static_cast<uint64_t>(tc.k) * 97u + tc.s + tc.threads);

        serval_fountain_config_t cfg{};
        serval_fountain_config_default(&cfg);
        cfg.num_threads = tc.threads;

        const uint32_t ridxs[] = {0u, 1u, 15u, 250u, 255u, 65536u, 65537u, 100000u};
        const uint32_t n_r = static_cast<uint32_t>(sizeof(ridxs) / sizeof(ridxs[0]));

        std::vector<uint8_t> ref_single(n_r * max_w, 0u);
        std::vector<uint8_t> ref_batch(16u * max_w, 0u);
        std::vector<uint8_t> ref_set(n_r * max_w, 0u);

        for (size_t pi = 0u; pi < 3u; ++pi) {
            ScopedFountainEncoder enc;
            REQUIRE(serval_fountain_encoder_create_with_policy(
                        tc.k, tc.s, &cfg, policies[pi], enc.out()) == SERVAL_STATUS_OK);
            serval_fountain_cache_policy_t got_pol = 99u;
            CHECK(serval_fountain_encoder_cache_policy(enc.get(), &got_pol) == SERVAL_STATUS_OK);
            CHECK(got_pol == policies[pi]);
            CHECK(serval_fountain_encoder_cache_policy(enc.get(), nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);
            auto* wrap_pol = reinterpret_cast<serval_fountain_cache_policy_t*>(
                std::numeric_limits<uintptr_t>::max() - 1u);
            CHECK(serval_fountain_encoder_cache_policy(enc.get(), wrap_pol) == SERVAL_STATUS_INVALID_SIZE);

            REQUIRE(serval_fountain_encoder_encode_block_contiguous(
                        enc.get(), src.data(), src.size(), 0u) == SERVAL_STATUS_OK);

            // Single emit across Tier 1/2/3
            std::vector<uint8_t> cur_single(n_r * max_w, 0u);
            std::vector<size_t> single_lens(n_r, 0u);
            for (uint32_t j = 0u; j < n_r; ++j) {
                REQUIRE(serval_fountain_encoder_emit_repair(
                            enc.get(), ridxs[j], cur_single.data() + j * max_w, max_w, &single_lens[j]) ==
                        SERVAL_STATUS_OK);
                CHECK(single_lens[j] ==
                      serval_fountain_repair_wire_bytes_for_index(tc.s, tc.k, ridxs[j]));
            }
            // Batch emit (contiguous + pointer-array)
            std::vector<uint8_t> cur_batch(16u * max_w, 0u);
            std::vector<size_t> batch_lens(16u, 0u);
            REQUIRE(serval_fountain_encoder_emit_repair_batch_contiguous(
                        enc.get(), 0u, 16u, cur_batch.data(), cur_batch.size(), max_w, batch_lens.data()) ==
                    SERVAL_STATUS_OK);
            for (uint32_t j = 0u; j < 16u; ++j) {
                CHECK(batch_lens[j] ==
                      serval_fountain_repair_wire_bytes_for_index(tc.s, tc.k, j));
            }
            std::vector<uint8_t> cur_batch_ptr(16u * max_w, 0u);
            std::vector<uint8_t*> batch_ptrs(16u);
            std::vector<size_t> batch_caps(16u, max_w);
            std::vector<size_t> batch_ptr_lens(16u, 0u);
            for (uint32_t j = 0u; j < 16u; ++j) {
                batch_ptrs[j] = cur_batch_ptr.data() + static_cast<size_t>(j) * max_w;
            }
            REQUIRE(serval_fountain_encoder_emit_repair_batch(
                        enc.get(), 0u, 16u, batch_ptrs.data(), batch_caps.data(), batch_ptr_lens.data()) ==
                    SERVAL_STATUS_OK);
            CHECK(batch_ptr_lens == batch_lens);
            CHECK(std::memcmp(cur_batch_ptr.data(), cur_batch.data(), cur_batch.size()) == 0);

            // Set emit (contiguous + pointer-array)
            std::vector<uint8_t> cur_set(n_r * max_w, 0u);
            std::vector<size_t> set_lens(n_r, 0u);
            REQUIRE(serval_fountain_encoder_emit_repair_set_contiguous(
                        enc.get(), ridxs, n_r, cur_set.data(), cur_set.size(), max_w, set_lens.data()) ==
                    SERVAL_STATUS_OK);
            for (uint32_t j = 0u; j < n_r; ++j) {
                CHECK(set_lens[j] ==
                      serval_fountain_repair_wire_bytes_for_index(tc.s, tc.k, ridxs[j]));
            }
            std::vector<uint8_t> cur_set_ptr(n_r * max_w, 0u);
            std::vector<uint8_t*> set_ptrs(n_r);
            std::vector<size_t> set_caps(n_r, max_w);
            std::vector<size_t> set_ptr_lens(n_r, 0u);
            for (uint32_t j = 0u; j < n_r; ++j) {
                set_ptrs[j] = cur_set_ptr.data() + static_cast<size_t>(j) * max_w;
            }
            REQUIRE(serval_fountain_encoder_emit_repair_set(
                        enc.get(), ridxs, n_r, set_ptrs.data(), set_caps.data(), set_ptr_lens.data()) ==
                    SERVAL_STATUS_OK);
            CHECK(set_ptr_lens == set_lens);
            CHECK(std::memcmp(cur_set_ptr.data(), cur_set.data(), cur_set.size()) == 0);

            if (pi == 0u) {
                ref_single = cur_single;
                ref_batch = cur_batch;
                ref_set = cur_set;
            } else {
                CHECK(std::memcmp(cur_single.data(), ref_single.data(), cur_single.size()) == 0);
                CHECK(std::memcmp(cur_batch.data(), ref_batch.data(), cur_batch.size()) == 0);
                CHECK(std::memcmp(cur_set.data(), ref_set.data(), cur_set.size()) == 0);
            }
            CHECK(std::memcmp(cur_single.data(), cur_set.data(), cur_single.size()) == 0);

            // End-to-end FountainDecoder recovery dropping first n_r source packets
            ScopedFountainDecoder dec;
            REQUIRE(serval_fountain_decoder_create(tc.k, tc.s, &cfg, dec.out()) == SERVAL_STATUS_OK);
            for (uint32_t i = n_r; i < tc.k; ++i) {
                REQUIRE(serval_fountain_decoder_add_packet(
                            dec.get(), i, src.data() + static_cast<size_t>(i) * tc.s, tc.s) ==
                        SERVAL_STATUS_OK);
            }
            for (uint32_t j = 0u; j < n_r; ++j) {
                const uint32_t pid = serval_fountain_repair_packet_id(tc.k, ridxs[j]);
                REQUIRE(serval_fountain_decoder_add_packet(
                            dec.get(), pid, cur_single.data() + j * max_w, single_lens[j]) ==
                        SERVAL_STATUS_OK);
            }
            std::vector<uint8_t> rec(src.size(), 0u);
            REQUIRE(serval_fountain_decoder_decode_contiguous(dec.get(), rec.data(), rec.size(), 0u) ==
                    SERVAL_STATUS_OK);
            CHECK(std::memcmp(rec.data(), src.data(), src.size()) == 0);
        }
    }

    // 12d. Policy preservation on v1 reset(), transactional reset_with_policy(), & whitebox RAM release
    {
        const uint32_t K = 512u;
        const size_t S = 1408u;
        const size_t max_w = serval_fountain_max_repair_wire_bytes(S);
        REQUIRE(max_w == 1408u);
        std::vector<uint8_t> src(static_cast<size_t>(K) * S);
        fill_pattern(src.data(), src.size(), 77777u);

        ScopedFountainEncoder enc;
        REQUIRE(serval_fountain_encoder_create_with_policy(
                    K, S, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(enc.get(), src.data(), src.size(), 0u) ==
                SERVAL_STATUS_OK);
        std::vector<uint8_t> r0_before(max_w, 0u);
        size_t r0_len = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), 0u, r0_before.data(), max_w, &r0_len) ==
                SERVAL_STATUS_OK);
        REQUIRE(r0_len == max_w);

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        const size_t ws_min = serval_fountain_encoder_workspace_bytes_with_policy(
            K, S, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL);
        const size_t ws_full = serval_fountain_encoder_workspace_bytes_with_policy(
            K, S, nullptr, SERVAL_FOUNTAIN_CACHE_FULL);
        CHECK(serval_c_test_fountain_encoder_ws_capacity(enc.get()) == ws_min);
        CHECK(ws_min * 2u < ws_full);
#endif

        // Failed reset_with_policy & v1 reset precedence MUST leave prior finalized encoder + policy + repairs intact!
        CHECK(serval_fountain_encoder_reset_with_policy(nullptr, K, S, nullptr, SERVAL_FOUNTAIN_CACHE_FULL) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_encoder_reset_with_policy(enc.get(), K, S, nullptr, 3u) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_encoder_reset_with_policy(enc.get(), 0u, S, nullptr, SERVAL_FOUNTAIN_CACHE_FULL) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_encoder_reset_with_policy(enc.get(), 0u, S, wrap_cfg, SERVAL_FOUNTAIN_CACHE_FULL) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_encoder_reset(enc.get(), 0u, S, wrap_cfg) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_encoder_reset_with_policy(enc.get(), K, 0u, nullptr, SERVAL_FOUNTAIN_CACHE_FULL) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_fountain_encoder_reset_with_policy(enc.get(), K, S, &bad_cfg, SERVAL_FOUNTAIN_CACHE_FULL) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_fountain_encoder_reset_with_policy(enc.get(), K, S, wrap_cfg, SERVAL_FOUNTAIN_CACHE_FULL) ==
              SERVAL_STATUS_INVALID_SIZE);

        serval_fountain_cache_policy_t pol = 99u;
        CHECK(serval_fountain_encoder_cache_policy(enc.get(), &pol) == SERVAL_STATUS_OK);
        CHECK(pol == SERVAL_FOUNTAIN_CACHE_MINIMAL);
        CHECK(serval_fountain_encoder_finalized(enc.get()) == 1);
        std::vector<uint8_t> r0_after_fail(max_w, 0u);
        size_t r0_len2 = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), 0u, r0_after_fail.data(), max_w, &r0_len2) ==
                SERVAL_STATUS_OK);
        REQUIRE(r0_len2 == max_w);
        CHECK(std::memcmp(r0_after_fail.data(), r0_before.data(), max_w) == 0);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        CHECK(serval_c_test_fountain_encoder_ws_capacity(enc.get()) == ws_min);
#endif

        // v1 serval_fountain_encoder_reset() MUST preserve existing MINIMAL cache policy!
        REQUIRE(serval_fountain_encoder_reset(enc.get(), 32u, 64u, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_cache_policy(enc.get(), &pol) == SERVAL_STATUS_OK);
        CHECK(pol == SERVAL_FOUNTAIN_CACHE_MINIMAL);

        // Direct Full <-> Minimal transitions at fixed (K, S) + pool-hook OOM rollback
        REQUIRE(serval_fountain_encoder_reset_with_policy(
                    enc.get(), K, S, nullptr, SERVAL_FOUNTAIN_CACHE_FULL) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_cache_policy(enc.get(), &pol) == SERVAL_STATUS_OK);
        CHECK(pol == SERVAL_FOUNTAIN_CACHE_FULL);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        CHECK(serval_c_test_fountain_encoder_ws_capacity(enc.get()) == ws_full);
#endif
        // Direct Full -> Minimal shrink at identical (K, S) MUST release excess RAM immediately!
        REQUIRE(serval_fountain_encoder_reset_with_policy(
                    enc.get(), K, S, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_cache_policy(enc.get(), &pol) == SERVAL_STATUS_OK);
        CHECK(pol == SERVAL_FOUNTAIN_CACHE_MINIMAL);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        CHECK(serval_c_test_fountain_encoder_ws_capacity(enc.get()) == ws_min);
#endif
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(enc.get(), src.data(), src.size(), 0u) ==
                SERVAL_STATUS_OK);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        // Whitebox OOM rollback during reset_with_policy (Minimal 1T -> Full 4T with pool fail injection):
        // prior finalized Minimal encoder, ws_capacity, and repair output MUST remain 100% intact!
        {
            ScopedHooksCleanup hooks_cleanup;
            serval_fountain_config_t cfg4{};
            serval_fountain_config_default(&cfg4);
            cfg4.num_threads = 4u;
            serval_c_test_set_pool_fail_injection(1, 0u);
            CHECK(serval_fountain_encoder_reset_with_policy(
                      enc.get(), K, S, &cfg4, SERVAL_FOUNTAIN_CACHE_FULL) == SERVAL_STATUS_OUT_OF_MEMORY);
            serval_c_test_set_pool_fail_injection(0, 0u);
            CHECK(serval_fountain_encoder_cache_policy(enc.get(), &pol) == SERVAL_STATUS_OK);
            CHECK(pol == SERVAL_FOUNTAIN_CACHE_MINIMAL);
            CHECK(serval_c_test_fountain_encoder_ws_capacity(enc.get()) == ws_min);
            CHECK(serval_fountain_encoder_finalized(enc.get()) == 1);
            CHECK(serval_fountain_encoder_num_threads(enc.get()) == 1u);
            std::vector<uint8_t> r0_oom(max_w, 0u);
            size_t r0_oom_len = 0u;
            REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), 0u, r0_oom.data(), max_w, &r0_oom_len) ==
                    SERVAL_STATUS_OK);
            REQUIRE(r0_oom_len == max_w);
            CHECK(std::memcmp(r0_oom.data(), r0_before.data(), max_w) == 0);
        }
#endif
        // Direct Minimal -> NoDfs -> Minimal transitions
        REQUIRE(serval_fountain_encoder_reset_with_policy(
                    enc.get(), K, S, nullptr, SERVAL_FOUNTAIN_CACHE_NO_DFS) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_cache_policy(enc.get(), &pol) == SERVAL_STATUS_OK);
        CHECK(pol == SERVAL_FOUNTAIN_CACHE_NO_DFS);

        REQUIRE(serval_fountain_encoder_reset_with_policy(
                    enc.get(), K, S, nullptr, SERVAL_FOUNTAIN_CACHE_MINIMAL) == SERVAL_STATUS_OK);
        CHECK(serval_fountain_encoder_cache_policy(enc.get(), &pol) == SERVAL_STATUS_OK);
        CHECK(pol == SERVAL_FOUNTAIN_CACHE_MINIMAL);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        CHECK(serval_c_test_fountain_encoder_ws_capacity(enc.get()) == ws_min);
#endif
        REQUIRE(serval_fountain_encoder_encode_block_contiguous(enc.get(), src.data(), src.size(), 0u) ==
                SERVAL_STATUS_OK);
        std::vector<uint8_t> r0_final(max_w, 0u);
        size_t r0_len3 = 0u;
        REQUIRE(serval_fountain_encoder_emit_repair(enc.get(), 0u, r0_final.data(), max_w, &r0_len3) ==
                SERVAL_STATUS_OK);
        REQUIRE(r0_len3 == max_w);
        CHECK(std::memcmp(r0_final.data(), r0_before.data(), max_w) == 0);
    }
}

// ============================================================================
// Test 13 (Wave-2): Mode 2 Compact (M2-Var), Relative (M2-R) & Multiplexed Frames
// ============================================================================
void test_wave2_stream_compact_relative_and_multiplex_framing() {
    const auto* wrap_rh = reinterpret_cast<const serval_stream_repair_header_t*>(
        std::numeric_limits<uintptr_t>::max() - 3u);
    auto* wrap_u8 = reinterpret_cast<uint8_t*>(std::numeric_limits<uintptr_t>::max() - 2u);
    auto* wrap_sz = reinterpret_cast<size_t*>(std::numeric_limits<uintptr_t>::max() - 2u);

    // 13a. is_canonical_anchored()
    CHECK(serval_stream_repair_header_is_canonical_anchored(nullptr) == 0);
    CHECK(serval_stream_repair_header_is_canonical_anchored(wrap_rh) == 0);
    CHECK(serval_stream_repair_header_compact_size(nullptr) == 0u);
    CHECK(serval_stream_repair_header_compact_size(wrap_rh) == 0u);
    CHECK(serval_stream_repair_header_relative_size(nullptr) == 0u);
    CHECK(serval_stream_repair_header_relative_size(wrap_rh) == 0u);

    const serval_stream_repair_header_t canon_gf16{100u, 132u, 42u, 0x8003u, 0u, 0u};
    const serval_stream_repair_header_t canon_gf32{
        100u, 132u, 42u, 0x00801234u, SERVAL_STREAM_REPAIR_FLAG_GF32, 0u};
    const serval_stream_repair_header_t non_anch_gf16{100u, 132u, 42u, 0x1234u, 0u, 0u};
    const serval_stream_repair_header_t empty_gf16{100u, 100u, 42u, 0x8000u, 0u, 0u};
    const serval_stream_repair_header_t wide_gf32{
        0u, 16385u, 42u, 0x00800001u, SERVAL_STREAM_REPAIR_FLAG_GF32, 0u};
    const serval_stream_repair_header_t invalid_rh{100u, 132u, 0u, 0x8000u, 0x0002u, 0u};
    CHECK(serval_stream_repair_header_is_canonical_anchored(&canon_gf16) == 1);
    CHECK(serval_stream_repair_header_is_canonical_anchored(&canon_gf32) == 1);
    CHECK(serval_stream_repair_header_is_canonical_anchored(&non_anch_gf16) == 0);
    CHECK(serval_stream_repair_header_is_canonical_anchored(&empty_gf16) == 0);
    CHECK(serval_stream_repair_header_is_canonical_anchored(&wide_gf32) == 0);
    CHECK(serval_stream_repair_header_is_canonical_anchored(&invalid_rh) == 0);

    // 13b. M2-Var compact serialize/deserialize across ALL canonical widths (8..13B) + 0xC0 escape (13/14B)
    struct CompactCase {
        serval_stream_repair_header_t h;
        size_t expected_len;
    };
    const CompactCase compact_cases[] = {
        {{0u, 32u, 99u, 0x8000u, 0u, 0u}, 8u},
        {{(UINT64_C(1) << 32u) - 1u, (UINT64_C(1) << 32u) + 31u, 1u, 0xFFFFu, 0u, 0u}, 8u},
        {{(UINT64_C(1) << 32u), (UINT64_C(1) << 32u) + 16384u, 2u, 0x8001u, 0u, 0u}, 10u},
        {{(UINT64_C(1) << 48u) - 1u, (UINT64_C(1) << 48u), 3u, 0x8002u, 0u, 0u}, 10u},
        {{(UINT64_C(1) << 48u), (UINT64_C(1) << 48u) + 64u, 4u, 0x8003u, 0u, 0u}, 12u},
        {{UINT64_MAX - 100u, UINT64_MAX - 36u, 5u, 0x8004u, 0u, 0u}, 12u},
        {{0u, 32u, 6u, 0x00800000u, SERVAL_STREAM_REPAIR_FLAG_GF32, 0u}, 9u},
        {{(UINT64_C(1) << 32u), (UINT64_C(1) << 32u) + 32u, 7u, 0x00FFFFFFu, SERVAL_STREAM_REPAIR_FLAG_GF32, 0u}, 11u},
        {{(UINT64_C(1) << 48u), (UINT64_C(1) << 48u) + 32u, 8u, 0x00801234u, SERVAL_STREAM_REPAIR_FLAG_GF32, 0u}, 13u},
        {non_anch_gf16, 13u},
        {empty_gf16, 13u},
        {wide_gf32, 14u},
    };
    for (const auto& cc : compact_cases) {
        CHECK(serval_stream_repair_header_compact_size(&cc.h) == cc.expected_len);
        uint8_t buf[20];
        std::memset(buf, 0xCC, sizeof(buf));
        size_t w = 999u;
        CHECK(serval_stream_repair_header_serialize_compact(&cc.h, buf, sizeof(buf), &w) ==
              SERVAL_STATUS_OK);
        CHECK(w == cc.expected_len);
        for (size_t z = w; z < sizeof(buf); ++z) CHECK(buf[z] == 0xCCu);
        serval_stream_repair_header_t rt{};
        size_t c = 999u;
        CHECK(serval_stream_repair_header_deserialize_compact(buf, sizeof(buf), &rt, &c) ==
              SERVAL_STATUS_OK);
        CHECK(c == cc.expected_len);
        CHECK(rt.win_start == cc.h.win_start);
        CHECK(rt.win_end_exclusive == cc.h.win_end_exclusive);
        CHECK(rt.repair_seq == 0u);  // omitted on wire, decoded as 0
        CHECK(rt.repair_coord == cc.h.repair_coord);
        CHECK(rt.flags == cc.h.flags);
        CHECK(rt.reserved == 0u);
        // Optional out_written / out_consumed == NULL
        CHECK(serval_stream_repair_header_serialize_compact(&cc.h, buf, cc.expected_len, nullptr) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_repair_header_deserialize_compact(buf, cc.expected_len, &rt, nullptr) ==
              SERVAL_STATUS_OK);
        CHECK(rt.win_start == cc.h.win_start && rt.repair_coord == cc.h.repair_coord);
    }

    // Reject non-canonical M2-Var encodings, source/unknown tags, truncation, wrap > overlap
    {
        uint8_t wire[16]{};
        size_t w_sent = 0xDEADu;
        CHECK(serval_stream_repair_header_serialize_compact(nullptr, wire, sizeof(wire), &w_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_repair_header_serialize_compact(&canon_gf16, nullptr, sizeof(wire), &w_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_repair_header_serialize_compact(&canon_gf16, wire, 7u, &w_sent) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_stream_repair_header_serialize_compact(&invalid_rh, wire, sizeof(wire), &w_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(w_sent == 0xDEADu);

        // Non-minimal win_start (hi=1 carrying ws=100)
        uint8_t non_min[10] = {0x40u, 0x00u, 0x00u, 0x00u, 100u, 0u, 0u, 0u, 0u, 0u};
        serval_stream_repair_header_t dst = canon_gf16;
        size_t c_sent = 0xBEEFu;
        CHECK(serval_stream_repair_header_deserialize_compact(non_min, sizeof(non_min), &dst, &c_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        // Source tag 0xC1 & unknown tag 0xFF rejected by repair_header_deserialize_compact
        uint8_t src_tag[16]{};
        src_tag[0] = 0xC1u;
        CHECK(serval_stream_repair_header_deserialize_compact(src_tag, sizeof(src_tag), &dst, &c_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        src_tag[0] = 0xFFu;
        CHECK(serval_stream_repair_header_deserialize_compact(src_tag, sizeof(src_tag), &dst, &c_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        // 0xC0 escape truncated (<11B) -> INVALID_SIZE
        uint8_t esc_short[10]{};
        esc_short[0] = 0xC0u;
        CHECK(serval_stream_repair_header_deserialize_compact(esc_short, sizeof(esc_short), &dst, &c_sent) ==
              SERVAL_STATUS_INVALID_SIZE);
        // 0xC0 escape carrying a canonical anchored header MUST be rejected!
        uint8_t esc_canon[13]{};
        esc_canon[0] = 0xC0u;
        esc_canon[1] = 100u;         // win_start = 100
        esc_canon[9] = 32u;          // win_len = 32 (canonical!)
        esc_canon[10] = 0x00u;       // GF16
        esc_canon[11] = 0x03u;       // coord = 0x8003 (canonical anchored!)
        esc_canon[12] = 0x80u;
        CHECK(serval_stream_repair_header_deserialize_compact(esc_canon, sizeof(esc_canon), &dst, &c_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(&dst, &canon_gf16, sizeof(canon_gf16)) == 0);
        CHECK(c_sent == 0xBEEFu);

        // Strict C++20 byte-array arena: isolated 3-way encoded-prefix overlap,
        // trailing-buffer admission (documented Mode 2 contract), and wrap > overlap precedence!
        {
            alignas(16) uint8_t s_arena[128];
            std::memset(s_arena, 0x66, sizeof(s_arena));
            auto* h_ptr = new (s_arena + 0u) serval_stream_repair_header_t(canon_gf16);
            auto* c_ptr = new (s_arena + 48u) size_t(0x5678u);
            uint8_t s_snap[sizeof(s_arena)];
            std::memcpy(s_snap, s_arena, sizeof(s_snap));

            // Wrap beats overlap (INVALID_SIZE)
            CHECK(serval_stream_repair_header_serialize_compact(h_ptr, wrap_u8, 16u, c_ptr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_repair_header_serialize_compact(h_ptr, s_arena + 0u, 16u, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_repair_header_serialize_compact(wrap_rh, s_arena + 48u, 16u, c_ptr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            // Pair 1 (isolated hdr [0..32) vs encoded prefix [28..36))
            CHECK(serval_stream_repair_header_serialize_compact(h_ptr, s_arena + 28u, 16u, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            // Pair 2 (isolated encoded prefix [44..52) vs out_written [48..56))
            CHECK(serval_stream_repair_header_serialize_compact(h_ptr, s_arena + 44u, 16u, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            // Pair 3 (isolated hdr [0..32) vs out_written [0..8), out_buf at [64..80) disjoint)
            CHECK(serval_stream_repair_header_serialize_compact(
                      h_ptr, s_arena + 64u, 16u, reinterpret_cast<size_t*>(s_arena + 0u)) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(s_arena, s_snap, sizeof(s_snap)) == 0);

            // Documented Mode 2 encoded-prefix boundary: out_buf [36..44) is disjoint from
            // hdr [0..32) and out_written [48..56), even though out_cap=20 extends to 56!
            CHECK(serval_stream_repair_header_serialize_compact(h_ptr, s_arena + 36u, 20u, c_ptr) ==
                  SERVAL_STATUS_OK);
            CHECK(*c_ptr == 8u);

            // Deserialize compact: wrap beats overlap + 3 isolated pairs + trailing-buffer admission
            uint8_t valid_c8[8];
            std::memcpy(valid_c8, s_arena + 36u, 8u);
            std::memset(s_arena, 0x66, sizeof(s_arena));
            h_ptr = new (s_arena + 0u) serval_stream_repair_header_t(canon_gf16);
            c_ptr = new (s_arena + 48u) size_t(0x9999u);
            std::memcpy(s_arena + 64u, valid_c8, 8u);
            std::memcpy(s_snap, s_arena, sizeof(s_snap));
            CHECK(serval_stream_repair_header_deserialize_compact(wrap_u8, 8u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_repair_header_deserialize_compact(s_arena + 64u, 8u, h_ptr, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_repair_header_deserialize_compact(
                      s_arena + 64u, 8u, h_ptr, reinterpret_cast<size_t*>(s_arena + 0u)) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(s_arena, s_snap, sizeof(s_snap)) == 0);
            std::memcpy(s_arena + 28u, valid_c8, 8u);
            std::memcpy(s_snap, s_arena, sizeof(s_snap));
            // Simultaneous overlap (in_buf vs out_hdr) + wrap (out_consumed) -> wrap MUST beat overlap!
            REQUIRE(serval_stream_repair_header_deserialize_compact(s_arena + 28u, 8u, h_ptr, wrap_sz) ==
                    SERVAL_STATUS_INVALID_SIZE);
            CHECK(std::memcmp(s_arena, s_snap, sizeof(s_snap)) == 0);
            CHECK(serval_stream_repair_header_deserialize_compact(s_arena + 28u, 8u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(s_arena, s_snap, sizeof(s_snap)) == 0);
            std::memcpy(s_arena + 44u, valid_c8, 8u);
            std::memcpy(s_snap, s_arena, sizeof(s_snap));
            CHECK(serval_stream_repair_header_deserialize_compact(s_arena + 44u, 8u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(s_arena, s_snap, sizeof(s_snap)) == 0);
            // Trailing in_bytes=20 from [36..56) succeeds because encoded prefix [36..44) is disjoint!
            std::memcpy(s_arena + 36u, valid_c8, 8u);
            CHECK(serval_stream_repair_header_deserialize_compact(s_arena + 36u, 20u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_OK);
            CHECK(*c_ptr == 8u && h_ptr->win_start == 100u && h_ptr->repair_seq == 0u);
        }
    }

    // 13c. M2-R relative framing (6B GF16, 7B GF32) + anti-aliasing bounds & 2^18 wraparound
    {
        CHECK(serval_stream_repair_header_relative_size(&canon_gf16) ==
              SERVAL_STREAM_HEADER_RELATIVE_GF16_BYTES);
        CHECK(serval_stream_repair_header_relative_size(&canon_gf32) ==
              SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES);
        CHECK(serval_stream_repair_header_relative_size(&non_anch_gf16) == 0u);
        CHECK(serval_stream_repair_header_relative_size(&empty_gf16) == 0u);
        CHECK(serval_stream_repair_header_relative_size(&wide_gf32) == 0u);

        uint8_t rbuf[16];
        std::memset(rbuf, 0xEE, sizeof(rbuf));
        size_t w = 999u;
        CHECK(serval_stream_repair_header_serialize_relative(&non_anch_gf16, rbuf, sizeof(rbuf), &w) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_repair_header_serialize_relative(&canon_gf16, rbuf, 5u, &w) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_stream_repair_header_serialize_relative(&canon_gf32, rbuf, 6u, &w) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(w == 999u);

        // GF16 & GF32 roundtrips across 2^18 boundary + exact anti-aliasing span limits
        const uint64_t base_wrap = SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN;
        const uint64_t test_ws[] = {base_wrap - 1u, base_wrap, base_wrap + 1u, UINT64_MAX - 100u};
        for (uint64_t ws : test_ws) {
            for (int gf32 = 0; gf32 < 2; ++gf32) {
                const serval_stream_repair_header_t rh{
                    ws,
                    ws + 32u,
                    77u,
                    gf32 ? 0x0080ABCDu : 0x8123u,
                    gf32 ? static_cast<uint16_t>(SERVAL_STREAM_REPAIR_FLAG_GF32) : static_cast<uint16_t>(0u),
                    0u};
                const size_t exp_sz = gf32 ? 7u : 6u;
                CHECK(serval_stream_repair_header_serialize_relative(&rh, rbuf, sizeof(rbuf), &w) ==
                      SERVAL_STATUS_OK);
                CHECK(w == exp_sz);
                // Exact maximum legal span (max - min == 262143)
                const uint64_t lo = (ws >= 1000u) ? (ws - 1000u) : 0u;
                const uint64_t hi = (lo <= UINT64_MAX - (SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN - 1u))
                                        ? (lo + (SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN - 1u))
                                        : UINT64_MAX;
                serval_stream_repair_header_t rt{};
                size_t c = 0u;
                CHECK(serval_stream_repair_header_deserialize_relative(rbuf, exp_sz, lo, hi, &rt, &c) ==
                      SERVAL_STATUS_OK);
                CHECK(c == exp_sz && rt.win_start == rh.win_start &&
                      rt.win_end_exclusive == rh.win_end_exclusive &&
                      rt.repair_seq == 0u && rt.repair_coord == rh.repair_coord &&
                      rt.flags == rh.flags && rt.reserved == 0u);
                // Exact anti-aliasing rejection: max - min == 262144 -> INVALID_ARGUMENT
                if (lo <= UINT64_MAX - SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN) {
                    const serval_stream_repair_header_t snap = rt;
                    size_t c2 = 0x1111u;
                    CHECK(serval_stream_repair_header_deserialize_relative(
                              rbuf, exp_sz, lo, lo + SERVAL_STREAM_HEADER_RELATIVE_MAX_SPAN, &rt, &c2) ==
                          SERVAL_STATUS_INVALID_ARGUMENT);
                    CHECK(std::memcmp(&rt, &snap, sizeof(snap)) == 0 && c2 == 0x1111u);
                }
                // Reversed range max < min -> INVALID_ARGUMENT
                if (lo > 0u) {
                    CHECK(serval_stream_repair_header_deserialize_relative(
                              rbuf, exp_sz, lo + 1u, lo, &rt, nullptr) ==
                          SERVAL_STATUS_INVALID_ARGUMENT);
                }
            }
        }
        // M2-R reconstructed win_start + win_len uint64 overflow rejection (untouched outputs!)
        {
            const serval_stream_repair_header_t rh_ovf{0x3FFF0u, 0x3FFF0u + 32u, 0u, 0x8001u, 0u, 0u};
            uint8_t ovf_wire[8]{};
            size_t ow = 0u;
            REQUIRE(serval_stream_repair_header_serialize_relative(&rh_ovf, ovf_wire, sizeof(ovf_wire), &ow) ==
                    SERVAL_STATUS_OK);
            REQUIRE(ow == 6u);
            // Low 18 bits 0x3FFF0u reconstructs to UINT64_MAX - 15u in [UINT64_MAX - 100u, UINT64_MAX],
            // so win_start + 32u overflows uint64_t -> MUST return INVALID_ARGUMENT without mutating outputs!
            serval_stream_repair_header_t dst_ovf = canon_gf32;
            size_t oc = 0x2222u;
            CHECK(serval_stream_repair_header_deserialize_relative(
                      ovf_wire, ow, UINT64_MAX - 100u, UINT64_MAX, &dst_ovf, &oc) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(&dst_ovf, &canon_gf32, sizeof(canon_gf32)) == 0 && oc == 0x2222u);
        }

        // Residue outside [min, max], short buffer, wrap > overlap & isolated 3-way overlap on M2-R
        REQUIRE(serval_stream_repair_header_serialize_relative(&canon_gf16, rbuf, sizeof(rbuf), &w) ==
                SERVAL_STATUS_OK);
        serval_stream_repair_header_t rt = canon_gf32;
        CHECK(serval_stream_repair_header_deserialize_relative(rbuf, 6u, 200u, 300u, &rt, nullptr) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_repair_header_deserialize_relative(rbuf, 5u, 50u, 200u, &rt, nullptr) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_stream_repair_header_deserialize_relative(wrap_u8, 6u, 50u, 200u, &rt, nullptr) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(std::memcmp(&rt, &canon_gf32, sizeof(canon_gf32)) == 0);
        {
            alignas(16) uint8_t r_arena[128];
            std::memset(r_arena, 0x55, sizeof(r_arena));
            auto* h_ptr = new (r_arena + 0u) serval_stream_repair_header_t(canon_gf16);
            auto* c_ptr = new (r_arena + 48u) size_t(0x4444u);
            uint8_t r_snap[sizeof(r_arena)];
            std::memcpy(r_snap, r_arena, sizeof(r_snap));
            // serialize_relative: wrap beats overlap + 3 isolated pairs
            CHECK(serval_stream_repair_header_serialize_relative(h_ptr, r_arena + 0u, 8u, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_repair_header_serialize_relative(h_ptr, r_arena + 28u, 8u, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_repair_header_serialize_relative(h_ptr, r_arena + 44u, 8u, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_repair_header_serialize_relative(
                      h_ptr, r_arena + 64u, 8u, reinterpret_cast<size_t*>(r_arena + 0u)) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(r_arena, r_snap, sizeof(r_snap)) == 0);
            // deserialize_relative: wrap beats overlap + 3 isolated pairs
            std::memcpy(r_arena + 64u, rbuf, 6u);
            std::memcpy(r_snap, r_arena, sizeof(r_snap));
            CHECK(serval_stream_repair_header_deserialize_relative(r_arena + 64u, 6u, 50u, 200u, h_ptr, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_repair_header_deserialize_relative(
                      r_arena + 64u, 6u, 50u, 200u, h_ptr, reinterpret_cast<size_t*>(r_arena + 0u)) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(r_arena, r_snap, sizeof(r_snap)) == 0);
            std::memcpy(r_arena + 28u, rbuf, 6u);
            std::memcpy(r_snap, r_arena, sizeof(r_snap));
            // Simultaneous overlap (in_buf vs out_hdr) + wrap (out_consumed) -> wrap MUST beat overlap!
            REQUIRE(serval_stream_repair_header_deserialize_relative(
                        r_arena + 28u, 6u, 50u, 200u, h_ptr, wrap_sz) ==
                    SERVAL_STATUS_INVALID_SIZE);
            CHECK(std::memcmp(r_arena, r_snap, sizeof(r_snap)) == 0);
            CHECK(serval_stream_repair_header_deserialize_relative(r_arena + 28u, 6u, 50u, 200u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(r_arena, r_snap, sizeof(r_snap)) == 0);
            std::memcpy(r_arena + 44u, rbuf, 6u);
            std::memcpy(r_snap, r_arena, sizeof(r_snap));
            CHECK(serval_stream_repair_header_deserialize_relative(r_arena + 44u, 6u, 50u, 200u, h_ptr, c_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(r_arena, r_snap, sizeof(r_snap)) == 0);
        }
    }

    // 13d. Multiplexed StreamCompactFrame (source 5/7/9 B + repair 8..14 B)
    {
        const uint64_t kMaxSeq = UINT64_MAX - 32u;
        CHECK(serval_stream_compact_frame_source_size(0u) == 5u);
        CHECK(serval_stream_compact_frame_source_size((UINT64_C(1) << 32u) - 1u) == 5u);
        CHECK(serval_stream_compact_frame_source_size(UINT64_C(1) << 32u) == 7u);
        CHECK(serval_stream_compact_frame_source_size((UINT64_C(1) << 48u) - 1u) == 7u);
        CHECK(serval_stream_compact_frame_source_size(UINT64_C(1) << 48u) == 9u);
        CHECK(serval_stream_compact_frame_source_size(kMaxSeq) == 9u);
        CHECK(serval_stream_compact_frame_source_size(kMaxSeq + 1u) == 0u);
        CHECK(serval_stream_compact_frame_source_size(UINT64_MAX) == 0u);

        // size_from_prefix edge cases
        CHECK(serval_stream_compact_frame_size_from_prefix(nullptr, 1u) == 0u);
        const uint8_t p_c1 = 0xC1u, p_c2 = 0xC2u, p_c3 = 0xC3u, p_c4 = 0xC4u;
        CHECK(serval_stream_compact_frame_size_from_prefix(&p_c1, 0u) == 0u);
        CHECK(serval_stream_compact_frame_size_from_prefix(wrap_u8, 4u) == 0u);
        CHECK(serval_stream_compact_frame_size_from_prefix(&p_c1, 1u) == 5u);
        CHECK(serval_stream_compact_frame_size_from_prefix(&p_c2, 1u) == 7u);
        CHECK(serval_stream_compact_frame_size_from_prefix(&p_c3, 1u) == 9u);
        CHECK(serval_stream_compact_frame_size_from_prefix(&p_c4, 1u) == 0u);
        uint8_t esc_p[11]{};
        esc_p[0] = 0xC0u;
        CHECK(serval_stream_compact_frame_size_from_prefix(esc_p, 10u) == 0u);
        CHECK(serval_stream_compact_frame_size_from_prefix(esc_p, 11u) == 13u);
        esc_p[10] = 0x80u;
        CHECK(serval_stream_compact_frame_size_from_prefix(esc_p, 11u) == 14u);

        // Source frame roundtrips (5B / 7B / 9B)
        const uint64_t seqs[] = {0u, 12345u, (UINT64_C(1) << 32u) - 1u,
                                 UINT64_C(1) << 32u, (UINT64_C(1) << 48u) - 1u,
                                 UINT64_C(1) << 48u, kMaxSeq};
        for (uint64_t seq : seqs) {
            const size_t exp_sz = serval_stream_compact_frame_source_size(seq);
            uint8_t fbuf[16];
            std::memset(fbuf, 0x99, sizeof(fbuf));
            size_t fw = 0u;
            CHECK(serval_stream_compact_frame_serialize_source(seq, fbuf, sizeof(fbuf), &fw) ==
                  SERVAL_STATUS_OK);
            CHECK(fw == exp_sz);
            CHECK(serval_stream_compact_frame_size_from_prefix(fbuf, 1u) == exp_sz);
            serval_stream_compact_frame_t frame{};
            std::memset(&frame, 0xAA, sizeof(frame));
            size_t fc = 0u;
            CHECK(serval_stream_compact_frame_deserialize(fbuf, sizeof(fbuf), &frame, &fc) ==
                  SERVAL_STATUS_OK);
            CHECK(fc == exp_sz);
            CHECK(frame.kind == SERVAL_STREAM_FRAME_SOURCE);
            CHECK(frame.reserved == 0u);
            CHECK(frame.source_seq == seq);
            CHECK(frame.repair.win_start == 0u && frame.repair.win_end_exclusive == 0u &&
                  frame.repair.repair_seq == 0u && frame.repair.repair_coord == 0u &&
                  frame.repair.flags == 0u && frame.repair.reserved == 0u);
        }

        // Repair frame roundtrip (canonical GF16/GF32 + 0xC0 escape)
        for (const auto& rh : {canon_gf16, canon_gf32, non_anch_gf16, wide_gf32}) {
            uint8_t fbuf[16]{};
            size_t fw = 0u;
            CHECK(serval_stream_compact_frame_serialize_repair(&rh, fbuf, sizeof(fbuf), &fw) ==
                  SERVAL_STATUS_OK);
            CHECK(serval_stream_compact_frame_size_from_prefix(fbuf, fw) == fw);
            serval_stream_compact_frame_t frame{};
            std::memset(&frame, 0xAA, sizeof(frame));
            size_t fc = 0u;
            CHECK(serval_stream_compact_frame_deserialize(fbuf, fw, &frame, &fc) == SERVAL_STATUS_OK);
            CHECK(fc == fw);
            CHECK(frame.kind == SERVAL_STREAM_FRAME_REPAIR);
            CHECK(frame.reserved == 0u);
            CHECK(frame.source_seq == 0u);
            CHECK(frame.repair.win_start == rh.win_start &&
                  frame.repair.win_end_exclusive == rh.win_end_exclusive &&
                  frame.repair.repair_seq == 0u &&
                  frame.repair.repair_coord == rh.repair_coord &&
                  frame.repair.flags == rh.flags && frame.repair.reserved == 0u);
        }

        // Reject invalid source seq, non-minimal source tags, unknown tags, short buffer, wrap/overlap
        uint8_t fbuf[16]{};
        size_t fw_sent = 0x3333u;
        CHECK(serval_stream_compact_frame_serialize_source(kMaxSeq + 1u, fbuf, sizeof(fbuf), &fw_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_compact_frame_serialize_source(0u, nullptr, sizeof(fbuf), &fw_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_compact_frame_serialize_source(0u, fbuf, 4u, &fw_sent) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_stream_compact_frame_serialize_source(0u, wrap_u8, 8u, &fw_sent) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(fw_sent == 0x3333u);

        serval_stream_compact_frame_t f_sent{};
        f_sent.kind = 99u;
        f_sent.source_seq = 0xCAFEBABEu;
        const serval_stream_compact_frame_t f_snap = f_sent;
        const uint8_t non_min_c2[7] = {0xC2u, 1u, 0u, 0u, 0u, 0u, 0u};
        const uint8_t non_min_c3[9] = {0xC3u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        const uint8_t bad_c4[9] = {0xC4u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        CHECK(serval_stream_compact_frame_deserialize(non_min_c2, sizeof(non_min_c2), &f_sent, &fw_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_compact_frame_deserialize(non_min_c3, sizeof(non_min_c3), &f_sent, &fw_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_compact_frame_deserialize(bad_c4, sizeof(bad_c4), &f_sent, &fw_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_compact_frame_deserialize(non_min_c2, 6u, &f_sent, &fw_sent) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(serval_stream_compact_frame_deserialize(nullptr, 5u, &f_sent, &fw_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_compact_frame_deserialize(non_min_c2, 5u, nullptr, &fw_sent) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_compact_frame_deserialize(wrap_u8, 5u, &f_sent, &fw_sent) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(std::memcmp(&f_sent, &f_snap, sizeof(f_snap)) == 0 && fw_sent == 0x3333u);

        // Strict C++20 byte-array arena: StreamCompactFrame serialize_source & deserialize
        // isolated pairwise overlap + wrap > overlap precedence
        {
            alignas(16) uint8_t f_arena[128];
            std::memset(f_arena, 0x44, sizeof(f_arena));
            auto* fr_ptr = new (f_arena + 0u) serval_stream_compact_frame_t{};
            fr_ptr->kind = 99u;
            fr_ptr->source_seq = 0xCAFEBABEu;
            auto* fc_ptr = new (f_arena + 64u) size_t(0x7777u);
            uint8_t fa_snap[sizeof(f_arena)];
            std::memcpy(fa_snap, f_arena, sizeof(fa_snap));

            // serialize_source: out_buf vs out_written overlap & wrap > overlap
            CHECK(serval_stream_compact_frame_serialize_source(42u, f_arena + 62u, 8u, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_compact_frame_serialize_source(42u, f_arena + 62u, 8u, fc_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(f_arena, fa_snap, sizeof(fa_snap)) == 0);

            // deserialize: wrap beats overlap + all 3 isolated pairs
            REQUIRE(serval_stream_compact_frame_serialize_source(42u, fbuf, sizeof(fbuf), nullptr) ==
                    SERVAL_STATUS_OK);
            std::memcpy(f_arena + 80u, fbuf, 5u);
            std::memcpy(fa_snap, f_arena, sizeof(fa_snap));
            CHECK(serval_stream_compact_frame_deserialize(f_arena + 80u, 5u, fr_ptr, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_compact_frame_deserialize(
                      f_arena + 80u, 5u, fr_ptr, reinterpret_cast<size_t*>(f_arena + 0u)) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(f_arena, fa_snap, sizeof(fa_snap)) == 0);
            std::memcpy(f_arena + 46u, fbuf, 5u);
            std::memcpy(fa_snap, f_arena, sizeof(fa_snap));
            // Simultaneous overlap (in_buf vs out_frame) + wrap (out_consumed) -> wrap MUST beat overlap!
            REQUIRE(serval_stream_compact_frame_deserialize(f_arena + 46u, 5u, fr_ptr, wrap_sz) ==
                    SERVAL_STATUS_INVALID_SIZE);
            CHECK(std::memcmp(f_arena, fa_snap, sizeof(fa_snap)) == 0);
            CHECK(serval_stream_compact_frame_deserialize(f_arena + 46u, 5u, fr_ptr, fc_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(f_arena, fa_snap, sizeof(fa_snap)) == 0);
            std::memcpy(f_arena + 62u, fbuf, 5u);
            std::memcpy(fa_snap, f_arena, sizeof(fa_snap));
            CHECK(serval_stream_compact_frame_deserialize(f_arena + 62u, 5u, fr_ptr, fc_ptr) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(f_arena, fa_snap, sizeof(fa_snap)) == 0);
        }
    }

    // 13e. End-to-end StreamEncoder -> StreamCompactFrame, standalone M2-Var compact, & M2-R relative -> StreamDecoder
    for (serval_stream_parity_field_t pf : {SERVAL_STREAM_PARITY_GF16, SERVAL_STREAM_PARITY_GF32}) {
        serval_stream_config_t cfg{};
        serval_stream_config_default(&cfg);
        cfg.window_size = 32u;
        cfg.packet_bytes = 37u;
        cfg.parity_field = pf;
        const size_t wire = serval_stream_repair_wire_bytes(cfg.packet_bytes, pf);

        ScopedStreamEncoder enc;
        ScopedStreamDecoder dec_compact;
        ScopedStreamDecoder dec_hdr_compact;
        ScopedStreamDecoder dec_rel;
        REQUIRE(serval_stream_encoder_create(&cfg, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec_compact.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec_hdr_compact.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec_rel.out()) == SERVAL_STATUS_OK);

        std::vector<uint8_t> src(32u * cfg.packet_bytes);
        fill_pattern(src.data(), src.size(), 90909u + pf);
        for (uint64_t q = 0u; q < 32u; ++q) {
            REQUIRE(serval_stream_encoder_add_source_packet(
                        enc.get(), q, src.data() + q * cfg.packet_bytes, cfg.packet_bytes) ==
                    SERVAL_STATUS_OK);
            if (q < 8u || q >= 12u) {
                uint8_t swire[SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES]{};
                size_t sw = 0u;
                REQUIRE(serval_stream_compact_frame_serialize_source(q, swire, sizeof(swire), &sw) ==
                        SERVAL_STATUS_OK);
                serval_stream_compact_frame_t sframe{};
                size_t sc = 0u;
                REQUIRE(serval_stream_compact_frame_deserialize(swire, sw, &sframe, &sc) ==
                        SERVAL_STATUS_OK);
                REQUIRE(sframe.kind == SERVAL_STREAM_FRAME_SOURCE && sframe.source_seq == q);
                REQUIRE(serval_stream_decoder_add_source_packet(
                            dec_compact.get(), sframe.source_seq,
                            src.data() + sframe.source_seq * cfg.packet_bytes, cfg.packet_bytes) ==
                        SERVAL_STATUS_OK);
                REQUIRE(serval_stream_decoder_add_source_packet(
                            dec_hdr_compact.get(), q, src.data() + q * cfg.packet_bytes, cfg.packet_bytes) ==
                        SERVAL_STATUS_OK);
                REQUIRE(serval_stream_decoder_add_source_packet(
                            dec_rel.get(), q, src.data() + q * cfg.packet_bytes, cfg.packet_bytes) ==
                        SERVAL_STATUS_OK);
            }
        }
        // Indeterminate omitted `repair_seq` MUST NOT be read by compact/relative Mode 2 helpers
        {
            serval_stream_repair_header_t uninit_rseq;
            uninit_rseq.win_start = 100u;
            uninit_rseq.win_end_exclusive = 132u;
            uninit_rseq.repair_coord = 0x8003u;
            uninit_rseq.flags = 0u;
            uninit_rseq.reserved = 0u;
            CHECK(serval_stream_repair_header_is_canonical_anchored(&uninit_rseq) == 1);
            CHECK(serval_stream_repair_header_compact_size(&uninit_rseq) == 8u);
            CHECK(serval_stream_repair_header_relative_size(&uninit_rseq) == 6u);
            uint8_t tmp_w[16]{};
            size_t tmp_n = 0u;
            CHECK(serval_stream_repair_header_serialize_compact(&uninit_rseq, tmp_w, sizeof(tmp_w), &tmp_n) ==
                  SERVAL_STATUS_OK);
            CHECK(tmp_n == 8u);
            CHECK(serval_stream_repair_header_serialize_relative(&uninit_rseq, tmp_w, sizeof(tmp_w), &tmp_n) ==
                  SERVAL_STATUS_OK);
            CHECK(tmp_n == 6u);
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            std::vector<uint8_t> rep(wire);
            serval_stream_repair_header_t hdr{};
            REQUIRE(serval_stream_encoder_emit_repair(enc.get(), rep.data(), rep.size(), &hdr) ==
                    SERVAL_STATUS_OK);
            CHECK(serval_stream_repair_header_is_canonical_anchored(&hdr) == 1);

            uint8_t cwire[SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES]{};
            size_t cw = 0u;
            REQUIRE(serval_stream_compact_frame_serialize_repair(&hdr, cwire, sizeof(cwire), &cw) ==
                    SERVAL_STATUS_OK);
            serval_stream_compact_frame_t cframe{};
            size_t cc = 0u;
            REQUIRE(serval_stream_compact_frame_deserialize(cwire, cw, &cframe, &cc) == SERVAL_STATUS_OK);
            CHECK(cframe.kind == SERVAL_STREAM_FRAME_REPAIR && cframe.repair.repair_seq == 0u);
            REQUIRE(serval_stream_decoder_add_repair_packet(
                        dec_compact.get(), &cframe.repair, rep.data(), rep.size()) == SERVAL_STATUS_OK);

            // Standalone repair_header_deserialize_compact path fed into live StreamDecoder
            serval_stream_repair_header_t ch_rt{};
            size_t chc = 0u;
            REQUIRE(serval_stream_repair_header_deserialize_compact(cwire, cw, &ch_rt, &chc) ==
                    SERVAL_STATUS_OK);
            CHECK(chc == cw && ch_rt.repair_seq == 0u);
            REQUIRE(serval_stream_decoder_add_repair_packet(
                        dec_hdr_compact.get(), &ch_rt, rep.data(), rep.size()) == SERVAL_STATUS_OK);

            uint8_t rwire[SERVAL_STREAM_HEADER_RELATIVE_GF32_BYTES]{};
            size_t rw = 0u;
            REQUIRE(serval_stream_repair_header_serialize_relative(&hdr, rwire, sizeof(rwire), &rw) ==
                    SERVAL_STATUS_OK);
            serval_stream_repair_header_t rh_rt{};
            size_t rc = 0u;
            REQUIRE(serval_stream_repair_header_deserialize_relative(
                        rwire, rw, 0u, 1000u, &rh_rt, &rc) == SERVAL_STATUS_OK);
            CHECK(rh_rt.repair_seq == 0u);
            REQUIRE(serval_stream_decoder_add_repair_packet(
                        dec_rel.get(), &rh_rt, rep.data(), rep.size()) == SERVAL_STATUS_OK);
        }
        for (serval_stream_decoder_t* d : {dec_compact.get(), dec_hdr_compact.get(), dec_rel.get()}) {
            CHECK(serval_stream_decoder_recovered_count(d) == 4u);
            for (uint64_t q = 8u; q < 12u; ++q) {
                std::vector<uint8_t> got(cfg.packet_bytes, 0u);
                CHECK(serval_stream_decoder_has_source_packet(d, q) == 1);
                size_t got_len = 0u;
                CHECK(serval_stream_decoder_copy_source_packet(d, q, got.data(), got.size(), &got_len) ==
                      SERVAL_STATUS_OK);
                CHECK(got_len == cfg.packet_bytes);
                CHECK(std::memcmp(got.data(), src.data() + q * cfg.packet_bytes, cfg.packet_bytes) == 0);
            }
        }
    }
}

}  // namespace

int main() {
    test_introspection_and_enums();
    test_pure_helpers_and_headers();
    test_null_invalid_and_transactional_reset();
    test_fountain_k1_odd_s_cross_tier_and_2p32();
    test_decode_block_reuse_and_overlap_checks();
    test_stream_poll_eviction_and_callbacks();
#if defined(SERVAL_HAS_GUARD_PAGES)
    test_guard_page_boundaries();
#endif
    test_asymmetric_threads_and_send();
    test_cross_isa_parity();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    test_whitebox_pool_injection_dispatch_and_k1_scratch();
#endif
    test_wave2_fountain_compact_and_session_framing();
    test_wave2_fountain_cache_policy();
    test_wave2_stream_compact_relative_and_multiplex_framing();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_c_api: FAILED (%d failures across %llu assertions)\n",
                     g_failures, static_cast<unsigned long long>(g_assertions));
        return 1;
    }
    std::printf("test_c_api: PASS (%llu assertions, abi=%u, ver=%s, isa=%s)\n",
                static_cast<unsigned long long>(g_assertions),
                static_cast<unsigned>(serval_abi_version()),
                serval_version_string(),
                serval_active_isa_name());
    return 0;
}
