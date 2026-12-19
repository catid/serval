// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive functional, adversarial & whitebox test suite for the Serval
// C99/C11 FFI (include/serval/serval_c.h). Includes ONLY the C header +
// standard library (+ OS guard-page primitives for zero-OOB verification).

#include "serval/serval_c.h"
#include "cheetah_rateless/stream.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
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

#if defined(SERVAL_C_ENABLE_TEST_HOOKS) && defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && \
    CHEETAH_RATELESS_ENABLE_TEST_HOOKS
# include "cheetah_rateless/workspace.hpp"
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
uint32_t serval_c_test_stream_encoder_pool_workers(const serval_stream_encoder_t* enc);
uint32_t serval_c_test_stream_decoder_pool_workers(const serval_stream_decoder_t* dec);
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

using ScopedThreadPool =
    ScopedHandle<serval_thread_pool_t, &serval_thread_pool_destroy>;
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

using ScopedStreamEncoderSentinelOut =
    ScopedSentinelOut<serval_stream_encoder_t, &serval_stream_encoder_destroy>;
using ScopedStreamDecoderSentinelOut =
    ScopedSentinelOut<serval_stream_decoder_t, &serval_stream_decoder_destroy>;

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
    const size_t kSizeMax = std::numeric_limits<size_t>::max();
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
    CHECK(serval_stream_encoder_destroy(nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_stream_decoder_destroy(nullptr) == SERVAL_STATUS_OK);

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

    serval_stream_config_default(&bad_scfg);
    bad_scfg.packet_bytes = kSizeMax;
    CHECK(serval_stream_encoder_create(&bad_scfg, senc_out.arm()) == SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(senc_out.is_null());
    CHECK(serval_stream_decoder_create(&bad_scfg, nullptr, nullptr, sdec_out.arm()) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(sdec_out.is_null());
    // Packet bytes just below validate_stream_config's cap still overflow workspace sizing -> INVALID_SIZE.
    serval_stream_config_t bad_scfg_ws{};
    serval_stream_config_default(&bad_scfg_ws);
    bad_scfg_ws.packet_bytes = (kSizeMax / 4u) - (2u * 64u);
    CHECK(serval_stream_encoder_create(&bad_scfg_ws, senc_out.arm()) == SERVAL_STATUS_INVALID_SIZE);
    CHECK(senc_out.is_null());
    CHECK(serval_stream_decoder_create(&bad_scfg_ws, nullptr, nullptr, sdec_out.arm()) ==
          SERVAL_STATUS_INVALID_SIZE);
    CHECK(sdec_out.is_null());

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

    CHECK(senc.destroy_now() == SERVAL_STATUS_OK);
    CHECK(sdec.destroy_now() == SERVAL_STATUS_OK);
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

        // Pristine degree-0 repair succeeds on dec_ptr; on dec, default trust-transport mode (0)
        // drops the tampered redundant degree-0 repair in O(1), while opt-in strict mode (1)
        // rejects it with SERVAL_STATUS_INVALID_ARGUMENT!
        CHECK(serval_stream_decoder_add_repair_packet(dec_ptr.get(), &fresh_hdr, pristine_rep, wire) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_add_repair_packet(dec.get(), &fresh_hdr, tampered_rep, wire) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_set_verify_wire_consistency(dec.get(), 1u) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_add_repair_packet(dec.get(), &fresh_hdr, tampered_rep, wire) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_decoder_set_verify_wire_consistency(dec.get(), 0u) ==
              SERVAL_STATUS_OK);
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
//         Send Handoff & Rendezvoused 4-Worker Parallel Stream Stress
// ============================================================================
void test_asymmetric_threads_and_send() {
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
    {
        serval_stream_config_t scfg{};
        serval_stream_config_default(&scfg);
        scfg.window_size = 32u;
        scfg.packet_bytes = 65u;
        scfg.num_threads = 3u;
        ScopedStreamEncoder senc_owner;
        ScopedStreamDecoder sdec_owner;
        REQUIRE(serval_stream_encoder_create(&scfg, senc_owner.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&scfg, nullptr, nullptr, sdec_owner.out()) == SERVAL_STATUS_OK);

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
            const serval_status_t st3 = serval_stream_encoder_destroy(senc);
            const serval_status_t st4 = serval_stream_decoder_destroy(sdec);
            destroy_ok.store(st3 == SERVAL_STATUS_OK && st4 == SERVAL_STATUS_OK);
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

    // 8d. 4 parallel threads rendezvoused after handle creation running independent Stream pairs (TSan)
    {
        std::atomic<int> errs{0};
        std::mutex bar_mu;
        std::condition_variable bar_cv;
        int ready_count = 0;

        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([t, &errs, &bar_mu, &bar_cv, &ready_count]() {
                const size_t S = 131u + static_cast<size_t>(t);
                std::vector<uint8_t> src(32u * S);
                fill_pattern(src.data(), src.size(), static_cast<uint64_t>(9000 + t));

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
                    (swire == exp_swire) &&
                    (serval_stream_encoder_create(&scfg, senc.out()) == SERVAL_STATUS_OK) &&
                    (serval_stream_decoder_create(&scfg, nullptr, nullptr, sdec.out()) == SERVAL_STATUS_OK);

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
// Test 9: Cross-ISA Parity (Scalar Stream Encode <-> Every Supported Host ISA Decode)
// ============================================================================
void test_cross_isa_parity() {
    ScopedIsaGuard isa_guard;

    const serval_isa_t host_max = serval_host_max_isa();
    for (serval_stream_parity_field_t pf : {SERVAL_STREAM_PARITY_GF16, SERVAL_STREAM_PARITY_GF32}) {
        serval_stream_config_t cfg{};
        serval_stream_config_default(&cfg);
        cfg.window_size = 64u;
        cfg.packet_bytes = 257u;
        cfg.parity_field = pf;
        const size_t S = cfg.packet_bytes;
        const size_t wire = serval_stream_repair_wire_bytes(S, pf);
        REQUIRE(wire == expected_stream_wire(S, pf));
        const uint32_t N = 48u;
        const uint32_t kBurst = 12u;
        const uint64_t kDropStart = 16u;
        std::vector<uint8_t> src(N * S);
        fill_pattern(src.data(), src.size(), 2026u + static_cast<uint64_t>(pf));

        REQUIRE(serval_set_forced_isa(SERVAL_ISA_SCALAR) == SERVAL_STATUS_OK);
        ScopedStreamEncoder ref_enc;
        REQUIRE(serval_stream_encoder_create(&cfg, ref_enc.out()) == SERVAL_STATUS_OK);
        for (uint64_t q = 0u; q < N; ++q) {
            REQUIRE(serval_stream_encoder_add_source_packet(ref_enc.get(), q, src.data() + q * S, S) ==
                    SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> scalar_reps(kBurst * wire);
        std::vector<serval_stream_repair_header_t> scalar_hdrs(kBurst);
        REQUIRE(serval_stream_encoder_emit_repair_batch_contiguous(
                    ref_enc.get(), kBurst, scalar_reps.data(), scalar_reps.size(), wire,
                    scalar_hdrs.data()) == SERVAL_STATUS_OK);

        for (uint32_t isa = SERVAL_ISA_SCALAR; isa <= SERVAL_ISA_AVX512_GFNI; ++isa) {
            if (serval_isa_supported(isa) != 1) continue;
            CHECK(serval_set_forced_isa(isa) == SERVAL_STATUS_OK);

            ScopedStreamEncoder enc;
            REQUIRE(serval_stream_encoder_create(&cfg, enc.out()) == SERVAL_STATUS_OK);
            for (uint64_t q = 0u; q < N; ++q) {
                REQUIRE(serval_stream_encoder_add_source_packet(enc.get(), q, src.data() + q * S, S) ==
                        SERVAL_STATUS_OK);
            }
            std::vector<uint8_t> isa_reps(kBurst * wire);
            std::vector<serval_stream_repair_header_t> isa_hdrs(kBurst);
            REQUIRE(serval_stream_encoder_emit_repair_batch_contiguous(
                        enc.get(), kBurst, isa_reps.data(), isa_reps.size(), wire,
                        isa_hdrs.data()) == SERVAL_STATUS_OK);
            CHECK(isa_reps == scalar_reps);
            CHECK(std::memcmp(isa_hdrs.data(), scalar_hdrs.data(),
                              kBurst * sizeof(serval_stream_repair_header_t)) == 0);

            ScopedStreamDecoder dec;
            REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec.out()) == SERVAL_STATUS_OK);
            for (uint64_t q = 0u; q < N; ++q) {
                if (q < kDropStart || q >= kDropStart + kBurst) {
                    REQUIRE(serval_stream_decoder_add_source_packet(dec.get(), q, src.data() + q * S, S) ==
                            SERVAL_STATUS_OK);
                }
            }
            REQUIRE(serval_stream_decoder_add_repair_batch_contiguous(
                        dec.get(), scalar_hdrs.data(), scalar_reps.data(), scalar_reps.size(), wire,
                        kBurst) == SERVAL_STATUS_OK);
            CHECK(serval_stream_decoder_recovered_count(dec.get()) == kBurst);
            for (uint64_t q = kDropStart; q < kDropStart + kBurst; ++q) {
                std::vector<uint8_t> got(S, 0u);
                size_t gl = 0u;
                REQUIRE(serval_stream_decoder_copy_source_packet(dec.get(), q, got.data(), S, &gl) ==
                        SERVAL_STATUS_OK);
                CHECK(gl == S && std::memcmp(got.data(), src.data() + q * S, S) == 0);
            }
        }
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

void test_whitebox_pool_injection_and_dispatch() {
    ScopedHooksCleanup cleanup;

    // 10b. CThreadPool failure injection on create() and stream handle reset()s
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
        serval_stream_config_t scfg4{};
        serval_stream_config_default(&scfg4);
        scfg4.window_size = 32u;
        scfg4.packet_bytes = 33u;
        scfg4.num_threads = 4u;

        uint64_t ws_before = 0u, we_before = 0u, wj_before = 0u;
        serval_c_test_pool_worker_lifecycle_counts(&ws_before, &we_before, &wj_before);

        serval_c_test_set_pool_fail_injection(sp.mode, sp.fail_after);
        ScopedStreamEncoderSentinelOut se;
        ScopedStreamDecoderSentinelOut sd;
        CHECK(serval_stream_encoder_create(&scfg4, se.arm()) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(se.is_null());
        CHECK(serval_stream_decoder_create(&scfg4, nullptr, nullptr, sd.arm()) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(sd.is_null());
        serval_c_test_set_pool_fail_injection(0, 0u);

        uint64_t ws_after = 0u, we_after = 0u, wj_after = 0u;
        serval_c_test_pool_worker_lifecycle_counts(&ws_after, &we_after, &wj_after);
        CHECK((ws_after - ws_before) == (we_after - we_before));
        CHECK((ws_after - ws_before) == (wj_after - wj_before));
        if (sp.mode == 2) {
            CHECK((ws_after - ws_before) == 2u * static_cast<uint64_t>(sp.fail_after));
        }

        serval_stream_config_t scfg2 = scfg4;
        scfg2.num_threads = 2u;

        SimpleCbCounter cb_cnt{};
        ScopedStreamEncoder senc;
        ScopedStreamDecoder sdec;
        REQUIRE(serval_stream_encoder_create(&scfg2, senc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&scfg2, &simple_count_cb, &cb_cnt, sdec.out()) ==
                SERVAL_STATUS_OK);

        std::vector<uint8_t> src(4u * 33u);
        fill_pattern(src.data(), src.size(), 9100u + sp.fail_after);

        REQUIRE(serval_stream_encoder_add_source_packet(senc.get(), 0u, src.data(), 33u) == SERVAL_STATUS_OK);
        uint8_t srep0[34]{};
        serval_stream_repair_header_t shdr0{};
        REQUIRE(serval_stream_encoder_emit_repair(senc.get(), srep0, sizeof(srep0), &shdr0) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_add_repair_packet(sdec.get(), &shdr0, srep0, sizeof(srep0)) ==
                SERVAL_STATUS_OK);
        CHECK(cb_cnt.count == 1u && cb_cnt.last_seq == 0u);
        CHECK(serval_stream_decoder_recovered_count(sdec.get()) == 1u);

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

        serval_c_test_pool_worker_lifecycle_counts(&ws_before, &we_before, &wj_before);
        serval_c_test_set_pool_fail_injection(sp.mode, sp.fail_after);
        CHECK(serval_stream_encoder_reset(senc.get(), &scfg4) == SERVAL_STATUS_OUT_OF_MEMORY);
        CHECK(serval_stream_decoder_reset(sdec.get(), &scfg4, nullptr, nullptr) ==
              SERVAL_STATUS_OUT_OF_MEMORY);
        serval_c_test_set_pool_fail_injection(0, 0u);
        serval_c_test_pool_worker_lifecycle_counts(&ws_after, &we_after, &wj_after);
        CHECK((ws_after - ws_before) == (we_after - we_before));
        CHECK((ws_after - ws_before) == (wj_after - wj_before));
        if (sp.mode == 2) {
            CHECK((ws_after - ws_before) == 2u * static_cast<uint64_t>(sp.fail_after));
        }

        CHECK(serval_stream_encoder_num_threads(senc.get()) == 2u);
        CHECK(serval_c_test_stream_encoder_pool_workers(senc.get()) == 1u);
        CHECK(serval_stream_decoder_num_threads(sdec.get()) == 2u);
        CHECK(serval_c_test_stream_decoder_pool_workers(sdec.get()) == 1u);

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
    DispatchLog log;
    serval_c_test_set_dispatch_observer(&dispatch_observer_cb, &log);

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

    // 10d. Verify ZERO retained caller pointers in Stream handles & cleared callback user_ctx!
    {
        const size_t S = 37u;
        std::vector<uint8_t> src(8u * S);
        fill_pattern(src.data(), src.size(), 55555u);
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

// ============================================================================
// Test 14: Wave B-3B Runtime/Dispatcher/C-ABI Verification
//   - W4-b: CThreadPool spin -> idle park -> re-wake Dekker stress, partial
//     active-worker transitions, rapid create/destroy, concurrent independent handles.
//   - W7: KernelTable tagged-sentinel cache invalidation across every supported
//     ISA, unsupported-ISA rejection stability, and clear_forced_isa() toggles.
// ============================================================================
// Test 15 (Wave B-3D): Shared serval_thread_pool_t Lifecycle & Concurrent Stream Stress
// ============================================================================
void test_wave_b3d_shared_pool_streaming() {
    CHECK(serval_thread_pool_destroy(nullptr) == SERVAL_STATUS_OK);
    CHECK(serval_thread_pool_num_threads(nullptr) == 0u);
    CHECK(serval_thread_pool_create(4u, nullptr) == SERVAL_STATUS_INVALID_ARGUMENT);
    {
        auto* wrap_out = reinterpret_cast<serval_thread_pool_t**>(
            std::numeric_limits<uintptr_t>::max() - 1u);
        CHECK(serval_thread_pool_create(1u, wrap_out) == SERVAL_STATUS_INVALID_SIZE);
    }
    {
        ScopedSentinelOut<serval_thread_pool_t, &serval_thread_pool_destroy> bad_out;
        CHECK(serval_thread_pool_create(SERVAL_MAX_THREADS + 1u, bad_out.arm()) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(bad_out.is_null());
    }

    {
        ScopedThreadPool p0;
        ScopedThreadPool p1;
        REQUIRE(serval_thread_pool_create(0u, p0.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_thread_pool_create(1u, p1.out()) == SERVAL_STATUS_OK);
        CHECK(serval_thread_pool_num_threads(p0.get()) == 1u);
        CHECK(serval_thread_pool_num_threads(p1.get()) == 1u);

#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        uint64_t s0 = 0u, e0 = 0u, j0 = 0u;
        serval_c_test_pool_worker_lifecycle_counts(&s0, &e0, &j0);
#endif
        serval_stream_config_t scfg4{};
        serval_stream_config_default(&scfg4);
        scfg4.window_size = 32u;
        scfg4.packet_bytes = 64u;
        scfg4.num_threads = 4u;

        ScopedStreamEncoder se1;
        ScopedStreamDecoder sd1;
        REQUIRE(serval_stream_encoder_create_with_pool(&scfg4, p1.get(), se1.out()) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create_with_pool(
                    &scfg4, nullptr, nullptr, p1.get(), sd1.out()) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_num_threads(se1.get()) == 1u);
        CHECK(serval_stream_decoder_num_threads(sd1.get()) == 1u);

        REQUIRE(serval_stream_encoder_reset(se1.get(), &scfg4) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_reset(sd1.get(), &scfg4, nullptr, nullptr) ==
                SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_num_threads(se1.get()) == 1u);
        CHECK(serval_stream_decoder_num_threads(sd1.get()) == 1u);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        uint64_t s1 = 0u, e1 = 0u, j1 = 0u;
        serval_c_test_pool_worker_lifecycle_counts(&s1, &e1, &j1);
        CHECK(s1 == s0);
        CHECK(e1 == e0);
        CHECK(j1 == j0);
#endif
    }

    {
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        uint64_t s0 = 0u, e0 = 0u, j0 = 0u;
        serval_c_test_pool_worker_lifecycle_counts(&s0, &e0, &j0);
#endif
        ScopedThreadPool pool;
        REQUIRE(serval_thread_pool_create(4u, pool.out()) == SERVAL_STATUS_OK);
        CHECK(serval_thread_pool_num_threads(pool.get()) == 4u);

        serval_stream_config_t bad_scfg{};
        serval_stream_config_default(&bad_scfg);
        bad_scfg.num_threads = SERVAL_MAX_THREADS + 1u;
        {
            ScopedStreamEncoderSentinelOut se_bad;
            CHECK(serval_stream_encoder_create_with_pool(&bad_scfg, pool.get(), se_bad.arm()) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(se_bad.is_null());
        }
        {
            ScopedStreamDecoderSentinelOut sd_bad;
            CHECK(serval_stream_decoder_create_with_pool(&bad_scfg, nullptr, nullptr, pool.get(), sd_bad.arm()) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(sd_bad.is_null());
        }

        serval_stream_config_t scfg1{};
        serval_stream_config_default(&scfg1);
        scfg1.window_size = 32u;
        scfg1.packet_bytes = 64u;
        scfg1.num_threads = 1u;

        CHECK(serval_stream_encoder_create_with_pool(
                  &scfg1, pool.get(), reinterpret_cast<serval_stream_encoder_t**>(pool.get())) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_decoder_create_with_pool(
                  &scfg1, nullptr, nullptr, pool.get(),
                  reinterpret_cast<serval_stream_decoder_t**>(pool.get())) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_thread_pool_num_threads(pool.get()) == 4u);

        ScopedStreamEncoder se;
        ScopedStreamDecoder sd;
        REQUIRE(serval_stream_encoder_create_with_pool(&scfg1, pool.get(), se.out()) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create_with_pool(
                    &scfg1, nullptr, nullptr, pool.get(), sd.out()) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_num_threads(se.get()) == 4u);
        CHECK(serval_stream_decoder_num_threads(sd.get()) == 4u);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        CHECK(serval_c_test_stream_encoder_pool_workers(se.get()) == 3u);
        CHECK(serval_c_test_stream_decoder_pool_workers(sd.get()) == 3u);
        {
            uint64_t s1 = 0u, e1 = 0u, j1 = 0u;
            serval_c_test_pool_worker_lifecycle_counts(&s1, &e1, &j1);
            CHECK(s1 - s0 == 3u);
        }
#endif

        CHECK(pool.destroy_now() == SERVAL_STATUS_OK);
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        {
            uint64_t s1 = 0u, e1 = 0u, j1 = 0u;
            serval_c_test_pool_worker_lifecycle_counts(&s1, &e1, &j1);
            CHECK(j1 == j0);
        }
#endif

        serval_stream_config_t scfg8 = scfg1;
        scfg8.num_threads = 8u;
        REQUIRE(serval_stream_encoder_reset(se.get(), nullptr) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_reset(se.get(), &scfg8) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_reset(sd.get(), nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_reset(sd.get(), &scfg8, nullptr, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_encoder_num_threads(se.get()) == 4u);
        CHECK(serval_stream_decoder_num_threads(sd.get()) == 4u);

        std::vector<uint8_t> ssrc(32u * 64u);
        fill_pattern(ssrc.data(), ssrc.size(), 0xB3D2u);
        for (uint64_t seq = 0u; seq < 32u; ++seq) {
            REQUIRE(serval_stream_encoder_add_source_packet(
                        se.get(), seq, ssrc.data() + seq * 64u, 64u) == SERVAL_STATUS_OK);
            if (seq < 5u || seq >= 8u) {
                REQUIRE(serval_stream_decoder_add_source_packet(
                            sd.get(), seq, ssrc.data() + seq * 64u, 64u) == SERVAL_STATUS_OK);
            }
        }
        const size_t srep_w = serval_stream_encoder_repair_wire_bytes(se.get());
        std::vector<uint8_t> srep(3u * srep_w, 0u);
        serval_stream_repair_header_t shdrs[3]{};
        REQUIRE(serval_stream_encoder_emit_repair_batch_contiguous(
                    se.get(), 3u, srep.data(), srep.size(), srep_w, shdrs) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_add_repair_batch_contiguous(
                    sd.get(), shdrs, srep.data(), srep.size(), srep_w, 3u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_recovered_count(sd.get()) == 3u);
        for (uint32_t r = 0u; r < 3u; ++r) {
            uint64_t rseq = 0u;
            uint8_t rpkt[64]{};
            size_t got = 0u;
            REQUIRE(serval_stream_decoder_pop_recovered(
                        sd.get(), &rseq, rpkt, sizeof(rpkt), &got) == SERVAL_STATUS_OK);
            CHECK(got == 64u);
            CHECK(rseq >= 5u && rseq < 8u);
            CHECK(std::memcmp(rpkt, ssrc.data() + rseq * 64u, 64u) == 0);
        }

        se.reset();
        sd.reset();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
        {
            uint64_t s2 = 0u, e2 = 0u, j2 = 0u;
            serval_c_test_pool_worker_lifecycle_counts(&s2, &e2, &j2);
            CHECK(s2 - s0 == 3u);
            CHECK(e2 - e0 == 3u);
            CHECK(j2 - j0 == 3u);
        }
#endif
    }

    // 4 concurrent caller threads sharing ONE 4T serval_thread_pool_t across Stream handles (TSan)
    {
        ScopedThreadPool shared;
        REQUIRE(serval_thread_pool_create(4u, shared.out()) == SERVAL_STATUS_OK);
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (uint32_t t = 0u; t < 4u; ++t) {
            threads.emplace_back([t, pool_ptr = shared.get(), &failures]() {
                constexpr uint32_t W = 32u;
                constexpr size_t S = 256u;
                serval_stream_config_t cfg{};
                serval_stream_config_default(&cfg);
                cfg.window_size = W;
                cfg.packet_bytes = S;
                cfg.parity_field = ((t & 1u) != 0u) ? SERVAL_STREAM_PARITY_GF32 : SERVAL_STREAM_PARITY_GF16;
                cfg.key_seed = t + 10u;
                const size_t wire = serval_stream_repair_wire_bytes(S, cfg.parity_field);

                std::vector<uint8_t> src(W * S);
                fill_pattern(src.data(), src.size(), 0xB3D300u + t);
                ScopedStreamEncoder enc;
                ScopedStreamDecoder dec;
                if (serval_stream_encoder_create_with_pool(&cfg, pool_ptr, enc.out()) != SERVAL_STATUS_OK ||
                    serval_stream_decoder_create_with_pool(&cfg, nullptr, nullptr, pool_ptr, dec.out()) !=
                        SERVAL_STATUS_OK) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                std::vector<uint8_t> reps(4u * wire);
                serval_stream_repair_header_t hdrs[4]{};
                std::vector<uint8_t> out(S);
                for (int iter = 0; iter < 6; ++iter) {
                    if (serval_stream_encoder_reset(enc.get(), nullptr) != SERVAL_STATUS_OK ||
                        serval_stream_decoder_reset(dec.get(), nullptr, nullptr, nullptr) != SERVAL_STATUS_OK) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    for (uint64_t q = 0u; q < W; ++q) {
                        if (serval_stream_encoder_add_source_packet(
                                enc.get(), q, src.data() + q * S, S) != SERVAL_STATUS_OK) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        if (q < 8u || q >= 12u) {
                            if (serval_stream_decoder_add_source_packet(
                                    dec.get(), q, src.data() + q * S, S) != SERVAL_STATUS_OK) {
                                failures.fetch_add(1, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                    if (serval_stream_encoder_emit_repair_batch_contiguous(
                            enc.get(), 4u, reps.data(), reps.size(), wire, hdrs) != SERVAL_STATUS_OK ||
                        serval_stream_decoder_add_repair_batch_contiguous(
                            dec.get(), hdrs, reps.data(), reps.size(), wire, 4u) != SERVAL_STATUS_OK ||
                        serval_stream_decoder_recovered_count(dec.get()) != 4u) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    for (uint64_t q = 8u; q < 12u; ++q) {
                        size_t got = 0u;
                        if (serval_stream_decoder_copy_source_packet(dec.get(), q, out.data(), S, &got) !=
                                SERVAL_STATUS_OK ||
                            got != S || std::memcmp(out.data(), src.data() + q * S, S) != 0) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
        }
        for (std::thread& th : threads) th.join();
        CHECK(failures.load() == 0);
    }
}

void test_wave_c25_short_and_relative_framing() {
    constexpr uint64_t kMaxSeq = std::numeric_limits<uint64_t>::max() - 32u;

    auto make_rh = [](uint64_t ws, uint64_t wl, uint32_t rc, bool gf32) {
        serval_stream_repair_header_t rh{};
        rh.win_start = ws;
        rh.win_end_exclusive = ws + wl;
        rh.repair_seq = 0xDEADBEEFCAFEBABEULL;
        rh.repair_coord = rc;
        rh.flags = gf32 ? static_cast<uint16_t>(SERVAL_STREAM_REPAIR_FLAG_GF32) : uint16_t{0u};
        rh.reserved = 0u;
        return rh;
    };
    auto snap_obj = [](const auto& obj, uint8_t* dst) {
        std::memcpy(dst, static_cast<const void*>(&obj), sizeof(obj));
    };
    auto obj_eq_snap = [](const auto& obj, const uint8_t* snap) {
        return std::memcmp(static_cast<const void*>(&obj), snap, sizeof(obj)) == 0;
    };

    // 0. Pin ALL 11 Wave C-2.5 framing macro constants in serval_c.h
    CHECK(SERVAL_STREAM_FRAME_SHORT_MIN_BYTES == 2u);
    CHECK(SERVAL_STREAM_FRAME_SHORT_MIN_REPAIR_BYTES == 6u);
    CHECK(SERVAL_STREAM_FRAME_SHORT_MAX_BYTES == 14u);
    CHECK(SERVAL_STREAM_FRAME_SHORT_MAX_WINDOW == 256u);
    CHECK(SERVAL_STREAM_FRAME_RELATIVE_MIN_BYTES == 2u);
    CHECK(SERVAL_STREAM_FRAME_RELATIVE_SOURCE_BYTES == 2u);
    CHECK(SERVAL_STREAM_FRAME_RELATIVE_TINY_GF16_BYTES == 5u);
    CHECK(SERVAL_STREAM_FRAME_RELATIVE_FULL_GF16_BYTES == 6u);
    CHECK(SERVAL_STREAM_FRAME_RELATIVE_FULL_GF32_BYTES == 7u);
    CHECK(SERVAL_STREAM_FRAME_RELATIVE_MAX_BYTES == 7u);
    CHECK(SERVAL_STREAM_FRAME_RELATIVE_MAX_SPAN == UINT64_C(32768));

    // 1. M2-Var StreamCompactFrame untouched regression guard (0xC4..0xFF rejected)
    {
        CHECK(SERVAL_STREAM_FRAME_COMPACT_MIN_BYTES == 5u);
        CHECK(SERVAL_STREAM_FRAME_COMPACT_MAX_BYTES == 14u);
        CHECK(serval_stream_compact_frame_source_size(42u) == 5u);
        for (uint32_t t = 0xC4u; t <= 0xFFu; ++t) {
            uint8_t raw[16]{};
            raw[0] = static_cast<uint8_t>(t);
            CHECK(serval_stream_compact_frame_size_from_prefix(raw, 1u) == 0u);
            serval_stream_compact_frame_t frame{};
            std::memset(&frame, 0xCC, sizeof(frame));
            uint8_t snap[sizeof(frame)]{};
            snap_obj(frame, snap);
            size_t c = 777u;
            CHECK(serval_stream_compact_frame_deserialize(raw, sizeof(raw), &frame, &c) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(obj_eq_snap(frame, snap) && c == 777u);
        }
    }

    // 1b. Indeterminate/uninitialized repair_seq MUST NOT be read by any of the 4 new repair C APIs
    {
        serval_stream_repair_header_t uninit_short;
        uninit_short.win_start = 100u;
        uninit_short.win_end_exclusive = 164u;
        uninit_short.repair_coord = 0x8003u;
        uninit_short.flags = 0u;
        uninit_short.reserved = 0u;
        // repair_seq intentionally left uninitialized!
        CHECK(serval_stream_short_frame_repair_size(&uninit_short) == 6u);
        CHECK(serval_stream_relative_frame_repair_size(&uninit_short) == 5u);
        uint8_t tmp[16]{};
        size_t n = 0u;
        CHECK(serval_stream_short_frame_serialize_repair(&uninit_short, tmp, sizeof(tmp), &n) ==
              SERVAL_STATUS_OK);
        CHECK(n == 6u && tmp[0] == 0xC7u);
        CHECK(serval_stream_relative_frame_serialize_repair(&uninit_short, tmp, sizeof(tmp), &n) ==
              SERVAL_STATUS_OK);
        CHECK(n == 5u && (tmp[0] & 0xC0u) == 0xC0u);

        serval_stream_repair_header_t uninit_gf32;
        uninit_gf32.win_start = 500u;
        uninit_gf32.win_end_exclusive = 564u;
        uninit_gf32.repair_coord = 0x812345u;
        uninit_gf32.flags = static_cast<uint16_t>(SERVAL_STREAM_REPAIR_FLAG_GF32);
        uninit_gf32.reserved = 0u;
        // repair_seq intentionally left uninitialized!
        CHECK(serval_stream_short_frame_repair_size(&uninit_gf32) == 9u);
        CHECK(serval_stream_relative_frame_repair_size(&uninit_gf32) == 7u);
        CHECK(serval_stream_short_frame_serialize_repair(&uninit_gf32, tmp, sizeof(tmp), &n) ==
              SERVAL_STATUS_OK);
        CHECK(n == 9u);
        CHECK(serval_stream_relative_frame_serialize_repair(&uninit_gf32, tmp, sizeof(tmp), &n) ==
              SERVAL_STATUS_OK);
        CHECK(n == 7u);
    }

    const auto* wrap_in =
        reinterpret_cast<const uint8_t*>(std::numeric_limits<uintptr_t>::max() - 1u);
    auto* wrap_out = reinterpret_cast<uint8_t*>(std::numeric_limits<uintptr_t>::max() - 1u);
    const auto* wrap_rh = reinterpret_cast<const serval_stream_repair_header_t*>(
        std::numeric_limits<uintptr_t>::max() - 1u);
    auto* wrap_frame = reinterpret_cast<serval_stream_compact_frame_t*>(
        std::numeric_limits<uintptr_t>::max() - 1u);
    auto* wrap_sz = reinterpret_cast<size_t*>(std::numeric_limits<uintptr_t>::max() - 1u);

    // 2. F1 StreamShortFrame C ABI (all 6 symbols)
    {
        CHECK(serval_stream_short_frame_size_from_prefix(nullptr, 4u) == 0u);
        uint8_t dummy = 0xC4u;
        CHECK(serval_stream_short_frame_size_from_prefix(&dummy, 0u) == 0u);
        CHECK(serval_stream_short_frame_repair_size(nullptr) == 0u);
        CHECK(serval_stream_short_frame_size_from_prefix(wrap_in, 4u) == 0u);
        CHECK(serval_stream_short_frame_repair_size(wrap_rh) == 0u);

        // Exhaustive 256-tag prefix sweep through C ABI (incl. 0xC0 10B / 11B GF16 / 11B GF32)
        for (uint32_t t = 0u; t <= 0xFFu; ++t) {
            const uint8_t b = static_cast<uint8_t>(t);
            const size_t sz1 = serval_stream_short_frame_size_from_prefix(&b, 1u);
            if (t < 0xC0u) {
                const uint32_t hi = t >> 6u;
                const size_t meta_b = ((t & 0x20u) != 0u) ? 4u : 3u;
                const size_t ws_b = (hi == 0u) ? 4u : ((hi == 1u) ? 6u : 8u);
                CHECK(sz1 == 1u + meta_b + ws_b);
            } else if (t == 0xC0u) {
                CHECK(sz1 == 0u);
                uint8_t c0[14]{};
                c0[0] = 0xC0u;
                for (size_t pl = 1u; pl <= 10u; ++pl) {
                    CHECK(serval_stream_short_frame_size_from_prefix(c0, pl) == 0u);
                }
                c0[10] = 0x00u;
                CHECK(serval_stream_short_frame_size_from_prefix(c0, 11u) == 13u);
                c0[10] = 0x80u;
                CHECK(serval_stream_short_frame_size_from_prefix(c0, 11u) == 14u);
            } else if (t == 0xC1u) {
                CHECK(sz1 == 5u);
            } else if (t == 0xC2u) {
                CHECK(sz1 == 7u);
            } else if (t == 0xC3u) {
                CHECK(sz1 == 9u);
            } else if (t == 0xC4u) {
                CHECK(sz1 == 2u);
            } else if (t == 0xC5u) {
                CHECK(sz1 == 3u);
            } else if (t == 0xC6u) {
                CHECK(sz1 == 4u);
            } else if (t == 0xC7u) {
                CHECK(sz1 == 6u);
            } else if (t == 0xC8u) {
                CHECK(sz1 == 7u);
            } else if (t == 0xC9u) {
                CHECK(sz1 == 8u);
            } else {
                CHECK(sz1 == 0u);
                uint8_t raw[16]{};
                raw[0] = b;
                serval_stream_compact_frame_t poison{};
                std::memset(&poison, 0xCC, sizeof(poison));
                uint8_t psnap[sizeof(poison)]{};
                snap_obj(poison, psnap);
                size_t c = 444u;
                CHECK(serval_stream_short_frame_deserialize(raw, 1u, &poison, &c) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(serval_stream_short_frame_deserialize(raw, sizeof(raw), &poison, &c) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(obj_eq_snap(poison, psnap) && c == 444u);
            }
        }

        // Source boundaries across 0xC4/C5/C6/C1/C2/C3 + poisoned NULL-count + truncations
        struct SrcCase {
            uint64_t seq;
            size_t sz;
            uint8_t tag;
        };
        const SrcCase scs[] = {
            {0u, 2u, 0xC4u},
            {255u, 2u, 0xC4u},
            {256u, 3u, 0xC5u},
            {65535u, 3u, 0xC5u},
            {65536u, 4u, 0xC6u},
            {16777215u, 4u, 0xC6u},
            {16777216u, 5u, 0xC1u},
            {0xFFFFFFFFULL, 5u, 0xC1u},
            {0x100000000ULL, 7u, 0xC2u},
            {0xFFFFFFFFFFFFULL, 7u, 0xC2u},
            {0x1000000000000ULL, 9u, 0xC3u},
            {kMaxSeq, 9u, 0xC3u},
        };
        for (const SrcCase& sc : scs) {
            CHECK(serval_stream_short_frame_source_size(sc.seq) == sc.sz);
            uint8_t buf[16]{};
            size_t w = 0u;
            REQUIRE(serval_stream_short_frame_serialize_source(sc.seq, buf, sizeof(buf), &w) ==
                    SERVAL_STATUS_OK);
            CHECK(w == sc.sz && buf[0] == sc.tag);
            CHECK(serval_stream_short_frame_size_from_prefix(buf, 1u) == sc.sz);

            // Freshly 0xA5-poisoned NULL-count serialize & deserialize
            uint8_t buf_null[16]{};
            std::memset(buf_null, 0xA5, sizeof(buf_null));
            CHECK(serval_stream_short_frame_serialize_source(sc.seq, buf_null, sizeof(buf_null),
                                                             nullptr) == SERVAL_STATUS_OK);
            CHECK(std::memcmp(buf_null, buf, w) == 0 && buf_null[w] == 0xA5u);

            serval_stream_compact_frame_t frame{};
            std::memset(&frame, 0xA5, sizeof(frame));
            size_t c = 0u;
            REQUIRE(serval_stream_short_frame_deserialize(buf, w, &frame, &c) == SERVAL_STATUS_OK);
            CHECK(c == sc.sz && frame.kind == SERVAL_STREAM_FRAME_SOURCE &&
                  frame.reserved == 0u && frame.source_seq == sc.seq &&
                  frame.repair.win_start == 0u);

            serval_stream_compact_frame_t frame_null{};
            std::memset(&frame_null, 0xA5, sizeof(frame_null));
            CHECK(serval_stream_short_frame_deserialize(buf, w, &frame_null, nullptr) ==
                  SERVAL_STATUS_OK);
            CHECK(frame_null.kind == SERVAL_STREAM_FRAME_SOURCE && frame_null.reserved == 0u &&
                  frame_null.source_seq == sc.seq && frame_null.repair.win_start == 0u);

            // Truncation check (0..w-1) with padding-safe byte snapshot
            for (size_t tr = 0u; tr < w; ++tr) {
                serval_stream_compact_frame_t poison{};
                std::memset(&poison, 0xCC, sizeof(poison));
                uint8_t psnap[sizeof(poison)]{};
                snap_obj(poison, psnap);
                size_t cp = 888u;
                CHECK(serval_stream_short_frame_deserialize(buf, tr, &poison, &cp) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(obj_eq_snap(poison, psnap) && cp == 888u);
            }
        }

        // Short anchored GF16 repairs (0xC7/C8/C9), ALL M2-Var/0xC0 fallback widths (6..14 B),
        // NULL-count, truncations [0..w-1], & canonicality
        const serval_stream_repair_header_t rep_cases[] = {
            make_rh(0u, 1u, 0x8000u, false),                     // 6 B (0xC7)
            make_rh(65535u, 256u, 0xFFFFu, false),               // 6 B (0xC7)
            make_rh(65536u, 64u, 0x8003u, false),                // 7 B (0xC8)
            make_rh(16777216u, 256u, 0x8007u, false),            // 8 B (0xC9)
            make_rh(0xFFFFFFFFULL, 128u, 0x8005u, false),        // 8 B (0xC9)
            make_rh(100u, 257u, 0x8003u, false),                 // 8 B M2-Var GF16 (< 2^32)
            make_rh(100u, 64u, 0x800003u, true),                 // 9 B M2-Var GF32 (< 2^32)
            make_rh(0x100000000ULL, 64u, 0x8003u, false),        // 10 B M2-Var GF16 (< 2^48)
            make_rh(0x100000000ULL, 64u, 0x800003u, true),       // 11 B M2-Var GF32 (< 2^48)
            make_rh(0x1000000000000ULL, 64u, 0x8003u, false),    // 12 B M2-Var GF16 (>= 2^48)
            make_rh(0x1000000000000ULL, 64u, 0x800003u, true),   // 13 B M2-Var GF32 (>= 2^48)
            make_rh(50u, 0u, 0x8003u, false),                    // 13 B 0xC0 escape GF16
            make_rh(50u, 0u, 0x800003u, true),                   // 14 B 0xC0 escape GF32
        };
        const size_t rep_exp[] = {6u, 6u, 7u, 8u, 8u, 8u, 9u, 10u, 11u, 12u, 13u, 13u, 14u};
        for (size_t i = 0u; i < 13u; ++i) {
            const serval_stream_repair_header_t& rh = rep_cases[i];
            CHECK(serval_stream_short_frame_repair_size(&rh) == rep_exp[i]);
            uint8_t buf[16]{};
            size_t w = 0u;
            REQUIRE(serval_stream_short_frame_serialize_repair(&rh, buf, sizeof(buf), &w) ==
                    SERVAL_STATUS_OK);
            CHECK(w == rep_exp[i]);

            // Freshly 0xA5-poisoned NULL-count serialize & deserialize
            uint8_t buf_null[16]{};
            std::memset(buf_null, 0xA5, sizeof(buf_null));
            CHECK(serval_stream_short_frame_serialize_repair(&rh, buf_null, sizeof(buf_null),
                                                             nullptr) == SERVAL_STATUS_OK);
            CHECK(std::memcmp(buf_null, buf, w) == 0 && buf_null[w] == 0xA5u);

            if (i < 5u) {
                uint8_t m2[16]{};
                size_t m2w = 0u;
                REQUIRE(serval_stream_repair_header_serialize_compact(&rh, m2, sizeof(m2), &m2w) ==
                        SERVAL_STATUS_OK);
                serval_stream_compact_frame_t rej{};
                std::memset(&rej, 0xDD, sizeof(rej));
                uint8_t rsnap[sizeof(rej)]{};
                snap_obj(rej, rsnap);
                size_t rc_bad = 666u;
                CHECK(serval_stream_short_frame_deserialize(m2, m2w, &rej, &rc_bad) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(obj_eq_snap(rej, rsnap) && rc_bad == 666u);

                uint8_t bad_meta[16]{};
                std::memcpy(bad_meta, buf, w);
                bad_meta[w - 1u] |= 0x80u;
                CHECK(serval_stream_short_frame_deserialize(bad_meta, w, &rej, &rc_bad) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(obj_eq_snap(rej, rsnap) && rc_bad == 666u);
            }
            serval_stream_compact_frame_t frame{};
            std::memset(&frame, 0xA5, sizeof(frame));
            size_t c = 0u;
            REQUIRE(serval_stream_short_frame_deserialize(buf, w, &frame, &c) == SERVAL_STATUS_OK);
            CHECK(c == rep_exp[i] && frame.kind == SERVAL_STREAM_FRAME_REPAIR &&
                  frame.reserved == 0u && frame.source_seq == 0u &&
                  frame.repair.win_start == rh.win_start &&
                  frame.repair.win_end_exclusive == rh.win_end_exclusive &&
                  frame.repair.repair_coord == rh.repair_coord &&
                  frame.repair.flags == rh.flags && frame.repair.reserved == 0u &&
                  frame.repair.repair_seq == 0u);

            serval_stream_compact_frame_t frame_null{};
            std::memset(&frame_null, 0xA5, sizeof(frame_null));
            CHECK(serval_stream_short_frame_deserialize(buf, w, &frame_null, nullptr) ==
                  SERVAL_STATUS_OK);
            CHECK(frame_null.kind == SERVAL_STREAM_FRAME_REPAIR &&
                  frame_null.repair.win_start == rh.win_start &&
                  frame_null.repair.win_end_exclusive == rh.win_end_exclusive &&
                  frame_null.repair.repair_coord == rh.repair_coord &&
                  frame_null.repair.flags == rh.flags && frame_null.repair.repair_seq == 0u);

            // Truncations [0..w-1] for EVERY short & fallback repair width (incl. 0xC0 10B & 11B)
            for (size_t tr = 0u; tr < w; ++tr) {
                serval_stream_compact_frame_t poison{};
                std::memset(&poison, 0xCC, sizeof(poison));
                uint8_t psnap[sizeof(poison)]{};
                snap_obj(poison, psnap);
                size_t cp = 898u;
                CHECK(serval_stream_short_frame_deserialize(buf, tr, &poison, &cp) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(obj_eq_snap(poison, psnap) && cp == 898u);
            }
        }

        // Error immutability, invalid headers, second-stage out_cap < need, size-before-validity,
        // wrapped pointers across all 3 status-returning F1 wrappers, and full 3-way overlaps
        {
            uint8_t buf[16]{};
            std::memset(buf, 0xA5, sizeof(buf));
            uint8_t bsnap[sizeof(buf)]{};
            std::memcpy(bsnap, buf, sizeof(buf));
            size_t w = 555u;

            CHECK(serval_stream_short_frame_source_size(kMaxSeq + 1u) == 0u);
            CHECK(serval_stream_short_frame_serialize_source(kMaxSeq + 1u, buf, sizeof(buf), &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_short_frame_serialize_source(1u, nullptr, 16u, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            // Size-before-validity precedence: out_cap < min beats invalid seq / invalid hdr
            CHECK(serval_stream_short_frame_serialize_source(kMaxSeq + 1u, buf, 1u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_serialize_source(256u, buf, 2u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);

            // Invalid repair headers
            serval_stream_repair_header_t bad_flags = make_rh(10u, 16u, 0x8003u, false);
            bad_flags.flags = 0x0002u;
            serval_stream_repair_header_t bad_res = make_rh(10u, 16u, 0x8003u, false);
            bad_res.reserved = 1u;
            serval_stream_repair_header_t bad_inv = make_rh(10u, 16u, 0x8003u, false);
            bad_inv.win_end_exclusive = 5u;
            for (const auto& bh : {bad_flags, bad_res, bad_inv}) {
                CHECK(serval_stream_short_frame_repair_size(&bh) == 0u);
                CHECK(serval_stream_short_frame_serialize_repair(&bh, buf, 5u, &w) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_stream_short_frame_serialize_repair(&bh, buf, sizeof(buf), &w) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
            }
            CHECK(serval_stream_short_frame_serialize_repair(nullptr, buf, sizeof(buf), &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_short_frame_serialize_repair(&rep_cases[0], nullptr, 16u, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);

            // Second-stage out_cap = need - 1 across EVERY repair tier needing 7..14 B
            for (size_t i = 2u; i < 13u; ++i) {
                CHECK(serval_stream_short_frame_serialize_repair(
                          &rep_cases[i], buf, rep_exp[i] - 1u, &w) == SERVAL_STATUS_INVALID_SIZE);
            }
            CHECK(std::memcmp(buf, bsnap, sizeof(buf)) == 0 && w == 555u);

            // Wrapped pointers on every status-returning F1 wrapper
            serval_stream_compact_frame_t cf{};
            std::memset(&cf, 0xA5, sizeof(cf));
            uint8_t csnap[sizeof(cf)]{};
            snap_obj(cf, csnap);
            const uint8_t valid_src[2] = {0xC4u, 0x07u};
            CHECK(serval_stream_short_frame_serialize_source(1u, wrap_out, 16u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_serialize_source(1u, buf, sizeof(buf), wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_serialize_repair(wrap_rh, buf, sizeof(buf), &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_serialize_repair(&rep_cases[0], wrap_out, 16u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_serialize_repair(&rep_cases[0], buf, sizeof(buf),
                                                             wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_deserialize(wrap_in, 8u, &cf, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_deserialize(valid_src, 2u, wrap_frame, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_deserialize(valid_src, 2u, &cf, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_short_frame_deserialize(nullptr, 2u, &cf, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_short_frame_deserialize(valid_src, 2u, nullptr, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(buf, bsnap, sizeof(buf)) == 0 && obj_eq_snap(cf, csnap) && w == 555u);

            // Full 3-way overlap checks with whole-union &ov byte-immutability snapshots
            union OverlapU {
                serval_stream_repair_header_t hdr;
                serval_stream_compact_frame_t frame;
                size_t sz;
            };
            OverlapU ov{};
            auto* ov_raw = static_cast<uint8_t*>(static_cast<void*>(&ov));
            uint8_t ov_snap[sizeof(ov)]{};

            // out_buf overlaps out_written (active member: ov.sz == 0 -> byte 0 == 0x00, 8 B tag)
            std::memset(&ov, 0x00, sizeof(ov));
            ov.sz = 0u;
            std::memcpy(ov_snap, &ov, sizeof(ov));
            CHECK(serval_stream_short_frame_serialize_source(1u, ov_raw, 16u, &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_short_frame_serialize_repair(&rep_cases[0], ov_raw, 16u, &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_short_frame_deserialize(ov_raw, 8u, &cf, &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(&ov, ov_snap, sizeof(ov)) == 0 && obj_eq_snap(cf, csnap));

            // hdr overlaps out_buf and hdr overlaps out_written (active member: ov.hdr)
            std::memset(&ov, 0x77, sizeof(ov));
            ov.hdr = make_rh(10u, 16u, 0x8003u, false);
            std::memcpy(ov_snap, &ov, sizeof(ov));
            CHECK(serval_stream_short_frame_serialize_repair(&ov.hdr, ov_raw, 16u, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_short_frame_serialize_repair(&ov.hdr, buf, sizeof(buf), &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(&ov, ov_snap, sizeof(ov)) == 0 &&
                  std::memcmp(buf, bsnap, sizeof(buf)) == 0 && w == 555u);

            // in overlaps out_frame and out_frame overlaps out_consumed (active member: ov.frame)
            std::memset(&ov, 0x00, sizeof(ov));
            ov.frame = serval_stream_compact_frame_t{};
            std::memcpy(ov_snap, &ov, sizeof(ov));
            CHECK(serval_stream_short_frame_deserialize(ov_raw, 8u, &ov.frame, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_short_frame_deserialize(valid_src, 2u, &ov.frame, &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(&ov, ov_snap, sizeof(ov)) == 0 && obj_eq_snap(cf, csnap) &&
                  w == 555u);
        }
    }

    // 3. F2 StreamRelativeFrame C ABI (all 6 symbols)
    {
        CHECK(serval_stream_relative_frame_size_from_prefix(nullptr, 4u) == 0u);
        uint8_t dummy = 0x00u;
        CHECK(serval_stream_relative_frame_size_from_prefix(&dummy, 0u) == 0u);
        CHECK(serval_stream_relative_frame_repair_size(nullptr) == 0u);
        CHECK(serval_stream_relative_frame_size_from_prefix(wrap_in, 4u) == 0u);
        CHECK(serval_stream_relative_frame_repair_size(wrap_rh) == 0u);
        CHECK(serval_stream_relative_frame_source_size(kMaxSeq) == 2u);
        CHECK(serval_stream_relative_frame_source_size(kMaxSeq + 1u) == 0u);

        // Exhaustive 256-tag 1-byte prefix sizing + reserved rejection (1001xxxx / 1011xxxx)
        for (uint32_t t = 0u; t <= 0xFFu; ++t) {
            const uint8_t b = static_cast<uint8_t>(t);
            const size_t sz = serval_stream_relative_frame_size_from_prefix(&b, 1u);
            if (t < 0x80u) {
                CHECK(sz == 2u);
            } else if (t < 0x90u) {
                CHECK(sz == 6u);
            } else if (t < 0xA0u) {
                CHECK(sz == 0u);
            } else if (t < 0xB0u) {
                CHECK(sz == 7u);
            } else if (t < 0xC0u) {
                CHECK(sz == 0u);
            } else {
                CHECK(sz == 5u);
            }
            if (sz == 0u) {
                uint8_t bad[8]{};
                bad[0] = b;
                serval_stream_compact_frame_t poison{};
                std::memset(&poison, 0xCC, sizeof(poison));
                uint8_t psnap[sizeof(poison)]{};
                snap_obj(poison, psnap);
                size_t cp = 777u;
                CHECK(serval_stream_relative_frame_deserialize(bad, 1u, 0u, 100u, &poison, &cp) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(serval_stream_relative_frame_deserialize(bad, 8u, 0u, 100u, &poison, &cp) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(obj_eq_snap(poison, psnap) && cp == 777u);
            }
        }

        // Source wraparound + poisoned NULL-count + truncations + max span 32767 ok / 32768 rejected
        {
            uint8_t buf[8]{};
            size_t w = 0u;
            REQUIRE(serval_stream_relative_frame_serialize_source(32775u, buf, sizeof(buf), &w) ==
                    SERVAL_STATUS_OK);
            CHECK(w == 2u && buf[0] == 0x00u && buf[1] == 0x07u);

            uint8_t buf_null[8]{};
            std::memset(buf_null, 0xA5, sizeof(buf_null));
            CHECK(serval_stream_relative_frame_serialize_source(32775u, buf_null, sizeof(buf_null),
                                                                nullptr) == SERVAL_STATUS_OK);
            CHECK(std::memcmp(buf_null, buf, 2u) == 0 && buf_null[2] == 0xA5u);

            serval_stream_compact_frame_t frame{};
            std::memset(&frame, 0xA5, sizeof(frame));
            size_t c = 0u;
            REQUIRE(serval_stream_relative_frame_deserialize(
                        buf, w, 20000u, 20000u + 32767u, &frame, &c) == SERVAL_STATUS_OK);
            CHECK(c == 2u && frame.kind == SERVAL_STREAM_FRAME_SOURCE &&
                  frame.reserved == 0u && frame.source_seq == 32775u);

            serval_stream_compact_frame_t frame_null{};
            std::memset(&frame_null, 0xA5, sizeof(frame_null));
            CHECK(serval_stream_relative_frame_deserialize(
                      buf, w, 20000u, 20000u + 32767u, &frame_null, nullptr) == SERVAL_STATUS_OK);
            CHECK(frame_null.kind == SERVAL_STREAM_FRAME_SOURCE && frame_null.reserved == 0u &&
                  frame_null.source_seq == 32775u);

            // Source truncations (0, 1) + span/interval failures with byte-immutability snapshots
            serval_stream_compact_frame_t poison{};
            std::memset(&poison, 0xDD, sizeof(poison));
            uint8_t psnap[sizeof(poison)]{};
            snap_obj(poison, psnap);
            size_t cp = 616u;
            for (size_t tr = 0u; tr < 2u; ++tr) {
                CHECK(serval_stream_relative_frame_deserialize(
                          buf, tr, 20000u, 20000u + 32767u, &poison, &cp) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(obj_eq_snap(poison, psnap) && cp == 616u);
            }
            CHECK(serval_stream_relative_frame_deserialize(
                      buf, w, 20000u, 20000u + 32768u, &poison, &cp) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_relative_frame_deserialize(buf, w, 32776u, 32780u, &poison, &cp) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(obj_eq_snap(poison, psnap) && cp == 616u);
        }

        // Repair 5 B tiny GF16, 6 B full GF16, 7 B full GF32 + NULL-count + truncations + canonicality
        {
            const serval_stream_repair_header_t rh_tiny = make_rh(0u, 1u, 0x8000u, false);
            const serval_stream_repair_header_t rh_full16 = make_rh(32765u, 257u, 0xFFFFu, false);
            const serval_stream_repair_header_t rh_gf32 = make_rh(32765u, 64u, 0xFFFFFFu, true);
            const serval_stream_repair_header_t rhs[3] = {rh_tiny, rh_full16, rh_gf32};
            const size_t exp_sz[3] = {5u, 6u, 7u};
            const uint64_t mins[3] = {0u, 32000u, 32000u};
            const uint64_t maxs[3] = {100u, 33000u, 33000u};

            for (size_t i = 0u; i < 3u; ++i) {
                CHECK(serval_stream_relative_frame_repair_size(&rhs[i]) == exp_sz[i]);
                uint8_t buf[8]{};
                size_t w = 0u;
                REQUIRE(serval_stream_relative_frame_serialize_repair(
                            &rhs[i], buf, sizeof(buf), &w) == SERVAL_STATUS_OK);
                CHECK(w == exp_sz[i]);
                if (i == 0u) {
                    CHECK(buf[0] == 0xC0u && buf[1] == 0u && buf[2] == 0u && buf[3] == 0u &&
                          buf[4] == 0u);
                }

                // Freshly 0xA5-poisoned NULL-count serialize & deserialize
                uint8_t buf_null[8]{};
                std::memset(buf_null, 0xA5, sizeof(buf_null));
                CHECK(serval_stream_relative_frame_serialize_repair(
                          &rhs[i], buf_null, sizeof(buf_null), nullptr) == SERVAL_STATUS_OK);
                CHECK(std::memcmp(buf_null, buf, w) == 0 && buf_null[w] == 0xA5u);

                serval_stream_compact_frame_t frame{};
                std::memset(&frame, 0xA5, sizeof(frame));
                size_t c = 0u;
                REQUIRE(serval_stream_relative_frame_deserialize(
                            buf, w, mins[i], maxs[i], &frame, &c) == SERVAL_STATUS_OK);
                CHECK(c == exp_sz[i] && frame.kind == SERVAL_STREAM_FRAME_REPAIR &&
                      frame.reserved == 0u && frame.source_seq == 0u &&
                      frame.repair.win_start == rhs[i].win_start &&
                      frame.repair.win_end_exclusive == rhs[i].win_end_exclusive &&
                      frame.repair.repair_coord == rhs[i].repair_coord &&
                      frame.repair.flags == rhs[i].flags && frame.repair.repair_seq == 0u);

                serval_stream_compact_frame_t frame_null{};
                std::memset(&frame_null, 0xA5, sizeof(frame_null));
                CHECK(serval_stream_relative_frame_deserialize(
                          buf, w, mins[i], maxs[i], &frame_null, nullptr) == SERVAL_STATUS_OK);
                CHECK(frame_null.kind == SERVAL_STREAM_FRAME_REPAIR &&
                      frame_null.repair.win_start == rhs[i].win_start &&
                      frame_null.repair.win_end_exclusive == rhs[i].win_end_exclusive &&
                      frame_null.repair.repair_coord == rhs[i].repair_coord &&
                      frame_null.repair.flags == rhs[i].flags && frame_null.repair.repair_seq == 0u);

                // Truncations [0..w-1] across 5 B / 6 B / 7 B with byte-immutability snapshots
                for (size_t tr = 0u; tr < w; ++tr) {
                    serval_stream_compact_frame_t poison{};
                    std::memset(&poison, 0xCC, sizeof(poison));
                    uint8_t psnap[sizeof(poison)]{};
                    snap_obj(poison, psnap);
                    size_t cp = 717u;
                    CHECK(serval_stream_relative_frame_deserialize(
                              buf, tr, mins[i], maxs[i], &poison, &cp) ==
                          SERVAL_STATUS_INVALID_SIZE);
                    CHECK(obj_eq_snap(poison, psnap) && cp == 717u);
                }
            }

            // Repair-specific out-of-interval rejection across ALL 3 widths (5/6/7 B, ws_low = 1 vs [32767, 32768])
            {
                const serval_stream_repair_header_t ooi_rhs[3] = {
                    make_rh(1u, 16u, 0x8003u, false),      // 5 B tiny GF16
                    make_rh(1u, 300u, 0x8003u, false),     // 6 B full GF16
                    make_rh(1u, 16u, 0x800003u, true),     // 7 B full GF32
                };
                const size_t ooi_exp[3] = {5u, 6u, 7u};
                for (size_t i = 0u; i < 3u; ++i) {
                    uint8_t ooi_buf[8]{};
                    size_t ooi_w = 0u;
                    REQUIRE(serval_stream_relative_frame_serialize_repair(
                                &ooi_rhs[i], ooi_buf, sizeof(ooi_buf), &ooi_w) == SERVAL_STATUS_OK);
                    CHECK(ooi_w == ooi_exp[i]);
                    serval_stream_compact_frame_t poison{};
                    std::memset(&poison, 0x5C, sizeof(poison));
                    uint8_t psnap[sizeof(poison)]{};
                    snap_obj(poison, psnap);
                    size_t cp = 818u;
                    CHECK(serval_stream_relative_frame_deserialize(
                              ooi_buf, ooi_w, 32767u, 32768u, &poison, &cp) ==
                          SERVAL_STATUS_INVALID_ARGUMENT);
                    CHECK(obj_eq_snap(poison, psnap) && cp == 818u);
                    // Positive sanity: [32767, 32769] accepts and reconstructs win_start == 32769
                    CHECK(serval_stream_relative_frame_deserialize(
                              ooi_buf, ooi_w, 32767u, 32769u, &poison, &cp) == SERVAL_STATUS_OK);
                    CHECK(cp == ooi_exp[i] && poison.repair.win_start == 32769u);
                }
            }

            // Reject non-canonical 6 B full GF16 for ALL win_len in [1..256]
            for (uint32_t lm1 = 0u; lm1 <= 255u; ++lm1) {
                const uint64_t v =
                    (uint64_t{0x8u} << 44u) | (static_cast<uint64_t>(lm1) << 15u);
                uint8_t raw[6] = {
                    static_cast<uint8_t>((v >> 40u) & 0xFFu),
                    static_cast<uint8_t>((v >> 32u) & 0xFFu),
                    static_cast<uint8_t>((v >> 24u) & 0xFFu),
                    static_cast<uint8_t>((v >> 16u) & 0xFFu),
                    static_cast<uint8_t>((v >> 8u) & 0xFFu),
                    static_cast<uint8_t>(v & 0xFFu),
                };
                serval_stream_compact_frame_t poison{};
                std::memset(&poison, 0xEE, sizeof(poison));
                uint8_t psnap[sizeof(poison)]{};
                snap_obj(poison, psnap);
                size_t cp = 919u;
                CHECK(serval_stream_relative_frame_deserialize(raw, 6u, 0u, 100u, &poison, &cp) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(obj_eq_snap(poison, psnap) && cp == 919u);
            }

            // Error immutability, invalid headers, second-stage out_cap < need, size-before-validity,
            // wrapped pointers across all 3 status-returning F2 wrappers, and full 3-way overlaps
            uint8_t buf[8]{};
            std::memset(buf, 0xA5, sizeof(buf));
            uint8_t bsnap[sizeof(buf)]{};
            std::memcpy(bsnap, buf, sizeof(buf));
            size_t w = 654u;

            CHECK(serval_stream_relative_frame_serialize_source(kMaxSeq + 1u, buf, sizeof(buf),
                                                                &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_relative_frame_serialize_source(1u, nullptr, 8u, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            // Size-before-validity precedence
            CHECK(serval_stream_relative_frame_serialize_source(kMaxSeq + 1u, buf, 1u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);

            // Invalid / non-anchored repair headers
            serval_stream_repair_header_t bad_non_anc = make_rh(10u, 16u, 0x0001u, false);
            serval_stream_repair_header_t bad_empty = make_rh(10u, 0u, 0x8003u, false);
            serval_stream_repair_header_t bad_res = make_rh(10u, 16u, 0x8003u, false);
            bad_res.reserved = 1u;
            for (const auto& bh : {bad_non_anc, bad_empty, bad_res}) {
                CHECK(serval_stream_relative_frame_repair_size(&bh) == 0u);
                CHECK(serval_stream_relative_frame_serialize_repair(&bh, buf, 4u, &w) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_stream_relative_frame_serialize_repair(&bh, buf, sizeof(buf), &w) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
            }
            CHECK(serval_stream_relative_frame_serialize_repair(nullptr, buf, sizeof(buf), &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_relative_frame_serialize_repair(&rh_tiny, nullptr, 8u, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);

            // Second-stage out_cap < need where out_cap >= kTinyRepairBytes (5 B)
            CHECK(serval_stream_relative_frame_serialize_repair(&rh_full16, buf, 5u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);  // 6 B full GF16
            CHECK(serval_stream_relative_frame_serialize_repair(&rh_gf32, buf, 6u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);  // 7 B full GF32
            CHECK(std::memcmp(buf, bsnap, sizeof(buf)) == 0 && w == 654u);

            // Wrapped pointers on every status-returning F2 wrapper
            serval_stream_compact_frame_t cf{};
            std::memset(&cf, 0xA5, sizeof(cf));
            uint8_t csnap[sizeof(cf)]{};
            snap_obj(cf, csnap);
            const uint8_t valid_src[2] = {0x00u, 0x05u};
            CHECK(serval_stream_relative_frame_serialize_source(1u, wrap_out, 8u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_relative_frame_serialize_source(1u, buf, sizeof(buf), wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_relative_frame_serialize_repair(wrap_rh, buf, sizeof(buf), &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_relative_frame_serialize_repair(&rh_tiny, wrap_out, 8u, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_relative_frame_serialize_repair(&rh_tiny, buf, sizeof(buf),
                                                                wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_relative_frame_deserialize(wrap_in, 8u, 0u, 100u, &cf, &w) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_relative_frame_deserialize(valid_src, 2u, 0u, 100u, wrap_frame,
                                                           &w) == SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_relative_frame_deserialize(valid_src, 2u, 0u, 100u, &cf, wrap_sz) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(serval_stream_relative_frame_deserialize(nullptr, 2u, 0u, 100u, &cf, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_relative_frame_deserialize(valid_src, 2u, 0u, 100u, nullptr, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(buf, bsnap, sizeof(buf)) == 0 && obj_eq_snap(cf, csnap) && w == 654u);

            // Full 3-way overlap checks on F2 C ABI with whole-union &ov byte-immutability snapshots
            union OverlapU {
                serval_stream_repair_header_t hdr;
                serval_stream_compact_frame_t frame;
                size_t sz;
            };
            OverlapU ov{};
            auto* ov_raw = static_cast<uint8_t*>(static_cast<void*>(&ov));
            uint8_t ov_snap[sizeof(ov)]{};

            std::memset(&ov, 0x00, sizeof(ov));
            ov.sz = 0u;
            std::memcpy(ov_snap, &ov, sizeof(ov));
            CHECK(serval_stream_relative_frame_serialize_source(1u, ov_raw, 8u, &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_relative_frame_serialize_repair(&rh_tiny, ov_raw, 8u, &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_relative_frame_deserialize(ov_raw, 2u, 0u, 100u, &cf, &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(&ov, ov_snap, sizeof(ov)) == 0 && obj_eq_snap(cf, csnap));

            std::memset(&ov, 0x77, sizeof(ov));
            ov.hdr = rh_tiny;
            std::memcpy(ov_snap, &ov, sizeof(ov));
            CHECK(serval_stream_relative_frame_serialize_repair(&ov.hdr, ov_raw, 8u, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_relative_frame_serialize_repair(&ov.hdr, buf, sizeof(buf),
                                                                &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(&ov, ov_snap, sizeof(ov)) == 0 &&
                  std::memcmp(buf, bsnap, sizeof(buf)) == 0 && w == 654u);

            std::memset(&ov, 0x00, sizeof(ov));
            ov.frame = serval_stream_compact_frame_t{};
            std::memcpy(ov_snap, &ov, sizeof(ov));
            CHECK(serval_stream_relative_frame_deserialize(ov_raw, 2u, 0u, 100u, &ov.frame, &w) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_relative_frame_deserialize(valid_src, 2u, 0u, 100u, &ov.frame,
                                                           &ov.sz) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(std::memcmp(&ov, ov_snap, sizeof(ov)) == 0 && obj_eq_snap(cf, csnap) &&
                  w == 654u);
        }
    }
}

void test_wave_c4_abi_and_perf_fixes() {
    // 1. Deliverable 1: serval_stream_decoder_{set,get}_verify_wire_consistency
    //    (default 0 = O(1) trust-transport mode, opt-in 1/nonzero = strict wire-consistency mode,
    //     persistence across reset(NULL) & reset(cfg), NULL safety, 1A dup-source check, and
    //     callback re-entrancy rejection).
    {
        CHECK(serval_stream_decoder_get_verify_wire_consistency(nullptr) == 0);
        CHECK(serval_stream_decoder_set_verify_wire_consistency(nullptr, 0u) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_decoder_set_verify_wire_consistency(nullptr, 1u) ==
              SERVAL_STATUS_INVALID_ARGUMENT);

        serval_stream_config_t cfg{};
        serval_stream_config_default(&cfg);
        cfg.window_size = 16u;
        cfg.packet_bytes = 23u;
        cfg.parity_field = SERVAL_STREAM_PARITY_GF16;
        cfg.key_seed = 77u;

        ScopedStreamEncoder enc;
        ScopedStreamDecoder dec;
        REQUIRE(serval_stream_encoder_create(&cfg, enc.out()) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec.out()) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_get_verify_wire_consistency(dec.get()) == 0);

        const size_t rwire = serval_stream_encoder_repair_wire_bytes(enc.get());
        std::vector<uint8_t> src(16u * cfg.packet_bytes);
        fill_pattern(src.data(), src.size(), 4401u);
        for (uint64_t q = 0u; q < 16u; ++q) {
            REQUIRE(serval_stream_encoder_add_source_packet(
                        enc.get(), q, src.data() + q * cfg.packet_bytes, cfg.packet_bytes) ==
                    SERVAL_STATUS_OK);
            REQUIRE(serval_stream_decoder_add_source_packet(
                        dec.get(), q, src.data() + q * cfg.packet_bytes, cfg.packet_bytes) ==
                    SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> rep(rwire, 0u);
        serval_stream_repair_header_t rh{};
        REQUIRE(serval_stream_encoder_emit_repair(enc.get(), rep.data(), rep.size(), &rh) ==
                SERVAL_STATUS_OK);

        // Corrupt repair on fully-known window & corrupt duplicate source packet (1A):
        // default 0 (trust transport) accepts in O(1) while preserving original source bytes.
        std::vector<uint8_t> bad_rep = rep;
        bad_rep[0] ^= 0x5Au;
        std::vector<uint8_t> bad_src0(src.begin(), src.begin() + static_cast<ptrdiff_t>(cfg.packet_bytes));
        bad_src0[0] ^= 0xA5u;
        std::vector<uint8_t> got_src0(cfg.packet_bytes, 0u);
        size_t got_len = 0u;

        CHECK(serval_stream_decoder_add_repair_packet(dec.get(), &rh, bad_rep.data(), bad_rep.size()) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_add_source_packet(dec.get(), 0u, bad_src0.data(), bad_src0.size()) ==
              SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_copy_source_packet(
                    dec.get(), 0u, got_src0.data(), got_src0.size(), &got_len) == SERVAL_STATUS_OK);
        CHECK(got_len == cfg.packet_bytes && std::memcmp(got_src0.data(), src.data(), cfg.packet_bytes) == 0);

        // Enable opt-in strict verification (arbitrary nonzero uint8_t -> canonical getter 1).
        CHECK(serval_stream_decoder_set_verify_wire_consistency(dec.get(), 42u) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_get_verify_wire_consistency(dec.get()) == 1);
        CHECK(serval_stream_decoder_add_repair_packet(dec.get(), &rh, bad_rep.data(), bad_rep.size()) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_decoder_add_source_packet(dec.get(), 0u, bad_src0.data(), bad_src0.size()) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        REQUIRE(serval_stream_decoder_copy_source_packet(
                    dec.get(), 0u, got_src0.data(), got_src0.size(), &got_len) == SERVAL_STATUS_OK);
        CHECK(got_len == cfg.packet_bytes && std::memcmp(got_src0.data(), src.data(), cfg.packet_bytes) == 0);

        // Persist strict verification across reset(NULL) and reset(&cfg2).
        REQUIRE(serval_stream_decoder_reset(dec.get(), nullptr, nullptr, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_get_verify_wire_consistency(dec.get()) == 1);
        for (uint64_t q = 0u; q < 16u; ++q) {
            REQUIRE(serval_stream_decoder_add_source_packet(
                        dec.get(), q, src.data() + q * cfg.packet_bytes, cfg.packet_bytes) ==
                    SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_decoder_add_repair_packet(dec.get(), &rh, bad_rep.data(), bad_rep.size()) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_decoder_add_source_packet(dec.get(), 0u, bad_src0.data(), bad_src0.size()) ==
              SERVAL_STATUS_INVALID_ARGUMENT);

        serval_stream_config_t cfg2 = cfg;
        cfg2.window_size = 32u;
        REQUIRE(serval_stream_decoder_reset(dec.get(), &cfg2, nullptr, nullptr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_get_verify_wire_consistency(dec.get()) == 1);
        for (uint64_t q = 0u; q < 16u; ++q) {
            REQUIRE(serval_stream_decoder_add_source_packet(
                        dec.get(), q, src.data() + q * cfg.packet_bytes, cfg.packet_bytes) ==
                    SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_decoder_add_repair_packet(dec.get(), &rh, bad_rep.data(), bad_rep.size()) ==
              SERVAL_STATUS_INVALID_ARGUMENT);

        // Toggle back off -> default O(1) mode restored.
        CHECK(serval_stream_decoder_set_verify_wire_consistency(dec.get(), 0u) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_get_verify_wire_consistency(dec.get()) == 0);
        CHECK(serval_stream_decoder_add_repair_packet(dec.get(), &rh, bad_rep.data(), bad_rep.size()) ==
              SERVAL_STATUS_OK);
        CHECK(serval_stream_decoder_add_source_packet(dec.get(), 0u, bad_src0.data(), bad_src0.size()) ==
              SERVAL_STATUS_OK);

        // Callback re-entrancy rejection: declare cb_ctx before ScopedStreamDecoder!
        struct ReentCtx {
            serval_stream_decoder_t* dec = nullptr;
            serval_status_t toggle_st = SERVAL_STATUS_OK;
            int got_inside = -1;
            uint32_t calls = 0u;
        } rctx{};
        auto on_rec = [](void* u, uint64_t, const uint8_t*, size_t) {
            auto* c = static_cast<ReentCtx*>(u);
            ++c->calls;
            c->toggle_st = serval_stream_decoder_set_verify_wire_consistency(c->dec, 1u);
            c->got_inside = serval_stream_decoder_get_verify_wire_consistency(c->dec);
        };
        ScopedStreamDecoder cb_dec;
        REQUIRE(serval_stream_decoder_create(&cfg, on_rec, &rctx, cb_dec.out()) == SERVAL_STATUS_OK);
        rctx.dec = cb_dec.get();
        REQUIRE(serval_stream_encoder_reset(enc.get(), nullptr) == SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_add_source_packet(enc.get(), 0u, src.data(), cfg.packet_bytes) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_stream_encoder_emit_repair(enc.get(), rep.data(), rep.size(), &rh) ==
                SERVAL_STATUS_OK);
        REQUIRE(serval_stream_decoder_add_repair_packet(cb_dec.get(), &rh, rep.data(), rep.size()) ==
                SERVAL_STATUS_OK);
        CHECK(rctx.calls == 1u);
        CHECK(rctx.toggle_st == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(rctx.got_inside == 0);
        CHECK(serval_stream_decoder_get_verify_wire_consistency(cb_dec.get()) == 0);
    }

    // 2. 7A-P2-05: C stream decoder repair ingestion omits reading repair_seq.
    {
        serval_stream_config_t cfg{};
        serval_stream_config_default(&cfg);
        cfg.window_size = 16u;
        cfg.packet_bytes = 18u;
        cfg.parity_field = SERVAL_STREAM_PARITY_GF16;
        cfg.key_seed = 19u;

        ScopedStreamEncoder enc;
        REQUIRE(serval_stream_encoder_create(&cfg, enc.out()) == SERVAL_STATUS_OK);
        const size_t rwire = serval_stream_encoder_repair_wire_bytes(enc.get());
        std::vector<uint8_t> src(4u * cfg.packet_bytes);
        fill_pattern(src.data(), src.size(), 4402u);
        for (uint64_t q = 0u; q < 4u; ++q) {
            REQUIRE(serval_stream_encoder_add_source_packet(
                        enc.get(), q, src.data() + q * cfg.packet_bytes, cfg.packet_bytes) ==
                    SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> reps(2u * rwire, 0u);
        serval_stream_repair_header_t raw_hdrs[2]{};
        REQUIRE(serval_stream_encoder_emit_repair_batch_contiguous(
                    enc.get(), 2u, reps.data(), reps.size(), rwire, raw_hdrs) == SERVAL_STATUS_OK);

        for (uint64_t bogus_rseq : {uint64_t{0u}, std::numeric_limits<uint64_t>::max(),
                                    uint64_t{0xDEADBEEFCAFEBABEull}}) {
            for (int form = 0; form < 3; ++form) {
                ScopedStreamDecoder dec;
                REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec.out()) ==
                        SERVAL_STATUS_OK);
                REQUIRE(serval_stream_decoder_add_source_packet(
                            dec.get(), 0u, src.data(), cfg.packet_bytes) == SERVAL_STATUS_OK);
                REQUIRE(serval_stream_decoder_add_source_packet(
                            dec.get(), 3u, src.data() + 3u * cfg.packet_bytes, cfg.packet_bytes) ==
                        SERVAL_STATUS_OK);

                serval_stream_repair_header_t h[2]{};
                for (int i = 0; i < 2; ++i) {
                    h[i].win_start = raw_hdrs[i].win_start;
                    h[i].win_end_exclusive = raw_hdrs[i].win_end_exclusive;
                    h[i].repair_seq = bogus_rseq ^ static_cast<uint64_t>(i);
                    h[i].repair_coord = raw_hdrs[i].repair_coord;
                    h[i].flags = raw_hdrs[i].flags;
                    h[i].reserved = raw_hdrs[i].reserved;
                }
                if (form == 0) {
                    REQUIRE(serval_stream_decoder_add_repair_packet(
                                dec.get(), &h[0], reps.data(), rwire) == SERVAL_STATUS_OK);
                    REQUIRE(serval_stream_decoder_add_repair_packet(
                                dec.get(), &h[1], reps.data() + rwire, rwire) == SERVAL_STATUS_OK);
                } else if (form == 1) {
                    const uint8_t* ptrs[2] = {reps.data(), reps.data() + rwire};
                    REQUIRE(serval_stream_decoder_add_repair_batch(
                                dec.get(), h, ptrs, nullptr, 2u) == SERVAL_STATUS_OK);
                } else {
                    REQUIRE(serval_stream_decoder_add_repair_batch_contiguous(
                                dec.get(), h, reps.data(), reps.size(), rwire, 2u) ==
                            SERVAL_STATUS_OK);
                }
                CHECK(serval_stream_decoder_recovered_count(dec.get()) == 2u);
                for (uint64_t lost : {uint64_t{1u}, uint64_t{2u}}) {
                    std::vector<uint8_t> got(cfg.packet_bytes, 0u);
                    size_t wn = 0u;
                    CHECK(serval_stream_decoder_copy_source_packet(
                              dec.get(), lost, got.data(), got.size(), &wn) == SERVAL_STATUS_OK);
                    CHECK(wn == cfg.packet_bytes);
                    CHECK(std::memcmp(got.data(), src.data() + lost * cfg.packet_bytes,
                                      cfg.packet_bytes) == 0);
                }
            }
        }

        // Also leave `repair_seq` genuinely uninitialized (never assigned) across all 3 forms
        // so MSan / static analysis / runtime confirm decoder ingestion never reads `repair_seq`.
        for (int form = 0; form < 3; ++form) {
            ScopedStreamDecoder dec;
            REQUIRE(serval_stream_decoder_create(&cfg, nullptr, nullptr, dec.out()) ==
                    SERVAL_STATUS_OK);
            REQUIRE(serval_stream_decoder_add_source_packet(
                        dec.get(), 0u, src.data(), cfg.packet_bytes) == SERVAL_STATUS_OK);
            REQUIRE(serval_stream_decoder_add_source_packet(
                        dec.get(), 3u, src.data() + 3u * cfg.packet_bytes, cfg.packet_bytes) ==
                    SERVAL_STATUS_OK);

            serval_stream_repair_header_t uninit_h[2];
            for (int i = 0; i < 2; ++i) {
                uninit_h[i].win_start = raw_hdrs[i].win_start;
                uninit_h[i].win_end_exclusive = raw_hdrs[i].win_end_exclusive;
                uninit_h[i].repair_coord = raw_hdrs[i].repair_coord;
                uninit_h[i].flags = raw_hdrs[i].flags;
                uninit_h[i].reserved = raw_hdrs[i].reserved;
            }
            if (form == 0) {
                REQUIRE(serval_stream_decoder_add_repair_packet(
                            dec.get(), &uninit_h[0], reps.data(), rwire) == SERVAL_STATUS_OK);
                REQUIRE(serval_stream_decoder_add_repair_packet(
                            dec.get(), &uninit_h[1], reps.data() + rwire, rwire) ==
                        SERVAL_STATUS_OK);
            } else if (form == 1) {
                const uint8_t* ptrs[2] = {reps.data(), reps.data() + rwire};
                REQUIRE(serval_stream_decoder_add_repair_batch(
                            dec.get(), uninit_h, ptrs, nullptr, 2u) == SERVAL_STATUS_OK);
            } else {
                REQUIRE(serval_stream_decoder_add_repair_batch_contiguous(
                            dec.get(), uninit_h, reps.data(), reps.size(), rwire, 2u) ==
                        SERVAL_STATUS_OK);
            }
            CHECK(serval_stream_decoder_recovered_count(dec.get()) == 2u);
            for (uint64_t lost : {uint64_t{1u}, uint64_t{2u}}) {
                std::vector<uint8_t> got(cfg.packet_bytes, 0u);
                size_t wn = 0u;
                CHECK(serval_stream_decoder_copy_source_packet(
                          dec.get(), lost, got.data(), got.size(), &wn) == SERVAL_STATUS_OK);
                CHECK(wn == cfg.packet_bytes);
                CHECK(std::memcmp(got.data(), src.data() + lost * cfg.packet_bytes,
                                  cfg.packet_bytes) == 0);
            }
        }
    }

    // 3. P2 wrap guards on stream_decoder_add_{source,repair}_packet & stream_decoder_stats
            {
                serval_stream_config_t wcfg{};
                serval_stream_config_default(&wcfg);
                wcfg.window_size = 16u;
                wcfg.packet_bytes = 24u;
                wcfg.parity_field = SERVAL_STREAM_PARITY_GF16;
                ScopedStreamDecoder wdec;
                REQUIRE(serval_stream_decoder_create(&wcfg, nullptr, nullptr, wdec.out()) ==
                        SERVAL_STATUS_OK);
                const size_t wwire = serval_stream_decoder_repair_wire_bytes(wdec.get());
                const auto* wrap_u8 =
                    reinterpret_cast<const uint8_t*>(std::numeric_limits<uintptr_t>::max() - 4u);
                const auto* wrap_hdr = reinterpret_cast<const serval_stream_repair_header_t*>(
                    std::numeric_limits<uintptr_t>::max() - 4u);
                auto* wrap_stats = reinterpret_cast<serval_stream_decoder_stats_t*>(
                    std::numeric_limits<uintptr_t>::max() - 4u);
                serval_stream_repair_header_t ok_hdr{};
                std::vector<uint8_t> ok_rep(wwire, 0u);
                CHECK(serval_stream_decoder_add_source_packet(wdec.get(), 0u, wrap_u8, 24u) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_stream_decoder_add_repair_packet(wdec.get(), wrap_hdr, ok_rep.data(),
                                                              wwire) == SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_stream_decoder_add_repair_packet(wdec.get(), &ok_hdr, wrap_u8, wwire) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(serval_stream_decoder_stats(wdec.get(), wrap_stats) ==
                      SERVAL_STATUS_INVALID_SIZE);
            }

#if defined(SERVAL_C_ENABLE_TEST_HOOKS) && defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && \
    CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    // 7. 7A-P1-01 + a63-3 A3 + a63-6 P1-2: Zero hot-path heap allocations across all 4 C handles
    //    verified with AlignedAllocTestHooks armed to count AND hard-fail every allocation!
    {
        static std::atomic<uint64_t> s_alloc_attempts{0u};
        struct ScopedDenyAllocs {
            ScopedDenyAllocs() noexcept {
                s_alloc_attempts.store(0u, std::memory_order_relaxed);
                serval::detail::AlignedAllocTestHooks h{};
                h.fail = [](size_t, size_t) noexcept -> bool {
                    s_alloc_attempts.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                };
                serval::detail::set_aligned_alloc_test_hooks(h);
            }
            ~ScopedDenyAllocs() noexcept {
                serval::detail::set_aligned_alloc_test_hooks({});
            }
            uint64_t attempts() const noexcept {
                return s_alloc_attempts.load(std::memory_order_relaxed);
            }
        };

        // (c) Mode 2 stream encoder & decoder batch wrappers for counts {1, 4, 16, 64, 256, 16, 256}
        {
            serval_stream_config_t scfg{};
            serval_stream_config_default(&scfg);
            scfg.window_size = 16u;
            scfg.packet_bytes = 24u;
            scfg.parity_field = SERVAL_STREAM_PARITY_GF16;

            ScopedStreamEncoder senc;
            ScopedStreamDecoder sdec;
            REQUIRE(serval_stream_encoder_create(&scfg, senc.out()) == SERVAL_STATUS_OK);
            REQUIRE(serval_stream_decoder_create(&scfg, nullptr, nullptr, sdec.out()) ==
                    SERVAL_STATUS_OK);
            const size_t rwire = serval_stream_encoder_repair_wire_bytes(senc.get());
            std::vector<uint8_t> src(16u * scfg.packet_bytes);
            fill_pattern(src.data(), src.size(), 4408u);
            for (uint64_t q = 0u; q < 16u; ++q) {
                REQUIRE(serval_stream_encoder_add_source_packet(
                            senc.get(), q, src.data() + q * scfg.packet_bytes, scfg.packet_bytes) ==
                        SERVAL_STATUS_OK);
                REQUIRE(serval_stream_decoder_add_source_packet(
                            sdec.get(), q, src.data() + q * scfg.packet_bytes, scfg.packet_bytes) ==
                        SERVAL_STATUS_OK);
            }

            // P1-A boundary proof: chunk stepper never wraps 32-bit base_i when count >= 0xFFFFFF01u.
            {
                constexpr auto check_high_u32_batch = [](uint32_t high_cnt, uint32_t cap,
                                                         uint32_t expect_last_base,
                                                         uint32_t expect_last_take) constexpr -> bool {
                    uint64_t cur = 0xFFFFFE00ULL; // jump directly to final two chunks
                    uint32_t b0 = 0u, t0 = 0u, b1 = 0u, t1 = 0u, b2 = 0u, t2 = 0u;
                    if (!serval::detail::next_repair_batch_chunk(cur, high_cnt, cap, b0, t0)) return false;
                    if (b0 != 0xFFFFFE00u || t0 != 256u) return false;
                    if (!serval::detail::next_repair_batch_chunk(cur, high_cnt, cap, b1, t1)) return false;
                    if (b1 != expect_last_base || t1 != expect_last_take) return false;
                    if (serval::detail::next_repair_batch_chunk(cur, high_cnt, cap, b2, t2)) return false;
                    return cur == static_cast<uint64_t>(high_cnt) && b2 == 0u && t2 == 0u;
                };
                static_assert(check_high_u32_batch(0xFFFFFF01u, 256u, 0xFFFFFF00u, 1u));
                static_assert(check_high_u32_batch(0xFFFFFFFFu, 256u, 0xFFFFFF00u, 255u));
                CHECK(check_high_u32_batch(0xFFFFFF01u, 256u, 0xFFFFFF00u, 1u));
                CHECK(check_high_u32_batch(0xFFFFFFFFu, 256u, 256u * 0xFFFFFFu, 255u));

                uint64_t full_cur = 0u;
                uint64_t total_emitted = 0u;
                uint32_t steps = 0u, bi = 0u, tk = 0u;
                while (serval::detail::next_repair_batch_chunk(full_cur, 513u, 256u, bi, tk)) {
                    total_emitted += tk;
                    ++steps;
                }
                CHECK(steps == 3u && total_emitted == 513u && full_cur == 513u);
            }

            constexpr uint32_t kMaxBatchTest = 513u;
            std::vector<uint8_t> rbuf(kMaxBatchTest * rwire, 0u);
            std::vector<uint8_t*> rptrs(kMaxBatchTest);
            std::vector<const uint8_t*> crptrs(kMaxBatchTest);
            std::vector<serval_stream_repair_header_t> rhdrs(kMaxBatchTest);
            for (uint32_t i = 0u; i < kMaxBatchTest; ++i) {
                rptrs[i] = rbuf.data() + static_cast<size_t>(i) * rwire;
                crptrs[i] = rptrs[i];
            }
            {
                ScopedDenyAllocs deny;
                for (uint32_t cnt : {1u, 4u, 16u, 64u, 256u, 257u, 258u, 512u, 513u, 16u, 257u}) {
                    const uint64_t seq_before = serval_stream_encoder_next_repair_seq(senc.get());
                    CHECK(serval_stream_encoder_emit_repair_batch(
                              senc.get(), cnt, rptrs.data(), nullptr, rhdrs.data()) ==
                          SERVAL_STATUS_OK);
                    CHECK(serval_stream_encoder_next_repair_seq(senc.get()) == seq_before + cnt);
                    CHECK(rhdrs[cnt - 1u].repair_seq == seq_before + cnt - 1u);
                    CHECK(serval_stream_decoder_add_repair_batch(
                              sdec.get(), rhdrs.data(), crptrs.data(), nullptr, cnt) ==
                          SERVAL_STATUS_OK);

                    const uint64_t cseq_before = serval_stream_encoder_next_repair_seq(senc.get());
                    CHECK(serval_stream_encoder_emit_repair_batch_contiguous(
                              senc.get(), cnt, rbuf.data(), cnt * rwire, rwire, rhdrs.data()) ==
                          SERVAL_STATUS_OK);
                    CHECK(serval_stream_encoder_next_repair_seq(senc.get()) == cseq_before + cnt);
                    CHECK(rhdrs[cnt - 1u].repair_seq == cseq_before + cnt - 1u);
                    CHECK(serval_stream_decoder_add_repair_batch_contiguous(
                              sdec.get(), rhdrs.data(), rbuf.data(), cnt * rwire, rwire, cnt) ==
                          SERVAL_STATUS_OK);
                }
                // Upfront validation across chunk boundary (corrupt header at index 257 of 258):
                // MUST reject with INVALID_ARGUMENT before ingesting chunk 0 and with 0 allocs!
                serval_stream_repair_header_t saved_h = rhdrs[257u];
                rhdrs[257u].reserved = 1u;
                CHECK(serval_stream_decoder_add_repair_batch(
                          sdec.get(), rhdrs.data(), crptrs.data(), nullptr, 258u) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                CHECK(serval_stream_decoder_add_repair_batch_contiguous(
                          sdec.get(), rhdrs.data(), rbuf.data(), 258u * rwire, rwire, 258u) ==
                      SERVAL_STATUS_INVALID_ARGUMENT);
                rhdrs[257u] = saved_h;
                CHECK(deny.attempts() == 0u);
            }
            CHECK(serval_c_test_stream_encoder_ptrs_cleared(senc.get()) == 1);
            CHECK(serval_c_test_stream_decoder_ptrs_cleared(sdec.get()) == 1);
        }
    }
#endif
}

}  // namespace

int main() {
    test_introspection_and_enums();
    test_pure_helpers_and_headers();
    test_null_invalid_and_transactional_reset();
    test_stream_poll_eviction_and_callbacks();
#if defined(SERVAL_HAS_GUARD_PAGES)
    test_guard_page_boundaries();
#endif
    test_asymmetric_threads_and_send();
    test_cross_isa_parity();
#if defined(SERVAL_C_ENABLE_TEST_HOOKS)
    test_whitebox_pool_injection_and_dispatch();
#endif
    test_wave2_stream_compact_relative_and_multiplex_framing();
    test_wave_b3d_shared_pool_streaming();
    test_wave_c25_short_and_relative_framing();
    test_wave_c4_abi_and_perf_fixes();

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
