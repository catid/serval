// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified 22-Symbol SERVAL_1.0 C99 API Contract & Zero-Hot-Path-Allocation Verification:
//   - Strengthened ScopedDenyAllocs intercepting malloc, calloc, realloc, posix_memalign,
//     aligned_alloc, memalign, and global ::operator new / ::operator new[]
//   - Verifies 0 heap allocations across add_source, emit_repair, emit_repair_batch,
//     add_repair, add_repair_batch, pop_recovered, flush, reset, and stats in General,
//     Tiny, Wide-Blackout General, and Priority UEP (including in-place GF8->GF32 promotion!)
//   - Verifies batch counts {0, 1, 4, 64, 65, 256, 257, 512, 513} and partial SERVAL_DRAIN resume.

#include "serval/serval.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#if defined(__linux__) && !defined(__SANITIZE_ADDRESS__)
# if defined(__has_feature)
#  if !__has_feature(address_sanitizer)
#   define SERVAL_INTERCEPT_LIBC_MALLOC 1
#  endif
# else
#  define SERVAL_INTERCEPT_LIBC_MALLOC 1
# endif
#endif

#if defined(SERVAL_INTERCEPT_LIBC_MALLOC)
# include <dlfcn.h>
#endif

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {

std::atomic<int> g_deny_alloc_depth{0};
std::atomic<uint64_t> g_alloc_violations{0};

inline void note_alloc_if_denied() noexcept {
    if (g_deny_alloc_depth.load(std::memory_order_relaxed) > 0) {
        g_alloc_violations.fetch_add(1u, std::memory_order_relaxed);
    }
}

class ScopedDenyAllocs {
public:
    ScopedDenyAllocs() noexcept {
        before_ = g_alloc_violations.load(std::memory_order_relaxed);
        g_deny_alloc_depth.fetch_add(1, std::memory_order_acq_rel);
    }
    ~ScopedDenyAllocs() noexcept {
        g_deny_alloc_depth.fetch_sub(1, std::memory_order_acq_rel);
        const uint64_t after = g_alloc_violations.load(std::memory_order_relaxed);
        if (after != before_) {
            std::fprintf(stderr, "[FATAL] Hot-path heap allocation detected (%llu allocations)!\n",
                         static_cast<unsigned long long>(after - before_));
            std::abort();
        }
    }
    ScopedDenyAllocs(const ScopedDenyAllocs&) = delete;
    ScopedDenyAllocs& operator=(const ScopedDenyAllocs&) = delete;

private:
    uint64_t before_ = 0u;
};

void* alloc_aligned64_raw(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 64u, (bytes == 0u) ? 64u : bytes) != 0) {
        return nullptr;
    }
    return p;
}

}  // namespace

#if defined(SERVAL_INTERCEPT_LIBC_MALLOC)
extern "C" {

void* __libc_malloc(size_t size);
void* __libc_calloc(size_t nmemb, size_t size);
void* __libc_realloc(void* ptr, size_t size);
void* __libc_memalign(size_t alignment, size_t size);
void __libc_free(void* ptr);

void* malloc(size_t size) {
    note_alloc_if_denied();
    return __libc_malloc(size);
}

void* calloc(size_t nmemb, size_t size) {
    note_alloc_if_denied();
    return __libc_calloc(nmemb, size);
}

void* realloc(void* ptr, size_t size) {
    note_alloc_if_denied();
    return __libc_realloc(ptr, size);
}

void* memalign(size_t alignment, size_t size) {
    note_alloc_if_denied();
    return __libc_memalign(alignment, size);
}

void* aligned_alloc(size_t alignment, size_t size) {
    note_alloc_if_denied();
    return __libc_memalign(alignment, size);
}

int posix_memalign(void** memptr, size_t alignment, size_t size) {
    note_alloc_if_denied();
    if (alignment < sizeof(void*) || (alignment & (alignment - 1u)) != 0u) {
        return 22;  // EINVAL
    }
    void* p = __libc_memalign(alignment, (size == 0u) ? alignment : size);
    if (p == nullptr) {
        return 12;  // ENOMEM
    }
    *memptr = p;
    return 0;
}

void free(void* ptr) {
    __libc_free(ptr);
}

}  // extern "C"
#endif

void* operator new(std::size_t sz) {
    note_alloc_if_denied();
    void* p = std::malloc(sz == 0u ? 1u : sz);
    if (!p) std::abort();
    return p;
}
void* operator new[](std::size_t sz) {
    note_alloc_if_denied();
    void* p = std::malloc(sz == 0u ? 1u : sz);
    if (!p) std::abort();
    return p;
}
void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
    note_alloc_if_denied();
    return std::malloc(sz == 0u ? 1u : sz);
}
void* operator new[](std::size_t sz, const std::nothrow_t&) noexcept {
    note_alloc_if_denied();
    return std::malloc(sz == 0u ? 1u : sz);
}
void* operator new(std::size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    note_alloc_if_denied();
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<size_t>(al), sz == 0u ? static_cast<size_t>(al) : sz) != 0) {
        return nullptr;
    }
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {

void test_zero_hot_path_allocs_all_modes() {
    // Self-check that our interceptor catches allocations when outside ScopedDenyAllocs
    {
        const uint64_t b = g_alloc_violations.load();
        g_deny_alloc_depth.fetch_add(1);
        void* probe = ::operator new(32u, std::nothrow);
        g_deny_alloc_depth.fetch_sub(1);
        const uint64_t a = g_alloc_violations.load();
        ::operator delete(probe);
        CHECK(a > b);
    }

    // 1. General (varlen + fixed + wide blackout + overflow)
    for (int mode = 0; mode < 4; ++mode) {
        serval_options_t opts;
        serval_options_default(&opts);
        if (mode == 0) {
            opts.window_packets = 128u;
            opts.max_packet_bytes = 1408u;
            opts.fixed_size = 1u;
        } else if (mode == 1) {
            opts.window_packets = 256u;
            opts.max_packet_bytes = 500u;
            opts.max_active_erasures = 260u;  // workspace-backed wide bitmasks
            opts.fixed_size = 0u;
        } else if (mode == 2) {
            // Tiny
            opts.window_packets = 64u;
            opts.max_packet_bytes = 64u;
        } else {
            // Priority UEP (including in-place GF8 -> GF32 promotion!)
            opts.window_packets = 64u;
            opts.max_packet_bytes = 512u;
            opts.enable_priority = 1u;
        }

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK);

        void* ebuf = alloc_aligned64_raw(ews);
        void* dbuf = alloc_aligned64_raw(dws);
        uint8_t* wire_batch = static_cast<uint8_t*>(alloc_aligned64_raw(8u * max_rep));
        uint8_t* src_buf = static_cast<uint8_t*>(alloc_aligned64_raw(opts.max_packet_bytes));
        uint8_t* pop_buf = static_cast<uint8_t*>(alloc_aligned64_raw(opts.max_packet_bytes));
        CHECK(ebuf && dbuf && wire_batch && src_buf && pop_buf);
        for (size_t i = 0u; i < opts.max_packet_bytes; ++i) {
            src_buf[i] = static_cast<uint8_t>((i * 29u + mode * 7u) & 0xFFu);
        }

        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        {
            ScopedDenyAllocs no_allocs;

            CHECK(serval_encoder_reset(enc, 11u) == SERVAL_OK);
            CHECK(serval_decoder_reset(dec, 11u) == SERVAL_OK);

            for (uint32_t s = 0u; s < 16u; ++s) {
                const serval_priority_t pr = (opts.enable_priority == 0u) ? SERVAL_HIGH : ((s % 3u == 0u) ? SERVAL_HIGH : ((s % 3u == 1u) ? SERVAL_MED : SERVAL_LOW));
                const size_t plen = opts.fixed_size ? opts.max_packet_bytes : (opts.max_packet_bytes - (s % 13u));
                src_buf[0] = static_cast<uint8_t>(s);
                CHECK(serval_encoder_add_source(enc, s, pr, src_buf, plen) == SERVAL_OK);
                if (s != 2u && s != 5u && s != 9u && s != 12u && s != 14u) {
                    CHECK(serval_decoder_add_source(dec, s, pr, src_buf, plen) == SERVAL_OK);
                }
            }

            // Single emit_repair + add_repair (in GF8 on Priority mode)
            serval_frame_t single_frame{};
            const serval_request_t norm_req{SERVAL_NORMAL, 0u, 0u};
            CHECK(serval_encoder_emit_repair(enc, norm_req, wire_batch, max_rep, &single_frame) == SERVAL_OK);
            const serval_status_t ar1 = serval_decoder_add_repair(dec, single_frame.end, wire_batch, single_frame.bytes);
            CHECK(ar1 == SERVAL_OK || ar1 == SERVAL_DEFERRED);

            // Batch emit_repair_batch + add_repair_batch with SERVAL_TAIL (triggers GF8->GF32 promotion in mode==3!)
            serval_frame_t frames[5]{};
            size_t done_enc = 0u;
            const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};
            CHECK(serval_encoder_emit_repair_batch(enc, tail_req, wire_batch, 8u * max_rep, max_rep, frames, 5u, &done_enc) == SERVAL_OK);
            CHECK(done_enc == 5u);

            uint32_t popped = 0u;
            size_t off_dec = 0u;
            while (off_dec < 5u) {
                size_t step_dec = 0u;
                const serval_status_t arb = serval_decoder_add_repair_batch(
                    dec,
                    wire_batch + off_dec * max_rep,
                    (8u - off_dec) * max_rep,
                    max_rep,
                    frames + off_dec,
                    5u - off_dec,
                    &step_dec);
                off_dec += step_dec;
                if (arb == SERVAL_DRAIN) {
                    uint32_t dr = 0u;
                    for (;;) {
                        serval_packet_t pkt{};
                        const serval_status_t pst = serval_decoder_pop_recovered(dec, pop_buf, opts.max_packet_bytes, &pkt);
                        if (pst == SERVAL_EMPTY) break;
                        CHECK(pst == SERVAL_OK);
                        ++dr;
                        ++popped;
                    }
                    CHECK(dr > 0u);
                } else {
                    CHECK(arb == SERVAL_OK);
                }
            }
            for (;;) {
                serval_packet_t pkt{};
                const serval_status_t pst = serval_decoder_pop_recovered(dec, pop_buf, opts.max_packet_bytes, &pkt);
                if (pst == SERVAL_EMPTY) break;
                CHECK(pst == SERVAL_OK);
                ++popped;
            }
            CHECK(popped == 5u);

            const serval_status_t fst = serval_decoder_flush(dec);
            CHECK(fst == SERVAL_EMPTY || fst == SERVAL_OK);

            serval_stats_t st{};
            CHECK(serval_decoder_stats(dec, &st) == SERVAL_OK);
            CHECK(st.recovered == 5u);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
        std::free(wire_batch);
        std::free(src_buf);
        std::free(pop_buf);
    }
    std::printf("[PASS] Zero hot-path heap allocations across General, Wide-M2, Tiny, and Priority (incl. GF8->GF32 promotion)\n");
}

void test_batch_counts_and_partial_drain_resume() {
    serval_options_t opts;
    serval_options_default(&opts);
    opts.window_packets = 1024u;
    opts.max_packet_bytes = 68u;  // > 64 -> General engine
    opts.fixed_size = 1u;
    opts.max_active_erasures = 600u;

    size_t ews = 0u, dws = 0u, max_rep = 0u;
    CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
    CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
    CHECK(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 76u);

    void* ebuf = alloc_aligned64_raw(ews);
    void* dbuf = alloc_aligned64_raw(dws);
    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
    CHECK(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

    // Exercise batch counts {0, 1, 4, 64, 65, 256, 257, 512, 513}
    const size_t counts[] = {0u, 1u, 4u, 64u, 65u, 256u, 257u, 512u, 513u};
    std::vector<uint8_t> batch_buf(520u * max_rep);
    std::vector<serval_frame_t> frames(520u);

    for (size_t cnt : counts) {
        CHECK(serval_encoder_reset(enc, 100u + cnt) == SERVAL_OK);
        CHECK(serval_decoder_reset(dec, 100u + cnt) == SERVAL_OK);

        const uint32_t n_srcs = static_cast<uint32_t>(std::max<size_t>(cnt, 8u));
        for (uint32_t s = 0u; s < n_srcs; ++s) {
            uint8_t pkt[68]{};
            std::memcpy(pkt, &s, sizeof(s));
            pkt[67] = static_cast<uint8_t>(s ^ 0xA5u);
            CHECK(serval_encoder_add_source(enc, s, SERVAL_HIGH, pkt, sizeof(pkt)) == SERVAL_OK);
            if (s >= cnt) {
                CHECK(serval_decoder_add_source(dec, s, SERVAL_HIGH, pkt, sizeof(pkt)) == SERVAL_OK);
            }
        }

        size_t enc_done = 999u;
        const serval_request_t req{SERVAL_TAIL, 0u, 0u};
        CHECK(serval_encoder_emit_repair_batch(
                  enc, req, batch_buf.data(), batch_buf.size(), max_rep, frames.data(), cnt, &enc_done) == SERVAL_OK);
        CHECK(enc_done == cnt);

        // Ingest batch, handling SERVAL_DRAIN cleanly by draining recovered queue and resuming!
        size_t offset = 0u;
        uint32_t total_popped = 0u;
        while (offset < cnt) {
            size_t step_done = 0u;
            const serval_status_t st = serval_decoder_add_repair_batch(
                dec,
                batch_buf.data() + offset * max_rep,
                batch_buf.size() - offset * max_rep,
                max_rep,
                frames.data() + offset,
                cnt - offset,
                &step_done);
            offset += step_done;
            if (st == SERVAL_DRAIN) {
                uint32_t drained = 0u;
                for (;;) {
                    uint8_t out[68]{};
                    serval_packet_t rpkt{};
                    const serval_status_t pst = serval_decoder_pop_recovered(dec, out, sizeof(out), &rpkt);
                    if (pst == SERVAL_EMPTY) break;
                    CHECK(pst == SERVAL_OK && rpkt.bytes == 68u);
                    uint32_t got_s = 0u;
                    std::memcpy(&got_s, out, sizeof(got_s));
                    CHECK(got_s == rpkt.seq && out[67] == static_cast<uint8_t>(got_s ^ 0xA5u));
                    ++drained;
                    ++total_popped;
                }
                CHECK(drained > 0u);
            } else {
                CHECK(st == SERVAL_OK);
            }
        }
        if (cnt == 0u) {
            size_t zdone = 77u;
            CHECK(serval_decoder_add_repair_batch(dec, batch_buf.data(), batch_buf.size(), max_rep, frames.data(), 0u, &zdone) == SERVAL_OK);
            CHECK(zdone == 0u);
        }
        for (;;) {
            uint8_t out[68]{};
            serval_packet_t rpkt{};
            const serval_status_t pst = serval_decoder_pop_recovered(dec, out, sizeof(out), &rpkt);
            if (pst == SERVAL_EMPTY) break;
            CHECK(pst == SERVAL_OK && rpkt.bytes == 68u);
            uint32_t got_s = 0u;
            std::memcpy(&got_s, out, sizeof(got_s));
            CHECK(got_s == rpkt.seq && out[67] == static_cast<uint8_t>(got_s ^ 0xA5u));
            ++total_popped;
        }
        CHECK(total_popped == cnt);
    }

    serval_encoder_destroy(enc);
    serval_decoder_destroy(dec);
    std::free(ebuf);
    std::free(dbuf);
    std::printf("[PASS] Batch counts {0, 1, 4, 64, 65, 256, 257, 512, 513} & partial SERVAL_DRAIN resume\n");
}

}  // namespace

int main() {
    test_zero_hot_path_allocs_all_modes();
    test_batch_counts_and_partial_drain_resume();
    std::printf("ALL C API TESTS PASSED!\n");
    return 0;
}
