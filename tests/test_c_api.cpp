// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified 21-Symbol SERVAL_1.0 C99 API Contract & Zero-Hot-Path-Allocation Verification:
//   - Strengthened ScopedDenyAllocs intercepting malloc, calloc, realloc, posix_memalign,
//     aligned_alloc, memalign, and global ::operator new / ::operator new[]
//   - Verifies 0 heap allocations across add_source, emit_repair, emit_repair_batch,
//     add_repair, add_repair_batch, peek_recovered, pop_recovered, flush, reset, and stats in
//     General, Tiny, Wide-Blackout General, and Priority UEP (including W=192 GF8->GF32 S-1 promotion!)
//   - Verifies batch counts {0, 1, 4, 8, 64, 65, 256, 257, 512, 513} and partial SERVAL_DRAIN resume.

#include "serval/serval.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

// These interposers call private glibc entry points. Bionic has no __libc_*
// equivalents and does not provide aligned_alloc before Android API 28.
// Keep the C++ allocation checks active on every platform.
#if defined(__SANITIZE_THREAD__)
# define SERVAL_TSAN_ACTIVE 1
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
#  define SERVAL_TSAN_ACTIVE 1
# endif
#endif

#if defined(__GLIBC__) && !defined(__ANDROID__) && !defined(__SANITIZE_ADDRESS__) && !defined(SERVAL_TSAN_ACTIVE)
# if defined(__has_feature)
#  if !__has_feature(address_sanitizer) && !__has_feature(memory_sanitizer)
#   define SERVAL_INTERCEPT_LIBC_MALLOC 1
#  endif
# else
#  define SERVAL_INTERCEPT_LIBC_MALLOC 1
# endif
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

[[maybe_unused]] inline void note_alloc_if_denied() noexcept {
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

#if !defined(SERVAL_TSAN_ACTIVE)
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
void* operator new(std::size_t sz, std::align_val_t al) {
    note_alloc_if_denied();
    const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(al), sizeof(void*));
    void* p = nullptr;
    if (posix_memalign(&p, align, sz == 0u ? align : sz) != 0 || !p) {
        std::abort();
    }
    return p;
}
void* operator new[](std::size_t sz, std::align_val_t al) {
    return ::operator new(sz, al);
}
void* operator new(std::size_t sz, std::align_val_t al, const std::nothrow_t&) noexcept {
    note_alloc_if_denied();
    const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(al), sizeof(void*));
    void* p = nullptr;
    if (posix_memalign(&p, align, sz == 0u ? align : sz) != 0) {
        return nullptr;
    }
    return p;
}
void* operator new[](std::size_t sz, std::align_val_t al, const std::nothrow_t& nt) noexcept {
    return ::operator new(sz, al, nt);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
#endif  // !defined(SERVAL_TSAN_ACTIVE)

namespace {

void test_zero_hot_path_allocs_all_modes() {
#if !defined(SERVAL_TSAN_ACTIVE)
    {
        const uint64_t b = g_alloc_violations.load();
        g_deny_alloc_depth.fetch_add(1);
        void* probe = ::operator new(32u, std::nothrow);
        g_deny_alloc_depth.fetch_sub(1);
        const uint64_t a = g_alloc_violations.load();
        ::operator delete(probe);
        CHECK(a > b);
    }
#endif

    for (int mode = 0; mode < 5; ++mode) {
        serval_stream_params_t params;
        serval_decoder_limits_t lim;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        serval_decoder_limits_default(&lim);

        bool is_pri = false;
        if (mode == 0) {
            params.window_packets = 128u;
            params.max_packet_bytes = 1408u;
            params.framing = SERVAL_FIXED_SIZE;
        } else if (mode == 1) {
            params.window_packets = 256u;
            params.max_packet_bytes = 500u;
            params.framing = SERVAL_VARLEN;
            lim.max_active_erasures = 260u;
        } else if (mode == 2) {
            params.window_packets = 64u;
            params.max_packet_bytes = 64u;
        } else if (mode == 3) {
            params.window_packets = 64u;
            params.max_packet_bytes = 512u;
            params.mode = SERVAL_MODE_PRIORITY;
            is_pri = true;
        } else {
            // S-1: Priority UEP W=192 (ring_cap == 512) GF(2^8) -> GF(2^32) promotion with 0 hot-path allocs!
            params.window_packets = 192u;
            params.max_packet_bytes = 256u;
            params.mode = SERVAL_MODE_PRIORITY_8;
            is_pri = true;
        }

        CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
        const size_t ews = plan.encoder_workspace_bytes;
        const size_t dws = plan.decoder_workspace_bytes;
        const size_t max_rep = plan.max_repair_bytes;

        void* ebuf = alloc_aligned64_raw(ews);
        void* dbuf = alloc_aligned64_raw(dws);
        uint8_t* wire_batch = static_cast<uint8_t*>(alloc_aligned64_raw(8u * max_rep));
        uint8_t* src_buf = static_cast<uint8_t*>(alloc_aligned64_raw(params.max_packet_bytes));
        uint8_t* pop_buf = static_cast<uint8_t*>(alloc_aligned64_raw(params.max_packet_bytes));
        CHECK(ebuf && dbuf && wire_batch && src_buf && pop_buf);
        for (size_t i = 0u; i < params.max_packet_bytes; ++i) {
            src_buf[i] = static_cast<uint8_t>((i * 29u + mode * 7u) & 0xFFu);
        }

        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, &lim, dbuf, dws, &dec) == SERVAL_OK);

        {
            ScopedDenyAllocs no_allocs;

            CHECK(serval_encoder_reset(enc, 11u) == SERVAL_OK);
            CHECK(serval_decoder_reset(dec, 11u) == SERVAL_OK);

            for (uint32_t s = 0u; s < 16u; ++s) {
                const serval_priority_t pr = !is_pri ? SERVAL_HIGH : ((s % 3u == 0u) ? SERVAL_HIGH : ((s % 3u == 1u) ? SERVAL_MED : SERVAL_LOW));
                const size_t plen = (params.framing == SERVAL_FIXED_SIZE)
                                        ? params.max_packet_bytes
                                        : (params.max_packet_bytes - (s % 13u));
                src_buf[0] = static_cast<uint8_t>(s);
                uint64_t out_s = 0u;
                CHECK(serval_encoder_add_source(enc, src_buf, plen, pr, &out_s) == SERVAL_OK && out_s == s);
                if (s != 2u && s != 5u && s != 9u && s != 12u && s != 14u) {
                    CHECK(serval_decoder_add_source(dec, s, src_buf, plen, pr) == SERVAL_OK);
                }
            }

            serval_frame_t single_frame{};
            const serval_request_t norm_req{SERVAL_NORMAL, 0u, 0u};
            CHECK(serval_encoder_emit_repair(enc, &norm_req, wire_batch, max_rep, &single_frame) == SERVAL_OK);
            const serval_status_t ar1 = serval_decoder_add_repair(dec, wire_batch, single_frame.bytes);
            CHECK(ar1 == SERVAL_OK || ar1 == SERVAL_DEFERRED);

            serval_mut_span_t dst_spans[5]{};
            for (size_t k = 0u; k < 5u; ++k) {
                dst_spans[k].data = wire_batch + k * max_rep;
                dst_spans[k].bytes = max_rep;
            }
            serval_frame_t frames[5]{};
            size_t done_enc = 0u;
            const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};
            CHECK(serval_encoder_emit_repair_batch(enc, &tail_req, dst_spans, 5u, frames, &done_enc) == SERVAL_OK);
            CHECK(done_enc == 5u);

            serval_span_t rx_spans[5]{};
            for (size_t k = 0u; k < 5u; ++k) {
                rx_spans[k].data = dst_spans[k].data;
                rx_spans[k].bytes = frames[k].bytes;
            }

            uint32_t popped = 0u;
            size_t off_dec = 0u;
            while (off_dec < 5u) {
                size_t step_dec = 0u;
                const serval_status_t arb = serval_decoder_add_repair_batch(
                    dec, rx_spans + off_dec, 5u - off_dec, nullptr, &step_dec);
                off_dec += step_dec;
                if (arb == SERVAL_DRAIN) {
                    uint32_t dr = 0u;
                    for (;;) {
                        serval_packet_t pkt{};
                        const serval_status_t pst = serval_decoder_pop_recovered(dec, pop_buf, params.max_packet_bytes, &pkt);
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
                serval_packet_t ppeek{};
                if (serval_decoder_peek_recovered(dec, &ppeek) == SERVAL_EMPTY) break;
                serval_packet_t pkt{};
                const serval_status_t pst = serval_decoder_pop_recovered(dec, pop_buf, params.max_packet_bytes, &pkt);
                CHECK(pst == SERVAL_OK && pkt.seq == ppeek.seq && pkt.bytes == ppeek.bytes);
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
    std::printf("[PASS] Zero hot-path heap allocations across General, Wide-M2, Tiny, and Priority (incl. W=192 S-1 promotion)\n");
}

void test_batch_counts_and_partial_drain_resume() {
    serval_stream_params_t params;
    serval_decoder_limits_t lim;
    serval_plan_t plan;
    serval_stream_params_default(&params);
    serval_decoder_limits_default(&lim);
    params.window_packets = 1024u;
    params.max_packet_bytes = 68u;
    params.framing = SERVAL_FIXED_SIZE;
    lim.max_active_erasures = 600u;

    CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK && plan.max_repair_bytes == 76u);
    const size_t ews = plan.encoder_workspace_bytes;
    const size_t dws = plan.decoder_workspace_bytes;
    const size_t max_rep = plan.max_repair_bytes;

    void* ebuf = alloc_aligned64_raw(ews);
    void* dbuf = alloc_aligned64_raw(dws);
    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, ews, &enc) == SERVAL_OK);
    CHECK(serval_decoder_create(&params, &lim, dbuf, dws, &dec) == SERVAL_OK);

    const size_t counts[] = {0u, 1u, 4u, 8u, 64u, 65u, 256u, 257u, 512u, 513u};
    std::vector<uint8_t> batch_buf(520u * max_rep);
    std::vector<serval_mut_span_t> dst_spans(520u);
    std::vector<serval_span_t> rx_spans(520u);
    std::vector<serval_frame_t> frames(520u);
    for (size_t k = 0u; k < 520u; ++k) {
        dst_spans[k].data = batch_buf.data() + k * max_rep;
        dst_spans[k].bytes = max_rep;
    }

    for (size_t cnt : counts) {
        CHECK(serval_encoder_reset(enc, 100u + cnt) == SERVAL_OK);
        CHECK(serval_decoder_reset(dec, 100u + cnt) == SERVAL_OK);

        const uint32_t n_srcs = static_cast<uint32_t>(std::max<size_t>(cnt, 8u));
        for (uint32_t s = 0u; s < n_srcs; ++s) {
            uint8_t pkt[68]{};
            std::memcpy(pkt, &s, sizeof(s));
            pkt[67] = static_cast<uint8_t>(s ^ 0xA5u);
            CHECK(serval_encoder_add_source(enc, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s >= cnt) {
                CHECK(serval_decoder_add_source(dec, s, pkt, sizeof(pkt), SERVAL_HIGH) == SERVAL_OK);
            }
        }

        size_t enc_done = 999u;
        const serval_request_t req{SERVAL_TAIL, 0u, 0u};
        CHECK(serval_encoder_emit_repair_batch(
                  enc, &req, dst_spans.data(), cnt, frames.data(), &enc_done) == SERVAL_OK);
        CHECK(enc_done == cnt);
        for (size_t k = 0u; k < cnt; ++k) {
            rx_spans[k].data = dst_spans[k].data;
            rx_spans[k].bytes = frames[k].bytes;
        }

        size_t offset = 0u;
        uint32_t total_popped = 0u;
        while (offset < cnt) {
            size_t step_done = 0u;
            const serval_status_t st = serval_decoder_add_repair_batch(
                dec, rx_spans.data() + offset, cnt - offset, nullptr, &step_done);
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
            CHECK(serval_decoder_add_repair_batch(dec, nullptr, 0u, nullptr, &zdone) == SERVAL_OK);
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
    std::printf("[PASS] Batch counts {0, 1, 4, 8, 64, 65, 256, 257, 512, 513} & partial SERVAL_DRAIN resume\n");
}

}  // namespace


struct ReentrantC99Ctx {
    serval_decoder_t* dec = nullptr;
    const uint8_t* wire = nullptr;
    size_t wire_len = 0u;
    uint32_t calls = 0u;
    serval_status_t st_src = SERVAL_OK;
    serval_status_t st_rep = SERVAL_OK;
    serval_status_t st_pop = SERVAL_OK;
    serval_status_t st_flush = SERVAL_OK;
    serval_status_t st_reset = SERVAL_OK;
};

void SERVAL_CALL on_reentrant_c99(void* user_ctx,
                                  serval_packet_t pkt,
                                  const uint8_t* payload) SERVAL_NOEXCEPT_FN {
    auto* ctx = static_cast<ReentrantC99Ctx*>(user_ctx);
    ++ctx->calls;
    CHECK(pkt.seq == 0u && pkt.bytes == 12u && payload != nullptr);
    uint8_t dummy[16]{};
    serval_packet_t out_pkt{};
    ctx->st_src = serval_decoder_add_source(ctx->dec, 1u, dummy, 12u, SERVAL_HIGH);
    ctx->st_rep = serval_decoder_add_repair(ctx->dec, ctx->wire, ctx->wire_len);
    ctx->st_pop = serval_decoder_pop_recovered(ctx->dec, dummy, sizeof(dummy), &out_pkt);
    ctx->st_flush = serval_decoder_flush(ctx->dec);
    ctx->st_reset = serval_decoder_reset(ctx->dec, 77u);
    serval_decoder_destroy(ctx->dec);
}

void test_r2_c_api_reentrancy_aliasing_and_horizons() {
    // A-03: Reentrant mutators inside on_recovered rejected; deferred destroy unwinds cleanly.
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.window_packets = 32u;
        params.max_packet_bytes = 128u;
        ReentrantC99Ctx ctx{};
        serval_decoder_limits_t lim{};
        serval_decoder_limits_default(&lim);
        lim.on_recovered = &on_reentrant_c99;
        lim.user_context = &ctx;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);

        void* ebuf = alloc_aligned64_raw(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64_raw(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        const uint8_t msg[12] = "c99-reentry";
        CHECK(serval_encoder_add_source(enc, msg, sizeof(msg), SERVAL_HIGH, nullptr) == SERVAL_OK);
        std::vector<uint8_t> wire(plan.max_repair_bytes);
        serval_frame_t frame{};
        CHECK(serval_encoder_emit_repair(enc, nullptr, wire.data(), wire.size(), &frame) == SERVAL_OK);

        ctx.dec = dec;
        ctx.wire = wire.data();
        ctx.wire_len = frame.bytes;
        CHECK(serval_decoder_add_repair(dec, wire.data(), frame.bytes) == SERVAL_INVALID);
        CHECK(ctx.calls == 1u);
        CHECK(ctx.st_src == SERVAL_INVALID);
        CHECK(ctx.st_rep == SERVAL_INVALID);
        CHECK(ctx.st_pop == SERVAL_INVALID);
        CHECK(ctx.st_flush == SERVAL_INVALID);
        CHECK(ctx.st_reset == SERVAL_INVALID);

        // Deferred destroy finalized when add_repair returned; handle is now invalid.
        serval_packet_t pkt{};
        CHECK(serval_decoder_peek_recovered(dec, &pkt) == SERVAL_INVALID);

        serval_encoder_destroy(enc);
        std::free(ebuf);
        std::free(dbuf);
    }

    // A-04 & A-05: Destination overlap (intra-chunk & cross-chunk >64) and output pointer aliasing.
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.window_packets = 64u;
        params.max_packet_bytes = 128u;
        params.framing = SERVAL_FIXED_SIZE;
        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);

        void* ebuf = alloc_aligned64_raw(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64_raw(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t src[128]{};
        src[0] = 0x5Au;
        CHECK(serval_encoder_add_source(enc, src, sizeof(src), SERVAL_HIGH, nullptr) == SERVAL_OK);

        const size_t wb = plan.max_repair_bytes;
        std::vector<uint8_t> slab(72u * wb);
        std::vector<serval_mut_span_t> spans(72u);
        std::vector<serval_frame_t> frames(72u);
        for (size_t i = 0u; i < 72u; ++i) {
            spans[i].data = slab.data() + i * wb;
            spans[i].bytes = wb;
        }

        // Intra-chunk overlap (<64)
        spans[3].data = spans[1].data + 16u;
        size_t emitted = 99u;
        const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};
        CHECK(serval_encoder_emit_repair_batch(enc, &tail_req, spans.data(), 4u, frames.data(), &emitted) == SERVAL_INVALID);
        CHECK(emitted == 0u);
        spans[3].data = slab.data() + 3u * wb;

        // Cross-chunk overlap (0 vs 70 across 64-chunk boundary!)
        spans[70].data = spans[0].data + 8u;
        emitted = 99u;
        CHECK(serval_encoder_emit_repair_batch(enc, &tail_req, spans.data(), 72u, frames.data(), &emitted) == SERVAL_INVALID);
        CHECK(emitted == 0u);
        spans[70].data = slab.data() + 70u * wb;

        // Output pointer aliasing: out_emitted aliased into out_frames -> zero mutation!
        frames[0].end = 0x1122334455667788ULL;
        frames[0].bytes = 0xDEADBEEFu;
        frames[0].flags = 0xCAFEBABEu;
        auto* aliased_emitted = reinterpret_cast<size_t*>(&frames[0]);
        CHECK(serval_encoder_emit_repair_batch(enc, &tail_req, spans.data(), 2u, frames.data(), aliased_emitted) == SERVAL_INVALID);
        CHECK(frames[0].end == 0x1122334455667788ULL);
        CHECK(frames[0].bytes == 0xDEADBEEFu);
        CHECK(frames[0].flags == 0xCAFEBABEu);

        // Output pointer aliasing: out_consumed aliased into out_statuses -> zero mutation!
        alignas(size_t) serval_status_t statuses[4] = {
            SERVAL_EXHAUSTED, SERVAL_EXHAUSTED, SERVAL_EXHAUSTED, SERVAL_EXHAUSTED
        };
        serval_span_t rx[2] = {{spans[0].data, wb}, {spans[1].data, wb}};
        auto* aliased_consumed = reinterpret_cast<size_t*>(&statuses[0]);
        CHECK(serval_decoder_add_repair_batch(dec, rx, 2u, statuses, aliased_consumed) == SERVAL_INVALID);
        for (int k = 0; k < 4; ++k) {
            CHECK(statuses[k] == SERVAL_EXHAUSTED);
        }

        // Non-aliased early-error zeroing
        size_t bad_emit = 123u, bad_cons = 456u;
        CHECK(serval_encoder_emit_repair_batch(nullptr, nullptr, spans.data(), 1u, frames.data(), &bad_emit) == SERVAL_INVALID);
        CHECK(bad_emit == 0u);
        CHECK(serval_decoder_add_repair_batch(nullptr, rx, 1u, statuses, &bad_cons) == SERVAL_INVALID);
        CHECK(bad_cons == 0u);

        // R2-A3 P1-3: Aliased early-error (null handle + out_consumed/out_emitted aliased into descriptor) -> ZERO mutation!
        const size_t saved_rx0_bytes = rx[0].bytes;
        CHECK(serval_decoder_add_repair_batch(
                  nullptr, rx, 1u, statuses, reinterpret_cast<size_t*>(&rx[0].bytes)) == SERVAL_INVALID);
        CHECK(rx[0].bytes == saved_rx0_bytes);

        const size_t saved_sp0_bytes = spans[0].bytes;
        CHECK(serval_encoder_emit_repair_batch(
                  nullptr, &tail_req, spans.data(), 1u, frames.data(),
                  reinterpret_cast<size_t*>(&spans[0].bytes)) == SERVAL_INVALID);
        CHECK(spans[0].bytes == saved_sp0_bytes);

        // R2-A3 P1-4: out_frames overlapping request -> rejected with SERVAL_INVALID!
        alignas(64) uint8_t req_fr_alias[64]{};
        auto* req_in_alias = reinterpret_cast<serval_request_t*>(req_fr_alias);
        *req_in_alias = serval_request_t{SERVAL_NORMAL, 0u, 0u};
        auto* fr_in_alias = reinterpret_cast<serval_frame_t*>(req_fr_alias);
        emitted = 77u;
        CHECK(serval_encoder_emit_repair_batch(
                  enc, req_in_alias, spans.data(), 2u, fr_in_alias, &emitted) == SERVAL_INVALID);
        CHECK(emitted == 0u);

        // A-08: Fixed-size General rejects seq == UINT64_MAX
        CHECK(serval_decoder_add_source(dec, UINT64_MAX, src, sizeof(src), SERVAL_HIGH) == SERVAL_INVALID);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // A-07: Unanchored General wire repair with end_lo32 == 0 unwraps to win_end = 2^32 (recovering seq = 2^32 - 1).
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.window_packets = 16u;
        params.max_packet_bytes = 128u;
        params.framing = SERVAL_FIXED_SIZE;
        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);

        void* dbuf = alloc_aligned64_raw(plan.decoder_workspace_bytes);
        serval_decoder_t* dec = nullptr;
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        // All-zero 16-packet window [2^32 - 16 .. 2^32 - 1]: valid Cauchy repair body is 128 zero bytes,
        // and header is BE64((1ULL << 63) | (0ULL << 31) | 0u) -> byte[0] = 0x80, rest 0x00.
        std::vector<uint8_t> wire(plan.max_repair_bytes, 0u);
        wire[0] = 0x80u;
        CHECK(serval_decoder_add_repair(dec, wire.data(), wire.size()) == SERVAL_OK);

        const uint8_t zeros[128]{};
        const uint64_t base_seq = (uint64_t{1u} << 32u) - 16u;
        for (uint64_t i = 0u; i < 15u; ++i) {
            CHECK(serval_decoder_add_source(dec, base_seq + i, zeros, sizeof(zeros), SERVAL_HIGH) == SERVAL_OK);
        }
        uint8_t rec[128]{};
        std::memset(rec, 0xFF, sizeof(rec));
        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, rec, sizeof(rec), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == (uint64_t{1u} << 32u) - 1u && pkt.bytes == 128u);
        CHECK(std::memcmp(rec, zeros, sizeof(zeros)) == 0);

        serval_decoder_destroy(dec);
        std::free(dbuf);
    }

    std::printf("[PASS] R2 C99 API reentrancy, cross-chunk overlap, output aliasing, and sequence horizons\n");
}

void test_r4_m2_transactional_expiry_late_source_and_overflow() {
    // 1. R3-P0-1: Multi-unknown repair reducing to a singleton with invalid varlen framing
    //    must reject with SERVAL_INCONSISTENT BEFORE calling project_expired_below on unrelated rows.
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.mode = SERVAL_MODE_GENERAL;
        params.window_packets = 64u;
        params.max_packet_bytes = 64u;
        params.framing = SERVAL_VARLEN;

        serval_decoder_limits_t lim{};
        serval_decoder_limits_default(&lim);
        lim.reorder_packets = SERVAL_NONE;
        lim.pending_repairs = SERVAL_NONE;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64_raw(plan.encoder_workspace_bytes);
        void* ebuf2 = alloc_aligned64_raw(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64_raw(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_encoder_t* enc2 = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf2, plan.encoder_workspace_bytes, &enc2) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        auto make_pkt = [](uint64_t seq, uint8_t* buf, size_t len) {
            for (size_t i = 0u; i < len; ++i) {
                buf[i] = static_cast<uint8_t>((seq * 37u + i * 13u + 7u) & 0xFFu);
            }
        };

        std::vector<uint8_t> r0(plan.max_repair_bytes);
        std::vector<uint8_t> r1(plan.max_repair_bytes);
        std::vector<uint8_t> r2(plan.max_repair_bytes);
        serval_frame_t f0{}, f1{}, f2{};
        const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};

        uint8_t p0[20]{}, p1[20]{};
        make_pkt(0u, p0, sizeof(p0));
        make_pkt(1u, p1, sizeof(p1));
        CHECK(serval_encoder_add_source(enc, p0, sizeof(p0), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc, p1, sizeof(p1), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc2, p0, sizeof(p0), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc2, p1, sizeof(p1), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, nullptr, r0.data(), r0.size(), &f0) == SERVAL_OK);
        // Drop sources 0 and 1 at decoder; ingest R0 -> unrelated active pivot on {0, 1}.
        CHECK(serval_decoder_add_repair(dec, r0.data(), f0.bytes) == SERVAL_OK);

        // ring_cap = W(64) + reorder(0) + 128 = 192. Feed 2..189, drop 190 and 191.
        for (uint64_t s = 2u; s <= 189u; ++s) {
            uint8_t pkt[20]{};
            make_pkt(s, pkt, sizeof(pkt));
            CHECK(serval_encoder_add_source(enc, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc2, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_decoder_add_source(dec, s, pkt, sizeof(pkt), SERVAL_HIGH) == SERVAL_OK);
        }
        uint8_t p190[20]{}, p191[20]{}, p192[20]{};
        make_pkt(190u, p190, sizeof(p190));
        make_pkt(191u, p191, sizeof(p191));
        make_pkt(192u, p192, sizeof(p192));
        CHECK(serval_encoder_add_source(enc, p190, sizeof(p190), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc, p191, sizeof(p191), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc2, p190, sizeof(p190), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc2, p191, sizeof(p191), SERVAL_HIGH, nullptr) == SERVAL_OK);
        // Emit Cauchy k=0 at win_end=192 covering {190, 191}; high_end=192 so {0, 1} stays alive!
        CHECK(serval_encoder_emit_repair(enc, &tail_req, r1.data(), r1.size(), &f1) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, r1.data(), f1.bytes) == SERVAL_OK);

        // Emit Cauchy k=0 from enc2 at win_end=193 covering 3 unknowns {190, 191, 192}.
        // Identical Cauchy k=0 cancels {190, 191} against pivot {190, 191}, reducing to singleton x_192,
        // while cand_expire_floor = 193 - 192 = 1 makes x_0 expirable!
        CHECK(serval_encoder_add_source(enc2, p192, sizeof(p192), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc2, &tail_req, r2.data(), r2.size(), &f2) == SERVAL_OK);

        std::vector<uint8_t> bad_r2 = r2;
        bad_r2[8u + 2u] ^= 0xFFu;
        bad_r2[8u + 3u] ^= 0xFFu;
        CHECK(serval_decoder_add_repair(dec, bad_r2.data(), f2.bytes) == SERVAL_INCONSISTENT);

        // Unrelated pivot {0, 1} MUST NOT have been expired! Verify by supplying source 0 -> recovers source 1!
        serval_stats_t st_after{};
        CHECK(serval_decoder_stats(dec, &st_after) == SERVAL_OK);
        CHECK(st_after.projected == 0u);
        CHECK(serval_decoder_add_source(dec, 0u, p0, sizeof(p0), SERVAL_HIGH) == SERVAL_OK);
        uint8_t rec[64]{};
        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, rec, sizeof(rec), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == 1u && pkt.bytes == sizeof(p1) && std::memcmp(rec, p1, sizeof(p1)) == 0);

        // Valid R2 must now succeed and recover x_192 cleanly.
        CHECK(serval_decoder_add_repair(dec, r2.data(), f2.bytes) == SERVAL_OK);
        CHECK(serval_decoder_pop_recovered(dec, rec, sizeof(rec), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == 192u && pkt.bytes == sizeof(p192) && std::memcmp(rec, p192, sizeof(p192)) == 0);

        serval_encoder_destroy(enc);
        serval_encoder_destroy(enc2);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(ebuf2);
        std::free(dbuf);
    }

    // 2. P1-1: handle_late_source_var (both Pivot and Free branches) must validate back-reduced
    //    varlen framing BEFORE unlinking pivots or committing the late source to the ring!
    for (int late_is_free = 0; late_is_free <= 1; ++late_is_free) {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.mode = SERVAL_MODE_GENERAL;
        params.window_packets = 64u;
        params.max_packet_bytes = 64u;
        params.framing = SERVAL_VARLEN;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64_raw(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64_raw(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t p0[16]{}, p1[16]{}, bad[52]{};
        for (size_t i = 0u; i < sizeof(p0); ++i) {
            p0[i] = static_cast<uint8_t>(0x11u + i);
            p1[i] = static_cast<uint8_t>(0x41u + i);
        }
        std::memset(bad, 0xA5, sizeof(bad));

        CHECK(serval_encoder_add_source(enc, p0, sizeof(p0), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc, p1, sizeof(p1), SERVAL_HIGH, nullptr) == SERVAL_OK);
        std::vector<uint8_t> r0(plan.max_repair_bytes);
        serval_frame_t f0{};
        const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};
        CHECK(serval_encoder_emit_repair(enc, &tail_req, r0.data(), r0.size(), &f0) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, r0.data(), f0.bytes) == SERVAL_OK);

        const uint64_t late_seq = late_is_free ? 1u : 0u;
        const uint64_t other_seq = late_is_free ? 0u : 1u;
        const uint8_t* real_late = late_is_free ? p1 : p0;
        const uint8_t* real_other = late_is_free ? p0 : p1;

        // Corrupt late source must fail framing validation without unlinking pivot or storing bad source.
        CHECK(serval_decoder_add_source(dec, late_seq, bad, sizeof(bad), SERVAL_HIGH) == SERVAL_INCONSISTENT);
        uint8_t rec[64]{};
        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, rec, sizeof(rec), &pkt) == SERVAL_EMPTY);

        // Supplying the authentic late source afterwards must succeed (NOT DUPLICATE/INCONSISTENT) and recover other_seq!
        CHECK(serval_decoder_add_source(dec, late_seq, real_late, 16u, SERVAL_HIGH) == SERVAL_OK);
        CHECK(serval_decoder_pop_recovered(dec, rec, sizeof(rec), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == other_seq && pkt.bytes == 16u && std::memcmp(rec, real_other, 16u) == 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 3. P1-4: Descriptor-size multiplication overflow must return SERVAL_INVALID WITHOUT zeroing
    //    *out_emitted / *out_consumed, even when progress precedes descriptors and aliases payload[0].
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.window_packets = 64u;
        params.max_packet_bytes = 128u;
        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);

        void* ebuf = alloc_aligned64_raw(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64_raw(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        struct OrderedLayout {
            size_t emitted;
            size_t consumed;
            serval_mut_span_t dsts[1];
            serval_frame_t frames[1];
            serval_span_t rx[1];
            serval_status_t sts[1];
        } lay{};
        lay.emitted = size_t{0x12345678u};
        lay.consumed = size_t{0x87654321u};
        lay.dsts[0] = {reinterpret_cast<uint8_t*>(&lay.emitted), sizeof(lay.emitted)};
        lay.rx[0] = {reinterpret_cast<const uint8_t*>(&lay.consumed), sizeof(lay.consumed)};

        const size_t ovf_spans = (std::numeric_limits<size_t>::max() / sizeof(serval_mut_span_t)) + 1u;
        const size_t ovf_frames = (std::numeric_limits<size_t>::max() / sizeof(serval_frame_t)) + 1u;
        CHECK(serval_encoder_emit_repair_batch(enc, nullptr, lay.dsts, ovf_spans, lay.frames, &lay.emitted) == SERVAL_INVALID);
        CHECK(lay.emitted == size_t{0x12345678u});
        CHECK(serval_encoder_emit_repair_batch(enc, nullptr, lay.dsts, ovf_frames, lay.frames, &lay.emitted) == SERVAL_INVALID);
        CHECK(lay.emitted == size_t{0x12345678u});

        const size_t ovf_rx = (std::numeric_limits<size_t>::max() / sizeof(serval_span_t)) + 1u;
        const size_t ovf_sts = (std::numeric_limits<size_t>::max() / sizeof(serval_status_t)) + 1u;
        CHECK(serval_decoder_add_repair_batch(dec, lay.rx, ovf_rx, lay.sts, &lay.consumed) == SERVAL_INVALID);
        CHECK(lay.consumed == size_t{0x87654321u});
        CHECK(serval_decoder_add_repair_batch(dec, lay.rx, ovf_sts, lay.sts, &lay.consumed) == SERVAL_INVALID);
        CHECK(lay.consumed == size_t{0x87654321u});

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    std::printf("[PASS] R4 M2 transactional expiry, late-source rollback, and descriptor-overflow non-mutation\n");
}

int main() {
    test_zero_hot_path_allocs_all_modes();
    test_batch_counts_and_partial_drain_resume();
    test_r2_c_api_reentrancy_aliasing_and_horizons();
    test_r4_m2_transactional_expiry_late_source_and_overflow();
    auto test_tri_audit_c_api_regressions = []() {
        // 1. TA-S20: Fixed-size (data = nullptr, bytes = 0) consistently returns SERVAL_SIZE
        {
            serval_stream_params_t params{};
            serval_stream_params_default(&params);
            params.mode = SERVAL_MODE_GENERAL;
            params.framing = SERVAL_FIXED_SIZE;
            params.window_packets = 64u;
            params.max_packet_bytes = 128u;

            serval_decoder_limits_t lim_cb{};
            serval_decoder_limits_default(&lim_cb);
            lim_cb.on_recovered = [](void*, serval_packet_t, const uint8_t*) noexcept {};

            serval_plan_t plan_poll{}, plan_cb{};
            CHECK(serval_plan(&params, nullptr, &plan_poll) == SERVAL_OK);
            CHECK(serval_plan(&params, &lim_cb, &plan_cb) == SERVAL_OK);
            void* eb = alloc_aligned64_raw(plan_poll.encoder_workspace_bytes);
            void* db_poll = alloc_aligned64_raw(plan_poll.decoder_workspace_bytes);
            void* db_cb = alloc_aligned64_raw(plan_cb.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec_poll = nullptr;
            serval_decoder_t* dec_cb = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan_poll.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, nullptr, db_poll, plan_poll.decoder_workspace_bytes, &dec_poll) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, &lim_cb, db_cb, plan_cb.decoder_workspace_bytes, &dec_cb) == SERVAL_OK);

            CHECK(serval_encoder_add_source(enc, nullptr, 0u, SERVAL_HIGH, nullptr) == SERVAL_SIZE);
            CHECK(serval_decoder_add_source(dec_poll, 0u, nullptr, 0u, SERVAL_HIGH) == SERVAL_SIZE);
            CHECK(serval_decoder_add_source(dec_cb, 0u, nullptr, 0u, SERVAL_HIGH) == SERVAL_SIZE);
            CHECK(serval_encoder_add_source(enc, nullptr, 128u, SERVAL_HIGH, nullptr) == SERVAL_INVALID);
            CHECK(serval_decoder_add_source(dec_poll, 0u, nullptr, 128u, SERVAL_HIGH) == SERVAL_INVALID);
            CHECK(serval_decoder_add_source(dec_cb, 0u, nullptr, 128u, SERVAL_HIGH) == SERVAL_INVALID);

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec_poll);
            serval_decoder_destroy(dec_cb);
            std::free(eb);
            std::free(db_poll);
            std::free(db_cb);
        }

        // 2. TA-S19: General M2-DEC empty-queue pop_recovered returns SERVAL_EMPTY (matching peek_recovered)
        //    when post-pop deferred replay latches pending_replay_inconsistent, surfacing SERVAL_INCONSISTENT
        //    on the next flush()/add_source() (and immediately in callback mode)!
        for (int cb_mode = 0; cb_mode < 2; ++cb_mode) {
            serval_stream_params_t params{};
            serval_stream_params_default(&params);
            params.mode = SERVAL_MODE_GENERAL;
            params.framing = SERVAL_VARLEN;
            params.window_packets = 64u;
            params.max_packet_bytes = 64u;

            uint32_t cb_hits = 0u;
            serval_decoder_limits_t lim{};
            serval_decoder_limits_default(&lim);
            lim.max_active_erasures = 1u;  // U = 1, V = 2
            lim.reorder_packets = 2u;
            lim.pending_repairs = 8u;
            if (cb_mode == 1) {
                lim.user_context = &cb_hits;
                lim.on_recovered = [](void* ctx, serval_packet_t, const uint8_t*) noexcept {
                    *static_cast<uint32_t*>(ctx) += 1u;
                };
            }

            serval_plan_t plan{};
            CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
            void* eb = alloc_aligned64_raw(plan.encoder_workspace_bytes);
            void* db = alloc_aligned64_raw(plan.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, &lim, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t p[3][16]{};
            for (uint32_t i = 0u; i < 3u; ++i) std::memset(p[i], static_cast<int>(0x10u + i), 16u);
            std::vector<uint8_t> r01_a(plan.max_repair_bytes), r01_b(plan.max_repair_bytes), r_bad(plan.max_repair_bytes);
            serval_frame_t fa{}, fb{}, fc{};
            const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};

            CHECK(serval_encoder_add_source(enc, p[0], 16u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc, p[1], 16u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc, &tail_req, r01_a.data(), r01_a.size(), &fa) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc, &tail_req, r01_b.data(), r01_b.size(), &fb) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc, p[2], 16u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc, &tail_req, r_bad.data(), r_bad.size(), &fc) == SERVAL_OK);
            r_bad[8] ^= 0xFFu;  // corrupt le32 varlen payload length header!

            // 1. Occupy both V=2 variable slots with {0, 1} (U=1 pivot)
            CHECK(serval_decoder_add_repair(dec, r01_a.data(), fa.bytes) == SERVAL_OK);
            // 2. Defer r_bad ({0, 1, 2} needs seq=2 > V=2 -> SERVAL_DEFERRED)
            CHECK(serval_decoder_add_repair(dec, r_bad.data(), fc.bytes) == SERVAL_DEFERRED);

            if (cb_mode == 0) {
                // 3. Solve {0, 1} in one call -> queues 2 items; popping 2nd item replays r_bad (1 unknown seq=2, corrupt)!
                CHECK(serval_decoder_add_repair(dec, r01_b.data(), fb.bytes) == SERVAL_OK);
                uint8_t out[64]{};
                serval_packet_t pkt{};
                CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
                CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
                pkt.seq = 99u;
                pkt.bytes = 99u;
                CHECK(serval_decoder_peek_recovered(dec, &pkt) == SERVAL_EMPTY);
                pkt.seq = 99u;
                pkt.bytes = 99u;
                CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_EMPTY);
                CHECK(pkt.seq == 0u && pkt.bytes == 0u);
                CHECK(serval_decoder_flush(dec) == SERVAL_INCONSISTENT);
            } else {
                CHECK(serval_decoder_add_repair(dec, r01_b.data(), fb.bytes) == SERVAL_INCONSISTENT);
                CHECK(cb_hits == 2u);
            }

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }
        std::printf("[PASS] Tri-Audit C API regressions (TA-S19 empty-pop parity & TA-S20 fixed-size NULL/0)\n");
    };
    test_tri_audit_c_api_regressions();

    // SERVAL_MODE_PRIORITY deterministic window-only field selection & TX(Q=0)/RX(Q=64) wire interop regression
    {
        auto verify_priority_tx_rx_interop = [](serval_mode_t req_mode, uint32_t w, uint32_t rx_q, serval_mode_t expected_resolved) {
            serval_stream_params_t pm{};
            serval_stream_params_default(&pm);
            pm.mode = req_mode;
            pm.window_packets = w;
            pm.max_packet_bytes = 512u;
            for (uint32_t i = 0u; i < 32u; ++i) pm.code_seed[i] = static_cast<uint8_t>(0x31u + i);

            serval_plan_t tx_plan{}, rx_plan{};
            CHECK(serval_plan(&pm, nullptr, &tx_plan) == SERVAL_OK);
            serval_decoder_limits_t rx_lim{};
            serval_decoder_limits_default(&rx_lim);
            rx_lim.pending_repairs = rx_q;
            CHECK(serval_plan(&pm, &rx_lim, &rx_plan) == SERVAL_OK);
            CHECK(tx_plan.resolved_mode == expected_resolved);
            CHECK(rx_plan.resolved_mode == expected_resolved);
            CHECK(tx_plan.pending_repairs == 0u);
            CHECK(rx_plan.pending_repairs == 0u);

            void* ews = std::aligned_alloc(64u, ((tx_plan.encoder_workspace_bytes + 63u) & ~size_t{63u}));
            void* dws = std::aligned_alloc(64u, ((rx_plan.decoder_workspace_bytes + 63u) & ~size_t{63u}));
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&pm, SERVAL_AUTO, ews, tx_plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&pm, &rx_lim, dws, rx_plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t src[12][256];
            const serval_priority_t pris[3] = {SERVAL_HIGH, SERVAL_MED, SERVAL_LOW};
            for (uint32_t i = 0u; i < 12u; ++i) {
                const size_t len = 80u + 11u * i;
                for (size_t b = 0u; b < len; ++b) src[i][b] = static_cast<uint8_t>((i * 37u + b * 13u) ^ 0x5Au);
                uint64_t seq = 999u;
                CHECK(serval_encoder_add_source(enc, src[i], len, pris[i % 3u], &seq) == SERVAL_OK);
                CHECK(seq == i);
                if (i != 3u && i != 4u && i != 5u) {
                    CHECK(serval_decoder_add_source(dec, i, src[i], len, pris[i % 3u]) == SERVAL_OK);
                }
            }
            std::vector<uint8_t> rep(rx_plan.max_repair_bytes);
            for (uint32_t r = 0u; r < 4u; ++r) {
                serval_frame_t fr{};
                CHECK(serval_encoder_emit_repair(enc, nullptr, rep.data(), rep.size(), &fr) == SERVAL_OK);
                const serval_status_t ast = serval_decoder_add_repair(dec, rep.data(), fr.bytes);
                CHECK(ast >= 0);
            }
            uint32_t rec_mask = 0u;
            uint8_t out_buf[512];
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec, out_buf, sizeof(out_buf), &pkt) == SERVAL_OK) {
                CHECK(pkt.seq < 12u);
                const size_t exp_len = 80u + 11u * static_cast<size_t>(pkt.seq);
                CHECK(pkt.bytes == exp_len);
                CHECK(pkt.priority == pris[pkt.seq % 3u]);
                CHECK(std::memcmp(out_buf, src[pkt.seq], exp_len) == 0);
                rec_mask |= (1u << static_cast<uint32_t>(pkt.seq));
            }
            CHECK(rec_mask == ((1u << 3u) | (1u << 4u) | (1u << 5u)));

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(ews);
            std::free(dws);
        };

        verify_priority_tx_rx_interop(SERVAL_MODE_PRIORITY,   128u, 64u, SERVAL_MODE_PRIORITY_8);
        verify_priority_tx_rx_interop(SERVAL_MODE_PRIORITY,   176u, 64u, SERVAL_MODE_PRIORITY_8);
        verify_priority_tx_rx_interop(SERVAL_MODE_PRIORITY,   177u, 64u, SERVAL_MODE_PRIORITY_16);
        verify_priority_tx_rx_interop(SERVAL_MODE_PRIORITY_8, 128u, 64u, SERVAL_MODE_PRIORITY_8);
        verify_priority_tx_rx_interop(SERVAL_MODE_PRIORITY_8, 224u, 64u, SERVAL_MODE_PRIORITY_8);
        std::printf("[PASS] SERVAL_MODE_PRIORITY W-only selection & TX(Q=0)/RX(Q=64) wire interop regression\n");
    }

    std::printf("ALL C API TESTS PASSED!\n");
    return 0;
}
