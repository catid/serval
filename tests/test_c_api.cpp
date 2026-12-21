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
    {
        const uint64_t b = g_alloc_violations.load();
        g_deny_alloc_depth.fetch_add(1);
        void* probe = ::operator new(32u, std::nothrow);
        g_deny_alloc_depth.fetch_sub(1);
        const uint64_t a = g_alloc_violations.load();
        ::operator delete(probe);
        CHECK(a > b);
    }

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

int main() {
    test_zero_hot_path_allocs_all_modes();
    test_batch_counts_and_partial_drain_resume();
    test_r2_c_api_reentrancy_aliasing_and_horizons();
    std::printf("ALL C API TESTS PASSED!\n");
    return 0;
}
