#ifndef SERVAL_HPP
#define SERVAL_HPP

/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Zero-exception, zero-RTTI C++20 RAII interface for Unified Serval Streaming FEC (21 C99 exports):
 *   - Arena Modes: Supports both owning 64-byte-aligned RAII workspaces (`Encoder(params)`,
 *     `Decoder(params, limits)`) and zero-heap caller-borrowed `std::span<std::byte>` workspaces.
 *   - Status & Backpressure Contract: Every `Status >= 0` (`SERVAL_OK`, `DEFERRED`, `DUPLICATE`,
 *     `DEPENDENT`, `EXPIRED`) indicates the input packet WAS consumed (do not retry). `SERVAL_DRAIN`
 *     and `SERVAL_EMPTY` guarantee no consumption/emission (`SERVAL_DRAIN`: drain via `pop_recovered()`
 *     and retry, or set `DecoderLimits::on_recovered` for synchronous callback-scratch delivery). Other
 *     negative errors leave the input unconsumed except General `add_source` / `add_repair` deferred-replay
 *     `SERVAL_INCONSISTENT`, which may fire either pre-commit (retry succeeds or returns `SERVAL_DEFERRED`)
 *     or post-commit (retry returns `SERVAL_DUPLICATE` / `SERVAL_DEPENDENT`; see `serval.h`).
 *   - Self-Describing Frames & Transport Security: `Encoder::add_source()` auto-assigns monotonic
 *     0-based sequence numbers, and `Decoder::add_repair(wire)` decodes self-describing repair frames.
 *     Header tags and Priority CRC-16/CCITT guard against accidental misframing/bitrot only — run
 *     inside an authenticated transport (QUIC / DTLS / SRTP / WireGuard AEAD) on untrusted networks.
 *   - Workspace Scaling: Call `make_plan(params, plan, &limits)` to inspect resolved parameters and
 *     exact workspace bytes (`M2-DEC` scales as O(U * V * 4 + (W + U) * S) up to ~1.1 GiB at U = 16,384).
 */

#include "serval/serval.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#if defined(_WIN32)
# include <malloc.h>
#endif
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace serval {

using Status        = serval_status_t;
using Isa           = serval_isa_t;
using Mode          = serval_mode_t;
using Framing       = serval_framing_t;
using Priority      = serval_priority_t;
using Scope         = serval_scope_t;
using Span          = serval_span_t;
using MutSpan       = serval_mut_span_t;
using Frame         = serval_frame_t;
using Packet        = serval_packet_t;
using Request       = serval_request_t;
using RecoveredFn   = serval_recovered_fn;
using StreamParams  = serval_stream_params_t;
using DecoderLimits = serval_decoder_limits_t;
using Plan          = serval_plan_t;
using Stats         = serval_stats_t;

[[nodiscard]] inline const char* version() noexcept {
    return serval_version();
}

[[nodiscard]] inline const char* status_string(Status st) noexcept {
    return serval_status_string(st);
}

[[nodiscard]] inline Isa active_isa() noexcept {
    return serval_active_isa();
}

[[nodiscard]] inline bool isa_supported(Isa isa) noexcept {
    return serval_isa_supported(isa) != 0;
}

[[nodiscard]] inline StreamParams default_stream_params() noexcept {
    StreamParams p{};
    p.window_packets = 128u;
    p.max_packet_bytes = 1408u;
    return p;
}

[[nodiscard]] inline DecoderLimits default_decoder_limits() noexcept {
    DecoderLimits l{};
    l.on_recovered = nullptr;
    l.user_context = nullptr;
    return l;
}

/*
 * Bind a nonthrowing C++20 callable `void(Packet, std::span<const uint8_t>) noexcept` into
 * `limits.on_recovered` and `limits.user_context`.
 *
 * Lifetime & callable rules:
 *   - `bind_recovered_callback(limits, fn)` borrows the lvalue callable object `fn` (mutable or
 *     `const` lambda, functor, or function-pointer variable) by address in `limits.user_context`;
 *     `fn` MUST outlive every `Decoder` initialized from `limits` (temporary rvalues are deleted).
 *   - Free functions can be bound without `user_context` via `bind_recovered_callback<&my_fn>(limits)`.
 */
template <typename Fn>
inline void bind_recovered_callback(DecoderLimits& limits, Fn& fn) noexcept {
    static_assert(std::is_object_v<Fn>,
                  "serval::bind_recovered_callback(limits, fn) requires an lvalue callable object "
                  "(for a free function f, use serval::bind_recovered_callback<&f>(limits))");
    static_assert(std::is_nothrow_invocable_r_v<void, Fn&, Packet&, const std::span<const uint8_t>&>,
                  "serval::bind_recovered_callback requires a noexcept callable(Packet&, const span<const uint8_t>&)");
    limits.on_recovered = [](void* ctx, Packet pkt, const uint8_t* data) noexcept {
        auto* f = static_cast<Fn*>(ctx);
        const std::span<const uint8_t> sp =
            (data != nullptr && pkt.bytes > 0u)
                ? std::span<const uint8_t>(data, pkt.bytes)
                : std::span<const uint8_t>{};
        (*f)(pkt, sp);
    };
    limits.user_context = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));
}

template <typename Fn>
    requires (!std::is_lvalue_reference_v<Fn>)
void bind_recovered_callback(DecoderLimits&, Fn&&) = delete;

template <auto FnPtr>
    requires (std::is_pointer_v<decltype(FnPtr)> &&
              std::is_function_v<std::remove_pointer_t<decltype(FnPtr)>>)
inline void bind_recovered_callback(DecoderLimits& limits) noexcept {
    static_assert(
        std::is_nothrow_invocable_r_v<void, decltype(FnPtr), Packet&, const std::span<const uint8_t>&>,
        "serval::bind_recovered_callback<&fn> requires void(Packet, std::span<const uint8_t>) noexcept");
    limits.on_recovered = [](void*, Packet pkt, const uint8_t* data) noexcept {
        const std::span<const uint8_t> sp =
            (data != nullptr && pkt.bytes > 0u)
                ? std::span<const uint8_t>(data, pkt.bytes)
                : std::span<const uint8_t>{};
        FnPtr(pkt, sp);
    };
    limits.user_context = nullptr;
}

[[nodiscard]] inline Status make_plan(const StreamParams& params,
                                      Plan& out_plan,
                                      const DecoderLimits* limits = nullptr) noexcept {
    return serval_plan(&params, limits, &out_plan);
}

namespace detail {

[[nodiscard]] inline bool raw_overlaps_obj(const void* ptr,
                                           size_t len,
                                           const void* obj,
                                           size_t obj_len) noexcept {
    if (ptr == nullptr || len == 0u || obj == nullptr || obj_len == 0u) {
        return false;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t o = reinterpret_cast<uintptr_t>(obj);
    const size_t safe_len =
        (len > (std::numeric_limits<uintptr_t>::max)() - p) ? ((std::numeric_limits<uintptr_t>::max)() - p) : len;
    const size_t safe_olen =
        (obj_len > (std::numeric_limits<uintptr_t>::max)() - o) ? ((std::numeric_limits<uintptr_t>::max)() - o) : obj_len;
    return (p < o + safe_olen) && (o < p + safe_len);
}

struct alignas(SERVAL_ALIGNMENT_BYTES) ArenaHeader {
    RecoveredFn user_cb = nullptr;
    void* user_ctx = nullptr;
    uint32_t cb_depth = 0u;
    bool deferred_free = false;

    static void free_raw(ArenaHeader* h) noexcept {
        if (h != nullptr) {
#if defined(_WIN32)
            _aligned_free(h);
#else
            std::free(h);
#endif
        }
    }

    static void SERVAL_CALL trampoline(void* raw_ctx, Packet pkt, const uint8_t* payload) noexcept {
        auto* h = static_cast<ArenaHeader*>(raw_ctx);
        ++h->cb_depth;
        h->user_cb(h->user_ctx, pkt, payload);
        --h->cb_depth;
        if (h->cb_depth == 0u && h->deferred_free) {
            free_raw(h);
        }
    }
};
static_assert(sizeof(ArenaHeader) == SERVAL_ALIGNMENT_BYTES, "ArenaHeader must preserve 64B workspace alignment");

class AlignedArena {
public:
    AlignedArena() noexcept = default;

    AlignedArena(const AlignedArena&) = delete;
    AlignedArena& operator=(const AlignedArena&) = delete;

    AlignedArena(AlignedArena&& other) noexcept
        : hdr_(std::exchange(other.hdr_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0u)) {}

    AlignedArena& operator=(AlignedArena&& other) noexcept {
        if (this != &other) {
            release();
            hdr_ = std::exchange(other.hdr_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0u);
        }
        return *this;
    }

    ~AlignedArena() noexcept {
        release();
    }

    [[nodiscard]] bool allocate(size_t bytes) noexcept {
        release();
        constexpr size_t kAlign = SERVAL_ALIGNMENT_BYTES;
        if (bytes > (std::numeric_limits<size_t>::max)() - (2u * kAlign - 1u)) {
            return false;
        }
        const size_t n = ((bytes == 0u ? kAlign : bytes) + (kAlign - 1u)) & ~static_cast<size_t>(kAlign - 1u);
        const size_t total = sizeof(ArenaHeader) + n;
#if defined(_WIN32)
        void* p = _aligned_malloc(total, kAlign);
#else
        void* p = nullptr;
        if (posix_memalign(&p, kAlign, total) != 0) {
            p = nullptr;
        }
#endif
        if (p == nullptr) {
            return false;
        }
        hdr_ = ::new (p) ArenaHeader{};
        bytes_ = n;
        return true;
    }

    void bind_callback(const DecoderLimits* in_limits,
                       DecoderLimits& scratch_limits,
                       const DecoderLimits*& out_eff_limits) noexcept {
        if (in_limits == nullptr || in_limits->on_recovered == nullptr || hdr_ == nullptr) {
            out_eff_limits = in_limits;
            return;
        }
        hdr_->user_cb = in_limits->on_recovered;
        hdr_->user_ctx = in_limits->user_context;
        hdr_->cb_depth = 0u;
        hdr_->deferred_free = false;
        scratch_limits = *in_limits;
        scratch_limits.on_recovered = &ArenaHeader::trampoline;
        scratch_limits.user_context = static_cast<void*>(hdr_);
        out_eff_limits = &scratch_limits;
    }

    void release() noexcept {
        if (hdr_ != nullptr) {
            ArenaHeader* h = std::exchange(hdr_, nullptr);
            bytes_ = 0u;
            if (h->cb_depth > 0u) {
                h->deferred_free = true;
            } else {
                ArenaHeader::free_raw(h);
            }
        }
    }

    [[nodiscard]] bool in_callback() const noexcept {
        return hdr_ != nullptr && hdr_->cb_depth > 0u;
    }

    [[nodiscard]] void* data() const noexcept {
        return (hdr_ != nullptr) ? static_cast<void*>(hdr_ + 1) : nullptr;
    }
    [[nodiscard]] size_t size() const noexcept { return bytes_; }

private:
    ArenaHeader* hdr_ = nullptr;
    size_t bytes_ = 0u;
};

}  // namespace detail

class Encoder {
public:
    Encoder() noexcept = default;

    /* Owning RAII constructor: allocates exact 64-byte-aligned workspace internally. */
    explicit Encoder(const StreamParams& params, Isa isa = SERVAL_AUTO) noexcept {
        (void)init(params, isa);
    }

    /* Zero-heap constructor: borrows caller-owned 64-byte-aligned workspace span. */
    Encoder(const StreamParams& params,
            std::span<std::byte> workspace,
            Isa isa = SERVAL_AUTO) noexcept {
        (void)init(params, workspace, isa);
    }

    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    Encoder(Encoder&& other) noexcept
        : arena_(std::move(other.arena_)),
          borrowed_ws_(std::exchange(other.borrowed_ws_, std::span<std::byte>{})),
          handle_(std::exchange(other.handle_, nullptr)),
          status_(std::exchange(other.status_, SERVAL_INVALID)) {}

    Encoder& operator=(Encoder&& other) noexcept {
        if (this != &other) {
            destroy();
            arena_ = std::move(other.arena_);
            borrowed_ws_ = std::exchange(other.borrowed_ws_, std::span<std::byte>{});
            handle_ = std::exchange(other.handle_, nullptr);
            status_ = std::exchange(other.status_, SERVAL_INVALID);
        }
        return *this;
    }

    ~Encoder() noexcept {
        destroy();
    }

    [[nodiscard]] static Status create(const StreamParams& params,
                                       Encoder& out,
                                       Isa isa = SERVAL_AUTO) noexcept {
        return out.init(params, isa);
    }

    [[nodiscard]] Status init(const StreamParams& params, Isa isa = SERVAL_AUTO) noexcept {
        destroy();
        DecoderLimits lim{};
        lim.isa = isa;
        Plan pl{};
        const Status pst = serval_plan(&params, &lim, &pl);
        if (pst != SERVAL_OK) {
            status_ = pst;
            return pst;
        }
        if (!arena_.allocate(pl.encoder_workspace_bytes)) {
            status_ = SERVAL_NO_MEMORY;
            return status_;
        }
        status_ = serval_encoder_create(&params, isa, arena_.data(), arena_.size(), &handle_);
        if (status_ != SERVAL_OK) {
            arena_.release();
        }
        return status_;
    }

    [[nodiscard]] Status init(const StreamParams& params,
                              std::span<std::byte> workspace,
                              Isa isa = SERVAL_AUTO) noexcept {
        destroy();
        status_ = serval_encoder_create(&params, isa, workspace.data(), workspace.size(), &handle_);
        if (status_ == SERVAL_OK) {
            borrowed_ws_ = workspace;
        }
        return status_;
    }

    void destroy() noexcept {
        if (handle_ != nullptr) {
            serval_encoder_destroy(handle_);
            handle_ = nullptr;
        }
        borrowed_ws_ = std::span<std::byte>{};
        arena_.release();
        status_ = SERVAL_INVALID;
    }

    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] serval_encoder_t* raw() const noexcept { return handle_; }

    [[nodiscard]] Status reset(uint64_t epoch = 0u) noexcept {
        return serval_encoder_reset(handle_, epoch);
    }

    [[nodiscard]] Status add_source(std::span<const uint8_t> payload,
                                    Priority priority = SERVAL_HIGH,
                                    uint64_t* out_seq = nullptr) noexcept {
        return serval_encoder_add_source(handle_, payload.data(), payload.size(), priority, out_seq);
    }

    [[nodiscard]] Status emit_repair(std::span<uint8_t> dst, Frame& out_frame) noexcept {
        return serval_encoder_emit_repair(handle_, nullptr, dst.data(), dst.size(), &out_frame);
    }

    [[nodiscard]] Status emit_repair(std::span<uint8_t> dst,
                                     Frame& out_frame,
                                     const Request& request) noexcept {
        return serval_encoder_emit_repair(handle_, &request, dst.data(), dst.size(), &out_frame);
    }

    [[nodiscard]] std::optional<Frame> try_emit_repair(std::span<uint8_t> dst,
                                                       const Request* request = nullptr,
                                                       Status* out_status = nullptr) noexcept {
        if (out_status != nullptr && !dst.empty() &&
            detail::raw_overlaps_obj(dst.data(), dst.size(), out_status, sizeof(Status))) {
            *out_status = SERVAL_INVALID;
            return std::nullopt;
        }
        Frame fr{};
        const Status st = serval_encoder_emit_repair(handle_, request, dst.data(), dst.size(), &fr);
        if (out_status != nullptr) {
            *out_status = st;
        }
        if (st == SERVAL_OK) {
            return fr;
        }
        return std::nullopt;
    }

    [[nodiscard]] Status emit_repair_batch(std::span<const MutSpan> dst_spans,
                                           std::span<Frame> out_frames,
                                           size_t& out_emitted,
                                           const Request* request = nullptr) noexcept {
        if (!out_frames.empty() && out_frames.size() < dst_spans.size()) {
            const void* ws_ptr = (arena_.data() != nullptr) ? arena_.data() : borrowed_ws_.data();
            const size_t ws_len = (arena_.data() != nullptr) ? arena_.size() : borrowed_ws_.size();
            bool aliased =
                detail::raw_overlaps_obj(ws_ptr, ws_len, &out_emitted, sizeof(out_emitted)) ||
                detail::raw_overlaps_obj(request, sizeof(Request), &out_emitted, sizeof(out_emitted)) ||
                detail::raw_overlaps_obj(dst_spans.data(), dst_spans.size_bytes(), &out_emitted, sizeof(out_emitted)) ||
                detail::raw_overlaps_obj(out_frames.data(), out_frames.size_bytes(), &out_emitted, sizeof(out_emitted));
            for (size_t i = 0u; !aliased && i < dst_spans.size(); ++i) {
                aliased = detail::raw_overlaps_obj(
                    dst_spans[i].data, dst_spans[i].bytes, &out_emitted, sizeof(out_emitted));
            }
            if (aliased) {
                return SERVAL_INVALID;
            }
            out_emitted = 0u;
            return (handle_ != nullptr) ? SERVAL_SIZE : SERVAL_INVALID;
        }
        Frame* frames_ptr = out_frames.empty() ? nullptr : out_frames.data();
        return serval_encoder_emit_repair_batch(
            handle_, request, dst_spans.data(), dst_spans.size(), frames_ptr, &out_emitted);
    }

private:
    detail::AlignedArena arena_{};
    std::span<std::byte> borrowed_ws_{};
    serval_encoder_t* handle_ = nullptr;
    Status status_ = SERVAL_INVALID;
};

class Decoder {
public:
    Decoder() noexcept = default;

    /* Owning RAII constructor: allocates exact 64-byte-aligned workspace internally. */
    explicit Decoder(const StreamParams& params) noexcept {
        (void)init(params);
    }

    Decoder(const StreamParams& params, const DecoderLimits& limits) noexcept {
        (void)init(params, &limits);
    }

    /* Zero-heap constructor: borrows caller-owned 64-byte-aligned workspace span. */
    Decoder(const StreamParams& params,
            std::span<std::byte> workspace,
            const DecoderLimits* limits = nullptr) noexcept {
        (void)init(params, workspace, limits);
    }

    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    Decoder(Decoder&& other) noexcept {
        if (!other.is_in_callback()) {
            arena_ = std::move(other.arena_);
            borrowed_ws_ = std::exchange(other.borrowed_ws_, std::span<std::byte>{});
            handle_ = std::exchange(other.handle_, nullptr);
            status_ = std::exchange(other.status_, SERVAL_INVALID);
        }
    }

    Decoder& operator=(Decoder&& other) noexcept {
        if (this != &other && !is_in_callback() && !other.is_in_callback()) {
            destroy_unchecked();
            arena_ = std::move(other.arena_);
            borrowed_ws_ = std::exchange(other.borrowed_ws_, std::span<std::byte>{});
            handle_ = std::exchange(other.handle_, nullptr);
            status_ = std::exchange(other.status_, SERVAL_INVALID);
        }
        return *this;
    }

    ~Decoder() noexcept {
        for (ActiveGuard* g = active_guard_; g != nullptr; g = g->prev) {
            g->destroyed = true;
        }
        active_guard_ = nullptr;
        destroy_unchecked();
    }

    [[nodiscard]] static Status create(const StreamParams& params,
                                       Decoder& out,
                                       const DecoderLimits* limits = nullptr) noexcept {
        return out.init(params, limits);
    }

    [[nodiscard]] Status init(const StreamParams& params,
                              const DecoderLimits* limits = nullptr) noexcept {
        if (is_in_callback()) {
            return SERVAL_INVALID;
        }
        destroy_unchecked();
        Plan pl{};
        const Status pst = serval_plan(&params, limits, &pl);
        if (pst != SERVAL_OK) {
            status_ = pst;
            return pst;
        }
        if (!arena_.allocate(pl.decoder_workspace_bytes)) {
            status_ = SERVAL_NO_MEMORY;
            return status_;
        }
        DecoderLimits wrapped_limits{};
        const DecoderLimits* eff_limits = limits;
        arena_.bind_callback(limits, wrapped_limits, eff_limits);
        status_ = serval_decoder_create(&params, eff_limits, arena_.data(), arena_.size(), &handle_);
        if (status_ != SERVAL_OK) {
            arena_.release();
        }
        return status_;
    }

    [[nodiscard]] Status init(const StreamParams& params,
                              std::span<std::byte> workspace,
                              const DecoderLimits* limits = nullptr) noexcept {
        if (is_in_callback()) {
            return SERVAL_INVALID;
        }
        destroy_unchecked();
        status_ = serval_decoder_create(&params, limits, workspace.data(), workspace.size(), &handle_);
        if (status_ == SERVAL_OK) {
            borrowed_ws_ = workspace;
        }
        return status_;
    }

    void destroy() noexcept {
        if (arena_.data() == nullptr && is_in_callback()) {
            return;
        }
        destroy_unchecked();
    }

    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] serval_decoder_t* raw() const noexcept { return handle_; }

    [[nodiscard]] Status reset(uint64_t epoch = 0u) noexcept {
        if (is_in_callback_fast()) {
            return SERVAL_INVALID;
        }
        return serval_decoder_reset(handle_, epoch);
    }

    [[nodiscard]] Status add_source(uint64_t seq,
                                    std::span<const uint8_t> payload,
                                    Priority priority = SERVAL_HIGH) noexcept {
        if (is_in_callback_fast()) {
            return SERVAL_INVALID;
        }
        ActiveGuard guard(this);
        return serval_decoder_add_source(handle_, seq, payload.data(), payload.size(), priority);
    }

    [[nodiscard]] Status add_repair(std::span<const uint8_t> wire) noexcept {
        if (is_in_callback_fast()) {
            return SERVAL_INVALID;
        }
        ActiveGuard guard(this);
        return serval_decoder_add_repair(handle_, wire.data(), wire.size());
    }

    [[nodiscard]] Status add_repair_batch(std::span<const Span> repairs,
                                          size_t& out_consumed,
                                          std::span<Status> out_statuses = {}) noexcept {
        if (!out_statuses.empty() && out_statuses.size() < repairs.size()) {
            const void* ws_ptr = (arena_.data() != nullptr) ? arena_.data() : borrowed_ws_.data();
            const size_t ws_len = (arena_.data() != nullptr) ? arena_.size() : borrowed_ws_.size();
            bool aliased =
                detail::raw_overlaps_obj(ws_ptr, ws_len, &out_consumed, sizeof(out_consumed)) ||
                detail::raw_overlaps_obj(repairs.data(), repairs.size_bytes(), &out_consumed, sizeof(out_consumed)) ||
                detail::raw_overlaps_obj(out_statuses.data(), out_statuses.size_bytes(), &out_consumed, sizeof(out_consumed));
            for (size_t i = 0u; !aliased && i < repairs.size(); ++i) {
                aliased = detail::raw_overlaps_obj(
                    repairs[i].data, repairs[i].bytes, &out_consumed, sizeof(out_consumed));
            }
            if (aliased) {
                return SERVAL_INVALID;
            }
            out_consumed = 0u;
            return (handle_ != nullptr && !is_in_callback()) ? SERVAL_SIZE : SERVAL_INVALID;
        }
        Status* st_ptr = out_statuses.empty() ? nullptr : out_statuses.data();
        if (is_in_callback_fast()) {
            return serval_decoder_add_repair_batch(
                handle_, repairs.data(), repairs.size(), st_ptr, &out_consumed);
        }
        ActiveGuard guard(this);
        return serval_decoder_add_repair_batch(
            handle_, repairs.data(), repairs.size(), st_ptr, &out_consumed);
    }

    [[nodiscard]] Status peek_recovered(Packet& out_packet) const noexcept {
        return serval_decoder_peek_recovered(handle_, &out_packet);
    }

    [[nodiscard]] std::optional<Packet> peek(Status* out_status = nullptr) const noexcept {
        Packet pkt{};
        const Status st = serval_decoder_peek_recovered(handle_, &pkt);
        if (out_status != nullptr) {
            *out_status = st;
        }
        if (st == SERVAL_OK) {
            return pkt;
        }
        return std::nullopt;
    }

    [[nodiscard]] Status pop_recovered(std::span<uint8_t> dst, Packet& out_packet) noexcept {
        return serval_decoder_pop_recovered(handle_, dst.data(), dst.size(), &out_packet);
    }

    [[nodiscard]] std::optional<Packet> pop(std::span<uint8_t> dst,
                                            Status* out_status = nullptr) noexcept {
        if (out_status != nullptr && !dst.empty() &&
            detail::raw_overlaps_obj(dst.data(), dst.size(), out_status, sizeof(Status))) {
            *out_status = SERVAL_INVALID;
            return std::nullopt;
        }
        Packet pkt{};
        const Status st = serval_decoder_pop_recovered(handle_, dst.data(), dst.size(), &pkt);
        if (out_status != nullptr) {
            *out_status = st;
        }
        if (st == SERVAL_OK) {
            return pkt;
        }
        return std::nullopt;
    }

    [[nodiscard]] Status flush() noexcept {
        if (is_in_callback_fast()) {
            return SERVAL_INVALID;
        }
        ActiveGuard guard(this);
        return serval_decoder_flush(handle_);
    }

    [[nodiscard]] Status stats(Stats& out_stats) const noexcept {
        return serval_decoder_stats(handle_, &out_stats);
    }

private:
    struct ActiveGuard {
        Decoder* dec;
        ActiveGuard* prev;
        bool destroyed = false;

        explicit ActiveGuard(Decoder* d) noexcept : dec(d), prev(d->active_guard_) {
            d->active_guard_ = this;
            ++d->active_depth_;
        }
        ~ActiveGuard() noexcept {
            if (!destroyed) {
                --dec->active_depth_;
                dec->active_guard_ = prev;
            }
        }
    };

    void destroy_unchecked() noexcept {
        if (handle_ != nullptr) {
            serval_decoder_destroy(handle_);
            handle_ = nullptr;
        }
        borrowed_ws_ = std::span<std::byte>{};
        arena_.release();
        status_ = SERVAL_INVALID;
    }

    [[nodiscard]] bool is_in_callback_fast() const noexcept {
        return arena_.in_callback() || active_depth_ > 0u;
    }

    [[nodiscard]] bool is_in_callback() const noexcept {
        if (is_in_callback_fast()) {
            return true;
        }
        if (handle_ != nullptr && arena_.data() == nullptr) {
            // Borrowed workspace: query C core authoritative `dec->in_callback` flag without
            // mutating state or allocating so direct C calls via `dec.raw()` are also guarded.
            size_t probe_consumed = 0u;
            return serval_decoder_add_repair_batch(
                       handle_, nullptr, 0u, nullptr, &probe_consumed) == SERVAL_INVALID;
        }
        return false;
    }

    detail::AlignedArena arena_{};
    std::span<std::byte> borrowed_ws_{};
    serval_decoder_t* handle_ = nullptr;
    Status status_ = SERVAL_INVALID;
    uint32_t active_depth_ = 0u;
    ActiveGuard* active_guard_ = nullptr;
};

}  // namespace serval

#endif /* SERVAL_HPP */
