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
 *     `DEPENDENT`, `EXPIRED`) indicates the input packet WAS consumed (do not retry). Every
 *     `Status < 0` (`SERVAL_EMPTY`, `SERVAL_DRAIN`, errors) indicates no packet was produced/popped
 *     or the input was NOT consumed (`SERVAL_DRAIN`: drain via `pop_recovered()` and retry, or set
 *     `DecoderLimits::on_recovered` for synchronous callback-scratch delivery).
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
#if defined(_WIN32)
# include <malloc.h>
#endif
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
 * `limits.on_recovered` and `limits.user_context` (compile-time checked via `is_nothrow_invocable`).
 */
template <typename Fn>
inline void bind_recovered_callback(DecoderLimits& limits, Fn& fn) noexcept {
    static_assert(std::is_nothrow_invocable_r_v<void, Fn&, Packet, std::span<const uint8_t>>,
                  "serval::bind_recovered_callback requires a noexcept callable(Packet, span<const uint8_t>)");
    limits.on_recovered = [](void* ctx, Packet pkt, const uint8_t* data) noexcept {
        auto* f = static_cast<Fn*>(ctx);
        const std::span<const uint8_t> sp =
            (data != nullptr && pkt.bytes > 0u)
                ? std::span<const uint8_t>(data, pkt.bytes)
                : std::span<const uint8_t>{};
        (*f)(pkt, sp);
    };
    limits.user_context = static_cast<void*>(std::addressof(fn));
}

[[nodiscard]] inline Status make_plan(const StreamParams& params,
                                      Plan& out_plan,
                                      const DecoderLimits* limits = nullptr) noexcept {
    return serval_plan(&params, limits, &out_plan);
}

namespace detail {

class AlignedArena {
public:
    AlignedArena() noexcept = default;

    AlignedArena(const AlignedArena&) = delete;
    AlignedArena& operator=(const AlignedArena&) = delete;

    AlignedArena(AlignedArena&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0u)) {}

    AlignedArena& operator=(AlignedArena&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = std::exchange(other.ptr_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0u);
        }
        return *this;
    }

    ~AlignedArena() noexcept {
        release();
    }

    [[nodiscard]] bool allocate(size_t bytes) noexcept {
        release();
        const size_t n = ((bytes == 0u ? SERVAL_ALIGNMENT_BYTES : bytes) +
                          (SERVAL_ALIGNMENT_BYTES - 1u)) &
                         ~static_cast<size_t>(SERVAL_ALIGNMENT_BYTES - 1u);
#if defined(_WIN32)
        void* p = _aligned_malloc(n, SERVAL_ALIGNMENT_BYTES);
#else
        void* p = nullptr;
        if (posix_memalign(&p, SERVAL_ALIGNMENT_BYTES, n) != 0) {
            p = nullptr;
        }
#endif
        if (p == nullptr) {
            return false;
        }
        ptr_ = p;
        bytes_ = n;
        return true;
    }

    void release() noexcept {
        if (ptr_ != nullptr) {
#if defined(_WIN32)
            _aligned_free(ptr_);
#else
            std::free(ptr_);
#endif
            ptr_ = nullptr;
            bytes_ = 0u;
        }
    }

    [[nodiscard]] void* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t size() const noexcept { return bytes_; }

private:
    void* ptr_ = nullptr;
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
          handle_(std::exchange(other.handle_, nullptr)),
          status_(std::exchange(other.status_, SERVAL_INVALID)) {}

    Encoder& operator=(Encoder&& other) noexcept {
        if (this != &other) {
            destroy();
            arena_ = std::move(other.arena_);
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
        return status_;
    }

    void destroy() noexcept {
        if (handle_ != nullptr) {
            serval_encoder_destroy(handle_);
            handle_ = nullptr;
        }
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
            out_emitted = 0u;
            return SERVAL_SIZE;
        }
        Frame* frames_ptr = out_frames.empty() ? nullptr : out_frames.data();
        return serval_encoder_emit_repair_batch(
            handle_, request, dst_spans.data(), dst_spans.size(), frames_ptr, &out_emitted);
    }

private:
    detail::AlignedArena arena_{};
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
        if (other.active_depth_ == 0u) {
            arena_ = std::move(other.arena_);
            handle_ = std::exchange(other.handle_, nullptr);
            status_ = std::exchange(other.status_, SERVAL_INVALID);
        }
    }

    Decoder& operator=(Decoder&& other) noexcept {
        if (this != &other && active_depth_ == 0u && other.active_depth_ == 0u) {
            destroy();
            arena_ = std::move(other.arena_);
            handle_ = std::exchange(other.handle_, nullptr);
            status_ = std::exchange(other.status_, SERVAL_INVALID);
        }
        return *this;
    }

    ~Decoder() noexcept {
        destroy();
    }

    [[nodiscard]] static Status create(const StreamParams& params,
                                       Decoder& out,
                                       const DecoderLimits* limits = nullptr) noexcept {
        return out.init(params, limits);
    }

    [[nodiscard]] Status init(const StreamParams& params,
                              const DecoderLimits* limits = nullptr) noexcept {
        if (active_depth_ > 0u) {
            return SERVAL_INVALID;
        }
        destroy();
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
        status_ = serval_decoder_create(&params, limits, arena_.data(), arena_.size(), &handle_);
        if (status_ != SERVAL_OK) {
            arena_.release();
        }
        return status_;
    }

    [[nodiscard]] Status init(const StreamParams& params,
                              std::span<std::byte> workspace,
                              const DecoderLimits* limits = nullptr) noexcept {
        if (active_depth_ > 0u) {
            return SERVAL_INVALID;
        }
        destroy();
        status_ = serval_decoder_create(&params, limits, workspace.data(), workspace.size(), &handle_);
        return status_;
    }

    void destroy() noexcept {
        if (active_depth_ > 0u) {
            pending_destroy_ = true;
            if (handle_ != nullptr) {
                serval_decoder_destroy(handle_);
            }
            return;
        }
        pending_destroy_ = false;
        if (handle_ != nullptr) {
            serval_decoder_destroy(handle_);
            handle_ = nullptr;
        }
        arena_.release();
        status_ = SERVAL_INVALID;
    }

    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] serval_decoder_t* raw() const noexcept { return handle_; }

    [[nodiscard]] Status reset(uint64_t epoch = 0u) noexcept {
        if (active_depth_ > 0u) {
            return SERVAL_INVALID;
        }
        return serval_decoder_reset(handle_, epoch);
    }

    [[nodiscard]] Status add_source(uint64_t seq,
                                    std::span<const uint8_t> payload,
                                    Priority priority = SERVAL_HIGH) noexcept {
        if (active_depth_ > 0u) {
            return SERVAL_INVALID;
        }
        ++active_depth_;
        const Status st = serval_decoder_add_source(handle_, seq, payload.data(), payload.size(), priority);
        --active_depth_;
        if (pending_destroy_ && active_depth_ == 0u) {
            destroy();
        }
        return st;
    }

    [[nodiscard]] Status add_repair(std::span<const uint8_t> wire) noexcept {
        if (active_depth_ > 0u) {
            return SERVAL_INVALID;
        }
        ++active_depth_;
        const Status st = serval_decoder_add_repair(handle_, wire.data(), wire.size());
        --active_depth_;
        if (pending_destroy_ && active_depth_ == 0u) {
            destroy();
        }
        return st;
    }

    [[nodiscard]] Status add_repair_batch(std::span<const Span> repairs,
                                          size_t& out_consumed,
                                          std::span<Status> out_statuses = {}) noexcept {
        if (active_depth_ > 0u) {
            out_consumed = 0u;
            return SERVAL_INVALID;
        }
        if (!out_statuses.empty() && out_statuses.size() < repairs.size()) {
            out_consumed = 0u;
            return SERVAL_SIZE;
        }
        Status* st_ptr = out_statuses.empty() ? nullptr : out_statuses.data();
        ++active_depth_;
        const Status st = serval_decoder_add_repair_batch(
            handle_, repairs.data(), repairs.size(), st_ptr, &out_consumed);
        --active_depth_;
        if (pending_destroy_ && active_depth_ == 0u) {
            destroy();
        }
        return st;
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
        if (active_depth_ > 0u) {
            return SERVAL_INVALID;
        }
        ++active_depth_;
        const Status st = serval_decoder_flush(handle_);
        --active_depth_;
        if (pending_destroy_ && active_depth_ == 0u) {
            destroy();
        }
        return st;
    }

    [[nodiscard]] Status stats(Stats& out_stats) const noexcept {
        return serval_decoder_stats(handle_, &out_stats);
    }

private:
    detail::AlignedArena arena_{};
    serval_decoder_t* handle_ = nullptr;
    Status status_ = SERVAL_INVALID;
    uint32_t active_depth_ = 0u;
    bool pending_destroy_ = false;
};

}  // namespace serval

#endif /* SERVAL_HPP */
