#ifndef SERVAL_HPP
#define SERVAL_HPP

/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Single zero-exception, zero-RTTI C++20 RAII interface for Serval.
 */

#include "serval/serval.h"

#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <utility>

namespace serval {

using Status   = serval_status_t;
using Isa      = serval_isa_t;
using Priority = serval_priority_t;
using Scope    = serval_scope_t;
using Request  = serval_request_t;
using Frame    = serval_frame_t;
using Packet   = serval_packet_t;
using Stats    = serval_stats_t;
using In       = std::span<const uint8_t>;
using Out      = std::span<uint8_t>;

[[nodiscard]] inline const char* version() noexcept {
    return serval_version();
}

[[nodiscard]] inline const char* status_string(Status s) noexcept {
    return serval_status_string(s);
}

[[nodiscard]] inline Isa active_isa() noexcept {
    return serval_active_isa();
}

[[nodiscard]] inline bool isa_supported(Isa isa) noexcept {
    return serval_isa_supported(isa) != 0;
}

struct Options : serval_options_t {
    Options() noexcept {
        serval_options_default(this);
    }

    [[nodiscard]] Status repair_max_bytes(size_t& out_bytes) const noexcept {
        return serval_repair_max_bytes(this, &out_bytes);
    }

    [[nodiscard]] Status encoder_workspace_bytes(size_t& out_bytes) const noexcept {
        return serval_encoder_workspace_bytes(this, &out_bytes);
    }

    [[nodiscard]] Status decoder_workspace_bytes(size_t& out_bytes) const noexcept {
        return serval_decoder_workspace_bytes(this, &out_bytes);
    }
};

namespace detail {

template <
    typename Handle,
    Status (SERVAL_CALL *WsBytesFn)(const serval_options_t*, size_t*),
    Status (SERVAL_CALL *CreateFn)(const serval_options_t*, void*, size_t, Handle**),
    void   (SERVAL_CALL *DestroyFn)(Handle*),
    Status (SERVAL_CALL *ResetFn)(Handle*, uint64_t),
    Status (SERVAL_CALL *AddSourceFn)(Handle*, uint64_t, Priority, const uint8_t*, size_t)>
class CodecBase {
public:
    CodecBase() noexcept = default;

    explicit CodecBase(const serval_options_t& opts) noexcept {
        size_t need = 0u;
        rc_ = WsBytesFn(&opts, &need);
        if (rc_ != SERVAL_OK) {
            return;
        }
        const size_t alloc_sz = (need == 0u) ? SERVAL_ALIGNMENT_BYTES : need;
        void* mem = ::operator new(
            alloc_sz, std::align_val_t{SERVAL_ALIGNMENT_BYTES}, std::nothrow);
        if (mem == nullptr) {
            rc_ = SERVAL_NO_MEMORY;
            return;
        }
        rc_ = CreateFn(&opts, mem, alloc_sz, &h_);
        if (rc_ != SERVAL_OK) {
            ::operator delete(mem, std::align_val_t{SERVAL_ALIGNMENT_BYTES});
            h_ = nullptr;
            return;
        }
        owned_ws_ = mem;
    }

    CodecBase(const serval_options_t& opts, std::span<std::byte> workspace) noexcept {
        rc_ = CreateFn(&opts, workspace.data(), workspace.size(), &h_);
    }

    ~CodecBase() noexcept {
        close();
    }

    CodecBase(const CodecBase&) = delete;
    CodecBase& operator=(const CodecBase&) = delete;

    CodecBase(CodecBase&& o) noexcept
        : h_(std::exchange(o.h_, nullptr)),
          owned_ws_(std::exchange(o.owned_ws_, nullptr)),
          rc_(std::exchange(o.rc_, SERVAL_INVALID)) {}

    CodecBase& operator=(CodecBase&& o) noexcept {
        if (this != &o) {
            close();
            h_ = std::exchange(o.h_, nullptr);
            owned_ws_ = std::exchange(o.owned_ws_, nullptr);
            rc_ = std::exchange(o.rc_, SERVAL_INVALID);
        }
        return *this;
    }

    void close() noexcept {
        if (h_ != nullptr) {
            DestroyFn(h_);
            h_ = nullptr;
        }
        if (owned_ws_ != nullptr) {
            ::operator delete(owned_ws_, std::align_val_t{SERVAL_ALIGNMENT_BYTES});
            owned_ws_ = nullptr;
        }
        rc_ = SERVAL_INVALID;
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return h_ != nullptr && rc_ == SERVAL_OK;
    }

    [[nodiscard]] Status status() const noexcept {
        return rc_;
    }

    [[nodiscard]] Handle* native_handle() noexcept {
        return h_;
    }

    [[nodiscard]] const Handle* native_handle() const noexcept {
        return h_;
    }

    Status reset(uint64_t epoch = 0u) noexcept {
        return ResetFn(h_, epoch);
    }

    Status add_source(uint64_t seq, In data, Priority priority = SERVAL_HIGH) noexcept {
        return AddSourceFn(h_, seq, priority, data.data(), data.size());
    }

protected:
    Handle* h_ = nullptr;
    void* owned_ws_ = nullptr;
    Status rc_ = SERVAL_INVALID;
};

}  // namespace detail

class Encoder : public detail::CodecBase<
    serval_encoder_t,
    serval_encoder_workspace_bytes,
    serval_encoder_create,
    serval_encoder_destroy,
    serval_encoder_reset,
    serval_encoder_add_source> {
    using Base = detail::CodecBase<
        serval_encoder_t,
        serval_encoder_workspace_bytes,
        serval_encoder_create,
        serval_encoder_destroy,
        serval_encoder_reset,
        serval_encoder_add_source>;
public:
    using Base::Base;

    [[nodiscard]] static Status workspace_bytes(const serval_options_t& opts, size_t& out) noexcept {
        return serval_encoder_workspace_bytes(&opts, &out);
    }

    Status emit_repair(Out dst, Frame& out_frame, Request request = {SERVAL_NORMAL, 0u, 0u}) noexcept {
        return serval_encoder_emit_repair(h_, request, dst.data(), dst.size(), &out_frame);
    }

    Status emit_repair_batch(
        Out dst,
        size_t stride,
        std::span<Frame> out_frames,
        size_t& out_done,
        Request request = {SERVAL_NORMAL, 0u, 0u}) noexcept {
        return serval_encoder_emit_repair_batch(
            h_, request, dst.data(), dst.size(), stride,
            out_frames.data(), out_frames.size(), &out_done);
    }
};

class Decoder : public detail::CodecBase<
    serval_decoder_t,
    serval_decoder_workspace_bytes,
    serval_decoder_create,
    serval_decoder_destroy,
    serval_decoder_reset,
    serval_decoder_add_source> {
    using Base = detail::CodecBase<
        serval_decoder_t,
        serval_decoder_workspace_bytes,
        serval_decoder_create,
        serval_decoder_destroy,
        serval_decoder_reset,
        serval_decoder_add_source>;
public:
    using Base::Base;

    [[nodiscard]] static Status workspace_bytes(const serval_options_t& opts, size_t& out) noexcept {
        return serval_decoder_workspace_bytes(&opts, &out);
    }

    Status add_repair(uint64_t end, In wire) noexcept {
        return serval_decoder_add_repair(h_, end, wire.data(), wire.size());
    }

    Status add_repair_batch(
        In src,
        size_t stride,
        std::span<const Frame> frames,
        size_t& out_done) noexcept {
        return serval_decoder_add_repair_batch(
            h_, src.data(), src.size(), stride,
            frames.data(), frames.size(), &out_done);
    }

    Status pop_recovered(Out dst, Packet& out_packet) noexcept {
        return serval_decoder_pop_recovered(h_, dst.data(), dst.size(), &out_packet);
    }

    Status flush() noexcept {
        return serval_decoder_flush(h_);
    }

    Status stats(Stats& out_stats) const noexcept {
        return serval_decoder_stats(h_, &out_stats);
    }
};

}  // namespace serval

#endif /* SERVAL_HPP */
