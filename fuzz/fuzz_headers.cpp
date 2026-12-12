// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Mode 1 & Mode 2 wire header parsers & serializers.
// Covers:
//   - Mode 1: legacy 16 B FountainPacketHeader, M1-Var (4..16 B),
//             M1-S4 (4 B), M1-B6 (6 B), M1-B8 (8 B)
//   - Mode 2: legacy 32 B RepairHeader (span & raw-pointer overloads),
//             M2-Var (8..14 B + 0xC0 general escape),
//             StreamCompactFrame (5..14 B + 0xC4..0xFF reserved rejection),
//             M2-R (6/7 B relative across exact 2^18 - 1 / 2^18 boundaries),
//             StreamShortFrame (F1: 0xC4..0xC9 short + M2-Var fallback + 0xCA..0xFF rejection),
//             StreamRelativeFrame (F2: b=15, 2/5/6/7 B + 1001/1011 & 6B-W<=256 rejection)
// Enforces:
//   (a) Canonical round-trip bijection on Status::Ok (byte-for-byte identical,
//       written == consumed, trailing output bytes untouched)
//   (b) Untouched output sentinels on every error return
//   (c) Strict rejection of overlap, short buffers, reserved tags, non-canonical
//       widths, pointer-wrap extents, and out-of-range M2-R intervals

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

#include "serval.hpp"

namespace {

static_assert(std::is_same_v<uint8_t, unsigned char>);

[[noreturn]] void fuzz_fail(const char* expr, int line) noexcept {
    std::fprintf(stderr, "fuzz_headers invariant violation at line %d: %s\n", line, expr);
    std::fflush(stderr);
    std::abort();
}

#define FUZZ_CHECK(cond)                      \
    do {                                      \
        if (!(cond)) {                        \
            fuzz_fail(#cond, __LINE__);       \
        }                                     \
    } while (false)

constexpr size_t kSizeSentinel = static_cast<size_t>(0x5A5A5A5Au);
constexpr uint8_t kBufSentinel = 0xA5u;

serval::FountainPacketHeader make_m1_sentinel() noexcept {
    serval::FountainPacketHeader h{};
    h.block_id = 0x11223344u;
    h.packet_id = 0x55667788u;
    h.k = 0x99AABBCCu;
    h.payload_bytes = 0xDDEEFF00u;
    return h;
}

serval::RepairHeader make_m2_sentinel() noexcept {
    serval::RepairHeader h{};
    h.win_start = 0x1122334455667788ull;
    h.win_end_exclusive = 0x99AABBCCDDEEFF00ull;
    h.repair_seq = 0xCAFEBABE12345678ull;
    h.repair_coord = 0xDEADBEEFu;
    h.flags = 0x5A5Au;
    h.reserved = 0xA5A5u;
    return h;
}

serval::StreamCompactFrame make_frame_sentinel() noexcept {
    serval::StreamCompactFrame f{};
    f.kind = serval::StreamCompactFrame::Kind::Repair;
    f.source_seq = 0xFEDCBA9876543210ull;
    f.repair = make_m2_sentinel();
    return f;
}

serval::StreamShortFrame make_short_frame_sentinel() noexcept {
    serval::StreamShortFrame f{};
    f.kind = serval::StreamShortFrame::Kind::Repair;
    f.source_seq = 0xFEDCBA9876543210ull;
    f.repair = make_m2_sentinel();
    return f;
}

serval::StreamRelativeFrame make_rel_frame_sentinel() noexcept {
    serval::StreamRelativeFrame f{};
    f.kind = serval::StreamRelativeFrame::Kind::Repair;
    f.source_seq = 0xFEDCBA9876543210ull;
    f.repair = make_m2_sentinel();
    return f;
}

bool m1_equal(const serval::FountainPacketHeader& a,
              const serval::FountainPacketHeader& b) noexcept {
    return a.block_id == b.block_id &&
           a.packet_id == b.packet_id &&
           a.k == b.k &&
           a.payload_bytes == b.payload_bytes;
}

bool m2_equal(const serval::RepairHeader& a,
              const serval::RepairHeader& b) noexcept {
    return a.win_start == b.win_start &&
           a.win_end_exclusive == b.win_end_exclusive &&
           a.repair_seq == b.repair_seq &&
           a.repair_coord == b.repair_coord &&
           a.flags == b.flags &&
           a.reserved == b.reserved;
}

bool frame_equal(const serval::StreamCompactFrame& a,
                 const serval::StreamCompactFrame& b) noexcept {
    return a.kind == b.kind &&
           a.source_seq == b.source_seq &&
           m2_equal(a.repair, b.repair);
}

bool short_frame_equal(const serval::StreamShortFrame& a,
                       const serval::StreamShortFrame& b) noexcept {
    return a.kind == b.kind &&
           a.source_seq == b.source_seq &&
           m2_equal(a.repair, b.repair);
}

bool rel_frame_equal(const serval::StreamRelativeFrame& a,
                     const serval::StreamRelativeFrame& b) noexcept {
    return a.kind == b.kind &&
           a.source_seq == b.source_seq &&
           m2_equal(a.repair, b.repair);
}

void check_buf_filled(const uint8_t* p, size_t n, uint8_t val) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        FUZZ_CHECK(p[i] == val);
    }
}

uint32_t consume_interesting_u32(FuzzedDataProvider& fdp) noexcept {
    static constexpr uint32_t kEdges[] = {
        0u,
        1u,
        2u,
        3u,
        4u,
        255u,
        256u,
        257u,
        32767u,
        32768u,
        65535u,
        65536u,
        65537u,
        0x7FFFFFu,
        0x800000u,
        0xFFFFFFu,
        0x1000000u,
        serval::kMaxDomainSize - 2u,
        serval::kMaxDomainSize - 1u,
        serval::kMaxDomainSize,
        0xFFFFFFFCu,
        0xFFFFFFFDu,
        0xFFFFFFFEu,
        0xFFFFFFFFu,
    };
    if (fdp.ConsumeBool()) {
        return fdp.PickValueInArray(kEdges);
    }
    return fdp.ConsumeIntegral<uint32_t>();
}

uint64_t consume_interesting_u64(FuzzedDataProvider& fdp) noexcept {
    static constexpr uint64_t kEdges[] = {
        0ull,
        1ull,
        15ull,
        16ull,
        16384ull,
        16385ull,
        32767ull,
        32768ull,
        262143ull,
        262144ull,
        262145ull,
        (uint64_t{1u} << 32u) - 1ull,
        (uint64_t{1u} << 32u),
        (uint64_t{1u} << 48u) - 1ull,
        (uint64_t{1u} << 48u),
        serval::kStreamMaxSequence - 1ull,
        serval::kStreamMaxSequence,
        serval::kStreamMaxSequence + 1ull,
        std::numeric_limits<uint64_t>::max() - serval::kStreamMaxWindow,
        std::numeric_limits<uint64_t>::max() - 1ull,
        std::numeric_limits<uint64_t>::max(),
    };
    if (fdp.ConsumeBool()) {
        return fdp.PickValueInArray(kEdges);
    }
    return fdp.ConsumeIntegral<uint64_t>();
}

// ----------------------------------------------------------------------------
// 1. Raw Untrusted Byte Parsing Across ALL Mode 1 & Mode 2 Parsers
// ----------------------------------------------------------------------------
void fuzz_raw_parsers(serval::ConstByteSpan raw,
                      uint32_t session_blk,
                      uint32_t session_k,
                      uint32_t session_s,
                      uint64_t min_ws,
                      uint64_t max_ws) noexcept {
    using namespace serval;

    // --- Mode 1: Legacy 16 B ---
    {
        const FountainPacketHeader sentinel = make_m1_sentinel();
        FountainPacketHeader h = sentinel;
        const bool ok = FountainPacketHeader::deserialize(raw, h);
        if (raw.size() < FountainPacketHeader::kEncodedBytes) {
            FUZZ_CHECK(!ok);
            FUZZ_CHECK(m1_equal(h, sentinel));
        } else {
            FUZZ_CHECK(ok);
            uint8_t rebuf[FountainPacketHeader::kEncodedBytes];
            h.serialize(rebuf);
            FUZZ_CHECK(std::memcmp(rebuf, raw.data(), FountainPacketHeader::kEncodedBytes) == 0);

            FountainPacketHeader mk{};
            const bool mk_ok = FountainPacketHeader::make(
                h.block_id, h.packet_id, h.k, static_cast<size_t>(h.payload_bytes), mk);
            if constexpr (sizeof(size_t) >= 8u) {
                FUZZ_CHECK(mk_ok == h.validate());
            } else if (h.payload_bytes <= 0xFFFFFFFCu) {
                FUZZ_CHECK(mk_ok == h.validate());
            }
            if (mk_ok) {
                FUZZ_CHECK(m1_equal(mk, h));
            }
            const bool wire_ok =
                (h.k > 0u && h.k <= FountainEncoder::kMaxK &&
                 h.payload_bytes > 0u &&
                 FountainEncoder::packet_wire_bytes(h.payload_bytes, h.k, h.packet_id) != 0u);
            FUZZ_CHECK(h.validate() == wire_ok);
        }
    }

    // --- Mode 1: M1-Var Compact ---
    {
        const FountainPacketHeader sentinel = make_m1_sentinel();
        FountainPacketHeader h = sentinel;
        size_t consumed = kSizeSentinel;
        const Status st = FountainPacketHeader::deserialize_compact(raw, h, consumed);

        if (raw.data() == nullptr) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        } else if (raw.size() < FountainPacketHeader::kMinCompactBytes) {
            FUZZ_CHECK(st == Status::InvalidSize);
        } else {
            const size_t tag_sz = FountainPacketHeader::compact_encoded_size_from_tag(raw[0]);
            if (tag_sz == 0u) {
                FUZZ_CHECK(st == Status::InvalidArgument);
            } else if (raw.size() < tag_sz) {
                FUZZ_CHECK(st == Status::InvalidSize);
            }
        }

        if (st == Status::Ok) {
            FUZZ_CHECK(h.validate());
            FUZZ_CHECK(consumed >= FountainPacketHeader::kMinCompactBytes);
            FUZZ_CHECK(consumed <= FountainPacketHeader::kMaxCompactBytes);
            FUZZ_CHECK(consumed <= raw.size());
            FUZZ_CHECK(consumed == FountainPacketHeader::compact_encoded_size_from_tag(raw[0]));
            FUZZ_CHECK(consumed == h.compact_serialized_size());

            std::array<uint8_t, FountainPacketHeader::kMaxCompactBytes + 4u> rebuf{};
            rebuf.fill(kBufSentinel);
            size_t written = kSizeSentinel;
            FUZZ_CHECK(h.serialize_compact(ByteSpan{rebuf.data(), rebuf.size()}, written) == Status::Ok);
            FUZZ_CHECK(written == consumed);
            FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), consumed) == 0);
            check_buf_filled(rebuf.data() + written, rebuf.size() - written, kBufSentinel);

            // Truncated serialize must fail with InvalidSize and leave outputs untouched.
            std::array<uint8_t, FountainPacketHeader::kMaxCompactBytes> short_buf{};
            short_buf.fill(kBufSentinel);
            size_t short_written = kSizeSentinel;
            FUZZ_CHECK(h.serialize_compact(ByteSpan{short_buf.data(), written - 1u}, short_written) ==
                       Status::InvalidSize);
            check_buf_filled(short_buf.data(), short_buf.size(), kBufSentinel);
            FUZZ_CHECK(short_written == kSizeSentinel);

            // Truncated deserialize must fail with InvalidSize and leave sentinels untouched.
            FountainPacketHeader h2 = sentinel;
            size_t c2 = kSizeSentinel;
            FUZZ_CHECK(FountainPacketHeader::deserialize_compact(raw.first(consumed - 1u), h2, c2) ==
                       Status::InvalidSize);
            FUZZ_CHECK(m1_equal(h2, sentinel));
            FUZZ_CHECK(c2 == kSizeSentinel);
        } else {
            FUZZ_CHECK(m1_equal(h, sentinel));
            FUZZ_CHECK(consumed == kSizeSentinel);
        }
    }

    // --- Mode 1: Session Profiles (M1-S4 / M1-B6 / M1-B8) ---
    {
        const FountainPacketHeader sentinel = make_m1_sentinel();
        FountainPacketHeader h = sentinel;
        const Status s4 = FountainPacketHeader::deserialize_session_id4(
            raw, session_blk, session_k, session_s, h);
        if (s4 == Status::Ok) {
            FUZZ_CHECK(raw.size() >= FountainPacketHeader::kSessionId4Bytes);
            FUZZ_CHECK(h.validate());
            FUZZ_CHECK(h.block_id == session_blk && h.k == session_k && h.payload_bytes == session_s);
            std::array<uint8_t, 8u> rebuf{};
            rebuf.fill(kBufSentinel);
            FUZZ_CHECK(h.serialize_session_id4(ByteSpan{rebuf.data(), rebuf.size()}) == Status::Ok);
            FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), FountainPacketHeader::kSessionId4Bytes) == 0);
            check_buf_filled(rebuf.data() + 4u, 4u, kBufSentinel);
        } else {
            FUZZ_CHECK(m1_equal(h, sentinel));
        }

        h = sentinel;
        const Status s6 = FountainPacketHeader::deserialize_session_blk16_id4(
            raw, session_k, session_s, h);
        if (s6 == Status::Ok) {
            FUZZ_CHECK(raw.size() >= FountainPacketHeader::kSessionBlk16Id4Bytes);
            FUZZ_CHECK(h.validate());
            FUZZ_CHECK(h.block_id <= 0xFFFFu && h.k == session_k && h.payload_bytes == session_s);
            std::array<uint8_t, 8u> rebuf{};
            rebuf.fill(kBufSentinel);
            FUZZ_CHECK(h.serialize_session_blk16_id4(ByteSpan{rebuf.data(), rebuf.size()}) == Status::Ok);
            FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), FountainPacketHeader::kSessionBlk16Id4Bytes) == 0);
            check_buf_filled(rebuf.data() + 6u, 2u, kBufSentinel);
        } else {
            FUZZ_CHECK(m1_equal(h, sentinel));
        }

        h = sentinel;
        const Status s8 = FountainPacketHeader::deserialize_session_blk32_id4(
            raw, session_k, session_s, h);
        if (s8 == Status::Ok) {
            FUZZ_CHECK(raw.size() >= FountainPacketHeader::kSessionBlk32Id4Bytes);
            FUZZ_CHECK(h.validate());
            FUZZ_CHECK(h.k == session_k && h.payload_bytes == session_s);
            std::array<uint8_t, 12u> rebuf{};
            rebuf.fill(kBufSentinel);
            FUZZ_CHECK(h.serialize_session_blk32_id4(ByteSpan{rebuf.data(), rebuf.size()}) == Status::Ok);
            FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), FountainPacketHeader::kSessionBlk32Id4Bytes) == 0);
            check_buf_filled(rebuf.data() + 8u, 4u, kBufSentinel);
        } else {
            FUZZ_CHECK(m1_equal(h, sentinel));
        }
    }

    // --- Mode 2: Legacy 32 B RepairHeader (span & raw-pointer overloads) ---
    {
        const RepairHeader sentinel = make_m2_sentinel();
        RepairHeader rh = sentinel;
        const Status st = RepairHeader::deserialize(raw, rh);
        if (raw.data() == nullptr) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        } else if (raw.size() < RepairHeader::kEncodedBytes) {
            FUZZ_CHECK(st == Status::InvalidSize);
        }
        if (st == Status::Ok) {
            FUZZ_CHECK(rh.validate());
            std::array<uint8_t, RepairHeader::kEncodedBytes + 4u> rebuf{};
            rebuf.fill(kBufSentinel);
            FUZZ_CHECK(rh.serialize(ByteSpan{rebuf.data(), rebuf.size()}) == Status::Ok);
            FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), RepairHeader::kEncodedBytes) == 0);
            check_buf_filled(rebuf.data() + RepairHeader::kEncodedBytes, 4u, kBufSentinel);

            // Raw pointer overload parity (valid case).
            RepairHeader rh_ptr = sentinel;
            const uint8_t* raw_ptr = raw.data();
            FUZZ_CHECK(RepairHeader::deserialize(raw_ptr, rh_ptr) == Status::Ok);
            FUZZ_CHECK(m2_equal(rh_ptr, rh));

            std::array<uint8_t, RepairHeader::kEncodedBytes> short_buf{};
            short_buf.fill(kBufSentinel);
            FUZZ_CHECK(rh.serialize(ByteSpan{short_buf.data(), RepairHeader::kEncodedBytes - 1u}) ==
                       Status::InvalidSize);
            check_buf_filled(short_buf.data(), short_buf.size(), kBufSentinel);
        } else {
            FUZZ_CHECK(m2_equal(rh, sentinel));
            // Raw pointer overload parity on error cases too whenever >= 32 bytes are readable.
            if (raw.data() != nullptr && raw.size() >= RepairHeader::kEncodedBytes) {
                RepairHeader rh_ptr = sentinel;
                FUZZ_CHECK(RepairHeader::deserialize(raw.data(), rh_ptr) == st);
                FUZZ_CHECK(m2_equal(rh_ptr, sentinel));
            }
        }
    }

    // --- Mode 2: M2-Var RepairHeader::deserialize_compact ---
    {
        const RepairHeader sentinel = make_m2_sentinel();
        RepairHeader rh = sentinel;
        size_t consumed = kSizeSentinel;
        const Status st = RepairHeader::deserialize_compact(raw, rh, consumed);
        if (raw.data() == nullptr) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        } else if (raw.empty()) {
            FUZZ_CHECK(st == Status::InvalidSize);
        } else if (raw[0] >= 0xC1u) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        }
        if (st == Status::Ok) {
            FUZZ_CHECK(rh.validate());
            FUZZ_CHECK(rh.repair_seq == 0u);
            FUZZ_CHECK(consumed >= RepairHeader::kMinCompactBytes);
            FUZZ_CHECK(consumed <= RepairHeader::kMaxCompactBytes);
            FUZZ_CHECK(consumed <= raw.size());
            FUZZ_CHECK(consumed == rh.compact_serialized_size());
            FUZZ_CHECK(StreamCompactFrame::encoded_size_from_prefix(raw.first(consumed)) == consumed);

            std::array<uint8_t, RepairHeader::kMaxCompactBytes + 4u> rebuf{};
            rebuf.fill(kBufSentinel);
            size_t written = kSizeSentinel;
            FUZZ_CHECK(rh.serialize_compact(ByteSpan{rebuf.data(), rebuf.size()}, written) == Status::Ok);
            FUZZ_CHECK(written == consumed);
            FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), consumed) == 0);
            check_buf_filled(rebuf.data() + written, rebuf.size() - written, kBufSentinel);

            // Truncated deserialize must return InvalidSize and leave sentinels untouched.
            RepairHeader rh2 = sentinel;
            size_t c2 = kSizeSentinel;
            FUZZ_CHECK(RepairHeader::deserialize_compact(raw.first(consumed - 1u), rh2, c2) ==
                       Status::InvalidSize);
            FUZZ_CHECK(m2_equal(rh2, sentinel));
            FUZZ_CHECK(c2 == kSizeSentinel);
        } else {
            FUZZ_CHECK(m2_equal(rh, sentinel));
            FUZZ_CHECK(consumed == kSizeSentinel);
        }
    }

    // --- Mode 2: StreamCompactFrame::deserialize + encoded_size_from_prefix ---
    {
        // Sweep every prefix slice up to 15 bytes to verify zero OOB reads.
        const size_t max_pref = (raw.size() < 15u) ? raw.size() : 15u;
        for (size_t plen = 0u; plen <= max_pref; ++plen) {
            const size_t psz = StreamCompactFrame::encoded_size_from_prefix(raw.first(plen));
            FUZZ_CHECK(psz == 0u ||
                       (psz >= StreamCompactFrame::kMinBytes && psz <= StreamCompactFrame::kMaxBytes));
        }

        const StreamCompactFrame sentinel = make_frame_sentinel();
        StreamCompactFrame frame = sentinel;
        size_t consumed = kSizeSentinel;
        const Status st = StreamCompactFrame::deserialize(raw, frame, consumed);
        if (raw.data() != nullptr && !raw.empty() && raw[0] >= 0xC4u) {
            FUZZ_CHECK(st == Status::InvalidArgument);
            FUZZ_CHECK(StreamCompactFrame::encoded_size_from_prefix(raw) == 0u);
        }
        if (st == Status::Ok) {
            FUZZ_CHECK(consumed >= StreamCompactFrame::kMinBytes);
            FUZZ_CHECK(consumed <= StreamCompactFrame::kMaxBytes);
            FUZZ_CHECK(consumed <= raw.size());
            FUZZ_CHECK(StreamCompactFrame::encoded_size_from_prefix(raw) == consumed);

            std::array<uint8_t, StreamCompactFrame::kMaxBytes + 4u> rebuf{};
            rebuf.fill(kBufSentinel);
            size_t written = kSizeSentinel;
            if (frame.kind == StreamCompactFrame::Kind::Source) {
                FUZZ_CHECK(frame.source_seq <= kStreamMaxSequence);
                FUZZ_CHECK(StreamCompactFrame::source_serialized_size(frame.source_seq) == consumed);
                FUZZ_CHECK(m2_equal(frame.repair, RepairHeader{}));
                FUZZ_CHECK(StreamCompactFrame::serialize_source(
                               frame.source_seq, ByteSpan{rebuf.data(), rebuf.size()}, written) ==
                           Status::Ok);
                FUZZ_CHECK(written == consumed);
                FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), consumed) == 0);

                // Source tags 0xC1..0xC3 MUST be rejected by RepairHeader::deserialize_compact.
                RepairHeader rh = make_m2_sentinel();
                size_t rc = kSizeSentinel;
                FUZZ_CHECK(RepairHeader::deserialize_compact(raw, rh, rc) == Status::InvalidArgument);
                FUZZ_CHECK(m2_equal(rh, make_m2_sentinel()));
                FUZZ_CHECK(rc == kSizeSentinel);
            } else {
                FUZZ_CHECK(frame.kind == StreamCompactFrame::Kind::Repair);
                FUZZ_CHECK(frame.source_seq == 0u);
                FUZZ_CHECK(frame.repair.validate());
                FUZZ_CHECK(frame.repair.repair_seq == 0u);
                FUZZ_CHECK(StreamCompactFrame::serialize_repair(
                               frame.repair, ByteSpan{rebuf.data(), rebuf.size()}, written) ==
                           Status::Ok);
                FUZZ_CHECK(written == consumed);
                FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), consumed) == 0);

                // Must match RepairHeader::deserialize_compact 1:1.
                RepairHeader rh = make_m2_sentinel();
                size_t rc = kSizeSentinel;
                FUZZ_CHECK(RepairHeader::deserialize_compact(raw, rh, rc) == Status::Ok);
                FUZZ_CHECK(rc == consumed);
                FUZZ_CHECK(m2_equal(rh, frame.repair));
            }
            check_buf_filled(rebuf.data() + written, rebuf.size() - written, kBufSentinel);
        } else {
            FUZZ_CHECK(frame_equal(frame, sentinel));
            FUZZ_CHECK(consumed == kSizeSentinel);
        }
    }

    // --- Mode 2: M2-R Relative Header ---
    {
        const RepairHeader sentinel = make_m2_sentinel();
        RepairHeader rh = sentinel;
        size_t consumed = kSizeSentinel;
        const Status st = RepairHeader::deserialize_relative(raw, min_ws, max_ws, rh, consumed);
        const bool bad_interval =
            (max_ws < min_ws) || ((max_ws - min_ws) >= RepairHeader::kRelativeMaxSpan);
        if (raw.data() == nullptr) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        } else if (bad_interval && raw.size() >= RepairHeader::kRelativeGf32Bytes) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        }
        if (st == Status::Ok) {
            FUZZ_CHECK(!bad_interval);
            FUZZ_CHECK(rh.is_canonical_anchored_repair());
            FUZZ_CHECK(rh.repair_seq == 0u);
            FUZZ_CHECK(rh.win_start >= min_ws && rh.win_start <= max_ws);
            FUZZ_CHECK(consumed == rh.relative_serialized_size());
            FUZZ_CHECK(consumed <= raw.size());

            std::array<uint8_t, RepairHeader::kRelativeGf32Bytes + 4u> rebuf{};
            rebuf.fill(kBufSentinel);
            size_t written = kSizeSentinel;
            FUZZ_CHECK(rh.serialize_relative(ByteSpan{rebuf.data(), rebuf.size()}, written) ==
                       Status::Ok);
            FUZZ_CHECK(written == consumed);
            FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), consumed) == 0);
            check_buf_filled(rebuf.data() + written, rebuf.size() - written, kBufSentinel);

            // Truncated relative decode must fail with InvalidSize and preserve sentinels.
            RepairHeader rh2 = sentinel;
            size_t c2 = kSizeSentinel;
            FUZZ_CHECK(RepairHeader::deserialize_relative(
                           raw.first(consumed - 1u), min_ws, max_ws, rh2, c2) ==
                       Status::InvalidSize);
            FUZZ_CHECK(m2_equal(rh2, sentinel));
            FUZZ_CHECK(c2 == kSizeSentinel);
        } else {
            FUZZ_CHECK(m2_equal(rh, sentinel));
            FUZZ_CHECK(consumed == kSizeSentinel);
        }
    }

    // --- Mode 2: F1 StreamShortFrame::deserialize + encoded_size_from_prefix ---
    {
        const size_t max_pref = (raw.size() < 15u) ? raw.size() : 15u;
        for (size_t plen = 0u; plen <= max_pref; ++plen) {
            const size_t psz = StreamShortFrame::encoded_size_from_prefix(raw.first(plen));
            FUZZ_CHECK(psz == 0u ||
                       (psz >= StreamShortFrame::kMinBytes && psz <= StreamShortFrame::kMaxBytes));
        }

        const StreamShortFrame sentinel = make_short_frame_sentinel();
        StreamShortFrame sf = sentinel;
        size_t consumed = kSizeSentinel;
        const Status st = StreamShortFrame::deserialize(raw, sf, consumed);
        if (raw.data() == nullptr) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        } else if (raw.empty()) {
            FUZZ_CHECK(st == Status::InvalidSize);
        } else if (raw[0] >= 0xCAu) {
            FUZZ_CHECK(st == Status::InvalidArgument);
            FUZZ_CHECK(StreamShortFrame::encoded_size_from_prefix(raw) == 0u);
        } else if (raw[0] == 0xC0u && raw.size() < 11u) {
            FUZZ_CHECK(StreamShortFrame::encoded_size_from_prefix(raw) == 0u);
            FUZZ_CHECK(st == Status::InvalidSize);
        }
        if (st == Status::Ok) {
            FUZZ_CHECK(consumed >= StreamShortFrame::kMinBytes &&
                       consumed <= StreamShortFrame::kMaxBytes &&
                       consumed <= raw.size());
            FUZZ_CHECK(StreamShortFrame::encoded_size_from_prefix(raw) == consumed);

            std::array<uint8_t, StreamShortFrame::kMaxBytes + 4u> rebuf{};
            rebuf.fill(kBufSentinel);
            size_t written = kSizeSentinel;
            if (sf.kind == StreamShortFrame::Kind::Source) {
                FUZZ_CHECK(sf.source_seq <= kStreamMaxSequence);
                FUZZ_CHECK(StreamShortFrame::source_serialized_size(sf.source_seq) == consumed);
                FUZZ_CHECK(m2_equal(sf.repair, RepairHeader{}));
                FUZZ_CHECK(StreamShortFrame::serialize_source(
                               sf.source_seq, ByteSpan{rebuf.data(), rebuf.size()}, written) ==
                           Status::Ok);
                FUZZ_CHECK(written == consumed);
                FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), consumed) == 0);
            } else {
                FUZZ_CHECK(sf.kind == StreamShortFrame::Kind::Repair);
                FUZZ_CHECK(sf.source_seq == 0u);
                FUZZ_CHECK(sf.repair.validate() && sf.repair.repair_seq == 0u);
                FUZZ_CHECK(StreamShortFrame::repair_serialized_size(sf.repair) == consumed);
                FUZZ_CHECK(StreamShortFrame::serialize_repair(
                               sf.repair, ByteSpan{rebuf.data(), rebuf.size()}, written) ==
                           Status::Ok);
                FUZZ_CHECK(written == consumed);
                FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), consumed) == 0);
                if (StreamShortFrame::is_short_repair(sf.repair)) {
                    FUZZ_CHECK(raw[0] >= 0xC7u && raw[0] <= 0xC9u);
                    // Canonical non-fallback check: M2-Var encoding of this short repair MUST be rejected!
                    std::array<uint8_t, RepairHeader::kMaxCompactBytes> m2v{};
                    size_t m2w = 0u;
                    FUZZ_CHECK(sf.repair.serialize_compact(ByteSpan{m2v.data(), m2v.size()}, m2w) ==
                               Status::Ok);
                    StreamShortFrame rej = sentinel;
                    size_t rc = kSizeSentinel;
                    FUZZ_CHECK(StreamShortFrame::deserialize(ConstByteSpan{m2v.data(), m2w}, rej, rc) ==
                               Status::InvalidArgument);
                    FUZZ_CHECK(short_frame_equal(rej, sentinel) && rc == kSizeSentinel);
                } else {
                    FUZZ_CHECK(raw[0] <= 0xC0u);
                    RepairHeader rh = make_m2_sentinel();
                    size_t rc = kSizeSentinel;
                    FUZZ_CHECK(RepairHeader::deserialize_compact(raw, rh, rc) == Status::Ok);
                    FUZZ_CHECK(rc == consumed && m2_equal(rh, sf.repair));
                }
            }
            check_buf_filled(rebuf.data() + written, rebuf.size() - written, kBufSentinel);

            // Truncated deserialize must fail with InvalidSize and preserve sentinels.
            StreamShortFrame sf2 = sentinel;
            size_t c2 = kSizeSentinel;
            FUZZ_CHECK(StreamShortFrame::deserialize(raw.first(consumed - 1u), sf2, c2) ==
                       Status::InvalidSize);
            FUZZ_CHECK(short_frame_equal(sf2, sentinel) && c2 == kSizeSentinel);
        } else {
            FUZZ_CHECK(short_frame_equal(sf, sentinel));
            FUZZ_CHECK(consumed == kSizeSentinel);
        }
    }

    // --- Mode 2: F2 StreamRelativeFrame::deserialize + 1-byte encoded_size_from_prefix ---
    {
        const size_t max_pref = (raw.size() < 8u) ? raw.size() : 8u;
        for (size_t plen = 0u; plen <= max_pref; ++plen) {
            const size_t psz = StreamRelativeFrame::encoded_size_from_prefix(raw.first(plen));
            FUZZ_CHECK(psz == 0u || psz == 2u || psz == 5u || psz == 6u || psz == 7u);
            if (plen >= 1u) {
                FUZZ_CHECK(psz == StreamRelativeFrame::encoded_size_from_prefix(raw.first(1u)));
            }
        }

        const StreamRelativeFrame sentinel = make_rel_frame_sentinel();
        StreamRelativeFrame rf = sentinel;
        size_t consumed = kSizeSentinel;
        const Status st = StreamRelativeFrame::deserialize(raw, min_ws, max_ws, rf, consumed);
        const bool bad_interval =
            (max_ws < min_ws) || ((max_ws - min_ws) >= StreamRelativeFrame::kMaxSpan);
        const size_t pref_sz = StreamRelativeFrame::encoded_size_from_prefix(raw);
        if (raw.data() == nullptr) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        } else if (raw.empty()) {
            FUZZ_CHECK(st == Status::InvalidSize);
        } else if ((raw[0] & 0xF0u) == 0x90u || (raw[0] & 0xF0u) == 0xB0u) {
            FUZZ_CHECK(pref_sz == 0u && st == Status::InvalidArgument);
        } else if (raw.size() < pref_sz) {
            FUZZ_CHECK(st == Status::InvalidSize);
        } else if (bad_interval) {
            FUZZ_CHECK(st == Status::InvalidArgument);
        } else {
            // Exact Status::InvalidArgument check when 15-bit residue falls outside [min_ws, max_ws]!
            const uint32_t min_mod = static_cast<uint32_t>(min_ws & kStreamSourceCoordMask);
            const uint64_t span = max_ws - min_ws;
            uint32_t r15 = 0u;
            if (pref_sz == StreamRelativeFrame::kSourceBytes) {
                r15 = (static_cast<uint32_t>(raw[0] & 0x7Fu) << 8u) | static_cast<uint32_t>(raw[1]);
            } else if (pref_sz == StreamRelativeFrame::kTinyRepairBytes) {
                r15 = (static_cast<uint32_t>(raw[0] & 0x3Fu) << 9u) |
                      (static_cast<uint32_t>(raw[1]) << 1u) |
                      (static_cast<uint32_t>(raw[2]) >> 7u);
            } else {
                r15 = (static_cast<uint32_t>(raw[0] & 0x0Fu) << 11u) |
                      (static_cast<uint32_t>(raw[1]) << 3u) |
                      (static_cast<uint32_t>(raw[2]) >> 5u);
            }
            const uint32_t delta = (r15 - min_mod) & kStreamSourceCoordMask;
            if (static_cast<uint64_t>(delta) > span) {
                FUZZ_CHECK(st == Status::InvalidArgument);
            }
        }
        if (st == Status::Ok) {
            FUZZ_CHECK(!bad_interval && consumed == pref_sz && consumed <= raw.size());
            std::array<uint8_t, StreamRelativeFrame::kMaxBytes + 4u> rebuf{};
            rebuf.fill(kBufSentinel);
            size_t written = kSizeSentinel;
            if (rf.kind == StreamRelativeFrame::Kind::Source) {
                FUZZ_CHECK(consumed == StreamRelativeFrame::kSourceBytes);
                FUZZ_CHECK(rf.source_seq >= min_ws && rf.source_seq <= max_ws &&
                           rf.source_seq <= kStreamMaxSequence);
                FUZZ_CHECK(m2_equal(rf.repair, RepairHeader{}));
                FUZZ_CHECK(StreamRelativeFrame::serialize_source(
                               rf.source_seq, ByteSpan{rebuf.data(), rebuf.size()}, written) ==
                           Status::Ok);
            } else {
                FUZZ_CHECK(rf.kind == StreamRelativeFrame::Kind::Repair);
                FUZZ_CHECK(rf.source_seq == 0u);
                FUZZ_CHECK(rf.repair.is_canonical_anchored_repair() && rf.repair.repair_seq == 0u);
                FUZZ_CHECK(rf.repair.win_start >= min_ws && rf.repair.win_start <= max_ws);
                FUZZ_CHECK(consumed == StreamRelativeFrame::repair_serialized_size(rf.repair));
                if (consumed == StreamRelativeFrame::kFullGf16Bytes) {
                    FUZZ_CHECK((rf.repair.win_end_exclusive - rf.repair.win_start) >
                               StreamRelativeFrame::kTinyRepairMaxWindow);
                }
                FUZZ_CHECK(StreamRelativeFrame::serialize_repair(
                               rf.repair, ByteSpan{rebuf.data(), rebuf.size()}, written) ==
                           Status::Ok);
            }
            FUZZ_CHECK(written == consumed);
            FUZZ_CHECK(std::memcmp(rebuf.data(), raw.data(), consumed) == 0);
            check_buf_filled(rebuf.data() + written, rebuf.size() - written, kBufSentinel);

            StreamRelativeFrame rf2 = sentinel;
            size_t c2 = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::deserialize(
                           raw.first(consumed - 1u), min_ws, max_ws, rf2, c2) == Status::InvalidSize);
            FUZZ_CHECK(rel_frame_equal(rf2, sentinel) && c2 == kSizeSentinel);
        } else {
            FUZZ_CHECK(rel_frame_equal(rf, sentinel));
            FUZZ_CHECK(consumed == kSizeSentinel);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Structured Mode 1 Header Round-Trip & Overlap/Null Checks
// ----------------------------------------------------------------------------
void fuzz_structured_mode1(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    FountainPacketHeader h{};
    h.block_id = consume_interesting_u32(fdp);
    h.k = consume_interesting_u32(fdp);
    h.packet_id = consume_interesting_u32(fdp);
    h.payload_bytes = consume_interesting_u32(fdp);

    const bool valid = h.validate();
    const size_t csz = h.compact_serialized_size();
    FUZZ_CHECK((csz != 0u) == valid);

    std::array<uint8_t, 20u> buf{};
    buf.fill(kBufSentinel);
    size_t written = kSizeSentinel;
    const Status st = h.serialize_compact(ByteSpan{buf.data(), buf.size()}, written);
    if (valid) {
        FUZZ_CHECK(st == Status::Ok);
        FUZZ_CHECK(written == csz);
        FUZZ_CHECK(written >= FountainPacketHeader::kMinCompactBytes &&
                   written <= FountainPacketHeader::kMaxCompactBytes);
        FUZZ_CHECK(FountainPacketHeader::compact_encoded_size_from_tag(buf[0]) == written);

        FountainPacketHeader out = make_m1_sentinel();
        size_t consumed = kSizeSentinel;
        FUZZ_CHECK(FountainPacketHeader::deserialize_compact(
                       ConstByteSpan{buf.data(), buf.size()}, out, consumed) == Status::Ok);
        FUZZ_CHECK(consumed == written);
        FUZZ_CHECK(m1_equal(out, h));

        // Overlap rejection (placement-constructed inside a real C++20 byte array — zero UB!).
        alignas(FountainPacketHeader) uint8_t raw_h[sizeof(FountainPacketHeader)]{};
        auto* ph = new (raw_h) FountainPacketHeader(h);
        size_t w_ov = kSizeSentinel;
        FUZZ_CHECK(ph->serialize_compact(ByteSpan{raw_h, sizeof(raw_h)}, w_ov) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(w_ov == kSizeSentinel);
        FUZZ_CHECK(m1_equal(*ph, h));
        ph->~FountainPacketHeader();

        // Session round-trips.
        std::array<uint8_t, 12u> sbuf{};
        sbuf.fill(kBufSentinel);
        FUZZ_CHECK(h.serialize_session_id4(ByteSpan{sbuf.data(), sbuf.size()}) == Status::Ok);
        FountainPacketHeader s_out = make_m1_sentinel();
        FUZZ_CHECK(FountainPacketHeader::deserialize_session_id4(
                       ConstByteSpan{sbuf.data(), 4u}, h.block_id, h.k, h.payload_bytes, s_out) ==
                   Status::Ok);
        FUZZ_CHECK(m1_equal(s_out, h));

        sbuf.fill(kBufSentinel);
        const Status b16_st = h.serialize_session_blk16_id4(ByteSpan{sbuf.data(), sbuf.size()});
        if (h.block_id <= 0xFFFFu) {
            FUZZ_CHECK(b16_st == Status::Ok);
            s_out = make_m1_sentinel();
            FUZZ_CHECK(FountainPacketHeader::deserialize_session_blk16_id4(
                           ConstByteSpan{sbuf.data(), 6u}, h.k, h.payload_bytes, s_out) ==
                       Status::Ok);
            FUZZ_CHECK(m1_equal(s_out, h));
        } else {
            FUZZ_CHECK(b16_st == Status::InvalidArgument);
            check_buf_filled(sbuf.data(), sbuf.size(), kBufSentinel);
        }

        sbuf.fill(kBufSentinel);
        FUZZ_CHECK(h.serialize_session_blk32_id4(ByteSpan{sbuf.data(), sbuf.size()}) == Status::Ok);
        s_out = make_m1_sentinel();
        FUZZ_CHECK(FountainPacketHeader::deserialize_session_blk32_id4(
                       ConstByteSpan{sbuf.data(), 8u}, h.k, h.payload_bytes, s_out) == Status::Ok);
        FUZZ_CHECK(m1_equal(s_out, h));
    } else {
        FUZZ_CHECK(st == Status::InvalidArgument);
        check_buf_filled(buf.data(), buf.size(), kBufSentinel);
        FUZZ_CHECK(written == kSizeSentinel);
        FUZZ_CHECK(h.serialize_session_id4(ByteSpan{buf.data(), buf.size()}) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(h.serialize_session_blk16_id4(ByteSpan{buf.data(), buf.size()}) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(h.serialize_session_blk32_id4(ByteSpan{buf.data(), buf.size()}) ==
                   Status::InvalidArgument);
    }

    // Null/empty span rejection checks.
    size_t null_w = kSizeSentinel;
    FUZZ_CHECK(h.serialize_compact(ByteSpan{}, null_w) == Status::InvalidArgument);
    FUZZ_CHECK(null_w == kSizeSentinel);
    FountainPacketHeader null_h = make_m1_sentinel();
    FUZZ_CHECK(FountainPacketHeader::deserialize_compact(ConstByteSpan{}, null_h, null_w) ==
               Status::InvalidArgument);
    FUZZ_CHECK(m1_equal(null_h, make_m1_sentinel()));
}

// ----------------------------------------------------------------------------
// 3. Structured Mode 2 Header Round-Trip Across Legacy 32B, M2-Var, M2-R, Frame
// ----------------------------------------------------------------------------
void fuzz_structured_mode2(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    RepairHeader h{};
    h.win_start = consume_interesting_u64(fdp);
    const uint64_t delta_choice = fdp.ConsumeIntegralInRange<uint64_t>(0u, 3u);
    if (delta_choice == 0u) {
        const uint64_t len = fdp.ConsumeIntegralInRange<uint64_t>(1u, kStreamMaxWindow);
        h.win_end_exclusive =
            (h.win_start <= std::numeric_limits<uint64_t>::max() - len) ? (h.win_start + len) : 0u;
    } else if (delta_choice == 1u) {
        const uint64_t len = fdp.ConsumeIntegralInRange<uint64_t>(0u, kStreamSourceDomainSize + 8u);
        h.win_end_exclusive =
            (h.win_start <= std::numeric_limits<uint64_t>::max() - len) ? (h.win_start + len) : 0u;
    } else {
        h.win_end_exclusive = consume_interesting_u64(fdp);
    }
    h.repair_seq = consume_interesting_u64(fdp);

    const bool use_gf32 = fdp.ConsumeBool();
    h.flags = fdp.ConsumeBool() ? (use_gf32 ? kRepairFlagParityGf32 : uint16_t{0u})
                                : fdp.ConsumeIntegral<uint16_t>();
    h.reserved = fdp.ConsumeBool() ? uint16_t{0u} : fdp.ConsumeIntegral<uint16_t>();

    if (fdp.ConsumeBool()) {
        // Canonical anchored coordinate
        if ((h.flags & kRepairFlagParityGf32) != 0u) {
            h.repair_coord = kStreamGf32AnchorBit |
                             fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFFFu);
        } else {
            h.repair_coord = kStreamGf16AnchorBit |
                             fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFu);
        }
    } else {
        h.repair_coord = consume_interesting_u32(fdp);
    }

    const bool valid = h.validate();
    const bool canon = h.is_canonical_anchored_repair();
    FUZZ_CHECK(!canon || valid);

    // 32 B Legacy round-trip + raw nullptr/wrap checks
    {
        std::array<uint8_t, 40u> buf{};
        buf.fill(kBufSentinel);
        const Status st = h.serialize(ByteSpan{buf.data(), buf.size()});
        if (valid) {
            FUZZ_CHECK(st == Status::Ok);
            RepairHeader out = make_m2_sentinel();
            FUZZ_CHECK(RepairHeader::deserialize(ConstByteSpan{buf.data(), buf.size()}, out) ==
                       Status::Ok);
            FUZZ_CHECK(m2_equal(out, h));
            // Overlap rejection on legacy 32 B serialize (placement-constructed in byte array).
            alignas(RepairHeader) uint8_t raw_rh[sizeof(RepairHeader)]{};
            auto* prh = new (raw_rh) RepairHeader(h);
            FUZZ_CHECK(prh->serialize(ByteSpan{raw_rh, sizeof(raw_rh)}) == Status::InvalidArgument);
            FUZZ_CHECK(m2_equal(*prh, h));
            prh->~RepairHeader();
        } else {
            FUZZ_CHECK(st == Status::InvalidArgument);
            check_buf_filled(buf.data(), buf.size(), kBufSentinel);
        }
        RepairHeader null_out = make_m2_sentinel();
        FUZZ_CHECK(RepairHeader::deserialize(nullptr, null_out) == Status::InvalidArgument);
        FUZZ_CHECK(m2_equal(null_out, make_m2_sentinel()));
        // Raw-pointer wrap detection without dereferencing.
        const auto wrap_addr = std::numeric_limits<uintptr_t>::max() - uintptr_t{7u};
        const auto* wrap_ptr = reinterpret_cast<const uint8_t*>(wrap_addr);
        FUZZ_CHECK(RepairHeader::deserialize(wrap_ptr, null_out) == Status::InvalidSize);
        FUZZ_CHECK(m2_equal(null_out, make_m2_sentinel()));
    }

    // M2-Var compact & StreamCompactFrame round-trip + overlap rejection
    {
        std::array<uint8_t, 20u> buf{};
        buf.fill(kBufSentinel);
        size_t written = kSizeSentinel;
        const Status st = h.serialize_compact(ByteSpan{buf.data(), buf.size()}, written);
        if (valid) {
            FUZZ_CHECK(st == Status::Ok);
            FUZZ_CHECK(written == h.compact_serialized_size());
            if (!canon) {
                FUZZ_CHECK(buf[0] == 0xC0u);
            } else {
                FUZZ_CHECK((buf[0] >> 6u) < 3u);
            }

            // Overlap rejection on compact serialize (placement-constructed in byte array).
            alignas(RepairHeader) uint8_t raw_rh[sizeof(RepairHeader)]{};
            auto* prh = new (raw_rh) RepairHeader(h);
            size_t ov_w = kSizeSentinel;
            FUZZ_CHECK(prh->serialize_compact(ByteSpan{raw_rh, sizeof(raw_rh)}, ov_w) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(ov_w == kSizeSentinel);
            FUZZ_CHECK(m2_equal(*prh, h));
            prh->~RepairHeader();

            RepairHeader expected = h;
            expected.repair_seq = 0u;

            RepairHeader out = make_m2_sentinel();
            size_t consumed = kSizeSentinel;
            FUZZ_CHECK(RepairHeader::deserialize_compact(
                           ConstByteSpan{buf.data(), buf.size()}, out, consumed) == Status::Ok);
            FUZZ_CHECK(consumed == written);
            FUZZ_CHECK(m2_equal(out, expected));

            StreamCompactFrame fr = make_frame_sentinel();
            size_t f_consumed = kSizeSentinel;
            FUZZ_CHECK(StreamCompactFrame::deserialize(
                           ConstByteSpan{buf.data(), buf.size()}, fr, f_consumed) == Status::Ok);
            FUZZ_CHECK(f_consumed == written);
            FUZZ_CHECK(fr.kind == StreamCompactFrame::Kind::Repair);
            FUZZ_CHECK(fr.source_seq == 0u);
            FUZZ_CHECK(m2_equal(fr.repair, expected));
        } else {
            FUZZ_CHECK(st == Status::InvalidArgument);
            check_buf_filled(buf.data(), buf.size(), kBufSentinel);
            FUZZ_CHECK(written == kSizeSentinel);
        }
    }

    // M2-R relative round-trip across exact 2^18 - 1 (valid) & 2^18 (rejected) boundaries
    {
        std::array<uint8_t, 12u> buf{};
        buf.fill(kBufSentinel);
        size_t written = kSizeSentinel;
        const Status st = h.serialize_relative(ByteSpan{buf.data(), buf.size()}, written);
        if (canon) {
            FUZZ_CHECK(st == Status::Ok);
            FUZZ_CHECK(written == h.relative_serialized_size());

            // Exact max valid span (2^18 - 1) and randomized sub-spans (including 2^18 wraparound).
            const uint64_t max_back = (h.win_start < RepairHeader::kRelativeMaxSpan - 1u)
                                          ? h.win_start
                                          : (RepairHeader::kRelativeMaxSpan - 1u);
            const uint64_t back = fdp.ConsumeBool()
                                      ? max_back
                                      : fdp.ConsumeIntegralInRange<uint64_t>(0u, max_back);
            const uint64_t min_ws = h.win_start - back;
            const uint64_t rem_span = (RepairHeader::kRelativeMaxSpan - 1u) - back;
            const uint64_t max_fwd =
                (h.win_start <= std::numeric_limits<uint64_t>::max() - rem_span)
                    ? rem_span
                    : (std::numeric_limits<uint64_t>::max() - h.win_start);
            const uint64_t fwd = fdp.ConsumeBool()
                                     ? max_fwd
                                     : fdp.ConsumeIntegralInRange<uint64_t>(0u, max_fwd);
            const uint64_t max_ws = h.win_start + fwd;

            RepairHeader expected = h;
            expected.repair_seq = 0u;

            RepairHeader out = make_m2_sentinel();
            size_t consumed = kSizeSentinel;
            FUZZ_CHECK(RepairHeader::deserialize_relative(
                           ConstByteSpan{buf.data(), buf.size()}, min_ws, max_ws, out, consumed) ==
                       Status::Ok);
            FUZZ_CHECK(consumed == written);
            FUZZ_CHECK(m2_equal(out, expected));

            // Adversarial wide interval (>= 2^18) MUST be rejected cleanly!
            if (min_ws <= std::numeric_limits<uint64_t>::max() - RepairHeader::kRelativeMaxSpan) {
                RepairHeader bad_out = make_m2_sentinel();
                size_t bad_c = kSizeSentinel;
                FUZZ_CHECK(RepairHeader::deserialize_relative(
                               ConstByteSpan{buf.data(), buf.size()},
                               min_ws,
                               min_ws + RepairHeader::kRelativeMaxSpan,
                               bad_out,
                               bad_c) == Status::InvalidArgument);
                FUZZ_CHECK(m2_equal(bad_out, make_m2_sentinel()));
                FUZZ_CHECK(bad_c == kSizeSentinel);
            }

            // Adversarial inverted interval (max_ws < min_ws) MUST be rejected cleanly!
            if (min_ws > 0u) {
                RepairHeader bad_out = make_m2_sentinel();
                size_t bad_c = kSizeSentinel;
                FUZZ_CHECK(RepairHeader::deserialize_relative(
                               ConstByteSpan{buf.data(), buf.size()},
                               min_ws,
                               min_ws - 1u,
                               bad_out,
                               bad_c) == Status::InvalidArgument);
                FUZZ_CHECK(m2_equal(bad_out, make_m2_sentinel()));
                FUZZ_CHECK(bad_c == kSizeSentinel);
            }
        } else {
            FUZZ_CHECK(st == Status::InvalidArgument);
            check_buf_filled(buf.data(), buf.size(), kBufSentinel);
            FUZZ_CHECK(written == kSizeSentinel);
        }
    }

    // StreamCompactFrame source frame round-trip
    {
        const uint64_t seq = consume_interesting_u64(fdp);
        std::array<uint8_t, 12u> sbuf{};
        sbuf.fill(kBufSentinel);
        size_t written = kSizeSentinel;
        const Status st =
            StreamCompactFrame::serialize_source(seq, ByteSpan{sbuf.data(), sbuf.size()}, written);
        if (seq <= kStreamMaxSequence) {
            FUZZ_CHECK(st == Status::Ok);
            FUZZ_CHECK(written == StreamCompactFrame::source_serialized_size(seq));
            StreamCompactFrame fr = make_frame_sentinel();
            size_t consumed = kSizeSentinel;
            FUZZ_CHECK(StreamCompactFrame::deserialize(
                           ConstByteSpan{sbuf.data(), sbuf.size()}, fr, consumed) == Status::Ok);
            FUZZ_CHECK(consumed == written);
            FUZZ_CHECK(fr.kind == StreamCompactFrame::Kind::Source);
            FUZZ_CHECK(fr.source_seq == seq);
            FUZZ_CHECK(m2_equal(fr.repair, RepairHeader{}));
        } else {
            FUZZ_CHECK(st == Status::InvalidArgument);
            check_buf_filled(sbuf.data(), sbuf.size(), kBufSentinel);
            FUZZ_CHECK(written == kSizeSentinel);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Exhaustive 0xC0 General Escape & M2-R Overflow Edge Fuzzing
// ----------------------------------------------------------------------------
void fuzz_escape_and_overflow_edges(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    // Deterministic known-valid 0xC0 general-escape oracle (independent of h.validate()):
    // win_len in {0, 16385, 32767} with non-anchored repair_coord MUST serialize via 0xC0!
    {
        static constexpr uint64_t kKnownValidEscapeLens[] = {0u, 16385u, 32767u};
        const bool gf32_case = fdp.ConsumeBool();
        const uint64_t kv_len = fdp.PickValueInArray(kKnownValidEscapeLens);
        RepairHeader kv{};
        kv.win_start = 100ull;
        kv.win_end_exclusive = kv.win_start + kv_len;
        kv.repair_seq = 0x12345678ull;
        kv.repair_coord = 99u;  // Strictly non-anchored & disjoint from [100, 100 + kv_len) mod 32768!
        kv.flags = gf32_case ? kRepairFlagParityGf32 : uint16_t{0u};
        kv.reserved = 0u;
        FUZZ_CHECK(kv.validate());
        FUZZ_CHECK(!kv.is_canonical_anchored_repair());
        std::array<uint8_t, 16u> kv_buf{};
        kv_buf.fill(kBufSentinel);
        size_t kv_w = kSizeSentinel;
        FUZZ_CHECK(kv.serialize_compact(ByteSpan{kv_buf.data(), kv_buf.size()}, kv_w) == Status::Ok);
        const size_t exp_w = gf32_case ? 14u : 13u;
        FUZZ_CHECK(kv_w == exp_w && kv_w <= kv_buf.size());
        FUZZ_CHECK(kv_buf[0] == 0xC0u);
        FUZZ_CHECK(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{kv_buf.data(), 10u}) == 0u);
        FUZZ_CHECK(StreamCompactFrame::encoded_size_from_prefix(ConstByteSpan{kv_buf.data(), 11u}) == exp_w);
        RepairHeader kv_out = make_m2_sentinel();
        size_t kv_c = kSizeSentinel;
        FUZZ_CHECK(RepairHeader::deserialize_compact(
                       ConstByteSpan{kv_buf.data(), kv_w}, kv_out, kv_c) == Status::Ok);
        FUZZ_CHECK(kv_c == kv_w && kv_out.win_start == kv.win_start &&
                   kv_out.win_end_exclusive == kv.win_end_exclusive &&
                   kv_out.repair_coord == kv.repair_coord && kv_out.flags == kv.flags &&
                   kv_out.repair_seq == 0u);
    }

    // Randomized 0xC0 general escape paths: win_len == 0, win_len in [16385, 32767], non-anchored coords.
    RepairHeader h{};
    h.win_start = consume_interesting_u64(fdp);
    static constexpr uint64_t kEscapeLens[] = {0u, 1u, 16u, 16384u, 16385u, 32766u, 32767u, 32768u};
    const uint64_t wlen = fdp.PickValueInArray(kEscapeLens);
    h.win_end_exclusive =
        (h.win_start <= std::numeric_limits<uint64_t>::max() - wlen)
            ? (h.win_start + wlen)
            : std::numeric_limits<uint64_t>::max();
    const bool is_gf32 = fdp.ConsumeBool();
    h.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
    h.reserved = 0u;
    h.repair_coord = is_gf32 ? fdp.ConsumeIntegralInRange<uint32_t>(0u, kMaxDomainSize - 1u)
                             : fdp.ConsumeIntegralInRange<uint32_t>(0u, 65535u);

    std::array<uint8_t, 16u> buf{};
    buf.fill(kBufSentinel);
    size_t written = kSizeSentinel;
    const Status st = h.serialize_compact(ByteSpan{buf.data(), buf.size()}, written);
    if (h.validate()) {
        FUZZ_CHECK(st == Status::Ok);
        FUZZ_CHECK(written <= buf.size());
        if (!h.is_canonical_anchored_repair()) {
            FUZZ_CHECK(buf[0] == 0xC0u);
            FUZZ_CHECK(written == (is_gf32 ? 14u : 13u));
            // Must reject 0xC0 prefix shorter than 11 B in encoded_size_from_prefix.
            FUZZ_CHECK(StreamCompactFrame::encoded_size_from_prefix(
                           ConstByteSpan{buf.data(), 10u}) == 0u);
            FUZZ_CHECK(StreamCompactFrame::encoded_size_from_prefix(
                           ConstByteSpan{buf.data(), 11u}) == written);
        }
        RepairHeader out = make_m2_sentinel();
        size_t consumed = kSizeSentinel;
        FUZZ_CHECK(RepairHeader::deserialize_compact(
                       ConstByteSpan{buf.data(), written}, out, consumed) == Status::Ok);
        FUZZ_CHECK(consumed == written);
        FUZZ_CHECK(out.win_start == h.win_start &&
                   out.win_end_exclusive == h.win_end_exclusive &&
                   out.repair_coord == h.repair_coord &&
                   out.flags == h.flags &&
                   out.repair_seq == 0u);
    } else {
        FUZZ_CHECK(st == Status::InvalidArgument);
        check_buf_filled(buf.data(), buf.size(), kBufSentinel);
        FUZZ_CHECK(written == kSizeSentinel);
    }

    // M2-R uint64_t overflow check: valid residue inside [min_ws, max_ws] near UINT64_MAX
    // where ws + win_len overflows uint64_t -> MUST return InvalidArgument!
    const uint64_t near_max = std::numeric_limits<uint64_t>::max() - 10u;
    RepairHeader ov_src{};
    ov_src.win_start = near_max & 0x3FFFFull;
    ov_src.win_end_exclusive = ov_src.win_start + 64u;
    ov_src.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
    ov_src.repair_coord = is_gf32 ? (kStreamGf32AnchorBit | 3u) : (kStreamGf16AnchorBit | 3u);
    std::array<uint8_t, 8u> rbuf{};
    size_t rw = 0u;
    FUZZ_CHECK(ov_src.serialize_relative(ByteSpan{rbuf.data(), rbuf.size()}, rw) == Status::Ok);
    FUZZ_CHECK(rw > 0u && rw <= rbuf.size());
    RepairHeader ov_out = make_m2_sentinel();
    size_t rc = kSizeSentinel;
    FUZZ_CHECK(RepairHeader::deserialize_relative(
                   ConstByteSpan{rbuf.data(), rw},
                   near_max - 32u,
                   std::numeric_limits<uint64_t>::max(),
                   ov_out,
                   rc) == Status::InvalidArgument);
    FUZZ_CHECK(m2_equal(ov_out, make_m2_sentinel()));
    FUZZ_CHECK(rc == kSizeSentinel);
}

// ----------------------------------------------------------------------------
// 5. Structured F1 (StreamShortFrame) & F2 (StreamRelativeFrame) Canonicality,
//    Boundary, Overlap, Reserved-Tag, & Overflow Edge Suite
// ----------------------------------------------------------------------------
void fuzz_structured_short_and_relative_frames(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    // --- Part A: StreamShortFrame (F1) Source & Repair Round-Trips + Canonicality ---
    {
        static constexpr uint64_t kSeqEdges[] = {
            0ull,
            1ull,
            255ull,
            256ull,
            65535ull,
            65536ull,
            (uint64_t{1u} << 24u) - 1ull,
            (uint64_t{1u} << 24u),
            (uint64_t{1u} << 32u) - 1ull,
            (uint64_t{1u} << 32u),
            (uint64_t{1u} << 48u) - 1ull,
            (uint64_t{1u} << 48u),
            kStreamMaxSequence,
            kStreamMaxSequence + 1ull,
            std::numeric_limits<uint64_t>::max(),
        };
        const uint64_t seq = fdp.ConsumeBool() ? fdp.PickValueInArray(kSeqEdges)
                                               : consume_interesting_u64(fdp);
        std::array<uint8_t, 16u> sbuf{};
        sbuf.fill(kBufSentinel);
        size_t sw = kSizeSentinel;
        const Status sst = StreamShortFrame::serialize_source(seq, ByteSpan{sbuf.data(), sbuf.size()}, sw);
        if (seq <= kStreamMaxSequence) {
            FUZZ_CHECK(sst == Status::Ok);
            FUZZ_CHECK(sw == StreamShortFrame::source_serialized_size(seq) && sw <= sbuf.size());
            StreamShortFrame out = make_short_frame_sentinel();
            size_t sc = kSizeSentinel;
            FUZZ_CHECK(StreamShortFrame::deserialize(ConstByteSpan{sbuf.data(), sw}, out, sc) ==
                       Status::Ok);
            FUZZ_CHECK(sc == sw && out.kind == StreamShortFrame::Kind::Source &&
                       out.source_seq == seq && m2_equal(out.repair, RepairHeader{}));

            // Truncated serialize_source -> InvalidSize, outputs untouched.
            std::array<uint8_t, 16u> sshort{};
            sshort.fill(kBufSentinel);
            size_t sw_s = kSizeSentinel;
            FUZZ_CHECK(StreamShortFrame::serialize_source(seq, ByteSpan{sshort.data(), sw - 1u}, sw_s) ==
                       Status::InvalidSize);
            check_buf_filled(sshort.data(), sshort.size(), kBufSentinel);
            FUZZ_CHECK(sw_s == kSizeSentinel);

            // Placement-new overlap check (out_buf overlaps out_written).
            alignas(size_t) uint8_t raw_sz[std::max<size_t>(16u, sizeof(size_t))]{};
            auto* p_sz = new (raw_sz) size_t(kSizeSentinel);
            FUZZ_CHECK(StreamShortFrame::serialize_source(seq, ByteSpan{raw_sz, sizeof(raw_sz)}, *p_sz) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(*p_sz == kSizeSentinel);
        } else {
            FUZZ_CHECK(sst == Status::InvalidArgument);
            check_buf_filled(sbuf.data(), sbuf.size(), kBufSentinel);
            FUZZ_CHECK(sw == kSizeSentinel);
        }

        // Overlong non-canonical source encoding (seq = 5 encoded with 0xC5..0xC3) MUST be rejected!
        static constexpr uint8_t kOverlongSrcTags[] = {0xC5u, 0xC6u, 0xC1u, 0xC2u, 0xC3u};
        const uint8_t bad_stag = fdp.PickValueInArray(kOverlongSrcTags);
        std::array<uint8_t, 9u> overlong_src{};
        overlong_src[0] = bad_stag;
        overlong_src[1] = 5u;
        StreamShortFrame ov_sf = make_short_frame_sentinel();
        size_t ov_c = kSizeSentinel;
        FUZZ_CHECK(StreamShortFrame::deserialize(
                       ConstByteSpan{overlong_src.data(), overlong_src.size()}, ov_sf, ov_c) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(short_frame_equal(ov_sf, make_short_frame_sentinel()) && ov_c == kSizeSentinel);

        // Reserved tags 0xCA..0xFF MUST be rejected with InvalidArgument & prefix_size == 0.
        const uint8_t rsv_tag = fdp.ConsumeIntegralInRange<uint8_t>(0xCAu, 0xFFu);
        std::array<uint8_t, 14u> rsv_buf{};
        rsv_buf[0] = rsv_tag;
        FUZZ_CHECK(StreamShortFrame::encoded_size_from_prefix(
                       ConstByteSpan{rsv_buf.data(), rsv_buf.size()}) == 0u);
        FUZZ_CHECK(StreamShortFrame::deserialize(
                       ConstByteSpan{rsv_buf.data(), rsv_buf.size()}, ov_sf, ov_c) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(short_frame_equal(ov_sf, make_short_frame_sentinel()) && ov_c == kSizeSentinel);

        // Explicit 10-byte 0xC0 escape prefix truncation MUST yield prefix_size == 0 & Status::InvalidSize!
        {
            std::array<uint8_t, 10u> c0_trunc{};
            c0_trunc[0] = 0xC0u;
            FUZZ_CHECK(StreamShortFrame::encoded_size_from_prefix(
                           ConstByteSpan{c0_trunc.data(), c0_trunc.size()}) == 0u);
            StreamShortFrame c0_sf = make_short_frame_sentinel();
            size_t c0_c = kSizeSentinel;
            FUZZ_CHECK(StreamShortFrame::deserialize(
                           ConstByteSpan{c0_trunc.data(), c0_trunc.size()}, c0_sf, c0_c) ==
                       Status::InvalidSize);
            FUZZ_CHECK(short_frame_equal(c0_sf, make_short_frame_sentinel()) && c0_c == kSizeSentinel);
        }

        // RepairHeader across F1 short (0xC7..0xC9) vs M2-Var fallback boundaries (incl. win_len == 0)!
        RepairHeader rh{};
        static constexpr uint64_t kWsEdges[] = {
            0ull, 65535ull, 65536ull, (uint64_t{1u} << 24u) - 1ull,
            (uint64_t{1u} << 24u), (uint64_t{1u} << 32u) - 1ull, (uint64_t{1u} << 32u),
        };
        static constexpr uint64_t kLenEdges[] = {0u, 1u, 16u, 255u, 256u, 257u, 1024u, 16384u, 16385u};
        rh.win_start = fdp.ConsumeBool() ? fdp.PickValueInArray(kWsEdges)
                                         : consume_interesting_u64(fdp);
        const uint64_t wlen = fdp.ConsumeBool() ? fdp.PickValueInArray(kLenEdges)
                                                : fdp.ConsumeIntegralInRange<uint64_t>(0u, 512u);
        rh.win_end_exclusive =
            (rh.win_start <= std::numeric_limits<uint64_t>::max() - wlen) ? (rh.win_start + wlen) : 0u;
        rh.repair_seq = fdp.ConsumeIntegral<uint64_t>();
        const bool is_gf32 = fdp.ConsumeBool();
        rh.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
        rh.reserved = 0u;
        rh.repair_coord = fdp.ConsumeBool()
                              ? (is_gf32 ? (kStreamGf32AnchorBit | fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFFFu))
                                         : (kStreamGf16AnchorBit | fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFu)))
                              : consume_interesting_u32(fdp);

        std::array<uint8_t, 16u> rbuf{};
        rbuf.fill(kBufSentinel);
        size_t rw = kSizeSentinel;
        const Status rst = StreamShortFrame::serialize_repair(rh, ByteSpan{rbuf.data(), rbuf.size()}, rw);
        if (rh.validate()) {
            FUZZ_CHECK(rst == Status::Ok);
            FUZZ_CHECK(rw == StreamShortFrame::repair_serialized_size(rh) && rw <= rbuf.size());

            // Short-buffer check (rw - 1) -> InvalidSize, buffer & written untouched!
            std::array<uint8_t, 16u> rshort{};
            rshort.fill(kBufSentinel);
            size_t rw_s = kSizeSentinel;
            FUZZ_CHECK(StreamShortFrame::serialize_repair(rh, ByteSpan{rshort.data(), rw - 1u}, rw_s) ==
                       Status::InvalidSize);
            check_buf_filled(rshort.data(), rshort.size(), kBufSentinel);
            FUZZ_CHECK(rw_s == kSizeSentinel);

            // Independent boundary oracle (does NOT rely on StreamShortFrame::is_short_repair as its own oracle!):
            const bool exp_short =
                rh.is_canonical_anchored_repair() &&
                ((rh.flags & kRepairFlagParityGf32) == 0u) &&
                (rh.win_end_exclusive > rh.win_start) &&
                ((rh.win_end_exclusive - rh.win_start) <= StreamShortFrame::kShortRepairMaxWindow) &&
                (rh.win_start < StreamShortFrame::kShortRepairMaxWinStart);
            FUZZ_CHECK(StreamShortFrame::is_short_repair(rh) == exp_short);
            if (exp_short) {
                const size_t exp_rw = (rh.win_start < 65536u) ? 6u
                                      : ((rh.win_start < (uint64_t{1u} << 24u)) ? 7u : 8u);
                FUZZ_CHECK(rw == exp_rw);
                FUZZ_CHECK(rbuf[0] == ((rw == 6u) ? 0xC7u : (rw == 7u ? 0xC8u : 0xC9u)));
                // Meta bit 23 set MUST be rejected!
                std::array<uint8_t, 8u> bad_meta{};
                std::memcpy(bad_meta.data(), rbuf.data(), rw);
                bad_meta[rw - 1u] |= 0x80u;
                StreamShortFrame bm_out = make_short_frame_sentinel();
                size_t bm_c = kSizeSentinel;
                FUZZ_CHECK(StreamShortFrame::deserialize(ConstByteSpan{bad_meta.data(), rw}, bm_out, bm_c) ==
                           Status::InvalidArgument);
                FUZZ_CHECK(short_frame_equal(bm_out, make_short_frame_sentinel()) && bm_c == kSizeSentinel);
                // Non-canonical overlong M2-Var encoding of short repair MUST be rejected by F1!
                std::array<uint8_t, 16u> m2v{};
                size_t m2w = 0u;
                FUZZ_CHECK(rh.serialize_compact(ByteSpan{m2v.data(), m2v.size()}, m2w) == Status::Ok);
                FUZZ_CHECK(StreamShortFrame::deserialize(ConstByteSpan{m2v.data(), m2w}, bm_out, bm_c) ==
                           Status::InvalidArgument);
                FUZZ_CHECK(short_frame_equal(bm_out, make_short_frame_sentinel()) && bm_c == kSizeSentinel);
            } else {
                // Fallback MUST match M2-Var byte-for-byte with tag <= 0xC0!
                FUZZ_CHECK(rbuf[0] <= 0xC0u);
                std::array<uint8_t, 16u> m2v{};
                size_t m2w = 0u;
                FUZZ_CHECK(rh.serialize_compact(ByteSpan{m2v.data(), m2v.size()}, m2w) == Status::Ok);
                FUZZ_CHECK(rw == m2w && std::memcmp(rbuf.data(), m2v.data(), rw) == 0);
            }

            RepairHeader expected = rh;
            expected.repair_seq = 0u;
            StreamShortFrame rout = make_short_frame_sentinel();
            size_t rc = kSizeSentinel;
            FUZZ_CHECK(StreamShortFrame::deserialize(ConstByteSpan{rbuf.data(), rw}, rout, rc) ==
                       Status::Ok);
            FUZZ_CHECK(rc == rw && rout.kind == StreamShortFrame::Kind::Repair &&
                       rout.source_seq == 0u && m2_equal(rout.repair, expected));

            // Placement-new overlap rejection on serialize_repair and deserialize!
            alignas(RepairHeader) uint8_t raw_rh[sizeof(RepairHeader)]{};
            auto* prh = new (raw_rh) RepairHeader(rh);
            size_t w_ov = kSizeSentinel;
            FUZZ_CHECK(StreamShortFrame::serialize_repair(*prh, ByteSpan{raw_rh, sizeof(raw_rh)}, w_ov) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(w_ov == kSizeSentinel && m2_equal(*prh, rh));
            prh->~RepairHeader();

            // [basic.life]-clean overlap test: byte 0 (0xC4) is a LIVE byte strictly preceding *psf,
            // while byte 1 overlaps *psf (so encoded_size_from_prefix reads ONLY live byte 0 -> 2 B,
            // then stream_check_disjoint_ranges3 rejects overlap without ever reading into *psf!).
            alignas(StreamShortFrame) uint8_t storage_sf[alignof(StreamShortFrame) + sizeof(StreamShortFrame)]{};
            const StreamShortFrame sf_ov_sent = make_short_frame_sentinel();
            auto* psf = new (storage_sf + alignof(StreamShortFrame)) StreamShortFrame(sf_ov_sent);
            storage_sf[alignof(StreamShortFrame) - 1u] = 0xC4u;
            // Disjoint control proves {0xC4, 0x00} is a valid 2 B F1 source frame!
            {
                const std::array<uint8_t, 2u> ctrl = {0xC4u, 0x00u};
                StreamShortFrame ctrl_out = make_short_frame_sentinel();
                size_t ctrl_c = kSizeSentinel;
                FUZZ_CHECK(StreamShortFrame::deserialize(ConstByteSpan{ctrl.data(), ctrl.size()}, ctrl_out, ctrl_c) ==
                           Status::Ok);
                FUZZ_CHECK(ctrl_c == 2u && ctrl_out.kind == StreamShortFrame::Kind::Source &&
                           ctrl_out.source_seq == 0u);
            }
            size_t c_ov = kSizeSentinel;
            FUZZ_CHECK(StreamShortFrame::deserialize(
                           ConstByteSpan{storage_sf + alignof(StreamShortFrame) - 1u, 2u}, *psf, c_ov) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(c_ov == kSizeSentinel && short_frame_equal(*psf, sf_ov_sent));
            psf->~StreamShortFrame();
        } else {
            FUZZ_CHECK(rst == Status::InvalidArgument);
            check_buf_filled(rbuf.data(), rbuf.size(), kBufSentinel);
            FUZZ_CHECK(rw == kSizeSentinel);
        }

        // Overlong short repair tags (0xC8 with ws < 2^16, 0xC9 with ws < 2^24) MUST be rejected!
        std::array<uint8_t, 8u> bad_ws_short = {0xC8u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
        StreamShortFrame bw_out = make_short_frame_sentinel();
        size_t bw_c = kSizeSentinel;
        FUZZ_CHECK(StreamShortFrame::deserialize(ConstByteSpan{bad_ws_short.data(), 7u}, bw_out, bw_c) ==
                   Status::InvalidArgument);
        bad_ws_short[0] = 0xC9u;
        FUZZ_CHECK(StreamShortFrame::deserialize(ConstByteSpan{bad_ws_short.data(), 8u}, bw_out, bw_c) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(short_frame_equal(bw_out, make_short_frame_sentinel()) && bw_c == kSizeSentinel);
    }

    // --- Part B: StreamRelativeFrame (F2: b = 15) Source & Repair + 6B-W<=256 + 1001/1011 ---
    {
        // 1. Source 2 B round-trip across exact 32,767 max span + 2^15 wrap + invalid intervals!
        const uint64_t seq = consume_interesting_u64(fdp);
        std::array<uint8_t, 8u> sbuf{};
        sbuf.fill(kBufSentinel);
        size_t sw = kSizeSentinel;
        const Status sst = StreamRelativeFrame::serialize_source(seq, ByteSpan{sbuf.data(), sbuf.size()}, sw);
        if (seq <= kStreamMaxSequence) {
            FUZZ_CHECK(sst == Status::Ok && sw == StreamRelativeFrame::kSourceBytes);
            FUZZ_CHECK((sbuf[0] & 0x80u) == 0u);

            // Short-buffer check (sw - 1) -> InvalidSize, buffer & written untouched!
            std::array<uint8_t, 8u> sshort{};
            sshort.fill(kBufSentinel);
            size_t sw_s = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::serialize_source(seq, ByteSpan{sshort.data(), sw - 1u}, sw_s) ==
                       Status::InvalidSize);
            check_buf_filled(sshort.data(), sshort.size(), kBufSentinel);
            FUZZ_CHECK(sw_s == kSizeSentinel);
            const uint64_t max_back = (seq < StreamRelativeFrame::kMaxSpan - 1u)
                                          ? seq
                                          : (StreamRelativeFrame::kMaxSpan - 1u);
            const uint64_t back = fdp.ConsumeBool() ? max_back
                                                    : fdp.ConsumeIntegralInRange<uint64_t>(0u, max_back);
            const uint64_t min_s = seq - back;
            const uint64_t rem_sp = (StreamRelativeFrame::kMaxSpan - 1u) - back;
            const uint64_t max_fwd = (seq <= std::numeric_limits<uint64_t>::max() - rem_sp)
                                         ? rem_sp
                                         : (std::numeric_limits<uint64_t>::max() - seq);
            const uint64_t fwd = fdp.ConsumeBool() ? max_fwd
                                                   : fdp.ConsumeIntegralInRange<uint64_t>(0u, max_fwd);
            const uint64_t max_s = seq + fwd;

            StreamRelativeFrame sout = make_rel_frame_sentinel();
            size_t sc = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::deserialize(
                           ConstByteSpan{sbuf.data(), sw}, min_s, max_s, sout, sc) == Status::Ok);
            FUZZ_CHECK(sc == sw && sout.kind == StreamRelativeFrame::Kind::Source &&
                       sout.source_seq == seq && m2_equal(sout.repair, RepairHeader{}));

            // Wide interval (>= 32,768) MUST be rejected!
            if (min_s <= std::numeric_limits<uint64_t>::max() - StreamRelativeFrame::kMaxSpan) {
                StreamRelativeFrame bad_o = make_rel_frame_sentinel();
                size_t bad_c = kSizeSentinel;
                FUZZ_CHECK(StreamRelativeFrame::deserialize(
                               ConstByteSpan{sbuf.data(), sw},
                               min_s,
                               min_s + StreamRelativeFrame::kMaxSpan,
                               bad_o,
                               bad_c) == Status::InvalidArgument);
                FUZZ_CHECK(rel_frame_equal(bad_o, make_rel_frame_sentinel()) && bad_c == kSizeSentinel);
            }
            // Inverted interval (max_s < min_s) MUST be rejected!
            if (min_s > 0u) {
                StreamRelativeFrame bad_o = make_rel_frame_sentinel();
                size_t bad_c = kSizeSentinel;
                FUZZ_CHECK(StreamRelativeFrame::deserialize(
                               ConstByteSpan{sbuf.data(), sw}, min_s, min_s - 1u, bad_o, bad_c) ==
                           Status::InvalidArgument);
                FUZZ_CHECK(rel_frame_equal(bad_o, make_rel_frame_sentinel()) && bad_c == kSizeSentinel);
            }
        } else {
            FUZZ_CHECK(sst == Status::InvalidArgument);
            check_buf_filled(sbuf.data(), sbuf.size(), kBufSentinel);
            FUZZ_CHECK(sw == kSizeSentinel);
        }

        // 2. Repair 5 B (GF16 W <= 256), 6 B (GF16 W in [257, 16384]), 7 B (GF32 W in [1, 16384]),
        //    plus invalid win_len == 0 & unanchored repair_coord rejection!
        RepairHeader rh{};
        rh.win_start = consume_interesting_u64(fdp);
        static constexpr uint64_t kRelLens[] = {0u, 1u, 16u, 128u, 255u, 256u, 257u, 1024u, 16384u, 16385u};
        const uint64_t rlen = fdp.ConsumeBool() ? fdp.PickValueInArray(kRelLens)
                                                : fdp.ConsumeIntegralInRange<uint64_t>(0u, 16384u);
        rh.win_end_exclusive =
            (rh.win_start <= std::numeric_limits<uint64_t>::max() - rlen) ? (rh.win_start + rlen) : 0u;
        const bool is_gf32 = fdp.ConsumeBool();
        rh.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
        rh.reserved = 0u;
        rh.repair_coord = (fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u) != 0u)
                              ? (is_gf32 ? (kStreamGf32AnchorBit | fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFFFu))
                                         : (kStreamGf16AnchorBit | fdp.ConsumeIntegralInRange<uint32_t>(0u, 0x7FFFu)))
                              : consume_interesting_u32(fdp);  // Exercises unanchored rejection!
        rh.repair_seq = fdp.ConsumeIntegral<uint64_t>();

        std::array<uint8_t, 12u> rbuf{};
        rbuf.fill(kBufSentinel);
        size_t rw = kSizeSentinel;
        const Status rst = StreamRelativeFrame::serialize_repair(rh, ByteSpan{rbuf.data(), rbuf.size()}, rw);
        if (rh.is_canonical_anchored_repair()) {
            FUZZ_CHECK(rst == Status::Ok);
            const size_t exp_sz = is_gf32 ? 7u : ((rlen <= 256u) ? 5u : 6u);
            FUZZ_CHECK(rw == exp_sz && rw == StreamRelativeFrame::repair_serialized_size(rh));

            // Short-buffer check (rw - 1) -> InvalidSize, buffer & written untouched!
            std::array<uint8_t, 12u> rshort{};
            rshort.fill(kBufSentinel);
            size_t rw_s = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::serialize_repair(rh, ByteSpan{rshort.data(), rw - 1u}, rw_s) ==
                       Status::InvalidSize);
            check_buf_filled(rshort.data(), rshort.size(), kBufSentinel);
            FUZZ_CHECK(rw_s == kSizeSentinel);

            const uint64_t max_back = (rh.win_start < StreamRelativeFrame::kMaxSpan - 1u)
                                          ? rh.win_start
                                          : (StreamRelativeFrame::kMaxSpan - 1u);
            const uint64_t back = fdp.ConsumeIntegralInRange<uint64_t>(0u, max_back);
            const uint64_t min_s = rh.win_start - back;
            const uint64_t rem_sp = (StreamRelativeFrame::kMaxSpan - 1u) - back;
            const uint64_t max_fwd = (rh.win_start <= std::numeric_limits<uint64_t>::max() - rem_sp)
                                         ? rem_sp
                                         : (std::numeric_limits<uint64_t>::max() - rh.win_start);
            const uint64_t max_s = rh.win_start + fdp.ConsumeIntegralInRange<uint64_t>(0u, max_fwd);

            RepairHeader expected = rh;
            expected.repair_seq = 0u;
            StreamRelativeFrame rout = make_rel_frame_sentinel();
            size_t rc = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::deserialize(
                           ConstByteSpan{rbuf.data(), rw}, min_s, max_s, rout, rc) == Status::Ok);
            FUZZ_CHECK(rc == rw && rout.kind == StreamRelativeFrame::Kind::Repair &&
                       rout.source_seq == 0u && m2_equal(rout.repair, expected));

            // Placement-new overlap rejection on serialize_repair & deserialize!
            alignas(RepairHeader) uint8_t raw_rh[sizeof(RepairHeader)]{};
            auto* prh = new (raw_rh) RepairHeader(rh);
            size_t w_ov = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::serialize_repair(*prh, ByteSpan{raw_rh, sizeof(raw_rh)}, w_ov) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(w_ov == kSizeSentinel && m2_equal(*prh, rh));
            prh->~RepairHeader();

            // [basic.life]-clean overlap test: byte 0 (0x00) is a LIVE byte strictly preceding *prf,
            // while byte 1 overlaps *prf (encoded_size_from_prefix reads ONLY live byte 0 -> 2 B,
            // then stream_check_disjoint_ranges3 rejects overlap before reading byte 1!).
            alignas(StreamRelativeFrame) uint8_t storage_rf[alignof(StreamRelativeFrame) + sizeof(StreamRelativeFrame)]{};
            const StreamRelativeFrame rf_ov_sent = make_rel_frame_sentinel();
            auto* prf = new (storage_rf + alignof(StreamRelativeFrame)) StreamRelativeFrame(rf_ov_sent);
            storage_rf[alignof(StreamRelativeFrame) - 1u] = 0x00u;
            // Disjoint control proves {0x00, 0x00} with [0, 0] is a valid 2 B F2 source frame!
            {
                const std::array<uint8_t, 2u> ctrl = {0x00u, 0x00u};
                StreamRelativeFrame ctrl_out = make_rel_frame_sentinel();
                size_t ctrl_c = kSizeSentinel;
                FUZZ_CHECK(StreamRelativeFrame::deserialize(
                               ConstByteSpan{ctrl.data(), ctrl.size()}, 0u, 0u, ctrl_out, ctrl_c) ==
                           Status::Ok);
                FUZZ_CHECK(ctrl_c == 2u && ctrl_out.kind == StreamRelativeFrame::Kind::Source &&
                           ctrl_out.source_seq == 0u);
            }
            size_t c_ov = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::deserialize(
                           ConstByteSpan{storage_rf + alignof(StreamRelativeFrame) - 1u, 2u},
                           0u, 0u, *prf, c_ov) == Status::InvalidArgument);
            FUZZ_CHECK(c_ov == kSizeSentinel && rel_frame_equal(*prf, rf_ov_sent));
            prf->~StreamRelativeFrame();
        } else {
            FUZZ_CHECK(rst == Status::InvalidArgument);
            check_buf_filled(rbuf.data(), rbuf.size(), kBufSentinel);
            FUZZ_CHECK(rw == kSizeSentinel);
        }

        // 3. Explicit forged 6 B full GF16 frame with W <= 256 (lm1 in [0, 255]) MUST be rejected!
        {
            const uint64_t ws15 = fdp.ConsumeIntegralInRange<uint64_t>(0u, 32767u);
            const uint64_t lm1 = fdp.ConsumeIntegralInRange<uint64_t>(0u, 255u);  // W in [1, 256]!
            const uint64_t coord15 = fdp.ConsumeIntegralInRange<uint64_t>(0u, 32767u);
            const uint64_t v = (uint64_t{0x8u} << 44u) | (ws15 << 29u) | (lm1 << 15u) | coord15;
            std::array<uint8_t, 6u> forged6 = {
                static_cast<uint8_t>((v >> 40u) & 0xFFu),
                static_cast<uint8_t>((v >> 32u) & 0xFFu),
                static_cast<uint8_t>((v >> 24u) & 0xFFu),
                static_cast<uint8_t>((v >> 16u) & 0xFFu),
                static_cast<uint8_t>((v >> 8u) & 0xFFu),
                static_cast<uint8_t>(v & 0xFFu),
            };
            StreamRelativeFrame f_out = make_rel_frame_sentinel();
            size_t f_c = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::deserialize(
                           ConstByteSpan{forged6.data(), forged6.size()}, 0u, 32767u, f_out, f_c) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(rel_frame_equal(f_out, make_rel_frame_sentinel()) && f_c == kSizeSentinel);
        }

        // 4. Explicit reserved tags 1001xxxx (0x90..0x9F) & 1011xxxx (0xB0..0xBF) MUST be rejected!
        {
            const uint8_t lo = fdp.ConsumeIntegralInRange<uint8_t>(0u, 15u);
            const uint8_t bad_tag = fdp.ConsumeBool() ? static_cast<uint8_t>(0x90u | lo)
                                                      : static_cast<uint8_t>(0xB0u | lo);
            std::array<uint8_t, 7u> bad7 = {bad_tag, 0u, 0u, 0u, 0u, 0u, 0u};
            FUZZ_CHECK(StreamRelativeFrame::encoded_size_from_prefix(
                           ConstByteSpan{bad7.data(), bad7.size()}) == 0u);
            StreamRelativeFrame r_out = make_rel_frame_sentinel();
            size_t r_c = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::deserialize(
                           ConstByteSpan{bad7.data(), bad7.size()}, 0u, 1000u, r_out, r_c) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(rel_frame_equal(r_out, make_rel_frame_sentinel()) && r_c == kSizeSentinel);
        }

        // 5. Explicit 64-bit ws + win_len overflow near UINT64_MAX MUST be rejected!
        {
            const uint64_t near_max = std::numeric_limits<uint64_t>::max() - 10u;
            RepairHeader ov_r{};
            ov_r.win_start = near_max & kStreamSourceCoordMask;
            ov_r.win_end_exclusive = ov_r.win_start + 64u;
            ov_r.flags = is_gf32 ? kRepairFlagParityGf32 : uint16_t{0u};
            ov_r.repair_coord = is_gf32 ? (kStreamGf32AnchorBit | 3u) : (kStreamGf16AnchorBit | 3u);
            std::array<uint8_t, 8u> ob{};
            size_t ow = 0u;
            FUZZ_CHECK(StreamRelativeFrame::serialize_repair(ov_r, ByteSpan{ob.data(), ob.size()}, ow) ==
                       Status::Ok);
            StreamRelativeFrame o_out = make_rel_frame_sentinel();
            size_t o_c = kSizeSentinel;
            FUZZ_CHECK(StreamRelativeFrame::deserialize(
                           ConstByteSpan{ob.data(), ow},
                           near_max - 32u,
                           std::numeric_limits<uint64_t>::max(),
                           o_out,
                           o_c) == Status::InvalidArgument);
            FUZZ_CHECK(rel_frame_equal(o_out, make_rel_frame_sentinel()) && o_c == kSizeSentinel);
        }
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size == 0u) {
        // Exercise both null-empty (InvalidArgument) and non-null-empty (InvalidSize) edge cases.
        fuzz_raw_parsers(serval::ConstByteSpan{}, 0u, 1u, 1u, 0u, 100u);
        static constexpr uint8_t kEmptyAnchor = 0u;
        fuzz_raw_parsers(serval::ConstByteSpan{&kEmptyAnchor, 0u}, 0u, 1u, 1u, 0u, 100u);
        return 0;
    }

    const uint8_t selector = data[0] % 6u;
    if (selector == 0u) {
        const serval::ConstByteSpan raw{data + 1u, size - 1u};
        fuzz_raw_parsers(raw, 7u, 64u, 1408u, 0u, 4096u);
    } else if (selector == 1u) {
        FuzzedDataProvider fdp(data + 1u, size - 1u);
        const uint32_t s_blk = consume_interesting_u32(fdp);
        const uint32_t s_k = consume_interesting_u32(fdp);
        const uint32_t s_s = consume_interesting_u32(fdp);
        const uint64_t min_ws = consume_interesting_u64(fdp);
        uint64_t max_ws = 0u;
        const uint8_t span_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
        if (span_mode == 0u) {
            // Targets F2 (StreamRelativeFrame, kMaxSpan = 32,768) boundary!
            const uint64_t span = fdp.ConsumeIntegralInRange<uint64_t>(
                0u, serval::StreamRelativeFrame::kMaxSpan + 16u);
            max_ws = (min_ws <= std::numeric_limits<uint64_t>::max() - span)
                         ? (min_ws + span)
                         : std::numeric_limits<uint64_t>::max();
        } else if (span_mode == 1u) {
            // Targets M2-R (RepairHeader::kRelativeMaxSpan = 262,144) boundary!
            const uint64_t span = fdp.ConsumeIntegralInRange<uint64_t>(
                0u, serval::RepairHeader::kRelativeMaxSpan + 16u);
            max_ws = (min_ws <= std::numeric_limits<uint64_t>::max() - span)
                         ? (min_ws + span)
                         : std::numeric_limits<uint64_t>::max();
        } else {
            max_ws = consume_interesting_u64(fdp);
        }
        const std::vector<uint8_t> rem = fdp.ConsumeRemainingBytes<uint8_t>();
        const serval::ConstByteSpan raw =
            rem.empty() ? serval::ConstByteSpan{} : serval::ConstByteSpan{rem.data(), rem.size()};
        fuzz_raw_parsers(raw, s_blk, s_k, s_s, min_ws, max_ws);
    } else if (selector == 2u) {
        FuzzedDataProvider fdp(data + 1u, size - 1u);
        fuzz_structured_mode1(fdp);
    } else if (selector == 3u) {
        FuzzedDataProvider fdp(data + 1u, size - 1u);
        fuzz_structured_mode2(fdp);
    } else if (selector == 4u) {
        FuzzedDataProvider fdp(data + 1u, size - 1u);
        fuzz_escape_and_overflow_edges(fdp);
    } else {
        FuzzedDataProvider fdp(data + 1u, size - 1u);
        fuzz_structured_short_and_relative_frames(fdp);
    }

    return 0;
}
