// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Mode 1 & Mode 2 wire header parsers & serializers.
// Covers:
//   - Mode 1: legacy 16 B FountainPacketHeader, M1-Var (4..16 B),
//             M1-S4 (4 B), M1-B6 (6 B), M1-B8 (8 B)
//   - Mode 2: legacy 32 B RepairHeader, M2-Var (8..14 B),
//             StreamCompactFrame (5..14 B), M2-R (6/7 B relative)
// Enforces:
//   (a) Canonical round-trip bijection on Status::Ok (byte-for-byte identical,
//       written == consumed, trailing output bytes untouched)
//   (b) Untouched output sentinels on every error return
//   (c) Strict rejection of overlap, short buffers, reserved tags, non-canonical
//       widths, and out-of-range M2-R intervals

#include <fuzzer/FuzzedDataProvider.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "serval.hpp"

namespace {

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
        65535u,
        65536u,
        65537u,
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

    // --- Mode 2: Legacy 32 B RepairHeader ---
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

            std::array<uint8_t, RepairHeader::kEncodedBytes> short_buf{};
            short_buf.fill(kBufSentinel);
            FUZZ_CHECK(rh.serialize(ByteSpan{short_buf.data(), RepairHeader::kEncodedBytes - 1u}) ==
                       Status::InvalidSize);
            check_buf_filled(short_buf.data(), short_buf.size(), kBufSentinel);
        } else {
            FUZZ_CHECK(m2_equal(rh, sentinel));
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

        // Overlap rejection (live header bytes passed as output span — read-only, never mutated).
        size_t w_ov = kSizeSentinel;
        FUZZ_CHECK(h.serialize_compact(
                       ByteSpan{reinterpret_cast<uint8_t*>(&h), sizeof(h)}, w_ov) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(w_ov == kSizeSentinel);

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

    // 32 B Legacy round-trip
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
        } else {
            FUZZ_CHECK(st == Status::InvalidArgument);
            check_buf_filled(buf.data(), buf.size(), kBufSentinel);
        }
    }

    // M2-Var compact & StreamCompactFrame round-trip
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

    // M2-R relative round-trip across valid & adversarial intervals
    {
        std::array<uint8_t, 12u> buf{};
        buf.fill(kBufSentinel);
        size_t written = kSizeSentinel;
        const Status st = h.serialize_relative(ByteSpan{buf.data(), buf.size()}, written);
        if (canon) {
            FUZZ_CHECK(st == Status::Ok);
            FUZZ_CHECK(written == h.relative_serialized_size());

            // Valid enclosing interval [min_ws, max_ws] of span < 2^18 (including 2^18 wraparound).
            const uint64_t max_back = (h.win_start < RepairHeader::kRelativeMaxSpan - 1u)
                                          ? h.win_start
                                          : (RepairHeader::kRelativeMaxSpan - 1u);
            const uint64_t back = fdp.ConsumeIntegralInRange<uint64_t>(0u, max_back);
            const uint64_t min_ws = h.win_start - back;
            const uint64_t rem_span = (RepairHeader::kRelativeMaxSpan - 1u) - back;
            const uint64_t max_fwd =
                (h.win_start <= std::numeric_limits<uint64_t>::max() - rem_span)
                    ? rem_span
                    : (std::numeric_limits<uint64_t>::max() - h.win_start);
            const uint64_t fwd = fdp.ConsumeIntegralInRange<uint64_t>(0u, max_fwd);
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

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size == 0u) {
        // Exercise both null-empty (InvalidArgument) and non-null-empty (InvalidSize) edge cases.
        fuzz_raw_parsers(serval::ConstByteSpan{}, 0u, 1u, 1u, 0u, 100u);
        static constexpr uint8_t kEmptyAnchor = 0u;
        fuzz_raw_parsers(serval::ConstByteSpan{&kEmptyAnchor, 0u}, 0u, 1u, 1u, 0u, 100u);
        return 0;
    }

    const uint8_t selector = data[0] % 4u;
    if (selector == 0u) {
        // Direct raw bytes fed straight to ALL Mode 1 & Mode 2 parsers with valid session/interval hints.
        const serval::ConstByteSpan raw{data + 1u, size - 1u};
        fuzz_raw_parsers(raw, 7u, 64u, 1408u, 0u, 4096u);
    } else if (selector == 1u) {
        // Raw bytes + fuzzed session parameters & M2-R interval (including adversarial >= 2^18 and wraps).
        FuzzedDataProvider fdp(data + 1u, size - 1u);
        const uint32_t s_blk = consume_interesting_u32(fdp);
        const uint32_t s_k = consume_interesting_u32(fdp);
        const uint32_t s_s = consume_interesting_u32(fdp);
        const uint64_t min_ws = consume_interesting_u64(fdp);
        uint64_t max_ws = 0u;
        if (fdp.ConsumeBool()) {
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
    } else {
        FuzzedDataProvider fdp(data + 1u, size - 1u);
        fuzz_structured_mode2(fdp);
    }

    return 0;
}
