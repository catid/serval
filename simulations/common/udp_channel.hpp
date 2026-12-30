#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Real Linux UDP transport + deterministic, seedable Channel Impairment & Timing
// Simulator for Serval end-to-end application simulations.
//
// Design invariants:
//   - Every surviving datagram traverses real Linux AF_INET / SOCK_DGRAM loopback
//     sockets (sender & receivers explicitly bound to 127.0.0.1:0) via ::sendto()
//     and ::recvmsg(..., MSG_TRUNC).
//   - Real UDP datagrams carry ONLY the exact application/codec wire bytes (zero
//     hidden simulator metadata on the socket).
//   - Virtual time is strictly monotonic across auto sends, explicit sends,
//     advance_clock_and_pump(), and flush_all(); arrival_time_us >= paced_departure_us;
//     events are pumped strictly when arrival_time_us <= current virtual time in
//     (arrival_time_us, insertion_serial) order.
//   - Loss RNG (Random/Gilbert) is strictly isolated from survivor impairment RNG
//     (per-tx_index jitter/reorder/dup) so blackout overlays never perturb stochastic
//     loss or survivor timing of other packets.
//   - Flight queue bytes & copies are bounded with pre-commit backpressure checks
//     before mutating state across multi-receiver sends.
//   - Every receiver reconciles expected post-impairment/post-join deliveries
//     against verified ::recvmsg() receives; any shortfall invalidates the run.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <limits>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace serval_sim {

// ============================================================================
// Wire & Timing Constants
// ============================================================================

inline constexpr size_t kIpv4UdpHeaderBytes = 28u;      // 20 B IPv4 + 8 B UDP
inline constexpr size_t kMaxUdpDatagramBytes = 65507u;  // 65535 - 20 IPv4 - 8 UDP
inline constexpr size_t kMaxIpv4PacketBytes = 65535u;
inline constexpr uint16_t kDefaultMtuBytes = 1500u;
inline constexpr uint64_t kAutoSendTime = std::numeric_limits<uint64_t>::max();
inline constexpr uint64_t kDefaultUnpacedStepUs = 100u;  // Nominal spacing if unpaced & auto-timed

// Safe upper bound on simulated timestamps (2^52 us ~= 142 years):
// exact in IEEE-754 double (<= 2^53), int64_t, llround, and std::chrono::microseconds.
inline constexpr uint64_t kMaxSimTimeUs = uint64_t{1u} << 52u;
inline constexpr double kMinPacingRateMbps = 1e-6;  // 1 bps minimum
inline constexpr double kMaxPacingRateMbps = 1e9;   // 1 Pbps maximum
inline constexpr double kMaxDelayMs = 1e9;          // ~11.5 days

// ============================================================================
// Deterministic Cross-Platform PRNG (SplitMix64 + Xoshiro256**)
// ============================================================================

struct SplitMix64 {
    uint64_t state = 0;

    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}

    constexpr uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

struct SimRng {
    uint64_t s[4]{};

    explicit constexpr SimRng(uint64_t seed = 0x5E4BA12026ULL) noexcept {
        SplitMix64 sm(seed);
        s[0] = sm.next();
        s[1] = sm.next();
        s[2] = sm.next();
        s[3] = sm.next();
    }

    static constexpr uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    constexpr uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    // Uniform double in [0.0, 1.0) with 53-bit mantissa precision.
    constexpr double next_double() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Uniform integer in [lo, hi] inclusive.
    constexpr uint64_t uniform_u64(uint64_t lo, uint64_t hi) noexcept {
        if (hi <= lo) {
            return lo;
        }
        const uint64_t span = hi - lo;
        if (span == std::numeric_limits<uint64_t>::max()) {
            return next_u64();
        }
        const uint64_t bound = span + 1ULL;
        const uint64_t threshold = (0ULL - bound) % bound;
        for (;;) {
            const uint64_t r = next_u64();
            if (r >= threshold) {
                return lo + (r % bound);
            }
        }
    }

    constexpr bool bernoulli(double p) noexcept {
        if (p <= 0.0) {
            return false;
        }
        if (p >= 1.0) {
            return true;
        }
        return next_double() < p;
    }
};

inline constexpr uint64_t mix_seed(uint64_t a, uint64_t b, uint64_t c = 0, uint64_t d = 0) noexcept {
    SplitMix64 sm(a ^ (b * 0x9e3779b97f4a7c15ULL));
    uint64_t h = sm.next() ^ (c * 0xbf58476d1ce4e5b9ULL);
    return SplitMix64(h ^ (d * 0x94d049bb133111ebULL)).next();
}

// Emits deterministic PRNG bytes in explicit little-endian byte order (host-endian independent).
inline void fill_deterministic_payload(uint8_t* dst, size_t len, uint64_t seed, uint64_t seq) noexcept {
    if (dst == nullptr || len == 0u) {
        return;
    }
    SimRng rng(mix_seed(seed, seq, static_cast<uint64_t>(len), 0x53455256414C5349ULL));
    size_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = rng.next_u64();
        dst[i + 0u] = static_cast<uint8_t>((v >> 0u) & 0xFFu);
        dst[i + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        dst[i + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        dst[i + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        dst[i + 4u] = static_cast<uint8_t>((v >> 32u) & 0xFFu);
        dst[i + 5u] = static_cast<uint8_t>((v >> 40u) & 0xFFu);
        dst[i + 6u] = static_cast<uint8_t>((v >> 48u) & 0xFFu);
        dst[i + 7u] = static_cast<uint8_t>((v >> 56u) & 0xFFu);
        i += 8u;
    }
    if (i < len) {
        const uint64_t v = rng.next_u64();
        for (size_t b = 0u; i + b < len; ++b) {
            dst[i + b] = static_cast<uint8_t>((v >> (b * 8u)) & 0xFFu);
        }
    }
}

// ============================================================================
// Self-Contained FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, CSPRNG & Replay Window
// ============================================================================

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        total_bytes_ = 0u;
        buf_len_ = 0u;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (data == nullptr || len == 0u) {
            return;
        }
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0u;
        if (buf_len_ > 0u) {
            const size_t take = std::min(len, 64u - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        while (offset + 64u <= len) {
            compress(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            buf_len_ = len - offset;
            std::memcpy(buf_, data + offset, buf_len_);
        }
    }

    std::array<uint8_t, 32> finalize() noexcept {
        const uint64_t total_bits = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
            compress(buf_);
            buf_len_ = 0u;
        }
        std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        }
        compress(buf_);
        std::array<uint8_t, 32> digest{};
        for (size_t i = 0; i < 8; ++i) {
            digest[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            digest[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            digest[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            digest[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        reset();
        return digest;
    }

    std::string final_hex() {
        const auto d = finalize();
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (size_t i = 0; i < 32u; ++i) {
            out[i * 2u] = kHex[d[i] >> 4];
            out[i * 2u + 1u] = kHex[d[i] & 0x0Fu];
        }
        return out;
    }

private:
    static constexpr uint32_t rotr(uint32_t x, unsigned n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_bytes_ = 0u;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0u;
};

inline std::string sha256_hex(const uint8_t* data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.final_hex();
}

// Standard RFC 2104 HMAC-SHA256.
inline std::array<uint8_t, 32> hmac_sha256(const uint8_t* key,
                                           size_t key_len,
                                           const uint8_t* msg1,
                                           size_t msg1_len,
                                           const uint8_t* msg2 = nullptr,
                                           size_t msg2_len = 0u) noexcept {
    std::array<uint8_t, 64> key_block{};
    if (key_len > 64u) {
        Sha256 kh;
        kh.update(key, key_len);
        const auto digest = kh.finalize();
        std::memcpy(key_block.data(), digest.data(), 32u);
    } else if (key != nullptr && key_len > 0u) {
        std::memcpy(key_block.data(), key, key_len);
    }

    std::array<uint8_t, 64> ipad{};
    std::array<uint8_t, 64> opad{};
    for (size_t i = 0u; i < 64u; ++i) {
        ipad[i] = static_cast<uint8_t>(key_block[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(key_block[i] ^ 0x5Cu);
    }

    Sha256 inner;
    inner.update(ipad.data(), 64u);
    if (msg1 != nullptr && msg1_len > 0u) {
        inner.update(msg1, msg1_len);
    }
    if (msg2 != nullptr && msg2_len > 0u) {
        inner.update(msg2, msg2_len);
    }
    const auto inner_digest = inner.finalize();

    Sha256 outer;
    outer.update(opad.data(), 64u);
    outer.update(inner_digest.data(), 32u);
    return outer.finalize();
}

inline bool constant_time_equal(const uint8_t* a, const uint8_t* b, size_t len) noexcept {
    uint8_t diff = 0u;
    for (size_t i = 0u; i < len; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0u;
}

// Reads independent cryptographic entropy from Linux getrandom(2).
inline bool fill_os_random(uint8_t* dst, size_t len, std::string* err = nullptr) {
    size_t got = 0u;
    while (got < len) {
        const ssize_t n = ::getrandom(dst + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (err) {
                *err = std::string("getrandom() failed: ") + std::strerror(errno);
            }
            return false;
        }
        if (n == 0) {
            if (err) {
                *err = "getrandom() returned 0 bytes";
            }
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

// Reorder-tolerant sliding anti-replay window (RFC 6479 style) for authenticated transports.
class ReplayWindow {
public:
    static constexpr uint64_t kMaxWindowBits = uint64_t{1u} << 24u;  // 16M bits (2 MiB max)

    explicit ReplayWindow(uint64_t window_bits = 16384u)
        : window_bits_(std::clamp<uint64_t>(window_bits, 64u, kMaxWindowBits)),
          bitmap_words_(static_cast<size_t>((window_bits_ - 1u) / 64u + 1u), 0u) {}

    // Returns true if seq is fresh (and marks it seen); returns false if duplicate or too old.
    bool accept(uint64_t seq) noexcept {
        if (!initialized_) {
            initialized_ = true;
            max_seq_ = seq;
            set_bit(seq);
            return true;
        }
        if (seq > max_seq_) {
            const uint64_t advance = seq - max_seq_;
            if (advance >= window_bits_) {
                std::fill(bitmap_words_.begin(), bitmap_words_.end(), 0u);
            } else {
                // Bounded step counter avoids uint64_t wraparound when seq == UINT64_MAX.
                for (uint64_t step = 1u; step <= advance; ++step) {
                    clear_bit(max_seq_ + step);
                }
            }
            max_seq_ = seq;
            set_bit(seq);
            return true;
        }
        const uint64_t age = max_seq_ - seq;
        if (age >= window_bits_) {
            return false;  // Too old / outside replay window
        }
        if (test_bit(seq)) {
            return false;  // Duplicate / replay
        }
        set_bit(seq);
        return true;
    }

    uint64_t window_bits() const noexcept { return window_bits_; }

private:
    size_t word_index(uint64_t seq) const noexcept {
        return static_cast<size_t>((seq % window_bits_) / 64u);
    }
    uint64_t bit_mask(uint64_t seq) const noexcept {
        return uint64_t{1u} << static_cast<unsigned>((seq % window_bits_) & 63u);
    }
    void set_bit(uint64_t seq) noexcept { bitmap_words_[word_index(seq)] |= bit_mask(seq); }
    void clear_bit(uint64_t seq) noexcept { bitmap_words_[word_index(seq)] &= ~bit_mask(seq); }
    bool test_bit(uint64_t seq) const noexcept {
        return (bitmap_words_[word_index(seq)] & bit_mask(seq)) != 0u;
    }

    uint64_t window_bits_ = 16384u;
    std::vector<uint64_t> bitmap_words_;
    bool initialized_ = false;
    uint64_t max_seq_ = 0u;
};

// ============================================================================
// Monotonic Wall-Clock Helpers
// ============================================================================

inline uint64_t steady_now_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// ============================================================================
// Real Linux UDP Socket (RAII AF_INET / SOCK_DGRAM)
// ============================================================================

enum class RecvStatus : uint8_t {
    Ok = 0,
    Timeout = 1,
    Error = 2,
};

struct RecvResult {
    RecvStatus status = RecvStatus::Error;
    size_t bytes = 0u;       // Real datagram length (full length even if truncated with MSG_TRUNC)
    bool truncated = false;  // True iff MSG_TRUNC was set by kernel
    sockaddr_in src{};
    int err_no = 0;
};

class UdpSocket {
public:
    UdpSocket() noexcept = default;
    ~UdpSocket() noexcept { close_fd(); }

    UdpSocket(const UdpSocket&) = delete;
    UdpSocket& operator=(const UdpSocket&) = delete;

    UdpSocket(UdpSocket&& other) noexcept
        : fd_(other.fd_),
          local_addr_(other.local_addr_),
          eff_rcvbuf_(other.eff_rcvbuf_),
          eff_sndbuf_(other.eff_sndbuf_) {
        other.fd_ = -1;
        other.local_addr_ = {};
        other.eff_rcvbuf_ = 0;
        other.eff_sndbuf_ = 0;
    }

    UdpSocket& operator=(UdpSocket&& other) noexcept {
        if (this != &other) {
            close_fd();
            fd_ = other.fd_;
            local_addr_ = other.local_addr_;
            eff_rcvbuf_ = other.eff_rcvbuf_;
            eff_sndbuf_ = other.eff_sndbuf_;
            other.fd_ = -1;
            other.local_addr_ = {};
            other.eff_rcvbuf_ = 0;
            other.eff_sndbuf_ = 0;
        }
        return *this;
    }

    void close_fd() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    // Explicitly binds AF_INET / SOCK_DGRAM to 127.0.0.1:0 so getsockname() yields
    // a deterministic (AF_INET, 127.0.0.1, ephemeral_port) from packet 0 onward.
    // Checks all setsockopt/getsockopt return codes and accepts kernel-clamped sizes.
    bool open_bound_loopback(int buf_bytes = 4 * 1024 * 1024,
                             bool nonblocking = true,
                             std::string* err = nullptr) {
        close_fd();
        int flags = SOCK_DGRAM | SOCK_CLOEXEC;
        if (nonblocking) {
            flags |= SOCK_NONBLOCK;
        }
        fd_ = ::socket(AF_INET, flags, IPPROTO_UDP);
        if (fd_ < 0) {
            if (err) {
                *err = std::string("socket(AF_INET, SOCK_DGRAM) failed: ") + std::strerror(errno);
            }
            return false;
        }

        if (buf_bytes > 0) {
            if (::setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &buf_bytes, sizeof(buf_bytes)) != 0) {
                if (err) {
                    *err = std::string("setsockopt(SO_RCVBUF) failed: ") + std::strerror(errno);
                }
                close_fd();
                return false;
            }
            if (::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &buf_bytes, sizeof(buf_bytes)) != 0) {
                if (err) {
                    *err = std::string("setsockopt(SO_SNDBUF) failed: ") + std::strerror(errno);
                }
                close_fd();
                return false;
            }
        }

        socklen_t optlen = sizeof(eff_rcvbuf_);
        if (::getsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &eff_rcvbuf_, &optlen) != 0 ||
            optlen != sizeof(eff_rcvbuf_) || eff_rcvbuf_ <= 0) {
            if (err) {
                *err = std::string("getsockopt(SO_RCVBUF) failed: ") + std::strerror(errno);
            }
            close_fd();
            return false;
        }
        optlen = sizeof(eff_sndbuf_);
        if (::getsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &eff_sndbuf_, &optlen) != 0 ||
            optlen != sizeof(eff_sndbuf_) || eff_sndbuf_ <= 0) {
            if (err) {
                *err = std::string("getsockopt(SO_SNDBUF) failed: ") + std::strerror(errno);
            }
            close_fd();
            return false;
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(0);
        if (::bind(fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            if (err) {
                *err = std::string("bind(127.0.0.1:0) failed: ") + std::strerror(errno);
            }
            close_fd();
            return false;
        }

        socklen_t addr_len = sizeof(local_addr_);
        if (::getsockname(fd_, reinterpret_cast<sockaddr*>(&local_addr_), &addr_len) != 0 ||
            addr_len < sizeof(sockaddr_in) ||
            local_addr_.sin_family != AF_INET ||
            local_addr_.sin_addr.s_addr != htonl(INADDR_LOOPBACK) ||
            local_addr_.sin_port == 0) {
            if (err) {
                *err = std::string("getsockname() failed to confirm bound loopback endpoint");
            }
            close_fd();
            return false;
        }
        return true;
    }

    ssize_t send_to(const void* data, size_t len, const sockaddr_in& dst) const noexcept {
        if (fd_ < 0) {
            errno = EBADF;
            return -1;
        }
        for (;;) {
            const ssize_t n = ::sendto(
                fd_, data, len, 0, reinterpret_cast<const sockaddr*>(&dst), sizeof(dst));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            return n;
        }
    }

    // Receives one datagram matching `expected_src` (or any sender if `expected_src == nullptr`)
    // via ::recvmsg(..., MSG_TRUNC | MSG_DONTWAIT) under ONE unified monotonic deadline covering
    // poll, nonblocking receive, EINTR retries, EAGAIN retries, and skipping foreign datagrams.
    RecvResult recv_msg(void* buf,
                        size_t cap,
                        int timeout_ms = 0,
                        const sockaddr_in* expected_src = nullptr) const noexcept {
        RecvResult res{};
        if (fd_ < 0) {
            res.status = RecvStatus::Error;
            res.err_no = EBADF;
            return res;
        }

        const auto deadline = (timeout_ms > 0)
                                  ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms))
                                  : std::chrono::steady_clock::time_point{};
        static constexpr int kMaxZeroTimeoutForeignSkips = 1024;
        static constexpr int kMaxZeroTimeoutEintr = 16;
        int zero_foreign_skips = 0;
        int zero_eintr_retries = 0;

        for (;;) {
            if (timeout_ms > 0 && std::chrono::steady_clock::now() >= deadline) {
                res.status = RecvStatus::Timeout;
                return res;
            }

            sockaddr_in src{};
            iovec iov{};
            iov.iov_base = buf;
            iov.iov_len = cap;
            msghdr msg{};
            msg.msg_name = &src;
            msg.msg_namelen = sizeof(src);
            msg.msg_iov = &iov;
            msg.msg_iovlen = 1;

            const ssize_t n = ::recvmsg(fd_, &msg, MSG_TRUNC | MSG_DONTWAIT);
            if (n >= 0) {
                if (expected_src != nullptr) {
                    const bool match = (msg.msg_namelen >= sizeof(sockaddr_in)) &&
                                       (src.sin_family == expected_src->sin_family) &&
                                       (src.sin_addr.s_addr == expected_src->sin_addr.s_addr) &&
                                       (src.sin_port == expected_src->sin_port);
                    if (!match) {
                        if (timeout_ms <= 0) {
                            if (++zero_foreign_skips >= kMaxZeroTimeoutForeignSkips) {
                                res.status = RecvStatus::Timeout;
                                return res;
                            }
                            continue;
                        }
                        if (std::chrono::steady_clock::now() >= deadline) {
                            res.status = RecvStatus::Timeout;
                            return res;
                        }
                        continue;
                    }
                }
                if (timeout_ms > 0 && std::chrono::steady_clock::now() >= deadline) {
                    res.status = RecvStatus::Timeout;
                    return res;
                }
                res.status = RecvStatus::Ok;
                res.bytes = static_cast<size_t>(n);
                res.truncated = ((msg.msg_flags & MSG_TRUNC) != 0) || (res.bytes > cap);
                res.src = src;
                return res;
            }

            if (errno == EINTR) {
                if (timeout_ms <= 0) {
                    if (++zero_eintr_retries >= kMaxZeroTimeoutEintr) {
                        res.status = RecvStatus::Timeout;
                        return res;
                    }
                    continue;
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    res.status = RecvStatus::Timeout;
                    return res;
                }
                continue;
            }

            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                res.status = RecvStatus::Error;
                res.err_no = errno;
                return res;
            }

            if (timeout_ms <= 0) {
                res.status = RecvStatus::Timeout;
                return res;
            }

            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                res.status = RecvStatus::Timeout;
                return res;
            }
            const auto rem_us =
                std::chrono::duration_cast<std::chrono::microseconds>(deadline - now).count();
            const int wait_ms = static_cast<int>(std::max<int64_t>(1, (rem_us + 999) / 1000));

            pollfd pfd{};
            pfd.fd = fd_;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, wait_ms);
            if (pr < 0) {
                if (errno == EINTR) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        res.status = RecvStatus::Timeout;
                        return res;
                    }
                    continue;
                }
                res.status = RecvStatus::Error;
                res.err_no = errno;
                return res;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                res.status = RecvStatus::Timeout;
                return res;
            }
        }
    }

    bool is_open() const noexcept { return fd_ >= 0; }
    int fd() const noexcept { return fd_; }
    uint16_t local_port() const noexcept { return ntohs(local_addr_.sin_port); }
    const sockaddr_in& local_addr() const noexcept { return local_addr_; }
    int effective_rcvbuf() const noexcept { return eff_rcvbuf_; }
    int effective_sndbuf() const noexcept { return eff_sndbuf_; }

private:
    int fd_ = -1;
    sockaddr_in local_addr_{};
    int eff_rcvbuf_ = 0;
    int eff_sndbuf_ = 0;
};

// ============================================================================
// Channel Configuration, Impairment Engine & Real-UDP Multi-Receiver Channel
// ============================================================================

enum class LossModel : uint8_t {
    None = 0,
    Random = 1,
    Gilbert = 2,
    Blackout = 3,
};

inline const char* loss_model_name(LossModel m) noexcept {
    switch (m) {
        case LossModel::None: return "none";
        case LossModel::Random: return "random";
        case LossModel::Gilbert: return "gilbert";
        case LossModel::Blackout: return "blackout";
    }
    return "unknown";
}

inline bool parse_loss_model(std::string_view s, LossModel& out) noexcept {
    if (s == "none") {
        out = LossModel::None;
        return true;
    }
    if (s == "random" || s == "bernoulli") {
        out = LossModel::Random;
        return true;
    }
    if (s == "gilbert" || s == "ge" || s == "gilbert-elliott") {
        out = LossModel::Gilbert;
        return true;
    }
    if (s == "blackout" || s == "burst") {
        out = LossModel::Blackout;
        return true;
    }
    return false;
}

struct ChannelConfig {
    uint64_t seed = 0x5E4BA12026ULL;
    LossModel loss_model = LossModel::None;

    // Random & Gilbert-Elliott parameters:
    //   Gilbert initial state: Good (in_bad_state == false).
    //   Gilbert transitions use a dedicated loss RNG that advances strictly once per
    //   sender tx_index (isolated from blackout overlays and survivor impairments).
    double loss_rate = 0.0;        // [0.0, 1.0) non-Gilbert; [0.0, 1.0] Gilbert (1.0 requires unit loss in every positive-prob state)
    double mean_burst = 1.0;       // Gilbert mean bad-state burst length (>= 1.0)
    std::optional<double> p_good_to_bad{};  // Optional explicit Gilbert p_gb in [0, 1]
    std::optional<double> p_bad_to_good{};  // Optional explicit Gilbert p_bg in [0, 1]
    double p_loss_good = 0.0;      // Loss probability in Good state (default 0.0)
    double p_loss_bad = 1.0;       // Loss probability in Bad state (default 1.0)

    // Deterministic blackout window(s):
    // Active whenever loss_model == Blackout OR blackout_len > 0 (composes with Random/Gilbert).
    uint64_t blackout_start = 0u;   // 0-based pre-gate sender tx_index where first blackout starts
    uint64_t blackout_len = 0u;     // Contiguous dropped datagrams E (e.g., 32, 128, 256, 512)
    uint64_t blackout_period = 0u;  // 0 = single blackout; >0 = repeats every blackout_period datagrams

    // Order-independent CLI alias & explicit-target tracking:
    bool has_explicit_loss_rate = false;
    bool has_explicit_mean_burst = false;
    bool has_burst_len_alias = false;
    double burst_len_alias = 0.0;

    // Reordering, duplication, propagation delay & jitter:
    double reorder_prob = 0.0;          // Probability a surviving datagram is delayed/reordered
    double reorder_max_delay_ms = 0.0;  // Max extra reorder delay (ms); 0 -> 15.0 ms when reorder_prob > 0
    double dup_prob = 0.0;              // Probability a surviving datagram is duplicated
    double base_delay_ms = 0.0;         // Baseline one-way propagation delay (ms)
    double jitter_ms = 0.0;             // Uniform [0, jitter_ms] added jitter (ms)

    // Bandwidth pacing & clock mode:
    double rate_mbps = 0.0;        // 0 = unpaced; >0 in [1e-6, 1e9] = fractional-credit token bucket
    bool multicast_pacing = true;  // true = 1 shared broadcast debit per send; false = N unicast debits
    bool realtime_pacing = false;  // false = virtual-time accelerated over real UDP; true = sleep_until

    // Receiver late-join gate (default for single-receiver open()):
    //   join_after_packets: pre-gate sender tx_index threshold.
    //   join_delay_ms: per-copy arrival-time threshold (drop copies arriving < join_delay_ms).
    double join_delay_ms = 0.0;
    uint64_t join_after_packets = 0u;

    // Bounded flight-queue backpressure limits (total queued across all receivers):
    size_t max_in_flight_bytes = 64u * 1024u * 1024u;
    size_t max_in_flight_packets = 65536u;

    // Socket buffer request:
    int socket_buf_bytes = 4 * 1024 * 1024;
};

inline constexpr double kMaxBlackoutCountDbl = 1e12;
inline constexpr uint64_t kMaxBlackoutCountU64 = 1000000000000ULL;

struct GilbertParams {
    double p_gb = 0.0;
    double p_bg = 1.0;
    double effective_loss_rate = 0.0;
    double effective_survival_rate = 1.0;  // Direct pi_good*(1-p_loss_good) + pi_bad*(1-p_loss_bad)
};

inline double resolve_effective_mean_burst(const ChannelConfig& cfg) noexcept {
    if (cfg.loss_model != LossModel::Blackout && cfg.has_burst_len_alias) {
        return cfg.burst_len_alias;
    }
    return cfg.mean_burst;
}

inline bool resolve_and_validate_blackout_len(const ChannelConfig& cfg,
                                              uint64_t& out_len,
                                              std::string& err) {
    if (cfg.blackout_len > 0u) {
        if (cfg.blackout_len > kMaxBlackoutCountU64) {
            err = "blackout_len must be in [0, 1e12]";
            out_len = 0u;
            return false;
        }
        out_len = cfg.blackout_len;
        return true;
    }
    if (cfg.loss_model == LossModel::Blackout) {
        const double eff_b = cfg.has_burst_len_alias ? cfg.burst_len_alias : cfg.mean_burst;
        if (!std::isfinite(eff_b) || eff_b < 1.0 || eff_b > kMaxBlackoutCountDbl) {
            err = "Effective blackout count must be finite and in [1.0, 1e12]";
            out_len = 0u;
            return false;
        }
        out_len = static_cast<uint64_t>(std::llround(eff_b));
        return true;
    }
    out_len = 0u;
    return true;
}

inline uint64_t resolve_effective_blackout_len(const ChannelConfig& cfg) noexcept {
    uint64_t out_len = 0u;
    std::string ignored;
    if (!resolve_and_validate_blackout_len(cfg, out_len, ignored)) {
        return 0u;
    }
    return out_len;
}

inline bool derive_and_validate_gilbert(const ChannelConfig& cfg,
                                        GilbertParams& out,
                                        std::string& err) {
    if (!std::isfinite(cfg.p_loss_good) || cfg.p_loss_good < 0.0 || cfg.p_loss_good > 1.0 ||
        !std::isfinite(cfg.p_loss_bad) || cfg.p_loss_bad < 0.0 || cfg.p_loss_bad > 1.0) {
        err = "Gilbert p_loss_good and p_loss_bad must be finite and in [0.0, 1.0]";
        return false;
    }
    if (!std::isfinite(cfg.loss_rate) || cfg.loss_rate < 0.0 || cfg.loss_rate > 1.0) {
        err = "Gilbert loss_rate must be finite and in [0.0, 1.0]";
        return false;
    }

    const double eff_mean_burst = resolve_effective_mean_burst(cfg);
    if (!std::isfinite(eff_mean_burst) || eff_mean_burst < 1.0 || eff_mean_burst > kMaxBlackoutCountDbl) {
        err = "Gilbert mean_burst must be finite and in [1.0, 1e12]";
        return false;
    }

    const bool has_explicit_burst =
        cfg.has_explicit_mean_burst || cfg.has_burst_len_alias || (cfg.mean_burst != 1.0);
    const double p_bg = cfg.p_bad_to_good.has_value() ? *cfg.p_bad_to_good : (1.0 / eff_mean_burst);
    if (!std::isfinite(p_bg) || p_bg < 0.0 || p_bg > 1.0) {
        err = "Gilbert p_bad_to_good must be in [0.0, 1.0]";
        return false;
    }
    if (cfg.p_bad_to_good.has_value() && has_explicit_burst) {
        const double expected_p_bg = 1.0 / eff_mean_burst;
        if (p_bg != expected_p_bg) {
            std::ostringstream oss;
            oss << "Gilbert explicit p_bad_to_good=" << p_bg
                << " conflicts with explicit mean_burst=" << eff_mean_burst
                << " (expected p_bg=1/mean_burst=" << expected_p_bg << ")";
            err = oss.str();
            return false;
        }
    }

    double p_gb = 0.0;
    if (cfg.p_good_to_bad.has_value()) {
        p_gb = *cfg.p_good_to_bad;
    } else {
        const double lo_loss = std::min(cfg.p_loss_good, cfg.p_loss_bad);
        const double hi_loss = std::max(cfg.p_loss_good, cfg.p_loss_bad);
        if (cfg.loss_rate < lo_loss || cfg.loss_rate > hi_loss) {
            err = "Gilbert loss_rate must lie between p_loss_good and p_loss_bad";
            return false;
        }
        if (cfg.p_loss_good == cfg.p_loss_bad) {
            // Equal state losses match cfg.loss_rate; avoid picking invalid (0, 0) when p_bg == 0.
            p_gb = (p_bg == 0.0) ? 1.0 : 0.0;
        } else if (cfg.loss_rate == cfg.p_loss_good) {
            p_gb = 0.0;
        } else if (cfg.loss_rate == cfg.p_loss_bad) {
            if (p_bg == 0.0) {
                p_gb = 1.0;
            } else {
                err = "Gilbert loss_rate == p_loss_bad requires p_bad_to_good == 0";
                return false;
            }
        } else {
            if (p_bg == 0.0) {
                err = "Gilbert p_bad_to_good == 0 cannot achieve an interior stationary loss_rate";
                return false;
            }
            // Direct interior odds ratio avoids rounding intermediate pi_b to 1 near p_loss_bad
            // and handles both normal (p_loss_good < p_loss_bad) and reversed state losses.
            p_gb = ((cfg.loss_rate - cfg.p_loss_good) / (cfg.p_loss_bad - cfg.loss_rate)) * p_bg;
            if (std::isfinite(p_gb) && p_gb > 1.0) {
                // Evaluate the feasible endpoint p_gb == 1.0; exact forward check below accepts
                // boundary rates like (mean_burst=4, loss_rate=0.8) while rejecting infeasible targets.
                p_gb = 1.0;
            }
        }
    }

    if (!std::isfinite(p_gb) || p_gb < 0.0 || p_gb > 1.0) {
        std::ostringstream oss;
        oss << "Invalid Gilbert parameters: p_good_to_bad=" << p_gb
            << " is outside [0.0, 1.0] (increase --mean-burst or lower --loss-rate)";
        err = oss.str();
        return false;
    }

    if (p_gb == 0.0 && p_bg == 0.0) {
        err = "Invalid Gilbert transitions: p_good_to_bad and p_bad_to_good cannot both be 0";
        return false;
    }

    // Compute reachable stationary/absorbing effective loss & survival directly from state probabilities
    // starting from Good (in_bad_state == false), avoiding (1 - eff_loss) underflow near p_bg -> 0
    // and clamping each convex combination to the closed interval between its two state values.
    double eff_loss = cfg.p_loss_good;
    double eff_surv = 1.0 - cfg.p_loss_good;
    bool is_absorbing = false;
    if (p_gb == 0.0) {
        eff_loss = cfg.p_loss_good;         // Initial Good state is absorbing
        eff_surv = 1.0 - cfg.p_loss_good;
        is_absorbing = true;
    } else if (p_bg == 0.0) {
        eff_loss = cfg.p_loss_bad;          // Bad state is absorbing and reachable from Good
        eff_surv = 1.0 - cfg.p_loss_bad;
        is_absorbing = true;
    } else {
        const double sum_p = p_gb + p_bg;
        const double pi_g = p_bg / sum_p;
        const double pi_b = p_gb / sum_p;
        const double raw_loss = pi_g * cfg.p_loss_good + pi_b * cfg.p_loss_bad;
        eff_loss = std::clamp(raw_loss,
                              std::min(cfg.p_loss_good, cfg.p_loss_bad),
                              std::max(cfg.p_loss_good, cfg.p_loss_bad));
        const double surv_g = 1.0 - cfg.p_loss_good;
        const double surv_b = 1.0 - cfg.p_loss_bad;
        const double raw_surv = pi_g * surv_g + pi_b * surv_b;
        eff_surv = std::clamp(raw_surv, std::min(surv_g, surv_b), std::max(surv_g, surv_b));
    }

    // Verify consistency against every supplied target loss_rate after deriving transitions.
    // Structural endpoint checks run first so floating-point rounding (e.g. 1 + 2^-53 == 1)
    // cannot mask a reachable Good state under loss_rate=1 or reachable Bad state under loss_rate=0.
    if (cfg.has_explicit_loss_rate || cfg.loss_rate != 0.0) {
        const bool good_pos = (p_gb == 0.0) || (p_bg > 0.0);
        const bool bad_pos = (p_gb > 0.0);
        if (cfg.loss_rate == 1.0) {
            if ((good_pos && cfg.p_loss_good < 1.0) || (bad_pos && cfg.p_loss_bad < 1.0)) {
                err = "Gilbert loss_rate=1.0 requires unit loss in every state with positive stationary probability";
                return false;
            }
        } else if (cfg.loss_rate == 0.0) {
            if ((good_pos && cfg.p_loss_good > 0.0) || (bad_pos && cfg.p_loss_bad > 0.0)) {
                err = "Gilbert loss_rate=0.0 requires zero loss in every state with positive stationary probability";
                return false;
            }
        }
        const bool exact_required =
            is_absorbing || cfg.p_good_to_bad.has_value() || (p_gb == 1.0);
        const double scale = std::max(std::abs(eff_loss), std::abs(cfg.loss_rate));
        const bool mismatch =
            exact_required
                ? (eff_loss != cfg.loss_rate)
                : (std::abs(eff_loss - cfg.loss_rate) >
                   16.0 * std::numeric_limits<double>::epsilon() * scale);
        if (mismatch) {
            std::ostringstream oss;
            oss << "Gilbert transitions (p_gb=" << p_gb << ", p_bg=" << p_bg
                << ") produce effective loss " << eff_loss
                << ", conflicting with target loss_rate=" << cfg.loss_rate;
            err = oss.str();
            return false;
        }
    }

    out.p_gb = p_gb;
    out.p_bg = p_bg;
    out.effective_loss_rate = eff_loss;
    out.effective_survival_rate = eff_surv;
    return true;
}

inline bool validate_channel_config(const ChannelConfig& cfg, std::string& err) {
    auto finite_check = [&](double v, const char* name) -> bool {
        if (!std::isfinite(v)) {
            err = std::string("ChannelConfig.") + name + " must be finite";
            return false;
        }
        return true;
    };
    if (!finite_check(cfg.loss_rate, "loss_rate") ||
        !finite_check(cfg.mean_burst, "mean_burst") ||
        (cfg.p_good_to_bad.has_value() && !finite_check(*cfg.p_good_to_bad, "p_good_to_bad")) ||
        (cfg.p_bad_to_good.has_value() && !finite_check(*cfg.p_bad_to_good, "p_bad_to_good")) ||
        !finite_check(cfg.p_loss_good, "p_loss_good") ||
        !finite_check(cfg.p_loss_bad, "p_loss_bad") ||
        !finite_check(cfg.burst_len_alias, "burst_len") ||
        !finite_check(cfg.reorder_prob, "reorder_prob") ||
        !finite_check(cfg.reorder_max_delay_ms, "reorder_max_delay_ms") ||
        !finite_check(cfg.dup_prob, "dup_prob") ||
        !finite_check(cfg.base_delay_ms, "base_delay_ms") ||
        !finite_check(cfg.jitter_ms, "jitter_ms") ||
        !finite_check(cfg.rate_mbps, "rate_mbps") ||
        !finite_check(cfg.join_delay_ms, "join_delay_ms")) {
        return false;
    }
    if (cfg.loss_model == LossModel::Gilbert) {
        if (cfg.loss_rate < 0.0 || cfg.loss_rate > 1.0) {
            err = "Gilbert loss_rate must be in [0.0, 1.0]";
            return false;
        }
    } else if (cfg.loss_rate < 0.0 || cfg.loss_rate >= 1.0) {
        err = "loss_rate must be in [0.0, 1.0)";
        return false;
    }
    if (cfg.mean_burst < 1.0 || cfg.mean_burst > kMaxBlackoutCountDbl) {
        err = "mean_burst must be in [1.0, 1e12]";
        return false;
    }
    if (cfg.has_burst_len_alias && (cfg.burst_len_alias < 1.0 || cfg.burst_len_alias > kMaxBlackoutCountDbl)) {
        err = "burst_len must be in [1.0, 1e12]";
        return false;
    }
    {
        uint64_t eff_blackout = 0u;
        if (!resolve_and_validate_blackout_len(cfg, eff_blackout, err)) {
            return false;
        }
    }
    if (cfg.p_good_to_bad.has_value() && (*cfg.p_good_to_bad < 0.0 || *cfg.p_good_to_bad > 1.0)) {
        err = "p_good_to_bad must be in [0.0, 1.0]";
        return false;
    }
    if (cfg.p_bad_to_good.has_value() && (*cfg.p_bad_to_good < 0.0 || *cfg.p_bad_to_good > 1.0)) {
        err = "p_bad_to_good must be in [0.0, 1.0]";
        return false;
    }
    if (cfg.p_loss_good < 0.0 || cfg.p_loss_good > 1.0 ||
        cfg.p_loss_bad < 0.0 || cfg.p_loss_bad > 1.0) {
        err = "p_loss_good and p_loss_bad must be in [0.0, 1.0]";
        return false;
    }
    if (cfg.loss_model == LossModel::Gilbert) {
        GilbertParams gp{};
        if (!derive_and_validate_gilbert(cfg, gp, err)) {
            return false;
        }
    }
    if (cfg.reorder_prob < 0.0 || cfg.reorder_prob > 1.0) {
        err = "reorder_prob must be in [0.0, 1.0]";
        return false;
    }
    if (cfg.dup_prob < 0.0 || cfg.dup_prob > 1.0) {
        err = "dup_prob must be in [0.0, 1.0]";
        return false;
    }
    if (cfg.reorder_max_delay_ms < 0.0 || cfg.reorder_max_delay_ms > kMaxDelayMs ||
        cfg.base_delay_ms < 0.0 || cfg.base_delay_ms > kMaxDelayMs ||
        cfg.jitter_ms < 0.0 || cfg.jitter_ms > kMaxDelayMs ||
        cfg.join_delay_ms < 0.0 || cfg.join_delay_ms > kMaxDelayMs) {
        err = "delays, jitter, and join_delay_ms must be in [0, 1e9] ms";
        return false;
    }
    if (cfg.rate_mbps < 0.0 ||
        (cfg.rate_mbps > 0.0 && (cfg.rate_mbps < kMinPacingRateMbps || cfg.rate_mbps > kMaxPacingRateMbps))) {
        err = "rate_mbps must be 0 (unpaced) or in [1e-6, 1e9] Mbps";
        return false;
    }
    if (cfg.max_in_flight_bytes < kMaxIpv4PacketBytes || cfg.max_in_flight_packets < 16u) {
        err = "max_in_flight_bytes must be >= 65535 and max_in_flight_packets >= 16";
        return false;
    }
    if (cfg.socket_buf_bytes < 4096) {
        err = "socket_buf_bytes must be >= 4096";
        return false;
    }
    return true;
}

struct ReceiverJoinSpec {
    std::string name;
    double join_delay_ms = 0.0;
    uint64_t join_after_packets = 0u;  // Compared against pre-gate sender tx_index
    uint64_t impairment_seed = 0u;     // 0 -> stable substream derived purely from (cfg.seed, rx_idx)
    bool independent_loss = false;     // false = shared multicast link trace; true = independent per-rx trace
};

struct ReceivedDatagram {
    std::vector<uint8_t> payload;
    uint64_t tx_index = 0u;
    uint64_t send_time_us = 0u;
    uint64_t arrival_time_us = 0u;
    uint64_t wall_recv_ns = 0u;
    size_t wire_bytes = 0u;
    bool was_reordered = false;
    bool was_duplicated = false;
};

struct SenderStats {
    uint64_t tx_submitted = 0u;      // Single emitted stream packet count (never multiplied by N)
    uint64_t tx_payload_bytes = 0u;  // Single emitted stream payload bytes
    uint64_t tx_wire_bytes = 0u;     // Single emitted stream wire bytes (+28 B IP+UDP)
    uint64_t first_send_time_us = 0u;
    uint64_t last_send_time_us = 0u;
    double wall_elapsed_ms = 0.0;
};

struct ChannelStats {
    uint64_t tx_submitted = 0u;          // Sender emitted stream packet count
    uint64_t expected_deliveries = 0u;   // Surviving copies admitted past join & impairment gates
    uint64_t udp_sent_datagrams = 0u;    // Actual ::sendto() datagrams sent to this receiver
    uint64_t udp_recv_datagrams = 0u;    // Actual verified ::recvmsg() datagrams received
    uint64_t dropped_impairment = 0u;    // Dropped by loss model (random/gilbert/blackout)
    uint64_t dropped_late_join = 0u;     // Dropped by receiver late-join gate
    uint64_t reordered_datagrams = 0u;   // Datagrams delayed by reorder engine
    uint64_t duplicated_datagrams = 0u;  // Extra duplicate datagrams injected
    uint64_t kernel_udp_drops = 0u;      // Reconciled kernel loss count (must be 0!)
    uint64_t tx_payload_bytes = 0u;      // Sender emitted stream payload bytes
    uint64_t tx_wire_bytes = 0u;         // Sender emitted stream wire bytes (+28 B IP+UDP)
    uint64_t rx_payload_bytes = 0u;      // Received UDP payload bytes
    uint64_t rx_wire_bytes = 0u;         // Received UDP wire bytes (+28 B IP+UDP)
    uint64_t last_sim_time_us = 0u;      // Final simulated clock (us)
    double wall_elapsed_ms = 0.0;
};

struct ImpairmentDecision {
    bool dropped = false;
    bool overflow = false;
    bool reordered = false;
    bool duplicated = false;
    uint64_t arrival_time_us = 0u;
    uint64_t dup_arrival_time_us = 0u;
};

class ImpairmentEngine {
public:
    bool init(const ChannelConfig& cfg, uint64_t seed_override = 0u, std::string* err = nullptr) {
        cfg_ = cfg;
        const uint64_t s = (seed_override != 0u) ? seed_override : cfg.seed;
        // Strict stream isolation: loss transitions NEVER share RNG state with survivor impairments.
        loss_rng_ = SimRng(mix_seed(s, 0x4C4F5353524E47ULL));
        survivor_seed_ = mix_seed(s, 0x53555256524E47ULL);
        in_bad_state_ = false;  // Explicit initial Gilbert state: Good.

        effective_blackout_len_ = resolve_effective_blackout_len(cfg_);

        if (cfg_.loss_model == LossModel::Gilbert) {
            GilbertParams gp{};
            std::string gerr;
            if (!derive_and_validate_gilbert(cfg_, gp, gerr)) {
                if (err) {
                    *err = gerr;
                }
                return false;
            }
            p_gb_ = gp.p_gb;
            p_bg_ = gp.p_bg;
        } else {
            p_gb_ = 0.0;
            p_bg_ = 1.0;
        }
        return true;
    }

    ImpairmentDecision evaluate(uint64_t tx_index, uint64_t tx_time_us) noexcept {
        ImpairmentDecision dec{};

        // Deterministic blackout check.
        bool blackout_drop = false;
        if (effective_blackout_len_ > 0u && tx_index >= cfg_.blackout_start) {
            const uint64_t delta = tx_index - cfg_.blackout_start;
            if (cfg_.blackout_period == 0u) {
                blackout_drop = (delta < effective_blackout_len_);
            } else {
                blackout_drop = ((delta % cfg_.blackout_period) < effective_blackout_len_);
            }
        }

        // Background stochastic loss check on dedicated loss_rng_ (strictly invariant to blackout & survivor RNG).
        bool stochastic_drop = false;
        if (cfg_.loss_model == LossModel::Random) {
            stochastic_drop = loss_rng_.bernoulli(cfg_.loss_rate);
        } else if (cfg_.loss_model == LossModel::Gilbert) {
            if (in_bad_state_) {
                if (loss_rng_.bernoulli(p_bg_)) {
                    in_bad_state_ = false;
                }
            } else {
                if (loss_rng_.bernoulli(p_gb_)) {
                    in_bad_state_ = true;
                }
            }
            stochastic_drop = loss_rng_.bernoulli(in_bad_state_ ? cfg_.p_loss_bad : cfg_.p_loss_good);
        }

        // Per-tx_index survivor impairment stream (jitter, reorder, duplication) completely decoupled from loss_rng_.
        // Compute counterfactual arrival timestamps even when dropped so arrival-time late-join gating
        // classifies dropped vs surviving packets consistently without perturbing loss_rng_.
        SimRng surv_rng(mix_seed(survivor_seed_, tx_index, 0x53555256504B54ULL));

        double delay_ms = cfg_.base_delay_ms;
        if (cfg_.jitter_ms > 0.0) {
            delay_ms += surv_rng.next_double() * cfg_.jitter_ms;
        }
        if (cfg_.reorder_prob > 0.0 && surv_rng.bernoulli(cfg_.reorder_prob)) {
            const double max_r = (cfg_.reorder_max_delay_ms > 0.0) ? cfg_.reorder_max_delay_ms : 15.0;
            delay_ms += surv_rng.next_double() * max_r;
            dec.reordered = true;
        }

        const double delay_us_dbl = std::max(0.0, delay_ms) * 1000.0;
        if (!std::isfinite(delay_us_dbl) || delay_us_dbl > static_cast<double>(kMaxSimTimeUs)) {
            dec.overflow = true;
            return dec;
        }
        const uint64_t delay_us = static_cast<uint64_t>(std::llround(delay_us_dbl));
        if (tx_time_us > kMaxSimTimeUs || delay_us > kMaxSimTimeUs - tx_time_us) {
            dec.overflow = true;
            return dec;
        }
        dec.arrival_time_us = tx_time_us + delay_us;

        if (cfg_.dup_prob > 0.0 && surv_rng.bernoulli(cfg_.dup_prob)) {
            dec.duplicated = true;
            const uint64_t dup_delta = surv_rng.uniform_u64(100u, 2000u);
            if (dup_delta > kMaxSimTimeUs - dec.arrival_time_us) {
                dec.overflow = true;
                return dec;
            }
            dec.dup_arrival_time_us = dec.arrival_time_us + dup_delta;
        }

        if (blackout_drop || stochastic_drop) {
            dec.dropped = true;
            dec.reordered = false;
        }
        return dec;
    }

    double gilbert_p_gb() const noexcept { return p_gb_; }
    double gilbert_p_bg() const noexcept { return p_bg_; }
    uint64_t effective_blackout_len() const noexcept { return effective_blackout_len_; }

private:
    ChannelConfig cfg_{};
    SimRng loss_rng_{};
    uint64_t survivor_seed_ = 0u;
    bool in_bad_state_ = false;
    double p_gb_ = 0.0;
    double p_bg_ = 1.0;
    uint64_t effective_blackout_len_ = 0u;
};

class UdpChannel {
public:
    UdpChannel() = default;

    bool open(const ChannelConfig& cfg, size_t num_receivers = 1u, std::string* err = nullptr) {
        std::vector<ReceiverJoinSpec> specs;
        specs.reserve(num_receivers);
        for (size_t i = 0; i < num_receivers; ++i) {
            ReceiverJoinSpec spec;
            spec.name = "rx" + std::to_string(i);
            spec.join_delay_ms = cfg.join_delay_ms;
            spec.join_after_packets = cfg.join_after_packets;
            spec.independent_loss = false;
            specs.push_back(std::move(spec));
        }
        return open(cfg, specs, err);
    }

    // Transactional RAII open(): constructs all sockets & endpoints in temporaries before committing,
    // so any failure leaves *this unchanged (never half-open).
    bool open(const ChannelConfig& cfg,
              const std::vector<ReceiverJoinSpec>& receivers,
              std::string* err = nullptr) {
        std::string verr;
        if (!validate_channel_config(cfg, verr)) {
            if (err) {
                *err = verr;
            }
            return false;
        }
        if (receivers.empty()) {
            if (err) {
                *err = "UdpChannel requires at least 1 receiver";
            }
            return false;
        }

        ImpairmentEngine new_shared;
        if (!new_shared.init(cfg, cfg.seed, err)) {
            return false;
        }

        UdpSocket new_sender;
        if (!new_sender.open_bound_loopback(cfg.socket_buf_bytes, /*nonblocking=*/false, err)) {
            return false;
        }

        std::vector<ReceiverEndpoint> new_receivers;
        new_receivers.resize(receivers.size());
        for (size_t i = 0; i < receivers.size(); ++i) {
            auto& rx = new_receivers[i];
            rx.spec = receivers[i];
            if (rx.spec.name.empty()) {
                rx.spec.name = "rx" + std::to_string(i);
            }
            if (!std::isfinite(rx.spec.join_delay_ms) ||
                rx.spec.join_delay_ms < 0.0 ||
                rx.spec.join_delay_ms > kMaxDelayMs) {
                if (err) {
                    *err = "ReceiverJoinSpec.join_delay_ms must be finite and in [0, 1e9] ms";
                }
                return false;
            }
            rx.join_time_us = static_cast<uint64_t>(std::llround(rx.spec.join_delay_ms * 1000.0));
            const uint64_t rx_seed = (rx.spec.impairment_seed != 0u)
                                         ? rx.spec.impairment_seed
                                         : mix_seed(cfg.seed, static_cast<uint64_t>(i), 0x5258494D50ULL);
            if (!rx.impairment.init(cfg, rx_seed, err)) {
                return false;
            }
            if (!rx.sock.open_bound_loopback(cfg.socket_buf_bytes, /*nonblocking=*/true, err)) {
                return false;
            }
        }

        std::vector<uint8_t> new_scratch(kMaxUdpDatagramBytes + 64u, 0u);

        // All allocations & binds succeeded — commit transactionally (no throwing ops below).
        cfg_ = cfg;
        shared_impairment_ = std::move(new_shared);
        sender_sock_ = std::move(new_sender);
        receivers_ = std::move(new_receivers);
        recv_scratch_ = std::move(new_scratch);

        tx_index_ = 0u;
        next_order_ = 0u;
        committed_time_us_ = 0u;
        next_auto_send_us_ = 0u;
        in_flight_bytes_ = 0u;
        in_flight_packets_ = 0u;
        last_send_backpressured_ = false;
        sender_stats_ = {};

        bucket_capacity_bytes_ = static_cast<double>(kMaxIpv4PacketBytes);
        token_bytes_ = bucket_capacity_bytes_;
        bucket_whole_us_ = 0u;
        bucket_frac_us_ = 0.0;
        wall_start_ = std::chrono::steady_clock::now();
        return true;
    }

    // Predicts the exact paced departure timestamp (us) for a datagram of `len` bytes
    // submitted at `app_send_time_us` WITHOUT mutating any channel state.
    bool predict_departure_time_us(size_t len,
                                   uint64_t app_send_time_us,
                                   uint64_t& out_departure_us,
                                   std::string* err = nullptr) const {
        if (!sender_sock_.is_open() || receivers_.empty()) {
            if (err) {
                *err = "UdpChannel is not open";
            }
            return false;
        }
        if (len > kMaxUdpDatagramBytes) {
            if (err) {
                *err = "UDP datagram length out of valid IPv4 range [0, 65507]";
            }
            return false;
        }
        PacingStep step{};
        if (!compute_pacing_step(len, app_send_time_us, step, err)) {
            return false;
        }
        out_departure_us = step.paced_departure_us;
        return true;
    }

    struct SendAdmissionCheck {
        bool would_admit = false;          // True iff send() at app_send_time_us would commit without backpressure
        bool backpressured = false;        // True iff rejection is strictly recoverable queue occupancy
        uint64_t paced_departure_us = 0u;  // Exact paced departure time at app_send_time_us
        uint64_t next_drain_time_us = 0u;  // Earliest pending arrival > paced_departure_us freeing capacity
    };

    // Non-mutating preflight matching send()'s exact pacing, impairment evaluation (on copied
    // RNG state), due-packet subtraction, and overflow-safe capacity bounds. Returns false only
    // on fatal precondition errors (closed channel, length > 65507, pacing/arrival overflow).
    bool check_send_admission(size_t len,
                              uint64_t app_send_time_us,
                              SendAdmissionCheck& out,
                              std::string* err = nullptr) const {
        out = {};
        if (!sender_sock_.is_open() || receivers_.empty()) {
            if (err) {
                *err = "UdpChannel is not open";
            }
            return false;
        }
        if (len > kMaxUdpDatagramBytes) {
            if (err) {
                *err = "UDP datagram length out of valid IPv4 range [0, 65507]";
            }
            return false;
        }
        PacingStep pstep{};
        if (!compute_pacing_step(len, app_send_time_us, pstep, err)) {
            return false;
        }
        const uint64_t paced_departure_us = pstep.paced_departure_us;
        out.paced_departure_us = paced_departure_us;

        const uint64_t cur_tx_idx = tx_index_;
        bool uses_shared = false;
        for (const auto& rx : receivers_) {
            if (!rx.spec.independent_loss) {
                uses_shared = true;
                break;
            }
        }
        ImpairmentDecision shared_dec{};
        if (uses_shared) {
            ImpairmentEngine shared_copy = shared_impairment_;
            shared_dec = shared_copy.evaluate(cur_tx_idx, paced_departure_us);
            if (shared_dec.overflow) {
                if (err) {
                    *err = "Impairment arrival timestamp overflows safe simulated clock horizon";
                }
                return false;
            }
        }

        size_t actual_new_copies = 0u;
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            const auto& rx = receivers_[rx_id];
            ImpairmentDecision dec{};
            if (rx.spec.independent_loss) {
                ImpairmentEngine rx_copy = rx.impairment;
                dec = rx_copy.evaluate(cur_tx_idx, paced_departure_us);
                if (dec.overflow) {
                    if (err) {
                        *err = "Per-receiver impairment arrival timestamp overflows clock horizon";
                    }
                    return false;
                }
            } else {
                dec = shared_dec;
            }
            const bool orig_admitted = (dec.arrival_time_us >= rx.join_time_us);
            const bool dup_admitted = dec.duplicated && (dec.dup_arrival_time_us >= rx.join_time_us);
            if (cur_tx_idx >= rx.spec.join_after_packets && !dec.dropped) {
                if (orig_admitted) {
                    actual_new_copies++;
                }
                if (dup_admitted) {
                    actual_new_copies++;
                }
            }
        }

        if (actual_new_copies == 0u) {
            out.would_admit = true;
            return true;
        }

        size_t total_due_copies = 0u;
        size_t total_due_bytes = 0u;
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            const DuePendingStats due = count_due_pending(receivers_[rx_id].pending, paced_departure_us);
            total_due_copies += due.count;
            total_due_bytes += due.bytes;
        }

        const size_t rem_packets = in_flight_packets_ - total_due_copies;
        const size_t rem_bytes = in_flight_bytes_ - total_due_bytes;
        const bool bytes_overflow_empty =
            (len > 0u) && (actual_new_copies > cfg_.max_in_flight_bytes / len);
        const bool fits_when_empty =
            (actual_new_copies <= cfg_.max_in_flight_packets) && !bytes_overflow_empty;
        const size_t actual_new_bytes = bytes_overflow_empty ? 0u : (actual_new_copies * len);
        const bool exceeds_packets =
            (actual_new_copies > cfg_.max_in_flight_packets) ||
            (rem_packets > cfg_.max_in_flight_packets - actual_new_copies);
        const bool exceeds_bytes =
            bytes_overflow_empty ||
            (rem_bytes > cfg_.max_in_flight_bytes - actual_new_bytes);

        if (!exceeds_packets && !exceeds_bytes) {
            out.would_admit = true;
            return true;
        }

        const bool has_remaining_pending = (in_flight_packets_ > total_due_copies);
        out.would_admit = false;
        out.backpressured = fits_when_empty && has_remaining_pending;
        if (out.backpressured) {
            uint64_t next_after = 0u;
            if (peek_earliest_pending_arrival_after_us(paced_departure_us, next_after)) {
                out.next_drain_time_us = next_after;
            }
        }
        return true;
    }

    bool peek_paced_departure_us(size_t len,
                                 uint64_t app_send_time_us,
                                 uint64_t& out_departure_us,
                                 std::string* err = nullptr) const {
        return predict_departure_time_us(len, app_send_time_us, out_departure_us, err);
    }

    // Submit one pure application/codec UDP datagram (snapshotted immediately before return).
    // Evaluates pacing, impairment decisions, overflow, and exact post-due flight capacity
    // BEFORE pumping or mutating any channel state. Always pumps due deliveries on commit.
    bool send(const uint8_t* data,
              size_t len,
              uint64_t app_send_time_us = kAutoSendTime,
              std::string* err = nullptr) {
        last_send_backpressured_ = false;
        if (!sender_sock_.is_open() || receivers_.empty()) {
            if (err) {
                *err = "UdpChannel is not open";
            }
            return false;
        }
        if ((data == nullptr && len > 0u) || len > kMaxUdpDatagramBytes) {
            if (err) {
                *err = "UDP datagram length out of valid IPv4 range [0, 65507]";
            }
            return false;
        }

        const size_t wire_bytes = len + kIpv4UdpHeaderBytes;
        PacingStep pstep{};
        if (!compute_pacing_step(len, app_send_time_us, pstep, err)) {
            return false;
        }
        const uint64_t paced_departure_us = pstep.paced_departure_us;
        const uint64_t next_whole_us = pstep.next_whole_us;
        const double next_frac_us = pstep.next_frac_us;
        const double next_token_bytes = pstep.next_token_bytes;
        const uint64_t next_auto = pstep.next_auto;

        // Evaluate ONLY the impairment decisions actually used on copied RNG state & check overflow
        // BEFORE pumping, allocating payloads, or mutating any channel state!
        const uint64_t cur_tx_idx = tx_index_;
        bool uses_shared = false;
        for (const auto& rx : receivers_) {
            if (!rx.spec.independent_loss) {
                uses_shared = true;
                break;
            }
        }
        ImpairmentEngine shared_copy;
        ImpairmentDecision shared_dec{};
        if (uses_shared) {
            shared_copy = shared_impairment_;
            shared_dec = shared_copy.evaluate(cur_tx_idx, paced_departure_us);
            if (shared_dec.overflow) {
                if (err) {
                    *err = "Impairment arrival timestamp overflows safe simulated clock horizon";
                }
                return false;
            }
        }

        std::vector<ImpairmentDecision> rx_decs(receivers_.size());
        std::vector<ImpairmentEngine> rx_eng_copies;
        rx_eng_copies.reserve(receivers_.size());
        std::vector<size_t> per_rx_new_copies(receivers_.size(), 0u);
        size_t actual_new_copies = 0u;
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            if (receivers_[rx_id].spec.independent_loss) {
                rx_eng_copies.push_back(receivers_[rx_id].impairment);
                rx_decs[rx_id] = rx_eng_copies.back().evaluate(cur_tx_idx, paced_departure_us);
                if (rx_decs[rx_id].overflow) {
                    if (err) {
                        *err = "Per-receiver impairment arrival timestamp overflows clock horizon";
                    }
                    return false;
                }
            } else {
                rx_decs[rx_id] = shared_dec;
            }
            const auto& rx = receivers_[rx_id];
            const auto& dec = rx_decs[rx_id];
            const bool orig_admitted = (dec.arrival_time_us >= rx.join_time_us);
            const bool dup_admitted = dec.duplicated && (dec.dup_arrival_time_us >= rx.join_time_us);
            if (cur_tx_idx >= rx.spec.join_after_packets && !dec.dropped) {
                if (orig_admitted) {
                    per_rx_new_copies[rx_id]++;
                    actual_new_copies++;
                }
                if (dup_admitted) {
                    per_rx_new_copies[rx_id]++;
                    actual_new_copies++;
                }
            }
        }

        // Count due pending entries ONCE per receiver via O(due_count) heap-pruned DFS and
        // reuse those exact counts for backpressure, ready pre-reservation, and initial pumping.
        std::vector<size_t> per_rx_due_cnt(receivers_.size(), 0u);
        size_t total_due_copies = 0u;
        size_t total_due_bytes = 0u;
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            const DuePendingStats due = count_due_pending(receivers_[rx_id].pending, paced_departure_us);
            per_rx_due_cnt[rx_id] = due.count;
            total_due_copies += due.count;
            total_due_bytes += due.bytes;
        }

        // Check exact projected occupancy (current - due_up_to_departure + actual_new_copies)
        // using overflow-safe bounds BEFORE pumping or mutating any state, so rejected sends leave
        // channel untouched and 0-copy blackout/dropped/late-join sends are never rejected on a full queue!
        if (actual_new_copies > 0u) {
            const size_t rem_packets = in_flight_packets_ - total_due_copies;
            const size_t rem_bytes = in_flight_bytes_ - total_due_bytes;
            const bool bytes_overflow_empty =
                (len > 0u) && (actual_new_copies > cfg_.max_in_flight_bytes / len);
            const bool fits_when_empty =
                (actual_new_copies <= cfg_.max_in_flight_packets) && !bytes_overflow_empty;
            const size_t actual_new_bytes = bytes_overflow_empty ? 0u : (actual_new_copies * len);
            const bool exceeds_packets =
                (actual_new_copies > cfg_.max_in_flight_packets) ||
                (rem_packets > cfg_.max_in_flight_packets - actual_new_copies);
            const bool exceeds_bytes =
                bytes_overflow_empty ||
                (rem_bytes > cfg_.max_in_flight_bytes - actual_new_bytes);
            if (exceeds_packets || exceeds_bytes) {
                const bool has_remaining_pending = (in_flight_packets_ > total_due_copies);
                last_send_backpressured_ = fits_when_empty && has_remaining_pending;
                if (err) {
                    *err = last_send_backpressured_
                               ? "UdpChannel in-flight queue capacity exceeded (recoverable backpressure); "
                                 "pump at max(current_sim_time_us(), earliest_pending_arrival_us), drain, and retry"
                               : "UdpChannel single send exceeds max_in_flight_bytes/packets even when empty";
                }
                return false;
            }
        }

        // Pre-stage all admitted payloads & pre-reserve per-receiver pending & ready storage
        // geometrically BEFORE pumping or committing any counters, so std::bad_alloc can never
        // leave phantom occupancy or drop an immediately delivered zero-delay packet!
        std::vector<ScheduledPacket> staged_pkts;
        staged_pkts.reserve(actual_new_copies);
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            auto& rx = receivers_[rx_id];
            if (per_rx_new_copies[rx_id] > 0u) {
                reserve_geometric(rx.pending, rx.pending.size() + per_rx_new_copies[rx_id]);
                const auto& dec = rx_decs[rx_id];
                const bool orig_admitted = (dec.arrival_time_us >= rx.join_time_us);
                const bool dup_admitted = dec.duplicated && (dec.dup_arrival_time_us >= rx.join_time_us);
                if (orig_admitted) {
                    ScheduledPacket sp;
                    sp.payload.assign(data, data + len);
                    sp.tx_index = cur_tx_idx;
                    sp.send_time_us = paced_departure_us;
                    sp.arrival_time_us = dec.arrival_time_us;
                    sp.was_reordered = dec.reordered;
                    sp.was_duplicated = false;
                    staged_pkts.push_back(std::move(sp));
                }
                if (dup_admitted) {
                    ScheduledPacket dup;
                    dup.payload.assign(data, data + len);
                    dup.tx_index = cur_tx_idx;
                    dup.send_time_us = paced_departure_us;
                    dup.arrival_time_us = dec.dup_arrival_time_us;
                    dup.was_reordered = dec.reordered;
                    dup.was_duplicated = true;
                    staged_pkts.push_back(std::move(dup));
                }
            }
            const size_t max_ready_add = per_rx_due_cnt[rx_id] + per_rx_new_copies[rx_id];
            if (max_ready_add > 0u) {
                compact_ready_if_empty(rx);
                reserve_geometric(rx.ready, rx.ready.size() + max_ready_add);
            }
        }

        // All validation, capacity, and heap-reservation checks passed! Pump already-due events first.
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            if (per_rx_due_cnt[rx_id] > 0u &&
                !pump_receiver(rx_id, paced_departure_us, /*flush_all=*/false, err,
                               per_rx_due_cnt[rx_id])) {
                return false;
            }
        }

        // Commit clock, token bucket, RNGs, and sender stats (no throwing allocations below).
        committed_time_us_ = std::max(committed_time_us_, paced_departure_us);
        next_auto_send_us_ = next_auto;
        bucket_whole_us_ = next_whole_us;
        bucket_frac_us_ = next_frac_us;
        token_bytes_ = next_token_bytes;
        if (uses_shared) {
            shared_impairment_ = std::move(shared_copy);
        }
        size_t copy_idx = 0u;
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            if (receivers_[rx_id].spec.independent_loss) {
                receivers_[rx_id].impairment = std::move(rx_eng_copies[copy_idx++]);
            }
        }

        if (sender_stats_.tx_submitted == 0u) {
            sender_stats_.first_send_time_us = paced_departure_us;
        }
        tx_index_++;
        sender_stats_.tx_submitted++;
        sender_stats_.tx_payload_bytes += len;
        sender_stats_.tx_wire_bytes += wire_bytes;
        if (paced_departure_us > sender_stats_.last_send_time_us) {
            sender_stats_.last_send_time_us = paced_departure_us;
        }

        // In --realtime mode, pace committed departures even when 0 copies survive (blackout/join gate).
        sleep_realtime_until(paced_departure_us);

        size_t staged_idx = 0u;
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            auto& rx = receivers_[rx_id];
            rx.last_send_dropped_late_join = false;
            rx.stats.tx_submitted = sender_stats_.tx_submitted;
            rx.stats.tx_payload_bytes = sender_stats_.tx_payload_bytes;
            rx.stats.tx_wire_bytes = sender_stats_.tx_wire_bytes;
            if (paced_departure_us > rx.stats.last_sim_time_us) {
                rx.stats.last_sim_time_us = paced_departure_us;
            }

            const ImpairmentDecision& dec = rx_decs[rx_id];

            // Pre-gate ordinal check first, then exact arrival-time late-join gate
            // (applied identically to surviving and dropped packets via decoupled counterfactual arrival).
            const bool orig_admitted = (dec.arrival_time_us >= rx.join_time_us);
            const bool dup_admitted = dec.duplicated && (dec.dup_arrival_time_us >= rx.join_time_us);

            size_t new_due_cnt = 0u;
            if (cur_tx_idx < rx.spec.join_after_packets || (!orig_admitted && !dup_admitted)) {
                rx.stats.dropped_late_join++;
                rx.last_send_dropped_late_join = true;
            } else if (dec.dropped) {
                rx.stats.dropped_impairment++;
            } else {
                if (orig_admitted) {
                    if (dec.reordered) {
                        rx.stats.reordered_datagrams++;
                    }
                    ScheduledPacket sp = std::move(staged_pkts[staged_idx++]);
                    if (sp.arrival_time_us <= paced_departure_us) {
                        new_due_cnt++;
                    }
                    sp.order = next_order_++;
                    in_flight_bytes_ += sp.payload.size();
                    in_flight_packets_++;
                    rx.pending.push_back(std::move(sp));
                    std::push_heap(rx.pending.begin(), rx.pending.end(), ScheduledPacketGreater{});
                    rx.stats.expected_deliveries++;
                } else {
                    rx.stats.dropped_late_join++;
                }

                if (dup_admitted) {
                    rx.stats.duplicated_datagrams++;
                    ScheduledPacket dup = std::move(staged_pkts[staged_idx++]);
                    if (dup.arrival_time_us <= paced_departure_us) {
                        new_due_cnt++;
                    }
                    dup.order = next_order_++;
                    in_flight_bytes_ += dup.payload.size();
                    in_flight_packets_++;
                    rx.pending.push_back(std::move(dup));
                    std::push_heap(rx.pending.begin(), rx.pending.end(), ScheduledPacketGreater{});
                    rx.stats.expected_deliveries++;
                }
            }

            // Pump any newly scheduled zero-delay copies immediately (previously due packets were
            // already pumped above, so no pending-heap rescan is needed).
            if (new_due_cnt > 0u &&
                !pump_receiver(rx_id, paced_departure_us, /*flush_all=*/false, err, new_due_cnt)) {
                return false;
            }
        }
        return true;
    }

    bool advance_clock_and_pump(uint64_t sim_now_us, std::string* err = nullptr) {
        if (sim_now_us > kMaxSimTimeUs) {
            if (err) {
                *err = "sim_now_us exceeds safe simulated clock horizon";
            }
            return false;
        }
        if (sim_now_us < committed_time_us_) {
            if (err) {
                *err = "Non-monotonic sim_now_us in advance_clock_and_pump()";
            }
            return false;
        }
        committed_time_us_ = sim_now_us;
        if (sim_now_us > next_auto_send_us_) {
            next_auto_send_us_ = sim_now_us;
        }
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            if (sim_now_us > receivers_[rx_id].stats.last_sim_time_us) {
                receivers_[rx_id].stats.last_sim_time_us = sim_now_us;
            }
            if (!pump_receiver(rx_id, sim_now_us, /*flush_all=*/false, err)) {
                return false;
            }
        }
        sleep_realtime_until(sim_now_us);
        return true;
    }

    bool flush_receiver(size_t rx_id, std::string* err = nullptr) {
        if (rx_id >= receivers_.size()) {
            if (err) {
                *err = "rx_id out of range";
            }
            return false;
        }
        if (!pump_receiver(rx_id, std::numeric_limits<uint64_t>::max(), /*flush_all=*/true, err)) {
            return false;
        }
        sleep_realtime_until(committed_time_us_);
        return true;
    }

    bool flush_all(std::string* err = nullptr) {
        for (size_t rx_id = 0; rx_id < receivers_.size(); ++rx_id) {
            if (!pump_receiver(rx_id, std::numeric_limits<uint64_t>::max(), /*flush_all=*/true, err)) {
                return false;
            }
        }
        sleep_realtime_until(committed_time_us_);
        return true;
    }

    // Reconciles every receiver's expected post-impairment/post-join copies against
    // verified ::recvmsg() deliveries. Must be called after flush_all() before reporting stats.
    bool verify_no_kernel_drops(std::string* err = nullptr) const {
        for (size_t i = 0; i < receivers_.size(); ++i) {
            const auto& rx = receivers_[i];
            if (!rx.pending.empty()) {
                if (err) {
                    *err = "verify_no_kernel_drops: pending datagrams remain on " + rx.spec.name +
                           " (call flush_all() first)";
                }
                return false;
            }
            if (rx.stats.kernel_udp_drops != 0u ||
                rx.stats.udp_sent_datagrams != rx.stats.expected_deliveries ||
                rx.stats.udp_recv_datagrams != rx.stats.expected_deliveries) {
                if (err) {
                    std::ostringstream oss;
                    oss << "Kernel UDP drop/shortfall on " << rx.spec.name
                        << ": expected=" << rx.stats.expected_deliveries
                        << " sent=" << rx.stats.udp_sent_datagrams
                        << " recv=" << rx.stats.udp_recv_datagrams
                        << " kernel_drops=" << rx.stats.kernel_udp_drops;
                    *err = oss.str();
                }
                return false;
            }
        }
        return true;
    }

    bool poll_recv(size_t rx_id, ReceivedDatagram& out) {
        if (rx_id >= receivers_.size()) {
            return false;
        }
        auto& rx = receivers_[rx_id];
        if (rx.ready_head >= rx.ready.size()) {
            return false;
        }
        out = std::move(rx.ready[rx.ready_head++]);
        if (rx.ready_head == rx.ready.size()) {
            rx.ready.clear();
            rx.ready_head = 0u;
        } else if (rx.ready_head >= 1024u && rx.ready_head * 2u >= rx.ready.size()) {
            const size_t rem = rx.ready.size() - rx.ready_head;
            for (size_t i = 0; i < rem; ++i) {
                rx.ready[i] = std::move(rx.ready[rx.ready_head + i]);
            }
            rx.ready.resize(rem);
            rx.ready_head = 0u;
        }
        return true;
    }

    bool poll_recv(ReceivedDatagram& out) { return poll_recv(0u, out); }

    bool last_send_dropped_late_join(size_t rx_id = 0u) const noexcept {
        return (rx_id < receivers_.size()) ? receivers_[rx_id].last_send_dropped_late_join : false;
    }

    size_t ready_count(size_t rx_id = 0u) const noexcept {
        if (rx_id >= receivers_.size()) {
            return 0u;
        }
        const auto& rx = receivers_[rx_id];
        return (rx.ready.size() >= rx.ready_head) ? (rx.ready.size() - rx.ready_head) : 0u;
    }

    size_t pending_count(size_t rx_id = 0u) const noexcept {
        return (rx_id < receivers_.size()) ? receivers_[rx_id].pending.size() : 0u;
    }

    // True iff the most recent send() failed strictly due to recoverable in-flight queue occupancy
    // (the send fits in an empty queue and pumping at max(current_sim_time_us(),
    // earliest_pending_arrival_us) + draining frees capacity before retrying at or after that clock).
    [[nodiscard]] bool last_send_backpressured() const noexcept {
        return last_send_backpressured_;
    }

    // Peeks the earliest pending arrival timestamp strictly greater than `after_us` across all receivers.
    [[nodiscard]] bool peek_earliest_pending_arrival_after_us(uint64_t after_us,
                                                              uint64_t& out_arrival_us) const noexcept {
        bool found = false;
        uint64_t best = 0u;
        for (const auto& rx : receivers_) {
            if (rx.pending.empty()) {
                continue;
            }
            if (rx.pending.front().arrival_time_us > after_us) {
                const uint64_t t = rx.pending.front().arrival_time_us;
                if (!found || t < best) {
                    best = t;
                    found = true;
                }
                continue;
            }
            for (const auto& sp : rx.pending) {
                if (sp.arrival_time_us > after_us && (!found || sp.arrival_time_us < best)) {
                    best = sp.arrival_time_us;
                    found = true;
                }
            }
        }
        if (found) {
            out_arrival_us = best;
        }
        return found;
    }

    // Peeks the earliest pending arrival timestamp across all receivers without mutating state.
    // Returns false iff no receiver has any pending packets in flight.
    [[nodiscard]] bool peek_earliest_pending_arrival_us(uint64_t& out_arrival_us) const noexcept {
        bool found = false;
        uint64_t best = 0u;
        for (const auto& rx : receivers_) {
            if (!rx.pending.empty()) {
                const uint64_t t = rx.pending.front().arrival_time_us;
                if (!found || t < best) {
                    best = t;
                    found = true;
                }
            }
        }
        if (found) {
            out_arrival_us = best;
        }
        return found;
    }

    bool peek_next_pending_arrival_us(size_t rx_id, uint64_t& out_arrival_us) const noexcept {
        if (rx_id >= receivers_.size() || receivers_[rx_id].pending.empty()) {
            return false;
        }
        out_arrival_us = receivers_[rx_id].pending.front().arrival_time_us;
        return true;
    }

    bool peek_next_pending_arrival_us(uint64_t& out_arrival_us) const noexcept {
        return peek_next_pending_arrival_us(0u, out_arrival_us);
    }

    size_t in_flight_bytes() const noexcept { return in_flight_bytes_; }
    size_t in_flight_packets() const noexcept { return in_flight_packets_; }
    size_t max_in_flight_bytes() const noexcept { return cfg_.max_in_flight_bytes; }
    size_t max_in_flight_packets() const noexcept { return cfg_.max_in_flight_packets; }

    SenderStats sender_stats() const noexcept {
        SenderStats s = sender_stats_;
        const auto elapsed = std::chrono::steady_clock::now() - wall_start_;
        s.wall_elapsed_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        return s;
    }

    ChannelStats stats(size_t rx_id = 0u) const noexcept {
        if (rx_id >= receivers_.size()) {
            return {};
        }
        ChannelStats s = receivers_[rx_id].stats;
        const auto elapsed = std::chrono::steady_clock::now() - wall_start_;
        s.wall_elapsed_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        return s;
    }

    size_t receiver_count() const noexcept { return receivers_.size(); }
    uint16_t sender_port() const noexcept { return sender_sock_.local_port(); }
    uint16_t receiver_port(size_t rx_id = 0u) const noexcept {
        return (rx_id < receivers_.size()) ? receivers_[rx_id].sock.local_port() : 0u;
    }
    const std::string& receiver_name(size_t rx_id) const { return receivers_.at(rx_id).spec.name; }
    uint64_t current_sim_time_us() const noexcept { return committed_time_us_; }
    const ChannelConfig& config() const noexcept { return cfg_; }
    double gilbert_p_gb() const noexcept { return shared_impairment_.gilbert_p_gb(); }
    double gilbert_p_bg() const noexcept { return shared_impairment_.gilbert_p_bg(); }

private:
    struct PacingStep {
        uint64_t next_whole_us = 0u;
        double next_frac_us = 0.0;
        double next_token_bytes = 0.0;
        uint64_t paced_departure_us = 0u;
        uint64_t next_auto = 0u;
    };

    bool compute_pacing_step(size_t len,
                             uint64_t app_send_time_us,
                             PacingStep& out,
                             std::string* err) const {
        if (app_send_time_us != kAutoSendTime) {
            if (app_send_time_us > kMaxSimTimeUs) {
                if (err) {
                    *err = "app_send_time_us exceeds safe simulated clock horizon";
                }
                return false;
            }
            if (app_send_time_us < committed_time_us_) {
                if (err) {
                    *err = "Non-monotonic app_send_time_us (< committed virtual time floor)";
                }
                return false;
            }
        }

        const size_t wire_bytes = len + kIpv4UdpHeaderBytes;
        const uint64_t candidate_u64 =
            (app_send_time_us == kAutoSendTime)
                ? std::max(committed_time_us_, next_auto_send_us_)
                : app_send_time_us;
        if (candidate_u64 > kMaxSimTimeUs) {
            if (err) {
                *err = "Simulated clock exceeded kMaxSimTimeUs";
            }
            return false;
        }

        out.next_whole_us = bucket_whole_us_;
        out.next_frac_us = bucket_frac_us_;
        out.next_token_bytes = token_bytes_;
        out.paced_departure_us = candidate_u64;
        out.next_auto = next_auto_send_us_;

        if (cfg_.rate_mbps > 0.0) {
            const double bytes_per_us = cfg_.rate_mbps / 8.0;
            const double debit_bytes = cfg_.multicast_pacing
                                           ? static_cast<double>(wire_bytes)
                                           : (static_cast<double>(wire_bytes) *
                                              static_cast<double>(receivers_.size()));
            if (!std::isfinite(bytes_per_us) || bytes_per_us <= 0.0 || !std::isfinite(debit_bytes)) {
                if (err) {
                    *err = "Invalid pacing rate or debit calculation";
                }
                return false;
            }
            if (candidate_u64 > out.next_whole_us) {
                const double dt_us =
                    static_cast<double>(candidate_u64 - out.next_whole_us) - out.next_frac_us;
                const double refill_cap = std::max(bucket_capacity_bytes_, debit_bytes);
                const double refilled =
                    (dt_us > 0.0)
                        ? std::min(refill_cap, out.next_token_bytes + dt_us * bytes_per_us)
                        : out.next_token_bytes;
                // Only advance the bucket anchor to candidate_u64 once enough credit has accrued
                // to depart immediately; mid-wait clock pumps (refilled < debit_bytes <= refill_cap)
                // keep the original anchor so the single unsplit deficit division below is invariant.
                if (refilled >= debit_bytes) {
                    out.next_token_bytes = refilled;
                    out.next_whole_us = candidate_u64;
                    out.next_frac_us = 0.0;
                }
            }
            if (out.next_token_bytes >= debit_bytes) {
                out.next_token_bytes -= debit_bytes;
            } else {
                const double deficit_bytes = debit_bytes - out.next_token_bytes;
                const double wait_us = deficit_bytes / bytes_per_us;
                if (!std::isfinite(wait_us) || wait_us < 0.0 ||
                    wait_us > static_cast<double>(kMaxSimTimeUs)) {
                    if (err) {
                        *err = "Token-bucket pacing wait overflows safe simulated clock horizon";
                    }
                    return false;
                }
                const double wait_floor = std::floor(wait_us);
                uint64_t wait_whole = static_cast<uint64_t>(wait_floor);
                const double wait_frac = wait_us - wait_floor;
                out.next_frac_us += wait_frac;
                if (out.next_frac_us >= 1.0) {
                    const double carry_floor = std::floor(out.next_frac_us);
                    const uint64_t carry = static_cast<uint64_t>(carry_floor);
                    out.next_frac_us -= carry_floor;
                    if (carry > kMaxSimTimeUs - wait_whole) {
                        if (err) {
                            *err = "Token-bucket pacing carry overflows safe simulated clock horizon";
                        }
                        return false;
                    }
                    wait_whole += carry;
                }
                if (out.next_frac_us < 0.0) {
                    out.next_frac_us = 0.0;
                }
                if (wait_whole > kMaxSimTimeUs - out.next_whole_us) {
                    if (err) {
                        *err = "Token-bucket pacing timestamp overflows safe simulated clock horizon";
                    }
                    return false;
                }
                out.next_whole_us += wait_whole;
                if (out.next_whole_us < candidate_u64) {
                    out.next_whole_us = candidate_u64;
                    out.next_frac_us = 0.0;
                }
                out.next_token_bytes = 0.0;
            }
            if (out.next_whole_us == kMaxSimTimeUs && out.next_frac_us > 0.0) {
                if (err) {
                    *err = "Paced departure timestamp overflows safe simulated clock horizon";
                }
                return false;
            }
            out.paced_departure_us = std::max(candidate_u64, out.next_whole_us);
            out.next_auto = out.paced_departure_us;
        } else {
            if (app_send_time_us == kAutoSendTime) {
                if (kDefaultUnpacedStepUs > kMaxSimTimeUs - out.paced_departure_us) {
                    if (err) {
                        *err = "Auto-send step overflows safe simulated clock horizon";
                    }
                    return false;
                }
                out.next_auto = out.paced_departure_us + kDefaultUnpacedStepUs;
            } else if (out.paced_departure_us > out.next_auto) {
                out.next_auto = out.paced_departure_us;
            }
        }
        return true;
    }

    struct ScheduledPacket {
        std::vector<uint8_t> payload;
        uint64_t tx_index = 0u;
        uint64_t send_time_us = 0u;
        uint64_t arrival_time_us = 0u;
        uint64_t order = 0u;
        bool was_reordered = false;
        bool was_duplicated = false;
    };

    struct ScheduledPacketGreater {
        bool operator()(const ScheduledPacket& a, const ScheduledPacket& b) const noexcept {
            if (a.arrival_time_us != b.arrival_time_us) {
                return a.arrival_time_us > b.arrival_time_us;
            }
            return a.order > b.order;
        }
    };

    struct ReceiverEndpoint {
        ReceiverJoinSpec spec{};
        uint64_t join_time_us = 0u;
        UdpSocket sock{};
        ImpairmentEngine impairment{};
        std::vector<ScheduledPacket> pending;  // Maintained as min-heap via push_heap/pop_heap
        std::vector<ReceivedDatagram> ready;
        size_t ready_head = 0u;
        ChannelStats stats{};
        bool last_send_dropped_late_join = false;
    };

    struct DuePendingStats {
        size_t count = 0u;
        size_t bytes = 0u;
    };

    // Counts pending packets with arrival_time_us <= up_to_us in O(due_count) time and O(1) space
    // by pruning any min-heap subtree whose root arrives strictly after up_to_us (no allocations).
    static DuePendingStats count_due_pending(const std::vector<ScheduledPacket>& heap,
                                             uint64_t up_to_us) noexcept {
        DuePendingStats out{};
        const size_t n = heap.size();
        if (n == 0u || heap[0].arrival_time_us > up_to_us) {
            return out;
        }
        size_t idx = 0u;
        int dir = 0;  // 0 = descend into idx, 1 = returned from left child, 2 = returned from right child
        while (true) {
            if (dir == 0) {
                out.count++;
                out.bytes += heap[idx].payload.size();
                if (idx < n / 2u) {
                    const size_t left = 2u * idx + 1u;
                    if (heap[left].arrival_time_us <= up_to_us) {
                        idx = left;
                        dir = 0;
                        continue;
                    }
                }
                dir = 1;
            }
            if (dir == 1) {
                if (idx < (n - 1u) / 2u) {
                    const size_t right = 2u * idx + 2u;
                    if (heap[right].arrival_time_us <= up_to_us) {
                        idx = right;
                        dir = 0;
                        continue;
                    }
                }
                dir = 2;
            }
            if (idx == 0u) {
                break;
            }
            const bool was_left = ((idx & 1u) != 0u);
            idx = (idx - 1u) / 2u;
            dir = was_left ? 1 : 2;
        }
        return out;
    }

    template <typename T>
    static void reserve_geometric(std::vector<T>& vec, size_t need_cap) {
        if (need_cap <= vec.capacity()) {
            return;
        }
        const size_t max_cap = vec.max_size();
        if (need_cap > max_cap) {
            throw std::length_error("UdpChannel::reserve_geometric exceeds vector::max_size()");
        }
        size_t grow_cap = (vec.capacity() > 0u) ? vec.capacity() : 16u;
        if (grow_cap > max_cap) {
            grow_cap = max_cap;
        }
        while (grow_cap < need_cap) {
            if (grow_cap > max_cap / 2u) {
                grow_cap = max_cap;
                break;
            }
            grow_cap *= 2u;
        }
        vec.reserve(grow_cap);
    }

    static void compact_ready_if_empty(ReceiverEndpoint& rx) noexcept {
        if (rx.ready_head >= rx.ready.size()) {
            rx.ready.clear();
            rx.ready_head = 0u;
        }
    }

    void sleep_realtime_until(uint64_t sim_us) const noexcept {
        if (!cfg_.realtime_pacing) {
            return;
        }
        const auto target = wall_start_ + std::chrono::microseconds(sim_us);
        const auto now = std::chrono::steady_clock::now();
        if (target > now) {
            std::this_thread::sleep_until(target);
        }
    }

    // Transmits every due datagram in strict (arrival_time_us, order) sequence through real
    // Linux ::sendto() -> ::recvmsg(..., MSG_TRUNC) lockstepped one-by-one so kernel loopback
    // buffers never overflow (kernel_udp_drops == 0) and future arrivals are never drained early.
    bool pump_receiver(size_t rx_id,
                       uint64_t up_to_us,
                       bool flush_all,
                       std::string* err,
                       std::optional<size_t> known_due_count = std::nullopt) {
        auto& rx = receivers_[rx_id];
        const sockaddr_in expected_src = sender_sock_.local_addr();

        // Secure ready-queue capacity BEFORE popping or transmitting any due packet so
        // ready.push_back() cannot throw std::bad_alloc after real UDP delivery.
        if (!rx.pending.empty() && (flush_all || rx.pending.front().arrival_time_us <= up_to_us)) {
            const size_t due_cnt =
                flush_all
                    ? rx.pending.size()
                    : (known_due_count.has_value()
                           ? *known_due_count
                           : count_due_pending(rx.pending, up_to_us).count);
            compact_ready_if_empty(rx);
            reserve_geometric(rx.ready, rx.ready.size() + due_cnt);
        }

        while (!rx.pending.empty() && (flush_all || rx.pending.front().arrival_time_us <= up_to_us)) {
            std::pop_heap(rx.pending.begin(), rx.pending.end(), ScheduledPacketGreater{});
            ScheduledPacket sp = std::move(rx.pending.back());
            rx.pending.pop_back();
            in_flight_bytes_ -= sp.payload.size();
            in_flight_packets_--;

            // Advance committed virtual-time floor when flushing future arrivals so time never moves backwards.
            if (sp.arrival_time_us > committed_time_us_) {
                committed_time_us_ = sp.arrival_time_us;
            }
            if (sp.arrival_time_us > next_auto_send_us_) {
                next_auto_send_us_ = sp.arrival_time_us;
            }

            sleep_realtime_until(sp.arrival_time_us);

            const ssize_t sent = sender_sock_.send_to(
                sp.payload.data(), sp.payload.size(), rx.sock.local_addr());
            if (sent < 0 || static_cast<size_t>(sent) != sp.payload.size()) {
                rx.stats.kernel_udp_drops++;
                if (err) {
                    *err = std::string("sendto() failed on loopback UDP socket: ") + std::strerror(errno);
                }
                return false;
            }
            rx.stats.udp_sent_datagrams++;

            // Drain our real loopback UDP datagram via recvmsg(MSG_TRUNC) under ONE unified deadline,
            // filtering out any foreign loopback packets without an artificial 8-packet cap.
            const RecvResult rr = rx.sock.recv_msg(
                recv_scratch_.data(), recv_scratch_.size(), /*timeout_ms=*/200, &expected_src);
            if (rr.status == RecvStatus::Error) {
                rx.stats.kernel_udp_drops++;
                if (err) {
                    *err = std::string("recvmsg() failed on loopback UDP socket: ") +
                           std::strerror(rr.err_no);
                }
                return false;
            }
            if (rr.status == RecvStatus::Timeout) {
                rx.stats.kernel_udp_drops++;
                if (err) {
                    *err = "Kernel dropped loopback UDP datagram (recvmsg timeout)";
                }
                return false;
            }
            if (rr.truncated || rr.bytes != sp.payload.size()) {
                rx.stats.kernel_udp_drops++;
                if (err) {
                    *err = "recvmsg() detected truncated or mismatched UDP datagram";
                }
                return false;
            }

            // Reuse staged payload buffer directly (rr.bytes == sp.payload.size()) -> zero heap allocation!
            ReceivedDatagram rd;
            rd.payload = std::move(sp.payload);
            if (rr.bytes > 0u) {
                std::memcpy(rd.payload.data(), recv_scratch_.data(), rr.bytes);
            }
            rd.tx_index = sp.tx_index;
            rd.send_time_us = sp.send_time_us;
            rd.arrival_time_us = sp.arrival_time_us;
            rd.wall_recv_ns = steady_now_ns();
            rd.wire_bytes = rr.bytes + kIpv4UdpHeaderBytes;
            rd.was_reordered = sp.was_reordered;
            rd.was_duplicated = sp.was_duplicated;

            rx.stats.udp_recv_datagrams++;
            rx.stats.rx_payload_bytes += rr.bytes;
            rx.stats.rx_wire_bytes += rd.wire_bytes;
            if (rd.arrival_time_us > rx.stats.last_sim_time_us) {
                rx.stats.last_sim_time_us = rd.arrival_time_us;
            }
            rx.ready.push_back(std::move(rd));
        }
        return true;
    }

    ChannelConfig cfg_{};
    UdpSocket sender_sock_{};
    ImpairmentEngine shared_impairment_{};
    std::vector<ReceiverEndpoint> receivers_;
    std::vector<uint8_t> recv_scratch_;
    SenderStats sender_stats_{};
    uint64_t tx_index_ = 0u;
    uint64_t next_order_ = 0u;
    uint64_t committed_time_us_ = 0u;
    uint64_t next_auto_send_us_ = 0u;
    size_t in_flight_bytes_ = 0u;
    size_t in_flight_packets_ = 0u;
    bool last_send_backpressured_ = false;
    double bucket_capacity_bytes_ = static_cast<double>(kMaxIpv4PacketBytes);
    double token_bytes_ = static_cast<double>(kMaxIpv4PacketBytes);
    uint64_t bucket_whole_us_ = 0u;
    double bucket_frac_us_ = 0.0;
    std::chrono::steady_clock::time_point wall_start_{};
};

// ============================================================================
// Strict Shared Channel CLI Flag Parser
// ============================================================================

inline bool parse_double_arg(const char* s, double& out) noexcept {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    // Reject leading whitespace for strict CLI grammar.
    if (static_cast<unsigned char>(s[0]) <= 0x20u) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    if (errno != 0) {
        // POSIX/glibc strtod sets ERANGE on representable nonzero subnormals (e.g. "5e-324")
        // as well as overflow (!isfinite) and underflow to zero (v == 0.0). Accept finite
        // nonzero values in the subnormal/underflow range so printed round-trip floats replay.
        if (errno != ERANGE || v == 0.0 || std::abs(v) > std::numeric_limits<double>::min()) {
            return false;
        }
    }
    out = v;
    return true;
}

// Strict ASCII decimal unsigned 64-bit grammar (rejects leading spaces, '+', '-', hex, overflow).
inline bool parse_u64_arg(const char* s, uint64_t& out) noexcept {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    uint64_t acc = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        if (acc > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            return false;
        }
        acc = acc * 10u + digit;
    }
    out = acc;
    return true;
}

inline bool parse_u32_arg(const char* s, uint32_t& out) noexcept {
    uint64_t v = 0u;
    if (!parse_u64_arg(s, v) || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

// Attempts to consume one shared channel flag at argv[i].
// Returns:
//   1 if consumed (advancing i past any value argument),
//   0 if argv[i] is not a shared channel flag,
//  -1 on invalid/missing flag value (populating err).
inline int parse_channel_flag(int argc, char** argv, int& i, ChannelConfig& cfg, std::string& err) {
    const std::string_view arg = argv[i];
    auto need_val = [&](const char*& val) -> bool {
        if (i + 1 >= argc) {
            err = std::string("Missing value for ") + std::string(arg);
            return false;
        }
        val = argv[++i];
        return true;
    };

    const char* val = nullptr;
    if (arg == "--loss-model") {
        if (!need_val(val)) return -1;
        if (!parse_loss_model(val, cfg.loss_model)) {
            err = std::string("Invalid --loss-model: ") + val + " (expected none|random|gilbert|blackout|burst)";
            return -1;
        }
        return 1;
    }
    if (arg == "--loss-rate") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.loss_rate)) {
            err = std::string("Invalid --loss-rate: ") + val;
            return -1;
        }
        cfg.has_explicit_loss_rate = true;
        return 1;
    }
    if (arg == "--mean-burst") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.mean_burst) || cfg.mean_burst < 1.0) {
            err = std::string("Invalid --mean-burst: ") + val;
            return -1;
        }
        cfg.has_explicit_mean_burst = true;
        cfg.has_burst_len_alias = false;
        return 1;
    }
    if (arg == "--burst-len") {
        if (!need_val(val)) return -1;
        double bval = 0.0;
        if (!parse_double_arg(val, bval) || bval < 1.0) {
            err = std::string("Invalid --burst-len: ") + val;
            return -1;
        }
        cfg.has_explicit_mean_burst = true;
        cfg.has_burst_len_alias = true;
        cfg.burst_len_alias = bval;
        cfg.mean_burst = bval;
        return 1;
    }
    if (arg == "--p-gb") {
        if (!need_val(val)) return -1;
        double v = 0.0;
        if (!parse_double_arg(val, v) || v < 0.0 || v > 1.0) {
            err = std::string("Invalid --p-gb (must be in [0, 1]): ") + val;
            return -1;
        }
        cfg.p_good_to_bad = v;
        return 1;
    }
    if (arg == "--p-bg") {
        if (!need_val(val)) return -1;
        double v = 0.0;
        if (!parse_double_arg(val, v) || v < 0.0 || v > 1.0) {
            err = std::string("Invalid --p-bg (must be in [0, 1]): ") + val;
            return -1;
        }
        cfg.p_bad_to_good = v;
        return 1;
    }
    if (arg == "--blackout-start") {
        if (!need_val(val)) return -1;
        if (!parse_u64_arg(val, cfg.blackout_start)) {
            err = std::string("Invalid --blackout-start: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--blackout-len") {
        if (!need_val(val)) return -1;
        if (!parse_u64_arg(val, cfg.blackout_len)) {
            err = std::string("Invalid --blackout-len: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--blackout-period") {
        if (!need_val(val)) return -1;
        if (!parse_u64_arg(val, cfg.blackout_period)) {
            err = std::string("Invalid --blackout-period: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--reorder-prob") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.reorder_prob)) {
            err = std::string("Invalid --reorder-prob: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--reorder-max-delay-ms") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.reorder_max_delay_ms)) {
            err = std::string("Invalid --reorder-max-delay-ms: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--dup-prob") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.dup_prob)) {
            err = std::string("Invalid --dup-prob: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--base-delay-ms") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.base_delay_ms)) {
            err = std::string("Invalid --base-delay-ms: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--jitter-ms") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.jitter_ms)) {
            err = std::string("Invalid --jitter-ms: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--rate-mbps") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.rate_mbps)) {
            err = std::string("Invalid --rate-mbps: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--unicast-pacing") {
        cfg.multicast_pacing = false;
        return 1;
    }
    if (arg == "--realtime") {
        cfg.realtime_pacing = true;
        return 1;
    }
    if (arg == "--join-delay-ms") {
        if (!need_val(val)) return -1;
        if (!parse_double_arg(val, cfg.join_delay_ms)) {
            err = std::string("Invalid --join-delay-ms: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--join-after-packets") {
        if (!need_val(val)) return -1;
        if (!parse_u64_arg(val, cfg.join_after_packets)) {
            err = std::string("Invalid --join-after-packets: ") + val;
            return -1;
        }
        return 1;
    }
    if (arg == "--seed") {
        if (!need_val(val)) return -1;
        if (!parse_u64_arg(val, cfg.seed)) {
            err = std::string("Invalid --seed: ") + val;
            return -1;
        }
        return 1;
    }
    return 0;
}

inline const char* channel_flags_help() noexcept {
    return "  Channel impairment flags:\n"
           "    --loss-model <none|random|gilbert|blackout|burst>\n"
           "    --loss-rate <0..1>           Target steady-state loss rate ([0..1); 1 allowed for absorbing Gilbert)\n"
           "    --mean-burst <float>=1       Gilbert-Elliott mean burst length\n"
           "    --burst-len <float>=1        Alias for --mean-burst (or --blackout-len in blackout mode)\n"
           "    --p-gb <0..1> --p-bg <0..1>  Explicit Gilbert transition probabilities\n"
           "    --blackout-start <pkt>       0-based pre-gate TX index where blackout begins\n"
           "    --blackout-len <E>           Contiguous blackout drop count (e.g. 32,128,256,512)\n"
           "    --blackout-period <pkts>     Repeat blackout every N packets (0 = single)\n"
           "    --reorder-prob <0..1>        Reordering probability\n"
           "    --reorder-max-delay-ms <ms>  Max extra reorder delay (default 15 ms)\n"
           "    --dup-prob <0..1>            Duplication probability\n"
           "    --base-delay-ms <ms>         Baseline one-way propagation delay\n"
           "    --jitter-ms <ms>             Uniform [0, jitter_ms] per-packet jitter\n"
           "    --rate-mbps <float>          Token-bucket wire bitrate pacing (0 = unpaced, else [1e-6..1e9])\n"
           "    --unicast-pacing             Debit N*(len+28) on multi-receiver sends (default broadcast)\n"
           "    --realtime                   Pace transmissions on wall-clock timer\n"
           "    --join-delay-ms <ms>         Drop datagram copies arriving before join delay\n"
           "    --join-after-packets <N>     Drop datagrams with pre-gate TX index < N\n"
           "    --seed <u64>                 Deterministic PRNG seed\n";
}

// ============================================================================
// Quantile / Latency Statistics
// ============================================================================

struct LatencyStats {
    size_t count = 0u;
    double min = 0.0;
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double p999 = 0.0;
    double max = 0.0;
};

inline LatencyStats compute_latency_stats(std::vector<double> samples) {
    LatencyStats st{};
    st.count = samples.size();
    if (samples.empty()) {
        return st;
    }
    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (double v : samples) {
        sum += v;
    }
    st.min = samples.front();
    st.max = samples.back();
    st.mean = sum / static_cast<double>(samples.size());
    auto quantile = [&](double q) -> double {
        if (samples.size() == 1u) {
            return samples[0];
        }
        const double pos = q * static_cast<double>(samples.size() - 1u);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = static_cast<size_t>(std::ceil(pos));
        const double frac = pos - static_cast<double>(lo);
        return samples[lo] * (1.0 - frac) + samples[hi] * frac;
    };
    st.p50 = quantile(0.50);
    st.p95 = quantile(0.95);
    st.p99 = quantile(0.99);
    st.p999 = quantile(0.999);
    return st;
}

// ============================================================================
// Strict RFC 8259 One-Line JSON Builder & Human-Readable Key-Value Table
// ============================================================================

class JsonLine {
public:
    JsonLine() { oss_ << '{'; }

    static std::string escape(std::string_view s) {
        std::string out;
        out.reserve(s.size() + 4u);
        for (unsigned char c : s) {
            switch (c) {
                case '\"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        return out;
    }

    JsonLine& kv_str(std::string_view key, std::string_view val) {
        sep();
        oss_ << '"' << escape(key) << "\":\"" << escape(val) << '"';
        return *this;
    }

    JsonLine& kv_bool(std::string_view key, bool val) {
        sep();
        oss_ << '"' << escape(key) << "\":" << (val ? "true" : "false");
        return *this;
    }

    JsonLine& kv_i64(std::string_view key, int64_t val) {
        sep();
        oss_ << '"' << escape(key) << "\":" << val;
        return *this;
    }

    JsonLine& kv_u64(std::string_view key, uint64_t val) {
        sep();
        oss_ << '"' << escape(key) << "\":" << val;
        return *this;
    }

    JsonLine& kv_opt_u64(std::string_view key, bool present, uint64_t val) {
        sep();
        oss_ << '"' << escape(key) << "\":";
        if (!present) {
            oss_ << "null";
        } else {
            oss_ << val;
        }
        return *this;
    }

    JsonLine& kv_dbl(std::string_view key, double val, int precision = 4) {
        sep();
        oss_ << '"' << escape(key) << "\":";
        if (!std::isfinite(val)) {
            oss_ << "null";
        } else {
            oss_ << std::fixed << std::setprecision(precision) << val;
        }
        return *this;
    }

    JsonLine& kv_opt_dbl(std::string_view key, bool present, double val, int precision = 4) {
        sep();
        oss_ << '"' << escape(key) << "\":";
        if (!present || !std::isfinite(val)) {
            oss_ << "null";
        } else {
            oss_ << std::fixed << std::setprecision(precision) << val;
        }
        return *this;
    }

    JsonLine& kv_dbl_exact(std::string_view key, double val) {
        sep();
        oss_ << '"' << escape(key) << "\":";
        if (!std::isfinite(val)) {
            oss_ << "null";
        } else {
            const double norm = (val == 0.0) ? 0.0 : val;
            char buf[64];
            const auto res = std::to_chars(buf, buf + sizeof(buf), norm);
            if (res.ec == std::errc{}) {
                oss_.write(buf, static_cast<std::streamsize>(res.ptr - buf));
            } else {
                oss_ << std::defaultfloat << std::setprecision(17) << norm;
            }
        }
        return *this;
    }

    JsonLine& kv_opt_dbl_exact(std::string_view key, bool present, double val) {
        if (!present || !std::isfinite(val)) {
            sep();
            oss_ << '"' << escape(key) << "\":null";
            return *this;
        }
        return kv_dbl_exact(key, val);
    }

    JsonLine& kv_raw(std::string_view key, std::string_view raw_json) {
        sep();
        oss_ << '"' << escape(key) << "\":" << raw_json;
        return *this;
    }

    std::string str() const { return oss_.str() + "}"; }

private:
    void sep() {
        if (!first_) {
            oss_ << ',';
        }
        first_ = false;
    }

    std::ostringstream oss_;
    bool first_ = true;
};

class KvTable {
public:
    explicit KvTable(std::string title) : title_(std::move(title)) {}

    void add(std::string key, std::string val) {
        if (key.size() > max_key_) {
            max_key_ = key.size();
        }
        rows_.emplace_back(std::move(key), std::move(val));
    }

    void add_u64(std::string key, uint64_t val) { add(std::move(key), std::to_string(val)); }

    void add_dbl(std::string key, double val, int precision = 3, const char* unit = "") {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(precision) << val;
        if (unit != nullptr && unit[0] != '\0') {
            oss << ' ' << unit;
        }
        add(std::move(key), oss.str());
    }

    std::string render() const {
        std::ostringstream oss;
        oss << "=== " << title_ << " ===\n";
        for (const auto& [k, v] : rows_) {
            oss << "  " << std::left << std::setw(static_cast<int>(max_key_ + 2u)) << k << ": " << v << '\n';
        }
        return oss.str();
    }

private:
    std::string title_;
    std::vector<std::pair<std::string, std::string>> rows_;
    size_t max_key_ = 0u;
};

// Shared serializer for full effective channel configuration (all 4 apps).
inline void append_channel_config_json(JsonLine& j,
                                       const ChannelConfig& cfg,
                                       bool independent_loss_per_rx = false) {
    GilbertParams gp{};
    std::string ignored;
    const bool is_gilbert = (cfg.loss_model == LossModel::Gilbert &&
                             derive_and_validate_gilbert(cfg, gp, ignored));
    const double eff_reorder_max =
        (cfg.reorder_prob > 0.0)
            ? ((cfg.reorder_max_delay_ms > 0.0) ? cfg.reorder_max_delay_ms : 15.0)
            : cfg.reorder_max_delay_ms;
    j.kv_str("loss_model", loss_model_name(cfg.loss_model))
        .kv_dbl_exact("loss_rate_cfg", cfg.loss_rate)
        .kv_dbl_exact("mean_burst_cfg", resolve_effective_mean_burst(cfg))
        .kv_opt_dbl_exact("gilbert_p_gb", is_gilbert, gp.p_gb)
        .kv_opt_dbl_exact("gilbert_p_bg", is_gilbert, gp.p_bg)
        .kv_opt_dbl_exact("gilbert_effective_loss_rate", is_gilbert, gp.effective_loss_rate)
        .kv_u64("blackout_start", cfg.blackout_start)
        .kv_u64("blackout_len", resolve_effective_blackout_len(cfg))
        .kv_u64("blackout_period", cfg.blackout_period)
        .kv_dbl_exact("reorder_prob", cfg.reorder_prob)
        .kv_dbl_exact("reorder_max_delay_ms", eff_reorder_max)
        .kv_dbl_exact("dup_prob", cfg.dup_prob)
        .kv_dbl_exact("base_delay_ms", cfg.base_delay_ms)
        .kv_dbl_exact("jitter_ms", cfg.jitter_ms)
        .kv_dbl_exact("rate_mbps", cfg.rate_mbps)
        .kv_str("pacing_mode", cfg.multicast_pacing ? "multicast" : "unicast")
        .kv_bool("realtime_pacing", cfg.realtime_pacing)
        .kv_bool("independent_loss_per_rx", independent_loss_per_rx)
        .kv_dbl_exact("join_delay_ms", cfg.join_delay_ms)
        .kv_u64("join_after_packets", cfg.join_after_packets)
        .kv_u64("seed", cfg.seed);
}

}  // namespace serval_sim
