// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Namespace coexistence check (#284 Part A #1): a translation unit that already owns an
// unrelated `namespace cheetah` (here a mock with a conflicting `Workspace`) can include the
// Serval umbrella headers when it opts out of the legacy alias via SERVAL_NO_CHEETAH_ALIAS.
// The primary namespace is `serval`; `cheetah_rateless` stays a permanent alias.

#define SERVAL_NO_CHEETAH_ALIAS 1

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace cheetah {
struct Workspace {
    int mock = 42;
};
inline int active_isa() noexcept { return -7; }
}  // namespace cheetah

#include "serval.hpp"
#include "cheetah_rateless.hpp"

static_assert(!std::is_same_v<cheetah::Workspace, serval::Workspace>,
              "the user's own namespace cheetah must stay untouched");
static_assert(std::is_same_v<cheetah_rateless::Workspace, serval::Workspace>);
static_assert(std::is_same_v<cheetah_rateless::IsaLevel, serval::IsaLevel>);
#if __has_include("cheetah_rateless/fountain.hpp")
static_assert(std::is_same_v<cheetah_rateless::FountainEncoder, serval::FountainEncoder>);
#endif
#if __has_include("cheetah_rateless/stream.hpp")
static_assert(std::is_same_v<cheetah_rateless::StreamDecoder, serval::StreamDecoder>);
#endif

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what);
            ++failures;
        }
    };

    // The mock namespace still resolves to the user's own definitions.
    cheetah::Workspace mock{};
    check(mock.mock == 42, "mock cheetah::Workspace");
    check(cheetah::active_isa() == -7, "mock cheetah::active_isa");

    // Serval symbols are reachable through `serval::` and `cheetah_rateless::` and link cleanly.
    serval::Workspace ws(4096u);
    check(ws.capacity() >= 4096u, "serval::Workspace reserve");
    check(ws.alloc_bytes(64u) != nullptr, "serval::Workspace alloc");
    check(std::strcmp(serval::version_string(), cheetah_rateless::version_string()) == 0,
          "version_string parity");
    check(serval::active_isa() == cheetah_rateless::active_isa(), "active_isa parity");
    check(serval::gf8_mul(0x57u, 0x83u) == 0x31u, "serval::gf8_mul (RS 0x11D field)");

    if (failures != 0) {
        return 1;
    }
    std::printf("NAMESPACE COEXISTENCE TEST PASSED (SERVAL_NO_CHEETAH_ALIAS + mock namespace cheetah)\n");
    return 0;
}
