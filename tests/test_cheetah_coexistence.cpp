// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Live coexistence check with catid/cheetah's real C++ header (#284 Part A #1). Built only when
// CMake is given SERVAL_CHEETAH_INCLUDE_DIR (directory containing cheetah.hpp). Including
// <cheetah.hpp> FIRST defines CHEETAH_RS_H, which suppresses Serval's legacy `cheetah` alias, so
// both libraries' namespaces coexist without SERVAL_NO_CHEETAH_ALIAS. Only cheetah's types are
// referenced (no cheetah library symbols are linked).

#include <cheetah.hpp>

#include "serval.hpp"
#include "cheetah_rateless.hpp"

#include <cstdio>
#include <cstring>
#include <type_traits>

#ifndef CHEETAH_RS_H
# error "expected catid/cheetah's cheetah.hpp to define CHEETAH_RS_H"
#endif

static_assert(std::is_class_v<cheetah::Codec>, "catid/cheetah's own cheetah::Codec must remain visible");
static_assert(std::is_class_v<serval::Workspace>);
static_assert(std::is_same_v<cheetah_rateless::Workspace, serval::Workspace>);

int main() {
    serval::Workspace ws(1024u);
    if (ws.alloc_bytes(64u) == nullptr ||
        std::strcmp(serval::version_string(), cheetah_rateless::version_string()) != 0) {
        std::fprintf(stderr, "FAIL: serval symbols after <cheetah.hpp>\n");
        return 1;
    }
    std::printf("CHEETAH COEXISTENCE TEST PASSED (catid/cheetah <cheetah.hpp> + <serval.hpp>)\n");
    return 0;
}
