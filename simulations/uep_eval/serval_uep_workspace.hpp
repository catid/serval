#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "serval/serval.h"

#include <cstdio>
#include <cstdlib>

namespace serval_uep_eval {

// Both drivers release workspaces with std::free. posix_memalign also works
// on Apple deployment targets and Android APIs predating aligned_alloc.
[[nodiscard]] inline void* allocate_workspace(size_t bytes) {
    void* ptr = nullptr;
    if (bytes == 0 || posix_memalign(&ptr, SERVAL_ALIGNMENT_BYTES, bytes) != 0) {
        std::fprintf(stderr, "[FATAL] Failed to allocate %zu workspace bytes\n", bytes);
        std::exit(1);
    }
    return ptr;
}

}  // namespace serval_uep_eval
