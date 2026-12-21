// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License.
//
// Thin -fno-exceptions -fno-rtti baseline-ISA native workspace allocator for Go cgo bindings.

#include "serval_go_bridge.h"

#include <cstdlib>
#include <cstring>

extern "C" {

void* serval_go_aligned_alloc(size_t alignment, size_t size) {
    if (size == 0u) size = alignment;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return nullptr;
    }
    std::memset(ptr, 0, size);
    return ptr;
}

void serval_go_aligned_free(void* ptr) {
    std::free(ptr);
}

}  // extern "C"
