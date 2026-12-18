// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License.
//
// Thin -fno-exceptions -fno-rtti baseline-ISA helper compiled into serval's
// shared library for 64-byte aligned Serval v2 workspace allocation.

#include "serval/serval_c.h"

#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#include <malloc.h>
#endif

extern "C" {

SERVAL_C_API void* SERVAL_CALL serval_py_aligned_alloc(size_t alignment, size_t size) {
    if (size == 0u) size = alignment;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
#if defined(_WIN32)
    void* ptr = _aligned_malloc(size, alignment);
    if (ptr == nullptr) {
        return nullptr;
    }
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return nullptr;
    }
#endif
    std::memset(ptr, 0, size);
    return ptr;
}

SERVAL_C_API void SERVAL_CALL serval_py_aligned_free(void* ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // extern "C"
