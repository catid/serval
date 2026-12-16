// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License.
//
// Thin -fno-exceptions -fno-rtti baseline-ISA bridge for Serval Go cgo bindings:
//   - 64-byte aligned allocator for Serval v2 workspaces
//   - cgo.Handle callback trampoline (zero Go pointers stored in C)
//   - Flat-buffer batch trampolines for strict GOEXPERIMENT=cgocheck2 compliance

#include "serval_go_bridge.h"

#include <cstdlib>
#include <cstring>

extern "C" void servalGoRecoverCallback(
    uintptr_t handle_id,
    uint64_t seq,
    const uint8_t* data,
    size_t packet_bytes);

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

void serval_go_recover_trampoline(
    void* user_ctx,
    uint64_t seq,
    const uint8_t* data,
    size_t packet_bytes)
{
    if (user_ctx == nullptr) return;
    servalGoRecoverCallback(reinterpret_cast<uintptr_t>(user_ctx), seq, data, packet_bytes);
}

serval_status_t serval_go_set_recover_callback(
    serval_stream_decoder_t* dec,
    uintptr_t handle_id)
{
    if (handle_id == 0u) {
        return serval_stream_decoder_set_recover_callback(dec, nullptr, nullptr);
    }
    return serval_stream_decoder_set_recover_callback(
        dec,
        &serval_go_recover_trampoline,
        reinterpret_cast<void*>(handle_id));
}

serval_status_t serval_go_emit_repair_batch_flat(
    serval_stream_encoder_t* enc,
    uint32_t count,
    uint8_t* flat_out,
    size_t stride_bytes,
    serval_stream_repair_header_t* out_headers)
{
    if (count == 0u) return SERVAL_STATUS_OK;
    if (enc == nullptr || flat_out == nullptr || out_headers == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    uint8_t* stack_ptrs[64];
    size_t   stack_caps[64];
    uint8_t** ptrs = stack_ptrs;
    size_t*   caps = stack_caps;
    if (count > 64u) {
        ptrs = static_cast<uint8_t**>(std::malloc(static_cast<size_t>(count) * sizeof(uint8_t*)));
        caps = static_cast<size_t*>(std::malloc(static_cast<size_t>(count) * sizeof(size_t)));
        if (ptrs == nullptr || caps == nullptr) {
            std::free(ptrs);
            std::free(caps);
            return SERVAL_STATUS_OUT_OF_MEMORY;
        }
    }
    for (uint32_t i = 0u; i < count; ++i) {
        ptrs[i] = flat_out + static_cast<size_t>(i) * stride_bytes;
        caps[i] = stride_bytes;
    }
    const serval_status_t rc =
        serval_stream_encoder_emit_repair_batch(enc, count, ptrs, caps, out_headers);
    if (ptrs != stack_ptrs) {
        std::free(ptrs);
        std::free(caps);
    }
    return rc;
}

serval_status_t serval_go_add_repair_batch_flat(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdrs,
    const uint8_t* flat_in,
    size_t stride_bytes,
    uint32_t count)
{
    if (count == 0u) return SERVAL_STATUS_OK;
    if (dec == nullptr || hdrs == nullptr || flat_in == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint8_t* stack_ptrs[64];
    size_t         stack_lens[64];
    const uint8_t** ptrs = stack_ptrs;
    size_t*         lens = stack_lens;
    if (count > 64u) {
        ptrs = static_cast<const uint8_t**>(std::malloc(static_cast<size_t>(count) * sizeof(const uint8_t*)));
        lens = static_cast<size_t*>(std::malloc(static_cast<size_t>(count) * sizeof(size_t)));
        if (ptrs == nullptr || lens == nullptr) {
            std::free(ptrs);
            std::free(lens);
            return SERVAL_STATUS_OUT_OF_MEMORY;
        }
    }
    for (uint32_t i = 0u; i < count; ++i) {
        ptrs[i] = flat_in + static_cast<size_t>(i) * stride_bytes;
        lens[i] = stride_bytes;
    }
    const serval_status_t rc =
        serval_stream_decoder_add_repair_batch(dec, hdrs, ptrs, lens, count);
    if (ptrs != stack_ptrs) {
        std::free(ptrs);
        std::free(lens);
    }
    return rc;
}

}  // extern "C"
