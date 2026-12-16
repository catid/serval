#ifndef SERVAL_GO_BRIDGE_H
#define SERVAL_GO_BRIDGE_H

#include "serval/serval_c.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void* serval_go_aligned_alloc(size_t alignment, size_t size);
void  serval_go_aligned_free(void* ptr);

/* C trampoline invoking Go-exported servalGoRecoverCallback(uintptr_t handle, ...). */
void serval_go_recover_trampoline(
    void* user_ctx,
    uint64_t seq,
    const uint8_t* data,
    size_t packet_bytes);

serval_status_t serval_go_set_recover_callback(
    serval_stream_decoder_t* dec,
    uintptr_t handle_id);

serval_status_t serval_go_emit_repair_batch_flat(
    serval_stream_encoder_t* enc,
    uint32_t count,
    uint8_t* flat_out,
    size_t stride_bytes,
    serval_stream_repair_header_t* out_headers);

serval_status_t serval_go_add_repair_batch_flat(
    serval_stream_decoder_t* dec,
    const serval_stream_repair_header_t* hdrs,
    const uint8_t* flat_in,
    size_t stride_bytes,
    uint32_t count);

#ifdef __cplusplus
}
#endif

#endif /* SERVAL_GO_BRIDGE_H */
