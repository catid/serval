#ifndef RAPTORQ_FFI_H
#define RAPTORQ_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Return status codes
#define RAPTORQ_FFI_OK            0
#define RAPTORQ_FFI_NEED_MORE     1
#define RAPTORQ_FFI_INVALID_INPUT (-1)
#define RAPTORQ_FFI_UNSUPPORTED_K (-2)
#define RAPTORQ_FFI_UNSUPPORTED_ESI (-3)

// Opaque handle types
typedef struct RaptorqPlan RaptorqPlan;
typedef struct RaptorqEncoder RaptorqEncoder;

// Query active runtime SIMD ISA string ("avx512_gfni", "avx512", "avx2", "ssse3", "neon", "scalar")
const char* raptorq_ffi_isa_name(void);

// RFC 6330 / cberner/raptorq hard protocol limits
uint32_t raptorq_ffi_max_k(void);
uint32_t raptorq_ffi_max_esi(void);

// Generate reusable SourceBlockEncodingPlan for K source symbols (1 <= K <= 56403).
// Returns NULL if K is out of range.
RaptorqPlan* raptorq_ffi_plan_generate(uint16_t k);
void raptorq_ffi_plan_free(RaptorqPlan* plan);

// Zero-overhead one-shot encode using a precomputed SourceBlockEncodingPlan:
// Constructs SourceBlockEncoder::with_encoding_plan on `src_data` (k * symbol_size bytes),
// generates all requested repair symbols `repair_esis[0..num_repairs)` (each >= k and < 2^24),
// coalescing contiguous runs into batch `repair_packets(start, count)` calls, and writes
// packed payloads into `repairs_out` (num_repairs * symbol_size bytes).
int raptorq_ffi_encode_with_plan(
    const RaptorqPlan* plan,
    uint16_t k,
    uint16_t symbol_size,
    const uint8_t* src_data,
    const uint32_t* repair_esis,
    size_t num_repairs,
    uint8_t* repairs_out);

// Persistent encoder handle for Monte Carlo / repeated repair generation on one source block.
RaptorqEncoder* raptorq_ffi_encoder_create(
    const RaptorqPlan* plan,
    uint16_t k,
    uint16_t symbol_size,
    const uint8_t* src_data);

int raptorq_ffi_encoder_repair_batch(
    const RaptorqEncoder* enc,
    const uint32_t* repair_esis,
    size_t num_repairs,
    uint8_t* repairs_out);

void raptorq_ffi_encoder_free(RaptorqEncoder* enc);

// Zero-overhead single-shot batch decode:
// Feeds all `num_packets` packets (esis[i], flat_payloads + i * symbol_size) into a fresh
// SourceBlockDecoder and decodes in one shot into `out_data` (out_len >= k * symbol_size).
// Returns RAPTORQ_FFI_OK on success, RAPTORQ_FFI_NEED_MORE if rank-deficient, <0 on invalid input.
int raptorq_ffi_decode_batch(
    uint16_t k,
    uint16_t symbol_size,
    const uint32_t* esis,
    const uint8_t* flat_payloads,
    size_t num_packets,
    uint8_t* out_data,
    size_t out_len);

// Incremental decode for overhead calibration & Monte Carlo trials (zero per-packet FFI overhead):
// Feeds first `k` packets in one batch; if rank-deficient, feeds 1 packet at a time from
// `k .. total_packets` until decoding succeeds.
// Sets `*packets_used_out` to exact number of packets consumed (K + overhead) on success.
int raptorq_ffi_decode_incremental(
    uint16_t k,
    uint16_t symbol_size,
    const uint32_t* esis,
    const uint8_t* flat_payloads,
    size_t total_packets,
    uint8_t* out_data,
    size_t out_len,
    size_t* packets_used_out);

#ifdef __cplusplus
}
#endif

#endif // RAPTORQ_FFI_H
