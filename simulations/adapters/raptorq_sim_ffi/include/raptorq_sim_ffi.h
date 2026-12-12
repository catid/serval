#ifndef SERVAL_SIM_RAPTORQ_FFI_H
#define SERVAL_SIM_RAPTORQ_FFI_H

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Self-contained simulations-only Rust FFI shim for cberner/raptorq:
//   - Persistent SourceBlockDecoder (each unique ESI fed once, zero prefix replay)
//   - Full RFC 6330 8-bit SBN (0..255) passthrough on encoder & decoder
//   - Single-ESI repair emission (zero prefetch skew on per-packet emit histograms)

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAPTORQ_SIM_OK              0
#define RAPTORQ_SIM_NEED_MORE       1
#define RAPTORQ_SIM_INVALID_INPUT  (-1)
#define RAPTORQ_SIM_UNSUPPORTED_K  (-2)
#define RAPTORQ_SIM_UNSUPPORTED_ESI (-3)

typedef struct RaptorqSimPlan RaptorqSimPlan;
typedef struct RaptorqSimEncoder RaptorqSimEncoder;
typedef struct RaptorqSimDecoder RaptorqSimDecoder;

uint32_t raptorq_sim_max_k(void);
uint32_t raptorq_sim_max_esi(void);
uint8_t raptorq_sim_max_sbn(void);

RaptorqSimPlan* raptorq_sim_plan_generate(uint16_t k);
void raptorq_sim_plan_free(RaptorqSimPlan* plan);

RaptorqSimEncoder* raptorq_sim_encoder_create(
    const RaptorqSimPlan* plan,
    uint8_t sbn,
    uint16_t k,
    uint16_t symbol_size,
    const uint8_t* src_data,
    size_t src_len);

int raptorq_sim_encoder_repair_one(
    const RaptorqSimEncoder* enc,
    uint32_t esi,
    uint8_t* out_data,
    size_t out_len);

void raptorq_sim_encoder_free(RaptorqSimEncoder* enc);

RaptorqSimDecoder* raptorq_sim_decoder_create(
    uint8_t sbn,
    uint16_t k,
    uint16_t symbol_size);

// Feeds exactly ONE unique packet (sbn, esi, data[0..data_len)) into the persistent
// SourceBlockDecoder. Returns:
//   - RAPTORQ_SIM_OK (and writes exact k * symbol_size bytes into out_block) on solve,
//   - RAPTORQ_SIM_NEED_MORE while rank is not yet sufficient (decoder state preserved!),
//   - < 0 on invalid input / ESI > 2^24 - 1.
int raptorq_sim_decoder_add_packet(
    RaptorqSimDecoder* dec,
    uint32_t esi,
    const uint8_t* data,
    size_t data_len,
    uint8_t* out_block,
    size_t out_block_len);

void raptorq_sim_decoder_free(RaptorqSimDecoder* dec);

#ifdef __cplusplus
}
#endif

#endif  // SERVAL_SIM_RAPTORQ_FFI_H
