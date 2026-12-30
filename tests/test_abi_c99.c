/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Pure C99 / C11 (-fshort-enums) / Shared-Library ABI Verification for SERVAL_1.0:
 *   - Exercises all 21 exported C99 functions
 *   - Verifies exact struct sizes and field offsets across -fshort-enums
 *   - Verifies {0}-initialized serval_stream_params_t defaults (W=128, S=1408, AUTO, VARLEN)
 *   - Tests General, Tiny (<= 64 B -> 67 B self-describing wire), Priority UEP (20 B self-describing),
 *     8-row GEMM scatter-gather Batch APIs, split peek_recovered / 0-byte pop_recovered(NULL, 0),
 *     negative SERVAL_DRAIN / SERVAL_EMPTY sign rule, on_recovered zero-bounce callback, flush, reset, stats.
 */

#include "serval/serval.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_C(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "C99 ABI FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);      \
            abort();                                                                       \
        }                                                                                  \
    } while (0)

static void *alloc_aligned64(size_t n) {
    size_t total = n + 64u + sizeof(void *);
    uint8_t *raw = (uint8_t *)malloc(total);
    uintptr_t aligned;
    if (!raw) return NULL;
    aligned = ((uintptr_t)(raw + sizeof(void *)) + 63u) & ~(uintptr_t)63u;
    ((void **)aligned)[-1] = raw;
    return (void *)aligned;
}

static void free_aligned64(void *p) {
    if (p) {
        free(((void **)p)[-1]);
    }
}

static void verify_abi_layouts_and_zero_init(void) {
    serval_stream_params_t zparams;
    serval_decoder_limits_t zlim;
    serval_plan_t zplan;

    CHECK_C(sizeof(serval_status_t) == 4u);
    CHECK_C(sizeof(serval_isa_t) == 4u);
    CHECK_C(sizeof(serval_mode_t) == 4u);
    CHECK_C(sizeof(serval_framing_t) == 4u);
    CHECK_C(sizeof(serval_priority_t) == 4u);
    CHECK_C(sizeof(serval_scope_t) == 4u);
    CHECK_C(sizeof(serval_frame_t) == 16u);
    CHECK_C(sizeof(serval_packet_t) == 16u);
    CHECK_C(sizeof(serval_request_t) == 12u);
    CHECK_C(sizeof(serval_stream_params_t) == 56u);
    CHECK_C(sizeof(serval_stats_t) == 56u);

    CHECK_C(SERVAL_OK == 0);
    CHECK_C(SERVAL_DEFERRED > 0 && SERVAL_DUPLICATE > 0 && SERVAL_DEPENDENT > 0 && SERVAL_EXPIRED > 0);
    CHECK_C(SERVAL_EMPTY < 0 && SERVAL_DRAIN < 0);

    CHECK_C(offsetof(serval_stream_params_t, epoch) == 0u);
    CHECK_C(offsetof(serval_stream_params_t, window_packets) == 8u);
    CHECK_C(offsetof(serval_stream_params_t, max_packet_bytes) == 12u);
    CHECK_C(offsetof(serval_stream_params_t, mode) == 16u);
    CHECK_C(offsetof(serval_stream_params_t, framing) == 20u);
    CHECK_C(offsetof(serval_stream_params_t, code_seed) == 24u);

    /* {0}-initialized StreamParams resolves cleanly to W=128, S=1408, GENERAL, VARLEN */
    memset(&zparams, 0, sizeof(zparams));
    memset(&zlim, 0, sizeof(zlim));
    CHECK_C(serval_plan(&zparams, &zlim, &zplan) == SERVAL_OK);
    CHECK_C(zplan.window_packets == 128u);
    CHECK_C(zplan.max_packet_bytes == 1408u);
    CHECK_C(zplan.resolved_mode == SERVAL_MODE_GENERAL);
    CHECK_C(zplan.framing == SERVAL_VARLEN);
    CHECK_C(zplan.reorder_packets == 64u);
    CHECK_C(zplan.pending_repairs == 64u);

    /* SERVAL_NONE overrides 0-defaults to explicit 0 */
    zlim.reorder_packets = SERVAL_NONE;
    zlim.pending_repairs = SERVAL_NONE;
    CHECK_C(serval_plan(&zparams, &zlim, &zplan) == SERVAL_OK);
    CHECK_C(zplan.reorder_packets == 0u);
    CHECK_C(zplan.pending_repairs == 0u);

    /* Pointer-width-aware layout checks for limits, plan, and spans + A-10 explicit NULL defaults */
    CHECK_C(sizeof(serval_span_t) == 2u * sizeof(void *));
    CHECK_C(sizeof(serval_mut_span_t) == 2u * sizeof(void *));
    CHECK_C(offsetof(serval_span_t, data) == 0u);
    CHECK_C(offsetof(serval_span_t, bytes) == sizeof(void *));
    CHECK_C(offsetof(serval_decoder_limits_t, max_active_erasures) == 0u);
    CHECK_C(offsetof(serval_decoder_limits_t, reorder_packets) == 4u);
    CHECK_C(offsetof(serval_decoder_limits_t, pending_repairs) == 8u);
    if (sizeof(void *) == 8u) {
        CHECK_C(offsetof(serval_decoder_limits_t, on_recovered) == 16u);
        CHECK_C(offsetof(serval_decoder_limits_t, user_context) == 24u);
        CHECK_C(sizeof(serval_decoder_limits_t) == 32u);
        CHECK_C(offsetof(serval_plan_t, encoder_workspace_bytes) == 0u);
        CHECK_C(offsetof(serval_plan_t, decoder_workspace_bytes) == 8u);
        CHECK_C(offsetof(serval_plan_t, max_repair_bytes) == 16u);
        CHECK_C(sizeof(serval_plan_t) == 56u);
    } else if (sizeof(void *) == 4u) {
        CHECK_C(offsetof(serval_decoder_limits_t, on_recovered) == 16u);
        CHECK_C(offsetof(serval_decoder_limits_t, user_context) == 20u);
        CHECK_C(sizeof(serval_decoder_limits_t) == 24u);
        CHECK_C(offsetof(serval_plan_t, encoder_workspace_bytes) == 0u);
        CHECK_C(offsetof(serval_plan_t, decoder_workspace_bytes) == 4u);
        CHECK_C(offsetof(serval_plan_t, max_repair_bytes) == 8u);
        CHECK_C(sizeof(serval_plan_t) == 44u);
    }
    memset(&zlim, 0xFF, sizeof(zlim));
    serval_decoder_limits_default(&zlim);
    CHECK_C(zlim.max_active_erasures == 0u);
    CHECK_C(zlim.reorder_packets == 0u);
    CHECK_C(zlim.pending_repairs == 0u);
    CHECK_C(zlim.on_recovered == NULL);
    CHECK_C(zlim.user_context == NULL);
}

struct CallbackAccumulator {
    uint32_t count;
    uint32_t mask;
    uint32_t lengths[16];
    uint8_t first_byte[16];
};

static void SERVAL_CALL on_pkt_recovered(void *ctx, serval_packet_t packet, const uint8_t *payload) {
    struct CallbackAccumulator *acc = (struct CallbackAccumulator *)ctx;
    if (packet.seq < 16u) {
        acc->count += 1u;
        acc->mask |= (1u << (uint32_t)packet.seq);
        acc->lengths[packet.seq] = packet.bytes;
        acc->first_byte[packet.seq] = (packet.bytes > 0u && payload != NULL) ? payload[0] : 0u;
    }
}

static void test_general_batch_peek_and_callback_c99(void) {
    serval_stream_params_t params;
    serval_plan_t plan;
    void *ebuf, *dbuf;
    serval_encoder_t *enc = NULL;
    serval_decoder_t *dec = NULL;
    serval_request_t req;
    uint8_t batch_wire[8u][320u];
    serval_mut_span_t dst_spans[8u];
    serval_span_t rx_spans[8u];
    serval_status_t rx_sts[8u];
    serval_frame_t frames[8u];
    size_t done = 0u;
    uint32_t i;
    serval_packet_t pkt;
    uint8_t out[256];
    serval_stats_t stats;

    serval_stream_params_default(&params);
    params.window_packets = 64u;
    params.max_packet_bytes = 256u;
    params.epoch = 42u;

    CHECK_C(serval_plan(&params, NULL, &plan) == SERVAL_OK);
    CHECK_C(plan.encoder_workspace_bytes > 0u && plan.decoder_workspace_bytes > 0u);
    CHECK_C(plan.max_repair_bytes == 268u);

    ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
    dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
    CHECK_C(ebuf != NULL && dbuf != NULL);

    CHECK_C(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK && enc != NULL);
    CHECK_C(serval_decoder_create(&params, NULL, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK && dec != NULL);
    CHECK_C(serval_encoder_reset(enc, 42u) == SERVAL_OK);
    CHECK_C(serval_decoder_reset(dec, 42u) == SERVAL_OK);

    /* Drop 6 packets (including 0-byte seq=4) and recover with 8-row batch (4 Rolling + 4 Cauchy GEMM!) */
    for (i = 0u; i < 16u; ++i) {
        uint8_t src[200];
        uint64_t out_seq = 999u;
        size_t len = (i == 4u) ? 0u : (size_t)(21u + i * 9u);
        size_t k;
        for (k = 0u; k < len; ++k) {
            src[k] = (uint8_t)((i * 31u + k * 7u) & 0xFFu);
        }
        CHECK_C(serval_encoder_add_source(enc, (len == 0u) ? NULL : src, len, SERVAL_HIGH, &out_seq) == SERVAL_OK);
        CHECK_C(out_seq == (uint64_t)i);
        if (i != 1u && i != 4u && i != 7u && i != 9u && i != 12u && i != 14u) {
            CHECK_C(serval_decoder_add_source(dec, i, (len == 0u) ? NULL : src, len, SERVAL_HIGH) == SERVAL_OK);
        }
    }

    for (i = 0u; i < 8u; ++i) {
        dst_spans[i].data = batch_wire[i];
        dst_spans[i].bytes = sizeof(batch_wire[i]);
    }
    memset(&req, 0, sizeof(req));
    req.scope = SERVAL_NORMAL;
    CHECK_C(serval_encoder_emit_repair_batch(enc, &req, dst_spans, 8u, frames, &done) == SERVAL_OK);
    CHECK_C(done == 8u);
    for (i = 0u; i < 8u; ++i) {
        rx_spans[i].data = batch_wire[i];
        rx_spans[i].bytes = frames[i].bytes;
    }
    CHECK_C(serval_decoder_add_repair_batch(dec, rx_spans, 6u, rx_sts, &done) == SERVAL_OK);
    CHECK_C(done == 6u);

    /* Split peek_recovered vs pop_recovered (including 0-byte seq=4 with NULL/0!) */
    CHECK_C(serval_decoder_peek_recovered(dec, &pkt) == SERVAL_OK);
    CHECK_C(pkt.seq == 1u && pkt.bytes == 30u);
    CHECK_C(serval_decoder_pop_recovered(dec, out, 8u, &pkt) == SERVAL_SIZE);
    CHECK_C(pkt.seq == 1u && pkt.bytes == 30u);
    CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
    CHECK_C(pkt.seq == 1u && pkt.bytes == 30u);

    /* Next is 0-byte packet seq=4: peek succeeds, AND pop(NULL, 0) pops cleanly! */
    CHECK_C(serval_decoder_peek_recovered(dec, &pkt) == SERVAL_OK);
    CHECK_C(pkt.seq == 4u && pkt.bytes == 0u);
    CHECK_C(serval_decoder_pop_recovered(dec, NULL, 0u, &pkt) == SERVAL_OK);
    CHECK_C(pkt.seq == 4u && pkt.bytes == 0u);

    /* Pop remaining 4 packets (7, 9, 12, 14) */
    for (i = 0u; i < 4u; ++i) {
        CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
    }
    CHECK_C(serval_decoder_peek_recovered(dec, &pkt) == SERVAL_EMPTY);
    CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_EMPTY);
    {
        const serval_status_t fst = serval_decoder_flush(dec);
        CHECK_C(fst == SERVAL_EMPTY || fst == SERVAL_OK);
    }
    CHECK_C(serval_decoder_stats(dec, &stats) == SERVAL_OK);
    CHECK_C(stats.recovered == 6u);

    /* Verify on_recovered immediate callback delivers synchronously with 0 queued packets! */
    {
        struct CallbackAccumulator acc;
        serval_decoder_limits_t cb_lim;
        serval_plan_t cb_plan;
        void *cb_dbuf = NULL;
        serval_decoder_t *cb_dec = NULL;
        memset(&acc, 0, sizeof(acc));
        serval_decoder_limits_default(&cb_lim);
        cb_lim.on_recovered = on_pkt_recovered;
        cb_lim.user_context = &acc;

        serval_decoder_destroy(dec);
        dec = NULL;
        CHECK_C(serval_plan(&params, &cb_lim, &cb_plan) == SERVAL_OK);
        cb_dbuf = alloc_aligned64(cb_plan.decoder_workspace_bytes);
        CHECK_C(cb_dbuf != NULL);
        CHECK_C(serval_decoder_create(&params, &cb_lim, cb_dbuf, cb_plan.decoder_workspace_bytes, &cb_dec) == SERVAL_OK);
        for (i = 0u; i < 16u; ++i) {
            uint8_t src[200];
            size_t len = (i == 4u) ? 0u : (size_t)(21u + i * 9u);
            size_t k;
            for (k = 0u; k < len; ++k) {
                src[k] = (uint8_t)((i * 31u + k * 7u) & 0xFFu);
            }
            if (i != 1u && i != 4u && i != 7u && i != 9u && i != 12u && i != 14u) {
                CHECK_C(serval_decoder_add_source(cb_dec, i, (len == 0u) ? NULL : src, len, SERVAL_HIGH) == SERVAL_OK);
            }
        }
        CHECK_C(serval_decoder_add_repair_batch(cb_dec, rx_spans, 6u, NULL, &done) == SERVAL_OK);
        CHECK_C(done == 6u);
        CHECK_C(acc.count == 6u);
        CHECK_C(acc.mask == ((1u << 1u) | (1u << 4u) | (1u << 7u) | (1u << 9u) | (1u << 12u) | (1u << 14u)));
        CHECK_C(acc.lengths[4] == 0u && acc.lengths[1] == 30u && acc.first_byte[1] == 31u);
        CHECK_C(serval_decoder_peek_recovered(cb_dec, &pkt) == SERVAL_EMPTY);
        serval_decoder_destroy(cb_dec);
        free_aligned64(cb_dbuf);
    }

    serval_encoder_destroy(enc);
    free_aligned64(ebuf);
    free_aligned64(dbuf);
}

static void test_tiny_and_priority_c99(void) {
    /* Tiny 67-byte self-describing mode */
    {
        serval_stream_params_t params;
        serval_plan_t plan;
        void *ebuf, *dbuf;
        serval_encoder_t *enc = NULL;
        serval_decoder_t *dec = NULL;
        serval_frame_t frame;
        serval_packet_t pkt;
        uint8_t wire[67], out[64];
        const uint8_t msg[29] = "tiny-67-byte-c99-verification";

        serval_stream_params_default(&params);
        params.window_packets = 64u;
        params.max_packet_bytes = 64u;
        CHECK_C(serval_plan(&params, NULL, &plan) == SERVAL_OK);
        CHECK_C(plan.resolved_mode == SERVAL_MODE_TINY && plan.max_repair_bytes == 67u);
        ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        CHECK_C(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK_C(serval_decoder_create(&params, NULL, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        CHECK_C(serval_encoder_add_source(enc, msg, sizeof(msg), SERVAL_HIGH, NULL) == SERVAL_OK);
        CHECK_C(serval_encoder_emit_repair(enc, NULL, wire, sizeof(wire), &frame) == SERVAL_OK);
        CHECK_C(frame.bytes == 67u && frame.end == 1u);
        CHECK_C(serval_decoder_add_repair(dec, wire, frame.bytes) == SERVAL_OK);
        CHECK_C(serval_decoder_peek_recovered(dec, &pkt) == SERVAL_OK);
        CHECK_C(pkt.seq == 0u && pkt.bytes == sizeof(msg));
        CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
        CHECK_C(pkt.seq == 0u && pkt.bytes == sizeof(msg) && memcmp(out, msg, sizeof(msg)) == 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        free_aligned64(ebuf);
        free_aligned64(dbuf);
    }

    /* Priority UEP 20-byte self-describing mode */
    {
        serval_stream_params_t params;
        serval_plan_t plan;
        void *ebuf, *dbuf, *wbuf;
        serval_encoder_t *enc = NULL;
        serval_decoder_t *dec = NULL;
        serval_request_t req;
        serval_frame_t frame;
        serval_packet_t pkt;
        uint8_t hi[80], lo[120], out[256];

        memset(hi, 0x11, sizeof(hi));
        memset(lo, 0x22, sizeof(lo));
        serval_stream_params_default(&params);
        params.window_packets = 64u;
        params.max_packet_bytes = 256u;
        params.mode = SERVAL_MODE_PRIORITY;
        CHECK_C(serval_plan(&params, NULL, &plan) == SERVAL_OK);
        CHECK_C(plan.resolved_mode == SERVAL_MODE_PRIORITY_8 && plan.max_repair_bytes > 256u);
        ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        wbuf = alloc_aligned64(plan.max_repair_bytes);
        CHECK_C(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK_C(serval_decoder_create(&params, NULL, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        CHECK_C(serval_encoder_add_source(enc, hi, sizeof(hi), SERVAL_HIGH, NULL) == SERVAL_OK);
        CHECK_C(serval_encoder_add_source(enc, lo, sizeof(lo), SERVAL_LOW, NULL) == SERVAL_OK);

        memset(&req, 0, sizeof(req));
        req.scope = SERVAL_HIGH_ONLY;
        CHECK_C(serval_encoder_emit_repair(enc, &req, (uint8_t *)wbuf, plan.max_repair_bytes, &frame) == SERVAL_OK);
        CHECK_C(serval_decoder_add_repair(dec, (const uint8_t *)wbuf, frame.bytes) == SERVAL_OK);
        CHECK_C(serval_decoder_peek_recovered(dec, &pkt) == SERVAL_OK);
        CHECK_C(pkt.seq == 0u && pkt.bytes == sizeof(hi) && pkt.priority == SERVAL_HIGH);
        CHECK_C(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
        CHECK_C(pkt.seq == 0u && pkt.bytes == sizeof(hi) && pkt.priority == SERVAL_HIGH);
        CHECK_C(memcmp(out, hi, sizeof(hi)) == 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        free_aligned64(ebuf);
        free_aligned64(dbuf);
        free_aligned64(wbuf);
    }
}

int main(void) {
    const char *ver = serval_version();
    serval_isa_t active = serval_active_isa();
    CHECK_C(ver != NULL && ver[0] != 0);
    CHECK_C(strcmp(serval_status_string(SERVAL_OK), "SERVAL_OK") == 0);
    CHECK_C(serval_isa_supported(SERVAL_SCALAR) == 1);
    CHECK_C(serval_isa_supported(active) == 1);

    verify_abi_layouts_and_zero_init();
    test_general_batch_peek_and_callback_c99();
    test_tiny_and_priority_c99();

    printf("[PASS] test_abi_c99 (all 21 SERVAL_1.0 symbols verified)\n");
    return 0;
}
