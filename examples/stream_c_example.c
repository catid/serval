/* Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Pure C99 example exercising the 21-symbol SERVAL_1.0 C ABI (serval/serval.h).
 */

#include "serval/serval.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void* alloc_aligned64(size_t bytes, void** raw_out) {
    const size_t total = bytes + 64u;
    unsigned char* raw = (unsigned char*)malloc(total);
    uintptr_t addr;
    if (!raw) {
        *raw_out = NULL;
        return NULL;
    }
    *raw_out = raw;
    addr = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;
    return (void*)addr;
}

static int drain_recovered(serval_decoder_t* dec,
                           unsigned char rx_buf[512],
                           unsigned char src_pkts[64][512],
                           const size_t src_lens[64],
                           unsigned char got[64]) {
    for (;;) {
        serval_packet_t pkt;
        serval_status_t pst = serval_decoder_peek_recovered(dec, &pkt);
        if (pst == SERVAL_EMPTY) {
            return 1;
        }
        if (pst != SERVAL_OK) {
            return 0;
        }
        pst = serval_decoder_pop_recovered(dec, (pkt.bytes == 0u) ? NULL : rx_buf, (pkt.bytes == 0u) ? 0u : 512u, &pkt);
        if (pst != SERVAL_OK || pkt.seq >= 64u || pkt.bytes != src_lens[pkt.seq] ||
            (pkt.bytes > 0u && memcmp(rx_buf, src_pkts[pkt.seq], pkt.bytes) != 0)) {
            fprintf(stderr, "recovered mismatch\n");
            return 0;
        }
        got[pkt.seq] = 1u;
    }
}

int main(void) {
    serval_stream_params_t params;
    serval_plan_t plan;
    void *enc_raw = NULL, *dec_raw = NULL;
    void *enc_ws = NULL, *dec_ws = NULL;
    serval_encoder_t* enc = NULL;
    serval_decoder_t* dec = NULL;
    unsigned char* rep_buf = NULL;
    unsigned char rx_buf[512];
    unsigned char src_pkts[64][512];
    size_t src_lens[64];
    unsigned char got[64];
    uint64_t seq;
    int rc = 1;

    serval_stream_params_default(&params);
    params.window_packets = 32u;
    params.max_packet_bytes = 512u;

    if (serval_plan(&params, NULL, &plan) != SERVAL_OK) {
        fprintf(stderr, "serval_plan failed\n");
        return 1;
    }

    enc_ws = alloc_aligned64(plan.encoder_workspace_bytes, &enc_raw);
    dec_ws = alloc_aligned64(plan.decoder_workspace_bytes, &dec_raw);
    rep_buf = (unsigned char*)malloc(plan.max_repair_bytes);
    if (!enc_ws || !dec_ws || !rep_buf) {
        goto cleanup;
    }

    if (serval_encoder_create(&params, SERVAL_AUTO, enc_ws, plan.encoder_workspace_bytes, &enc) != SERVAL_OK ||
        serval_decoder_create(&params, NULL, dec_ws, plan.decoder_workspace_bytes, &dec) != SERVAL_OK) {
        fprintf(stderr, "create failed\n");
        goto cleanup;
    }

    memset(got, 0, sizeof(got));
    for (seq = 0u; seq < 64u; ++seq) {
        size_t i;
        uint64_t assigned_seq = 0u;
        const size_t len = (seq % 11u == 0u) ? 0u : (size_t)(48u + (seq * 37u) % 400u);
        src_lens[seq] = len;
        for (i = 0u; i < len; ++i) {
            src_pkts[seq][i] = (unsigned char)((seq * 53u) ^ (i * 19u) ^ 0x5Au);
        }
        if (serval_encoder_add_source(enc, (len == 0u) ? NULL : src_pkts[seq], len, SERVAL_HIGH, &assigned_seq) != SERVAL_OK ||
            assigned_seq != seq) {
            goto cleanup;
        }
        if (seq < 20u || seq >= 26u) {
            serval_status_t ast = serval_decoder_add_source(dec, seq, (len == 0u) ? NULL : src_pkts[seq], len, SERVAL_HIGH);
            if (ast == SERVAL_DRAIN) {
                if (!drain_recovered(dec, rx_buf, src_pkts, src_lens, got)) goto cleanup;
                ast = serval_decoder_add_source(dec, seq, (len == 0u) ? NULL : src_pkts[seq], len, SERVAL_HIGH);
            }
            if (ast < 0 || !drain_recovered(dec, rx_buf, src_pkts, src_lens, got)) {
                goto cleanup;
            }
            got[seq] = 1u;
        }
        if (seq == 25u) {
            unsigned r;
            serval_request_t tail_req;
            memset(&tail_req, 0, sizeof(tail_req));
            tail_req.scope = SERVAL_TAIL;
            for (r = 0u; r < 6u; ++r) {
                serval_frame_t fr;
                serval_status_t rst;
                if (serval_encoder_emit_repair(enc, &tail_req, rep_buf, plan.max_repair_bytes, &fr) != SERVAL_OK) {
                    goto cleanup;
                }
                rst = serval_decoder_add_repair(dec, rep_buf, fr.bytes);
                if (rst == SERVAL_DRAIN) {
                    if (!drain_recovered(dec, rx_buf, src_pkts, src_lens, got)) goto cleanup;
                    rst = serval_decoder_add_repair(dec, rep_buf, fr.bytes);
                }
                if (rst < 0 || !drain_recovered(dec, rx_buf, src_pkts, src_lens, got)) {
                    goto cleanup;
                }
            }
        }
    }

    for (seq = 0u; seq < 64u; ++seq) {
        if (!got[seq]) {
            fprintf(stderr, "missing packet %llu\n", (unsigned long long)seq);
            goto cleanup;
        }
    }
    printf("Serval C99 v%s: 64/64 variable-length packets verified!\n", serval_version());
    rc = 0;

cleanup:
    serval_decoder_destroy(dec);
    serval_encoder_destroy(enc);
    free(rep_buf);
    free(dec_raw);
    free(enc_raw);
    return rc;
}
