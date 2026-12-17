/* SPDX-License-Identifier: MIT */
/* CDSP FastRPC skeleton entrypoints for RWKV-7 HVX engine. */

#include <stdlib.h>
#include <stdint.h>

#include "rwkv7_hvx.h"
#include "rwkv_hvx_kernel.h"
#include "rwkv_hvx_bench.h"
#include "rwkv7_engine.h"

int rwkv7_hvx_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    if (!handle) return -1;
    void *ctx = malloc(1);
    if (!ctx) return -1;
    *handle = (remote_handle64)ctx;
    return 0;
}

int rwkv7_hvx_close(remote_handle64 handle) {
    if (handle) free((void *)handle);
    return 0;
}

int rwkv7_hvx_init(remote_handle64 h, int max_threads) {
    (void)h;
    int rc = rwkv_pool_init(max_threads);
    if (rc != 0) return rc;
    rc = rwkv_selftest_w4_pg64();
    if (rc != 0) return rc;
    rc = rwkv_selftest_batch_b4_b8();
    if (rc != 0) return rc;
    rc = rwkv_selftest_ksplit();
    if (rc != 0) return rc;
    return rwkv7_selftest_wkv_hvx();
}

int rwkv7_hvx_deinit(remote_handle64 h) {
    (void)h;
    rwkv_unbind_w4_buf();
    return rwkv_pool_deinit();
}

int rwkv7_hvx_gemv_i8(
    remote_handle64 h,
    const unsigned char *w_packed, int w_packedLen,
    const unsigned char *x_q, int x_qLen,
    int *y_acc, int y_accLen,
    int M, int K, int num_threads, int iters,
    int64 *dsp_us
) {
    (void)h;
    int64_t us = 0;
    int rc = rwkv_exec_gemv_i8(
        (const uint8_t *)w_packed, w_packedLen,
        (const uint8_t *)x_q, x_qLen,
        (int32_t *)y_acc, y_accLen,
        M, K, num_threads, iters, &us
    );
    if (dsp_us) *dsp_us = (int64)us;
    return rc;
}

int rwkv7_hvx_bind_w4(
    remote_handle64 h,
    const unsigned char *w4_buf, int w4_bufLen,
    int M, int K, unsigned int *dsp_va
) {
    (void)h;
    uint32_t va = 0;
    int rc = rwkv_bind_w4_buf((const uint8_t *)w4_buf, w4_bufLen, M, K, &va);
    if (dsp_va) *dsp_va = (unsigned int)va;
    return rc;
}

int rwkv7_hvx_unbind_w4(remote_handle64 h) {
    (void)h;
    return rwkv_unbind_w4_buf();
}

int rwkv7_hvx_gemv_w4_resident(
    remote_handle64 h,
    const unsigned char *x_q, int x_qLen,
    int *y_acc, int y_accLen,
    int num_threads, int iters,
    int64 *dsp_us
) {
    (void)h;
    int64_t us = 0;
    int rc = rwkv_exec_gemv_w4_resident(
        (const uint8_t *)x_q, x_qLen,
        (int32_t *)y_acc, y_accLen,
        num_threads, iters, &us
    );
    if (dsp_us) *dsp_us = (int64)us;
    return rc;
}

int rwkv7_hvx_gemv_w4(
    remote_handle64 h,
    const unsigned char *w4_buf, int w4_bufLen,
    const unsigned char *x_q, int x_qLen,
    int *y_acc, int y_accLen,
    int M, int K, int num_threads, int iters,
    int64 *dsp_us
) {
    (void)h;
    int64_t us = 0;
    int rc = rwkv_exec_gemv_w4(
        (const uint8_t *)w4_buf, w4_bufLen,
        (const uint8_t *)x_q, x_qLen,
        (int32_t *)y_acc, y_accLen,
        M, K, num_threads, iters, &us
    );
    if (dsp_us) *dsp_us = (int64)us;
    return rc;
}

int rwkv7_hvx_bench_split4(
    remote_handle64 h,
    const unsigned char *b0, int b0Len,
    const unsigned char *b1, int b1Len,
    const unsigned char *b2, int b2Len,
    const unsigned char *b3, int b3Len,
    int num_threads, int iters, int64 *dsp_us
) {
    (void)h;
    int64_t us = 0;
    int rc = rwkv_exec_split4(
        (const uint8_t *)b0, b0Len,
        (const uint8_t *)b1, b1Len,
        (const uint8_t *)b2, b2Len,
        (const uint8_t *)b3, b3Len,
        num_threads, iters, &us
    );
    if (dsp_us) *dsp_us = (int64)us;
    return rc;
}

int rwkv7_hvx_bench_w4_split4(
    remote_handle64 h,
    const unsigned char *b0, int b0Len,
    const unsigned char *b1, int b1Len,
    const unsigned char *b2, int b2Len,
    const unsigned char *b3, int b3Len,
    const unsigned char *x_q, int x_qLen,
    int *y_out, int y_outLen,
    int M_slice, int K, int slices_per_buf,
    int mode, int iters, int64 *dsp_us
) {
    (void)h;
    int64_t us = 0;
    int rc = rwkv_exec_w4_split4(
        (const uint8_t *)b0, b0Len,
        (const uint8_t *)b1, b1Len,
        (const uint8_t *)b2, b2Len,
        (const uint8_t *)b3, b3Len,
        (const uint8_t *)x_q, x_qLen,
        (int32_t *)y_out, y_outLen,
        M_slice, K, slices_per_buf, mode, iters, &us
    );
    if (dsp_us) *dsp_us = (int64)us;
    return rc;
}

int rwkv7_hvx_run_steps(
    remote_handle64 h,
    const unsigned char *meta_buf, int meta_bufLen,
    const unsigned char *w0, int w0Len,
    const unsigned char *w1, int w1Len,
    const unsigned char *w2, int w2Len,
    const unsigned char *w3, int w3Len,
    unsigned char *state_buf, int state_bufLen,
    const int *prompt_tokens, int prompt_tokensLen,
    int *out_tokens, int out_tokensLen,
    float *out_diag, int out_diagLen,
    int max_new_tokens, int num_threads,
    float temperature, float top_p, float rep_penalty,
    int rng_seed, int stop_token,
    int64 *prefill_us, int64 *decode_us, int *generated_count
) {
    (void)h;
    int64_t pus = 0, dus = 0;
    int gcnt = 0;
    int rc = rwkv7_exec_run_steps(
        (const uint8_t *)meta_buf, meta_bufLen,
        (const uint8_t *)w0, w0Len,
        (const uint8_t *)w1, w1Len,
        (const uint8_t *)w2, w2Len,
        (const uint8_t *)w3, w3Len,
        (uint8_t *)state_buf, state_bufLen,
        (const int32_t *)prompt_tokens, prompt_tokensLen,
        (int32_t *)out_tokens, out_tokensLen,
        out_diag, out_diagLen,
        max_new_tokens, num_threads,
        temperature, top_p, rep_penalty, rng_seed, stop_token,
        &pus, &dus, &gcnt
    );
    if (prefill_us) *prefill_us = (int64)pus;
    if (decode_us)  *decode_us  = (int64)dus;
    if (generated_count) *generated_count = gcnt;
    return rc;
}
