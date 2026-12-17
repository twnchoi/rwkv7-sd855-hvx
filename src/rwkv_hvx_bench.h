#ifndef RWKV_HVX_BENCH_H
#define RWKV_HVX_BENCH_H

#include "rwkv_hvx_kernel.h"

/* 단독 커널 / 대역폭 마이크로벤치마크 래퍼 (기존 FastRPC ABI 호환 유지) */

static const uint8_t *g_bound_w4 = NULL;
static int g_bound_w4_len = 0;
static int g_bound_M = 0;
static int g_bound_K = 0;

static int32_t g_split_sink = 0;

static int rwkv_exec_gemv_i8(
    const uint8_t *w_packed, int w_len,
    const uint8_t *x_q, int x_len,
    int32_t *y_acc, int y_len,
    int M, int K, int num_threads, int iters, int64_t *out_us
) {
    if ((M & 31) != 0 || (K & 3) != 0 || M <= 0 || K <= 0) return -1;
    if (w_len < M * K || x_len < K || y_len < M) return -2;
    if (((uintptr_t)w_packed & 127) != 0 || ((uintptr_t)x_q & 3) != 0) return -3;
    if (!g_rwkv_pool.initialized && rwkv_pool_init(4) != 0) return -4;
    if (iters < 1) iters = 1;

    rwkv_gemv_i8_ctx_t ctx = { w_packed, x_q, y_acc, M, K, NULL };
    rwkv_pool_session_begin(num_threads);
    if (iters > 1) rwkv_pool_dispatch(rwkv_gemv_i8_worker, &ctx);
    int64_t t0 = HAP_perf_get_time_us();
    for (int it = 0; it < iters; ++it) {
        rwkv_pool_dispatch(rwkv_gemv_i8_worker, &ctx);
    }
    int64_t t1 = HAP_perf_get_time_us();
    rwkv_pool_session_end();

    *out_us = (t1 - t0) / iters;
    return 0;
}

static int rwkv_bind_w4_buf(const uint8_t *w4_buf, int w4_len, int M, int K, uint32_t *out_va) {
    if ((M & 31) != 0 || (K & 127) != 0 || M <= 0 || K <= 0) return -1;
    size_t expected = (size_t)(M >> 5) * (size_t)(K >> 7) * 17 * 128;
    if ((size_t)w4_len < expected) return -2;
    if (((uintptr_t)w4_buf & 127) != 0) return -3;

    g_bound_w4 = w4_buf;
    g_bound_w4_len = w4_len;
    g_bound_M = M;
    g_bound_K = K;
    if (out_va) *out_va = (uint32_t)(uintptr_t)w4_buf;
    FARF(ALWAYS, "RWKV_W4 bound resident DSP_VA=0x%08x (%d bytes, M=%d, K=%d)",
         (unsigned int)(uintptr_t)w4_buf, w4_len, M, K);
    return 0;
}

static int rwkv_unbind_w4_buf(void) {
    g_bound_w4 = NULL;
    g_bound_w4_len = 0;
    g_bound_M = 0;
    g_bound_K = 0;
    return 0;
}

static void rwkv_bench_compute_gsum(const uint8_t *x_q, int K, int32_t *x_gsum) {
    const int num_groups = K >> 6;
    const int8_t *xs = (const int8_t *)x_q;
    for (int g = 0; g < num_groups; ++g) {
        int32_t s = 0;
        const int8_t *xp = xs + (g << 6);
        for (int i = 0; i < 64; ++i) s += (int32_t)xp[i];
        x_gsum[g] = s * 8;
    }
}

static int rwkv_exec_gemv_w4_resident(
    const uint8_t *x_q, int x_len,
    int32_t *y_acc, int y_len,
    int num_threads, int iters, int64_t *out_us
) {
    if (!g_bound_w4 || g_bound_M <= 0 || g_bound_K <= 0) return -10;
    const int M = g_bound_M;
    const int K = g_bound_K;
    if (x_len < K || y_len < M || K > 8192) return -11;
    if (((uintptr_t)x_q & 3) != 0) return -12;
    if (!g_rwkv_pool.initialized && rwkv_pool_init(4) != 0) return -13;
    if (iters < 1) iters = 1;

    int32_t x_gsum[128];
    rwkv_bench_compute_gsum(x_q, K, x_gsum);
    rwkv_gemv_w4_ctx_t ctx = { g_bound_w4, x_q, x_gsum, y_acc, M, K };

    rwkv_pool_session_begin(num_threads);
    if (iters > 1) rwkv_pool_dispatch(rwkv_gemv_w4_worker, &ctx);
    int64_t t0 = HAP_perf_get_time_us();
    for (int it = 0; it < iters; ++it) {
        rwkv_pool_dispatch(rwkv_gemv_w4_worker, &ctx);
    }
    int64_t t1 = HAP_perf_get_time_us();
    rwkv_pool_session_end();

    *out_us = (t1 - t0) / iters;
    return 0;
}

static int rwkv_exec_gemv_w4(
    const uint8_t *w4_buf, int w4_len,
    const uint8_t *x_q, int x_len,
    int32_t *y_acc, int y_len,
    int M, int K, int num_threads, int iters, int64_t *out_us
) {
    if ((M & 31) != 0 || (K & 127) != 0 || M <= 0 || K <= 0) return -1;
    size_t expected = (size_t)(M >> 5) * (size_t)(K >> 7) * 17 * 128;
    if ((size_t)w4_len < expected || x_len < K || y_len < M || K > 8192) return -2;
    if (((uintptr_t)w4_buf & 127) != 0 || ((uintptr_t)x_q & 3) != 0) return -3;
    if (!g_rwkv_pool.initialized && rwkv_pool_init(4) != 0) return -4;
    if (iters < 1) iters = 1;

    int32_t x_gsum[128];
    rwkv_bench_compute_gsum(x_q, K, x_gsum);
    rwkv_gemv_w4_ctx_t ctx = { w4_buf, x_q, x_gsum, y_acc, M, K };

    rwkv_pool_session_begin(num_threads);
    if (iters > 1) rwkv_pool_dispatch(rwkv_gemv_w4_worker, &ctx);
    int64_t t0 = HAP_perf_get_time_us();
    for (int it = 0; it < iters; ++it) {
        rwkv_pool_dispatch(rwkv_gemv_w4_worker, &ctx);
    }
    int64_t t1 = HAP_perf_get_time_us();
    rwkv_pool_session_end();

    *out_us = (t1 - t0) / iters;
    return 0;
}

typedef struct {
    const HVX_Vector *bufs[4];
    int vecs[4];
    int num_bufs;
} rwkv_split4_ctx_t;

static void rwkv_split4_worker(int tid, int num_threads, void *arg) {
    const rwkv_split4_ctx_t *c = (const rwkv_split4_ctx_t *)arg;
    HVX_Vector x0 = Q6_V_vsplat_R(0x01020304);
    HVX_Vector x1 = Q6_V_vsplat_R(0x05060708);
    HVX_Vector x2 = Q6_V_vsplat_R(0x090a0b0c);
    HVX_Vector x3 = Q6_V_vsplat_R(0x0d0e0f10);
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;

    for (int bi = 0; bi < c->num_bufs; ++bi) {
        const HVX_Vector *vbase = c->bufs[bi];
        const int total = c->vecs[bi];
        const int chunk = (total / num_threads) & ~3;
        const int start = chunk * tid;
        const int end = (tid == num_threads - 1) ? (total & ~3) : (chunk * (tid + 1));
        if (start >= end) continue;

        const HVX_Vector *vp = vbase + start;
        const HVX_Vector *vend = vbase + end;
        Q6_l2fetch_AP((void *)vp, l2_desc);

        for (int i = 0; i < (end - start); i += 4) {
            if ((i & 15) == 0 && (vp + 16) < vend) {
                Q6_l2fetch_AP((void *)(vp + 16), l2_desc);
            }
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, vp[0], x0);
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, vp[1], x1);
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, vp[2], x2);
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, vp[3], x3);
            vp += 4;
        }
    }

    HVX_Vector sum = Q6_Vw_vadd_VwVw(
        Q6_Vw_vadd_VwVw(acc0, acc1),
        Q6_Vw_vadd_VwVw(acc2, acc3)
    );
    int32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = sum;
    __atomic_fetch_xor(&g_split_sink, tmp[0] ^ tmp[15] ^ tmp[31], __ATOMIC_RELAXED);
}

static int rwkv_exec_split4(
    const uint8_t *b0, int l0,
    const uint8_t *b1, int l1,
    const uint8_t *b2, int l2,
    const uint8_t *b3, int l3,
    int num_threads, int iters, int64_t *out_us
) {
    if (!g_rwkv_pool.initialized && rwkv_pool_init(4) != 0) return -1;
    if (iters < 1) iters = 1;

    const uint8_t *raw_p[4] = { b0, b1, b2, b3 };
    const int raw_l[4] = { l0, l1, l2, l3 };
    rwkv_split4_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));

    for (int i = 0; i < 4; ++i) {
        if (raw_p[i] && raw_l[i] >= 4096) {
            uintptr_t a = ((uintptr_t)raw_p[i] + 127) & ~(uintptr_t)127;
            size_t diff = (size_t)(a - (uintptr_t)raw_p[i]);
            if ((size_t)raw_l[i] > diff) {
                ctx.bufs[ctx.num_bufs] = (const HVX_Vector *)a;
                ctx.vecs[ctx.num_bufs] = (int)(((size_t)raw_l[i] - diff) / 128);
                ctx.num_bufs++;
            }
        }
    }
    if (ctx.num_bufs == 0) return -2;

    rwkv_pool_session_begin(num_threads);
    rwkv_pool_dispatch(rwkv_split4_worker, &ctx); /* 1x warmup */
    int64_t t0 = HAP_perf_get_time_us();
    for (int it = 0; it < iters; ++it) {
        rwkv_pool_dispatch(rwkv_split4_worker, &ctx);
    }
    int64_t t1 = HAP_perf_get_time_us();
    rwkv_pool_session_end();

    *out_us = (t1 - t0) / iters;
    return 0;
}

static void rwkv_run_w4_chunk_slices(
    const uint8_t *buf, const uint8_t *x_q, const int32_t *x_gsum,
    int32_t *y_dst, int M_slice, int K, int slices, size_t slice_bytes
) {
    for (int s = 0; s < slices; ++s) {
        rwkv_gemv_w4_ctx_t ctx = {
            buf + (size_t)s * slice_bytes, x_q, x_gsum, y_dst, M_slice, K
        };
        rwkv_pool_dispatch(rwkv_gemv_w4_worker, &ctx);
    }
}

/*
 * mode: 1 (1T), 2 (2T), 4 (4T), 24 (Hybrid: buf[0]=2T, buf[1..3]=4T)
 */
static int rwkv_exec_w4_split4(
    const uint8_t *b0, int l0,
    const uint8_t *b1, int l1,
    const uint8_t *b2, int l2,
    const uint8_t *b3, int l3,
    const uint8_t *x_q, int x_len,
    int32_t *y_out, int y_len,
    int M_slice, int K, int slices_per_buf,
    int mode, int iters, int64_t *out_us
) {
    if ((M_slice & 31) != 0 || (K & 127) != 0 || M_slice <= 0 || K <= 0 || K > 8192) return -1;
    if (slices_per_buf < 1 || x_len < K) return -2;
    if (((uintptr_t)x_q & 3) != 0) return -3;
    if (!g_rwkv_pool.initialized && rwkv_pool_init(4) != 0) return -4;
    if (iters < 1) iters = 1;

    const size_t slice_bytes = (size_t)(M_slice >> 5) * (size_t)(K >> 7) * 17 * 128;
    const size_t need_bytes = slice_bytes * (size_t)slices_per_buf;

    const uint8_t *raw_p[4] = { b0, b1, b2, b3 };
    const int raw_l[4] = { l0, l1, l2, l3 };
    const uint8_t *bufs[4];
    int num_bufs = 0;

    for (int i = 0; i < 4; ++i) {
        if (raw_p[i] && (size_t)raw_l[i] >= need_bytes) {
            if (((uintptr_t)raw_p[i] & 127) != 0) return -5;
            bufs[num_bufs++] = raw_p[i];
        }
    }
    if (num_bufs == 0) return -6;
    if (y_len < num_bufs * M_slice) return -7;

    int32_t x_gsum[128];
    rwkv_bench_compute_gsum(x_q, K, x_gsum);

    const int base_mode = mode & 0xFF;
    const int pf_a = (mode >> 8) & 0xFF;
    const int pf_b = (mode >> 16) & 0xFF;
    g_w4_pf_ahead = (pf_a == 255) ? 0 : ((pf_a == 0) ? 1 : pf_a);
    g_w4_pf_burst = (pf_b == 0) ? 1 : pf_b;

    int64_t t0 = 0, t1 = 0;
    if (base_mode == 24 && num_bufs > 1) {
        /* 1x warmup */
        rwkv_pool_session_begin(2);
        rwkv_run_w4_chunk_slices(bufs[0], x_q, x_gsum, y_out, M_slice, K, slices_per_buf, slice_bytes);
        rwkv_pool_session_end();
        rwkv_pool_session_begin(4);
        for (int bi = 1; bi < num_bufs; ++bi) {
            rwkv_run_w4_chunk_slices(bufs[bi], x_q, x_gsum, y_out + bi * M_slice, M_slice, K, slices_per_buf, slice_bytes);
        }
        rwkv_pool_session_end();

        t0 = HAP_perf_get_time_us();
        for (int it = 0; it < iters; ++it) {
            rwkv_pool_session_begin(2);
            rwkv_run_w4_chunk_slices(bufs[0], x_q, x_gsum, y_out, M_slice, K, slices_per_buf, slice_bytes);
            rwkv_pool_session_end();
            rwkv_pool_session_begin(4);
            for (int bi = 1; bi < num_bufs; ++bi) {
                rwkv_run_w4_chunk_slices(bufs[bi], x_q, x_gsum, y_out + bi * M_slice, M_slice, K, slices_per_buf, slice_bytes);
            }
            rwkv_pool_session_end();
        }
        t1 = HAP_perf_get_time_us();
    } else {
        int nt = (base_mode == 24) ? 2 : base_mode;
        rwkv_pool_session_begin(nt);
        for (int bi = 0; bi < num_bufs; ++bi) {
            rwkv_run_w4_chunk_slices(bufs[bi], x_q, x_gsum, y_out + bi * M_slice, M_slice, K, slices_per_buf, slice_bytes);
        }
        t0 = HAP_perf_get_time_us();
        for (int it = 0; it < iters; ++it) {
            for (int bi = 0; bi < num_bufs; ++bi) {
                rwkv_run_w4_chunk_slices(bufs[bi], x_q, x_gsum, y_out + bi * M_slice, M_slice, K, slices_per_buf, slice_bytes);
            }
        }
        t1 = HAP_perf_get_time_us();
        rwkv_pool_session_end();
    }

    g_w4_pf_ahead = 1;
    g_w4_pf_burst = 1;
    *out_us = (t1 - t0) / iters;
    return 0;
}

#endif /* RWKV_HVX_BENCH_H */
