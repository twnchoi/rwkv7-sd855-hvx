#ifndef RWKV7_OPS_MT_H
#define RWKV7_OPS_MT_H

#include <stdint.h>
#include <math.h>
#include "rwkv_hvx_kernel.h"

/* ==================== 1-Pass Double-Accumulated LayerNorm + Fused Shift/AMax ==================== */

typedef struct {
    const float * __restrict__ x;
    const float * __restrict__ w;
    const float * __restrict__ b;
    float * __restrict__ y;
    int D;
    float partial_sum[4];
    float partial_sq[4];
    float partial_amax[4];
    float mean;
    float inv_std;
} rwkv7_ln_ctx_t;

typedef struct {
    const float * __restrict__ x;
    const float * __restrict__ ln_w;
    const float * __restrict__ ln_b;
    float * __restrict__ att_prev;
    const float * __restrict__ mx_r;
    const float * __restrict__ mx_w;
    const float * __restrict__ mx_k;
    const float * __restrict__ mx_v;
    const float * __restrict__ mx_a;
    const float * __restrict__ mx_g;
    float * __restrict__ xr;
    float * __restrict__ xw;
    float * __restrict__ xk;
    float * __restrict__ xv;
    float * __restrict__ xa;
    float * __restrict__ xg;
    int D;
    float mean;
    float inv_std;
    float partial_amax[4][6]; /* 0:r, 1:w, 2:k, 3:v, 4:a, 5:g */
} rwkv7_ln1_shift_ctx_t;

typedef struct {
    const float * __restrict__ x;
    const float * __restrict__ ln_w;
    const float * __restrict__ ln_b;
    float * __restrict__ ffn_prev;
    const float * __restrict__ mx_k;
    float * __restrict__ xk;
    int D;
    float mean;
    float inv_std;
    float partial_amax[4];
} rwkv7_ln2_shift_ctx_t;

typedef struct {
    const float * __restrict__ x;
    uint8_t * __restrict__ x_q;
    int32_t * __restrict__ x_gsum;
    uint8_t * __restrict__ x_gshift;
    int32_t * __restrict__ x_ground;
    int K;
    int K_pad;
    uint8_t base_shift;
    uint8_t gsum_mul;
    float partial_amax[4];
    float global_amax;
    float inv_scale;
} rwkv7_q_ctx_t;

/* Hardware FP32 2-pass LayerNorm stats: avoids Hexagon soft-float __hexagon_muldf3 */
static void rwkv7_ln_mean_worker(int tid, int num_threads, void *arg) {
    rwkv7_ln_ctx_t *c = (rwkv7_ln_ctx_t *)arg;
    const int s0 = (c->D * tid) / num_threads;
    const int s1 = (c->D * (tid + 1)) / num_threads;
    const float * __restrict__ x = c->x;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int i = s0;
    const int s_end = s0 + ((s1 - s0) & ~3);
    for (; i < s_end; i += 4) {
        sum0 += x[i + 0];
        sum1 += x[i + 1];
        sum2 += x[i + 2];
        sum3 += x[i + 3];
    }
    float sum = (sum0 + sum1) + (sum2 + sum3);
    for (; i < s1; ++i) sum += x[i];
    c->partial_sum[tid] = sum;
}

static void rwkv7_ln_var_worker(int tid, int num_threads, void *arg) {
    rwkv7_ln_ctx_t *c = (rwkv7_ln_ctx_t *)arg;
    const int s0 = (c->D * tid) / num_threads;
    const int s1 = (c->D * (tid + 1)) / num_threads;
    const float * __restrict__ x = c->x;
    const float mean = c->mean;
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    int i = s0;
    const int s_end = s0 + ((s1 - s0) & ~3);
    for (; i < s_end; i += 4) {
        float d0 = x[i + 0] - mean;
        float d1 = x[i + 1] - mean;
        float d2 = x[i + 2] - mean;
        float d3 = x[i + 3] - mean;
        sq0 += d0 * d0;
        sq1 += d1 * d1;
        sq2 += d2 * d2;
        sq3 += d3 * d3;
    }
    float sq = (sq0 + sq1) + (sq2 + sq3);
    for (; i < s1; ++i) {
        float d = x[i] - mean;
        sq += d * d;
    }
    c->partial_sq[tid] = sq;
}

static inline void rwkv7_ln_compute_stats(const float *x, int D, float *out_mean, float *out_inv_std) {
    rwkv7_ln_ctx_t ctx;
    ctx.x = x; ctx.D = D;
    rwkv_pool_dispatch(rwkv7_ln_mean_worker, &ctx);
    const int nt = g_rwkv_pool.active_threads;
    float sum = 0.0f;
    for (int t = 0; t < nt; ++t) sum += ctx.partial_sum[t];
    const float inv_d = 1.0f / (float)D;
    const float mean = sum * inv_d;
    ctx.mean = mean;
    rwkv_pool_dispatch(rwkv7_ln_var_worker, &ctx);
    float sq = 0.0f;
    for (int t = 0; t < nt; ++t) sq += ctx.partial_sq[t];
    float var = sq * inv_d;
    *out_mean = mean;
    *out_inv_std = 1.0f / sqrtf(var + 1e-5f);
}

static void rwkv7_ln_apply_worker(int tid, int num_threads, void *arg) {
    const rwkv7_ln_ctx_t *c = (const rwkv7_ln_ctx_t *)arg;
    const int s0 = (c->D * tid) / num_threads;
    const int s1 = (c->D * (tid + 1)) / num_threads;
    const float * __restrict__ x = c->x;
    const float * __restrict__ w = c->w;
    const float * __restrict__ b = c->b;
    float * __restrict__ y = c->y;
    const float mean = c->mean;
    const float inv_std = c->inv_std;
    for (int i = s0; i < s1; ++i) {
        y[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

static void rwkv7_ln_apply_amax_worker(int tid, int num_threads, void *arg) {
    rwkv7_ln_ctx_t *c = (rwkv7_ln_ctx_t *)arg;
    const int s0 = (c->D * tid) / num_threads;
    const int s1 = (c->D * (tid + 1)) / num_threads;
    const float * __restrict__ x = c->x;
    const float * __restrict__ w = c->w;
    const float * __restrict__ b = c->b;
    float * __restrict__ y = c->y;
    const float mean = c->mean;
    const float inv_std = c->inv_std;
    float am = 0.0f;
    for (int i = s0; i < s1; ++i) {
        float v = (x[i] - mean) * inv_std * w[i] + b[i];
        y[i] = v;
        float av = fabsf(v);
        if (av > am) am = av;
    }
    c->partial_amax[tid] = am;
}

static inline void rwkv7_layernorm_mt(
    const float *x, const float *w, const float *b, float *y, int D
) {
    rwkv7_ln_ctx_t ctx;
    ctx.x = x; ctx.w = w; ctx.b = b; ctx.y = y; ctx.D = D;
    rwkv7_ln_compute_stats(x, D, &ctx.mean, &ctx.inv_std);
    rwkv_pool_dispatch(rwkv7_ln_apply_worker, &ctx);
}

static inline float rwkv7_layernorm_amax_mt(
    const float *x, const float *w, const float *b, float *y, int D
) {
    rwkv7_ln_ctx_t ctx;
    ctx.x = x; ctx.w = w; ctx.b = b; ctx.y = y; ctx.D = D;
    rwkv7_ln_compute_stats(x, D, &ctx.mean, &ctx.inv_std);
    rwkv_pool_dispatch(rwkv7_ln_apply_amax_worker, &ctx);
    float am = 0.0f;
    const int nt = g_rwkv_pool.active_threads;
    for (int t = 0; t < nt; ++t) if (ctx.partial_amax[t] > am) am = ctx.partial_amax[t];
    return am;
}

/* Fused LN1 apply + TokenShift + 6x amax tiled in 64-float L1 chunks to avoid GPR spills */
static void rwkv7_ln1_shift_amax_worker(int tid, int num_threads, void *arg) {
    rwkv7_ln1_shift_ctx_t *c = (rwkv7_ln1_shift_ctx_t *)arg;
    const int s0 = (c->D * tid) / num_threads;
    const int s1 = (c->D * (tid + 1)) / num_threads;
    const float * __restrict__ x    = c->x;
    const float * __restrict__ ln_w = c->ln_w;
    const float * __restrict__ ln_b = c->ln_b;
    float * __restrict__ prev       = c->att_prev;
    const float mean = c->mean;
    const float inv_std = c->inv_std;

    float ar = 0.0f, aw = 0.0f, ak = 0.0f, av = 0.0f, aa = 0.0f, ag = 0.0f;
    float t_xn[64], t_xx[64];

    for (int base = s0; base < s1; base += 64) {
        int n = s1 - base;
        if (n > 64) n = 64;
        for (int j = 0; j < n; ++j) {
            int i = base + j;
            float xn = (x[i] - mean) * inv_std * ln_w[i] + ln_b[i];
            t_xn[j] = xn;
            t_xx[j] = prev[i] - xn;
            prev[i] = xn;
        }
        const float * __restrict__ mr = c->mx_r + base;
        const float * __restrict__ mw = c->mx_w + base;
        const float * __restrict__ mk = c->mx_k + base;
        float * __restrict__ yr = c->xr + base;
        float * __restrict__ yw = c->xw + base;
        float * __restrict__ yk = c->xk + base;
        for (int j = 0; j < n; ++j) {
            float xn = t_xn[j], xx = t_xx[j];
            float vr = xn + xx * mr[j]; yr[j] = vr; ar = fmaxf(ar, fabsf(vr));
            float vw = xn + xx * mw[j]; yw[j] = vw; aw = fmaxf(aw, fabsf(vw));
            float vk = xn + xx * mk[j]; yk[j] = vk; ak = fmaxf(ak, fabsf(vk));
        }
        const float * __restrict__ mv = c->mx_v + base;
        const float * __restrict__ ma = c->mx_a + base;
        const float * __restrict__ mg = c->mx_g + base;
        float * __restrict__ yv = c->xv + base;
        float * __restrict__ ya = c->xa + base;
        float * __restrict__ yg = c->xg + base;
        for (int j = 0; j < n; ++j) {
            float xn = t_xn[j], xx = t_xx[j];
            float vv = xn + xx * mv[j]; yv[j] = vv; av = fmaxf(av, fabsf(vv));
            float va = xn + xx * ma[j]; ya[j] = va; aa = fmaxf(aa, fabsf(va));
            float vg = xn + xx * mg[j]; yg[j] = vg; ag = fmaxf(ag, fabsf(vg));
        }
    }
    c->partial_amax[tid][0] = ar;
    c->partial_amax[tid][1] = aw;
    c->partial_amax[tid][2] = ak;
    c->partial_amax[tid][3] = av;
    c->partial_amax[tid][4] = aa;
    c->partial_amax[tid][5] = ag;
}

static inline void rwkv7_ln1_shift_amax_mt(
    const float *x, const float *ln_w, const float *ln_b, float *att_prev,
    const float *mx_r, const float *mx_w, const float *mx_k,
    const float *mx_v, const float *mx_a, const float *mx_g,
    float *xr, float *xw, float *xk, float *xv, float *xa, float *xg,
    int D, float out_amax[6]
) {
    rwkv7_ln1_shift_ctx_t ctx;
    ctx.x = x; ctx.ln_w = ln_w; ctx.ln_b = ln_b; ctx.att_prev = att_prev;
    ctx.mx_r = mx_r; ctx.mx_w = mx_w; ctx.mx_k = mx_k;
    ctx.mx_v = mx_v; ctx.mx_a = mx_a; ctx.mx_g = mx_g;
    ctx.xr = xr; ctx.xw = xw; ctx.xk = xk; ctx.xv = xv; ctx.xa = xa; ctx.xg = xg;
    ctx.D = D;
    rwkv7_ln_compute_stats(x, D, &ctx.mean, &ctx.inv_std);
    rwkv_pool_dispatch(rwkv7_ln1_shift_amax_worker, &ctx);

    const int nt = g_rwkv_pool.active_threads;
    for (int k = 0; k < 6; ++k) {
        float am = ctx.partial_amax[0][k];
        for (int t = 1; t < nt; ++t) {
            if (ctx.partial_amax[t][k] > am) am = ctx.partial_amax[t][k];
        }
        out_amax[k] = am;
    }
}

/* Fused LN2 apply + SHIFT_FFN + amax: eliminates x_norm roundtrip & 2 barriers/layer */
static void rwkv7_ln2_shift_amax_worker(int tid, int num_threads, void *arg) {
    rwkv7_ln2_shift_ctx_t *c = (rwkv7_ln2_shift_ctx_t *)arg;
    const int s0 = (c->D * tid) / num_threads;
    const int s1 = (c->D * (tid + 1)) / num_threads;
    const float * __restrict__ x    = c->x;
    const float * __restrict__ ln_w = c->ln_w;
    const float * __restrict__ ln_b = c->ln_b;
    float * __restrict__ prev       = c->ffn_prev;
    const float * __restrict__ mx_k = c->mx_k;
    float * __restrict__ xk         = c->xk;
    const float mean = c->mean;
    const float inv_std = c->inv_std;

    float am = 0.0f;
    for (int i = s0; i < s1; ++i) {
        float xn = (x[i] - mean) * inv_std * ln_w[i] + ln_b[i];
        float v = xn + (prev[i] - xn) * mx_k[i];
        prev[i] = xn;
        xk[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    c->partial_amax[tid] = am;
}

static inline float rwkv7_ln2_shift_amax_mt(
    const float *x, const float *ln_w, const float *ln_b,
    float *ffn_prev, const float *mx_k, float *xk, int D
) {
    rwkv7_ln2_shift_ctx_t ctx;
    ctx.x = x; ctx.ln_w = ln_w; ctx.ln_b = ln_b;
    ctx.ffn_prev = ffn_prev; ctx.mx_k = mx_k; ctx.xk = xk;
    ctx.D = D;
    rwkv7_ln_compute_stats(x, D, &ctx.mean, &ctx.inv_std);
    rwkv_pool_dispatch(rwkv7_ln2_shift_amax_worker, &ctx);

    float am = 0.0f;
    const int nt = g_rwkv_pool.active_threads;
    for (int t = 0; t < nt; ++t) if (ctx.partial_amax[t] > am) am = ctx.partial_amax[t];
    return am;
}

/* ==================== Phase 3: Batched 4T LN1/LN2 + TokenShift (4 dispatches/layer vs 48) ==================== */

typedef struct {
    float * const *x_b;
    int D;
    int B;
    float mean[8];
    float inv_std[8];
} rwkv7_ln_stats_b_ctx_t;

/* Computes exact bit-identical mean & inv_std to 4T B=1 rwkv7_ln_compute_stats per token */
static void rwkv7_ln_stats_b_worker(int tid, int num_threads, void *arg) {
    rwkv7_ln_stats_b_ctx_t *c = (rwkv7_ln_stats_b_ctx_t *)arg;
    const int b0 = (c->B * tid) / num_threads;
    const int b1 = (c->B * (tid + 1)) / num_threads;
    const int D = c->D;
    const float inv_d = 1.0f / (float)D;
    const int nt = num_threads;

    for (int b = b0; b < b1; ++b) {
        const float * __restrict__ x = c->x_b[b];
        float sum = 0.0f;
        for (int t = 0; t < nt; ++t) {
            const int s0 = (D * t) / nt;
            const int s1 = (D * (t + 1)) / nt;
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            int i = s0;
            const int s_end = s0 + ((s1 - s0) & ~3);
            for (; i < s_end; i += 4) {
                sum0 += x[i + 0]; sum1 += x[i + 1]; sum2 += x[i + 2]; sum3 += x[i + 3];
            }
            float ps = (sum0 + sum1) + (sum2 + sum3);
            for (; i < s1; ++i) ps += x[i];
            sum += ps;
        }
        const float mean = sum * inv_d;
        float sq = 0.0f;
        for (int t = 0; t < nt; ++t) {
            const int s0 = (D * t) / nt;
            const int s1 = (D * (t + 1)) / nt;
            float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            int i = s0;
            const int s_end = s0 + ((s1 - s0) & ~3);
            for (; i < s_end; i += 4) {
                float d0 = x[i + 0] - mean; float d1 = x[i + 1] - mean;
                float d2 = x[i + 2] - mean; float d3 = x[i + 3] - mean;
                sq0 += d0 * d0; sq1 += d1 * d1; sq2 += d2 * d2; sq3 += d3 * d3;
            }
            float pq = (sq0 + sq1) + (sq2 + sq3);
            for (; i < s1; ++i) { float d = x[i] - mean; pq += d * d; }
            sq += pq;
        }
        c->mean[b] = mean;
        c->inv_std[b] = 1.0f / sqrtf(sq * inv_d + 1e-5f);
    }
}

typedef struct {
    float * const *x_b;
    const float * __restrict__ ln_w;
    const float * __restrict__ ln_b;
    float * __restrict__ att_prev;
    const float * __restrict__ mx_r;
    const float * __restrict__ mx_w;
    const float * __restrict__ mx_k;
    const float * __restrict__ mx_v;
    const float * __restrict__ mx_a;
    const float * __restrict__ mx_g;
    float * const *xr_b;
    float * const *xw_b;
    float * const *xk_b;
    float * const *xv_b;
    float * const *xa_b;
    float * const *xg_b;
    const float *mean;
    const float *inv_std;
    int D;
    int B;
    float partial_amax[4][8][6];
} rwkv7_ln1_shift_b_ctx_t;

static void rwkv7_ln1_shift_amax_b_worker(int tid, int num_threads, void *arg) {
    rwkv7_ln1_shift_b_ctx_t *c = (rwkv7_ln1_shift_b_ctx_t *)arg;
    const int s0 = (c->D * tid) / num_threads;
    const int s1 = (c->D * (tid + 1)) / num_threads;
    const int B = c->B;
    const float * __restrict__ ln_w = c->ln_w;
    const float * __restrict__ ln_b = c->ln_b;
    float * __restrict__ prev       = c->att_prev;

    float am[8][6];
    for (int b = 0; b < B; ++b)
        for (int k = 0; k < 6; ++k) am[b][k] = 0.0f;

    float t_prev[64], t_xn[64], t_xx[64];

    for (int base = s0; base < s1; base += 64) {
        int n = s1 - base;
        if (n > 64) n = 64;
        for (int j = 0; j < n; ++j) t_prev[j] = prev[base + j];
        const float * __restrict__ lw = ln_w + base;
        const float * __restrict__ lb = ln_b + base;
        const float * __restrict__ mr = c->mx_r + base;
        const float * __restrict__ mw = c->mx_w + base;
        const float * __restrict__ mk = c->mx_k + base;
        const float * __restrict__ mv = c->mx_v + base;
        const float * __restrict__ ma = c->mx_a + base;
        const float * __restrict__ mg = c->mx_g + base;

        for (int b = 0; b < B; ++b) {
            const float * __restrict__ xb = c->x_b[b] + base;
            const float mean = c->mean[b];
            const float istd = c->inv_std[b];
            for (int j = 0; j < n; ++j) {
                float xn = (xb[j] - mean) * istd * lw[j] + lb[j];
                t_xn[j] = xn;
                t_xx[j] = t_prev[j] - xn;
                t_prev[j] = xn;
            }
            float ar = am[b][0], aw = am[b][1], ak = am[b][2];
            float * __restrict__ yr = c->xr_b[b] + base;
            float * __restrict__ yw = c->xw_b[b] + base;
            float * __restrict__ yk = c->xk_b[b] + base;
            for (int j = 0; j < n; ++j) {
                float xn = t_xn[j], xx = t_xx[j];
                float vr = xn + xx * mr[j]; yr[j] = vr; ar = fmaxf(ar, fabsf(vr));
                float vw = xn + xx * mw[j]; yw[j] = vw; aw = fmaxf(aw, fabsf(vw));
                float vk = xn + xx * mk[j]; yk[j] = vk; ak = fmaxf(ak, fabsf(vk));
            }
            am[b][0] = ar; am[b][1] = aw; am[b][2] = ak;

            float av = am[b][3], aa = am[b][4], ag = am[b][5];
            float * __restrict__ yv = c->xv_b[b] + base;
            float * __restrict__ ya = c->xa_b[b] + base;
            float * __restrict__ yg = c->xg_b[b] + base;
            for (int j = 0; j < n; ++j) {
                float xn = t_xn[j], xx = t_xx[j];
                float vv = xn + xx * mv[j]; yv[j] = vv; av = fmaxf(av, fabsf(vv));
                float va = xn + xx * ma[j]; ya[j] = va; aa = fmaxf(aa, fabsf(va));
                float vg = xn + xx * mg[j]; yg[j] = vg; ag = fmaxf(ag, fabsf(vg));
            }
            am[b][3] = av; am[b][4] = aa; am[b][5] = ag;
        }
        for (int j = 0; j < n; ++j) prev[base + j] = t_prev[j];
    }

    for (int b = 0; b < B; ++b)
        for (int k = 0; k < 6; ++k) c->partial_amax[tid][b][k] = am[b][k];
}

static inline void rwkv7_ln1_shift_amax_b_mt(
    float * const *x_b, const float *ln_w, const float *ln_b, float *att_prev,
    const float *mx_r, const float *mx_w, const float *mx_k,
    const float *mx_v, const float *mx_a, const float *mx_g,
    float * const *xr_b, float * const *xw_b, float * const *xk_b,
    float * const *xv_b, float * const *xa_b, float * const *xg_b,
    int D, int B,
    float *am_r, float *am_w, float *am_k, float *am_v, float *am_a, float *am_g
) {
    rwkv7_ln_stats_b_ctx_t sctx;
    sctx.x_b = x_b; sctx.D = D; sctx.B = B;
    rwkv_pool_dispatch(rwkv7_ln_stats_b_worker, &sctx);

    rwkv7_ln1_shift_b_ctx_t ctx;
    ctx.x_b = x_b; ctx.ln_w = ln_w; ctx.ln_b = ln_b; ctx.att_prev = att_prev;
    ctx.mx_r = mx_r; ctx.mx_w = mx_w; ctx.mx_k = mx_k;
    ctx.mx_v = mx_v; ctx.mx_a = mx_a; ctx.mx_g = mx_g;
    ctx.xr_b = xr_b; ctx.xw_b = xw_b; ctx.xk_b = xk_b;
    ctx.xv_b = xv_b; ctx.xa_b = xa_b; ctx.xg_b = xg_b;
    ctx.mean = sctx.mean; ctx.inv_std = sctx.inv_std;
    ctx.D = D; ctx.B = B;
    rwkv_pool_dispatch(rwkv7_ln1_shift_amax_b_worker, &ctx);

    const int nt = g_rwkv_pool.active_threads;
    for (int b = 0; b < B; ++b) {
        float m0 = ctx.partial_amax[0][b][0], m1 = ctx.partial_amax[0][b][1], m2 = ctx.partial_amax[0][b][2];
        float m3 = ctx.partial_amax[0][b][3], m4 = ctx.partial_amax[0][b][4], m5 = ctx.partial_amax[0][b][5];
        for (int t = 1; t < nt; ++t) {
            if (ctx.partial_amax[t][b][0] > m0) m0 = ctx.partial_amax[t][b][0];
            if (ctx.partial_amax[t][b][1] > m1) m1 = ctx.partial_amax[t][b][1];
            if (ctx.partial_amax[t][b][2] > m2) m2 = ctx.partial_amax[t][b][2];
            if (ctx.partial_amax[t][b][3] > m3) m3 = ctx.partial_amax[t][b][3];
            if (ctx.partial_amax[t][b][4] > m4) m4 = ctx.partial_amax[t][b][4];
            if (ctx.partial_amax[t][b][5] > m5) m5 = ctx.partial_amax[t][b][5];
        }
        am_r[b] = m0; am_w[b] = m1; am_k[b] = m2;
        am_v[b] = m3; am_a[b] = m4; am_g[b] = m5;
    }
}

typedef struct {
    float * const *x_b;
    const float * __restrict__ ln_w;
    const float * __restrict__ ln_b;
    float * __restrict__ ffn_prev;
    const float * __restrict__ mx_k;
    float * const *xk_b;
    const float *mean;
    const float *inv_std;
    int D;
    int B;
    float partial_amax[4][8];
} rwkv7_ln2_shift_b_ctx_t;

static void rwkv7_ln2_shift_amax_b_worker(int tid, int num_threads, void *arg) {
    rwkv7_ln2_shift_b_ctx_t *c = (rwkv7_ln2_shift_b_ctx_t *)arg;
    const int s0 = (c->D * tid) / num_threads;
    const int s1 = (c->D * (tid + 1)) / num_threads;
    const int B = c->B;
    const float * __restrict__ ln_w = c->ln_w;
    const float * __restrict__ ln_b = c->ln_b;
    const float * __restrict__ mx_k = c->mx_k;
    float * __restrict__ prev       = c->ffn_prev;

    float am[8];
    for (int b = 0; b < B; ++b) am[b] = 0.0f;

    for (int i = s0; i < s1; ++i) {
        float lw = ln_w[i], lb = ln_b[i], mk = mx_k[i];
        float p = prev[i];
        for (int b = 0; b < B; ++b) {
            float xn = (c->x_b[b][i] - c->mean[b]) * c->inv_std[b] * lw + lb;
            float v = xn + (p - xn) * mk;
            p = xn;
            c->xk_b[b][i] = v;
            am[b] = fmaxf(am[b], fabsf(v));
        }
        prev[i] = p;
    }
    for (int b = 0; b < B; ++b) c->partial_amax[tid][b] = am[b];
}

static inline void rwkv7_ln2_shift_amax_b_mt(
    float * const *x_b, const float *ln_w, const float *ln_b,
    float *ffn_prev, const float *mx_k, float * const *xk_b,
    int D, int B, float *out_amax
) {
    rwkv7_ln_stats_b_ctx_t sctx;
    sctx.x_b = x_b; sctx.D = D; sctx.B = B;
    rwkv_pool_dispatch(rwkv7_ln_stats_b_worker, &sctx);

    rwkv7_ln2_shift_b_ctx_t ctx;
    ctx.x_b = x_b; ctx.ln_w = ln_w; ctx.ln_b = ln_b;
    ctx.ffn_prev = ffn_prev; ctx.mx_k = mx_k; ctx.xk_b = xk_b;
    ctx.mean = sctx.mean; ctx.inv_std = sctx.inv_std;
    ctx.D = D; ctx.B = B;
    rwkv_pool_dispatch(rwkv7_ln2_shift_amax_b_worker, &ctx);

    const int nt = g_rwkv_pool.active_threads;
    for (int b = 0; b < B; ++b) {
        float am = ctx.partial_amax[0][b];
        for (int t = 1; t < nt; ++t) if (ctx.partial_amax[t][b] > am) am = ctx.partial_amax[t][b];
        out_amax[b] = am;
    }
}

/* ==================== Branchless 4x-Unrolled Quantization Workers ==================== */

static inline int rwkv7_round_clamp_i8(float v) {
    float c = fminf(127.0f, fmaxf(-127.0f, v));
    return Q6_R_convert_sf2w_R(c);
}

static inline int rwkv7_round_clamp_u8(float v) {
    float c = fminf(255.0f, fmaxf(0.0f, v));
    return Q6_R_convert_sf2w_R(c);
}

static void rwkv7_q_amax_worker(int tid, int num_threads, void *arg) {
    rwkv7_q_ctx_t *c = (rwkv7_q_ctx_t *)arg;
    const int s0 = (c->K * tid) / num_threads;
    const int s1 = (c->K * (tid + 1)) / num_threads;
    const float * __restrict__ x = c->x;
    float am = 0.0f;
    for (int i = s0; i < s1; ++i) am = fmaxf(am, fabsf(x[i]));
    c->partial_amax[tid] = am;
}

static inline uint8_t rwkv7_calc_pg_shift(float global_amax, float g_amax) {
    if (g_amax <= 1e-12f || g_amax >= global_amax * 0.5f) return 0;
    union { float f; uint32_t u; } ua, ug;
    ua.f = global_amax;
    ug.f = g_amax;
    int e = (int)((ua.u >> 23) & 0xFFu) - (int)((ug.u >> 23) & 0xFFu);
    if (e > 7) e = 7;
    if (e < 0) return 0;
    if (e > 0 && g_amax * (float)(1 << e) > global_amax) e--;
    return (uint8_t)e;
}

static void rwkv7_q_w4_u8_pg64_worker(int tid, int num_threads, void *arg) {
    const rwkv7_q_ctx_t *c = (const rwkv7_q_ctx_t *)arg;
    const int num_groups = c->K >> 6;
    const int g0 = (num_groups * tid) / num_threads;
    const int g1 = (num_groups * (tid + 1)) / num_threads;
    const float global_amax = c->global_amax;
    const float base_inv = c->inv_scale; /* 255.0f / global_amax */
    uint8_t * __restrict__ dst = c->x_q;

    for (int g = g0; g < g1; ++g) {
        const float * __restrict__ xp = c->x + (g << 6);
        uint8_t * __restrict__ dp = dst + (g << 6);
        float gm0 = 0.0f, gm1 = 0.0f, gm2 = 0.0f, gm3 = 0.0f;
        for (int i = 0; i < 64; i += 4) {
            gm0 = fmaxf(gm0, xp[i + 0]);
            gm1 = fmaxf(gm1, xp[i + 1]);
            gm2 = fmaxf(gm2, xp[i + 2]);
            gm3 = fmaxf(gm3, xp[i + 3]);
        }
        float gam = fmaxf(fmaxf(gm0, gm1), fmaxf(gm2, gm3));
        if (gam <= 1e-12f) {
            memset(dp, 0, 64);
            c->x_gsum[g] = 0;
            c->x_gshift[g] = c->base_shift;
            c->x_ground[g] = 0;
            continue;
        }
        uint8_t e = rwkv7_calc_pg_shift(global_amax, gam);
        float inv = base_inv * (float)(1 << e);
        int32_t gs = 0;
        for (int i = 0; i < 64; i += 4) {
            int q0 = rwkv7_round_clamp_u8(xp[i + 0] * inv);
            int q1 = rwkv7_round_clamp_u8(xp[i + 1] * inv);
            int q2 = rwkv7_round_clamp_u8(xp[i + 2] * inv);
            int q3 = rwkv7_round_clamp_u8(xp[i + 3] * inv);
            dp[i + 0] = (uint8_t)q0;
            dp[i + 1] = (uint8_t)q1;
            dp[i + 2] = (uint8_t)q2;
            dp[i + 3] = (uint8_t)q3;
            gs += q0 + q1 + q2 + q3;
        }
        uint8_t sg = (uint8_t)(e + c->base_shift);
        c->x_gsum[g] = gs * (int32_t)c->gsum_mul;
        c->x_gshift[g] = sg;
        c->x_ground[g] = (sg > 0) ? (1 << (sg - 1)) : 0;
    }
}

static void rwkv7_q_w4_i8_pg64_worker(int tid, int num_threads, void *arg) {
    const rwkv7_q_ctx_t *c = (const rwkv7_q_ctx_t *)arg;
    const int num_groups = c->K >> 6;
    const int g0 = (num_groups * tid) / num_threads;
    const int g1 = (num_groups * (tid + 1)) / num_threads;
    const float global_amax = c->global_amax;
    const float base_inv = c->inv_scale; /* 127.0f / global_amax */
    int8_t * __restrict__ dst = (int8_t *)c->x_q;

    for (int g = g0; g < g1; ++g) {
        const float * __restrict__ xp = c->x + (g << 6);
        int8_t * __restrict__ dp = dst + (g << 6);
        float gm0 = 0.0f, gm1 = 0.0f, gm2 = 0.0f, gm3 = 0.0f;
        for (int i = 0; i < 64; i += 4) {
            gm0 = fmaxf(gm0, fabsf(xp[i + 0]));
            gm1 = fmaxf(gm1, fabsf(xp[i + 1]));
            gm2 = fmaxf(gm2, fabsf(xp[i + 2]));
            gm3 = fmaxf(gm3, fabsf(xp[i + 3]));
        }
        float gam = fmaxf(fmaxf(gm0, gm1), fmaxf(gm2, gm3));
        if (gam <= 1e-12f) {
            memset(dp, 0, 64);
            if (c->x_gsum) c->x_gsum[g] = 0;
            c->x_gshift[g] = c->base_shift;
            c->x_ground[g] = 0;
            continue;
        }
        uint8_t e = rwkv7_calc_pg_shift(global_amax, gam);
        float inv = base_inv * (float)(1 << e);
        int32_t gs = 0;
        for (int i = 0; i < 64; i += 4) {
            int q0 = rwkv7_round_clamp_i8(xp[i + 0] * inv);
            int q1 = rwkv7_round_clamp_i8(xp[i + 1] * inv);
            int q2 = rwkv7_round_clamp_i8(xp[i + 2] * inv);
            int q3 = rwkv7_round_clamp_i8(xp[i + 3] * inv);
            dp[i + 0] = (int8_t)q0;
            dp[i + 1] = (int8_t)q1;
            dp[i + 2] = (int8_t)q2;
            dp[i + 3] = (int8_t)q3;
            gs += q0 + q1 + q2 + q3;
        }
        uint8_t sg = (uint8_t)(e + c->base_shift);
        if (c->x_gsum) c->x_gsum[g] = gs * (int32_t)c->gsum_mul;
        c->x_gshift[g] = sg;
        c->x_ground[g] = (sg > 0) ? (1 << (sg - 1)) : 0;
    }
}

static void rwkv7_q_w8_worker(int tid, int num_threads, void *arg) {
    const rwkv7_q_ctx_t *c = (const rwkv7_q_ctx_t *)arg;
    const int s0 = (c->K_pad * tid) / num_threads;
    const int s1 = (c->K_pad * (tid + 1)) / num_threads;
    const float inv = c->inv_scale;
    int8_t * __restrict__ dst = (int8_t *)c->x_q;
    const int K = c->K;
    int i = s0;
    int body_end = (s1 < K) ? s1 : K;
    int body_unroll = s0 + ((body_end - s0) & ~3);
    for (; i < body_unroll; i += 4) {
        dst[i + 0] = (int8_t)rwkv7_round_clamp_i8(c->x[i + 0] * inv);
        dst[i + 1] = (int8_t)rwkv7_round_clamp_i8(c->x[i + 1] * inv);
        dst[i + 2] = (int8_t)rwkv7_round_clamp_i8(c->x[i + 2] * inv);
        dst[i + 3] = (int8_t)rwkv7_round_clamp_i8(c->x[i + 3] * inv);
    }
    for (; i < body_end; ++i) dst[i] = (int8_t)rwkv7_round_clamp_i8(c->x[i] * inv);
    for (; i < s1; ++i) dst[i] = 0;
}

static inline int rwkv7_quantize_pg64_u8_cfg_known_amax_mt(
    const float *x, float amax, uint8_t *x_q, int K, float *out_scale,
    int32_t *x_gsum, uint8_t *x_gshift, int32_t *x_ground,
    uint8_t base_shift, uint8_t gsum_mul
) {
    if (amax < 1e-12f) { *out_scale = 0.0f; return 0; }
    rwkv7_q_ctx_t ctx;
    ctx.x = x; ctx.x_q = x_q;
    ctx.x_gsum = x_gsum; ctx.x_gshift = x_gshift; ctx.x_ground = x_ground;
    ctx.K = K; ctx.K_pad = K;
    ctx.base_shift = base_shift;
    ctx.gsum_mul = gsum_mul;
    *out_scale = amax * (1.0f / 255.0f);
    ctx.global_amax = amax;
    ctx.inv_scale = 255.0f / amax;
    rwkv_pool_dispatch(rwkv7_q_w4_u8_pg64_worker, &ctx);
    return 1;
}

static inline int rwkv7_quantize_pg64_u8_known_amax_mt(
    const float *x, float amax, uint8_t *x_q, int K, float *out_scale,
    int32_t *x_gsum, uint8_t *x_gshift, int32_t *x_ground
) {
    return rwkv7_quantize_pg64_u8_cfg_known_amax_mt(
        x, amax, x_q, K, out_scale, x_gsum, x_gshift, x_ground, 1u, 8u
    );
}

static inline int rwkv7_quantize_pg64_i8_cfg_known_amax_mt(
    const float *x, float amax, uint8_t *x_q, int K, float *out_scale,
    int32_t *x_gsum, uint8_t *x_gshift, int32_t *x_ground,
    uint8_t base_shift, uint8_t gsum_mul
) {
    if (amax < 1e-12f) { *out_scale = 0.0f; return 0; }
    rwkv7_q_ctx_t ctx;
    ctx.x = x; ctx.x_q = x_q;
    ctx.x_gsum = x_gsum; ctx.x_gshift = x_gshift; ctx.x_ground = x_ground;
    ctx.K = K; ctx.K_pad = K;
    ctx.base_shift = base_shift;
    ctx.gsum_mul = gsum_mul;
    *out_scale = amax * (1.0f / 127.0f);
    ctx.global_amax = amax;
    ctx.inv_scale = 127.0f / amax;
    rwkv_pool_dispatch(rwkv7_q_w4_i8_pg64_worker, &ctx);
    return 1;
}

static inline int rwkv7_quantize_pg64_i8_known_amax_mt(
    const float *x, float amax, uint8_t *x_q, int K, float *out_scale,
    int32_t *x_gsum, uint8_t *x_gshift, int32_t *x_ground
) {
    return rwkv7_quantize_pg64_i8_cfg_known_amax_mt(
        x, amax, x_q, K, out_scale, x_gsum, x_gshift, x_ground, 0u, 8u
    );
}

static inline int rwkv7_quantize_pg64_i8_cfg_mt(
    const float *x, uint8_t *x_q, int K, float *out_scale,
    int32_t *x_gsum, uint8_t *x_gshift, int32_t *x_ground,
    uint8_t base_shift, uint8_t gsum_mul
) {
    rwkv7_q_ctx_t ctx;
    ctx.x = x; ctx.x_q = x_q;
    ctx.x_gsum = x_gsum; ctx.x_gshift = x_gshift; ctx.x_ground = x_ground;
    ctx.K = K; ctx.K_pad = K;
    rwkv_pool_dispatch(rwkv7_q_amax_worker, &ctx);
    float amax = 0.0f;
    const int nt = g_rwkv_pool.active_threads;
    for (int t = 0; t < nt; ++t) if (ctx.partial_amax[t] > amax) amax = ctx.partial_amax[t];
    return rwkv7_quantize_pg64_i8_cfg_known_amax_mt(
        x, amax, x_q, K, out_scale, x_gsum, x_gshift, x_ground, base_shift, gsum_mul
    );
}

static inline int rwkv7_quantize_pg64_i8_mt(
    const float *x, uint8_t *x_q, int K, float *out_scale,
    int32_t *x_gsum, uint8_t *x_gshift, int32_t *x_ground
) {
    return rwkv7_quantize_pg64_i8_cfg_mt(
        x, x_q, K, out_scale, x_gsum, x_gshift, x_ground, 0u, 8u
    );
}

static inline int rwkv7_quantize_act_i8(
    const float *x, uint8_t *x_q, int K, int K_pad, float *out_scale
) {
    float amax = 0.0f;
    for (int i = 0; i < K; ++i) amax = fmaxf(amax, fabsf(x[i]));
    if (amax < 1e-12f) {
        *out_scale = 0.0f;
        return 0;
    }
    *out_scale = amax * (1.0f / 127.0f);
    const float inv = 127.0f / amax;
    int8_t *dst = (int8_t *)x_q;
    for (int i = 0; i < K; ++i) dst[i] = (int8_t)rwkv7_round_clamp_i8(x[i] * inv);
    for (int i = K; i < K_pad; ++i) dst[i] = 0;
    return 1;
}

static inline int rwkv7_quantize_act_i8_known_amax_mt(
    const float *x, float amax, uint8_t *x_q, int K, int K_pad, float *out_scale
) {
    if (amax < 1e-12f) { *out_scale = 0.0f; return 0; }
    *out_scale = amax * (1.0f / 127.0f);
    if (K < 512) {
        const float inv = 127.0f / amax;
        int8_t *dst = (int8_t *)x_q;
        for (int i = 0; i < K; ++i) dst[i] = (int8_t)rwkv7_round_clamp_i8(x[i] * inv);
        for (int i = K; i < K_pad; ++i) dst[i] = 0;
        return 1;
    }
    rwkv7_q_ctx_t ctx;
    ctx.x = x; ctx.x_q = x_q; ctx.x_gsum = NULL; ctx.K = K; ctx.K_pad = K_pad;
    ctx.inv_scale = 127.0f / amax;
    rwkv_pool_dispatch(rwkv7_q_w8_worker, &ctx);
    return 1;
}

static inline int rwkv7_quantize_act_i8_mt(
    const float *x, uint8_t *x_q, int K, int K_pad, float *out_scale
) {
    if (K < 512) return rwkv7_quantize_act_i8(x, x_q, K, K_pad, out_scale);
    rwkv7_q_ctx_t ctx;
    ctx.x = x; ctx.x_q = x_q; ctx.x_gsum = NULL; ctx.K = K; ctx.K_pad = K_pad;
    rwkv_pool_dispatch(rwkv7_q_amax_worker, &ctx);
    float amax = 0.0f;
    const int nt = g_rwkv_pool.active_threads;
    for (int t = 0; t < nt; ++t) if (ctx.partial_amax[t] > amax) amax = ctx.partial_amax[t];
    return rwkv7_quantize_act_i8_known_amax_mt(x, amax, x_q, K, K_pad, out_scale);
}

/* ==================== Phase 3: Single-Dispatch 4T Batched Quantizers (x_pack + m_pack) ==================== */

typedef struct {
    float * const *x_b;
    uint32_t * __restrict__ x_pack;
    rwkv_pg_meta_b8_t * __restrict__ m_pack;
    uint8_t * const *x_q_out; /* optional per-token contiguous copy (used by att_v -> v1 reuse) */
    float global_amax[8];
    float inv_scale[8];
    int ok[8];
    int K;
    int K_pad;
    int B;
    uint8_t base_shift;
} rwkv7_q_b_ctx_t;

static void rwkv7_q_w4_i8_pg64_b_worker(int tid, int num_threads, void *arg) {
    const rwkv7_q_b_ctx_t *c = (const rwkv7_q_b_ctx_t *)arg;
    const int num_groups = c->K >> 6;
    const int g0 = (num_groups * tid) / num_threads;
    const int g1 = (num_groups * (tid + 1)) / num_threads;
    const int B = c->B;
    const uint8_t bs = c->base_shift;
    uint32_t * __restrict__ x_pack = c->x_pack;
    rwkv_pg_meta_b8_t * __restrict__ m_pack = c->m_pack;

    for (int g = g0; g < g1; ++g) {
        rwkv_pg_meta_b8_t *mp = m_pack + g;
        uint32_t *xp_g = x_pack + (g << 4) * B;
        for (int b = 0; b < B; ++b) {
            uint32_t *xq_b = (c->x_q_out && c->x_q_out[b]) ? ((uint32_t *)c->x_q_out[b] + (g << 4)) : NULL;
            if (!c->ok[b]) {
                for (int k4 = 0; k4 < 16; ++k4) xp_g[k4 * B + b] = 0u;
                if (xq_b) memset(xq_b, 0, 64);
                mp->gsum[b] = 0;
                mp->ground[b] = 0;
                mp->gshift[b] = bs;
                continue;
            }
            const float * __restrict__ xp = c->x_b[b] + (g << 6);
            float gm0 = 0.0f, gm1 = 0.0f, gm2 = 0.0f, gm3 = 0.0f;
            for (int i = 0; i < 64; i += 4) {
                gm0 = fmaxf(gm0, fabsf(xp[i + 0]));
                gm1 = fmaxf(gm1, fabsf(xp[i + 1]));
                gm2 = fmaxf(gm2, fabsf(xp[i + 2]));
                gm3 = fmaxf(gm3, fabsf(xp[i + 3]));
            }
            float gam = fmaxf(fmaxf(gm0, gm1), fmaxf(gm2, gm3));
            if (gam <= 1e-12f) {
                for (int k4 = 0; k4 < 16; ++k4) xp_g[k4 * B + b] = 0u;
                if (xq_b) memset(xq_b, 0, 64);
                mp->gsum[b] = 0;
                mp->ground[b] = 0;
                mp->gshift[b] = bs;
                continue;
            }
            uint8_t e = rwkv7_calc_pg_shift(c->global_amax[b], gam);
            float inv = c->inv_scale[b] * (float)(1 << e);
            int32_t gs = 0;
            for (int k4 = 0; k4 < 16; ++k4) {
                const int i = k4 << 2;
                int q0 = rwkv7_round_clamp_i8(xp[i + 0] * inv);
                int q1 = rwkv7_round_clamp_i8(xp[i + 1] * inv);
                int q2 = rwkv7_round_clamp_i8(xp[i + 2] * inv);
                int q3 = rwkv7_round_clamp_i8(xp[i + 3] * inv);
                uint32_t w = ((uint32_t)(uint8_t)(int8_t)q0)
                           | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                           | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                           | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
                xp_g[k4 * B + b] = w;
                if (xq_b) xq_b[k4] = w;
                gs += q0 + q1 + q2 + q3;
            }
            uint8_t sg = (uint8_t)(e + bs);
            mp->gsum[b] = gs;
            mp->gshift[b] = sg;
            mp->ground[b] = (sg > 0) ? (1 << (sg - 1)) : 0;
        }
    }
}

static void rwkv7_q_w4_u8_pg64_b_worker(int tid, int num_threads, void *arg) {
    const rwkv7_q_b_ctx_t *c = (const rwkv7_q_b_ctx_t *)arg;
    const int num_groups = c->K >> 6;
    const int g0 = (num_groups * tid) / num_threads;
    const int g1 = (num_groups * (tid + 1)) / num_threads;
    const int B = c->B;
    const uint8_t bs = c->base_shift;
    uint32_t * __restrict__ x_pack = c->x_pack;
    rwkv_pg_meta_b8_t * __restrict__ m_pack = c->m_pack;

    for (int g = g0; g < g1; ++g) {
        rwkv_pg_meta_b8_t *mp = m_pack + g;
        uint32_t *xp_g = x_pack + (g << 4) * B;
        for (int b = 0; b < B; ++b) {
            if (!c->ok[b]) {
                for (int k4 = 0; k4 < 16; ++k4) xp_g[k4 * B + b] = 0u;
                mp->gsum[b] = 0;
                mp->ground[b] = 0;
                mp->gshift[b] = bs;
                continue;
            }
            const float * __restrict__ xp = c->x_b[b] + (g << 6);
            float gm0 = 0.0f, gm1 = 0.0f, gm2 = 0.0f, gm3 = 0.0f;
            for (int i = 0; i < 64; i += 4) {
                gm0 = fmaxf(gm0, xp[i + 0]);
                gm1 = fmaxf(gm1, xp[i + 1]);
                gm2 = fmaxf(gm2, xp[i + 2]);
                gm3 = fmaxf(gm3, xp[i + 3]);
            }
            float gam = fmaxf(fmaxf(gm0, gm1), fmaxf(gm2, gm3));
            if (gam <= 1e-12f) {
                for (int k4 = 0; k4 < 16; ++k4) xp_g[k4 * B + b] = 0u;
                mp->gsum[b] = 0;
                mp->ground[b] = 0;
                mp->gshift[b] = bs;
                continue;
            }
            uint8_t e = rwkv7_calc_pg_shift(c->global_amax[b], gam);
            float inv = c->inv_scale[b] * (float)(1 << e);
            int32_t gs = 0;
            for (int k4 = 0; k4 < 16; ++k4) {
                const int i = k4 << 2;
                int q0 = rwkv7_round_clamp_u8(xp[i + 0] * inv);
                int q1 = rwkv7_round_clamp_u8(xp[i + 1] * inv);
                int q2 = rwkv7_round_clamp_u8(xp[i + 2] * inv);
                int q3 = rwkv7_round_clamp_u8(xp[i + 3] * inv);
                uint32_t w = ((uint32_t)(uint8_t)q0)
                           | ((uint32_t)(uint8_t)q1 << 8)
                           | ((uint32_t)(uint8_t)q2 << 16)
                           | ((uint32_t)(uint8_t)q3 << 24);
                xp_g[k4 * B + b] = w;
                gs += q0 + q1 + q2 + q3;
            }
            uint8_t sg = (uint8_t)(e + bs);
            mp->gsum[b] = gs;
            mp->gshift[b] = sg;
            mp->ground[b] = (sg > 0) ? (1 << (sg - 1)) : 0;
        }
    }
}

static void rwkv7_q_w8_b_worker(int tid, int num_threads, void *arg) {
    const rwkv7_q_b_ctx_t *c = (const rwkv7_q_b_ctx_t *)arg;
    const int k_blocks = c->K_pad >> 2;
    const int k0 = (k_blocks * tid) / num_threads;
    const int k1 = (k_blocks * (tid + 1)) / num_threads;
    const int K = c->K;
    const int B = c->B;
    uint32_t * __restrict__ x_pack = c->x_pack;

    for (int k4 = k0; k4 < k1; ++k4) {
        const int i = k4 << 2;
        uint32_t *dst = x_pack + k4 * B;
        if (i + 4 <= K) {
            for (int b = 0; b < B; ++b) {
                if (!c->ok[b]) { dst[b] = 0u; continue; }
                const float * __restrict__ xp = c->x_b[b] + i;
                const float inv = c->inv_scale[b];
                int q0 = rwkv7_round_clamp_i8(xp[0] * inv);
                int q1 = rwkv7_round_clamp_i8(xp[1] * inv);
                int q2 = rwkv7_round_clamp_i8(xp[2] * inv);
                int q3 = rwkv7_round_clamp_i8(xp[3] * inv);
                dst[b] = ((uint32_t)(uint8_t)(int8_t)q0)
                       | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                       | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                       | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            }
        } else if (i < K) {
            for (int b = 0; b < B; ++b) {
                if (!c->ok[b]) { dst[b] = 0u; continue; }
                const float * __restrict__ xp = c->x_b[b];
                const float inv = c->inv_scale[b];
                uint32_t w = 0u;
                for (int j = 0; j < 4; ++j) {
                    if (i + j < K) {
                        int q = rwkv7_round_clamp_i8(xp[i + j] * inv);
                        w |= ((uint32_t)(uint8_t)(int8_t)q << (j << 3));
                    }
                }
                dst[b] = w;
            }
        } else {
            for (int b = 0; b < B; ++b) dst[b] = 0u;
        }
    }
}

static inline void rwkv7_quantize_pg64_i8_b_mt(
    float * const *x_b, const float *amax_b, uint32_t *x_pack, rwkv_pg_meta_b8_t *m_pack,
    uint8_t * const *x_q_out, int K, uint8_t base_shift, int B,
    float *out_scale_b, int *out_ok_b
) {
    rwkv7_q_b_ctx_t ctx;
    ctx.x_b = x_b; ctx.x_pack = x_pack; ctx.m_pack = m_pack; ctx.x_q_out = x_q_out;
    ctx.K = K; ctx.K_pad = K; ctx.B = B; ctx.base_shift = base_shift;
    for (int b = 0; b < B; ++b) {
        if (amax_b[b] < 1e-12f) {
            ctx.ok[b] = 0; ctx.global_amax[b] = 0.0f; ctx.inv_scale[b] = 0.0f;
            out_scale_b[b] = 0.0f;
        } else {
            ctx.ok[b] = 1; ctx.global_amax[b] = amax_b[b]; ctx.inv_scale[b] = 127.0f / amax_b[b];
            out_scale_b[b] = amax_b[b] * (1.0f / 127.0f);
        }
        if (out_ok_b) out_ok_b[b] = ctx.ok[b];
    }
    rwkv_pool_dispatch(rwkv7_q_w4_i8_pg64_b_worker, &ctx);
}

static inline int rwkv7_quantize_pg64_u8_b_mt(
    float * const *x_b, const float *amax_b, uint32_t *x_pack, rwkv_pg_meta_b8_t *m_pack,
    int K, uint8_t base_shift, int B, float *out_scale_b
) {
    rwkv7_q_b_ctx_t ctx;
    ctx.x_b = x_b; ctx.x_pack = x_pack; ctx.m_pack = m_pack; ctx.x_q_out = NULL;
    ctx.K = K; ctx.K_pad = K; ctx.B = B; ctx.base_shift = base_shift;
    int any_ok = 0;
    for (int b = 0; b < B; ++b) {
        if (amax_b[b] < 1e-12f) {
            ctx.ok[b] = 0; ctx.global_amax[b] = 0.0f; ctx.inv_scale[b] = 0.0f;
            out_scale_b[b] = 0.0f;
        } else {
            any_ok = 1;
            ctx.ok[b] = 1; ctx.global_amax[b] = amax_b[b]; ctx.inv_scale[b] = 255.0f / amax_b[b];
            out_scale_b[b] = amax_b[b] * (1.0f / 255.0f);
        }
    }
    if (!any_ok) return 0;
    rwkv_pool_dispatch(rwkv7_q_w4_u8_pg64_b_worker, &ctx);
    return 1;
}

static inline void rwkv7_quantize_act_i8_b_mt(
    float * const *x_b, const float *amax_b, uint32_t *x_pack,
    int K_real, int K_pad, int B, float *out_scale_b
) {
    rwkv7_q_b_ctx_t ctx;
    ctx.x_b = x_b; ctx.x_pack = x_pack; ctx.m_pack = NULL; ctx.x_q_out = NULL;
    ctx.K = K_real; ctx.K_pad = K_pad; ctx.B = B; ctx.base_shift = 0;
    for (int b = 0; b < B; ++b) {
        if (amax_b[b] < 1e-12f) {
            ctx.ok[b] = 0; ctx.global_amax[b] = 0.0f; ctx.inv_scale[b] = 0.0f;
            out_scale_b[b] = 0.0f;
        } else {
            ctx.ok[b] = 1; ctx.global_amax[b] = amax_b[b]; ctx.inv_scale[b] = 127.0f / amax_b[b];
            out_scale_b[b] = amax_b[b] * (1.0f / 127.0f);
        }
    }
    rwkv_pool_dispatch(rwkv7_q_w8_b_worker, &ctx);
}

/* ==================== 4T Parallel Full-Vocab Sampling Workers ==================== */
enum { RWKV7_SAMPLE_LOCAL_K = 64 };

typedef struct {
    const float * __restrict__ logits;
    int V;
    int want_top8;
    float max_val[4];
    int max_id[4];
    float top8_val[4][8];
    int top8_id[4][8];
    int top8_cnt[4];
} rwkv7_sample_p1_ctx_t;

typedef struct {
    const float * __restrict__ logits;
    int V;
    float max_v;
    float inv_t;
    float partial_z[4];
    float topk_val[4][RWKV7_SAMPLE_LOCAL_K];
    int topk_id[4][RWKV7_SAMPLE_LOCAL_K];
    int topk_cnt[4];
} rwkv7_sample_p2_ctx_t;

typedef struct {
    const float * __restrict__ logits;
    int V;
    float max_v;
    float inv_t;
    float thresh;
    float partial_mass[4];
} rwkv7_sample_thr_ctx_t;

static void rwkv7_sample_p1_worker(int tid, int num_threads, void *arg) {
    rwkv7_sample_p1_ctx_t *c = (rwkv7_sample_p1_ctx_t *)arg;
    const int s0 = (c->V * tid) / num_threads;
    const int s1 = (c->V * (tid + 1)) / num_threads;
    const float * __restrict__ lg = c->logits;
    if (s0 >= s1) {
        c->max_val[tid] = -1e30f;
        c->max_id[tid] = 0;
        c->top8_cnt[tid] = 0;
        return;
    }
    if (!c->want_top8) {
        float bv = lg[s0];
        int bi = s0;
        for (int i = s0 + 1; i < s1; ++i) {
            float v = lg[i];
            if (v > bv) { bv = v; bi = i; }
        }
        c->max_val[tid] = bv;
        c->max_id[tid] = bi;
        c->top8_cnt[tid] = 0;
        return;
    }
    float tv[8];
    int ti[8];
    int cnt = 0;
    float min_v = -1e30f;
    for (int i = s0; i < s1; ++i) {
        float v = lg[i];
        if (cnt < 8 || v > min_v) {
            int pos = (cnt < 8) ? cnt++ : 7;
            tv[pos] = v;
            ti[pos] = i;
            while (pos > 0 && tv[pos] > tv[pos - 1]) {
                float sv = tv[pos - 1]; tv[pos - 1] = tv[pos]; tv[pos] = sv;
                int si = ti[pos - 1]; ti[pos - 1] = ti[pos]; ti[pos] = si;
                pos--;
            }
            if (cnt == 8) min_v = tv[7];
        }
    }
    c->max_val[tid] = tv[0];
    c->max_id[tid] = ti[0];
    c->top8_cnt[tid] = cnt;
    for (int k = 0; k < cnt; ++k) {
        c->top8_val[tid][k] = tv[k];
        c->top8_id[tid][k] = ti[k];
    }
}

static void rwkv7_sample_p2_worker(int tid, int num_threads, void *arg) {
    rwkv7_sample_p2_ctx_t *c = (rwkv7_sample_p2_ctx_t *)arg;
    const int s0 = (c->V * tid) / num_threads;
    const int s1 = (c->V * (tid + 1)) / num_threads;
    const float * __restrict__ lg = c->logits;
    const float max_v = c->max_v;
    const float inv_t = c->inv_t;

    float z = 0.0f;
    float *tv = c->topk_val[tid];
    int *ti = c->topk_id[tid];
    int cnt = 0;
    float min_v = -1e30f;

    for (int i = s0; i < s1; ++i) {
        float v = lg[i];
        z += rwkv7_fast_expf((v - max_v) * inv_t);
        if (cnt < RWKV7_SAMPLE_LOCAL_K || v > min_v) {
            int pos = (cnt < RWKV7_SAMPLE_LOCAL_K) ? cnt++ : (RWKV7_SAMPLE_LOCAL_K - 1);
            tv[pos] = v;
            ti[pos] = i;
            while (pos > 0 && tv[pos] > tv[pos - 1]) {
                float sv = tv[pos - 1]; tv[pos - 1] = tv[pos]; tv[pos] = sv;
                int si = ti[pos - 1]; ti[pos - 1] = ti[pos]; ti[pos] = si;
                pos--;
            }
            if (cnt == RWKV7_SAMPLE_LOCAL_K) min_v = tv[RWKV7_SAMPLE_LOCAL_K - 1];
        }
    }
    c->partial_z[tid] = z;
    c->topk_cnt[tid] = cnt;
}

static void rwkv7_sample_thr_worker(int tid, int num_threads, void *arg) {
    rwkv7_sample_thr_ctx_t *c = (rwkv7_sample_thr_ctx_t *)arg;
    const int s0 = (c->V * tid) / num_threads;
    const int s1 = (c->V * (tid + 1)) / num_threads;
    const float * __restrict__ lg = c->logits;
    const float max_v = c->max_v;
    const float inv_t = c->inv_t;
    const float thr = c->thresh;
    float mass = 0.0f;
    for (int i = s0; i < s1; ++i) {
        float v = lg[i];
        if (v >= thr) mass += rwkv7_fast_expf((v - max_v) * inv_t);
    }
    c->partial_mass[tid] = mass;
}

#endif /* RWKV7_OPS_MT_H */
