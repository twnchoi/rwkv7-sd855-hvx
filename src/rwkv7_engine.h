#ifndef RWKV7_ENGINE_H
#define RWKV7_ENGINE_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include "rwkv7_format.h"
#include "rwkv_hvx_kernel.h"
#include "rwkv7_prof.h"
#include "rwkv7_ops_mt.h"
#include "rwkv7_wkv.h"

typedef struct {
    const uint8_t *meta;
    const uint8_t *chunks[4];
    uint8_t *x_q;
    int32_t *y_acc;
} rwkv7_exec_env_t;

static inline const float *rwkv7_meta_f32(const uint8_t *meta, uint32_t off) {
    return (const float *)(meta + off);
}

/* Fallback when input activation is identically zero (amax < 1e-12) */
static void rwkv7_apply_zero_epilogue(
    const rwkv_epilogue_t *ep, float *out_val, int *out_id
) {
    const int M = ep->M_real;
    float *y = ep->y;
    const float *b = ep->bias;
    if (ep->mode == RWKV_EPI_ASSIGN || ep->mode == RWKV_EPI_HEAD_ARGMAX || rwkv_epi_is_amax(ep->mode)) {
        memset(y, 0, (size_t)M * sizeof(float));
        if (ep->mode == RWKV_EPI_SIGMOID_NOBIAS_AMAX) {
            for (int m = 0; m < M; ++m) y[m] = 0.5f;
            if (out_val) *out_val = 0.5f;
        } else {
            if (out_val) *out_val = 0.0f;
        }
        if (out_id)  *out_id  = 0;
    } else if (ep->mode == RWKV_EPI_BIAS_ASSIGN) {
        if (b) memcpy(y, b, (size_t)M * sizeof(float));
        else memset(y, 0, (size_t)M * sizeof(float));
    } else if (ep->mode == RWKV_EPI_DECAY_W) {
        for (int m = 0; m < M; ++m) {
            float v = b ? b[m] : 0.0f;
            y[m] = rwkv7_fast_expf(-0.6065306597f * rwkv7_sigmoidf(v));
        }
    } else if (ep->mode == RWKV_EPI_SIGMOID) {
        for (int m = 0; m < M; ++m) {
            float v = b ? b[m] : 0.0f;
            y[m] = rwkv7_sigmoidf(v);
        }
    } else if (ep->mode == RWKV_EPI_V_RESID) {
        const float *vf = ep->aux;
        for (int m = 0; m < M; ++m) {
            float vg = b ? b[m] : 0.0f;
            y[m] = y[m] + (vf[m] - y[m]) * rwkv7_sigmoidf(vg);
        }
    }
    /* RWKV_EPI_ADD: adding 0 is a no-op */
}

static inline void rwkv7_reduce_epilogue(
    const rwkv_epilogue_t *ep, float *out_val, int *out_id
) {
    const int nt = g_rwkv_pool.active_threads;
    if (rwkv_epi_is_amax(ep->mode) && out_val) {
        float am = ep->partial_val[0];
        for (int t = 1; t < nt; ++t) if (ep->partial_val[t] > am) am = ep->partial_val[t];
        *out_val = am;
    } else if (ep->mode == RWKV_EPI_HEAD_ARGMAX && out_val && out_id) {
        float bv = ep->partial_val[0];
        int bi = ep->partial_id[0];
        for (int t = 1; t < nt; ++t) {
            if (ep->partial_val[t] > bv) { bv = ep->partial_val[t]; bi = ep->partial_id[t]; }
        }
        *out_val = bv;
        *out_id = bi;
    }
}

/* Phase 2-A + 2-B: Fused ffn_v GEMV using precomputed SqReLU amax (auto W4-U8 or W8-I8) */
static void rwkv7_gemv_ffnv_fused(
    const rwkv7_exec_env_t *env,
    const rwkv7_mat_desc_t *md,
    const float *ffn_k_sq, float amax, float *y,
    int M, int K
) {
    if (amax < 1e-12f) return;
    int64_t t0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;

    float x_scale = 0.0f;
    int32_t x_gsum[RWKV7_MAX_W4_GROUPS];
    uint8_t x_gshift[RWKV7_MAX_W4_GROUPS];
    int32_t x_ground[RWKV7_MAX_W4_GROUPS];
    const uint8_t *w_ptr = env->chunks[md->chunk_id] + md->w_off;
    const float *rscale = rwkv7_meta_f32(env->meta, md->scale_off);
    int64_t t1 = 0;

    rwkv_epilogue_t ep;
    ep.mode = RWKV_EPI_ADD;
    ep.M_real = M;
    ep.y = y;
    ep.rscale = rscale;
    ep.bias = NULL;
    ep.aux = NULL;

    if (md->reserved == RWKV7_MAT_W8) {
        if (!rwkv7_quantize_pg64_i8_known_amax_mt(ffn_k_sq, amax, env->x_q, K, &x_scale, NULL, x_gshift, x_ground)) {
            return;
        }
        t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
        ep.factor = x_scale;
        rwkv_gemv_i8_pg_ctx_t ctx = { w_ptr, env->x_q, x_gshift, x_ground, env->y_acc, M, K, &ep };
        rwkv_pool_dispatch(rwkv_gemv_i8_pg64_worker, &ctx);
    } else if (md->reserved == RWKV7_MAT_W4NF4) {
        const uint8_t bs = (K > 8192) ? 7u : 6u;
        if (!rwkv7_quantize_pg64_u8_cfg_known_amax_mt(ffn_k_sq, amax, env->x_q, K, &x_scale, x_gsum, x_gshift, x_ground, bs, 1u)) {
            return;
        }
        t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
        ep.factor = x_scale * ((float)(1u << bs) / 255.0f);
        rwkv_gemv_w4_pg_ctx_t ctx = { w_ptr, env->x_q, x_gsum, x_gshift, x_ground, env->y_acc, M, K, &ep };
        rwkv_pool_dispatch(rwkv_gemv_w4nf4_pg64_u8_worker, &ctx);
    } else {
        if (!rwkv7_quantize_pg64_u8_known_amax_mt(ffn_k_sq, amax, env->x_q, K, &x_scale, x_gsum, x_gshift, x_ground)) {
            return;
        }
        t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
        ep.factor = x_scale * (2.0f / 255.0f);
        rwkv_gemv_w4_pg_ctx_t ctx = { w_ptr, env->x_q, x_gsum, x_gshift, x_ground, env->y_acc, M, K, &ep };
        rwkv_pool_dispatch(rwkv_gemv_w4_pg64_u8_worker, &ctx);
    }

    if (g_rwkv7_prof_en) {
        int64_t t2 = HAP_perf_get_time_us();
        g_rwkv7_prof.w4_body_us += (t2 - t1);
        g_rwkv7_prof.qdq_us     += (t1 - t0);
    }
}

/* Body & Head GEMV with fused epilogue (auto-dispatches W4G64 or W8A8+PG64).
 * known_amax >= 0 skips q_amax_worker completely! */
static void rwkv7_gemv_body_mat(
    const rwkv7_exec_env_t *env,
    const rwkv7_mat_desc_t *md,
    const float *x, float known_amax, float *y,
    int M, int K, int epi_mode, int is_head,
    float *out_val, int *out_id
) {
    int64_t t0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    const uint8_t *w_ptr = env->chunks[md->chunk_id] + md->w_off;
    const float *rscale = rwkv7_meta_f32(env->meta, md->scale_off);

    rwkv_epilogue_t ep;
    ep.mode = epi_mode;
    ep.M_real = M;
    ep.y = y;
    ep.rscale = rscale;
    ep.bias = NULL;
    ep.aux = NULL;

    float x_scale = 0.0f;
    int32_t x_gsum[RWKV7_MAX_W4_GROUPS];
    uint8_t x_gshift[RWKV7_MAX_W4_GROUPS];
    int32_t x_ground[RWKV7_MAX_W4_GROUPS];
    int ok;

    if (md->reserved == RWKV7_MAT_W8) {
        ok = (known_amax >= 0.0f)
            ? rwkv7_quantize_pg64_i8_known_amax_mt(x, known_amax, env->x_q, K, &x_scale, NULL, x_gshift, x_ground)
            : rwkv7_quantize_pg64_i8_mt(x, env->x_q, K, &x_scale, NULL, x_gshift, x_ground);
        if (!ok) { rwkv7_apply_zero_epilogue(&ep, out_val, out_id); return; }
        int64_t t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
        ep.factor = x_scale;
        rwkv_gemv_i8_pg_ctx_t ctx = { w_ptr, env->x_q, x_gshift, x_ground, env->y_acc, M, K, &ep };
        rwkv_pool_dispatch(rwkv_gemv_i8_pg64_worker, &ctx);
        rwkv7_reduce_epilogue(&ep, out_val, out_id);
        if (g_rwkv7_prof_en) {
            int64_t t2 = HAP_perf_get_time_us();
            if (is_head) {
                g_rwkv7_prof.head_gemv_us += (t2 - t1);
                g_rwkv7_prof.head_post_us += (t1 - t0);
            } else {
                g_rwkv7_prof.w4_body_us += (t2 - t1);
                g_rwkv7_prof.qdq_us     += (t1 - t0);
            }
        }
    } else if (md->reserved == RWKV7_MAT_W4NF4) {
        const uint8_t bs = (K > 8192) ? 6u : 5u;
        ok = (known_amax >= 0.0f)
            ? rwkv7_quantize_pg64_i8_cfg_known_amax_mt(x, known_amax, env->x_q, K, &x_scale, x_gsum, x_gshift, x_ground, bs, 1u)
            : rwkv7_quantize_pg64_i8_cfg_mt(x, env->x_q, K, &x_scale, x_gsum, x_gshift, x_ground, bs, 1u);
        if (!ok) { rwkv7_apply_zero_epilogue(&ep, out_val, out_id); return; }
        int64_t t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
        ep.factor = x_scale * ((float)(1u << bs) / 255.0f);
        rwkv_gemv_w4_pg_ctx_t ctx = { w_ptr, env->x_q, x_gsum, x_gshift, x_ground, env->y_acc, M, K, &ep };
        rwkv_pool_dispatch(rwkv_gemv_w4nf4_pg64_i8_worker, &ctx);
        rwkv7_reduce_epilogue(&ep, out_val, out_id);
        if (g_rwkv7_prof_en) {
            int64_t t2 = HAP_perf_get_time_us();
            if (is_head) {
                g_rwkv7_prof.head_gemv_us += (t2 - t1);
                g_rwkv7_prof.head_post_us += (t1 - t0);
            } else {
                g_rwkv7_prof.w4_body_us += (t2 - t1);
                g_rwkv7_prof.qdq_us     += (t1 - t0);
            }
        }
    } else {
        ok = (known_amax >= 0.0f)
            ? rwkv7_quantize_pg64_i8_known_amax_mt(x, known_amax, env->x_q, K, &x_scale, x_gsum, x_gshift, x_ground)
            : rwkv7_quantize_pg64_i8_mt(x, env->x_q, K, &x_scale, x_gsum, x_gshift, x_ground);
        if (!ok) { rwkv7_apply_zero_epilogue(&ep, out_val, out_id); return; }
        int64_t t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
        ep.factor = x_scale * (1.0f / 255.0f);
        rwkv_gemv_w4_pg_ctx_t ctx = { w_ptr, env->x_q, x_gsum, x_gshift, x_ground, env->y_acc, M, K, &ep };
        rwkv_pool_dispatch(rwkv_gemv_w4_pg64_i8_worker, &ctx);
        rwkv7_reduce_epilogue(&ep, out_val, out_id);
        if (g_rwkv7_prof_en) {
            int64_t t2 = HAP_perf_get_time_us();
            if (is_head) {
                g_rwkv7_prof.head_gemv_us += (t2 - t1);
                g_rwkv7_prof.head_post_us += (t1 - t0);
            } else {
                g_rwkv7_prof.w4_body_us += (t2 - t1);
                g_rwkv7_prof.qdq_us     += (t1 - t0);
            }
        }
    }
}

/* W8A8 LoRA GEMV with fused epilogue (ASSIGN, BIAS_ASSIGN, DECAY_W, SIGMOID, V_RESID, *_AMAX) */
static void rwkv7_gemv_lora_mat(
    const rwkv7_exec_env_t *env,
    const rwkv7_mat_desc_t *md,
    const float *x, float known_amax, float *y,
    int M_real, int M_pad, int K_real, int K_pad,
    const float *bias, const float *aux, int epi_mode,
    float *out_val
) {
    int64_t t0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    const uint8_t *w_ptr = env->chunks[md->chunk_id] + md->w_off;
    const float *rscale = rwkv7_meta_f32(env->meta, md->scale_off);

    rwkv_epilogue_t ep;
    ep.mode = epi_mode;
    ep.M_real = M_real;
    ep.y = y;
    ep.rscale = rscale;
    ep.bias = bias;
    ep.aux = aux;

    float x_scale = 0.0f;
    int ok = (known_amax >= 0.0f)
        ? rwkv7_quantize_act_i8_known_amax_mt(x, known_amax, env->x_q, K_real, K_pad, &x_scale)
        : rwkv7_quantize_act_i8_mt(x, env->x_q, K_real, K_pad, &x_scale);
    if (!ok) {
        rwkv7_apply_zero_epilogue(&ep, out_val, NULL);
        return;
    }
    int64_t t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    ep.factor = x_scale;
    rwkv_gemv_i8_ctx_t ctx = { w_ptr, env->x_q, env->y_acc, M_pad, K_pad, &ep };
    rwkv_pool_dispatch(rwkv_gemv_i8_worker, &ctx);
    if (out_val) rwkv7_reduce_epilogue(&ep, out_val, NULL);

    if (g_rwkv7_prof_en) {
        int64_t t2 = HAP_perf_get_time_us();
        g_rwkv7_prof.w8_lora_us += (t2 - t1);
        g_rwkv7_prof.qdq_us     += (t1 - t0);
    }
}

static uint32_t rwkv7_xorshift32(uint32_t *st) {
    uint32_t x = *st;
    if (x == 0) x = 0x24635342u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static inline void rwkv7_rep_mark(uint32_t *rep_bits, int tid, int V) {
    if (tid >= 0 && tid < V) {
        rep_bits[(uint32_t)tid >> 5] |= (1u << ((uint32_t)tid & 31u));
    }
}

static inline void rwkv7_rep_apply(float *logits, const uint32_t *rep_bits, int V, float rep_penalty) {
    if (rep_penalty <= 1.0001f) return;
    const float inv_pen = 1.0f / rep_penalty;
    const int nwords = (V + 31) >> 5;
    for (int w = 0; w < nwords; ++w) {
        uint32_t m = rep_bits[w];
        while (m) {
            int bit = __builtin_ctz(m);
            int tid = (w << 5) + bit;
            if (tid < V) {
                float v = logits[tid];
                logits[tid] = (v > 0.0f) ? (v * inv_pen) : (v * rep_penalty);
            }
            m &= (m - 1u);
        }
    }
}

static int rwkv7_sample_token(
    const float *logits, int V,
    float temperature, float top_p,
    uint32_t *rng_state,
    float *diag_out,
    int pre_max_valid, float pre_max_v, int pre_best_id
) {
    const int nt = g_rwkv_pool.active_threads;

    float max_v = pre_max_v;
    int best_id = pre_best_id;

    /* Fast path: Head epilogue already found exact global argmax & max_v! */
    if (!pre_max_valid || diag_out != NULL) {
        rwkv7_sample_p1_ctx_t p1;
        p1.logits = logits;
        p1.V = V;
        p1.want_top8 = (diag_out != NULL) ? 1 : 0;
        rwkv_pool_dispatch(rwkv7_sample_p1_worker, &p1);

        max_v = p1.max_val[0];
        best_id = p1.max_id[0];
        for (int t = 1; t < nt; ++t) {
            if (p1.max_val[t] > max_v) {
                max_v = p1.max_val[t];
                best_id = p1.max_id[t];
            }
        }

        if (diag_out) {
            float g_tv[8];
            int g_ti[8];
            int g_cnt = 0;
            for (int t = 0; t < nt; ++t) {
                for (int k = 0; k < p1.top8_cnt[t]; ++k) {
                    float v = p1.top8_val[t][k];
                    int id = p1.top8_id[t][k];
                    if (g_cnt < 8 || v > g_tv[7]) {
                        int pos = (g_cnt < 8) ? g_cnt++ : 7;
                        g_tv[pos] = v;
                        g_ti[pos] = id;
                        while (pos > 0 && g_tv[pos] > g_tv[pos - 1]) {
                            float sv = g_tv[pos - 1]; g_tv[pos - 1] = g_tv[pos]; g_tv[pos] = sv;
                            int si = g_ti[pos - 1]; g_ti[pos - 1] = g_ti[pos]; g_ti[pos] = si;
                            pos--;
                        }
                    }
                }
            }
            for (int i = 0; i < 8; ++i) {
                diag_out[i]     = (i < g_cnt) ? (float)g_ti[i] : -1.0f;
                diag_out[8 + i] = (i < g_cnt) ? g_tv[i] : 0.0f;
            }
        }
    }

    if (temperature <= 1e-5f) return best_id;

    /* Pass 2 (4T): exact full-vocab partition function Z + per-thread Top-64 */
    const float inv_t = 1.0f / temperature;
    rwkv7_sample_p2_ctx_t p2;
    p2.logits = logits;
    p2.V = V;
    p2.max_v = max_v;
    p2.inv_t = inv_t;
    rwkv_pool_dispatch(rwkv7_sample_p2_worker, &p2);

    float Z = 0.0f;
    for (int t = 0; t < nt; ++t) Z += p2.partial_z[t];
    if (Z <= 1e-30f) return best_id;

    const float u01 = (float)(rwkv7_xorshift32(rng_state) >> 8) * (1.0f / 16777216.0f);

    if (top_p <= 0.0f || top_p >= 1.0f) {
        float target = u01 * Z;
        float acc = 0.0f;
        for (int t = 0; t < nt; ++t) {
            if (acc + p2.partial_z[t] >= target || t == nt - 1) {
                const int s0 = (V * t) / nt;
                const int s1 = (V * (t + 1)) / nt;
                for (int i = s0; i < s1; ++i) {
                    acc += rwkv7_fast_expf((logits[i] - max_v) * inv_t);
                    if (acc >= target) return i;
                }
                return s1 - 1;
            }
            acc += p2.partial_z[t];
        }
        return best_id;
    }

    int ptr[4] = {0, 0, 0, 0};
    int cand_id[256];
    float cand_p[256];
    int cand_cnt = 0;
    const float inv_Z = 1.0f / Z;
    float cum = 0.0f;
    float last_val = max_v;

    while (cand_cnt < 256) {
        int best_t = -1;
        float bv = -1e30f;
        for (int t = 0; t < nt; ++t) {
            if (ptr[t] < p2.topk_cnt[t] && p2.topk_val[t][ptr[t]] > bv) {
                bv = p2.topk_val[t][ptr[t]];
                best_t = t;
            }
        }
        if (best_t < 0) break;
        int id = p2.topk_id[best_t][ptr[best_t]];
        ptr[best_t]++;
        float p = rwkv7_fast_expf((bv - max_v) * inv_t) * inv_Z;
        cand_id[cand_cnt] = id;
        cand_p[cand_cnt] = p;
        cand_cnt++;
        cum += p;
        last_val = bv;
        if (cum >= top_p) {
            float r = u01 * cum;
            float acc = 0.0f;
            for (int i = 0; i < cand_cnt; ++i) {
                acc += cand_p[i];
                if (r <= acc) return cand_id[i];
            }
            return cand_id[cand_cnt - 1];
        }
    }

    float lo = max_v - 20.0f * temperature;
    float hi = last_val;
    float target_mass = top_p * Z;
    rwkv7_sample_thr_ctx_t tctx;
    tctx.logits = logits;
    tctx.V = V;
    tctx.max_v = max_v;
    tctx.inv_t = inv_t;
    float final_mass = Z;

    for (int it = 0; it < 10; ++it) {
        float mid = 0.5f * (lo + hi);
        tctx.thresh = mid;
        rwkv_pool_dispatch(rwkv7_sample_thr_worker, &tctx);
        float m = 0.0f;
        for (int t = 0; t < nt; ++t) m += tctx.partial_mass[t];
        if (m >= target_mass) {
            lo = mid;
            final_mass = m;
        } else {
            hi = mid;
        }
    }
    tctx.thresh = lo;
    rwkv_pool_dispatch(rwkv7_sample_thr_worker, &tctx);
    final_mass = 0.0f;
    for (int t = 0; t < nt; ++t) final_mass += tctx.partial_mass[t];

    float target = u01 * final_mass;
    float acc = 0.0f;
    for (int t = 0; t < nt; ++t) {
        if (acc + tctx.partial_mass[t] >= target || t == nt - 1) {
            const int s0 = (V * t) / nt;
            const int s1 = (V * (t + 1)) / nt;
            int last_ok = best_id;
            for (int i = s0; i < s1; ++i) {
                if (logits[i] >= lo) {
                    last_ok = i;
                    acc += rwkv7_fast_expf((logits[i] - max_v) * inv_t);
                    if (acc >= target) return i;
                }
            }
            return last_ok;
        }
        acc += tctx.partial_mass[t];
    }
    return best_id;
}

static void rwkv7_forward_one_token(
    const rwkv7_header_t *hdr,
    const rwkv7_layer_desc_t *layers,
    const rwkv7_exec_env_t *env,
    float *state_att_x,
    float *state_ffn_x,
    int32_t *state_wkv,
    rwkv7_wkv_meta_t *state_wkv_meta,
    float **work,
    float *ffn_k_buf,
    float *logits,
    int token_id,
    int compute_logits,
    float *out_head_max_v,
    int *out_head_best_id
) {
    const int D = (int)hdr->d_model;
    const int H = (int)hdr->n_heads;
    const int N = (int)hdr->head_dim;
    const int F = (int)hdr->ffn_dim;
    const int V = (int)hdr->vocab_size;
    const int L = (int)hdr->n_layers;
    const uint8_t *meta = env->meta;

    float *x       = work[0];
    float *x_norm  = work[1];
    float *xr      = work[2];
    float *xw      = work[3];
    float *xk      = work[4];
    float *xv      = work[5];
    float *xa      = work[6];
    float *xg      = work[7];
    float *r       = work[8];
    float *k_raw   = work[9];
    float *v       = work[10];
    float *v_first = work[11];
    float *w       = work[12];
    float *a       = work[13];
    float *g       = work[14];
    float *y_att   = work[15];
    float *ltmp    = work[16];
    float *x_tmp   = work[17];

    if (token_id < 0 || token_id >= V) token_id = 0;

    int64_t t_emb0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    const int8_t *emb_row = (const int8_t *)(env->chunks[hdr->emb_chunk_id] + hdr->emb_off) + (size_t)token_id * (size_t)D;
    float emb_sc = rwkv7_meta_f32(meta, hdr->emb_scale_off)[token_id];
    for (int i = 0; i < D; ++i) x_tmp[i] = (float)emb_row[i] * emb_sc;
    rwkv7_layernorm_mt(x_tmp, rwkv7_meta_f32(meta, hdr->ln0_w_off), rwkv7_meta_f32(meta, hdr->ln0_b_off), x, D);
    if (g_rwkv7_prof_en) g_rwkv7_prof.emb_us += HAP_perf_get_time_us() - t_emb0;

    const size_t wkv_layer_stride = (size_t)H * (size_t)N * (size_t)N;
    const int rw = (int)hdr->rank_w, rwp = (int)hdr->rank_w_pad;
    const int ra = (int)hdr->rank_a, rap = (int)hdr->rank_a_pad;
    const int rv = (int)hdr->rank_v, rvp = (int)hdr->rank_v_pad;
    const int rg = (int)hdr->rank_g, rgp = (int)hdr->rank_g_pad;

    for (int l = 0; l < L; ++l) {
        const rwkv7_layer_desc_t *ld = &layers[l];

        /* 1. Fused LN1 + TokenShift + 6x amax (r,w,k,v,a,g) */
        float am6[6];
        rwkv7_ln1_shift_amax_mt(
            x, rwkv7_meta_f32(meta, ld->ln1_w), rwkv7_meta_f32(meta, ld->ln1_b),
            state_att_x + (size_t)l * (size_t)D,
            rwkv7_meta_f32(meta, ld->x_r), rwkv7_meta_f32(meta, ld->x_w),
            rwkv7_meta_f32(meta, ld->x_k), rwkv7_meta_f32(meta, ld->x_v),
            rwkv7_meta_f32(meta, ld->x_a), rwkv7_meta_f32(meta, ld->x_g),
            xr, xw, xk, xv, xa, xg, D, am6
        );

        /* 2. att_r, att_k with fused dequant epilogue */
        rwkv7_gemv_body_mat(env, &ld->att_r, xr, am6[0], r,     D, D, RWKV_EPI_ASSIGN, 0, NULL, NULL);
        rwkv7_gemv_body_mat(env, &ld->att_k, xk, am6[2], k_raw, D, D, RWKV_EPI_ASSIGN, 0, NULL, NULL);

        /* 3. att_v + v1/v2 sharing single PG64 quantization of xv (zero xv re-quantization!) */
        {
            int64_t tq0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
            float xv_sc = 0.0f;
            int32_t xv_gsum[RWKV7_MAX_W4_GROUPS];
            uint8_t xv_gshift[RWKV7_MAX_W4_GROUPS];
            int32_t xv_ground[RWKV7_MAX_W4_GROUPS];
            const int is_v_nf4 = (ld->att_v.reserved == RWKV7_MAT_W4NF4);
            const uint8_t v_bs = is_v_nf4 ? ((D > 8192) ? 6u : 5u) : 0u;
            const uint8_t v_mul = is_v_nf4 ? 1u : 8u;
            int ok_v = rwkv7_quantize_pg64_i8_cfg_known_amax_mt(
                xv, am6[3], env->x_q, D, &xv_sc,
                (ld->att_v.reserved == RWKV7_MAT_W8) ? NULL : xv_gsum,
                xv_gshift, xv_ground, v_bs, v_mul
            );
            int64_t tq1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
            if (g_rwkv7_prof_en) g_rwkv7_prof.qdq_us += (tq1 - tq0);

            if (!ok_v) {
                memset(v, 0, (size_t)D * sizeof(float));
                if (l == 0) {
                    memset(v_first, 0, (size_t)D * sizeof(float));
                } else {
                    const float *v0b = rwkv7_meta_f32(meta, ld->v0);
                    for (int i = 0; i < D; ++i) v[i] = v_first[i] * rwkv7_sigmoidf(v0b[i]);
                }
            } else {
                rwkv_epilogue_t ep_v;
                ep_v.mode = RWKV_EPI_ASSIGN;
                ep_v.M_real = D;
                ep_v.y = v;
                ep_v.rscale = rwkv7_meta_f32(meta, ld->att_v.scale_off);
                ep_v.bias = NULL;
                ep_v.aux = NULL;
                const uint8_t *wv_ptr = env->chunks[ld->att_v.chunk_id] + ld->att_v.w_off;
                if (ld->att_v.reserved == RWKV7_MAT_W8) {
                    ep_v.factor = xv_sc;
                    rwkv_gemv_i8_pg_ctx_t vctx = { wv_ptr, env->x_q, xv_gshift, xv_ground, env->y_acc, D, D, &ep_v };
                    rwkv_pool_dispatch(rwkv_gemv_i8_pg64_worker, &vctx);
                } else if (is_v_nf4) {
                    ep_v.factor = xv_sc * ((float)(1u << v_bs) / 255.0f);
                    rwkv_gemv_w4_pg_ctx_t vctx = { wv_ptr, env->x_q, xv_gsum, xv_gshift, xv_ground, env->y_acc, D, D, &ep_v };
                    rwkv_pool_dispatch(rwkv_gemv_w4nf4_pg64_i8_worker, &vctx);
                } else {
                    ep_v.factor = xv_sc * (1.0f / 255.0f);
                    rwkv_gemv_w4_pg_ctx_t vctx = { wv_ptr, env->x_q, xv_gsum, xv_gshift, xv_ground, env->y_acc, D, D, &ep_v };
                    rwkv_pool_dispatch(rwkv_gemv_w4_pg64_i8_worker, &vctx);
                }
                int64_t tv1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
                if (g_rwkv7_prof_en) g_rwkv7_prof.w4_body_us += (tv1 - tq1);

                if (l == 0) {
                    memcpy(v_first, v, (size_t)D * sizeof(float));
                } else {
                    /* v1 directly reuses env->x_q; strip v_bs base_shift when att_v is W4NF4 */
                    if (v_bs > 0u) {
                        const int ng = D >> 6;
                        for (int g = 0; g < ng; ++g) {
                            uint8_t e = (xv_gshift[g] > v_bs) ? (uint8_t)(xv_gshift[g] - v_bs) : 0u;
                            xv_gshift[g] = e;
                            xv_ground[g] = (e > 0u) ? (1 << (e - 1u)) : 0;
                        }
                    }
                    rwkv_epilogue_t ep_v1;
                    ep_v1.mode = RWKV_EPI_ASSIGN_AMAX;
                    ep_v1.M_real = rv;
                    ep_v1.y = ltmp;
                    ep_v1.rscale = rwkv7_meta_f32(meta, ld->v1.scale_off);
                    ep_v1.bias = NULL;
                    ep_v1.aux = NULL;
                    ep_v1.factor = xv_sc;
                    const uint8_t *wv1 = env->chunks[ld->v1.chunk_id] + ld->v1.w_off;
                    rwkv_gemv_i8_pg_ctx_t v1ctx = { wv1, env->x_q, xv_gshift, xv_ground, env->y_acc, rvp, D, &ep_v1 };
                    rwkv_pool_dispatch(rwkv_gemv_i8_pg64_worker, &v1ctx);
                    float v1_amax = 0.0f;
                    rwkv7_reduce_epilogue(&ep_v1, &v1_amax, NULL);
                    if (g_rwkv7_prof_en) g_rwkv7_prof.w8_lora_us += HAP_perf_get_time_us() - tv1;

                    /* v2 with fused V_RESID epilogue directly updates v in-place! */
                    rwkv7_gemv_lora_mat(env, &ld->v2, ltmp, v1_amax, v, D, D, rv, rvp,
                                        rwkv7_meta_f32(meta, ld->v0), v_first, RWKV_EPI_V_RESID, NULL);
                }
            }
        }

        /* 4. w1/w2 (fused TANH+AMAX & DECAY_W), a1/a2 (fused AMAX & SIGMOID), g1/g2 (fused SIGMOID+AMAX) */
        float lora_amax = 0.0f;
        rwkv7_gemv_lora_mat(env, &ld->w1, xw, am6[1], ltmp, rw, rwp, D, D, NULL, NULL, RWKV_EPI_TANH_AMAX, &lora_amax);
        rwkv7_gemv_lora_mat(env, &ld->w2, ltmp, lora_amax, w, D, D, rw, rwp,
                            rwkv7_meta_f32(meta, ld->w0), NULL, RWKV_EPI_DECAY_W, NULL);

        rwkv7_gemv_lora_mat(env, &ld->a1, xa, am6[4], ltmp, ra, rap, D, D, NULL, NULL, RWKV_EPI_ASSIGN_AMAX, &lora_amax);
        rwkv7_gemv_lora_mat(env, &ld->a2, ltmp, lora_amax, a, D, D, ra, rap,
                            rwkv7_meta_f32(meta, ld->a0), NULL, RWKV_EPI_SIGMOID, NULL);

        rwkv7_gemv_lora_mat(env, &ld->g1, xg, am6[5], ltmp, rg, rgp, D, D, NULL, NULL, RWKV_EPI_SIGMOID_NOBIAS_AMAX, &lora_amax);
        rwkv7_gemv_lora_mat(env, &ld->g2, ltmp, lora_amax, g, D, D, rg, rgp, NULL, NULL, RWKV_EPI_ASSIGN, NULL);

        /* 5. WKV-7 HVX 128B (also tracks y_att amax!) */
        rwkv7_wkv_ctx_t wctx = {
            r, w, k_raw, v, a, g,
            rwkv7_meta_f32(meta, ld->k_k),
            rwkv7_meta_f32(meta, ld->k_a),
            rwkv7_meta_f32(meta, ld->r_k),
            rwkv7_meta_f32(meta, ld->ln_x_w),
            rwkv7_meta_f32(meta, ld->ln_x_b),
            state_wkv + (size_t)l * wkv_layer_stride,
            state_wkv_meta + (size_t)l * (size_t)H,
            y_att,
            H, N,
            {0.0f, 0.0f, 0.0f, 0.0f}
        };
        int64_t tw0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
        rwkv_pool_dispatch(rwkv7_wkv_worker, &wctx);
        if (g_rwkv7_prof_en) g_rwkv7_prof.wkv_us += HAP_perf_get_time_us() - tw0;

        float y_att_amax = wctx.partial_amax[0];
        const int nt = g_rwkv_pool.active_threads;
        for (int t = 1; t < nt; ++t) if (wctx.partial_amax[t] > y_att_amax) y_att_amax = wctx.partial_amax[t];

        /* 6. att_o with fused ADD epilogue */
        rwkv7_gemv_body_mat(env, &ld->att_o, y_att, y_att_amax, x, D, D, RWKV_EPI_ADD, 0, NULL, NULL);

        /* 7. Fused LN2 + SHIFT_FFN + amax -> ffn_k (fused SQRELU_AMAX) -> ffn_v (fused ADD) */
        float xk_amax = rwkv7_ln2_shift_amax_mt(
            x, rwkv7_meta_f32(meta, ld->ln2_w), rwkv7_meta_f32(meta, ld->ln2_b),
            state_ffn_x + (size_t)l * (size_t)D, rwkv7_meta_f32(meta, ld->ffn_x_k), xk, D
        );

        float sq_amax = 0.0f;
        rwkv7_gemv_body_mat(env, &ld->ffn_k, xk, xk_amax, ffn_k_buf, F, D, RWKV_EPI_SQRELU_AMAX, 0, &sq_amax, NULL);
        rwkv7_gemv_ffnv_fused(env, &ld->ffn_v, ffn_k_buf, sq_amax, x, D, F);
    }

    if (compute_logits) {
        float h_amax = rwkv7_layernorm_amax_mt(
            x, rwkv7_meta_f32(meta, hdr->ln_out_w_off), rwkv7_meta_f32(meta, hdr->ln_out_b_off), x_norm, D
        );
        uint32_t hd = rwkv7_get_head_dtype(hdr);
        uint32_t hmat = (hd == RWKV7_HEAD_W8) ? RWKV7_MAT_W8
                      : ((hd == RWKV7_HEAD_W4NF4) ? RWKV7_MAT_W4NF4 : RWKV7_MAT_W4G64);
        rwkv7_mat_desc_t hdesc = {
            hdr->head_chunk_id, hdr->head_off, hdr->head_scale_off, hmat
        };
        rwkv7_gemv_body_mat(
            env, &hdesc, x_norm, h_amax, logits, V, D,
            RWKV_EPI_HEAD_ARGMAX, 1, out_head_max_v, out_head_best_id
        );
    }
}

/* ==================== Phase 3: W4NF4 Body + W8-LoRA Chunked Prefill (B=4 / B=8) ==================== */

typedef struct {
    int32_t *y_acc[RWKV7_PREFILL_B_MAX];
    uint8_t *x_q[RWKV7_PREFILL_B_MAX];
    float   *ffn_k[RWKV7_PREFILL_B_MAX];
    float   *work[16][RWKV7_PREFILL_B_MAX];
    int32_t *x_gsum[RWKV7_PREFILL_B_MAX];
    int32_t *x_ground[RWKV7_PREFILL_B_MAX];
    uint8_t *x_gshift[RWKV7_PREFILL_B_MAX];
    uint32_t *x_pack;
    rwkv_pg_meta_b8_t *m_pack;
} rwkv7_chunk_scratch_t;

static int rwkv7_all_body_w4nf4(const rwkv7_layer_desc_t *layers, int L) {
    for (int l = 0; l < L; ++l) {
        const rwkv7_layer_desc_t *ld = &layers[l];
        if (ld->att_r.reserved != RWKV7_MAT_W4NF4 ||
            ld->att_k.reserved != RWKV7_MAT_W4NF4 ||
            ld->att_v.reserved != RWKV7_MAT_W4NF4 ||
            ld->att_o.reserved != RWKV7_MAT_W4NF4 ||
            ld->ffn_k.reserved != RWKV7_MAT_W4NF4 ||
            ld->ffn_v.reserved != RWKV7_MAT_W4NF4) {
            return 0;
        }
    }
    return 1;
}

static void rwkv7_gemm_w4nf4_body_b(
    const rwkv7_exec_env_t *env,
    const rwkv7_chunk_scratch_t *cs,
    const rwkv7_mat_desc_t *md,
    float * const *x_b, const float *known_amax, float * const *y_b,
    int M, int K, int epi_mode, float *out_val, int B
) {
    const uint8_t *w_ptr = env->chunks[md->chunk_id] + md->w_off;
    const float *rscale = rwkv7_meta_f32(env->meta, md->scale_off);
    const uint8_t bs = (K > 8192) ? 6u : 5u;
    const float scale_mul = (float)(1u << bs) / 255.0f;
    int64_t t0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;

    float x_scale_b[RWKV7_PREFILL_B_MAX];
    rwkv7_quantize_pg64_i8_b_mt(
        x_b, known_amax, cs->x_pack, cs->m_pack, NULL, K, bs, B, x_scale_b, NULL
    );

    rwkv_epilogue_t ep[RWKV7_PREFILL_B_MAX];
    rwkv_gemm_w4_pg_b_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.w4_buf = w_ptr;
    ctx.x_pack = cs->x_pack;
    ctx.m_pack = cs->m_pack;
    ctx.M = M;
    ctx.K = K;

    for (int b = 0; b < B; ++b) {
        ep[b].mode = epi_mode;
        ep[b].M_real = M;
        ep[b].y = y_b[b];
        ep[b].rscale = rscale;
        ep[b].bias = NULL;
        ep[b].aux = NULL;
        ep[b].factor = x_scale_b[b] * scale_mul;
        ctx.y_acc[b] = cs->y_acc[b];
        ctx.epi[b] = &ep[b];
    }

    int64_t t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    rwkv_pool_dispatch(
        (B == 8) ? rwkv_gemm_w4nf4_pg64_i8_b8_worker : rwkv_gemm_w4nf4_pg64_i8_b4_worker,
        &ctx
    );

    if (out_val) {
        for (int b = 0; b < B; ++b) {
            rwkv7_reduce_epilogue(&ep[b], &out_val[b], NULL);
        }
    }
    if (g_rwkv7_prof_en) {
        int64_t t2 = HAP_perf_get_time_us();
        g_rwkv7_prof.w4_body_us += (t2 - t1);
        g_rwkv7_prof.qdq_us     += (t1 - t0);
    }
}

static void rwkv7_gemm_w4nf4_ffnv_b(
    const rwkv7_exec_env_t *env,
    const rwkv7_chunk_scratch_t *cs,
    const rwkv7_mat_desc_t *md,
    float * const *ffn_k_b, const float *amax_b, float * const *y_b,
    int M, int K, int B
) {
    const uint8_t *w_ptr = env->chunks[md->chunk_id] + md->w_off;
    const float *rscale = rwkv7_meta_f32(env->meta, md->scale_off);
    const uint8_t bs = (K > 8192) ? 7u : 6u;
    const float scale_mul = (float)(1u << bs) / 255.0f;
    int64_t t0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;

    float x_scale_b[RWKV7_PREFILL_B_MAX];
    int any_nz = rwkv7_quantize_pg64_u8_b_mt(
        ffn_k_b, amax_b, cs->x_pack, cs->m_pack, K, bs, B, x_scale_b
    );
    if (!any_nz) {
        if (g_rwkv7_prof_en) g_rwkv7_prof.qdq_us += HAP_perf_get_time_us() - t0;
        return;
    }

    rwkv_epilogue_t ep[RWKV7_PREFILL_B_MAX];
    rwkv_gemm_w4_pg_b_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.w4_buf = w_ptr;
    ctx.x_pack = cs->x_pack;
    ctx.m_pack = cs->m_pack;
    ctx.M = M;
    ctx.K = K;

    for (int b = 0; b < B; ++b) {
        ep[b].mode = RWKV_EPI_ADD;
        ep[b].M_real = M;
        ep[b].y = y_b[b];
        ep[b].rscale = rscale;
        ep[b].bias = NULL;
        ep[b].aux = NULL;
        ep[b].factor = x_scale_b[b] * scale_mul;
        ctx.y_acc[b] = cs->y_acc[b];
        ctx.epi[b] = &ep[b];
    }

    int64_t t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    rwkv_pool_dispatch(
        (B == 8) ? rwkv_gemm_w4nf4_pg64_u8_b8_worker : rwkv_gemm_w4nf4_pg64_u8_b4_worker,
        &ctx
    );
    if (g_rwkv7_prof_en) {
        int64_t t2 = HAP_perf_get_time_us();
        g_rwkv7_prof.w4_body_us += (t2 - t1);
        g_rwkv7_prof.qdq_us     += (t1 - t0);
    }
}

static void rwkv7_gemm_lora_b(
    const rwkv7_exec_env_t *env,
    const rwkv7_chunk_scratch_t *cs,
    const rwkv7_mat_desc_t *md,
    float * const *x_b, const float *known_amax, float * const *y_b,
    int M_real, int M_pad, int K_real, int K_pad,
    const float *bias, float * const *aux_b, int epi_mode,
    float *out_val, int B
) {
    int64_t t0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    const uint8_t *w_ptr = env->chunks[md->chunk_id] + md->w_off;
    const float *rscale = rwkv7_meta_f32(env->meta, md->scale_off);

    float x_scale_b[RWKV7_PREFILL_B_MAX];
    rwkv7_quantize_act_i8_b_mt(x_b, known_amax, cs->x_pack, K_real, K_pad, B, x_scale_b);

    rwkv_epilogue_t ep[RWKV7_PREFILL_B_MAX];
    rwkv_gemm_i8_b_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.w_packed = w_ptr;
    ctx.x_pack = cs->x_pack;
    ctx.M = M_pad;
    ctx.K = K_pad;

    for (int b = 0; b < B; ++b) {
        ep[b].mode = epi_mode;
        ep[b].M_real = M_real;
        ep[b].y = y_b[b];
        ep[b].rscale = rscale;
        ep[b].bias = bias;
        ep[b].aux = aux_b ? aux_b[b] : NULL;
        ep[b].factor = x_scale_b[b];
        ctx.y_acc[b] = cs->y_acc[b];
        ctx.epi[b] = &ep[b];
    }

    int64_t t1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    rwkv_pool_dispatch(
        (B == 8) ? rwkv_gemm_i8_b8_worker : rwkv_gemm_i8_b4_worker,
        &ctx
    );

    if (out_val) {
        for (int b = 0; b < B; ++b) {
            rwkv7_reduce_epilogue(&ep[b], &out_val[b], NULL);
        }
    }
    if (g_rwkv7_prof_en) {
        int64_t t2 = HAP_perf_get_time_us();
        g_rwkv7_prof.w8_lora_us += (t2 - t1);
        g_rwkv7_prof.qdq_us     += (t1 - t0);
    }
}

static void rwkv7_forward_chunk_w4nf4(
    const rwkv7_header_t *hdr,
    const rwkv7_layer_desc_t *layers,
    const rwkv7_exec_env_t *env,
    const rwkv7_chunk_scratch_t *cs,
    float *state_att_x,
    float *state_ffn_x,
    int32_t *state_wkv,
    rwkv7_wkv_meta_t *state_wkv_meta,
    float **work1,
    float *logits,
    const int32_t *tokens,
    int B,
    int compute_logits,
    float *out_head_max_v,
    int *out_head_best_id
) {
    const int D = (int)hdr->d_model;
    const int H = (int)hdr->n_heads;
    const int N = (int)hdr->head_dim;
    const int F = (int)hdr->ffn_dim;
    const int V = (int)hdr->vocab_size;
    const int L = (int)hdr->n_layers;
    const uint8_t *meta = env->meta;

    float * const *x_b       = cs->work[0];
    float * const *xr_b      = cs->work[1];
    float * const *xw_b      = cs->work[2];
    float * const *xk_b      = cs->work[3];
    float * const *xv_b      = cs->work[4];
    float * const *xa_b      = cs->work[5];
    float * const *xg_b      = cs->work[6];
    float * const *r_b       = cs->work[7];
    float * const *k_raw_b   = cs->work[8];
    float * const *v_b       = cs->work[9];
    float * const *v_first_b = cs->work[10];
    float * const *w_b       = cs->work[11];
    float * const *a_b       = cs->work[12];
    float * const *g_b       = cs->work[13];
    float * const *y_att_b   = cs->work[14];
    float * const *ltmp_b    = cs->work[15];
    float * const *ffn_k_b   = cs->ffn_k;

    float *x_tmp = work1[17];
    const float *ln0_w = rwkv7_meta_f32(meta, hdr->ln0_w_off);
    const float *ln0_b = rwkv7_meta_f32(meta, hdr->ln0_b_off);
    const float *emb_scales = rwkv7_meta_f32(meta, hdr->emb_scale_off);
    const int8_t *emb_base = (const int8_t *)(env->chunks[hdr->emb_chunk_id] + hdr->emb_off);

    int64_t t_emb0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
    for (int b = 0; b < B; ++b) {
        int tid = tokens[b];
        if (tid < 0 || tid >= V) tid = 0;
        const int8_t *emb_row = emb_base + (size_t)tid * (size_t)D;
        float emb_sc = emb_scales[tid];
        for (int i = 0; i < D; ++i) x_tmp[i] = (float)emb_row[i] * emb_sc;
        rwkv7_layernorm_mt(x_tmp, ln0_w, ln0_b, x_b[b], D);
    }
    if (g_rwkv7_prof_en) g_rwkv7_prof.emb_us += HAP_perf_get_time_us() - t_emb0;

    const size_t wkv_layer_stride = (size_t)H * (size_t)N * (size_t)N;
    const int rw = (int)hdr->rank_w, rwp = (int)hdr->rank_w_pad;
    const int ra = (int)hdr->rank_a, rap = (int)hdr->rank_a_pad;
    const int rv = (int)hdr->rank_v, rvp = (int)hdr->rank_v_pad;
    const int rg = (int)hdr->rank_g, rgp = (int)hdr->rank_g_pad;
    const uint8_t d_bs = (D > 8192) ? 6u : 5u;
    const int d_ng = D >> 6;
    const float d_scale_mul = (float)(1u << d_bs) / 255.0f;

    for (int l = 0; l < L; ++l) {
        const rwkv7_layer_desc_t *ld = &layers[l];

        /* 1. Batched LN1 + Chained TokenShift + 6x amax (2 dispatches vs 24) */
        float am_r[RWKV7_PREFILL_B_MAX], am_w[RWKV7_PREFILL_B_MAX], am_k[RWKV7_PREFILL_B_MAX];
        float am_v[RWKV7_PREFILL_B_MAX], am_a[RWKV7_PREFILL_B_MAX], am_g[RWKV7_PREFILL_B_MAX];
        rwkv7_ln1_shift_amax_b_mt(
            x_b, rwkv7_meta_f32(meta, ld->ln1_w), rwkv7_meta_f32(meta, ld->ln1_b),
            state_att_x + (size_t)l * (size_t)D,
            rwkv7_meta_f32(meta, ld->x_r), rwkv7_meta_f32(meta, ld->x_w),
            rwkv7_meta_f32(meta, ld->x_k), rwkv7_meta_f32(meta, ld->x_v),
            rwkv7_meta_f32(meta, ld->x_a), rwkv7_meta_f32(meta, ld->x_g),
            xr_b, xw_b, xk_b, xv_b, xa_b, xg_b, D, B,
            am_r, am_w, am_k, am_v, am_a, am_g
        );

        /* 2. att_r, att_k (W4NF4 B-chunk GEMM) */
        rwkv7_gemm_w4nf4_body_b(env, cs, &ld->att_r, xr_b, am_r, r_b,     D, D, RWKV_EPI_ASSIGN, NULL, B);
        rwkv7_gemm_w4nf4_body_b(env, cs, &ld->att_k, xk_b, am_k, k_raw_b, D, D, RWKV_EPI_ASSIGN, NULL, B);

        /* 3. att_v (W4NF4 B-chunk) + v1 (reuse x_q with v_bs stripped via i8_pg64) + v2 (W8-LoRA B-chunk) */
        {
            int64_t tq0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
            int ok_v[RWKV7_PREFILL_B_MAX];
            float xv_sc[RWKV7_PREFILL_B_MAX];
            rwkv7_quantize_pg64_i8_b_mt(
                xv_b, am_v, cs->x_pack, cs->m_pack, NULL, D, d_bs, B, xv_sc, ok_v
            );

            rwkv_epilogue_t ep_v[RWKV7_PREFILL_B_MAX];
            rwkv_gemm_w4_pg_b_ctx_t vctx;
            memset(&vctx, 0, sizeof(vctx));
            vctx.w4_buf = env->chunks[ld->att_v.chunk_id] + ld->att_v.w_off;
            vctx.x_pack = cs->x_pack;
            vctx.m_pack = cs->m_pack;
            vctx.M = D;
            vctx.K = D;
            const float *v_rscale = rwkv7_meta_f32(meta, ld->att_v.scale_off);

            for (int b = 0; b < B; ++b) {
                ep_v[b].mode = RWKV_EPI_ASSIGN;
                ep_v[b].M_real = D;
                ep_v[b].y = v_b[b];
                ep_v[b].rscale = v_rscale;
                ep_v[b].bias = NULL;
                ep_v[b].aux = NULL;
                ep_v[b].factor = xv_sc[b] * d_scale_mul;
                vctx.y_acc[b] = cs->y_acc[b];
                vctx.epi[b] = &ep_v[b];
            }
            int64_t tq1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
            if (g_rwkv7_prof_en) g_rwkv7_prof.qdq_us += (tq1 - tq0);
            rwkv_pool_dispatch(
                (B == 8) ? rwkv_gemm_w4nf4_pg64_i8_b8_worker : rwkv_gemm_w4nf4_pg64_i8_b4_worker,
                &vctx
            );
            int64_t tv1 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
            if (g_rwkv7_prof_en) g_rwkv7_prof.w4_body_us += (tv1 - tq1);

            if (l == 0) {
                for (int b = 0; b < B; ++b) {
                    memcpy(v_first_b[b], v_b[b], (size_t)D * sizeof(float));
                }
            } else {
                const uint8_t *wv1 = env->chunks[ld->v1.chunk_id] + ld->v1.w_off;
                const float *v1_rscale = rwkv7_meta_f32(meta, ld->v1.scale_off);
                float v1_amax[RWKV7_PREFILL_B_MAX];
                for (int g = 0; g < d_ng; ++g) {
                    rwkv_pg_meta_b8_t *mp = cs->m_pack + g;
                    for (int b = 0; b < B; ++b) {
                        uint8_t sg = mp->gshift[b];
                        uint8_t e = (ok_v[b] && sg > d_bs) ? (uint8_t)(sg - d_bs) : 0u;
                        mp->gshift[b] = e;
                        mp->ground[b] = (e > 0u) ? (1 << (e - 1u)) : 0;
                    }
                }
                rwkv_epilogue_t ep_v1[RWKV7_PREFILL_B_MAX];
                rwkv_gemm_i8_pg_b_ctx_t v1ctx;
                memset(&v1ctx, 0, sizeof(v1ctx));
                v1ctx.w_packed = wv1;
                v1ctx.x_pack = cs->x_pack;
                v1ctx.m_pack = cs->m_pack;
                v1ctx.M = rvp;
                v1ctx.K = D;
                v1ctx.B = B;
                for (int b = 0; b < B; ++b) {
                    ep_v1[b].mode = RWKV_EPI_ASSIGN_AMAX;
                    ep_v1[b].M_real = rv;
                    ep_v1[b].y = ltmp_b[b];
                    ep_v1[b].rscale = v1_rscale;
                    ep_v1[b].bias = NULL;
                    ep_v1[b].aux = NULL;
                    ep_v1[b].factor = ok_v[b] ? xv_sc[b] : 0.0f;
                    v1ctx.y_acc[b] = cs->y_acc[b];
                    v1ctx.epi[b] = &ep_v1[b];
                }
                rwkv_pool_dispatch(rwkv_gemm_i8_pg64_b_worker, &v1ctx);
                for (int b = 0; b < B; ++b) {
                    v1_amax[b] = 0.0f;
                    rwkv7_reduce_epilogue(&ep_v1[b], &v1_amax[b], NULL);
                }
                if (g_rwkv7_prof_en) g_rwkv7_prof.w8_lora_us += HAP_perf_get_time_us() - tv1;
                rwkv7_gemm_lora_b(
                    env, cs, &ld->v2, ltmp_b, v1_amax, v_b,
                    D, D, rv, rvp,
                    rwkv7_meta_f32(meta, ld->v0), v_first_b, RWKV_EPI_V_RESID, NULL, B
                );
            }
        }

        /* 4. w1/w2, a1/a2, g1/g2 (W8-LoRA B-chunk GEMM) */
        float lora_amax[RWKV7_PREFILL_B_MAX];
        rwkv7_gemm_lora_b(env, cs, &ld->w1, xw_b, am_w, ltmp_b, rw, rwp, D, D,
                          NULL, NULL, RWKV_EPI_TANH_AMAX, lora_amax, B);
        rwkv7_gemm_lora_b(env, cs, &ld->w2, ltmp_b, lora_amax, w_b, D, D, rw, rwp,
                          rwkv7_meta_f32(meta, ld->w0), NULL, RWKV_EPI_DECAY_W, NULL, B);

        rwkv7_gemm_lora_b(env, cs, &ld->a1, xa_b, am_a, ltmp_b, ra, rap, D, D,
                          NULL, NULL, RWKV_EPI_ASSIGN_AMAX, lora_amax, B);
        rwkv7_gemm_lora_b(env, cs, &ld->a2, ltmp_b, lora_amax, a_b, D, D, ra, rap,
                          rwkv7_meta_f32(meta, ld->a0), NULL, RWKV_EPI_SIGMOID, NULL, B);

        rwkv7_gemm_lora_b(env, cs, &ld->g1, xg_b, am_g, ltmp_b, rg, rgp, D, D,
                          NULL, NULL, RWKV_EPI_SIGMOID_NOBIAS_AMAX, lora_amax, B);
        rwkv7_gemm_lora_b(env, cs, &ld->g2, ltmp_b, lora_amax, g_b, D, D, rg, rgp,
                          NULL, NULL, RWKV_EPI_ASSIGN, NULL, B);

        /* 5. Head-outer batched WKV-7 HVX 128B (1 dispatch; keeps 16 KiB head state warm in L2) */
        float y_att_amax[RWKV7_PREFILL_B_MAX];
        const int nt = g_rwkv_pool.active_threads;
        int64_t tw0 = g_rwkv7_prof_en ? HAP_perf_get_time_us() : 0;
        {
            rwkv7_wkv_b_ctx_t wctx;
            wctx.r_b = r_b; wctx.w_b = w_b; wctx.k_raw_b = k_raw_b;
            wctx.v_b = v_b; wctx.a_b = a_b; wctx.g_b = g_b;
            wctx.k_k = rwkv7_meta_f32(meta, ld->k_k);
            wctx.k_a = rwkv7_meta_f32(meta, ld->k_a);
            wctx.r_k = rwkv7_meta_f32(meta, ld->r_k);
            wctx.ln_x_w = rwkv7_meta_f32(meta, ld->ln_x_w);
            wctx.ln_x_b = rwkv7_meta_f32(meta, ld->ln_x_b);
            wctx.state_layer = state_wkv + (size_t)l * wkv_layer_stride;
            wctx.meta_layer = state_wkv_meta + (size_t)l * (size_t)H;
            wctx.y_out_b = y_att_b;
            wctx.n_heads = H;
            wctx.head_dim = N;
            wctx.B = B;
            rwkv_pool_dispatch(rwkv7_wkv_b_worker, &wctx);
            for (int b = 0; b < B; ++b) {
                float am = wctx.partial_amax[0][b];
                for (int t = 1; t < nt; ++t) if (wctx.partial_amax[t][b] > am) am = wctx.partial_amax[t][b];
                y_att_amax[b] = am;
            }
        }
        if (g_rwkv7_prof_en) g_rwkv7_prof.wkv_us += HAP_perf_get_time_us() - tw0;

        /* 6. att_o (W4NF4 B-chunk ADD into x_b) */
        rwkv7_gemm_w4nf4_body_b(env, cs, &ld->att_o, y_att_b, y_att_amax, x_b, D, D, RWKV_EPI_ADD, NULL, B);

        /* 7. Batched LN2 + Chained SHIFT_FFN + amax (2 dispatches vs 24) */
        float xk_amax[RWKV7_PREFILL_B_MAX];
        rwkv7_ln2_shift_amax_b_mt(
            x_b, rwkv7_meta_f32(meta, ld->ln2_w), rwkv7_meta_f32(meta, ld->ln2_b),
            state_ffn_x + (size_t)l * (size_t)D, rwkv7_meta_f32(meta, ld->ffn_x_k),
            xk_b, D, B, xk_amax
        );

        /* 8. ffn_k (W4NF4 B-chunk SQRELU_AMAX) -> ffn_v (W4NF4 u8 B-chunk ADD) */
        float sq_amax[RWKV7_PREFILL_B_MAX];
        rwkv7_gemm_w4nf4_body_b(env, cs, &ld->ffn_k, xk_b, xk_amax, ffn_k_b, F, D, RWKV_EPI_SQRELU_AMAX, sq_amax, B);
        rwkv7_gemm_w4nf4_ffnv_b(env, cs, &ld->ffn_v, ffn_k_b, sq_amax, x_b, D, F, B);
    }

    if (compute_logits) {
        float *x_norm = work1[1];
        float h_amax = rwkv7_layernorm_amax_mt(
            x_b[B - 1], rwkv7_meta_f32(meta, hdr->ln_out_w_off), rwkv7_meta_f32(meta, hdr->ln_out_b_off), x_norm, D
        );
        uint32_t hd = rwkv7_get_head_dtype(hdr);
        uint32_t hmat = (hd == RWKV7_HEAD_W8) ? RWKV7_MAT_W8
                      : ((hd == RWKV7_HEAD_W4NF4) ? RWKV7_MAT_W4NF4 : RWKV7_MAT_W4G64);
        rwkv7_mat_desc_t hdesc = {
            hdr->head_chunk_id, hdr->head_off, hdr->head_scale_off, hmat
        };
        rwkv7_gemv_body_mat(
            env, &hdesc, x_norm, h_amax, logits, V, D,
            RWKV_EPI_HEAD_ARGMAX, 1, out_head_max_v, out_head_best_id
        );
    }
}

static int rwkv7_exec_run_steps(
    const uint8_t *meta_buf, int meta_len,
    const uint8_t *w0, int l0,
    const uint8_t *w1, int l1,
    const uint8_t *w2, int l2,
    const uint8_t *w3, int l3,
    uint8_t *state_buf, int state_len,
    const int32_t *prompt_tokens, int prompt_len,
    int32_t *out_tokens, int out_tokens_cap,
    float *out_diag, int out_diag_cap,
    int max_new_tokens, int num_threads,
    float temperature, float top_p, float rep_penalty,
    int rng_seed, int stop_token,
    int64_t *out_prefill_us, int64_t *out_decode_us, int *out_gen_count
) {
    if (!meta_buf || meta_len < (int)sizeof(rwkv7_header_t)) return -1;
    const rwkv7_header_t *hdr = (const rwkv7_header_t *)meta_buf;
    if (memcmp(hdr->magic, RWKV7_MAGIC, 4) != 0 || hdr->version != RWKV7_FMT_VERSION) return -2;
    if (hdr->head_dim != 64 || rwkv7_get_emb_dtype(hdr) != RWKV7_EMB_INT8) return -3;
    /* int32 W4A8 accumulator is mathematically overflow-free for K <= 8192 (<= 128 groups) */
    if (hdr->d_model > 8192u || hdr->ffn_dim > 8192u) return -3;
    if (prompt_len < 1 || max_new_tokens < 0 || max_new_tokens > out_tokens_cap) return -4;

    const size_t need_state = rwkv7_total_state_buf_bytes(hdr);
    if (!state_buf || (size_t)state_len < need_state) return -5;
    if (((uintptr_t)state_buf & 127) != 0) return -6;

    const uint8_t *chunks[4] = { w0, w1, w2, w3 };
    const int chunk_lens[4] = { l0, l1, l2, l3 };
    for (uint32_t c = 0; c < hdr->num_chunks; ++c) {
        if (!chunks[c] || (uint32_t)chunk_lens[c] < hdr->chunk_sizes[c]) return -7;
        if (((uintptr_t)chunks[c] & 127) != 0) return -8;
    }

    if (!g_rwkv_pool.initialized && rwkv_pool_init(4) != 0) return -9;

    const size_t D = hdr->d_model;
    const size_t L = hdr->n_layers;
    const size_t F = hdr->ffn_dim;
    const size_t V = hdr->vocab_size;

    uint8_t *ptr = state_buf;
    float *state_att_x = (float *)ptr;
    float *state_ffn_x = state_att_x + L * D;
    int32_t *state_wkv = (int32_t *)(state_ffn_x + L * D);
    uint32_t *rep_bits = (uint32_t *)(state_buf + rwkv7_rep_bitset_offset(hdr));
    rwkv7_wkv_meta_t *state_wkv_meta = (rwkv7_wkv_meta_t *)(state_buf + rwkv7_wkv_meta_offset(hdr));

    uint8_t *scr = state_buf + rwkv7_persistent_state_bytes(hdr);
    size_t max_m = (V > F) ? V : F;
    size_t max_k = (F > D) ? F : D;

    int32_t *y_acc = (int32_t *)scr;
    scr += rwkv7_align_up(max_m * sizeof(int32_t), 128);
    float *logits = (float *)scr;
    scr += rwkv7_align_up(V * sizeof(float), 128);
    uint8_t *x_q = scr;
    scr += rwkv7_align_up(max_k, 128);
    float *ffn_k_buf = (float *)scr;
    scr += rwkv7_align_up(F * sizeof(float), 128);

    float *work[18];
    const size_t d_stride = rwkv7_align_up(D * sizeof(float), 128);
    for (int i = 0; i < 18; ++i) {
        work[i] = (float *)scr;
        scr += d_stride;
    }

    /* Phase 3: B_MAX=8 chunked prefill scratch (appended AFTER work[18], +128B L1D cache-coloring per token) */
    rwkv7_chunk_scratch_t cscr;
    const size_t y_acc_b_stride = rwkv7_align_up(max_k * sizeof(int32_t), 128) + 128;
    const size_t x_q_b_stride   = rwkv7_align_up(max_k, 128) + 128;
    const size_t ffn_k_b_stride = rwkv7_align_up(F * sizeof(float), 128) + 128;
    const size_t work_b_stride  = d_stride + 128;
    const size_t gsum_b_stride  = rwkv7_align_up(RWKV7_MAX_W4_GROUPS * sizeof(int32_t), 128) + 128;
    const size_t gsh_b_stride   = rwkv7_align_up(RWKV7_MAX_W4_GROUPS * sizeof(uint8_t), 128) + 128;
    for (int b = 0; b < RWKV7_PREFILL_B_MAX; ++b) { cscr.y_acc[b] = (int32_t *)scr; scr += y_acc_b_stride; }
    for (int b = 0; b < RWKV7_PREFILL_B_MAX; ++b) { cscr.x_q[b] = scr; scr += x_q_b_stride; }
    for (int b = 0; b < RWKV7_PREFILL_B_MAX; ++b) { cscr.ffn_k[b] = (float *)scr; scr += ffn_k_b_stride; }
    for (int w = 0; w < 16; ++w) {
        for (int b = 0; b < RWKV7_PREFILL_B_MAX; ++b) { cscr.work[w][b] = (float *)scr; scr += work_b_stride; }
    }
    for (int b = 0; b < RWKV7_PREFILL_B_MAX; ++b) { cscr.x_gsum[b] = (int32_t *)scr; scr += gsum_b_stride; }
    for (int b = 0; b < RWKV7_PREFILL_B_MAX; ++b) { cscr.x_ground[b] = (int32_t *)scr; scr += gsum_b_stride; }
    for (int b = 0; b < RWKV7_PREFILL_B_MAX; ++b) { cscr.x_gshift[b] = scr; scr += gsh_b_stride; }
    cscr.x_pack = (uint32_t *)scr;
    scr += rwkv7_align_up(RWKV7_PREFILL_B_MAX * max_k, 128);
    cscr.m_pack = (rwkv_pg_meta_b8_t *)scr;
    scr += rwkv7_align_up(RWKV7_MAX_W4_GROUPS * sizeof(rwkv_pg_meta_b8_t), 128);

    const rwkv7_layer_desc_t *layers = (const rwkv7_layer_desc_t *)(meta_buf + sizeof(rwkv7_header_t));
    rwkv7_exec_env_t env = { meta_buf, { w0, w1, w2, w3 }, x_q, y_acc };

    g_w4_pf_ahead = 1;
    g_w4_pf_burst = 1;

    uint32_t rng = (uint32_t)rng_seed;
    int gen = 0;
    const int no_rep = (rep_penalty <= 1.0001f);

    rwkv_pool_session_begin(num_threads);

    float head_max_v = 0.0f;
    int head_best_id = 0;
    const int use_w4nf4_chunk = rwkv7_all_body_w4nf4(layers, (int)L);

    const int prof_prefill = (max_new_tokens == 1 && out_diag && out_diag_cap >= 24);
    if (prof_prefill) {
        memset(&g_rwkv7_prof, 0, sizeof(g_rwkv7_prof));
        g_rwkv7_prof_en = 1;
    }
    int64_t t0 = HAP_perf_get_time_us();
    int i = 0;
    if (use_w4nf4_chunk) {
        while (prompt_len - i >= 8) {
            for (int b = 0; b < 8; ++b) rwkv7_rep_mark(rep_bits, prompt_tokens[i + b], (int)V);
            int need_logits = (i + 8 == prompt_len) && (max_new_tokens > 0);
            rwkv7_forward_chunk_w4nf4(
                hdr, layers, &env, &cscr, state_att_x, state_ffn_x, state_wkv, state_wkv_meta,
                work, logits, prompt_tokens + i, 8, need_logits,
                &head_max_v, &head_best_id
            );
            i += 8;
        }
        if (prompt_len - i >= 4) {
            for (int b = 0; b < 4; ++b) rwkv7_rep_mark(rep_bits, prompt_tokens[i + b], (int)V);
            int need_logits = (i + 4 == prompt_len) && (max_new_tokens > 0);
            rwkv7_forward_chunk_w4nf4(
                hdr, layers, &env, &cscr, state_att_x, state_ffn_x, state_wkv, state_wkv_meta,
                work, logits, prompt_tokens + i, 4, need_logits,
                &head_max_v, &head_best_id
            );
            i += 4;
        }
    }
    for (; i < prompt_len; ++i) {
        rwkv7_rep_mark(rep_bits, prompt_tokens[i], (int)V);
        int need_logits = (i == prompt_len - 1) && (max_new_tokens > 0);
        rwkv7_forward_one_token(
            hdr, layers, &env, state_att_x, state_ffn_x, state_wkv, state_wkv_meta,
            work, ffn_k_buf, logits, prompt_tokens[i], need_logits,
            &head_max_v, &head_best_id
        );
    }
    int64_t t1 = HAP_perf_get_time_us();
    if (prof_prefill) {
        g_rwkv7_prof_en = 0;
        int64_t pf_us = t1 - t0;
        float inv_ms = 1.0f / (1000.0f * (float)prompt_len);
        int64_t accounted = g_rwkv7_prof.w4_body_us + g_rwkv7_prof.w8_lora_us +
                            g_rwkv7_prof.wkv_us + g_rwkv7_prof.qdq_us +
                            g_rwkv7_prof.head_gemv_us + g_rwkv7_prof.head_post_us +
                            g_rwkv7_prof.emb_us;
        int64_t nonlin_us = pf_us - accounted;
        if (nonlin_us < 0) nonlin_us = 0;
        out_diag[16] = (float)g_rwkv7_prof.w4_body_us   * inv_ms;
        out_diag[17] = (float)g_rwkv7_prof.w8_lora_us   * inv_ms;
        out_diag[18] = (float)g_rwkv7_prof.wkv_us       * inv_ms;
        out_diag[19] = (float)nonlin_us                 * inv_ms;
        out_diag[20] = (float)g_rwkv7_prof.qdq_us       * inv_ms;
        out_diag[21] = (float)g_rwkv7_prof.head_gemv_us * inv_ms;
        out_diag[22] = (float)g_rwkv7_prof.head_post_us * inv_ms;
        out_diag[23] = (float)g_rwkv7_prof.emb_us       * inv_ms;
    }

    int64_t t2 = HAP_perf_get_time_us();
    if (max_new_tokens > 0) {
        rwkv7_rep_apply(logits, rep_bits, (int)V, rep_penalty);
        float *diag0 = (out_diag && out_diag_cap >= 16) ? out_diag : NULL;
        int next_tok = rwkv7_sample_token(
            logits, (int)V, temperature, top_p, &rng, diag0,
            no_rep, head_max_v, head_best_id
        );
        rwkv7_rep_mark(rep_bits, next_tok, (int)V);
        out_tokens[gen++] = next_tok;

        memset(&g_rwkv7_prof, 0, sizeof(g_rwkv7_prof));
        g_rwkv7_prof_en = 1;
        int64_t dec_loop_t0 = HAP_perf_get_time_us();
        while (gen < max_new_tokens && next_tok != 0 && (stop_token <= 0 || next_tok != stop_token)) {
            rwkv7_forward_one_token(
                hdr, layers, &env, state_att_x, state_ffn_x, state_wkv, state_wkv_meta,
                work, ffn_k_buf, logits, next_tok, 1,
                &head_max_v, &head_best_id
            );

            int64_t ts0 = HAP_perf_get_time_us();
            rwkv7_rep_apply(logits, rep_bits, (int)V, rep_penalty);
            next_tok = rwkv7_sample_token(
                logits, (int)V, temperature, top_p, &rng, NULL,
                no_rep, head_max_v, head_best_id
            );
            rwkv7_rep_mark(rep_bits, next_tok, (int)V);
            g_rwkv7_prof.head_post_us += HAP_perf_get_time_us() - ts0;
            out_tokens[gen++] = next_tok;
        }
        int64_t dec_loop_us = HAP_perf_get_time_us() - dec_loop_t0;
        g_rwkv7_prof_en = 0;
        if (out_diag && out_diag_cap >= 24 && gen > 1) {
            float inv_ms = 1.0f / (1000.0f * (float)(gen - 1));
            int64_t accounted = g_rwkv7_prof.w4_body_us + g_rwkv7_prof.w8_lora_us +
                                g_rwkv7_prof.wkv_us + g_rwkv7_prof.qdq_us +
                                g_rwkv7_prof.head_gemv_us + g_rwkv7_prof.head_post_us +
                                g_rwkv7_prof.emb_us;
            int64_t nonlin_us = dec_loop_us - accounted;
            if (nonlin_us < 0) nonlin_us = 0;
            out_diag[16] = (float)g_rwkv7_prof.w4_body_us   * inv_ms;
            out_diag[17] = (float)g_rwkv7_prof.w8_lora_us   * inv_ms;
            out_diag[18] = (float)g_rwkv7_prof.wkv_us       * inv_ms;
            out_diag[19] = (float)nonlin_us                 * inv_ms;
            out_diag[20] = (float)g_rwkv7_prof.qdq_us       * inv_ms;
            out_diag[21] = (float)g_rwkv7_prof.head_gemv_us * inv_ms;
            out_diag[22] = (float)g_rwkv7_prof.head_post_us * inv_ms;
            out_diag[23] = (float)g_rwkv7_prof.emb_us       * inv_ms;
        }
    }
    int64_t t3 = HAP_perf_get_time_us();

    rwkv_pool_session_end();

    if (out_prefill_us) *out_prefill_us = t1 - t0;
    if (out_decode_us)  *out_decode_us  = t3 - t2;
    if (out_gen_count)  *out_gen_count  = gen;
    return 0;
}

#endif /* RWKV7_ENGINE_H */
