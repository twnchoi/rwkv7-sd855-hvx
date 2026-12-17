#ifndef RWKV7_WKV_H
#define RWKV7_WKV_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "rwkv7_format.h"
#include "rwkv_hvx_kernel.h"

/*
 * Phase 1: WKV-7 HVX 128B Block-Exponent int32 Kernel (N = 64, 1 row = 2 HVX vectors)
 *
 * State invariant per head h:
 *   S_true[i][j] = S_int[i][j] * 2^(exp_h - 23), with |S_int| kept in [2^21, 2^24)
 *   via lazy in-register pre_shift at the start of the next step (zero extra DRAM pass).
 *
 * Arithmetic mapping on Hexagon V66 HVX:
 *   - S * w          : Q6_Vw_vmpye_VwVuh(s, w_q16_even)             [Q16 unsigned]
 *   - dot(S, kk)     : Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s, kk_q15_odd)   [Q15 signed]
 *   - sa * ab        : Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsplat(sa), ab)  [Q15 signed]
 *   - v * k_eff      : Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsplat(v), ke)   [Q15 signed]
 *   - dot(nv, r)     : Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv, r_q15_odd) >> 4
 *   - 4-row unrolled paired horizontal reduction via valign(64) + vror(32,16,8,4).
 */

typedef struct {
    const float *r;
    const float *w;
    const float *k_raw;
    const float *v;
    const float *a;
    const float *g;
    const float *k_k;
    const float *k_a;
    const float *r_k;
    const float *ln_x_w;
    const float *ln_x_b;
    int32_t *state_layer;
    rwkv7_wkv_meta_t *meta_layer;
    float *y_out;
    int n_heads;
    int head_dim;
    float partial_amax[4];
} rwkv7_wkv_ctx_t;

static inline float rwkv7_wkv_pow2f(int e) {
    union { uint32_t u; float f; } u;
    if (e < -126) return 0.0f;
    if (e > 127) e = 127;
    u.u = (uint32_t)(e + 127) << 23;
    return u.f;
}

static inline int rwkv7_wkv_exp_ceil(float x) {
    union { float f; uint32_t u; } u;
    u.f = x;
    int e = (int)((u.u >> 23) & 0xFFu) - 127;
    if (u.u & 0x7FFFFFu) e += 1;
    return e;
}

static inline int32_t rwkv7_wkv_roundf_i32(float x) {
    return (x >= 0.0f) ? (int32_t)(x + 0.5f) : (int32_t)(x - 0.5f);
}

static inline float rwkv7_wkv_pack_q15_odd(const float *src, uint32_t *dst) {
    float am = 0.0f;
    for (int j = 0; j < 64; ++j) {
        float a = fabsf(src[j]);
        if (a > am) am = a;
    }
    if (am <= 1e-30f) {
        memset(dst, 0, 64 * sizeof(uint32_t));
        return 0.0f;
    }
    const float inv = 32767.0f / am;
    for (int j = 0; j < 64; ++j) {
        int q = rwkv7_wkv_roundf_i32(src[j] * inv);
        if (q > 32767) q = 32767;
        else if (q < -32767) q = -32767;
        dst[j] = ((uint32_t)(uint16_t)(int16_t)q) << 16;
    }
    return am * (32768.0f / 32767.0f);
}

/* Reduce 4 HVX int32 vectors into 4 scalars using paired valign(64) + 4x vror */
static inline void rwkv7_hvx_hsum4(
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
    int32_t *out0, int32_t *out1, int32_t *out2, int32_t *out3
) {
    HVX_Vector a = Q6_Vw_vadd_VwVw(v0, Q6_V_vror_VR(v0, 64));
    HVX_Vector b = Q6_Vw_vadd_VwVw(v1, Q6_V_vror_VR(v1, 64));
    HVX_Vector c = Q6_Vw_vadd_VwVw(v2, Q6_V_vror_VR(v2, 64));
    HVX_Vector d = Q6_Vw_vadd_VwVw(v3, Q6_V_vror_VR(v3, 64));

    HVX_Vector ab = Q6_V_valign_VVR(b, a, 64);
    HVX_Vector cd = Q6_V_valign_VVR(d, c, 64);

    ab = Q6_Vw_vadd_VwVw(ab, Q6_V_vror_VR(ab, 32));
    cd = Q6_Vw_vadd_VwVw(cd, Q6_V_vror_VR(cd, 32));
    ab = Q6_Vw_vadd_VwVw(ab, Q6_V_vror_VR(ab, 16));
    cd = Q6_Vw_vadd_VwVw(cd, Q6_V_vror_VR(cd, 16));
    ab = Q6_Vw_vadd_VwVw(ab, Q6_V_vror_VR(ab, 8));
    cd = Q6_Vw_vadd_VwVw(cd, Q6_V_vror_VR(cd, 8));
    ab = Q6_Vw_vadd_VwVw(ab, Q6_V_vror_VR(ab, 4));
    cd = Q6_Vw_vadd_VwVw(cd, Q6_V_vror_VR(cd, 4));

    int32_t tmp[64] __attribute__((aligned(128)));
    *(HVX_Vector *)(tmp + 0)  = ab;
    *(HVX_Vector *)(tmp + 32) = cd;
    *out0 = tmp[0];
    *out1 = tmp[16];
    *out2 = tmp[32];
    *out3 = tmp[48];
}

static inline int32_t rwkv7_hvx_hmax_i32(HVX_Vector v) {
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 4));
    int32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = v;
    return tmp[0];
}

typedef struct {
    float * const *r_b;
    float * const *w_b;
    float * const *k_raw_b;
    float * const *v_b;
    float * const *a_b;
    float * const *g_b;
    const float *k_k;
    const float *k_a;
    const float *r_k;
    const float *ln_x_w;
    const float *ln_x_b;
    int32_t *state_layer;
    rwkv7_wkv_meta_t *meta_layer;
    float * const *y_out_b;
    int n_heads;
    int head_dim;
    int B;
    float partial_amax[4][8];
} rwkv7_wkv_b_ctx_t;

static inline float rwkv7_wkv_step_head(
    const float *rh, const float *wh, const float *krh,
    const float *vh, const float *ah, const float *gh,
    const float *kk_w, const float *ka_w, const float *rk_w,
    const float *gw, const float *gb,
    HVX_Vector *sh_v, rwkv7_wkv_meta_t *meta, float *yh,
    float *kk_loc, float *k_eff, float *ab,
    uint32_t *w_buf, uint32_t *kk_buf, uint32_t *ab_buf,
    uint32_t *ke_buf, uint32_t *r_buf
) {
    float local_amax = 0.0f;
    /* 1. Per-head vectors: kk = L2Norm(k_raw * k_k), k_eff, ab */
        float n2 = 0.0f;
        float amax_v = 0.0f;
        float amax_ke = 0.0f;
        for (int j = 0; j < 64; ++j) {
            float t = krh[j] * kk_w[j];
            kk_loc[j] = t;
            n2 += t * t;
            float ke = krh[j] * (1.0f + (ah[j] - 1.0f) * ka_w[j]);
            k_eff[j] = ke;
            float ake = fabsf(ke);
            if (ake > amax_ke) amax_ke = ake;
            float av = fabsf(vh[j]);
            if (av > amax_v) amax_v = av;
        }
        float norm = sqrtf(n2);
        float inv_norm = 1.0f / ((norm > 1e-12f) ? norm : 1e-12f);
        for (int j = 0; j < 64; ++j) {
            kk_loc[j] *= inv_norm;
            ab[j] = ah[j] * kk_loc[j];
        }

        /* 2. Dynamic block-exponent selection with [2^21, 2^24) hysteresis */
        const float max_vk = amax_v * amax_ke;
        const int32_t cur_max = meta->max_abs;
        const int cur_exp = meta->exp;

        if (cur_max == 0 && max_vk <= 1e-30f) {
            memset(yh, 0, 64 * sizeof(float));
        } else {
            int new_exp;
            int pre_shift = 0;
            int s_is_zero = 0;
            const int vk_exp = (max_vk > 1e-30f) ? rwkv7_wkv_exp_ceil(max_vk) : -120;

            if (cur_max == 0) {
                new_exp = vk_exp;
                if (new_exp > 60) new_exp = 60;
                else if (new_exp < -60) new_exp = -60;
                s_is_zero = 1;
            } else if (cur_max < (1 << 25) && cur_max >= (1 << 23) && vk_exp <= cur_exp) {
                new_exp = cur_exp;
                pre_shift = 0;
            } else {
                int msb = 31 - __builtin_clz((uint32_t)cur_max);
                int s_target = cur_exp + (msb - 24);
                new_exp = (s_target > vk_exp) ? s_target : vk_exp;
                if (new_exp > 60) new_exp = 60;
                else if (new_exp < -60) new_exp = -60;
                pre_shift = cur_exp - new_exp;
                if (pre_shift <= -31) s_is_zero = 1;
            }

            /* Pack fixed-point head vectors once per head (w in Q16 unsigned even halfwords) */
            for (int j = 0; j < 64; ++j) {
                int wq = (int)(wh[j] * 65536.0f + 0.5f);
                if (wq > 65535) wq = 65535;
                else if (wq < 0) wq = 0;
                w_buf[j] = (uint32_t)wq;
            }
            const float sc_kk = rwkv7_wkv_pack_q15_odd(kk_loc, kk_buf);
            const float sc_ab = rwkv7_wkv_pack_q15_odd(ab, ab_buf);
            const float sc_ke = rwkv7_wkv_pack_q15_odd(k_eff, ke_buf);
            const float sc_r  = rwkv7_wkv_pack_q15_odd(rh, r_buf);

            const HVX_Vector vw0  = *(const HVX_Vector *)(w_buf + 0);
            const HVX_Vector vw1  = *(const HVX_Vector *)(w_buf + 32);
            const HVX_Vector vkk0 = *(const HVX_Vector *)(kk_buf + 0);
            const HVX_Vector vkk1 = *(const HVX_Vector *)(kk_buf + 32);
            const HVX_Vector vab0 = *(const HVX_Vector *)(ab_buf + 0);
            const HVX_Vector vab1 = *(const HVX_Vector *)(ab_buf + 32);
            const HVX_Vector vke0 = *(const HVX_Vector *)(ke_buf + 0);
            const HVX_Vector vke1 = *(const HVX_Vector *)(ke_buf + 32);
            const HVX_Vector vr0  = *(const HVX_Vector *)(r_buf + 0);
            const HVX_Vector vr1  = *(const HVX_Vector *)(r_buf + 32);

            /* State scale_S = 2^(new_exp - 24): |S_int| < 2^25 (24-25 bits of mantissa).
             * sa shifts >> 1 (max 64 * 2^24 = 2^30 < INT32_MAX); y shifts >> 3 (max 160 * 2^22 = 671M). */
            const float c_ab = 2.0f * sc_kk * sc_ab;
            const float c_vk = sc_ke * rwkv7_wkv_pow2f(24 - new_exp);
            const float c_y  = rwkv7_wkv_pow2f(new_exp - 21) * sc_r; /* 2^(new_exp-24) * 8 * sc_r */

            HVX_Vector v_max_abs = Q6_V_vzero();

            if (s_is_zero) {
                /* Fast path for step 0 / underflowed state: S_prev == 0, skip DRAM reads & sa */
                for (int i = 0; i < 64; i += 4) {
                    HVX_Vector vk0_0 = Q6_Vw_vmpyo_VwVh_s1_rnd_sat(Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 0] * c_vk)), vke0);
                    HVX_Vector vk0_1 = Q6_Vw_vmpyo_VwVh_s1_rnd_sat(Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 0] * c_vk)), vke1);
                    HVX_Vector vk1_0 = Q6_Vw_vmpyo_VwVh_s1_rnd_sat(Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 1] * c_vk)), vke0);
                    HVX_Vector vk1_1 = Q6_Vw_vmpyo_VwVh_s1_rnd_sat(Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 1] * c_vk)), vke1);
                    HVX_Vector vk2_0 = Q6_Vw_vmpyo_VwVh_s1_rnd_sat(Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 2] * c_vk)), vke0);
                    HVX_Vector vk2_1 = Q6_Vw_vmpyo_VwVh_s1_rnd_sat(Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 2] * c_vk)), vke1);
                    HVX_Vector vk3_0 = Q6_Vw_vmpyo_VwVh_s1_rnd_sat(Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 3] * c_vk)), vke0);
                    HVX_Vector vk3_1 = Q6_Vw_vmpyo_VwVh_s1_rnd_sat(Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 3] * c_vk)), vke1);

                    HVX_Vector *rp = sh_v + i * 2;
                    rp[0] = vk0_0; rp[1] = vk0_1;
                    rp[2] = vk1_0; rp[3] = vk1_1;
                    rp[4] = vk2_0; rp[5] = vk2_1;
                    rp[6] = vk3_0; rp[7] = vk3_1;

                    HVX_Vector m01 = Q6_Vw_vmax_VwVw(
                        Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(vk0_0), Q6_Vw_vabs_Vw(vk0_1)),
                        Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(vk1_0), Q6_Vw_vabs_Vw(vk1_1))
                    );
                    HVX_Vector m23 = Q6_Vw_vmax_VwVw(
                        Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(vk2_0), Q6_Vw_vabs_Vw(vk2_1)),
                        Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(vk3_0), Q6_Vw_vabs_Vw(vk3_1))
                    );
                    v_max_abs = Q6_Vw_vmax_VwVw(v_max_abs, Q6_Vw_vmax_VwVw(m01, m23));

                    HVX_Vector yp0 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vk0_0, vr0), 3),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vk0_1, vr1), 3));
                    HVX_Vector yp1 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vk1_0, vr0), 3),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vk1_1, vr1), 3));
                    HVX_Vector yp2 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vk2_0, vr0), 3),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vk2_1, vr1), 3));
                    HVX_Vector yp3 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vk3_0, vr0), 3),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vk3_1, vr1), 3));

                    int32_t yi0, yi1, yi2, yi3;
                    rwkv7_hvx_hsum4(yp0, yp1, yp2, yp3, &yi0, &yi1, &yi2, &yi3);
                    yh[i + 0] = (float)yi0 * c_y;
                    yh[i + 1] = (float)yi1 * c_y;
                    yh[i + 2] = (float)yi2 * c_y;
                    yh[i + 3] = (float)yi3 * c_y;
                }
            } else {
                /* 4-row unrolled steady-state HVX kernel */
                const int shr = (pre_shift < 0) ? (-pre_shift) : 0;
                const int shl = (pre_shift > 0) ? pre_shift : 0;

                for (int i = 0; i < 64; i += 4) {
                    HVX_Vector *rp = sh_v + i * 2;
                    HVX_Vector s0_0 = rp[0], s0_1 = rp[1];
                    HVX_Vector s1_0 = rp[2], s1_1 = rp[3];
                    HVX_Vector s2_0 = rp[4], s2_1 = rp[5];
                    HVX_Vector s3_0 = rp[6], s3_1 = rp[7];

                    if (shr > 0) {
                        s0_0 = Q6_Vw_vasr_VwR(s0_0, shr); s0_1 = Q6_Vw_vasr_VwR(s0_1, shr);
                        s1_0 = Q6_Vw_vasr_VwR(s1_0, shr); s1_1 = Q6_Vw_vasr_VwR(s1_1, shr);
                        s2_0 = Q6_Vw_vasr_VwR(s2_0, shr); s2_1 = Q6_Vw_vasr_VwR(s2_1, shr);
                        s3_0 = Q6_Vw_vasr_VwR(s3_0, shr); s3_1 = Q6_Vw_vasr_VwR(s3_1, shr);
                    } else if (shl > 0) {
                        s0_0 = Q6_Vw_vasl_VwR(s0_0, shl); s0_1 = Q6_Vw_vasl_VwR(s0_1, shl);
                        s1_0 = Q6_Vw_vasl_VwR(s1_0, shl); s1_1 = Q6_Vw_vasl_VwR(s1_1, shl);
                        s2_0 = Q6_Vw_vasl_VwR(s2_0, shl); s2_1 = Q6_Vw_vasl_VwR(s2_1, shl);
                        s3_0 = Q6_Vw_vasl_VwR(s3_0, shl); s3_1 = Q6_Vw_vasl_VwR(s3_1, shl);
                    }

                    /* sa[0..3] = dot(S[i..i+3], kk) >> 1 */
                    HVX_Vector sap0 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s0_0, vkk0), 1),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s0_1, vkk1), 1));
                    HVX_Vector sap1 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s1_0, vkk0), 1),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s1_1, vkk1), 1));
                    HVX_Vector sap2 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s2_0, vkk0), 1),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s2_1, vkk1), 1));
                    HVX_Vector sap3 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s3_0, vkk0), 1),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(s3_1, vkk1), 1));

                    int32_t sa0, sa1, sa2, sa3;
                    rwkv7_hvx_hsum4(sap0, sap1, sap2, sap3, &sa0, &sa1, &sa2, &sa3);

                    const HVX_Vector vsa0 = Q6_V_vsplat_R(rwkv7_wkv_roundf_i32((float)sa0 * c_ab));
                    const HVX_Vector vsa1 = Q6_V_vsplat_R(rwkv7_wkv_roundf_i32((float)sa1 * c_ab));
                    const HVX_Vector vsa2 = Q6_V_vsplat_R(rwkv7_wkv_roundf_i32((float)sa2 * c_ab));
                    const HVX_Vector vsa3 = Q6_V_vsplat_R(rwkv7_wkv_roundf_i32((float)sa3 * c_ab));

                    const HVX_Vector vv0 = Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 0] * c_vk));
                    const HVX_Vector vv1 = Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 1] * c_vk));
                    const HVX_Vector vv2 = Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 2] * c_vk));
                    const HVX_Vector vv3 = Q6_V_vsplat_R(rwkv7_wkv_roundf_i32(vh[i + 3] * c_vk));

                    /* nv = S * w - sa * ab + v * k_eff */
                    HVX_Vector nv0_0 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vsub_VwVw(Q6_Vw_vmpye_VwVuh(s0_0, vw0), Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsa0, vab0)),
                        Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vv0, vke0));
                    HVX_Vector nv0_1 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vsub_VwVw(Q6_Vw_vmpye_VwVuh(s0_1, vw1), Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsa0, vab1)),
                        Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vv0, vke1));

                    HVX_Vector nv1_0 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vsub_VwVw(Q6_Vw_vmpye_VwVuh(s1_0, vw0), Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsa1, vab0)),
                        Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vv1, vke0));
                    HVX_Vector nv1_1 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vsub_VwVw(Q6_Vw_vmpye_VwVuh(s1_1, vw1), Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsa1, vab1)),
                        Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vv1, vke1));

                    HVX_Vector nv2_0 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vsub_VwVw(Q6_Vw_vmpye_VwVuh(s2_0, vw0), Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsa2, vab0)),
                        Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vv2, vke0));
                    HVX_Vector nv2_1 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vsub_VwVw(Q6_Vw_vmpye_VwVuh(s2_1, vw1), Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsa2, vab1)),
                        Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vv2, vke1));

                    HVX_Vector nv3_0 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vsub_VwVw(Q6_Vw_vmpye_VwVuh(s3_0, vw0), Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsa3, vab0)),
                        Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vv3, vke0));
                    HVX_Vector nv3_1 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vsub_VwVw(Q6_Vw_vmpye_VwVuh(s3_1, vw1), Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vsa3, vab1)),
                        Q6_Vw_vmpyo_VwVh_s1_rnd_sat(vv3, vke1));

                    rp[0] = nv0_0; rp[1] = nv0_1;
                    rp[2] = nv1_0; rp[3] = nv1_1;
                    rp[4] = nv2_0; rp[5] = nv2_1;
                    rp[6] = nv3_0; rp[7] = nv3_1;

                    HVX_Vector m01 = Q6_Vw_vmax_VwVw(
                        Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(nv0_0), Q6_Vw_vabs_Vw(nv0_1)),
                        Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(nv1_0), Q6_Vw_vabs_Vw(nv1_1))
                    );
                    HVX_Vector m23 = Q6_Vw_vmax_VwVw(
                        Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(nv2_0), Q6_Vw_vabs_Vw(nv2_1)),
                        Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(nv3_0), Q6_Vw_vabs_Vw(nv3_1))
                    );
                    v_max_abs = Q6_Vw_vmax_VwVw(v_max_abs, Q6_Vw_vmax_VwVw(m01, m23));

                    /* Readout y[i..i+3] = dot(nv, r) >> 3 */
                    HVX_Vector yp0 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv0_0, vr0), 3),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv0_1, vr1), 3));
                    HVX_Vector yp1 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv1_0, vr0), 3),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv1_1, vr1), 3));
                    HVX_Vector yp2 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv2_0, vr0), 3),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv2_1, vr1), 3));
                    HVX_Vector yp3 = Q6_Vw_vadd_VwVw(
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv3_0, vr0), 3),
                        Q6_Vw_vasr_VwR(Q6_Vw_vmpyo_VwVh_s1_rnd_sat(nv3_1, vr1), 3));

                    int32_t yi0, yi1, yi2, yi3;
                    rwkv7_hvx_hsum4(yp0, yp1, yp2, yp3, &yi0, &yi1, &yi2, &yi3);
                    yh[i + 0] = (float)yi0 * c_y;
                    yh[i + 1] = (float)yi1 * c_y;
                    yh[i + 2] = (float)yi2 * c_y;
                    yh[i + 3] = (float)yi3 * c_y;
                }
            }

            meta->exp = new_exp;
            meta->max_abs = rwkv7_hvx_hmax_i32(v_max_abs);
        }

        /* 3. GroupNorm (eps = 64e-5) + r_k bonus + gate multiply */
        float sum = 0.0f;
        for (int j = 0; j < 64; ++j) sum += yh[j];
        float mean = sum * (1.0f / 64.0f);

        float var = 0.0f;
        for (int j = 0; j < 64; ++j) {
            float d = yh[j] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / sqrtf(var * (1.0f / 64.0f) + 64e-5f);

        float bonus = 0.0f;
        for (int j = 0; j < 64; ++j) bonus += rh[j] * k_eff[j] * rk_w[j];

        for (int j = 0; j < 64; ++j) {
            float gn = (yh[j] - mean) * inv_std * gw[j] + gb[j];
            float outv = (gn + bonus * vh[j]) * gh[j];
            yh[j] = outv;
            float av = fabsf(outv);
            if (av > local_amax) local_amax = av;
        }
    return local_amax;
}

static void rwkv7_wkv_worker(int tid, int num_threads, void *arg) {
    rwkv7_wkv_ctx_t *c = (rwkv7_wkv_ctx_t *)arg;
    const int H = c->n_heads;
    const int N = c->head_dim; /* 64 */
    const int h_start = (H * tid) / num_threads;
    const int h_end   = (H * (tid + 1)) / num_threads;
    if (h_start >= h_end) {
        c->partial_amax[tid] = 0.0f;
        return;
    }

    float local_amax = 0.0f;
    float kk_loc[64], k_eff[64], ab[64];
    uint32_t w_buf[64]  __attribute__((aligned(128)));
    uint32_t kk_buf[64] __attribute__((aligned(128)));
    uint32_t ab_buf[64] __attribute__((aligned(128)));
    uint32_t ke_buf[64] __attribute__((aligned(128)));
    uint32_t r_buf[64]  __attribute__((aligned(128)));

    const uint64_t l2_head_desc = ((uint64_t)16384 << 32) | ((uint64_t)16384 << 16) | 1ULL;
    Q6_l2fetch_AP((void *)(c->state_layer + (size_t)h_start * 4096u), l2_head_desc);

    for (int h = h_start; h < h_end; ++h) {
        if (h + 1 < h_end) {
            Q6_l2fetch_AP((void *)(c->state_layer + (size_t)(h + 1) * 4096u), l2_head_desc);
        }
        const int off = h * N;
        float am = rwkv7_wkv_step_head(
            c->r + off, c->w + off, c->k_raw + off,
            c->v + off, c->a + off, c->g + off,
            c->k_k + off, c->k_a + off, c->r_k + off,
            c->ln_x_w + off, c->ln_x_b + off,
            (HVX_Vector *)(c->state_layer + (size_t)h * 4096u),
            &c->meta_layer[h], c->y_out + off,
            kk_loc, k_eff, ab, w_buf, kk_buf, ab_buf, ke_buf, r_buf
        );
        if (am > local_amax) local_amax = am;
    }
    c->partial_amax[tid] = local_amax;
}

/* Phase 3: Head-outer batched WKV-7 — keeps each head's 16 KiB state warm in L2 across all B tokens */
static void rwkv7_wkv_b_worker(int tid, int num_threads, void *arg) {
    rwkv7_wkv_b_ctx_t *c = (rwkv7_wkv_b_ctx_t *)arg;
    const int H = c->n_heads;
    const int N = c->head_dim; /* 64 */
    const int B = c->B;
    const int h_start = (H * tid) / num_threads;
    const int h_end   = (H * (tid + 1)) / num_threads;
    for (int b = 0; b < B; ++b) c->partial_amax[tid][b] = 0.0f;
    if (h_start >= h_end) return;

    float am_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float kk_loc[64], k_eff[64], ab[64];
    uint32_t w_buf[64]  __attribute__((aligned(128)));
    uint32_t kk_buf[64] __attribute__((aligned(128)));
    uint32_t ab_buf[64] __attribute__((aligned(128)));
    uint32_t ke_buf[64] __attribute__((aligned(128)));
    uint32_t r_buf[64]  __attribute__((aligned(128)));

    const uint64_t l2_head_desc = ((uint64_t)16384 << 32) | ((uint64_t)16384 << 16) | 1ULL;
    Q6_l2fetch_AP((void *)(c->state_layer + (size_t)h_start * 4096u), l2_head_desc);

    for (int h = h_start; h < h_end; ++h) {
        if (h + 1 < h_end) {
            Q6_l2fetch_AP((void *)(c->state_layer + (size_t)(h + 1) * 4096u), l2_head_desc);
        }
        const int off = h * N;
        const float *kk_w = c->k_k + off;
        const float *ka_w = c->k_a + off;
        const float *rk_w = c->r_k + off;
        const float *gw   = c->ln_x_w + off;
        const float *gb   = c->ln_x_b + off;
        HVX_Vector *sh_v  = (HVX_Vector *)(c->state_layer + (size_t)h * 4096u);
        rwkv7_wkv_meta_t *meta = &c->meta_layer[h];

        for (int b = 0; b < B; ++b) {
            float am = rwkv7_wkv_step_head(
                c->r_b[b] + off, c->w_b[b] + off, c->k_raw_b[b] + off,
                c->v_b[b] + off, c->a_b[b] + off, c->g_b[b] + off,
                kk_w, ka_w, rk_w, gw, gb,
                sh_v, meta, c->y_out_b[b] + off,
                kk_loc, k_eff, ab, w_buf, kk_buf, ab_buf, ke_buf, r_buf
            );
            if (am > am_b[b]) am_b[b] = am;
        }
    }
    for (int b = 0; b < B; ++b) c->partial_amax[tid][b] = am_b[b];
}

/* On-DSP 100-step accuracy self-test: HVX block-exponent int32 vs FP32 scalar reference */
static int rwkv7_selftest_wkv_hvx(void) {
    uint8_t *s_raw = (uint8_t *)malloc(4096 * sizeof(int32_t) + 128);
    float *s_ref = (float *)calloc(4096, sizeof(float));
    if (!s_raw || !s_ref) { free(s_raw); free(s_ref); return -201; }
    int32_t *s_hvx = (int32_t *)(((uintptr_t)s_raw + 127u) & ~(uintptr_t)127u);
    memset(s_hvx, 0, 4096 * sizeof(int32_t));
    rwkv7_wkv_meta_t meta = { 0, 0 };

    float r[64], w[64], kr[64], v[64], a[64], g[64];
    float kk_w[64], ka_w[64], rk_w[64], gw[64], gb[64];
    float y_hvx[64], y_ref[64];
    float kk_loc[64], k_eff[64], ab[64];

    uint32_t rng = 0x777BEEFu;
    for (int j = 0; j < 64; ++j) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        kk_w[j] = 0.5f + ((float)(rng & 0xFFFFu) / 65536.0f);
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        ka_w[j] = 0.5f + ((float)(rng & 0xFFFFu) / 65536.0f);
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        rk_w[j] = ((float)(int32_t)(rng & 0xFFFFu) - 32768.0f) / 32768.0f;
        gw[j] = 1.0f;
        gb[j] = 0.0f;
    }

    float max_rel_err = 0.0f;
    float sum_rel_err = 0.0f;
    int max_step = -1;
    rwkv_pool_session_begin(1);
    for (int step = 0; step < 100; ++step) {
        /* Vary amplitude over 250x (62,500x in v*k) to stress pre_shift <0, ==0, >0 */
        float amp = (step < 25) ? 0.05f : ((step < 50) ? 5.0f : ((step < 75) ? 0.02f : 1.0f));
        for (int j = 0; j < 64; ++j) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            r[j]  = (((float)(int32_t)(rng & 0xFFFFu) - 32768.0f) / 32768.0f) * 1.5f;
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            w[j]  = 0.55f + 0.445f * ((float)(rng & 0xFFFFu) / 65536.0f);
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            kr[j] = (((float)(int32_t)(rng & 0xFFFFu) - 32768.0f) / 32768.0f) * amp;
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            v[j]  = (((float)(int32_t)(rng & 0xFFFFu) - 32768.0f) / 32768.0f) * amp;
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            a[j]  = ((float)(rng & 0xFFFFu) / 65536.0f);
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            g[j]  = ((float)(rng & 0xFFFFu) / 65536.0f);
        }

        rwkv7_wkv_ctx_t ctx = {
            r, w, kr, v, a, g, kk_w, ka_w, rk_w, gw, gb,
            s_hvx, &meta, y_hvx, 1, 64, {0, 0, 0, 0}
        };
        rwkv_pool_dispatch(rwkv7_wkv_worker, &ctx);

        /* Exact FP32 reference step */
        float n2 = 0.0f;
        for (int j = 0; j < 64; ++j) {
            kk_loc[j] = kr[j] * kk_w[j];
            n2 += kk_loc[j] * kk_loc[j];
            k_eff[j] = kr[j] * (1.0f + (a[j] - 1.0f) * ka_w[j]);
        }
        float inv_n = 1.0f / ((sqrtf(n2) > 1e-12f) ? sqrtf(n2) : 1e-12f);
        for (int j = 0; j < 64; ++j) { kk_loc[j] *= inv_n; ab[j] = a[j] * kk_loc[j]; }
        for (int i = 0; i < 64; ++i) {
            float *row = s_ref + i * 64;
            float sa = 0.0f;
            for (int j = 0; j < 64; ++j) sa += row[j] * kk_loc[j];
            float y = 0.0f;
            for (int j = 0; j < 64; ++j) {
                float nv = row[j] * w[j] - sa * ab[j] + v[i] * k_eff[j];
                row[j] = nv;
                y += nv * r[j];
            }
            y_ref[i] = y;
        }
        float sum = 0.0f;
        for (int j = 0; j < 64; ++j) sum += y_ref[j];
        float mean = sum * (1.0f / 64.0f);
        float var = 0.0f;
        for (int j = 0; j < 64; ++j) { float d = y_ref[j] - mean; var += d * d; }
        float inv_std = 1.0f / sqrtf(var * (1.0f / 64.0f) + 64e-5f);
        float bonus = 0.0f;
        for (int j = 0; j < 64; ++j) bonus += r[j] * k_eff[j] * rk_w[j];
        float norm_ref = 0.0f, norm_diff = 0.0f;
        for (int j = 0; j < 64; ++j) {
            y_ref[j] = ((y_ref[j] - mean) * inv_std * gw[j] + gb[j] + bonus * v[j]) * g[j];
            float d = y_hvx[j] - y_ref[j];
            norm_diff += d * d;
            norm_ref += y_ref[j] * y_ref[j];
        }
        float rel = sqrtf(norm_diff) / (sqrtf(norm_ref) + 1e-6f);
        sum_rel_err += rel;
        if (rel > max_rel_err) { max_rel_err = rel; max_step = step; }
    }
    rwkv_pool_session_end();
    free(s_raw);
    free(s_ref);
    FARF(ALWAYS, "rwkv7_selftest_wkv_hvx: 100-step max_rel_err=%.6e (step=%d) mean=%.6e",
         max_rel_err, max_step, sum_rel_err * 0.01f);
    return (max_rel_err < 2e-4f) ? 0 : -202;
}

#endif /* RWKV7_WKV_H */
