#ifndef RWKV_HVX_KERNEL_H
#define RWKV_HVX_KERNEL_H

#ifndef FARF_ALWAYS
#define FARF_ALWAYS 1
#endif

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <HAP_perf.h>
#include <HAP_power.h>
#include <HAP_farf.h>
#include <qurt.h>
#include <qurt_hvx.h>

#define RWKV_MAX_WORKERS 3 /* main(1) + workers(3) = 4 threads */

static int g_w4_pf_ahead = 1; /* 0=OFF, N = N*17 vectors */
static int g_w4_pf_burst = 1; /* 1, 2, 4, 8 blocks of 17 vectors */

typedef void (*rwkv_job_fn)(int tid, int num_threads, void *ctx);

typedef struct rwkv_pool_s rwkv_pool_t;

typedef struct {
    rwkv_pool_t *pool;
    int worker_idx;
} rwkv_worker_arg_t;

struct rwkv_pool_s {
    int initialized;
    int max_workers;
    int power_ctx;

    qurt_thread_t tids[RWKV_MAX_WORKERS];
    void *stacks[RWKV_MAX_WORKERS];
    rwkv_worker_arg_t wargs[RWKV_MAX_WORKERS];

    qurt_sem_t wake_sem[RWKV_MAX_WORKERS];
    qurt_sem_t sleep_ack_sem[RWKV_MAX_WORKERS];

    volatile int shutdown;
    volatile int session_active;
    volatile uint32_t job_epoch;
    uint32_t worker_epoch[RWKV_MAX_WORKERS];

    int active_workers;
    int active_threads;
    rwkv_job_fn job_fn;
    void *job_ctx;
    volatile int32_t done_count;
    volatile int32_t ksplit_done;
};

static rwkv_pool_t g_rwkv_pool;

/* Phase 4: Static 128B-aligned K-split partial reduction buffers for small-M LoRA (num_mb < 4).
 * Stride per thread uses +128B L1D cache-coloring (33 vectors = 4224 B) in b8_buf to prevent
 * 4-way 16 KiB L1D set aliasing across threads during reduction. */
static int32_t g_ksplit_b1_buf[4 * 4 * 32] __attribute__((aligned(128)));
static int32_t g_ksplit_b8_buf[4 * 33 * 32] __attribute__((aligned(128)));

static void rwkv_pool_worker_main(void *arg) {
    rwkv_worker_arg_t *wa = (rwkv_worker_arg_t *)arg;
    rwkv_pool_t *p = wa->pool;
    const int w = wa->worker_idx;
    const int tid = w + 1;

    while (1) {
        qurt_sem_down(&p->wake_sem[w]);
        if (__atomic_load_n(&p->shutdown, __ATOMIC_ACQUIRE)) {
            qurt_sem_up(&p->sleep_ack_sem[w]);
            break;
        }

        uint32_t last_epoch = p->worker_epoch[w];
        qurt_hvx_lock(QURT_HVX_MODE_128B);

        while (__atomic_load_n(&p->session_active, __ATOMIC_ACQUIRE)) {
            uint32_t ep = __atomic_load_n(&p->job_epoch, __ATOMIC_ACQUIRE);
            if (ep != last_epoch) {
                last_epoch = ep;
                if (p->job_fn) {
                    p->job_fn(tid, p->active_threads, p->job_ctx);
                }
                __atomic_fetch_add(&p->done_count, 1, __ATOMIC_RELEASE);
            }
        }

        qurt_hvx_unlock();
        qurt_sem_up(&p->sleep_ack_sem[w]);
    }
}

static void rwkv_vote_power_max(int *power_ctx) {
    HAP_power_request_t req;

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set(power_ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = 1;
    HAP_power_set(power_ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v2;
    req.dcvs_v2.dcvs_enable = 0;
    req.dcvs_v2.set_dcvs_params = 1;
    req.dcvs_v2.dcvs_params.min_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
    req.dcvs_v2.dcvs_params.max_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
    req.dcvs_v2.dcvs_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
    req.dcvs_v2.set_latency = 1;
    req.dcvs_v2.latency = 100;
    if (HAP_power_set(power_ctx, &req) != 0) {
        req.dcvs_v2.dcvs_params.min_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v2.dcvs_params.max_corner = HAP_DCVS_VCORNER_TURBO;
        req.dcvs_v2.dcvs_params.target_corner = HAP_DCVS_VCORNER_TURBO;
        HAP_power_set(power_ctx, &req);
    }

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_mips_bw;
    req.mips_bw.set_mips = 1;
    req.mips_bw.mipsPerThread = 1500;
    req.mips_bw.mipsTotal = 6000;
    req.mips_bw.set_bus_bw = 1;
    req.mips_bw.bwBytePerSec = 34ULL * 1024 * 1024 * 1024;
    req.mips_bw.busbwUsagePercentage = 100;
    req.mips_bw.set_latency = 1;
    req.mips_bw.latency = 100;
    HAP_power_set(power_ctx, &req);
}

static int rwkv_pool_init(int max_threads) {
    rwkv_pool_t *p = &g_rwkv_pool;
    if (p->initialized) return 0;

    memset(p, 0, sizeof(*p));
    int nw = max_threads - 1;
    if (nw < 0) nw = 0;
    if (nw > RWKV_MAX_WORKERS) nw = RWKV_MAX_WORKERS;
    p->max_workers = nw;

    rwkv_vote_power_max(&p->power_ctx);

    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 0) prio = 100;

    for (int w = 0; w < nw; ++w) {
        qurt_sem_init_val(&p->wake_sem[w], 0);
        qurt_sem_init_val(&p->sleep_ack_sem[w], 0);
        p->wargs[w].pool = p;
        p->wargs[w].worker_idx = w;
        p->stacks[w] = malloc(16384);
        if (!p->stacks[w]) return -1;

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, "rwkv_hvx");
        qurt_thread_attr_set_stack_addr(&attr, p->stacks[w]);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, (unsigned short)prio);
        int rc = qurt_thread_create(&p->tids[w], &attr, rwkv_pool_worker_main, &p->wargs[w]);
        if (rc != QURT_EOK) return -1;
    }

    p->initialized = 1;
    return 0;
}

static int rwkv_pool_deinit(void) {
    rwkv_pool_t *p = &g_rwkv_pool;
    if (!p->initialized) return 0;

    __atomic_store_n(&p->shutdown, 1, __ATOMIC_RELEASE);
    for (int w = 0; w < p->max_workers; ++w) {
        qurt_sem_up(&p->wake_sem[w]);
    }
    for (int w = 0; w < p->max_workers; ++w) {
        qurt_sem_down(&p->sleep_ack_sem[w]);
        int status = 0;
        qurt_thread_join(p->tids[w], &status);
        free(p->stacks[w]);
        qurt_sem_destroy(&p->wake_sem[w]);
        qurt_sem_destroy(&p->sleep_ack_sem[w]);
    }

    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = 0;
    HAP_power_set(&p->power_ctx, &req);

    p->initialized = 0;
    return 0;
}

static void rwkv_pool_session_begin(int num_threads) {
    rwkv_pool_t *p = &g_rwkv_pool;
    int nt = num_threads;
    if (nt < 1) nt = 1;
    if (nt > p->max_workers + 1) nt = p->max_workers + 1;

    int nw = nt - 1;
    p->active_threads = nt;
    p->active_workers = nw;

    if (nw > 0) {
        __atomic_store_n(&p->session_active, 1, __ATOMIC_RELEASE);
        uint32_t cur_ep = __atomic_load_n(&p->job_epoch, __ATOMIC_RELAXED);
        for (int w = 0; w < nw; ++w) {
            p->worker_epoch[w] = cur_ep;
            qurt_sem_up(&p->wake_sem[w]);
        }
    }
    qurt_hvx_lock(QURT_HVX_MODE_128B);
}

static void rwkv_pool_dispatch(rwkv_job_fn fn, void *ctx) {
    rwkv_pool_t *p = &g_rwkv_pool;
    int nw = p->active_workers;
    if (nw <= 0) {
        fn(0, 1, ctx);
        return;
    }

    p->job_fn = fn;
    p->job_ctx = ctx;
    __atomic_store_n(&p->done_count, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&p->ksplit_done, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&p->job_epoch, 1, __ATOMIC_RELEASE);

    fn(0, p->active_threads, ctx);

    while (__atomic_load_n(&p->done_count, __ATOMIC_ACQUIRE) < nw) {
        /* spin wait */
    }
}

static void rwkv_pool_session_end(void) {
    rwkv_pool_t *p = &g_rwkv_pool;
    int nw = p->active_workers;
    qurt_hvx_unlock();

    if (nw > 0) {
        __atomic_store_n(&p->session_active, 0, __ATOMIC_RELEASE);
        for (int w = 0; w < nw; ++w) {
            qurt_sem_down(&p->sleep_ack_sem[w]);
        }
    }
    p->active_workers = 0;
}

/* ==================== Shared Fast Math & Fused GEMV Epilogue (Phase 2) ==================== */
static inline float rwkv7_fast_expf(float x) {
    if (x > 80.0f) x = 80.0f;
    else if (x < -80.0f) return 0.0f;
    float z = x * 1.4426950408889634f;
    int32_t k = (z >= 0.0f) ? (int32_t)(z + 0.5f) : (int32_t)(z - 0.5f);
    float kf = (float)k;
    /* Cody-Waite range reduction: r = x - k * ln(2) in [-0.3466, 0.3466] */
    float r = (x - kf * 0.693145751953125f) - kf * 1.428606765330187e-6f;
    /* Degree-5 Remez minimax polynomial for exp(r): max_rel_err < 1.85e-7 over [-80, 80] */
    float p = 1.000000119e+00f + r * (9.999997020e-01f + r * (4.999871850e-01f +
              r * (1.666753441e-01f + r * (4.192769527e-02f + r * 8.302764036e-03f))));
    union { uint32_t u; float f; } sc;
    sc.u = (uint32_t)(k + 127) << 23;
    return p * sc.f;
}

static inline float rwkv7_sigmoidf(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + rwkv7_fast_expf(-x));
}

static inline float rwkv7_fast_tanhf(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    float e = rwkv7_fast_expf(-2.0f * x);
    return (1.0f - e) / (1.0f + e);
}

enum {
    RWKV_EPI_NONE                = 0,  /* store int32 to y_acc (bench/selftest compat) */
    RWKV_EPI_ASSIGN              = 1,  /* y[m] = acc * rscale[m] * factor */
    RWKV_EPI_ADD                 = 2,  /* y[m] += acc * rscale[m] * factor */
    RWKV_EPI_BIAS_ASSIGN         = 3,  /* y[m] = bias[m] + acc * rscale[m] * factor */
    RWKV_EPI_SQRELU_AMAX         = 4,  /* kv = acc*rs*f; kv = kv>0 ? kv*kv : 0; y[m]=kv; partial_val[tid]=max */
    RWKV_EPI_DECAY_W             = 5,  /* v = bias[m] + acc*rs*f; y[m] = exp(-0.60653 * sigmoid(v)) */
    RWKV_EPI_SIGMOID             = 6,  /* v = bias[m] + acc*rs*f; y[m] = sigmoid(v) */
    RWKV_EPI_V_RESID             = 7,  /* vg = bias[m] + acc*rs*f; y[m] += (aux[m] - y[m]) * sigmoid(vg) */
    RWKV_EPI_HEAD_ARGMAX         = 8,  /* y[m] = acc*rs*f; partial_val[tid]=max_v, partial_id[tid]=max_id */
    RWKV_EPI_ASSIGN_AMAX         = 9,  /* y[m] = acc*rs*f; partial_val[tid]=max(|y|) */
    RWKV_EPI_TANH_AMAX           = 10, /* y[m] = tanh(acc*rs*f); partial_val[tid]=max(|y|) */
    RWKV_EPI_SIGMOID_NOBIAS_AMAX = 11  /* y[m] = sigmoid(acc*rs*f); partial_val[tid]=max(y) */
};

static inline int rwkv_epi_is_amax(int mode) {
    return (mode == RWKV_EPI_SQRELU_AMAX || mode == RWKV_EPI_ASSIGN_AMAX ||
            mode == RWKV_EPI_TANH_AMAX   || mode == RWKV_EPI_SIGMOID_NOBIAS_AMAX);
}

typedef struct {
    int mode;
    int M_real;
    float * __restrict__ y;
    const float * __restrict__ rscale;
    const float * __restrict__ bias;
    const float * __restrict__ aux;
    float factor;
    float partial_val[4];
    int   partial_id[4];
} rwkv_epilogue_t;

/* Two-phase same-thread fused epilogue: called ONCE per thread after pure-HVX loop
 * finishes writing L2-resident y_acc[m0..m1). Zero extra dispatch barriers, zero
 * vmem->memw cache hazard, zero register pressure on HVX inner loops. */
static __attribute__((noinline)) void rwkv_epi_range_assign(
    float * __restrict__ y, const float * __restrict__ rs,
    const int32_t * __restrict__ acc, float f, int n
) {
    int i = 0;
    const int n4 = n & ~3;
    for (; i < n4; i += 4) {
        y[i + 0] = (float)acc[i + 0] * rs[i + 0] * f;
        y[i + 1] = (float)acc[i + 1] * rs[i + 1] * f;
        y[i + 2] = (float)acc[i + 2] * rs[i + 2] * f;
        y[i + 3] = (float)acc[i + 3] * rs[i + 3] * f;
    }
    for (; i < n; ++i) y[i] = (float)acc[i] * rs[i] * f;
}

static __attribute__((noinline)) void rwkv_epi_range_add(
    float * __restrict__ y, const float * __restrict__ rs,
    const int32_t * __restrict__ acc, float f, int n
) {
    int i = 0;
    const int n4 = n & ~3;
    for (; i < n4; i += 4) {
        y[i + 0] += (float)acc[i + 0] * rs[i + 0] * f;
        y[i + 1] += (float)acc[i + 1] * rs[i + 1] * f;
        y[i + 2] += (float)acc[i + 2] * rs[i + 2] * f;
        y[i + 3] += (float)acc[i + 3] * rs[i + 3] * f;
    }
    for (; i < n; ++i) y[i] += (float)acc[i] * rs[i] * f;
}

static __attribute__((noinline)) void rwkv_epi_range_bias_assign(
    float * __restrict__ y, const float * __restrict__ rs,
    const float * __restrict__ b, const int32_t * __restrict__ acc, float f, int n
) {
    for (int i = 0; i < n; ++i) y[i] = b[i] + (float)acc[i] * rs[i] * f;
}

static __attribute__((noinline)) float rwkv_epi_range_sqrelu_amax(
    float * __restrict__ y, const float * __restrict__ rs,
    const int32_t * __restrict__ acc, float f, int n
) {
    float am = 0.0f;
    for (int i = 0; i < n; ++i) {
        float kv = (float)acc[i] * rs[i] * f;
        float sq = (kv > 0.0f) ? (kv * kv) : 0.0f;
        y[i] = sq;
        if (sq > am) am = sq;
    }
    return am;
}

static __attribute__((noinline)) void rwkv_epi_range_head_argmax(
    float * __restrict__ y, const float * __restrict__ rs,
    const int32_t * __restrict__ acc, float f, int m0, int n,
    float *out_val, int *out_id
) {
    float bv = -1e30f;
    int bi = m0;
    for (int i = 0; i < n; ++i) {
        float v = (float)acc[i] * rs[i] * f;
        y[i] = v;
        if (v > bv) { bv = v; bi = m0 + i; }
    }
    *out_val = bv;
    *out_id = bi;
}

static inline float rwkv7_fast_rcp_pos(float d) {
    float one = 1.0f;
    float y;
    __asm__("%0, p0 = sfrecipa(%1, %2)" : "=r"(y) : "r"(one), "r"(d) : "p0");
    /* 2 Newton-Raphson iterations -> full 24-bit IEEE-754 FP32 precision (max_rel_err < 6e-8) */
    y = y + y * (1.0f - d * y);
    y = y + y * (1.0f - d * y);
    return y;
}

static inline float rwkv7_fast_expf_clamped20(float x) {
    /* Caller guarantees x in [-20.0f, 20.0f]: branchless Cody-Waite + deg-5 Remez + 1-cycle round */
    float z = x * 1.4426950408889634f;
    int32_t k = Q6_R_convert_sf2w_R(z);
    float kf = (float)k;
    float r = (x - kf * 0.693145751953125f) - kf * 1.428606765330187e-6f;
    float p = 1.000000119e+00f + r * (9.999997020e-01f + r * (4.999871850e-01f +
              r * (1.666753441e-01f + r * (4.192769527e-02f + r * 8.302764036e-03f))));
    union { uint32_t u; float f; } sc;
    sc.u = (uint32_t)(k + 127) << 23;
    return p * sc.f;
}

static inline float rwkv7_sigmoidf_bl(float x) {
    float xc = Q6_R_sfmin_RR(Q6_R_sfmax_RR(x, -20.0f), 20.0f);
    return rwkv7_fast_rcp_pos(1.0f + rwkv7_fast_expf_clamped20(-xc));
}

static inline float rwkv7_decay_w_from_sig(float s) {
    /* Centered degree-5 minimax polynomial for exp(-0.6065306597 * s) on s in [0, 1] (max_rel_err 1.8e-7) */
    float u = s - 0.5f;
    return 7.384032011e-01f + u * (-4.478641450e-01f + u * (1.358198673e-01f +
           u * (-2.745984681e-02f + u * (4.183016252e-03f + u * (-5.067599704e-04f)))));
}

static inline float rwkv7_fast_tanhf_bl(float x) {
    float xc = Q6_R_sfmin_RR(Q6_R_sfmax_RR(x, -10.0f), 10.0f);
    float e = rwkv7_fast_expf_clamped20(-2.0f * xc);
    return 2.0f * rwkv7_fast_rcp_pos(1.0f + e) - 1.0f;
}

static __attribute__((noinline)) void rwkv_epi_range_decay_w(
    float * __restrict__ y, const float * __restrict__ rs,
    const float * __restrict__ b, const int32_t * __restrict__ acc,
    float f, int n
) {
    int j = 0;
    const int n4 = n & ~3;
    for (; j < n4; j += 4) {
        float v0 = b[j + 0] + (float)acc[j + 0] * rs[j + 0] * f;
        float v1 = b[j + 1] + (float)acc[j + 1] * rs[j + 1] * f;
        float v2 = b[j + 2] + (float)acc[j + 2] * rs[j + 2] * f;
        float v3 = b[j + 3] + (float)acc[j + 3] * rs[j + 3] * f;
        float d0 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(v0, -20.0f), 20.0f));
        float d1 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(v1, -20.0f), 20.0f));
        float d2 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(v2, -20.0f), 20.0f));
        float d3 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(v3, -20.0f), 20.0f));
        float s0 = rwkv7_fast_rcp_pos(d0);
        float s1 = rwkv7_fast_rcp_pos(d1);
        float s2 = rwkv7_fast_rcp_pos(d2);
        float s3 = rwkv7_fast_rcp_pos(d3);
        y[j + 0] = rwkv7_decay_w_from_sig(s0);
        y[j + 1] = rwkv7_decay_w_from_sig(s1);
        y[j + 2] = rwkv7_decay_w_from_sig(s2);
        y[j + 3] = rwkv7_decay_w_from_sig(s3);
    }
    for (; j < n; ++j) {
        float v = b[j] + (float)acc[j] * rs[j] * f;
        y[j] = rwkv7_decay_w_from_sig(rwkv7_sigmoidf_bl(v));
    }
}

static __attribute__((noinline)) void rwkv_epi_range_sigmoid(
    float * __restrict__ y, const float * __restrict__ rs,
    const float * __restrict__ b, const int32_t * __restrict__ acc,
    float f, int n
) {
    int j = 0;
    const int n4 = n & ~3;
    for (; j < n4; j += 4) {
        float v0 = b[j + 0] + (float)acc[j + 0] * rs[j + 0] * f;
        float v1 = b[j + 1] + (float)acc[j + 1] * rs[j + 1] * f;
        float v2 = b[j + 2] + (float)acc[j + 2] * rs[j + 2] * f;
        float v3 = b[j + 3] + (float)acc[j + 3] * rs[j + 3] * f;
        float d0 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(v0, -20.0f), 20.0f));
        float d1 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(v1, -20.0f), 20.0f));
        float d2 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(v2, -20.0f), 20.0f));
        float d3 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(v3, -20.0f), 20.0f));
        y[j + 0] = rwkv7_fast_rcp_pos(d0);
        y[j + 1] = rwkv7_fast_rcp_pos(d1);
        y[j + 2] = rwkv7_fast_rcp_pos(d2);
        y[j + 3] = rwkv7_fast_rcp_pos(d3);
    }
    for (; j < n; ++j) {
        float v = b[j] + (float)acc[j] * rs[j] * f;
        y[j] = rwkv7_sigmoidf_bl(v);
    }
}

static __attribute__((noinline)) void rwkv_epi_range_v_resid(
    float * __restrict__ y, const float * __restrict__ rs,
    const float * __restrict__ b, const float * __restrict__ vf,
    const int32_t * __restrict__ acc, float f, int n
) {
    int j = 0;
    const int n4 = n & ~3;
    for (; j < n4; j += 4) {
        float vg0 = b[j + 0] + (float)acc[j + 0] * rs[j + 0] * f;
        float vg1 = b[j + 1] + (float)acc[j + 1] * rs[j + 1] * f;
        float vg2 = b[j + 2] + (float)acc[j + 2] * rs[j + 2] * f;
        float vg3 = b[j + 3] + (float)acc[j + 3] * rs[j + 3] * f;
        float d0 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(vg0, -20.0f), 20.0f));
        float d1 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(vg1, -20.0f), 20.0f));
        float d2 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(vg2, -20.0f), 20.0f));
        float d3 = 1.0f + rwkv7_fast_expf_clamped20(-Q6_R_sfmin_RR(Q6_R_sfmax_RR(vg3, -20.0f), 20.0f));
        float g0 = rwkv7_fast_rcp_pos(d0);
        float g1 = rwkv7_fast_rcp_pos(d1);
        float g2 = rwkv7_fast_rcp_pos(d2);
        float g3 = rwkv7_fast_rcp_pos(d3);
        float y0 = y[j + 0], y1 = y[j + 1], y2 = y[j + 2], y3 = y[j + 3];
        y[j + 0] = y0 + (vf[j + 0] - y0) * g0;
        y[j + 1] = y1 + (vf[j + 1] - y1) * g1;
        y[j + 2] = y2 + (vf[j + 2] - y2) * g2;
        y[j + 3] = y3 + (vf[j + 3] - y3) * g3;
    }
    for (; j < n; ++j) {
        float vg = b[j] + (float)acc[j] * rs[j] * f;
        y[j] = y[j] + (vf[j] - y[j]) * rwkv7_sigmoidf_bl(vg);
    }
}

static __attribute__((noinline)) float rwkv_epi_range_assign_amax(
    float * __restrict__ y, const float * __restrict__ rs,
    const int32_t * __restrict__ acc, float f, int n
) {
    float am = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = (float)acc[i] * rs[i] * f;
        y[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    return am;
}

static __attribute__((noinline)) float rwkv_epi_range_tanh_amax(
    float * __restrict__ y, const float * __restrict__ rs,
    const int32_t * __restrict__ acc, float f, int n
) {
    float am = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = rwkv7_fast_tanhf((float)acc[i] * rs[i] * f);
        y[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    return am;
}

static __attribute__((noinline)) float rwkv_epi_range_sigmoid_nobias_amax(
    float * __restrict__ y, const float * __restrict__ rs,
    const int32_t * __restrict__ acc, float f, int n
) {
    float am = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = rwkv7_sigmoidf((float)acc[i] * rs[i] * f);
        y[i] = v;
        am = fmaxf(am, v);
    }
    return am;
}

static __attribute__((noinline)) void rwkv_apply_epilogue_range(
    rwkv_epilogue_t *ep, int tid, int m0, int m1, const int32_t *y_acc
) {
    if (m1 > ep->M_real) m1 = ep->M_real;
    int n = m1 - m0;
    if (n <= 0) {
        if (rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
        else if (ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        return;
    }
    float *y = ep->y + m0;
    const float *rs = ep->rscale + m0;
    const int32_t *acc = y_acc + m0;
    const float f = ep->factor;

    switch (ep->mode) {
    case RWKV_EPI_ASSIGN:
        rwkv_epi_range_assign(y, rs, acc, f, n);
        break;
    case RWKV_EPI_ADD:
        rwkv_epi_range_add(y, rs, acc, f, n);
        break;
    case RWKV_EPI_BIAS_ASSIGN:
        rwkv_epi_range_bias_assign(y, rs, ep->bias + m0, acc, f, n);
        break;
    case RWKV_EPI_SQRELU_AMAX:
        ep->partial_val[tid] = rwkv_epi_range_sqrelu_amax(y, rs, acc, f, n);
        break;
    case RWKV_EPI_HEAD_ARGMAX:
        rwkv_epi_range_head_argmax(y, rs, acc, f, m0, n, &ep->partial_val[tid], &ep->partial_id[tid]);
        break;
    case RWKV_EPI_DECAY_W:
        rwkv_epi_range_decay_w(y, rs, ep->bias + m0, acc, f, n);
        break;
    case RWKV_EPI_SIGMOID:
        rwkv_epi_range_sigmoid(y, rs, ep->bias + m0, acc, f, n);
        break;
    case RWKV_EPI_V_RESID:
        rwkv_epi_range_v_resid(y, rs, ep->bias + m0, ep->aux + m0, acc, f, n);
        break;
    case RWKV_EPI_ASSIGN_AMAX:
        ep->partial_val[tid] = rwkv_epi_range_assign_amax(y, rs, acc, f, n);
        break;
    case RWKV_EPI_TANH_AMAX:
        ep->partial_val[tid] = rwkv_epi_range_tanh_amax(y, rs, acc, f, n);
        break;
    case RWKV_EPI_SIGMOID_NOBIAS_AMAX:
        ep->partial_val[tid] = rwkv_epi_range_sigmoid_nobias_amax(y, rs, acc, f, n);
        break;
    default:
        break;
    }
}

/* ==================== 1. W8A8 GEMV 커널 ==================== */
typedef struct {
    const uint8_t *w_packed;
    const uint8_t *x_q;
    int32_t *y_acc;
    int M;
    int K;
    rwkv_epilogue_t *epi;
} rwkv_gemv_i8_ctx_t;

static inline int rwkv_div_nt(int x, int nt) {
    if (__builtin_expect(nt == 4, 1)) return x >> 2;
    if (nt == 2) return x >> 1;
    if (nt == 1) return x;
    return x / nt;
}

/* Phase 4: Pure HVX K-split core for small-M W8A8 GEMV (w1/a1 M=96, num_mb < num_threads). */
static __attribute__((noinline)) void rwkv_gemv_i8_ksplit_core(
    const HVX_Vector * __restrict__ w_base,
    const uint32_t * __restrict__ x4,
    int32_t * __restrict__ dst_tid,
    int num_mb, int k_blocks, int k_start, int k_end
) {
    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;
    const uint64_t l2_init = ((uint64_t)4096 << 32) | ((uint64_t)4096 << 16) | 1ULL;
    const int k_len = k_end - k_start;
    const int k_unroll = k_len & ~3;
    const uint32_t *x_base = x4 + k_start;

    for (int mb = 0; mb < num_mb; ++mb) {
        const HVX_Vector *w_ptr = w_base + (size_t)mb * (size_t)k_blocks + (size_t)k_start;
        const HVX_Vector *w_end = w_ptr + (size_t)k_len;
        if ((w_ptr + 32) <= w_end) Q6_l2fetch_AP((void *)w_ptr, l2_init);
        else if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();

        int k = 0;
        for (; k < k_unroll; k += 4) {
            if ((k & 15) == 0 && (w_ptr + 32) < w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 32), l2_desc);
            }
            HVX_Vector vx0 = Q6_V_vsplat_R((int32_t)x_base[k + 0]);
            HVX_Vector vx1 = Q6_V_vsplat_R((int32_t)x_base[k + 1]);
            HVX_Vector vx2 = Q6_V_vsplat_R((int32_t)x_base[k + 2]);
            HVX_Vector vx3 = Q6_V_vsplat_R((int32_t)x_base[k + 3]);
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w_ptr[0], vx0);
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w_ptr[1], vx1);
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w_ptr[2], vx2);
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w_ptr[3], vx3);
            w_ptr += 4;
        }
        for (; k < k_len; ++k) {
            HVX_Vector vx = Q6_V_vsplat_R((int32_t)x_base[k]);
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, *w_ptr++, vx);
        }

        *(HVX_Vector *)(dst_tid + (mb << 5)) = Q6_Vw_vadd_VwVw(
            Q6_Vw_vadd_VwVw(acc0, acc1),
            Q6_Vw_vadd_VwVw(acc2, acc3)
        );
    }
}

static void rwkv_gemv_i8_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemv_i8_ctx_t *c = (const rwkv_gemv_i8_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int k_blocks = c->K >> 2;
    rwkv_epilogue_t *ep = c->epi;

    /* Phase 4: K-axis 4T balancing when num_mb < num_threads (e.g. w1/a1 M=96, 0.1B M=64) */
    if (num_threads > 1 && num_mb > 0 && num_mb < num_threads && num_mb <= 3 && k_blocks >= (num_threads << 2)) {
        const int k_start = rwkv_div_nt(k_blocks * tid, num_threads);
        const int k_end   = rwkv_div_nt(k_blocks * (tid + 1), num_threads);
        int32_t *dst_tid = g_ksplit_b1_buf + ((size_t)tid << 7); /* 4 * 32 ints = 512B per thread */
        rwkv_gemv_i8_ksplit_core(
            (const HVX_Vector *)c->w_packed, (const uint32_t *)c->x_q,
            dst_tid, num_mb, k_blocks, k_start, k_end
        );
        __atomic_fetch_add(&g_rwkv_pool.ksplit_done, 1, __ATOMIC_ACQ_REL);
        if (tid >= num_mb) {
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
            else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
            return;
        }
        while (__atomic_load_n(&g_rwkv_pool.ksplit_done, __ATOMIC_ACQUIRE) < num_threads) {}

        const int mb = tid;
        HVX_Vector sum = *(const HVX_Vector *)(g_ksplit_b1_buf + (mb << 5));
        for (int t = 1; t < num_threads; ++t) {
            sum = Q6_Vw_vadd_VwVw(sum, *(const HVX_Vector *)(g_ksplit_b1_buf + ((size_t)t << 7) + (mb << 5)));
        }
        int32_t *y = c->y_acc;
        if (__builtin_expect((y && (((uintptr_t)y & 127) == 0)), 1)) {
            *(HVX_Vector *)(y + (mb << 5)) = sum;
        } else {
            int32_t tmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = sum;
            memcpy(y + (mb << 5), tmp, 128);
        }
        if (ep && ep->mode != RWKV_EPI_NONE) {
            rwkv_apply_epilogue_range(ep, tid, mb << 5, (mb + 1) << 5, y);
        }
        return;
    }

    const int mb_start = rwkv_div_nt(num_mb * tid, num_threads);
    const int mb_end   = rwkv_div_nt(num_mb * (tid + 1), num_threads);
    if (mb_start >= mb_end) {
        if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
        else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        return;
    }

    const HVX_Vector *w_base = (const HVX_Vector *)c->w_packed;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * (size_t)k_blocks;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * (size_t)k_blocks;
    const uint32_t *x4 = (const uint32_t *)c->x_q;
    int32_t *y = c->y_acc;
    const int y_aligned = (y && (((uintptr_t)y & 127) == 0));

    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;
    const uint64_t l2_init = ((uint64_t)4096 << 32) | ((uint64_t)4096 << 16) | 1ULL;
    if ((w_ptr + 32) <= w_end) Q6_l2fetch_AP((void *)w_ptr, l2_init);
    else if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

    const int k_unroll = k_blocks & ~3;

    if (k_blocks <= 32 && (k_blocks & 3) == 0 && __builtin_expect(y_aligned, 1)) {
        /* Fast path for small-K LoRA up-projections (v2 K=64, w2/a2 K=96): branchless inner loop + 4KB lookahead */
        const uint64_t mb_bytes = (uint64_t)k_blocks * 128ULL;
        const uint64_t l2_mb = (mb_bytes << 32) | (mb_bytes << 16) | 1ULL;
        for (int mb = mb_start; mb < mb_end; ++mb) {
            if ((w_ptr + 32) < w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 32), l2_mb);
            }
            HVX_Vector acc0 = Q6_V_vzero();
            HVX_Vector acc1 = Q6_V_vzero();
            HVX_Vector acc2 = Q6_V_vzero();
            HVX_Vector acc3 = Q6_V_vzero();
            for (int k = 0; k < k_blocks; k += 4) {
                HVX_Vector vx0 = Q6_V_vsplat_R((int32_t)x4[k + 0]);
                HVX_Vector vx1 = Q6_V_vsplat_R((int32_t)x4[k + 1]);
                HVX_Vector vx2 = Q6_V_vsplat_R((int32_t)x4[k + 2]);
                HVX_Vector vx3 = Q6_V_vsplat_R((int32_t)x4[k + 3]);
                acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w_ptr[0], vx0);
                acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w_ptr[1], vx1);
                acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w_ptr[2], vx2);
                acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w_ptr[3], vx3);
                w_ptr += 4;
            }
            *(HVX_Vector *)(y + (mb << 5)) = Q6_Vw_vadd_VwVw(
                Q6_Vw_vadd_VwVw(acc0, acc1),
                Q6_Vw_vadd_VwVw(acc2, acc3)
            );
        }
    } else {
        for (int mb = mb_start; mb < mb_end; ++mb) {
            HVX_Vector acc0 = Q6_V_vzero();
            HVX_Vector acc1 = Q6_V_vzero();
            HVX_Vector acc2 = Q6_V_vzero();
            HVX_Vector acc3 = Q6_V_vzero();

            int k = 0;
            for (; k < k_unroll; k += 4) {
                if ((k & 15) == 0 && (w_ptr + 32) < w_end) {
                    Q6_l2fetch_AP((void *)(w_ptr + 32), l2_desc);
                }
                HVX_Vector vx0 = Q6_V_vsplat_R((int32_t)x4[k + 0]);
                HVX_Vector vx1 = Q6_V_vsplat_R((int32_t)x4[k + 1]);
                HVX_Vector vx2 = Q6_V_vsplat_R((int32_t)x4[k + 2]);
                HVX_Vector vx3 = Q6_V_vsplat_R((int32_t)x4[k + 3]);

                acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w_ptr[0], vx0);
                acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w_ptr[1], vx1);
                acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w_ptr[2], vx2);
                acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w_ptr[3], vx3);
                w_ptr += 4;
            }
            for (; k < k_blocks; ++k) {
                HVX_Vector vx = Q6_V_vsplat_R((int32_t)x4[k]);
                acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, *w_ptr++, vx);
            }

            HVX_Vector sum = Q6_Vw_vadd_VwVw(
                Q6_Vw_vadd_VwVw(acc0, acc1),
                Q6_Vw_vadd_VwVw(acc2, acc3)
            );

            if (__builtin_expect(y_aligned, 1)) {
                *(HVX_Vector *)(y + (mb << 5)) = sum;
            } else {
                int32_t tmp[32] __attribute__((aligned(128)));
                *(HVX_Vector *)tmp = sum;
                memcpy(y + (mb << 5), tmp, 128);
            }
        }
    }

    if (ep && ep->mode != RWKV_EPI_NONE) {
        rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, y);
    }
}

/* W8A8 GEMV with Per-Group-64 dynamic shift (used for Body-W8, Head-W8, LoRA-v1 when K % 64 == 0).
 * Zero weight format change; preserves full int8 precision across outlier groups in x_norm.
 * Overflow bound: |g_acc| <= 64*127*127 = 1.032M; K=8192 (128 groups) -> 132M << INT32_MAX. */
typedef struct {
    const uint8_t *w_packed;
    const uint8_t *x_q;
    const uint8_t *x_gshift;
    const int32_t *x_ground;
    int32_t *y_acc;
    int M;
    int K;
    rwkv_epilogue_t *epi;
} rwkv_gemv_i8_pg_ctx_t;

/* Phase 4: Pure HVX group-K-split core for small-M W8A8+PG64 GEMV (v1 B=1 M=64, 0.1B M=32). */
static __attribute__((noinline)) void rwkv_gemv_i8_pg64_ksplit_core(
    const HVX_Vector * __restrict__ w_base,
    const uint32_t * __restrict__ x4,
    const uint8_t * __restrict__ x_gshift,
    const int32_t * __restrict__ x_ground,
    int32_t * __restrict__ dst_tid,
    int num_mb, int k_blocks, int g_start, int g_end
) {
    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;
    const uint64_t l2_init = ((uint64_t)4096 << 32) | ((uint64_t)4096 << 16) | 1ULL;

    for (int mb = 0; mb < num_mb; ++mb) {
        const HVX_Vector *w_ptr = w_base + (size_t)mb * (size_t)k_blocks + ((size_t)g_start << 4);
        const HVX_Vector *w_end = w_base + (size_t)mb * (size_t)k_blocks + ((size_t)g_end << 4);
        if ((w_ptr + 32) <= w_end) Q6_l2fetch_AP((void *)w_ptr, l2_init);
        else if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

        HVX_Vector total_acc = Q6_V_vzero();
        for (int g = g_start; g < g_end; ++g) {
            if ((w_ptr + 32) < w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 32), l2_desc);
            }
            const uint32_t *xg = x4 + (g << 4);
            HVX_Vector acc0 = Q6_V_vzero();
            HVX_Vector acc1 = Q6_V_vzero();
            HVX_Vector acc2 = Q6_V_vzero();
            HVX_Vector acc3 = Q6_V_vzero();
            for (int k = 0; k < 16; k += 4) {
                HVX_Vector vx0 = Q6_V_vsplat_R((int32_t)xg[k + 0]);
                HVX_Vector vx1 = Q6_V_vsplat_R((int32_t)xg[k + 1]);
                HVX_Vector vx2 = Q6_V_vsplat_R((int32_t)xg[k + 2]);
                HVX_Vector vx3 = Q6_V_vsplat_R((int32_t)xg[k + 3]);
                acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w_ptr[0], vx0);
                acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w_ptr[1], vx1);
                acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w_ptr[2], vx2);
                acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w_ptr[3], vx3);
                w_ptr += 4;
            }
            HVX_Vector g_acc = Q6_Vw_vadd_VwVw(
                Q6_Vw_vadd_VwVw(acc0, acc1),
                Q6_Vw_vadd_VwVw(acc2, acc3)
            );
            g_acc = Q6_Vw_vadd_VwVw(g_acc, Q6_V_vsplat_R(x_ground[g]));
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, g_acc, (int)x_gshift[g]);
        }
        *(HVX_Vector *)(dst_tid + (mb << 5)) = total_acc;
    }
}

static void rwkv_gemv_i8_pg64_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemv_i8_pg_ctx_t *c = (const rwkv_gemv_i8_pg_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int k_blocks = c->K >> 2;
    const int num_groups = c->K >> 6; /* 16 k_blocks per group */
    rwkv_epilogue_t *ep = c->epi;

    /* Phase 4: Group-K-axis 4T balancing for small-M W8+PG64 (e.g. v1 B=1 M=64, 0.1B M=32) */
    if (num_threads > 1 && num_mb > 0 && num_mb < num_threads && num_mb <= 3 && num_groups >= num_threads) {
        const int g_start = rwkv_div_nt(num_groups * tid, num_threads);
        const int g_end   = rwkv_div_nt(num_groups * (tid + 1), num_threads);
        int32_t *dst_tid = g_ksplit_b1_buf + ((size_t)tid << 7);
        rwkv_gemv_i8_pg64_ksplit_core(
            (const HVX_Vector *)c->w_packed, (const uint32_t *)c->x_q,
            c->x_gshift, c->x_ground, dst_tid, num_mb, k_blocks, g_start, g_end
        );
        __atomic_fetch_add(&g_rwkv_pool.ksplit_done, 1, __ATOMIC_ACQ_REL);
        if (tid >= num_mb) {
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
            else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
            return;
        }
        while (__atomic_load_n(&g_rwkv_pool.ksplit_done, __ATOMIC_ACQUIRE) < num_threads) {}

        const int mb = tid;
        HVX_Vector sum = *(const HVX_Vector *)(g_ksplit_b1_buf + (mb << 5));
        for (int t = 1; t < num_threads; ++t) {
            sum = Q6_Vw_vadd_VwVw(sum, *(const HVX_Vector *)(g_ksplit_b1_buf + ((size_t)t << 7) + (mb << 5)));
        }
        int32_t *y = c->y_acc;
        if (__builtin_expect((y && (((uintptr_t)y & 127) == 0)), 1)) {
            *(HVX_Vector *)(y + (mb << 5)) = sum;
        } else {
            int32_t tmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = sum;
            memcpy(y + (mb << 5), tmp, 128);
        }
        if (ep && ep->mode != RWKV_EPI_NONE) {
            rwkv_apply_epilogue_range(ep, tid, mb << 5, (mb + 1) << 5, y);
        }
        return;
    }

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
        else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        return;
    }

    const HVX_Vector *w_base = (const HVX_Vector *)c->w_packed;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * (size_t)k_blocks;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * (size_t)k_blocks;
    const uint32_t *x4 = (const uint32_t *)c->x_q;
    const uint8_t *x_gshift = c->x_gshift;
    const int32_t *x_ground = c->x_ground;
    int32_t *y = c->y_acc;
    const int y_aligned = (y && (((uintptr_t)y & 127) == 0));

    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;
    const uint64_t l2_init = ((uint64_t)4096 << 32) | ((uint64_t)4096 << 16) | 1ULL;
    if ((w_ptr + 32) <= w_end) Q6_l2fetch_AP((void *)w_ptr, l2_init);
    else if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector total_acc = Q6_V_vzero();

        for (int g = 0; g < num_groups; ++g) {
            if ((w_ptr + 32) < w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 32), l2_desc);
            }
            const uint32_t *xg = x4 + (g << 4); /* 16 words = 64 bytes */
            HVX_Vector acc0 = Q6_V_vzero();
            HVX_Vector acc1 = Q6_V_vzero();
            HVX_Vector acc2 = Q6_V_vzero();
            HVX_Vector acc3 = Q6_V_vzero();
            for (int k = 0; k < 16; k += 4) {
                HVX_Vector vx0 = Q6_V_vsplat_R((int32_t)xg[k + 0]);
                HVX_Vector vx1 = Q6_V_vsplat_R((int32_t)xg[k + 1]);
                HVX_Vector vx2 = Q6_V_vsplat_R((int32_t)xg[k + 2]);
                HVX_Vector vx3 = Q6_V_vsplat_R((int32_t)xg[k + 3]);
                acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w_ptr[0], vx0);
                acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w_ptr[1], vx1);
                acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w_ptr[2], vx2);
                acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w_ptr[3], vx3);
                w_ptr += 4;
            }
            HVX_Vector g_acc = Q6_Vw_vadd_VwVw(
                Q6_Vw_vadd_VwVw(acc0, acc1),
                Q6_Vw_vadd_VwVw(acc2, acc3)
            );
            g_acc = Q6_Vw_vadd_VwVw(g_acc, Q6_V_vsplat_R(x_ground[g]));
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, g_acc, (int)x_gshift[g]);
        }

        if (__builtin_expect(y_aligned, 1)) {
            *(HVX_Vector *)(y + (mb << 5)) = total_acc;
        } else {
            int32_t tmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = total_acc;
            memcpy(y + (mb << 5), tmp, 128);
        }
    }

    if (ep && ep->mode != RWKV_EPI_NONE) {
        rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, y);
    }
}

/* ==================== 2. W4A8 (Group-64) 인터리브 GEMV 커널 ==================== */
typedef struct {
    const uint8_t *w4_buf;
    const uint8_t *x_q;
    const int32_t *x_gsum;
    int32_t *y_acc;
    int M;
    int K;
} rwkv_gemv_w4_ctx_t;

/*
 * 인터리브 레이아웃: [M/32, K/128, 17 * 128B]
 *   vec[0..7]   : 그룹 g0 (64입력) 4비트 니블 패킹 (lo=짝수4B, hi=홀수4B)
 *   vec[8..15]  : 그룹 g1 (64입력) 4비트 니블 패킹
 *   vec[16]     : 32개 출력 채널의 uint16 스케일 쌍 ((u_g1 << 16) | u_g0)
 */
static void rwkv_gemv_w4_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemv_w4_ctx_t *c = (const rwkv_gemv_w4_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7; /* K / 128 */

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) return;

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;
    const uint32_t *x4 = (const uint32_t *)c->x_q;
    const int32_t *x_gsum = c->x_gsum;
    int32_t *y = c->y_acc;
    const int y_aligned = (((uintptr_t)y & 127) == 0);

    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const int pf_ahead = g_w4_pf_ahead;
    const int pf_burst = (g_w4_pf_burst > 0) ? g_w4_pf_burst : 1;
    const int pf_mask  = pf_burst - 1;
    const int pf_vecs  = pf_ahead * 17;
    const int burst_vecs = pf_burst * 17;
    const uint64_t burst_bytes = (uint64_t)burst_vecs * 128ULL;
    const uint64_t l2_desc = (burst_bytes << 32) | (burst_bytes << 16) | 1ULL;

    if (pf_ahead > 0 && w_ptr < w_end) {
        int init_blks = (pf_ahead > 8) ? 8 : pf_ahead;
        uint64_t init_bytes = (uint64_t)init_blks * 17ULL * 128ULL;
        uint64_t init_desc = (init_bytes << 32) | (init_bytes << 16) | 1ULL;
        Q6_l2fetch_AP((void *)w_ptr, init_desc);
    }

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector total_acc = Q6_V_vzero();

        for (int gp = 0; gp < num_gp; ++gp) {
            if (pf_ahead > 0 && (gp & pf_mask) == 0 && (w_ptr + pf_vecs + burst_vecs) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + pf_vecs), l2_desc);
            }
            const uint32_t *xg = x4 + (gp << 5); /* 32 words = 128 bytes */

            /* Group g0 (64 inputs = 8 packed vectors) */
            HVX_Vector a0 = Q6_V_vzero();
            HVX_Vector a1 = Q6_V_vzero();
            for (int p = 0; p < 8; ++p) {
                HVX_Vector vp = w_ptr[p];
                HVX_Vector v_lo = Q6_V_vand_VV(vp, v_0f);
                HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, v_lo, (int32_t)xg[2 * p + 0]);
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, v_hi, (int32_t)xg[2 * p + 1]);
            }
            HVX_Vector g0_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(a0, a1),
                Q6_V_vsplat_R(x_gsum[2 * gp + 0])
            );

            /* Group g1 (64 inputs = 8 packed vectors) */
            HVX_Vector b0 = Q6_V_vzero();
            HVX_Vector b1 = Q6_V_vzero();
            for (int p = 0; p < 8; ++p) {
                HVX_Vector vp = w_ptr[8 + p];
                HVX_Vector v_lo = Q6_V_vand_VV(vp, v_0f);
                HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f);
                b0 = Q6_Vw_vrmpyacc_VwVubRb(b0, v_lo, (int32_t)xg[16 + 2 * p + 0]);
                b1 = Q6_Vw_vrmpyacc_VwVubRb(b1, v_hi, (int32_t)xg[16 + 2 * p + 1]);
            }
            HVX_Vector g1_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(b0, b1),
                Q6_V_vsplat_R(x_gsum[2 * gp + 1])
            );

            /* Paired uint16 sub-scale multiply-accumulate */
            HVX_Vector v_sc = w_ptr[16];
            total_acc = Q6_Vw_vmpyieacc_VwVwVuh(total_acc, g0_acc, v_sc);
            total_acc = Q6_Vw_vmpyieacc_VwVwVuh(total_acc, g1_acc, Q6_Vuw_vlsr_VuwR(v_sc, 16));

            w_ptr += 17;
        }

        if (y_aligned) {
            *(HVX_Vector *)(y + (mb << 5)) = total_acc;
        } else {
            int32_t tmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = total_acc;
            memcpy(y + (mb << 5), tmp, 128);
        }
    }
}

/* ==================== 3. W4A8 Per-Group-64 Dynamic Shift GEMV (i8 & u8) ====================
 * Multiply-then-shift HVX v66 accumulation:
 *   prod = Q6_Vw_vmpyie_VwVuh(g_acc, u_sc)   (|prod| <= 130560 * 255 = 33.29M << INT32_MAX)
 *   total_acc = Q6_Vw_vasracc_VwVwR(total_acc, prod + x_ground[g], x_gshift[g])
 * Preserves +8 bits of precision vs shift-then-multiply while keeping K<=8192 overflow-free:
 *   - i8: x_gshift[g] = e_g in [0..7],   worst-case |total_acc| <= 128*65024*255 = 2.122e9 < INT32_MAX
 *   - u8: x_gshift[g] = e_g+1 in [1..8], worst-case |total_acc| <= 128*65280*255 = 2.131e9 < INT32_MAX
 */
typedef struct {
    const uint8_t *w4_buf;
    const uint8_t *x_q;
    const int32_t *x_gsum;
    const uint8_t *x_gshift;
    const int32_t *x_ground;
    int32_t *y_acc;
    int M;
    int K;
    rwkv_epilogue_t *epi;
} rwkv_gemv_w4_pg_ctx_t;

/* Signed int8 input [-127..127] with per-group-64 right shift s_g in [0..7] */
static void rwkv_gemv_w4_pg64_i8_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemv_w4_pg_ctx_t *c = (const rwkv_gemv_w4_pg_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7;
    rwkv_epilogue_t *ep = c->epi;

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
        else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        return;
    }

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;
    const uint32_t *x4 = (const uint32_t *)c->x_q;
    const int32_t *x_gsum   = c->x_gsum;
    const uint8_t *x_gshift = c->x_gshift;
    const int32_t *x_ground = c->x_ground;
    int32_t *y = c->y_acc;
    const int y_aligned = (y && (((uintptr_t)y & 127) == 0));

    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const int pf_ahead = g_w4_pf_ahead;
    const int pf_burst = (g_w4_pf_burst > 0) ? g_w4_pf_burst : 1;
    const int pf_mask  = pf_burst - 1;
    const int pf_vecs  = pf_ahead * 17;
    const int burst_vecs = pf_burst * 17;
    const uint64_t burst_bytes = (uint64_t)burst_vecs * 128ULL;
    const uint64_t l2_desc = (burst_bytes << 32) | (burst_bytes << 16) | 1ULL;

    if (pf_ahead > 0 && w_ptr < w_end) {
        int init_blks = (pf_ahead > 8) ? 8 : pf_ahead;
        uint64_t init_bytes = (uint64_t)init_blks * 17ULL * 128ULL;
        uint64_t init_desc = (init_bytes << 32) | (init_bytes << 16) | 1ULL;
        Q6_l2fetch_AP((void *)w_ptr, init_desc);
    }

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector total_acc = Q6_V_vzero();

        for (int gp = 0; gp < num_gp; ++gp) {
            if (pf_ahead > 0 && (gp & pf_mask) == 0 && (w_ptr + pf_vecs + burst_vecs) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + pf_vecs), l2_desc);
            }
            const uint32_t *xg = x4 + (gp << 5);
            const int g0 = 2 * gp + 0;
            const int g1 = 2 * gp + 1;

            HVX_Vector vp0 = w_ptr[0];
            HVX_Vector a0 = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(vp0, v_0f), (int32_t)xg[0]);
            HVX_Vector a1 = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f), (int32_t)xg[1]);
            for (int p = 1; p < 8; ++p) {
                HVX_Vector vp = w_ptr[p];
                HVX_Vector v_lo = Q6_V_vand_VV(vp, v_0f);
                HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, v_lo, (int32_t)xg[2 * p + 0]);
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, v_hi, (int32_t)xg[2 * p + 1]);
            }
            HVX_Vector g0_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(a0, a1),
                Q6_V_vsplat_R(x_gsum[g0])
            );

            HVX_Vector vp8 = w_ptr[8];
            HVX_Vector b0 = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(vp8, v_0f), (int32_t)xg[16]);
            HVX_Vector b1 = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp8, 4), v_0f), (int32_t)xg[17]);
            for (int p = 1; p < 8; ++p) {
                HVX_Vector vp = w_ptr[8 + p];
                HVX_Vector v_lo = Q6_V_vand_VV(vp, v_0f);
                HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f);
                b0 = Q6_Vw_vrmpyacc_VwVubRb(b0, v_lo, (int32_t)xg[16 + 2 * p + 0]);
                b1 = Q6_Vw_vrmpyacc_VwVubRb(b1, v_hi, (int32_t)xg[16 + 2 * p + 1]);
            }
            HVX_Vector g1_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(b0, b1),
                Q6_V_vsplat_R(x_gsum[g1])
            );

            HVX_Vector v_sc = w_ptr[16];
            HVX_Vector p0 = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(g0_acc, v_sc), Q6_V_vsplat_R(x_ground[g0]));
            HVX_Vector p1 = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(g1_acc, Q6_Vuw_vlsr_VuwR(v_sc, 16)), Q6_V_vsplat_R(x_ground[g1]));
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, p0, (int)x_gshift[g0]);
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, p1, (int)x_gshift[g1]);

            w_ptr += 17;
        }

        if (__builtin_expect(y_aligned, 1)) {
            *(HVX_Vector *)(y + (mb << 5)) = total_acc;
        } else {
            int32_t tmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = total_acc;
            memcpy(y + (mb << 5), tmp, 128);
        }
    }

    if (ep && ep->mode != RWKV_EPI_NONE) {
        rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, y);
    }
}

/* Unsigned uint8 input [0..255] (ffn_v SqReLU) with per-group-64 shift s_g = e_g + 1 in [1..8].
 * Caller multiplies dequant factor by 2.0f to compensate for the +1 base right shift. */
static void rwkv_gemv_w4_pg64_u8_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemv_w4_pg_ctx_t *c = (const rwkv_gemv_w4_pg_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7;
    rwkv_epilogue_t *ep = c->epi;

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
        else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        return;
    }

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;
    const uint32_t *x4 = (const uint32_t *)c->x_q;
    const int32_t *x_gsum   = c->x_gsum;
    const uint8_t *x_gshift = c->x_gshift;
    const int32_t *x_ground = c->x_ground;
    int32_t *y = c->y_acc;
    const int y_aligned = (y && (((uintptr_t)y & 127) == 0));

    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const int pf_ahead = g_w4_pf_ahead;
    const int pf_burst = (g_w4_pf_burst > 0) ? g_w4_pf_burst : 1;
    const int pf_mask  = pf_burst - 1;
    const int pf_vecs  = pf_ahead * 17;
    const int burst_vecs = pf_burst * 17;
    const uint64_t burst_bytes = (uint64_t)burst_vecs * 128ULL;
    const uint64_t l2_desc = (burst_bytes << 32) | (burst_bytes << 16) | 1ULL;

    if (pf_ahead > 0 && w_ptr < w_end) {
        int init_blks = (pf_ahead > 8) ? 8 : pf_ahead;
        uint64_t init_bytes = (uint64_t)init_blks * 17ULL * 128ULL;
        uint64_t init_desc = (init_bytes << 32) | (init_bytes << 16) | 1ULL;
        Q6_l2fetch_AP((void *)w_ptr, init_desc);
    }

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector total_acc = Q6_V_vzero();

        for (int gp = 0; gp < num_gp; ++gp) {
            if (pf_ahead > 0 && (gp & pf_mask) == 0 && (w_ptr + pf_vecs + burst_vecs) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + pf_vecs), l2_desc);
            }
            const uint32_t *xg = x4 + (gp << 5);
            const int g0 = 2 * gp + 0;
            const int g1 = 2 * gp + 1;

            HVX_Vector vp0 = w_ptr[0];
            HVX_Vector a0 = Q6_Vuw_vrmpy_VubRub(Q6_V_vand_VV(vp0, v_0f), (int32_t)xg[0]);
            HVX_Vector a1 = Q6_Vuw_vrmpy_VubRub(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f), (int32_t)xg[1]);
            for (int p = 1; p < 8; ++p) {
                HVX_Vector vp = w_ptr[p];
                HVX_Vector v_lo = Q6_V_vand_VV(vp, v_0f);
                HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f);
                a0 = Q6_Vuw_vrmpyacc_VuwVubRub(a0, v_lo, (int32_t)xg[2 * p + 0]);
                a1 = Q6_Vuw_vrmpyacc_VuwVubRub(a1, v_hi, (int32_t)xg[2 * p + 1]);
            }
            HVX_Vector g0_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(a0, a1),
                Q6_V_vsplat_R(x_gsum[g0])
            );

            HVX_Vector vp8 = w_ptr[8];
            HVX_Vector b0 = Q6_Vuw_vrmpy_VubRub(Q6_V_vand_VV(vp8, v_0f), (int32_t)xg[16]);
            HVX_Vector b1 = Q6_Vuw_vrmpy_VubRub(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp8, 4), v_0f), (int32_t)xg[17]);
            for (int p = 1; p < 8; ++p) {
                HVX_Vector vp = w_ptr[8 + p];
                HVX_Vector v_lo = Q6_V_vand_VV(vp, v_0f);
                HVX_Vector v_hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f);
                b0 = Q6_Vuw_vrmpyacc_VuwVubRub(b0, v_lo, (int32_t)xg[16 + 2 * p + 0]);
                b1 = Q6_Vuw_vrmpyacc_VuwVubRub(b1, v_hi, (int32_t)xg[16 + 2 * p + 1]);
            }
            HVX_Vector g1_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(b0, b1),
                Q6_V_vsplat_R(x_gsum[g1])
            );

            HVX_Vector v_sc = w_ptr[16];
            HVX_Vector p0 = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(g0_acc, v_sc), Q6_V_vsplat_R(x_ground[g0]));
            HVX_Vector p1 = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(g1_acc, Q6_Vuw_vlsr_VuwR(v_sc, 16)), Q6_V_vsplat_R(x_ground[g1]));
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, p0, (int)x_gshift[g0]);
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, p1, (int)x_gshift[g1]);

            w_ptr += 17;
        }

        if (__builtin_expect(y_aligned, 1)) {
            *(HVX_Vector *)(y + (mb << 5)) = total_acc;
        } else {
            int32_t tmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = total_acc;
            memcpy(y + (mb << 5), tmp, 128);
        }
    }

    if (ep && ep->mode != RWKV_EPI_NONE) {
        rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, y);
    }
}

/* ==================== 3b. W4NF4 (C1f: NF4 vlut32 + u8 + 8b ZP) GEMV ====================
 * Layout: [M/32, K/128, 17 * 128B] (4.25 bpp, identical stride to W4G64).
 *   vec[0..7]  : group g0 4-bit NF4 indices q in [0..15]
 *   vec[8..15] : group g1 4-bit NF4 indices q in [0..15]
 *   vec[16]    : 32 x uint32_t: (z1 << 24) | (u1 << 16) | (z0 << 8) | u0
 *                where u in [0..255], z in [0..255] (= 128 + z_i8).
 * Static .rodata 128B-aligned table avoids hexagon-clang -O3 stack memd/vmem packet aliasing.
 * Overflow bounds (|NF4_U8[q] - z| <= 255, u <= 255):
 *   - i8: |prod| <= 528.5M < INT32_MAX; K<=8192 base_shift=5 (max 2.114e9), K<=16384 base_shift=6
 *   - u8: |prod| <= 1061.2M < INT32_MAX; K<=8192 base_shift=6 (max 2.122e9), K<=16384 base_shift=7
 */
static const uint8_t RWKV_NF4_U8[16] = {
      1,  40,  61,  78,  92, 105, 116, 128,
    138, 148, 159, 171, 184, 199, 220, 255
};

static const uint8_t RWKV_NF4_VLUT32_VEC[128] __attribute__((aligned(128))) = {
      1,  1,  40, 40,  61, 61,  78, 78,  92, 92, 105,105, 116,116, 128,128,
    138,138, 148,148, 159,159, 171,171, 184,184, 199,199, 220,220, 255,255,
      0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,
      0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,
      1,  1,  40, 40,  61, 61,  78, 78,  92, 92, 105,105, 116,116, 128,128,
    138,138, 148,148, 159,159, 171,171, 184,184, 199,199, 220,220, 255,255,
      0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,
      0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0,   0,  0
};

static void rwkv_gemv_w4nf4_pg64_i8_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemv_w4_pg_ctx_t *c = (const rwkv_gemv_w4_pg_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7;
    rwkv_epilogue_t *ep = c->epi;

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
        else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        return;
    }

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;
    const uint32_t *x4 = (const uint32_t *)c->x_q;
    const int32_t *x_gsum1  = c->x_gsum;
    const uint8_t *x_gshift = c->x_gshift;
    const int32_t *x_ground = c->x_ground;
    int32_t *y = c->y_acc;
    const int y_aligned = (y && (((uintptr_t)y & 127) == 0));

    const HVX_Vector v_0f  = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_ff  = Q6_V_vsplat_R(0x000000FF);
    const HVX_Vector v_lut = *(const HVX_Vector *)RWKV_NF4_VLUT32_VEC;

    const int pf_ahead = g_w4_pf_ahead;
    const int pf_burst = (g_w4_pf_burst > 0) ? g_w4_pf_burst : 1;
    const int pf_mask  = pf_burst - 1;
    const int pf_vecs  = pf_ahead * 17;
    const int burst_vecs = pf_burst * 17;
    const uint64_t burst_bytes = (uint64_t)burst_vecs * 128ULL;
    const uint64_t l2_desc = (burst_bytes << 32) | (burst_bytes << 16) | 1ULL;

    if (pf_ahead > 0 && w_ptr < w_end) {
        int init_blks = (pf_ahead > 8) ? 8 : pf_ahead;
        uint64_t init_bytes = (uint64_t)init_blks * 17ULL * 128ULL;
        uint64_t init_desc = (init_bytes << 32) | (init_bytes << 16) | 1ULL;
        Q6_l2fetch_AP((void *)w_ptr, init_desc);
    }

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector total_acc = Q6_V_vzero();

        for (int gp = 0; gp < num_gp; ++gp) {
            if (pf_ahead > 0 && (gp & pf_mask) == 0 && (w_ptr + pf_vecs + burst_vecs) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + pf_vecs), l2_desc);
            }
            const uint32_t *xg = x4 + (gp << 5);
            const int g0 = 2 * gp + 0;
            const int g1 = 2 * gp + 1;

            HVX_Vector vp0 = w_ptr[0];
            HVX_Vector w0_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp0, v_0f), v_lut, 0);
            HVX_Vector w0_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f), v_lut, 0);
            HVX_Vector a0 = Q6_Vw_vrmpy_VubRb(w0_lo, (int32_t)xg[0]);
            HVX_Vector a1 = Q6_Vw_vrmpy_VubRb(w0_hi, (int32_t)xg[1]);
            for (int p = 1; p < 8; ++p) {
                HVX_Vector vp = w_ptr[p];
                HVX_Vector v_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp, v_0f), v_lut, 0);
                HVX_Vector v_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_lut, 0);
                a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, v_lo, (int32_t)xg[2 * p + 0]);
                a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, v_hi, (int32_t)xg[2 * p + 1]);
            }

            HVX_Vector vp8 = w_ptr[8];
            HVX_Vector w8_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp8, v_0f), v_lut, 0);
            HVX_Vector w8_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp8, 4), v_0f), v_lut, 0);
            HVX_Vector b0 = Q6_Vw_vrmpy_VubRb(w8_lo, (int32_t)xg[16]);
            HVX_Vector b1 = Q6_Vw_vrmpy_VubRb(w8_hi, (int32_t)xg[17]);
            for (int p = 1; p < 8; ++p) {
                HVX_Vector vp = w_ptr[8 + p];
                HVX_Vector v_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp, v_0f), v_lut, 0);
                HVX_Vector v_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_lut, 0);
                b0 = Q6_Vw_vrmpyacc_VwVubRb(b0, v_lo, (int32_t)xg[16 + 2 * p + 0]);
                b1 = Q6_Vw_vrmpyacc_VwVubRb(b1, v_hi, (int32_t)xg[16 + 2 * p + 1]);
            }

            HVX_Vector v_meta = w_ptr[16];
            HVX_Vector v_u0 = Q6_V_vand_VV(v_meta, v_ff);
            HVX_Vector v_z0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_meta, 8), v_ff);
            HVX_Vector v_u1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_meta, 16), v_ff);
            HVX_Vector v_z1 = Q6_Vuw_vlsr_VuwR(v_meta, 24);

            HVX_Vector g0_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(a0, a1),
                Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(x_gsum1[g0]), v_z0)
            );
            HVX_Vector g1_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(b0, b1),
                Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(x_gsum1[g1]), v_z1)
            );

            HVX_Vector p0 = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(g0_acc, v_u0), Q6_V_vsplat_R(x_ground[g0]));
            HVX_Vector p1 = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(g1_acc, v_u1), Q6_V_vsplat_R(x_ground[g1]));
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, p0, (int)x_gshift[g0]);
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, p1, (int)x_gshift[g1]);

            w_ptr += 17;
        }

        if (__builtin_expect(y_aligned, 1)) {
            *(HVX_Vector *)(y + (mb << 5)) = total_acc;
        } else {
            int32_t tmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = total_acc;
            memcpy(y + (mb << 5), tmp, 128);
        }
    }

    if (ep && ep->mode != RWKV_EPI_NONE) {
        rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, y);
    }
}

static void rwkv_gemv_w4nf4_pg64_u8_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemv_w4_pg_ctx_t *c = (const rwkv_gemv_w4_pg_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7;
    rwkv_epilogue_t *ep = c->epi;

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
        else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        return;
    }

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;
    const uint32_t *x4 = (const uint32_t *)c->x_q;
    const int32_t *x_gsum1  = c->x_gsum;
    const uint8_t *x_gshift = c->x_gshift;
    const int32_t *x_ground = c->x_ground;
    int32_t *y = c->y_acc;
    const int y_aligned = (y && (((uintptr_t)y & 127) == 0));

    const HVX_Vector v_0f  = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_ff  = Q6_V_vsplat_R(0x000000FF);
    const HVX_Vector v_lut = *(const HVX_Vector *)RWKV_NF4_VLUT32_VEC;

    const int pf_ahead = g_w4_pf_ahead;
    const int pf_burst = (g_w4_pf_burst > 0) ? g_w4_pf_burst : 1;
    const int pf_mask  = pf_burst - 1;
    const int pf_vecs  = pf_ahead * 17;
    const int burst_vecs = pf_burst * 17;
    const uint64_t burst_bytes = (uint64_t)burst_vecs * 128ULL;
    const uint64_t l2_desc = (burst_bytes << 32) | (burst_bytes << 16) | 1ULL;

    if (pf_ahead > 0 && w_ptr < w_end) {
        int init_blks = (pf_ahead > 8) ? 8 : pf_ahead;
        uint64_t init_bytes = (uint64_t)init_blks * 17ULL * 128ULL;
        uint64_t init_desc = (init_bytes << 32) | (init_bytes << 16) | 1ULL;
        Q6_l2fetch_AP((void *)w_ptr, init_desc);
    }

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector total_acc = Q6_V_vzero();

        for (int gp = 0; gp < num_gp; ++gp) {
            if (pf_ahead > 0 && (gp & pf_mask) == 0 && (w_ptr + pf_vecs + burst_vecs) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + pf_vecs), l2_desc);
            }
            const uint32_t *xg = x4 + (gp << 5);
            const int g0 = 2 * gp + 0;
            const int g1 = 2 * gp + 1;

            HVX_Vector vp0 = w_ptr[0];
            HVX_Vector w0_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp0, v_0f), v_lut, 0);
            HVX_Vector w0_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp0, 4), v_0f), v_lut, 0);
            HVX_Vector a0 = Q6_Vuw_vrmpy_VubRub(w0_lo, (int32_t)xg[0]);
            HVX_Vector a1 = Q6_Vuw_vrmpy_VubRub(w0_hi, (int32_t)xg[1]);
            for (int p = 1; p < 8; ++p) {
                HVX_Vector vp = w_ptr[p];
                HVX_Vector v_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp, v_0f), v_lut, 0);
                HVX_Vector v_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_lut, 0);
                a0 = Q6_Vuw_vrmpyacc_VuwVubRub(a0, v_lo, (int32_t)xg[2 * p + 0]);
                a1 = Q6_Vuw_vrmpyacc_VuwVubRub(a1, v_hi, (int32_t)xg[2 * p + 1]);
            }

            HVX_Vector vp8 = w_ptr[8];
            HVX_Vector w8_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp8, v_0f), v_lut, 0);
            HVX_Vector w8_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp8, 4), v_0f), v_lut, 0);
            HVX_Vector b0 = Q6_Vuw_vrmpy_VubRub(w8_lo, (int32_t)xg[16]);
            HVX_Vector b1 = Q6_Vuw_vrmpy_VubRub(w8_hi, (int32_t)xg[17]);
            for (int p = 1; p < 8; ++p) {
                HVX_Vector vp = w_ptr[8 + p];
                HVX_Vector v_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp, v_0f), v_lut, 0);
                HVX_Vector v_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_lut, 0);
                b0 = Q6_Vuw_vrmpyacc_VuwVubRub(b0, v_lo, (int32_t)xg[16 + 2 * p + 0]);
                b1 = Q6_Vuw_vrmpyacc_VuwVubRub(b1, v_hi, (int32_t)xg[16 + 2 * p + 1]);
            }

            HVX_Vector v_meta = w_ptr[16];
            HVX_Vector v_u0 = Q6_V_vand_VV(v_meta, v_ff);
            HVX_Vector v_z0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_meta, 8), v_ff);
            HVX_Vector v_u1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_meta, 16), v_ff);
            HVX_Vector v_z1 = Q6_Vuw_vlsr_VuwR(v_meta, 24);

            HVX_Vector g0_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(a0, a1),
                Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(x_gsum1[g0]), v_z0)
            );
            HVX_Vector g1_acc = Q6_Vw_vsub_VwVw(
                Q6_Vw_vadd_VwVw(b0, b1),
                Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(x_gsum1[g1]), v_z1)
            );

            HVX_Vector p0 = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(g0_acc, v_u0), Q6_V_vsplat_R(x_ground[g0]));
            HVX_Vector p1 = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(g1_acc, v_u1), Q6_V_vsplat_R(x_ground[g1]));
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, p0, (int)x_gshift[g0]);
            total_acc = Q6_Vw_vasracc_VwVwR(total_acc, p1, (int)x_gshift[g1]);

            w_ptr += 17;
        }

        if (__builtin_expect(y_aligned, 1)) {
            *(HVX_Vector *)(y + (mb << 5)) = total_acc;
        } else {
            int32_t tmp[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp = total_acc;
            memcpy(y + (mb << 5), tmp, 128);
        }
    }

    if (ep && ep->mode != RWKV_EPI_NONE) {
        rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, y);
    }
}

/* ==================== 3c. Phase 3 Multi-Token Batch Prefill GEMM (W4NF4 & W8-LoRA, B=4 / B=8) ====================
 * Two-Phase Same-Thread Fused Worker pattern (zero calls / zero FP32 inside mb/gp loops, zero vmem(r29) spills).
 * Interleaved x_pack[k4 * B + b] and per-group rwkv_pg_meta_b8_t eliminate pointer chasing and L1D set aliasing
 * across tokens, achieving 0 vector spills AND 0 scalar stack spills inside loop1/loop0.
 * All y_acc[b] pointers MUST be 128B-aligned (guaranteed by state_buf layout and selftest).
 */
typedef struct {
    int32_t gsum[8];
    int32_t ground[8];
    uint8_t gshift[8];
} rwkv_pg_meta_b8_t; /* 72 bytes per group */

typedef struct {
    const uint8_t *w4_buf;
    const uint32_t *x_pack;            /* [K/4 * B] contiguous interleaved 4-byte packed activations */
    const rwkv_pg_meta_b8_t *m_pack;   /* [K/64] per-group (gsum, ground, gshift) for up to 8 tokens */
    int32_t *y_acc[8];
    int M;
    int K;
    rwkv_epilogue_t *epi[8];
} rwkv_gemm_w4_pg_b_ctx_t;

typedef struct {
    const uint8_t *w_packed;
    const uint32_t *x_pack;            /* [K/4 * B] contiguous interleaved 4-byte packed activations */
    int32_t *y_acc[8];
    int M;
    int K;
    rwkv_epilogue_t *epi[8];
} rwkv_gemm_i8_b_ctx_t;

static void rwkv_gemm_w4nf4_pg64_i8_b4_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemm_w4_pg_b_ctx_t *c = (const rwkv_gemm_w4_pg_b_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7;

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        for (int b = 0; b < 4; ++b) {
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
            else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        }
        return;
    }

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;

    const HVX_Vector v_0f  = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_ff  = Q6_V_vsplat_R(0x000000FF);
    const HVX_Vector v_lut = *(const HVX_Vector *)RWKV_NF4_VLUT32_VEC;
    const uint64_t l2_desc = (2176ULL << 32) | (2176ULL << 16) | 1ULL;
    if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector tot0 = Q6_V_vzero();
        HVX_Vector tot1 = Q6_V_vzero();
        HVX_Vector tot2 = Q6_V_vzero();
        HVX_Vector tot3 = Q6_V_vzero();
        const uint32_t *xp = c->x_pack;
        const rwkv_pg_meta_b8_t *mp = c->m_pack;

        for (int gp = 0; gp < num_gp; ++gp) {
            if ((w_ptr + 34) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 17), l2_desc);
            }
            #pragma clang loop unroll(disable)
            for (int gl = 0; gl < 2; ++gl) {
                const HVX_Vector *wp = w_ptr + (gl << 3);
                HVX_Vector a0 = Q6_V_vzero();
                HVX_Vector a1 = Q6_V_vzero();
                HVX_Vector a2 = Q6_V_vzero();
                HVX_Vector a3 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int p = 0; p < 8; ++p) {
                    HVX_Vector vp = wp[p];
                    HVX_Vector w_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp, v_0f), v_lut, 0);
                    HVX_Vector w_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_lut, 0);
                    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w_lo, (int32_t)xp[0]);
                    a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w_lo, (int32_t)xp[1]);
                    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w_lo, (int32_t)xp[2]);
                    a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w_lo, (int32_t)xp[3]);
                    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w_hi, (int32_t)xp[4]);
                    a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w_hi, (int32_t)xp[5]);
                    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w_hi, (int32_t)xp[6]);
                    a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w_hi, (int32_t)xp[7]);
                    xp += 8;
                }
                HVX_Vector v_m = w_ptr[16];
                if (gl) v_m = Q6_Vuw_vlsr_VuwR(v_m, 16);
                HVX_Vector v_u = Q6_V_vand_VV(v_m, v_ff);
                HVX_Vector v_z = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_m, 8), v_ff);
                a0 = Q6_Vw_vsub_VwVw(a0, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[0]), v_z));
                tot0 = Q6_Vw_vasracc_VwVwR(tot0, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a0, v_u), Q6_V_vsplat_R(mp->ground[0])), (int)mp->gshift[0]);
                a1 = Q6_Vw_vsub_VwVw(a1, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[1]), v_z));
                tot1 = Q6_Vw_vasracc_VwVwR(tot1, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a1, v_u), Q6_V_vsplat_R(mp->ground[1])), (int)mp->gshift[1]);
                a2 = Q6_Vw_vsub_VwVw(a2, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[2]), v_z));
                tot2 = Q6_Vw_vasracc_VwVwR(tot2, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a2, v_u), Q6_V_vsplat_R(mp->ground[2])), (int)mp->gshift[2]);
                a3 = Q6_Vw_vsub_VwVw(a3, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[3]), v_z));
                tot3 = Q6_Vw_vasracc_VwVwR(tot3, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a3, v_u), Q6_V_vsplat_R(mp->ground[3])), (int)mp->gshift[3]);
                mp++;
            }
            w_ptr += 17;
        }

        const int mo = mb << 5;
        *(HVX_Vector *)(c->y_acc[0] + mo) = tot0;
        *(HVX_Vector *)(c->y_acc[1] + mo) = tot1;
        *(HVX_Vector *)(c->y_acc[2] + mo) = tot2;
        *(HVX_Vector *)(c->y_acc[3] + mo) = tot3;
    }

    for (int b = 0; b < 4; ++b) {
        rwkv_epilogue_t *ep = c->epi[b];
        if (ep && ep->mode != RWKV_EPI_NONE) {
            rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, c->y_acc[b]);
        }
    }
}

static void rwkv_gemm_w4nf4_pg64_u8_b4_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemm_w4_pg_b_ctx_t *c = (const rwkv_gemm_w4_pg_b_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7;

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        for (int b = 0; b < 4; ++b) {
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
            else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        }
        return;
    }

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;

    const HVX_Vector v_0f  = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_ff  = Q6_V_vsplat_R(0x000000FF);
    const HVX_Vector v_lut = *(const HVX_Vector *)RWKV_NF4_VLUT32_VEC;
    const uint64_t l2_desc = (2176ULL << 32) | (2176ULL << 16) | 1ULL;
    if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector tot0 = Q6_V_vzero();
        HVX_Vector tot1 = Q6_V_vzero();
        HVX_Vector tot2 = Q6_V_vzero();
        HVX_Vector tot3 = Q6_V_vzero();
        const uint32_t *xp = c->x_pack;
        const rwkv_pg_meta_b8_t *mp = c->m_pack;

        for (int gp = 0; gp < num_gp; ++gp) {
            if ((w_ptr + 34) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 17), l2_desc);
            }
            #pragma clang loop unroll(disable)
            for (int gl = 0; gl < 2; ++gl) {
                const HVX_Vector *wp = w_ptr + (gl << 3);
                HVX_Vector a0 = Q6_V_vzero();
                HVX_Vector a1 = Q6_V_vzero();
                HVX_Vector a2 = Q6_V_vzero();
                HVX_Vector a3 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int p = 0; p < 8; ++p) {
                    HVX_Vector vp = wp[p];
                    HVX_Vector w_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp, v_0f), v_lut, 0);
                    HVX_Vector w_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_lut, 0);
                    a0 = Q6_Vuw_vrmpyacc_VuwVubRub(a0, w_lo, (int32_t)xp[0]);
                    a1 = Q6_Vuw_vrmpyacc_VuwVubRub(a1, w_lo, (int32_t)xp[1]);
                    a2 = Q6_Vuw_vrmpyacc_VuwVubRub(a2, w_lo, (int32_t)xp[2]);
                    a3 = Q6_Vuw_vrmpyacc_VuwVubRub(a3, w_lo, (int32_t)xp[3]);
                    a0 = Q6_Vuw_vrmpyacc_VuwVubRub(a0, w_hi, (int32_t)xp[4]);
                    a1 = Q6_Vuw_vrmpyacc_VuwVubRub(a1, w_hi, (int32_t)xp[5]);
                    a2 = Q6_Vuw_vrmpyacc_VuwVubRub(a2, w_hi, (int32_t)xp[6]);
                    a3 = Q6_Vuw_vrmpyacc_VuwVubRub(a3, w_hi, (int32_t)xp[7]);
                    xp += 8;
                }
                HVX_Vector v_m = w_ptr[16];
                if (gl) v_m = Q6_Vuw_vlsr_VuwR(v_m, 16);
                HVX_Vector v_u = Q6_V_vand_VV(v_m, v_ff);
                HVX_Vector v_z = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_m, 8), v_ff);
                a0 = Q6_Vw_vsub_VwVw(a0, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[0]), v_z));
                tot0 = Q6_Vw_vasracc_VwVwR(tot0, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a0, v_u), Q6_V_vsplat_R(mp->ground[0])), (int)mp->gshift[0]);
                a1 = Q6_Vw_vsub_VwVw(a1, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[1]), v_z));
                tot1 = Q6_Vw_vasracc_VwVwR(tot1, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a1, v_u), Q6_V_vsplat_R(mp->ground[1])), (int)mp->gshift[1]);
                a2 = Q6_Vw_vsub_VwVw(a2, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[2]), v_z));
                tot2 = Q6_Vw_vasracc_VwVwR(tot2, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a2, v_u), Q6_V_vsplat_R(mp->ground[2])), (int)mp->gshift[2]);
                a3 = Q6_Vw_vsub_VwVw(a3, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[3]), v_z));
                tot3 = Q6_Vw_vasracc_VwVwR(tot3, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a3, v_u), Q6_V_vsplat_R(mp->ground[3])), (int)mp->gshift[3]);
                mp++;
            }
            w_ptr += 17;
        }

        const int mo = mb << 5;
        *(HVX_Vector *)(c->y_acc[0] + mo) = tot0;
        *(HVX_Vector *)(c->y_acc[1] + mo) = tot1;
        *(HVX_Vector *)(c->y_acc[2] + mo) = tot2;
        *(HVX_Vector *)(c->y_acc[3] + mo) = tot3;
    }

    for (int b = 0; b < 4; ++b) {
        rwkv_epilogue_t *ep = c->epi[b];
        if (ep && ep->mode != RWKV_EPI_NONE) {
            rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, c->y_acc[b]);
        }
    }
}

static void rwkv_gemm_w4nf4_pg64_i8_b8_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemm_w4_pg_b_ctx_t *c = (const rwkv_gemm_w4_pg_b_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7;

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        for (int b = 0; b < 8; ++b) {
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
            else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        }
        return;
    }

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;

    const HVX_Vector v_0f  = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_lut = *(const HVX_Vector *)RWKV_NF4_VLUT32_VEC;
    const uint64_t l2_desc = (2176ULL << 32) | (2176ULL << 16) | 1ULL;
    if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector tot0 = Q6_V_vzero();
        HVX_Vector tot1 = Q6_V_vzero();
        HVX_Vector tot2 = Q6_V_vzero();
        HVX_Vector tot3 = Q6_V_vzero();
        HVX_Vector tot4 = Q6_V_vzero();
        HVX_Vector tot5 = Q6_V_vzero();
        HVX_Vector tot6 = Q6_V_vzero();
        HVX_Vector tot7 = Q6_V_vzero();
        const uint32_t *xp = c->x_pack;
        const rwkv_pg_meta_b8_t *mp = c->m_pack;

        for (int gp = 0; gp < num_gp; ++gp) {
            if ((w_ptr + 34) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 17), l2_desc);
            }
            #pragma clang loop unroll(disable)
            for (int gl = 0; gl < 2; ++gl) {
                const HVX_Vector *wp = w_ptr + (gl << 3);
                HVX_Vector a0 = Q6_V_vzero();
                HVX_Vector a1 = Q6_V_vzero();
                HVX_Vector a2 = Q6_V_vzero();
                HVX_Vector a3 = Q6_V_vzero();
                HVX_Vector a4 = Q6_V_vzero();
                HVX_Vector a5 = Q6_V_vzero();
                HVX_Vector a6 = Q6_V_vzero();
                HVX_Vector a7 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int p = 0; p < 8; ++p) {
                    HVX_Vector vp = wp[p];
                    HVX_Vector w_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp, v_0f), v_lut, 0);
                    HVX_Vector w_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_lut, 0);
                    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w_lo, (int32_t)xp[0]);
                    a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w_lo, (int32_t)xp[1]);
                    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w_lo, (int32_t)xp[2]);
                    a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w_lo, (int32_t)xp[3]);
                    a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, w_lo, (int32_t)xp[4]);
                    a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, w_lo, (int32_t)xp[5]);
                    a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, w_lo, (int32_t)xp[6]);
                    a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, w_lo, (int32_t)xp[7]);
                    a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w_hi, (int32_t)xp[8]);
                    a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w_hi, (int32_t)xp[9]);
                    a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w_hi, (int32_t)xp[10]);
                    a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w_hi, (int32_t)xp[11]);
                    a4 = Q6_Vw_vrmpyacc_VwVubRb(a4, w_hi, (int32_t)xp[12]);
                    a5 = Q6_Vw_vrmpyacc_VwVubRb(a5, w_hi, (int32_t)xp[13]);
                    a6 = Q6_Vw_vrmpyacc_VwVubRb(a6, w_hi, (int32_t)xp[14]);
                    a7 = Q6_Vw_vrmpyacc_VwVubRb(a7, w_hi, (int32_t)xp[15]);
                    xp += 16;
                }
                HVX_Vector v_ff = Q6_V_vsplat_R(0x000000FF);
                HVX_Vector v_m = w_ptr[16];
                if (gl) v_m = Q6_Vuw_vlsr_VuwR(v_m, 16);
                HVX_Vector v_u = Q6_V_vand_VV(v_m, v_ff);
                HVX_Vector v_z = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_m, 8), v_ff);
                a0 = Q6_Vw_vsub_VwVw(a0, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[0]), v_z));
                tot0 = Q6_Vw_vasracc_VwVwR(tot0, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a0, v_u), Q6_V_vsplat_R(mp->ground[0])), (int)mp->gshift[0]);
                a1 = Q6_Vw_vsub_VwVw(a1, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[1]), v_z));
                tot1 = Q6_Vw_vasracc_VwVwR(tot1, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a1, v_u), Q6_V_vsplat_R(mp->ground[1])), (int)mp->gshift[1]);
                a2 = Q6_Vw_vsub_VwVw(a2, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[2]), v_z));
                tot2 = Q6_Vw_vasracc_VwVwR(tot2, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a2, v_u), Q6_V_vsplat_R(mp->ground[2])), (int)mp->gshift[2]);
                a3 = Q6_Vw_vsub_VwVw(a3, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[3]), v_z));
                tot3 = Q6_Vw_vasracc_VwVwR(tot3, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a3, v_u), Q6_V_vsplat_R(mp->ground[3])), (int)mp->gshift[3]);
                a4 = Q6_Vw_vsub_VwVw(a4, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[4]), v_z));
                tot4 = Q6_Vw_vasracc_VwVwR(tot4, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a4, v_u), Q6_V_vsplat_R(mp->ground[4])), (int)mp->gshift[4]);
                a5 = Q6_Vw_vsub_VwVw(a5, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[5]), v_z));
                tot5 = Q6_Vw_vasracc_VwVwR(tot5, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a5, v_u), Q6_V_vsplat_R(mp->ground[5])), (int)mp->gshift[5]);
                a6 = Q6_Vw_vsub_VwVw(a6, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[6]), v_z));
                tot6 = Q6_Vw_vasracc_VwVwR(tot6, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a6, v_u), Q6_V_vsplat_R(mp->ground[6])), (int)mp->gshift[6]);
                a7 = Q6_Vw_vsub_VwVw(a7, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[7]), v_z));
                tot7 = Q6_Vw_vasracc_VwVwR(tot7, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a7, v_u), Q6_V_vsplat_R(mp->ground[7])), (int)mp->gshift[7]);
                mp++;
            }
            w_ptr += 17;
        }

        const int mo = mb << 5;
        *(HVX_Vector *)(c->y_acc[0] + mo) = tot0;
        *(HVX_Vector *)(c->y_acc[1] + mo) = tot1;
        *(HVX_Vector *)(c->y_acc[2] + mo) = tot2;
        *(HVX_Vector *)(c->y_acc[3] + mo) = tot3;
        *(HVX_Vector *)(c->y_acc[4] + mo) = tot4;
        *(HVX_Vector *)(c->y_acc[5] + mo) = tot5;
        *(HVX_Vector *)(c->y_acc[6] + mo) = tot6;
        *(HVX_Vector *)(c->y_acc[7] + mo) = tot7;
    }

    for (int b = 0; b < 8; ++b) {
        rwkv_epilogue_t *ep = c->epi[b];
        if (ep && ep->mode != RWKV_EPI_NONE) {
            rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, c->y_acc[b]);
        }
    }
}

static void rwkv_gemm_w4nf4_pg64_u8_b8_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemm_w4_pg_b_ctx_t *c = (const rwkv_gemm_w4_pg_b_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int num_gp = c->K >> 7;

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        for (int b = 0; b < 8; ++b) {
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
            else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        }
        return;
    }

    const size_t vecs_per_mb = (size_t)num_gp * 17;
    const HVX_Vector *w_base = (const HVX_Vector *)c->w4_buf;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * vecs_per_mb;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * vecs_per_mb;

    const HVX_Vector v_0f  = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_lut = *(const HVX_Vector *)RWKV_NF4_VLUT32_VEC;
    const uint64_t l2_desc = (2176ULL << 32) | (2176ULL << 16) | 1ULL;
    if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector tot0 = Q6_V_vzero();
        HVX_Vector tot1 = Q6_V_vzero();
        HVX_Vector tot2 = Q6_V_vzero();
        HVX_Vector tot3 = Q6_V_vzero();
        HVX_Vector tot4 = Q6_V_vzero();
        HVX_Vector tot5 = Q6_V_vzero();
        HVX_Vector tot6 = Q6_V_vzero();
        HVX_Vector tot7 = Q6_V_vzero();
        const uint32_t *xp = c->x_pack;
        const rwkv_pg_meta_b8_t *mp = c->m_pack;

        for (int gp = 0; gp < num_gp; ++gp) {
            if ((w_ptr + 34) <= w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 17), l2_desc);
            }
            #pragma clang loop unroll(disable)
            for (int gl = 0; gl < 2; ++gl) {
                const HVX_Vector *wp = w_ptr + (gl << 3);
                HVX_Vector a0 = Q6_V_vzero();
                HVX_Vector a1 = Q6_V_vzero();
                HVX_Vector a2 = Q6_V_vzero();
                HVX_Vector a3 = Q6_V_vzero();
                HVX_Vector a4 = Q6_V_vzero();
                HVX_Vector a5 = Q6_V_vzero();
                HVX_Vector a6 = Q6_V_vzero();
                HVX_Vector a7 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int p = 0; p < 8; ++p) {
                    HVX_Vector vp = wp[p];
                    HVX_Vector w_lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp, v_0f), v_lut, 0);
                    HVX_Vector w_hi = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vp, 4), v_0f), v_lut, 0);
                    a0 = Q6_Vuw_vrmpyacc_VuwVubRub(a0, w_lo, (int32_t)xp[0]);
                    a1 = Q6_Vuw_vrmpyacc_VuwVubRub(a1, w_lo, (int32_t)xp[1]);
                    a2 = Q6_Vuw_vrmpyacc_VuwVubRub(a2, w_lo, (int32_t)xp[2]);
                    a3 = Q6_Vuw_vrmpyacc_VuwVubRub(a3, w_lo, (int32_t)xp[3]);
                    a4 = Q6_Vuw_vrmpyacc_VuwVubRub(a4, w_lo, (int32_t)xp[4]);
                    a5 = Q6_Vuw_vrmpyacc_VuwVubRub(a5, w_lo, (int32_t)xp[5]);
                    a6 = Q6_Vuw_vrmpyacc_VuwVubRub(a6, w_lo, (int32_t)xp[6]);
                    a7 = Q6_Vuw_vrmpyacc_VuwVubRub(a7, w_lo, (int32_t)xp[7]);
                    a0 = Q6_Vuw_vrmpyacc_VuwVubRub(a0, w_hi, (int32_t)xp[8]);
                    a1 = Q6_Vuw_vrmpyacc_VuwVubRub(a1, w_hi, (int32_t)xp[9]);
                    a2 = Q6_Vuw_vrmpyacc_VuwVubRub(a2, w_hi, (int32_t)xp[10]);
                    a3 = Q6_Vuw_vrmpyacc_VuwVubRub(a3, w_hi, (int32_t)xp[11]);
                    a4 = Q6_Vuw_vrmpyacc_VuwVubRub(a4, w_hi, (int32_t)xp[12]);
                    a5 = Q6_Vuw_vrmpyacc_VuwVubRub(a5, w_hi, (int32_t)xp[13]);
                    a6 = Q6_Vuw_vrmpyacc_VuwVubRub(a6, w_hi, (int32_t)xp[14]);
                    a7 = Q6_Vuw_vrmpyacc_VuwVubRub(a7, w_hi, (int32_t)xp[15]);
                    xp += 16;
                }
                HVX_Vector v_ff = Q6_V_vsplat_R(0x000000FF);
                HVX_Vector v_m = w_ptr[16];
                if (gl) v_m = Q6_Vuw_vlsr_VuwR(v_m, 16);
                HVX_Vector v_u = Q6_V_vand_VV(v_m, v_ff);
                HVX_Vector v_z = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_m, 8), v_ff);
                a0 = Q6_Vw_vsub_VwVw(a0, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[0]), v_z));
                tot0 = Q6_Vw_vasracc_VwVwR(tot0, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a0, v_u), Q6_V_vsplat_R(mp->ground[0])), (int)mp->gshift[0]);
                a1 = Q6_Vw_vsub_VwVw(a1, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[1]), v_z));
                tot1 = Q6_Vw_vasracc_VwVwR(tot1, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a1, v_u), Q6_V_vsplat_R(mp->ground[1])), (int)mp->gshift[1]);
                a2 = Q6_Vw_vsub_VwVw(a2, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[2]), v_z));
                tot2 = Q6_Vw_vasracc_VwVwR(tot2, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a2, v_u), Q6_V_vsplat_R(mp->ground[2])), (int)mp->gshift[2]);
                a3 = Q6_Vw_vsub_VwVw(a3, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[3]), v_z));
                tot3 = Q6_Vw_vasracc_VwVwR(tot3, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a3, v_u), Q6_V_vsplat_R(mp->ground[3])), (int)mp->gshift[3]);
                a4 = Q6_Vw_vsub_VwVw(a4, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[4]), v_z));
                tot4 = Q6_Vw_vasracc_VwVwR(tot4, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a4, v_u), Q6_V_vsplat_R(mp->ground[4])), (int)mp->gshift[4]);
                a5 = Q6_Vw_vsub_VwVw(a5, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[5]), v_z));
                tot5 = Q6_Vw_vasracc_VwVwR(tot5, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a5, v_u), Q6_V_vsplat_R(mp->ground[5])), (int)mp->gshift[5]);
                a6 = Q6_Vw_vsub_VwVw(a6, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[6]), v_z));
                tot6 = Q6_Vw_vasracc_VwVwR(tot6, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a6, v_u), Q6_V_vsplat_R(mp->ground[6])), (int)mp->gshift[6]);
                a7 = Q6_Vw_vsub_VwVw(a7, Q6_Vw_vmpyie_VwVuh(Q6_V_vsplat_R(mp->gsum[7]), v_z));
                tot7 = Q6_Vw_vasracc_VwVwR(tot7, Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a7, v_u), Q6_V_vsplat_R(mp->ground[7])), (int)mp->gshift[7]);
                mp++;
            }
            w_ptr += 17;
        }

        const int mo = mb << 5;
        *(HVX_Vector *)(c->y_acc[0] + mo) = tot0;
        *(HVX_Vector *)(c->y_acc[1] + mo) = tot1;
        *(HVX_Vector *)(c->y_acc[2] + mo) = tot2;
        *(HVX_Vector *)(c->y_acc[3] + mo) = tot3;
        *(HVX_Vector *)(c->y_acc[4] + mo) = tot4;
        *(HVX_Vector *)(c->y_acc[5] + mo) = tot5;
        *(HVX_Vector *)(c->y_acc[6] + mo) = tot6;
        *(HVX_Vector *)(c->y_acc[7] + mo) = tot7;
    }

    for (int b = 0; b < 8; ++b) {
        rwkv_epilogue_t *ep = c->epi[b];
        if (ep && ep->mode != RWKV_EPI_NONE) {
            rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, c->y_acc[b]);
        }
    }
}

/* Phase 4: Pure HVX K-split cores for small-M batched W8-LoRA GEMM (w1/a1 M=96, B=4 & B=8). */
static __attribute__((noinline)) void rwkv_gemm_i8_b4_ksplit_core(
    const HVX_Vector * __restrict__ w_base,
    const uint32_t * __restrict__ x_pack,
    int32_t * __restrict__ dst_tid,
    int num_mb, int k_blocks, int k_start, int k_end
) {
    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;
    const int k_len = k_end - k_start;
    const int k_unroll = k_len & ~1;
    const uint32_t *xp_start = x_pack + ((size_t)k_start << 2);

    for (int mb = 0; mb < num_mb; ++mb) {
        const HVX_Vector *w_ptr = w_base + (size_t)mb * (size_t)k_blocks + (size_t)k_start;
        const HVX_Vector *w_end = w_ptr + (size_t)k_len;
        if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();
        const uint32_t *xp = xp_start;

        int k = 0;
        for (; k < k_unroll; k += 2) {
            if ((k & 15) == 0 && (w_ptr + 16) < w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 16), l2_desc);
            }
            HVX_Vector w0 = w_ptr[0];
            HVX_Vector w1 = w_ptr[1];
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w1, Q6_V_vsplat_R((int32_t)xp[4]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w1, Q6_V_vsplat_R((int32_t)xp[5]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w1, Q6_V_vsplat_R((int32_t)xp[6]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w1, Q6_V_vsplat_R((int32_t)xp[7]));
            w_ptr += 2;
            xp += 8;
        }
        for (; k < k_len; ++k) {
            HVX_Vector w0 = *w_ptr++;
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
            xp += 4;
        }

        int32_t *d = dst_tid + ((size_t)mb << 7); /* 4 * 32 ints per mb */
        *(HVX_Vector *)(d +  0) = acc0;
        *(HVX_Vector *)(d + 32) = acc1;
        *(HVX_Vector *)(d + 64) = acc2;
        *(HVX_Vector *)(d + 96) = acc3;
    }
}

static __attribute__((noinline)) void rwkv_gemm_i8_b8_ksplit_core(
    const HVX_Vector * __restrict__ w_base,
    const uint32_t * __restrict__ x_pack,
    int32_t * __restrict__ dst_tid,
    int num_mb, int k_blocks, int k_start, int k_end
) {
    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;
    const int k_len = k_end - k_start;
    const int k_unroll = k_len & ~1;
    const uint32_t *xp_start = x_pack + ((size_t)k_start << 3);

    for (int mb = 0; mb < num_mb; ++mb) {
        const HVX_Vector *w_ptr = w_base + (size_t)mb * (size_t)k_blocks + (size_t)k_start;
        const HVX_Vector *w_end = w_ptr + (size_t)k_len;
        if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();
        HVX_Vector acc4 = Q6_V_vzero();
        HVX_Vector acc5 = Q6_V_vzero();
        HVX_Vector acc6 = Q6_V_vzero();
        HVX_Vector acc7 = Q6_V_vzero();
        const uint32_t *xp = xp_start;

        int k = 0;
        for (; k < k_unroll; k += 2) {
            if ((k & 15) == 0 && (w_ptr + 16) < w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 16), l2_desc);
            }
            HVX_Vector w0 = w_ptr[0];
            HVX_Vector w1 = w_ptr[1];
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
            acc4 = Q6_Vw_vrmpyacc_VwVbVb(acc4, w0, Q6_V_vsplat_R((int32_t)xp[4]));
            acc5 = Q6_Vw_vrmpyacc_VwVbVb(acc5, w0, Q6_V_vsplat_R((int32_t)xp[5]));
            acc6 = Q6_Vw_vrmpyacc_VwVbVb(acc6, w0, Q6_V_vsplat_R((int32_t)xp[6]));
            acc7 = Q6_Vw_vrmpyacc_VwVbVb(acc7, w0, Q6_V_vsplat_R((int32_t)xp[7]));
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w1, Q6_V_vsplat_R((int32_t)xp[8]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w1, Q6_V_vsplat_R((int32_t)xp[9]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w1, Q6_V_vsplat_R((int32_t)xp[10]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w1, Q6_V_vsplat_R((int32_t)xp[11]));
            acc4 = Q6_Vw_vrmpyacc_VwVbVb(acc4, w1, Q6_V_vsplat_R((int32_t)xp[12]));
            acc5 = Q6_Vw_vrmpyacc_VwVbVb(acc5, w1, Q6_V_vsplat_R((int32_t)xp[13]));
            acc6 = Q6_Vw_vrmpyacc_VwVbVb(acc6, w1, Q6_V_vsplat_R((int32_t)xp[14]));
            acc7 = Q6_Vw_vrmpyacc_VwVbVb(acc7, w1, Q6_V_vsplat_R((int32_t)xp[15]));
            w_ptr += 2;
            xp += 16;
        }
        for (; k < k_len; ++k) {
            HVX_Vector w0 = *w_ptr++;
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
            acc4 = Q6_Vw_vrmpyacc_VwVbVb(acc4, w0, Q6_V_vsplat_R((int32_t)xp[4]));
            acc5 = Q6_Vw_vrmpyacc_VwVbVb(acc5, w0, Q6_V_vsplat_R((int32_t)xp[5]));
            acc6 = Q6_Vw_vrmpyacc_VwVbVb(acc6, w0, Q6_V_vsplat_R((int32_t)xp[6]));
            acc7 = Q6_Vw_vrmpyacc_VwVbVb(acc7, w0, Q6_V_vsplat_R((int32_t)xp[7]));
            xp += 8;
        }

        int32_t *d = dst_tid + ((size_t)mb << 8); /* 8 * 32 ints per mb */
        *(HVX_Vector *)(d +   0) = acc0;
        *(HVX_Vector *)(d +  32) = acc1;
        *(HVX_Vector *)(d +  64) = acc2;
        *(HVX_Vector *)(d +  96) = acc3;
        *(HVX_Vector *)(d + 128) = acc4;
        *(HVX_Vector *)(d + 160) = acc5;
        *(HVX_Vector *)(d + 192) = acc6;
        *(HVX_Vector *)(d + 224) = acc7;
    }
}

static void rwkv_gemm_i8_b4_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemm_i8_b_ctx_t *c = (const rwkv_gemm_i8_b_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int k_blocks = c->K >> 2;

    if (num_threads > 1 && num_mb > 0 && num_mb < num_threads && num_mb <= 3 && k_blocks >= (num_threads << 2)) {
        const int k_start = rwkv_div_nt(k_blocks * tid, num_threads);
        const int k_end   = rwkv_div_nt(k_blocks * (tid + 1), num_threads);
        int32_t *dst_tid = g_ksplit_b8_buf + (size_t)tid * (33u * 32u);
        rwkv_gemm_i8_b4_ksplit_core(
            (const HVX_Vector *)c->w_packed, c->x_pack, dst_tid, num_mb, k_blocks, k_start, k_end
        );
        __atomic_fetch_add(&g_rwkv_pool.ksplit_done, 1, __ATOMIC_ACQ_REL);
        while (__atomic_load_n(&g_rwkv_pool.ksplit_done, __ATOMIC_ACQUIRE) < num_threads) {}

        const int total_tasks = num_mb << 2;
        const int t_start = rwkv_div_nt(total_tasks * tid, num_threads);
        const int t_end   = rwkv_div_nt(total_tasks * (tid + 1), num_threads);
        float local_am[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int task = t_start; task < t_end; ++task) {
            const int mb = task >> 2;
            const int b  = task & 3;
            const size_t off = ((size_t)mb << 7) + ((size_t)b << 5);
            HVX_Vector sum = *(const HVX_Vector *)(g_ksplit_b8_buf + off);
            for (int t = 1; t < num_threads; ++t) {
                sum = Q6_Vw_vadd_VwVw(sum, *(const HVX_Vector *)(g_ksplit_b8_buf + (size_t)t * (33u * 32u) + off));
            }
            const int mo = mb << 5;
            *(HVX_Vector *)(c->y_acc[b] + mo) = sum;
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && ep->mode != RWKV_EPI_NONE) {
                rwkv_apply_epilogue_range(ep, tid, mo, mo + 32, c->y_acc[b]);
                if (rwkv_epi_is_amax(ep->mode) && ep->partial_val[tid] > local_am[b]) {
                    local_am[b] = ep->partial_val[tid];
                }
            }
        }
        for (int b = 0; b < 4; ++b) {
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = local_am[b];
        }
        return;
    }

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        for (int b = 0; b < 4; ++b) {
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
            else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        }
        return;
    }

    const HVX_Vector *w_base = (const HVX_Vector *)c->w_packed;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * (size_t)k_blocks;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * (size_t)k_blocks;
    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;
    if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

    const int k_unroll = k_blocks & ~1;

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();
        const uint32_t *xp = c->x_pack;

        int k = 0;
        for (; k < k_unroll; k += 2) {
            if ((k & 15) == 0 && (w_ptr + 16) < w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 16), l2_desc);
            }
            HVX_Vector w0 = w_ptr[0];
            HVX_Vector w1 = w_ptr[1];
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w1, Q6_V_vsplat_R((int32_t)xp[4]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w1, Q6_V_vsplat_R((int32_t)xp[5]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w1, Q6_V_vsplat_R((int32_t)xp[6]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w1, Q6_V_vsplat_R((int32_t)xp[7]));
            w_ptr += 2;
            xp += 8;
        }
        for (; k < k_blocks; ++k) {
            HVX_Vector w0 = *w_ptr++;
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
            xp += 4;
        }

        const int mo = mb << 5;
        *(HVX_Vector *)(c->y_acc[0] + mo) = acc0;
        *(HVX_Vector *)(c->y_acc[1] + mo) = acc1;
        *(HVX_Vector *)(c->y_acc[2] + mo) = acc2;
        *(HVX_Vector *)(c->y_acc[3] + mo) = acc3;
    }

    for (int b = 0; b < 4; ++b) {
        rwkv_epilogue_t *ep = c->epi[b];
        if (ep && ep->mode != RWKV_EPI_NONE) {
            rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, c->y_acc[b]);
        }
    }
}

static void rwkv_gemm_i8_b8_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemm_i8_b_ctx_t *c = (const rwkv_gemm_i8_b_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int k_blocks = c->K >> 2;

    if (num_threads > 1 && num_mb > 0 && num_mb < num_threads && num_mb <= 3 && k_blocks >= (num_threads << 2)) {
        const int k_start = rwkv_div_nt(k_blocks * tid, num_threads);
        const int k_end   = rwkv_div_nt(k_blocks * (tid + 1), num_threads);
        int32_t *dst_tid = g_ksplit_b8_buf + (size_t)tid * (33u * 32u);
        rwkv_gemm_i8_b8_ksplit_core(
            (const HVX_Vector *)c->w_packed, c->x_pack, dst_tid, num_mb, k_blocks, k_start, k_end
        );
        __atomic_fetch_add(&g_rwkv_pool.ksplit_done, 1, __ATOMIC_ACQ_REL);
        while (__atomic_load_n(&g_rwkv_pool.ksplit_done, __ATOMIC_ACQUIRE) < num_threads) {}

        const int total_tasks = num_mb << 3;
        const int t_start = rwkv_div_nt(total_tasks * tid, num_threads);
        const int t_end   = rwkv_div_nt(total_tasks * (tid + 1), num_threads);
        float local_am[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int task = t_start; task < t_end; ++task) {
            const int mb = task >> 3;
            const int b  = task & 7;
            const size_t off = ((size_t)mb << 8) + ((size_t)b << 5);
            HVX_Vector sum = *(const HVX_Vector *)(g_ksplit_b8_buf + off);
            for (int t = 1; t < num_threads; ++t) {
                sum = Q6_Vw_vadd_VwVw(sum, *(const HVX_Vector *)(g_ksplit_b8_buf + (size_t)t * (33u * 32u) + off));
            }
            const int mo = mb << 5;
            *(HVX_Vector *)(c->y_acc[b] + mo) = sum;
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && ep->mode != RWKV_EPI_NONE) {
                rwkv_apply_epilogue_range(ep, tid, mo, mo + 32, c->y_acc[b]);
                if (rwkv_epi_is_amax(ep->mode) && ep->partial_val[tid] > local_am[b]) {
                    local_am[b] = ep->partial_val[tid];
                }
            }
        }
        for (int b = 0; b < 8; ++b) {
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = local_am[b];
        }
        return;
    }

    const int mb_start = (num_mb * tid) / num_threads;
    const int mb_end   = (num_mb * (tid + 1)) / num_threads;
    if (mb_start >= mb_end) {
        for (int b = 0; b < 8; ++b) {
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = 0.0f;
            else if (ep && ep->mode == RWKV_EPI_HEAD_ARGMAX) { ep->partial_val[tid] = -1e30f; ep->partial_id[tid] = 0; }
        }
        return;
    }

    const HVX_Vector *w_base = (const HVX_Vector *)c->w_packed;
    const HVX_Vector *w_ptr  = w_base + (size_t)mb_start * (size_t)k_blocks;
    const HVX_Vector *w_end  = w_base + (size_t)mb_end   * (size_t)k_blocks;
    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;
    if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

    const int k_unroll = k_blocks & ~1;

    for (int mb = mb_start; mb < mb_end; ++mb) {
        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();
        HVX_Vector acc4 = Q6_V_vzero();
        HVX_Vector acc5 = Q6_V_vzero();
        HVX_Vector acc6 = Q6_V_vzero();
        HVX_Vector acc7 = Q6_V_vzero();
        const uint32_t *xp = c->x_pack;

        int k = 0;
        for (; k < k_unroll; k += 2) {
            if ((k & 15) == 0 && (w_ptr + 16) < w_end) {
                Q6_l2fetch_AP((void *)(w_ptr + 16), l2_desc);
            }
            HVX_Vector w0 = w_ptr[0];
            HVX_Vector w1 = w_ptr[1];
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
            acc4 = Q6_Vw_vrmpyacc_VwVbVb(acc4, w0, Q6_V_vsplat_R((int32_t)xp[4]));
            acc5 = Q6_Vw_vrmpyacc_VwVbVb(acc5, w0, Q6_V_vsplat_R((int32_t)xp[5]));
            acc6 = Q6_Vw_vrmpyacc_VwVbVb(acc6, w0, Q6_V_vsplat_R((int32_t)xp[6]));
            acc7 = Q6_Vw_vrmpyacc_VwVbVb(acc7, w0, Q6_V_vsplat_R((int32_t)xp[7]));
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w1, Q6_V_vsplat_R((int32_t)xp[8]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w1, Q6_V_vsplat_R((int32_t)xp[9]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w1, Q6_V_vsplat_R((int32_t)xp[10]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w1, Q6_V_vsplat_R((int32_t)xp[11]));
            acc4 = Q6_Vw_vrmpyacc_VwVbVb(acc4, w1, Q6_V_vsplat_R((int32_t)xp[12]));
            acc5 = Q6_Vw_vrmpyacc_VwVbVb(acc5, w1, Q6_V_vsplat_R((int32_t)xp[13]));
            acc6 = Q6_Vw_vrmpyacc_VwVbVb(acc6, w1, Q6_V_vsplat_R((int32_t)xp[14]));
            acc7 = Q6_Vw_vrmpyacc_VwVbVb(acc7, w1, Q6_V_vsplat_R((int32_t)xp[15]));
            w_ptr += 2;
            xp += 16;
        }
        for (; k < k_blocks; ++k) {
            HVX_Vector w0 = *w_ptr++;
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
            acc4 = Q6_Vw_vrmpyacc_VwVbVb(acc4, w0, Q6_V_vsplat_R((int32_t)xp[4]));
            acc5 = Q6_Vw_vrmpyacc_VwVbVb(acc5, w0, Q6_V_vsplat_R((int32_t)xp[5]));
            acc6 = Q6_Vw_vrmpyacc_VwVbVb(acc6, w0, Q6_V_vsplat_R((int32_t)xp[6]));
            acc7 = Q6_Vw_vrmpyacc_VwVbVb(acc7, w0, Q6_V_vsplat_R((int32_t)xp[7]));
            xp += 8;
        }

        const int mo = mb << 5;
        *(HVX_Vector *)(c->y_acc[0] + mo) = acc0;
        *(HVX_Vector *)(c->y_acc[1] + mo) = acc1;
        *(HVX_Vector *)(c->y_acc[2] + mo) = acc2;
        *(HVX_Vector *)(c->y_acc[3] + mo) = acc3;
        *(HVX_Vector *)(c->y_acc[4] + mo) = acc4;
        *(HVX_Vector *)(c->y_acc[5] + mo) = acc5;
        *(HVX_Vector *)(c->y_acc[6] + mo) = acc6;
        *(HVX_Vector *)(c->y_acc[7] + mo) = acc7;
    }

    for (int b = 0; b < 8; ++b) {
        rwkv_epilogue_t *ep = c->epi[b];
        if (ep && ep->mode != RWKV_EPI_NONE) {
            rwkv_apply_epilogue_range(ep, tid, mb_start << 5, mb_end << 5, c->y_acc[b]);
        }
    }
}

typedef struct {
    const uint8_t *w_packed;
    const uint32_t *x_pack;
    const rwkv_pg_meta_b8_t *m_pack;
    int32_t *y_acc[8];
    int M;
    int K;
    int B; /* 4 or 8 */
    rwkv_epilogue_t *epi[8];
} rwkv_gemm_i8_pg_b_ctx_t;

/* Phase 3: Batched W8A8+PG64 GEMM for v1 (shards (mb, b-half) across all 4 threads, reuses att_v x_pack/m_pack) */
static void rwkv_gemm_i8_pg64_b_worker(int tid, int num_threads, void *arg) {
    const rwkv_gemm_i8_pg_b_ctx_t *c = (const rwkv_gemm_i8_pg_b_ctx_t *)arg;
    const int num_mb = c->M >> 5;
    const int k_blocks = c->K >> 2;
    const int num_groups = c->K >> 6;
    const int B = c->B;
    const int total_tasks = num_mb * 2;
    const int t_start = (total_tasks * tid) / num_threads;
    const int t_end   = (total_tasks * (tid + 1)) / num_threads;

    float local_am[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const HVX_Vector *w_base = (const HVX_Vector *)c->w_packed;
    const uint64_t l2_desc = ((uint64_t)2048 << 32) | ((uint64_t)2048 << 16) | 1ULL;

    /* Phase 1: Pure HVX GEMM across assigned (mb, half) tasks (0 calls -> 0 vector spills) */
    for (int task = t_start; task < t_end; ++task) {
        const int mb = task >> 1;
        const int half = task & 1;
        const HVX_Vector *w_ptr = w_base + (size_t)mb * (size_t)k_blocks;
        const HVX_Vector *w_end = w_ptr + (size_t)k_blocks;
        if (w_ptr < w_end) Q6_l2fetch_AP((void *)w_ptr, l2_desc);

        if (B == 8) {
            const int b0 = half << 2;
            HVX_Vector tot0 = Q6_V_vzero();
            HVX_Vector tot1 = Q6_V_vzero();
            HVX_Vector tot2 = Q6_V_vzero();
            HVX_Vector tot3 = Q6_V_vzero();
            const uint32_t *xp = c->x_pack + b0;
            const rwkv_pg_meta_b8_t *mp = c->m_pack;

            for (int g = 0; g < num_groups; ++g) {
                if ((w_ptr + 32) <= w_end) Q6_l2fetch_AP((void *)(w_ptr + 16), l2_desc);
                HVX_Vector g0 = Q6_V_vzero();
                HVX_Vector g1 = Q6_V_vzero();
                HVX_Vector g2 = Q6_V_vzero();
                HVX_Vector g3 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 16; ++k) {
                    HVX_Vector w0 = w_ptr[k];
                    g0 = Q6_Vw_vrmpyacc_VwVbVb(g0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
                    g1 = Q6_Vw_vrmpyacc_VwVbVb(g1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
                    g2 = Q6_Vw_vrmpyacc_VwVbVb(g2, w0, Q6_V_vsplat_R((int32_t)xp[2]));
                    g3 = Q6_Vw_vrmpyacc_VwVbVb(g3, w0, Q6_V_vsplat_R((int32_t)xp[3]));
                    xp += 8;
                }
                tot0 = Q6_Vw_vasracc_VwVwR(tot0, Q6_Vw_vadd_VwVw(g0, Q6_V_vsplat_R(mp->ground[b0 + 0])), (int)mp->gshift[b0 + 0]);
                tot1 = Q6_Vw_vasracc_VwVwR(tot1, Q6_Vw_vadd_VwVw(g1, Q6_V_vsplat_R(mp->ground[b0 + 1])), (int)mp->gshift[b0 + 1]);
                tot2 = Q6_Vw_vasracc_VwVwR(tot2, Q6_Vw_vadd_VwVw(g2, Q6_V_vsplat_R(mp->ground[b0 + 2])), (int)mp->gshift[b0 + 2]);
                tot3 = Q6_Vw_vasracc_VwVwR(tot3, Q6_Vw_vadd_VwVw(g3, Q6_V_vsplat_R(mp->ground[b0 + 3])), (int)mp->gshift[b0 + 3]);
                w_ptr += 16;
                mp++;
            }
            const int mo = mb << 5;
            *(HVX_Vector *)(c->y_acc[b0 + 0] + mo) = tot0;
            *(HVX_Vector *)(c->y_acc[b0 + 1] + mo) = tot1;
            *(HVX_Vector *)(c->y_acc[b0 + 2] + mo) = tot2;
            *(HVX_Vector *)(c->y_acc[b0 + 3] + mo) = tot3;
        } else {
            const int b0 = half << 1;
            HVX_Vector tot0 = Q6_V_vzero();
            HVX_Vector tot1 = Q6_V_vzero();
            const uint32_t *xp = c->x_pack + b0;
            const rwkv_pg_meta_b8_t *mp = c->m_pack;

            for (int g = 0; g < num_groups; ++g) {
                if ((w_ptr + 32) <= w_end) Q6_l2fetch_AP((void *)(w_ptr + 16), l2_desc);
                HVX_Vector g0 = Q6_V_vzero();
                HVX_Vector g1 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 16; ++k) {
                    HVX_Vector w0 = w_ptr[k];
                    g0 = Q6_Vw_vrmpyacc_VwVbVb(g0, w0, Q6_V_vsplat_R((int32_t)xp[0]));
                    g1 = Q6_Vw_vrmpyacc_VwVbVb(g1, w0, Q6_V_vsplat_R((int32_t)xp[1]));
                    xp += 4;
                }
                tot0 = Q6_Vw_vasracc_VwVwR(tot0, Q6_Vw_vadd_VwVw(g0, Q6_V_vsplat_R(mp->ground[b0 + 0])), (int)mp->gshift[b0 + 0]);
                tot1 = Q6_Vw_vasracc_VwVwR(tot1, Q6_Vw_vadd_VwVw(g1, Q6_V_vsplat_R(mp->ground[b0 + 1])), (int)mp->gshift[b0 + 1]);
                w_ptr += 16;
                mp++;
            }
            const int mo = mb << 5;
            *(HVX_Vector *)(c->y_acc[b0 + 0] + mo) = tot0;
            *(HVX_Vector *)(c->y_acc[b0 + 1] + mo) = tot1;
        }
    }

    /* Phase 2: Epilogue on the exact same thread */
    const int b_cnt = (B == 8) ? 4 : 2;
    for (int task = t_start; task < t_end; ++task) {
        const int mo = (task >> 1) << 5;
        const int b0 = (task & 1) * b_cnt;
        for (int j = 0; j < b_cnt; ++j) {
            int b = b0 + j;
            rwkv_epilogue_t *ep = c->epi[b];
            if (ep && ep->mode != RWKV_EPI_NONE) {
                rwkv_apply_epilogue_range(ep, tid, mo, mo + 32, c->y_acc[b]);
                if (rwkv_epi_is_amax(ep->mode) && ep->partial_val[tid] > local_am[b]) {
                    local_am[b] = ep->partial_val[tid];
                }
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        rwkv_epilogue_t *ep = c->epi[b];
        if (ep && rwkv_epi_is_amax(ep->mode)) ep->partial_val[tid] = local_am[b];
    }
}

/* On-DSP bit-exactness self-test (M=64, K=256) for all 12 HVX GEMV/GEMM kernels */
static int rwkv_selftest_w4_pg64(void) {
    enum { TM = 64, TK = 256, TMB = TM / 32, TGP = TK / 128, TNG = TK / 64, W_BYTES = TMB * (TK / 4) * 128 };
    uint8_t *w4_raw = (uint8_t *)malloc(W_BYTES + 128);
    uint8_t *xq_raw = (uint8_t *)malloc(TK + 128);
    uint8_t *yh_raw = (uint8_t *)malloc(TM * sizeof(int32_t) + 128);
    if (!w4_raw || !xq_raw || !yh_raw) { free(w4_raw); free(xq_raw); free(yh_raw); return -1; }
    uint8_t *w4 = (uint8_t *)(((uintptr_t)w4_raw + 127u) & ~(uintptr_t)127u);
    uint8_t *xq = (uint8_t *)(((uintptr_t)xq_raw + 127u) & ~(uintptr_t)127u);
    int32_t *y_hvx = (int32_t *)(((uintptr_t)yh_raw + 127u) & ~(uintptr_t)127u);

    uint32_t st = 0x855BEEFu;
    for (int i = 0; i < W_BYTES; ++i) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        w4[i] = (uint8_t)(st & 0xFFu);
    }
    /* Clamp u_raw sub-scales in vec[16] to [0..255] */
    for (int mb = 0; mb < TMB; ++mb) {
        for (int gp = 0; gp < TGP; ++gp) {
            uint32_t *sc = (uint32_t *)(w4 + ((mb * TGP + gp) * 17 + 16) * 128);
            for (int r = 0; r < 32; ++r) {
                uint32_t u0 = sc[r] & 0xFFu;
                uint32_t u1 = (sc[r] >> 16) & 0xFFu;
                sc[r] = (u1 << 16) | u0;
            }
        }
    }

    int32_t x_gsum[TNG];
    uint8_t x_gshift[TNG];
    int32_t x_ground[TNG];
    int32_t y_ref[TM];
    int fail = 0;

    /* Test 1: Unsigned u8 + PG64 multiply-then-shift (shifts 1, 3, 5, 7) */
    for (int g = 0; g < TNG; ++g) {
        int32_t gs = 0;
        for (int i = 0; i < 64; ++i) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            uint8_t v = (uint8_t)(st & 0xFFu);
            xq[g * 64 + i] = v;
            gs += (int32_t)v;
        }
        x_gsum[g] = gs * 8;
        uint8_t sg = (uint8_t)((g & 3) * 2 + 1);
        x_gshift[g] = sg;
        x_ground[g] = 1 << (sg - 1);
    }
    memset(y_ref, 0, sizeof(y_ref));
    for (int mb = 0; mb < TMB; ++mb) {
        for (int gp = 0; gp < TGP; ++gp) {
            const uint8_t *blk = w4 + (mb * TGP + gp) * 17 * 128;
            const uint32_t *sc = (const uint32_t *)(blk + 16 * 128);
            for (int gl = 0; gl < 2; ++gl) {
                int g = 2 * gp + gl;
                for (int r = 0; r < 32; ++r) {
                    int32_t acc = 0;
                    for (int p = 0; p < 8; ++p) {
                        const uint8_t *vp = blk + (gl * 8 + p) * 128 + r * 4;
                        for (int b = 0; b < 4; ++b) {
                            int lo = (int)(vp[b] & 0x0Fu) - 8;
                            int hi = (int)(vp[b] >> 4) - 8;
                            acc += lo * (int32_t)xq[g * 64 + p * 8 + b];
                            acc += hi * (int32_t)xq[g * 64 + p * 8 + 4 + b];
                        }
                    }
                    uint32_t u = (gl == 0) ? (sc[r] & 0xFFFFu) : (sc[r] >> 16);
                    int32_t prod = acc * (int32_t)u + x_ground[g];
                    y_ref[mb * 32 + r] += (prod >> x_gshift[g]);
                }
            }
        }
    }
    rwkv_gemv_w4_pg_ctx_t ctx = { w4, xq, x_gsum, x_gshift, x_ground, y_hvx, TM, TK, NULL };
    rwkv_pool_session_begin(4);
    rwkv_pool_dispatch(rwkv_gemv_w4_pg64_u8_worker, &ctx);
    for (int m = 0; m < TM; ++m) if (y_hvx[m] != y_ref[m]) fail = -101;

    /* Test 2: Signed i8 + PG64 multiply-then-shift (shifts 0, 2, 4, 6) */
    for (int g = 0; g < TNG; ++g) {
        int32_t gs = 0;
        for (int i = 0; i < 64; ++i) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            int8_t v = (int8_t)((int)(st % 255u) - 127);
            ((int8_t *)xq)[g * 64 + i] = v;
            gs += (int32_t)v;
        }
        x_gsum[g] = gs * 8;
        uint8_t sg = (uint8_t)((g & 3) * 2);
        x_gshift[g] = sg;
        x_ground[g] = (sg > 0) ? (1 << (sg - 1)) : 0;
    }
    memset(y_ref, 0, sizeof(y_ref));
    for (int mb = 0; mb < TMB; ++mb) {
        for (int gp = 0; gp < TGP; ++gp) {
            const uint8_t *blk = w4 + (mb * TGP + gp) * 17 * 128;
            const uint32_t *sc = (const uint32_t *)(blk + 16 * 128);
            for (int gl = 0; gl < 2; ++gl) {
                int g = 2 * gp + gl;
                for (int r = 0; r < 32; ++r) {
                    int32_t acc = 0;
                    for (int p = 0; p < 8; ++p) {
                        const uint8_t *vp = blk + (gl * 8 + p) * 128 + r * 4;
                        for (int b = 0; b < 4; ++b) {
                            int lo = (int)(vp[b] & 0x0Fu) - 8;
                            int hi = (int)(vp[b] >> 4) - 8;
                            acc += lo * (int32_t)((const int8_t *)xq)[g * 64 + p * 8 + b];
                            acc += hi * (int32_t)((const int8_t *)xq)[g * 64 + p * 8 + 4 + b];
                        }
                    }
                    uint32_t u = (gl == 0) ? (sc[r] & 0xFFFFu) : (sc[r] >> 16);
                    int32_t prod = acc * (int32_t)u + x_ground[g];
                    y_ref[mb * 32 + r] += (prod >> x_gshift[g]);
                }
            }
        }
    }
    rwkv_pool_dispatch(rwkv_gemv_w4_pg64_i8_worker, &ctx);
    for (int m = 0; m < TM; ++m) if (y_hvx[m] != y_ref[m]) fail = -102;

    /* Test 3: W8A8 + PG64 (shifts 0, 2, 4, 6) reusing w4 buffer as W8 [TMB, TK/4, 32, 4] */
    memset(y_ref, 0, sizeof(y_ref));
    for (int mb = 0; mb < TMB; ++mb) {
        const int8_t *wm = (const int8_t *)(w4 + (size_t)mb * (TK / 4) * 128);
        for (int g = 0; g < TNG; ++g) {
            for (int r = 0; r < 32; ++r) {
                int32_t acc = 0;
                for (int k = 0; k < 16; ++k) {
                    const int8_t *wp = wm + (g * 16 + k) * 128 + r * 4;
                    for (int b = 0; b < 4; ++b) {
                        acc += (int32_t)wp[b] * (int32_t)((const int8_t *)xq)[g * 64 + k * 4 + b];
                    }
                }
                y_ref[mb * 32 + r] += ((acc + x_ground[g]) >> x_gshift[g]);
            }
        }
    }
    rwkv_gemv_i8_pg_ctx_t ctx8 = { w4, xq, x_gshift, x_ground, y_hvx, TM, TK, NULL };
    rwkv_pool_dispatch(rwkv_gemv_i8_pg64_worker, &ctx8);
    for (int m = 0; m < TM; ++m) if (y_hvx[m] != y_ref[m]) fail = -103;

    /* Test 4: Plain W8A8 LoRA GEMV (rwkv_gemv_i8_worker) */
    memset(y_ref, 0, sizeof(y_ref));
    for (int mb = 0; mb < TMB; ++mb) {
        const int8_t *wm = (const int8_t *)(w4 + (size_t)mb * (TK / 4) * 128);
        for (int k = 0; k < TK / 4; ++k) {
            for (int r = 0; r < 32; ++r) {
                const int8_t *wp = wm + k * 128 + r * 4;
                for (int b = 0; b < 4; ++b) {
                    y_ref[mb * 32 + r] += (int32_t)wp[b] * (int32_t)((const int8_t *)xq)[k * 4 + b];
                }
            }
        }
    }
    rwkv_gemv_i8_ctx_t ctx_lora = { w4, xq, y_hvx, TM, TK, NULL };
    rwkv_pool_dispatch(rwkv_gemv_i8_worker, &ctx_lora);
    for (int m = 0; m < TM; ++m) if (y_hvx[m] != y_ref[m]) fail = -104;

    /* Test 5 & 6: W4NF4 (C1f: NF4 vlut32 + u8 + 8b ZP) u8 (base_shift=6) & i8 (base_shift=5) */
    for (int mb = 0; mb < TMB; ++mb) {
        for (int gp = 0; gp < TGP; ++gp) {
            uint32_t *meta = (uint32_t *)(w4 + ((mb * TGP + gp) * 17 + 16) * 128);
            for (int r = 0; r < 32; ++r) {
                uint32_t u0 = (r == 0) ? 255u : ((r == 1) ? 0u : ((meta[r] + (uint32_t)r * 17u) & 0xFFu));
                uint32_t z0 = (r == 0) ? 0u   : ((r == 1) ? 255u : ((r == 2) ? 128u : ((meta[r] >> 8) & 0xFFu)));
                uint32_t u1 = (r == 0) ? 255u : ((meta[r] >> 16) & 0xFFu);
                uint32_t z1 = (r == 0) ? 255u : ((r == 2) ? 0u : ((meta[r] >> 24) & 0xFFu));
                meta[r] = (z1 << 24) | (u1 << 16) | (z0 << 8) | u0;
            }
        }
    }

    /* Test 5: W4NF4 Unsigned u8 + PG64 (base_shift=6) */
    for (int g = 0; g < TNG; ++g) {
        int32_t gs = 0;
        for (int i = 0; i < 64; ++i) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            uint8_t v = (uint8_t)(st & 0xFFu);
            xq[g * 64 + i] = v;
            gs += (int32_t)v;
        }
        x_gsum[g] = gs;
        uint8_t sg = (uint8_t)(6u + (g & 3) * 2u);
        x_gshift[g] = sg;
        x_ground[g] = 1 << (sg - 1);
    }
    memset(y_ref, 0, sizeof(y_ref));
    for (int mb = 0; mb < TMB; ++mb) {
        for (int gp = 0; gp < TGP; ++gp) {
            const uint8_t *blk = w4 + (mb * TGP + gp) * 17 * 128;
            const uint32_t *meta = (const uint32_t *)(blk + 16 * 128);
            for (int gl = 0; gl < 2; ++gl) {
                int g = 2 * gp + gl;
                for (int r = 0; r < 32; ++r) {
                    uint32_t m32 = meta[r];
                    uint32_t u = (gl == 0) ? (m32 & 0xFFu) : ((m32 >> 16) & 0xFFu);
                    uint32_t z = (gl == 0) ? ((m32 >> 8) & 0xFFu) : ((m32 >> 24) & 0xFFu);
                    int32_t acc = 0;
                    for (int p = 0; p < 8; ++p) {
                        const uint8_t *vp = blk + (gl * 8 + p) * 128 + r * 4;
                        for (int b = 0; b < 4; ++b) {
                            int lo = (int)RWKV_NF4_U8[vp[b] & 0x0Fu] - (int)z;
                            int hi = (int)RWKV_NF4_U8[vp[b] >> 4] - (int)z;
                            acc += lo * (int32_t)xq[g * 64 + p * 8 + b];
                            acc += hi * (int32_t)xq[g * 64 + p * 8 + 4 + b];
                        }
                    }
                    int32_t prod = acc * (int32_t)u + x_ground[g];
                    y_ref[mb * 32 + r] += (prod >> x_gshift[g]);
                }
            }
        }
    }
    rwkv_pool_dispatch(rwkv_gemv_w4nf4_pg64_u8_worker, &ctx);
    for (int m = 0; m < TM; ++m) if (y_hvx[m] != y_ref[m]) fail = -105;

    /* Test 6: W4NF4 Signed i8 + PG64 (base_shift=5) */
    for (int g = 0; g < TNG; ++g) {
        int32_t gs = 0;
        for (int i = 0; i < 64; ++i) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            int8_t v = (int8_t)((int)(st % 255u) - 127);
            ((int8_t *)xq)[g * 64 + i] = v;
            gs += (int32_t)v;
        }
        x_gsum[g] = gs;
        uint8_t sg = (uint8_t)(5u + (g & 3) * 2u);
        x_gshift[g] = sg;
        x_ground[g] = 1 << (sg - 1);
    }
    memset(y_ref, 0, sizeof(y_ref));
    for (int mb = 0; mb < TMB; ++mb) {
        for (int gp = 0; gp < TGP; ++gp) {
            const uint8_t *blk = w4 + (mb * TGP + gp) * 17 * 128;
            const uint32_t *meta = (const uint32_t *)(blk + 16 * 128);
            for (int gl = 0; gl < 2; ++gl) {
                int g = 2 * gp + gl;
                for (int r = 0; r < 32; ++r) {
                    uint32_t m32 = meta[r];
                    uint32_t u = (gl == 0) ? (m32 & 0xFFu) : ((m32 >> 16) & 0xFFu);
                    uint32_t z = (gl == 0) ? ((m32 >> 8) & 0xFFu) : ((m32 >> 24) & 0xFFu);
                    int32_t acc = 0;
                    for (int p = 0; p < 8; ++p) {
                        const uint8_t *vp = blk + (gl * 8 + p) * 128 + r * 4;
                        for (int b = 0; b < 4; ++b) {
                            int lo = (int)RWKV_NF4_U8[vp[b] & 0x0Fu] - (int)z;
                            int hi = (int)RWKV_NF4_U8[vp[b] >> 4] - (int)z;
                            acc += lo * (int32_t)((const int8_t *)xq)[g * 64 + p * 8 + b];
                            acc += hi * (int32_t)((const int8_t *)xq)[g * 64 + p * 8 + 4 + b];
                        }
                    }
                    int32_t prod = acc * (int32_t)u + x_ground[g];
                    y_ref[mb * 32 + r] += (prod >> x_gshift[g]);
                }
            }
        }
    }
    rwkv_pool_dispatch(rwkv_gemv_w4nf4_pg64_i8_worker, &ctx);
    rwkv_pool_session_end();
    for (int m = 0; m < TM; ++m) if (y_hvx[m] != y_ref[m]) fail = -106;

    free(w4_raw); free(xq_raw); free(yh_raw);
    return fail;
}

/* On-DSP bit-exactness self-test (M=64, K=256) for Phase 3 B=4 and B=8 batch GEMM workers */
static __attribute__((noinline)) int rwkv_selftest_batch_b4_b8(void) {
    enum { TM = 64, TK = 256, TMB = TM / 32, TGP = TK / 128, TNG = TK / 64, W_BYTES = TMB * (TK / 4) * 128 };
    uint8_t *w4_raw   = (uint8_t *)malloc(W_BYTES + 128);
    uint8_t *xqb_raw  = (uint8_t *)malloc(8 * TK + 128);
    uint32_t *xp_buf  = (uint32_t *)malloc(8 * TK);
    uint8_t *yhb_raw  = (uint8_t *)malloc(8 * TM * sizeof(int32_t) + 128);
    int32_t *y_ref_b  = (int32_t *)malloc(8 * TM * sizeof(int32_t));
    if (!w4_raw || !xqb_raw || !xp_buf || !yhb_raw || !y_ref_b) {
        free(w4_raw); free(xqb_raw); free(xp_buf); free(yhb_raw); free(y_ref_b);
        return -1;
    }
    uint8_t *w4       = (uint8_t *)(((uintptr_t)w4_raw + 127u) & ~(uintptr_t)127u);
    uint8_t *xqb_base = (uint8_t *)(((uintptr_t)xqb_raw + 127u) & ~(uintptr_t)127u);
    int32_t *yhb_base = (int32_t *)(((uintptr_t)yhb_raw + 127u) & ~(uintptr_t)127u);

    uint32_t st = 0x855CAFEu;
    for (int i = 0; i < W_BYTES; ++i) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        w4[i] = (uint8_t)(st & 0xFFu);
    }
    for (int mb = 0; mb < TMB; ++mb) {
        for (int gp = 0; gp < TGP; ++gp) {
            uint32_t *meta = (uint32_t *)(w4 + ((mb * TGP + gp) * 17 + 16) * 128);
            for (int r = 0; r < 32; ++r) {
                uint32_t u0 = (r == 0) ? 255u : ((r == 1) ? 0u : ((meta[r] + (uint32_t)r * 17u) & 0xFFu));
                uint32_t z0 = (r == 0) ? 0u   : ((r == 1) ? 255u : ((r == 2) ? 128u : ((meta[r] >> 8) & 0xFFu)));
                uint32_t u1 = (r == 0) ? 255u : ((meta[r] >> 16) & 0xFFu);
                uint32_t z1 = (r == 0) ? 255u : ((r == 2) ? 0u : ((meta[r] >> 24) & 0xFFu));
                meta[r] = (z1 << 24) | (u1 << 16) | (z0 << 8) | u0;
            }
        }
    }

    rwkv_pg_meta_b8_t mp[TNG];
    int fail = 0;

    rwkv_gemm_w4_pg_b_ctx_t bctx;
    memset(&bctx, 0, sizeof(bctx));
    bctx.w4_buf = w4;
    bctx.x_pack = xp_buf;
    bctx.m_pack = mp;
    bctx.M = TM;
    bctx.K = TK;
    for (int b = 0; b < 8; ++b) {
        bctx.y_acc[b] = yhb_base + b * TM;
        bctx.epi[b] = NULL;
    }

    rwkv_pool_session_begin(4);

    /* Tests 7 & 10: W4NF4 Unsigned u8 B=4 and B=8 (base_shift=6) */
    for (int b = 0; b < 8; ++b) {
        uint8_t *xb = xqb_base + b * TK;
        int32_t *yr = y_ref_b + b * TM;
        for (int g = 0; g < TNG; ++g) {
            int32_t gs = 0;
            for (int i = 0; i < 64; ++i) {
                st ^= st << 13; st ^= st >> 17; st ^= st << 5;
                uint8_t v = (uint8_t)(st & 0xFFu);
                xb[g * 64 + i] = v;
                gs += (int32_t)v;
            }
            mp[g].gsum[b] = gs;
            uint8_t sg = (uint8_t)(6u + ((g + b) & 7u));
            mp[g].gshift[b] = sg;
            mp[g].ground[b] = 1 << (sg - 1);
        }
        memset(yr, 0, TM * sizeof(int32_t));
        for (int mb = 0; mb < TMB; ++mb) {
            for (int gp = 0; gp < TGP; ++gp) {
                const uint8_t *blk = w4 + (mb * TGP + gp) * 17 * 128;
                const uint32_t *meta = (const uint32_t *)(blk + 16 * 128);
                for (int gl = 0; gl < 2; ++gl) {
                    int g = 2 * gp + gl;
                    for (int r = 0; r < 32; ++r) {
                        uint32_t m32 = meta[r];
                        uint32_t u = (gl == 0) ? (m32 & 0xFFu) : ((m32 >> 16) & 0xFFu);
                        uint32_t z = (gl == 0) ? ((m32 >> 8) & 0xFFu) : ((m32 >> 24) & 0xFFu);
                        int32_t acc = 0;
                        for (int p = 0; p < 8; ++p) {
                            const uint8_t *vp = blk + (gl * 8 + p) * 128 + r * 4;
                            for (int q = 0; q < 4; ++q) {
                                int lo = (int)RWKV_NF4_U8[vp[q] & 0x0Fu] - (int)z;
                                int hi = (int)RWKV_NF4_U8[vp[q] >> 4] - (int)z;
                                acc += lo * (int32_t)xb[g * 64 + p * 8 + q];
                                acc += hi * (int32_t)xb[g * 64 + p * 8 + 4 + q];
                            }
                        }
                        int32_t prod = acc * (int32_t)u + mp[g].ground[b];
                        yr[mb * 32 + r] += (prod >> mp[g].gshift[b]);
                    }
                }
            }
        }
    }
    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 4; ++b)
            xp_buf[k4 * 4 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_w4nf4_pg64_u8_b4_worker, &bctx);
    for (int b = 0; b < 4; ++b)
        for (int m = 0; m < TM; ++m)
            if (bctx.y_acc[b][m] != y_ref_b[b * TM + m]) fail = -107;

    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 8; ++b)
            xp_buf[k4 * 8 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_w4nf4_pg64_u8_b8_worker, &bctx);
    for (int b = 0; b < 8; ++b)
        for (int m = 0; m < TM; ++m)
            if (bctx.y_acc[b][m] != y_ref_b[b * TM + m]) fail = -110;

    /* Tests 8 & 11: W4NF4 Signed i8 B=4 and B=8 (base_shift=5) */
    for (int b = 0; b < 8; ++b) {
        int8_t *xb = (int8_t *)(xqb_base + b * TK);
        int32_t *yr = y_ref_b + b * TM;
        for (int g = 0; g < TNG; ++g) {
            int32_t gs = 0;
            for (int i = 0; i < 64; ++i) {
                st ^= st << 13; st ^= st >> 17; st ^= st << 5;
                int8_t v = (int8_t)((int)(st % 255u) - 127);
                xb[g * 64 + i] = v;
                gs += (int32_t)v;
            }
            mp[g].gsum[b] = gs;
            uint8_t sg = (uint8_t)(5u + ((g + b) & 7u));
            mp[g].gshift[b] = sg;
            mp[g].ground[b] = 1 << (sg - 1);
        }
        memset(yr, 0, TM * sizeof(int32_t));
        for (int mb = 0; mb < TMB; ++mb) {
            for (int gp = 0; gp < TGP; ++gp) {
                const uint8_t *blk = w4 + (mb * TGP + gp) * 17 * 128;
                const uint32_t *meta = (const uint32_t *)(blk + 16 * 128);
                for (int gl = 0; gl < 2; ++gl) {
                    int g = 2 * gp + gl;
                    for (int r = 0; r < 32; ++r) {
                        uint32_t m32 = meta[r];
                        uint32_t u = (gl == 0) ? (m32 & 0xFFu) : ((m32 >> 16) & 0xFFu);
                        uint32_t z = (gl == 0) ? ((m32 >> 8) & 0xFFu) : ((m32 >> 24) & 0xFFu);
                        int32_t acc = 0;
                        for (int p = 0; p < 8; ++p) {
                            const uint8_t *vp = blk + (gl * 8 + p) * 128 + r * 4;
                            for (int q = 0; q < 4; ++q) {
                                int lo = (int)RWKV_NF4_U8[vp[q] & 0x0Fu] - (int)z;
                                int hi = (int)RWKV_NF4_U8[vp[q] >> 4] - (int)z;
                                acc += lo * (int32_t)xb[g * 64 + p * 8 + q];
                                acc += hi * (int32_t)xb[g * 64 + p * 8 + 4 + q];
                            }
                        }
                        int32_t prod = acc * (int32_t)u + mp[g].ground[b];
                        yr[mb * 32 + r] += (prod >> mp[g].gshift[b]);
                    }
                }
            }
        }
    }
    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 4; ++b)
            xp_buf[k4 * 4 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_w4nf4_pg64_i8_b4_worker, &bctx);
    for (int b = 0; b < 4; ++b)
        for (int m = 0; m < TM; ++m)
            if (bctx.y_acc[b][m] != y_ref_b[b * TM + m]) fail = -108;

    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 8; ++b)
            xp_buf[k4 * 8 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_w4nf4_pg64_i8_b8_worker, &bctx);
    for (int b = 0; b < 8; ++b)
        for (int m = 0; m < TM; ++m)
            if (bctx.y_acc[b][m] != y_ref_b[b * TM + m]) fail = -111;

    /* Tests 9 & 12: W8-LoRA B=4 and B=8 */
    rwkv_gemm_i8_b_ctx_t lctx;
    memset(&lctx, 0, sizeof(lctx));
    lctx.w_packed = w4;
    lctx.x_pack = xp_buf;
    lctx.M = TM;
    lctx.K = TK;
    for (int b = 0; b < 8; ++b) {
        lctx.y_acc[b] = yhb_base + b * TM;
        lctx.epi[b] = NULL;
        const int8_t *xb = (const int8_t *)(xqb_base + b * TK);
        int32_t *yr = y_ref_b + b * TM;
        memset(yr, 0, TM * sizeof(int32_t));
        for (int mb = 0; mb < TMB; ++mb) {
            const int8_t *wm = (const int8_t *)(w4 + (size_t)mb * (TK / 4) * 128);
            for (int k = 0; k < TK / 4; ++k) {
                for (int r = 0; r < 32; ++r) {
                    const int8_t *wp = wm + k * 128 + r * 4;
                    for (int q = 0; q < 4; ++q) {
                        yr[mb * 32 + r] += (int32_t)wp[q] * (int32_t)xb[k * 4 + q];
                    }
                }
            }
        }
    }
    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 4; ++b)
            xp_buf[k4 * 4 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_i8_b4_worker, &lctx);
    for (int b = 0; b < 4; ++b)
        for (int m = 0; m < TM; ++m)
            if (lctx.y_acc[b][m] != y_ref_b[b * TM + m]) fail = -109;

    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 8; ++b)
            xp_buf[k4 * 8 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_i8_b8_worker, &lctx);
    for (int b = 0; b < 8; ++b)
        for (int m = 0; m < TM; ++m)
            if (lctx.y_acc[b][m] != y_ref_b[b * TM + m]) fail = -112;

    /* Tests 13 & 14: W8A8+PG64 batched v1 (B=4 and B=8) */
    rwkv_gemm_i8_pg_b_ctx_t pctx;
    memset(&pctx, 0, sizeof(pctx));
    pctx.w_packed = w4;
    pctx.x_pack = xp_buf;
    pctx.m_pack = mp;
    pctx.M = TM;
    pctx.K = TK;
    for (int b = 0; b < 8; ++b) {
        pctx.y_acc[b] = yhb_base + b * TM;
        pctx.epi[b] = NULL;
        const int8_t *xb = (const int8_t *)(xqb_base + b * TK);
        int32_t *yr = y_ref_b + b * TM;
        memset(yr, 0, TM * sizeof(int32_t));
        for (int mb = 0; mb < TMB; ++mb) {
            const int8_t *wm = (const int8_t *)(w4 + (size_t)mb * (TK / 4) * 128);
            for (int g = 0; g < TNG; ++g) {
                for (int r = 0; r < 32; ++r) {
                    int32_t gacc = 0;
                    for (int k = 0; k < 16; ++k) {
                        const int8_t *wp = wm + (g * 16 + k) * 128 + r * 4;
                        for (int q = 0; q < 4; ++q) {
                            gacc += (int32_t)wp[q] * (int32_t)xb[g * 64 + k * 4 + q];
                        }
                    }
                    yr[mb * 32 + r] += ((gacc + mp[g].ground[b]) >> mp[g].gshift[b]);
                }
            }
        }
    }
    pctx.B = 4;
    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 4; ++b)
            xp_buf[k4 * 4 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_i8_pg64_b_worker, &pctx);
    for (int b = 0; b < 4; ++b)
        for (int m = 0; m < TM; ++m)
            if (pctx.y_acc[b][m] != y_ref_b[b * TM + m]) fail = -113;

    pctx.B = 8;
    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 8; ++b)
            xp_buf[k4 * 8 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_i8_pg64_b_worker, &pctx);
    rwkv_pool_session_end();
    for (int b = 0; b < 8; ++b)
        for (int m = 0; m < TM; ++m)
            if (pctx.y_acc[b][m] != y_ref_b[b * TM + m]) fail = -114;

    free(w4_raw); free(xqb_raw); free(xp_buf); free(yhb_raw); free(y_ref_b);
    return fail;
}

/* Phase 4: On-DSP bit-exactness self-test for small-M K-split 4T workers (M=96 num_mb=3 & M=32 num_mb=1) */
static __attribute__((noinline)) int rwkv_selftest_ksplit(void) {
    enum { TM = 96, TK = 256, TMB = TM / 32, TNG = TK / 64, W_BYTES = TMB * (TK / 4) * 128 };
    uint8_t *w_raw   = (uint8_t *)malloc(W_BYTES + 128);
    uint8_t *xqb_raw = (uint8_t *)malloc(8 * TK + 128);
    uint32_t *xp_buf = (uint32_t *)malloc(8 * TK);
    uint8_t *yhb_raw = (uint8_t *)malloc(8 * TM * sizeof(int32_t) + 128);
    int32_t *y_ref   = (int32_t *)malloc(8 * TM * sizeof(int32_t));
    if (!w_raw || !xqb_raw || !xp_buf || !yhb_raw || !y_ref) {
        free(w_raw); free(xqb_raw); free(xp_buf); free(yhb_raw); free(y_ref);
        return -1;
    }
    uint8_t *w_buf    = (uint8_t *)(((uintptr_t)w_raw + 127u) & ~(uintptr_t)127u);
    uint8_t *xqb_base = (uint8_t *)(((uintptr_t)xqb_raw + 127u) & ~(uintptr_t)127u);
    int32_t *yhb_base = (int32_t *)(((uintptr_t)yhb_raw + 127u) & ~(uintptr_t)127u);

    uint32_t st = 0x4242F00Du;
    for (int i = 0; i < W_BYTES; ++i) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        w_buf[i] = (uint8_t)(st & 0xFFu);
    }
    for (int b = 0; b < 8; ++b) {
        int8_t *xb = (int8_t *)(xqb_base + b * TK);
        for (int i = 0; i < TK; ++i) {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            xb[i] = (int8_t)((int)(st % 255u) - 127);
        }
    }

    int fail = 0;
    rwkv_pool_session_begin(4);

    /* Reference for M=96 (num_mb=3) plain W8A8 across b=0..7 */
    for (int b = 0; b < 8; ++b) {
        const int8_t *xb = (const int8_t *)(xqb_base + b * TK);
        int32_t *yr = y_ref + b * TM;
        memset(yr, 0, TM * sizeof(int32_t));
        for (int mb = 0; mb < TMB; ++mb) {
            const int8_t *wm = (const int8_t *)(w_buf + (size_t)mb * (TK / 4) * 128);
            for (int k = 0; k < TK / 4; ++k) {
                for (int r = 0; r < 32; ++r) {
                    const int8_t *wp = wm + k * 128 + r * 4;
                    for (int q = 0; q < 4; ++q) yr[mb * 32 + r] += (int32_t)wp[q] * (int32_t)xb[k * 4 + q];
                }
            }
        }
    }

    /* Test 15: B=1 W8A8 K-split (M=96, num_mb=3) */
    memset(yhb_base, 0, TM * sizeof(int32_t));
    rwkv_gemv_i8_ctx_t ctx1 = { w_buf, xqb_base, yhb_base, TM, TK, NULL };
    rwkv_pool_dispatch(rwkv_gemv_i8_worker, &ctx1);
    for (int m = 0; m < TM; ++m) if (yhb_base[m] != y_ref[m]) fail = -115;

    /* Test 16: B=1 W8A8+PG64 K-split (M=32, num_mb=1) */
    uint8_t x_gshift[TNG];
    int32_t x_ground[TNG];
    for (int g = 0; g < TNG; ++g) {
        uint8_t sg = (uint8_t)((g & 3) * 2);
        x_gshift[g] = sg;
        x_ground[g] = (sg > 0) ? (1 << (sg - 1)) : 0;
    }
    int32_t y_pg_ref[32];
    memset(y_pg_ref, 0, sizeof(y_pg_ref));
    for (int g = 0; g < TNG; ++g) {
        for (int r = 0; r < 32; ++r) {
            int32_t gacc = 0;
            for (int k = 0; k < 16; ++k) {
                const int8_t *wp = (const int8_t *)(w_buf + (g * 16 + k) * 128 + r * 4);
                for (int q = 0; q < 4; ++q) gacc += (int32_t)wp[q] * (int32_t)((const int8_t *)xqb_base)[g * 64 + k * 4 + q];
            }
            y_pg_ref[r] += ((gacc + x_ground[g]) >> x_gshift[g]);
        }
    }
    memset(yhb_base, 0, 32 * sizeof(int32_t));
    rwkv_gemv_i8_pg_ctx_t ctx_pg = { w_buf, xqb_base, x_gshift, x_ground, yhb_base, 32, TK, NULL };
    rwkv_pool_dispatch(rwkv_gemv_i8_pg64_worker, &ctx_pg);
    for (int m = 0; m < 32; ++m) if (yhb_base[m] != y_pg_ref[m]) fail = -116;

    /* Test 17 & 18: B=4 and B=8 W8-LoRA K-split (M=96, num_mb=3) */
    rwkv_gemm_i8_b_ctx_t lctx;
    memset(&lctx, 0, sizeof(lctx));
    lctx.w_packed = w_buf;
    lctx.x_pack = xp_buf;
    lctx.M = TM;
    lctx.K = TK;
    for (int b = 0; b < 8; ++b) {
        lctx.y_acc[b] = yhb_base + b * TM;
        lctx.epi[b] = NULL;
    }
    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 4; ++b)
            xp_buf[k4 * 4 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_i8_b4_worker, &lctx);
    for (int b = 0; b < 4; ++b)
        for (int m = 0; m < TM; ++m)
            if (lctx.y_acc[b][m] != y_ref[b * TM + m]) fail = -117;

    for (int k4 = 0; k4 < TK / 4; ++k4)
        for (int b = 0; b < 8; ++b)
            xp_buf[k4 * 8 + b] = ((const uint32_t *)(xqb_base + b * TK))[k4];
    memset(yhb_base, 0, 8 * TM * sizeof(int32_t));
    rwkv_pool_dispatch(rwkv_gemm_i8_b8_worker, &lctx);
    for (int b = 0; b < 8; ++b)
        for (int m = 0; m < TM; ++m)
            if (lctx.y_acc[b][m] != y_ref[b * TM + m]) fail = -118;

    rwkv_pool_session_end();
    free(w_raw); free(xqb_raw); free(xp_buf); free(yhb_raw); free(y_ref);
    return fail;
}

#endif /* RWKV_HVX_KERNEL_H */
