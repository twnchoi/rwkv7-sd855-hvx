#ifndef RWKV7_PROF_H
#define RWKV7_PROF_H

#include <stdint.h>

typedef struct {
    int64_t w4_body_us;
    int64_t w8_lora_us;
    int64_t wkv_us;
    int64_t nonlin_us;
    int64_t qdq_us;
    int64_t head_gemv_us;
    int64_t head_post_us;
    int64_t emb_us;
} rwkv7_prof_t;

static rwkv7_prof_t g_rwkv7_prof;
static int g_rwkv7_prof_en = 0;

#endif /* RWKV7_PROF_H */
