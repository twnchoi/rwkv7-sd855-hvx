#ifndef RWKV7_FORMAT_H
#define RWKV7_FORMAT_H

#include <stdint.h>
#include <stddef.h>

#define RWKV7_MAGIC          "RK7H"
#define RWKV7_FMT_VERSION    2u
#define RWKV7_INVALID_U32    0xFFFFFFFFu
#define RWKV7_MAX_W4_GROUPS  256 /* K <= 16384 */
#define RWKV7_PREFILL_B_MAX  8   /* Max chunk batch size for W4NF4/W8-LoRA prefill */

#define RWKV7_EMB_INT8    1u
#define RWKV7_EMB_W4G64   2u

/* Encoded in upper byte of header.emb_dtype: (head_dtype << 8) | emb_dtype.
 * Preserves exact 128B header and 100% backward compatibility with legacy v2 (head_dtype=0 -> W4G64). */
#define RWKV7_HEAD_W4G64  0u
#define RWKV7_HEAD_W8     2u
#define RWKV7_HEAD_W4NF4  3u

/* Encoded in rwkv7_mat_desc_t.reserved (0=legacy W4G64, 1=W8A8, 2=W4NF4 C1f) */
#define RWKV7_MAT_W4G64   0u
#define RWKV7_MAT_W8      1u
#define RWKV7_MAT_W4NF4   2u

typedef struct {
    uint32_t chunk_id;   /* 0..3, RWKV7_INVALID_U32 if unused */
    uint32_t w_off;      /* 128B-aligned byte offset in w{chunk_id}.bin */
    uint32_t scale_off;  /* byte offset in model.meta (float32[M]) */
    uint32_t reserved;   /* matrix dtype: RWKV7_MAT_W4G64 (0) or RWKV7_MAT_W8 (1) */
} rwkv7_mat_desc_t;      /* 16 bytes */

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t ffn_dim;
    uint32_t vocab_size;

    uint32_t rank_w;
    uint32_t rank_a;
    uint32_t rank_v;
    uint32_t rank_g;
    uint32_t rank_w_pad;
    uint32_t rank_a_pad;
    uint32_t rank_v_pad;
    uint32_t rank_g_pad;

    uint32_t num_chunks;
    uint32_t chunk_sizes[4];

    uint32_t emb_chunk_id;
    uint32_t emb_off;
    uint32_t emb_scale_off;
    uint32_t emb_dtype;

    uint32_t head_chunk_id;
    uint32_t head_off;
    uint32_t head_scale_off;

    uint32_t ln0_w_off;
    uint32_t ln0_b_off;
    uint32_t ln_out_w_off;
    uint32_t ln_out_b_off;
} rwkv7_header_t;        /* 128 bytes */

typedef struct {
    /* 6 W4A8 Group-64 matrices */
    rwkv7_mat_desc_t att_r;
    rwkv7_mat_desc_t att_k;
    rwkv7_mat_desc_t att_v;
    rwkv7_mat_desc_t att_o;
    rwkv7_mat_desc_t ffn_k;
    rwkv7_mat_desc_t ffn_v;

    /* 8 W8A8 LoRA matrices (v1/v2 invalid on layer 0) */
    rwkv7_mat_desc_t w1;
    rwkv7_mat_desc_t w2;
    rwkv7_mat_desc_t a1;
    rwkv7_mat_desc_t a2;
    rwkv7_mat_desc_t v1;
    rwkv7_mat_desc_t v2;
    rwkv7_mat_desc_t g1;
    rwkv7_mat_desc_t g2;

    /* 19 FP32 vector byte offsets in model.meta (v0 invalid on layer 0) */
    uint32_t ln1_w;
    uint32_t ln1_b;
    uint32_t ln2_w;
    uint32_t ln2_b;
    uint32_t ln_x_w;
    uint32_t ln_x_b;
    uint32_t x_r;
    uint32_t x_w;
    uint32_t x_k;
    uint32_t x_v;
    uint32_t x_a;
    uint32_t x_g;
    uint32_t w0;
    uint32_t a0;
    uint32_t v0;
    uint32_t k_k;
    uint32_t k_a;
    uint32_t r_k;
    uint32_t ffn_x_k;
    uint32_t reserved[5];
} rwkv7_layer_desc_t;    /* 320 bytes */

static inline uint32_t rwkv7_get_emb_dtype(const rwkv7_header_t *h) {
    return h->emb_dtype & 0xFFu;
}

static inline uint32_t rwkv7_get_head_dtype(const rwkv7_header_t *h) {
    uint32_t hd = (h->emb_dtype >> 8) & 0xFFu;
    if (hd == RWKV7_HEAD_W8) return RWKV7_HEAD_W8;
    if (hd == RWKV7_HEAD_W4NF4) return RWKV7_HEAD_W4NF4;
    return RWKV7_HEAD_W4G64;
}

static inline size_t rwkv7_align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

typedef struct {
    int32_t max_abs;
    int32_t exp;
} rwkv7_wkv_meta_t; /* 8 bytes per head */

static inline size_t rwkv7_rep_bitset_offset(const rwkv7_header_t *h) {
    size_t s_att = (size_t)h->n_layers * (size_t)h->d_model * sizeof(float);
    size_t s_ffn = (size_t)h->n_layers * (size_t)h->d_model * sizeof(float);
    size_t s_wkv = (size_t)h->n_layers * (size_t)h->n_heads * (size_t)h->head_dim * (size_t)h->head_dim * sizeof(int32_t);
    return rwkv7_align_up(s_att + s_ffn + s_wkv, 128);
}

static inline size_t rwkv7_wkv_meta_offset(const rwkv7_header_t *h) {
    size_t rep_bytes = rwkv7_align_up(((size_t)h->vocab_size + 7u) >> 3, 128);
    return rwkv7_rep_bitset_offset(h) + rep_bytes;
}

static inline size_t rwkv7_persistent_state_bytes(const rwkv7_header_t *h) {
    size_t meta_bytes = rwkv7_align_up((size_t)h->n_layers * (size_t)h->n_heads * sizeof(rwkv7_wkv_meta_t), 128);
    return rwkv7_wkv_meta_offset(h) + meta_bytes;
}

static inline size_t rwkv7_logits_offset(const rwkv7_header_t *h) {
    size_t max_m = (h->vocab_size > h->ffn_dim) ? h->vocab_size : h->ffn_dim;
    return rwkv7_persistent_state_bytes(h) + rwkv7_align_up(max_m * sizeof(int32_t), 128);
}

static inline size_t rwkv7_total_state_buf_bytes(const rwkv7_header_t *h) {
    size_t persist = rwkv7_persistent_state_bytes(h);
    size_t max_m = (h->vocab_size > h->ffn_dim) ? h->vocab_size : h->ffn_dim;
    size_t max_k = (h->ffn_dim > h->d_model) ? h->ffn_dim : h->d_model;
    size_t scr = 0;
    scr += rwkv7_align_up(max_m * sizeof(int32_t), 128);
    scr += rwkv7_align_up((size_t)h->vocab_size * sizeof(float), 128);
    scr += rwkv7_align_up(max_k, 128);
    scr += rwkv7_align_up((size_t)h->ffn_dim * sizeof(float), 128);
    scr += 18 * rwkv7_align_up((size_t)h->d_model * sizeof(float), 128);
    /* Phase 3: B_MAX=8 chunked prefill scratch (appended AFTER work[18] to keep rwkv7_logits_offset() invariant).
     * Each per-token stride adds +128B cache-coloring padding to eliminate power-of-2 L1D set aliasing across b=0..7. */
    scr += RWKV7_PREFILL_B_MAX * (rwkv7_align_up(max_k * sizeof(int32_t), 128) + 128);                 /* y_acc_b8 */
    scr += RWKV7_PREFILL_B_MAX * (rwkv7_align_up(max_k, 128) + 128);                                   /* x_q_b8 */
    scr += RWKV7_PREFILL_B_MAX * (rwkv7_align_up((size_t)h->ffn_dim * sizeof(float), 128) + 128);      /* ffn_k_b8 */
    scr += 16 * RWKV7_PREFILL_B_MAX * (rwkv7_align_up((size_t)h->d_model * sizeof(float), 128) + 128); /* work_b8 */
    scr += RWKV7_PREFILL_B_MAX * (rwkv7_align_up(RWKV7_MAX_W4_GROUPS * sizeof(int32_t), 128) + 128);   /* x_gsum_b8 */
    scr += RWKV7_PREFILL_B_MAX * (rwkv7_align_up(RWKV7_MAX_W4_GROUPS * sizeof(int32_t), 128) + 128);   /* x_ground_b8 */
    scr += RWKV7_PREFILL_B_MAX * (rwkv7_align_up(RWKV7_MAX_W4_GROUPS * sizeof(uint8_t), 128) + 128);   /* x_gshift_b8 */
    scr += rwkv7_align_up(RWKV7_PREFILL_B_MAX * max_k, 128);                                           /* x_pack_b8 */
    scr += rwkv7_align_up(RWKV7_MAX_W4_GROUPS * 72u, 128);                                             /* m_pack_b8 */
    return persist + scr;
}

#endif /* RWKV7_FORMAT_H */
