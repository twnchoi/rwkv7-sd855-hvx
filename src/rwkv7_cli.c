/* SPDX-License-Identifier: MIT */
/* ARM64 Android CLI host for RWKV-7 Hexagon v66 HVX CDSP engine. */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "rwkv7_hvx.h"
#include "remote.h"
#include "rpcmem.h"
#include "AEEStdErr.h"
#include "rwkv7_format.h"
#include "rwkv_tokenizer.h"

#define RWKV7_G1N_STOP_TOKEN_ID 10060

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int read_file_into(const char *path, uint8_t *dst, size_t expected_size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t done = 0;
    while (done < expected_size) {
        size_t chunk = expected_size - done;
        if (chunk > (4u << 20)) chunk = (4u << 20);
        size_t n = fread(dst + done, 1, chunk, fp);
        if (n == 0) { fclose(fp); return -2; }
        done += n;
    }
    fclose(fp);
    return 0;
}

static long get_file_size(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fclose(fp);
    return sz;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);

    const char *dev_dir_env = getenv("RWKV7_DEVICE_DIR");
    const char *dev_dir = (dev_dir_env && dev_dir_env[0]) ? dev_dir_env : "/data/local/tmp/rwkv7_hvx";
    char default_model_dir[512];
    char default_vocab_path[512];
    snprintf(default_model_dir, sizeof(default_model_dir), "%s/models/1.5b_c1f", dev_dir);
    snprintf(default_vocab_path, sizeof(default_vocab_path), "%s/models/rwkv_vocab_v20230424.txt", dev_dir);

    const char *model_dir_env = getenv("RWKV7_MODEL_DIR");
    const char *vocab_env = getenv("RWKV7_VOCAB");
    const char *model_dir = (model_dir_env && model_dir_env[0]) ? model_dir_env : default_model_dir;
    const char *vocab_path = (vocab_env && vocab_env[0]) ? vocab_env : default_vocab_path;
    const char *user_prompt = "The Eiffel Tower is in the city of";
    const char *eval_cases_path = NULL;
    const char *dump_logits_path = NULL;
    const char *ref_logits_path = NULL;
    int max_tokens = 64;
    int num_threads = 4;
    int stream_chunk = 0; /* 0 = single FastRPC call for peak tok/s */
    int chat_mode = 0;    /* 0=raw, 1=g1n think, 2=g1n fake-think */
    float temperature = 0.0f;
    float top_p = 0.8f;
    float rep_penalty = 1.0f;
    int seed = 42;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model-dir") && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab_path = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) user_prompt = argv[++i];
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) num_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stream-chunk") && i + 1 < argc) stream_chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temperature = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--rep-pen") && i + 1 < argc) rep_penalty = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chat")) chat_mode = 1;
        else if (!strcmp(argv[i], "--chat-fast")) chat_mode = 2;
        else if (!strcmp(argv[i], "--raw")) chat_mode = 0;
        else if (!strcmp(argv[i], "--eval-cases") && i + 1 < argc) eval_cases_path = argv[++i];
        else if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc) dump_logits_path = argv[++i];
        else if (!strcmp(argv[i], "--ref-logits") && i + 1 < argc) ref_logits_path = argv[++i];
    }
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > 4096) max_tokens = 4096;

    /* 1. Read header first to determine ION allocation sizes */
    char path_buf[512];
    snprintf(path_buf, sizeof(path_buf), "%s/model.meta", model_dir);
    long meta_sz = get_file_size(path_buf);
    if (meta_sz < (long)sizeof(rwkv7_header_t)) {
        printf("ERROR: cannot open %s\n", path_buf);
        return -1;
    }

    rwkv7_header_t hdr;
    rwkv7_layer_desc_t layer0;
    memset(&layer0, 0, sizeof(layer0));
    {
        FILE *fp = fopen(path_buf, "rb");
        if (!fp || fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
            fread(&layer0, 1, sizeof(layer0), fp) != sizeof(layer0)) {
            printf("ERROR: failed to read header\n");
            if (fp) fclose(fp);
            return -1;
        }
        fclose(fp);
    }
    if (memcmp(hdr.magic, RWKV7_MAGIC, 4) != 0 || hdr.version != RWKV7_FMT_VERSION) {
        printf("ERROR: invalid model.meta magic/version\n");
        return -1;
    }
    const char *body_str =
        (layer0.att_r.reserved == RWKV7_MAT_W8 && layer0.ffn_v.reserved == RWKV7_MAT_W8) ? "W8"
      : (layer0.att_r.reserved == RWKV7_MAT_W4NF4 && layer0.ffn_v.reserved == RWKV7_MAT_W4NF4) ? "W4NF4"
      : ((layer0.att_r.reserved != layer0.ffn_v.reserved) ? "MIX" : "W4");
    uint32_t hdt = rwkv7_get_head_dtype(&hdr);
    const char *head_str = (hdt == RWKV7_HEAD_W8) ? "W8"
                         : ((hdt == RWKV7_HEAD_W4NF4) ? "W4NF4" : "W4");

    printf("=== RWKV-7 Native Hexagon v66 CDSP Engine ===\n");
    printf("Model  : L=%u D=%u H=%ux%u FFN=%u V=%u | LoRA=(%u,%u,%u,%u) | chunks=%u | body=%s head=%s\n",
           hdr.n_layers, hdr.d_model, hdr.n_heads, hdr.head_dim, hdr.ffn_dim, hdr.vocab_size,
           hdr.rank_w, hdr.rank_a, hdr.rank_v, hdr.rank_g, hdr.num_chunks,
           body_str, head_str);

    /* 2. Open CDSP Unsigned PD */
    struct remote_rpc_control_unsigned_module umod;
    umod.domain = CDSP_DOMAIN_ID;
    umod.enable = 1;
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&umod, sizeof(umod));

    char uri[256];
    snprintf(uri, sizeof(uri), "%s%s", rwkv7_hvx_URI, CDSP_DOMAIN);
    remote_handle64 h = -1;
    if (rwkv7_hvx_open(uri, &h) != 0 || rwkv7_hvx_init(h, 4) != 0) {
        printf("ERROR: CDSP open/init failed\n");
        return -1;
    }

    /* 3. Allocate hot weight chunks first (flags=0 uncached ION for superpage priority) */
    double t_load0 = now_us();
    uint8_t *chunks[4] = {0, 0, 0, 0};
    int chunk_lens[4] = {0, 0, 0, 0};
    size_t total_ion = 0;

    for (uint32_t c = 0; c < 4; ++c) {
        if (c < hdr.num_chunks) {
            chunk_lens[c] = (int)hdr.chunk_sizes[c];
            chunks[c] = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, chunk_lens[c]);
            if (!chunks[c]) {
                printf("ERROR: ION alloc failed for w%u.bin (%u bytes)\n", c, hdr.chunk_sizes[c]);
                return -1;
            }
            snprintf(path_buf, sizeof(path_buf), "%s/w%u.bin", model_dir, c);
            if (read_file_into(path_buf, chunks[c], hdr.chunk_sizes[c]) != 0) {
                printf("ERROR: failed to read %s\n", path_buf);
                return -1;
            }
            total_ion += hdr.chunk_sizes[c];
        } else {
            chunk_lens[c] = 4096;
            chunks[c] = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, 4096);
        }
    }

    uint8_t *meta_buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, (int)meta_sz);
    snprintf(path_buf, sizeof(path_buf), "%s/model.meta", model_dir);
    if (!meta_buf || read_file_into(path_buf, meta_buf, (size_t)meta_sz) != 0) {
        printf("ERROR: failed to load model.meta\n");
        return -1;
    }
    total_ion += (size_t)meta_sz;

    size_t state_buf_sz = rwkv7_total_state_buf_bytes(&hdr);
    uint8_t *state_buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)state_buf_sz);
    if (!state_buf) {
        printf("ERROR: failed to alloc state_buf (%.2f MiB)\n", (double)state_buf_sz / 1048576.0);
        return -1;
    }
    memset(state_buf, 0, rwkv7_persistent_state_bytes(&hdr));
    total_ion += state_buf_sz;

    printf("Loaded : %.2f MiB ION (state+scratch %.2f MiB) in %.1f ms\n",
           (double)total_ion / 1048576.0, (double)state_buf_sz / 1048576.0,
           (now_us() - t_load0) / 1000.0);

    /* 3b. Batch logit evaluation mode (--eval-cases, stop_token=0) */
    if (eval_cases_path) {
        FILE *efp = fopen(eval_cases_path, "r");
        if (!efp) {
            printf("ERROR: cannot open eval cases %s\n", eval_cases_path);
            return -1;
        }
        FILE *dfp = NULL;
        if (dump_logits_path) {
            dfp = fopen(dump_logits_path, "wb");
            if (!dfp) {
                printf("ERROR: cannot open dump logits %s\n", dump_logits_path);
                fclose(efp);
                return -1;
            }
        }
        FILE *rfp = NULL;
        float *ref_buf = NULL;
        if (ref_logits_path) {
            rfp = fopen(ref_logits_path, "rb");
            if (!rfp) {
                printf("ERROR: cannot open ref logits %s\n", ref_logits_path);
                if (dfp) fclose(dfp);
                fclose(efp);
                return -1;
            }
            ref_buf = (float *)malloc((size_t)hdr.vocab_size * sizeof(float));
            if (!ref_buf) {
                printf("ERROR: OOM for ref_buf\n");
                fclose(rfp);
                if (dfp) fclose(dfp);
                fclose(efp);
                return -1;
            }
        }
        char line[16384];
        int case_ids[2048];
        int eval_out[4];
        float eval_diag[24];
        int num_cases = 0;
        int total_toks = 0;
        int64 total_eval_us = 0;
        double ew0 = now_us();
        const size_t persist_sz = rwkv7_persistent_state_bytes(&hdr);
        const size_t logits_off = rwkv7_logits_offset(&hdr);
        const int V = (int)hdr.vocab_size;

        while (fgets(line, sizeof(line), efp)) {
            char *p = line;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0' || *p == '\n' || *p == '\r' || *p == '#') continue;
            char mode_ch = *p++;
            if (mode_ch == 'R') {
                memset(state_buf, 0, persist_sz);
            } else if (mode_ch != 'C') {
                printf("ERROR: invalid eval line mode '%c'\n", mode_ch);
                free(ref_buf);
                if (rfp) fclose(rfp);
                if (dfp) fclose(dfp);
                fclose(efp);
                return -1;
            }
            /* Optional target token field: "T<id>" right after mode_ch, or default -1 */
            int target_id = -1;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == 'T') {
                char *endp = NULL;
                target_id = (int)strtol(p + 1, &endp, 10);
                p = endp;
            }
            int n_ids = 0;
            while (*p && n_ids < 2048) {
                while (*p == ' ' || *p == '\t') ++p;
                if (*p == '\0' || *p == '\n' || *p == '\r') break;
                char *endp = NULL;
                long v = strtol(p, &endp, 10);
                if (endp == p) break;
                case_ids[n_ids++] = (int)v;
                p = endp;
            }
            if (n_ids < 1) continue;

            int64 pus = 0, dus = 0;
            int gcnt = 0;
            memset(eval_diag, 0, sizeof(eval_diag));
            int err = rwkv7_hvx_run_steps(
                h, meta_buf, (int)meta_sz,
                chunks[0], chunk_lens[0], chunks[1], chunk_lens[1],
                chunks[2], chunk_lens[2], chunks[3], chunk_lens[3],
                state_buf, (int)state_buf_sz,
                case_ids, n_ids,
                eval_out, 1,
                eval_diag, 24,
                1, num_threads,
                0.0f, 1.0f, 1.0f, seed, 0,
                &pus, &dus, &gcnt
            );
            if (err != 0) {
                printf("ERROR: eval case %d failed (err=%d / 0x%x)\n", num_cases, err, (unsigned)err);
                free(ref_buf);
                if (rfp) fclose(rfp);
                if (dfp) fclose(dfp);
                fclose(efp);
                return -1;
            }
            const float *q = (const float *)(state_buf + logits_off);
            if (dfp) {
                if (fwrite(q, sizeof(float), (size_t)V, dfp) != (size_t)V) {
                    printf("ERROR: failed writing logits for case %d\n", num_cases);
                    free(ref_buf);
                    if (rfp) fclose(rfp);
                    fclose(dfp);
                    fclose(efp);
                    return -1;
                }
            }
            if (rfp) {
                if (fread(ref_buf, sizeof(float), (size_t)V, rfp) != (size_t)V) {
                    printf("ERROR: failed reading ref logits for case %d\n", num_cases);
                    free(ref_buf);
                    fclose(rfp);
                    if (dfp) fclose(dfp);
                    fclose(efp);
                    return -1;
                }
                double max_p = -1e300, max_q = -1e300;
                int p_top_id[5] = {-1,-1,-1,-1,-1};
                double p_top_v[5] = {-1e300,-1e300,-1e300,-1e300,-1e300};
                int q_top_id[5] = {-1,-1,-1,-1,-1};
                double q_top_v[5] = {-1e300,-1e300,-1e300,-1e300,-1e300};
                double dot = 0.0, np2 = 0.0, nq2 = 0.0, sum_abs = 0.0;
                for (int i = 0; i < V; ++i) {
                    double pv = (double)ref_buf[i];
                    double qv = (double)q[i];
                    if (pv > max_p) max_p = pv;
                    if (qv > max_q) max_q = qv;
                    dot += pv * qv;
                    np2 += pv * pv;
                    nq2 += qv * qv;
                    sum_abs += fabs(pv - qv);
                    if (pv > p_top_v[4]) {
                        int pos = 4;
                        p_top_v[4] = pv; p_top_id[4] = i;
                        while (pos > 0 && p_top_v[pos] > p_top_v[pos - 1]) {
                            double tv = p_top_v[pos - 1]; p_top_v[pos - 1] = p_top_v[pos]; p_top_v[pos] = tv;
                            int ti = p_top_id[pos - 1]; p_top_id[pos - 1] = p_top_id[pos]; p_top_id[pos] = ti;
                            pos--;
                        }
                    }
                    if (qv > q_top_v[4]) {
                        int pos = 4;
                        q_top_v[4] = qv; q_top_id[4] = i;
                        while (pos > 0 && q_top_v[pos] > q_top_v[pos - 1]) {
                            double tv = q_top_v[pos - 1]; q_top_v[pos - 1] = q_top_v[pos]; q_top_v[pos] = tv;
                            int ti = q_top_id[pos - 1]; q_top_id[pos - 1] = q_top_id[pos]; q_top_id[pos] = ti;
                            pos--;
                        }
                    }
                }
                double sum_ep = 0.0, sum_eq = 0.0;
                for (int i = 0; i < V; ++i) {
                    sum_ep += exp((double)ref_buf[i] - max_p);
                    sum_eq += exp((double)q[i] - max_q);
                }
                double lse_p = max_p + log(sum_ep);
                double lse_q = max_q + log(sum_eq);
                double kl_pq = 0.0, kl_qp = 0.0;
                for (int i = 0; i < V; ++i) {
                    double lp = (double)ref_buf[i] - lse_p;
                    double lq = (double)q[i] - lse_q;
                    kl_pq += exp(lp) * (lp - lq);
                    kl_qp += exp(lq) * (lq - lp);
                }
                double cos_sim = dot / (sqrt(np2) * sqrt(nq2) + 1e-12);
                double mae = sum_abs / (double)V;
                int hvx1_in_p5 = 0, p1_in_q5 = 0;
                for (int k = 0; k < 5; ++k) {
                    if (q_top_id[0] == p_top_id[k]) hvx1_in_p5 = 1;
                    if (p_top_id[0] == q_top_id[k]) p1_in_q5 = 1;
                }
                double nll_p = (target_id >= 0 && target_id < V) ? -((double)ref_buf[target_id] - lse_p) : 0.0;
                double nll_q = (target_id >= 0 && target_id < V) ? -((double)q[target_id] - lse_q) : 0.0;
                printf("CASE %d %d %d %d %d %.8f %.8f %.8f %.6f %.8f %.8f\n",
                       num_cases, p_top_id[0], q_top_id[0], hvx1_in_p5, p1_in_q5,
                       kl_pq, kl_qp, cos_sim, mae, nll_p, nll_q);
            }
            total_eval_us += pus;
            total_toks += n_ids;
            num_cases++;
        }
        free(ref_buf);
        if (rfp) fclose(rfp);
        if (dfp) fclose(dfp);
        fclose(efp);
        double ew_ms = (now_us() - ew0) / 1000.0;
        printf("Eval   : %d cases (%d tokens) | DSP %.1f ms | wall %.1f ms | ION %.2f MiB\n",
               num_cases, total_toks, (double)total_eval_us / 1000.0, ew_ms, (double)total_ion / 1048576.0);

        rpcmem_free(state_buf);
        rpcmem_free(meta_buf);
        for (int c = 0; c < 4; ++c) if (chunks[c]) rpcmem_free(chunks[c]);
        rwkv7_hvx_deinit(h);
        rwkv7_hvx_close(h);
        return 0;
    }

    /* 4. Load tokenizer & format prompt */
    rwkv_tokenizer_t tok;
    if (rwkv_tok_load(&tok, vocab_path) != 0) {
        printf("ERROR: failed to load vocab %s\n", vocab_path);
        return -1;
    }

    char full_prompt[8192];
    int stop_tok = 0;
    if (chat_mode == 1) {
        snprintf(full_prompt, sizeof(full_prompt), "User\xE2\x9C\xBF%s\xE2\x9C\xBF\nBot\xE2\x9C\xBF<think", user_prompt);
    } else if (chat_mode == 2) {
        snprintf(full_prompt, sizeof(full_prompt), "User\xE2\x9C\xBF%s\xE2\x9C\xBF\nBot\xE2\x9C\xBF<think></think", user_prompt);
    } else {
        snprintf(full_prompt, sizeof(full_prompt), "%s", user_prompt);
    }
    if (chat_mode != 0) {
        int st_ids[4];
        if (rwkv_tok_encode(&tok, "\xE2\x9C\xBF", st_ids, 4) == 1 && st_ids[0] == RWKV7_G1N_STOP_TOKEN_ID) {
            stop_tok = st_ids[0];
        }
    }

    int prompt_ids[2048];
    int prompt_len = rwkv_tok_encode(&tok, full_prompt, prompt_ids, 2048);
    if (prompt_len < 1) {
        printf("ERROR: prompt encoded to 0 tokens\n");
        return -1;
    }
    printf("Prompt : %d tokens | threads=%dT | temp=%.2f top_p=%.2f rep=%.2f | stream=%d | stop=%d\n",
           prompt_len, num_threads, temperature, top_p, rep_penalty, stream_chunk, stop_tok);
    printf("IDs    : [");
    for (int i = 0; i < prompt_len && i < 16; ++i) printf("%s%d", i ? ", " : "", prompt_ids[i]);
    if (prompt_len > 16) printf(", ...");
    printf("]\n");

    int *out_tokens = (int *)malloc((size_t)max_tokens * sizeof(int));
    float diag[24];
    memset(diag, 0, sizeof(diag));

    /* 5. Execute on CDSP (single-call batch OR streamed chunks) */
    int total_gen = 0;
    int64 total_prefill_us = 0;
    int64 total_decode_us = 0;
    double wall0 = now_us();

    printf("\n--- Output ---\n");
    if (chat_mode == 0) printf("%s", full_prompt);
    fflush(stdout);

    if (stream_chunk <= 0 || stream_chunk >= max_tokens) {
        int gen_cnt = 0;
        int err = rwkv7_hvx_run_steps(
            h, meta_buf, (int)meta_sz,
            chunks[0], chunk_lens[0], chunks[1], chunk_lens[1],
            chunks[2], chunk_lens[2], chunks[3], chunk_lens[3],
            state_buf, (int)state_buf_sz,
            prompt_ids, prompt_len,
            out_tokens, max_tokens,
            diag, 24,
            max_tokens, num_threads,
            temperature, top_p, rep_penalty, seed, stop_tok,
            &total_prefill_us, &total_decode_us, &gen_cnt
        );
        if (err != 0) {
            printf("\nERROR: rwkv7_hvx_run_steps failed (err=%d / 0x%x)\n", err, (unsigned)err);
            return -1;
        }
        total_gen = gen_cnt;
        for (int i = 0; i < gen_cnt; ++i) {
            if (out_tokens[i] == 0 || (stop_tok > 0 && out_tokens[i] == stop_tok)) break;
            rwkv_tok_print(&tok, out_tokens[i]);
        }
    } else {
        int cur_prompt[2048];
        memcpy(cur_prompt, prompt_ids, (size_t)prompt_len * sizeof(int));
        int cur_plen = prompt_len;
        int first_call = 1;

        while (total_gen < max_tokens) {
            int step = max_tokens - total_gen;
            if (step > stream_chunk) step = stream_chunk;
            int step_out[256];
            if (step > 256) step = 256;

            int64 pus = 0, dus = 0;
            int gcnt = 0;
            float tmp_diag[24];
            int err = rwkv7_hvx_run_steps(
                h, meta_buf, (int)meta_sz,
                chunks[0], chunk_lens[0], chunks[1], chunk_lens[1],
                chunks[2], chunk_lens[2], chunks[3], chunk_lens[3],
                state_buf, (int)state_buf_sz,
                cur_prompt, cur_plen,
                step_out, step,
                first_call ? diag : tmp_diag, 24,
                step, num_threads,
                temperature, top_p, rep_penalty, seed + total_gen, stop_tok,
                &pus, &dus, &gcnt
            );
            if (err != 0) {
                printf("\nERROR: rwkv7_hvx_run_steps failed (err=%d / 0x%x)\n", err, (unsigned)err);
                return -1;
            }
            if (first_call) {
                total_prefill_us += pus;
                total_decode_us += dus;
                first_call = 0;
            } else {
                /* Subsequent chunk's 1-token prompt is a decode step */
                total_decode_us += pus + dus;
            }
            int hit_stop = 0;
            for (int i = 0; i < gcnt; ++i) {
                out_tokens[total_gen++] = step_out[i];
                if (step_out[i] == 0 || (stop_tok > 0 && step_out[i] == stop_tok)) {
                    hit_stop = 1;
                    break;
                }
                rwkv_tok_print(&tok, step_out[i]);
            }
            if (hit_stop || gcnt < step) break;
            cur_prompt[0] = step_out[gcnt - 1];
            cur_plen = 1;
        }
    }

    double wall_ms = (now_us() - wall0) / 1000.0;
    if (dump_logits_path) {
        FILE *dfp = fopen(dump_logits_path, "wb");
        if (dfp) {
            const float *logits_ptr = (const float *)(state_buf + rwkv7_logits_offset(&hdr));
            fwrite(logits_ptr, sizeof(float), hdr.vocab_size, dfp);
            fclose(dfp);
        } else {
            printf("WARNING: failed to write logits to %s\n", dump_logits_path);
        }
    }
    printf("\n--------------\n");

    /* 6. Top-5 first-token logits & throughput breakdown */
    printf("\nTop-5 Step-0 Logits: ");
    for (int i = 0; i < 5; ++i) {
        int tid = (int)diag[i];
        printf("[%d]=%.2f ", tid, diag[8 + i]);
    }
    printf("\n");

    int decode_steps = (total_gen > 1) ? (total_gen - 1) : 1;
    double pf_ms = (double)total_prefill_us / 1000.0;
    double dc_ms = (double)total_decode_us / 1000.0;
    double rpc_ms = wall_ms - (pf_ms + dc_ms);

    printf("Prefill : %d tok in %.1f ms (%.2f tok/s, %.2f ms/tok)\n",
           prompt_len, pf_ms, (pf_ms > 0) ? (prompt_len * 1000.0 / pf_ms) : 0.0, pf_ms / prompt_len);
    printf("Decode  : %d tok (%d steps) in %.1f ms (%.2f tok/s, %.2f ms/tok)\n",
           total_gen, decode_steps, dc_ms,
           (dc_ms > 0) ? (decode_steps * 1000.0 / dc_ms) : 0.0, dc_ms / decode_steps);
    printf("Profile (ms/tok): %s-Body=%.2f | W8-LoRA=%.2f | WKV7=%.2f | Nonlin/LN=%.2f | Q/DQ=%.2f | Head-%s=%.2f | Head-Post=%.2f | Emb=%.2f\n",
           body_str, diag[16], diag[17], diag[18], diag[19], diag[20],
           head_str, diag[21], diag[22], diag[23]);
    printf("Total   : wall %.1f ms (RPC+SMMU ~%.1f ms) | E2E %.2f tok/s\n",
           wall_ms, rpc_ms, (wall_ms > 0) ? ((prompt_len + decode_steps) * 1000.0 / wall_ms) : 0.0);

    free(out_tokens);
    rwkv_tok_free(&tok);
    rpcmem_free(state_buf);
    rpcmem_free(meta_buf);
    for (int c = 0; c < 4; ++c) if (chunks[c]) rpcmem_free(chunks[c]);
    rwkv7_hvx_deinit(h);
    rwkv7_hvx_close(h);
    return 0;
}
