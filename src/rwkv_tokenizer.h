#ifndef RWKV_TOKENIZER_H
#define RWKV_TOKENIZER_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define RWKV_VOCAB_MAX 65536

/* Compact CSR Trie node (12 bytes/node) + split edge arrays (5 bytes/edge).
 * Replaces 2056 B/node next[256] pointer trie (~535 MiB -> < 5 MiB RSS). */
typedef struct {
    uint32_t edge_off;
    int32_t  token_id; /* -1 if non-terminal */
    uint16_t edge_cnt;
    uint16_t pad;
} rwkv_csr_node_t;

typedef struct {
    uint8_t *str_arena;
    size_t   str_used;
    size_t   str_cap;
    uint32_t tok_off[RWKV_VOCAB_MAX];
    uint16_t tok_len[RWKV_VOCAB_MAX];
    int      vocab_count;

    uint32_t         root_next[256]; /* 0 = none, else node index >= 1 */
    rwkv_csr_node_t *nodes;
    uint8_t         *edge_ch;
    uint32_t        *edge_child;
    uint32_t         num_nodes;
    uint32_t         num_edges;
} rwkv_tokenizer_t;

typedef struct {
    int32_t  token_id;
    uint32_t first_child;
    uint32_t next_sibling;
    uint8_t  ch;
    uint8_t  pad[3];
} rwkv_tmp_node_t;

static int rwkv_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int rwkv_encode_utf8(uint32_t cp, uint8_t *out) {
    if (cp <= 0x7Fu) {
        out[0] = (uint8_t)cp;
        return 1;
    } else if (cp <= 0x7FFu) {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp <= 0xFFFFu) {
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    } else {
        out[0] = (uint8_t)(0xF0u | (cp >> 18));
        out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 4;
    }
}

static int rwkv_parse_py_literal(const char *s, int slen, uint8_t *out, int out_cap) {
    int is_bytes = 0;
    int i = 0;
    if (slen >= 3 && s[0] == 'b' && (s[1] == '\'' || s[1] == '"')) {
        is_bytes = 1;
        i = 2;
    } else if (slen >= 2 && (s[0] == '\'' || s[0] == '"')) {
        i = 1;
    } else {
        return -1;
    }
    int end = slen - 1;
    int n = 0;

    while (i < end && n + 4 <= out_cap) {
        if (s[i] == '\\' && i + 1 < end) {
            char c = s[i + 1];
            if (c == 'n')      { out[n++] = '\n'; i += 2; }
            else if (c == 'r') { out[n++] = '\r'; i += 2; }
            else if (c == 't') { out[n++] = '\t'; i += 2; }
            else if (c == '\\'){ out[n++] = '\\'; i += 2; }
            else if (c == '\''){ out[n++] = '\''; i += 2; }
            else if (c == '"') { out[n++] = '"';  i += 2; }
            else if (c == '0') { out[n++] = 0;    i += 2; }
            else if (c == 'a') { out[n++] = '\a'; i += 2; }
            else if (c == 'b') { out[n++] = '\b'; i += 2; }
            else if (c == 'f') { out[n++] = '\f'; i += 2; }
            else if (c == 'v') { out[n++] = '\v'; i += 2; }
            else if (c == 'x' && i + 3 < end) {
                int h1 = rwkv_hex_val(s[i + 2]), h2 = rwkv_hex_val(s[i + 3]);
                if (h1 >= 0 && h2 >= 0) {
                    uint32_t v = (uint32_t)((h1 << 4) | h2);
                    if (is_bytes) out[n++] = (uint8_t)v;
                    else n += rwkv_encode_utf8(v, out + n);
                    i += 4;
                } else { out[n++] = (uint8_t)s[i++]; }
            } else if (c == 'u' && i + 5 < end) {
                uint32_t cp = 0;
                int ok = 1;
                for (int k = 0; k < 4; ++k) {
                    int hv = rwkv_hex_val(s[i + 2 + k]);
                    if (hv < 0) ok = 0;
                    cp = (cp << 4) | (uint32_t)(hv & 0xF);
                }
                if (ok) { n += rwkv_encode_utf8(cp, out + n); i += 6; }
                else { out[n++] = (uint8_t)s[i++]; }
            } else if (c == 'U' && i + 9 < end) {
                uint32_t cp = 0;
                int ok = 1;
                for (int k = 0; k < 8; ++k) {
                    int hv = rwkv_hex_val(s[i + 2 + k]);
                    if (hv < 0) ok = 0;
                    cp = (cp << 4) | (uint32_t)(hv & 0xF);
                }
                if (ok) { n += rwkv_encode_utf8(cp, out + n); i += 10; }
                else { out[n++] = (uint8_t)s[i++]; }
            } else {
                out[n++] = (uint8_t)c;
                i += 2;
            }
        } else {
            out[n++] = (uint8_t)s[i++];
        }
    }
    return n;
}

static uint32_t rwkv_tmp_alloc(rwkv_tmp_node_t **pool, uint32_t *used, uint32_t *cap, uint8_t ch) {
    if (*used >= *cap) {
        uint32_t ncap = (*cap == 0) ? 131072u : (*cap * 2u);
        rwkv_tmp_node_t *np = (rwkv_tmp_node_t *)realloc(*pool, (size_t)ncap * sizeof(rwkv_tmp_node_t));
        if (!np) return 0;
        *pool = np;
        *cap = ncap;
    }
    uint32_t idx = (*used)++;
    (*pool)[idx].token_id = -1;
    (*pool)[idx].first_child = 0;
    (*pool)[idx].next_sibling = 0;
    (*pool)[idx].ch = ch;
    return idx;
}

static void rwkv_tok_free(rwkv_tokenizer_t *t) {
    free(t->str_arena);
    free(t->nodes);
    free(t->edge_ch);
    free(t->edge_child);
    memset(t, 0, sizeof(*t));
}

static int rwkv_tok_load(rwkv_tokenizer_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    t->str_cap = 1024u * 1024u;
    t->str_arena = (uint8_t *)malloc(t->str_cap);
    if (!t->str_arena) { fclose(fp); return -2; }

    rwkv_tmp_node_t *tmp_pool = NULL;
    uint32_t tmp_used = 0, tmp_cap = 0;
    if (rwkv_tmp_alloc(&tmp_pool, &tmp_used, &tmp_cap, 0) != 0 || tmp_used != 1) {
        fclose(fp);
        rwkv_tok_free(t);
        return -2;
    }

    char line[4096];
    uint8_t buf[1024];
    int mismatches = 0;

    while (fgets(line, sizeof(line), fp)) {
        int len = (int)strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;

        char *sp1 = strchr(line, ' ');
        char *sp2 = strrchr(line, ' ');
        if (!sp1 || !sp2 || sp1 >= sp2) continue;

        int id = atoi(line);
        int exp_len = atoi(sp2 + 1);
        if (id < 0 || id >= RWKV_VOCAB_MAX) continue;

        int blen = rwkv_parse_py_literal(sp1 + 1, (int)(sp2 - (sp1 + 1)), buf, (int)sizeof(buf));
        if (blen <= 0) continue;
        if (blen != exp_len) mismatches++;

        if (t->str_used + (size_t)blen > t->str_cap) {
            size_t ncap = t->str_cap * 2u;
            while (ncap < t->str_used + (size_t)blen) ncap *= 2u;
            uint8_t *na = (uint8_t *)realloc(t->str_arena, ncap);
            if (!na) { free(tmp_pool); fclose(fp); rwkv_tok_free(t); return -2; }
            t->str_arena = na;
            t->str_cap = ncap;
        }
        t->tok_off[id] = (uint32_t)t->str_used;
        t->tok_len[id] = (uint16_t)blen;
        memcpy(t->str_arena + t->str_used, buf, (size_t)blen);
        t->str_used += (size_t)blen;
        t->vocab_count++;

        /* Depth-1 direct root_next[256] */
        uint8_t b0 = buf[0];
        uint32_t cur = t->root_next[b0];
        if (cur == 0) {
            cur = rwkv_tmp_alloc(&tmp_pool, &tmp_used, &tmp_cap, b0);
            if (cur == 0) { free(tmp_pool); fclose(fp); rwkv_tok_free(t); return -2; }
            t->root_next[b0] = cur;
        }

        /* Depth >= 2: sorted linked sibling list */
        for (int i = 1; i < blen; ++i) {
            uint8_t b = buf[i];
            uint32_t prev = 0;
            uint32_t ch_idx = tmp_pool[cur].first_child;
            while (ch_idx != 0 && tmp_pool[ch_idx].ch < b) {
                prev = ch_idx;
                ch_idx = tmp_pool[ch_idx].next_sibling;
            }
            if (ch_idx != 0 && tmp_pool[ch_idx].ch == b) {
                cur = ch_idx;
            } else {
                uint32_t nn = rwkv_tmp_alloc(&tmp_pool, &tmp_used, &tmp_cap, b);
                if (nn == 0) { free(tmp_pool); fclose(fp); rwkv_tok_free(t); return -2; }
                tmp_pool[nn].next_sibling = ch_idx;
                if (prev == 0) tmp_pool[cur].first_child = nn;
                else tmp_pool[prev].next_sibling = nn;
                cur = nn;
            }
        }
        tmp_pool[cur].token_id = id;
    }
    fclose(fp);

    /* Shrink string arena to exact size */
    if (t->str_used > 0) {
        uint8_t *na = (uint8_t *)realloc(t->str_arena, t->str_used);
        if (na) { t->str_arena = na; t->str_cap = t->str_used; }
    }

    /* Count total non-root edges and flatten into CSR arrays */
    uint32_t total_edges = 0;
    for (uint32_t i = 1; i < tmp_used; ++i) {
        for (uint32_t c = tmp_pool[i].first_child; c != 0; c = tmp_pool[c].next_sibling) {
            total_edges++;
        }
    }

    t->num_nodes = tmp_used;
    t->num_edges = total_edges;
    t->nodes = (rwkv_csr_node_t *)malloc((size_t)tmp_used * sizeof(rwkv_csr_node_t));
    t->edge_ch = (uint8_t *)malloc((size_t)(total_edges ? total_edges : 1u) * sizeof(uint8_t));
    t->edge_child = (uint32_t *)malloc((size_t)(total_edges ? total_edges : 1u) * sizeof(uint32_t));
    if (!t->nodes || !t->edge_ch || !t->edge_child) {
        free(tmp_pool);
        rwkv_tok_free(t);
        return -2;
    }

    t->nodes[0].edge_off = 0;
    t->nodes[0].token_id = -1;
    t->nodes[0].edge_cnt = 0;
    t->nodes[0].pad = 0;

    uint32_t eoff = 0;
    for (uint32_t i = 1; i < tmp_used; ++i) {
        t->nodes[i].edge_off = eoff;
        t->nodes[i].token_id = tmp_pool[i].token_id;
        uint32_t cnt = 0;
        for (uint32_t c = tmp_pool[i].first_child; c != 0; c = tmp_pool[c].next_sibling) {
            t->edge_ch[eoff] = tmp_pool[c].ch;
            t->edge_child[eoff] = c;
            eoff++;
            cnt++;
        }
        t->nodes[i].edge_cnt = (uint16_t)cnt;
        t->nodes[i].pad = 0;
    }

    free(tmp_pool);

    if (mismatches > 0) {
        fprintf(stderr, "[Tokenizer] warning: %d byte-length mismatches (loaded %d tokens)\n",
                mismatches, t->vocab_count);
    }
    return 0;
}

static inline uint32_t rwkv_csr_find_child(const rwkv_tokenizer_t *t, uint32_t node_idx, uint8_t b) {
    const rwkv_csr_node_t *nd = &t->nodes[node_idx];
    uint32_t cnt = nd->edge_cnt;
    if (cnt == 0) return 0;
    const uint8_t *chs = t->edge_ch + nd->edge_off;
    const uint32_t *children = t->edge_child + nd->edge_off;
    if (cnt <= 8) {
        for (uint32_t i = 0; i < cnt; ++i) {
            if (chs[i] == b) return children[i];
            if (chs[i] > b) return 0;
        }
        return 0;
    }
    uint32_t lo = 0, hi = cnt;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        uint8_t mc = chs[mid];
        if (mc < b) lo = mid + 1;
        else if (mc > b) hi = mid;
        else return children[mid];
    }
    return 0;
}

static int rwkv_tok_encode(const rwkv_tokenizer_t *t, const char *text, int *out_ids, int max_ids) {
    const uint8_t *s = (const uint8_t *)text;
    int len = (int)strlen(text);
    int pos = 0;
    int cnt = 0;

    while (pos < len && cnt < max_ids) {
        uint32_t cur = t->root_next[s[pos]];
        if (cur == 0) {
            pos++;
            continue;
        }
        int best_id = -1;
        int best_end = pos;
        int p = pos + 1;
        if (t->nodes[cur].token_id >= 0) {
            best_id = t->nodes[cur].token_id;
            best_end = p;
        }
        while (p < len) {
            uint32_t nxt = rwkv_csr_find_child(t, cur, s[p]);
            if (nxt == 0) break;
            cur = nxt;
            p++;
            if (t->nodes[cur].token_id >= 0) {
                best_id = t->nodes[cur].token_id;
                best_end = p;
            }
        }
        if (best_id < 0) {
            pos++;
        } else {
            out_ids[cnt++] = best_id;
            pos = best_end;
        }
    }
    return cnt;
}

static void rwkv_tok_print(const rwkv_tokenizer_t *t, int id) {
    if (id <= 0 || id >= RWKV_VOCAB_MAX || t->tok_len[id] == 0) return;
    fwrite(t->str_arena + t->tok_off[id], 1, (size_t)t->tok_len[id], stdout);
    fflush(stdout);
}

#endif /* RWKV_TOKENIZER_H */
