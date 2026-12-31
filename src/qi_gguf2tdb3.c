/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_gguf2tdb3.c — Zero-Dependency C11 GGUF -> .tdb3 (Base-3 3.5 bpw) Converter
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_gguf2tdb3.h"
#include "qi_base3.h"
#include "qi_bpe.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- GGUF Constants ---- */
enum {
    GGUF_T_UINT8   = 0,
    GGUF_T_INT8    = 1,
    GGUF_T_UINT16  = 2,
    GGUF_T_INT16   = 3,
    GGUF_T_UINT32  = 4,
    GGUF_T_INT32   = 5,
    GGUF_T_FLOAT32 = 6,
    GGUF_T_BOOL    = 7,
    GGUF_T_STRING  = 8,
    GGUF_T_ARRAY   = 9,
    GGUF_T_UINT64  = 10,
    GGUF_T_INT64   = 11,
    GGUF_T_FLOAT64 = 12
};

enum {
    GGML_T_F32  = 0,
    GGML_T_F16  = 1,
    GGML_T_Q8_0 = 8,
    GGML_T_Q4_K = 12,
    GGML_T_Q6_K = 14
};

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

/* Exact IEEE-754 FP16 -> FP32 conversion (zero HW dependencies) */
static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t fbits;
    if (exp == 0u) {
        if (mant == 0u) {
            fbits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            fbits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &fbits, sizeof(f));
    return f;
}

/* ---- GGML Row Dequantizers (F32, F16, Q8_0, Q4_K, Q6_K) ---- */

static size_t ggml_row_bytes(uint32_t ttype, uint32_t cols) {
    switch (ttype) {
        case GGML_T_F32:  return (size_t)cols * 4u;
        case GGML_T_F16:  return (size_t)cols * 2u;
        case GGML_T_Q8_0: return (size_t)(cols / 32u) * 34u;
        case GGML_T_Q4_K: return (size_t)(cols / 256u) * 144u;
        case GGML_T_Q6_K: return (size_t)(cols / 256u) * 210u;
        default:          return 0u;
    }
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)     | ((q[j]     >> 6) << 4));
    }
}

static int dequant_row(uint32_t ttype, const uint8_t *src, float *dst, uint32_t cols) {
    switch (ttype) {
        case GGML_T_F32:
            memcpy(dst, src, (size_t)cols * sizeof(float));
            return 0;

        case GGML_T_F16:
            for (uint32_t i = 0; i < cols; ++i) {
                uint16_t h;
                memcpy(&h, src + (size_t)i * 2u, 2u);
                dst[i] = fp16_to_fp32(h);
            }
            return 0;

        case GGML_T_Q8_0: {
            uint32_t nb = cols / 32u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + (size_t)b * 34u;
                uint16_t dh;
                memcpy(&dh, blk, 2u);
                float d = fp16_to_fp32(dh);
                const int8_t *qs = (const int8_t *)(blk + 2u);
                float *y = dst + (size_t)b * 32u;
                for (int i = 0; i < 32; ++i) y[i] = (float)qs[i] * d;
            }
            return 0;
        }

        case GGML_T_Q4_K: {
            uint32_t nb = cols / 256u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + (size_t)b * 144u;
                uint16_t dh, dminh;
                memcpy(&dh, blk, 2u);
                memcpy(&dminh, blk + 2u, 2u);
                float d    = fp16_to_fp32(dh);
                float dmin = fp16_to_fp32(dminh);
                const uint8_t *scales = blk + 4u;
                const uint8_t *q      = blk + 16u;
                float *y = dst + (size_t)b * 256u;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, scales, &sc1, &m1);
                    get_scale_min_k4(is + 1, scales, &sc2, &m2);
                    float d1 = d * (float)sc1, min1 = dmin * (float)m1;
                    float d2 = d * (float)sc2, min2 = dmin * (float)m2;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0x0Fu) - min1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)    - min2;
                    q += 32;
                    is += 2;
                }
            }
            return 0;
        }

        case GGML_T_Q6_K: {
            uint32_t nb = cols / 256u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *blk = src + (size_t)b * 210u;
                const uint8_t *ql = blk;
                const uint8_t *qh = blk + 128u;
                const int8_t  *sc = (const int8_t *)(blk + 192u);
                uint16_t dh;
                memcpy(&dh, blk + 208u, 2u);
                float d = fp16_to_fp32(dh);
                float *y = dst + (size_t)b * 256u;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                        y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                        y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                        y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return 0;
        }

        default:
            return -1;
    }
}

/* ---- Minimal GGUF Stream Reader over mmap ---- */

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} rd_t;

static int rd_bytes(rd_t *r, void *dst, size_t n) {
    if (r->pos + n > r->size) return -1;
    if (dst) memcpy(dst, r->base + r->pos, n);
    r->pos += n;
    return 0;
}

static int rd_u32(rd_t *r, uint32_t *v) { return rd_bytes(r, v, 4u); }
static int rd_u64(rd_t *r, uint64_t *v) { return rd_bytes(r, v, 8u); }
static int rd_f32(rd_t *r, float    *v) { return rd_bytes(r, v, 4u); }

static int rd_str_view(rd_t *r, const char **ptr, size_t *len) {
    uint64_t slen = 0;
    if (rd_u64(r, &slen) != 0) return -1;
    if (r->pos + (size_t)slen > r->size) return -1;
    if (ptr) *ptr = (const char *)(r->base + r->pos);
    if (len) *len = (size_t)slen;
    r->pos += (size_t)slen;
    return 0;
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_T_UINT8:  case GGUF_T_INT8:  case GGUF_T_BOOL: return 1u;
        case GGUF_T_UINT16: case GGUF_T_INT16: return 2u;
        case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: return 4u;
        case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: return 8u;
        default: return 0u;
    }
}

static int skip_gguf_val(rd_t *r, uint32_t t) {
    if (t == GGUF_T_STRING) return rd_str_view(r, NULL, NULL);
    if (t == GGUF_T_ARRAY) {
        uint32_t et = 0;
        uint64_t ln = 0;
        if (rd_u32(r, &et) != 0 || rd_u64(r, &ln) != 0) return -1;
        if (et == GGUF_T_STRING) {
            for (uint64_t i = 0; i < ln; ++i) {
                if (rd_str_view(r, NULL, NULL) != 0) return -1;
            }
            return 0;
        }
        size_t esz = gguf_scalar_size(et);
        if (esz == 0u) return -1;
        return rd_bytes(r, NULL, (size_t)ln * esz);
    }
    size_t sz = gguf_scalar_size(t);
    if (sz == 0u) return -1;
    return rd_bytes(r, NULL, sz);
}

typedef struct {
    char     name[96];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t ttype;
    uint64_t offset;
} gguf_tensor_t;

static const gguf_tensor_t *find_tensor(const gguf_tensor_t *ts, uint64_t n, const char *name) {
    for (uint64_t i = 0; i < n; ++i) {
        if (strcmp(ts[i].name, name) == 0) return &ts[i];
    }
    return NULL;
}

typedef struct {
    const char *ptr;
    uint16_t    len;
} str_slice_t;

/* Hash table: token string -> token_id (used once during GGUF merge encoding) */
typedef struct {
    uint64_t hash;
    uint32_t id;   /* 1-based (0 = empty) */
} tok_ht_slot_t;

static uint64_t fnv1a_slice(const char *s, size_t len) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= UINT64_C(1099511628211);
    }
    return h ? h : 1u;
}

static uint32_t lookup_tok_id(const tok_ht_slot_t *ht, uint32_t mask,
                              const str_slice_t *toks, const char *s, size_t len) {
    uint64_t h = fnv1a_slice(s, len);
    uint32_t idx = (uint32_t)h & mask;
    while (ht[idx].id != 0u) {
        uint32_t tid = ht[idx].id - 1u;
        if (ht[idx].hash == h && toks[tid].len == len && memcmp(toks[tid].ptr, s, len) == 0) {
            return tid;
        }
        idx = (idx + 1u) & mask;
    }
    return UINT32_MAX;
}

static int pwrite_all(int fd, const void *buf, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, p + done, len - done, (off_t)(off + done));
        if (n <= 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int write_b3_matrix(int out_fd,
                           uint64_t *out_off,
                           const uint8_t *data_base,
                           size_t data_avail,
                           const gguf_tensor_t *t,
                           uint32_t expected_rows,
                           uint32_t expected_cols) {
    if (!t || t->n_dims != 2u || t->dims[0] != expected_cols || t->dims[1] != expected_rows) {
        return -1;
    }
    size_t in_rbytes = ggml_row_bytes(t->ttype, expected_cols);
    if (in_rbytes == 0u) return -2;
    if (t->offset + (uint64_t)expected_rows * in_rbytes > data_avail) return -3;

    size_t n_blocks = expected_cols / QI_B3_BLOCK_SIZE;
    size_t out_rbytes = n_blocks * sizeof(qi_b3_block_t);

    float *f_row = (float *)malloc((size_t)expected_cols * sizeof(float));
    /* Batch 64 rows per pwrite for high Flash throughput */
    const uint32_t BATCH = 64u;
    qi_b3_block_t *b_batch = (qi_b3_block_t *)malloc((size_t)BATCH * out_rbytes);
    if (!f_row || !b_batch) {
        free(f_row);
        free(b_batch);
        return -4;
    }

    const uint8_t *src = data_base + t->offset;
    for (uint32_t r = 0; r < expected_rows; ) {
        uint32_t chunk = expected_rows - r;
        if (chunk > BATCH) chunk = BATCH;
        for (uint32_t k = 0; k < chunk; ++k) {
            if (dequant_row(t->ttype, src + (size_t)(r + k) * in_rbytes, f_row, expected_cols) != 0) {
                free(f_row);
                free(b_batch);
                return -5;
            }
            qi_b3_quantize_row(f_row, expected_cols, b_batch + (size_t)k * n_blocks);
        }
        size_t chunk_bytes = (size_t)chunk * out_rbytes;
        if (pwrite_all(out_fd, b_batch, chunk_bytes, *out_off) != 0) {
            free(f_row);
            free(b_batch);
            return -6;
        }
        *out_off += (uint64_t)chunk_bytes;
        r += chunk;
    }

    free(f_row);
    free(b_batch);
    *out_off = align_up_u64(*out_off, 64u);
    return 0;
}

static int write_f32_vec(int out_fd,
                         uint64_t *out_off,
                         const uint8_t *data_base,
                         size_t data_avail,
                         const gguf_tensor_t *t,
                         uint32_t expected_len) {
    if (!t || t->n_dims != 1u || t->dims[0] != expected_len) return -1;
    size_t in_bytes = ggml_row_bytes(t->ttype, expected_len);
    if (in_bytes == 0u || t->offset + in_bytes > data_avail) return -2;

    float *buf = (float *)malloc((size_t)expected_len * sizeof(float));
    if (!buf) return -3;
    if (dequant_row(t->ttype, data_base + t->offset, buf, expected_len) != 0) {
        free(buf);
        return -4;
    }
    int rc = pwrite_all(out_fd, buf, (size_t)expected_len * sizeof(float), *out_off);
    free(buf);
    if (rc != 0) return -5;
    *out_off = align_up_u64(*out_off + (uint64_t)expected_len * sizeof(float), 64u);
    return 0;
}

static int key_ends_with(const char *k, size_t klen, const char *suffix) {
    size_t slen = strlen(suffix);
    return (klen >= slen && memcmp(k + klen - slen, suffix, slen) == 0);
}

int qi_gguf_to_tdb3(const char *gguf_path,
                    const char *tdb3_path,
                    qi_convert_progress_cb progress_cb,
                    void *user_ctx,
                    char *err_buf,
                    size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (!gguf_path || !tdb3_path) return -1;

    int in_fd = open(gguf_path, O_RDONLY);
    if (in_fd < 0) {
        if (err_buf) snprintf(err_buf, err_cap, "Cannot open GGUF: %s", gguf_path);
        return -2;
    }
    struct stat st;
    if (fstat(in_fd, &st) != 0 || st.st_size < 64) {
        close(in_fd);
        return -3;
    }
    void *in_map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    if (in_map == MAP_FAILED) {
        close(in_fd);
        return -4;
    }

    rd_t rd = { (const uint8_t *)in_map, (size_t)st.st_size, 0u };
    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (rd_bytes(&rd, magic, 4u) != 0 || memcmp(magic, "GGUF", 4) != 0 ||
        rd_u32(&rd, &ver) != 0 || rd_u64(&rd, &n_tensors) != 0 || rd_u64(&rd, &n_kv) != 0) {
        if (err_buf) snprintf(err_buf, err_cap, "Invalid GGUF header");
        munmap(in_map, (size_t)st.st_size);
        close(in_fd);
        return -5;
    }

    qi_b3_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "QITDB3\0\0", 8);
    hdr.version     = QI_TDB3_VERSION;
    hdr.data_offset = QI_TDB3_PAGE_ALIGN;
    hdr.rms_eps     = 1e-6f;
    hdr.rope_theta  = 10000.0f;
    hdr.max_seq_len = 2048u;

    uint64_t alignment = 32u;
    int is_qwen2 = 0;
    str_slice_t *tok_slices = NULL;
    uint32_t n_tokens = 0;
    str_slice_t *merge_slices = NULL;
    uint32_t n_merges = 0;

    if (progress_cb) progress_cb(2, "Lendo metadados GGUF...", user_ctx);

    for (uint64_t i = 0; i < n_kv; ++i) {
        const char *kptr = NULL;
        size_t klen = 0;
        uint32_t vtype = 0;
        if (rd_str_view(&rd, &kptr, &klen) != 0 || rd_u32(&rd, &vtype) != 0) goto parse_err;

        if (klen == 20 && memcmp(kptr, "general.architecture", 20) == 0 && vtype == GGUF_T_STRING) {
            const char *ap = NULL; size_t al = 0;
            if (rd_str_view(&rd, &ap, &al) != 0) goto parse_err;
            if (al >= 5 && memcmp(ap, "qwen2", 5) == 0) {
                is_qwen2 = 1;
                hdr.flags |= QI_TDB3_FLAG_ROPE_NEOX;
            }
        } else if (klen == 17 && memcmp(kptr, "general.alignment", 17) == 0 && vtype == GGUF_T_UINT32) {
            uint32_t a32 = 32u;
            if (rd_u32(&rd, &a32) != 0) goto parse_err;
            if (a32 > 0) alignment = a32;
        } else if (key_ends_with(kptr, klen, ".block_count") && vtype == GGUF_T_UINT32) {
            if (rd_u32(&rd, &hdr.n_layers) != 0) goto parse_err;
        } else if (key_ends_with(kptr, klen, ".embedding_length") && vtype == GGUF_T_UINT32) {
            if (rd_u32(&rd, &hdr.dim) != 0) goto parse_err;
        } else if (key_ends_with(kptr, klen, ".feed_forward_length") && vtype == GGUF_T_UINT32) {
            if (rd_u32(&rd, &hdr.hidden_dim) != 0) goto parse_err;
        } else if (key_ends_with(kptr, klen, ".attention.head_count") && vtype == GGUF_T_UINT32) {
            if (rd_u32(&rd, &hdr.n_heads) != 0) goto parse_err;
        } else if (key_ends_with(kptr, klen, ".attention.head_count_kv") && vtype == GGUF_T_UINT32) {
            if (rd_u32(&rd, &hdr.n_kv_heads) != 0) goto parse_err;
        } else if (key_ends_with(kptr, klen, ".rope.freq_base") && vtype == GGUF_T_FLOAT32) {
            if (rd_f32(&rd, &hdr.rope_theta) != 0) goto parse_err;
        } else if (key_ends_with(kptr, klen, ".layer_norm_rms_epsilon") && vtype == GGUF_T_FLOAT32) {
            if (rd_f32(&rd, &hdr.rms_eps) != 0) goto parse_err;
        } else if (klen == 27 && memcmp(kptr, "tokenizer.ggml.bos_token_id", 27) == 0 && vtype == GGUF_T_UINT32) {
            if (rd_u32(&rd, &hdr.bos_token_id) != 0) goto parse_err;
        } else if (klen == 27 && memcmp(kptr, "tokenizer.ggml.eos_token_id", 27) == 0 && vtype == GGUF_T_UINT32) {
            if (rd_u32(&rd, &hdr.eos_token_id) != 0) goto parse_err;
        } else if (klen == 21 && memcmp(kptr, "tokenizer.ggml.tokens", 21) == 0 && vtype == GGUF_T_ARRAY) {
            uint32_t et = 0; uint64_t ln = 0;
            if (rd_u32(&rd, &et) != 0 || rd_u64(&rd, &ln) != 0 || et != GGUF_T_STRING) goto parse_err;
            n_tokens = (uint32_t)ln;
            tok_slices = (str_slice_t *)calloc(n_tokens, sizeof(str_slice_t));
            if (!tok_slices) goto parse_err;
            for (uint32_t t = 0; t < n_tokens; ++t) {
                const char *sp = NULL; size_t sl = 0;
                if (rd_str_view(&rd, &sp, &sl) != 0) goto parse_err;
                tok_slices[t].ptr = sp;
                tok_slices[t].len = (uint16_t)(sl < 65535u ? sl : 65535u);
                if (sl == 12 && memcmp(sp, "<|im_start|>", 12) == 0) hdr.im_start_id = t;
                if (sl == 10 && memcmp(sp, "<|im_end|>", 10) == 0)   hdr.im_end_id   = t;
            }
        } else if (klen == 21 && memcmp(kptr, "tokenizer.ggml.merges", 21) == 0 && vtype == GGUF_T_ARRAY) {
            uint32_t et = 0; uint64_t ln = 0;
            if (rd_u32(&rd, &et) != 0 || rd_u64(&rd, &ln) != 0 || et != GGUF_T_STRING) goto parse_err;
            n_merges = (uint32_t)ln;
            merge_slices = (str_slice_t *)calloc(n_merges, sizeof(str_slice_t));
            if (!merge_slices) goto parse_err;
            for (uint32_t m = 0; m < n_merges; ++m) {
                const char *sp = NULL; size_t sl = 0;
                if (rd_str_view(&rd, &sp, &sl) != 0) goto parse_err;
                merge_slices[m].ptr = sp;
                merge_slices[m].len = (uint16_t)(sl < 65535u ? sl : 65535u);
            }
        } else {
            if (skip_gguf_val(&rd, vtype) != 0) goto parse_err;
        }
    }

    (void)is_qwen2;
    if (hdr.n_kv_heads == 0u) hdr.n_kv_heads = hdr.n_heads;

    /* Read tensor directory */
    gguf_tensor_t *tensors = (gguf_tensor_t *)calloc((size_t)n_tensors, sizeof(gguf_tensor_t));
    if (!tensors) goto parse_err;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        const char *np = NULL; size_t nl = 0;
        if (rd_str_view(&rd, &np, &nl) != 0 || rd_u32(&rd, &tensors[i].n_dims) != 0) {
            free(tensors);
            goto parse_err;
        }
        size_t copy_nl = (nl < sizeof(tensors[i].name) - 1u) ? nl : (sizeof(tensors[i].name) - 1u);
        memcpy(tensors[i].name, np, copy_nl);
        tensors[i].name[copy_nl] = '\0';
        for (uint32_t d = 0; d < tensors[i].n_dims && d < 4u; ++d) {
            if (rd_u64(&rd, &tensors[i].dims[d]) != 0) { free(tensors); goto parse_err; }
        }
        if (rd_u32(&rd, &tensors[i].ttype) != 0 || rd_u64(&rd, &tensors[i].offset) != 0) {
            free(tensors);
            goto parse_err;
        }
    }

    uint64_t data_start = align_up_u64((uint64_t)rd.pos, alignment);
    if (data_start >= (uint64_t)st.st_size) {
        free(tensors);
        goto parse_err;
    }
    const uint8_t *data_base = (const uint8_t *)in_map + data_start;
    size_t data_avail = (size_t)st.st_size - (size_t)data_start;

    const gguf_tensor_t *t_emb = find_tensor(tensors, n_tensors, "token_embd.weight");
    const gguf_tensor_t *t_out = find_tensor(tensors, n_tensors, "output.weight");
    const gguf_tensor_t *t_fn  = find_tensor(tensors, n_tensors, "output_norm.weight");
    const gguf_tensor_t *t_bq0 = find_tensor(tensors, n_tensors, "blk.0.attn_q.bias");

    if (!t_emb || !t_fn || hdr.dim == 0 || hdr.hidden_dim == 0 || hdr.n_layers == 0 ||
        (hdr.dim % QI_B3_BLOCK_SIZE) != 0u || (hdr.hidden_dim % QI_B3_BLOCK_SIZE) != 0u) {
        if (err_buf) snprintf(err_buf, err_cap, "Unsupported model dimensions (dim=%u, hdim=%u, L=%u)",
                              hdr.dim, hdr.hidden_dim, hdr.n_layers);
        free(tensors);
        goto parse_err;
    }

    hdr.vocab_size = (uint32_t)t_emb->dims[1];
    if (!t_out) hdr.flags |= QI_TDB3_FLAG_TIED_EMBED;
    if (t_bq0)  hdr.flags |= QI_TDB3_FLAG_HAS_QKV_BIAS;
    if (n_tokens > 0u) hdr.flags |= QI_TDB3_FLAG_HAS_VOCAB;

    uint64_t tensor_end = qi_b3_calc_file_bytes(&hdr);
    uint32_t dim    = hdr.dim;
    uint32_t hdim   = hdr.hidden_dim;
    uint32_t kv_dim = (dim / hdr.n_heads) * hdr.n_kv_heads;
    int has_bias    = (hdr.flags & QI_TDB3_FLAG_HAS_QKV_BIAS) != 0u;

    int out_fd = open(tdb3_path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (out_fd < 0) {
        if (err_buf) snprintf(err_buf, err_cap, "Cannot create output .tdb3: %s", tdb3_path);
        free(tensors);
        goto parse_err;
    }

    /* Convert token embeddings */
    uint64_t off = hdr.data_offset;
    if (progress_cb) progress_cb(6, "Quantizando embeddings para Base-3...", user_ctx);
    if (write_b3_matrix(out_fd, &off, data_base, data_avail, t_emb, hdr.vocab_size, dim) != 0) {
        if (err_buf) snprintf(err_buf, err_cap, "Failed converting token_embd.weight");
        close(out_fd); free(tensors); goto parse_err;
    }

    /* Convert all Transformer layers */
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        if (progress_cb) {
            int pct = 15 + (int)(((l + 1u) * 70u) / hdr.n_layers);
            char msg[64];
            snprintf(msg, sizeof(msg), "Camada Base-3 %u/%u...", l + 1u, hdr.n_layers);
            progress_cb(pct, msg, user_ctx);
        }
        char nbuf[96];
        snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_norm.weight", l);
        if (write_f32_vec(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), dim) != 0) goto layer_err;
        snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_norm.weight", l);
        if (write_f32_vec(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), dim) != 0) goto layer_err;

        snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_q.weight", l);
        if (write_b3_matrix(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), dim, dim) != 0) goto layer_err;
        snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_k.weight", l);
        if (write_b3_matrix(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), kv_dim, dim) != 0) goto layer_err;
        snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_v.weight", l);
        if (write_b3_matrix(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), kv_dim, dim) != 0) goto layer_err;

        if (has_bias) {
            snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_q.bias", l);
            if (write_f32_vec(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), dim) != 0) goto layer_err;
            snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_k.bias", l);
            if (write_f32_vec(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), kv_dim) != 0) goto layer_err;
            snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_v.bias", l);
            if (write_f32_vec(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), kv_dim) != 0) goto layer_err;
        }

        snprintf(nbuf, sizeof(nbuf), "blk.%u.attn_output.weight", l);
        if (write_b3_matrix(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), dim, dim) != 0) goto layer_err;
        snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_gate.weight", l);
        if (write_b3_matrix(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), hdim, dim) != 0) goto layer_err;
        snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_up.weight", l);
        if (write_b3_matrix(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), hdim, dim) != 0) goto layer_err;
        snprintf(nbuf, sizeof(nbuf), "blk.%u.ffn_down.weight", l);
        if (write_b3_matrix(out_fd, &off, data_base, data_avail, find_tensor(tensors, n_tensors, nbuf), dim, hdim) != 0) goto layer_err;
        continue;

    layer_err:
        if (err_buf) snprintf(err_buf, err_cap, "Failed converting layer %u tensor", l);
        close(out_fd); free(tensors); goto parse_err;
    }

    if (write_f32_vec(out_fd, &off, data_base, data_avail, t_fn, dim) != 0) {
        if (err_buf) snprintf(err_buf, err_cap, "Failed converting output_norm.weight");
        close(out_fd); free(tensors); goto parse_err;
    }

    if (t_out) {
        if (progress_cb) progress_cb(88, "Quantizando LM Head para Base-3...", user_ctx);
        if (write_b3_matrix(out_fd, &off, data_base, data_avail, t_out, hdr.vocab_size, dim) != 0) {
            if (err_buf) snprintf(err_buf, err_cap, "Failed converting output.weight");
            close(out_fd); free(tensors); goto parse_err;
        }
    }

    off = align_up_u64(off, QI_TDB3_PAGE_ALIGN);
    if (off != tensor_end) {
        if (err_buf) snprintf(err_buf, err_cap, "Layout mismatch: off=%llu vs expected=%llu",
                              (unsigned long long)off, (unsigned long long)tensor_end);
        close(out_fd); free(tensors); goto parse_err;
    }

    /* Embed compact binary BPE vocab (BCOV) right after tensors */
    if (n_tokens > 0u) {
        if (progress_cb) progress_cb(94, "Empacotando vocabulário BPE...", user_ctx);

        uint32_t ht_cap = 1024u;
        while (ht_cap < n_tokens * 2u) ht_cap <<= 1;
        tok_ht_slot_t *ht = (tok_ht_slot_t *)calloc(ht_cap, sizeof(tok_ht_slot_t));
        uint32_t ht_mask = ht_cap - 1u;
        if (!ht) { close(out_fd); free(tensors); goto parse_err; }

        size_t toks_bytes = 0;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            toks_bytes += 2u + (size_t)tok_slices[t].len;
            uint64_t h = fnv1a_slice(tok_slices[t].ptr, tok_slices[t].len);
            uint32_t idx = (uint32_t)h & ht_mask;
            while (ht[idx].id != 0u) idx = (idx + 1u) & ht_mask;
            ht[idx].hash = h;
            ht[idx].id   = t + 1u;
        }

        uint32_t *merge_triples = (uint32_t *)malloc((size_t)(n_merges + 1u) * 3u * sizeof(uint32_t));
        uint32_t valid_merges = 0;
        char comb[512];
        for (uint32_t m = 0; m < n_merges && merge_triples; ++m) {
            const char *ms = merge_slices[m].ptr;
            size_t ml = merge_slices[m].len;
            const char *sp = (const char *)memchr(ms, ' ', ml);
            if (!sp || sp == ms || sp + 1 >= ms + ml) continue;
            size_t l1 = (size_t)(sp - ms);
            size_t l2 = ml - l1 - 1u;
            if (l1 + l2 >= sizeof(comb)) continue;

            uint32_t id1 = lookup_tok_id(ht, ht_mask, tok_slices, ms, l1);
            uint32_t id2 = lookup_tok_id(ht, ht_mask, tok_slices, sp + 1, l2);
            if (id1 == UINT32_MAX || id2 == UINT32_MAX) continue;
            memcpy(comb, ms, l1);
            memcpy(comb + l1, sp + 1, l2);
            uint32_t idm = lookup_tok_id(ht, ht_mask, tok_slices, comb, l1 + l2);
            if (idm == UINT32_MAX) continue;

            merge_triples[(size_t)valid_merges * 3u + 0u] = id1;
            merge_triples[(size_t)valid_merges * 3u + 1u] = id2;
            merge_triples[(size_t)valid_merges * 3u + 2u] = idm;
            valid_merges++;
        }
        free(ht);

        size_t vbytes = 16u + toks_bytes + (size_t)valid_merges * 12u;
        uint8_t *vbuf = (uint8_t *)malloc(vbytes);
        if (!vbuf) {
            free(merge_triples);
            close(out_fd); free(tensors); goto parse_err;
        }
        uint32_t vhdr[4] = { QI_BPE_MAGIC, n_tokens, valid_merges, 0u };
        memcpy(vbuf, vhdr, 16u);
        size_t vw = 16u;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            uint16_t sl = tok_slices[t].len;
            memcpy(vbuf + vw, &sl, 2u); vw += 2u;
            if (sl > 0) { memcpy(vbuf + vw, tok_slices[t].ptr, sl); vw += sl; }
        }
        if (valid_merges > 0u) {
            memcpy(vbuf + vw, merge_triples, (size_t)valid_merges * 12u);
            vw += (size_t)valid_merges * 12u;
        }
        free(merge_triples);

        hdr.vocab_offset = off;
        hdr.vocab_bytes  = (uint64_t)vw;
        if (pwrite_all(out_fd, vbuf, vw, off) != 0) {
            free(vbuf); close(out_fd); free(tensors); goto parse_err;
        }
        free(vbuf);
        off = align_up_u64(off + (uint64_t)vw, QI_TDB3_PAGE_ALIGN);
    }

    hdr.total_bytes = off;
    if (ftruncate(out_fd, (off_t)hdr.total_bytes) != 0 ||
        pwrite_all(out_fd, &hdr, sizeof(hdr), 0u) != 0) {
        close(out_fd); free(tensors); goto parse_err;
    }

    fsync(out_fd);
    close(out_fd);
    free(tensors);
    free(tok_slices);
    free(merge_slices);
    munmap(in_map, (size_t)st.st_size);
    close(in_fd);

    if (progress_cb) progress_cb(100, "Conversão Base-3 concluída!", user_ctx);
    return 0;

parse_err:
    free(tok_slices);
    free(merge_slices);
    munmap(in_map, (size_t)st.st_size);
    close(in_fd);
    return -10;
}
