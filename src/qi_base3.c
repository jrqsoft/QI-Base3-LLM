/*
 * QI — Queiroz Intelligence (JRQ Soft)
 * qi_base3.c — Base-3 Shift+ADD Bare-Metal LLM Engine (.tdb3 Flash-as-RAM)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_base3.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

/* ---- Balanced Base-3 (3^3 = 27 levels: {-13..+13}) Block Quantizer ---- */

static inline void quantize_half32(const float *w, int bit_offset, qi_b3_block_t *blk, float *out_scale) {
    float max_abs = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(w[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        *out_scale = 0.0f;
        return;
    }
    float s = max_abs / 13.0f;
    /* 1-step least-squares scale refinement for optimal cosine fidelity */
    float inv_s = 1.0f / s;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 32; ++i) {
        int q = (int)lrintf(w[i] * inv_s);
        if (q > 13) q = 13;
        if (q < -13) q = -13;
        num += (double)w[i] * (double)q;
        den += (double)q * (double)q;
    }
    if (den > 0.0 && num > 0.0) s = (float)(num / den);
    inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
    *out_scale = s;

    for (int i = 0; i < 32; ++i) {
        int q = (int)lrintf(w[i] * inv_s);
        if (q > 13) q = 13;
        if (q < -13) q = -13;

        /* Exact balanced Base-3 decomposition: q = t0 + 3*t1 + 9*t2, t_k in {-1, 0, +1} */
        int v = q;
        int t0 = ((v % 3) + 3) % 3;
        if (t0 == 2) t0 = -1;
        v = (v - t0) / 3;
        int t1 = ((v % 3) + 3) % 3;
        if (t1 == 2) t1 = -1;
        int t2 = (v - t1) / 3;

        uint64_t bit = UINT64_C(1) << (bit_offset + i);
        if (t0 > 0) blk->pos1 |= bit; else if (t0 < 0) blk->neg1 |= bit;
        if (t1 > 0) blk->pos3 |= bit; else if (t1 < 0) blk->neg3 |= bit;
        if (t2 > 0) blk->pos9 |= bit; else if (t2 < 0) blk->neg9 |= bit;
    }
}

void qi_b3_quantize_row(const float *src, size_t cols, qi_b3_block_t *dst_blocks) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float *w = src + b * QI_B3_BLOCK_SIZE;
        qi_b3_block_t blk;
        memset(&blk, 0, sizeof(blk));
        quantize_half32(w,      0,  &blk, &blk.scale_lo);
        quantize_half32(w + 32, 32, &blk, &blk.scale_hi);
        dst_blocks[b] = blk;
    }
}

void qi_b3_dequantize_row(const qi_b3_block_t *src_blocks, size_t cols, float *dst) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const qi_b3_block_t *blk = &src_blocks[b];
        float *out = dst + b * QI_B3_BLOCK_SIZE;
        for (size_t i = 0; i < QI_B3_BLOCK_SIZE; ++i) {
            int q = 0;
            if ((blk->pos1 >> i) & 1u) q += 1;
            if ((blk->neg1 >> i) & 1u) q -= 1;
            if ((blk->pos3 >> i) & 1u) q += 3;
            if ((blk->neg3 >> i) & 1u) q -= 3;
            if ((blk->pos9 >> i) & 1u) q += 9;
            if ((blk->neg9 >> i) & 1u) q -= 9;
            float s = (i < 32u) ? blk->scale_lo : blk->scale_hi;
            out[i] = (float)q * s;
        }
    }
}

/* ---- L1d 4-Weight Activation LUT Builder (Amortized Once Per Token!) ---- */

float qi_b3_prepare_lut4(const float *QI_RESTRICT x,
                         size_t len,
                         int16_t *QI_RESTRICT out_lut4) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        float a = fabsf(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(out_lut4, 0, (len / 4u) * 16u * sizeof(int16_t));
        return 0.0f;
    }

    /* Max quantized element = 2047 => max 4-element sum = 8188 (safe in int16_t!) */
    const float inv_scale = 2047.0f / max_abs;
    const float x_scale   = max_abs / 2047.0f;

    size_t n_groups = len / 4u;
    for (size_t g = 0; g < n_groups; ++g) {
        const float *xg = x + g * 4u;
        int16_t x0 = (int16_t)lrintf(xg[0] * inv_scale);
        int16_t x1 = (int16_t)lrintf(xg[1] * inv_scale);
        int16_t x2 = (int16_t)lrintf(xg[2] * inv_scale);
        int16_t x3 = (int16_t)lrintf(xg[3] * inv_scale);

        int16_t *L = out_lut4 + g * 16u;
        L[0]  = 0;
        L[1]  = x0;
        L[2]  = x1;
        L[3]  = (int16_t)(x0 + x1);
        L[4]  = x2;
        L[5]  = (int16_t)(x0 + x2);
        L[6]  = (int16_t)(x1 + x2);
        L[7]  = (int16_t)(x0 + x1 + x2);
        L[8]  = x3;
        L[9]  = (int16_t)(x0 + x3);
        L[10] = (int16_t)(x1 + x3);
        L[11] = (int16_t)(x0 + x1 + x3);
        L[12] = (int16_t)(x2 + x3);
        L[13] = (int16_t)(x0 + x2 + x3);
        L[14] = (int16_t)(x1 + x2 + x3);
        L[15] = (int16_t)(x0 + x1 + x2 + x3);
    }
    return x_scale;
}

/* ---- Bare-Metal Leaf Kernel: ZERO MUL, ZERO FLOAT, ZERO STACK SPILLS ---- */

QI_HOT static inline int64_t dot_half32_leaf(uint32_t pos1, uint32_t neg1,
                                             uint32_t pos3, uint32_t neg3,
                                             uint32_t pos9, uint32_t neg9,
                                             const int16_t *QI_RESTRICT L) {
    int32_t s1 = 0, s3 = 0, s9 = 0;
    for (unsigned g = 0; g < 8u; ++g) {
        s1 += (int32_t)L[pos1 & 15u] - (int32_t)L[neg1 & 15u];
        s3 += (int32_t)L[pos3 & 15u] - (int32_t)L[neg3 & 15u];
        s9 += (int32_t)L[pos9 & 15u] - (int32_t)L[neg9 & 15u];
        pos1 >>= 4; neg1 >>= 4;
        pos3 >>= 4; neg3 >>= 4;
        pos9 >>= 4; neg9 >>= 4;
        L += 16;
    }
    int64_t r1 = (int64_t)s1;
    int64_t r3 = (int64_t)s3;
    int64_t r9 = (int64_t)s9;
    return r1 + ((r3 << 1) + r3) + ((r9 << 3) + r9);
}

QI_HOT QI_NOINLINE
int64_t qi_b3_dot_block_leaf(const qi_b3_block_t *QI_RESTRICT blk,
                             const int16_t *QI_RESTRICT lut4_block) {
    uint64_t pos1 = blk->pos1, neg1 = blk->neg1;
    uint64_t pos3 = blk->pos3, neg3 = blk->neg3;
    uint64_t pos9 = blk->pos9, neg9 = blk->neg9;

    int32_t s1 = 0, s3 = 0, s9 = 0;
    const int16_t *L = lut4_block;
    for (unsigned g = 0; g < 16u; ++g) {
        s1 += (int32_t)L[pos1 & 15u] - (int32_t)L[neg1 & 15u];
        s3 += (int32_t)L[pos3 & 15u] - (int32_t)L[neg3 & 15u];
        s9 += (int32_t)L[pos9 & 15u] - (int32_t)L[neg9 & 15u];
        pos1 >>= 4; neg1 >>= 4;
        pos3 >>= 4; neg3 >>= 4;
        pos9 >>= 4; neg9 >>= 4;
        L += 16;
    }
    /* Base-3 Shift+ADD reconstruction: s1 + 3*s3 + 9*s9 (0 MUL!) */
    int64_t r1 = (int64_t)s1;
    int64_t r3 = (int64_t)s3;
    int64_t r9 = (int64_t)s9;
    return r1 + ((r3 << 1) + r3) + ((r9 << 3) + r9);
}

QI_HOT float qi_b3_dot_row(const qi_b3_block_t *QI_RESTRICT row_blocks,
                           size_t n_blocks,
                           const int16_t *QI_RESTRICT lut4,
                           float x_scale) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        if (b + 2u < n_blocks) {
            QI_PREFETCH_L1(&row_blocks[b + 2u]);
        }
        const qi_b3_block_t *blk = &row_blocks[b];
        const int16_t *Lb = lut4 + b * 256u;
        int64_t lo = dot_half32_leaf((uint32_t)blk->pos1, (uint32_t)blk->neg1,
                                     (uint32_t)blk->pos3, (uint32_t)blk->neg3,
                                     (uint32_t)blk->pos9, (uint32_t)blk->neg9,
                                     Lb);
        int64_t hi = dot_half32_leaf((uint32_t)(blk->pos1 >> 32), (uint32_t)(blk->neg1 >> 32),
                                     (uint32_t)(blk->pos3 >> 32), (uint32_t)(blk->neg3 >> 32),
                                     (uint32_t)(blk->pos9 >> 32), (uint32_t)(blk->neg9 >> 32),
                                     Lb + 128u);
        acc += (float)lo * blk->scale_lo + (float)hi * blk->scale_hi;
    }
    return acc * x_scale;
}

/* ---- Persistent Top-Down Pinned Worker Pool (Zero pthread_create Per Token!) ---- */

#define QI_B3_MAX_THREADS 16u

typedef struct {
    const qi_b3_mat_t *W;
    const int16_t     *lut4;
    float              x_scale;
    float             *out;
    uint32_t           n_active;
} qi_pool_task_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[QI_B3_MAX_THREADS];
    int             cpus[QI_B3_MAX_THREADS];
    uint32_t        worker_count;
    uint64_t        gen;
    uint32_t        pending;
    int             initialized;
    qi_pool_task_t  task;
} qi_b3_pool_t;

static qi_b3_pool_t g_b3_pool;

static void run_gemv_shard(const qi_pool_task_t *t, uint32_t tid) {
    uint32_t rows = t->W->rows;
    uint32_t rows_per = (rows + t->n_active - 1u) / t->n_active;
    uint32_t rs = tid * rows_per;
    if (rs >= rows) return;
    uint32_t re = rs + rows_per;
    if (re > rows) re = rows;

    size_t n_blocks = t->W->cols / QI_B3_BLOCK_SIZE;
    for (uint32_t r = rs; r < re; ++r) {
        const qi_b3_block_t *row_ptr = t->W->blocks + (size_t)r * n_blocks;
        t->out[r] = qi_b3_dot_row(row_ptr, n_blocks, t->lut4, t->x_scale);
    }
}

typedef struct {
    uint32_t tid;
} qi_worker_arg_t;

static qi_worker_arg_t g_worker_args[QI_B3_MAX_THREADS];

static void *pool_worker_main(void *arg) {
    uint32_t tid = ((qi_worker_arg_t *)arg)->tid;
    if (g_b3_pool.cpus[tid] >= 0) {
        qi_bm_pin_current_thread(g_b3_pool.cpus[tid]);
    }
    uint64_t my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_b3_pool.mu);
        while (g_b3_pool.gen == my_gen) {
            pthread_cond_wait(&g_b3_pool.cv_work, &g_b3_pool.mu);
        }
        my_gen = g_b3_pool.gen;
        qi_pool_task_t local_task = g_b3_pool.task;
        pthread_mutex_unlock(&g_b3_pool.mu);

        if (tid < local_task.n_active) {
            run_gemv_shard(&local_task, tid);
        }

        pthread_mutex_lock(&g_b3_pool.mu);
        if (--g_b3_pool.pending == 0u) {
            pthread_cond_signal(&g_b3_pool.cv_done);
        }
        pthread_mutex_unlock(&g_b3_pool.mu);
    }
    return NULL;
}

static void ensure_pool_threads(uint32_t wanted) {
    if (wanted > QI_B3_MAX_THREADS) wanted = QI_B3_MAX_THREADS;
    if (wanted <= 1u) return;

    if (!g_b3_pool.initialized) {
        pthread_mutex_init(&g_b3_pool.mu, NULL);
        pthread_cond_init(&g_b3_pool.cv_work, NULL);
        pthread_cond_init(&g_b3_pool.cv_done, NULL);
        g_b3_pool.worker_count = 1u; /* tid 0 is calling thread */
        g_b3_pool.initialized = 1;
        qi_bm_pick_top_down_cpus(g_b3_pool.cpus, (int)QI_B3_MAX_THREADS);
    }
    while (g_b3_pool.worker_count < wanted) {
        uint32_t tid = g_b3_pool.worker_count;
        g_worker_args[tid].tid = tid;
        if (pthread_create(&g_b3_pool.threads[tid], NULL, pool_worker_main, &g_worker_args[tid]) != 0) {
            break;
        }
        pthread_detach(g_b3_pool.threads[tid]);
        g_b3_pool.worker_count++;
    }
}

static void qi_b3_gemv_with_lut(const qi_b3_mat_t *W,
                                const int16_t *QI_RESTRICT lut4,
                                float x_scale,
                                float *QI_RESTRICT out,
                                uint32_t n_threads) {
    if (!W || !W->blocks || W->rows == 0 || W->cols == 0) return;
    if (x_scale == 0.0f) {
        memset(out, 0, (size_t)W->rows * sizeof(float));
        return;
    }

    size_t n_blocks = W->cols / QI_B3_BLOCK_SIZE;
    if (n_threads <= 1u || W->rows < 128u) {
        for (uint32_t r = 0; r < W->rows; ++r) {
            const qi_b3_block_t *row_ptr = W->blocks + (size_t)r * n_blocks;
            out[r] = qi_b3_dot_row(row_ptr, n_blocks, lut4, x_scale);
        }
        return;
    }

    ensure_pool_threads(n_threads);
    uint32_t active = n_threads;
    if (active > g_b3_pool.worker_count) active = g_b3_pool.worker_count;
    if (active <= 1u) {
        for (uint32_t r = 0; r < W->rows; ++r) {
            const qi_b3_block_t *row_ptr = W->blocks + (size_t)r * n_blocks;
            out[r] = qi_b3_dot_row(row_ptr, n_blocks, lut4, x_scale);
        }
        return;
    }

    pthread_mutex_lock(&g_b3_pool.mu);
    g_b3_pool.task.W        = W;
    g_b3_pool.task.lut4     = lut4;
    g_b3_pool.task.x_scale  = x_scale;
    g_b3_pool.task.out      = out;
    g_b3_pool.task.n_active = active;
    g_b3_pool.pending       = g_b3_pool.worker_count - 1u;
    g_b3_pool.gen++;
    pthread_cond_broadcast(&g_b3_pool.cv_work);
    pthread_mutex_unlock(&g_b3_pool.mu);

    /* Calling thread executes shard 0 */
    run_gemv_shard(&g_b3_pool.task, 0u);

    pthread_mutex_lock(&g_b3_pool.mu);
    while (g_b3_pool.pending > 0u) {
        pthread_cond_wait(&g_b3_pool.cv_done, &g_b3_pool.mu);
    }
    pthread_mutex_unlock(&g_b3_pool.mu);
}

void qi_b3_gemv(const qi_b3_mat_t *W,
                const float *QI_RESTRICT x,
                float *QI_RESTRICT out,
                int16_t *QI_RESTRICT lut4_scratch,
                uint32_t n_threads) {
    if (!W || !W->blocks || W->rows == 0 || W->cols == 0) return;
    float x_scale = qi_b3_prepare_lut4(x, W->cols, lut4_scratch);
    qi_b3_gemv_with_lut(W, lut4_scratch, x_scale, out, n_threads);
}

/* ---- .tdb3 File Layout & Flash-as-RAM Mmap Loader ---- */

static uint64_t mat_bytes_aligned(uint32_t rows, uint32_t cols) {
    uint64_t raw = (uint64_t)rows * (uint64_t)(cols / QI_B3_BLOCK_SIZE) * sizeof(qi_b3_block_t);
    return align_up_u64(raw, 64u);
}

static uint64_t vec_bytes_aligned(uint32_t len) {
    return align_up_u64((uint64_t)len * sizeof(float), 64u);
}

uint64_t qi_b3_calc_file_bytes(const qi_b3_header_t *cfg) {
    uint32_t dim      = cfg->dim;
    uint32_t hdim     = cfg->hidden_dim;
    uint32_t head_dim = dim / cfg->n_heads;
    uint32_t kv_dim   = head_dim * cfg->n_kv_heads;
    int has_bias      = (cfg->flags & QI_TDB3_FLAG_HAS_QKV_BIAS) != 0u;

    uint64_t off = QI_TDB3_PAGE_ALIGN;
    /* tok_emb */
    off += mat_bytes_aligned(cfg->vocab_size, dim);
    /* layers */
    for (uint32_t l = 0; l < cfg->n_layers; ++l) {
        off += vec_bytes_aligned(dim); /* rms_att_w */
        off += vec_bytes_aligned(dim); /* rms_ffn_w */
        off += mat_bytes_aligned(dim, dim);       /* wq */
        off += mat_bytes_aligned(kv_dim, dim);    /* wk */
        off += mat_bytes_aligned(kv_dim, dim);    /* wv */
        if (has_bias) {
            off += vec_bytes_aligned(dim);        /* bq */
            off += vec_bytes_aligned(kv_dim);     /* bk */
            off += vec_bytes_aligned(kv_dim);     /* bv */
        }
        off += mat_bytes_aligned(dim, dim);       /* wo */
        off += mat_bytes_aligned(hdim, dim);      /* w_gate */
        off += mat_bytes_aligned(hdim, dim);      /* w_up */
        off += mat_bytes_aligned(dim, hdim);      /* w_down */
    }
    /* rms_final */
    off += vec_bytes_aligned(dim);
    /* lm_head (if not tied) */
    if ((cfg->flags & QI_TDB3_FLAG_TIED_EMBED) == 0u) {
        off += mat_bytes_aligned(cfg->vocab_size, dim);
    }
    return align_up_u64(off, QI_TDB3_PAGE_ALIGN);
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int write_synth_mat(int fd, uint64_t *off, uint32_t rows, uint32_t cols, uint64_t *rng) {
    size_t n_blocks = cols / QI_B3_BLOCK_SIZE;
    size_t row_bytes = n_blocks * sizeof(qi_b3_block_t);
    qi_b3_block_t *row_buf = (qi_b3_block_t *)malloc(row_bytes);
    if (!row_buf) return -1;

    /* Generate realistic Base-3 weight distributions (sparse 0, mostly +-1/+-3, rare +-9) */
    for (uint32_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < n_blocks; ++b) {
            uint64_t r1 = xorshift64(rng), s1 = xorshift64(rng);
            uint64_t r3 = xorshift64(rng) & xorshift64(rng), s3 = xorshift64(rng);
            uint64_t r9 = xorshift64(rng) & xorshift64(rng) & xorshift64(rng), s9 = xorshift64(rng);
            row_buf[b].pos1 = r1 & s1;
            row_buf[b].neg1 = r1 & ~s1;
            row_buf[b].pos3 = r3 & s3;
            row_buf[b].neg3 = r3 & ~s3;
            row_buf[b].pos9 = r9 & s9;
            row_buf[b].neg9 = r9 & ~s9;
            row_buf[b].scale_lo = 0.008f;
            row_buf[b].scale_hi = 0.008f;
        }
        ssize_t nw = pwrite(fd, row_buf, row_bytes, (off_t)(*off));
        if (nw != (ssize_t)row_bytes) {
            free(row_buf);
            return -1;
        }
        *off += (uint64_t)row_bytes;
    }
    free(row_buf);
    *off = align_up_u64(*off, 64u);
    return 0;
}

static int write_ones_vec(int fd, uint64_t *off, uint32_t len) {
    float *buf = (float *)malloc((size_t)len * sizeof(float));
    if (!buf) return -1;
    for (uint32_t i = 0; i < len; ++i) buf[i] = 1.0f;
    size_t nb = (size_t)len * sizeof(float);
    ssize_t nw = pwrite(fd, buf, nb, (off_t)(*off));
    free(buf);
    if (nw != (ssize_t)nb) return -1;
    *off = align_up_u64(*off + (uint64_t)nb, 64u);
    return 0;
}

int qi_b3_create_synthetic_file(const char *path, const qi_b3_header_t *cfg, uint64_t seed) {
    if (!path || !cfg) return -1;
    if ((cfg->dim % QI_B3_BLOCK_SIZE) != 0u || (cfg->hidden_dim % QI_B3_BLOCK_SIZE) != 0u) return -2;
    if (cfg->n_heads == 0 || cfg->n_kv_heads == 0 || (cfg->dim % cfg->n_heads) != 0u) return -3;

    qi_b3_header_t hdr = *cfg;
    memcpy(hdr.magic, "QITDB3\0\0", 8);
    hdr.version     = QI_TDB3_VERSION;
    hdr.data_offset = QI_TDB3_PAGE_ALIGN;
    hdr.total_bytes = qi_b3_calc_file_bytes(&hdr);

    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) return -4;

    if (ftruncate(fd, (off_t)hdr.total_bytes) != 0) {
        close(fd);
        return -5;
    }
    if (pwrite(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        close(fd);
        return -6;
    }

    uint64_t rng = seed ? seed : UINT64_C(0x5149424153453301);
    uint64_t off = hdr.data_offset;
    uint32_t dim = hdr.dim;
    uint32_t hdim = hdr.hidden_dim;
    uint32_t kv_dim = (dim / hdr.n_heads) * hdr.n_kv_heads;

    if (write_synth_mat(fd, &off, hdr.vocab_size, dim, &rng) != 0) { close(fd); return -7; }
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        if (write_ones_vec(fd, &off, dim) != 0) { close(fd); return -8; }
        if (write_ones_vec(fd, &off, dim) != 0) { close(fd); return -9; }
        if (write_synth_mat(fd, &off, dim, dim, &rng) != 0) { close(fd); return -10; }
        if (write_synth_mat(fd, &off, kv_dim, dim, &rng) != 0) { close(fd); return -11; }
        if (write_synth_mat(fd, &off, kv_dim, dim, &rng) != 0) { close(fd); return -12; }
        if (write_synth_mat(fd, &off, dim, dim, &rng) != 0) { close(fd); return -13; }
        if (write_synth_mat(fd, &off, hdim, dim, &rng) != 0) { close(fd); return -14; }
        if (write_synth_mat(fd, &off, hdim, dim, &rng) != 0) { close(fd); return -15; }
        if (write_synth_mat(fd, &off, dim, hdim, &rng) != 0) { close(fd); return -16; }
    }
    if (write_ones_vec(fd, &off, dim) != 0) { close(fd); return -17; }
    if ((hdr.flags & QI_TDB3_FLAG_TIED_EMBED) == 0u) {
        if (write_synth_mat(fd, &off, hdr.vocab_size, dim, &rng) != 0) { close(fd); return -18; }
    }

    close(fd);
    return 0;
}

static qi_b3_mat_t map_mat(const uint8_t *base, uint64_t *off, uint32_t rows, uint32_t cols) {
    qi_b3_mat_t m;
    m.rows   = rows;
    m.cols   = cols;
    m.blocks = (const qi_b3_block_t *)(base + *off);
    *off += mat_bytes_aligned(rows, cols);
    return m;
}

static const float *map_vec(const uint8_t *base, uint64_t *off, uint32_t len) {
    const float *p = (const float *)(base + *off);
    *off += vec_bytes_aligned(len);
    return p;
}

int qi_b3_model_open(const char *path, qi_b3_model_t *out) {
    memset(out, 0, sizeof(*out));
    out->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(qi_b3_header_t)) {
        close(fd);
        return -2;
    }

    void *ptr = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        return -3;
    }
    madvise(ptr, (size_t)st.st_size, MADV_SEQUENTIAL);

    const qi_b3_header_t *hdr = (const qi_b3_header_t *)ptr;
    if (memcmp(hdr->magic, "QITDB3\0\0", 8) != 0 || hdr->version != QI_TDB3_VERSION) {
        munmap(ptr, (size_t)st.st_size);
        close(fd);
        return -4;
    }
    if ((uint64_t)st.st_size < hdr->total_bytes) {
        munmap(ptr, (size_t)st.st_size);
        close(fd);
        return -5;
    }

    out->hdr       = *hdr;
    out->fd        = fd;
    out->mmap_base = ptr;
    out->mmap_size = (size_t)st.st_size;
    out->layers    = (qi_b3_layer_t *)calloc(hdr->n_layers, sizeof(qi_b3_layer_t));
    if (!out->layers) {
        munmap(ptr, (size_t)st.st_size);
        close(fd);
        out->fd = -1;
        return -6;
    }

    const uint8_t *base = (const uint8_t *)ptr;
    uint64_t off = hdr->data_offset;
    uint32_t dim = hdr->dim;
    uint32_t hdim = hdr->hidden_dim;
    uint32_t kv_dim = (dim / hdr->n_heads) * hdr->n_kv_heads;
    int has_bias = (hdr->flags & QI_TDB3_FLAG_HAS_QKV_BIAS) != 0u;

    out->tok_emb = map_mat(base, &off, hdr->vocab_size, dim);
    for (uint32_t l = 0; l < hdr->n_layers; ++l) {
        out->layers[l].rms_att_w = map_vec(base, &off, dim);
        out->layers[l].rms_ffn_w = map_vec(base, &off, dim);
        out->layers[l].wq        = map_mat(base, &off, dim, dim);
        out->layers[l].wk        = map_mat(base, &off, kv_dim, dim);
        out->layers[l].wv        = map_mat(base, &off, kv_dim, dim);
        if (has_bias) {
            out->layers[l].bq    = map_vec(base, &off, dim);
            out->layers[l].bk    = map_vec(base, &off, kv_dim);
            out->layers[l].bv    = map_vec(base, &off, kv_dim);
        }
        out->layers[l].wo        = map_mat(base, &off, dim, dim);
        out->layers[l].w_gate    = map_mat(base, &off, hdim, dim);
        out->layers[l].w_up      = map_mat(base, &off, hdim, dim);
        out->layers[l].w_down    = map_mat(base, &off, dim, hdim);
    }
    out->rms_final = map_vec(base, &off, dim);
    if (hdr->flags & QI_TDB3_FLAG_TIED_EMBED) {
        out->lm_head = out->tok_emb;
    } else {
        out->lm_head = map_mat(base, &off, hdr->vocab_size, dim);
    }
    return 0;
}

void qi_b3_model_close(qi_b3_model_t *m) {
    if (!m) return;
    free(m->layers);
    if (m->mmap_base && m->mmap_size > 0) {
        munmap(m->mmap_base, m->mmap_size);
    }
    if (m->fd >= 0) close(m->fd);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

/* ---- Inference State & Transformer Forward Pass ---- */

int qi_b3_state_init(qi_b3_state_t *st, const qi_b3_model_t *m, uint32_t max_seq, uint32_t n_threads) {
    memset(st, 0, sizeof(*st));
    const qi_b3_header_t *h = &m->hdr;
    if (max_seq == 0 || max_seq > h->max_seq_len) max_seq = h->max_seq_len;
    st->max_seq_len = max_seq;
    st->n_threads   = n_threads ? n_threads : 1u;

    uint32_t dim    = h->dim;
    uint32_t hdim   = h->hidden_dim;
    uint32_t kv_dim = (dim / h->n_heads) * h->n_kv_heads;
    uint32_t max_k  = (dim > hdim) ? dim : hdim;

    st->x         = (float *)calloc(dim, sizeof(float));
    st->xb        = (float *)calloc(dim, sizeof(float));
    st->xb2       = (float *)calloc(dim, sizeof(float));
    st->hb        = (float *)calloc(hdim, sizeof(float));
    st->hb2       = (float *)calloc(hdim, sizeof(float));
    st->q         = (float *)calloc(dim, sizeof(float));
    st->k         = (float *)calloc(kv_dim, sizeof(float));
    st->v         = (float *)calloc(kv_dim, sizeof(float));
    st->att       = (float *)calloc((size_t)h->n_heads * max_seq, sizeof(float));
    st->logits    = (float *)calloc(h->vocab_size, sizeof(float));
    st->key_cache = (float *)calloc((size_t)h->n_layers * max_seq * kv_dim, sizeof(float));
    st->val_cache = (float *)calloc((size_t)h->n_layers * max_seq * kv_dim, sizeof(float));
    st->lut4      = (int16_t *)calloc((size_t)(max_k / 4u) * 16u, sizeof(int16_t));

    if (!st->x || !st->xb || !st->xb2 || !st->hb || !st->hb2 ||
        !st->q || !st->k || !st->v || !st->att || !st->logits ||
        !st->key_cache || !st->val_cache || !st->lut4) {
        qi_b3_state_free(st);
        return -1;
    }
    return 0;
}

void qi_b3_state_free(qi_b3_state_t *st) {
    if (!st) return;
    free(st->x); free(st->xb); free(st->xb2);
    free(st->hb); free(st->hb2);
    free(st->q); free(st->k); free(st->v);
    free(st->att); free(st->logits);
    free(st->key_cache); free(st->val_cache);
    free(st->lut4);
    memset(st, 0, sizeof(*st));
}

static void rmsnorm(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = w[i] * (ss * x[i]);
}

static void softmax(float *x, uint32_t n) {
    float max_val = x[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

const float *qi_b3_forward_token_opts(const qi_b3_model_t *m,
                                      qi_b3_state_t *st,
                                      uint32_t token_id,
                                      uint32_t pos,
                                      int compute_logits) {
    const qi_b3_header_t *h = &m->hdr;
    uint32_t dim      = h->dim;
    uint32_t hdim     = h->hidden_dim;
    uint32_t head_dim = dim / h->n_heads;
    uint32_t kv_dim   = head_dim * h->n_kv_heads;
    uint32_t kv_mul   = h->n_heads / h->n_kv_heads;
    uint32_t tok      = token_id % h->vocab_size;
    int rope_neox     = (h->flags & QI_TDB3_FLAG_ROPE_NEOX) != 0u;
    if (pos >= st->max_seq_len) pos = st->max_seq_len - 1u;

    /* 1. Dequantize token embedding row directly from Base-3 Flash table */
    size_t emb_blocks = dim / QI_B3_BLOCK_SIZE;
    qi_b3_dequantize_row(m->tok_emb.blocks + (size_t)tok * emb_blocks, dim, st->x);

    /* 2. Forward through all Transformer layers */
    for (uint32_t l = 0; l < h->n_layers; ++l) {
        const qi_b3_layer_t *ly = &m->layers[l];

        /* Attention RMSNorm */
        rmsnorm(st->xb, st->x, ly->rms_att_w, dim, h->rms_eps);

        /* Q, K, V projections share ONE L1d activation LUT! */
        float att_xs = qi_b3_prepare_lut4(st->xb, dim, st->lut4);
        qi_b3_gemv_with_lut(&ly->wq, st->lut4, att_xs, st->q, st->n_threads);
        qi_b3_gemv_with_lut(&ly->wk, st->lut4, att_xs, st->k, st->n_threads);
        qi_b3_gemv_with_lut(&ly->wv, st->lut4, att_xs, st->v, st->n_threads);

        /* Optional Q, K, V biases (required for Qwen 2.5!) */
        if (ly->bq) {
            for (uint32_t i = 0; i < dim; ++i) st->q[i] += ly->bq[i];
        }
        if (ly->bk) {
            for (uint32_t i = 0; i < kv_dim; ++i) st->k[i] += ly->bk[i];
        }
        if (ly->bv) {
            for (uint32_t i = 0; i < kv_dim; ++i) st->v[i] += ly->bv[i];
        }

        /* RoPE (Rotary Positional Embedding: NeoX half-split for Qwen 2.5 or interleaved LLaMA) */
        if (rope_neox) {
            uint32_t half = head_dim / 2u;
            for (uint32_t j = 0; j < half; ++j) {
                float freq = 1.0f / powf(h->rope_theta, (float)(2u * j) / (float)head_dim);
                float val  = (float)pos * freq;
                float fcr  = cosf(val);
                float fci  = sinf(val);

                for (uint32_t head = 0; head < h->n_heads; ++head) {
                    uint32_t i0 = head * head_dim + j;
                    uint32_t i1 = i0 + half;
                    float q0 = st->q[i0];
                    float q1 = st->q[i1];
                    st->q[i0] = q0 * fcr - q1 * fci;
                    st->q[i1] = q0 * fci + q1 * fcr;
                }
                for (uint32_t head = 0; head < h->n_kv_heads; ++head) {
                    uint32_t i0 = head * head_dim + j;
                    uint32_t i1 = i0 + half;
                    float k0 = st->k[i0];
                    float k1 = st->k[i1];
                    st->k[i0] = k0 * fcr - k1 * fci;
                    st->k[i1] = k0 * fci + k1 * fcr;
                }
            }
        } else {
            for (uint32_t i = 0; i < dim; i += 2u) {
                uint32_t hd_i = i % head_dim;
                float freq = 1.0f / powf(h->rope_theta, (float)hd_i / (float)head_dim);
                float val  = (float)pos * freq;
                float fcr  = cosf(val);
                float fci  = sinf(val);

                float q0 = st->q[i];
                float q1 = st->q[i + 1u];
                st->q[i]      = q0 * fcr - q1 * fci;
                st->q[i + 1u] = q0 * fci + q1 * fcr;

                if (i < kv_dim) {
                    float k0 = st->k[i];
                    float k1 = st->k[i + 1u];
                    st->k[i]      = k0 * fcr - k1 * fci;
                    st->k[i + 1u] = k0 * fci + k1 * fcr;
                }
            }
        }

        /* Save K, V to KV-Cache */
        size_t loff = (size_t)l * st->max_seq_len * kv_dim;
        memcpy(st->key_cache + loff + (size_t)pos * kv_dim, st->k, kv_dim * sizeof(float));
        memcpy(st->val_cache + loff + (size_t)pos * kv_dim, st->v, kv_dim * sizeof(float));

        /* Multi-Head Grouped-Query Attention */
        float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);
        for (uint32_t head = 0; head < h->n_heads; ++head) {
            const float *qh = st->q + (size_t)head * head_dim;
            float *att = st->att + (size_t)head * st->max_seq_len;
            uint32_t kv_head = head / kv_mul;

            for (uint32_t t = 0; t <= pos; ++t) {
                const float *kh = st->key_cache + loff + (size_t)t * kv_dim + (size_t)kv_head * head_dim;
                float score = 0.0f;
                for (uint32_t i = 0; i < head_dim; ++i) score += qh[i] * kh[i];
                att[t] = score * inv_sqrt_hd;
            }

            softmax(att, pos + 1u);

            float *xbh = st->xb + (size_t)head * head_dim;
            memset(xbh, 0, head_dim * sizeof(float));
            for (uint32_t t = 0; t <= pos; ++t) {
                const float *vh = st->val_cache + loff + (size_t)t * kv_dim + (size_t)kv_head * head_dim;
                float a = att[t];
                for (uint32_t i = 0; i < head_dim; ++i) xbh[i] += a * vh[i];
            }
        }

        /* Output projection + residual */
        qi_b3_gemv(&ly->wo, st->xb, st->xb2, st->lut4, st->n_threads);
        for (uint32_t i = 0; i < dim; ++i) st->x[i] += st->xb2[i];

        /* FFN RMSNorm + SwiGLU (gate & up share ONE L1d activation LUT!) */
        rmsnorm(st->xb, st->x, ly->rms_ffn_w, dim, h->rms_eps);
        float ffn_xs = qi_b3_prepare_lut4(st->xb, dim, st->lut4);
        qi_b3_gemv_with_lut(&ly->w_gate, st->lut4, ffn_xs, st->hb,  st->n_threads);
        qi_b3_gemv_with_lut(&ly->w_up,   st->lut4, ffn_xs, st->hb2, st->n_threads);

        for (uint32_t i = 0; i < hdim; ++i) {
            float v = st->hb[i];
            v *= (1.0f / (1.0f + expf(-v))); /* SiLU */
            st->hb[i] = v * st->hb2[i];
        }

        qi_b3_gemv(&ly->w_down, st->hb, st->xb, st->lut4, st->n_threads);
        for (uint32_t i = 0; i < dim; ++i) st->x[i] += st->xb[i];
    }

    if (!compute_logits) {
        return NULL;
    }

    /* 3. Final RMSNorm + LM Head logits */
    rmsnorm(st->x, st->x, m->rms_final, dim, h->rms_eps);
    qi_b3_gemv(&m->lm_head, st->x, st->logits, st->lut4, st->n_threads);
    return st->logits;
}

const float *qi_b3_forward_token(const qi_b3_model_t *m,
                                 qi_b3_state_t *st,
                                 uint32_t token_id,
                                 uint32_t pos) {
    return qi_b3_forward_token_opts(m, st, token_id, pos, 1);
}

uint32_t qi_b3_argmax(const float *logits, uint32_t n) {
    uint32_t best_i = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = i;
        }
    }
    return best_i;
}

uint32_t qi_b3_sample_greedy_penalized(float *logits,
                                       uint32_t vocab_size,
                                       const uint32_t *recent_tokens,
                                       size_t n_recent,
                                       float repeat_penalty) {
    if (repeat_penalty > 1.0f && recent_tokens && n_recent > 0) {
        for (size_t i = 0; i < n_recent; ++i) {
            uint32_t t = recent_tokens[i];
            if (t < vocab_size) {
                if (logits[t] > 0.0f) logits[t] /= repeat_penalty;
                else logits[t] *= repeat_penalty;
            }
        }
    }
    return qi_b3_argmax(logits, vocab_size);
}
