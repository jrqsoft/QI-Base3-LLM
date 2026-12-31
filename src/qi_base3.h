/*
 * QI — Queiroz Intelligence (JRQ Soft)
 * qi_base3.h — Base-3 Shift+ADD Bare-Metal LLM Engine (.tdb3 Flash-as-RAM)
 *
 * Key design principles:
 *  - Weights quantized to Base-3 signed powers of 3: {0, +-1, +-3, +-9}
 *    stored as 3 bitplanes of 64 weights (p_sign, p_m0, p_m1) + 1 FP32 scale
 *    = 28 bytes per 64 weights (3.5 bits/weight — ~4.6x smaller than FP16,
 *    no slow TQ1_0 base-3 unpacking, no floating-point Hadamard rotation).
 *  - Hot inner GEMV loop uses an L1d 4-weight nibble lookup table (16 entries)
 *    + bitwise mask extraction + factored accumulators (s1, s3, s9):
 *      block_sum = s1 + ((s3 << 1) + s3) + ((s9 << 3) + s9)
 *    => ZERO MUL instructions, ZERO float ops inside the inner loop,
 *       ZERO stack spills in the ARM64 leaf kernel!
 *  - Full C11 Transformer forward pass (RMSNorm, RoPE, GQA, SwiGLU, KV-Cache)
 *    mapped directly from 4 KB-aligned .tdb3 files (Flash-as-RAM).
 */

#ifndef QI_BASE3_H
#define QI_BASE3_H

#include "qi_bare_metal.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_TDB3_MAGIC       "QITDB3\0"
#define QI_TDB3_VERSION     1u
#define QI_B3_BLOCK_SIZE    64u
#define QI_TDB3_PAGE_ALIGN  4096u

/*
 * 64 Base-3 weights encoded in 3 bitplanes + 1 block scale = 28 bytes (3.5 bpw).
 * Bit i in [0..63]:
 *   m = ((p_m1 >> i) & 1) << 1 | ((p_m0 >> i) & 1)
 *     0 ->  0
 *     1 ->  1  (3^0)
 *     2 ->  3  (3^1)
 *     3 ->  9  (3^2)
 *   sign = (p_sign >> i) & 1  (1 = negative, 0 = positive)
 */
typedef struct {
    uint64_t p_sign;
    uint64_t p_m0;
    uint64_t p_m1;
    float    scale;
} qi_b3_block_t;

/* 4 KB-aligned binary header for .tdb3 model files */
typedef struct {
    char     magic[8];        /* "QITDB3\0\0" */
    uint32_t version;         /* QI_TDB3_VERSION */
    uint32_t vocab_size;      /* Vocabulary size */
    uint32_t dim;             /* Hidden dimension (multiple of 64) */
    uint32_t hidden_dim;      /* FFN SwiGLU intermediate dim (multiple of 64) */
    uint32_t n_layers;        /* Number of Transformer blocks */
    uint32_t n_heads;         /* Number of Query heads */
    uint32_t n_kv_heads;      /* Number of Key/Value heads (GQA) */
    uint32_t max_seq_len;     /* Max context length */
    float    rms_eps;         /* RMSNorm epsilon (e.g. 1e-5 or 1e-6) */
    float    rope_theta;      /* RoPE base frequency (e.g. 10000.0 or 1000000.0) */
    uint32_t flags;           /* Bit 0: tie_word_embeddings */
    uint32_t reserved0;
    uint64_t data_offset;     /* Byte offset to aligned tensor payload (4096) */
    uint64_t total_bytes;     /* Total file size in bytes */
    uint64_t reserved[4];
} qi_b3_header_t;

#define QI_TDB3_FLAG_TIED_EMBED (1u << 0)

/* Read-only view of one Base-3 quantized matrix (rows x cols, cols % 64 == 0) */
typedef struct {
    uint32_t             rows;
    uint32_t             cols;
    const qi_b3_block_t *blocks; /* rows * (cols / 64) blocks */
} qi_b3_mat_t;

/* One Transformer layer's weights mapped directly from .tdb3 */
typedef struct {
    const float *rms_att_w; /* [dim] */
    const float *rms_ffn_w; /* [dim] */
    qi_b3_mat_t  wq;        /* [dim x dim] */
    qi_b3_mat_t  wk;        /* [kv_dim x dim] */
    qi_b3_mat_t  wv;        /* [kv_dim x dim] */
    qi_b3_mat_t  wo;        /* [dim x dim] */
    qi_b3_mat_t  w_gate;    /* [hidden_dim x dim] */
    qi_b3_mat_t  w_up;      /* [hidden_dim x dim] */
    qi_b3_mat_t  w_down;    /* [dim x hidden_dim] */
} qi_b3_layer_t;

/* Memory-mapped .tdb3 model (Flash-as-RAM) */
typedef struct {
    qi_b3_header_t  hdr;
    int             fd;
    void           *mmap_base;
    size_t          mmap_size;
    qi_b3_mat_t     tok_emb;    /* [vocab_size x dim] */
    const float    *rms_final;  /* [dim] */
    qi_b3_mat_t     lm_head;    /* [vocab_size x dim] (or tied to tok_emb) */
    qi_b3_layer_t  *layers;     /* [n_layers] */
} qi_b3_model_t;

/* Reusable inference scratchpad + KV-cache (zero heap allocations per token) */
typedef struct {
    uint32_t max_seq_len;
    uint32_t n_threads;
    float   *x;          /* [dim] */
    float   *xb;         /* [dim] */
    float   *xb2;        /* [dim] */
    float   *hb;         /* [hidden_dim] */
    float   *hb2;        /* [hidden_dim] */
    float   *q;          /* [dim] */
    float   *k;          /* [kv_dim] */
    float   *v;          /* [kv_dim] */
    float   *att;        /* [n_heads * max_seq_len] */
    float   *logits;     /* [vocab_size] */
    float   *key_cache;  /* [n_layers * max_seq_len * kv_dim] */
    float   *val_cache;  /* [n_layers * max_seq_len * kv_dim] */
    int16_t *lut4;       /* [(max(dim, hidden_dim) / 4) * 16] L1d activation LUT */
} qi_b3_state_t;

/* ---- Core Base-3 Quantization & Bare-Metal Kernels ---- */

/* Quantize one row of `cols` (multiple of 64) FP32 weights into Base-3 blocks */
void qi_b3_quantize_row(const float *src, size_t cols, qi_b3_block_t *dst_blocks);

/* Dequantize one row of Base-3 blocks back to FP32 (for validation/testing) */
void qi_b3_dequantize_row(const qi_b3_block_t *src_blocks, size_t cols, float *dst);

/* Build 4-weight L1d nibble LUT for activation vector `x` (len % 64 == 0).
 * Returns input quantization scale factor (multiply dot product by this). */
float qi_b3_prepare_lut4(const float *QI_RESTRICT x,
                         size_t len,
                         int16_t *QI_RESTRICT out_lut4);

/*
 * Bare-metal leaf kernel for ONE 64-weight Base-3 block:
 * Computes exact integer sum = s1 + ((s3 << 1) + s3) + ((s9 << 3) + s9)
 * using ZERO MUL instructions and ZERO float operations!
 */
QI_NOINLINE int64_t qi_b3_dot_block_leaf(const qi_b3_block_t *QI_RESTRICT blk,
                                         const int16_t *QI_RESTRICT lut4_block);

/* Single-row dot product using precomputed L1d LUT */
float qi_b3_dot_row(const qi_b3_block_t *QI_RESTRICT row_blocks,
                    size_t n_blocks,
                    const int16_t *QI_RESTRICT lut4,
                    float x_scale);

/* Multi-threaded Base-3 GEMV: out[0..M-1] = W[M x K] * x[0..K-1] */
void qi_b3_gemv(const qi_b3_mat_t *W,
                const float *QI_RESTRICT x,
                float *QI_RESTRICT out,
                int16_t *QI_RESTRICT lut4_scratch,
                uint32_t n_threads);

/* ---- .tdb3 File Lifecycle & Transformer Forward Pass ---- */

/* Compute exact payload layout size in bytes for a .tdb3 config */
uint64_t qi_b3_calc_file_bytes(const qi_b3_header_t *cfg);

/* Create a deterministic synthetic .tdb3 model file on disk for testing & benchmarking */
int qi_b3_create_synthetic_file(const char *path, const qi_b3_header_t *cfg, uint64_t seed);

/* Open a .tdb3 model via Flash-as-RAM mmap */
int qi_b3_model_open(const char *path, qi_b3_model_t *out);
void qi_b3_model_close(qi_b3_model_t *m);

/* Allocate/free reusable inference state */
int  qi_b3_state_init(qi_b3_state_t *st, const qi_b3_model_t *m, uint32_t max_seq, uint32_t n_threads);
void qi_b3_state_free(qi_b3_state_t *st);

/* Execute one full Transformer token step at sequence position `pos`.
 * Returns pointer to `st->logits` [vocab_size]. */
const float *qi_b3_forward_token(const qi_b3_model_t *m,
                                 qi_b3_state_t *st,
                                 uint32_t token_id,
                                 uint32_t pos);

/* Greedy argmax over logits */
uint32_t qi_b3_argmax(const float *logits, uint32_t n);

#ifdef __cplusplus
}
#endif

#endif /* QI_BASE3_H */
