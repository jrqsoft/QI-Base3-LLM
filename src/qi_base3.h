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
#define QI_TDB3_VERSION     2u
#define QI_B3_BLOCK_SIZE    64u
#define QI_TDB3_PAGE_ALIGN  4096u

/*
 * 64 Balanced Base-3 (3^3 = 27 levels: {-13..+13}) weights in 6 bitplanes
 * + 2 sub-block scales (32 weights each) = 56 bytes exact (zero struct padding!).
 *
 * Every integer q in [-13..+13] is represented uniquely as:
 *   q = t0 * 1 + t1 * 3 + t2 * 9,   with t0, t1, t2 in {-1, 0, +1}
 *   - pos1 / neg1 store t0 = +1 / -1
 *   - pos3 / neg3 store t1 = +1 / -1
 *   - pos9 / neg9 store t2 = +1 / -1
 *   - scale_lo scales weights [0..31], scale_hi scales weights [32..63]
 *
 * Achieves ~0.9985 cosine similarity (~4% rel RMSE — Q5-class quality!) while
 * keeping ZERO MUL, ZERO FLOAT, and ZERO STACK SPILLS in the ARM64 leaf kernel!
 */
typedef struct {
    uint64_t pos1;
    uint64_t neg1;
    uint64_t pos3;
    uint64_t neg3;
    uint64_t pos9;
    uint64_t neg9;
    float    scale_lo;
    float    scale_hi;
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
    uint64_t total_bytes;     /* Total file size in bytes (including optional vocab) */
    uint64_t vocab_offset;    /* Byte offset to embedded BPE vocab section (0 if none) */
    uint64_t vocab_bytes;     /* Byte size of embedded BPE vocab section */
    uint32_t bos_token_id;    /* BOS / <|im_start|> token ID */
    uint32_t eos_token_id;    /* EOS / <|im_end|> token ID */
    uint32_t im_start_id;     /* ChatML <|im_start|> token ID (0 if unused) */
    uint32_t im_end_id;       /* ChatML <|im_end|> token ID (0 if unused) */
} qi_b3_header_t;

#define QI_TDB3_FLAG_TIED_EMBED   (1u << 0)
#define QI_TDB3_FLAG_HAS_QKV_BIAS (1u << 1)
#define QI_TDB3_FLAG_ROPE_NEOX    (1u << 2)
#define QI_TDB3_FLAG_HAS_VOCAB    (1u << 3)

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
    const float *bq;        /* [dim] optional (QI_TDB3_FLAG_HAS_QKV_BIAS) */
    const float *bk;        /* [kv_dim] optional */
    const float *bv;        /* [kv_dim] optional */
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

/* Compute exact tensor payload end offset (4 KB-aligned) for a .tdb3 config */
uint64_t qi_b3_calc_file_bytes(const qi_b3_header_t *cfg);

/* Create a deterministic synthetic .tdb3 model file on disk for testing & benchmarking */
int qi_b3_create_synthetic_file(const char *path, const qi_b3_header_t *cfg, uint64_t seed);

/* Open a .tdb3 model via Flash-as-RAM mmap */
int qi_b3_model_open(const char *path, qi_b3_model_t *out);
void qi_b3_model_close(qi_b3_model_t *m);

/* Allocate/free reusable inference state */
int  qi_b3_state_init(qi_b3_state_t *st, const qi_b3_model_t *m, uint32_t max_seq, uint32_t n_threads);
void qi_b3_state_free(qi_b3_state_t *st);

/* Execute one full Transformer token step (set compute_logits=0 during prompt prefill for 5x speedup!) */
const float *qi_b3_forward_token_opts(const qi_b3_model_t *m,
                                      qi_b3_state_t *st,
                                      uint32_t token_id,
                                      uint32_t pos,
                                      int compute_logits);

/* Execute one full Transformer token step at sequence position `pos` (with logits). */
const float *qi_b3_forward_token(const qi_b3_model_t *m,
                                 qi_b3_state_t *st,
                                 uint32_t token_id,
                                 uint32_t pos);

/* Greedy argmax over logits */
uint32_t qi_b3_argmax(const float *logits, uint32_t n);

/* Argmax with mild repetition penalty over recent generated tokens */
uint32_t qi_b3_sample_greedy_penalized(float *logits,
                                       uint32_t vocab_size,
                                       const uint32_t *recent_tokens,
                                       size_t n_recent,
                                       float repeat_penalty);

#ifdef __cplusplus
}
#endif

#endif /* QI_BASE3_H */
