/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_bpe.h — Zero-Dependency C11 Byte-Level BPE Tokenizer (Qwen 2.5 / GPT-2)
 *
 * Reads the compact binary BPE vocabulary embedded inside .tdb3 (at hdr.vocab_offset):
 *   Header:  magic="BCOV" (4B) | n_tokens (u32) | n_merges (u32) | reserved (u32)
 *   Tokens:  n_tokens entries of [u16 len | char gpt2_utf8[len]]
 *   Merges:  n_merges entries of [u32 left_id | u32 right_id | u32 merged_id]
 */

#ifndef QI_BPE_H
#define QI_BPE_H

#include "qi_base3.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_BPE_MAGIC 0x564F4342u /* "BCOV" little-endian */

typedef struct {
    uint64_t key;       /* ((uint64_t)(left_id + 1) << 32) | (right_id + 1) */
    uint32_t rank;      /* Lower rank = higher merge priority */
    uint32_t merged_id;
} qi_bpe_merge_slot_t;

typedef struct {
    uint32_t             n_tokens;
    uint32_t             n_merges;
    uint32_t             bos_id;
    uint32_t             eos_id;
    uint32_t             im_start_id;
    uint32_t             im_end_id;
    char               **raw_pieces;     /* Decoded raw UTF-8 bytes per token_id */
    uint16_t            *raw_lens;       /* Byte length of raw_pieces[id] */
    uint32_t             byte_tok[256];  /* Single-byte [0..255] -> token_id */
    qi_bpe_merge_slot_t *merge_ht;       /* Open-addressing hash table for O(1) BPE merges */
    uint32_t             merge_ht_mask;
} qi_bpe_t;

/* Load embedded BPE tokenizer directly from an opened .tdb3 model */
int  qi_bpe_load_from_model(qi_bpe_t *tok, const qi_b3_model_t *m);
void qi_bpe_free(qi_bpe_t *tok);

/* Encode UTF-8 text into BPE token IDs (returns token count <= max_out) */
size_t qi_bpe_encode(const qi_bpe_t *tok, const char *text, uint32_t *out_ids, size_t max_out);

/* Build ChatML token sequence: <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n */
size_t qi_bpe_encode_chatml(const qi_bpe_t *tok,
                            const char *system_prompt,
                            const char *user_prompt,
                            uint32_t *out_ids,
                            size_t max_out);

/* Decode one token ID into raw UTF-8 bytes (returns byte length) */
size_t qi_bpe_decode_piece(const qi_bpe_t *tok, uint32_t token_id, const char **out_ptr);

#ifdef __cplusplus
}
#endif

#endif /* QI_BPE_H */
