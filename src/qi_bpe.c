/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_bpe.c — Zero-Dependency C11 Byte-Level BPE Tokenizer (Qwen 2.5 / GPT-2)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_bpe.h"

#include <stdlib.h>
#include <string.h>

/*
 * Standard GPT-2 / Qwen2 byte-to-unicode mapping (OpenAI bytes_to_unicode):
 *   Printable bytes [33..126], [161..172], [174..255] map to codepoint == byte.
 *   All remaining 68 bytes [0..32], [127..160], [173] map sequentially to [256..323].
 */
static void init_gpt2_byte_tables(int32_t cp_to_byte[512], uint32_t byte_to_cp[256]) {
    for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
    uint32_t next_cp = 256u;
    for (uint32_t b = 0; b < 256u; ++b) {
        int direct = ((b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || (b >= 174u && b <= 255u));
        uint32_t cp = direct ? b : next_cp++;
        byte_to_cp[b] = cp;
        if (cp < 512u) cp_to_byte[cp] = (int32_t)b;
    }
}

/* Decode one GPT-2 byte-level UTF-8 token string into raw original bytes */
static size_t decode_gpt2_str(const uint8_t *src, size_t slen, const int32_t cp_to_byte[512],
                              char *dst, size_t dst_cap) {
    size_t i = 0, w = 0;
    while (i < slen && w < dst_cap) {
        uint32_t cp = 0;
        uint8_t c = src[i];
        if ((c & 0x80u) == 0u) {
            cp = c;
            i += 1u;
        } else if ((c & 0xE0u) == 0xC0u && i + 1u < slen) {
            cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(src[i + 1u] & 0x3Fu);
            i += 2u;
        } else if ((c & 0xF0u) == 0xE0u && i + 2u < slen) {
            cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(src[i + 1u] & 0x3Fu) << 6) |
                 (uint32_t)(src[i + 2u] & 0x3Fu);
            i += 3u;
        } else {
            /* Fallback: copy raw byte */
            dst[w++] = (char)c;
            i += 1u;
            continue;
        }

        if (cp < 512u && cp_to_byte[cp] >= 0) {
            dst[w++] = (char)(uint8_t)cp_to_byte[cp];
        } else if (cp < 128u) {
            dst[w++] = (char)(uint8_t)cp;
        }
    }
    return w;
}

static inline uint64_t hash_pair_u64(uint64_t x) {
    x ^= x >> 33;
    x *= UINT64_C(0xFF51AFD7ED558CCD);
    x ^= x >> 33;
    x *= UINT64_C(0xC4CEB9FE1A85EC53);
    return x ^ (x >> 33);
}

int qi_bpe_load_from_model(qi_bpe_t *tok, const qi_b3_model_t *m) {
    if (!tok || !m || !m->mmap_base) return -1;
    memset(tok, 0, sizeof(*tok));

    if ((m->hdr.flags & QI_TDB3_FLAG_HAS_VOCAB) == 0u ||
        m->hdr.vocab_offset == 0u || m->hdr.vocab_bytes < 16u ||
        m->hdr.vocab_offset + m->hdr.vocab_bytes > m->mmap_size) {
        return -2;
    }

    const uint8_t *base = (const uint8_t *)m->mmap_base + m->hdr.vocab_offset;
    const uint8_t *end  = base + m->hdr.vocab_bytes;
    const uint8_t *p    = base;

    uint32_t hdr[4];
    memcpy(hdr, p, 16u);
    p += 16u;
    if (hdr[0] != QI_BPE_MAGIC) return -3;

    uint32_t n_tokens = hdr[1];
    uint32_t n_merges = hdr[2];
    if (n_tokens == 0u || n_tokens > 500000u) return -4;

    tok->n_tokens    = n_tokens;
    tok->n_merges    = n_merges;
    tok->bos_id      = m->hdr.bos_token_id;
    tok->eos_id      = m->hdr.eos_token_id;
    tok->im_start_id = m->hdr.im_start_id;
    tok->im_end_id   = m->hdr.im_end_id;

    tok->raw_pieces = (char **)calloc(n_tokens, sizeof(char *));
    tok->raw_lens   = (uint16_t *)calloc(n_tokens, sizeof(uint16_t));
    if (!tok->raw_pieces || !tok->raw_lens) {
        qi_bpe_free(tok);
        return -5;
    }

    int32_t cp_to_byte[512];
    uint32_t byte_to_cp[256];
    init_gpt2_byte_tables(cp_to_byte, byte_to_cp);
    for (int i = 0; i < 256; ++i) tok->byte_tok[i] = UINT32_MAX;

    char tmp[512];
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (p + 2u > end) { qi_bpe_free(tok); return -6; }
        uint16_t slen = 0;
        memcpy(&slen, p, 2u);
        p += 2u;
        if (p + slen > end) { qi_bpe_free(tok); return -7; }

        /* Keep special tokens (<|...|>) literal; decode GPT-2 byte-level tokens to raw bytes */
        int is_special = (slen >= 4u && p[0] == '<' && p[1] == '|' && p[slen - 2u] == '|' && p[slen - 1u] == '>');
        size_t rlen = 0;
        if (is_special) {
            rlen = (slen < sizeof(tmp) - 1u) ? slen : (sizeof(tmp) - 1u);
            memcpy(tmp, p, rlen);
        } else {
            rlen = decode_gpt2_str(p, slen, cp_to_byte, tmp, sizeof(tmp) - 1u);
        }
        tmp[rlen] = '\0';

        tok->raw_pieces[i] = (char *)malloc(rlen + 1u);
        if (!tok->raw_pieces[i]) { qi_bpe_free(tok); return -8; }
        memcpy(tok->raw_pieces[i], tmp, rlen + 1u);
        tok->raw_lens[i] = (uint16_t)rlen;

        /* Record canonical single-byte token IDs for byte-level BPE seed */
        if (!is_special && rlen == 1u) {
            uint8_t b = (uint8_t)tmp[0];
            if (tok->byte_tok[b] == UINT32_MAX) {
                tok->byte_tok[b] = i;
            }
        }
        p += slen;
    }

    /* Build O(1) open-addressing merge hash table */
    if (n_merges > 0u) {
        uint32_t cap = 1024u;
        while (cap < n_merges * 2u) cap <<= 1;
        tok->merge_ht = (qi_bpe_merge_slot_t *)calloc(cap, sizeof(qi_bpe_merge_slot_t));
        if (!tok->merge_ht) { qi_bpe_free(tok); return -9; }
        tok->merge_ht_mask = cap - 1u;

        for (uint32_t r = 0; r < n_merges; ++r) {
            if (p + 12u > end) { qi_bpe_free(tok); return -10; }
            uint32_t triple[3];
            memcpy(triple, p, 12u);
            p += 12u;

            uint64_t key = ((uint64_t)(triple[0] + 1u) << 32) | (uint64_t)(triple[1] + 1u);
            uint32_t idx = (uint32_t)hash_pair_u64(key) & tok->merge_ht_mask;
            while (tok->merge_ht[idx].key != 0u) {
                if (tok->merge_ht[idx].key == key) break;
                idx = (idx + 1u) & tok->merge_ht_mask;
            }
            if (tok->merge_ht[idx].key == 0u) {
                tok->merge_ht[idx].key       = key;
                tok->merge_ht[idx].rank      = r;
                tok->merge_ht[idx].merged_id = triple[2];
            }
        }
    }

    return 0;
}

void qi_bpe_free(qi_bpe_t *tok) {
    if (!tok) return;
    if (tok->raw_pieces) {
        for (uint32_t i = 0; i < tok->n_tokens; ++i) {
            free(tok->raw_pieces[i]);
        }
        free(tok->raw_pieces);
    }
    free(tok->raw_lens);
    free(tok->merge_ht);
    memset(tok, 0, sizeof(*tok));
}

static inline int lookup_merge(const qi_bpe_t *tok, uint32_t left, uint32_t right,
                               uint32_t *out_rank, uint32_t *out_merged) {
    if (!tok->merge_ht) return 0;
    uint64_t key = ((uint64_t)(left + 1u) << 32) | (uint64_t)(right + 1u);
    uint32_t idx = (uint32_t)hash_pair_u64(key) & tok->merge_ht_mask;
    while (tok->merge_ht[idx].key != 0u) {
        if (tok->merge_ht[idx].key == key) {
            *out_rank   = tok->merge_ht[idx].rank;
            *out_merged = tok->merge_ht[idx].merged_id;
            return 1;
        }
        idx = (idx + 1u) & tok->merge_ht_mask;
    }
    return 0;
}

/* Encode one pre-tokenized chunk (e.g. a word with optional leading space) using exact BPE merges */
static size_t encode_chunk_bpe(const qi_bpe_t *tok, const uint8_t *bytes, size_t len,
                               uint32_t *out_ids, size_t max_out) {
    if (len == 0u || max_out == 0u) return 0u;

    uint32_t buf[512];
    size_t n = 0;
    for (size_t i = 0; i < len && n < 512u; ++i) {
        uint32_t tid = tok->byte_tok[bytes[i]];
        if (tid != UINT32_MAX) {
            buf[n++] = tid;
        }
    }

    /* Iteratively merge lowest-rank adjacent pair */
    while (n >= 2u) {
        uint32_t best_rank   = UINT32_MAX;
        uint32_t best_merged = 0u;
        size_t   best_pos    = SIZE_MAX;

        for (size_t i = 0; i + 1u < n; ++i) {
            uint32_t r = 0u, m = 0u;
            if (lookup_merge(tok, buf[i], buf[i + 1u], &r, &m) && r < best_rank) {
                best_rank   = r;
                best_merged = m;
                best_pos    = i;
            }
        }
        if (best_pos == SIZE_MAX) break;

        buf[best_pos] = best_merged;
        for (size_t i = best_pos + 1u; i + 1u < n; ++i) {
            buf[i] = buf[i + 1u];
        }
        n--;
    }

    size_t copy_n = (n < max_out) ? n : max_out;
    memcpy(out_ids, buf, copy_n * sizeof(uint32_t));
    return copy_n;
}

static int is_ascii_letter_or_utf8(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0x80u);
}

/* Lightweight Qwen2-compatible pre-tokenizer + BPE encoder */
size_t qi_bpe_encode(const qi_bpe_t *tok, const char *text, uint32_t *out_ids, size_t max_out) {
    if (!tok || !text || !out_ids || max_out == 0u) return 0u;
    const uint8_t *s = (const uint8_t *)text;
    size_t len = strlen(text);
    size_t pos = 0, out_n = 0;

    while (pos < len && out_n < max_out) {
        size_t start = pos;
        uint8_t c = s[pos];

        if (c == '\n' || c == '\r') {
            pos++;
            while (pos < len && (s[pos] == '\n' || s[pos] == '\r')) pos++;
        } else if (c >= '0' && c <= '9') {
            /* Qwen2 splits individual digits */
            pos++;
        } else if (c == ' ') {
            /* Attach single leading space to following word/punct, like Qwen2 GPT-2 pre-tokenizer */
            pos++;
            if (pos < len && is_ascii_letter_or_utf8(s[pos])) {
                while (pos < len && is_ascii_letter_or_utf8(s[pos])) pos++;
            } else if (pos < len && s[pos] == ' ') {
                while (pos < len && s[pos] == ' ') pos++;
            } else if (pos < len && s[pos] != '\n' && s[pos] != '\r' && !(s[pos] >= '0' && s[pos] <= '9')) {
                pos++;
            }
        } else if (is_ascii_letter_or_utf8(c)) {
            while (pos < len && is_ascii_letter_or_utf8(s[pos])) pos++;
        } else {
            pos++;
        }

        out_n += encode_chunk_bpe(tok, s + start, pos - start, out_ids + out_n, max_out - out_n);
    }
    return out_n;
}

size_t qi_bpe_encode_chatml(const qi_bpe_t *tok,
                            const char *system_prompt,
                            const char *user_prompt,
                            uint32_t *out_ids,
                            size_t max_out) {
    if (!tok || !out_ids || max_out < 16u) return 0u;
    size_t n = 0;

    if (tok->im_start_id > 0u && tok->im_end_id > 0u) {
        if (system_prompt && system_prompt[0]) {
            if (n < max_out) out_ids[n++] = tok->im_start_id;
            n += qi_bpe_encode(tok, "system\n", out_ids + n, max_out - n);
            n += qi_bpe_encode(tok, system_prompt, out_ids + n, max_out - n);
            if (n < max_out) out_ids[n++] = tok->im_end_id;
            n += qi_bpe_encode(tok, "\n", out_ids + n, max_out - n);
        }
        if (n < max_out) out_ids[n++] = tok->im_start_id;
        n += qi_bpe_encode(tok, "user\n", out_ids + n, max_out - n);
        n += qi_bpe_encode(tok, user_prompt ? user_prompt : "", out_ids + n, max_out - n);
        if (n < max_out) out_ids[n++] = tok->im_end_id;
        n += qi_bpe_encode(tok, "\n", out_ids + n, max_out - n);
        if (n < max_out) out_ids[n++] = tok->im_start_id;
        n += qi_bpe_encode(tok, "assistant\n", out_ids + n, max_out - n);
    } else {
        if (tok->bos_id > 0u && n < max_out) out_ids[n++] = tok->bos_id;
        n += qi_bpe_encode(tok, user_prompt ? user_prompt : "", out_ids + n, max_out - n);
    }
    return n;
}

size_t qi_bpe_decode_piece(const qi_bpe_t *tok, uint32_t token_id, const char **out_ptr) {
    if (!tok || token_id >= tok->n_tokens || !tok->raw_pieces[token_id]) {
        if (out_ptr) *out_ptr = "";
        return 0u;
    }
    if (out_ptr) *out_ptr = tok->raw_pieces[token_id];
    return (size_t)tok->raw_lens[token_id];
}
