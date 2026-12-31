/*
 * QI-Base3-LLM (JRQ Soft)
 * qi_kb.c — C11 Zero-Dependency Technical Manual Knowledge Engine
 *           with Hardware-Domain Isolation (ARM64 vs x86_64 Anti-Mixup Guard)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_kb.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a_64(const char *s, size_t n) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static size_t fold_pt_ascii(const char *in, char *out, size_t cap) {
    size_t w = 0;
    for (size_t i = 0; in[i] && w + 1u < cap; ) {
        unsigned char c = (unsigned char)in[i];
        if (c == 0xC3u && in[i + 1]) {
            unsigned char b = (unsigned char)in[i + 1];
            i += 2;
            switch (b) {
                case 0x80: case 0x81: case 0x82: case 0x83: case 0x84: case 0x85:
                case 0xA0: case 0xA1: case 0xA2: case 0xA3: case 0xA4: case 0xA5:
                    out[w++] = 'a'; break;
                case 0x87: case 0xA7: out[w++] = 'c'; break;
                case 0x88: case 0x89: case 0x8A: case 0x8B:
                case 0xA8: case 0xA9: case 0xAA: case 0xAB:
                    out[w++] = 'e'; break;
                case 0x8C: case 0x8D: case 0x8E: case 0x8F:
                case 0xAC: case 0xAD: case 0xAE: case 0xAF:
                    out[w++] = 'i'; break;
                case 0x92: case 0x93: case 0x94: case 0x95: case 0x96:
                case 0xB2: case 0xB3: case 0xB4: case 0xB5: case 0xB6:
                    out[w++] = 'o'; break;
                case 0x99: case 0x9A: case 0x9B: case 0x9C:
                case 0xB9: case 0xBA: case 0xBB: case 0xBC:
                    out[w++] = 'u'; break;
                default: out[w++] = ' '; break;
            }
            continue;
        }
        if (c >= 'A' && c <= 'Z') {
            out[w++] = (char)(c + 32);
        } else if (isalnum(c) || c == '_') {
            out[w++] = (char)c;
        } else {
            out[w++] = ' ';
        }
        i += 1;
    }
    out[w] = '\0';
    return w;
}

static int is_pt_stopword(const char *tok, size_t len) {
    if (len <= 1u) return 1;
    static const char *const sw[] = {
        "de", "da", "do", "das", "dos", "em", "no", "na", "nos", "nas",
        "um", "uma", "os", "as", "que", "qual", "quais", "como", "para", "pra",
        "por", "com", "sem", "entre", "sobre", "sao", "tem", "faz", "fazem",
        "serve", "servem", "explica", "explique", "diga", "diz", "me", "the",
        "and", "for", "with", "what", "how", "is", "are", "uso", "geral", "instrucao"
    };
    for (size_t i = 0; i < sizeof(sw) / sizeof(sw[0]); ++i) {
        if (strlen(sw[i]) == len && memcmp(tok, sw[i], len) == 0) return 1;
    }
    return 0;
}

static int match_list(const char *tok, size_t len, const char *const *list, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (strlen(list[i]) == len && memcmp(tok, list[i], len) == 0) return 1;
    }
    return 0;
}

static uint32_t token_domain_bit(const char *tok, size_t len) {
    static const char *const arm_kw[] = {
        "arm", "arm64", "aarch64", "cortex", "neon", "aapcs64",
        "ldp", "stp", "sdot", "udot", "tbl", "vqtbl1q_u8", "prfm",
        "dmb", "dsb", "isb", "ldar", "stlr", "ldxr", "stxr",
        "cbz", "cbnz", "tbz", "tbnz", "csel", "ubfx", "sbfx", "sxtw",
        "bic", "eor", "clz", "lsr", "asr", "fmla", "ldrsh",
        "xzr", "wzr", "x30", "x29", "x0", "sp", "sctlr_el1",
        "cntvct_el0", "cntfrq_el0", "el0", "el1", "el2", "el3", "yield", "biglittle"
    };
    static const char *const x86_kw[] = {
        "x86", "x86_64", "x64", "amd64", "intel", "avx", "avx2", "avx512", "sse",
        "lea", "andn", "vpshufb", "vfmadd231ps", "lfence", "sfence", "mfence",
        "rdtsc", "rdtscp", "cmov", "cmpxchg", "lzcnt", "tzcnt", "prefetcht0",
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "rip", "rflags",
        "eax", "xmm", "ymm", "zmm", "tso", "ring", "pause", "push", "pop",
        "call", "jmp", "shr", "sar", "system"
    };
    uint32_t d = QI_DOM_NONE;
    if (match_list(tok, len, arm_kw, sizeof(arm_kw) / sizeof(arm_kw[0]))) d |= QI_DOM_ARM64;
    if (match_list(tok, len, x86_kw, sizeof(x86_kw) / sizeof(x86_kw[0]))) d |= QI_DOM_X86;
    return d;
}

/* Normalize domain aliases so "x86" matches "x86_64" and "arm" matches "arm64" */
static uint64_t hash_canonical_tok(const char *tok, size_t len) {
    if ((len == 3 && memcmp(tok, "x86", 3) == 0) ||
        (len == 3 && memcmp(tok, "x64", 3) == 0) ||
        (len == 5 && memcmp(tok, "amd64", 5) == 0)) {
        return fnv1a_64("x86_64", 6);
    }
    if ((len == 3 && memcmp(tok, "arm", 3) == 0) ||
        (len == 7 && memcmp(tok, "aarch64", 7) == 0)) {
        return fnv1a_64("arm64", 5);
    }
    return fnv1a_64(tok, len);
}

static void tokenize_text(const char *text,
                          uint64_t *out_hashes,
                          uint32_t *out_count,
                          uint32_t *out_domain,
                          uint64_t *out_seq_hash) {
    char buf[2048];
    size_t n = fold_pt_ascii(text, buf, sizeof(buf));
    uint32_t cnt = 0;
    uint32_t dom = QI_DOM_NONE;
    uint64_t seq = UINT64_C(14695981039346656037);

    size_t i = 0;
    while (i < n) {
        while (i < n && buf[i] == ' ') i++;
        size_t start = i;
        while (i < n && buf[i] != ' ') i++;
        size_t tlen = i - start;
        if (tlen == 0) continue;

        dom |= token_domain_bit(buf + start, tlen);
        if (is_pt_stopword(buf + start, tlen)) continue;

        uint64_t h = hash_canonical_tok(buf + start, tlen);
        seq ^= h;
        seq *= UINT64_C(1099511628211);

        int dup = 0;
        for (uint32_t k = 0; k < cnt; ++k) {
            if (out_hashes[k] == h) { dup = 1; break; }
        }
        if (!dup && cnt < QI_KB_MAX_WORDS) {
            out_hashes[cnt++] = h;
        }
    }

    *out_count = cnt;
    if (out_domain) *out_domain = dom;
    if (out_seq_hash) *out_seq_hash = seq;
}

uint32_t qi_kb_detect_domain(const char *text) {
    uint64_t tmp[QI_KB_MAX_WORDS];
    uint32_t cnt = 0;
    uint32_t dom = QI_DOM_NONE;
    tokenize_text(text ? text : "", tmp, &cnt, &dom, NULL);
    return dom;
}

void qi_kb_init(qi_kb_t *kb) {
    memset(kb, 0, sizeof(*kb));
}

void qi_kb_free(qi_kb_t *kb) {
    if (!kb) return;
    for (size_t i = 0; i < kb->count; ++i) {
        free(kb->entries[i].id);
        free(kb->entries[i].area);
        free(kb->entries[i].subarea);
        free(kb->entries[i].pergunta);
        free(kb->entries[i].resposta);
    }
    free(kb->entries);
    memset(kb, 0, sizeof(*kb));
}

/* ---- Minimal Zero-Dependency JSON String Extractor for QI Packs ---- */

static const char *skip_json_ws(const char *p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static char *parse_json_string(const char **pp) {
    const char *p = skip_json_ws(*pp);
    if (*p != '"') return NULL;
    p++;

    size_t cap = 128u;
    size_t len = 0;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;

    while (*p && *p != '"') {
        unsigned char c = (unsigned char)*p++;
        if (c == '\\' && *p) {
            char esc = *p++;
            switch (esc) {
                case '"':  c = '"'; break;
                case '\\': c = '\\'; break;
                case '/':  c = '/'; break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                default:   c = (unsigned char)esc; break;
            }
        }
        if (len + 2u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(out, cap);
            if (!nb) { free(out); return NULL; }
            out = nb;
        }
        out[len++] = (char)c;
    }
    if (*p == '"') p++;
    out[len] = '\0';
    *pp = p;
    return out;
}

static const char *skip_json_value(const char *p) {
    p = skip_json_ws(p);
    if (*p == '"') {
        char *tmp = parse_json_string(&p);
        free(tmp);
        return p;
    }
    if (*p == '{' || *p == '[') {
        char open_c = *p;
        char close_c = (open_c == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') {
                char *tmp = parse_json_string(&p);
                free(tmp);
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']') p++;
    return p;
}

static int kb_push_entry(qi_kb_t *kb,
                         char *id,
                         char *area,
                         char *subarea,
                         char *pergunta,
                         char *resposta) {
    if (kb->count == kb->cap) {
        size_t ncap = kb->cap ? (kb->cap * 2u) : 64u;
        qi_kb_entry_t *ne = (qi_kb_entry_t *)realloc(kb->entries, ncap * sizeof(qi_kb_entry_t));
        if (!ne) return -1;
        kb->entries = ne;
        kb->cap = ncap;
    }

    qi_kb_entry_t *e = &kb->entries[kb->count++];
    memset(e, 0, sizeof(*e));
    e->id       = id;
    e->area     = area;
    e->subarea  = subarea;
    e->pergunta = pergunta;
    e->resposta = resposta;

    /* Index pergunta + subarea + area keywords, with domain strictly derived from area/pergunta */
    uint32_t d_area = qi_kb_detect_domain(area ? area : "");
    uint32_t d_sub  = qi_kb_detect_domain(subarea ? subarea : "");
    uint32_t d_q    = 0;

    char combined[1536];
    snprintf(combined, sizeof(combined), "%s %s", pergunta ? pergunta : "", subarea ? subarea : "");
    tokenize_text(combined, e->word_hashes, &e->word_count, &d_q, &e->seq_hash);

    /* Primary domain comes from area/subarea when unambiguous (e.g. "Engenharia x86_64" vs "Engenharia ARM64") */
    if (d_area != QI_DOM_NONE) {
        e->domain_mask = d_area;
    } else if (d_sub != QI_DOM_NONE) {
        e->domain_mask = d_sub;
    } else {
        e->domain_mask = d_q;
    }
    return 0;
}

int qi_kb_load_json(qi_kb_t *kb, const char *json_path) {
    FILE *fp = fopen(json_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    if (fsz <= 0) { fclose(fp); return -2; }
    fseek(fp, 0, SEEK_SET);

    char *buf = (char *)malloc((size_t)fsz + 1u);
    if (!buf) { fclose(fp); return -3; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return -4;
    }
    buf[fsz] = '\0';
    fclose(fp);

    const char *p = strstr(buf, "\"records\"");
    if (!p) { free(buf); return -5; }
    p = strchr(p, '[');
    if (!p) { free(buf); return -6; }
    p++;

    int added = 0;
    while (*p) {
        p = skip_json_ws(p);
        if (*p == ']') break;
        if (*p == ',') { p++; continue; }
        if (*p != '{') { p++; continue; }
        p++;

        char *id = NULL, *area = NULL, *subarea = NULL, *pergunta = NULL, *resposta = NULL;
        while (*p) {
            p = skip_json_ws(p);
            if (*p == '}') { p++; break; }
            if (*p == ',') { p++; continue; }
            char *key = parse_json_string(&p);
            if (!key) break;
            p = skip_json_ws(p);
            if (*p == ':') p++;
            p = skip_json_ws(p);

            if (*p == '"') {
                char *val = parse_json_string(&p);
                if (strcmp(key, "id") == 0) { free(id); id = val; }
                else if (strcmp(key, "area") == 0) { free(area); area = val; }
                else if (strcmp(key, "subarea") == 0) { free(subarea); subarea = val; }
                else if (strcmp(key, "pergunta") == 0) { free(pergunta); pergunta = val; }
                else if (strcmp(key, "resposta") == 0) { free(resposta); resposta = val; }
                else free(val);
            } else {
                p = skip_json_value(p);
            }
            free(key);
        }

        if (pergunta && resposta && pergunta[0] && resposta[0]) {
            if (kb_push_entry(kb, id, area, subarea, pergunta, resposta) == 0) {
                added++;
            } else {
                free(id); free(area); free(subarea); free(pergunta); free(resposta);
            }
        } else {
            free(id); free(area); free(subarea); free(pergunta); free(resposta);
        }
    }

    free(buf);
    return added;
}

/* ---- Domain-Isolated Query Engine (Anti-Mixup ARM64 vs x86_64) ---- */

static qi_kb_hit_t find_best_in_domain(const qi_kb_t *kb,
                                       const uint64_t *q_words,
                                       uint32_t q_cnt,
                                       uint64_t q_seq,
                                       uint32_t required_domain,
                                       uint32_t forbidden_domain) {
    qi_kb_hit_t best;
    memset(&best, 0, sizeof(best));

    for (size_t i = 0; i < kb->count; ++i) {
        const qi_kb_entry_t *e = &kb->entries[i];

        /* Strict hardware domain guard: NEVER mix x86_64 and ARM64! */
        if (required_domain != QI_DOM_NONE && (e->domain_mask & required_domain) == 0u) {
            continue;
        }
        if (forbidden_domain != QI_DOM_NONE &&
            (e->domain_mask & forbidden_domain) != 0u &&
            (e->domain_mask & required_domain) == 0u) {
            continue;
        }

        uint32_t matched = 0;
        for (uint32_t qi = 0; qi < q_cnt; ++qi) {
            for (uint32_t ei = 0; ei < e->word_count; ++ei) {
                if (q_words[qi] == e->word_hashes[ei]) {
                    matched++;
                    break;
                }
            }
        }

        if (matched == 0) continue;

        uint32_t q_cov = (matched * 100u) / q_cnt;
        uint32_t e_cov = (e->word_count > 0) ? ((matched * 100u) / e->word_count) : 0u;
        uint32_t score = matched * 300u + q_cov * 2u + e_cov;
        if (e->seq_hash == q_seq) score += 10000u;

        /* Require meaningful overlap (at least 2 keywords OR >= 50% coverage) */
        if (matched >= 2u || q_cov >= 50u || e_cov >= 50u) {
            if (score > best.score) {
                best.entry         = e;
                best.score         = score;
                best.matched_words = matched;
                best.domain_mask   = e->domain_mask;
            }
        }
    }
    return best;
}

size_t qi_kb_query(const qi_kb_t *kb,
                   const char *query,
                   qi_kb_hit_t *out_hits,
                   size_t max_hits) {
    if (!kb || !query || !out_hits || max_hits == 0 || kb->count == 0) return 0;

    uint64_t q_words[QI_KB_MAX_WORDS];
    uint32_t q_cnt = 0;
    uint32_t q_dom = QI_DOM_NONE;
    uint64_t q_seq = 0;
    tokenize_text(query, q_words, &q_cnt, &q_dom, &q_seq);
    if (q_cnt == 0) return 0;

    size_t n_out = 0;

    /* Case 1: Comparison query mentioning BOTH ARM64 and x86_64 -> return best from EACH manual! */
    if (q_dom == (QI_DOM_ARM64 | QI_DOM_X86) && max_hits >= 2u) {
        qi_kb_hit_t arm_hit = find_best_in_domain(kb, q_words, q_cnt, q_seq, QI_DOM_ARM64, QI_DOM_NONE);
        qi_kb_hit_t x86_hit = find_best_in_domain(kb, q_words, q_cnt, q_seq, QI_DOM_X86, QI_DOM_NONE);
        if (arm_hit.entry) out_hits[n_out++] = arm_hit;
        if (x86_hit.entry) out_hits[n_out++] = x86_hit;
        return n_out;
    }

    /* Case 2: Query specifically targets ARM64 -> forbid pure x86_64 */
    if (q_dom == QI_DOM_ARM64) {
        qi_kb_hit_t h = find_best_in_domain(kb, q_words, q_cnt, q_seq, QI_DOM_ARM64, QI_DOM_X86);
        if (h.entry) out_hits[n_out++] = h;
        return n_out;
    }

    /* Case 3: Query specifically targets x86_64 -> forbid pure ARM64 */
    if (q_dom == QI_DOM_X86) {
        qi_kb_hit_t h = find_best_in_domain(kb, q_words, q_cnt, q_seq, QI_DOM_X86, QI_DOM_ARM64);
        if (h.entry) out_hits[n_out++] = h;
        return n_out;
    }

    /* Case 4: Generic query without explicit architecture -> best overall match */
    qi_kb_hit_t h = find_best_in_domain(kb, q_words, q_cnt, q_seq, QI_DOM_NONE, QI_DOM_NONE);
    if (h.entry) out_hits[n_out++] = h;
    return n_out;
}
