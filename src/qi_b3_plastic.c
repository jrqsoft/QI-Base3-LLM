/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_b3_plastic.c — Flash-as-RAM Base-3 Plastic Neural Vault (.tdb3p)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_b3_plastic.h"
#include "qi_formula.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t splitmix64(uint64_t x) {
    x += UINT64_C(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x >> 31);
}

static uint64_t fnv1a_64(const char *s, size_t len) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static int is_stopword(const char *w, size_t len) {
    if (len <= 1u) return 1;
    static const char *const stops[] = {
        "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
        "um", "uma", "os", "as", "que", "com", "por", "para", "como",
        "qual", "quais", "quero", "queria", "voce", "me", "calcule",
        "calculasse", "calcular", "tenho", "igual", "vale", "valendo",
        "the", "and", "for", "with", "that", "this", "what", "how"
    };
    for (size_t i = 0; i < sizeof(stops) / sizeof(stops[0]); ++i) {
        if (strlen(stops[i]) == len && memcmp(w, stops[i], len) == 0) return 1;
    }
    return 0;
}

static int is_number_tok(const char *w, size_t len) {
    if (len == 0) return 0;
    for (size_t i = 0; i < len; ++i) {
        if (!isdigit((unsigned char)w[i]) && w[i] != '.' && w[i] != ',') return 0;
    }
    return 1;
}

/* Fold UTF-8 PT-BR accents + lowercase into clean ASCII tokens */
static size_t fold_text(const char *in, char *out, size_t cap) {
    size_t w = 0;
    int last_sp = 1;
    for (size_t i = 0; in[i] && w + 1u < cap; ) {
        unsigned char c = (unsigned char)in[i];
        unsigned char m = 0;
        if (c == 0xC3u && in[i + 1]) {
            unsigned char b = (unsigned char)in[i + 1];
            i += 2;
            switch (b) {
                case 0x80: case 0x81: case 0x82: case 0x83: case 0x84: case 0x85:
                case 0xA0: case 0xA1: case 0xA2: case 0xA3: case 0xA4: case 0xA5:
                    m = 'a'; break;
                case 0x87: case 0xA7: m = 'c'; break;
                case 0x88: case 0x89: case 0x8A: case 0x8B:
                case 0xA8: case 0xA9: case 0xAA: case 0xAB:
                    m = 'e'; break;
                case 0x8C: case 0x8D: case 0x8E: case 0x8F:
                case 0xAC: case 0xAD: case 0xAE: case 0xAF:
                    m = 'i'; break;
                case 0x92: case 0x93: case 0x94: case 0x95: case 0x96:
                case 0xB2: case 0xB3: case 0xB4: case 0xB5: case 0xB6:
                    m = 'o'; break;
                case 0x99: case 0x9A: case 0x9B: case 0x9C:
                case 0xB9: case 0xBA: case 0xBB: case 0xBC:
                    m = 'u'; break;
                default: m = ' '; break;
            }
        } else {
            i += 1;
            if (c >= 'A' && c <= 'Z') m = (unsigned char)(c + 32);
            else if (isalnum(c) || c == '_') m = c;
            else m = ' ';
        }
        if (m == ' ') {
            if (!last_sp) { out[w++] = ' '; last_sp = 1; }
        } else {
            out[w++] = (char)m;
            last_sp = 0;
        }
    }
    while (w > 0 && out[w - 1] == ' ') w--;
    out[w] = '\0';
    return w;
}

/*
 * Encode a prompt into:
 *   1) Deterministic 64-bit opcode64 (ignoring numbers so formulas match across values!)
 *   2) Normalized 256-dim semantic projection vector (ready for Base-3 {0,+-1,+-3,+-9}
 *      bitplane quantization and 0-MUL qi_b3_dot_block_leaf scoring!)
 */
static uint64_t encode_prompt_sig(const char *prompt, float out_vec[QI_B3P_SIG_DIM]) {
    memset(out_vec, 0, sizeof(float) * QI_B3P_SIG_DIM);
    char norm[1024];
    size_t nlen = fold_text(prompt, norm, sizeof(norm));
    if (nlen == 0) return 0;

    uint64_t bag_op = 0;
    size_t i = 0;
    while (i < nlen) {
        while (i < nlen && norm[i] == ' ') i++;
        size_t start = i;
        while (i < nlen && norm[i] != ' ') i++;
        size_t tlen = i - start;
        if (tlen == 0) continue;

        const char *tok = norm + start;
        /* Ignore numbers and single-letter variable names so formulas generalize! */
        if (is_number_tok(tok, tlen) || is_stopword(tok, tlen)) continue;

        uint64_t h = fnv1a_64(tok, tlen);
        bag_op ^= splitmix64(h);

        /* Project token + 3-char subword stems into 256-dim signed sparse vector */
        for (int k = 0; k < 4; ++k) {
            uint64_t s = splitmix64(h + (uint64_t)k * UINT64_C(0x9E3779B97F4A7C15));
            uint32_t idx = (uint32_t)(s & (QI_B3P_SIG_DIM - 1u));
            float sign = (s & UINT64_C(0x100)) ? 1.0f : -1.0f;
            out_vec[idx] += sign * 2.0f;
        }
        /* Also project 4-char prefix for PT-BR morphology (registrador/registradores, triangulo/triangulos) */
        if (tlen >= 4u) {
            uint64_t hp = fnv1a_64(tok, 4u);
            for (int k = 0; k < 2; ++k) {
                uint64_t s = splitmix64(hp ^ ((uint64_t)(k + 1) * UINT64_C(0xBF58476D1CE4E5B9)));
                uint32_t idx = (uint32_t)(s & (QI_B3P_SIG_DIM - 1u));
                float sign = (s & UINT64_C(0x200)) ? 1.0f : -1.0f;
                out_vec[idx] += sign * 1.0f;
            }
        }
    }

    /* L2-normalize so Base-3 dot product equals cosine similarity in [-1, 1] */
    float norm2 = 0.0f;
    for (size_t d = 0; d < QI_B3P_SIG_DIM; ++d) norm2 += out_vec[d] * out_vec[d];
    if (norm2 > 1e-8f) {
        float inv = 1.0f / sqrtf(norm2);
        for (size_t d = 0; d < QI_B3P_SIG_DIM; ++d) out_vec[d] *= inv;
    }

    return bag_op;
}

uint32_t qi_b3p_detect_domain(const char *text) {
    if (!text) return QI_B3P_DOM_GENERAL;
    char norm[1024];
    fold_text(text, norm, sizeof(norm));
    uint32_t dom = QI_B3P_DOM_GENERAL;

    static const char *const arm_w[] = {"arm64", "aarch64", "cortex", "neon", "aapcs64", "xzr", "x30", "ldp", "stp"};
    static const char *const x86_w[] = {"x86_64", "x86", "amd64", "avx", "avx2", "sse", "rax", "rdi", "rsp", "lea"};
    for (size_t i = 0; i < sizeof(arm_w) / sizeof(arm_w[0]); ++i) {
        if (strstr(norm, arm_w[i])) { dom |= QI_B3P_DOM_ARM64; break; }
    }
    for (size_t i = 0; i < sizeof(x86_w) / sizeof(x86_w[0]); ++i) {
        if (strstr(norm, x86_w[i])) { dom |= QI_B3P_DOM_X86; break; }
    }
    if (strstr(text, "[[CALC:")) dom |= QI_B3P_DOM_FORMULA;
    return dom;
}

static int domains_conflict(uint32_t q_dom, uint32_t r_dom) {
    uint32_t qa = q_dom & (QI_B3P_DOM_ARM64 | QI_B3P_DOM_X86);
    uint32_t ra = r_dom & (QI_B3P_DOM_ARM64 | QI_B3P_DOM_X86);
    if (qa == QI_B3P_DOM_ARM64 && ra == QI_B3P_DOM_X86) return 1;
    if (qa == QI_B3P_DOM_X86   && ra == QI_B3P_DOM_ARM64) return 1;
    return 0;
}

int qi_b3p_open(const char *path, qi_b3p_db_t *db) {
    if (!path || !db) return -1;
    memset(db, 0, sizeof(*db));
    db->fd = -1;
    snprintf(db->path, sizeof(db->path), "%s", path);
    snprintf(db->stage_path, sizeof(db->stage_path), "%s.stage", path);

    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return -2;

    off_t sz = lseek(fd, 0, SEEK_END);
    if (sz == 0) {
        memset(&db->hdr, 0, sizeof(db->hdr));
        memcpy(db->hdr.magic, QI_TDB3P_MAGIC, 8);
        db->hdr.version = QI_TDB3P_VERSION;
        db->hdr.record_count = 0;
        db->hdr.tail_off64 = sizeof(qi_b3p_file_hdr_t);
        db->hdr.head_global_off64 = 0;
        if (pwrite(fd, &db->hdr, sizeof(db->hdr), 0) != (ssize_t)sizeof(db->hdr)) {
            close(fd);
            return -3;
        }
        fsync(fd);
    } else {
        if (pread(fd, &db->hdr, sizeof(db->hdr), 0) != (ssize_t)sizeof(db->hdr) ||
            memcmp(db->hdr.magic, QI_TDB3P_MAGIC, 8) != 0) {
            close(fd);
            return -4;
        }
    }

    db->fd = fd;
    db->has_staged = (access(db->stage_path, F_OK) == 0) ? 1 : 0;
    return 0;
}

void qi_b3p_close(qi_b3p_db_t *db) {
    if (!db) return;
    if (db->fd >= 0) {
        close(db->fd);
        db->fd = -1;
    }
}

int qi_b3p_stage(qi_b3p_db_t *db,
                 const char *pattern,
                 const char *response_template,
                 uint32_t domain_mask) {
    if (!db || db->fd < 0 || !pattern || !response_template) return -1;

    float vec[QI_B3P_SIG_DIM];
    uint64_t op64 = encode_prompt_sig(pattern, vec);

    qi_b3p_rec_hdr_t rec;
    memset(&rec, 0, sizeof(rec));
    rec.opcode64 = op64;
    qi_b3_quantize_row(vec, QI_B3P_SIG_DIM, rec.sig_blocks);
    rec.domain_mask = (domain_mask != 0u) ? domain_mask : qi_b3p_detect_domain(pattern);
    if (strstr(response_template, "[[CALC:")) rec.domain_mask |= QI_B3P_DOM_FORMULA;
    rec.pattern_len = (uint32_t)strlen(pattern);
    rec.template_len = (uint32_t)strlen(response_template);

    int sfd = open(db->stage_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (sfd < 0) return -2;

    int ok = 1;
    if (write(sfd, &rec, sizeof(rec)) != (ssize_t)sizeof(rec)) ok = 0;
    if (ok && rec.pattern_len > 0 &&
        write(sfd, pattern, rec.pattern_len) != (ssize_t)rec.pattern_len) ok = 0;
    if (ok && rec.template_len > 0 &&
        write(sfd, response_template, rec.template_len) != (ssize_t)rec.template_len) ok = 0;
    fsync(sfd);
    close(sfd);

    if (!ok) {
        unlink(db->stage_path);
        return -3;
    }
    db->has_staged = 1;
    return 0;
}

int qi_b3p_rollback_errada(qi_b3p_db_t *db) {
    if (!db) return -1;
    unlink(db->stage_path);
    db->has_staged = 0;
    return 0;
}

int qi_b3p_commit_certa(qi_b3p_db_t *db) {
    if (!db || db->fd < 0 || !db->has_staged) return -1;

    int sfd = open(db->stage_path, O_RDONLY);
    if (sfd < 0) {
        db->has_staged = 0;
        return -2;
    }

    qi_b3p_rec_hdr_t rec;
    if (read(sfd, &rec, sizeof(rec)) != (ssize_t)sizeof(rec)) {
        close(sfd);
        return -3;
    }
    size_t pay_len = (size_t)rec.pattern_len + (size_t)rec.template_len;
    char *payload = (char *)malloc(pay_len + 1u);
    if (!payload) {
        close(sfd);
        return -4;
    }
    if (pay_len > 0 && read(sfd, payload, pay_len) != (ssize_t)pay_len) {
        free(payload);
        close(sfd);
        return -5;
    }
    close(sfd);

    /* Link 64-bit jump pointers directly in Flash before atomic header update */
    uint64_t new_off64 = db->hdr.tail_off64;
    uint32_t bucket = (uint32_t)(rec.opcode64 & (QI_TDB3P_BUCKETS - 1u));
    rec.next_bucket_off64 = db->hdr.bucket_head[bucket];
    rec.prev_global_off64 = db->hdr.head_global_off64;

    if (pwrite(db->fd, &rec, sizeof(rec), (off_t)new_off64) != (ssize_t)sizeof(rec) ||
        (pay_len > 0 && pwrite(db->fd, payload, pay_len, (off_t)(new_off64 + sizeof(rec))) != (ssize_t)pay_len)) {
        free(payload);
        return -6;
    }
    free(payload);

    /* Align next tail offset to 8 bytes for clean 64-bit aligned jumps */
    uint64_t next_tail = (new_off64 + sizeof(rec) + (uint64_t)pay_len + 7u) & ~UINT64_C(7);
    db->hdr.tail_off64 = next_tail;
    db->hdr.head_global_off64 = new_off64;
    db->hdr.bucket_head[bucket] = new_off64;
    db->hdr.record_count += 1u;

    if (pwrite(db->fd, &db->hdr, sizeof(db->hdr), 0) != (ssize_t)sizeof(db->hdr)) {
        return -7;
    }
    fsync(db->fd);

    unlink(db->stage_path);
    db->has_staged = 0;
    return 0;
}

int qi_b3p_query(const qi_b3p_db_t *db, const char *prompt, qi_b3p_result_t *out) {
    if (!db || db->fd < 0 || !prompt || !out) return 0;
    memset(out, 0, sizeof(*out));
    if (db->hdr.record_count == 0) return 0;

    float qvec[QI_B3P_SIG_DIM];
    uint64_t qop64 = encode_prompt_sig(prompt, qvec);
    uint32_t q_dom = qi_b3p_detect_domain(prompt);

    /* Build L1d 4-weight activation LUT on stack (2 KB) for 0-MUL Base-3 scoring */
    int16_t lut4[(QI_B3P_SIG_DIM / 4u) * 16u];
    float x_scale = qi_b3_prepare_lut4(qvec, QI_B3P_SIG_DIM, lut4);

    uint64_t best_off = 0;
    qi_b3p_rec_hdr_t best_rec;
    memset(&best_rec, 0, sizeof(best_rec));
    float best_sim = 0.0f;
    int match_kind = 0;
    uint32_t hops = 0;

    /* Phase 1: O(1) 64-bit bucket jump by opcode64 (reads data + next 64-bit jump!) */
    if (qop64 != 0) {
        uint32_t bucket = (uint32_t)(qop64 & (QI_TDB3P_BUCKETS - 1u));
        uint64_t off = db->hdr.bucket_head[bucket];
        while (off >= sizeof(qi_b3p_file_hdr_t) && off < db->hdr.tail_off64 && hops < 64u) {
            qi_b3p_rec_hdr_t rec;
            if (pread(db->fd, &rec, sizeof(rec), (off_t)off) != (ssize_t)sizeof(rec)) break;
            hops++;
            if (rec.opcode64 == qop64 && !domains_conflict(q_dom, rec.domain_mask)) {
                best_off = off;
                best_rec = rec;
                best_sim = 1.0f;
                match_kind = 1;
                break;
            }
            off = rec.next_bucket_off64;
        }
    }

    /* Phase 2: Flash-as-RAM 64-bit chain walk + Base-3 0-MUL dot product generalization */
    if (match_kind == 0) {
        uint64_t off = db->hdr.head_global_off64;
        uint32_t scanned = 0;
        while (off >= sizeof(qi_b3p_file_hdr_t) && off < db->hdr.tail_off64 && scanned < 4096u) {
            qi_b3p_rec_hdr_t rec;
            if (pread(db->fd, &rec, sizeof(rec), (off_t)off) != (ssize_t)sizeof(rec)) break;
            hops++;
            scanned++;
            if (!domains_conflict(q_dom, rec.domain_mask)) {
                /* ZERO-MUL Base-3 similarity using exact same bare-metal leaf kernel! */
                float sim = qi_b3_dot_row(rec.sig_blocks, QI_B3P_SIG_BLOCKS, lut4, x_scale);
                if (sim > best_sim) {
                    best_sim = sim;
                    best_off = off;
                    best_rec = rec;
                }
            }
            off = rec.prev_global_off64;
        }
        if (best_sim >= 0.45f) {
            match_kind = 2;
        }
    }

    if (match_kind == 0 || best_off == 0 || best_rec.template_len == 0) {
        out->hops = hops;
        return 0;
    }

    /* Read ONLY the matched template string directly from its 64-bit Flash offset */
    size_t tlen = best_rec.template_len;
    if (tlen > sizeof(out->answer) - 1u) tlen = sizeof(out->answer) - 1u;
    char tmpl[1024];
    off_t tmpl_off = (off_t)(best_off + sizeof(qi_b3p_rec_hdr_t) + best_rec.pattern_len);
    if (pread(db->fd, tmpl, tlen, tmpl_off) != (ssize_t)tlen) {
        return 0;
    }
    tmpl[tlen] = '\0';

    /* Bind variables extracted from user's prompt & run any [[CALC: ...]] in C11 ALU quarantine */
    qi_var_t vars[QI_FORMULA_MAX_VARS];
    size_t n_vars = qi_formula_extract_vars(prompt, vars, QI_FORMULA_MAX_VARS);
    int n_calc = qi_calc_resolve_tags(tmpl, vars, n_vars, out->answer, sizeof(out->answer));

    out->matched = match_kind;
    out->calc_executed = n_calc;
    out->similarity = best_sim;
    out->jump_off64 = best_off;
    out->hops = hops;
    return 1;
}
