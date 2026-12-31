/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_math_eval.c — Deterministic C11 Engineering Math Coprocessor
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_math_eval.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif
#ifndef M_E
#define M_E  2.71828182845904523536028747135266250
#endif

typedef struct {
    double       dval;
    __int128     ival;
    int          is_exact_int;
} qi_val_t;

static qi_val_t make_int(__int128 v) {
    qi_val_t r;
    r.ival = v;
    r.dval = (double)v;
    r.is_exact_int = 1;
    return r;
}

static qi_val_t make_dbl(double v) {
    qi_val_t r;
    r.dval = v;
    r.ival = 0;
    r.is_exact_int = 0;
    return r;
}

/* Safe 128-bit integer power (exact up to +-2^120) */
static int int128_pow(__int128 base, long long exp, __int128 *out) {
    if (exp < 0) return 0;
    if (exp == 0) { *out = 1; return 1; }
    if (base == 0) { *out = 0; return 1; }
    if (base == 1) { *out = 1; return 1; }
    if (base == -1) { *out = (exp & 1) ? -1 : 1; return 1; }

    /* Max safe bound: ~2^120 */
    const unsigned __int128 LIMIT = ((unsigned __int128)1u << 120);
    int neg = (base < 0) && ((exp & 1) != 0);
    unsigned __int128 b = (base < 0) ? (unsigned __int128)(-base) : (unsigned __int128)base;
    unsigned __int128 res = 1;
    unsigned long long e = (unsigned long long)exp;

    while (e > 0) {
        if (e & 1ULL) {
            if (b != 0 && res > LIMIT / b) return 0;
            res *= b;
        }
        e >>= 1;
        if (e > 0) {
            if (b != 0 && b > LIMIT / b) return 0;
            b *= b;
        }
    }
    *out = neg ? -(__int128)res : (__int128)res;
    return 1;
}

/* Format __int128 with Portuguese thousands dots (e.g. 18.446.744.073.709.551.616) */
static void format_int128_grouped(__int128 val, char *out, size_t cap) {
    char raw[64];
    int neg = (val < 0);
    unsigned __int128 u = neg ? (unsigned __int128)(-val) : (unsigned __int128)val;

    size_t rlen = 0;
    if (u == 0) {
        raw[rlen++] = '0';
    } else {
        while (u > 0 && rlen < sizeof(raw) - 1u) {
            raw[rlen++] = (char)('0' + (unsigned)(u % 10u));
            u /= 10u;
        }
    }

    size_t w = 0;
    if (neg && w + 1u < cap) out[w++] = '-';
    for (size_t i = 0; i < rlen && w + 1u < cap; ++i) {
        size_t pos_from_right = rlen - 1u - i;
        out[w++] = raw[pos_from_right];
        if (pos_from_right > 0 && (pos_from_right % 3u) == 0u && w + 1u < cap) {
            out[w++] = '.';
        }
    }
    out[w] = '\0';
}

/* ---- PT-BR / UTF-8 Math Preprocessor ---- */

static void fold_utf8_math(const char *in, char *out, size_t cap) {
    size_t w = 0;
    for (size_t i = 0; in[i] && w + 4u < cap; ) {
        unsigned char c = (unsigned char)in[i];
        /* UTF-8 π = 0xCF 0x80 */
        if (c == 0xCFu && (unsigned char)in[i + 1] == 0x80u) {
            out[w++] = ' '; out[w++] = 'p'; out[w++] = 'i'; out[w++] = ' ';
            i += 2;
            continue;
        }
        /* UTF-8 × = 0xC3 0x97, ÷ = 0xC3 0xB7, accents 0xC3 0x80..0xBF */
        if (c == 0xC3u && in[i + 1]) {
            unsigned char b = (unsigned char)in[i + 1];
            i += 2;
            switch (b) {
                case 0x97: out[w++] = ' '; out[w++] = '*'; out[w++] = ' '; break;
                case 0xB7: out[w++] = ' '; out[w++] = '/'; out[w++] = ' '; break;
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
        /* UTF-8 superscripts ² (C2 B2), ³ (C2 B3), ° (C2 B0), middle dot · (C2 B7) */
        if (c == 0xC2u && in[i + 1]) {
            unsigned char b = (unsigned char)in[i + 1];
            i += 2;
            if (b == 0xB2u) { out[w++] = '^'; out[w++] = '2'; }
            else if (b == 0xB3u) { out[w++] = '^'; out[w++] = '3'; }
            else if (b == 0xB7u) { out[w++] = ' '; out[w++] = '*'; out[w++] = ' '; }
            else if (b == 0xB0u) {
                /* degree symbol: multiply by pi/180 via token "deg" */
                if (w + 5u < cap) {
                    memcpy(out + w, " deg ", 5);
                    w += 5;
                }
            } else {
                out[w++] = ' ';
            }
            continue;
        }
        /* UTF-8 minus sign − (E2 88 92) */
        if (c == 0xE2u && (unsigned char)in[i + 1] == 0x88u && (unsigned char)in[i + 2] == 0x92u) {
            out[w++] = '-';
            i += 3;
            continue;
        }

        if (c >= 'A' && c <= 'Z') out[w++] = (char)(c + 32);
        else if (c == '?' || c == '!' || c == ';') out[w++] = ' ';
        else out[w++] = (char)c;
        i += 1;
    }
    out[w] = '\0';
}

static int is_word_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static void replace_phrase(char *buf, size_t cap, const char *needle, const char *repl, int whole_word) {
    size_t nlen = strlen(needle);
    size_t rlen = strlen(repl);
    if (nlen == 0) return;

    char tmp[1024];
    size_t w = 0;
    size_t len = strlen(buf);
    for (size_t i = 0; i < len && w + 1u < sizeof(tmp); ) {
        int match = (i + nlen <= len && memcmp(buf + i, needle, nlen) == 0);
        if (match && whole_word) {
            int left_ok  = (i == 0 || !is_word_char(buf[i - 1]));
            int right_ok = (i + nlen == len || !is_word_char(buf[i + nlen]));
            if (!left_ok || !right_ok) match = 0;
        }
        if (match && w + rlen < sizeof(tmp) - 1u) {
            memcpy(tmp + w, repl, rlen);
            w += rlen;
            i += nlen;
        } else {
            tmp[w++] = buf[i++];
        }
    }
    tmp[w] = '\0';
    size_t copy_n = (w < cap - 1u) ? w : (cap - 1u);
    memcpy(buf, tmp, copy_n);
    buf[copy_n] = '\0';
}

static void normalize_pt_math(const char *prompt, char *out, size_t cap) {
    fold_utf8_math(prompt, out, cap);

    /* Strip polite PT-BR / EN lead-ins */
    static const char *const leadins[] = {
        "qi,", "qi ", "quanto e a ", "quanto e o ", "quanto e ", "quanto da ", "quanto vale ", "quanto fica ",
        "qual e o resultado de ", "qual o resultado de ", "qual e a ", "qual e o ",
        "qual e ", "qual a ", "qual o ", "qual ",
        "calcule a ", "calcule o ", "calcule ", "calcular ", "calcula ",
        "me diz quanto e ", "me diga quanto e ", "me diz ",
        "resolva ", "resolver ", "faca a conta ", "conta ",
        "a ", "o "
    };
    for (int pass = 0; pass < 3; ++pass) {
        char *p = out;
        while (*p == ' ') p++;
        if (p != out) memmove(out, p, strlen(p) + 1u);
        for (size_t k = 0; k < sizeof(leadins) / sizeof(leadins[0]); ++k) {
            size_t llen = strlen(leadins[k]);
            if (strncmp(out, leadins[k], llen) == 0) {
                memmove(out, out + llen, strlen(out + llen) + 1u);
            }
        }
    }

    /* Strip trailing '=' if user ended prompt with "=" */
    size_t len = strlen(out);
    while (len > 0 && (out[len - 1] == ' ' || out[len - 1] == '=' || out[len - 1] == '.')) {
        out[--len] = '\0';
    }

    /* Convert Portuguese decimal comma between digits (3,14 -> 3.14) */
    for (size_t i = 1; i + 1u < len; ++i) {
        if (out[i] == ',' && isdigit((unsigned char)out[i - 1]) && isdigit((unsigned char)out[i + 1])) {
            out[i] = '.';
        }
    }

    /* Replace spoken PT-BR math phrases with clean operators/functions */
    replace_phrase(out, cap, "**", " ^ ", 0);
    replace_phrase(out, cap, "elevado a potencia de", " ^ ", 1);
    replace_phrase(out, cap, "elevado a", " ^ ", 1);
    replace_phrase(out, cap, "potencia de", " ^ ", 1);
    replace_phrase(out, cap, "chapeuzinho", " ^ ", 1);
    replace_phrase(out, cap, "multiplicado por", " * ", 1);
    replace_phrase(out, cap, "vezes", " * ", 1);
    replace_phrase(out, cap, "dividido por", " / ", 1);
    replace_phrase(out, cap, "somado com", " + ", 1);
    replace_phrase(out, cap, "mais", " + ", 1);
    replace_phrase(out, cap, "subtraido de", " - ", 1);
    replace_phrase(out, cap, "menos", " - ", 1);
    replace_phrase(out, cap, "por cento de", " %of ", 1);
    replace_phrase(out, cap, "% de", " %of ", 0);
    replace_phrase(out, cap, "raiz quadrada de", " sqrt ", 1);
    replace_phrase(out, cap, "raiz cubica de", " cbrt ", 1);
    replace_phrase(out, cap, "raiz de", " sqrt ", 1);
    replace_phrase(out, cap, "seno de", " sin ", 1);
    replace_phrase(out, cap, "cosseno de", " cos ", 1);
    replace_phrase(out, cap, "tangente de", " tan ", 1);
    replace_phrase(out, cap, "logaritmo natural de", " ln ", 1);
    replace_phrase(out, cap, "logaritmo de", " log10 ", 1);
    replace_phrase(out, cap, "graus", " deg ", 1);
    replace_phrase(out, cap, "grau", " deg ", 1);

    /* Spoken PT-BR small numbers (safe: non-math sentences still fail strict full-string parser) */
    replace_phrase(out, cap, "zero", "0", 1);
    replace_phrase(out, cap, "dois", "2", 1);
    replace_phrase(out, cap, "tres", "3", 1);
    replace_phrase(out, cap, "quatro", "4", 1);
    replace_phrase(out, cap, "cinco", "5", 1);
    replace_phrase(out, cap, "seis", "6", 1);
    replace_phrase(out, cap, "sete", "7", 1);
    replace_phrase(out, cap, "oito", "8", 1);
    replace_phrase(out, cap, "nove", "9", 1);
    replace_phrase(out, cap, "dez", "10", 1);

    /* Convert standalone 'x' or digit-adjacent 'x' (NOT '0x' hex!) into '*' */
    char tmp[1024];
    size_t w = 0;
    len = strlen(out);
    for (size_t i = 0; i < len && w + 3u < sizeof(tmp); ++i) {
        char c = out[i];
        if (c == 'x') {
            int is_hex = (i > 0 && out[i - 1] == '0' &&
                          (i < 2 || !isalnum((unsigned char)out[i - 2])) &&
                          i + 1u < len && isxdigit((unsigned char)out[i + 1]));
            int prev_ok = (i > 0 && (isdigit((unsigned char)out[i - 1]) || out[i - 1] == ' ' || out[i - 1] == ')'));
            int next_ok = (i + 1u < len && (isdigit((unsigned char)out[i + 1]) || out[i + 1] == ' ' ||
                                            out[i + 1] == '(' ||
                                            (out[i + 1] == 'p' && i + 2u < len && out[i + 2] == 'i')));
            if (!is_hex && prev_ok && next_ok) {
                tmp[w++] = ' ';
                tmp[w++] = '*';
                tmp[w++] = ' ';
                continue;
            }
        }
        tmp[w++] = c;
    }
    tmp[w] = '\0';
    size_t copy_n = (w < cap - 1u) ? w : (cap - 1u);
    memcpy(out, tmp, copy_n);
    out[copy_n] = '\0';
}

/* ---- Recursive-Descent Engineering Math Parser ---- */

typedef struct {
    const char *s;
    int         err;
    int         div_by_zero;
    int         domain_err;
    int         has_op_or_func;
    int         has_hex_or_bin;
    int         depth;
} qi_parser_t;

static void skip_ws(qi_parser_t *p) {
    while (*p->s && isspace((unsigned char)*p->s)) p->s++;
}

static qi_val_t parse_expr(qi_parser_t *p);
static qi_val_t parse_unary(qi_parser_t *p);

static int match_kw(qi_parser_t *p, const char *kw) {
    skip_ws(p);
    size_t n = strlen(kw);
    if (strncmp(p->s, kw, n) == 0 && !is_word_char(p->s[n])) {
        p->s += n;
        return 1;
    }
    return 0;
}

static qi_val_t parse_primary(qi_parser_t *p) {
    skip_ws(p);
    if (p->err || ++p->depth > 48) { p->err = 1; return make_dbl(0.0); }

    qi_val_t res = make_dbl(0.0);

    if (*p->s == '(') {
        p->s++;
        res = parse_expr(p);
        skip_ws(p);
        if (*p->s == ')') p->s++;
        else p->err = 1;
        p->depth--;
        return res;
    }

    /* Hex literal 0x... */
    if (p->s[0] == '0' && p->s[1] == 'x' && isxdigit((unsigned char)p->s[2])) {
        char *end = NULL;
        unsigned long long v = strtoull(p->s, &end, 16);
        if (end && end > p->s + 2) {
            p->s = end;
            p->has_hex_or_bin = 1;
            p->depth--;
            return make_int((__int128)v);
        }
    }

    /* Binary literal 0b... */
    if (p->s[0] == '0' && p->s[1] == 'b' && (p->s[2] == '0' || p->s[2] == '1')) {
        p->s += 2;
        unsigned __int128 v = 0;
        int bits = 0;
        while ((*p->s == '0' || *p->s == '1') && bits < 120) {
            v = (v << 1) | (unsigned)(*p->s - '0');
            p->s++;
            bits++;
        }
        p->has_hex_or_bin = 1;
        p->depth--;
        return make_int((__int128)v);
    }

    /* Numeric literal (integer or float) */
    if (isdigit((unsigned char)*p->s) || (*p->s == '.' && isdigit((unsigned char)p->s[1]))) {
        const char *start = p->s;
        int is_float = 0;
        while (isdigit((unsigned char)*p->s)) p->s++;
        if (*p->s == '.') {
            is_float = 1;
            p->s++;
            while (isdigit((unsigned char)*p->s)) p->s++;
        }
        if (*p->s == 'e' && (isdigit((unsigned char)p->s[1]) ||
            ((p->s[1] == '+' || p->s[1] == '-') && isdigit((unsigned char)p->s[2])))) {
            is_float = 1;
            p->s++;
            if (*p->s == '+' || *p->s == '-') p->s++;
            while (isdigit((unsigned char)*p->s)) p->s++;
        }

        if (!is_float && (size_t)(p->s - start) <= 35u) {
            unsigned __int128 acc = 0;
            for (const char *q = start; q < p->s; ++q) {
                acc = acc * 10u + (unsigned)(*q - '0');
            }
            res = make_int((__int128)acc);
        } else {
            char numbuf[64];
            size_t nl = (size_t)(p->s - start);
            if (nl >= sizeof(numbuf)) nl = sizeof(numbuf) - 1u;
            memcpy(numbuf, start, nl);
            numbuf[nl] = '\0';
            res = make_dbl(strtod(numbuf, NULL));
        }

        /* Optional trailing "deg" -> convert degrees to radians */
        if (match_kw(p, "deg")) {
            p->has_op_or_func = 1;
            res = make_dbl(res.dval * (M_PI / 180.0));
        }
        p->depth--;
        return res;
    }

    /* Constants (bare "e" does NOT set has_op_or_func so Portuguese conjunction "e" never false-triggers!) */
    if (match_kw(p, "pi"))  { p->has_op_or_func = 1; p->depth--; return make_dbl(M_PI); }
    if (match_kw(p, "tau")) { p->has_op_or_func = 1; p->depth--; return make_dbl(2.0 * M_PI); }
    if (match_kw(p, "e"))   { p->depth--; return make_dbl(M_E); }

    /* Engineering <math.h> functions */
    enum {
        FN_NONE = 0, FN_SQRT, FN_CBRT, FN_SIN, FN_COS, FN_TAN,
        FN_ASIN, FN_ACOS, FN_ATAN, FN_LOG10, FN_LOG2, FN_LN, FN_EXP, FN_ABS
    } fn = FN_NONE;

    if (match_kw(p, "sqrt"))       fn = FN_SQRT;
    else if (match_kw(p, "cbrt"))  fn = FN_CBRT;
    else if (match_kw(p, "sin") || match_kw(p, "sen")) fn = FN_SIN;
    else if (match_kw(p, "cos"))   fn = FN_COS;
    else if (match_kw(p, "tan") || match_kw(p, "tg")) fn = FN_TAN;
    else if (match_kw(p, "asin"))  fn = FN_ASIN;
    else if (match_kw(p, "acos"))  fn = FN_ACOS;
    else if (match_kw(p, "atan"))  fn = FN_ATAN;
    else if (match_kw(p, "log10")) fn = FN_LOG10;
    else if (match_kw(p, "log2"))  fn = FN_LOG2;
    else if (match_kw(p, "log"))   fn = FN_LOG10;
    else if (match_kw(p, "ln"))    fn = FN_LN;
    else if (match_kw(p, "exp"))   fn = FN_EXP;
    else if (match_kw(p, "abs") || match_kw(p, "fabs")) fn = FN_ABS;

    if (fn != FN_NONE) {
        p->has_op_or_func = 1;
        qi_val_t arg = parse_unary(p);
        if (p->err) { p->depth--; return make_dbl(0.0); }
        double v = arg.dval;
        double out_d = 0.0;
        switch (fn) {
            case FN_SQRT:  if (v < 0.0) { p->domain_err = 1; p->err = 1; } else out_d = sqrt(v); break;
            case FN_CBRT:  out_d = cbrt(v); break;
            case FN_SIN:   out_d = sin(v); break;
            case FN_COS:   out_d = cos(v); break;
            case FN_TAN:   out_d = tan(v); break;
            case FN_ASIN:  if (v < -1.0 || v > 1.0) { p->domain_err = 1; p->err = 1; } else out_d = asin(v); break;
            case FN_ACOS:  if (v < -1.0 || v > 1.0) { p->domain_err = 1; p->err = 1; } else out_d = acos(v); break;
            case FN_ATAN:  out_d = atan(v); break;
            case FN_LOG10: if (v <= 0.0) { p->domain_err = 1; p->err = 1; } else out_d = log10(v); break;
            case FN_LOG2:  if (v <= 0.0) { p->domain_err = 1; p->err = 1; } else out_d = log2(v); break;
            case FN_LN:    if (v <= 0.0) { p->domain_err = 1; p->err = 1; } else out_d = log(v); break;
            case FN_EXP:   out_d = exp(v); break;
            case FN_ABS:   out_d = fabs(v); break;
            default: p->err = 1; break;
        }
        p->depth--;
        return make_dbl(out_d);
    }

    p->err = 1;
    p->depth--;
    return make_dbl(0.0);
}

static qi_val_t parse_power(qi_parser_t *p) {
    qi_val_t base = parse_primary(p);
    skip_ws(p);
    if (!p->err && *p->s == '^') {
        p->s++;
        p->has_op_or_func = 1;
        qi_val_t exp = parse_unary(p);
        if (p->err) return make_dbl(0.0);
        if (((base.is_exact_int && base.ival == 0) || fabs(base.dval) < 1e-300) && exp.dval < 0.0) {
            p->div_by_zero = 1;
            p->err = 1;
            return make_dbl(0.0);
        }
        if (base.is_exact_int && exp.is_exact_int && exp.ival >= 0 && exp.ival <= 120) {
            __int128 exact = 0;
            if (int128_pow(base.ival, (long long)exp.ival, &exact)) {
                return make_int(exact);
            }
        }
        return make_dbl(pow(base.dval, exp.dval));
    }
    return base;
}

static qi_val_t parse_unary(qi_parser_t *p) {
    skip_ws(p);
    if (*p->s == '+') { p->s++; return parse_unary(p); }
    if (*p->s == '-') {
        p->s++;
        qi_val_t v = parse_unary(p);
        if (v.is_exact_int) return make_int(-v.ival);
        return make_dbl(-v.dval);
    }
    return parse_power(p);
}

static qi_val_t parse_term(qi_parser_t *p) {
    qi_val_t left = parse_unary(p);
    while (!p->err) {
        skip_ws(p);
        /* Percentage-of operator: "10 %of 250" -> 25 */
        if (strncmp(p->s, "%of", 3) == 0 && !is_word_char(p->s[3])) {
            p->s += 3;
            p->has_op_or_func = 1;
            qi_val_t right = parse_unary(p);
            left = make_dbl((left.dval / 100.0) * right.dval);
            continue;
        }
        char op = *p->s;
        if (op == '*' || op == '/' || op == '%') {
            p->s++;
            p->has_op_or_func = 1;
            qi_val_t right = parse_unary(p);
            if (p->err) break;
            if (op == '*') {
                if (left.is_exact_int && right.is_exact_int &&
                    left.ival > -((__int128)1 << 60) && left.ival < ((__int128)1 << 60) &&
                    right.ival > -((__int128)1 << 60) && right.ival < ((__int128)1 << 60)) {
                    left = make_int(left.ival * right.ival);
                } else {
                    left = make_dbl(left.dval * right.dval);
                }
            } else if (op == '/') {
                if ((right.is_exact_int && right.ival == 0) || fabs(right.dval) < 1e-300) {
                    p->div_by_zero = 1;
                    p->err = 1;
                    break;
                }
                if (left.is_exact_int && right.is_exact_int && right.ival != 0 &&
                    (left.ival % right.ival) == 0) {
                    left = make_int(left.ival / right.ival);
                } else {
                    left = make_dbl(left.dval / right.dval);
                }
            } else { /* % */
                if ((right.is_exact_int && right.ival == 0) || fabs(right.dval) < 1e-300) {
                    p->div_by_zero = 1;
                    p->err = 1;
                    break;
                }
                if (left.is_exact_int && right.is_exact_int && right.ival != 0) {
                    left = make_int(left.ival % right.ival);
                } else {
                    left = make_dbl(fmod(left.dval, right.dval));
                }
            }
        } else {
            break;
        }
    }
    return left;
}

static qi_val_t parse_expr(qi_parser_t *p) {
    qi_val_t left = parse_term(p);
    while (!p->err) {
        skip_ws(p);
        char op = *p->s;
        if (op == '+' || op == '-') {
            p->s++;
            p->has_op_or_func = 1;
            qi_val_t right = parse_term(p);
            if (p->err) break;
            if (op == '+') {
                if (left.is_exact_int && right.is_exact_int) left = make_int(left.ival + right.ival);
                else left = make_dbl(left.dval + right.dval);
            } else {
                if (left.is_exact_int && right.is_exact_int) left = make_int(left.ival - right.ival);
                else left = make_dbl(left.dval - right.dval);
            }
        } else {
            break;
        }
    }
    return left;
}

static int tail_is_math_only(const char *s) {
    while (*s) {
        unsigned char c = (unsigned char)*s++;
        if (isspace(c) || isdigit(c) ||
            c == '+' || c == '-' || c == '*' || c == '/' ||
            c == '%' || c == '^' || c == '(' || c == ')' || c == '.') {
            continue;
        }
        return 0;
    }
    return 1;
}

int qi_math_try_eval(const char *prompt, char *out_answer, size_t out_cap) {
    if (!prompt || !out_answer || out_cap < 32u) return 0;

    char norm[1024];
    normalize_pt_math(prompt, norm, sizeof(norm));
    if (norm[0] == '\0') return 0;

    qi_parser_t p;
    memset(&p, 0, sizeof(p));
    p.s = norm;

    qi_val_t val = parse_expr(&p);
    skip_ws(&p);

    /* Explicit ALU protection: division/modulo by zero or real-domain violation */
    if (p.div_by_zero && tail_is_math_only(p.s)) {
        snprintf(out_answer, out_cap,
                 "Erro matemático: divisão por zero não é permitida (proteção ALU C11).");
        return 1;
    }
    if (p.domain_err && tail_is_math_only(p.s)) {
        snprintf(out_answer, out_cap,
                 "Erro matemático: valor fora do domínio real (proteção ALU C11).");
        return 1;
    }

    /* Must consume ENTIRE string cleanly AND actually contain an operation, function, constant or hex/bin */
    if (p.err || *p.s != '\0' || (!p.has_op_or_func && !p.has_hex_or_bin)) {
        return 0;
    }

    if (val.is_exact_int) {
        char num_str[96];
        format_int128_grouped(val.ival, num_str, sizeof(num_str));
        if (p.has_hex_or_bin && val.ival >= 0 && val.ival <= (__int128)UINT64_MAX) {
            snprintf(out_answer, out_cap, "%s (hex: 0x%llX)",
                     num_str, (unsigned long long)val.ival);
        } else {
            snprintf(out_answer, out_cap, "%s", num_str);
        }
        return 1;
    }

    if (!isfinite(val.dval)) {
        snprintf(out_answer, out_cap,
                 "Erro matemático: resultado fora do limite numérico (overflow/indefinido).");
        return 1;
    }

    /* Check if double is effectively an exact integer (e.g. sqrt(144) = 12, sin(30 deg) = 0.5) */
    double rounded = round(val.dval);
    if (fabs(val.dval - rounded) < 1e-11 && fabs(val.dval) < 1e15) {
        char num_str[96];
        format_int128_grouped((__int128)(long long)rounded, num_str, sizeof(num_str));
        snprintf(out_answer, out_cap, "%s", num_str);
    } else {
        char fbuf[64];
        snprintf(fbuf, sizeof(fbuf), "%.10g", val.dval);
        snprintf(out_answer, out_cap, "%s", fbuf);
    }
    return 1;
}

int qi_math_eval_double(const char *expr, double *out_val) {
    if (!expr || !out_val) return 0;

    char norm[1024];
    normalize_pt_math(expr, norm, sizeof(norm));
    if (norm[0] == '\0') return 0;

    qi_parser_t p;
    memset(&p, 0, sizeof(p));
    p.s = norm;

    qi_val_t val = parse_expr(&p);
    skip_ws(&p);

    if (p.err || p.div_by_zero || p.domain_err || *p.s != '\0' ||
        (!p.has_op_or_func && !p.has_hex_or_bin)) {
        return 0;
    }

    double dv = val.is_exact_int ? (double)val.ival : val.dval;
    if (!isfinite(dv)) return 0;
    *out_val = dv;
    return 1;
}
