/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_formula.c — Deterministic Formula Quarantine & [[CALC: ...]] ALU Dispatcher
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_formula.h"
#include "qi_math_eval.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fold_ascii_lower(const char *in, char *out, size_t cap) {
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
                default:
                    out[w++] = ' '; break;
            }
            continue;
        }
        if (c >= 'A' && c <= 'Z') out[w++] = (char)(c + 32);
        else out[w++] = (char)c;
        i += 1;
    }
    out[w] = '\0';
}

static int is_id_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static int has_word(const char *s, const char *w) {
    size_t wl = strlen(w);
    if (wl == 0) return 0;
    const char *p = s;
    while ((p = strstr(p, w)) != NULL) {
        int left_ok  = (p == s || !is_id_char(p[-1]));
        int right_ok = !is_id_char(p[wl]);
        if (left_ok && right_ok) return 1;
        p += 1;
    }
    return 0;
}

static void add_var(qi_var_t *vars, size_t *count, size_t max_vars,
                    const char *name, double val, const char *raw) {
    if (!name || !name[0]) return;
    for (size_t i = 0; i < *count; ++i) {
        if (strcmp(vars[i].name, name) == 0) {
            vars[i].value = val;
            snprintf(vars[i].raw_num, sizeof(vars[i].raw_num), "%s", raw);
            return;
        }
    }
    if (*count >= max_vars) return;
    snprintf(vars[*count].name, sizeof(vars[*count].name), "%s", name);
    vars[*count].value = val;
    snprintf(vars[*count].raw_num, sizeof(vars[*count].raw_num), "%s", raw);
    (*count)++;
}

static const qi_var_t *find_var(const qi_var_t *vars, size_t n_vars, const char *name) {
    for (size_t i = 0; i < n_vars; ++i) {
        if (strcmp(vars[i].name, name) == 0) return &vars[i];
    }
    return NULL;
}

static int parse_number_at(const char *s, double *out_val, char *out_raw, size_t raw_cap, const char **out_end) {
    const char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;

    /* Spoken PT-BR zero..dez right after '=' or 'igual a' */
    static const struct { const char *w; double v; const char *r; } spoken[] = {
        {"zero", 0.0, "0"}, {"um", 1.0, "1"}, {"uma", 1.0, "1"},
        {"dois", 2.0, "2"}, {"duas", 2.0, "2"}, {"tres", 3.0, "3"},
        {"quatro", 4.0, "4"}, {"cinco", 5.0, "5"}, {"seis", 6.0, "6"},
        {"sete", 7.0, "7"}, {"oito", 8.0, "8"}, {"nove", 9.0, "9"},
        {"dez", 10.0, "10"}
    };
    for (size_t k = 0; k < sizeof(spoken) / sizeof(spoken[0]); ++k) {
        size_t wl = strlen(spoken[k].w);
        if (strncmp(p, spoken[k].w, wl) == 0 && !is_id_char(p[wl])) {
            *out_val = spoken[k].v;
            snprintf(out_raw, raw_cap, "%s", spoken[k].r);
            if (out_end) *out_end = p + wl;
            return 1;
        }
    }

    const char *start = p;
    if (*p == '-' || *p == '+') {
        if (!isdigit((unsigned char)p[1]) && p[1] != '.') return 0;
        p++;
    }
    if (!isdigit((unsigned char)*p)) return 0;

    char buf[48];
    size_t w = 0;
    if (*start == '-' && w + 1u < sizeof(buf)) buf[w++] = '-';
    while (*p && (isdigit((unsigned char)*p) || *p == '.' || *p == ',') && w + 1u < sizeof(buf)) {
        if (*p == ',') {
            if (isdigit((unsigned char)p[1])) buf[w++] = '.';
            else break;
        } else if (*p == '.') {
            if (isdigit((unsigned char)p[1])) buf[w++] = '.';
            else break;
        } else {
            buf[w++] = *p;
        }
        p++;
    }
    buf[w] = '\0';
    if (w == 0) return 0;

    *out_val = strtod(buf, NULL);
    snprintf(out_raw, raw_cap, "%s", buf);
    if (out_end) *out_end = p;
    return 1;
}

/* Skip connector phrases like "de", "igual a", "vale", "=", ":" */
static const char *skip_bind_connectors(const char *p) {
    for (int pass = 0; pass < 4; ++pass) {
        while (*p && (isspace((unsigned char)*p) || *p == '=' || *p == ':' || *p == ',')) p++;
        static const char *const conns[] = {
            "igual a ", "vale ", "valendo ", "medindo ", "mede ", "de ", "e "
        };
        int moved = 0;
        for (size_t i = 0; i < sizeof(conns) / sizeof(conns[0]); ++i) {
            size_t cl = strlen(conns[i]);
            if (strncmp(p, conns[i], cl) == 0) {
                p += cl;
                moved = 1;
                break;
            }
        }
        if (!moved) break;
    }
    while (*p && isspace((unsigned char)*p)) p++;
    return p;
}

size_t qi_formula_extract_vars(const char *prompt, qi_var_t *vars, size_t max_vars) {
    if (!prompt || !vars || max_vars == 0) return 0;
    char norm[1024];
    fold_ascii_lower(prompt, norm, sizeof(norm));

    size_t count = 0;

    /* 1. Extract explicit variable assignments: "x igual a 3", "x = 3", "altura de x igual a 3", "raio 5" */
    static const struct { const char *kw; const char *canonical; } kw_map[] = {
        {"altura", "altura"}, {"height", "altura"},
        {"largura", "largura"}, {"width", "largura"},
        {"base", "base"}, {"comprimento", "comprimento"},
        {"hipotenusa", "h"}, {"cateto1", "c1"}, {"cateto2", "c2"},
        {"raio", "r"}, {"radius", "r"}, {"diametro", "d"},
        {"tensao", "v"}, {"voltagem", "v"}, {"volts", "v"},
        {"resistor", "r"}, {"resistencia", "r"}, {"ohms", "r"},
        {"corrente", "i"}, {"amperes", "i"},
        {"potencia", "p"}, {"watts", "p"},
        {"distancia", "dist"}, {"espaco", "dist"},
        {"tempo", "t"}, {"periodo", "t"}, {"frequencia", "f"},
        {"massa", "m"}, {"velocidade", "vel"}
    };

    for (size_t k = 0; k < sizeof(kw_map) / sizeof(kw_map[0]); ++k) {
        size_t kl = strlen(kw_map[k].kw);
        const char *p = norm;
        while ((p = strstr(p, kw_map[k].kw)) != NULL) {
            int left_ok  = (p == norm || !is_id_char(p[-1]));
            int right_ok = !is_id_char(p[kl]);
            if (left_ok && right_ok) {
                const char *after = skip_bind_connectors(p + kl);
                /* Allow optional single-letter alias right after keyword, e.g. "altura de x igual a 3" */
                char alias[2] = {0, 0};
                if (isalpha((unsigned char)after[0]) && !is_id_char(after[1])) {
                    alias[0] = after[0];
                    after = skip_bind_connectors(after + 1);
                }
                double val = 0.0;
                char raw[48];
                if (parse_number_at(after, &val, raw, sizeof(raw), NULL)) {
                    add_var(vars, &count, max_vars, kw_map[k].canonical, val, raw);
                    if (alias[0]) {
                        add_var(vars, &count, max_vars, alias, val, raw);
                    }
                    break;
                }
            }
            p += 1;
        }
    }

    /* 2. Extract standalone single-letter bindings: "a = 15", "b igual a 5", "x vale 3", "y 4" */
    for (size_t i = 0; norm[i]; ++i) {
        if (!isalpha((unsigned char)norm[i])) continue;
        int left_ok  = (i == 0 || !is_id_char(norm[i - 1]));
        int right_ok = !is_id_char(norm[i + 1]);
        if (!left_ok || !right_ok) continue;

        char letter = norm[i];
        /* Skip PT-BR single-letter words unless explicitly followed by '=', 'igual a', 'vale' */
        const char *after = norm + i + 1;
        while (*after == ' ') after++;
        int explicit_assign = (*after == '=' || *after == ':' ||
                               strncmp(after, "igual a ", 8) == 0 ||
                               strncmp(after, "vale ", 5) == 0 ||
                               strncmp(after, "valendo ", 8) == 0);
        if (!explicit_assign) continue;

        after = skip_bind_connectors(after);
        double val = 0.0;
        char raw[48];
        if (parse_number_at(after, &val, raw, sizeof(raw), NULL)) {
            char name[2] = {letter, '\0'};
            add_var(vars, &count, max_vars, name, val, raw);
        }
    }

    /* 3. Extract value BEFORE unit: "220 ohms", "5 volts", "2 amperes" */
    {
        const char *p = norm;
        int n_idx = 0;
        while (*p) {
            if (isdigit((unsigned char)*p) && (p == norm || !is_id_char(p[-1]))) {
                double val = 0.0;
                char raw[48];
                const char *endp = NULL;
                if (parse_number_at(p, &val, raw, sizeof(raw), &endp)) {
                    n_idx++;
                    char nname[16];
                    snprintf(nname, sizeof(nname), "n%d", n_idx);
                    add_var(vars, &count, max_vars, nname, val, raw);

                    /* Check unit word right after number */
                    const char *u = endp;
                    while (*u == ' ') u++;
                    if (strncmp(u, "ohm", 3) == 0) add_var(vars, &count, max_vars, "r", val, raw);
                    else if (strncmp(u, "volt", 4) == 0) add_var(vars, &count, max_vars, "v", val, raw);
                    else if (strncmp(u, "amp", 3) == 0) add_var(vars, &count, max_vars, "i", val, raw);
                    else if (strncmp(u, "watt", 4) == 0) add_var(vars, &count, max_vars, "p", val, raw);
                    else if (strncmp(u, "seg", 3) == 0 || (u[0] == 's' && !is_id_char(u[1])))
                        add_var(vars, &count, max_vars, "t", val, raw);
                    else if (strncmp(u, "hz", 2) == 0 || strncmp(u, "hertz", 5) == 0)
                        add_var(vars, &count, max_vars, "f", val, raw);

                    p = endp;
                    continue;
                }
            }
            p++;
        }
    }

    return count;
}

/* Substitute variables from `vars` into a math expression (whole-word only, preserving sin/cos/pi/sqrt/etc.) */
static void substitute_vars_in_expr(const char *expr,
                                    const qi_var_t *vars,
                                    size_t n_vars,
                                    char *out,
                                    size_t out_cap) {
    size_t w = 0;
    size_t len = strlen(expr);
    for (size_t i = 0; i < len && w + 1u < out_cap; ) {
        if (isalpha((unsigned char)expr[i])) {
            size_t j = i;
            while (j < len && is_id_char(expr[j])) j++;
            size_t tok_len = j - i;
            char tok[32];
            if (tok_len < sizeof(tok)) {
                for (size_t k = 0; k < tok_len; ++k) {
                    tok[k] = (char)tolower((unsigned char)expr[i + k]);
                }
                tok[tok_len] = '\0';
                const qi_var_t *v = find_var(vars, n_vars, tok);
                if (v) {
                    /* Wrap negative numbers in parens so x^2 with x=-3 becomes (-3)^2 */
                    int need_paren = (v->raw_num[0] == '-');
                    if (need_paren && w + 1u < out_cap) out[w++] = '(';
                    size_t rl = strlen(v->raw_num);
                    for (size_t k = 0; k < rl && w + 1u < out_cap; ++k) {
                        out[w++] = v->raw_num[k];
                    }
                    if (need_paren && w + 1u < out_cap) out[w++] = ')';
                    i = j;
                    continue;
                }
            }
            while (i < j && w + 1u < out_cap) out[w++] = expr[i++];
        } else {
            out[w++] = expr[i++];
        }
    }
    out[w] = '\0';
}

int qi_calc_resolve_tags(const char *text_with_tags,
                         const qi_var_t *vars,
                         size_t n_vars,
                         char *out,
                         size_t out_cap) {
    if (!text_with_tags || !out || out_cap == 0) return 0;

    const char *p = text_with_tags;
    size_t w = 0;
    int resolved = 0;

    while (*p && w + 1u < out_cap) {
        const char *tag = strstr(p, "[[CALC:");
        if (!tag) {
            size_t rem = strlen(p);
            size_t copy_n = (rem < out_cap - 1u - w) ? rem : (out_cap - 1u - w);
            memcpy(out + w, p, copy_n);
            w += copy_n;
            break;
        }

        /* Copy text before tag */
        size_t pre = (size_t)(tag - p);
        if (pre > out_cap - 1u - w) pre = out_cap - 1u - w;
        memcpy(out + w, p, pre);
        w += pre;

        const char *expr_start = tag + 7; /* strlen("[[CALC:") */
        const char *tag_end = strstr(expr_start, "]]");
        if (!tag_end) {
            /* Unclosed tag: copy rest literally */
            size_t rem = strlen(tag);
            size_t copy_n = (rem < out_cap - 1u - w) ? rem : (out_cap - 1u - w);
            memcpy(out + w, tag, copy_n);
            w += copy_n;
            break;
        }

        char raw_expr[256];
        size_t elen = (size_t)(tag_end - expr_start);
        if (elen >= sizeof(raw_expr)) elen = sizeof(raw_expr) - 1u;
        memcpy(raw_expr, expr_start, elen);
        raw_expr[elen] = '\0';

        char bound_expr[384];
        substitute_vars_in_expr(raw_expr, vars, n_vars, bound_expr, sizeof(bound_expr));

        char eval_ans[256];
        if (qi_math_try_eval(bound_expr, eval_ans, sizeof(eval_ans))) {
            size_t alen = strlen(eval_ans);
            if (alen > out_cap - 1u - w) alen = out_cap - 1u - w;
            memcpy(out + w, eval_ans, alen);
            w += alen;
            resolved++;
        } else {
            /* Quarantine fallback: keep original tag if unresolved variables remain */
            size_t full_tag = (size_t)((tag_end + 2) - tag);
            if (full_tag > out_cap - 1u - w) full_tag = out_cap - 1u - w;
            memcpy(out + w, tag, full_tag);
            w += full_tag;
        }

        p = tag_end + 2;
    }

    out[w] = '\0';
    return resolved;
}

static int resolve_with_unit(const char *tmpl,
                             const char *unit,
                             const qi_var_t *vars,
                             size_t n_vars,
                             char *out,
                             size_t out_cap) {
    if (qi_calc_resolve_tags(tmpl, vars, n_vars, out, out_cap) <= 0) return 0;
    if (unit && unit[0] && strstr(out, "Erro matemático:") == NULL) {
        size_t len = strlen(out);
        if (len + strlen(unit) + 1u < out_cap) {
            snprintf(out + len, out_cap - len, "%s", unit);
        }
    }
    return 1;
}

int qi_formula_try_solve(const char *prompt, char *out_answer, size_t out_cap) {
    if (!prompt || !out_answer || out_cap < 64u) return 0;

    char norm[1024];
    fold_ascii_lower(prompt, norm, sizeof(norm));

    qi_var_t vars[QI_FORMULA_MAX_VARS];
    size_t n_vars = qi_formula_extract_vars(prompt, vars, QI_FORMULA_MAX_VARS);
    if (n_vars == 0) return 0;

    /* 1. Right triangle / Pythagoras / Hypotenuse (h = sqrt(x^2 + y^2)) */
    if ((has_word(norm, "triangulo") && has_word(norm, "retangulo")) ||
        has_word(norm, "hipotenusa") || has_word(norm, "pitagoras") ||
        has_word(norm, "catetos")) {
        const qi_var_t *a = find_var(vars, n_vars, "altura");
        if (!a) a = find_var(vars, n_vars, "x");
        if (!a) a = find_var(vars, n_vars, "c1");
        if (!a) a = find_var(vars, n_vars, "n1");

        const qi_var_t *b = find_var(vars, n_vars, "largura");
        if (!b) b = find_var(vars, n_vars, "base");
        if (!b) b = find_var(vars, n_vars, "y");
        if (!b) b = find_var(vars, n_vars, "c2");
        if (!b) b = find_var(vars, n_vars, "n2");

        if (a && b && a != b) {
            char tmpl[320];
            snprintf(tmpl, sizeof(tmpl),
                     "Triângulo retângulo (Pitágoras via ALU C11): h = √(%s² + %s²) = [[CALC: sqrt((%s)^2 + (%s)^2)]]",
                     a->raw_num, b->raw_num, a->raw_num, b->raw_num);
            if (resolve_with_unit(tmpl, "", vars, n_vars, out_answer, out_cap)) {
                return 1;
            }
        }
    }

    /* 2. Circle area or circumference */
    if (has_word(norm, "circulo") || has_word(norm, "circunferencia")) {
        const qi_var_t *r = find_var(vars, n_vars, "r");
        if (!r) r = find_var(vars, n_vars, "n1");
        if (r) {
            char tmpl[320];
            if (has_word(norm, "perimetro") || has_word(norm, "circunferencia")) {
                snprintf(tmpl, sizeof(tmpl),
                         "Circunferência (ALU C11): C = 2 · π · %s = [[CALC: 2 * pi * (%s)]]",
                         r->raw_num, r->raw_num);
            } else {
                snprintf(tmpl, sizeof(tmpl),
                         "Área do círculo (ALU C11): A = π · %s² = [[CALC: pi * (%s)^2]]",
                         r->raw_num, r->raw_num);
            }
            if (resolve_with_unit(tmpl, "", vars, n_vars, out_answer, out_cap)) {
                return 1;
            }
        }
    }

    /* 3. Ohm's Law (V = R * I) and Electrical Power (P = V * I) */
    if (has_word(norm, "ohm") || has_word(norm, "resistor") || has_word(norm, "resistencia") ||
        has_word(norm, "corrente") || has_word(norm, "tensao") || has_word(norm, "volts") ||
        has_word(norm, "potencia") || has_word(norm, "watts")) {
        const qi_var_t *v = find_var(vars, n_vars, "v");
        const qi_var_t *r = find_var(vars, n_vars, "r");
        const qi_var_t *i = find_var(vars, n_vars, "i");
        char tmpl[320];
        if (v && r && has_word(norm, "corrente")) {
            snprintf(tmpl, sizeof(tmpl),
                     "Lei de Ohm (ALU C11): I = V / R = %s / %s = [[CALC: (%s) / (%s)]]",
                     v->raw_num, r->raw_num, v->raw_num, r->raw_num);
            if (resolve_with_unit(tmpl, " A", vars, n_vars, out_answer, out_cap)) return 1;
        } else if (v && i && has_word(norm, "potencia")) {
            snprintf(tmpl, sizeof(tmpl),
                     "Potência elétrica (ALU C11): P = V · I = %s · %s = [[CALC: (%s) * (%s)]]",
                     v->raw_num, i->raw_num, v->raw_num, i->raw_num);
            if (resolve_with_unit(tmpl, " W", vars, n_vars, out_answer, out_cap)) return 1;
        } else if (r && i && (has_word(norm, "tensao") || has_word(norm, "voltagem"))) {
            snprintf(tmpl, sizeof(tmpl),
                     "Lei de Ohm (ALU C11): V = R · I = %s · %s = [[CALC: (%s) * (%s)]]",
                     r->raw_num, i->raw_num, r->raw_num, i->raw_num);
            if (resolve_with_unit(tmpl, " V", vars, n_vars, out_answer, out_cap)) return 1;
        }
    }

    /* 4. Frequency / Period (f = 1 / T) */
    if (has_word(norm, "frequencia") && (has_word(norm, "periodo") || find_var(vars, n_vars, "t"))) {
        const qi_var_t *t = find_var(vars, n_vars, "t");
        if (!t) t = find_var(vars, n_vars, "n1");
        if (t) {
            char tmpl[320];
            snprintf(tmpl, sizeof(tmpl),
                     "Frequência (ALU C11): f = 1 / %s = [[CALC: 1 / (%s)]]",
                     t->raw_num, t->raw_num);
            if (resolve_with_unit(tmpl, " Hz", vars, n_vars, out_answer, out_cap)) return 1;
        }
    }

    /* 5. Average speed (v = d / t) */
    if (has_word(norm, "velocidade") && has_word(norm, "distancia") && has_word(norm, "tempo")) {
        const qi_var_t *d = find_var(vars, n_vars, "dist");
        const qi_var_t *t = find_var(vars, n_vars, "t");
        if (d && t) {
            char tmpl[320];
            snprintf(tmpl, sizeof(tmpl),
                     "Velocidade média (ALU C11): v = %s / %s = [[CALC: (%s) / (%s)]]",
                     d->raw_num, t->raw_num, d->raw_num, t->raw_num);
            if (resolve_with_unit(tmpl, "", vars, n_vars, out_answer, out_cap)) return 1;
        }
    }

    /* 6. N Resistors in parallel or series (supports SI suffixes k/M/m/u, 3k3, 4R7, ignores "5 resistores" count!) */
    if ((has_word(norm, "resistor") || has_word(norm, "resistores") || has_word(norm, "resistencia") || has_word(norm, "resistencias")) &&
        (has_word(norm, "paralelo") || has_word(norm, "serie"))) {
        int is_parallel = has_word(norm, "paralelo");
        double rvals[32];
        size_t nr = 0;

        const char *p = prompt;
        while (*p && nr < 32u) {
            if (isdigit((unsigned char)*p) && (p == prompt || !is_id_char(p[-1]))) {
                char numbuf[48];
                size_t nw = 0;
                const char *q = p;
                while (*q && (isdigit((unsigned char)*q) || *q == '.' || *q == ',') && nw + 1u < sizeof(numbuf)) {
                    if (*q == ',') {
                        if (isdigit((unsigned char)q[1])) numbuf[nw++] = '.';
                        else break;
                    } else if (*q == '.') {
                        if (isdigit((unsigned char)q[1])) numbuf[nw++] = '.';
                        else break;
                    } else {
                        numbuf[nw++] = *q;
                    }
                    q++;
                }
                numbuf[nw] = '\0';
                double base_v = strtod(numbuf, NULL);
                double mult = 1.0;
                int has_si = 0;

                /* Check SI suffix right after number (including electronic shorthand 3k3, 4R7, 1M2) */
                char suf = *q;
                if (suf == 'k' || suf == 'K') {
                    mult = 1e3; has_si = 1; q++;
                    if (isdigit((unsigned char)*q)) {
                        double frac = 0.0, scale = 0.1;
                        while (isdigit((unsigned char)*q)) { frac += (*q - '0') * scale; scale *= 0.1; q++; }
                        base_v += frac;
                    }
                } else if (suf == 'M') {
                    mult = 1e6; has_si = 1; q++;
                    if (isdigit((unsigned char)*q)) {
                        double frac = 0.0, scale = 0.1;
                        while (isdigit((unsigned char)*q)) { frac += (*q - '0') * scale; scale *= 0.1; q++; }
                        base_v += frac;
                    }
                } else if (suf == 'm' && !isalpha((unsigned char)q[1])) {
                    mult = 1e-3; has_si = 1; q++;
                } else if (suf == 'u' && !isalpha((unsigned char)q[1])) {
                    mult = 1e-6; has_si = 1; q++;
                } else if ((unsigned char)suf == 0xC2u && (unsigned char)q[1] == 0xB5u) {
                    mult = 1e-6; has_si = 1; q += 2; /* UTF-8 µ */
                } else if ((suf == 'r' || suf == 'R') && isdigit((unsigned char)q[1])) {
                    mult = 1.0; has_si = 1; q++;
                    double frac = 0.0, scale = 0.1;
                    while (isdigit((unsigned char)*q)) { frac += (*q - '0') * scale; scale *= 0.1; q++; }
                    base_v += frac;
                }

                /* Skip trailing "ohm"/"ohms"/"Ω" */
                const char *after = q;
                while (*after == ' ') after++;
                char wnext[24];
                size_t wl = 0;
                while (after[wl] && isalpha((unsigned char)after[wl]) && wl + 1u < sizeof(wnext)) {
                    wnext[wl] = (char)tolower((unsigned char)after[wl]);
                    wl++;
                }
                wnext[wl] = '\0';

                /* Ignore leading count word like "5 resistores em paralelo ..." */
                int is_count_word = (!has_si &&
                                     (strncmp(wnext, "resistor", 8) == 0 ||
                                      strncmp(wnext, "resistenc", 9) == 0));
                if (!is_count_word) {
                    rvals[nr++] = base_v * mult;
                }
                p = q;
                continue;
            }
            p++;
        }

        if (nr >= 2u) {
            if (is_parallel) {
                int has_zero = 0;
                double inv_sum = 0.0;
                for (size_t i = 0; i < nr; ++i) {
                    if (rvals[i] < 0.0) {
                        snprintf(out_answer, out_cap,
                                 "Erro matemático: resistência negativa não é válida (proteção ALU C11).");
                        return 1;
                    }
                    if (fabs(rvals[i]) < 1e-300) {
                        has_zero = 1;
                        break;
                    }
                    inv_sum += 1.0 / rvals[i];
                }
                if (has_zero) {
                    snprintf(out_answer, out_cap,
                             "Resistores em paralelo (%zu resistores · ALU C11): Req = 0 Ω (curto-circuito por resistor de 0 Ω).",
                             nr);
                    return 1;
                }
                double req = 1.0 / inv_sum;
                if (req >= 1e6) {
                    snprintf(out_answer, out_cap,
                             "Resistores em paralelo (%zu resistores · ALU C11): Req = %.4f MΩ (%.2f Ω)",
                             nr, req / 1e6, req);
                } else if (req >= 1e3) {
                    snprintf(out_answer, out_cap,
                             "Resistores em paralelo (%zu resistores · ALU C11): Req = %.4f kΩ (%.2f Ω)",
                             nr, req / 1e3, req);
                } else {
                    snprintf(out_answer, out_cap,
                             "Resistores em paralelo (%zu resistores · ALU C11): Req = %.2f Ω",
                             nr, req);
                }
                return 1;
            } else {
                double sum = 0.0;
                for (size_t i = 0; i < nr; ++i) sum += rvals[i];
                if (sum >= 1e6) {
                    snprintf(out_answer, out_cap,
                             "Resistores em série (%zu resistores · ALU C11): Req = %.4f MΩ (%.2f Ω)",
                             nr, sum / 1e6, sum);
                } else if (sum >= 1e3) {
                    snprintf(out_answer, out_cap,
                             "Resistores em série (%zu resistores · ALU C11): Req = %.4f kΩ (%.2f Ω)",
                             nr, sum / 1e3, sum);
                } else {
                    snprintf(out_answer, out_cap,
                             "Resistores em série (%zu resistores · ALU C11): Req = %.2f Ω",
                             nr, sum);
                }
                return 1;
            }
        }
    }

    return 0;
}
