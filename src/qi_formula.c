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
            /* Guard PT-BR indefinite articles "um"/"uma" followed by a noun (e.g. "de uma carga", "de um triangulo") */
            if (strcmp(spoken[k].w, "um") == 0 || strcmp(spoken[k].w, "uma") == 0) {
                const char *after_w = p + wl;
                while (*after_w == ' ') after_w++;
                if (isalpha((unsigned char)after_w[0]) && isalpha((unsigned char)after_w[1]) &&
                    strncmp(after_w, "metro", 5) != 0 && strncmp(after_w, "volt", 4) != 0 &&
                    strncmp(after_w, "ohm", 3) != 0 && strncmp(after_w, "amp", 3) != 0 &&
                    strncmp(after_w, "watt", 4) != 0 && strncmp(after_w, "seg", 3) != 0 &&
                    strncmp(after_w, "hz", 2) != 0 && strncmp(after_w, "cm", 2) != 0 &&
                    strncmp(after_w, "mm", 2) != 0 && strncmp(after_w, "km", 2) != 0) {
                    continue;
                }
            }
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
        {"base", "base"}, {"comprimento", "comprimento"}, {"lado", "lado"},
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

    /* 3. Extract value BEFORE unit: "220v", "1.82ohms", "10kohm", "5 volts", "2a", "100w" */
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

                    /* Check compact/spaced unit right after number */
                    const char *u = endp;
                    int adjacent = (*u != ' ');
                    while (*u == ' ') u++;

                    double scale = 1.0;
                    const char *u_base = u;
                    if (u[0] == 'k' && (strncmp(u + 1, "ohm", 3) == 0 || strncmp(u + 1, "volt", 4) == 0 ||
                                        strncmp(u + 1, "watt", 4) == 0 || strncmp(u + 1, "hz", 2) == 0 ||
                                        ((u[1] == 'v' || u[1] == 'w' || u[1] == 'a') && !isalpha((unsigned char)u[2])))) {
                        scale = 1e3;
                        u_base = u + 1;
                    } else if (u[0] == 'm' && (strncmp(u + 1, "ohm", 3) == 0 || strncmp(u + 1, "volt", 4) == 0 ||
                                               strncmp(u + 1, "watt", 4) == 0 || strncmp(u + 1, "amp", 3) == 0 ||
                                               ((u[1] == 'v' || u[1] == 'w' || u[1] == 'a' || u[1] == 's') && !isalpha((unsigned char)u[2])))) {
                        scale = 1e-3;
                        u_base = u + 1;
                    }

                    double sval = val * scale;
                    char sraw[48];
                    if (scale != 1.0) snprintf(sraw, sizeof(sraw), "%.10g", sval);
                    else snprintf(sraw, sizeof(sraw), "%s", raw);

                    int is_omega = ((unsigned char)u_base[0] == 0xCEu && (unsigned char)u_base[1] == 0xA9u) ||
                                   ((unsigned char)u_base[0] == 0xCFu && (unsigned char)u_base[1] == 0x89u);
                    if (strncmp(u_base, "ohm", 3) == 0 || is_omega) {
                        add_var(vars, &count, max_vars, "r", sval, sraw);
                    } else if (strncmp(u_base, "volt", 4) == 0 || (u_base[0] == 'v' && !isalpha((unsigned char)u_base[1]))) {
                        add_var(vars, &count, max_vars, "v", sval, sraw);
                    } else if (strncmp(u_base, "amp", 3) == 0 ||
                               ((adjacent || scale != 1.0) && u_base[0] == 'a' && !isalpha((unsigned char)u_base[1]))) {
                        add_var(vars, &count, max_vars, "i", sval, sraw);
                    } else if (strncmp(u_base, "watt", 4) == 0 || (u_base[0] == 'w' && !isalpha((unsigned char)u_base[1]))) {
                        add_var(vars, &count, max_vars, "p", sval, sraw);
                    } else if (strncmp(u_base, "seg", 3) == 0 || (u_base[0] == 's' && !is_id_char(u_base[1]))) {
                        add_var(vars, &count, max_vars, "t", sval, sraw);
                    } else if (strncmp(u_base, "hz", 2) == 0 || strncmp(u_base, "hertz", 5) == 0) {
                        add_var(vars, &count, max_vars, "f", sval, sraw);
                    }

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

static const char *detect_area_unit(const char *norm) {
    const char *p = norm;
    while (*p) {
        if (isdigit((unsigned char)*p) && (p == norm || !is_id_char(p[-1]))) {
            double tmp_v = 0.0;
            char tmp_r[48];
            const char *endp = NULL;
            if (parse_number_at(p, &tmp_v, tmp_r, sizeof(tmp_r), &endp)) {
                const char *u = endp;
                while (*u == ' ') u++;
                if (strncmp(u, "cm", 2) == 0 && !isalpha((unsigned char)u[2])) return " cm²";
                if (strncmp(u, "mm", 2) == 0 && !isalpha((unsigned char)u[2])) return " mm²";
                if (strncmp(u, "km", 2) == 0 && !isalpha((unsigned char)u[2])) return " km²";
                if ((u[0] == 'm' && !isalpha((unsigned char)u[1])) || strncmp(u, "metro", 5) == 0) return " m²";
                p = endp;
                continue;
            }
        }
        p++;
    }
    return "";
}

static void append_kw_if_large(char *out, size_t out_cap, const char *calc_expr) {
    if (!out || strstr(out, "Erro matemático:") != NULL) return;
    double watts = 0.0;
    if (qi_math_eval_double(calc_expr, &watts) && watts >= 1000.0) {
        size_t len = strlen(out);
        if (len + 32u < out_cap) {
            if (watts >= 1e6) {
                snprintf(out + len, out_cap - len, " (%.2f MW)", watts / 1e6);
            } else {
                snprintf(out + len, out_cap - len, " (%.2f kW)", watts / 1e3);
            }
        }
    }
}

int qi_formula_try_solve(const char *prompt, char *out_answer, size_t out_cap) {
    if (!prompt || !out_answer || out_cap < 64u) return 0;

    char norm[1024];
    fold_ascii_lower(prompt, norm, sizeof(norm));

    qi_var_t vars[QI_FORMULA_MAX_VARS];
    size_t n_vars = qi_formula_extract_vars(prompt, vars, QI_FORMULA_MAX_VARS);
    if (n_vars == 0) return 0;

    /* 1a. Triangle area (A = (base * altura) / 2) — checked before Pythagoras when "area" is asked */
    if (has_word(norm, "triangulo") && has_word(norm, "area")) {
        const qi_var_t *b = find_var(vars, n_vars, "base");
        if (!b) b = find_var(vars, n_vars, "largura");
        if (!b) b = find_var(vars, n_vars, "x");
        if (!b) b = find_var(vars, n_vars, "n1");

        const qi_var_t *h = find_var(vars, n_vars, "altura");
        if (!h) h = find_var(vars, n_vars, "y");
        if (!h) h = find_var(vars, n_vars, "n2");

        if (b && h && b != h) {
            char tmpl[320];
            snprintf(tmpl, sizeof(tmpl),
                     "Área do triângulo (ALU C11): A = (%s · %s) / 2 = [[CALC: ((%s) * (%s)) / 2]]",
                     b->raw_num, h->raw_num, b->raw_num, h->raw_num);
            if (resolve_with_unit(tmpl, detect_area_unit(norm), vars, n_vars, out_answer, out_cap)) {
                return 1;
            }
        }
    }

    /* 1b. Rectangle / Land / Generic 2D area ("area quadrada 10m, 42.5m", "area retangulo", "metros quadrados") */
    if (has_word(norm, "area") && !has_word(norm, "triangulo") &&
        !has_word(norm, "circulo") && !has_word(norm, "circunferencia")) {
        const qi_var_t *b = find_var(vars, n_vars, "base");
        if (!b) b = find_var(vars, n_vars, "largura");
        if (!b) b = find_var(vars, n_vars, "comprimento");
        if (!b) b = find_var(vars, n_vars, "x");
        if (!b) b = find_var(vars, n_vars, "n1");

        const qi_var_t *h = find_var(vars, n_vars, "altura");
        if (!h) h = find_var(vars, n_vars, "comprimento");
        if (!h || h == b) h = find_var(vars, n_vars, "y");
        if (!h || h == b) h = find_var(vars, n_vars, "n2");

        if (b && h && b != h) {
            char tmpl[320];
            snprintf(tmpl, sizeof(tmpl),
                     "Área (ALU C11): A = %s · %s = [[CALC: (%s) * (%s)]]",
                     b->raw_num, h->raw_num, b->raw_num, h->raw_num);
            if (resolve_with_unit(tmpl, detect_area_unit(norm), vars, n_vars, out_answer, out_cap)) {
                return 1;
            }
        }
    }

    /* 1c. Square area (1 dimension: A = lado^2) */
    if ((has_word(norm, "quadrado") || has_word(norm, "quadrada")) && has_word(norm, "area")) {
        const qi_var_t *l = find_var(vars, n_vars, "lado");
        if (!l) l = find_var(vars, n_vars, "base");
        if (!l) l = find_var(vars, n_vars, "altura");
        if (!l) l = find_var(vars, n_vars, "n1");
        if (l) {
            char tmpl[320];
            snprintf(tmpl, sizeof(tmpl),
                     "Área do quadrado (ALU C11): A = %s² = [[CALC: (%s)^2]]",
                     l->raw_num, l->raw_num);
            if (resolve_with_unit(tmpl, detect_area_unit(norm), vars, n_vars, out_answer, out_cap)) {
                return 1;
            }
        }
    }

    /* 1d. Right triangle / Pythagoras / Hypotenuse (h = sqrt(x^2 + y^2)) */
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
            const char *unit = "";
            if (has_word(norm, "perimetro") || has_word(norm, "circunferencia")) {
                snprintf(tmpl, sizeof(tmpl),
                         "Circunferência (ALU C11): C = 2 · π · %s = [[CALC: 2 * pi * (%s)]]",
                         r->raw_num, r->raw_num);
            } else {
                snprintf(tmpl, sizeof(tmpl),
                         "Área do círculo (ALU C11): A = π · %s² = [[CALC: pi * (%s)^2]]",
                         r->raw_num, r->raw_num);
                unit = detect_area_unit(norm);
            }
            if (resolve_with_unit(tmpl, unit, vars, n_vars, out_answer, out_cap)) {
                return 1;
            }
        }
    }

    /* 3. Complete Ohm's Law & Electrical Power Wheel (excluding parallel/series resistor networks) */
    if (!has_word(norm, "paralelo") && !has_word(norm, "serie") &&
        (has_word(norm, "ohm") || has_word(norm, "resistor") || has_word(norm, "resistencia") ||
         has_word(norm, "corrente") || has_word(norm, "tensao") || has_word(norm, "voltagem") ||
         has_word(norm, "volts") || has_word(norm, "potencia") || has_word(norm, "watts") ||
         has_word(norm, "carga"))) {
        const qi_var_t *v = find_var(vars, n_vars, "v");
        const qi_var_t *r = find_var(vars, n_vars, "r");
        const qi_var_t *i = find_var(vars, n_vars, "i");
        const qi_var_t *p = find_var(vars, n_vars, "p");

        int want_p = !p && (has_word(norm, "potencia") || has_word(norm, "watts"));
        int want_i = !i && (has_word(norm, "corrente") || has_word(norm, "amperes") || has_word(norm, "amperagem"));
        int want_v = !v && (has_word(norm, "tensao") || has_word(norm, "voltagem") || has_word(norm, "volts"));
        int want_r = !r && (has_word(norm, "resistencia") || has_word(norm, "resistor") || has_word(norm, "ohms"));

        char tmpl[320];
        char expr[160];

        if (want_p) {
            if (v && r) {
                snprintf(expr, sizeof(expr), "((%s)^2) / (%s)", v->raw_num, r->raw_num);
                snprintf(tmpl, sizeof(tmpl),
                         "Potência elétrica (ALU C11): P = V² / R = %s² / %s = [[CALC: %s]]",
                         v->raw_num, r->raw_num, expr);
                if (resolve_with_unit(tmpl, " W", vars, n_vars, out_answer, out_cap)) {
                    append_kw_if_large(out_answer, out_cap, expr);
                    return 1;
                }
            } else if (i && r) {
                snprintf(expr, sizeof(expr), "((%s)^2) * (%s)", i->raw_num, r->raw_num);
                snprintf(tmpl, sizeof(tmpl),
                         "Potência elétrica (ALU C11): P = I² · R = %s² · %s = [[CALC: %s]]",
                         i->raw_num, r->raw_num, expr);
                if (resolve_with_unit(tmpl, " W", vars, n_vars, out_answer, out_cap)) {
                    append_kw_if_large(out_answer, out_cap, expr);
                    return 1;
                }
            } else if (v && i) {
                snprintf(expr, sizeof(expr), "(%s) * (%s)", v->raw_num, i->raw_num);
                snprintf(tmpl, sizeof(tmpl),
                         "Potência elétrica (ALU C11): P = V · I = %s · %s = [[CALC: %s]]",
                         v->raw_num, i->raw_num, expr);
                if (resolve_with_unit(tmpl, " W", vars, n_vars, out_answer, out_cap)) {
                    append_kw_if_large(out_answer, out_cap, expr);
                    return 1;
                }
            }
        }
        if (want_i) {
            if (v && r) {
                snprintf(tmpl, sizeof(tmpl),
                         "Lei de Ohm (ALU C11): I = V / R = %s / %s = [[CALC: (%s) / (%s)]]",
                         v->raw_num, r->raw_num, v->raw_num, r->raw_num);
                if (resolve_with_unit(tmpl, " A", vars, n_vars, out_answer, out_cap)) return 1;
            } else if (p && v) {
                snprintf(tmpl, sizeof(tmpl),
                         "Corrente elétrica (ALU C11): I = P / V = %s / %s = [[CALC: (%s) / (%s)]]",
                         p->raw_num, v->raw_num, p->raw_num, v->raw_num);
                if (resolve_with_unit(tmpl, " A", vars, n_vars, out_answer, out_cap)) return 1;
            } else if (p && r) {
                snprintf(tmpl, sizeof(tmpl),
                         "Corrente elétrica (ALU C11): I = √(P / R) = √(%s / %s) = [[CALC: sqrt((%s) / (%s))]]",
                         p->raw_num, r->raw_num, p->raw_num, r->raw_num);
                if (resolve_with_unit(tmpl, " A", vars, n_vars, out_answer, out_cap)) return 1;
            }
        }
        if (want_v) {
            if (r && i) {
                snprintf(tmpl, sizeof(tmpl),
                         "Lei de Ohm (ALU C11): V = R · I = %s · %s = [[CALC: (%s) * (%s)]]",
                         r->raw_num, i->raw_num, r->raw_num, i->raw_num);
                if (resolve_with_unit(tmpl, " V", vars, n_vars, out_answer, out_cap)) return 1;
            } else if (p && i) {
                snprintf(tmpl, sizeof(tmpl),
                         "Tensão elétrica (ALU C11): V = P / I = %s / %s = [[CALC: (%s) / (%s)]]",
                         p->raw_num, i->raw_num, p->raw_num, i->raw_num);
                if (resolve_with_unit(tmpl, " V", vars, n_vars, out_answer, out_cap)) return 1;
            } else if (p && r) {
                snprintf(tmpl, sizeof(tmpl),
                         "Tensão elétrica (ALU C11): V = √(P · R) = √(%s · %s) = [[CALC: sqrt((%s) * (%s))]]",
                         p->raw_num, r->raw_num, p->raw_num, r->raw_num);
                if (resolve_with_unit(tmpl, " V", vars, n_vars, out_answer, out_cap)) return 1;
            }
        }
        if (want_r) {
            if (v && i) {
                snprintf(tmpl, sizeof(tmpl),
                         "Lei de Ohm (ALU C11): R = V / I = %s / %s = [[CALC: (%s) / (%s)]]",
                         v->raw_num, i->raw_num, v->raw_num, i->raw_num);
                if (resolve_with_unit(tmpl, " Ω", vars, n_vars, out_answer, out_cap)) return 1;
            } else if (v && p) {
                snprintf(tmpl, sizeof(tmpl),
                         "Resistência elétrica (ALU C11): R = V² / P = %s² / %s = [[CALC: ((%s)^2) / (%s)]]",
                         v->raw_num, p->raw_num, v->raw_num, p->raw_num);
                if (resolve_with_unit(tmpl, " Ω", vars, n_vars, out_answer, out_cap)) return 1;
            } else if (p && i) {
                snprintf(tmpl, sizeof(tmpl),
                         "Resistência elétrica (ALU C11): R = P / I² = %s / %s² = [[CALC: (%s) / ((%s)^2)]]",
                         p->raw_num, i->raw_num, p->raw_num, i->raw_num);
                if (resolve_with_unit(tmpl, " Ω", vars, n_vars, out_answer, out_cap)) return 1;
            }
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

static int seg_has_math_op_after(const char *s) {
    while (*s) {
        unsigned char c = (unsigned char)*s;
        if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^' || c == '%') return 1;
        /* UTF-8 × (C3 97), ÷ (C3 B7), ² (C2 B2), ³ (C2 B3), · (C2 B7) — note m² is a unit, allow ²/³ after a letter! */
        if (c == 0xC3u && ((unsigned char)s[1] == 0x97u || (unsigned char)s[1] == 0xB7u)) return 1;
        if (c == 0xC2u && (unsigned char)s[1] == 0xB7u) return 1;
        s++;
    }
    return 0;
}

/*
 * Parses a claimed scalar result from the RHS of '=' or '≈', e.g. "4365 W", "5m²",
 * "26.593,41 W", "26,593.41 W", "-12.5". Rejects segments that still contain math ops.
 */
static int parse_claimed_scalar(const char *seg, double *out_val, char *out_raw, size_t raw_cap) {
    const char *p = seg;
    while (*p && isspace((unsigned char)*p)) p++;
    if (!*p) return 0;

    const char *start = p;
    if (*p == '-' || *p == '+') {
        if (!isdigit((unsigned char)p[1])) return 0;
        p++;
    }
    if (!isdigit((unsigned char)*p)) return 0;

    /* Scan raw number token including '.' and ',' between digits */
    const char *q = p;
    int dots = 0, commas = 0;
    const char *last_dot = NULL, *last_comma = NULL;
    while (*q) {
        if (isdigit((unsigned char)*q)) {
            q++;
        } else if (*q == '.' && isdigit((unsigned char)q[1])) {
            dots++; last_dot = q; q++;
        } else if (*q == ',' && isdigit((unsigned char)q[1])) {
            commas++; last_comma = q; q++;
        } else {
            break;
        }
    }

    /* Reject superscript power right after the number itself (e.g. "220²") */
    if ((unsigned char)q[0] == 0xC2u &&
        ((unsigned char)q[1] == 0xB2u || (unsigned char)q[1] == 0xB3u)) {
        return 0;
    }
    /* Reject if remaining tail has arithmetic operators (it's an expression, not a scalar) */
    if (seg_has_math_op_after(q)) return 0;

    /* Normalize thousands separators vs decimal separator */
    char dec_sep = 0;
    if (dots > 0 && commas > 0) {
        dec_sep = (last_comma > last_dot) ? ',' : '.';
    } else if (commas == 1) {
        /* 3 digits after single comma could be English thousands (e.g. 26,593) if >1 digit before, or decimal */
        size_t after_c = (size_t)(q - (last_comma + 1));
        size_t before_c = (size_t)(last_comma - p);
        if (after_c == 3u && before_c >= 1u && before_c <= 3u && p[0] != '0') dec_sep = 0; /* thousands */
        else dec_sep = ',';
    } else if (dots == 1) {
        dec_sep = '.';
    } else if (dots > 1) {
        dec_sep = 0; /* PT-BR thousands grouping like 18.446.744 */
    } else if (commas > 1) {
        dec_sep = 0; /* EN thousands grouping like 1,000,000 */
    }

    char clean[48];
    size_t cw = 0;
    if (*start == '-' && cw + 1u < sizeof(clean)) clean[cw++] = '-';
    for (const char *r = p; r < q && cw + 1u < sizeof(clean); ++r) {
        if (isdigit((unsigned char)*r)) {
            clean[cw++] = *r;
        } else if (*r == dec_sep) {
            clean[cw++] = '.';
        }
    }
    clean[cw] = '\0';
    if (cw == 0) return 0;

    char *endptr = NULL;
    double v = strtod(clean, &endptr);
    if (!endptr || endptr == clean || !isfinite(v)) return 0;

    size_t raw_len = (size_t)(q - start);
    if (raw_len >= raw_cap) raw_len = raw_cap - 1u;
    memcpy(out_raw, start, raw_len);
    out_raw[raw_len] = '\0';

    *out_val = v;
    return 1;
}

/* Split a line on '=' or UTF-8 '≈' (E2 89 88) into trimmed segments */
static size_t split_eq_segments(const char *line, size_t line_len,
                                char segs[][160], size_t max_segs) {
    size_t count = 0;
    size_t seg_start = 0;
    for (size_t i = 0; i <= line_len && count < max_segs; ) {
        int is_sep = 0;
        size_t sep_len = 1u;
        if (i == line_len) {
            is_sep = 1;
        } else if (line[i] == '=') {
            is_sep = 1;
            sep_len = 1u;
        } else if (i + 2u < line_len &&
                   (unsigned char)line[i] == 0xE2u &&
                   (unsigned char)line[i + 1u] == 0x89u &&
                   (unsigned char)line[i + 2u] == 0x88u) {
            is_sep = 1;
            sep_len = 3u;
        }

        if (is_sep) {
            size_t a = seg_start;
            size_t b = i;
            while (a < b && isspace((unsigned char)line[a])) a++;
            while (b > a && (isspace((unsigned char)line[b - 1u]) ||
                             line[b - 1u] == ';' || line[b - 1u] == ',')) b--;
            /* Strip trailing period if not decimal */
            if (b > a && line[b - 1u] == '.') b--;

            size_t slen = b - a;
            if (slen >= 160u) slen = 159u;
            memcpy(segs[count], line + a, slen);
            segs[count][slen] = '\0';
            count++;

            i += sep_len;
            seg_start = i;
            if (i > line_len) break;
        } else {
            i++;
        }
    }
    return count;
}

int qi_calc_audit_llm_output(const char *llm_text, char *out, size_t out_cap) {
    if (!llm_text || !out || out_cap == 0) return 0;

    size_t in_len = strlen(llm_text);
    size_t copy_n = (in_len < out_cap - 1u) ? in_len : (out_cap - 1u);
    memcpy(out, llm_text, copy_n);
    out[copy_n] = '\0';
    size_t w = copy_n;

    int has_pending = 0;
    char pending_expr[160] = {0};
    char pending_str[96] = {0};
    double pending_val = 0.0;

    int corrections = 0;
    const char *p = llm_text;
    while (*p && corrections < 3) {
        const char *nl = strchr(p, '\n');
        size_t line_len = nl ? (size_t)(nl - p) : strlen(p);

        char segs[6][160];
        size_t nsegs = split_eq_segments(p, line_len, segs, 6u);
        if (nsegs >= 2u) {
            for (size_t s = 0; s < nsegs && corrections < 3; ++s) {
                if (segs[s][0] == '\0') continue;

                double eval_v = 0.0;
                char eval_str[96];
                /* Check if this segment is an arithmetic expression (e.g. "220² / 1.82") */
                if (qi_math_eval_double(segs[s], &eval_v) &&
                    qi_math_try_eval(segs[s], eval_str, sizeof(eval_str)) &&
                    strstr(eval_str, "Erro matemático:") == NULL) {
                    snprintf(pending_expr, sizeof(pending_expr), "%.159s", segs[s]);
                    snprintf(pending_str, sizeof(pending_str), "%.95s", eval_str);
                    pending_val = eval_v;
                    has_pending = 1;
                    continue;
                }

                /* Otherwise, if we have a pending expression and this is a claimed scalar RHS, audit it! */
                if (has_pending && s > 0u) {
                    double claimed_v = 0.0;
                    char claimed_raw[48];
                    if (parse_claimed_scalar(segs[s], &claimed_v, claimed_raw, sizeof(claimed_raw))) {
                        double denom = fabs(pending_val);
                        if (denom < 1e-9) denom = 1.0;
                        double rel_err = fabs(pending_val - claimed_v) / denom;
                        if (rel_err > 0.015) {
                            char note[384];
                            int nn = snprintf(note, sizeof(note),
                                              "%s🧮 Auditoria ALU C11: %.120s = %.80s (modelo respondeu %.40s)",
                                              (corrections == 0) ? "\n\n" : "\n",
                                              pending_expr, pending_str, claimed_raw);
                            if (nn > 0 && w + (size_t)nn < out_cap) {
                                memcpy(out + w, note, (size_t)nn);
                                w += (size_t)nn;
                                out[w] = '\0';
                            }
                            corrections++;
                        }
                        has_pending = 0;
                    }
                }
            }
        } else {
            /* Non-equation prose line clears pending expression after a blank line */
            if (line_len == 0) has_pending = 0;
        }

        if (!nl) break;
        p = nl + 1;
    }

    return corrections;
}
