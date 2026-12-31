/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_c_vm.c — Zero-Dependency In-Memory C Interpreter / Sandbox VM
 *
 * Recursive-descent token interpreter in pure C11:
 *   - Runs main() or top-level statements directly in RAM (no gcc/clang/Termux)
 *   - Captures printf/puts/putchar output into res->stdout_buf
 *   - Enforces step budget (anti-infinite-loop) and division-by-zero guards
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_c_vm.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Tokenizer ---- */

typedef enum {
    TOK_EOF = 0,
    TOK_INT,
    TOK_DBL,
    TOK_STR,
    TOK_ID,
    /* Keywords */
    TOK_KW_INT, TOK_KW_LONG, TOK_KW_SHORT, TOK_KW_CHAR, TOK_KW_UNSIGNED, TOK_KW_SIGNED,
    TOK_KW_DOUBLE, TOK_KW_FLOAT, TOK_KW_VOID, TOK_KW_CONST, TOK_KW_STATIC,
    TOK_KW_IF, TOK_KW_ELSE, TOK_KW_WHILE, TOK_KW_FOR,
    TOK_KW_RETURN, TOK_KW_BREAK, TOK_KW_CONTINUE, TOK_KW_SIZEOF,
    /* Punctuation & Operators */
    TOK_LPAREN, TOK_RPAREN, TOK_LBRACE, TOK_RBRACE, TOK_LBRACK, TOK_RBRACK,
    TOK_SEMI, TOK_COMMA, TOK_QMARK, TOK_COLON,
    TOK_PLUS, TOK_MINUS, TOK_STAR, TOK_SLASH, TOK_PERCENT,
    TOK_AMP, TOK_PIPE, TOK_CARET, TOK_TILDE, TOK_BANG,
    TOK_ASSIGN, TOK_PLUSEQ, TOK_MINUSEQ, TOK_STAREQ, TOK_SLASHEQ, TOK_PERCENTEQ,
    TOK_SHLEQ, TOK_SHREQ, TOK_AMPEQ, TOK_PIPEEQ, TOK_CARETEQ,
    TOK_INC, TOK_DEC,
    TOK_EQ, TOK_NEQ, TOK_LT, TOK_LE, TOK_GT, TOK_GE,
    TOK_ANDAND, TOK_OROR, TOK_SHL, TOK_SHR
} tok_kind_t;

typedef struct {
    tok_kind_t kind;
    int64_t    ival;
    double     dval;
    uint32_t   str_off; /* Offset into vm->str_pool for ID or STR */
    uint32_t   str_len;
} token_t;

#define CVM_MAX_TOKENS   4096u
#define CVM_STR_POOL_CAP 8192u
#define CVM_MAX_VARS     128u
#define CVM_MAX_FUNCS    24u
#define CVM_MAX_ARR_MEM  512u

typedef enum {
    VTYPE_INT = 0,
    VTYPE_DBL = 1,
    VTYPE_STR = 2
} val_type_t;

typedef struct {
    val_type_t type;
    int64_t    i;
    double     d;
    const char *s;
} cval_t;

typedef struct {
    char       name[32];
    val_type_t type;
    int        is_array;
    uint32_t   arr_base;
    uint32_t   arr_len;
    uint32_t   scope_depth;
    cval_t     val;
} cvar_t;

typedef struct {
    char       name[32];
    uint32_t   body_tok;     /* Index of '{' */
    uint32_t   param_count;
    char       params[8][32];
    val_type_t param_types[8];
} cfunc_t;

typedef struct {
    token_t  toks[CVM_MAX_TOKENS];
    uint32_t ntoks;
    uint32_t pos;

    char     str_pool[CVM_STR_POOL_CAP];
    uint32_t str_used;

    cvar_t   vars[CVM_MAX_VARS];
    uint32_t nvars;
    uint32_t scope_depth;

    cval_t   arr_mem[CVM_MAX_ARR_MEM];
    uint32_t arr_used;

    cfunc_t  funcs[CVM_MAX_FUNCS];
    uint32_t nfuncs;

    uint32_t steps;
    uint32_t call_depth;
    int      has_err;
    char     err[256];

    int      returning;
    int      breaking;
    int      continuing;
    cval_t   ret_val;

    char     out[4096];
    size_t   out_len;
} cvm_t;

static cval_t val_int(int64_t v) { cval_t r = {VTYPE_INT, v, (double)v, NULL}; return r; }
static cval_t val_dbl(double v)  { cval_t r = {VTYPE_DBL, (int64_t)v, v, NULL}; return r; }
static cval_t val_str(const char *s) { cval_t r = {VTYPE_STR, 0, 0.0, s ? s : ""}; return r; }

static double as_dbl(cval_t v) { return (v.type == VTYPE_DBL) ? v.d : (double)v.i; }
static int64_t as_int(cval_t v) { return (v.type == VTYPE_DBL) ? (int64_t)v.d : v.i; }
static int is_truthy(cval_t v) {
    if (v.type == VTYPE_DBL) return v.d != 0.0;
    if (v.type == VTYPE_STR) return v.s != NULL && v.s[0] != '\0';
    return v.i != 0;
}

static void vm_err(cvm_t *vm, const char *msg) {
    if (!vm->has_err) {
        vm->has_err = 1;
        snprintf(vm->err, sizeof(vm->err), "%.255s", msg);
    }
}

static int vm_tick(cvm_t *vm) {
    if (vm->has_err) return 0;
    vm->steps++;
    if (vm->steps > QI_CVM_MAX_STEPS) {
        vm_err(vm, "Limite de passos atingido (proteção anti-loop infinito da sandbox QI).");
        return 0;
    }
    return 1;
}

static void vm_emit(cvm_t *vm, const char *s, size_t n) {
    if (n == 0 || vm->out_len + 1u >= sizeof(vm->out)) return;
    size_t avail = sizeof(vm->out) - 1u - vm->out_len;
    if (n > avail) n = avail;
    memcpy(vm->out + vm->out_len, s, n);
    vm->out_len += n;
    vm->out[vm->out_len] = '\0';
}

static void vm_emit_c(cvm_t *vm, char c) {
    vm_emit(vm, &c, 1u);
}

static uint32_t pool_add(cvm_t *vm, const char *s, size_t len) {
    if (vm->str_used + len + 1u >= CVM_STR_POOL_CAP) {
        vm_err(vm, "Pool de strings excedido.");
        return 0u;
    }
    uint32_t off = vm->str_used;
    memcpy(vm->str_pool + off, s, len);
    vm->str_pool[off + len] = '\0';
    vm->str_used += (uint32_t)len + 1u;
    return off;
}

static const char *tok_str(const cvm_t *vm, const token_t *t) {
    return vm->str_pool + t->str_off;
}

static tok_kind_t kw_lookup(const char *s) {
    if (strcmp(s, "int") == 0 || strcmp(s, "int32_t") == 0 || strcmp(s, "int64_t") == 0 ||
        strcmp(s, "uint32_t") == 0 || strcmp(s, "uint64_t") == 0 || strcmp(s, "size_t") == 0) return TOK_KW_INT;
    if (strcmp(s, "long") == 0) return TOK_KW_LONG;
    if (strcmp(s, "short") == 0) return TOK_KW_SHORT;
    if (strcmp(s, "char") == 0) return TOK_KW_CHAR;
    if (strcmp(s, "unsigned") == 0) return TOK_KW_UNSIGNED;
    if (strcmp(s, "signed") == 0) return TOK_KW_SIGNED;
    if (strcmp(s, "double") == 0) return TOK_KW_DOUBLE;
    if (strcmp(s, "float") == 0) return TOK_KW_FLOAT;
    if (strcmp(s, "void") == 0) return TOK_KW_VOID;
    if (strcmp(s, "const") == 0) return TOK_KW_CONST;
    if (strcmp(s, "static") == 0) return TOK_KW_STATIC;
    if (strcmp(s, "if") == 0) return TOK_KW_IF;
    if (strcmp(s, "else") == 0) return TOK_KW_ELSE;
    if (strcmp(s, "while") == 0) return TOK_KW_WHILE;
    if (strcmp(s, "for") == 0) return TOK_KW_FOR;
    if (strcmp(s, "return") == 0) return TOK_KW_RETURN;
    if (strcmp(s, "break") == 0) return TOK_KW_BREAK;
    if (strcmp(s, "continue") == 0) return TOK_KW_CONTINUE;
    if (strcmp(s, "sizeof") == 0) return TOK_KW_SIZEOF;
    return TOK_ID;
}

static int is_type_tok(tok_kind_t k) {
    return (k == TOK_KW_INT || k == TOK_KW_LONG || k == TOK_KW_SHORT || k == TOK_KW_CHAR ||
            k == TOK_KW_UNSIGNED || k == TOK_KW_SIGNED || k == TOK_KW_DOUBLE || k == TOK_KW_FLOAT ||
            k == TOK_KW_VOID || k == TOK_KW_CONST || k == TOK_KW_STATIC);
}

static int tokenize(cvm_t *vm, const char *src) {
    const char *p = src;
    vm->ntoks = 0;

    while (*p && !vm->has_err) {
        if (isspace((unsigned char)*p)) { p++; continue; }

        /* Preprocessor directives (#include, #define ignored cleanly) */
        if (*p == '#') {
            while (*p && *p != '\n') p++;
            continue;
        }
        /* Line comment */
        if (p[0] == '/' && p[1] == '/') {
            p += 2;
            while (*p && *p != '\n') p++;
            continue;
        }
        /* Block comment */
        if (p[0] == '/' && p[1] == '*') {
            p += 2;
            while (*p && !(p[0] == '*' && p[1] == '/')) p++;
            if (*p) p += 2;
            continue;
        }

        if (vm->ntoks + 2u >= CVM_MAX_TOKENS) {
            vm_err(vm, "Programa muito grande para a sandbox de tokens.");
            return 0;
        }

        token_t *t = &vm->toks[vm->ntoks];
        memset(t, 0, sizeof(*t));

        /* String literal */
        if (*p == '"') {
            p++;
            char sbuf[1024];
            size_t sw = 0;
            while (*p && *p != '"' && sw + 1u < sizeof(sbuf)) {
                if (*p == '\\' && p[1]) {
                    p++;
                    switch (*p) {
                        case 'n': sbuf[sw++] = '\n'; break;
                        case 't': sbuf[sw++] = '\t'; break;
                        case 'r': sbuf[sw++] = '\r'; break;
                        case '\\': sbuf[sw++] = '\\'; break;
                        case '"': sbuf[sw++] = '"'; break;
                        case '0': sbuf[sw++] = '\0'; break;
                        default: sbuf[sw++] = *p; break;
                    }
                    p++;
                } else {
                    sbuf[sw++] = *p++;
                }
            }
            if (*p == '"') p++;
            sbuf[sw] = '\0';
            t->kind = TOK_STR;
            t->str_off = pool_add(vm, sbuf, sw);
            t->str_len = (uint32_t)sw;
            vm->ntoks++;
            continue;
        }

        /* Char literal */
        if (*p == '\'') {
            p++;
            int ch = 0;
            if (*p == '\\' && p[1]) {
                p++;
                if (*p == 'n') ch = '\n';
                else if (*p == 't') ch = '\t';
                else if (*p == '0') ch = '\0';
                else ch = (unsigned char)*p;
                p++;
            } else if (*p) {
                ch = (unsigned char)*p++;
            }
            if (*p == '\'') p++;
            t->kind = TOK_INT;
            t->ival = ch;
            vm->ntoks++;
            continue;
        }

        /* Number literal (hex, bin, float/double, int) */
        if (isdigit((unsigned char)*p)) {
            if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
                char *ep = NULL;
                unsigned long long uv = strtoull(p, &ep, 16);
                t->kind = TOK_INT;
                t->ival = (int64_t)uv;
                p = ep;
                while (*p == 'u' || *p == 'U' || *p == 'l' || *p == 'L') p++;
                vm->ntoks++;
                continue;
            }
            if (p[0] == '0' && (p[1] == 'b' || p[1] == 'B')) {
                p += 2;
                uint64_t uv = 0;
                while (*p == '0' || *p == '1') { uv = (uv << 1) | (uint64_t)(*p - '0'); p++; }
                while (*p == 'u' || *p == 'U' || *p == 'l' || *p == 'L') p++;
                t->kind = TOK_INT;
                t->ival = (int64_t)uv;
                vm->ntoks++;
                continue;
            }
            const char *q = p;
            int is_fp = 0;
            while (isdigit((unsigned char)*q)) q++;
            if (*q == '.' && isdigit((unsigned char)q[1])) {
                is_fp = 1; q++;
                while (isdigit((unsigned char)*q)) q++;
            }
            if (*q == 'e' || *q == 'E') {
                is_fp = 1; q++;
                if (*q == '+' || *q == '-') q++;
                while (isdigit((unsigned char)*q)) q++;
            }
            if (is_fp) {
                char *ep = NULL;
                t->kind = TOK_DBL;
                t->dval = strtod(p, &ep);
                p = ep;
                if (*p == 'f' || *p == 'F') p++;
            } else {
                char *ep = NULL;
                t->kind = TOK_INT;
                t->ival = (int64_t)strtoull(p, &ep, 10);
                p = ep;
                while (*p == 'u' || *p == 'U' || *p == 'l' || *p == 'L') p++;
            }
            vm->ntoks++;
            continue;
        }

        /* Identifier / Keyword */
        if (isalpha((unsigned char)*p) || *p == '_') {
            const char *s = p;
            while (isalnum((unsigned char)*p) || *p == '_') p++;
            size_t len = (size_t)(p - s);
            char idbuf[64];
            if (len >= sizeof(idbuf)) len = sizeof(idbuf) - 1u;
            memcpy(idbuf, s, len);
            idbuf[len] = '\0';
            tok_kind_t kw = kw_lookup(idbuf);
            t->kind = kw;
            if (kw == TOK_ID) {
                t->str_off = pool_add(vm, idbuf, len);
                t->str_len = (uint32_t)len;
            }
            vm->ntoks++;
            continue;
        }

        /* Multi-char operators */
        if (p[0] == '<' && p[1] == '<' && p[2] == '=') { t->kind = TOK_SHLEQ; p += 3; vm->ntoks++; continue; }
        if (p[0] == '>' && p[1] == '>' && p[2] == '=') { t->kind = TOK_SHREQ; p += 3; vm->ntoks++; continue; }
        if (p[0] == '=' && p[1] == '=') { t->kind = TOK_EQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '!' && p[1] == '=') { t->kind = TOK_NEQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '<' && p[1] == '=') { t->kind = TOK_LE; p += 2; vm->ntoks++; continue; }
        if (p[0] == '>' && p[1] == '=') { t->kind = TOK_GE; p += 2; vm->ntoks++; continue; }
        if (p[0] == '&' && p[1] == '&') { t->kind = TOK_ANDAND; p += 2; vm->ntoks++; continue; }
        if (p[0] == '|' && p[1] == '|') { t->kind = TOK_OROR; p += 2; vm->ntoks++; continue; }
        if (p[0] == '<' && p[1] == '<') { t->kind = TOK_SHL; p += 2; vm->ntoks++; continue; }
        if (p[0] == '>' && p[1] == '>') { t->kind = TOK_SHR; p += 2; vm->ntoks++; continue; }
        if (p[0] == '+' && p[1] == '+') { t->kind = TOK_INC; p += 2; vm->ntoks++; continue; }
        if (p[0] == '-' && p[1] == '-') { t->kind = TOK_DEC; p += 2; vm->ntoks++; continue; }
        if (p[0] == '+' && p[1] == '=') { t->kind = TOK_PLUSEQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '-' && p[1] == '=') { t->kind = TOK_MINUSEQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '*' && p[1] == '=') { t->kind = TOK_STAREQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '/' && p[1] == '=') { t->kind = TOK_SLASHEQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '%' && p[1] == '=') { t->kind = TOK_PERCENTEQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '&' && p[1] == '=') { t->kind = TOK_AMPEQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '|' && p[1] == '=') { t->kind = TOK_PIPEEQ; p += 2; vm->ntoks++; continue; }
        if (p[0] == '^' && p[1] == '=') { t->kind = TOK_CARETEQ; p += 2; vm->ntoks++; continue; }

        /* Single-char tokens */
        switch (*p++) {
            case '(': t->kind = TOK_LPAREN; break;
            case ')': t->kind = TOK_RPAREN; break;
            case '{': t->kind = TOK_LBRACE; break;
            case '}': t->kind = TOK_RBRACE; break;
            case '[': t->kind = TOK_LBRACK; break;
            case ']': t->kind = TOK_RBRACK; break;
            case ';': t->kind = TOK_SEMI; break;
            case ',': t->kind = TOK_COMMA; break;
            case '?': t->kind = TOK_QMARK; break;
            case ':': t->kind = TOK_COLON; break;
            case '+': t->kind = TOK_PLUS; break;
            case '-': t->kind = TOK_MINUS; break;
            case '*': t->kind = TOK_STAR; break;
            case '/': t->kind = TOK_SLASH; break;
            case '%': t->kind = TOK_PERCENT; break;
            case '&': t->kind = TOK_AMP; break;
            case '|': t->kind = TOK_PIPE; break;
            case '^': t->kind = TOK_CARET; break;
            case '~': t->kind = TOK_TILDE; break;
            case '!': t->kind = TOK_BANG; break;
            case '=': t->kind = TOK_ASSIGN; break;
            case '<': t->kind = TOK_LT; break;
            case '>': t->kind = TOK_GT; break;
            default:
                vm_err(vm, "Caractere inválido no código C.");
                return 0;
        }
        vm->ntoks++;
    }

    vm->toks[vm->ntoks++].kind = TOK_EOF;
    return !vm->has_err;
}

/* ---- Scope / Variables / Functions ---- */

static token_t *peek(cvm_t *vm) { return &vm->toks[vm->pos]; }
static token_t *peek_at(cvm_t *vm, uint32_t d) {
    uint32_t idx = vm->pos + d;
    return (idx < vm->ntoks) ? &vm->toks[idx] : &vm->toks[vm->ntoks - 1u];
}
static token_t *next_tok(cvm_t *vm) {
    token_t *t = &vm->toks[vm->pos];
    if (t->kind != TOK_EOF) vm->pos++;
    return t;
}
static int accept(cvm_t *vm, tok_kind_t k) {
    if (peek(vm)->kind == k) { vm->pos++; return 1; }
    return 0;
}
static int expect(cvm_t *vm, tok_kind_t k, const char *msg) {
    if (accept(vm, k)) return 1;
    vm_err(vm, msg);
    return 0;
}

static cvar_t *find_var(cvm_t *vm, const char *name) {
    for (int i = (int)vm->nvars - 1; i >= 0; --i) {
        if (strcmp(vm->vars[i].name, name) == 0) return &vm->vars[i];
    }
    return NULL;
}

static cvar_t *declare_var(cvm_t *vm, const char *name, val_type_t type, int is_arr, uint32_t arr_len) {
    if (vm->nvars >= CVM_MAX_VARS) {
        vm_err(vm, "Muitas variáveis locais na sandbox.");
        return NULL;
    }
    cvar_t *v = &vm->vars[vm->nvars++];
    memset(v, 0, sizeof(*v));
    snprintf(v->name, sizeof(v->name), "%.31s", name);
    v->type = type;
    v->scope_depth = vm->scope_depth;
    v->val = (type == VTYPE_DBL) ? val_dbl(0.0) : (type == VTYPE_STR ? val_str("") : val_int(0));
    if (is_arr) {
        if (arr_len == 0u || vm->arr_used + arr_len > CVM_MAX_ARR_MEM) {
            vm_err(vm, "Memória de arrays excedida na sandbox.");
            return NULL;
        }
        v->is_array = 1;
        v->arr_base = vm->arr_used;
        v->arr_len = arr_len;
        for (uint32_t k = 0; k < arr_len; ++k) {
            vm->arr_mem[vm->arr_used + k] = (type == VTYPE_DBL) ? val_dbl(0.0) : val_int(0);
        }
        vm->arr_used += arr_len;
    }
    return v;
}

static cfunc_t *find_func(cvm_t *vm, const char *name) {
    for (uint32_t i = 0; i < vm->nfuncs; ++i) {
        if (strcmp(vm->funcs[i].name, name) == 0) return &vm->funcs[i];
    }
    return NULL;
}

/* ---- Builtin printf() Formatter ---- */

static void exec_printf(cvm_t *vm, const cval_t *args, uint32_t nargs) {
    if (nargs == 0 || args[0].type != VTYPE_STR || !args[0].s) return;
    const char *fmt = args[0].s;
    uint32_t ai = 1u;

    while (*fmt) {
        if (*fmt != '%') {
            vm_emit_c(vm, *fmt++);
            continue;
        }
        fmt++;
        if (*fmt == '%') { vm_emit_c(vm, '%'); fmt++; continue; }

        /* Collect format spec up to specifier char (width, precision, flags, l/ll) */
        char spec[32];
        size_t sw = 0;
        spec[sw++] = '%';
        while (*fmt && sw + 2u < sizeof(spec) &&
               (isdigit((unsigned char)*fmt) || *fmt == '-' || *fmt == '+' ||
                *fmt == ' ' || *fmt == '0' || *fmt == '.' || *fmt == 'l')) {
            spec[sw++] = *fmt++;
        }
        char conv = *fmt ? *fmt++ : '\0';
        if (!conv) break;

        cval_t a = (ai < nargs) ? args[ai++] : val_int(0);
        char tmp[128];

        switch (conv) {
            case 'd': case 'i':
                /* Normalize to %lld so 64-bit ints always format cleanly */
                while (sw > 1u && spec[sw - 1u] == 'l') sw--;
                spec[sw++] = 'l'; spec[sw++] = 'l'; spec[sw++] = 'd'; spec[sw] = '\0';
                snprintf(tmp, sizeof(tmp), spec, (long long)as_int(a));
                vm_emit(vm, tmp, strlen(tmp));
                break;
            case 'u':
                while (sw > 1u && spec[sw - 1u] == 'l') sw--;
                spec[sw++] = 'l'; spec[sw++] = 'l'; spec[sw++] = 'u'; spec[sw] = '\0';
                snprintf(tmp, sizeof(tmp), spec, (unsigned long long)as_int(a));
                vm_emit(vm, tmp, strlen(tmp));
                break;
            case 'x': case 'X':
                while (sw > 1u && spec[sw - 1u] == 'l') sw--;
                spec[sw++] = 'l'; spec[sw++] = 'l'; spec[sw++] = conv; spec[sw] = '\0';
                snprintf(tmp, sizeof(tmp), spec, (unsigned long long)as_int(a));
                vm_emit(vm, tmp, strlen(tmp));
                break;
            case 'f': case 'g': case 'e':
                while (sw > 1u && spec[sw - 1u] == 'l') sw--;
                spec[sw++] = conv; spec[sw] = '\0';
                snprintf(tmp, sizeof(tmp), spec, as_dbl(a));
                vm_emit(vm, tmp, strlen(tmp));
                break;
            case 'c':
                vm_emit_c(vm, (char)(as_int(a) & 0xFF));
                break;
            case 's': {
                const char *s = (a.type == VTYPE_STR && a.s) ? a.s : "(null)";
                vm_emit(vm, s, strlen(s));
                break;
            }
            default:
                vm_emit_c(vm, conv);
                break;
        }
    }
}

/* ---- Forward Declarations for Mutual Recursion ---- */

static cval_t eval_expr(cvm_t *vm);
static void exec_stmt(cvm_t *vm);
static void skip_stmt(cvm_t *vm);

static cval_t cast_to_type(cval_t v, val_type_t t) {
    if (t == VTYPE_DBL) return val_dbl(as_dbl(v));
    if (t == VTYPE_STR) return (v.type == VTYPE_STR) ? v : val_str("");
    return val_int(as_int(v));
}

static cval_t apply_compound(cvm_t *vm, cval_t cur, tok_kind_t op, cval_t rhs) {
    int fp = (cur.type == VTYPE_DBL || rhs.type == VTYPE_DBL);
    switch (op) {
        case TOK_ASSIGN: return rhs;
        case TOK_PLUSEQ: return fp ? val_dbl(as_dbl(cur) + as_dbl(rhs)) : val_int(as_int(cur) + as_int(rhs));
        case TOK_MINUSEQ: return fp ? val_dbl(as_dbl(cur) - as_dbl(rhs)) : val_int(as_int(cur) - as_int(rhs));
        case TOK_STAREQ: return fp ? val_dbl(as_dbl(cur) * as_dbl(rhs)) : val_int(as_int(cur) * as_int(rhs));
        case TOK_SLASHEQ: {
            if (fp) {
                double d = as_dbl(rhs);
                if (fabs(d) < 1e-300) { vm_err(vm, "Erro matemático: divisão por zero no programa C."); return val_int(0); }
                return val_dbl(as_dbl(cur) / d);
            }
            int64_t d = as_int(rhs);
            if (d == 0) { vm_err(vm, "Erro matemático: divisão por zero no programa C."); return val_int(0); }
            return val_int(as_int(cur) / d);
        }
        case TOK_PERCENTEQ: {
            int64_t d = as_int(rhs);
            if (d == 0) { vm_err(vm, "Erro matemático: módulo por zero no programa C."); return val_int(0); }
            return val_int(as_int(cur) % d);
        }
        case TOK_SHLEQ: return val_int((int64_t)((uint64_t)as_int(cur) << (as_int(rhs) & 63)));
        case TOK_SHREQ: return val_int(as_int(cur) >> (as_int(rhs) & 63));
        case TOK_AMPEQ: return val_int(as_int(cur) & as_int(rhs));
        case TOK_PIPEEQ: return val_int(as_int(cur) | as_int(rhs));
        case TOK_CARETEQ: return val_int(as_int(cur) ^ as_int(rhs));
        default: return rhs;
    }
}

static cval_t call_function(cvm_t *vm, const char *name, const cval_t *args, uint32_t nargs) {
    /* Builtins: stdio & math */
    if (strcmp(name, "printf") == 0) { exec_printf(vm, args, nargs); return val_int(0); }
    if (strcmp(name, "puts") == 0) {
        if (nargs >= 1 && args[0].type == VTYPE_STR && args[0].s) vm_emit(vm, args[0].s, strlen(args[0].s));
        vm_emit_c(vm, '\n');
        return val_int(0);
    }
    if (strcmp(name, "putchar") == 0) {
        if (nargs >= 1) vm_emit_c(vm, (char)(as_int(args[0]) & 0xFF));
        return val_int(0);
    }
    if (strcmp(name, "sqrt") == 0 && nargs >= 1) return val_dbl(sqrt(as_dbl(args[0])));
    if (strcmp(name, "pow") == 0 && nargs >= 2) return val_dbl(pow(as_dbl(args[0]), as_dbl(args[1])));
    if (strcmp(name, "sin") == 0 && nargs >= 1) return val_dbl(sin(as_dbl(args[0])));
    if (strcmp(name, "cos") == 0 && nargs >= 1) return val_dbl(cos(as_dbl(args[0])));
    if (strcmp(name, "tan") == 0 && nargs >= 1) return val_dbl(tan(as_dbl(args[0])));
    if (strcmp(name, "fabs") == 0 && nargs >= 1) return val_dbl(fabs(as_dbl(args[0])));
    if (strcmp(name, "abs") == 0 && nargs >= 1) { int64_t x = as_int(args[0]); return val_int(x < 0 ? -x : x); }
    if (strcmp(name, "log") == 0 && nargs >= 1) return val_dbl(log(as_dbl(args[0])));
    if (strcmp(name, "log2") == 0 && nargs >= 1) return val_dbl(log2(as_dbl(args[0])));
    if (strcmp(name, "log10") == 0 && nargs >= 1) return val_dbl(log10(as_dbl(args[0])));
    if (strcmp(name, "floor") == 0 && nargs >= 1) return val_dbl(floor(as_dbl(args[0])));
    if (strcmp(name, "ceil") == 0 && nargs >= 1) return val_dbl(ceil(as_dbl(args[0])));

    cfunc_t *fn = find_func(vm, name);
    if (!fn) {
        char msg[96];
        snprintf(msg, sizeof(msg), "Função não definida: %.48s", name);
        vm_err(vm, msg);
        return val_int(0);
    }
    if (vm->call_depth >= QI_CVM_MAX_DEPTH) {
        vm_err(vm, "Limite de recursão excedido na sandbox.");
        return val_int(0);
    }

    uint32_t saved_pos = vm->pos;
    uint32_t saved_nvars = vm->nvars;
    uint32_t saved_arr = vm->arr_used;
    uint32_t saved_scope = vm->scope_depth;
    int saved_ret = vm->returning;
    cval_t saved_rval = vm->ret_val;

    vm->call_depth++;
    vm->scope_depth++;
    vm->returning = 0;
    vm->ret_val = val_int(0);

    for (uint32_t i = 0; i < fn->param_count; ++i) {
        cvar_t *pv = declare_var(vm, fn->params[i], fn->param_types[i], 0, 0);
        if (pv && i < nargs) {
            pv->val = cast_to_type(args[i], fn->param_types[i]);
        }
    }

    vm->pos = fn->body_tok;
    exec_stmt(vm);

    cval_t result = vm->ret_val;

    vm->nvars = saved_nvars;
    vm->arr_used = saved_arr;
    vm->scope_depth = saved_scope;
    vm->pos = saved_pos;
    vm->returning = saved_ret;
    vm->ret_val = saved_rval;
    vm->call_depth--;
    return result;
}

static cval_t eval_primary(cvm_t *vm) {
    if (!vm_tick(vm)) return val_int(0);
    token_t *t = peek(vm);

    if (t->kind == TOK_INT) { vm->pos++; return val_int(t->ival); }
    if (t->kind == TOK_DBL) { vm->pos++; return val_dbl(t->dval); }
    if (t->kind == TOK_STR) { vm->pos++; return val_str(tok_str(vm, t)); }

    if (accept(vm, TOK_LPAREN)) {
        /* Handle C-style type casts like (double)x or (int)y */
        if (is_type_tok(peek(vm)->kind)) {
            val_type_t ct = VTYPE_INT;
            while (is_type_tok(peek(vm)->kind) || peek(vm)->kind == TOK_STAR) {
                if (peek(vm)->kind == TOK_KW_DOUBLE || peek(vm)->kind == TOK_KW_FLOAT) ct = VTYPE_DBL;
                vm->pos++;
            }
            expect(vm, TOK_RPAREN, "Esperado ')' após cast.");
            cval_t v = eval_primary(vm);
            return cast_to_type(v, ct);
        }
        cval_t v = eval_expr(vm);
        expect(vm, TOK_RPAREN, "Esperado ')' na expressão.");
        return v;
    }

    if (accept(vm, TOK_KW_SIZEOF)) {
        expect(vm, TOK_LPAREN, "Esperado '(' em sizeof.");
        int64_t sz = 8;
        if (peek(vm)->kind == TOK_KW_CHAR) sz = 1;
        else if (peek(vm)->kind == TOK_KW_SHORT) sz = 2;
        else if (peek(vm)->kind == TOK_KW_INT || peek(vm)->kind == TOK_KW_FLOAT) sz = 4;
        else if (peek(vm)->kind == TOK_KW_LONG || peek(vm)->kind == TOK_KW_DOUBLE) sz = 8;
        while (peek(vm)->kind != TOK_RPAREN && peek(vm)->kind != TOK_EOF) vm->pos++;
        accept(vm, TOK_RPAREN);
        return val_int(sz);
    }

    if (t->kind == TOK_ID) {
        char name[32];
        snprintf(name, sizeof(name), "%.31s", tok_str(vm, t));
        vm->pos++;

        /* Function call */
        if (accept(vm, TOK_LPAREN)) {
            cval_t args[16];
            uint32_t nargs = 0;
            if (peek(vm)->kind != TOK_RPAREN) {
                for (;;) {
                    cval_t av = eval_expr(vm);
                    if (nargs < 16u) args[nargs++] = av;
                    if (!accept(vm, TOK_COMMA)) break;
                }
            }
            expect(vm, TOK_RPAREN, "Esperado ')' na chamada de função.");
            return call_function(vm, name, args, nargs);
        }

        cvar_t *v = find_var(vm, name);
        if (!v) {
            char msg[96];
            snprintf(msg, sizeof(msg), "Variável não declarada: %.48s", name);
            vm_err(vm, msg);
            return val_int(0);
        }

        /* Array subscript a[i] */
        if (accept(vm, TOK_LBRACK)) {
            cval_t idx_v = eval_expr(vm);
            expect(vm, TOK_RBRACK, "Esperado ']' no índice de array.");
            int64_t idx = as_int(idx_v);
            if (!v->is_array || idx < 0 || (uint32_t)idx >= v->arr_len) {
                vm_err(vm, "Índice de array fora dos limites na sandbox.");
                return val_int(0);
            }
            cval_t *slot = &vm->arr_mem[v->arr_base + (uint32_t)idx];
            if (accept(vm, TOK_INC)) { cval_t old = *slot; *slot = (v->type == VTYPE_DBL) ? val_dbl(old.d + 1.0) : val_int(old.i + 1); return old; }
            if (accept(vm, TOK_DEC)) { cval_t old = *slot; *slot = (v->type == VTYPE_DBL) ? val_dbl(old.d - 1.0) : val_int(old.i - 1); return old; }
            tok_kind_t op = peek(vm)->kind;
            if (op >= TOK_ASSIGN && op <= TOK_CARETEQ) {
                vm->pos++;
                cval_t rhs = eval_expr(vm);
                *slot = cast_to_type(apply_compound(vm, *slot, op, rhs), v->type);
                return *slot;
            }
            return *slot;
        }

        /* Postfix ++ / -- */
        if (accept(vm, TOK_INC)) {
            cval_t old = v->val;
            v->val = (v->type == VTYPE_DBL) ? val_dbl(old.d + 1.0) : val_int(old.i + 1);
            return old;
        }
        if (accept(vm, TOK_DEC)) {
            cval_t old = v->val;
            v->val = (v->type == VTYPE_DBL) ? val_dbl(old.d - 1.0) : val_int(old.i - 1);
            return old;
        }

        /* Assignment / compound assignment */
        tok_kind_t op = peek(vm)->kind;
        if (op >= TOK_ASSIGN && op <= TOK_CARETEQ) {
            vm->pos++;
            cval_t rhs = eval_expr(vm);
            v->val = cast_to_type(apply_compound(vm, v->val, op, rhs), v->type);
            return v->val;
        }

        return v->val;
    }

    vm_err(vm, "Expressão C inesperada.");
    return val_int(0);
}

static cval_t eval_unary(cvm_t *vm) {
    if (accept(vm, TOK_PLUS)) return eval_unary(vm);
    if (accept(vm, TOK_MINUS)) {
        cval_t v = eval_unary(vm);
        return (v.type == VTYPE_DBL) ? val_dbl(-v.d) : val_int(-v.i);
    }
    if (accept(vm, TOK_BANG)) return val_int(!is_truthy(eval_unary(vm)));
    if (accept(vm, TOK_TILDE)) return val_int(~as_int(eval_unary(vm)));
    if (accept(vm, TOK_INC)) {
        if (peek(vm)->kind == TOK_ID) {
            cvar_t *v = find_var(vm, tok_str(vm, next_tok(vm)));
            if (v) {
                v->val = (v->type == VTYPE_DBL) ? val_dbl(v->val.d + 1.0) : val_int(v->val.i + 1);
                return v->val;
            }
        }
        vm_err(vm, "Operador ++ requer variável.");
        return val_int(0);
    }
    if (accept(vm, TOK_DEC)) {
        if (peek(vm)->kind == TOK_ID) {
            cvar_t *v = find_var(vm, tok_str(vm, next_tok(vm)));
            if (v) {
                v->val = (v->type == VTYPE_DBL) ? val_dbl(v->val.d - 1.0) : val_int(v->val.i - 1);
                return v->val;
            }
        }
        vm_err(vm, "Operador -- requer variável.");
        return val_int(0);
    }
    return eval_primary(vm);
}

static cval_t eval_mul(cvm_t *vm) {
    cval_t l = eval_unary(vm);
    while (!vm->has_err && (peek(vm)->kind == TOK_STAR || peek(vm)->kind == TOK_SLASH || peek(vm)->kind == TOK_PERCENT)) {
        tok_kind_t op = next_tok(vm)->kind;
        cval_t r = eval_unary(vm);
        int fp = (l.type == VTYPE_DBL || r.type == VTYPE_DBL);
        if (op == TOK_STAR) {
            l = fp ? val_dbl(as_dbl(l) * as_dbl(r)) : val_int(as_int(l) * as_int(r));
        } else if (op == TOK_SLASH) {
            if (fp) {
                double d = as_dbl(r);
                if (fabs(d) < 1e-300) { vm_err(vm, "Erro matemático: divisão por zero no programa C."); return val_int(0); }
                l = val_dbl(as_dbl(l) / d);
            } else {
                int64_t d = as_int(r);
                if (d == 0) { vm_err(vm, "Erro matemático: divisão por zero no programa C."); return val_int(0); }
                l = val_int(as_int(l) / d);
            }
        } else {
            int64_t d = as_int(r);
            if (d == 0) { vm_err(vm, "Erro matemático: módulo por zero no programa C."); return val_int(0); }
            l = val_int(as_int(l) % d);
        }
    }
    return l;
}

static cval_t eval_add(cvm_t *vm) {
    cval_t l = eval_mul(vm);
    while (!vm->has_err && (peek(vm)->kind == TOK_PLUS || peek(vm)->kind == TOK_MINUS)) {
        tok_kind_t op = next_tok(vm)->kind;
        cval_t r = eval_mul(vm);
        int fp = (l.type == VTYPE_DBL || r.type == VTYPE_DBL);
        if (op == TOK_PLUS) l = fp ? val_dbl(as_dbl(l) + as_dbl(r)) : val_int(as_int(l) + as_int(r));
        else l = fp ? val_dbl(as_dbl(l) - as_dbl(r)) : val_int(as_int(l) - as_int(r));
    }
    return l;
}

static cval_t eval_shift(cvm_t *vm) {
    cval_t l = eval_add(vm);
    while (!vm->has_err && (peek(vm)->kind == TOK_SHL || peek(vm)->kind == TOK_SHR)) {
        tok_kind_t op = next_tok(vm)->kind;
        cval_t r = eval_add(vm);
        uint64_t sh = (uint64_t)as_int(r) & 63u;
        if (op == TOK_SHL) l = val_int((int64_t)((uint64_t)as_int(l) << sh));
        else l = val_int(as_int(l) >> sh);
    }
    return l;
}

static cval_t eval_rel(cvm_t *vm) {
    cval_t l = eval_shift(vm);
    while (!vm->has_err && (peek(vm)->kind == TOK_LT || peek(vm)->kind == TOK_LE ||
                            peek(vm)->kind == TOK_GT || peek(vm)->kind == TOK_GE)) {
        tok_kind_t op = next_tok(vm)->kind;
        cval_t r = eval_shift(vm);
        double a = as_dbl(l), b = as_dbl(r);
        int res = 0;
        if (op == TOK_LT) res = (a < b);
        else if (op == TOK_LE) res = (a <= b);
        else if (op == TOK_GT) res = (a > b);
        else res = (a >= b);
        l = val_int(res);
    }
    return l;
}

static cval_t eval_eq(cvm_t *vm) {
    cval_t l = eval_rel(vm);
    while (!vm->has_err && (peek(vm)->kind == TOK_EQ || peek(vm)->kind == TOK_NEQ)) {
        tok_kind_t op = next_tok(vm)->kind;
        cval_t r = eval_rel(vm);
        int eq = (l.type == VTYPE_DBL || r.type == VTYPE_DBL)
                 ? (as_dbl(l) == as_dbl(r)) : (as_int(l) == as_int(r));
        l = val_int(op == TOK_EQ ? eq : !eq);
    }
    return l;
}

static cval_t eval_bitand(cvm_t *vm) {
    cval_t l = eval_eq(vm);
    while (!vm->has_err && accept(vm, TOK_AMP)) {
        cval_t r = eval_eq(vm);
        l = val_int(as_int(l) & as_int(r));
    }
    return l;
}

static cval_t eval_bitxor(cvm_t *vm) {
    cval_t l = eval_bitand(vm);
    while (!vm->has_err && accept(vm, TOK_CARET)) {
        cval_t r = eval_bitand(vm);
        l = val_int(as_int(l) ^ as_int(r));
    }
    return l;
}

static cval_t eval_bitor(cvm_t *vm) {
    cval_t l = eval_bitxor(vm);
    while (!vm->has_err && accept(vm, TOK_PIPE)) {
        cval_t r = eval_bitxor(vm);
        l = val_int(as_int(l) | as_int(r));
    }
    return l;
}

static cval_t eval_andand(cvm_t *vm) {
    cval_t l = eval_bitor(vm);
    while (!vm->has_err && accept(vm, TOK_ANDAND)) {
        cval_t r = eval_bitor(vm);
        l = val_int(is_truthy(l) && is_truthy(r));
    }
    return l;
}

static cval_t eval_oror(cvm_t *vm) {
    cval_t l = eval_andand(vm);
    while (!vm->has_err && accept(vm, TOK_OROR)) {
        cval_t r = eval_andand(vm);
        l = val_int(is_truthy(l) || is_truthy(r));
    }
    return l;
}

static cval_t eval_expr(cvm_t *vm) {
    cval_t cond = eval_oror(vm);
    if (!vm->has_err && accept(vm, TOK_QMARK)) {
        cval_t tval = eval_expr(vm);
        expect(vm, TOK_COLON, "Esperado ':' no operador ternário.");
        cval_t fval = eval_expr(vm);
        return is_truthy(cond) ? tval : fval;
    }
    return cond;
}

/* ---- Statement Skipping (for false if-branches & loop body skipping) ---- */

static void skip_balanced(cvm_t *vm, tok_kind_t open_k, tok_kind_t close_k) {
    if (!accept(vm, open_k)) return;
    int depth = 1;
    while (depth > 0 && peek(vm)->kind != TOK_EOF) {
        tok_kind_t k = next_tok(vm)->kind;
        if (k == open_k) depth++;
        else if (k == close_k) depth--;
    }
}

static void skip_stmt(cvm_t *vm) {
    if (peek(vm)->kind == TOK_LBRACE) {
        skip_balanced(vm, TOK_LBRACE, TOK_RBRACE);
        return;
    }
    if (accept(vm, TOK_KW_IF)) {
        skip_balanced(vm, TOK_LPAREN, TOK_RPAREN);
        skip_stmt(vm);
        if (accept(vm, TOK_KW_ELSE)) skip_stmt(vm);
        return;
    }
    if (accept(vm, TOK_KW_WHILE) || accept(vm, TOK_KW_FOR)) {
        skip_balanced(vm, TOK_LPAREN, TOK_RPAREN);
        skip_stmt(vm);
        return;
    }
    while (peek(vm)->kind != TOK_SEMI && peek(vm)->kind != TOK_EOF) {
        if (peek(vm)->kind == TOK_LBRACE) skip_balanced(vm, TOK_LBRACE, TOK_RBRACE);
        else vm->pos++;
    }
    accept(vm, TOK_SEMI);
}

/* ---- Declaration & Statement Execution ---- */

static val_type_t parse_decl_type(cvm_t *vm) {
    val_type_t t = VTYPE_INT;
    int saw_char = 0;
    int saw_star = 0;
    while (is_type_tok(peek(vm)->kind)) {
        tok_kind_t k = next_tok(vm)->kind;
        if (k == TOK_KW_DOUBLE || k == TOK_KW_FLOAT) t = VTYPE_DBL;
        else if (k == TOK_KW_CHAR) saw_char = 1;
    }
    while (accept(vm, TOK_STAR)) saw_star = 1;
    if (saw_char && saw_star) t = VTYPE_STR;
    return t;
}

static void exec_var_decl(cvm_t *vm, int consume_semi) {
    val_type_t base_t = parse_decl_type(vm);
    for (;;) {
        val_type_t vt = base_t;
        if (accept(vm, TOK_STAR) && base_t == VTYPE_INT) vt = VTYPE_STR;
        if (peek(vm)->kind != TOK_ID) {
            vm_err(vm, "Esperado nome de variável na declaração.");
            return;
        }
        char name[32];
        snprintf(name, sizeof(name), "%.31s", tok_str(vm, next_tok(vm)));

        if (accept(vm, TOK_LBRACK)) {
            uint32_t alen = 0;
            if (peek(vm)->kind != TOK_RBRACK) {
                cval_t lv = eval_expr(vm);
                int64_t n = as_int(lv);
                if (n <= 0 || n > 256) { vm_err(vm, "Tamanho de array inválido."); return; }
                alen = (uint32_t)n;
            }
            expect(vm, TOK_RBRACK, "Esperado ']' na declaração de array.");

            /* Optional initializer {1, 2, 3} */
            cval_t inits[64];
            uint32_t ninit = 0;
            if (accept(vm, TOK_ASSIGN) && accept(vm, TOK_LBRACE)) {
                while (peek(vm)->kind != TOK_RBRACE && peek(vm)->kind != TOK_EOF) {
                    cval_t iv = eval_expr(vm);
                    if (ninit < 64u) inits[ninit++] = iv;
                    if (!accept(vm, TOK_COMMA)) break;
                }
                expect(vm, TOK_RBRACE, "Esperado '}' no inicializador de array.");
                if (alen == 0u) alen = ninit;
            }
            if (alen == 0u) alen = 1u;
            cvar_t *v = declare_var(vm, name, vt, 1, alen);
            if (!v) return;
            for (uint32_t k = 0; k < ninit && k < alen; ++k) {
                vm->arr_mem[v->arr_base + k] = cast_to_type(inits[k], vt);
            }
        } else {
            cvar_t *v = declare_var(vm, name, vt, 0, 0);
            if (!v) return;
            if (accept(vm, TOK_ASSIGN)) {
                cval_t iv = eval_expr(vm);
                v->val = cast_to_type(iv, vt);
            }
        }

        if (!accept(vm, TOK_COMMA)) break;
    }
    if (consume_semi) expect(vm, TOK_SEMI, "Esperado ';' após declaração.");
}

static void exec_stmt(cvm_t *vm) {
    if (!vm_tick(vm) || vm->returning || vm->breaking || vm->continuing) return;

    /* Block { ... } */
    if (accept(vm, TOK_LBRACE)) {
        uint32_t saved_nvars = vm->nvars;
        uint32_t saved_arr = vm->arr_used;
        vm->scope_depth++;
        while (peek(vm)->kind != TOK_RBRACE && peek(vm)->kind != TOK_EOF &&
               !vm->has_err && !vm->returning && !vm->breaking && !vm->continuing) {
            exec_stmt(vm);
        }
        /* Advance to matching '}' if exited early via return/break/continue */
        if (peek(vm)->kind != TOK_RBRACE) {
            int depth = 1;
            while (depth > 0 && peek(vm)->kind != TOK_EOF) {
                tok_kind_t k = next_tok(vm)->kind;
                if (k == TOK_LBRACE) depth++;
                else if (k == TOK_RBRACE) depth--;
            }
        } else {
            vm->pos++;
        }
        vm->scope_depth--;
        vm->nvars = saved_nvars;
        vm->arr_used = saved_arr;
        return;
    }

    if (accept(vm, TOK_SEMI)) return;

    if (accept(vm, TOK_KW_RETURN)) {
        if (peek(vm)->kind != TOK_SEMI) vm->ret_val = eval_expr(vm);
        else vm->ret_val = val_int(0);
        accept(vm, TOK_SEMI);
        vm->returning = 1;
        return;
    }
    if (accept(vm, TOK_KW_BREAK)) { accept(vm, TOK_SEMI); vm->breaking = 1; return; }
    if (accept(vm, TOK_KW_CONTINUE)) { accept(vm, TOK_SEMI); vm->continuing = 1; return; }

    /* if (cond) stmt [else stmt] */
    if (accept(vm, TOK_KW_IF)) {
        expect(vm, TOK_LPAREN, "Esperado '(' após if.");
        cval_t cond = eval_expr(vm);
        expect(vm, TOK_RPAREN, "Esperado ')' no if.");
        if (is_truthy(cond)) {
            exec_stmt(vm);
            if (!vm->has_err && !vm->returning && !vm->breaking && !vm->continuing && accept(vm, TOK_KW_ELSE)) {
                skip_stmt(vm);
            }
        } else {
            skip_stmt(vm);
            if (!vm->has_err && accept(vm, TOK_KW_ELSE)) {
                exec_stmt(vm);
            }
        }
        return;
    }

    /* while (cond) stmt */
    if (accept(vm, TOK_KW_WHILE)) {
        expect(vm, TOK_LPAREN, "Esperado '(' após while.");
        uint32_t cond_pos = vm->pos;
        skip_balanced(vm, TOK_LPAREN, TOK_RPAREN); /* No-op since '(' already consumed: find matching ')' */
        vm->pos = cond_pos;
        /* Locate body start */
        int pdepth = 1;
        while (pdepth > 0 && peek(vm)->kind != TOK_EOF) {
            tok_kind_t k = next_tok(vm)->kind;
            if (k == TOK_LPAREN) pdepth++;
            else if (k == TOK_RPAREN) pdepth--;
        }
        uint32_t body_pos = vm->pos;
        skip_stmt(vm);
        uint32_t after_pos = vm->pos;

        while (!vm->has_err && !vm->returning) {
            if (!vm_tick(vm)) break;
            vm->pos = cond_pos;
            cval_t cond = eval_expr(vm);
            if (vm->has_err || !is_truthy(cond)) break;
            vm->pos = body_pos;
            exec_stmt(vm);
            if (vm->breaking) { vm->breaking = 0; break; }
            if (vm->continuing) { vm->continuing = 0; }
        }
        if (!vm->returning) vm->pos = after_pos;
        return;
    }

    /* for (init; cond; step) stmt */
    if (accept(vm, TOK_KW_FOR)) {
        expect(vm, TOK_LPAREN, "Esperado '(' após for.");
        uint32_t saved_nvars = vm->nvars;
        uint32_t saved_arr = vm->arr_used;
        vm->scope_depth++;

        /* 1. Init */
        if (peek(vm)->kind != TOK_SEMI) {
            if (is_type_tok(peek(vm)->kind)) exec_var_decl(vm, 0);
            else (void)eval_expr(vm);
        }
        expect(vm, TOK_SEMI, "Esperado ';' após inicialização do for.");

        /* 2. Record cond, step, body, after positions */
        uint32_t cond_pos = vm->pos;
        int has_cond = (peek(vm)->kind != TOK_SEMI);
        while (peek(vm)->kind != TOK_SEMI && peek(vm)->kind != TOK_EOF) vm->pos++;
        expect(vm, TOK_SEMI, "Esperado ';' após condição do for.");

        uint32_t step_pos = vm->pos;
        int has_step = (peek(vm)->kind != TOK_RPAREN);
        int pdepth = 1;
        while (pdepth > 0 && peek(vm)->kind != TOK_EOF) {
            tok_kind_t k = next_tok(vm)->kind;
            if (k == TOK_LPAREN) pdepth++;
            else if (k == TOK_RPAREN) pdepth--;
        }
        uint32_t body_pos = vm->pos;
        skip_stmt(vm);
        uint32_t after_pos = vm->pos;

        while (!vm->has_err && !vm->returning) {
            if (!vm_tick(vm)) break;
            if (has_cond) {
                vm->pos = cond_pos;
                cval_t cond = eval_expr(vm);
                if (vm->has_err || !is_truthy(cond)) break;
            }
            vm->pos = body_pos;
            exec_stmt(vm);
            if (vm->breaking) { vm->breaking = 0; break; }
            if (vm->continuing) { vm->continuing = 0; }
            if (vm->returning || vm->has_err) break;
            if (has_step) {
                vm->pos = step_pos;
                (void)eval_expr(vm);
            }
        }

        vm->scope_depth--;
        vm->nvars = saved_nvars;
        vm->arr_used = saved_arr;
        if (!vm->returning) vm->pos = after_pos;
        return;
    }

    /* Local variable declaration */
    if (is_type_tok(peek(vm)->kind)) {
        exec_var_decl(vm, 1);
        return;
    }

    /* Expression statement */
    (void)eval_expr(vm);
    expect(vm, TOK_SEMI, "Esperado ';' ao final da instrução C.");
}

/* ---- Top-Level Scanner (registers functions and executes main() or top-level statements) ---- */

static int parse_top_level(cvm_t *vm) {
    vm->pos = 0;
    int has_top_stmts = 0;
    uint32_t first_top_pos = 0;

    while (peek(vm)->kind != TOK_EOF && !vm->has_err) {
        /* Check if this looks like a function definition: <type> <name> '(' ... ')' '{' */
        if (is_type_tok(peek(vm)->kind)) {
            uint32_t save = vm->pos;
            (void)parse_decl_type(vm);
            if (peek(vm)->kind == TOK_ID && peek_at(vm, 1u)->kind == TOK_LPAREN) {
                char fname[32];
                snprintf(fname, sizeof(fname), "%.31s", tok_str(vm, next_tok(vm)));
                accept(vm, TOK_LPAREN);

                cfunc_t fn;
                memset(&fn, 0, sizeof(fn));
                snprintf(fn.name, sizeof(fn.name), "%.31s", fname);

                if (peek(vm)->kind != TOK_RPAREN) {
                    if (peek(vm)->kind == TOK_KW_VOID && peek_at(vm, 1u)->kind == TOK_RPAREN) {
                        vm->pos++;
                    } else {
                        for (;;) {
                            val_type_t pt = parse_decl_type(vm);
                            if (peek(vm)->kind == TOK_ID) {
                                const char *pn = tok_str(vm, next_tok(vm));
                                /* Ignore [] on char *argv[] */
                                if (accept(vm, TOK_LBRACK)) accept(vm, TOK_RBRACK);
                                if (fn.param_count < 8u) {
                                    snprintf(fn.params[fn.param_count], sizeof(fn.params[0]), "%.31s", pn);
                                    fn.param_types[fn.param_count] = pt;
                                    fn.param_count++;
                                }
                            }
                            if (!accept(vm, TOK_COMMA)) break;
                        }
                    }
                }
                expect(vm, TOK_RPAREN, "Esperado ')' na assinatura da função.");
                if (peek(vm)->kind == TOK_LBRACE) {
                    fn.body_tok = vm->pos;
                    if (vm->nfuncs < CVM_MAX_FUNCS) {
                        vm->funcs[vm->nfuncs++] = fn;
                    }
                    skip_balanced(vm, TOK_LBRACE, TOK_RBRACE);
                    continue;
                } else {
                    /* Prototype like `int foo(int x);` */
                    accept(vm, TOK_SEMI);
                    continue;
                }
            }
            /* Global variable declaration */
            vm->pos = save;
            exec_var_decl(vm, 1);
            continue;
        }

        /* Bare snippet without main(), e.g. `printf("oi\n");` */
        if (!has_top_stmts) {
            has_top_stmts = 1;
            first_top_pos = vm->pos;
        }
        exec_stmt(vm);
    }

    if (vm->has_err) return 0;

    cfunc_t *main_fn = find_func(vm, "main");
    if (main_fn) {
        cval_t rv = call_function(vm, "main", NULL, 0u);
        vm->ret_val = rv;
        return !vm->has_err;
    }

    (void)first_top_pos;
    return has_top_stmts && !vm->has_err;
}

/* ---- Public API ---- */

int qi_cvm_looks_like_c(const char *text) {
    if (!text) return 0;
    if (strstr(text, "printf(") != NULL || strstr(text, "printf (") != NULL) return 1;
    if (strstr(text, "int main(") != NULL || strstr(text, "int main (") != NULL) return 1;
    if (strstr(text, "void main(") != NULL || strstr(text, "#include") != NULL) return 1;
    if (strstr(text, "puts(") != NULL && strchr(text, ';') != NULL) return 1;
    return 0;
}

int qi_cvm_run(const char *source, qi_cvm_result_t *res) {
    if (!res) return 0;
    memset(res, 0, sizeof(*res));
    if (!source || !source[0]) {
        snprintf(res->error_msg, sizeof(res->error_msg), "Código C vazio.");
        return 0;
    }

    /* Strip optional natural-language prefixes like "rodar c:" / "executar c:" / "c:" or markdown ```c */
    const char *p = source;
    while (*p && isspace((unsigned char)*p)) p++;
    static const char *const prefixes[] = {
        "executar c:", "rodar c:", "roda c:", "compila:", "main.c:", "c:"
    };
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        size_t pl = strlen(prefixes[i]);
        if (strncasecmp(p, prefixes[i], pl) == 0) {
            p += pl;
            while (*p && isspace((unsigned char)*p)) p++;
            break;
        }
    }
    if (strncmp(p, "```c", 4) == 0) {
        p += 4;
        while (*p && *p != '\n') p++;
    } else if (strncmp(p, "```", 3) == 0) {
        p += 3;
        while (*p && *p != '\n') p++;
    }

    char clean_src[8192];
    size_t slen = strlen(p);
    if (slen >= sizeof(clean_src)) slen = sizeof(clean_src) - 1u;
    memcpy(clean_src, p, slen);
    clean_src[slen] = '\0';
    char *fence = strstr(clean_src, "```");
    if (fence) *fence = '\0';

    cvm_t *vm = (cvm_t *)calloc(1u, sizeof(cvm_t));
    if (!vm) {
        snprintf(res->error_msg, sizeof(res->error_msg), "Sem memória para sandbox C.");
        return 0;
    }

    if (tokenize(vm, clean_src) && parse_top_level(vm)) {
        res->ok = 1;
        res->exit_code = as_int(vm->ret_val);
        res->steps = vm->steps;
        snprintf(res->stdout_buf, sizeof(res->stdout_buf), "%s", vm->out);
    } else {
        res->ok = 0;
        res->steps = vm->steps;
        snprintf(res->stdout_buf, sizeof(res->stdout_buf), "%s", vm->out);
        snprintf(res->error_msg, sizeof(res->error_msg), "%s",
                 vm->err[0] ? vm->err : "Erro ao interpretar código C.");
    }

    free(vm);
    return res->ok;
}
