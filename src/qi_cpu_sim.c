/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_cpu_sim.c — Bare-Metal Dual ARM64 + x86_64 Register-Cycle Simulator & Disassembly Analyzer
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qi_cpu_sim.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Register Name Tables ---- */

static const char *const ARM64_NAMES[32] = {
    "X0",  "X1",  "X2",  "X3",  "X4",  "X5",  "X6",  "X7",
    "X8",  "X9",  "X10", "X11", "X12", "X13", "X14", "X15",
    "X16", "X17", "X18", "X19", "X20", "X21", "X22", "X23",
    "X24", "X25", "X26", "X27", "X28", "X29", "X30", "SP"
};

static const char *const X86_NAMES[16] = {
    "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI",
    "R8",  "R9",  "R10", "R11", "R12", "R13", "R14", "R15"
};

const char *qi_sim_reg_name(qi_cpu_arch_t arch, uint32_t idx) {
    if (arch == QI_CPU_ARCH_ARM64) {
        return (idx < 32u) ? ARM64_NAMES[idx] : "?";
    }
    if (arch == QI_CPU_ARCH_X86_64) {
        return (idx < 16u) ? X86_NAMES[idx] : "?";
    }
    return "?";
}

/* ---- String & Operand Helpers ---- */

static void trim_ws(char *s) {
    size_t len = strlen(s);
    size_t start = 0;
    while (start < len && isspace((unsigned char)s[start])) start++;
    while (len > start && isspace((unsigned char)s[len - 1u])) len--;
    if (start > 0) memmove(s, s + start, len - start);
    s[len - start] = '\0';
}

static void to_lower_copy(const char *in, char *out, size_t cap) {
    size_t i = 0;
    for (; in[i] && i + 1u < cap; ++i) {
        out[i] = (char)tolower((unsigned char)in[i]);
    }
    out[i] = '\0';
}

/* Returns register index (0..31 for ARM64, 32 = XZR/WZR, -1 = not a reg). Sets *is_32bit if W-reg */
static int parse_arm64_reg(const char *tok, int *is_32bit) {
    if (!tok || !tok[0]) return -1;
    char low[32];
    to_lower_copy(tok, low, sizeof(low));
    if (is_32bit) *is_32bit = 0;

    if (strcmp(low, "sp") == 0) return 31;
    if (strcmp(low, "fp") == 0) return 29;
    if (strcmp(low, "lr") == 0) return 30;
    if (strcmp(low, "xzr") == 0) return 32;
    if (strcmp(low, "wzr") == 0) { if (is_32bit) *is_32bit = 1; return 32; }

    if ((low[0] == 'x' || low[0] == 'w') && isdigit((unsigned char)low[1])) {
        char *ep = NULL;
        long idx = strtol(low + 1, &ep, 10);
        if (ep && *ep == '\0' && idx >= 0 && idx <= 30) {
            if (is_32bit) *is_32bit = (low[0] == 'w');
            return (int)idx;
        }
    }
    return -1;
}

/* Returns x86_64 register index (0..15, -1 = not a reg). Sets *is_32bit if 32-bit subreg */
static int parse_x86_reg(const char *tok, int *is_32bit) {
    if (!tok || !tok[0]) return -1;
    char low[32];
    to_lower_copy(tok, low, sizeof(low));
    if (is_32bit) *is_32bit = 0;

    static const struct { const char *n; int idx; int b32; } map[] = {
        {"rax", 0, 0}, {"eax", 0, 1}, {"ax", 0, 1}, {"al", 0, 1},
        {"rcx", 1, 0}, {"ecx", 1, 1}, {"cx", 1, 1}, {"cl", 1, 1},
        {"rdx", 2, 0}, {"edx", 2, 1}, {"dx", 2, 1}, {"dl", 2, 1},
        {"rbx", 3, 0}, {"ebx", 3, 1}, {"bx", 3, 1}, {"bl", 3, 1},
        {"rsp", 4, 0}, {"esp", 4, 1},
        {"rbp", 5, 0}, {"ebp", 5, 1},
        {"rsi", 6, 0}, {"esi", 6, 1},
        {"rdi", 7, 0}, {"edi", 7, 1},
        {"r8",  8, 0}, {"r8d",  8, 1}, {"r9",  9, 0}, {"r9d",  9, 1},
        {"r10", 10, 0}, {"r10d", 10, 1}, {"r11", 11, 0}, {"r11d", 11, 1},
        {"r12", 12, 0}, {"r12d", 12, 1}, {"r13", 13, 0}, {"r13d", 13, 1},
        {"r14", 14, 0}, {"r14d", 14, 1}, {"r15", 15, 0}, {"r15d", 15, 1}
    };
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); ++i) {
        if (strcmp(low, map[i].n) == 0) {
            if (is_32bit) *is_32bit = map[i].b32;
            return map[i].idx;
        }
    }
    return -1;
}

static int parse_imm64(const char *tok, uint64_t *out) {
    if (!tok || !tok[0]) return 0;
    const char *p = tok;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '#' || *p == '$') p++;
    if (!*p) return 0;

    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    else if (*p == '+') { p++; }
    if (!isdigit((unsigned char)*p)) return 0;

    /* Support 0x..., 0b..., trailing 'h', or decimal */
    size_t len = strlen(p);
    int base = 10;
    char buf[64];
    if (len >= sizeof(buf)) return 0;
    memcpy(buf, p, len + 1u);

    if (len > 2u && buf[0] == '0' && (buf[1] == 'x' || buf[1] == 'X')) {
        base = 16;
    } else if (len > 2u && buf[0] == '0' && (buf[1] == 'b' || buf[1] == 'B')) {
        uint64_t v = 0;
        for (size_t i = 2u; i < len; ++i) {
            if (buf[i] != '0' && buf[i] != '1') return 0;
            v = (v << 1) | (uint64_t)(buf[i] - '0');
        }
        *out = neg ? (uint64_t)(-(int64_t)v) : v;
        return 1;
    } else if (len > 1u && (buf[len - 1u] == 'h' || buf[len - 1u] == 'H')) {
        buf[len - 1u] = '\0';
        base = 16;
    }

    char *ep = NULL;
    unsigned long long v = strtoull(buf, &ep, base);
    if (!ep || *ep != '\0') return 0;
    *out = neg ? (uint64_t)(-(int64_t)v) : (uint64_t)v;
    return 1;
}

/* ---- Initialization & State Access ---- */

void qi_sim_init(qi_cpu_sim_t *sim, qi_cpu_arch_t arch) {
    if (!sim) return;
    memset(sim, 0, sizeof(*sim));
    sim->arch = (arch == QI_CPU_ARCH_X86_64) ? QI_CPU_ARCH_X86_64 : QI_CPU_ARCH_ARM64;
    sim->reg_count = (sim->arch == QI_CPU_ARCH_ARM64) ? 32u : 16u;
    sim->pc = 0x1000ULL;

    if (sim->arch == QI_CPU_ARCH_ARM64) {
        sim->regs[31] = QI_SIM_INIT_SP;
        sim->init_regs[31] = QI_SIM_INIT_SP;
    } else {
        sim->regs[4] = QI_SIM_INIT_SP; /* RSP */
        sim->init_regs[4] = QI_SIM_INIT_SP;
        sim->regs[5] = QI_SIM_INIT_SP; /* RBP */
        sim->init_regs[5] = QI_SIM_INIT_SP;
    }

    for (uint32_t i = 0; i < sim->reg_count; ++i) {
        snprintf(sim->sym[i], sizeof(sim->sym[i]), "%s", qi_sim_reg_name(sim->arch, i));
    }
}

int qi_sim_set_reg(qi_cpu_sim_t *sim, const char *reg_name, uint64_t value) {
    if (!sim || !reg_name) return 0;
    int b32 = 0;
    int idx = (sim->arch == QI_CPU_ARCH_ARM64)
              ? parse_arm64_reg(reg_name, &b32)
              : parse_x86_reg(reg_name, &b32);
    if (idx < 0 || (uint32_t)idx >= sim->reg_count) return 0;
    if (b32) value &= 0xFFFFFFFFULL;
    sim->regs[idx] = value;
    if (sim->total_cycles == 0u) {
        sim->init_regs[idx] = value;
    }
    return 1;
}

int qi_sim_get_reg(const qi_cpu_sim_t *sim, const char *reg_name, uint64_t *out_val) {
    if (!sim || !reg_name || !out_val) return 0;
    int b32 = 0;
    int idx = (sim->arch == QI_CPU_ARCH_ARM64)
              ? parse_arm64_reg(reg_name, &b32)
              : parse_x86_reg(reg_name, &b32);
    if (idx == 32 && sim->arch == QI_CPU_ARCH_ARM64) {
        *out_val = 0ULL;
        return 1;
    }
    if (idx < 0 || (uint32_t)idx >= sim->reg_count) return 0;
    *out_val = b32 ? (sim->regs[idx] & 0xFFFFFFFFULL) : sim->regs[idx];
    return 1;
}

qi_cpu_arch_t qi_sim_detect_arch(const char *asm_text) {
    if (!asm_text) return QI_CPU_ARCH_ARM64;
    char low[2048];
    to_lower_copy(asm_text, low, sizeof(low));

    int arm_score = 0;
    int x86_score = 0;

    static const char *const arm_hints[] = {
        "x0", "x1", "x2", "x8", "x9", "x10", "x29", "x30", "w0", "w8", "w10", "xzr", "wzr",
        "ldp", "stp", "ldr", "str", "bic", "eor", "orr", "sxtw", "uxtw", "lsl #", "lsr #", "adrp"
    };
    static const char *const x86_hints[] = {
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "eax", "ebx", "ecx", "edx",
        "lea", "andn", "xor", "shl", "shr", "sar", "imul", "push", "pop", "rflags", "xmm", "ymm"
    };

    for (size_t i = 0; i < sizeof(arm_hints) / sizeof(arm_hints[0]); ++i) {
        if (strstr(low, arm_hints[i]) != NULL) arm_score++;
    }
    for (size_t i = 0; i < sizeof(x86_hints) / sizeof(x86_hints[0]); ++i) {
        if (strstr(low, x86_hints[i]) != NULL) x86_score++;
    }
    return (x86_score > arm_score) ? QI_CPU_ARCH_X86_64 : QI_CPU_ARCH_ARM64;
}

/* ---- Register Read/Write Accounting + RAM Sandbox ---- */

static uint64_t read_reg(qi_cpu_sim_t *sim, qi_reg_trace_row_t *row, int idx, int is_32bit) {
    if (sim->arch == QI_CPU_ARCH_ARM64 && idx == 32) return 0ULL; /* XZR/WZR */
    if (idx < 0 || (uint32_t)idx >= sim->reg_count) return 0ULL;
    uint32_t bit = (1u << (uint32_t)idx);
    row->read_mask |= bit;
    if ((sim->ever_written_mask & bit) == 0u) {
        sim->input_reg_mask |= bit;
    }
    sim->ever_read_mask |= bit;
    return is_32bit ? (sim->regs[idx] & 0xFFFFFFFFULL) : sim->regs[idx];
}

static void write_reg(qi_cpu_sim_t *sim, qi_reg_trace_row_t *row, int idx, uint64_t val, int is_32bit) {
    if (sim->arch == QI_CPU_ARCH_ARM64 && idx == 32) return; /* Writes to XZR discarded */
    if (idx < 0 || (uint32_t)idx >= sim->reg_count) return;
    if (is_32bit) val &= 0xFFFFFFFFULL;
    uint32_t bit = (1u << (uint32_t)idx);
    sim->regs[idx] = val;
    row->write_mask |= bit;
    sim->ever_written_mask |= bit;
}

static const char *reg_sym(const qi_cpu_sim_t *sim, int idx) {
    if (sim->arch == QI_CPU_ARCH_ARM64 && idx == 32) return "0";
    if (idx < 0 || (uint32_t)idx >= sim->reg_count) return "?";
    return sim->sym[idx];
}

static void set_sym(qi_cpu_sim_t *sim, int idx, const char *expr) {
    if (sim->arch == QI_CPU_ARCH_ARM64 && idx == 32) return;
    if (idx < 0 || (uint32_t)idx >= sim->reg_count) return;
    snprintf(sim->sym[idx], sizeof(sim->sym[idx]), "%.95s", expr);
}

static void ram_write64(qi_cpu_sim_t *sim, uint64_t addr, uint64_t val) {
    uint64_t off = addr & (QI_SIM_RAM_BYTES - 1u);
    if (off + 8u <= QI_SIM_RAM_BYTES) {
        memcpy(sim->ram + off, &val, 8u);
    }
}

static uint64_t ram_read64(const qi_cpu_sim_t *sim, uint64_t addr) {
    uint64_t off = addr & (QI_SIM_RAM_BYTES - 1u);
    uint64_t val = 0;
    if (off + 8u <= QI_SIM_RAM_BYTES) {
        memcpy(&val, sim->ram + off, 8u);
    }
    return val;
}

/* ---- Flags Computation (Real Hardware Overflow/Carry/Zero/Negative) ---- */

static void update_arm64_add_flags(qi_cpu_sim_t *sim, uint64_t a, uint64_t b, uint64_t res, int is_sub) {
    uint64_t f = 0;
    if (res & (1ULL << 63)) f |= QI_ARM64_FLAG_N;
    if (res == 0ULL) f |= QI_ARM64_FLAG_Z;
    if (!is_sub) {
        if (res < a) f |= QI_ARM64_FLAG_C;
        if (((~(a ^ b)) & (a ^ res)) & (1ULL << 63)) f |= QI_ARM64_FLAG_V;
    } else {
        if (a >= b) f |= QI_ARM64_FLAG_C; /* ARM64 SUB carry = NOT borrow */
        if (((a ^ b) & (a ^ res)) & (1ULL << 63)) f |= QI_ARM64_FLAG_V;
    }
    sim->flags = f;
}

static void update_x86_flags(qi_cpu_sim_t *sim, uint64_t a, uint64_t b, uint64_t res, int kind) {
    /* kind: 0 = add, 1 = sub/cmp, 2 = logic (CF=OF=0) */
    uint64_t f = 0;
    if (res == 0ULL) f |= QI_X86_FLAG_ZF;
    if (res & (1ULL << 63)) f |= QI_X86_FLAG_SF;
    /* Even parity of low byte */
    unsigned byte = (unsigned)(res & 0xFFu);
    unsigned ones = 0;
    for (int k = 0; k < 8; ++k) ones += (byte >> k) & 1u;
    if ((ones & 1u) == 0u) f |= QI_X86_FLAG_PF;

    if (kind == 0) {
        if (res < a) f |= QI_X86_FLAG_CF;
        if (((~(a ^ b)) & (a ^ res)) & (1ULL << 63)) f |= QI_X86_FLAG_OF;
    } else if (kind == 1) {
        if (a < b) f |= QI_X86_FLAG_CF; /* x86 SUB CF = borrow */
        if (((a ^ b) & (a ^ res)) & (1ULL << 63)) f |= QI_X86_FLAG_OF;
    }
    sim->flags = f;
}

/* ---- Algebraic Symbolic Simplifier (recognizes 0-MUL shift idioms: x + (x<<1) -> 3*x, etc.) ---- */

static void simplify_shift_add(const char *lhs, const char *rhs, uint64_t sh, char *out, size_t cap) {
    if (sh == 0u && strcmp(lhs, rhs) == 0) {
        snprintf(out, cap, "2 * %.80s", lhs);
        return;
    }
    if (strcmp(lhs, rhs) == 0 && sh >= 1u && sh <= 6u) {
        uint64_t factor = 1ULL + (1ULL << sh);
        snprintf(out, cap, "%llu * %.80s", (unsigned long long)factor, lhs);
        return;
    }
    if (sh == 0u) {
        snprintf(out, cap, "(%.40s + %.40s)", lhs, rhs);
    } else {
        snprintf(out, cap, "(%.36s + (%.36s << %llu))", lhs, rhs, (unsigned long long)sh);
    }
}

/* ---- Line Preprocessing (handles both clean ASM and raw llvm-objdump lines) ---- */

static int strip_objdump_prefix(const char *line, uint64_t *out_pc, char *clean_insn, size_t cap) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%.255s", line);

    /* Strip comments: // ... or ; ... or # ... only when standalone comment (careful: ARM64 uses #imm!) */
    char *c1 = strstr(buf, "//");
    if (c1) *c1 = '\0';
    trim_ws(buf);
    if (buf[0] == '\0' || buf[0] == ';') return 0;

    /* Skip objdump headers/labels like "000000000000e400 <func>:" or "Disassembly of..." */
    if (strstr(buf, "Disassembly of") || strstr(buf, "file format") ||
        (buf[strlen(buf) - 1u] == ':' && strchr(buf, '<') != NULL)) {
        return 0;
    }
    /* Skip plain labels like "loop:" */
    if (buf[strlen(buf) - 1u] == ':' && strchr(buf, ' ') == NULL && strchr(buf, '\t') == NULL) {
        return 0;
    }

    /* Check for objdump address prefix: "<hex_addr>: <hex_bytes> <mnemonic...>" */
    char *p = buf;
    char *colon = strchr(p, ':');
    if (colon && colon > p && (size_t)(colon - p) <= 16u) {
        int all_hex = 1;
        for (char *h = p; h < colon; ++h) {
            if (!isxdigit((unsigned char)*h)) { all_hex = 0; break; }
        }
        if (all_hex) {
            *colon = '\0';
            if (out_pc) *out_pc = strtoull(p, NULL, 16);
            p = colon + 1;
            while (*p && isspace((unsigned char)*p)) p++;

            /* Skip objdump machine-code hex column:
             *   ARM64: single 8-hex-digit word "8b2ac529"
             *   x86_64: one or more 2-hex-digit bytes "48 8d 04 7f"
             */
            for (;;) {
                char *q = p;
                size_t hex_run = 0;
                while (*q && isxdigit((unsigned char)*q)) { hex_run++; q++; }
                if ((hex_run == 8u || hex_run == 2u) && (*q == ' ' || *q == '\t')) {
                    /* Avoid eating mnemonic "add" (3 chars) — hex_run is strictly 2 or 8! */
                    p = q;
                    while (*p && isspace((unsigned char)*p)) p++;
                    if (hex_run == 8u) break; /* ARM64 fixed 32-bit opcode */
                } else {
                    break;
                }
            }
        }
    }

    /* Normalize tabs/multiple spaces to single spaces */
    size_t w = 0;
    int prev_ws = 0;
    while (*p && w + 1u < cap) {
        if (isspace((unsigned char)*p)) {
            if (!prev_ws && w > 0) clean_insn[w++] = ' ';
            prev_ws = 1;
        } else {
            clean_insn[w++] = *p;
            prev_ws = 0;
        }
        p++;
    }
    while (w > 0 && clean_insn[w - 1u] == ' ') w--;
    clean_insn[w] = '\0';
    return (w > 0);
}

/* Split comma-separated operands while respecting [...] brackets */
static int split_operands(const char *ops_str, char ops[][64], int max_ops) {
    int count = 0;
    int bracket = 0;
    const char *p = ops_str;
    while (*p && isspace((unsigned char)*p)) p++;
    if (!*p) return 0;

    const char *start = p;
    while (count < max_ops) {
        if (*p == '[') bracket++;
        else if (*p == ']' && bracket > 0) bracket--;

        if ((*p == ',' && bracket == 0) || *p == '\0') {
            size_t len = (size_t)(p - start);
            if (len >= 64u) len = 63u;
            memcpy(ops[count], start, len);
            ops[count][len] = '\0';
            trim_ws(ops[count]);
            if (ops[count][0] != '\0') count++;
            if (*p == '\0') break;
            p++;
            start = p;
            continue;
        }
        p++;
    }
    return count;
}

/* ---- ARM64 Instruction Execution ---- */

static int exec_arm64(qi_cpu_sim_t *sim, qi_reg_trace_row_t *row, const char *mnem, char ops[][64], int nops) {
    /* Helper to decode operand #k (register or immediate) */
    int d32 = 0, a32 = 0, b32 = 0;

    if (strcmp(mnem, "nop") == 0 || strcmp(mnem, "yield") == 0) {
        snprintf(row->sym_effect, sizeof(row->sym_effect), "NOP (sem alteração de registradores)");
        return 1;
    }
    if (strcmp(mnem, "ret") == 0) {
        row->is_ret = 1;
        read_reg(sim, row, 0, 0); /* Return value in X0 per AAPCS64 */
        snprintf(row->sym_effect, sizeof(row->sym_effect), "return %.90s", reg_sym(sim, 0));
        return 1;
    }
    if (mnem[0] == 'b' && (mnem[1] == '\0' || mnem[1] == '.' || strcmp(mnem, "bl") == 0 ||
                           strcmp(mnem, "cbz") == 0 || strcmp(mnem, "cbnz") == 0)) {
        row->is_branch = 1;
        snprintf(row->sym_effect, sizeof(row->sym_effect), "branch %.64s", nops > 0 ? ops[0] : "");
        return 1;
    }

    /* MOV / MOVZ / MVN / SXTW */
    if ((strcmp(mnem, "mov") == 0 || strcmp(mnem, "movz") == 0 || strcmp(mnem, "mvn") == 0 ||
         strcmp(mnem, "sxtw") == 0) && nops >= 2) {
        int rd = parse_arm64_reg(ops[0], &d32);
        if (rd < 0) return 0;
        int rn = parse_arm64_reg(ops[1], &a32);
        uint64_t val = 0;
        char sbuf[96];
        if (rn >= 0) {
            val = read_reg(sim, row, rn, a32);
            if (strcmp(mnem, "sxtw") == 0) {
                val = (uint64_t)(int64_t)(int32_t)(uint32_t)val;
                snprintf(sbuf, sizeof(sbuf), "%.88s", reg_sym(sim, rn));
            } else if (strcmp(mnem, "mvn") == 0) {
                val = ~val;
                snprintf(sbuf, sizeof(sbuf), "~(%.80s)", reg_sym(sim, rn));
            } else {
                snprintf(sbuf, sizeof(sbuf), "%.88s", reg_sym(sim, rn));
            }
        } else if (parse_imm64(ops[1], &val)) {
            if (strcmp(mnem, "mvn") == 0) val = ~val;
            snprintf(sbuf, sizeof(sbuf), "%lld", (long long)val);
        } else {
            return 0;
        }
        write_reg(sim, row, rd, val, d32);
        set_sym(sim, rd, sbuf);
        snprintf(row->sym_effect, sizeof(row->sym_effect), "%s = %.90s", qi_sim_reg_name(QI_CPU_ARCH_ARM64, (uint32_t)rd), sbuf);
        return 1;
    }

    /* CMP rn, rm/#imm */
    if (strcmp(mnem, "cmp") == 0 && nops >= 2) {
        int rn = parse_arm64_reg(ops[0], &a32);
        if (rn < 0) return 0;
        uint64_t va = read_reg(sim, row, rn, a32);
        int rm = parse_arm64_reg(ops[1], &b32);
        uint64_t vb = 0;
        char rsym[64];
        if (rm >= 0) {
            vb = read_reg(sim, row, rm, b32);
            snprintf(rsym, sizeof(rsym), "%.60s", reg_sym(sim, rm));
        } else if (parse_imm64(ops[1], &vb)) {
            snprintf(rsym, sizeof(rsym), "%lld", (long long)vb);
        } else return 0;

        uint64_t res = va - vb;
        update_arm64_add_flags(sim, va, vb, res, 1);
        snprintf(row->sym_effect, sizeof(row->sym_effect), "NZCV = cmp(%.40s, %.40s)", reg_sym(sim, rn), rsym);
        return 1;
    }

    /* 3-operand ALU: ADD/ADDS/SUB/SUBS/AND/ANDS/ORR/EOR/BIC/LSL/LSR/ASR/MUL (plus optional 4th barrel shift!) */
    if (nops >= 3 &&
        (strcmp(mnem, "add") == 0 || strcmp(mnem, "adds") == 0 ||
         strcmp(mnem, "sub") == 0 || strcmp(mnem, "subs") == 0 ||
         strcmp(mnem, "and") == 0 || strcmp(mnem, "ands") == 0 ||
         strcmp(mnem, "orr") == 0 || strcmp(mnem, "eor") == 0 ||
         strcmp(mnem, "bic") == 0 || strcmp(mnem, "lsl") == 0 ||
         strcmp(mnem, "lsr") == 0 || strcmp(mnem, "asr") == 0 ||
         strcmp(mnem, "mul") == 0)) {
        int rd = parse_arm64_reg(ops[0], &d32);
        int rn = parse_arm64_reg(ops[1], &a32);
        if (rd < 0 || rn < 0) return 0;

        uint64_t va = read_reg(sim, row, rn, a32);
        char lhs_sym[96];
        snprintf(lhs_sym, sizeof(lhs_sym), "%.95s", reg_sym(sim, rn));

        int rm = parse_arm64_reg(ops[2], &b32);
        uint64_t vb = 0;
        char rhs_sym[96];
        if (rm >= 0) {
            vb = read_reg(sim, row, rm, b32);
            snprintf(rhs_sym, sizeof(rhs_sym), "%.95s", reg_sym(sim, rm));
        } else if (parse_imm64(ops[2], &vb)) {
            snprintf(rhs_sym, sizeof(rhs_sym), "%lld", (long long)vb);
        } else {
            return 0;
        }

        /* Optional 4th operand: barrel shifter (lsl #k, lsr #k, asr #k, sxtw #k, uxtw #k) */
        uint64_t barrel_sh = 0;
        int has_barrel_lsl = 0;
        if (nops >= 4) {
            char sh_low[64];
            to_lower_copy(ops[3], sh_low, sizeof(sh_low));
            char sh_op[16] = {0};
            char sh_arg[32] = {0};
            int sc = sscanf(sh_low, "%15s %31s", sh_op, sh_arg);
            if (sc >= 1) {
                uint64_t k = 0;
                if (sc >= 2) parse_imm64(sh_arg, &k);
                k &= 63u;
                if (strcmp(sh_op, "sxtw") == 0) {
                    vb = (uint64_t)(int64_t)(int32_t)(uint32_t)vb;
                    vb <<= k;
                    barrel_sh = k;
                    has_barrel_lsl = 1;
                } else if (strcmp(sh_op, "uxtw") == 0) {
                    vb = (uint64_t)(uint32_t)vb;
                    vb <<= k;
                    barrel_sh = k;
                    has_barrel_lsl = 1;
                } else if (strcmp(sh_op, "lsl") == 0) {
                    vb <<= k;
                    barrel_sh = k;
                    has_barrel_lsl = 1;
                } else if (strcmp(sh_op, "lsr") == 0) {
                    vb >>= k;
                    char tmp[96];
                    snprintf(tmp, sizeof(tmp), "(%.70s >> %llu)", rhs_sym, (unsigned long long)k);
                    snprintf(rhs_sym, sizeof(rhs_sym), "%.95s", tmp);
                } else if (strcmp(sh_op, "asr") == 0) {
                    vb = (uint64_t)((int64_t)vb >> k);
                    char tmp[96];
                    snprintf(tmp, sizeof(tmp), "(%.70s >>s %llu)", rhs_sym, (unsigned long long)k);
                    snprintf(rhs_sym, sizeof(rhs_sym), "%.95s", tmp);
                }
            }
        }

        uint64_t res = 0;
        char out_sym[96] = {0};

        if (strcmp(mnem, "add") == 0 || strcmp(mnem, "adds") == 0) {
            res = va + vb;
            if (strcmp(mnem, "adds") == 0) update_arm64_add_flags(sim, va, vb, res, 0);
            if (has_barrel_lsl) {
                simplify_shift_add(lhs_sym, rhs_sym, barrel_sh, out_sym, sizeof(out_sym));
            } else {
                simplify_shift_add(lhs_sym, rhs_sym, 0u, out_sym, sizeof(out_sym));
            }
        } else if (strcmp(mnem, "sub") == 0 || strcmp(mnem, "subs") == 0) {
            res = va - vb;
            if (strcmp(mnem, "subs") == 0) update_arm64_add_flags(sim, va, vb, res, 1);
            if (strcmp(lhs_sym, rhs_sym) == 0 && !has_barrel_lsl) snprintf(out_sym, sizeof(out_sym), "0");
            else snprintf(out_sym, sizeof(out_sym), "(%.40s - %.40s)", lhs_sym, rhs_sym);
        } else if (strcmp(mnem, "and") == 0 || strcmp(mnem, "ands") == 0) {
            res = va & vb;
            if (strcmp(mnem, "ands") == 0) update_arm64_add_flags(sim, va, vb, res, 0);
            snprintf(out_sym, sizeof(out_sym), "(%.40s & %.40s)", lhs_sym, rhs_sym);
        } else if (strcmp(mnem, "orr") == 0) {
            res = va | vb;
            snprintf(out_sym, sizeof(out_sym), "(%.40s | %.40s)", lhs_sym, rhs_sym);
        } else if (strcmp(mnem, "eor") == 0) {
            res = va ^ vb;
            if (strcmp(lhs_sym, rhs_sym) == 0) snprintf(out_sym, sizeof(out_sym), "0");
            else snprintf(out_sym, sizeof(out_sym), "(%.40s ^ %.40s)", lhs_sym, rhs_sym);
        } else if (strcmp(mnem, "bic") == 0) {
            res = va & (~vb);
            snprintf(out_sym, sizeof(out_sym), "(%.40s & ~%.40s)", lhs_sym, rhs_sym);
        } else if (strcmp(mnem, "lsl") == 0) {
            res = va << (vb & 63u);
            snprintf(out_sym, sizeof(out_sym), "(%.40s << %.40s)", lhs_sym, rhs_sym);
        } else if (strcmp(mnem, "lsr") == 0) {
            res = va >> (vb & 63u);
            snprintf(out_sym, sizeof(out_sym), "(%.40s >> %.40s)", lhs_sym, rhs_sym);
        } else if (strcmp(mnem, "asr") == 0) {
            res = (uint64_t)((int64_t)va >> (vb & 63u));
            snprintf(out_sym, sizeof(out_sym), "(%.40s >>s %.40s)", lhs_sym, rhs_sym);
        } else if (strcmp(mnem, "mul") == 0) {
            row->used_mul = 1;
            sim->mul_count++;
            res = va * vb;
            snprintf(out_sym, sizeof(out_sym), "(%.40s * %.40s)", lhs_sym, rhs_sym);
        }

        write_reg(sim, row, rd, res, d32);
        set_sym(sim, rd, out_sym);
        snprintf(row->sym_effect, sizeof(row->sym_effect), "%s = %.90s",
                 qi_sim_reg_name(QI_CPU_ARCH_ARM64, (uint32_t)rd), out_sym);
        return 1;
    }

    /* Simple RAM STR / LDR: str x0, [sp, #8]  or  ldr x1, [sp, #8] */
    if ((strcmp(mnem, "str") == 0 || strcmp(mnem, "ldr") == 0 || strcmp(mnem, "ldrsh") == 0) && nops >= 2) {
        int rt = parse_arm64_reg(ops[0], &d32);
        if (rt < 0) return 0;
        const char *lb = strchr(ops[1], '[');
        const char *rb = strchr(ops[1], ']');
        if (!lb || !rb || rb <= lb) return 0;

        char inner[64];
        size_t ilen = (size_t)(rb - lb - 1);
        if (ilen >= sizeof(inner)) ilen = sizeof(inner) - 1u;
        memcpy(inner, lb + 1, ilen);
        inner[ilen] = '\0';

        char mops[3][64];
        int nm = split_operands(inner, mops, 3);
        if (nm < 1) return 0;
        int rbase = parse_arm64_reg(mops[0], &a32);
        if (rbase < 0) return 0;
        uint64_t addr = read_reg(sim, row, rbase, 0);
        uint64_t disp = 0;
        if (nm >= 2) {
            int ridx = parse_arm64_reg(mops[1], &b32);
            if (ridx >= 0) disp = read_reg(sim, row, ridx, b32);
            else parse_imm64(mops[1], &disp);
        }
        addr += disp;
        row->used_mem = 1;
        sim->mem_count++;

        if (strcmp(mnem, "str") == 0) {
            uint64_t v = read_reg(sim, row, rt, d32);
            ram_write64(sim, addr, v);
            snprintf(row->sym_effect, sizeof(row->sym_effect), "RAM[0x%llX] = %s", (unsigned long long)addr, reg_sym(sim, rt));
        } else {
            uint64_t v = ram_read64(sim, addr);
            write_reg(sim, row, rt, v, d32);
            char sbuf[96];
            snprintf(sbuf, sizeof(sbuf), "RAM[0x%llX]", (unsigned long long)addr);
            set_sym(sim, rt, sbuf);
            snprintf(row->sym_effect, sizeof(row->sym_effect), "%s = RAM[0x%llX]", qi_sim_reg_name(QI_CPU_ARCH_ARM64, (uint32_t)rt), (unsigned long long)addr);
        }
        return 1;
    }

    /* Floating-point / NEON detection for audit tracking */
    if (mnem[0] == 'f' && (strncmp(mnem, "fmul", 4) == 0 || strncmp(mnem, "fadd", 4) == 0 ||
                           strncmp(mnem, "fsub", 4) == 0 || strncmp(mnem, "fdiv", 4) == 0)) {
        row->used_float = 1;
        sim->float_count++;
        snprintf(row->sym_effect, sizeof(row->sym_effect), "FP op %s", mnem);
        return 1;
    }

    return 0;
}

/* ---- x86_64 Instruction Execution (Intel Syntax) ---- */

/* Parse x86_64 LEA memory expression like "[rdi + rdi*2]" or "[rax + rcx*8 + 16]" */
static int eval_x86_lea(qi_cpu_sim_t *sim, qi_reg_trace_row_t *row, const char *expr,
                        uint64_t *out_val, char *out_sym, size_t sym_cap) {
    const char *lb = strchr(expr, '[');
    const char *rb = strchr(expr, ']');
    if (!lb || !rb || rb <= lb) return 0;

    char buf[96];
    size_t len = (size_t)(rb - lb - 1);
    if (len >= sizeof(buf)) len = sizeof(buf) - 1u;
    memcpy(buf, lb + 1, len);
    buf[len] = '\0';

    /* Split on '+' or '-' terms */
    uint64_t total = 0;
    int base_reg = -1, idx_reg = -1;
    uint64_t idx_scale = 1, disp = 0;
    int sign = 1;

    const char *p = buf;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '+') { sign = 1; p++; continue; }
        if (*p == '-') { sign = -1; p++; continue; }
        const char *t0 = p;
        while (*p && *p != '+' && *p != '-') p++;
        char term[48];
        size_t tl = (size_t)(p - t0);
        if (tl >= sizeof(term)) tl = sizeof(term) - 1u;
        memcpy(term, t0, tl);
        term[tl] = '\0';
        trim_ws(term);
        if (term[0] == '\0') continue;

        char *star = strchr(term, '*');
        if (star) {
            *star = '\0';
            char rpart[32], spart[32];
            snprintf(rpart, sizeof(rpart), "%.31s", term);
            snprintf(spart, sizeof(spart), "%.31s", star + 1);
            trim_ws(rpart);
            trim_ws(spart);
            int b32 = 0;
            int ri = parse_x86_reg(rpart, &b32);
            uint64_t sc = 1;
            if (ri >= 0 && parse_imm64(spart, &sc)) {
                uint64_t rv = read_reg(sim, row, ri, b32);
                total += (uint64_t)(sign * (int64_t)(rv * sc));
                idx_reg = ri;
                idx_scale = sc;
            }
        } else {
            int b32 = 0;
            int r = parse_x86_reg(term, &b32);
            uint64_t imm = 0;
            if (r >= 0) {
                uint64_t rv = read_reg(sim, row, r, b32);
                total += (uint64_t)(sign * (int64_t)rv);
                if (base_reg < 0) base_reg = r;
                else { idx_reg = r; idx_scale = 1; }
            } else if (parse_imm64(term, &imm)) {
                uint64_t d = (uint64_t)(sign * (int64_t)imm);
                total += d;
                disp += d;
            }
        }
    }

    *out_val = total;
    /* Algebraic simplification: [rdi + rdi*2] -> 3 * RDI, [rdi + rdi*8] -> 9 * RDI */
    if (base_reg >= 0 && idx_reg == base_reg && disp == 0) {
        snprintf(out_sym, sym_cap, "%llu * %.70s",
                 (unsigned long long)(1ULL + idx_scale), reg_sym(sim, base_reg));
    } else if (base_reg >= 0 && idx_reg >= 0 && disp == 0) {
        if (idx_scale > 1) {
            snprintf(out_sym, sym_cap, "(%.32s + %.32s * %llu)",
                     reg_sym(sim, base_reg), reg_sym(sim, idx_reg), (unsigned long long)idx_scale);
        } else {
            snprintf(out_sym, sym_cap, "(%.38s + %.38s)", reg_sym(sim, base_reg), reg_sym(sim, idx_reg));
        }
    } else if (base_reg >= 0 && idx_reg < 0 && disp != 0) {
        snprintf(out_sym, sym_cap, "(%.50s + %lld)", reg_sym(sim, base_reg), (long long)disp);
    } else if (base_reg < 0 && idx_reg >= 0 && disp == 0) {
        snprintf(out_sym, sym_cap, "(%.50s * %llu)", reg_sym(sim, idx_reg), (unsigned long long)idx_scale);
    } else {
        snprintf(out_sym, sym_cap, "addr(%.80s)", buf);
    }
    return 1;
}

static int exec_x86(qi_cpu_sim_t *sim, qi_reg_trace_row_t *row, const char *mnem, char ops[][64], int nops) {
    int d32 = 0, s32 = 0;

    if (strcmp(mnem, "nop") == 0 || strcmp(mnem, "pause") == 0 ||
        strcmp(mnem, "lfence") == 0 || strcmp(mnem, "sfence") == 0 || strcmp(mnem, "mfence") == 0) {
        snprintf(row->sym_effect, sizeof(row->sym_effect), "%s (barreira/hint sem alterar registradores)", mnem);
        return 1;
    }
    if (strcmp(mnem, "ret") == 0) {
        row->is_ret = 1;
        read_reg(sim, row, 0, 0); /* Return value in RAX */
        snprintf(row->sym_effect, sizeof(row->sym_effect), "return %.90s", reg_sym(sim, 0));
        return 1;
    }

    /* PUSH / POP */
    if (strcmp(mnem, "push") == 0 && nops >= 1) {
        int rs = parse_x86_reg(ops[0], &s32);
        uint64_t val = 0;
        const char *vsym = ops[0];
        if (rs >= 0) { val = read_reg(sim, row, rs, s32); vsym = reg_sym(sim, rs); }
        else if (!parse_imm64(ops[0], &val)) return 0;

        uint64_t rsp = read_reg(sim, row, 4, 0) - 8ULL;
        write_reg(sim, row, 4, rsp, 0);
        ram_write64(sim, rsp, val);
        row->used_mem = 1;
        sim->mem_count++;
        snprintf(row->sym_effect, sizeof(row->sym_effect), "RSP -= 8; RAM[0x%llX] = %.60s", (unsigned long long)rsp, vsym);
        return 1;
    }
    if (strcmp(mnem, "pop") == 0 && nops >= 1) {
        int rd = parse_x86_reg(ops[0], &d32);
        if (rd < 0) return 0;
        uint64_t rsp = read_reg(sim, row, 4, 0);
        uint64_t val = ram_read64(sim, rsp);
        write_reg(sim, row, rd, val, d32);
        write_reg(sim, row, 4, rsp + 8ULL, 0);
        row->used_mem = 1;
        sim->mem_count++;
        char sbuf[96];
        snprintf(sbuf, sizeof(sbuf), "RAM[0x%llX]", (unsigned long long)rsp);
        set_sym(sim, rd, sbuf);
        snprintf(row->sym_effect, sizeof(row->sym_effect), "%s = RAM[0x%llX]; RSP += 8", qi_sim_reg_name(QI_CPU_ARCH_X86_64, (uint32_t)rd), (unsigned long long)rsp);
        return 1;
    }

    /* LEA dst, [expr] — DOES NOT MODIFY RFLAGS! */
    if (strcmp(mnem, "lea") == 0 && nops >= 2) {
        int rd = parse_x86_reg(ops[0], &d32);
        if (rd < 0) return 0;
        uint64_t val = 0;
        char sbuf[96];
        if (!eval_x86_lea(sim, row, ops[1], &val, sbuf, sizeof(sbuf))) return 0;
        write_reg(sim, row, rd, val, d32);
        set_sym(sim, rd, sbuf);
        snprintf(row->sym_effect, sizeof(row->sym_effect), "%s = %.76s (RFLAGS inalterado)",
                 qi_sim_reg_name(QI_CPU_ARCH_X86_64, (uint32_t)rd), sbuf);
        return 1;
    }

    /* BMI1 ANDN dst, src1, src2 -> (~src1) & src2 */
    if (strcmp(mnem, "andn") == 0 && nops >= 3) {
        int rd = parse_x86_reg(ops[0], &d32);
        int r1 = parse_x86_reg(ops[1], &s32);
        int r2 = parse_x86_reg(ops[2], &s32);
        if (rd < 0 || r1 < 0 || r2 < 0) return 0;
        uint64_t v1 = read_reg(sim, row, r1, d32);
        uint64_t v2 = read_reg(sim, row, r2, d32);
        uint64_t res = (~v1) & v2;
        update_x86_flags(sim, v1, v2, res, 2);
        char sbuf[96];
        snprintf(sbuf, sizeof(sbuf), "(~%.36s & %.36s)", reg_sym(sim, r1), reg_sym(sim, r2));
        write_reg(sim, row, rd, res, d32);
        set_sym(sim, rd, sbuf);
        snprintf(row->sym_effect, sizeof(row->sym_effect), "%s = %.88s", qi_sim_reg_name(QI_CPU_ARCH_X86_64, (uint32_t)rd), sbuf);
        return 1;
    }

    /* 2-operand ALU: MOV/ADD/SUB/CMP/AND/OR/XOR/SHL/SHR/SAR/IMUL */
    if (nops >= 2 &&
        (strcmp(mnem, "mov") == 0 || strcmp(mnem, "add") == 0 || strcmp(mnem, "sub") == 0 ||
         strcmp(mnem, "cmp") == 0 || strcmp(mnem, "and") == 0 || strcmp(mnem, "or") == 0 ||
         strcmp(mnem, "xor") == 0 || strcmp(mnem, "shl") == 0 || strcmp(mnem, "sal") == 0 ||
         strcmp(mnem, "shr") == 0 || strcmp(mnem, "sar") == 0 || strcmp(mnem, "imul") == 0)) {
        int rd = parse_x86_reg(ops[0], &d32);
        if (rd < 0) return 0;

        int rs = parse_x86_reg(ops[1], &s32);
        uint64_t vs = 0;
        char rsym[96];
        if (rs >= 0) {
            vs = read_reg(sim, row, rs, s32);
            snprintf(rsym, sizeof(rsym), "%.95s", reg_sym(sim, rs));
        } else if (parse_imm64(ops[1], &vs)) {
            snprintf(rsym, sizeof(rsym), "%lld", (long long)vs);
        } else {
            return 0;
        }

        if (strcmp(mnem, "mov") == 0) {
            write_reg(sim, row, rd, vs, d32);
            set_sym(sim, rd, rsym);
            snprintf(row->sym_effect, sizeof(row->sym_effect), "%s = %.90s", qi_sim_reg_name(QI_CPU_ARCH_X86_64, (uint32_t)rd), rsym);
            return 1;
        }

        uint64_t vd = read_reg(sim, row, rd, d32);
        char lsym[96];
        snprintf(lsym, sizeof(lsym), "%.95s", reg_sym(sim, rd));

        if (strcmp(mnem, "cmp") == 0) {
            update_x86_flags(sim, vd, vs, vd - vs, 1);
            snprintf(row->sym_effect, sizeof(row->sym_effect), "RFLAGS = cmp(%.40s, %.40s)", lsym, rsym);
            return 1;
        }

        uint64_t res = 0;
        char out_sym[96] = {0};

        if (strcmp(mnem, "add") == 0) {
            res = vd + vs;
            update_x86_flags(sim, vd, vs, res, 0);
            simplify_shift_add(lsym, rsym, 0u, out_sym, sizeof(out_sym));
        } else if (strcmp(mnem, "sub") == 0) {
            res = vd - vs;
            update_x86_flags(sim, vd, vs, res, 1);
            if (rd == rs) snprintf(out_sym, sizeof(out_sym), "0");
            else snprintf(out_sym, sizeof(out_sym), "(%.40s - %.40s)", lsym, rsym);
        } else if (strcmp(mnem, "and") == 0) {
            res = vd & vs;
            update_x86_flags(sim, vd, vs, res, 2);
            snprintf(out_sym, sizeof(out_sym), "(%.40s & %.40s)", lsym, rsym);
        } else if (strcmp(mnem, "or") == 0) {
            res = vd | vs;
            update_x86_flags(sim, vd, vs, res, 2);
            snprintf(out_sym, sizeof(out_sym), "(%.40s | %.40s)", lsym, rsym);
        } else if (strcmp(mnem, "xor") == 0) {
            res = vd ^ vs;
            update_x86_flags(sim, vd, vs, res, 2);
            if (rd == rs) snprintf(out_sym, sizeof(out_sym), "0");
            else snprintf(out_sym, sizeof(out_sym), "(%.40s ^ %.40s)", lsym, rsym);
        } else if (strcmp(mnem, "shl") == 0 || strcmp(mnem, "sal") == 0) {
            res = vd << (vs & 63u);
            update_x86_flags(sim, vd, vs, res, 2);
            snprintf(out_sym, sizeof(out_sym), "(%.40s << %.40s)", lsym, rsym);
        } else if (strcmp(mnem, "shr") == 0) {
            res = vd >> (vs & 63u);
            update_x86_flags(sim, vd, vs, res, 2);
            snprintf(out_sym, sizeof(out_sym), "(%.40s >> %.40s)", lsym, rsym);
        } else if (strcmp(mnem, "sar") == 0) {
            res = (uint64_t)((int64_t)vd >> (vs & 63u));
            update_x86_flags(sim, vd, vs, res, 2);
            snprintf(out_sym, sizeof(out_sym), "(%.40s >>s %.40s)", lsym, rsym);
        } else if (strcmp(mnem, "imul") == 0) {
            row->used_mul = 1;
            sim->mul_count++;
            res = vd * vs;
            snprintf(out_sym, sizeof(out_sym), "(%.40s * %.40s)", lsym, rsym);
        }

        write_reg(sim, row, rd, res, d32);
        set_sym(sim, rd, out_sym);
        snprintf(row->sym_effect, sizeof(row->sym_effect), "%s = %.90s", qi_sim_reg_name(QI_CPU_ARCH_X86_64, (uint32_t)rd), out_sym);
        return 1;
    }

    return 0;
}

/* ---- Public Execution & Cycle-Table Recording ---- */

int qi_sim_step_line(qi_cpu_sim_t *sim, const char *line) {
    if (!sim || !line || sim->total_cycles >= QI_SIM_MAX_CYCLES) return 0;

    uint64_t parsed_pc = sim->pc;
    char clean[96];
    if (!strip_objdump_prefix(line, &parsed_pc, clean, sizeof(clean))) {
        return 0; /* Blank, label, or header */
    }

    /* Split mnemonic + operands */
    char mnem[24];
    size_t ml = 0;
    const char *p = clean;
    while (*p && !isspace((unsigned char)*p) && ml + 1u < sizeof(mnem)) {
        mnem[ml++] = (char)tolower((unsigned char)*p++);
    }
    mnem[ml] = '\0';
    while (*p && isspace((unsigned char)*p)) p++;

    char ops[5][64];
    int nops = split_operands(p, ops, 5);

    qi_reg_trace_row_t *row = &sim->table[sim->total_cycles];
    memset(row, 0, sizeof(*row));
    row->cycle = sim->total_cycles + 1u;
    row->pc = parsed_pc;
    snprintf(row->insn, sizeof(row->insn), "%.95s", clean);
    row->flags_before = sim->flags;

    int ok = (sim->arch == QI_CPU_ARCH_ARM64)
             ? exec_arm64(sim, row, mnem, ops, nops)
             : exec_x86(sim, row, mnem, ops, nops);

    if (!ok) {
        row->unknown_op = 1;
        sim->unknown_count++;
        snprintf(row->sym_effect, sizeof(row->sym_effect), "(instrução %s registrada sem modelo ALU)", mnem);
    }

    row->flags_after = sim->flags;
    memcpy(row->regs_after, sim->regs, sizeof(row->regs_after));

    sim->total_cycles++;
    sim->pc = parsed_pc + 4ULL;
    return 1;
}

int qi_sim_run(qi_cpu_sim_t *sim, const char *program_text) {
    if (!sim || !program_text) return 0;
    int ran = 0;
    const char *p = program_text;
    while (*p && sim->total_cycles < QI_SIM_MAX_CYCLES) {
        const char *sep = p;
        while (*sep && *sep != '\n' && *sep != ';') sep++;
        char line[256];
        size_t len = (size_t)(sep - p);
        if (len >= sizeof(line)) len = sizeof(line) - 1u;
        memcpy(line, p, len);
        line[len] = '\0';
        if (qi_sim_step_line(sim, line)) ran++;
        if (*sep == '\0') break;
        p = sep + 1;
    }
    return ran;
}

/* ---- Formatting the In-Memory Cycle-by-Cycle Register Table ---- */

static void format_flags(qi_cpu_arch_t arch, uint64_t f, char *out, size_t cap) {
    if (arch == QI_CPU_ARCH_ARM64) {
        snprintf(out, cap, "%c%c%c%c",
                 (f & QI_ARM64_FLAG_N) ? 'N' : '-',
                 (f & QI_ARM64_FLAG_Z) ? 'Z' : '-',
                 (f & QI_ARM64_FLAG_C) ? 'C' : '-',
                 (f & QI_ARM64_FLAG_V) ? 'V' : '-');
    } else {
        snprintf(out, cap, "%c%c%c%c%c",
                 (f & QI_X86_FLAG_OF) ? 'O' : '-',
                 (f & QI_X86_FLAG_SF) ? 'S' : '-',
                 (f & QI_X86_FLAG_ZF) ? 'Z' : '-',
                 (f & QI_X86_FLAG_PF) ? 'P' : '-',
                 (f & QI_X86_FLAG_CF) ? 'C' : '-');
    }
}

static void append_fmt(char *out, size_t out_cap, size_t *w, const char *s) {
    size_t len = strlen(s);
    if (*w + len >= out_cap) {
        if (*w + 1u < out_cap) {
            len = out_cap - 1u - *w;
        } else {
            return;
        }
    }
    memcpy(out + *w, s, len);
    *w += len;
    out[*w] = '\0';
}

size_t qi_sim_format_table(const qi_cpu_sim_t *sim, char *out, size_t out_cap) {
    if (!sim || !out || out_cap == 0) return 0;
    out[0] = '\0';
    size_t w = 0;
    char line[384];

    const char *aname = (sim->arch == QI_CPU_ARCH_ARM64) ? "ARM64 (AArch64)" : "x86_64 (AMD64)";
    snprintf(line, sizeof(line),
             "=== Tabela de Registradores por Ciclo [%s] (%u ciclos | MUL=%u | FP=%u | MEM=%u) ===\n",
             aname, sim->total_cycles, sim->mul_count, sim->float_count, sim->mem_count);
    append_fmt(out, out_cap, &w, line);

    for (uint32_t c = 0; c < sim->total_cycles; ++c) {
        const qi_reg_trace_row_t *r = &sim->table[c];
        const uint64_t *prev_regs = (c == 0u) ? sim->init_regs : sim->table[c - 1u].regs_after;

        char changes[192];
        changes[0] = '\0';
        size_t cw = 0;
        for (uint32_t reg = 0; reg < sim->reg_count; ++reg) {
            if (r->write_mask & (1u << reg)) {
                char ch[64];
                snprintf(ch, sizeof(ch), "%s%s:%llu->%llu",
                         (cw > 0) ? ", " : "",
                         qi_sim_reg_name(sim->arch, reg),
                         (unsigned long long)prev_regs[reg],
                         (unsigned long long)r->regs_after[reg]);
                append_fmt(changes, sizeof(changes), &cw, ch);
            }
        }
        if (cw == 0) snprintf(changes, sizeof(changes), "(sem escrita)");

        char flg[16];
        format_flags(sim->arch, r->flags_after, flg, sizeof(flg));

        snprintf(line, sizeof(line),
                 "C%02u | %-26.26s | %-24.24s | %s | %.80s\n",
                 r->cycle, r->insn, changes, flg, r->sym_effect);
        append_fmt(out, out_cap, &w, line);
    }

    /* Live-in inputs & final return expression */
    char ins[128] = {0};
    size_t iw = 0;
    for (uint32_t reg = 0; reg < sim->reg_count; ++reg) {
        if (sim->input_reg_mask & (1u << reg)) {
            char tok[16];
            snprintf(tok, sizeof(tok), "%s%s", (iw > 0) ? ", " : "", qi_sim_reg_name(sim->arch, reg));
            append_fmt(ins, sizeof(ins), &iw, tok);
        }
    }
    const char *ret_reg = qi_sim_reg_name(sim->arch, 0);
    snprintf(line, sizeof(line),
             "Resumo -> Entradas: [%s] | Saida %s = %llu (0x%llX) | Pseudo-C: %s = %s\n",
             iw > 0 ? ins : "nenhuma",
             ret_reg,
             (unsigned long long)sim->regs[0],
             (unsigned long long)sim->regs[0],
             ret_reg,
             sim->sym[0]);
    append_fmt(out, out_cap, &w, line);

    return w;
}

size_t qi_sim_explain_disasm(const char *disasm_text, char *out, size_t out_cap) {
    if (!disasm_text || !out || out_cap == 0) return 0;
    qi_cpu_sim_t sim;
    qi_cpu_arch_t arch = qi_sim_detect_arch(disasm_text);
    qi_sim_init(&sim, arch);
    qi_sim_run(&sim, disasm_text);
    return qi_sim_format_table(&sim, out, out_cap);
}
