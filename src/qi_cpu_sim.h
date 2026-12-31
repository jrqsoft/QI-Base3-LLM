/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_cpu_sim.h — Bare-Metal Dual ARM64 + x86_64 Register-Cycle Simulator & Disassembly Analyzer
 *
 * Step 1 of Silicon Understanding & Disassembly Reversal:
 *   - Models real ARM64 (X0..X30, SP, NZCV, barrel shifter) and x86_64 (RAX..R15, RSP, RFLAGS, AGU/LEA)
 *   - Records a complete IN-MEMORY REGISTER TABLE per instruction cycle (every cycle snapshots all
 *     registers, read/write masks, flag transitions, and symbolic register transfer expressions)
 *   - Accepts both clean assembly (";"- or newline-separated) and raw llvm-objdump disassembly lines
 *   - Performs deterministic reverse-analysis (Disassembly -> inputs/outputs, MUL/FLOAT/MEM audit,
 *     and algebraic pseudo-C reconstruction such as x + (x << 1) => 3 * x, x + (x << 3) => 9 * x).
 */

#ifndef QI_CPU_SIM_H
#define QI_CPU_SIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_SIM_MAX_CYCLES 256u
#define QI_SIM_MAX_REGS   32u
#define QI_SIM_RAM_BYTES  4096u
#define QI_SIM_INIT_SP    0x0F00ULL

typedef enum {
    QI_CPU_ARCH_AUTO   = 0,
    QI_CPU_ARCH_ARM64  = 1,
    QI_CPU_ARCH_X86_64 = 2
} qi_cpu_arch_t;

/* ARM64 NZCV flag bits */
#define QI_ARM64_FLAG_N (1ULL << 31)
#define QI_ARM64_FLAG_Z (1ULL << 30)
#define QI_ARM64_FLAG_C (1ULL << 29)
#define QI_ARM64_FLAG_V (1ULL << 28)

/* x86_64 RFLAGS bits */
#define QI_X86_FLAG_CF  (1ULL << 0)
#define QI_X86_FLAG_PF  (1ULL << 2)
#define QI_X86_FLAG_ZF  (1ULL << 6)
#define QI_X86_FLAG_SF  (1ULL << 7)
#define QI_X86_FLAG_OF  (1ULL << 11)

/* One row of the in-memory per-cycle register table */
typedef struct {
    uint32_t cycle;                     /* 1-based instruction cycle index */
    uint64_t pc;                        /* Instruction address (from objdump or +4 synthetic) */
    char     insn[96];                  /* Normalized instruction string */
    uint32_t read_mask;                 /* Bitmask of registers read in this cycle */
    uint32_t write_mask;                /* Bitmask of registers written in this cycle */
    uint64_t regs_after[QI_SIM_MAX_REGS]; /* Full snapshot of ALL registers after this cycle */
    uint64_t flags_before;              /* NZCV (ARM64) or RFLAGS (x86_64) before cycle */
    uint64_t flags_after;               /* NZCV (ARM64) or RFLAGS (x86_64) after cycle */
    uint8_t  used_mul;                  /* 1 if MUL/IMUL/MADD/MSUB executed */
    uint8_t  used_float;                /* 1 if floating-point/FPU instruction executed */
    uint8_t  used_mem;                  /* 1 if RAM/stack load or store executed */
    uint8_t  is_branch;                 /* 1 if jump/branch/call */
    uint8_t  is_ret;                    /* 1 if RET */
    uint8_t  unknown_op;                /* 1 if mnemonic was not recognized */
    char     sym_effect[128];           /* Symbolic dataflow expression produced by this cycle */
} qi_reg_trace_row_t;

/* Complete virtual CPU + cycle-by-cycle register history table in RAM */
typedef struct {
    qi_cpu_arch_t      arch;
    uint32_t           reg_count;       /* 32 for ARM64 (X0..X30,SP), 16 for x86_64 (RAX..R15) */
    uint64_t           init_regs[QI_SIM_MAX_REGS];
    uint64_t           regs[QI_SIM_MAX_REGS];
    uint64_t           pc;
    uint64_t           flags;
    char               sym[QI_SIM_MAX_REGS][96];
    uint32_t           ever_read_mask;
    uint32_t           ever_written_mask;
    uint32_t           input_reg_mask;  /* Registers read BEFORE first write (live-in inputs) */
    uint8_t            ram[QI_SIM_RAM_BYTES];
    uint32_t           total_cycles;
    uint32_t           mul_count;
    uint32_t           float_count;
    uint32_t           mem_count;
    uint32_t           unknown_count;
    qi_reg_trace_row_t table[QI_SIM_MAX_CYCLES];
} qi_cpu_sim_t;

/* Initialize CPU state and empty register-cycle table for the chosen architecture */
void qi_sim_init(qi_cpu_sim_t *sim, qi_cpu_arch_t arch);

/* Seed a register value before running (also updates init_regs[] baseline) */
int qi_sim_set_reg(qi_cpu_sim_t *sim, const char *reg_name, uint64_t value);

/* Read current register value by name (returns 1 if valid register, 0 otherwise) */
int qi_sim_get_reg(const qi_cpu_sim_t *sim, const char *reg_name, uint64_t *out_val);

/* Return canonical register name for slot index (0..reg_count-1) */
const char *qi_sim_reg_name(qi_cpu_arch_t arch, uint32_t idx);

/* Auto-detect ARM64 vs x86_64 from an assembly or objdump snippet */
qi_cpu_arch_t qi_sim_detect_arch(const char *asm_text);

/* Execute a single instruction line (raw assembly or llvm-objdump line) and append cycle row */
int qi_sim_step_line(qi_cpu_sim_t *sim, const char *line);

/* Execute a multi-line or ';'-separated assembly/disassembly program */
int qi_sim_run(qi_cpu_sim_t *sim, const char *program_text);

/* Format the in-memory cycle-by-cycle register table + audit + symbolic summary */
size_t qi_sim_format_table(const qi_cpu_sim_t *sim, char *out, size_t out_cap);

/* High-level reverse analyzer: auto-detects arch, runs cycle table, returns full disassembly analysis */
size_t qi_sim_explain_disasm(const char *disasm_text, char *out, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* QI_CPU_SIM_H */
