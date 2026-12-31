/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_c_vm.h — Zero-Dependency In-Memory C Interpreter / Sandbox VM (No External Compiler!)
 *
 * Step 2 of Silicon Understanding:
 *   - Runs C programs (e.g. `int main() { printf("Ola mundo! 2^10 = %d\n", 1 << 10); return 0; }`)
 *     directly inside the QI engine's own memory with ZERO external compiler (no gcc/clang/Termux).
 *   - Supports: int/long/unsigned/char/double/float, 1D arrays, arithmetic & bitwise ops,
 *     if/else, while, for, break/continue/return, user functions (with bounded recursion),
 *     printf/puts/putchar, and <math.h> functions (sqrt, pow, sin, cos, tan, fabs, log, log2).
 *   - Sandboxed: bounded step counter (blocks infinite loops), division-by-zero protection,
 *     zero disk/network/OS syscalls.
 */

#ifndef QI_C_VM_H
#define QI_C_VM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_CVM_MAX_STEPS 50000u
#define QI_CVM_MAX_DEPTH 24u

typedef struct {
    int      ok;           /* 1 if executed cleanly, 0 on syntax/runtime/sandbox error */
    int64_t  exit_code;    /* Return value from main() (0 if none) */
    uint32_t steps;        /* Total AST statements/operations executed */
    char     stdout_buf[4096];
    char     error_msg[256];
} qi_cvm_result_t;

/*
 * Detects whether a user prompt contains an executable C snippet (e.g. main(), printf(), puts()).
 * Returns 1 if it looks like runnable C code, 0 otherwise.
 */
int qi_cvm_looks_like_c(const char *text);

/*
 * Executes a C source string directly in memory (with full sandbox protection).
 * Always populates `res`. Returns 1 on clean execution, 0 on error.
 */
int qi_cvm_run(const char *source, qi_cvm_result_t *res);

#ifdef __cplusplus
}
#endif

#endif /* QI_C_VM_H */
