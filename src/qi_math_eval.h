/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_math_eval.h — Deterministic C11 Engineering Math Coprocessor
 *
 * Detects and executes mathematical expressions directly on CPU hardware
 * (__uint128_t exact integers + IEEE-754 <math.h>) in ~1-3 microseconds,
 * bypassing LLM hallucination ("pensamentos fantasmagóricos").
 *
 * Supported syntax (PT-BR natural speech & scientific notation):
 *   - Operators: +  -  *  x  ×  /  ÷  ^  **  %  ( )
 *   - PT-BR phrases: "elevado a", "vezes", "multiplicado por", "mais",
 *     "menos", "dividido por", "raiz quadrada de", "raiz de", "seno de",
 *     "cosseno de", "tangente de", "graus", "por cento de", "quanto é", "calcule"
 *   - Constants: pi, π, e, tau
 *   - Functions: sqrt, cbrt, sin, cos, tan, asin, acos, atan, log, log10, log2, ln, exp, abs, fabs
 *   - Hex/Binary literals: 0xFF, 0b101010
 *   - Exact 128-bit integer arithmetic for powers like 2^64 = 18.446.744.073.709.551.616
 */

#ifndef QI_MATH_EVAL_H
#define QI_MATH_EVAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Attempts to detect and evaluate a mathematical prompt.
 *
 * Returns:
 *   1 if `prompt` is a valid mathematical expression and `out_answer` was filled
 *     with a clean human-readable PT-BR result (e.g. "2 × pi = 6.2831853072" or
 *     "2^64 = 18.446.744.073.709.551.616").
 *   0 if `prompt` is NOT a pure math expression (caller should route to Flash/LLM).
 */
int qi_math_try_eval(const char *prompt, char *out_answer, size_t out_cap);

/*
 * Evaluates a valid finite mathematical expression directly to an IEEE-754 double.
 * Returns 1 on success (with *out_val populated), 0 if not a valid finite expression.
 */
int qi_math_eval_double(const char *expr, double *out_val);

#ifdef __cplusplus
}
#endif

#endif /* QI_MATH_EVAL_H */
