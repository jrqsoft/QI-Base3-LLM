/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_formula.h — Deterministic Formula Quarantine & [[CALC: ...]] ALU Dispatcher
 *
 * Separates language understanding from numerical execution:
 *   - Extracts named & positional parameters from PT-BR / EN engineering prompts
 *     (e.g. "Em um triângulo retângulo, altura x igual a 3 e largura y igual a 4, calcule h")
 *   - Evaluates [[CALC: <expr>]] tags emitted by Base-3 / neural layers strictly inside
 *     the C11 ALU quarantine (qi_math_try_eval: __int128 + <math.h> + div-by-zero guard)
 *   - Provides zero-LLM built-in engineering formulas (Pythagoras, circle, Ohm's law,
 *     power, speed/distance/time, frequency/period, rectangle/triangle area).
 */

#ifndef QI_FORMULA_H
#define QI_FORMULA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_FORMULA_MAX_VARS 16

typedef struct {
    char   name[24];
    double value;
    char   raw_num[48];
} qi_var_t;

/*
 * Extract named variables (x=3, y igual a 4, altura 3, raio 5, ...) and positional
 * numbers (n1, n2, n3...) from a natural-language engineering prompt.
 * Returns number of extracted entries (<= max_vars).
 */
size_t qi_formula_extract_vars(const char *prompt, qi_var_t *vars, size_t max_vars);

/*
 * Resolve all [[CALC: <expr>]] tags inside `text_with_tags`, substituting any variable
 * names from `vars[0..n_vars-1]` and executing each expression through the C11 ALU
 * quarantine (qi_math_try_eval, including division-by-zero and domain protection).
 *
 * Returns number of [[CALC: ...]] tags evaluated (>= 0). Always null-terminates `out`.
 */
int qi_calc_resolve_tags(const char *text_with_tags,
                         const qi_var_t *vars,
                         size_t n_vars,
                         char *out,
                         size_t out_cap);

/*
 * Direct deterministic engineering formula solver (0% LLM, microseconds):
 * Detects classic engineering word problems (right triangle/Pythagoras, circle,
 * rectangle, triangle area, Ohm's law, electrical power, frequency/period, speed),
 * extracts parameters, and executes through the [[CALC: ...]] C11 ALU quarantine.
 *
 * Returns 1 if solved (answer written to `out_answer`), 0 otherwise.
 */
int qi_formula_try_solve(const char *prompt, char *out_answer, size_t out_cap);

/*
 * Post-LLM deterministic ALU auditor:
 * Scans neural model output for inline or step-by-step arithmetic equations
 * (e.g. "P = 220² / 1.82\nP ≈ 4365 W" or "A = (1 * 5) / 2 = 5"), evaluates
 * each arithmetic expression in the C11 ALU, and appends a deterministic
 * correction whenever the neural model's claimed result disagrees by > 1.5%.
 *
 * Returns number of arithmetic errors caught (>= 0). Always null-terminates `out`.
 */
int qi_calc_audit_llm_output(const char *llm_text, char *out, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* QI_FORMULA_H */
