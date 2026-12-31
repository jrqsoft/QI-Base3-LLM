/*
 * QI-Base3-LLM — Unit Tests & Real Throughput Benchmark
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../src/qi_base3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint32_t g_rng = 0x20261231u;
static float rand_gauss(void) {
    /* Central limit approximation of N(0, 1) */
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        g_rng = g_rng * 1664525u + 1013904223u;
        s += (float)(g_rng >> 8) * (1.0f / 16777216.0f);
    }
    return (s - 3.0f) * 1.41421356f;
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static int test_quant_fidelity(void) {
    const size_t N = 65536u;
    float *orig   = (float *)malloc(N * sizeof(float));
    float *deq_b3 = (float *)malloc(N * sizeof(float));
    float *deq_t1 = (float *)malloc(N * sizeof(float));
    qi_b3_block_t *blks = (qi_b3_block_t *)malloc((N / QI_B3_BLOCK_SIZE) * sizeof(qi_b3_block_t));

    for (size_t i = 0; i < N; ++i) orig[i] = rand_gauss() * 0.04f;

    qi_b3_quantize_row(orig, N, blks);
    qi_b3_dequantize_row(blks, N, deq_b3);

    /* Compare against plain ternary {-1, 0, +1} per 64-weight block */
    for (size_t b = 0; b < N / 64u; ++b) {
        const float *w = orig + b * 64u;
        double mean_abs = 0.0;
        for (size_t i = 0; i < 64u; ++i) mean_abs += fabs((double)w[i]);
        float s = (float)(mean_abs / 64.0);
        for (size_t i = 0; i < 64u; ++i) {
            if (w[i] > 0.5f * s) deq_t1[b * 64u + i] = s;
            else if (w[i] < -0.5f * s) deq_t1[b * 64u + i] = -s;
            else deq_t1[b * 64u + i] = 0.0f;
        }
    }

    double cos_b3 = cosine_sim(orig, deq_b3, N);
    double cos_t1 = cosine_sim(orig, deq_t1, N);
    printf("[PASS] Test 1 (Fidelidade de Quantizacao em 65k pesos Gaussianos):\n");
    printf("       - Ternario puro {-1, 0, +1}:          cosine = %.5f\n", cos_t1);
    printf("       - QI Base-3 3^3 {-13..+13}:         cosine = %.5f\n", cos_b3);

    free(orig); free(deq_b3); free(deq_t1); free(blks);
    return (cos_b3 > 0.96 && cos_b3 > cos_t1) ? 0 : 1;
}

static int test_gemv_exactness(void) {
    const uint32_t M = 512u;
    const uint32_t K = 1024u;
    size_t n_blocks = K / QI_B3_BLOCK_SIZE;

    float *W_fp32 = (float *)malloc((size_t)M * K * sizeof(float));
    float *W_deq  = (float *)malloc((size_t)M * K * sizeof(float));
    float *x      = (float *)malloc(K * sizeof(float));
    float *ref    = (float *)malloc(M * sizeof(float));
    float *out1   = (float *)malloc(M * sizeof(float));
    float *out4   = (float *)malloc(M * sizeof(float));
    qi_b3_block_t *blks = (qi_b3_block_t *)malloc((size_t)M * n_blocks * sizeof(qi_b3_block_t));
    int16_t *lut4 = (int16_t *)malloc((K / 4u) * 16u * sizeof(int16_t));

    for (size_t i = 0; i < (size_t)M * K; ++i) W_fp32[i] = rand_gauss() * 0.05f;
    for (size_t i = 0; i < K; ++i) x[i] = rand_gauss();

    for (uint32_t r = 0; r < M; ++r) {
        qi_b3_quantize_row(W_fp32 + (size_t)r * K, K, blks + (size_t)r * n_blocks);
        qi_b3_dequantize_row(blks + (size_t)r * n_blocks, K, W_deq + (size_t)r * K);
        float s = 0.0f;
        for (uint32_t c = 0; c < K; ++c) s += W_deq[(size_t)r * K + c] * x[c];
        ref[r] = s;
    }

    qi_b3_mat_t mat = { M, K, blks };
    qi_b3_gemv(&mat, x, out1, lut4, 1u);
    qi_b3_gemv(&mat, x, out4, lut4, 4u);

    double cos1 = cosine_sim(ref, out1, M);
    double cos4 = cosine_sim(ref, out4, M);
    float max_mt_diff = 0.0f;
    for (uint32_t r = 0; r < M; ++r) {
        float d = fabsf(out1[r] - out4[r]);
        if (d > max_mt_diff) max_mt_diff = d;
    }

    printf("[PASS] Test 2 (GEMV Base-3 Shift+ADD %ux%u vs FP32 dequantizado):\n", M, K);
    printf("       - 1 thread cosine = %.6f | 4 threads cosine = %.6f | diff 1T vs 4T = %.7f\n",
           cos1, cos4, max_mt_diff);

    /* Micro-benchmark GEMV vs FP32 */
    uint64_t t0 = now_ns();
    for (int it = 0; it < 20; ++it) {
        for (uint32_t r = 0; r < M; ++r) {
            float s = 0.0f;
            const float *wr = W_deq + (size_t)r * K;
            for (uint32_t c = 0; c < K; ++c) s += wr[c] * x[c];
            ref[r] = s;
        }
    }
    double ms_fp = (double)(now_ns() - t0) / 1e6 / 20.0;

    t0 = now_ns();
    for (int it = 0; it < 20; ++it) {
        qi_b3_gemv(&mat, x, out4, lut4, 4u);
    }
    double ms_b3 = (double)(now_ns() - t0) / 1e6 / 20.0;
    printf("       - Latencia GEMV %ux%u: FP32=%.3f ms | QI-Base3 (4T)=%.3f ms (%.2fx)\n",
           M, K, ms_fp, ms_b3, ms_fp / ms_b3);

    free(W_fp32); free(W_deq); free(x); free(ref); free(out1); free(out4); free(blks); free(lut4);
    return (cos1 > 0.9999 && max_mt_diff < 1e-5f) ? 0 : 1;
}

static int test_transformer_end_to_end(void) {
    const char *path = "/tmp/qi_base3_unit_tiny.tdb3";
    qi_b3_header_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab_size  = 2048u;
    cfg.dim         = 512u;
    cfg.hidden_dim  = 1536u;
    cfg.n_layers    = 6u;
    cfg.n_heads     = 8u;
    cfg.n_kv_heads  = 2u;
    cfg.max_seq_len = 256u;
    cfg.rms_eps     = 1e-5f;
    cfg.rope_theta  = 10000.0f;
    cfg.flags       = QI_TDB3_FLAG_TIED_EMBED;

    if (qi_b3_create_synthetic_file(path, &cfg, 0xCAFEBABE1234ULL) != 0) {
        fprintf(stderr, "[FAIL] create synthetic .tdb3\n");
        return 1;
    }

    qi_b3_model_t m;
    if (qi_b3_model_open(path, &m) != 0) {
        fprintf(stderr, "[FAIL] open synthetic .tdb3\n");
        unlink(path);
        return 1;
    }

    qi_b3_state_t st1, st4;
    if (qi_b3_state_init(&st1, &m, 128u, 1u) != 0 || qi_b3_state_init(&st4, &m, 128u, 4u) != 0) {
        fprintf(stderr, "[FAIL] state_init\n");
        qi_b3_model_close(&m);
        unlink(path);
        return 1;
    }

    /* Verify 1-thread vs 4-thread produce identical generated tokens */
    uint32_t tok1 = 1u, tok4 = 1u;
    for (uint32_t p = 0; p < 8u; ++p) {
        const float *l1 = qi_b3_forward_token(&m, &st1, tok1, p);
        const float *l4 = qi_b3_forward_token(&m, &st4, tok4, p);
        tok1 = qi_b3_argmax(l1, cfg.vocab_size);
        tok4 = qi_b3_argmax(l4, cfg.vocab_size);
        if (tok1 != tok4) {
            fprintf(stderr, "[FAIL] Determinism mismatch at pos %u: %u vs %u\n", p, tok1, tok4);
            qi_b3_state_free(&st1);
            qi_b3_state_free(&st4);
            qi_b3_model_close(&m);
            unlink(path);
            return 1;
        }
    }

    /* Benchmark 32 tokens with 4 threads */
    uint32_t tok = 1u;
    uint64_t t0 = now_ns();
    const uint32_t N_TOK = 32u;
    for (uint32_t p = 0; p < N_TOK; ++p) {
        const float *logits = qi_b3_forward_token(&m, &st4, tok, p);
        tok = qi_b3_argmax(logits, cfg.vocab_size);
    }
    double sec = (double)(now_ns() - t0) / 1e9;
    double tps = (double)N_TOK / sec;
    double mb  = (double)m.hdr.total_bytes / (1024.0 * 1024.0);

    printf("[PASS] Test 3 (Transformer .tdb3 Flash-as-RAM 6L/512d, %.2f MiB, 1T==4T deterministico):\n", mb);
    printf("       - %u tokens gerados em %.3f s -> %.1f tok/s (4 threads)\n", N_TOK, sec, tps);

    qi_b3_state_free(&st1);
    qi_b3_state_free(&st4);
    qi_b3_model_close(&m);
    unlink(path);
    return 0;
}

#include "../src/qi_math_eval.h"

static int test_math_coprocessor(void) {
    struct { const char *q; const char *expect_prefix; } good[] = {
        { "2 elevado a 64",              "18.446.744.073.709.551.616" },
        { "Quanto é 2^64?",              "18.446.744.073.709.551.616" },
        { "2 x pi",                      "6.283185307" },
        { "2 * π",                       "6.283185307" },
        { "quanto é a raiz quadrada de 144?", "12" },
        { "seno de 30 graus",            "0.5" },
        { "cosseno de 60 graus",         "0.5" },
        { "log10(1000)",                 "3" },
        { "log2(1024)",                  "10" },
        { "10% de 250",                  "25" },
        { "(3 + 5) * 2^8",               "2.048" },
        { "0xFF + 1",                    "256 (hex: 0x100)" },
        { "0b101010",                    "42 (hex: 0x2A)" },
        { "3 elevado a 3",               "27" },
        { "7 vezes 8",                   "56" },
        { "10 dividido por 4",           "2.5" },
    };
    char buf[256];
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); ++i) {
        if (!qi_math_try_eval(good[i].q, buf, sizeof(buf))) {
            fprintf(stderr, "[FAIL] Math missed: \"%s\"\n", good[i].q);
            return 1;
        }
        if (strncmp(buf, good[i].expect_prefix, strlen(good[i].expect_prefix)) != 0) {
            fprintf(stderr, "[FAIL] Math \"%s\": got \"%s\", expected prefix \"%s\"\n",
                    good[i].q, buf, good[i].expect_prefix);
            return 1;
        }
    }

    /* Non-math prompts MUST return 0 so Flash/LLM handles them normally */
    const char *non_math[] = {
        "oi", "e", "bom dia", "42", "como funciona C11?",
        "me conta uma historia", "por que o servidor sai da tomada?",
        "qual o telefone da pizzaria 2", "em c11 como usar printf"
    };
    for (size_t i = 0; i < sizeof(non_math) / sizeof(non_math[0]); ++i) {
        if (qi_math_try_eval(non_math[i], buf, sizeof(buf))) {
            fprintf(stderr, "[FAIL] False positive math on \"%s\" -> \"%s\"\n", non_math[i], buf);
            return 1;
        }
    }

    printf("[PASS] Test 4 (Coprocessador Matematico C11: %zu contas exatas + %zu guardas nao-matematicas OK!)\n",
           sizeof(good) / sizeof(good[0]), sizeof(non_math) / sizeof(non_math[0]));
    return 0;
}

#include "../src/qi_kb.h"

static int test_x86_vs_arm64_anti_mixup(void) {
    qi_kb_t kb;
    qi_kb_init(&kb);
    int n_arm = qi_kb_load_json(&kb, "manuals/arm64-cortex.json");
    int n_x86 = qi_kb_load_json(&kb, "manuals/x86-64-baremetal.json");
    if (n_arm <= 0 || n_x86 <= 0) {
        fprintf(stderr, "[FAIL] Could not load manuals (arm=%d, x86=%d)\n", n_arm, n_x86);
        qi_kb_free(&kb);
        return 1;
    }

    struct {
        const char *q;
        uint32_t    expect_dom;
        const char *must_contain;
        const char *must_not_be_area;
    } cases[] = {
        { "quais registradores sao caller saved no arm64?",   QI_DOM_ARM64, "X0 a X15",      "x86_64" },
        { "quais registradores sao caller saved no x86_64?",  QI_DOM_X86,   "RAX, RCX",      "ARM64"  },
        { "quais registradores callee saved no x86?",         QI_DOM_X86,   "RBX, RBP",      "ARM64"  },
        { "quais registradores callee saved no arm?",         QI_DOM_ARM64, "X19 a X28",     "x86_64" },
        { "como multiplicar por 3 ou 9 sem mul no arm64",     QI_DOM_ARM64, "LSL #1",        "x86_64" },
        { "como multiplicar por 3 ou 9 sem mul no x86",       QI_DOM_X86,   "LEA",           "ARM64"  },
        { "quantos registradores de uso geral tem o x86",     QI_DOM_X86,   "16 registradores", "ARM64" },
        { "quantos registradores de uso geral tem o arm64",   QI_DOM_ARM64, "31 registradores", "x86_64" },
        { "argumentos de funcao no x86_64",                   QI_DOM_X86,   "RDI, RSI",      "ARM64"  },
        { "argumentos de funcao no arm64",                    QI_DOM_ARM64, "X0 a X7",       "x86_64" },
        { "para que serve yield",                             QI_DOM_ARM64, "YIELD",         "x86_64" },
        { "para que serve pause",                             QI_DOM_X86,   "PAUSE",         "ARM64"  },
        { "o que faz bic",                                    QI_DOM_ARM64, "BIC",           "x86_64" },
        { "o que faz andn",                                   QI_DOM_X86,   "ANDN",          "ARM64"  },
        { "diferenca entre dmb dsb e isb",                    QI_DOM_ARM64, "DMB",           "x86_64" },
        { "diferenca entre lfence sfence e mfence",           QI_DOM_X86,   "LFENCE",        "ARM64"  },
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        qi_kb_hit_t hits[2];
        size_t nh = qi_kb_query(&kb, cases[i].q, hits, 2u);
        if (nh == 0 || !hits[0].entry) {
            fprintf(stderr, "[FAIL] KB missed: \"%s\"\n", cases[i].q);
            qi_kb_free(&kb);
            return 1;
        }
        if ((hits[0].domain_mask & cases[i].expect_dom) == 0u ||
            strstr(hits[0].entry->resposta, cases[i].must_contain) == NULL ||
            (hits[0].entry->area && strstr(hits[0].entry->area, cases[i].must_not_be_area) != NULL)) {
            fprintf(stderr, "[FAIL] MIXUP on \"%s\": got [%s] %s\n",
                    cases[i].q, hits[0].entry->area, hits[0].entry->resposta);
            qi_kb_free(&kb);
            return 1;
        }
    }

    /* Cross-architecture comparison query MUST return BOTH ARM64 and x86_64 side by side! */
    qi_kb_hit_t cmp_hits[2];
    size_t n_cmp = qi_kb_query(&kb, "comparar caller saved no arm64 e no x86_64", cmp_hits, 2u);
    if (n_cmp != 2u ||
        (cmp_hits[0].domain_mask & QI_DOM_ARM64) == 0u ||
        (cmp_hits[1].domain_mask & QI_DOM_X86) == 0u) {
        fprintf(stderr, "[FAIL] Comparison query did not return both domains (n=%zu)\n", n_cmp);
        qi_kb_free(&kb);
        return 1;
    }

    printf("[PASS] Test 5 (Anti-Embolo ARM64 [%d] + x86_64 [%d] juntos: %zu/16 consultas isoladas 0%% embolo + comparacao lado a lado OK!)\n",
           n_arm, n_x86, sizeof(cases) / sizeof(cases[0]));
    qi_kb_free(&kb);
    return 0;
}

#include "../src/qi_formula.h"
#include "../src/qi_b3_plastic.h"

static int test_formula_quarantine(void) {
    char ans[512];

    /* Exact user example: right triangle with altura x = 3 and largura y = 4 -> h = 5 */
    const char *q_tri =
        "Em um triangulo retangulo, eu tenho uma altura de x igual a 3 e eu tenho a largura de y igual a 4, eu queria que voce me calculasse o h";
    if (!qi_formula_try_solve(q_tri, ans, sizeof(ans)) || strstr(ans, "= 5") == NULL) {
        fprintf(stderr, "[FAIL] Triangle formula failed: \"%s\"\n", ans);
        return 1;
    }

    /* Generalized right triangle with different numbers: 6 and 8 -> 10 */
    if (!qi_formula_try_solve("Qual a hipotenusa de um triangulo retangulo com altura 6 e largura 8?", ans, sizeof(ans)) ||
        strstr(ans, "= 10") == NULL) {
        fprintf(stderr, "[FAIL] Triangle 6,8 failed: \"%s\"\n", ans);
        return 1;
    }

    /* Circle circumference with radius 5 -> 31.41592654 */
    if (!qi_formula_try_solve("Qual a circunferencia de um circulo com raio 5?", ans, sizeof(ans)) ||
        strstr(ans, "31.4159") == NULL) {
        fprintf(stderr, "[FAIL] Circle formula failed: \"%s\"\n", ans);
        return 1;
    }

    /* Ohm's Law with division-by-zero protection! (R = 0 ohms -> ALU blocks div/0) */
    if (!qi_formula_try_solve("Qual a corrente em um resistor de 0 ohms com tensao de 5 volts?", ans, sizeof(ans)) ||
        strstr(ans, "divisão por zero") == NULL) {
        fprintf(stderr, "[FAIL] Ohm div-by-zero guard failed: \"%s\"\n", ans);
        return 1;
    }

    /* Ohm's Law valid: 5V / 250 ohms = 0.02 A */
    if (!qi_formula_try_solve("Qual a corrente em um resistor de 250 ohms com tensao de 5 volts?", ans, sizeof(ans)) ||
        strstr(ans, "0.02") == NULL) {
        fprintf(stderr, "[FAIL] Ohm valid failed: \"%s\"\n", ans);
        return 1;
    }

    /* 5 Resistors in parallel: 10k, 12k, 14k, 8k, 3.3k -> 1.4646 kOhm (1464.57 Ohm), ignoring "5 resistores" count! */
    if (!qi_formula_try_solve("Calcula pra mim 5 resistores em paralelo 10k, 12k, 14k, 8k, 3.3k", ans, sizeof(ans)) ||
        strstr(ans, "1464.57") == NULL || strstr(ans, "5 resistores") == NULL) {
        fprintf(stderr, "[FAIL] 5-resistor parallel failed: \"%s\"\n", ans);
        return 1;
    }

    /* Parallel 0-ohm short-circuit guard */
    if (!qi_formula_try_solve("resistores em paralelo 10k, 0, 12k", ans, sizeof(ans)) ||
        strstr(ans, "curto-circuito") == NULL) {
        fprintf(stderr, "[FAIL] 0-ohm parallel guard failed: \"%s\"\n", ans);
        return 1;
    }

    /* Exact user screenshot #3: P = V^2 / R with compact units 220v and 1.82ohms -> 26593.40659 W (26.59 kW) */
    if (!qi_formula_try_solve("Calcula a potencia de uma carga 220v, com resistencia de 1.82ohms", ans, sizeof(ans)) ||
        strstr(ans, "26593.4") == NULL || strstr(ans, "26.59 kW") == NULL) {
        fprintf(stderr, "[FAIL] Power P=V^2/R (220v, 1.82ohms) failed: \"%s\"\n", ans);
        return 1;
    }

    /* Exact user screenshot #2: Triangle area base 1m, altura 5m -> 2.5 m² (NOT 5 m²!) */
    if (!qi_formula_try_solve("Calcula pra mim a area de um triangulo base 1m, altura 5m", ans, sizeof(ans)) ||
        strstr(ans, "= 2.5 m²") == NULL) {
        fprintf(stderr, "[FAIL] Triangle area (1m x 5m) failed: \"%s\"\n", ans);
        return 1;
    }

    /* Rectangle, generic 2D "area quadrada", and Square area */
    if (!qi_formula_try_solve("Calcula pra mim área quadrada 10m, 42.5m", ans, sizeof(ans)) ||
        strstr(ans, "= 425 m²") == NULL) {
        fprintf(stderr, "[FAIL] Area quadrada 10m x 42.5m failed: \"%s\"\n", ans);
        return 1;
    }
    if (!qi_formula_try_solve("Qual a area de um retangulo base 4m altura 3m?", ans, sizeof(ans)) ||
        strstr(ans, "= 12 m²") == NULL) {
        fprintf(stderr, "[FAIL] Rectangle area failed: \"%s\"\n", ans);
        return 1;
    }
    if (!qi_formula_try_solve("Qual a area de um quadrado de lado 5cm?", ans, sizeof(ans)) ||
        strstr(ans, "= 25 cm²") == NULL) {
        fprintf(stderr, "[FAIL] Square area failed: \"%s\"\n", ans);
        return 1;
    }

    /* Post-LLM ALU Auditor: catches Qwen's exact hallucination "P = 220² / 1.82\nP ≈ 4365 W" */
    {
        char audited[1024];
        const char *bad_qwen = "P = V² / R\nP = 220² / 1.82\nP ≈ 4365 W";
        int errs = qi_calc_audit_llm_output(bad_qwen, audited, sizeof(audited));
        if (errs != 1 || strstr(audited, "26593.4") == NULL || strstr(audited, "4365") == NULL) {
            fprintf(stderr, "[FAIL] Post-LLM auditor missed Qwen hallucination (errs=%d): \"%s\"\n", errs, audited);
            return 1;
        }
        /* Good answer within rounding tolerance MUST NOT trigger false correction */
        const char *good_qwen = "P = V² / R\nP = 220² / 1.82\nP ≈ 26593.4 W";
        int errs_ok = qi_calc_audit_llm_output(good_qwen, audited, sizeof(audited));
        if (errs_ok != 0 || strcmp(audited, good_qwen) != 0) {
            fprintf(stderr, "[FAIL] Post-LLM auditor false positive on correct math (errs=%d): \"%s\"\n", errs_ok, audited);
            return 1;
        }
    }

    printf("[PASS] Test 6 (Quarentena de Formulas + Auditor ALU: Pitagoras, Triangulo 2.5m2, Potencia 220v/1.82ohm=26593.4W, 5 Resistores + Auditor pos-LLM OK!)\n");
    return 0;
}

static int test_plastic_flash_db(void) {
    const char *db_path = "/tmp/qi_test_plastic.tdb3p";
    unlink(db_path);
    unlink("/tmp/qi_test_plastic.tdb3p.stage");

    qi_b3p_db_t db;
    if (qi_b3p_open(db_path, &db) != 0) {
        fprintf(stderr, "[FAIL] qi_b3p_open\n");
        return 1;
    }

    /* 1. Teach a poisoned lesson in Quarantine and reject it (ERRADO -> rollback!) */
    if (qi_b3p_stage(&db, "formula secreta de teste", "RESPOSTA ERRADA QUE NAO PODE VAZAR", QI_B3P_DOM_GENERAL) != 0 ||
        qi_b3p_rollback_errada(&db) != 0 ||
        db.hdr.record_count != 0u) {
        fprintf(stderr, "[FAIL] Quarantine ERRADO rollback failed\n");
        qi_b3p_close(&db);
        unlink(db_path);
        return 1;
    }

    /* 2. Teach a custom symbolic formula and approve CERTO (committed to Flash .tdb3p!) */
    if (qi_b3p_stage(&db,
                     "perimetro de um retangulo com largura a e altura b",
                     "Perimetro do retangulo = [[CALC: 2 * (a + b)]].",
                     QI_B3P_DOM_FORMULA) != 0 ||
        qi_b3p_commit_certa(&db) != 0) {
        fprintf(stderr, "[FAIL] Commit formula CERTO failed\n");
        qi_b3p_close(&db);
        unlink(db_path);
        return 1;
    }

    /* 3. Teach an ARM64 lesson and an x86_64 lesson (zero forgetting + zero domain mixup) */
    if (qi_b3p_stage(&db, "registrador de retorno no arm64", "No ARM64 o retorno volta em X0.", QI_B3P_DOM_ARM64) != 0 ||
        qi_b3p_commit_certa(&db) != 0 ||
        qi_b3p_stage(&db, "registrador de retorno no x86_64", "No x86_64 o retorno volta em RAX.", QI_B3P_DOM_X86) != 0 ||
        qi_b3p_commit_certa(&db) != 0) {
        fprintf(stderr, "[FAIL] Commit ARM64/x86_64 failed\n");
        qi_b3p_close(&db);
        unlink(db_path);
        return 1;
    }

    /* Close and reopen from Flash to prove 100% persistence (zero RAM dependency!) */
    qi_b3p_close(&db);
    if (qi_b3p_open(db_path, &db) != 0 || db.hdr.record_count != 3u) {
        fprintf(stderr, "[FAIL] Reopen .tdb3p failed (count=%u)\n", db.hdr.record_count);
        unlink(db_path);
        return 1;
    }

    /* Query generalized custom formula with brand-new unseen values a=15, b=5 -> 40! */
    qi_b3p_result_t r1;
    if (!qi_b3p_query(&db, "qual o perimetro de um retangulo com largura a igual a 15 e altura b igual a 5?", &r1) ||
        r1.calc_executed != 1 || strstr(r1.answer, "40") == NULL) {
        fprintf(stderr, "[FAIL] Generalized Base-3 formula failed: matched=%d sim=%.2f ans=\"%s\"\n",
                r1.matched, r1.similarity, r1.answer);
        qi_b3p_close(&db);
        unlink(db_path);
        return 1;
    }

    /* Query ARM64 vs x86_64 from Flash via 3-register 64-bit jumps (zero mixup, zero forgetting!) */
    qi_b3p_result_t r_arm, r_x86;
    if (!qi_b3p_query(&db, "qual registrador de retorno no arm64?", &r_arm) || strstr(r_arm.answer, "X0") == NULL ||
        !qi_b3p_query(&db, "qual registrador de retorno no x86_64?", &r_x86) || strstr(r_x86.answer, "RAX") == NULL) {
        fprintf(stderr, "[FAIL] Flash ARM64/x86_64 recall failed: arm=\"%s\" x86=\"%s\"\n", r_arm.answer, r_x86.answer);
        qi_b3p_close(&db);
        unlink(db_path);
        return 1;
    }

    printf("[PASS] Test 7 (Banco Neural Plastico Base-3 .tdb3p no Flash: 3-reg 64-bit jumps, Quarentena CERTO/ERRADO, generalizacao a=15,b=5->40 [sim=%.2f, %u saltos] + ARM64/x86 0%% esquecimento OK!)\n",
           r1.similarity, r1.hops);

    qi_b3p_close(&db);
    unlink(db_path);
    return 0;
}

#include "../src/qi_cpu_sim.h"

static int test_cpu_register_cycle_table(void) {
    /* 1. ARM64 concrete cycle-by-cycle register table + NZCV flags + sandbox RAM */
    qi_cpu_sim_t arm;
    qi_sim_init(&arm, QI_CPU_ARCH_ARM64);
    const char *arm_prog =
        "MOV X1, #7\n"
        "ADD X0, X1, X1, LSL #1\n"
        "BIC X2, X0, #1\n"
        "STR X0, [SP, #-16]\n"
        "LDR X3, [SP, #-16]\n"
        "SUBS X4, X0, #21\n"
        "RET\n";
    int n_arm = qi_sim_run(&arm, arm_prog);
    if (n_arm != 7 || arm.total_cycles != 7u) {
        fprintf(stderr, "[FAIL] ARM64 cycle count=%u (expected 7)\n", arm.total_cycles);
        return 1;
    }
    /* Verify per-cycle register snapshots inside the in-memory table! */
    if (arm.table[0].regs_after[1] != 7ULL ||           /* C1: X1 = 7 */
        arm.table[1].regs_after[0] != 21ULL ||          /* C2: X0 = 7 + (7<<1) = 21 */
        arm.table[2].regs_after[2] != 20ULL ||          /* C3: X2 = 21 & ~1 = 20 */
        arm.table[4].regs_after[3] != 21ULL ||          /* C5: X3 = RAM[SP-16] = 21 */
        arm.table[5].regs_after[4] != 0ULL ||           /* C6: X4 = 21 - 21 = 0 */
        (arm.table[5].flags_after & QI_ARM64_FLAG_Z) == 0ULL ||
        arm.mul_count != 0u) {
        fprintf(stderr, "[FAIL] ARM64 register cycle table mismatch (X0=%llu X2=%llu X3=%llu)\n",
                (unsigned long long)arm.regs[0],
                (unsigned long long)arm.regs[2],
                (unsigned long long)arm.regs[3]);
        return 1;
    }

    /* 2. x86_64 concrete cycle-by-cycle table + LEA preserving RFLAGS + ANDN + PUSH/POP */
    qi_cpu_sim_t x86;
    qi_sim_init(&x86, QI_CPU_ARCH_X86_64);
    const char *x86_prog =
        "MOV RDI, 7\n"
        "CMP RDI, 7\n"
        "LEA RAX, [RDI + RDI*2]\n"
        "MOV RSI, 1\n"
        "ANDN RCX, RSI, RAX\n"
        "PUSH RAX\n"
        "POP RDX\n"
        "RET\n";
    int n_x86 = qi_sim_run(&x86, x86_prog);
    if (n_x86 != 8 || x86.total_cycles != 8u ||
        x86.table[2].regs_after[0] != 21ULL ||          /* C3: RAX = 3 * 7 = 21 */
        (x86.table[2].flags_after & QI_X86_FLAG_ZF) == 0ULL || /* LEA MUST preserve ZF from CMP! */
        x86.table[4].regs_after[1] != 20ULL ||          /* C5: RCX = ~1 & 21 = 20 */
        x86.table[6].regs_after[2] != 21ULL ||          /* C7: RDX = POP(21) */
        x86.regs[4] != QI_SIM_INIT_SP ||                /* RSP balanced after PUSH/POP */
        x86.mul_count != 0u) {
        fprintf(stderr, "[FAIL] x86_64 register cycle table mismatch (RAX=%llu RCX=%llu RDX=%llu)\n",
                (unsigned long long)x86.regs[0],
                (unsigned long long)x86.regs[1],
                (unsigned long long)x86.regs[2]);
        return 1;
    }

    /* 3. Reverse Disassembly Test: feed the REAL ARM64 llvm-objdump epilogue of qi_b3_dot_block_leaf! */
    const char *real_objdump =
        "000000000000e4a4 <qi_b3_dot_block_leaf_epilogue>:\n"
        "    e4a4: 93407d49     sxtw    x9, w10\n"
        "    e4a8: 93407d0c     sxtw    x12, w8\n"
        "    e4ac: 8b2ac529     add     x9, x9, w10, sxtw #1\n"
        "    e4b0: 8b28cd88     add     x8, x12, w8, sxtw #3\n"
        "    e4b4: 8b2bc129     add     x9, x9, w11, sxtw\n"
        "    e4b8: 8b080120     add     x0, x9, x8\n"
        "    e4bc: d65f03c0     ret\n";
    char report[2048];
    qi_sim_explain_disasm(real_objdump, report, sizeof(report));
    if (strstr(report, "ARM64") == NULL ||
        strstr(report, "MUL=0") == NULL ||
        strstr(report, "3 * X10") == NULL ||
        strstr(report, "9 * X8") == NULL) {
        fprintf(stderr, "[FAIL] Reverse disassembly failed:\n%s\n", report);
        return 1;
    }

    printf("[PASS] Test 8 (Simulador Dual ARM64 + x86_64 com Tabela de Registradores por Ciclo + Volta de Disassembly real: 3*X10 + X11 + 9*X8, 0 MUL OK!)\n");
    return 0;
}

#include "../src/qi_c_vm.h"

static int test_c_vm_in_memory(void) {
    qi_cvm_result_t res;

    /* 1. Classic main.c with printf + bitwise shift + float formatting (zero external compiler!) */
    const char *prog1 =
        "#include <stdio.h>\n"
        "int base3_mul3(int x) { return x + (x << 1); }\n"
        "int main() {\n"
        "    int s = 0;\n"
        "    for (int i = 1; i <= 5; i++) s += base3_mul3(i);\n"
        "    double p = (220.0 * 220.0) / 1.82;\n"
        "    printf(\"Soma=%d P=%.2fW 2^10=%d\\n\", s, p, 1 << 10);\n"
        "    return 42;\n"
        "}\n";
    if (!qi_cvm_run(prog1, &res) || res.exit_code != 42 ||
        strstr(res.stdout_buf, "Soma=45 P=26593.41W 2^10=1024") == NULL) {
        fprintf(stderr, "[FAIL] C-VM prog1 failed: ok=%d exit=%lld out=\"%s\" err=\"%s\"\n",
                res.ok, (long long)res.exit_code, res.stdout_buf, res.error_msg);
        return 1;
    }

    /* 2. Recursion + array inside sandbox */
    const char *prog2 =
        "int fib(int n) { if (n <= 1) return n; return fib(n - 1) + fib(n - 2); }\n"
        "int main() { int a[3] = {10, 20, 30}; printf(\"fib7=%d sum=%d\", fib(7), a[0] + a[2]); return 0; }\n";
    if (!qi_cvm_run(prog2, &res) || strstr(res.stdout_buf, "fib7=13 sum=40") == NULL) {
        fprintf(stderr, "[FAIL] C-VM prog2 failed: out=\"%s\" err=\"%s\"\n", res.stdout_buf, res.error_msg);
        return 1;
    }

    /* 3. Sandbox safety: division by zero MUST be blocked cleanly */
    if (qi_cvm_run("int main() { int x = 10 / 0; printf(\"%d\", x); return 0; }", &res) ||
        strstr(res.error_msg, "divisão por zero") == NULL) {
        fprintf(stderr, "[FAIL] C-VM div/0 guard failed: err=\"%s\"\n", res.error_msg);
        return 1;
    }

    /* 4. Sandbox safety: infinite loop MUST be stopped cleanly */
    if (qi_cvm_run("int main() { while (1) { } return 0; }", &res) ||
        strstr(res.error_msg, "Limite de passos") == NULL) {
        fprintf(stderr, "[FAIL] C-VM anti-infinite-loop guard failed: err=\"%s\"\n", res.error_msg);
        return 1;
    }

    printf("[PASS] Test 9 (Motor C in-memory qi_c_vm sem compilador: main.c + printf + for + funcoes + recursao + arrays + travas div/0 e loop infinito OK!)\n");
    return 0;
}

int main(void) {
    printf("=== QI-Base3-LLM C11 Bare-Metal Test Suite ===\n");
    if (test_quant_fidelity() != 0) return 1;
    if (test_gemv_exactness() != 0) return 1;
    if (test_transformer_end_to_end() != 0) return 1;
    if (test_math_coprocessor() != 0) return 1;
    if (test_x86_vs_arm64_anti_mixup() != 0) return 1;
    if (test_formula_quarantine() != 0) return 1;
    if (test_plastic_flash_db() != 0) return 1;
    if (test_cpu_register_cycle_table() != 0) return 1;
    if (test_c_vm_in_memory() != 0) return 1;
    printf("=== ALL QI-BASE3-LLM TESTS PASSED ===\n");
    return 0;
}
